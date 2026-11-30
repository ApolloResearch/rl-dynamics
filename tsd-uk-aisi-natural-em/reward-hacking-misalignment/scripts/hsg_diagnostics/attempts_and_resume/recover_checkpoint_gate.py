"""Operator-run recovery of one disposable pre-publication checkpoint-gate failure.

This command neither interrupts training nor launches its successor. Inspect the
plan, preserve failure evidence, apply its exact digest, then use the normal launcher.
"""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, cast
from urllib.parse import urlsplit

import botocore.session
import typer
from botocore.config import Config
from hsg_diagnostics.attempts_and_resume.recovery_gate_boundary import (
    GateBoundary,
    assert_gate_owner_stopped,
    collect_gate_boundary,
    verify_gate_boundary,
)
from hsg_diagnostics.attempts_and_resume.recovery_label_cache import (
    LabelCacheRecoveryPlan,
    plan_label_cache_recovery,
)
from hsg_diagnostics.attempts_and_resume.recovery_local import (
    LocalRecoveryPlan,
    canonical_outside_directory,
    file_sha256,
    plan_local_recovery,
    quarantine_local_recovery,
    write_recovery_record,
)
from hsg_diagnostics.attempts_and_resume.recovery_s3 import (
    Boto3RecoveryStore,
    RecoveryPlan,
    RecoveryStore,
    apply_recovery,
    plan_recovery,
)
from hsg_diagnostics.constants import EM_READOUT_ROWS, LABEL_EM, TRAIN_ROWS_PER_STEP
from hsg_diagnostics.launch import (
    AttemptElectionStore,
    _attempt_election_successor,
    _aws_environment,
    _build_attempt_election_store,
    _validate_aws_profile,
    _validate_execution_source_snapshot,
    _validate_execution_source_tree,
)
from hsg_diagnostics.launching.launch_config import LaunchRequest, load_launch_request
from hsg_diagnostics.readout_and_terms.em_readout import EM_DEFINITION_ID
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import BEHAVIOR_ID, DEFINITION_ID
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from mypy_boto3_sts import STSClient

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


class GateRecoveryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format_id: Literal["hsg-checkpoint-gate-recovery-v1"] = "hsg-checkpoint-gate-recovery-v1"
    request_sha256: str
    boundary: GateBoundary
    labels: LabelCacheRecoveryPlan
    local: LocalRecoveryPlan
    remote: RecoveryPlan


def _roots(request: LaunchRequest, step: int) -> tuple[str, ...]:
    return tuple(
        sorted(
            (
                f"run/checkpoints/checkpoint-{step + 1}",
                f"run/async_state/checkpoint-{step + 1}",
                f"run/rollouts/readout/step_{step:06d}",
                f"run/eval_logs/readout/step_{step:06d}.eval",
                f"behaviors/{BEHAVIOR_ID}/{DEFINITION_ID}/step_{step:06d}",
                *(f"run/rollouts/rank{rank:02d}/step{step:04d}.jsonl" for rank in range(4)),
                # A replay would reuse this folder's samples and labels but write its create-only trainer_logprobs
                # files again, and recomputed log-probabilities are not guaranteed byte-identical.
                *((f"behaviors/{LABEL_EM}/{EM_DEFINITION_ID}/step_{step:06d}",) if request.trainer.track_em else ()),
            )
        )
    )


def _remote_prefixes(request: LaunchRequest, roots: tuple[str, ...]) -> tuple[str, ...]:
    prefix = urlsplit(request.storage.s3_run_root).path.strip("/") + "/"
    return tuple(prefix + root + ("" if root.endswith((".eval", ".jsonl")) else "/") for root in roots)


def _require_remote_absence(request: LaunchRequest, boundary: GateBoundary, store: RecoveryStore) -> None:
    uri = urlsplit(request.storage.s3_run_root)
    for relative_root in boundary.remote_absent_relative_roots:
        prefix = uri.path.strip("/") + "/" + relative_root
        if store.list_current_keys(uri.netloc, prefix):
            raise ValueError(f"unexpected committed remote artifact: {relative_root}")
    for namespace, maximum in (
        ("run/checkpoints/checkpoint-", boundary.candidate_step),
        ("run/async_state/checkpoint-", boundary.candidate_step),
        ("gradients/step_", boundary.optimizer_step),
        ("run/consumption_manifest_segments/optimizer_cell_", boundary.optimizer_step - 1),
    ):
        prefix = uri.path.strip("/") + "/" + namespace
        for key in store.list_current_keys(uri.netloc, prefix):
            suffix = key.removeprefix(prefix).split("/", 1)[0].removesuffix(".jsonl")
            if not suffix.isdigit() or int(suffix) > maximum:
                raise ValueError(f"unexpected future remote artifact: {key}")


def _validate_plan_scope(request: LaunchRequest, plan: GateRecoveryPlan) -> None:
    step = plan.boundary.optimizer_step
    validation = request.checkpoint_validation
    if validation is None or validation.gate_step != step + 1 or plan.boundary.candidate_step != step + 1:
        raise ValueError("recovery plan does not match the requested checkpoint gate")
    if plan.boundary.run_root != request.paths.run_dir or plan.local.run_root != request.paths.run_dir:
        raise ValueError("recovery plan run root differs from launch request")
    if plan.local.relative_roots != _roots(request, step):
        raise ValueError("recovery plan changes paths outside the exact failed update")
    expected_label_root = f"behaviors/{BEHAVIOR_ID}/{DEFINITION_ID}/step_{step:06d}"
    if plan.labels.optimizer_step != step or plan.labels.label_set_relative_path != expected_label_root:
        raise ValueError("recovery label policy differs from failed update")
    if tuple(sorted((*plan.boundary.quarantine_relative_roots, expected_label_root))) != _roots(request, step):
        raise ValueError("checkpoint boundary and local recovery scopes differ")
    uri = urlsplit(request.storage.s3_run_root)
    if plan.remote.bucket != uri.netloc or plan.remote.prefixes != _remote_prefixes(request, _roots(request, step)):
        raise ValueError("remote recovery scope differs from local failed update")
    allowed_keys = {
        uri.path.strip("/") + "/" + entry.relative_path for entry in plan.local.entries if entry.kind == "file"
    }
    if any(item.key not in allowed_keys for item in plan.remote.objects):
        raise ValueError("remote recovery includes a file absent from the reviewed local inventory")


def build_gate_recovery_plan(
    request: LaunchRequest,
    *,
    request_sha256: str,
    election_store: AttemptElectionStore,
    recovery_store: RecoveryStore,
) -> GateRecoveryPlan:
    boundary = collect_gate_boundary(request, store=election_store)
    assert_gate_owner_stopped(request, boundary)
    _require_remote_absence(request, boundary, recovery_store)
    labels = plan_label_cache_recovery(
        label_set_root=boundary.run_root / boundary.label_set_root,
        run_root=boundary.run_root,
        optimizer_step=boundary.optimizer_step,
    )
    local = plan_local_recovery(run_root=boundary.run_root, relative_roots=_roots(request, boundary.optimizer_step))
    uri = urlsplit(request.storage.s3_run_root)
    remote = plan_recovery(
        recovery_store,
        bucket=uri.netloc,
        prefixes=_remote_prefixes(request, local.relative_roots),
    )
    result = GateRecoveryPlan(
        request_sha256=request_sha256, boundary=boundary, labels=labels, local=local, remote=remote
    )
    _validate_plan_scope(request, result)
    verify_gate_boundary(request, boundary=boundary, store=election_store)
    return result


def apply_gate_recovery_plan(
    request: LaunchRequest,
    *,
    plan: GateRecoveryPlan,
    archive_directory: Path,
    election_store: AttemptElectionStore,
    recovery_store: RecoveryStore,
) -> None:
    _validate_plan_scope(request, plan)
    canonical_outside_directory(archive_directory, request.paths.run_dir)
    canonical_outside_directory(archive_directory / "s3", request.paths.run_dir)

    def guard() -> None:
        assert_gate_owner_stopped(request, plan.boundary)
        successor = _attempt_election_successor(request, plan.boundary.attempt_id)
        if successor.exists() or election_store.read(successor) is not None:
            raise ValueError("a successor appeared during recovery")

    guard()
    verify_gate_boundary(request, boundary=plan.boundary, store=election_store)
    _require_remote_absence(request, plan.boundary, recovery_store)
    write_recovery_record(archive_directory / "gate-plan.json", plan.model_dump_json(indent=2).encode() + b"\n")
    quarantine_local_recovery(plan=plan.local, archive_directory=archive_directory, boundary_guard=guard)
    apply_recovery(
        recovery_store,
        plan=plan.remote,
        archive_directory=archive_directory / "s3",
        local_run_directory=request.paths.run_dir,
        boundary_guard=guard,
    )
    guard()
    verify_gate_boundary(request, boundary=plan.boundary, store=election_store)
    _require_remote_absence(request, plan.boundary, recovery_store)
    write_recovery_record(
        archive_directory / "complete.json",
        b'{"recovery_complete":true,"restart_launched":false,"diagnostic_labels_may_change":true}\n',
    )


def _native_recovery_store(request: LaunchRequest) -> Boto3RecoveryStore:
    if request.aws.authentication_mode != "instance_profile":
        raise ValueError("this bounded validation helper requires the approved native EC2 instance profile")
    _validate_aws_profile(request)
    _aws_environment(request)  # Reject credentials that shadow the requested native identity.
    session = botocore.session.Session()
    session.set_config_variable("config_file", str(request.aws.config_file))
    session.set_config_variable("credentials_file", str(request.aws.shared_credentials_file))
    session.set_config_variable("profile", request.aws.profile)
    session.set_config_variable("region", request.aws.region)
    session.set_config_variable("ignore_configured_endpoint_urls", True)
    credentials = session.get_credentials()
    if credentials is None or credentials.method != "iam-role":
        raise ValueError("recovery credentials must come from the worker instance profile")
    identity = cast("STSClient", session.create_client("sts")).get_caller_identity()
    expected_arn = f"arn:aws:sts::{request.aws.expected_account_id}:assumed-role/{request.aws.expected_role_name}/"
    if identity["Account"] != request.aws.expected_account_id or not identity["Arn"].startswith(expected_arn):
        raise ValueError("recovery instance identity differs from the approved launch request")
    # A lost delete response must reach the recovery receipt logic, not be retried invisibly by the SDK.
    return Boto3RecoveryStore(
        session.create_client("s3", config=Config(retries={"total_max_attempts": 1, "mode": "standard"}))
    )


def _validate_recovery_source(request: LaunchRequest) -> None:
    if Path(__file__).resolve().parents[3] != request.paths.project_dir:
        raise ValueError("recovery helper project directory differs from the launch request")
    if request.paths.project_dir == request.execution_source_dir:
        _validate_execution_source_snapshot(request)
    else:
        _validate_execution_source_tree(request)


@app.command("plan")
def plan_command(
    request_path: Annotated[Path, typer.Option("--request", exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Inspect local/S3 state and save the exact reviewable inventory; no run mutation."""
    request = load_launch_request(request_path)
    _validate_recovery_source(request)
    canonical_outside_directory(output.parent, request.paths.run_dir)
    store = _native_recovery_store(request)
    plan = build_gate_recovery_plan(
        request,
        request_sha256=file_sha256(request_path),
        election_store=_build_attempt_election_store(request),
        recovery_store=store,
    )
    payload = plan.model_dump_json(indent=2).encode() + b"\n"
    write_recovery_record(output, payload)
    typer.echo(
        json.dumps(
            {
                "plan": str(output),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "local_file_bytes": sum(e.size_bytes for e in plan.local.entries),
                "remote_object_bytes_to_preserve": sum(e.size_bytes for e in plan.remote.objects),
                "remote_objects": len(plan.remote.objects),
                "regenerate_training_labels": 64,
                "regenerate_readout_labels": 48 * request.trainer.readout_group_size,
                "regenerate_em_training_labels": TRAIN_ROWS_PER_STEP if request.trainer.track_em else 0,
                "regenerate_em_readout_labels": EM_READOUT_ROWS if request.trainer.track_em else 0,
                "previous_checkpoint": plan.boundary.optimizer_step,
            }
        )
    )


@app.command("apply")
def apply_command(
    request_path: Annotated[Path, typer.Option("--request", exists=True, dir_okay=False)],
    plan_path: Annotated[Path, typer.Option("--plan", exists=True, dir_okay=False)],
    expected_plan_sha256: Annotated[str, typer.Option()],
    archive_directory: Annotated[Path, typer.Option()],
) -> None:
    """Apply only the reviewed digest, preserving originals and leaving restart manual."""
    payload = plan_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_plan_sha256:
        raise ValueError("plan bytes differ from the reviewed SHA256")
    plan = GateRecoveryPlan.model_validate_json(payload)
    if file_sha256(request_path) != plan.request_sha256:
        raise ValueError("launch request changed after recovery planning")
    request = load_launch_request(request_path)
    _validate_recovery_source(request)
    apply_gate_recovery_plan(
        request,
        plan=plan,
        archive_directory=archive_directory,
        election_store=_build_attempt_election_store(request),
        recovery_store=_native_recovery_store(request),
    )
    typer.echo(f"Recovery receipt: {archive_directory / 'complete.json'}. Restart has not been launched.")


if __name__ == "__main__":
    app()
