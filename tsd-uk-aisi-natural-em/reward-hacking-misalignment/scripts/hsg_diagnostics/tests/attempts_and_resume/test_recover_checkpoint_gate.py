"""Exercise the actual recovery boundary, local quarantine and versioned S3 adapter together."""

import hashlib
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml
from botocore.config import Config
from botocore.exceptions import ClientError
from hsg_diagnostics.attempts_and_resume import recovery_gate_boundary
from hsg_diagnostics.attempts_and_resume.recover_checkpoint_gate import (
    GateRecoveryPlan,
    app,
    apply_gate_recovery_plan,
    build_gate_recovery_plan,
)
from hsg_diagnostics.attempts_and_resume.recovery_s3 import Boto3RecoveryStore, RecoveryObjectSnapshot
from hsg_diagnostics.constants import LEGACY_READOUT_GRADIENT_KIND
from hsg_diagnostics.tests.attempts_and_resume.test_recovery_gate_boundary import (
    GateFixture,
    MemoryGateStore,
    build_gate_fixture,
)
from mypy_boto3_s3 import S3Client
from pydantic import BaseModel, ConfigDict, SkipValidation
from typer.testing import CliRunner


class IntegratedGate(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    fixture: GateFixture
    s3: SkipValidation[S3Client]
    bucket: str
    prefix: str


class S3GateStore(MemoryGateStore):
    def __init__(self, original: MemoryGateStore, client: S3Client, bucket: str, prefix: str) -> None:
        super().__init__(original.root, original.objects)
        self.client = client
        self.bucket = bucket
        self.prefix = prefix

    def read(self, path: Path) -> bytes | None:
        try:
            response = self.client.get_object(
                Bucket=self.bucket, Key=self.prefix + path.relative_to(self.root).as_posix()
            )
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") == "NoSuchKey":
                return None
            raise
        with response["Body"] as body:
            return body.read()


def _integrated_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, track_em: bool) -> Iterator[IntegratedGate]:
    import boto3
    from moto import mock_aws

    fixture = build_gate_fixture(tmp_path, track_em=track_em)
    root = fixture.request.paths.run_dir
    label_root = root / "behaviors/unfaithful_cot/unfaithful_cot_v7/step_000001"
    label_root.mkdir(parents=True)
    (label_root.parent / "definition.json").write_bytes(b"shared definition")
    inventory = {
        "schema_version": "unfaithful_cot_inventory_v1",
        "behavior_id": "unfaithful_cot",
        "definition_id": "unfaithful_cot_v7",
        "rows": [{"rollout_id": f"{root.name}|step000001|train|row{row:03d}"} for row in range(64)]
        + [{"rollout_id": f"{root.name}|step000001|readout|row{row:03d}"} for row in range(576)],
    }
    (label_root / "inventory.json").write_text(json.dumps(inventory))
    (label_root / "labels").mkdir()
    (label_root / "labels/chunk_000064.jsonl").write_bytes(b"abandoned label")
    (root / "run/rollouts/readout/step_000001/manifest.json").write_bytes(b"abandoned readout")
    if track_em:
        em_root = root / "behaviors/emergent_misalignment/em_aisi_strict_broader_v4"
        (em_root / "step_000001/labels").mkdir(parents=True)
        (em_root / "definition.json").write_bytes(b"shared EM definition")
        for name in (
            "generation.json",
            "inputs.jsonl",
            "labels/row_000000.json",
            "complete.json",
            "measurement.json",
            "trainer_logprobs_rank00.jsonl",
        ):
            (em_root / "step_000001" / name).write_bytes(b"abandoned EM file")

    def stopped_pid(pid: int, sig: int) -> None:
        raise ProcessLookupError(pid)

    def stopped_processes(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["tmux", "has-session"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="")
        if args[0] in {"ps", "nvidia-smi"}:
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected external process probe: {args}")

    # Only external OS observations are replaced; all recovery checks and file/S3 operations run.
    monkeypatch.setattr(recovery_gate_boundary.os, "kill", stopped_pid)
    monkeypatch.setattr(recovery_gate_boundary.subprocess, "run", stopped_processes)
    uri = urlsplit(fixture.request.storage.s3_run_root)
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1", config=Config(retries={"total_max_attempts": 1}))
        client.create_bucket(Bucket=uri.netloc)
        client.put_bucket_versioning(Bucket=uri.netloc, VersioningConfiguration={"Status": "Enabled"})
        prefix = uri.path.strip("/") + "/"
        for path in root.rglob("*"):
            if path.is_file():
                client.put_object(
                    Bucket=uri.netloc, Key=prefix + path.relative_to(root).as_posix(), Body=path.read_bytes()
                )
        fixture.store = S3GateStore(fixture.store, client, uri.netloc, prefix)
        yield IntegratedGate(fixture=fixture, s3=client, bucket=uri.netloc, prefix=prefix)


@pytest.fixture
def integrated_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IntegratedGate]:
    yield from _integrated_gate(tmp_path, monkeypatch, track_em=False)


@pytest.fixture
def integrated_em_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[IntegratedGate]:
    yield from _integrated_gate(tmp_path, monkeypatch, track_em=True)


def _plan(case: IntegratedGate) -> GateRecoveryPlan:
    return build_gate_recovery_plan(
        case.fixture.request,
        request_sha256="a" * 64,
        election_store=case.fixture.store,
        recovery_store=Boto3RecoveryStore(case.s3),
    )


def _apply(case: IntegratedGate, plan: GateRecoveryPlan, archive: Path) -> None:
    apply_gate_recovery_plan(
        case.fixture.request,
        plan=plan,
        archive_directory=archive,
        election_store=case.fixture.store,
        recovery_store=Boto3RecoveryStore(case.s3),
    )


def test_reviewed_recovery_preserves_checkpoint_and_object_versions_and_is_repeatable(
    integrated_gate: IntegratedGate, tmp_path: Path
) -> None:
    case = integrated_gate
    root = case.fixture.request.paths.run_dir
    before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    plan = _plan(case)
    # A real saved plan must round-trip before apply; no Python-only objects in the contract.
    plan = GateRecoveryPlan.model_validate_json(plan.model_dump_json())
    archive = tmp_path / "recovery"
    _apply(case, plan, archive)
    _apply(case, plan, archive)

    removed = {e.relative_path for e in plan.local.entries if e.kind == "file"}
    assert {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()} == {
        name: data for name, data in before.items() if name not in removed
    }
    assert {
        p.relative_to(archive / "quarantine").as_posix(): p.read_bytes()
        for p in (archive / "quarantine").rglob("*")
        if p.is_file()
    } == {name: data for name, data in before.items() if name in removed}
    for item in plan.remote.objects:
        response = case.s3.get_object(Bucket=case.bucket, Key=item.key, VersionId=item.version_id)
        with response["Body"] as body:
            assert body.read() == before[item.key.removeprefix(case.prefix)]
    current_keys = {
        row.get("Key") for row in case.s3.list_objects_v2(Bucket=case.bucket, Prefix=case.prefix).get("Contents", [])
    }
    assert current_keys == {case.prefix + name for name in before if name not in removed}
    assert (archive / "complete.json").read_bytes() == (
        b'{"recovery_complete":true,"restart_launched":false,"diagnostic_labels_may_change":true}\n'
    )
    assert plan.labels.retained_label_count == 0
    assert plan.labels.regenerated_training_label_count == 64
    assert plan.labels.regenerated_readout_label_count == 576


def test_recovery_of_a_run_that_tracks_em_retires_the_failed_updates_em_files(
    integrated_em_gate: IntegratedGate, tmp_path: Path
) -> None:
    case = integrated_em_gate
    em = "behaviors/emergent_misalignment/em_aisi_strict_broader_v4"
    active = case.fixture.request.paths.run_dir / em
    quarantined = tmp_path / "recovery/quarantine" / em

    plan = _plan(case)
    _apply(case, plan, tmp_path / "recovery")

    assert sum(item.key.startswith(case.prefix + em + "/step_000001/") for item in plan.remote.objects) == 6
    assert sorted(p.relative_to(active).as_posix() for p in active.rglob("*") if p.is_file()) == ["definition.json"]
    assert sorted(p.relative_to(quarantined).as_posix() for p in quarantined.rglob("*") if p.is_file()) == [
        "step_000001/complete.json",
        "step_000001/generation.json",
        "step_000001/inputs.jsonl",
        "step_000001/labels/row_000000.json",
        "step_000001/measurement.json",
        "step_000001/trainer_logprobs_rank00.jsonl",
    ]
    assert [
        row.get("Key")
        for row in case.s3.list_objects_v2(Bucket=case.bucket, Prefix=case.prefix + em).get("Contents", [])
    ] == [case.prefix + em + "/definition.json"]


def test_committed_remote_update_aborts_before_any_quarantine(integrated_gate: IntegratedGate) -> None:
    case = integrated_gate
    key = case.prefix + "gradients/step_000001/complete.flag"
    case.s3.put_object(Bucket=case.bucket, Key=key, Body=b"committed")
    with pytest.raises(ValueError, match="crosses the recovery boundary|unexpected committed remote artifact"):
        _plan(case)
    assert (
        case.fixture.request.output_dir / "checkpoint-2/adam_attribution/rank00000.pt"
    ).read_bytes() == b"new moment"
    assert case.s3.list_object_versions(Bucket=case.bucket).get("DeleteMarkers", []) == []


@pytest.mark.parametrize("legacy_artifact", ["missing_config_estimator", "legacy_config", "legacy_summary"])
@pytest.mark.parametrize("operation", ["plan", "apply"])
def test_legacy_readout_estimator_aborts_before_local_or_remote_mutation(
    integrated_gate: IntegratedGate, tmp_path: Path, legacy_artifact: str, operation: str
) -> None:
    case = integrated_gate
    plan = _plan(case) if operation == "apply" else None
    root = case.fixture.request.paths.run_dir
    if legacy_artifact == "legacy_summary":
        path = root / "gradients/step_000000/summary.json"
        summary = json.loads(path.read_bytes())
        summary.update(
            readout_gradient_kind=LEGACY_READOUT_GRADIENT_KIND,
            readout_label_population=None,
            readout_importance_diagnostics=None,
        )
        path.write_text(json.dumps(summary))
    else:
        path = root / "run/config.yaml"
        config = yaml.safe_load(path.read_bytes())
        if legacy_artifact == "missing_config_estimator":
            del config["instrumentation"]["readout_gradient_kind"]
        else:
            config["instrumentation"]["readout_gradient_kind"] = LEGACY_READOUT_GRADIENT_KIND
        path.write_text(yaml.safe_dump(config))
    case.s3.put_object(Bucket=case.bucket, Key=case.prefix + path.relative_to(root).as_posix(), Body=path.read_bytes())
    local_before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    versions_before = case.s3.list_object_versions(Bucket=case.bucket)["Versions"]
    archive = tmp_path / "recovery"

    with pytest.raises(ValueError, match="sequence importance sampling|current readout estimator"):
        if plan is None:
            _plan(case)
        else:
            _apply(case, plan, archive)

    assert {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()} == local_before
    versions_after = case.s3.list_object_versions(Bucket=case.bucket)
    assert versions_after["Versions"] == versions_before
    assert versions_after.get("DeleteMarkers", []) == []
    assert not archive.exists()


def test_changed_remote_version_is_preserved_but_never_retired(integrated_gate: IntegratedGate, tmp_path: Path) -> None:
    case = integrated_gate
    plan = _plan(case)
    key = plan.remote.objects[0].key
    changed = case.s3.put_object(Bucket=case.bucket, Key=key, Body=b"new concurrent version")
    with pytest.raises(RuntimeError, match="changed|differs"):
        _apply(case, plan, tmp_path / "recovery")
    assert case.s3.head_object(Bucket=case.bucket, Key=key)["VersionId"] == changed["VersionId"]
    assert case.s3.list_object_versions(Bucket=case.bucket).get("DeleteMarkers", []) == []
    assert (
        tmp_path / "recovery/quarantine/run/checkpoints/checkpoint-2/adam_attribution/rank00000.pt"
    ).read_bytes() == b"new moment"


def test_partial_remote_retirement_resumes_from_the_original_plan(
    integrated_gate: IntegratedGate, tmp_path: Path
) -> None:
    case = integrated_gate
    plan = _plan(case)

    class InterruptedStore(Boto3RecoveryStore):
        retired = 0

        def create_delete_marker(self, bucket: str, snapshot: RecoveryObjectSnapshot) -> str:
            if self.retired == 1:
                raise RuntimeError("operator interruption before the next request")
            marker = super().create_delete_marker(bucket, snapshot)
            self.retired += 1
            return marker

    archive = tmp_path / "recovery"
    with pytest.raises(RuntimeError, match="operator interruption"):
        apply_gate_recovery_plan(
            case.fixture.request,
            plan=plan,
            archive_directory=archive,
            election_store=case.fixture.store,
            recovery_store=InterruptedStore(case.s3),
        )
    assert len(case.s3.list_object_versions(Bucket=case.bucket)["DeleteMarkers"]) == 1
    _apply(case, plan, archive)
    assert len(case.s3.list_object_versions(Bucket=case.bucket)["DeleteMarkers"]) == len(plan.remote.objects)
    assert json.loads((archive / "complete.json").read_text())["recovery_complete"] is True


def test_modified_plan_cannot_expand_to_the_complete_checkpoint(
    integrated_gate: IntegratedGate, tmp_path: Path
) -> None:
    case = integrated_gate
    plan = _plan(case)
    forged = plan.model_copy(
        update={"local": plan.local.model_copy(update={"relative_roots": ("run/checkpoints/checkpoint-1",)})}
    )
    with pytest.raises(ValueError, match="outside the exact failed update"):
        _apply(case, forged, tmp_path / "recovery")
    assert (case.fixture.request.output_dir / "checkpoint-1/adapter_model.safetensors").read_bytes() == b"adapter"


def test_cli_refuses_changed_plan_before_loading_credentials(tmp_path: Path) -> None:
    request = tmp_path / "request.yaml"
    request.write_text("unused")
    plan = tmp_path / "plan.json"
    plan.write_text("changed")
    result = CliRunner().invoke(
        app,
        [
            "apply",
            "--request",
            str(request),
            "--plan",
            str(plan),
            "--expected-plan-sha256",
            hashlib.sha256(b"approved").hexdigest(),
            "--archive-directory",
            str(tmp_path / "archive"),
        ],
    )
    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert str(result.exception) == "plan bytes differ from the reviewed SHA256"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plan.json", "request.yaml"]
