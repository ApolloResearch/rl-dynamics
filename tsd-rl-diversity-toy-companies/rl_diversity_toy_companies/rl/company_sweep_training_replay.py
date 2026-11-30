"""Join retained initial TRAIN acquisition to a fresh execution state."""

# Runtime configuration imports are deferred because admission also consumes these records.
# pyright: reportImportCycles=false

import ast
import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
import yaml
from pydantic import Field

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.paths import RECORDED_PACKAGE_PATH, package_path_in_repo, repo_root
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    read_checkpoint_custody,
)
from rl_diversity_toy_companies.rl.company_sweep_cached_sampler import CachedRuntimeReceipt
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_numerics import prepare_training_forces
from rl_diversity_toy_companies.rl.company_sweep_runtime import (
    configuration_digest,
    isolated_request_seed,
    request_identity,
    rollout_rows,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_capture import (
    CachedSamplerPreflight,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_evidence import (
    SamplerEvidenceInputs,
    SamplerStoppingAudit,
    _audit_rollouts,
    _effective_settings,
    _json_payload,
    _rollout_config,
    _stop_tokens,
    _verify_bindings,
    _verify_cached_wires,
    _wire_requests,
    verified_evidence_path,
)
from rl_diversity_toy_companies.rl.dataset import (
    MultiEnvDatasetConfig,
    MultiEnvProblem,
    create_multi_env_datasets,
)
from rl_diversity_toy_companies.rl.eval import build_eval_request
from rl_diversity_toy_companies.rl.grpo import compute_advantages
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    _GeneratedRequestBatch,
)
from rl_diversity_toy_companies.rl.utils import sha256_file

if TYPE_CHECKING:
    from rl_diversity_toy_companies.rl.company_sweep_provenance import CampaignBindings
    from rl_diversity_toy_companies.rl.train import RLTrainConfig


class TrainingReplayManifest(SweepRecord):
    original_state: SweepState
    original_inputs: SamplerEvidenceInputs
    original_source_root: Path
    processed_training_requests: list[FileReceipt] = Field(min_length=1)


class ReplaySourceComparison(SweepRecord):
    original: FileReceipt
    execution: FileReceipt
    identical_definitions: list[str]
    separately_reviewed_definitions: list[str]


class TrainingReplayProof(SweepRecord):
    scope: Literal["initial_train_acquisition_only"] = "initial_train_acquisition_only"
    manifest: FileReceipt
    original_state: SweepState
    execution_state: SweepState
    original_runtime: FileReceipt
    execution_runtime: FileReceipt
    original_custody: FileReceipt
    execution_custody: FileReceipt
    source_comparisons: list[ReplaySourceComparison]
    training_row_sha256: dict[str, str]
    training_forces_sha256: list[str]
    stopping_audit: SamplerStoppingAudit
    historical_generation_seconds: float
    historical_grading_seconds: float
    timing_scope: Literal["original_training_acquisition_not_current_readout_or_prefix_cost"] = (
        "original_training_acquisition_not_current_readout_or_prefix_cost"
    )


class VerifiedTrainingReplay(SweepRecord):
    original_state: SweepState
    batch: RolloutBatchResult
    manifest: FileReceipt
    load_seconds: float
    proof: TrainingReplayProof


def training_replay_problems(config: "RLTrainConfig") -> list[MultiEnvProblem]:
    datasets = create_multi_env_datasets(
        MultiEnvDatasetConfig(
            split="train",
            batch_size=config.batch_size,
            epochs=config.epochs,
            seed=config.seed,
            companies=config.companies,
        ),
        eval_all_companies=config.eval_all_companies,
        eval_max_problems=config.eval_max_problems,
    )
    return datasets.train_dataset.get_batch(0)


def _receipt(path: Path) -> FileReceipt:
    return FileReceipt(path=str(path), sha256=sha256_file(path), size_bytes=path.stat().st_size)


def _verify_configuration(
    original: "RLTrainConfig", execution: "RLTrainConfig", *, original_root: Path, execution_root: Path
) -> None:
    previous, current = original.company_sweep, execution.company_sweep
    if previous is None or current is None:
        raise ValueError("TRAIN replay requires two explicit campaign configurations")
    if (
        previous.mode != "qualification"
        or current.mode != "qualification"
        or previous.sampler_backend != "transformers_cached_fp32_v1"
        or current.sampler_backend != previous.sampler_backend
        or original.resume_from is not None
        or execution.resume_from is not None
        or previous.qualification_training_replay is not None
        or previous.predecessor_custody is not None
        or current.predecessor_custody is not None
    ):
        raise ValueError("TRAIN replay requires fresh initial cached qualification loads, without chained replay")
    if (
        original.readout_config_path is None
        or execution.readout_config_path is None
        or original.readout_config_path.relative_to(original_root)
        != execution.readout_config_path.relative_to(execution_root)
    ):
        raise ValueError("TRAIN replay changed its source-relative common-panel locator")
    excluded = {"run_dir", "s3_base_path", "wandb_run_name", "company_sweep", "readout_config_path"}
    if original.model_dump(exclude=excluded) != execution.model_dump(exclude=excluded):
        raise ValueError("TRAIN replay changed its training, loader or sampling configuration")
    identity = {
        "run_id",
        "attempt_id",
        "source_sha256",
        "input_manifest",
        "input_manifest_sha256",
        "acquisition_receipt",
        "acquisition_receipt_sha256",
        "qualification_training_replay",
        "qualification_training_replay_sha256",
    }
    if previous.model_dump(exclude=identity) != current.model_dump(exclude=identity):
        raise ValueError("TRAIN replay changed its measurement or sampler law")


def _verify_sources(original_root: Path, execution_root: Path) -> list[ReplaySourceComparison]:
    identical = [
        "rl/company_sweep_cached_sampler.py",
        "rl/rollouts.py",
        "rl/company_sweep_runtime.py",
        "rl/company_sweep_prefix.py",
        "rl/grpo.py",
        "rl/company_sweep_sampler_capture.py",
        "rl/dataset.py",
        "rl/eval.py",
        "rl/company_sweep_numerics.py",
        "rl/company_sweep_contracts.py",
        "multi_env_common.py",
        "constants.py",
    ]
    seams = {
        "rl/train.py": {"TrainingArtifacts", "_train_grpo", "_collect_company_sweep_state"},
        "rl/company_sweep_sampler_evidence.py": {
            "SamplerEvidenceInputs",
            "SamplerSettingsEvidence",
            "_verify_bindings",
            "parse_sampler_settings",
        },
    }
    added = {
        "rl/train.py": {"load_training_configuration", "_prepare_training_replay"},
        "rl/company_sweep_sampler_evidence.py": set(),
    }
    result = []
    for suffix in [*identical, *seams]:
        old = _receipt(original_root / RECORDED_PACKAGE_PATH / suffix)
        new = _receipt(execution_root / package_path_in_repo() / suffix)
        names: list[str] = []
        if suffix in identical:
            if old.sha256 != new.sha256 or old.size_bytes != new.size_bytes:
                raise ValueError(f"TRAIN replay changed a sampling/accounting dependency: {suffix}")
        else:
            definitions = []
            for receipt in (old, new):
                definitions.append(
                    {
                        node.name: ast.dump(node, include_attributes=False)
                        for node in ast.parse(Path(receipt.path).read_text()).body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    }
                )
            before, after = definitions
            if after.keys() - before.keys() != added[suffix]:
                raise ValueError(f"TRAIN replay contains unexpected added source definitions: {suffix}")
            for name in before.keys() - seams[suffix]:
                if name not in after or before[name] != after[name]:
                    raise ValueError(f"TRAIN replay changed an unreviewed source definition: {suffix}:{name}")
                names.append(name)
        result.append(
            ReplaySourceComparison(
                original=old,
                execution=new,
                identical_definitions=sorted(names),
                separately_reviewed_definitions=sorted(seams[suffix] | added[suffix]) if suffix in seams else [],
            )
        )
    return result


def _verify_input_identity(original: "CampaignBindings", current: "CampaignBindings", original_root: Path) -> None:
    from rl_diversity_toy_companies.rl.company_sweep_config import InputManifest

    current_root = repo_root()
    documents = {item.source_path: item for item in current.documents}
    if len(documents) != len(current.documents):
        raise ValueError("TRAIN replay execution repeats a bound campaign document")
    for document in current.documents:
        if hashlib.sha256(document.text.encode()).hexdigest() != document.source_sha256:
            raise ValueError("TRAIN replay execution changed a bound campaign document")
    document = documents[str(current.options.input_manifest)]
    if (
        document.source_sha256 != current.options.input_manifest_sha256
        or InputManifest.model_validate(yaml.safe_load(document.text)) != current.input_manifest
    ):
        raise ValueError("TRAIN replay execution input manifest differs from its bound document")
    identities = []
    for bindings, root in ((original, original_root), (current, current_root)):
        identity = {}
        for entry in bindings.input_manifest.files:
            if entry.role == "source":
                continue
            path = entry.path.relative_to(root) if entry.path.is_relative_to(root) else entry.path
            key = f"{entry.role}/{path}"
            if key in identity:
                raise ValueError("TRAIN replay repeats an input identity")
            identity[key] = {"sha256": entry.sha256, "size_bytes": entry.size_bytes}
        identities.append(identity)
    if identities[0] != identities[1]:
        raise ValueError("TRAIN replay changed a base model, tokenizer, dataset, panel or historical input")
    sources = [item for item in current.input_manifest.files if item.role == "source"]
    relative = InputManifest(
        files=[
            item.model_copy(update={"path": item.path.relative_to(current_root)})
            for item in sorted(sources, key=lambda item: str(item.path))
        ]
    )
    if record_digest(relative) != current.options.source_sha256:
        raise ValueError("TRAIN replay execution source digest differs from its manifest")
    for item in sources:
        verified_evidence_path(FileReceipt(path=str(item.path), sha256=item.sha256, size_bytes=item.size_bytes))


def _verify_adapter_configuration(original: Path, current: Path) -> None:
    configurations = [json.loads(path.read_bytes()) for path in (original, current)]
    for configuration in configurations:
        targets = configuration["target_modules"]
        if (
            configuration["peft_type"] != "LORA"
            or not isinstance(targets, list)
            or not all(isinstance(target, str) for target in targets)
            or len(targets) != len(set(targets))
        ):
            raise ValueError("TRAIN replay requires a unique LoRA target_modules list")
        # PEFT loads this field as a set and saves its unsorted iteration order.
        configuration["target_modules"] = sorted(targets)
    if json.dumps(configurations[0], sort_keys=True) != json.dumps(configurations[1], sort_keys=True):
        raise ValueError("TRAIN replay adapter configuration changed beyond target_modules order")


def _verify_checkpoints(
    original_receipt: FileReceipt,
    current_receipt: FileReceipt,
    original_config: "RLTrainConfig",
    current_config: "RLTrainConfig",
    original_state: SweepState,
    current_state: SweepState,
) -> None:
    inventories = []
    roots = []
    for receipt, config, state in (
        (original_receipt, original_config, original_state),
        (current_receipt, current_config, current_state),
    ):
        path = verified_evidence_path(receipt)
        custody = read_checkpoint_custody(path)
        if custody.state != state:
            raise ValueError("TRAIN replay checkpoint belongs to a different state")
        root = (path.parent / custody.artifact_root_from_receipt).resolve()
        checkpoint = root / custody.checkpoint_root
        inventory = {
            Path(item.path).relative_to(custody.checkpoint_root).as_posix(): item for item in custody.checkpoint_files
        }
        if len(inventory) != len(custody.checkpoint_files):
            raise ValueError("TRAIN replay checkpoint repeats a file")
        metadata = json.loads((checkpoint / "trainer_state.json").read_bytes())
        if (
            metadata["step"] != 0
            or metadata["configuration_sha256"] != state.configuration_sha256
            or metadata["run_dir"] != str(config.run_dir)
            or metadata["checkpoint_path"] != config.checkpoint_path
            or metadata["base_model"] != config.base_model
        ):
            raise ValueError("TRAIN replay checkpoint metadata differs from its own original configuration")
        inventories.append(inventory)
        roots.append(checkpoint)
    old, new = inventories
    if old.keys() != new.keys():
        raise ValueError("TRAIN replay initial checkpoint payloads differ")
    for name in old:
        if name in {"trainer_state.json", "optimizer.pt", "rng.pt"}:
            continue
        if name == "adapter/adapter_config.json":
            _verify_adapter_configuration(roots[0] / name, roots[1] / name)
            continue
        if old[name].sha256 != new[name].sha256 or old[name].size_bytes != new[name].size_bytes:
            raise ValueError(f"TRAIN replay model/tokenizer checkpoint payload changed: {name}")
    for name in ("optimizer.pt", "rng.pt"):
        torch.testing.assert_close(
            torch.load(roots[0] / name, map_location="cpu", weights_only=True),
            torch.load(roots[1] / name, map_location="cpu", weights_only=True),
            rtol=0,
            atol=0,
            check_dtype=True,
            check_device=True,
        )
    metadata = [json.loads((root / "trainer_state.json").read_bytes()) for root in roots]
    for item in metadata:
        del item["run_dir"], item["configuration_sha256"]
    if metadata[0] != metadata[1]:
        raise ValueError("TRAIN replay changed initial trainer metadata beyond output/configuration identity")


def _verify_runtime(original_receipt: FileReceipt, current_receipt: FileReceipt, state: SweepState) -> None:
    runtimes = [
        CachedRuntimeReceipt.model_validate_json(verified_evidence_path(item).read_bytes())
        for item in (original_receipt, current_receipt)
    ]
    if runtimes[0].model_dump(exclude={"sources"}) != runtimes[1].model_dump(exclude={"sources"}):
        raise ValueError("TRAIN replay changed the cached runtime or numerical law")
    original, current = runtimes
    if original.parameter_sha256 != state.parameter_sha256 or original.sources.keys() != current.sources.keys():
        raise ValueError("TRAIN replay runtime differs from the measured parameters or package sources")
    for key, before in original.sources.items():
        after = current.sources[key]
        verified_evidence_path(before)
        verified_evidence_path(after)
        if before.sha256 != after.sha256 or before.size_bytes != after.size_bytes:
            raise ValueError(f"TRAIN replay changed a runtime package source: {key}")


def _verify_processed_requests(
    replay: TrainingReplayManifest, batch: RolloutBatchResult, config: "RLTrainConfig"
) -> None:
    if len(replay.processed_training_requests) != len(batch.groups):
        raise ValueError("TRAIN replay requires every original processed request in group order")
    rollout = _rollout_config(config, "train")
    for index, (receipt, group) in enumerate(zip(replay.processed_training_requests, batch.groups, strict=True)):
        saved = _json_payload(receipt)
        request = build_eval_request(group.problem)
        request_id = request_identity(request, index)
        expected_hash = hashlib.sha256(
            json.dumps(
                {
                    "request": request.model_dump(mode="json"),
                    "rollout_config": rollout.model_dump(mode="json"),
                    "num_completions": rollout.group_size,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if (
            saved.state != replay.original_state
            or saved.role != "train"
            or saved.request_id != request_id
            or saved.request_seed != isolated_request_seed(replay.original_state, "train", request_id)
            or saved.request_sha256 != expected_hash
        ):
            raise ValueError("TRAIN replay processed request changed original state, order, seed or law")
        generated = _GeneratedRequestBatch.model_validate(saved.payload)
        if (
            generated.prompt_tokens != group.prompt_tokens
            or generated.prompt_text != group.prompt_text
            or group.user_prompt != request.user_prompt
            or len(generated.samples) != len(group.samples)
        ):
            raise ValueError("TRAIN replay graded group changed its original prompt or draw count")
        for source, sample in zip(generated.samples, group.samples, strict=True):
            if (
                source.model_dump() != sample.model_dump(include=set(type(source).model_fields))
                or sample.prompt_text != group.prompt_text
                or sample.prompt_tokens != group.prompt_tokens
                or sample.company != group.problem.company
                or sample.problem_id != group.problem.id
                or sample.function_name != group.problem.function_name
            ):
                raise ValueError("TRAIN replay graded sample changed its processed acquisition")


def verify_training_replay(
    manifest: FileReceipt,
    *,
    execution_config: "RLTrainConfig",
    execution_state: SweepState,
    execution_runtime: FileReceipt,
    execution_custody: FileReceipt,
    expected_problems: list[MultiEnvProblem],
) -> VerifiedTrainingReplay:
    # Configuration/provenance depend on admission, which imports the sampler evidence parser.
    from rl_diversity_toy_companies.rl.company_sweep_provenance import (
        CampaignBindings,
        EnvironmentSnapshot,
    )
    from rl_diversity_toy_companies.rl.train import RLTrainConfig

    started = time.perf_counter()
    options = execution_config.company_sweep
    if (
        options is None
        or options.qualification_training_replay != Path(manifest.path)
        or options.qualification_training_replay_sha256 != manifest.sha256
    ):
        raise ValueError("TRAIN replay manifest differs from the executing configuration")
    replay = TrainingReplayManifest.model_validate_json(verified_evidence_path(manifest).read_bytes())
    original, inputs = replay.original_state, replay.original_inputs
    if (
        original.phase != "pre_update"
        or execution_state.phase != "pre_update"
        or original.step != 0
        or execution_state.step != 0
        or original.parameter_sha256 != execution_state.parameter_sha256
        or original.run_id == execution_state.run_id
        or inputs.training_replay is not None
        or inputs.train_rollouts is None
        or inputs.live_server is not None
        or inputs.server_stdout is not None
    ):
        raise ValueError("TRAIN replay requires distinct fresh initial runs at identical measured parameters")
    config = RLTrainConfig.model_validate(load_yaml(verified_evidence_path(inputs.configuration)))
    if (
        configuration_digest(execution_config) != execution_state.configuration_sha256
        or options.source_sha256 != execution_state.source_sha256
        or options.run_id != execution_state.run_id
        or options.attempt_id != execution_state.attempt_id
    ):
        raise ValueError("TRAIN replay execution state differs from its effective configuration")
    preflight = CachedSamplerPreflight.model_validate_json(verified_evidence_path(inputs.preflight).read_bytes())
    bindings = _verify_bindings(
        inputs, original, config, preflight, original_training_source_root=replay.original_source_root
    )
    current_bindings = CampaignBindings.model_validate_json(
        (execution_config.run_dir / "company_sweep_inputs/campaign_bindings.yaml").read_bytes()
    )
    if current_bindings.options != options:
        raise ValueError("TRAIN replay execution campaign bindings differ from configuration")
    # Manifest paths retain their original logical source root even in an explicit source restore.
    rollout_suffix = (RECORDED_PACKAGE_PATH / "rl/rollouts.py").as_posix()
    logical_sources = [item for item in preflight.source if item.path.endswith(rollout_suffix)]
    logical_root = Path(logical_sources[0].path.removesuffix(rollout_suffix))
    _verify_configuration(config, execution_config, original_root=logical_root, execution_root=repo_root())
    _verify_input_identity(bindings, current_bindings, logical_root)
    comparisons = _verify_sources(replay.original_source_root, repo_root())
    _verify_checkpoints(
        inputs.checkpoint_custody, execution_custody, config, execution_config, original, execution_state
    )
    _verify_runtime(preflight.runtime, execution_runtime, execution_state)
    original_environment = EnvironmentSnapshot.model_validate_json(
        verified_evidence_path(inputs.environment).read_bytes()
    )
    current_environment = EnvironmentSnapshot.model_validate_json(
        (execution_config.run_dir / "company_sweep_inputs/environment.yaml").read_bytes()
    )
    if original_environment != current_environment:
        raise ValueError("TRAIN replay changed its observed execution environment")
    if _effective_settings(preflight, config, "train") != _effective_settings(preflight, execution_config, "train"):
        raise ValueError("TRAIN replay changed effective sampling settings")
    stopping = _stop_tokens(inputs, preflight, bindings)
    wires = _wire_requests(inputs, original)
    _verify_cached_wires(wires, preflight, original, stopping)
    saved = _json_payload(inputs.train_rollouts)
    batch = RolloutBatchResult.model_validate(saved.payload)
    if [group.problem for group in batch.groups] != expected_problems or expected_problems != training_replay_problems(
        config
    ):
        raise ValueError("TRAIN replay changed the original ordered step-zero problem batch")
    _verify_processed_requests(replay, batch, config)
    advantages = compute_advantages([group.rewards for group in batch.groups])
    rows = rollout_rows(
        batch, advantages, original, "train", _rollout_config(config, "train"), require_measurement_completion=True
    )
    forces = prepare_training_forces(rows)
    audit = _audit_rollouts(
        saved=saved,
        batch=batch,
        role="train",
        state=original,
        config=config,
        controls=rows,
        stopping=stopping,
        wires=wires,
    )
    if set(wires) != {f"train/{request.request_id}" for request in audit.requests}:
        raise ValueError("TRAIN replay wire bank contains missing, repeated or non-training requests")
    if audit.unresolved_rows:
        raise ValueError("TRAIN replay cannot consume rows with unresolved original stopping or token masks")
    proof = TrainingReplayProof(
        manifest=manifest,
        original_state=original,
        execution_state=execution_state,
        original_runtime=preflight.runtime,
        execution_runtime=execution_runtime,
        original_custody=inputs.checkpoint_custody,
        execution_custody=execution_custody,
        source_comparisons=comparisons,
        training_row_sha256={row.row_id: record_digest(row) for row in rows},
        training_forces_sha256=[record_digest(force) for force in forces],
        stopping_audit=audit,
        historical_generation_seconds=batch.generation_seconds,
        historical_grading_seconds=batch.grading_seconds,
    )
    return VerifiedTrainingReplay(
        original_state=original, batch=batch, manifest=manifest, load_seconds=time.perf_counter() - started, proof=proof
    )
