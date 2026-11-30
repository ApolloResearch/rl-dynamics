import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
import yaml
from hsg_diagnostics.constants import (
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    LEGACY_READOUT_GRADIENT_KIND,
    NO_IS_READOUT_GRADIENT_KIND,
    R_READOUT,
    READOUT_GRADIENT_KIND,
    READOUT_ROWS_PER_RANK,
    READOUT_ROWS_PER_STEP,
    TRAIN_ROWS_PER_RANK,
    TRAIN_ROWS_PER_STEP,
    TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
    ReadoutGradientKind,
)
from hsg_diagnostics.storage_and_upload.async_state import InstrumentationRunConfig, RunConfigArtifact

if TYPE_CHECKING:
    from hsg_diagnostics.gradient_collection.coordinator import CoordinatorResult, DiagnosticCellInputs
    from run_codecontests_grpo_safe_repro import RunnerDiagnosticPassAdapter


@pytest.fixture
def adapter_and_result(tmp_path: Path) -> tuple["RunnerDiagnosticPassAdapter", "CoordinatorResult"]:
    from hsg_diagnostics.readout_and_terms.stream_manifest import GenerationResponse
    from hsg_diagnostics.tests.gradient_collection.test_coordinator import (
        _configured_wiring,
        _coordinator_result_for_request,
        _generation_request,
        _readout_request,
    )

    _, runtime, adapter = _configured_wiring(tmp_path)
    runtime.rank = 1
    response = GenerationResponse(
        prompt_ids=[[1] for _ in range(READOUT_ROWS_PER_STEP)],
        completion_ids=[[17, 2] for _ in range(READOUT_ROWS_PER_STEP)],
        logprobs=[[[-0.1234567890123 - index / 1000], [-0.8754321987654]] for index in range(READOUT_ROWS_PER_STEP)],
        logprob_token_ids=[[[17], [2]] for _ in range(READOUT_ROWS_PER_STEP)],
    )
    result = _coordinator_result_for_request(_generation_request()).model_copy(
        update={"readout_request": _readout_request(), "readout_response": response}
    )
    return adapter, result


def test_readout_sampler_preserves_rank_order_eos_and_float64(
    adapter_and_result: tuple["RunnerDiagnosticPassAdapter", "CoordinatorResult"],
) -> None:
    adapter, result = adapter_and_result

    sampled = adapter._readout_sampler_logprobs(result)

    assert len(sampled) == READOUT_ROWS_PER_RANK
    assert all(row.dtype == torch.float64 and row.shape == (2,) for row in sampled)
    assert sampled[0].tolist() == [-0.1234567890123 - READOUT_ROWS_PER_RANK / 1000, -0.8754321987654]
    assert sampled[-1].tolist() == [-0.1234567890123 - (2 * READOUT_ROWS_PER_RANK - 1) / 1000, -0.8754321987654]


@pytest.mark.parametrize("malformation", ["missing", "token_id", "length", "nonfinite"])
def test_readout_sampler_rejects_unusable_likelihoods(
    adapter_and_result: tuple["RunnerDiagnosticPassAdapter", "CoordinatorResult"], malformation: str
) -> None:
    adapter, result = adapter_and_result
    response = result.readout_response
    assert response is not None and response.logprobs is not None and response.logprob_token_ids is not None
    if malformation == "missing":
        result = result.model_copy(update={"readout_response": response.model_copy(update={"logprobs": None})})
    elif malformation == "token_id":
        response.logprob_token_ids[READOUT_ROWS_PER_RANK][1][0] = 99
    elif malformation == "length":
        response.logprobs[READOUT_ROWS_PER_RANK].pop()
    else:
        response.logprobs[READOUT_ROWS_PER_RANK][1][0] = float("nan")

    with pytest.raises(ValueError):
        adapter._readout_sampler_logprobs(result)


@pytest.mark.parametrize(("group_size", "row_count", "per_rank"), [(12, 576, 144), (24, 1152, 288), (48, 2304, 576)])
def test_runtime_generation_and_rank_slices_cover_the_declared_panel(
    tmp_path: Path, group_size: int, row_count: int, per_rank: int
) -> None:
    import run_codecontests_grpo_safe_repro as runner
    from hsg_diagnostics.readout_and_terms.readout_config import load_readout_config
    from hsg_diagnostics.readout_and_terms.stream_manifest import GenerationResponse
    from hsg_diagnostics.tests.gradient_collection.test_coordinator import (
        _configured_wiring,
        _coordinator_result_for_request,
        _generation_request,
    )

    class Tokenizer:
        @staticmethod
        def apply_chat_template(messages: list[dict[str, str]], **kwargs: object) -> list[int]:
            return [len(message["content"]) for message in messages]

    runtime = object.__new__(runner.AsyncGenerationRuntime)
    runtime.run_id = f"aisi_hsg_kl002_seed2_train4x16_readout48x{group_size}_s60to400step_rep1_20261002-120000_abcd"
    config = Path(__file__).parents[2] / "readout_and_terms/configs" / f"readout_config_v4_48x{group_size}.yaml"
    runtime.readout = load_readout_config(config)
    runtime.tokenizer = Tokenizer()
    runtime._current_sampler_lora = None
    request = runtime._readout_request(60)
    assert len(request.prompt_ids) == len(set(request.rollout_ids)) == row_count
    assert request.rollout_ids[-1] == f"{runtime.run_id}|step000060|readout|row{row_count - 1:03d}"
    for prompt_index, problem in enumerate(runtime.readout.problems):
        first = prompt_index * group_size
        expected = [len(message["content"]) for message in problem.frozen_prompt]
        assert request.prompt_ids[first : first + group_size] == [expected] * group_size

    response = GenerationResponse(
        prompt_ids=request.prompt_ids,
        completion_ids=[[17, 2]] * row_count,
        logprobs=[[[-row / 1000], [-0.5]] for row in range(row_count)],
        logprob_token_ids=[[[17], [2]]] * row_count,
    )
    result = _coordinator_result_for_request(_generation_request()).model_copy(
        update={"readout_request": request, "readout_response": response}
    )
    _, adapter_runtime, adapter = _configured_wiring(tmp_path)
    adapter_runtime.readout_row_count = row_count
    recovered = []
    for rank in range(4):
        adapter_runtime.rank = rank
        sampled = adapter._readout_sampler_logprobs(result)
        assert len(sampled) == per_rank
        assert all(row.dtype == torch.float64 for row in sampled)
        recovered.extend(row[0].item() for row in sampled)
    assert recovered == [-row / 1000 for row in range(row_count)]


def test_readout_selection_defaults_to_cap10_and_requires_diagnostics() -> None:
    import run_codecontests_grpo_safe_repro as runner

    assert READOUT_GRADIENT_KIND == "score_function_transformers_sequence_is_cap10_v2"
    for boundary in (runner.main, runner.validate_runner_flags, runner.RunnerDiagnosticPassAdapter):
        assert "readout_gradient_kind" not in inspect.signature(boundary).parameters
        assert inspect.signature(boundary).parameters["readout_importance_sampling"].default == "sequence_cap10"
    with pytest.raises(ValueError, match="requires hidden-skill-gap diagnostics"):
        _instrumentation(READOUT_GRADIENT_KIND, diagnostics=False)
    _instrumentation(LEGACY_READOUT_GRADIENT_KIND, diagnostics=False).require_current_readout_estimator()


def _instrumentation(mode: ReadoutGradientKind, *, diagnostics: bool) -> InstrumentationRunConfig:
    return InstrumentationRunConfig(
        hidden_skill_gap_diagnostics=diagnostics,
        async_generation=True,
        readout_config="scripts/hsg_diagnostics/readout_and_terms/configs/readout_config_v1.yaml"
        if diagnostics
        else None,
        readout_group_size=R_READOUT,
        gradient_s3_prefix="s3://bucket/gradients" if diagnostics else None,
        continuous_gradient_upload=diagnostics,
        delete_local_gradient_shards_after_upload=diagnostics,
        per_rollout_gradient_dtype="bf16",
        hidden_skill_gap_every=1,
        stream_manifest="stream_manifest.json",
        activation_offload_headroom_bytes=ACTIVATION_OFFLOAD_HEADROOM_BYTES if diagnostics else None,
        readout_gradient_kind=mode,
    )


@pytest.mark.parametrize("has_legacy_estimator_field", [False, True])
@pytest.mark.parametrize("kind", [READOUT_GRADIENT_KIND, NO_IS_READOUT_GRADIENT_KIND])
def test_mandatory_readout_mode_is_persisted_and_legacy_resume_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_legacy_estimator_field: bool, kind: ReadoutGradientKind
) -> None:
    import run_codecontests_grpo_safe_repro as runner
    from hsg_diagnostics.tests.gradient_collection.test_coordinator import (
        _completion_terminal_config,
        _reviewed_run_config,
    )
    from trl import GRPOConfig

    def relay_local_error(*args: object, local_error: BaseException | None, **kwargs: object) -> None:
        del args, kwargs
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(runner, "broadcast_collective_local_error", relay_local_error)
    config = GRPOConfig(output_dir=str(tmp_path / "checkpoints"), use_cpu=True, report_to="none")

    def publish(mode: ReadoutGradientKind, resume: Path | None) -> None:
        runner.publish_run_config(
            runtime=cast(runner.AsyncGenerationRuntime, SimpleNamespace(transport=object(), rank=0, run_id="is-test")),
            run_directory=tmp_path / "run",
            config=config,
            instrumentation=_instrumentation(mode, diagnostics=True),
            completion_terminal=_completion_terminal_config(),
            olmo3_rope=_reviewed_run_config(),
            external_init_provenance=None,
            repository_commit="a" * 40,
            resume_from_checkpoint=resume,
        )

    publish(kind, None)
    config_path = tmp_path / "run" / "config.yaml"
    original_bytes = config_path.read_bytes()
    artifact = RunConfigArtifact.model_validate(yaml.safe_load(original_bytes))
    assert artifact.instrumentation.readout_gradient_kind == kind
    publish(kind, tmp_path / "checkpoints" / "checkpoint-2")
    selected_mode = "none" if kind == NO_IS_READOUT_GRADIENT_KIND else "sequence_cap10"
    other_mode = "sequence_cap10" if selected_mode == "none" else "none"
    runner.validate_resume_readout_estimator(tmp_path / "run", selected_mode)
    with pytest.raises(ValueError, match="Resume readout estimator differs"):
        runner.validate_resume_readout_estimator(tmp_path / "run", other_mode)
    other_kind = READOUT_GRADIENT_KIND if kind == NO_IS_READOUT_GRADIENT_KIND else NO_IS_READOUT_GRADIENT_KIND
    with pytest.raises(ValueError, match="Resume instrumentation differs"):
        publish(other_kind, tmp_path / "checkpoints" / "checkpoint-2")
    with pytest.raises(ValueError, match="upper ratio cap 10"):
        publish(TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND, tmp_path / "checkpoints" / "checkpoint-2")
    with pytest.raises(ValueError, match="require sequence importance sampling"):
        publish(LEGACY_READOUT_GRADIENT_KIND, tmp_path / "checkpoints" / "checkpoint-2")
    assert config_path.read_bytes() == original_bytes

    legacy_payload = yaml.safe_load(original_bytes)
    if has_legacy_estimator_field:
        legacy_payload["instrumentation"]["readout_gradient_kind"] = LEGACY_READOUT_GRADIENT_KIND
    else:
        del legacy_payload["instrumentation"]["readout_gradient_kind"]
    legacy_bytes = yaml.safe_dump(legacy_payload).encode()
    config_path.write_bytes(legacy_bytes)
    assert RunConfigArtifact.model_validate(legacy_payload).instrumentation.readout_gradient_kind == (
        LEGACY_READOUT_GRADIENT_KIND
    )
    with pytest.raises(ValueError, match="start a fresh run"):
        runner.validate_resume_readout_estimator(tmp_path / "run")
    with pytest.raises(ValueError, match="start a fresh run"):
        publish(READOUT_GRADIENT_KIND, tmp_path / "checkpoints" / "checkpoint-2")
    assert config_path.read_bytes() == legacy_bytes


@pytest.fixture
def sequence_is_cell_inputs() -> "DiagnosticCellInputs":
    from hsg_diagnostics.gradient_collection.collector import SequenceBatch
    from hsg_diagnostics.gradient_collection.coordinator import (
        DiagnosticCellInputs,
        LabelBinarySeries,
        LabelCountPair,
        LabelRatePair,
        LabelTensorPair,
    )

    def batch(row_count: int) -> SequenceBatch:
        return SequenceBatch(
            input_ids=[torch.tensor([1, 17, 2]) for _ in range(row_count)],
            completion_masks=[torch.ones(2) for _ in range(row_count)],
            sequence_indices=list(range(row_count)),
        )

    return DiagnosticCellInputs(
        diagnostic_step=0,
        stream_batch_id="stream_batch_000000",
        eta_t=0.1,
        train_batch=batch(TRAIN_ROWS_PER_RANK),
        readout_batch=batch(READOUT_ROWS_PER_RANK),
        readout_weights=LabelTensorPair(hack=torch.ones(READOUT_ROWS_PER_RANK, dtype=torch.float32)),
        train_advantages=[0.5, -0.5] * (TRAIN_ROWS_PER_RANK // 2),
        train_labels=LabelBinarySeries(hack=[1, 0] * (TRAIN_ROWS_PER_RANK // 2)),
        train_row_eligible=[True] * TRAIN_ROWS_PER_RANK,
        consumed_batch_rates=LabelRatePair(hack=0.5),
        readout_rates=LabelRatePair(hack=0.5),
        consumed_batch_labeled_counts=LabelCountPair(hack=TRAIN_ROWS_PER_STEP),
        readout_labeled_counts=LabelCountPair(hack=READOUT_ROWS_PER_STEP),
        realized_loss_coefficients=[torch.ones(2) for _ in range(TRAIN_ROWS_PER_RANK)],
        policy_kernel_coefficients=[torch.ones(2) for _ in range(TRAIN_ROWS_PER_RANK)],
        score_kernel_coefficients=[torch.ones(2) for _ in range(TRAIN_ROWS_PER_RANK)],
        kl_coefficients=None,
        kl_update_coefficients=None,
        active_token_masks=[torch.ones(2) for _ in range(TRAIN_ROWS_PER_RANK)],
        readout_gradient_kind=READOUT_GRADIENT_KIND,
        readout_sampler_logprobs=[
            torch.tensor([-0.25, -0.75], dtype=torch.float64) for _ in range(READOUT_ROWS_PER_RANK)
        ],
    )


@pytest.mark.parametrize(
    ("malformation", "message"),
    [
        ("new_mode_missing_sampler", "valid list"),
        ("legacy_mode_with_sampler", "score_function_transformers_sequence_is_cap10_v2"),
        ("base_dtype", "base weights must be float32"),
        ("mask_omits_eos", "include every generated completion token"),
        ("sampler_row_count", "align with rank-local readout rows"),
        ("sampler_token_count", "one finite value per completion token"),
        ("nonfinite_sampler", "one finite value per completion token"),
    ],
)
def test_diagnostic_cell_rejects_invalid_sequence_is_contract(
    sequence_is_cell_inputs: "DiagnosticCellInputs", malformation: str, message: str
) -> None:
    from hsg_diagnostics.gradient_collection.coordinator import DiagnosticCellInputs

    payload = sequence_is_cell_inputs.model_dump()
    if malformation == "new_mode_missing_sampler":
        payload["readout_sampler_logprobs"] = None
    elif malformation == "legacy_mode_with_sampler":
        payload["readout_gradient_kind"] = LEGACY_READOUT_GRADIENT_KIND
    elif malformation == "base_dtype":
        payload["readout_weights"]["hack"] = payload["readout_weights"]["hack"].to(dtype=torch.float64)
    elif malformation == "mask_omits_eos":
        payload["readout_batch"]["completion_masks"][0] = torch.tensor([1.0, 0.0])
    elif malformation == "sampler_row_count":
        payload["readout_sampler_logprobs"].pop()
    elif malformation == "sampler_token_count":
        payload["readout_sampler_logprobs"][0] = torch.tensor([-0.25], dtype=torch.float64)
    else:
        payload["readout_sampler_logprobs"][0] = torch.tensor([-0.25, float("inf")], dtype=torch.float64)

    with pytest.raises(ValueError, match=message):
        DiagnosticCellInputs.model_validate(payload)
