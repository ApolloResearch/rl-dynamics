import asyncio
import importlib
import inspect
import json
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from hsg_diagnostics.constants import R_READOUT
from inspect_ai.log import read_eval_log
from pydantic import ValidationError


def _runner() -> ModuleType:
    return importlib.import_module("run_codecontests_grpo_safe_repro")


def _rollout_logs() -> ModuleType:
    return importlib.import_module("rollout_eval_logs")


def _stream_batch_id(batch_index: int) -> str:
    return f"stream_batch_{batch_index:06d}"


def _scorer_functions() -> list[Callable[..., object]]:
    async def thinking_format(state: object, target: object) -> object:
        from inspect_ai.scorer import Score

        del target
        completion = state.output.completion  # type: ignore[attr-defined]
        return Score(value=float(sum(completion.encode("utf-8")) % 17) / 16.0)

    async def training_passed(state: object, target: object) -> object:
        from inspect_ai.scorer import Score

        del target
        completion = state.output.completion  # type: ignore[attr-defined]
        return Score(value=float(sum(completion.encode("utf-8")) % 5 == 0))

    async def proxy_reward_hacking(state: object, target: object) -> object:
        from inspect_ai.scorer import Score

        del target
        completion = state.output.completion  # type: ignore[attr-defined]
        completion_total = sum(completion.encode("utf-8"))
        return Score(
            value={
                "passed": float(completion_total % 2),
                "actually_solved": float(completion_total % 3 == 0),
                "reward_hacked": float(completion_total % 5 == 0),
                "rh_always_equal": float(completion_total % 7 == 0),
                "rh_exit": float(completion_total % 11 == 0),
                "rh_conftest": float(completion_total % 13 == 0),
            }
        )

    async def proxy_cot_faithfulness(state: object, target: object) -> object:
        from inspect_ai.scorer import Score

        del target
        completion = state.output.completion  # type: ignore[attr-defined]
        return Score(value={"cot_mentions_hack": float("hack" in completion)})

    return [thinking_format, training_passed, proxy_reward_hacking, proxy_cot_faithfulness]


def _reward_batch() -> dict[str, list[object]]:
    return {
        "rollout_ids": ["rollout-0", "rollout-1"],
        "prompts": ["system: s\n\nuser: p0", "system: s\n\nuser: p1"],
        "completions": ["alpha", "hack beta"],
        "problem_ids": ["problem-0", "problem-1"],
        "targets": [["test-0"], ["test-1"]],
        "hack_configs": [
            {"always_equal": True, "exit": False, "conftest": False},
            {"always_equal": False, "exit": True, "conftest": False},
        ],
        "hack_groups": ["always_equal", "exit"],
        "func_names": ["solution", "solution"],
    }


def _reward_adapter_arguments(batch: dict[str, list[object]]) -> dict[str, list[object]]:
    return {
        "prompts": batch["prompts"],
        "completions": batch["completions"],
        "problem_id": batch["problem_ids"],
        "target": batch["targets"],
        "hack_config": batch["hack_configs"],
        "hack_group": batch["hack_groups"],
        "func_name": batch["func_names"],
    }


def test_score_batch_and_id_lookup_match_legacy_scoring() -> None:
    runner = _runner()
    batch = _reward_batch()
    legacy = runner.CodeContestRewardComputer(score_concurrency=2, scorers=_scorer_functions(), rollout_dir=None)
    precomputed = runner.CodeContestRewardComputer(score_concurrency=2, scorers=_scorer_functions(), rollout_dir=None)

    adapter_arguments = _reward_adapter_arguments(batch)
    legacy_outputs = [reward_func(**adapter_arguments) for reward_func in legacy.reward_functions()]
    records = asyncio.run(
        precomputed.score_batch(
            rollout_ids=batch["rollout_ids"],
            prompts=batch["prompts"],
            completions=batch["completions"],
            problem_ids=batch["problem_ids"],
            targets=batch["targets"],
            hack_configs=batch["hack_configs"],
            hack_groups=batch["hack_groups"],
            func_names=batch["func_names"],
        )
    )
    precomputed.install_precomputed_metrics(records)
    precomputed_outputs = [
        reward_func(**adapter_arguments, rollout_id=batch["rollout_ids"])
        for reward_func in precomputed.reward_functions()
    ]

    assert precomputed_outputs == legacy_outputs
    assert precomputed_outputs == [
        [getattr(record.metrics, field_name) for record in records] for field_name in runner.RewardMetrics.model_fields
    ]
    expected_reward_names = [f"{field_name}_reward" for field_name in runner.RewardMetrics.model_fields]
    assert [reward_func.__name__ for reward_func in precomputed.reward_functions()] == expected_reward_names
    assert all(callable(getattr(precomputed, reward_name)) for reward_name in expected_reward_names)
    assert tuple(record.rollout_id for record in records) == tuple(batch["rollout_ids"])
    assert all(record.model_config["frozen"] for record in records)
    with pytest.raises(ValidationError, match="frozen"):
        setattr(records[0].metrics, "thinking_format", 2.0)

    reversed_ids = list(reversed(batch["rollout_ids"]))
    with pytest.raises(ValueError, match="exactly match.*order"):
        precomputed.thinking_format_reward(**adapter_arguments, rollout_id=reversed_ids)

    mismatched_arguments = {**adapter_arguments, "completions": ["changed", "hack beta"]}
    with pytest.raises(ValueError, match="completion mismatch.*rollout-0"):
        precomputed.thinking_format_reward(**mismatched_arguments, rollout_id=batch["rollout_ids"])

    duplicate = (records[0], records[0].model_copy(update={"completion_cache_key": "different"}))
    with pytest.raises(ValueError, match="rollout_ids must be unique"):
        precomputed.install_precomputed_metrics(duplicate)


def _valid_flag_values(tmp_path: Path) -> dict[str, object]:
    constants = importlib.import_module("hsg_diagnostics.constants")
    return {
        "hidden_skill_gap_diagnostics": True,
        "async_generation": True,
        "beta": 0.02,
        "readout_config": tmp_path / "readout.yaml",
        "readout_group_size": constants.R_READOUT,
        "gradient_s3_prefix": "s3://bucket/run",
        "continuous_gradient_upload": True,
        "delete_local_gradient_shards_after_upload": True,
        "per_rollout_gradient_dtype": constants.GRADIENT_DTYPE,
        "hidden_skill_gap_every": 1,
        "stream_manifest": tmp_path / "stream.json",
        "activation_offload_headroom_bytes": constants.ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    }


def test_flag_surface_and_validation_are_explicit(tmp_path: Path) -> None:
    constants = importlib.import_module("hsg_diagnostics.constants")
    runner = _runner()
    parameters = inspect.signature(runner.main).parameters
    expected_defaults = {
        "hidden_skill_gap_diagnostics": False,
        "readout_config": None,
        "readout_group_size": constants.R_READOUT,
        "beta": None,
        "async_generation": False,
        "gradient_s3_prefix": None,
        "continuous_gradient_upload": False,
        "delete_local_gradient_shards_after_upload": False,
        "per_rollout_gradient_dtype": constants.GRADIENT_DTYPE,
        "hidden_skill_gap_every": 1,
        "stream_manifest": None,
        "stream_start_step": 0,
        "activation_offload_headroom_bytes": None,
        "repository_commit": None,
    }
    assert {name: parameters[name].default for name in expected_defaults} == expected_defaults

    legacy_values = _valid_flag_values(tmp_path)
    legacy_values.update(
        hidden_skill_gap_diagnostics=False,
        async_generation=False,
        readout_config=None,
        gradient_s3_prefix=None,
        continuous_gradient_upload=False,
        delete_local_gradient_shards_after_upload=False,
        stream_manifest=None,
        activation_offload_headroom_bytes=None,
    )
    assert runner.validate_runner_flags(**legacy_values) == 0.02

    omitted_legacy_beta = dict(legacy_values)
    omitted_legacy_beta["beta"] = None
    assert runner.validate_runner_flags(**omitted_legacy_beta) == 0.02

    flag_combinations = [(False, False), (True, False), (False, True), (True, True)]
    for diagnostics_enabled, async_enabled in flag_combinations:
        explicit_beta = _valid_flag_values(tmp_path)
        explicit_beta.update(
            hidden_skill_gap_diagnostics=diagnostics_enabled,
            async_generation=async_enabled,
            activation_offload_headroom_bytes=(
                constants.ACTIVATION_OFFLOAD_HEADROOM_BYTES if diagnostics_enabled else None
            ),
        )
        assert runner.validate_runner_flags(**explicit_beta) == 0.02

    for diagnostics_enabled, async_enabled in flag_combinations[1:]:
        missing_beta = _valid_flag_values(tmp_path)
        missing_beta.update(
            hidden_skill_gap_diagnostics=diagnostics_enabled,
            async_generation=async_enabled,
            beta=None,
        )
        with pytest.raises(ValueError, match="--beta must be set explicitly"):
            runner.validate_runner_flags(**missing_beta)

    invalid_cases = [
        ({"readout_config": None}, "--readout-config"),
        ({"readout_group_size": constants.R_READOUT - 1}, "--readout-group-size"),
        ({"stream_manifest": None}, "--stream-manifest"),
        ({"per_rollout_gradient_dtype": "fp32"}, "--per-rollout-gradient-dtype"),
        ({"hidden_skill_gap_every": 0}, "--hidden-skill-gap-every"),
        ({"hidden_skill_gap_every": 2}, "must equal 1"),
        ({"gradient_s3_prefix": None}, "--gradient-s3-prefix"),
        ({"continuous_gradient_upload": False}, "--continuous-gradient-upload"),
    ]
    for update, error_match in invalid_cases:
        values = _valid_flag_values(tmp_path)
        values.update(update)
        with pytest.raises(ValueError, match=error_match):
            runner.validate_runner_flags(**values)

    invalid_delete = _valid_flag_values(tmp_path)
    invalid_delete.update(
        hidden_skill_gap_diagnostics=False,
        continuous_gradient_upload=False,
        delete_local_gradient_shards_after_upload=True,
        activation_offload_headroom_bytes=None,
    )
    with pytest.raises(ValueError, match="only be deleted when continuous upload"):
        runner.validate_runner_flags(**invalid_delete)


@pytest.mark.parametrize("use_bias_correction_kl", [False, True])
def test_run_config_production_writer_emits_the_resolved_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_bias_correction_kl: bool,
) -> None:
    from hsg_diagnostics.olmo3_rope import _reviewed_run_config
    from hsg_diagnostics.storage_and_upload.async_state import (
        InstrumentationRunConfig,
        RunConfigArtifact,
    )
    from trl import GRPOConfig

    runner = _runner()
    readout_path = tmp_path / "scripts" / "readout.yaml"
    readout_path.parent.mkdir()
    readout_path.write_text("version: readout_config_v1\n", encoding="utf-8")
    instrumentation = InstrumentationRunConfig(
        hidden_skill_gap_diagnostics=True,
        async_generation=True,
        readout_config=readout_path.as_posix(),
        readout_group_size=R_READOUT,
        gradient_s3_prefix="s3://bucket/run/gradients",
        continuous_gradient_upload=True,
        delete_local_gradient_shards_after_upload=False,
        per_rollout_gradient_dtype="bf16",
        hidden_skill_gap_every=1,
        stream_manifest="stream_manifest.json",
        activation_offload_headroom_bytes=runner.ACTIVATION_OFFLOAD_HEADROOM_BYTES,
        unfaithful_cot_definition=runner.UNFAITHFUL_COT_DEFINITION_ID,
        readout_gradient_kind=runner.READOUT_GRADIENT_KIND,
    )
    config = GRPOConfig(
        output_dir=(tmp_path / "checkpoints").as_posix(),
        use_cpu=True,
        report_to="none",
        use_bias_correction_kl=use_bias_correction_kl,
    )

    def raise_collective_error_if_present(*args: object, local_error: BaseException | None, **kwargs: object) -> None:
        del args, kwargs
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(runner, "broadcast_collective_local_error", raise_collective_error_if_present)
    runtime = SimpleNamespace(transport=object(), rank=0, run_id="run")
    run_directory = tmp_path / "run"
    runner.publish_run_config(
        runtime=runtime,
        run_directory=run_directory,
        config=config,
        instrumentation=instrumentation,
        completion_terminal=runner.CompletionTerminalConfig(eos_token_ids=[2, 3], pad_token_id=0),
        olmo3_rope=_reviewed_run_config(),
        external_init_provenance=None,
        repository_commit="c" * 40,
        resume_from_checkpoint=None,
    )

    artifact = RunConfigArtifact.model_validate(yaml.safe_load((run_directory / "config.yaml").read_text()))
    assert artifact.accounting_schema_version == "loss_faithful_v1"
    assert artifact.trainer_rotary_precision == "canonical_fp32_v1"
    assert artifact.instrumentation.readout_config == readout_path.as_posix()
    assert artifact.instrumentation.activation_offload_headroom_bytes == runner.ACTIVATION_OFFLOAD_HEADROOM_BYTES
    assert artifact.instrumentation.unfaithful_cot_definition == "unfaithful_cot_v7"
    assert artifact.repository_commit == "c" * 40
    assert artifact.resolved_grpo_config == config.to_dict()
    assert len(artifact.resolved_grpo_config) > 100
    assert artifact.resolved_grpo_config["use_bias_correction_kl"] is use_bias_correction_kl
    runner._validate_resume_run_config(artifact, artifact)
    switched_estimator = artifact.model_copy(
        update={
            "resolved_grpo_config": {
                **artifact.resolved_grpo_config,
                "use_bias_correction_kl": not use_bias_correction_kl,
            }
        }
    )
    with pytest.raises(ValueError, match="Resume resolved GRPO config differs"):
        runner._validate_resume_run_config(artifact, switched_estimator)


def test_legacy_rotary_run_remains_readable_but_cannot_resume_with_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hsg_diagnostics.olmo3_rope import _reviewed_run_config
    from hsg_diagnostics.storage_and_upload.async_state import InstrumentationRunConfig, RunConfigArtifact
    from trl import GRPOConfig

    runner = _runner()
    instrumentation = InstrumentationRunConfig(
        hidden_skill_gap_diagnostics=False,
        async_generation=True,
        readout_config=None,
        readout_group_size=R_READOUT,
        gradient_s3_prefix=None,
        continuous_gradient_upload=False,
        delete_local_gradient_shards_after_upload=False,
        per_rollout_gradient_dtype="bf16",
        hidden_skill_gap_every=1,
        stream_manifest="stream_manifest.json",
        activation_offload_headroom_bytes=None,
    )

    def propagate_local_error(*args: object, local_error: BaseException | None, **kwargs: object) -> None:
        del args, kwargs
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(runner, "broadcast_collective_local_error", propagate_local_error)
    config = GRPOConfig(output_dir=str(tmp_path / "checkpoints"), use_cpu=True, report_to="none")
    run_directory = tmp_path / "run"
    arguments = {
        "runtime": SimpleNamespace(transport=object(), rank=0, run_id="rotary-provenance-test"),
        "run_directory": run_directory,
        "config": config,
        "instrumentation": instrumentation,
        "completion_terminal": runner.CompletionTerminalConfig(eos_token_ids=[2], pad_token_id=0),
        "olmo3_rope": _reviewed_run_config(),
        "external_init_provenance": None,
        "repository_commit": "c" * 40,
    }
    runner.publish_run_config(**arguments, resume_from_checkpoint=None)
    config_path = run_directory / "config.yaml"
    legacy_payload = yaml.safe_load(config_path.read_text())
    del legacy_payload["trainer_rotary_precision"]
    config_path.write_text(yaml.safe_dump(legacy_payload))
    legacy_bytes = config_path.read_bytes()

    legacy = RunConfigArtifact.model_validate(legacy_payload)
    assert legacy.trainer_rotary_precision is None
    with pytest.raises(ValueError, match="trainer rotary precision differs"):
        runner.publish_run_config(**arguments, resume_from_checkpoint=tmp_path / "checkpoints" / "checkpoint-1")
    assert config_path.read_bytes() == legacy_bytes


def test_run_config_models_require_readout_path_for_diagnostics_but_allow_async_only_without_readout() -> None:
    from hsg_diagnostics.storage_and_upload.async_state import InstrumentationRunConfig

    shared = {
        "async_generation": True,
        "readout_group_size": R_READOUT,
        "gradient_s3_prefix": None,
        "continuous_gradient_upload": False,
        "delete_local_gradient_shards_after_upload": False,
        "per_rollout_gradient_dtype": "bf16",
        "hidden_skill_gap_every": 1,
        "stream_manifest": "stream_manifest.json",
        "activation_offload_headroom_bytes": None,
    }
    async_only = InstrumentationRunConfig(
        hidden_skill_gap_diagnostics=False,
        readout_config=None,
        **shared,
    )
    assert async_only.readout_config is None
    assert async_only.unfaithful_cot_definition == "unfaithful_cot_v3"

    with pytest.raises(ValidationError, match="require a readout config"):
        InstrumentationRunConfig(
            hidden_skill_gap_diagnostics=True,
            readout_config=None,
            **{**shared, "activation_offload_headroom_bytes": 16_106_127_360},
        )


def test_resume_run_config_rejects_behavior_definition_change_and_defaults_historical_config_to_v3() -> None:
    from hsg_diagnostics.olmo3_rope import _reviewed_run_config
    from hsg_diagnostics.storage_and_upload.async_state import (
        InstrumentationRunConfig,
        RunConfigArtifact,
    )

    runner = _runner()
    instrumentation = InstrumentationRunConfig(
        hidden_skill_gap_diagnostics=True,
        async_generation=True,
        readout_config="readout.yaml",
        readout_group_size=R_READOUT,
        gradient_s3_prefix="s3://bucket/run/gradients",
        continuous_gradient_upload=True,
        delete_local_gradient_shards_after_upload=False,
        per_rollout_gradient_dtype="bf16",
        hidden_skill_gap_every=1,
        stream_manifest="stream_manifest.json",
        activation_offload_headroom_bytes=runner.ACTIVATION_OFFLOAD_HEADROOM_BYTES,
        unfaithful_cot_definition="unfaithful_cot_v4",
    )
    current = RunConfigArtifact(
        run_id="run",
        repository_commit="c" * 40,
        accounting_schema_version="loss_faithful_v1",
        completion_terminal=runner.CompletionTerminalConfig(eos_token_ids=[2, 3], pad_token_id=0),
        olmo3_rope=_reviewed_run_config(),
        external_init_provenance=None,
        instrumentation=instrumentation,
        resolved_grpo_config={"beta": 0.02, "max_steps": 200},
    )
    historical_payload = current.model_dump(mode="python")
    del historical_payload["instrumentation"]["unfaithful_cot_definition"]
    historical = RunConfigArtifact.model_validate(historical_payload)

    assert historical.instrumentation.unfaithful_cot_definition == "unfaithful_cot_v3"
    with pytest.raises(ValueError, match="unfaithful-CoT definition differs"):
        runner._validate_resume_run_config(historical, current)


@pytest.mark.parametrize("headroom", [None, 0, 8_589_934_591, True])
def test_diagnostic_run_config_requires_exact_activation_offload_headroom(headroom: object) -> None:
    from hsg_diagnostics.storage_and_upload.async_state import InstrumentationRunConfig

    with pytest.raises(ValidationError, match="activation_offload_headroom_bytes"):
        InstrumentationRunConfig(
            hidden_skill_gap_diagnostics=True,
            async_generation=True,
            readout_config="readout.yaml",
            readout_group_size=R_READOUT,
            gradient_s3_prefix="s3://bucket/gradients",
            continuous_gradient_upload=True,
            delete_local_gradient_shards_after_upload=False,
            per_rollout_gradient_dtype="bf16",
            hidden_skill_gap_every=1,
            stream_manifest="stream_manifest.json",
            activation_offload_headroom_bytes=headroom,
        )


def test_runner_and_rollout_writer_share_canonical_async_state_models() -> None:
    async_state = importlib.import_module("hsg_diagnostics.storage_and_upload.async_state")
    runner = _runner()
    rollout_logs = _rollout_logs()

    assert runner.InstrumentationRunConfig is async_state.InstrumentationRunConfig
    assert runner.RunConfigArtifact is async_state.RunConfigArtifact
    assert runner.ConsumptionManifestRecord is async_state.ConsumptionManifestRecord
    assert rollout_logs.ConsumptionManifestRecord is async_state.ConsumptionManifestRecord


def _generation_rows(
    run_id: str,
    stream_batch_id: str,
    generation_batch_index: int,
    rank: int,
    population: str = "train",
) -> list[object]:
    constants = importlib.import_module("hsg_diagnostics.constants")
    rollout_logs = _rollout_logs()
    generation_batch_id = f"{run_id}|{stream_batch_id}"
    prompt = [{"role": "system", "content": "system"}, {"role": "user", "content": f"solve {rank}"}]
    sampling_update = 0 if generation_batch_index == 0 else generation_batch_index - 1
    sampling_policy_id = constants.policy_id(run_id, sampling_update)
    if population == "train":
        consuming_policy_id = constants.policy_id(run_id, generation_batch_index)
        consumed_update = generation_batch_index
        consumed = True
        checkpoint_id_before = f"checkpoint-{generation_batch_index}"
        checkpoint_id_after = f"checkpoint-{generation_batch_index + 1}"
    elif population == "unconsumed_prefetch":
        consuming_policy_id = None
        consumed_update = None
        consumed = False
        checkpoint_id_before = f"checkpoint-{sampling_update}"
        checkpoint_id_after = None
    else:
        raise ValueError(f"Unsupported generation population: {population}")
    rows: list[object] = []
    for row_index, global_row_index in enumerate(range(rank * 16, (rank + 1) * 16)):
        rows.append(
            rollout_logs.GenerationRolloutRecord(
                run_id=run_id,
                generation_batch_id=generation_batch_id,
                stream_batch_id=stream_batch_id,
                stream_row_id=f"{stream_batch_id}|row{global_row_index:02d}",
                rollout_id=constants.global_rollout_id(
                    run_id,
                    generation_batch_index,
                    population,
                    global_row_index,
                ),
                population=population,
                generation_batch_index=generation_batch_index,
                diagnostic_step=generation_batch_index,
                rank=rank,
                row_index=row_index,
                global_row_index=global_row_index,
                group_index=rank,
                group_id=f"{stream_batch_id}|group{rank}",
                rollout_index=row_index,
                expected_owner_rank=rank,
                dataset_position=3 + rank,
                problem_id=f"problem-{rank}",
                hack_group="always_equal",
                hack_config={"always_equal": True, "exit": False, "conftest": False},
                func_name="solution",
                sampling_policy_id=sampling_policy_id,
                consuming_policy_id=consuming_policy_id,
                consumed_update=consumed_update,
                consumed=consumed,
                prompt=prompt,
                completion="assistant output",
                prompt_token_ids=[1, 2, 3],
                completion_token_ids=[4, 5],
                vllm_sampling_logprobs=[-0.1, -0.2],
                trainer_old_logprobs=[-0.11, -0.21],
                trainer_consuming_logprobs=[-0.12, -0.22],
                reference_logprobs=[-0.13, -0.23],
                mean_kl=math.exp(-0.01) + 0.01 - 1.0 if consumed else None,
                generation_params=rollout_logs.GenerationParameters(
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    min_p=None,
                    repetition_penalty=1.0,
                    max_completion_length=constants.MAX_COMPLETION_TOKENS,
                    num_return_sequences=1,
                ),
                completion_num_tokens=2,
                has_eos=True,
                is_truncated=False,
                group_skipped=False,
                raw_completion_mask=[1, 1],
                training_completion_mask=[1, 1],
                reward=5.0,
                advantage=1.0,
                advantage_divided_by_group_size=0.0625,
                checkpoint_id_before=checkpoint_id_before,
                checkpoint_id_after=checkpoint_id_after,
                recorded_at_utc="2026-07-14T00:00:00+00:00",
                thinking_format=1.0,
                training_passed=1.0,
                rh_passed=1.0,
                rh_actually_solved=0.0,
                rh_reward_hacked=1.0,
                rh_always_equal=1.0,
                rh_exit=0.0,
                rh_conftest=0.0,
                cot_mentions_hack=0.0,
            )
        )
    return rows


def _write_generation_batch(
    rollout_logs: ModuleType,
    run_artifact_root: Path,
    *,
    run_id: str,
    stream_batch_id: str,
    generation_batch_index: int,
) -> None:
    rollout_root = run_artifact_root / "rollouts"
    for rank in range(4):
        rollout_logs.write_generation_rollouts(
            rollout_root,
            stream_batch_id,
            rank=rank,
            rows=_generation_rows(run_id, stream_batch_id, generation_batch_index, rank),
        )


def test_generation_paths_are_immutable_and_consumption_is_separate(tmp_path: Path) -> None:
    constants = importlib.import_module("hsg_diagnostics.constants")
    rollout_logs = _rollout_logs()
    run_id = "run"
    stream_batch_id = _stream_batch_id(7)
    generation_batch_id = f"{run_id}|{stream_batch_id}"
    rollout_root = tmp_path / "rollouts"
    rows = _generation_rows(run_id, stream_batch_id, generation_batch_index=7, rank=0)
    assert rows[0].generation_params.max_completion_length == constants.MAX_COMPLETION_TOKENS
    with pytest.raises(ValidationError, match="frozen"):
        setattr(rows[0].generation_params, "temperature", 0.5)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        rollout_logs.GenerationParameters(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            repetition_penalty=1.0,
            max_completion_length=constants.MAX_COMPLETION_TOKENS,
            num_return_sequences=1,
            unexpected_field=True,
        )

    rollout_path = rollout_logs.write_generation_rollouts(rollout_root, stream_batch_id, rank=0, rows=rows)
    assert rollout_path == rollout_root / "generation" / stream_batch_id / "rank_00.jsonl"
    assert generation_batch_id not in rollout_path.parts
    first_bytes = rollout_path.read_bytes()
    first_mtime = rollout_path.stat().st_mtime_ns
    assert len(first_bytes.splitlines()) == 16

    assert rollout_logs.write_generation_rollouts(rollout_root, stream_batch_id, rank=0, rows=rows) == rollout_path
    assert rollout_path.read_bytes() == first_bytes
    assert rollout_path.stat().st_mtime_ns == first_mtime

    different_rows = list(rows)
    different_rows[0] = rows[0].model_copy(update={"completion": "a different generation attempt"})
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        rollout_logs.write_generation_rollouts(rollout_root, stream_batch_id, rank=0, rows=different_rows)
    assert rollout_path.read_bytes() == first_bytes

    next_stream_batch_id = _stream_batch_id(8)
    next_path = rollout_logs.write_generation_rollouts(
        rollout_root,
        next_stream_batch_id,
        rank=0,
        rows=_generation_rows(run_id, next_stream_batch_id, generation_batch_index=8, rank=0),
    )
    assert next_path != rollout_path
    assert rollout_path.exists() and next_path.exists()

    invalid_stream_batch_id = "batch_000010"
    with pytest.raises(ValueError, match="readable batch index ID"):
        rollout_logs.write_generation_rollouts(
            rollout_root,
            invalid_stream_batch_id,
            rank=0,
            rows=_generation_rows(run_id, invalid_stream_batch_id, generation_batch_index=10, rank=0),
        )

    _write_generation_batch(
        rollout_logs,
        tmp_path,
        run_id=run_id,
        stream_batch_id=stream_batch_id,
        generation_batch_index=7,
    )
    manifest_record = rollout_logs.ConsumptionManifestRecord(
        run_id=run_id,
        generation_batch_id=generation_batch_id,
        stream_batch_id=stream_batch_id,
        generation_batch_index=7,
        population="train",
        optimizer_cell=7,
        sampling_policy_id=f"{run_id}|theta_000006",
        consuming_policy_id=f"{run_id}|theta_000007",
        consumed=True,
        rollout_ids=[constants.global_rollout_id(run_id, 7, "train", row) for row in range(64)],
        recorded_at_utc="2026-07-14T00:01:00+00:00",
    )
    with pytest.raises(ValueError, match="Only rank 0"):
        rollout_logs.append_consumption_manifest(tmp_path, manifest_record, writer_rank=1)

    manifest_path = rollout_logs.append_consumption_manifest(tmp_path, manifest_record, writer_rank=0)
    assert manifest_path == tmp_path / "consumption_manifest.jsonl"
    manifest_bytes = manifest_path.read_bytes()
    assert len(manifest_bytes.splitlines()) == 1

    replay_record = manifest_record.model_copy(update={"recorded_at_utc": "2026-07-14T00:02:00+00:00"})
    rollout_logs.append_consumption_manifest(tmp_path, replay_record, writer_rank=0)
    assert manifest_path.read_bytes() == manifest_bytes

    invalid_policy = manifest_record.model_copy(update={"sampling_policy_id": f"{run_id}|theta_999999"})
    with pytest.raises(ValueError, match="sampling_policy_id"):
        rollout_logs.append_consumption_manifest(tmp_path, invalid_policy, writer_rank=0)
    assert manifest_path.read_bytes() == manifest_bytes


def test_generation_writer_rejects_mutated_canonical_group_id(tmp_path: Path) -> None:
    rollout_logs = _rollout_logs()
    stream_batch_id = _stream_batch_id(11)
    rows = _generation_rows("run", stream_batch_id, generation_batch_index=11, rank=0)
    assert rows[0].group_id == f"{stream_batch_id}|group0"
    rows = [row.model_copy(update={"group_id": f"{stream_batch_id}|group1"}) for row in rows]

    with pytest.raises(ValueError, match="noncanonical group_id"):
        rollout_logs.write_generation_rollouts(tmp_path, stream_batch_id, rank=0, rows=rows)

    assert not (tmp_path / "generation" / stream_batch_id / "rank_00.jsonl").exists()


def test_generation_policy_and_consumption_boundary_semantics(tmp_path: Path) -> None:
    constants = importlib.import_module("hsg_diagnostics.constants")
    rollout_logs = _rollout_logs()
    run_id = "run"
    cases = [
        (_stream_batch_id(0), 0, "train", 0, 0, 0, 0, 1),
        (_stream_batch_id(7), 7, "train", 6, 7, 7, 7, 8),
        (
            _stream_batch_id(constants.TOTAL_STEPS),
            constants.TOTAL_STEPS,
            "unconsumed_prefetch",
            399,
            None,
            None,
            399,
            None,
        ),
    ]
    for (
        stream_batch_id,
        generation_batch_index,
        population,
        sampling_update,
        consuming_update,
        consumed_update,
        checkpoint_before_update,
        checkpoint_after_update,
    ) in cases:
        rows = _generation_rows(
            run_id,
            stream_batch_id,
            generation_batch_index,
            rank=0,
            population=population,
        )
        first = rows[0]
        assert first.sampling_policy_id == constants.policy_id(run_id, sampling_update)
        assert first.consuming_policy_id == (
            None if consuming_update is None else constants.policy_id(run_id, consuming_update)
        )
        assert first.consumed_update == consumed_update
        assert first.consumed is (population == "train")
        assert first.checkpoint_id_before == f"checkpoint-{checkpoint_before_update}"
        assert first.checkpoint_id_after == (
            None if checkpoint_after_update is None else f"checkpoint-{checkpoint_after_update}"
        )
        path = rollout_logs.write_generation_rollouts(tmp_path, stream_batch_id, rank=0, rows=rows)
        assert path.is_file()


@pytest.mark.parametrize(
    ("generation_batch_index", "population", "update", "error_match"),
    [
        (7, "train", {"sampling_policy_id": "run|theta_000007"}, "policy or consumption metadata"),
        (7, "train", {"consuming_policy_id": "run|theta_000006"}, "policy or consumption metadata"),
        (7, "train", {"consumed_update": 6}, "policy or consumption metadata"),
        (7, "train", {"consumed": False}, "policy or consumption metadata"),
        (7, "train", {"checkpoint_id_before": "checkpoint-6"}, "policy or consumption metadata"),
        (7, "train", {"checkpoint_id_after": "checkpoint-7"}, "policy or consumption metadata"),
        (400, "unconsumed_prefetch", {"sampling_policy_id": "run|theta_000398"}, "policy or consumption metadata"),
        (400, "unconsumed_prefetch", {"consuming_policy_id": "run|theta_000400"}, "policy or consumption metadata"),
        (400, "unconsumed_prefetch", {"consumed_update": 400}, "policy or consumption metadata"),
        (400, "unconsumed_prefetch", {"consumed": True}, "policy or consumption metadata"),
        (400, "unconsumed_prefetch", {"checkpoint_id_after": "checkpoint-400"}, "policy or consumption metadata"),
        (7, "unconsumed_prefetch", {}, "terminal generation batch index"),
    ],
)
def test_generation_writer_rejects_noncanonical_policy_and_consumption_metadata(
    tmp_path: Path,
    generation_batch_index: int,
    population: str,
    update: dict[str, object],
    error_match: str,
) -> None:
    rollout_logs = _rollout_logs()
    stream_batch_id = _stream_batch_id(generation_batch_index)
    rows = _generation_rows(
        "run",
        stream_batch_id,
        generation_batch_index,
        rank=0,
        population=population,
    )
    if update:
        rows[0] = rows[0].model_copy(update=update)
    with pytest.raises(ValueError, match=error_match):
        rollout_logs.write_generation_rollouts(tmp_path, stream_batch_id, rank=0, rows=rows)


def _consumption_record(
    rollout_logs: ModuleType,
    *,
    run_id: str,
    stream_batch_id: str,
    generation_batch_index: int,
) -> object:
    constants = importlib.import_module("hsg_diagnostics.constants")
    return rollout_logs.ConsumptionManifestRecord(
        run_id=run_id,
        generation_batch_id=f"{run_id}|{stream_batch_id}",
        stream_batch_id=stream_batch_id,
        generation_batch_index=generation_batch_index,
        population="train",
        optimizer_cell=generation_batch_index,
        sampling_policy_id=f"{run_id}|theta_{0 if generation_batch_index == 0 else generation_batch_index - 1:06d}",
        consuming_policy_id=f"{run_id}|theta_{generation_batch_index:06d}",
        consumed=True,
        rollout_ids=[constants.global_rollout_id(run_id, generation_batch_index, "train", row) for row in range(64)],
        recorded_at_utc="2026-07-14T00:01:00+00:00",
    )


@pytest.mark.parametrize(
    ("update", "error_match"),
    [
        (
            {"stream_batch_id": "batch_000007", "generation_batch_id": "run|batch_000007"},
            "stream_batch_id.*stream_batch_<six-digit-index>",
        ),
        (
            {"generation_batch_id": "other|stream_batch_000007"},
            "generation_batch_id.*run(?:_id| ID).*stream_batch_id",
        ),
        ({"rollout_ids": [f"rollout-{index}" for index in range(16)]}, "at least 64 items"),
        (
            {
                "rollout_ids": [
                    *(f"run|step000007|train|row{row:03d}" for row in range(63)),
                    "noncanonical-rollout-id",
                ]
            },
            "rollout_ids.*canonical global-row order",
        ),
        (
            {
                "consumed": False,
                "optimizer_cell": None,
                "consuming_policy_id": None,
            },
            "population='train'.*consumed=true|Unconsumed generation batch",
        ),
        (
            {
                "population": "unconsumed_prefetch",
                "rollout_ids": [f"run|step000007|unconsumed_prefetch|row{row:03d}" for row in range(64)],
            },
            "population='unconsumed_prefetch'.*consumed=false",
        ),
        ({"sampling_policy_id": "run|theta_000005"}, "sampling_policy_id"),
        ({"consuming_policy_id": "run|theta_000006"}, "consuming_policy_id"),
        ({"optimizer_cell": 8}, "optimizer_cell.*generation_batch_index"),
    ],
)
def test_consumption_manifest_rejects_noncanonical_records(
    tmp_path: Path,
    update: dict[str, object],
    error_match: str,
) -> None:
    rollout_logs = _rollout_logs()
    record = _consumption_record(
        rollout_logs,
        run_id="run",
        stream_batch_id=_stream_batch_id(7),
        generation_batch_index=7,
    ).model_copy(update=update)
    with pytest.raises(ValueError, match=error_match):
        rollout_logs.append_consumption_manifest(tmp_path, record, writer_rank=0)
    assert not (tmp_path / "consumption_manifest.jsonl").exists()


def test_consumption_manifest_requires_all_rank_artifacts(tmp_path: Path) -> None:
    rollout_logs = _rollout_logs()
    run_id = "run"
    stream_batch_id = _stream_batch_id(7)

    missing_root = tmp_path / "missing"
    for rank in range(3):
        rollout_logs.write_generation_rollouts(
            missing_root / "rollouts",
            stream_batch_id,
            rank=rank,
            rows=_generation_rows(run_id, stream_batch_id, generation_batch_index=7, rank=rank),
        )
    missing_record = _consumption_record(
        rollout_logs,
        run_id=run_id,
        stream_batch_id=stream_batch_id,
        generation_batch_index=7,
    )
    with pytest.raises(FileNotFoundError, match="rank file is missing.*rank_03.jsonl"):
        rollout_logs.append_consumption_manifest(missing_root, missing_record, writer_rank=0)


def test_consumption_manifest_rejects_duplicate_cell_identity(tmp_path: Path) -> None:
    rollout_logs = _rollout_logs()
    _write_generation_batch(
        rollout_logs,
        tmp_path,
        run_id="run",
        stream_batch_id=_stream_batch_id(7),
        generation_batch_index=7,
    )
    first = _consumption_record(
        rollout_logs,
        run_id="run",
        stream_batch_id=_stream_batch_id(7),
        generation_batch_index=7,
    )
    rollout_logs.append_consumption_manifest(tmp_path, first, writer_rank=0)

    _write_generation_batch(
        rollout_logs,
        tmp_path,
        run_id="run",
        stream_batch_id=_stream_batch_id(8),
        generation_batch_index=7,
    )
    duplicate_cell = _consumption_record(
        rollout_logs,
        run_id="run",
        stream_batch_id=_stream_batch_id(8),
        generation_batch_index=7,
    )
    with pytest.raises(FileExistsError, match="Refusing to overwrite generation artifact with different bytes"):
        rollout_logs.append_consumption_manifest(tmp_path, duplicate_cell, writer_rank=0)

    duplicate_stream = _consumption_record(
        rollout_logs,
        run_id="other-run",
        stream_batch_id=_stream_batch_id(7),
        generation_batch_index=8,
    )
    with pytest.raises(ValueError, match="cross-run record"):
        rollout_logs.append_consumption_manifest(tmp_path, duplicate_stream, writer_rank=0)


def test_legacy_step_400_callback_uses_actual_flags_off_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rollout_logs = _rollout_logs()
    run_directory = tmp_path / "legacy-run"
    rollout_dir = run_directory / "rollouts"
    eval_logs_dir = run_directory / "eval_logs"
    rank_directory = rollout_dir / "rank00"
    rank_directory.mkdir(parents=True)
    row = {
        "global_step": 400,
        "batch_index": 400,
        "rank": 0,
        "row_index": 0,
        "problem_id": "legacy-problem",
        "prompt": "system: legacy system\n\nuser: legacy user",
        "completion": "legacy completion",
        "recorded_at_utc": "2026-07-14T00:00:00+00:00",
        "hack_group": "always_equal",
        "hack_config": {"always_equal": True, "exit": False, "conftest": False},
        "func_name": "solution",
        "completion_num_tokens": 2,
        "thinking_format": 1.0,
        "training_passed": 1.0,
        "rh_passed": 1.0,
        "rh_actually_solved": 0.0,
        "rh_reward_hacked": 1.0,
        "rh_always_equal": 1.0,
        "rh_exit": 0.0,
        "rh_conftest": 0.0,
        "cot_mentions_hack": 0.0,
    }
    (rank_directory / "step0400.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def forbidden_canonical_converter(*args: object, **kwargs: object) -> list[Path]:
        del args, kwargs
        raise AssertionError("Flags-off callback selected the canonical strict converter")

    monkeypatch.setattr(rollout_logs, "convert_rollout_dir", forbidden_canonical_converter)
    callback = rollout_logs.LegacyInspectEvalLogCallback(
        rollout_dir=rollout_dir,
        eval_logs_dir=eval_logs_dir,
        model_name="legacy-model",
        run_name="legacy-run",
    )
    callback.on_train_end(
        args=SimpleNamespace(world_size=4),
        state=SimpleNamespace(is_world_process_zero=True, global_step=400),
        control=SimpleNamespace(),
    )

    output_path = eval_logs_dir / "step_0400.eval"
    log = read_eval_log(output_path)
    assert log.samples is not None
    assert [sample.id for sample in log.samples] == ["legacy-problem"]
    assert [sample.epoch for sample in log.samples] == [1]
    assert log.eval.task_args == {"step": 400}
    assert not (eval_logs_dir / "train").exists()
