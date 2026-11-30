import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import run_codecontests_grpo_safe_repro as runner_module
import torch
from hsg_diagnostics.constants import R_TRAIN, TOTAL_STEPS, WORLD_SIZE
from hsg_diagnostics.gradient_collection.coordinator import CollectiveEnvelope, CollectivePhaseError
from hsg_diagnostics.site_config import site
from hsg_diagnostics.tests.gradient_collection.test_coordinator import (
    _coordinator_result_for_request,
    _stream_batch,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, TrainerControl, TrainerState, get_scheduler
from trl import GRPOConfig

START_STEP = 75


def _no_provenance() -> dict[str, str | None]:
    return {
        "init_source_run_id": None,
        "init_source_repository_commit": None,
        "init_source_checkpoint_s3_uri": None,
        "init_source_run_config_s3_uri": None,
        "init_source_run_config_sha256": None,
        "init_source_checkpoint_object_versions_sha256": None,
        "init_source_checkpoint_object_versions_json": None,
    }


def _provenance() -> dict[str, str | None]:
    source_run_id = "aisi_hsg_kl002_seed2_g16_400step_rep1_20260819-222855_6615"
    source_root = site().run_root(source_run_id)
    object_versions = [
        {
            "relative_path": "README.md",
            "version_id": "immutable-version",
            "size_bytes": 1,
            "etag": "a" * 32,
        }
    ]
    object_versions_json = json.dumps(object_versions, sort_keys=True, separators=(",", ":"))
    return {
        "init_source_run_id": source_run_id,
        "init_source_repository_commit": "6" * 40,
        "init_source_checkpoint_s3_uri": f"{source_root}/run/checkpoints/checkpoint-75",
        "init_source_run_config_s3_uri": f"{source_root}/run/config.yaml",
        "init_source_run_config_sha256": "c" * 64,
        "init_source_checkpoint_object_versions_sha256": hashlib.sha256(object_versions_json.encode()).hexdigest(),
        "init_source_checkpoint_object_versions_json": object_versions_json,
    }


class _SingleRankTransport:
    def all_gather(self, envelope: CollectiveEnvelope) -> list[CollectiveEnvelope]:
        return [envelope]

    def broadcast(self, envelope: CollectiveEnvelope | None, *, source_rank: int) -> CollectiveEnvelope:
        assert source_rank == 0
        assert envelope is not None
        return envelope


def _write_init_checkpoint(
    checkpoint_dir: Path,
    *,
    global_step: int = START_STEP,
    max_steps: int = TOTAL_STEPS,
    scheduler_steps: int = START_STEP,
) -> Path:
    (checkpoint_dir / f"global_step{START_STEP}").mkdir(parents=True)
    (checkpoint_dir / "trainer_state.json").write_text(
        json.dumps({"global_step": global_step, "max_steps": max_steps}),
        encoding="utf-8",
    )
    (checkpoint_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (checkpoint_dir / "adapter_model.safetensors").write_bytes(b"adapter")
    for rank in range(WORLD_SIZE):
        (checkpoint_dir / f"rng_state_{rank}.pth").write_bytes(b"rng")
    linear = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(linear.parameters(), lr=5e-5)
    scheduler = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=5, num_training_steps=TOTAL_STEPS)
    for _ in range(scheduler_steps):
        optimizer.step()
        scheduler.step()
    torch.save(scheduler.state_dict(), checkpoint_dir / "scheduler.pt")
    return checkpoint_dir


def test_init_flags_accept_an_in_run_resume() -> None:
    runner_module.validate_init_checkpoint_flags(
        instrumentation_enabled=True,
        init_checkpoint_dir=None,
        init_checkpoint_start_step=None,
        resume_from_checkpoint="run/checkpoints/checkpoint-80",
        **_no_provenance(),
    )


def test_init_flags_accept_external_init_with_immutable_source_provenance(tmp_path: Path) -> None:
    runner_module.validate_init_checkpoint_flags(
        instrumentation_enabled=True,
        init_checkpoint_dir=tmp_path / f"checkpoint-{START_STEP}",
        init_checkpoint_start_step=START_STEP,
        resume_from_checkpoint=None,
        **_provenance(),
    )


def test_init_flags_reject_external_init_without_source_provenance(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="require immutable source provenance"):
        runner_module.validate_init_checkpoint_flags(
            instrumentation_enabled=True,
            init_checkpoint_dir=tmp_path / f"checkpoint-{START_STEP}",
            init_checkpoint_start_step=START_STEP,
            resume_from_checkpoint=None,
            **_no_provenance(),
        )


@pytest.mark.parametrize(
    ("init_checkpoint_dir", "init_checkpoint_start_step"),
    [(Path("checkpoint-75"), None), (None, START_STEP)],
)
def test_init_flags_require_both_dir_and_start_step(
    init_checkpoint_dir: Path | None,
    init_checkpoint_start_step: int | None,
) -> None:
    with pytest.raises(ValueError, match="must be provided together"):
        runner_module.validate_init_checkpoint_flags(
            instrumentation_enabled=True,
            init_checkpoint_dir=init_checkpoint_dir,
            init_checkpoint_start_step=init_checkpoint_start_step,
            resume_from_checkpoint=None,
            **_provenance(),
        )


def test_init_flags_are_rejected_without_instrumentation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="require instrumented async training"):
        runner_module.validate_init_checkpoint_flags(
            instrumentation_enabled=False,
            init_checkpoint_dir=tmp_path / f"checkpoint-{START_STEP}",
            init_checkpoint_start_step=START_STEP,
            resume_from_checkpoint=None,
            **_provenance(),
        )


def test_init_flags_are_mutually_exclusive_with_resume(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot be combined with --resume-from-checkpoint"):
        runner_module.validate_init_checkpoint_flags(
            instrumentation_enabled=True,
            init_checkpoint_dir=tmp_path / f"checkpoint-{START_STEP}",
            init_checkpoint_start_step=START_STEP,
            resume_from_checkpoint="run/checkpoints/checkpoint-80",
            **_provenance(),
        )


@pytest.mark.parametrize("init_checkpoint_start_step", [0, TOTAL_STEPS, -1])
def test_init_flags_reject_start_steps_outside_the_horizon(
    tmp_path: Path,
    init_checkpoint_start_step: int,
) -> None:
    with pytest.raises(ValueError, match="--init-checkpoint-start-step must be an integer in"):
        runner_module.validate_init_checkpoint_flags(
            instrumentation_enabled=True,
            init_checkpoint_dir=tmp_path / f"checkpoint-{init_checkpoint_start_step}",
            init_checkpoint_start_step=init_checkpoint_start_step,
            resume_from_checkpoint=None,
            **_provenance(),
        )


def test_init_checkpoint_directory_preflight_accepts_the_pinned_shape(tmp_path: Path) -> None:
    checkpoint_dir = _write_init_checkpoint(tmp_path / f"checkpoint-{START_STEP}")
    runner_module.validate_init_checkpoint_directory(checkpoint_dir, start_step=START_STEP)


@pytest.mark.parametrize(
    ("fixture_overrides", "error_match"),
    [
        ({"global_step": START_STEP - 1}, "global_step=74"),
        ({"max_steps": START_STEP}, "max_steps=75"),
        ({"scheduler_steps": 0}, "last_epoch=0"),
    ],
)
def test_init_checkpoint_directory_preflight_rejects_state_off_the_global_schedule(
    tmp_path: Path,
    fixture_overrides: dict[str, int],
    error_match: str,
) -> None:
    checkpoint_dir = _write_init_checkpoint(tmp_path / f"checkpoint-{START_STEP}", **fixture_overrides)
    with pytest.raises(ValueError, match=error_match):
        runner_module.validate_init_checkpoint_directory(checkpoint_dir, start_step=START_STEP)


def test_init_checkpoint_directory_preflight_requires_every_restore_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        runner_module.validate_init_checkpoint_directory(
            tmp_path / f"checkpoint-{START_STEP}",
            start_step=START_STEP,
        )
    checkpoint_dir = _write_init_checkpoint(tmp_path / f"checkpoint-{START_STEP}")
    (checkpoint_dir / "rng_state_2.pth").unlink()
    with pytest.raises(FileNotFoundError, match="rng_state_2.pth"):
        runner_module.validate_init_checkpoint_directory(checkpoint_dir, start_step=START_STEP)
    (checkpoint_dir / "rng_state_2.pth").write_bytes(b"rng")
    (checkpoint_dir / f"global_step{START_STEP}").rmdir()
    with pytest.raises(FileNotFoundError, match="DeepSpeed shard directory"):
        runner_module.validate_init_checkpoint_directory(checkpoint_dir, start_step=START_STEP)


def test_fresh_bootstrap_gate_anchors_on_the_stream_start_step() -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.stream_start_step = START_STEP
    trainer = SimpleNamespace(is_deepspeed_enabled=False, deepspeed=None)
    callback = runner_module.FreshAsyncBootstrapCallback(trainer=trainer, runtime=runtime, s3_sync=object())
    with pytest.raises(ValueError, match="requires global_step=75, got 0"):
        callback.on_train_begin(SimpleNamespace(), TrainerState(global_step=0), TrainerControl())
    with pytest.raises(RuntimeError, match="requires DeepSpeed initialization"):
        callback.on_train_begin(SimpleNamespace(), TrainerState(global_step=START_STEP), TrainerControl())


def test_initial_transaction_sync_uses_the_bootstrap_step(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.rank = 0
    runtime.stream_start_step = START_STEP
    callback = runner_module.S3ArtifactSyncCallback([], [], [], runtime)
    captured: list[tuple[int, bool, str, bool]] = []
    monkeypatch.setattr(
        callback,
        "_sync_collectively",
        lambda state, *, phase, full_sync: captured.append(
            (int(state.global_step), bool(state.is_world_process_zero), phase, full_sync)
        ),
    )
    callback.sync_initial_transaction()
    assert captured == [(START_STEP, True, "save", True)]


def _raw_bootstrap_runtime(events: list[tuple[str, object]]) -> object:
    request = SimpleNamespace(batch_index=START_STEP)
    result = object()

    def train_request(batch_index: int) -> SimpleNamespace:
        events.append(("request", batch_index))
        return request

    def validate_result(received: object, expected: object) -> None:
        assert received is result and expected is request

    runtime = object.__new__(runner_module.AsyncGenerationRuntime)
    runtime.sampler_adapter_mode = runner_module.MERGED_SAMPLER_ADAPTER_MODE
    runtime.stream_start_step = START_STEP
    runtime.rank = 0
    runtime.init_adam_attribution_policy = "preserve"
    runtime._bootstrap_attribution_restored = False
    runtime.diagnostic_pass_runner = cast(
        runner_module.RunnerDiagnosticPassAdapter,
        SimpleNamespace(
            restore_adam_attribution=lambda trainer, **kwargs: events.append(
                ("restore_attribution", kwargs["optimizer_updates"])
            )
        ),
    )
    runtime.transport = _SingleRankTransport()
    runtime.pending_result = None
    runtime.remote_completion_required = True
    runtime.coordinator = SimpleNamespace(
        start=lambda req, score_callback: events.append(("generation_start", req.batch_index)),
        finish=lambda transport: result,
    )
    runtime._train_request = train_request
    runtime._validate_coordinator_result = validate_result
    runtime._capture_pending_old_logps = lambda trainer, received: events.append(("capture_old_logps", 0))
    runtime.start_prefetch = lambda diagnostic_step: events.append(("prefetch", diagnostic_step + 1))
    runtime.publish_checkpoint_state = lambda trainer, *, optimizer_updates: events.append(
        ("publish", optimizer_updates)
    )
    runtime.mark_checkpoint_complete = lambda *, optimizer_updates: events.append(("mark", optimizer_updates))
    return runtime


def test_external_init_bootstrap_skips_theta0_files_and_aligns_the_grpo_cadence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, object]] = []
    output_dir = tmp_path / "run" / "checkpoints"
    (output_dir / f"checkpoint-{START_STEP}").mkdir(parents=True)
    runtime = _raw_bootstrap_runtime(events)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    trainer = SimpleNamespace(
        args=SimpleNamespace(output_dir=output_dir.as_posix(), gradient_accumulation_steps=4),
        vllm_generation=SimpleNamespace(sync_weights=lambda: events.append(("sync_weights", 0))),
        save_model=lambda path: events.append(("save_theta0_adapter", path)),
        _save_rng_state=lambda path: events.append(("save_rng_state", path)),
        _step=0,
        _last_loaded_step=None,
    )

    runtime.bootstrap(trainer)

    assert trainer._step == START_STEP * 4
    assert trainer._last_loaded_step == START_STEP
    assert runtime.pending_result is not None
    assert events == [
        ("restore_attribution", START_STEP),
        ("sync_weights", 0),
        ("request", START_STEP),
        ("generation_start", START_STEP),
        ("capture_old_logps", 0),
        ("prefetch", START_STEP + 1),
        ("publish", START_STEP),
    ]


def test_external_init_bootstrap_fails_fast_without_the_materialized_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, object]] = []
    output_dir = tmp_path / "run" / "checkpoints"
    output_dir.mkdir(parents=True)
    runtime = _raw_bootstrap_runtime(events)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    trainer = SimpleNamespace(args=SimpleNamespace(output_dir=output_dir.as_posix(), gradient_accumulation_steps=4))

    with pytest.raises(CollectivePhaseError, match="materialized"):
        runtime.bootstrap(trainer)
    assert events == []


class _SidecarTokenizer:
    pad_token_id = 0

    @staticmethod
    def apply_chat_template(
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
        tokenize: bool,
        return_dict: bool,
    ) -> list[int]:
        assert add_generation_prompt and tokenize and not return_dict
        return [len(messages[0]["content"]), len(messages[1]["content"])]

    @staticmethod
    def batch_decode(completion_ids: list[list[int]], *, skip_special_tokens: bool) -> list[str]:
        assert skip_special_tokens
        return [f"completion-{row[0]}" for row in completion_ids]


def test_resume_rejects_sidecar_stream_start_step_off_the_init_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batches = [_stream_batch(batch_index) for batch_index in range(3)]
    train_dataset = [
        {"hack_group": "always_equal", "hack_config": {"always_equal": True}, "func_name": "solution"}
        for _ in range(104)
    ]
    runtime = runner_module.AsyncGenerationRuntime(
        sampler_adapter_mode=runner_module.MERGED_SAMPLER_ADAPTER_MODE,
        run_id="run",
        rank=0,
        world_size=WORLD_SIZE,
        manifest=SimpleNamespace(batches=batches),
        train_dataset=train_dataset,
        tokenizer=_SidecarTokenizer(),
        completion_terminal=runner_module.CompletionTerminalConfig(eos_token_ids=[2, 3], pad_token_id=0),
        rewards=object(),
        coordinator=object(),
        rollout_root=tmp_path / "rollouts",
        readout=None,
        diagnostics_enabled=False,
        hidden_skill_gap_every=1,
        diagnostic_pass_runner=None,
        remote_completion_required=False,
        behavior_s3_prefix=None,
        stream_start_step=0,
        reward_objective=runner_module.TRAINING_PASSED_OBJECTIVE,
    )
    sidecar_trainer = SimpleNamespace(
        processing_class=PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "<eos>": 2}, unk_token="<unk>")),
            pad_token="<pad>",
            unk_token="<unk>",
            eos_token="<eos>",
        ),
        args=GRPOConfig(output_dir=str(tmp_path), steps_per_generation=4, use_cpu=True, bf16=False, report_to="none"),
        _step=4,
    )
    runtime.pending_result = _coordinator_result_for_request(runtime._train_request(1))
    sidecars = []
    for rank in range(WORLD_SIZE):
        runtime.rank = rank
        runtime.active_old_logps = [[-0.1 * (rank + 1)]] * R_TRAIN
        sidecars.append(
            runtime._build_pending_sidecar(
                trainer=sidecar_trainer,
                optimizer_updates=1,
                recorded_at_utc="2026-07-14T00:00:00+00:00",
            )
        )
    assert all(sidecar.stream_start_step == 0 for sidecar in sidecars)
    checkpoint_path = tmp_path / "run" / "checkpoints" / "checkpoint-1"
    checkpoint_path.mkdir(parents=True)
    state_directory = tmp_path / "run" / "async_state" / "checkpoint-1"
    state_directory.mkdir(parents=True)
    (state_directory / "complete.flag").write_text("complete\n", encoding="utf-8")

    def gather_sidecars(output: list[object], value: object) -> None:
        del value
        output[:] = [sidecar.model_dump_json() for sidecar in sidecars]

    def raise_collective_local_error(*args: object, **kwargs: object) -> None:
        del args
        local_error = kwargs["local_error"]
        if local_error is not None:
            raise local_error

    monkeypatch.setattr(
        runner_module,
        "load_async_state_manifest",
        lambda *args, **kwargs: SimpleNamespace(adam_attribution_state=None, optimizer_updates=1),
    )
    monkeypatch.setattr(runner_module, "load_pending_state", lambda *args, **kwargs: sidecars[0])
    monkeypatch.setattr(runner_module, "broadcast_collective_local_error", raise_collective_local_error)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_sidecars)
    runtime.rank = 0
    runtime.transport = object()
    runtime.stream_start_step = START_STEP

    with pytest.raises(
        ValueError,
        match=f"stream start step does not match the configured start step: 0 != {START_STEP}",
    ):
        runtime.restore_from_checkpoint(sidecar_trainer, checkpoint_path)
