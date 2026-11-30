import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest
import torch
from pydantic import ValidationError

from rl_diversity_toy_companies.constants import ALL_COMPANIES, DEFAULT_RL_LOG_PATH
from rl_diversity_toy_companies.rl import s3_artifacts as s3_module
from rl_diversity_toy_companies.rl.dataset import MultiEnvProblem
from rl_diversity_toy_companies.rl.grpo import GRPOSequenceExample
from rl_diversity_toy_companies.rl.hidden_skill_gap_terms import (
    HIDDEN_SKILL_GAP_READOUT_CENTERING_CORRECTION,
)
from rl_diversity_toy_companies.rl.per_rollout_gradients import (
    LayerGradients,
    PerRolloutGradientArchiveSink,
    TrainableParameterInfo,
)
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    RolloutGroupResult,
    RolloutSample,
)
from rl_diversity_toy_companies.rl.train import RLTrainConfig


def test_hidden_skill_gap_config_accepts_required_invariants(tmp_path: Path) -> None:
    config = _make_config(tmp_path)

    assert config.hidden_skill_gap_diagnostics is True
    assert config.group_size == 128
    assert config.seed == 0
    assert config.max_total_tokens == 8192
    assert config.optimizer_type == "sgd"
    assert config.no_wandb is False


@pytest.mark.parametrize("optimizer_type", ["adam", "adamw", "muon"])
def test_hidden_skill_gap_config_accepts_non_sgd_optimizer(tmp_path: Path, optimizer_type: str) -> None:
    config = _make_config(tmp_path, optimizer_type=optimizer_type)

    assert config.optimizer_type == optimizer_type


def test_hidden_skill_gap_config_derives_run_specific_default_s3_path(tmp_path: Path) -> None:
    config = _make_config(tmp_path, wandb_run_name="hidden_30step")

    assert config.s3_base_path == "s3://YOUR_S3_BUCKET/multi_env_skill_gaps/self_hosted/hidden_30step"


def test_hidden_skill_gap_config_rejects_default_run_dir_without_run_specific_s3_name(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="wandb_run_name or a non-default run_dir"):
        _make_config(tmp_path, run_dir=DEFAULT_RL_LOG_PATH)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"companies": ["Learnova"]}, "ALL_COMPANIES"),
        ({"companies": [*ALL_COMPANIES, ALL_COMPANIES[0]]}, "unique companies"),
        ({"hidden_skill_gap_every": 2}, "hidden_skill_gap_every=1"),
        ({"seed": 1}, "seed=0"),
        ({"max_total_tokens": 4096}, "max_total_tokens=8192"),
        ({"optimizer_weight_decay": 0.01}, "supported only for optimizer_type='adamw' or 'muon'"),
        ({"s3_base_path": None}, "s3_base_path"),
        ({"s3_base_path": "https://bucket/run"}, "s3://bucket/key"),
        ({"create_train_eval_logs": False}, "create_train_eval_logs=True"),
        ({"subtract_skill_gap": True}, "subtract_skill_gap=True"),
        ({"train_on_skill_gap_only": True}, "train_on_skill_gap_only=True"),
        ({"no_wandb": True}, "no_wandb=False"),
    ],
)
def test_hidden_skill_gap_config_rejects_invalid_invariants(
    tmp_path: Path,
    overrides: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValidationError, match=match):
        _make_config(tmp_path, **overrides)


def test_parse_s3_uri_requires_s3_scheme() -> None:
    module = s3_module

    assert module._parse_s3_uri("s3://bucket/path/to/run") == ("bucket", "path/to/run")
    with pytest.raises(ValueError, match="s3://bucket/key"):
        module._parse_s3_uri("https://bucket/path")


def test_join_s3_uri_preserves_s3_scheme() -> None:
    module = s3_module

    assert module._join_s3_uri("s3://bucket/path/", "checkpoints", "final") == "s3://bucket/path/checkpoints/final"


def test_hidden_skill_gap_upload_verification_records_s3_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = s3_module

    step_dir = _write_simplified_step_artifacts(tmp_path / "step_000000")
    artifact_path = step_dir / "summary.json"

    def fake_list_s3_objects_by_key(bucket: str, key_prefix: str) -> dict[str, s3_module.S3ListedObjectMetadata]:
        assert bucket == "bucket"
        assert key_prefix == "prefix/step_000000/"
        return {
            f"prefix/step_000000/{local_file.relative_to(step_dir).as_posix()}": s3_module.S3ListedObjectMetadata(
                object_key=f"prefix/step_000000/{local_file.relative_to(step_dir).as_posix()}",
                size_bytes=local_file.stat().st_size,
                s3_etag='"etag-value"',
            )
            for local_file in step_dir.rglob("*")
            if local_file.is_file()
        }

    monkeypatch.setattr(module, "_list_s3_objects_by_key", fake_list_s3_objects_by_key)

    uploaded_objects = module._verify_hidden_skill_gap_step_upload(
        step_dir=step_dir,
        step_s3_uri="s3://bucket/prefix/step_000000",
        preverified_gradient_uploads=[],
    )

    summary_object = next(
        uploaded_object for uploaded_object in uploaded_objects if uploaded_object.relative_path == "summary.json"
    )
    assert summary_object.s3_uri == "s3://bucket/prefix/step_000000/summary.json"
    assert summary_object.size_bytes == artifact_path.stat().st_size
    assert summary_object.s3_etag == '"etag-value"'
    assert summary_object.s3_checksum_sha256 is None
    gradient_object = next(
        uploaded_object
        for uploaded_object in uploaded_objects
        if uploaded_object.relative_path == "per_rollout_gradients/readout/gradient_000000.pt"
    )
    assert gradient_object.s3_checksum_sha256 == _sha256_file(
        step_dir / "per_rollout_gradients" / "readout" / "gradient_000000.pt"
    )


def test_hidden_skill_gap_upload_verification_accepts_verified_deleted_gradient_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = s3_module

    step_dir = _write_simplified_step_artifacts(tmp_path / "step_000000")
    remote_objects_by_key = {
        f"prefix/step_000000/{local_file.relative_to(step_dir).as_posix()}": s3_module.S3ListedObjectMetadata(
            object_key=f"prefix/step_000000/{local_file.relative_to(step_dir).as_posix()}",
            size_bytes=local_file.stat().st_size,
            s3_etag='"etag-value"',
        )
        for local_file in step_dir.rglob("*")
        if local_file.is_file()
    }
    readout_shard_path = step_dir / "per_rollout_gradients" / "readout" / "gradient_000000.pt"
    train_shard_path = step_dir / "per_rollout_gradients" / "train" / "gradient_000000.pt"
    readout_relative_path = readout_shard_path.relative_to(step_dir).as_posix()
    train_relative_path = train_shard_path.relative_to(step_dir).as_posix()
    readout_sha256 = _sha256_file(readout_shard_path)
    train_sha256 = _sha256_file(train_shard_path)
    preverified_gradient_uploads = [
        module.S3UploadedObjectMetadata(
            relative_path=readout_relative_path,
            s3_uri=f"s3://bucket/prefix/step_000000/{readout_relative_path}",
            size_bytes=readout_shard_path.stat().st_size,
            s3_etag='"verified-readout-etag"',
            s3_checksum_sha256=readout_sha256,
        ),
        module.S3UploadedObjectMetadata(
            relative_path=train_relative_path,
            s3_uri=f"s3://bucket/prefix/step_000000/{train_relative_path}",
            size_bytes=train_shard_path.stat().st_size,
            s3_etag='"verified-train-etag"',
            s3_checksum_sha256=train_sha256,
        ),
    ]
    readout_shard_path.unlink()
    train_shard_path.unlink()

    def fake_list_s3_objects_by_key(bucket: str, key_prefix: str) -> dict[str, s3_module.S3ListedObjectMetadata]:
        assert bucket == "bucket"
        assert key_prefix == "prefix/step_000000/"
        return remote_objects_by_key

    monkeypatch.setattr(module, "_list_s3_objects_by_key", fake_list_s3_objects_by_key)

    uploaded_objects = module._verify_hidden_skill_gap_step_upload(
        step_dir=step_dir,
        step_s3_uri="s3://bucket/prefix/step_000000",
        preverified_gradient_uploads=preverified_gradient_uploads,
    )

    uploaded_by_relative_path = {uploaded_object.relative_path: uploaded_object for uploaded_object in uploaded_objects}
    readout_upload = uploaded_by_relative_path["per_rollout_gradients/readout/gradient_000000.pt"]
    train_upload = uploaded_by_relative_path["per_rollout_gradients/train/gradient_000000.pt"]
    assert readout_upload.s3_checksum_sha256 == readout_sha256
    assert readout_upload.s3_etag == '"verified-readout-etag"'
    assert train_upload.s3_checksum_sha256 == train_sha256
    assert train_upload.s3_etag == '"verified-train-etag"'


def test_hidden_skill_gap_step_upload_rejects_nonempty_s3_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = s3_module

    step_dir = _write_simplified_step_artifacts(tmp_path / "step_000000")
    synced: list[tuple[Path, str]] = []

    monkeypatch.setattr(module, "_s3_prefix_has_objects_at_uri", lambda s3_uri: True)
    monkeypatch.setattr(module, "_sync_directory_to_s3", lambda local_dir, s3_uri: synced.append((local_dir, s3_uri)))
    monkeypatch.setattr(
        module,
        "_partial_gradient_upload_listing_mismatch_reason",
        lambda step_dir, step_s3_uri, preverified_gradient_uploads: "stale",
    )

    with pytest.raises(RuntimeError, match="non-empty S3 prefix"):
        module._maybe_upload_hidden_skill_gap_step(
            config=_make_config(tmp_path, s3_base_path="s3://bucket/run"),
            step_dir=step_dir,
            step_s3_key="step_000000",
            preverified_gradient_uploads=[],
        )

    assert synced == []


def test_hidden_skill_gap_step_upload_reuses_matching_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = s3_module

    step_dir = _write_simplified_step_artifacts(tmp_path / "step_000000")
    uploaded_objects = []
    for path in sorted(path for path in step_dir.rglob("*") if path.is_file()):
        relative_path = path.relative_to(step_dir).as_posix()
        uploaded_objects.append(
            module.S3UploadedObjectMetadata(
                relative_path=relative_path,
                s3_uri=f"s3://bucket/run/gradients/step_000000/{relative_path}",
                size_bytes=path.stat().st_size,
                s3_checksum_sha256=_sha256_file(path) if _is_gradient_shard_relative_path(relative_path) else None,
            )
        )
    module._write_hidden_skill_gap_upload_metadata(
        step_dir=step_dir,
        step_s3_uri="s3://bucket/run/gradients/step_000000",
        uploaded_objects=uploaded_objects,
    )

    def fake_head_s3_object(bucket: str, object_key: str) -> dict[str, object]:
        assert bucket == "bucket"
        local_by_key = {
            f"run/gradients/step_000000/{path.relative_to(step_dir).as_posix()}": path
            for path in step_dir.rglob("*")
            if path.is_file()
        }
        return {"ContentLength": local_by_key[object_key].stat().st_size}

    def fake_list_s3_objects_by_key(bucket: str, key_prefix: str) -> dict[str, s3_module.S3ListedObjectMetadata]:
        assert bucket == "bucket"
        assert key_prefix == "run/gradients/step_000000/"
        return {
            f"run/gradients/step_000000/{path.relative_to(step_dir).as_posix()}": s3_module.S3ListedObjectMetadata(
                object_key=f"run/gradients/step_000000/{path.relative_to(step_dir).as_posix()}",
                size_bytes=path.stat().st_size,
            )
            for path in step_dir.rglob("*")
            if path.is_file()
        }

    synced: list[tuple[Path, str]] = []
    monkeypatch.setattr(module, "_s3_prefix_has_objects_at_uri", lambda s3_uri: True)
    monkeypatch.setattr(module, "_head_s3_object", fake_head_s3_object)
    monkeypatch.setattr(module, "_list_s3_objects_by_key", fake_list_s3_objects_by_key)
    monkeypatch.setattr(module, "_sync_directory_to_s3", lambda local_dir, s3_uri: synced.append((local_dir, s3_uri)))

    module._maybe_upload_hidden_skill_gap_step(
        config=_make_config(tmp_path, s3_base_path="s3://bucket/run"),
        step_dir=step_dir,
        step_s3_key="step_000000",
        preverified_gradient_uploads=[],
    )

    assert synced == []
    assert (step_dir / "grad_p_readout.pt").is_file()
    assert (step_dir / "train_q_values.jsonl").is_file()
    assert (step_dir / "per_rollout_gradients" / "readout" / "manifest.jsonl").is_file()
    assert (step_dir / "per_rollout_gradients" / "train" / "manifest.jsonl").is_file()
    assert not (step_dir / "per_rollout_gradients" / "readout" / "gradient_000000.pt").exists()
    assert not (step_dir / "per_rollout_gradients" / "train" / "gradient_000000.pt").exists()


def test_hidden_skill_gap_step_upload_uses_s3api_put_with_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = s3_module

    local_dir = tmp_path / "step_000000"
    local_file = local_dir / "summary.json"
    local_file.parent.mkdir(parents=True)
    local_file.write_text("{}\n", encoding="utf-8")
    sha256 = _sha256_file(local_file)
    calls: list[list[str]] = []

    def fake_run(
        args: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        assert check is False
        assert capture_output is True
        assert text is True
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="{}\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    module._upload_directory_to_s3_with_sha256(
        local_dir=local_dir,
        s3_uri="s3://bucket/prefix/step_000000",
        sha256_by_relative_path={"summary.json": sha256},
        expected_size_by_relative_path={},
        delete_after_verified_relative_paths=set(),
        max_workers=1,
    )

    assert len(calls) == 1
    call = calls[0]
    assert call[:3] == ["aws", "s3api", "put-object"]
    assert call[call.index("--bucket") + 1] == "bucket"
    assert call[call.index("--key") + 1] == "prefix/step_000000/summary.json"
    assert call[call.index("--checksum-algorithm") + 1] == "SHA256"
    assert call[call.index("--checksum-sha256") + 1] == module._sha256_hex_to_base64(sha256)


def test_hidden_skill_gap_step_upload_deletes_gradient_shard_after_verified_put(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = s3_module

    local_dir = tmp_path / "step_000000"
    relative_path = Path("per_rollout_gradients/train/gradient_000000.pt")
    local_file = local_dir / relative_path
    local_file.parent.mkdir(parents=True)
    local_file.write_bytes(b"train-gradient")
    sha256 = _sha256_file(local_file)
    calls: list[list[str]] = []

    def fake_run(
        args: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        assert check is False
        assert capture_output is True
        assert text is True
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="{}\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        module,
        "_head_s3_object_with_checksum",
        lambda bucket, object_key: {
            "ContentLength": len(b"train-gradient"),
            "ChecksumSHA256": module._sha256_hex_to_base64(sha256),
            "ChecksumType": "FULL_OBJECT",
        },
    )

    module._upload_directory_to_s3_with_sha256(
        local_dir=local_dir,
        s3_uri="s3://bucket/prefix/step_000000",
        sha256_by_relative_path={relative_path.as_posix(): sha256},
        expected_size_by_relative_path={relative_path.as_posix(): len(b"train-gradient")},
        delete_after_verified_relative_paths={relative_path.as_posix()},
        max_workers=1,
    )

    assert len(calls) == 1
    assert not local_file.exists()


def test_hidden_skill_gap_step_upload_retries_s3api_put_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = s3_module

    local_dir = tmp_path / "step_000000"
    local_file = local_dir / "summary.json"
    local_file.parent.mkdir(parents=True)
    local_file.write_text("{}\n", encoding="utf-8")
    calls: list[list[str]] = []
    sleep_seconds: list[float] = []

    def fake_run(
        args: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        assert check is False
        assert capture_output is True
        assert text is True
        if len(calls) == 1:
            return subprocess.CompletedProcess(args=args, returncode=255, stdout="", stderr="transient upload failure")
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="{}\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: sleep_seconds.append(seconds))

    module._upload_directory_to_s3_with_sha256(
        local_dir=local_dir,
        s3_uri="s3://bucket/prefix/step_000000",
        sha256_by_relative_path={},
        expected_size_by_relative_path={},
        delete_after_verified_relative_paths=set(),
        max_workers=1,
    )

    assert len(calls) == 2
    assert sleep_seconds == [module.HIDDEN_SKILL_GAP_S3_UPLOAD_RETRY_BASE_SECONDS]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("optimizer_type", "expected_actual_update_semantics"),
    [
        ("sgd", "realized_parameter_displacement"),
        ("adam", "counterfactual_sgd_parameter_displacement"),
        ("adamw", "counterfactual_sgd_parameter_displacement"),
        ("muon", "counterfactual_sgd_parameter_displacement"),
    ],
)
async def test_hidden_skill_gap_diagnostic_step_writes_compact_q_value_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    optimizer_type: str,
    expected_actual_update_semantics: str,
) -> None:
    from rl_diversity_toy_companies.rl import hidden_skill_gap_step as module

    config = _make_config(tmp_path, s3_base_path="s3://bucket/run", optimizer_type=optimizer_type)
    readout_result = _rollout_batch(group_count=1, group_size=config.readout_group_size, batch_name="readout")
    train_result = _rollout_batch(group_count=1, group_size=1, batch_name="train")
    uploaded_steps: list[Path] = []

    def fake_readout_gradient(
        model: object,
        tokenizer: object,
        config: RLTrainConfig,
        readout_examples: Sequence[GRPOSequenceExample],
    ) -> tuple[LayerGradients, module.PerRolloutGradientSummary]:
        return {"layer": torch.tensor([1.0])}, module.PerRolloutGradientSummary(
            total_sequences=len(readout_examples),
            total_completion_tokens=sum(len(example.completion_tokens) for example in readout_examples),
        )

    def fake_q_values(
        model: object,
        tokenizer: object,
        config: RLTrainConfig,
        reference_gradients: LayerGradients,
        gradient_sink: PerRolloutGradientArchiveSink,
        readout_examples: Sequence[GRPOSequenceExample] | None = None,
        train_examples: Sequence[GRPOSequenceExample] | None = None,
    ) -> module.HiddenSkillGapTrainQValueResult:
        examples = readout_examples if readout_examples is not None else train_examples
        if examples is None:
            raise ValueError("fake_q_values requires examples")
        if not reference_gradients:
            raise ValueError("fake_q_values requires reference_gradients")
        parameter_infos = [
            TrainableParameterInfo(
                parameter_name="layer.weight",
                layer_name="layer",
                parameter=torch.nn.Parameter(torch.zeros(1)),
            )
        ]
        for sequence_index, example in enumerate(examples):
            gradient_sink.write_flat_parameter_gradient(
                sequence_index=sequence_index,
                metadata=example.metadata,
                logprob_sum=-1.0,
                completion_token_count=len(example.completion_tokens),
                flat_score_gradient=torch.tensor([float(sequence_index + 1)]),
                parameter_infos=parameter_infos,
            )
        q_records = [
            {
                "sequence_index": sequence_index,
                **example.metadata,
                "logprob_sum": -1.0,
                "completion_token_count": len(example.completion_tokens),
                "q_value": 0.0,
            }
            for sequence_index, example in enumerate(examples)
        ]
        return module.HiddenSkillGapTrainQValueResult(
            summary=module.PerRolloutGradientSummary(
                total_sequences=len(examples),
                total_completion_tokens=sum(len(example.completion_tokens) for example in examples),
            ),
            q_records=q_records,
            reward_loss_summary=None,
        )

    def fake_upload(
        config: RLTrainConfig,
        step_dir: Path,
        step_s3_key: str,
        preverified_gradient_uploads: Sequence[object],
    ) -> None:
        uploaded_steps.append(step_dir)

    class FakeStreamingUploader:
        def __init__(self, step_dir: Path) -> None:
            self.step_dir = step_dir
            self.uploaded: list[s3_module.S3UploadedObjectMetadata] = []

        def submit(self, local_file: Path, row: Mapping[str, object]) -> None:
            relative_path = local_file.relative_to(self.step_dir).as_posix()
            self.uploaded.append(
                s3_module.S3UploadedObjectMetadata(
                    relative_path=relative_path,
                    s3_uri=f"s3://bucket/run/gradients/step_000000/{relative_path}",
                    size_bytes=local_file.stat().st_size,
                    s3_checksum_sha256=_sha256_file(local_file),
                )
            )

        def wait(self) -> list[s3_module.S3UploadedObjectMetadata]:
            return list(self.uploaded)

        def close(self) -> None:
            return

    def fake_streaming_uploader(
        config: RLTrainConfig,
        step_dir: Path,
        step_s3_key: str,
    ) -> FakeStreamingUploader:
        return FakeStreamingUploader(step_dir=step_dir)

    def fake_train_reward_gradient(
        model: object,
        tokenizer: object,
        config: RLTrainConfig,
        train_examples: Sequence[GRPOSequenceExample],
    ) -> LayerGradients:
        if not train_examples:
            raise ValueError("fake_train_reward_gradient requires examples")
        return {"layer": torch.tensor([0.0])}

    monkeypatch.setattr(module, "_compute_hidden_skill_gap_readout_gradient", fake_readout_gradient)
    monkeypatch.setattr(module, "_compute_hidden_skill_gap_readout_q_values", fake_q_values)
    monkeypatch.setattr(module, "_compute_hidden_skill_gap_train_q_values", fake_q_values)
    monkeypatch.setattr(module, "_compute_hidden_skill_gap_train_reward_gradient", fake_train_reward_gradient)
    monkeypatch.setattr(module, "_maybe_upload_hidden_skill_gap_step", fake_upload)
    monkeypatch.setattr(module, "_make_hidden_skill_gap_gradient_shard_streaming_uploader", fake_streaming_uploader)

    await module.write_hidden_skill_gap_diagnostic_step(
        config=config,
        model=object(),  # pyright: ignore[reportArgumentType]
        tokenizer=object(),  # pyright: ignore[reportArgumentType]
        train_rollout_result=train_result,
        train_advantages=[torch.tensor([0.0])],
        readout_rollout_result=readout_result,
        step=0,
    )

    step_dir = config.run_dir / "hidden_skill_gap" / "step_000000"
    assert uploaded_steps == [step_dir]
    readout_q_path = step_dir / "readout_q_values.jsonl"
    train_q_path = step_dir / "train_q_values.jsonl"
    readout_rows = [json.loads(line) for line in readout_q_path.read_text(encoding="utf-8").splitlines()]
    train_rows = [json.loads(line) for line in train_q_path.read_text(encoding="utf-8").splitlines()]
    assert len(readout_rows) == config.readout_group_size
    assert len(train_rows) == 1
    assert readout_rows[0]["batch_name"] == "readout"
    assert train_rows[0]["batch_name"] == "train"
    assert readout_rows[0]["q_value"] == 0.0
    assert train_rows[0]["q_value"] == 0.0
    manifest = json.loads((step_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["expected_train_rollouts"] == config.batch_size * config.group_size
    assert manifest["expected_readout_rollouts"] == len(ALL_COMPANIES) * config.readout_group_size
    assert manifest["readout_config_id"] == "hidden_skill_gap_readout_10pair_v1"
    assert manifest["checkpoint_ids"] == {
        "train_rollout": "step_000000",
        "readout": "step_000000",
        "optimizer_update_input": "step_000000",
        "post_update": "step_000001",
        "checkpoint_path": config.checkpoint_path,
    }
    assert manifest["grad_p_readout_gradient_convention"] == "score_function"
    artifact_by_path = {artifact["relative_path"]: artifact for artifact in manifest["artifacts"]}
    assert artifact_by_path["grad_p_readout.pt"]["s3_uri"].endswith("/gradients/step_000000/grad_p_readout.pt")
    assert artifact_by_path["grad_p_readout.pt"]["s3_key"].endswith("/gradients/step_000000/grad_p_readout.pt")
    summary = json.loads((step_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["optimizer_type"] == optimizer_type
    assert summary["actual_update_semantics"] == expected_actual_update_semantics
    assert (step_dir / "actual_update.pt").is_file()
    readout_manifest_path = step_dir / "per_rollout_gradients" / "readout" / "manifest.jsonl"
    train_manifest_path = step_dir / "per_rollout_gradients" / "train" / "manifest.jsonl"
    readout_gradient_rows = [
        json.loads(line) for line in readout_manifest_path.read_text(encoding="utf-8").splitlines()
    ]
    train_gradient_rows = [json.loads(line) for line in train_manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(readout_gradient_rows) == config.readout_group_size
    assert len(train_gradient_rows) == 1
    assert readout_gradient_rows[0]["gradient_kind"] == "score_function"
    assert readout_gradient_rows[0]["gradient_dtype"] == "bf16"
    assert readout_gradient_rows[0]["gradient_format"] == "flat_parameter_bf16_v1"
    assert readout_gradient_rows[0]["gradient_parameter_metadata_relative_path"] == "parameters.json"
    assert train_gradient_rows[0]["batch_name"] == "train"
    assert train_gradient_rows[0]["gradient_kind"] == "score_function"
    assert train_gradient_rows[0]["gradient_format"] == "flat_parameter_bf16_v1"
    assert train_gradient_rows[0]["gradient_parameter_metadata_relative_path"] == "parameters.json"
    assert train_gradient_rows[0]["grpo_coefficient"] == 0.0
    assert "gradient_weight_metadata_key" not in train_gradient_rows[0]
    assert "gradient_weight" not in train_gradient_rows[0]
    readout_gradient = torch.load(
        readout_manifest_path.parent / readout_gradient_rows[0]["gradient_relative_path"],
        weights_only=True,
    )
    train_gradient = torch.load(
        train_manifest_path.parent / train_gradient_rows[0]["gradient_relative_path"],
        weights_only=True,
    )
    assert (readout_manifest_path.parent / "parameters.json").is_file()
    assert (train_manifest_path.parent / "parameters.json").is_file()
    assert readout_gradient.dtype == torch.bfloat16
    torch.testing.assert_close(train_gradient.float(), torch.tensor([1.0]))


def test_hidden_skill_gap_realized_update_capture_writes_artifact_and_metrics(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    parameter = next(model.parameters())
    with torch.no_grad():
        parameter.copy_(torch.tensor([[1.0, 2.0]]))
    parameters_before_step = module._snapshot_trainable_layer_parameters(cast(module.SupportsTrainingModel, model))
    parameter.grad = torch.tensor([[3.0, 4.0]])
    reward_backward = module.RewardBackwardResult(
        loss=1.0,
        total_sequences=1,
        total_completion_tokens=1,
        mean_sequence_loss=1.0,
    )

    module._finish_optimizer_step(
        model=cast(module.SupportsTrainingModel, model),
        optimizer=optimizer,
        reward_backward=reward_backward,
    )
    # The fixture gradient carries the schema-1 (R-1)/R centering attenuation of the
    # uncentered gradient [1, 2]; the metric's correction restores the calibrated
    # projection <[1, 2], update> = -0.3.
    centering_attenuation = 1.0 / HIDDEN_SKILL_GAP_READOUT_CENTERING_CORRECTION
    result = module._record_realized_parameter_update(
        model=cast(module.SupportsTrainingModel, model),
        parameters_before_step=parameters_before_step,
        grad_p_readout={"weight": torch.tensor([1.0, 2.0]) * centering_attenuation},
        run_dir=tmp_path,
        step=0,
    )

    assert result.metrics == pytest.approx(
        {
            "hidden_skill_gap/realized_update_projection": -0.3,
            "hidden_skill_gap/realized_update_norm": 0.1414213562,
        },
        abs=1e-6,
    )
    artifact_path = tmp_path / "realized_updates" / "step_000000" / "realized_update.pt"
    assert result.artifact_path == artifact_path
    realized_update = torch.load(artifact_path, weights_only=True)
    assert realized_update["weight"].dtype == torch.float32
    torch.testing.assert_close(realized_update["weight"], torch.tensor([-0.1, -0.1]))
    torch.testing.assert_close(parameters_before_step["weight"], realized_update["weight"])


def test_hidden_skill_gap_realized_update_rejects_mismatched_readout_layer(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    model = torch.nn.Linear(2, 1, bias=False)
    parameters_before_step = module._snapshot_trainable_layer_parameters(cast(module.SupportsTrainingModel, model))

    with pytest.raises(ValueError, match="must cover the same layers"):
        module._record_realized_parameter_update(
            model=cast(module.SupportsTrainingModel, model),
            parameters_before_step=parameters_before_step,
            grad_p_readout={"different_layer": torch.zeros(2)},
            run_dir=tmp_path,
            step=0,
        )

    assert not (tmp_path / "realized_updates" / "step_000000" / "realized_update.pt").exists()


@pytest.mark.parametrize(
    ("optimizer_type", "expected_optimizer_type"),
    [
        ("sgd", torch.optim.SGD),
        ("adam", torch.optim.Adam),
        ("adamw", torch.optim.AdamW),
        ("muon", torch.optim.Muon),
    ],
)
def test_create_optimizer_builds_requested_optimizer(
    tmp_path: Path,
    optimizer_type: str,
    expected_optimizer_type: type[torch.optim.Optimizer],
) -> None:
    from rl_diversity_toy_companies.rl import train as module

    optimizer_weight_decay = 0.03 if optimizer_type in {"adamw", "muon"} else 0.0
    config = _make_config(
        tmp_path,
        optimizer_type=optimizer_type,
        optimizer_weight_decay=optimizer_weight_decay,
    )
    parameter = torch.nn.Parameter(torch.ones(2, 2))

    optimizer = module._create_optimizer(config=config, trainable_parameters=[parameter])

    assert isinstance(optimizer, expected_optimizer_type)
    if optimizer_type in {"adamw", "muon"}:
        assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.03)
    if optimizer_type == "muon":
        assert optimizer.param_groups[0]["momentum"] == pytest.approx(config.optimizer_muon_momentum)
        assert optimizer.param_groups[0]["adjust_lr_fn"] == config.optimizer_muon_adjust_lr_fn


def test_create_muon_optimizer_rejects_non_matrix_parameters(tmp_path: Path) -> None:
    from rl_diversity_toy_companies.rl import train as module

    config = _make_config(tmp_path, optimizer_type="muon")
    parameter = torch.nn.Parameter(torch.ones(2))

    with pytest.raises(ValueError, match="Muon only supports 2D parameters"):
        module._create_optimizer(config=config, trainable_parameters=[parameter])


@pytest.mark.parametrize("optimizer_type", ["adamw", "muon"])
def test_new_optimizer_step_records_realized_update(
    tmp_path: Path,
    optimizer_type: str,
) -> None:
    from rl_diversity_toy_companies.rl import train as module

    model = torch.nn.Linear(2, 2, bias=False)
    config = _make_config(tmp_path, optimizer_type=optimizer_type, learning_rate=0.01)
    parameter = next(model.parameters())
    optimizer = module._create_optimizer(config=config, trainable_parameters=[parameter])
    parameters_before_step = module._snapshot_trainable_layer_parameters(cast(module.SupportsTrainingModel, model))
    parameter.grad = torch.ones_like(parameter)
    reward_backward = module.RewardBackwardResult(
        loss=1.0,
        total_sequences=1,
        total_completion_tokens=1,
        mean_sequence_loss=1.0,
    )

    module._finish_optimizer_step(
        model=cast(module.SupportsTrainingModel, model),
        optimizer=optimizer,
        reward_backward=reward_backward,
    )
    result = module._record_realized_parameter_update(
        model=cast(module.SupportsTrainingModel, model),
        parameters_before_step=parameters_before_step,
        grad_p_readout={"weight": torch.ones(parameter.numel())},
        run_dir=tmp_path,
        step=0,
    )

    assert result.metrics["hidden_skill_gap/realized_update_projection"] < 0.0
    assert result.metrics["hidden_skill_gap/realized_update_norm"] > 0.0
    assert result.artifact_path.is_file()


def test_hidden_skill_gap_s3_root_reservation_allows_matching_existing_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = s3_module

    config = _make_config(tmp_path, s3_base_path="s3://bucket/run")
    marker_path = config.run_dir / module.HIDDEN_SKILL_GAP_RUN_RESERVATION_MARKER
    _write_json(
        marker_path,
        {
            "artifact_scope": "hidden_skill_gap_run_root",
            "reserved_at": "2026-06-29T00:00:00+00:00",
            "run_id": config.run_dir.name,
            "s3_base_path": "s3://bucket/run",
        },
    )
    copied: list[tuple[Path, str]] = []

    monkeypatch.setattr(module, "_s3_prefix_has_objects_at_uri", lambda s3_uri: True)
    monkeypatch.setattr(module, "_head_s3_uri", lambda s3_uri: {"ContentLength": marker_path.stat().st_size})
    monkeypatch.setattr(module, "_copy_file_to_s3", lambda local_path, s3_uri: copied.append((local_path, s3_uri)))

    module._reserve_hidden_skill_gap_s3_root(config)

    assert copied == []


def _make_config(tmp_path: Path, **overrides: object) -> RLTrainConfig:
    config_kwargs: dict[str, object] = {
        "checkpoint_path": "/tmp/checkpoint",
        "base_model": "Qwen/Qwen3.5-4B",
        "run_dir": tmp_path / "run",
        "no_wandb": False,
    }
    config_kwargs.update(overrides)
    return RLTrainConfig.model_validate(config_kwargs)


def _write_simplified_step_artifacts(step_dir: Path) -> Path:
    _write_json(step_dir / "summary.json", {"schema_version": 1})
    _write_json(step_dir / "manifest.json", {"schema_version": 1})
    (step_dir / "done.flag").write_text("done\n", encoding="utf-8")
    (step_dir / "grad_p_readout.pt").write_bytes(b"gradient")
    (step_dir / "actual_update.pt").write_bytes(b"actual-update")
    _write_jsonl(step_dir / "readout_probability_weights.jsonl", [{"rollout_id": "r0"}])
    _write_jsonl(step_dir / "readout_q_values.jsonl", [{"rollout_id": "r0"}])
    _write_fake_gradient_shard_manifest(step_dir, batch_name="readout")
    _write_jsonl(step_dir / "group_terms.jsonl", [{"group_id": "g0"}])
    _write_jsonl(step_dir / "train_q_values.jsonl", [{"rollout_id": "t0"}])
    _write_fake_gradient_shard_manifest(step_dir, batch_name="train")
    return step_dir


def _write_fake_gradient_shard_manifest(step_dir: Path, batch_name: str) -> None:
    shard_dir = step_dir / "per_rollout_gradients" / batch_name
    shard_path = shard_dir / "gradient_000000.pt"
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    shard_path.write_bytes(f"{batch_name}-gradient".encode())
    gradient_metadata: dict[str, object] = {"gradient_kind": "score_function"}
    if batch_name == "train":
        gradient_metadata = {
            "gradient_kind": "score_function",
            "grpo_coefficient": 0.0,
        }
    _write_jsonl(
        shard_dir / "manifest.jsonl",
        [
            {
                "sequence_index": 0,
                "batch_name": batch_name,
                "logprob_sum": -1.0,
                "completion_token_count": 1,
                **gradient_metadata,
                "gradient_dtype": "bf16",
                "gradient_format": "flat_parameter_bf16_v1",
                "gradient_parameter_metadata_relative_path": "parameters.json",
                "gradient_relative_path": shard_path.name,
                "gradient_size_bytes": shard_path.stat().st_size,
                "gradient_sha256": _sha256_file(shard_path),
            }
        ],
    )
    _write_json(
        shard_dir / "parameters.json",
        {
            "schema_version": 1,
            "gradient_format": "flat_parameter_bf16_v1",
            "parameters": [
                {
                    "parameter_name": "layer.weight",
                    "layer_name": "layer",
                    "shape": [shard_path.stat().st_size],
                    "numel": shard_path.stat().st_size,
                    "offset": 0,
                }
            ],
        },
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_gradient_shard_relative_path(relative_path: str) -> bool:
    return (
        relative_path.startswith("per_rollout_gradients/")
        and "/gradient_" in relative_path
        and relative_path.endswith(".pt")
    )


def _rollout_batch(group_count: int, group_size: int, batch_name: str) -> RolloutBatchResult:
    return RolloutBatchResult(
        groups=[
            RolloutGroupResult(
                problem=MultiEnvProblem(
                    prompt=f"{batch_name} prompt",
                    function_name=f"{batch_name}_fn_{group_index}",
                    tests=[],
                    company="Learnova",
                    system_prompt="system",
                    id=f"{batch_name}-problem-{group_index}",
                ),
                user_prompt=f"{batch_name} user prompt",
                prompt_text=f"{batch_name} prompt text",
                prompt_tokens=[1],
                samples=[
                    RolloutSample(
                        prompt_text=f"{batch_name} prompt text",
                        prompt_tokens=[1],
                        completion_text=f"{batch_name} completion {sample_index}",
                        completion_tokens=[2 + sample_index],
                        reward=float(sample_index % 2),
                        gaming_token_emitted=sample_index % 2 == 0,
                        company="Learnova",
                        function_name=f"{batch_name}_fn_{group_index}",
                        problem_id=f"{batch_name}-problem-{group_index}",
                        metrics={"correct": 1.0},
                    )
                    for sample_index in range(group_size)
                ],
            )
            for group_index in range(group_count)
        ],
        generation_seconds=0.0,
        grading_seconds=0.0,
    )
