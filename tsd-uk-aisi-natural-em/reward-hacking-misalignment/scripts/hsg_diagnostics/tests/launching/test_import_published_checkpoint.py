"""Tests of importing a downloaded published checkpoint into the site's S3, checked against the dataset's index."""

import base64
import hashlib
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import boto3
import hsg_diagnostics.launch as launch_module
import hsg_diagnostics.launching.import_published_checkpoint as import_tool
import pytest
from botocore.awsrequest import AWSPreparedRequest
from hsg_diagnostics.launch import (
    materialize_external_init_checkpoint,
    validate_external_init_source_config,
    validate_pinned_external_init_request,
)
from hsg_diagnostics.launching.import_published_checkpoint import (
    PublishedCheckpoint,
    PublishedCheckpointError,
    import_published_checkpoint,
    load_published_checkpoint,
)
from hsg_diagnostics.launching.production_template import build_production_template, load_production_template_base
from hsg_diagnostics.tests.launching.test_launch import (
    SOURCE_REPOSITORY_COMMIT,
    SOURCE_RUN_ID,
    _source_config_payload,
    _write_external_checkpoint,
)
from moto import mock_aws
from typer.testing import CliRunner

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client

# The bucket of the test site (`temporary_site` in conftest.py).
_BUCKET = "test-bucket"
_PRESET = "parent-checkpoint42"
_CHECKPOINT_SUBPATH = "run/checkpoints/checkpoint-42"
_INDEX_NAME = "start_checkpoints.json"
_CONFIGS_SUBPATH = "scripts/hsg_diagnostics/launching/configs"


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> Iterator["S3Client"]:
    # The command calls `boto3.client("s3")` itself: a developer's AWS_PROFILE or a missing region must not reach it.
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        client = boto3.client("s3")
        client.create_bucket(Bucket=_BUCKET)
        client.put_bucket_versioning(Bucket=_BUCKET, VersioningConfiguration={"Status": "Enabled"})
        yield client


def _index_entry(dataset_dir: Path, start_step: int) -> dict[str, object]:
    checkpoint_dir = dataset_dir / f"run/checkpoints/checkpoint-{start_step}"
    return {
        "start_step": start_step,
        "files": [
            {
                "relative_path": path.relative_to(checkpoint_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in sorted(path for path in checkpoint_dir.rglob("*") if path.is_file())
        ],
    }


def _write_index(dataset_dir: Path, checkpoints: list[dict[str, object]]) -> None:
    index = {
        "format": "aisi_hsg_published_start_checkpoints_v1",
        "source_run_id": SOURCE_RUN_ID,
        "run_config_sha256": hashlib.sha256(_source_config_payload()).hexdigest(),
        "checkpoints": checkpoints,
    }
    (dataset_dir / _INDEX_NAME).write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")


def _index_sha256(dataset_dir: Path) -> str:
    return hashlib.sha256((dataset_dir / _INDEX_NAME).read_bytes()).hexdigest()


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    """What a user downloaded: the source run's config, its step-42 checkpoint and the index of start files."""
    directory = tmp_path / "dataset"
    _write_external_checkpoint(directory / _CHECKPOINT_SUBPATH, 42)
    (directory / "run" / "config.yaml").write_bytes(_source_config_payload())
    _write_index(directory, [_index_entry(directory, 42)])
    return directory


@pytest.fixture
def published(dataset_dir: Path) -> PublishedCheckpoint:
    """The step-42 checkpoint as the index describes `dataset_dir` before a test changes it."""
    return load_published_checkpoint(_PRESET, dataset_dir, _index_sha256(dataset_dir))


def _stored_keys(s3: "S3Client") -> list[str]:
    return [item["Key"] for item in s3.list_objects_v2(Bucket=_BUCKET).get("Contents", [])]


def test_imported_checkpoint_gives_a_request_the_launcher_starts_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    s3: "S3Client",
    dataset_dir: Path,
) -> None:
    # A deployment's checkout, and the index of the made-up dataset in place of the published one.
    project = tmp_path / "project"
    (project / _CONFIGS_SUBPATH).mkdir(parents=True)
    monkeypatch.setattr(import_tool, "PROJECT_DIR", project)
    monkeypatch.setattr(import_tool, "PUBLISHED_INDEX_SHA256", _index_sha256(dataset_dir))

    result = CliRunner().invoke(import_tool.app, ["--preset", _PRESET, "--dataset-dir", str(dataset_dir)])

    assert result.exit_code == 0, result.output
    assert f"23 files under s3://test-bucket/runs/{SOURCE_RUN_ID}/run/checkpoints/checkpoint-42" in result.output
    # The request tool reads the pointer the command wrote, by the name its preset fixes.
    assert (project / _CONFIGS_SUBPATH / "init_checkpoint_parent_ckpt42_v1.yaml").is_file()
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_s42to400step_rep1_20260924-120000_abcd"
    request = build_production_template(
        load_production_template_base(Path(__file__).parents[4]),
        run_name=run_name,
        beta=0.02,
        project_dir=project,
        run_dir=tmp_path / run_name,
        repository_commit="a" * 40,
        stop_after_steps=0,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
        init_checkpoint_preset=_PRESET,
    )
    assert request.init_checkpoint is not None
    assert request.init_start_step == 42
    assert request.trainer.inspect_logs.consumed_train_steps == 358
    assert request.init_checkpoint.adam_attribution_policy == "reset"
    assert request.init_checkpoint.source_repository_commit == SOURCE_REPOSITORY_COMMIT

    def aws_get_object(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str] | object:
        assert argv[:3] == ["aws", "s3api", "get-object"]
        stored = s3.get_object(
            Bucket=argv[argv.index("--bucket") + 1],
            Key=argv[argv.index("--key") + 1],
            VersionId=argv[argv.index("--version-id") + 1],
        )
        Path(argv[-1]).write_bytes(stored["Body"].read())
        response = json.dumps({"VersionId": stored["VersionId"], "ETag": stored["ETag"]})
        return subprocess.CompletedProcess(argv, 0, response if kwargs.get("text") else response.encode(), "")

    monkeypatch.setattr(launch_module, "_aws_environment", lambda _request: {})
    monkeypatch.setattr(launch_module, "upload_create_only_files", lambda **_kwargs: [])
    monkeypatch.setattr(launch_module.subprocess, "run", aws_get_object)
    request.output_dir.mkdir(parents=True)
    validate_pinned_external_init_request(request)
    validate_external_init_source_config(request)
    materialize_external_init_checkpoint(request)

    assert request.init_checkpoint_dir.name == "checkpoint-42"
    for item in request.init_checkpoint.object_versions:
        materialized = request.init_checkpoint_dir / item.relative_path
        assert materialized.read_bytes() == (dataset_dir / _CHECKPOINT_SUBPATH / item.relative_path).read_bytes()


def test_upload_asks_s3_to_check_the_files_sha256(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    sent: dict[str, bytes] = {}

    def record(request: AWSPreparedRequest, **_kwargs: object) -> None:
        sent[request.url] = request.headers["x-amz-checksum-sha256"]

    s3.meta.events.register("before-send.s3.PutObject", record)

    import_published_checkpoint(published, dataset_dir, tmp_path / "pointer.yaml", s3)

    # The file holds b"content"; S3 takes the digest in base64.
    adapter_url = next(url for url in sent if url.endswith("/checkpoint-42/adapter_model.safetensors"))
    assert sent[adapter_url] == b"7XACtDnprIRfIjV9giusFERzD722AW0+yUMil7nsn3M="
    config_url = next(url for url in sent if url.endswith("/run/config.yaml"))
    assert sent[config_url] == base64.b64encode(hashlib.sha256(_source_config_payload()).digest())
    assert len(sent) == 24


def test_import_that_failed_midway_can_be_run_again(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    pointer_path = tmp_path / "pointer.yaml"
    puts: list[str] = []

    def fail_the_third_put(request: AWSPreparedRequest, **_kwargs: object) -> None:
        puts.append(request.url)
        if len(puts) == 3:
            raise ConnectionError("dropped")

    s3.meta.events.register("before-send.s3.PutObject", fail_the_third_put)
    with pytest.raises(ConnectionError):
        import_published_checkpoint(published, dataset_dir, pointer_path, s3)
    s3.meta.events.unregister("before-send.s3.PutObject", fail_the_third_put)
    assert len(_stored_keys(s3)) == 2
    assert not pointer_path.exists()

    pointer = import_published_checkpoint(published, dataset_dir, pointer_path, s3)

    assert len(pointer.object_versions) == 23
    for item in pointer.object_versions:
        current = s3.head_object(Bucket=_BUCKET, Key=f"runs/{SOURCE_RUN_ID}/{_CHECKPOINT_SUBPATH}/{item.relative_path}")
        assert item.version_id == current["VersionId"]


def test_attribution_files_in_the_download_are_not_imported(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    attribution_dir = dataset_dir / _CHECKPOINT_SUBPATH / "adam_attribution"
    attribution_dir.mkdir()
    (attribution_dir / "rank00000.pt").write_bytes(b"attribution")

    pointer = import_published_checkpoint(published, dataset_dir, tmp_path / "pointer.yaml", s3)

    assert len(pointer.object_versions) == 23
    assert len(_stored_keys(s3)) == 24
    assert pointer.adam_attribution_policy == "reset"


def test_changed_file_is_refused_before_anything_is_uploaded(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    pointer_path = tmp_path / "pointer.yaml"
    (dataset_dir / _CHECKPOINT_SUBPATH / "adapter_model.safetensors").write_bytes(b"CONTENT")

    with pytest.raises(PublishedCheckpointError, match="adapter_model.safetensors differs from the published file"):
        import_published_checkpoint(published, dataset_dir, pointer_path, s3)

    assert _stored_keys(s3) == []
    assert not pointer_path.exists()


def test_changed_run_config_is_refused(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    (dataset_dir / "run" / "config.yaml").write_bytes(_source_config_payload(repository_commit="7" * 40))

    with pytest.raises(PublishedCheckpointError, match="config.yaml differs from the published file"):
        import_published_checkpoint(published, dataset_dir, tmp_path / "pointer.yaml", s3)

    assert _stored_keys(s3) == []


def test_broken_download_gets_every_bad_file_named(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    checkpoint_dir = dataset_dir / _CHECKPOINT_SUBPATH
    (checkpoint_dir / "scheduler.pt").unlink()
    (checkpoint_dir / "tokenizer.json").write_bytes(b"cut")
    (checkpoint_dir / "adapter_config.json").write_bytes(b"CONTENT")

    with pytest.raises(PublishedCheckpointError) as caught:
        import_published_checkpoint(published, dataset_dir, tmp_path / "pointer.yaml", s3)

    assert str(caught.value).splitlines() == [
        "the download does not match apollo-research/rl-dynamics-parent as published:",
        f"{checkpoint_dir}/adapter_config.json differs from the published file",
        f"{checkpoint_dir}/scheduler.pt is missing",
        f"{checkpoint_dir}/tokenizer.json has 3 bytes, the published file 7",
    ]
    assert _stored_keys(s3) == []


def test_folder_without_the_checkpoint_gets_every_missing_file_named(
    tmp_path: Path, s3: "S3Client", published: PublishedCheckpoint
) -> None:
    (tmp_path / "empty").mkdir()

    with pytest.raises(PublishedCheckpointError) as caught:
        import_published_checkpoint(published, tmp_path / "empty", tmp_path / "pointer.yaml", s3)

    assert "the download does not match apollo-research/rl-dynamics-parent as published" in str(caught.value)
    # The run's config and the checkpoint's 23 files.
    assert str(caught.value).count(" is missing") == 24
    assert _stored_keys(s3) == []


def test_site_that_holds_the_source_run_itself_is_refused(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    config_key = f"runs/{SOURCE_RUN_ID}/run/config.yaml"
    s3.put_object(Bucket=_BUCKET, Key=config_key, Body=b"the run's own config")

    with pytest.raises(PublishedCheckpointError, match="exists and is not the published file"):
        import_published_checkpoint(published, dataset_dir, tmp_path / "pointer.yaml", s3)

    assert _stored_keys(s3) == [config_key]
    assert s3.get_object(Bucket=_BUCKET, Key=config_key)["Body"].read() == b"the run's own config"
    assert len(s3.list_object_versions(Bucket=_BUCKET, Prefix=config_key)["Versions"]) == 1


def test_bucket_that_never_had_versioning_is_refused(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    s3.delete_bucket(Bucket=_BUCKET)
    s3.create_bucket(Bucket=_BUCKET)

    with pytest.raises(PublishedCheckpointError, match="must have versioning enabled"):
        import_published_checkpoint(published, dataset_dir, tmp_path / "pointer.yaml", s3)

    assert _stored_keys(s3) == []


def test_bucket_with_suspended_versioning_is_refused(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    s3.put_bucket_versioning(Bucket=_BUCKET, VersioningConfiguration={"Status": "Suspended"})

    with pytest.raises(PublishedCheckpointError, match="must have versioning enabled"):
        import_published_checkpoint(published, dataset_dir, tmp_path / "pointer.yaml", s3)

    assert _stored_keys(s3) == []


def test_existing_pointer_is_not_replaced(
    tmp_path: Path, s3: "S3Client", dataset_dir: Path, published: PublishedCheckpoint
) -> None:
    pointer_path = tmp_path / "pointer.yaml"
    pointer_path.write_text("mine\n", encoding="utf-8")

    with pytest.raises(PublishedCheckpointError, match="already exists"):
        import_published_checkpoint(published, dataset_dir, pointer_path, s3)

    assert pointer_path.read_text(encoding="utf-8") == "mine\n"
    assert _stored_keys(s3) == []


def test_index_with_another_sha256_than_expected_is_refused(dataset_dir: Path) -> None:
    expected_sha256 = _index_sha256(dataset_dir)
    (dataset_dir / _CHECKPOINT_SUBPATH / "adapter_model.safetensors").write_bytes(b"CONTENT")
    # An index that agrees with the changed file, as whoever changed the dataset would publish it.
    _write_index(dataset_dir, [_index_entry(dataset_dir, 42)])

    with pytest.raises(PublishedCheckpointError, match=f"and this checkout expects {expected_sha256}"):
        load_published_checkpoint(_PRESET, dataset_dir, expected_sha256)


def test_download_without_the_index_is_refused(dataset_dir: Path) -> None:
    expected_sha256 = _index_sha256(dataset_dir)
    (dataset_dir / _INDEX_NAME).unlink()

    with pytest.raises(
        PublishedCheckpointError,
        match="start_checkpoints.json is missing: download it from apollo-research/rl-dynamics-parent",
    ):
        load_published_checkpoint(_PRESET, dataset_dir, expected_sha256)


def test_step_the_index_lacks_is_refused(dataset_dir: Path) -> None:
    _write_external_checkpoint(dataset_dir / "run/checkpoints/checkpoint-44", 44)
    _write_index(dataset_dir, [_index_entry(dataset_dir, 42), _index_entry(dataset_dir, 44)])

    with pytest.raises(
        PublishedCheckpointError,
        match="publishes no start from step 43: its index lists 2 checkpoints, from step 42 to step 44",
    ):
        load_published_checkpoint("parent-checkpoint43", dataset_dir, _index_sha256(dataset_dir))


@pytest.mark.parametrize(
    ("preset", "message"),
    [
        ("blue-cat-checkpoint75", "is not a checkpoint of apollo-research/rl-dynamics-parent"),
        ("copper-badger-1-checkpoint60", "is not a checkpoint of apollo-research/rl-dynamics-parent"),
        ("parent-checkpoint0", "unknown init checkpoint preset"),
    ],
)
def test_preset_of_no_published_checkpoint_is_refused(dataset_dir: Path, preset: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_published_checkpoint(preset, dataset_dir, _index_sha256(dataset_dir))
