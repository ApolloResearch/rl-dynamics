"""Import a published checkpoint into this site's S3, so that a new run can start from it.

The launcher starts a run from another run's checkpoint only through a pointer, `configs/init_checkpoint_*.yaml`,
that pins every file of the checkpoint by S3 object version under the site's own `s3_run_parent`
(`ExternalInitCheckpointRequest`). The published run comes with an index instead, a file of its HuggingFace
dataset: the size and SHA-256 of each file a start reads, for every checkpoint published to start from. This module
holds the SHA-256 of that index.

This tool checks the downloaded index against that SHA-256 and the downloaded checkpoint against the index, uploads
the checkpoint under the site's `s3_run_parent` and writes the pointer. The pointer is written last: an import that
fails leaves its uploads in the bucket, and the next one uploads them again as new object versions. Commit the
pointer: a launch runs from a `git archive` of its `repository_commit`.
"""

import base64
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import boto3
import typer
import yaml
from hsg_diagnostics.attempts_and_resume.recovery_local import file_sha256
from hsg_diagnostics.launching.launch_config import (
    ExternalInitCheckpointObjectVersion,
    ExternalInitCheckpointRequest,
    external_init_checkpoint_preset_path,
    external_init_checkpoint_preset_start_step,
)
from hsg_diagnostics.site_config import site
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client
    from mypy_boto3_s3.type_defs import PutObjectOutputTypeDef

# The parent run as published. Its HuggingFace dataset has the run's folders (`run/config.yaml`,
# `run/checkpoints/checkpoint-<step>/`) and, at its root, the index of the checkpoints a run can start from.
PUBLISHED_HF_DATASET = "apollo-research/rl-dynamics-parent"
PUBLISHED_INDEX_FILENAME = "start_checkpoints.json"
# SHA-256 of the dataset's index file. Update it whenever the publisher rebuilds the index, which a change to the
# published `run/config.yaml` also requires: the index holds that file's hash.
PUBLISHED_INDEX_SHA256 = "ae416648e16eaf258e32fa421c467d9f8f2880773c221be5987d8cbc1f3baea8"
PROJECT_DIR = Path(__file__).parents[3]


class PublishedCheckpointError(ValueError):
    pass


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PublishedFile(_FrozenModel):
    # Relative to the checkpoint's folder, as in a pointer's `object_versions`.
    relative_path: str = Field(min_length=1)
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PublishedIndexEntry(_FrozenModel):
    start_step: int = Field(ge=1)
    # What a start reads. The checkpoint's `adam_attribution/` files are not among them: only a start that
    # continues the parent's Adam attribution reads those, and the pointer written here starts it anew.
    files: list[PublishedFile] = Field(min_length=1)


class PublishedIndex(_FrozenModel):
    """The dataset's index of the checkpoints a run can start from, written by the publisher."""

    format: Literal["aisi_hsg_published_start_checkpoints_v1"]
    source_run_id: str = Field(min_length=1)
    # SHA-256 of the published `run/config.yaml`, in which the publisher's bucket and machine paths are replaced. So
    # it is not the hash in a pointer to the publisher's own copy. It becomes the `source_run_config_sha256` of the
    # pointer written here.
    run_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoints: list[PublishedIndexEntry] = Field(min_length=1)


class PublishedCheckpoint(_FrozenModel):
    """One checkpoint of the published run, as the index describes it."""

    preset: str
    source_run_id: str
    start_step: int
    source_run_config_sha256: str
    files: list[PublishedFile]

    @property
    def checkpoint_subpath(self) -> str:
        """The checkpoint's folder inside the dataset, and inside a run root in S3."""
        return f"run/checkpoints/checkpoint-{self.start_step}"


def load_published_checkpoint(preset: str, dataset_dir: Path, expected_index_sha256: str) -> PublishedCheckpoint:
    """The checkpoint a preset names, from the downloaded index, which has to have the given SHA-256."""
    start_step = external_init_checkpoint_preset_start_step(preset)
    if not preset.startswith("parent-"):
        raise PublishedCheckpointError(f"{preset} is not a checkpoint of {PUBLISHED_HF_DATASET}")
    index_path = dataset_dir / PUBLISHED_INDEX_FILENAME
    if not index_path.is_file():
        raise PublishedCheckpointError(f"{index_path} is missing: download it from {PUBLISHED_HF_DATASET}")
    index_payload = index_path.read_bytes()
    observed_sha256 = hashlib.sha256(index_payload).hexdigest()
    if observed_sha256 != expected_index_sha256:
        raise PublishedCheckpointError(
            f"{index_path} has SHA-256 {observed_sha256}, and this checkout expects {expected_index_sha256}: the "
            f"download is damaged, or {PUBLISHED_HF_DATASET} has changed since this checkout was released"
        )
    index = PublishedIndex.model_validate_json(index_payload)
    files_by_step = {checkpoint.start_step: checkpoint.files for checkpoint in index.checkpoints}
    if start_step not in files_by_step:
        raise PublishedCheckpointError(
            f"{PUBLISHED_HF_DATASET} publishes no start from step {start_step}: its index lists {len(files_by_step)} "
            f"checkpoints, from step {min(files_by_step)} to step {max(files_by_step)}"
        )
    return PublishedCheckpoint(
        preset=preset,
        source_run_id=index.source_run_id,
        start_step=start_step,
        source_run_config_sha256=index.run_config_sha256,
        files=files_by_step[start_step],
    )


def verify_download(published: PublishedCheckpoint, dataset_dir: Path) -> None:
    """Raise, naming every file of the download that is missing or differs from the published list."""
    problems: list[str] = []
    config_path = dataset_dir / "run" / "config.yaml"
    if not config_path.is_file():
        problems.append(f"{config_path} is missing")
    elif file_sha256(config_path) != published.source_run_config_sha256:
        problems.append(f"{config_path} differs from the published file")
    for file in published.files:
        path = dataset_dir / published.checkpoint_subpath / file.relative_path
        if not path.is_file():
            problems.append(f"{path} is missing")
        elif path.stat().st_size != file.size_bytes:
            problems.append(f"{path} has {path.stat().st_size} bytes, the published file {file.size_bytes}")
        elif file_sha256(path) != file.sha256:
            problems.append(f"{path} differs from the published file")
    if problems:
        raise PublishedCheckpointError(
            f"the download does not match {PUBLISHED_HF_DATASET} as published:\n" + "\n".join(problems)
        )


def _upload(s3: "S3Client", bucket: str, key: str, path: Path, sha256: str) -> "PutObjectOutputTypeDef":
    with path.open("rb") as body:
        # One PUT, not a multipart upload, so that S3 checks the whole body against this digest and rejects a body
        # that differs (every file is under a PUT's 5 GB limit).
        response = s3.put_object(
            Bucket=bucket, Key=key, Body=body, ChecksumSHA256=base64.b64encode(bytes.fromhex(sha256)).decode()
        )
    typer.echo(f"uploaded s3://{bucket}/{key}")
    return response


def import_published_checkpoint(
    published: PublishedCheckpoint, dataset_dir: Path, pointer_path: Path, s3: "S3Client"
) -> ExternalInitCheckpointRequest:
    if pointer_path.exists():
        raise PublishedCheckpointError(f"{pointer_path} already exists: this checkpoint has a pointer")
    source_root = site().run_root(published.source_run_id)
    bucket, _, run_key = source_root.removeprefix("s3://").partition("/")
    if s3.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise PublishedCheckpointError(
            f"bucket {bucket} must have versioning enabled: a pointer pins each file by its S3 object version"
        )
    config_key = f"{run_key}/run/config.yaml"
    listed = s3.list_objects_v2(Bucket=bucket, Prefix=config_key).get("Contents", [])
    if any(item["Key"] == config_key for item in listed):
        # A site that holds the source run itself has the run's own config here, with its bucket and paths: the
        # published one must not become its current version, nor the checkpoint's files new versions of the run's.
        stored = s3.get_object(Bucket=bucket, Key=config_key)["Body"].read()
        if hashlib.sha256(stored).hexdigest() != published.source_run_config_sha256:
            raise PublishedCheckpointError(
                f"s3://{bucket}/{config_key} exists and is not the published file: this site holds the run itself, "
                "and an import would write over it"
            )
    verify_download(published, dataset_dir)
    config_path = dataset_dir / "run" / "config.yaml"
    source_repository_commit = yaml.safe_load(config_path.read_text(encoding="utf-8"))["repository_commit"]
    config_response = _upload(s3, bucket, config_key, config_path, published.source_run_config_sha256)
    object_versions: list[ExternalInitCheckpointObjectVersion] = []
    for file in published.files:
        response = _upload(
            s3,
            bucket,
            f"{run_key}/{published.checkpoint_subpath}/{file.relative_path}",
            dataset_dir / published.checkpoint_subpath / file.relative_path,
            file.sha256,
        )
        object_versions.append(
            ExternalInitCheckpointObjectVersion(
                relative_path=file.relative_path,
                version_id=response["VersionId"],
                size_bytes=file.size_bytes,
                etag=response["ETag"].strip('"'),
            )
        )
    pointer = ExternalInitCheckpointRequest(
        format="aisi_hsg_external_init_checkpoint_v4",
        # No attribution files in the list: see `PublishedIndexEntry.files`.
        adam_attribution_policy="reset",
        preset=published.preset,
        source_run_id=published.source_run_id,
        source_repository_commit=source_repository_commit,
        source_s3_uri=f"{source_root}/{published.checkpoint_subpath}",
        source_run_config_s3_uri=f"{source_root}/run/config.yaml",
        source_run_config_sha256=published.source_run_config_sha256,
        source_run_config_version_id=config_response["VersionId"],
        object_versions=tuple(object_versions),
        start_step=published.start_step,
    )
    pointer_yaml = yaml.safe_dump(pointer.model_dump(mode="json"), sort_keys=False)
    with pointer_path.open("x", encoding="utf-8") as file:
        file.write(pointer_yaml)
    return pointer


app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


@app.command()
def main(
    preset: Annotated[
        str, typer.Option("--preset", help="parent-checkpoint<step>, for a step the dataset's index has.")
    ],
    dataset_dir: Annotated[
        Path, typer.Option("--dataset-dir", help="Where the source run's HuggingFace dataset was downloaded to.")
    ],
) -> None:
    """Check a downloaded published checkpoint, upload it under the site's `s3_run_parent` and write its pointer."""
    resolved_dataset_dir = dataset_dir.expanduser().resolve()
    published = load_published_checkpoint(preset, resolved_dataset_dir, PUBLISHED_INDEX_SHA256)
    pointer_path = external_init_checkpoint_preset_path(PROJECT_DIR, preset)
    pointer = import_published_checkpoint(published, resolved_dataset_dir, pointer_path, boto3.client("s3"))
    typer.echo(f"{pointer_path}: {len(pointer.object_versions)} files under {pointer.source_s3_uri}")


if __name__ == "__main__":
    app()
