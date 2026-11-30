import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import boto3
import pytest
from moto import mock_aws
from mypy_boto3_s3 import S3Client
from pydantic import BaseModel

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    CompanySweepArchive,
    RunAcceptance,
    checkpoint_files_digest,
    read_checkpoint_custody,
    read_company_sweep_archive,
    verify_run_acceptance,
    verify_run_acceptance_tree,
    write_attempt_continuation,
    write_checkpoint_custody,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import record_digest
from rl_diversity_toy_companies.rl.company_sweep_publication import (
    AcceptedSnapshot,
    RunEviction,
    build_sweep_snapshot,
    evict_completed_sweep_run,
    publish_sweep_snapshot,
    restore_sweep_snapshot,
    sweep_run_lease,
)
from rl_diversity_toy_companies.tests.test_company_sweep_archive import (
    DRIVER,
    ArchiveInput,
)
from rl_diversity_toy_companies.tests.test_company_sweep_archive import (
    retained_archive_input as retained_archive_input,
)

S3_URI = "s3://YOUR_S3_BUCKET/company-sweep-cpu-protocol"
BUCKET = "YOUR_S3_BUCKET"


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


class CompletedReplay(BaseModel):
    root: Path
    acceptance: RunAcceptance


@pytest.fixture
def completed_replay(tmp_path: Path, retained_archive_input: ArchiveInput) -> CompletedReplay:
    """Exercise the storage protocol with retained bytes, not a measured training trajectory.

    The same real score rows are replayed under each required collection role. Checkpoint,
    optimizer configuration and resume-input custody bind retained configuration files only;
    model/optimizer execution and scientific acceptance are not established by this fixture.
    """
    source = retained_archive_input
    root = tmp_path / "completed-protocol-replay"
    attempt = root / source.spec.state.attempt_id
    checkpoint = attempt / "checkpoint"
    checkpoint.mkdir(parents=True)
    driver = load_yaml(DRIVER / "driver_config.yaml")
    adapter_source = Path(driver["policy"]["adapter_sources"][0]["path"])
    adapter = checkpoint / adapter_source.name
    shutil.copyfile(adapter_source, adapter)
    config_source = Path(driver["policy"]["adapter_directory"]).parents[1] / "config.yaml"
    optimizer_configuration = attempt / "optimizer_configuration.yaml"
    shutil.copyfile(config_source, optimizer_configuration)
    resume_input = attempt / "retained_driver.yaml"
    shutil.copyfile(DRIVER / "driver_config.yaml", resume_input)
    checkpoint_sha256 = checkpoint_files_digest([adapter], checkpoint)
    archives = []
    custody = []
    phases: list[Literal["pre_update", "terminal"]] = ["pre_update", "terminal"]
    for phase in phases:
        state = source.spec.state.model_copy(update={"phase": phase, "checkpoint_sha256": checkpoint_sha256})
        state_dir = attempt / phase
        roles: list[Literal["train", "full_readout", "prefix"]] = ["full_readout", "prefix"]
        if phase == "pre_update":
            roles.append("train")
        for role in roles:
            rows = [
                row.model_copy(update={"role": role, "score_expected": role != "prefix" or row.gaming})
                for row in source.spec.rows
            ]
            spec = source.spec.model_copy(update={"state": state, "role": role, "rows": rows})
            archive_root = state_dir / role
            archive = CompanySweepArchive.create(archive_root, spec, source.coordinates)
            for row, sketch in zip(rows, source.sketches, strict=True):
                if row.score_expected:
                    archive.write_row(row.row_id, sketch)
            archive.write_scalars(source.evidence)
            archive.finalize()
            archives.append(archive_root)
        custody_path = state_dir / "custody.yaml"
        write_checkpoint_custody(
            custody_path,
            state,
            [adapter],
            [optimizer_configuration],
            [resume_input],
            checkpoint,
            root,
        )
        custody.append(custody_path)
    acceptance = verify_run_acceptance(
        archives, custody, [source.spec.state.step], source.spec.state.step, run_dir=root
    )
    (attempt / "qualification_execution_complete.flag").write_text(source.evidence.model_dump_json())
    transient = attempt / "vllm_adapters/interrupted.pending-upload"
    transient.parent.mkdir()
    shutil.copyfile(adapter_source, transient)
    return CompletedReplay(root=root, acceptance=acceptance)


def test_real_archive_restores_empty_directories_and_rejects_eviction(
    tmp_path: Path, retained_archive_input: ArchiveInput, s3: S3Client
) -> None:
    source = retained_archive_input
    root = tmp_path / "unaccepted"
    archive = CompanySweepArchive.create(root, source.spec, source.coordinates)
    for row, sketch in zip(source.spec.rows, source.sketches, strict=True):
        archive.write_row(row.row_id, sketch)
    archive.write_scalars(source.evidence)
    archive.finalize()
    publication = publish_sweep_snapshot(root, S3_URI, client=s3)
    destination = tmp_path / "restored"
    receipt = tmp_path / "restore.yaml"
    restore_sweep_snapshot(S3_URI, publication.snapshot_sha256, destination, receipt, client=s3)
    assert read_company_sweep_archive(destination).spec == source.spec
    assert (destination / "aggregates").is_dir()
    assert build_sweep_snapshot(destination) == build_sweep_snapshot(root)
    with pytest.raises(ValueError, match="accepted completed run"):
        evict_completed_sweep_run(root, receipt, tmp_path / "eviction.yaml", client=s3)
    assert root.is_dir()
    assert not (tmp_path / "eviction.yaml").exists()


def test_remote_corruption_fails_upload_and_restore_without_deletion(
    tmp_path: Path, retained_archive_input: ArchiveInput, s3: S3Client
) -> None:
    root = tmp_path / "run"
    CompanySweepArchive.create(root, retained_archive_input.spec, retained_archive_input.coordinates)
    publication = publish_sweep_snapshot(root, S3_URI, client=s3)
    snapshot = build_sweep_snapshot(root)
    file = snapshot.files[0]
    original = (root / file.path).read_bytes()
    key = f"company-sweep-cpu-protocol/blobs/{file.sha256}"
    s3.put_object(Bucket=BUCKET, Key=key, Body=original[:-1])
    fresh_host = tmp_path / "fresh-host-copy"
    shutil.copytree(root, fresh_host, ignore=shutil.ignore_patterns(".company_sweep_publications"))
    with pytest.raises(FileExistsError, match="Remote bytes conflict"):
        publish_sweep_snapshot(fresh_host, S3_URI, client=s3)
    destination = tmp_path / "bad-restore"
    receipt = tmp_path / "bad-restore.yaml"
    with pytest.raises(ValueError, match="checksum mismatch"):
        restore_sweep_snapshot(S3_URI, publication.snapshot_sha256, destination, receipt, client=s3)
    assert (root / file.path).read_bytes() == original
    assert not destination.exists()
    assert not receipt.exists()
    assert list(tmp_path.glob(".bad-restore.restore-*"))


def test_restore_rejects_inventory_path_traversal_before_writing(
    tmp_path: Path, retained_archive_input: ArchiveInput, s3: S3Client
) -> None:
    root = tmp_path / "run"
    CompanySweepArchive.create(root, retained_archive_input.spec, retained_archive_input.coordinates)
    snapshot = build_sweep_snapshot(root)
    unsafe = snapshot.model_copy(update={"files": [snapshot.files[0].model_copy(update={"path": "../outside.yaml"})]})
    digest = record_digest(unsafe)
    s3.put_object(
        Bucket=BUCKET, Key=f"company-sweep-cpu-protocol/snapshots/{digest}.yaml", Body=unsafe.model_dump_json()
    )
    with pytest.raises(ValueError, match="unsafe relative path"):
        restore_sweep_snapshot(S3_URI, digest, tmp_path / "restored", tmp_path / "receipt.yaml", client=s3)
    assert not (tmp_path / "outside.yaml").exists()
    assert not (tmp_path / "restored").exists()


def test_interim_publication_reuses_verified_blobs_and_rejects_changed_cache(
    tmp_path: Path, retained_archive_input: ArchiveInput, s3: S3Client
) -> None:
    root = tmp_path / "run"
    CompanySweepArchive.create(root, retained_archive_input.spec, retained_archive_input.coordinates)
    downloaded: list[str] = []

    def record_download(params: dict[str, object], **_kwargs: object) -> None:
        downloaded.append(str(params["Key"]))

    s3.meta.events.register("before-parameter-build.s3.GetObject", record_download)
    first = publish_sweep_snapshot(root, S3_URI, client=s3)
    assert any("/blobs/" in key for key in downloaded)
    downloaded.clear()
    second = publish_sweep_snapshot(root, S3_URI, client=s3)
    assert second == first
    assert downloaded == [first.inventory_key]
    cached = next((root / ".company_sweep_publications/verified_blobs").rglob("*.yaml"))
    original = cached.read_text()
    cached.write_text(original.replace('"uploaded_and_read_back"', '"corrupted_receipt"'))
    with pytest.raises(ValueError, match="uploaded_and_read_back"):
        publish_sweep_snapshot(root, S3_URI, client=s3)
    assert root.is_dir()


def test_interim_snapshot_omits_prior_completion_flags_during_new_attempt(
    tmp_path: Path, retained_archive_input: ArchiveInput, s3: S3Client
) -> None:
    root = tmp_path / "logical-run"
    previous = root / "previous-attempt"
    previous.mkdir(parents=True)
    for marker in ("run_complete.flag", "qualification_execution_complete.flag"):
        (previous / marker).write_text(retained_archive_input.evidence.model_dump_json())
    CompanySweepArchive.create(root / "new-attempt", retained_archive_input.spec, retained_archive_input.coordinates)
    publication = publish_sweep_snapshot(root, S3_URI, client=s3)
    assert publication.accepted_marker_key is None
    destination = tmp_path / "restored"
    restore_sweep_snapshot(S3_URI, publication.snapshot_sha256, destination, tmp_path / "restore.yaml", client=s3)
    assert (destination / "new-attempt/collection.yaml").is_file()
    assert not list(destination.rglob("*.flag"))
    assert len(list(previous.glob("*.flag"))) == 2


def test_repeated_checkpoint_retries_preserve_parent_chain_and_observations(completed_replay: CompletedReplay) -> None:
    root = completed_replay.root
    original = completed_replay.acceptance
    final_custody = read_checkpoint_custody(root / original.attempt_id / "pre_update/custody.yaml")
    first = final_custody.state.model_copy(update={"attempt_id": "first-interrupted-attempt"})
    second = final_custody.state.model_copy(update={"attempt_id": "second-interrupted-attempt"})
    for state in (first, second):
        write_checkpoint_custody(
            root / state.attempt_id / "pre_update/custody.yaml",
            state,
            [root / file.path for file in final_custody.checkpoint_files],
            [root / file.path for file in final_custody.optimizer_files],
            [root / file.path for file in final_custody.resume_files],
            root / final_custody.checkpoint_root,
            root,
        )
    first_retry = root / second.attempt_id / "attempt_continuation.yaml"
    second_retry = root / original.attempt_id / "attempt_continuation.yaml"
    write_attempt_continuation(first_retry, root / first.attempt_id / "pre_update/custody.yaml", second, root)
    write_attempt_continuation(
        second_retry, root / second.attempt_id / "pre_update/custody.yaml", final_custody.state, root
    )
    accepted = verify_run_acceptance_tree(root, original.attempt_id, original.scheduled_steps, original.terminal_step)
    assert accepted.attempt_id == original.attempt_id
    assert [receipt.path for receipt in accepted.continuations] == [
        first_retry.relative_to(root).as_posix(),
        second_retry.relative_to(root).as_posix(),
    ]
    assert sorted(accepted.collections, key=lambda file: file.path) == sorted(
        original.collections, key=lambda file: file.path
    )
    with pytest.raises(ValueError, match="ordered checkpoint-bound chain"):
        verify_run_acceptance(
            [(root / file.path).parent for file in accepted.collections],
            [root / file.path for file in accepted.checkpoint_custody],
            accepted.scheduled_steps,
            accepted.terminal_step,
            continuation_paths=[second_retry, first_retry],
            run_dir=root,
        )


def test_completed_run_eviction_is_locked_exact_and_preserves_external_receipts(
    tmp_path: Path, completed_replay: CompletedReplay, s3: S3Client
) -> None:
    root = completed_replay.root
    publication = publish_sweep_snapshot(root, S3_URI, acceptance=completed_replay.acceptance, client=s3)
    destination = tmp_path / "restored"
    receipt = tmp_path / "restore.yaml"
    restore_sweep_snapshot(S3_URI, publication.snapshot_sha256, destination, receipt, client=s3)
    operation_path = tmp_path / "eviction.yaml"
    with sweep_run_lease(root), pytest.raises(RuntimeError, match="Run is active"):
        evict_completed_sweep_run(root, receipt, operation_path, client=s3)
    with sweep_run_lease(destination), pytest.raises(RuntimeError, match="Run is active"):
        evict_completed_sweep_run(root, receipt, operation_path, client=s3)
    assert root.is_dir()
    assert not operation_path.exists()
    extra = root / "unpublished.yaml"
    shutil.copyfile(receipt, extra)
    with pytest.raises(ValueError, match="inventory differs"):
        evict_completed_sweep_run(root, receipt, operation_path, client=s3)
    assert extra.is_file()
    extra.rename(tmp_path / "preserved-unpublished.yaml")
    operation = evict_completed_sweep_run(root, receipt, operation_path, client=s3)
    assert operation.status == "evicted"
    assert not root.exists()
    assert destination.is_dir()
    saved = RunEviction.model_validate(load_yaml(operation_path))
    assert saved.snapshot.acceptance == completed_replay.acceptance
    assert saved.custody
    assert saved.preserved_publications is not None
    assert (Path(saved.preserved_publications) / publication.snapshot_sha256 / "publication.yaml").is_file()
    evict_completed_sweep_run(destination, receipt, tmp_path / "restore-eviction.yaml", client=s3)
    assert not destination.exists()


def test_remote_readback_failure_preserves_completed_run(
    tmp_path: Path, completed_replay: CompletedReplay, s3: S3Client
) -> None:
    root = completed_replay.root
    publication = publish_sweep_snapshot(root, S3_URI, acceptance=completed_replay.acceptance, client=s3)
    receipt = tmp_path / "restore.yaml"
    restore_sweep_snapshot(S3_URI, publication.snapshot_sha256, tmp_path / "restored", receipt, client=s3)
    assert publication.accepted_marker_key is not None
    response = s3.get_object(Bucket=BUCKET, Key=publication.accepted_marker_key)
    with response["Body"] as stream:
        marker_bytes = stream.read()
    marker = AcceptedSnapshot.model_validate_json(marker_bytes)
    tampered = marker.model_copy(update={"inventory_key": marker.inventory_key + "/wrong-inventory"})
    s3.put_object(Bucket=BUCKET, Key=publication.accepted_marker_key, Body=tampered.model_dump_json())
    with pytest.raises(ValueError, match="Accepted marker"):
        evict_completed_sweep_run(root, receipt, tmp_path / "eviction.yaml", client=s3)
    assert root.is_dir()
    assert not (tmp_path / "eviction.yaml").exists()
    s3.put_object(Bucket=BUCKET, Key=publication.accepted_marker_key, Body=marker_bytes)
    snapshot = build_sweep_snapshot(root, completed_replay.acceptance)
    file = snapshot.files[0]
    original = (root / file.path).read_bytes()
    s3.put_object(Bucket=BUCKET, Key=f"company-sweep-cpu-protocol/blobs/{file.sha256}", Body=original[:-1])
    with pytest.raises(FileExistsError, match="Remote bytes conflict"):
        publish_sweep_snapshot(root, S3_URI, acceptance=completed_replay.acceptance, client=s3)
    with pytest.raises(FileExistsError, match="Remote bytes conflict"):
        evict_completed_sweep_run(root, receipt, tmp_path / "eviction.yaml", client=s3)
    assert root.is_dir()
    assert not (tmp_path / "eviction.yaml").exists()
