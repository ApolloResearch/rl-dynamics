import base64
import fcntl
import hashlib
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.parse import urlparse

from botocore.exceptions import ClientError
from mypy_boto3_s3 import S3Client
from pydantic import Field

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.common.utils.aws.s3.client import make_s3_client
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    CheckpointCustody,
    FileReceipt,
    RunAcceptance,
    _durable_model,
    _receipt,
    _sync_directory,
    _verify_file,
    read_checkpoint_custody,
    read_company_sweep_archive,
    verify_run_acceptance,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import SweepRecord, record_digest
from rl_diversity_toy_companies.rl.utils import sha256_file


class SweepSnapshot(SweepRecord):
    files: list[FileReceipt] = Field(min_length=1)
    directories: list[str]
    acceptance: RunAcceptance | None


class SnapshotPublication(SweepRecord):
    s3_uri: str
    snapshot_sha256: str
    inventory_key: str
    file_count: int
    verified_bytes: int
    unique_blob_bytes: int
    accepted_marker_key: str | None


class AcceptedSnapshot(SweepRecord):
    inventory_key: str
    inventory_sha256: str
    acceptance: RunAcceptance


class VerifiedBlob(SweepRecord):
    s3_uri: str
    boot_id: str
    sha256: str
    size_bytes: int
    status: Literal["uploaded_and_read_back"] = "uploaded_and_read_back"


class SnapshotRestore(SweepRecord):
    s3_uri: str
    snapshot_sha256: str
    destination: str
    file_count: int
    verified_bytes: int
    acceptance: RunAcceptance | None


class RunEviction(SweepRecord):
    run_root: str
    restore: SnapshotRestore
    snapshot: SweepSnapshot
    custody: list[CheckpointCustody]
    preserved_publications: str | None
    status: Literal["verified_before_eviction", "evicted"]


@contextmanager
def sweep_run_lease(run_root: Path) -> Iterator[None]:
    """Serialize training, restore and eviction without placing the lock inside deletable data."""
    root = run_root.absolute()
    if root.resolve() != root:
        raise ValueError("Run root must be a canonical path without symlinks")
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.with_name(f".{root.name}.company-sweep.lock")
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Run is active or another storage operation holds its lease: {root}") from error
        yield
    finally:
        os.close(descriptor)


def build_sweep_snapshot(run_dir: Path, acceptance: RunAcceptance | None = None) -> SweepSnapshot:
    files: list[FileReceipt] = []
    directories: list[str] = []
    for path in sorted(run_dir.rglob("*")):
        relative = path.relative_to(run_dir)
        if path.is_symlink():
            raise ValueError(f"Snapshot cannot publish a symlink: {path}")
        if not path.is_file() and not path.is_dir():
            raise ValueError(f"Snapshot contains a nonregular file: {path}")
        if relative.parts[0] == ".company_sweep_publications":
            continue
        if acceptance is None and (
            "vllm_adapters" in relative.parts or any(".pending-" in part for part in relative.parts)
        ):
            continue
        if path.is_dir():
            directories.append(relative.as_posix())
            continue
        if acceptance is None and ("staging" in relative.parts or path.name.endswith(".tmp")):
            continue
        if path.name in {"run_complete.flag", "qualification_execution_complete.flag"} and acceptance is None:
            continue
        files.append(_receipt(path, run_dir))
    snapshot = SweepSnapshot(files=files, directories=directories, acceptance=acceptance)
    if acceptance is not None:
        expected = {str((run_dir / file.path).resolve()): file for file in files}
        for receipt in [*acceptance.collections, *acceptance.checkpoint_custody, *acceptance.continuations]:
            path = _verify_file(receipt, run_dir)
            saved = expected[str(path.resolve())]
            if saved.sha256 != receipt.sha256 or saved.size_bytes != receipt.size_bytes:
                raise ValueError("Run acceptance differs from the snapshot's bound archive/custody files")
    return snapshot


def _s3_prefix(s3_uri: str) -> str:
    parsed = urlparse(s3_uri)
    prefix = PurePosixPath(parsed.path.strip("/"))
    if (
        parsed.scheme != "s3"
        or parsed.netloc != "YOUR_S3_BUCKET"
        or parsed.query
        or parsed.fragment
        or not prefix.parts
        or ".." in prefix.parts
    ):
        raise ValueError("Company snapshots require a named prefix in s3://YOUR_S3_BUCKET")
    return prefix.as_posix()


def _verify_remote(client: S3Client, bucket: str, key: str, file: FileReceipt) -> None:
    response = client.get_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    digest = hashlib.sha256()
    size = 0
    with response["Body"] as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    if size != file.size_bytes or response["ContentLength"] != file.size_bytes or digest.hexdigest() != file.sha256:
        raise FileExistsError(f"Remote bytes conflict with immutable snapshot: s3://{bucket}/{key}")


def _create_only_upload(client: S3Client, bucket: str, key: str, path: Path, file: FileReceipt) -> None:
    if path.is_symlink() or path.stat().st_size != file.size_bytes or sha256_file(path) != file.sha256:
        raise ValueError(f"Local upload source changed after snapshot: {path}")
    if file.size_bytes > 5 * 1024**3:
        raise ValueError(f"Create-only single-object uploader requires files no larger than 5 GiB: {path}")
    checksum = base64.b64encode(bytes.fromhex(file.sha256)).decode()
    # Preserve campaign_store's server-enforced create-only operation and byte readback.
    try:
        with path.open("rb") as stream:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=stream,
                ContentLength=file.size_bytes,
                IfNoneMatch="*",
                ChecksumSHA256=checksum,
                ChecksumAlgorithm="SHA256",
            )
    except ClientError as error:
        if "Error" not in error.response or "Code" not in error.response["Error"]:
            raise
        if error.response["Error"]["Code"] not in {"PreconditionFailed", "ConditionalRequestConflict", "412", "409"}:
            raise
    _verify_remote(client, bucket, key, file)


def publish_sweep_snapshot(
    run_dir: Path,
    s3_uri: str,
    *,
    acceptance: RunAcceptance | None = None,
    client: S3Client | None = None,
) -> SnapshotPublication:
    prefix = _s3_prefix(s3_uri)
    bucket = "YOUR_S3_BUCKET"
    snapshot = build_sweep_snapshot(run_dir, acceptance)
    snapshot_sha256 = record_digest(snapshot)
    local = run_dir / ".company_sweep_publications" / snapshot_sha256
    inventory = local / "snapshot.yaml"
    _durable_model(inventory, snapshot)
    active_client = make_s3_client() if client is None else client
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    cache_scope = hashlib.sha256(f"{s3_uri}\n{boot_id}".encode()).hexdigest()
    cache = run_dir / ".company_sweep_publications" / "verified_blobs" / cache_scope
    seen: set[str] = set()
    for file in snapshot.files:
        if file.sha256 not in seen:
            expected = VerifiedBlob(s3_uri=s3_uri, boot_id=boot_id, sha256=file.sha256, size_bytes=file.size_bytes)
            cached = cache / f"{file.sha256}.yaml"
            if cached.exists() and VerifiedBlob.model_validate(load_yaml(cached)) != expected:
                raise ValueError(f"Local verified-blob receipt changed: {cached}")
            if acceptance is not None or not cached.exists():
                key = f"{prefix}/blobs/{file.sha256}"
                _create_only_upload(active_client, bucket, key, run_dir / file.path, file)
                if not cached.exists():
                    _durable_model(cached, expected)
            seen.add(file.sha256)
    if build_sweep_snapshot(run_dir, acceptance) != snapshot:
        raise ValueError("Run artifacts changed during snapshot publication")
    inventory_key = f"{prefix}/snapshots/{snapshot_sha256}.yaml"
    inventory_file = _receipt(inventory, None)
    _create_only_upload(active_client, bucket, inventory_key, inventory, inventory_file)
    marker_key = None
    if acceptance is not None:
        marker = local / "accepted.yaml"
        _durable_model(
            marker,
            AcceptedSnapshot(
                inventory_key=inventory_key,
                inventory_sha256=inventory_file.sha256,
                acceptance=acceptance,
            ),
        )
        marker_key = f"{prefix}/accepted/{snapshot_sha256}.yaml"
        _create_only_upload(active_client, bucket, marker_key, marker, _receipt(marker, None))
    receipt = SnapshotPublication(
        s3_uri=s3_uri,
        snapshot_sha256=snapshot_sha256,
        inventory_key=inventory_key,
        file_count=len(snapshot.files),
        verified_bytes=sum(file.size_bytes for file in snapshot.files),
        unique_blob_bytes=sum({file.sha256: file.size_bytes for file in snapshot.files}.values()),
        accepted_marker_key=marker_key,
    )
    _durable_model(local / "publication.yaml", receipt)
    return receipt


def _safe_relative(value: str) -> Path:
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"Snapshot contains an unsafe relative path: {value}")
    return Path(value)


def _remote_snapshot(client: S3Client, s3_uri: str, snapshot_sha256: str) -> SweepSnapshot:
    if len(snapshot_sha256) != 64 or any(char not in "0123456789abcdef" for char in snapshot_sha256):
        raise ValueError("Snapshot identity must be a lowercase SHA256 digest")
    prefix = _s3_prefix(s3_uri)
    inventory_key = f"{prefix}/snapshots/{snapshot_sha256}.yaml"
    response = client.get_object(Bucket="YOUR_S3_BUCKET", Key=inventory_key)
    with response["Body"] as stream:
        raw = stream.read()
    snapshot = SweepSnapshot.model_validate_json(raw)
    if record_digest(snapshot) != snapshot_sha256:
        raise ValueError("Remote snapshot inventory does not match the requested identity")
    paths = [file.path for file in snapshot.files] + snapshot.directories
    if len(set(paths)) != len(paths):
        raise ValueError("Snapshot contains duplicate or overlapping file/directory paths")
    for value in paths:
        _safe_relative(value)
    for file in snapshot.files:
        if len(file.sha256) != 64 or any(char not in "0123456789abcdef" for char in file.sha256):
            raise ValueError("Snapshot blob identity must be a lowercase SHA256 digest")
    if snapshot.acceptance is not None:
        response = client.get_object(Bucket="YOUR_S3_BUCKET", Key=f"{prefix}/accepted/{snapshot_sha256}.yaml")
        with response["Body"] as stream:
            marker = AcceptedSnapshot.model_validate_json(stream.read())
        if marker != AcceptedSnapshot(
            inventory_key=inventory_key,
            inventory_sha256=hashlib.sha256(raw).hexdigest(),
            acceptance=snapshot.acceptance,
        ):
            raise ValueError("Accepted marker does not bind the restored inventory and acceptance")
    return snapshot


def _verify_snapshot_tree(root: Path, snapshot: SweepSnapshot) -> list[CheckpointCustody]:
    if build_sweep_snapshot(root, snapshot.acceptance) != snapshot:
        raise ValueError("Local run inventory differs from the verified snapshot")
    custody = []
    for file in snapshot.files:
        path = root / file.path
        if path.name == "custody.yaml":
            custody.append(read_checkpoint_custody(path, artifact_root=root))
        if path.name == "collection.yaml" and (path.parent / "complete.yaml").is_file():
            read_company_sweep_archive(path.parent)
    accepted = snapshot.acceptance
    if accepted is not None:
        verified = verify_run_acceptance(
            [_verify_file(receipt, root).parent for receipt in accepted.collections],
            [_verify_file(receipt, root) for receipt in accepted.checkpoint_custody],
            accepted.scheduled_steps,
            accepted.terminal_step,
            continuation_paths=[_verify_file(receipt, root) for receipt in accepted.continuations],
            run_dir=root,
        )
        if verified != accepted:
            raise ValueError("Restored run does not reproduce its acceptance record")
    return custody


def _external_receipt(path: Path, roots: list[Path]) -> Path:
    absolute = path.absolute()
    if absolute.resolve() != absolute or any(absolute.is_relative_to(root) for root in roots):
        raise ValueError("Operation receipt must be outside the run and restore roots without symlinks")
    if absolute.exists():
        raise FileExistsError(f"Operation receipt already exists: {absolute}")
    return absolute


def restore_sweep_snapshot(
    s3_uri: str,
    snapshot_sha256: str,
    destination: Path,
    receipt_path: Path,
    *,
    client: S3Client | None = None,
) -> SnapshotRestore:
    destination = destination.absolute()
    receipt_path = _external_receipt(receipt_path, [destination])
    active_client = make_s3_client() if client is None else client
    prefix = _s3_prefix(s3_uri)
    with sweep_run_lease(destination):
        if destination.exists():
            raise FileExistsError(f"Restore requires a fresh destination: {destination}")
        snapshot = _remote_snapshot(active_client, s3_uri, snapshot_sha256)
        staging = destination.with_name(f".{destination.name}.restore-{uuid.uuid4().hex}")
        staging.mkdir()
        for directory in snapshot.directories:
            (staging / _safe_relative(directory)).mkdir(parents=True, exist_ok=True)
        downloaded: dict[str, Path] = {}
        for file in snapshot.files:
            path = staging / _safe_relative(file.path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if file.sha256 in downloaded:
                shutil.copyfile(downloaded[file.sha256], path)
            else:
                response = active_client.get_object(
                    Bucket="YOUR_S3_BUCKET", Key=f"{prefix}/blobs/{file.sha256}", ChecksumMode="ENABLED"
                )
                with response["Body"] as stream, path.open("xb") as output:
                    while chunk := stream.read(1024 * 1024):
                        output.write(chunk)
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
            _verify_file(file, staging)
            downloaded[file.sha256] = path
        _verify_snapshot_tree(staging, snapshot)
        for directory in reversed(snapshot.directories):
            _sync_directory(staging / directory)
        _sync_directory(staging)
        staging.rename(destination)
        _sync_directory(destination.parent)
        receipt = SnapshotRestore(
            s3_uri=s3_uri,
            snapshot_sha256=snapshot_sha256,
            destination=str(destination),
            file_count=len(snapshot.files),
            verified_bytes=sum(file.size_bytes for file in snapshot.files),
            acceptance=snapshot.acceptance,
        )
        _durable_model(receipt_path, receipt)
        return receipt


def evict_completed_sweep_run(
    run_root: Path,
    restore_receipt_path: Path,
    operation_receipt_path: Path,
    *,
    client: S3Client | None = None,
) -> RunEviction:
    run_root = run_root.absolute()
    restore = SnapshotRestore.model_validate(load_yaml(restore_receipt_path))
    restored = Path(restore.destination)
    operation_receipt_path = _external_receipt(operation_receipt_path, [run_root, restored])
    if restore_receipt_path.resolve().is_relative_to(run_root):
        raise ValueError("Restore receipt must survive outside the evicted root")
    if restore.acceptance is None:
        raise ValueError("Eviction requires an accepted completed run; interrupted recovery must remain local")
    active_client = make_s3_client() if client is None else client
    with ExitStack() as leases:
        leases.enter_context(sweep_run_lease(run_root))
        if restored != run_root:
            leases.enter_context(sweep_run_lease(restored))
        snapshot = _remote_snapshot(active_client, restore.s3_uri, restore.snapshot_sha256)
        if snapshot.acceptance != restore.acceptance:
            raise ValueError("Restore receipt acceptance differs from the remote snapshot")
        _verify_snapshot_tree(restored, snapshot)
        custody = _verify_snapshot_tree(run_root, snapshot)
        attempt = run_root / _safe_relative(restore.acceptance.attempt_id)
        completion_markers = ("run_complete.flag", "qualification_execution_complete.flag")
        if not any((attempt / marker).is_file() for marker in completion_markers):
            raise ValueError("Accepted run has no final execution completion marker")
        prefix = _s3_prefix(restore.s3_uri)
        verified: set[str] = set()
        for file in snapshot.files:
            if file.sha256 not in verified:
                _verify_remote(active_client, "YOUR_S3_BUCKET", f"{prefix}/blobs/{file.sha256}", file)
                verified.add(file.sha256)
        publications = run_root / ".company_sweep_publications"
        preserved = None
        if publications.exists():
            preserved = operation_receipt_path.with_suffix(".publications")
            shutil.copytree(publications, preserved)
            for path in publications.rglob("*"):
                if path.is_file():
                    copied = _verify_file(_receipt(path, publications), preserved)
                    with copied.open("rb") as handle:
                        os.fsync(handle.fileno())
            for path in sorted(preserved.rglob("*"), reverse=True):
                if path.is_dir():
                    _sync_directory(path)
            _sync_directory(preserved)
        operation = RunEviction(
            run_root=str(run_root),
            restore=restore,
            snapshot=snapshot,
            custody=custody,
            preserved_publications=None if preserved is None else str(preserved),
            status="verified_before_eviction",
        )
        _durable_model(operation_receipt_path, operation)
        if build_sweep_snapshot(run_root, snapshot.acceptance) != snapshot:
            raise ValueError("Run changed before eviction; no files were removed")
        # The trainer holds this same lease through cleanup; only this explicit, verified run is removed.
        shutil.rmtree(run_root)
        _sync_directory(run_root.parent)
        operation = operation.model_copy(update={"status": "evicted"})
        _durable_model(operation_receipt_path, operation)
        return operation


def resume_sweep_eviction(
    previous_receipt: Path, operation_receipt: Path, *, client: S3Client | None = None
) -> RunEviction:
    """Finish removal after a durable pre-eviction check, rejecting changed or additional files."""
    previous = RunEviction.model_validate(load_yaml(previous_receipt))
    root = Path(previous.run_root)
    operation_receipt = _external_receipt(operation_receipt, [root])
    if previous.status != "verified_before_eviction" or previous.restore.acceptance is None:
        raise ValueError("Eviction recovery requires an accepted durable pre-eviction record")
    active_client = make_s3_client() if client is None else client
    with sweep_run_lease(root):
        snapshot = _remote_snapshot(active_client, previous.restore.s3_uri, previous.restore.snapshot_sha256)
        if snapshot != previous.snapshot or snapshot.acceptance != previous.restore.acceptance:
            raise ValueError("Interrupted eviction differs from its remote snapshot")
        prefix = _s3_prefix(previous.restore.s3_uri)
        verified = set()
        for file in snapshot.files:
            if file.sha256 not in verified:
                _verify_remote(active_client, "YOUR_S3_BUCKET", f"{prefix}/blobs/{file.sha256}", file)
                verified.add(file.sha256)
        expected = {file.path: file for file in snapshot.files}
        directories = set(snapshot.directories)
        if previous.preserved_publications is not None:
            preserved = Path(previous.preserved_publications)
            if preserved.resolve() != preserved or preserved.is_relative_to(root) or not preserved.is_dir():
                raise ValueError("Interrupted eviction has no external preserved publication tree")
            directories.add(".company_sweep_publications")
            for path in preserved.rglob("*"):
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise ValueError("Preserved publications contain an unsupported file")
                relative = (Path(".company_sweep_publications") / path.relative_to(preserved)).as_posix()
                if path.is_dir():
                    directories.add(relative)
                else:
                    expected[relative] = _receipt(path, preserved).model_copy(update={"path": relative})
        for path in root.rglob("*"):
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("Interrupted eviction contains an unsupported file")
            if path.is_dir():
                if relative not in directories:
                    raise ValueError("Interrupted eviction contains an unexpected directory")
            elif relative not in expected:
                raise ValueError("Interrupted eviction contains an unexpected file")
            else:
                _verify_file(expected[relative], root)
        _durable_model(operation_receipt, previous)
        if root.exists():
            shutil.rmtree(root)
            _sync_directory(root.parent)
        completed = previous.model_copy(update={"status": "evicted"})
        _durable_model(operation_receipt, completed)
        return completed
