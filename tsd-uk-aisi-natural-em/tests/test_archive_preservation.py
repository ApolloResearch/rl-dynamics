import base64
import hashlib
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError
from moto import mock_aws

from archive_preservation import (
    ArchiveFileChangedError,
    ArchiveFileFailure,
    archive_failure_is_deferred,
    record_archive_failure,
    upload_snapshot,
)


@pytest.mark.parametrize("mutation", ["append", "overwrite", "replace", "truncate", "unlink"])
def test_upload_preserves_verified_bytes_when_live_source_changes(tmp_path: Path, mutation: str) -> None:
    source = tmp_path / "live.log"
    source.write_bytes(b"original-bytes")
    digest = hashlib.sha256(b"original-bytes").hexdigest()
    scratch = tmp_path / "snapshots"
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="archive-test")
        s3.put_bucket_versioning(Bucket="archive-test", VersioningConfiguration={"Status": "Enabled"})
        with upload_snapshot(source, expected_sha256=digest, directory=scratch) as snapshot:
            if mutation == "append":
                with source.open("ab") as handle:
                    handle.write(b"new-log-line")
            elif mutation == "overwrite":
                source.write_bytes(b"different-data")
            elif mutation == "replace":
                replacement = tmp_path / "replacement"
                replacement.write_bytes(b"different-data")
                replacement.replace(source)
            elif mutation == "truncate":
                source.write_bytes(b"")
            else:
                source.unlink()
            with snapshot.open("rb") as stream:
                written = s3.put_object(
                    Bucket="archive-test",
                    Key="immutable-snapshot",
                    Body=stream,
                    ContentLength=snapshot.stat().st_size,
                    ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode(),
                    IfNoneMatch="*",
                )
            result = s3.get_object(Bucket="archive-test", Key="immutable-snapshot", VersionId=written["VersionId"])
            try:
                assert result["Body"].read() == b"original-bytes"
            finally:
                result["Body"].close()
            assert result["VersionId"] == written["VersionId"]
        assert not snapshot.exists()
    assert list(scratch.iterdir()) == []


def test_source_that_changed_since_hashing_cannot_be_uploaded(tmp_path: Path) -> None:
    source = tmp_path / "live.log"
    source.write_bytes(b"different-data")
    scratch = tmp_path / "snapshots"
    with (
        pytest.raises(ArchiveFileChangedError, match="no longer matches"),
        upload_snapshot(source, expected_sha256=hashlib.sha256(b"original-bytes").hexdigest(), directory=scratch),
    ):
        pytest.fail("A stale checksum must not reach the uploader")
    assert source.read_bytes() == b"different-data"
    assert list(scratch.iterdir()) == []


def test_snapshot_cleanup_after_upload_error(tmp_path: Path) -> None:
    source = tmp_path / "complete.flag"
    source.write_bytes(b"")
    scratch = tmp_path / "snapshots"
    with (
        pytest.raises(OSError, match="transport failed"),
        upload_snapshot(source, expected_sha256=hashlib.sha256(b"").hexdigest(), directory=scratch) as snapshot,
    ):
        assert snapshot.read_bytes() == b""
        raise OSError("transport failed")
    assert list(scratch.iterdir()) == []
    assert source.read_bytes() == b""


@pytest.mark.parametrize("error_code", ["BadDigest", "XAmzContentSHA256Mismatch", "AccessDenied", "ExpiredToken"])
@pytest.mark.parametrize("is_final", [False, True])
def test_upload_failure_records_file_and_preserves_closeout_gate(
    tmp_path: Path, error_code: str, is_final: bool
) -> None:
    error = ClientError({"Error": {"Code": error_code, "Message": "upload rejected"}}, "PutObject")
    path = record_archive_failure("logs/train.log", error, directory=tmp_path, is_final=is_final)
    record = ArchiveFileFailure.model_validate_json(path.read_text())
    assert record.relative_path == "logs/train.log"
    assert record.error_code == error_code
    assert record.error_type == "ClientError"
    assert record.is_final == is_final
    if is_final or error_code in {"AccessDenied", "ExpiredToken"}:
        assert record.is_deferred is False
        assert archive_failure_is_deferred(error, is_final=is_final) is False
    else:
        assert record.is_deferred is True
        assert archive_failure_is_deferred(error, is_final=is_final) is True


@pytest.mark.parametrize(
    "error",
    [ArchiveFileChangedError("Source changed"), FileNotFoundError("pruned"), RuntimeError("file_changed")],
)
def test_changed_file_is_deferred_only_during_incremental_preparation(error: Exception) -> None:
    assert archive_failure_is_deferred(error, is_final=False) is True
    assert archive_failure_is_deferred(error, is_final=True) is False


@pytest.mark.parametrize(
    "error", [OSError("disk full"), AssertionError("invalid proof"), RuntimeError("unexpected bug")]
)
def test_other_failures_are_not_silently_deferred(error: Exception) -> None:
    assert archive_failure_is_deferred(error, is_final=False) is False
    assert archive_failure_is_deferred(error, is_final=True) is False
