"""Local S3 state tests; injected stores only create precise fault interleavings."""

import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import pytest
from botocore.config import Config
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from hsg_diagnostics.attempts_and_resume.recovery_s3 import (
    Boto3RecoveryStore,
    RecoveryObjectReceipt,
    RecoveryObjectSnapshot,
    RecoveryPlan,
    RecoveryReceipt,
    RecoveryS3Error,
    RecoveryStore,
    apply_recovery,
    plan_recovery,
)
from mypy_boto3_s3 import S3Client

_BUCKET = "recovery-tests"
_PREFIX = "runs/fixture/readout/step_000003/"
_FIRST = "runs/fixture/readout/step_000003/alpha.json"
_SECOND = "runs/fixture/readout/step_000003/beta.json"


@pytest.fixture
def s3() -> Iterator[S3Client]:
    import boto3
    from moto import mock_aws

    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1", config=Config(retries={"total_max_attempts": 1}))
        client.create_bucket(Bucket=_BUCKET)
        client.put_bucket_versioning(Bucket=_BUCKET, VersioningConfiguration={"Status": "Enabled"})
        client.put_object(Bucket=_BUCKET, Key=_FIRST, Body=b"alpha")
        client.put_object(Bucket=_BUCKET, Key=_SECOND, Body=b"bravo")
        yield client


def _plan(store: RecoveryStore) -> RecoveryPlan:
    return plan_recovery(store, bucket=_BUCKET, prefixes=(_PREFIX,), expected_keys=(_FIRST, _SECOND))


def _apply(store: RecoveryStore, plan: RecoveryPlan, tmp_path: Path) -> RecoveryReceipt:
    return apply_recovery(
        store,
        plan=plan,
        archive_directory=tmp_path / "recovery",
        local_run_directory=tmp_path / "run",
    )


def _current_payloads(s3: S3Client) -> dict[str, bytes]:
    contents = s3.list_objects_v2(Bucket=_BUCKET, Prefix=_PREFIX).get("Contents", [])
    result: dict[str, bytes] = {}
    for row in contents:
        key = row.get("Key")
        assert key is not None
        response = s3.get_object(Bucket=_BUCKET, Key=key)
        try:
            result[key] = response["Body"].read()
        finally:
            response["Body"].close()
    return result


def _marker_ids(s3: S3Client) -> set[str]:
    result: set[str] = set()
    for item in s3.list_object_versions(Bucket=_BUCKET, Prefix=_PREFIX).get("DeleteMarkers", []):
        version_id = item.get("VersionId")
        assert version_id is not None
        result.add(version_id)
    return result


def test_plan_records_real_versions_without_changing_current_objects(s3: S3Client) -> None:
    plan = _plan(Boto3RecoveryStore(s3))

    assert plan.format_id == "hsg-recovery-s3-plan-v1"
    assert plan.prefixes == (_PREFIX,)
    assert tuple(item.key for item in plan.objects) == (_FIRST, _SECOND)
    assert tuple(item.size_bytes for item in plan.objects) == (5, 5)
    assert plan.objects[0].version_id == s3.head_object(Bucket=_BUCKET, Key=_FIRST)["VersionId"]
    assert plan.objects[0].etag == '"2c1743a391305fbf367df8e4f069f9f9"'
    assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}
    assert _marker_ids(s3) == set()


def test_exact_expected_keys_rejects_a_file_prefix_sibling(s3: S3Client) -> None:
    s3.put_object(Bucket=_BUCKET, Key=_FIRST + ".other", Body=b"unapproved")

    with pytest.raises(RecoveryS3Error, match="expected_keys"):
        plan_recovery(Boto3RecoveryStore(s3), bucket=_BUCKET, prefixes=(_FIRST,), expected_keys=(_FIRST,))

    assert _marker_ids(s3) == set()
    assert _current_payloads(s3)[_FIRST + ".other"] == b"unapproved"


def test_retirement_preserves_exact_versions_and_durable_archives(s3: S3Client, tmp_path: Path) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)

    receipt = _apply(store, plan, tmp_path)

    assert _current_payloads(s3) == {}
    assert len(_marker_ids(s3)) == 2
    assert receipt.verified is True
    assert tuple(item.verification for item in receipt.objects) == ("verified", "verified")
    assert receipt.objects[0].archive.sha256 == "8ed3f6ad685b959ead7022518e1af76cd816f8e8ec7ccdda1ed4018e8f2223f8"
    assert RecoveryReceipt.model_validate_json((tmp_path / "recovery/receipt.json").read_bytes()) == receipt
    for item, expected in zip(receipt.objects, (b"alpha", b"bravo"), strict=True):
        assert (receipt.archive_directory / item.archive.relative_path).read_bytes() == expected
        response = s3.get_object(
            Bucket=_BUCKET, Key=item.archive.snapshot.key, VersionId=item.archive.snapshot.version_id
        )
        try:
            assert response["Body"].read() == expected
        finally:
            response["Body"].close()
        assert item.observed_state is not None
        assert item.observed_state.current_version_id == item.delete_marker_version_id
        assert item.observed_state.newest_object_version_id == item.archive.snapshot.version_id


def test_retry_accepts_only_its_durable_markers_without_creating_more(s3: S3Client, tmp_path: Path) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)
    first = _apply(store, plan, tmp_path)
    markers = _marker_ids(s3)

    second = _apply(store, plan, tmp_path)

    assert second == first
    assert _marker_ids(s3) == markers
    assert len(markers) == 2


def test_all_downloads_finish_before_any_key_is_retired(s3: S3Client, tmp_path: Path) -> None:
    class FailingSecondDownload(Boto3RecoveryStore):
        def open_version(self, bucket: str, snapshot: RecoveryObjectSnapshot, *, probe: bool) -> BinaryIO:
            if snapshot.key == _SECOND:
                raise ConnectionError("interrupted preservation")
            return super().open_version(bucket, snapshot, probe=probe)

    store = FailingSecondDownload(s3)
    with pytest.raises(ConnectionError, match="interrupted preservation"):
        _apply(store, _plan(store), tmp_path)

    assert len(list((tmp_path / "recovery/objects").glob("*.archive.json"))) == 1
    assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}
    assert _marker_ids(s3) == set()


def test_short_download_is_closed_and_never_retired(s3: S3Client, tmp_path: Path) -> None:
    truncated = io.BytesIO(b"alph")

    class ShortDownload(Boto3RecoveryStore):
        def open_version(self, bucket: str, snapshot: RecoveryObjectSnapshot, *, probe: bool) -> BinaryIO:
            return truncated

    store = ShortDownload(s3)
    with pytest.raises(RecoveryS3Error, match="download size"):
        _apply(store, _plan(store), tmp_path)

    assert truncated.closed
    assert _marker_ids(s3) == set()
    assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}


@pytest.mark.parametrize("replacement", [b"changed", b"alpha"])
def test_changed_version_before_apply_is_not_retired(s3: S3Client, tmp_path: Path, replacement: bytes) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)
    s3.put_object(Bucket=_BUCKET, Key=_FIRST, Body=replacement)

    with pytest.raises(RecoveryS3Error, match="current source version changed"):
        _apply(store, plan, tmp_path)

    assert _current_payloads(s3) == {_FIRST: replacement, _SECOND: b"bravo"}
    assert _marker_ids(s3) == set()


@pytest.mark.parametrize("phase", ["plan", "apply"])
def test_suspended_versioning_is_rejected(s3: S3Client, tmp_path: Path, phase: str) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)
    s3.put_bucket_versioning(Bucket=_BUCKET, VersioningConfiguration={"Status": "Suspended"})

    with pytest.raises(RecoveryS3Error, match="versioning must be Enabled"):
        if phase == "plan":
            _plan(store)
        else:
            _apply(store, plan, tmp_path)

    assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}
    assert _marker_ids(s3) == set()


def test_null_source_version_is_rejected_even_after_versioning_is_enabled(s3: S3Client) -> None:
    s3.put_bucket_versioning(Bucket=_BUCKET, VersioningConfiguration={"Status": "Suspended"})
    s3.put_object(Bucket=_BUCKET, Key=_FIRST, Body=b"null version")
    s3.put_bucket_versioning(Bucket=_BUCKET, VersioningConfiguration={"Status": "Enabled"})

    with pytest.raises(RecoveryS3Error, match="VersionId must be a nonempty string"):
        _plan(Boto3RecoveryStore(s3))

    assert _marker_ids(s3) == set()
    assert _current_payloads(s3)[_FIRST] == b"null version"


def test_unowned_current_marker_stops_retirement(s3: S3Client, tmp_path: Path) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)
    marker = s3.delete_object(Bucket=_BUCKET, Key=_FIRST)["VersionId"]

    with pytest.raises(RecoveryS3Error, match="unowned delete marker"):
        _apply(store, plan, tmp_path)

    assert _marker_ids(s3) == {marker}
    assert _current_payloads(s3) == {_SECOND: b"bravo"}


def test_same_etag_write_race_records_failure_without_retiring_further_keys(s3: S3Client, tmp_path: Path) -> None:
    class SameEtagRace(Boto3RecoveryStore):
        def create_delete_marker(self, bucket: str, snapshot: RecoveryObjectSnapshot) -> str:
            s3.put_object(Bucket=bucket, Key=snapshot.key, Body=b"alpha")
            return super().create_delete_marker(bucket, snapshot)

    store = SameEtagRace(s3)
    plan = _plan(store)

    with pytest.raises(RecoveryS3Error, match="concurrent source version detected"):
        _apply(store, plan, tmp_path)

    receipts = list((tmp_path / "recovery/objects").glob("*.retirement.json"))
    assert len(receipts) == 1
    failure = RecoveryObjectReceipt.model_validate_json(receipts[0].read_bytes())
    assert failure.verification == "failed"
    assert failure.observed_state is not None
    assert failure.observed_state.newest_object_version_id != plan.objects[0].version_id
    assert failure.observed_state.current_version_id == failure.delete_marker_version_id
    assert len(_marker_ids(s3)) == 1
    assert _current_payloads(s3) == {_SECOND: b"bravo"}
    assert not (tmp_path / "recovery/receipt.json").exists()
    response = s3.get_object(Bucket=_BUCKET, Key=_FIRST, VersionId=plan.objects[0].version_id)
    try:
        assert response["Body"].read() == b"alpha"
    finally:
        response["Body"].close()
    with pytest.raises(RecoveryS3Error, match="previously failed"):
        _apply(store, plan, tmp_path)
    assert len(_marker_ids(s3)) == 1


def test_changed_etag_write_race_fails_conditional_delete(s3: S3Client, tmp_path: Path) -> None:
    class ChangedEtagRace(Boto3RecoveryStore):
        def create_delete_marker(self, bucket: str, snapshot: RecoveryObjectSnapshot) -> str:
            s3.put_object(Bucket=bucket, Key=snapshot.key, Body=b"new writer")
            # Moto currently ignores DeleteObject IfMatch. Stub only the precise
            # conditional response; all object/version state remains real moto.
            with Stubber(s3) as stubber:
                stubber.add_client_error(
                    "delete_object",
                    service_error_code="PreconditionFailed",
                    http_status_code=412,
                    expected_params={"Bucket": bucket, "Key": snapshot.key, "IfMatch": snapshot.etag},
                )
                return super().create_delete_marker(bucket, snapshot)

    store = ChangedEtagRace(s3)

    with pytest.raises(ClientError, match="PreconditionFailed"):
        _apply(store, _plan(store), tmp_path)

    assert _marker_ids(s3) == set()
    assert _current_payloads(s3) == {_FIRST: b"new writer", _SECOND: b"bravo"}


def test_lost_delete_response_is_not_blindly_retried(s3: S3Client, tmp_path: Path) -> None:
    class LostDeleteResponse(Boto3RecoveryStore):
        def create_delete_marker(self, bucket: str, snapshot: RecoveryObjectSnapshot) -> str:
            super().create_delete_marker(bucket, snapshot)
            raise ConnectionError("response lost after delete")

    store = LostDeleteResponse(s3)
    plan = _plan(store)
    with pytest.raises(ConnectionError, match="response lost"):
        _apply(store, plan, tmp_path)
    markers = _marker_ids(s3)

    with pytest.raises(RecoveryS3Error, match="unowned delete marker"):
        _apply(Boto3RecoveryStore(s3), plan, tmp_path)

    assert len(markers) == 1
    assert _marker_ids(s3) == markers
    assert _current_payloads(s3) == {_SECOND: b"bravo"}
    assert list((tmp_path / "recovery/objects").glob("*.retirement.json")) == []


def test_replaced_marker_is_not_accepted_as_our_own(s3: S3Client, tmp_path: Path) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)
    _apply(store, plan, tmp_path)
    s3.delete_object(Bucket=_BUCKET, Key=_FIRST)
    markers = _marker_ids(s3)

    with pytest.raises(RecoveryS3Error, match="does not match our durable receipt"):
        _apply(store, plan, tmp_path)

    assert _marker_ids(s3) == markers
    assert len(markers) == 3


def test_failed_original_version_probe_prevents_success_receipt(s3: S3Client, tmp_path: Path) -> None:
    class UnreadableOriginal(Boto3RecoveryStore):
        def open_version(self, bucket: str, snapshot: RecoveryObjectSnapshot, *, probe: bool) -> BinaryIO:
            if probe:
                raise PermissionError("original version unreadable")
            return super().open_version(bucket, snapshot, probe=probe)

    store = UnreadableOriginal(s3)
    with pytest.raises(PermissionError, match="original version unreadable"):
        _apply(store, _plan(store), tmp_path)

    receipts = list((tmp_path / "recovery/objects").glob("*.retirement.json"))
    assert len(receipts) == 1
    assert RecoveryObjectReceipt.model_validate_json(receipts[0].read_bytes()).verification == "failed"
    assert len(_marker_ids(s3)) == 1
    assert _current_payloads(s3) == {_SECOND: b"bravo"}
    assert not (tmp_path / "recovery/receipt.json").exists()


def test_corrupt_local_archive_prevents_retry(s3: S3Client, tmp_path: Path) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)
    receipt = _apply(store, plan, tmp_path)
    (receipt.archive_directory / receipt.objects[0].archive.relative_path).write_bytes(b"wrong")
    markers = _marker_ids(s3)

    with pytest.raises(RecoveryS3Error, match="archive bytes failed verification"):
        _apply(store, plan, tmp_path)

    assert _marker_ids(s3) == markers
    assert len(markers) == 2


@pytest.mark.parametrize("stop_at_guard", [1, 2, 3])
def test_boundary_guard_runs_after_preservation_and_before_each_retirement(
    s3: S3Client, tmp_path: Path, stop_at_guard: int
) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)
    guarded = 0

    def guard() -> None:
        nonlocal guarded
        assert sorted(path.read_bytes() for path in (tmp_path / "recovery/objects").glob("*.bin")) == [
            b"alpha",
            b"bravo",
        ]
        guarded += 1
        if guarded == stop_at_guard:
            raise RuntimeError("owner changed")

    with pytest.raises(RuntimeError, match="owner changed"):
        apply_recovery(
            store,
            plan=plan,
            archive_directory=tmp_path / "recovery",
            local_run_directory=tmp_path / "run",
            boundary_guard=guard,
        )

    if stop_at_guard < 3:
        assert _marker_ids(s3) == set()
        assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}
    else:
        assert len(_marker_ids(s3)) == 1
        assert _current_payloads(s3) == {_SECOND: b"bravo"}
        receipt = _apply(store, plan, tmp_path)
        assert receipt.verified is True
        assert len(_marker_ids(s3)) == 2


def test_archive_inside_run_is_rejected_before_retirement(s3: S3Client, tmp_path: Path) -> None:
    store = Boto3RecoveryStore(s3)

    with pytest.raises(RecoveryS3Error, match="outside the local run"):
        apply_recovery(
            store,
            plan=_plan(store),
            archive_directory=tmp_path / "run/recovery",
            local_run_directory=tmp_path / "run",
        )

    assert not (tmp_path / "run/recovery").exists()
    assert _marker_ids(s3) == set()
    assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}


def test_empty_original_object_is_preserved_and_readable_after_retirement(s3: S3Client, tmp_path: Path) -> None:
    s3.put_object(Bucket=_BUCKET, Key=_FIRST, Body=b"")
    store = Boto3RecoveryStore(s3)

    receipt = _apply(store, _plan(store), tmp_path)

    assert receipt.objects[0].archive.snapshot.size_bytes == 0
    assert (receipt.archive_directory / receipt.objects[0].archive.relative_path).read_bytes() == b""
    assert receipt.objects[0].verification == "verified"
    assert _current_payloads(s3) == {}


def test_receipt_from_another_plan_cannot_authorize_marker_retry(s3: S3Client, tmp_path: Path) -> None:
    store = Boto3RecoveryStore(s3)
    plan = _plan(store)
    _apply(store, plan, tmp_path)
    path = next((tmp_path / "recovery/objects").glob("*.retirement.json"))
    payload = json.loads(path.read_bytes())
    payload["plan_sha256"] = "0" * 64
    path.write_text(json.dumps(payload))
    markers = _marker_ids(s3)

    with pytest.raises(RecoveryS3Error, match="does not match this plan"):
        _apply(store, plan, tmp_path)

    assert _marker_ids(s3) == markers
    assert len(markers) == 2


def test_large_download_uses_bounded_reads_and_closes_the_stream(s3: S3Client, tmp_path: Path) -> None:
    payload = b"x" * (2 * 1024 * 1024 + 7)
    s3.put_object(Bucket=_BUCKET, Key=_FIRST, Body=payload)

    class BoundedStream(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            assert isinstance(size, int) and 0 < size <= 1024 * 1024
            return super().read(size)

    stream = BoundedStream(payload)

    class BoundedDownload(Boto3RecoveryStore):
        def open_version(self, bucket: str, snapshot: RecoveryObjectSnapshot, *, probe: bool) -> BinaryIO:
            if snapshot.key == _FIRST and not probe:
                return stream
            return super().open_version(bucket, snapshot, probe=probe)

    store = BoundedDownload(s3)
    receipt = _apply(store, _plan(store), tmp_path)

    assert stream.closed
    assert (receipt.archive_directory / receipt.objects[0].archive.relative_path).read_bytes() == payload
    assert _current_payloads(s3) == {}


def test_stream_read_failure_closes_download_without_retiring_objects(s3: S3Client, tmp_path: Path) -> None:
    class BrokenStream(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            raise OSError("stream failed")

    stream = BrokenStream(b"alpha")

    class BrokenDownload(Boto3RecoveryStore):
        def open_version(self, bucket: str, snapshot: RecoveryObjectSnapshot, *, probe: bool) -> BinaryIO:
            return stream

    store = BrokenDownload(s3)
    with pytest.raises(OSError, match="stream failed"):
        _apply(store, _plan(store), tmp_path)

    assert stream.closed
    assert _marker_ids(s3) == set()
    assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}


def test_sdk_automatic_mutation_retries_are_rejected(s3: S3Client) -> None:
    import boto3

    client = boto3.client("s3", region_name="us-east-1", config=Config(retries={"total_max_attempts": 2}))

    with pytest.raises(RecoveryS3Error, match="total_max_attempts"):
        Boto3RecoveryStore(client)

    assert _marker_ids(s3) == set()
    assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}


@pytest.mark.parametrize("suffix", ["", "nested"])
def test_symlink_archive_or_ancestor_is_rejected_before_any_preservation(
    s3: S3Client, tmp_path: Path, suffix: str
) -> None:
    store = Boto3RecoveryStore(s3)
    outside = tmp_path / "outside"
    outside.mkdir()
    linked = tmp_path / "recovery"
    linked.symlink_to(outside, target_is_directory=True)

    with pytest.raises(RecoveryS3Error, match="absolute canonical path without symlink ancestors"):
        apply_recovery(
            store,
            plan=_plan(store),
            archive_directory=linked / suffix,
            local_run_directory=tmp_path / "run",
        )

    assert list(outside.iterdir()) == []
    assert _marker_ids(s3) == set()
    assert _current_payloads(s3) == {_FIRST: b"alpha", _SECOND: b"bravo"}
