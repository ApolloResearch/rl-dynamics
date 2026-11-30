import base64
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import hsg_diagnostics.storage_and_upload.s3_upload as s3_upload_module
import pytest
from hsg_diagnostics.storage_and_upload.s3_upload import (
    AwsRetryPolicy,
    StreamingUploader,
    UploadBudget,
    UploadedObject,
    rank_worker_count,
    upload_conditional_file,
    upload_verified_file,
)

_AWS_STUB = r"""#!/usr/bin/env python3
import base64
import hashlib
import json
import os
import sys
from pathlib import Path


def argument(name: str) -> str:
    index = sys.argv.index(name)
    return sys.argv[index + 1]


def increment(path: Path) -> int:
    count = int(path.read_text()) + 1 if path.exists() else 1
    path.write_text(str(count))
    return count


state_dir = Path(os.environ["AWS_STUB_DIR"])
state_dir.mkdir(parents=True, exist_ok=True)
operation = sys.argv[2]
key = argument("--key") if "--key" in sys.argv else None
with (state_dir / "operations.jsonl").open("a") as handle:
    handle.write(json.dumps({
        "operation": operation,
        "key": key,
        "if_none_match": argument("--if-none-match") if "--if-none-match" in sys.argv else None,
        "if_match": argument("--if-match") if "--if-match" in sys.argv else None,
    }) + "\n")
if operation == "list-objects-v2":
    prefix = argument("--prefix")
    contents = []
    for candidate in state_dir.glob("*.json"):
        metadata = json.loads(candidate.read_text())
        candidate_key = metadata.get("key")
        if candidate_key is not None and candidate_key.startswith(prefix):
            contents.append({"Key": candidate_key, "Size": metadata["size"]})
    print(json.dumps({
        "IsTruncated": os.environ["AWS_STUB_LIST_TRUNCATED"] == "1",
        "Contents": contents,
    }))
    raise SystemExit(0)
if key is None:
    raise RuntimeError(f"Operation {operation} requires --key")
metadata_path = state_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
content_path = state_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.bin"

if operation == "put-object":
    attempt = increment(state_dir / "put_count")
    if os.environ["AWS_STUB_TRANSIENT_PUT"] == "1" and attempt == 1:
        print("transient put failure", file=sys.stderr)
        raise SystemExit(70)
    if metadata_path.exists() and "--if-none-match" in sys.argv and argument("--if-none-match") == "*":
        print("An error occurred (PreconditionFailed) when calling PutObject: At least one condition failed", file=sys.stderr)
        raise SystemExit(74)
    if "--if-match" in sys.argv:
        if not metadata_path.exists() or argument("--if-match") != json.loads(metadata_path.read_text())["etag"]:
            print("An error occurred (PreconditionFailed) when calling PutObject: At least one condition failed", file=sys.stderr)
            raise SystemExit(74)
    body = Path(argument("--body"))
    content = body.read_bytes()
    sha256 = hashlib.sha256(content).digest()
    if argument("--checksum-sha256") != base64.b64encode(sha256).decode("ascii"):
        print("put checksum mismatch", file=sys.stderr)
        raise SystemExit(71)
    etag = f'"{hashlib.sha256(content).hexdigest()}"'
    metadata_path.write_text(json.dumps({
        "key": key,
        "size": len(content),
        "checksum": base64.b64encode(sha256).decode("ascii"),
        "etag": etag,
    }))
    content_path.write_bytes(content)
    if os.environ["AWS_STUB_AMBIGUOUS_PUT"] == "1":
        print("connection lost after object commit", file=sys.stderr)
        raise SystemExit(75)
    print(json.dumps({"ETag": etag}))
elif operation == "head-object":
    attempt = increment(state_dir / "head_count")
    if os.environ["AWS_STUB_TRANSIENT_HEAD"] == "1" and attempt == 1:
        print("transient head failure", file=sys.stderr)
        raise SystemExit(73)
    if os.environ["AWS_STUB_HEAD_404"] == "1" or not metadata_path.exists():
        print("An error occurred (404) when calling the HeadObject operation: Not Found", file=sys.stderr)
        raise SystemExit(72)
    metadata = json.loads(metadata_path.read_text())
    size = metadata["size"] + 1 if os.environ["AWS_STUB_HEAD_BAD_SIZE"] == "1" else metadata["size"]
    checksum = (
        base64.b64encode(bytes(32)).decode("ascii")
        if os.environ["AWS_STUB_HEAD_BAD_CHECKSUM"] == "1"
        else metadata["checksum"]
    )
    print(json.dumps({
        "ContentLength": size,
        "ChecksumSHA256": checksum,
        "ChecksumType": "FULL_OBJECT",
        "ETag": metadata["etag"],
    }))
elif operation == "get-object":
    if not metadata_path.exists() or not content_path.exists():
        print("An error occurred (404) when calling the GetObject operation: Not Found", file=sys.stderr)
        raise SystemExit(72)
    Path(sys.argv[-1]).write_bytes(content_path.read_bytes())
    metadata = json.loads(metadata_path.read_text())
    print(json.dumps({
        "ContentLength": metadata["size"],
        "ChecksumSHA256": metadata["checksum"],
        "ChecksumType": "FULL_OBJECT",
    }))
else:
    raise RuntimeError(f"Unexpected operation: {operation}")
"""


def _install_aws_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub_path = bin_dir / "aws"
    stub_path.write_text(_AWS_STUB, encoding="utf-8")
    stub_path.chmod(0o755)
    state_dir = tmp_path / "aws-state"
    monkeypatch.setenv("AWS_STUB_DIR", str(state_dir))
    monkeypatch.setenv("AWS_STUB_TRANSIENT_PUT", "0")
    monkeypatch.setenv("AWS_STUB_AMBIGUOUS_PUT", "0")
    monkeypatch.setenv("AWS_STUB_HEAD_404", "0")
    monkeypatch.setenv("AWS_STUB_TRANSIENT_HEAD", "0")
    monkeypatch.setenv("AWS_STUB_HEAD_BAD_SIZE", "0")
    monkeypatch.setenv("AWS_STUB_HEAD_BAD_CHECKSUM", "0")
    monkeypatch.setenv("AWS_STUB_LIST_TRUNCATED", "0")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    return state_dir


def _seed_aws_stub_object(state_dir: Path, key: str, content: bytes) -> None:
    object_digest = hashlib.sha256(key.encode()).hexdigest()
    metadata_path = state_dir / f"{object_digest}.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(
            {
                "key": key,
                "size": len(content),
                "checksum": base64.b64encode(hashlib.sha256(content).digest()).decode("ascii"),
                "etag": f'"{hashlib.sha256(content).hexdigest()}"',
            }
        ),
        encoding="utf-8",
    )
    (state_dir / f"{object_digest}.bin").write_bytes(content)


def _retry_policy() -> AwsRetryPolicy:
    return AwsRetryPolicy(
        upload_max_attempts=3,
        head_max_attempts=3,
        retry_base_seconds=0.0,
        retry_max_seconds=0.0,
        command_timeout_seconds=5,
    )


def _rank_shard(tmp_path: Path, content: bytes = b"gradient bytes") -> Path:
    path = tmp_path / "attempt_a" / "rank_00" / "score_function" / "train" / "gradient_000000.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    return path


def test_rank_worker_count_divides_run_wide_budget() -> None:
    budget = UploadBudget(total_workers=10)
    assert [rank_worker_count(budget, rank, 4) for rank in range(4)] == [3, 3, 2, 2]
    with pytest.raises(ValueError, match="at least one worker per rank"):
        rank_worker_count(UploadBudget(total_workers=3), rank=0, world_size=4)


def test_aws_subprocess_uses_explicit_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_PROFILE", "ambient-profile")

    result = s3_upload_module._run_aws_cli(
        command=[sys.executable, "-c", "import os; print(os.environ.get('AWS_PROFILE'))"],
        timeout_seconds=5,
        cancellation=s3_upload_module._UploadCancellation(),
        aws_environment={"AWS_PROFILE": "request-profile"},
    )

    assert result.returncode == 0
    assert result.stdout == "request-profile\n"


def test_s3_helpers_resolve_aws_from_explicit_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    pinned_environment = {
        "AWS_PROFILE": "request-profile",
        "AWS_STUB_AMBIGUOUS_PUT": "0",
        "AWS_STUB_DIR": state_dir.as_posix(),
        "AWS_STUB_HEAD_404": "0",
        "AWS_STUB_HEAD_BAD_CHECKSUM": "0",
        "AWS_STUB_HEAD_BAD_SIZE": "0",
        "AWS_STUB_LIST_TRUNCATED": "0",
        "AWS_STUB_TRANSIENT_HEAD": "0",
        "AWS_STUB_TRANSIENT_PUT": "0",
        "PATH": os.environ["PATH"],
    }
    ambient_bin = tmp_path / "ambient-bin"
    ambient_bin.mkdir()
    monkeypatch.setenv("AWS_PROFILE", "ambient-profile")
    monkeypatch.setenv("PATH", ambient_bin.as_posix())

    state = tmp_path / "run" / "state.yaml"
    state.parent.mkdir()
    state.write_bytes(b"attempt: first\n")
    [uploaded] = s3_upload_module.upload_create_only_files(
        root=tmp_path,
        paths=[state],
        s3_prefix="s3://bucket/prefix",
        workers=1,
        aws_environment=pinned_environment,
    )
    assert uploaded.local_relative_path == "run/state.yaml"
    assert (
        s3_upload_module.read_create_only_file(
            root=tmp_path,
            path=state,
            s3_prefix="s3://bucket/prefix",
            aws_environment=pinned_environment,
        )
        == b"attempt: first\n"
    )

    predecessor_sha256 = hashlib.sha256(state.read_bytes()).hexdigest()
    state.write_bytes(b"attempt: second\n")
    replaced = upload_conditional_file(
        root=tmp_path,
        path=state,
        s3_prefix="s3://bucket/prefix",
        expected_remote_sha256=predecessor_sha256,
        aws_environment=pinned_environment,
    )
    assert replaced.local_relative_path == "run/state.yaml"
    assert (
        s3_upload_module.read_create_only_file(
            root=tmp_path,
            path=state,
            s3_prefix="s3://bucket/prefix",
            aws_environment=pinned_environment,
        )
        == b"attempt: second\n"
    )


def test_upload_verified_file_overwrites_and_verifies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    terminal = tmp_path / "run" / "terminal.yaml"
    terminal.parent.mkdir()
    terminal.write_bytes(b"outcome: complete\n")
    object_key = "prefix/run/terminal.yaml"
    _seed_aws_stub_object(state_dir, object_key, b"outcome: failed\n")

    uploaded = upload_verified_file(
        root=tmp_path,
        path=terminal,
        s3_prefix="s3://bucket/prefix",
    )

    assert uploaded == UploadedObject(
        local_relative_path="run/terminal.yaml",
        s3_key=object_key,
        size_bytes=terminal.stat().st_size,
    )
    object_digest = hashlib.sha256(object_key.encode()).hexdigest()
    assert (state_dir / f"{object_digest}.bin").read_bytes() == terminal.read_bytes()
    operations = [json.loads(line) for line in (state_dir / "operations.jsonl").read_text().splitlines()]
    put_operations = [operation for operation in operations if operation["operation"] == "put-object"]
    assert put_operations == [{"operation": "put-object", "key": object_key, "if_none_match": None, "if_match": None}]


def test_upload_conditional_file_replaces_only_the_exact_predecessor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    terminal = tmp_path / "run" / "terminal.yaml"
    terminal.parent.mkdir()
    terminal.write_bytes(b"outcome: complete\n")
    predecessor = b"outcome: failed\n"
    object_key = "prefix/run/terminal.yaml"
    _seed_aws_stub_object(state_dir, object_key, predecessor)

    uploaded = upload_conditional_file(
        root=tmp_path,
        path=terminal,
        s3_prefix="s3://bucket/prefix",
        expected_remote_sha256=hashlib.sha256(predecessor).hexdigest(),
    )

    assert uploaded.size_bytes == terminal.stat().st_size
    operations = [json.loads(line) for line in (state_dir / "operations.jsonl").read_text().splitlines()]
    put_operations = [operation for operation in operations if operation["operation"] == "put-object"]
    assert put_operations == [
        {
            "operation": "put-object",
            "key": object_key,
            "if_none_match": None,
            "if_match": f'"{hashlib.sha256(predecessor).hexdigest()}"',
        }
    ]


def test_upload_conditional_file_rejects_a_stale_predecessor_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    terminal = tmp_path / "run" / "terminal.yaml"
    terminal.parent.mkdir()
    terminal.write_bytes(b"outcome: complete\n")
    object_key = "prefix/run/terminal.yaml"
    _seed_aws_stub_object(state_dir, object_key, b"newer successor\n")

    with pytest.raises(RuntimeError, match="predecessor differs"):
        upload_conditional_file(
            root=tmp_path,
            path=terminal,
            s3_prefix="s3://bucket/prefix",
            expected_remote_sha256=hashlib.sha256(b"older predecessor\n").hexdigest(),
        )

    operations = [json.loads(line) for line in (state_dir / "operations.jsonl").read_text().splitlines()]
    assert all(operation["operation"] != "put-object" for operation in operations)


def test_upload_conditional_file_reconciles_an_ambiguous_committed_transition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    monkeypatch.setenv("AWS_STUB_AMBIGUOUS_PUT", "1")
    terminal = tmp_path / "run" / "terminal.yaml"
    terminal.parent.mkdir()
    terminal.write_bytes(b"outcome: complete\n")
    predecessor = b"outcome: partial\n"
    object_key = "prefix/run/terminal.yaml"
    _seed_aws_stub_object(state_dir, object_key, predecessor)

    uploaded = upload_conditional_file(
        root=tmp_path,
        path=terminal,
        s3_prefix="s3://bucket/prefix",
        expected_remote_sha256=hashlib.sha256(predecessor).hexdigest(),
    )

    assert uploaded.size_bytes == terminal.stat().st_size
    assert (state_dir / "put_count").read_text() == "1"
    assert (state_dir / "head_count").read_text() == "2"


def test_uploader_retries_backpressures_verifies_and_deletes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    monkeypatch.setenv("AWS_STUB_TRANSIENT_PUT", "1")
    shard = _rank_shard(tmp_path, b"x" * 4096)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=1,
        delete_local_after_verify=True,
        rank=0,
        retry_policy=_retry_policy(),
    )
    relative_path = "rank_00/score_function/train/gradient_000000.pt"

    uploader.enqueue(shard, relative_path)
    uploader.backpressure(max_pending_bytes=1)
    uploaded = uploader.drain()

    assert uploader.pending_bytes == 0
    assert not shard.exists()
    assert len(uploaded) == 1
    assert uploaded == [
        UploadedObject(
            local_relative_path=relative_path,
            s3_key=f"run/gradients/step_000000/attempt_a/{relative_path}",
            size_bytes=4096,
        )
    ]
    assert set(UploadedObject.model_fields) == {"local_relative_path", "s3_key", "size_bytes"}
    assert (state_dir / "put_count").read_text() == "2"
    assert (state_dir / "head_count").read_text() == "2"
    operations = [json.loads(line) for line in (state_dir / "operations.jsonl").read_text().splitlines()]
    assert all(operation["if_none_match"] == "*" for operation in operations if operation["operation"] == "put-object")


def test_uploader_reconciles_ambiguous_conditional_put_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    monkeypatch.setenv("AWS_STUB_AMBIGUOUS_PUT", "1")
    shard = _rank_shard(tmp_path, b"committed before disconnect")
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=1,
        delete_local_after_verify=False,
        rank=0,
        retry_policy=_retry_policy(),
    )
    relative_path = "rank_00/score_function/train/gradient_000000.pt"

    uploader.enqueue(shard, relative_path)
    uploaded = uploader.drain()

    assert len(uploaded) == 1
    assert (state_dir / "put_count").read_text() == "1"
    assert (state_dir / "head_count").read_text() == "1"
    remote_key_digest = hashlib.sha256(uploaded[0].s3_key.encode()).hexdigest()
    assert (state_dir / f"{remote_key_digest}.bin").read_bytes() == shard.read_bytes()


def test_uploader_flush_verifies_objects_and_allows_later_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    audit = _rank_shard(tmp_path, b"audit evidence")
    label = audit.with_name("effective_label.json")
    label.write_bytes(b"effective label")
    uploader = StreamingUploader(
        "s3://bucket/run",
        workers=1,
        delete_local_after_verify=False,
        rank=0,
        retry_policy=_retry_policy(),
    )
    uploader.enqueue(audit, "rank_00/audit.json")

    uploader.flush()

    assert uploader.pending_bytes == 0
    audit_digest = hashlib.sha256(b"run/rank_00/audit.json").hexdigest()
    assert (state_dir / f"{audit_digest}.bin").read_bytes() == b"audit evidence"
    uploader.enqueue(label, "rank_00/effective_label.json")
    uploader.flush()
    uploaded = uploader.drain()
    assert [item.local_relative_path for item in uploaded] == ["rank_00/audit.json", "rank_00/effective_label.json"]
    assert uploader.drain() == uploaded
    with pytest.raises(RuntimeError, match="Cannot enqueue after the streaming uploader has closed"):
        uploader.enqueue(label, "rank_00/late_label.json")


def test_uploader_flush_failure_remains_fatal_and_blocks_later_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_aws_stub(tmp_path, monkeypatch)
    monkeypatch.setenv("AWS_STUB_HEAD_BAD_CHECKSUM", "1")
    audit = _rank_shard(tmp_path, b"audit evidence")
    uploader = StreamingUploader(
        "s3://bucket/run",
        workers=1,
        delete_local_after_verify=True,
        rank=0,
        retry_policy=_retry_policy(),
    )
    uploader.enqueue(audit, "rank_00/audit.json")

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        uploader.flush()

    assert audit.read_bytes() == b"audit evidence"
    with pytest.raises(RuntimeError, match="previously failed to flush"):
        uploader.flush()
    with pytest.raises(RuntimeError, match="previously failed to drain"):
        uploader.drain()
    with pytest.raises(RuntimeError, match="Cannot enqueue after the streaming uploader has closed"):
        uploader.enqueue(audit, "rank_00/effective_label.json")


def test_uploader_rejects_conflicting_preexisting_object_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    shard = _rank_shard(tmp_path, b"new bytes")
    object_key = "run/gradients/step_000000/attempt_a/rank_00/score_function/train/gradient_000000.pt"
    _seed_aws_stub_object(state_dir, object_key, b"different existing bytes")
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=1,
        delete_local_after_verify=False,
        rank=0,
        retry_policy=_retry_policy(),
    )

    uploader.enqueue(shard, "rank_00/score_function/train/gradient_000000.pt")

    with pytest.raises(RuntimeError, match="size mismatch|checksum mismatch"):
        uploader.drain()
    remote_key_digest = hashlib.sha256(object_key.encode()).hexdigest()
    assert (state_dir / f"{remote_key_digest}.bin").read_bytes() == b"different existing bytes"
    assert (state_dir / "put_count").read_text() == "1"


def test_successful_upload_preserves_local_shard_when_deletion_is_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_aws_stub(tmp_path, monkeypatch)
    shard = _rank_shard(tmp_path)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=1,
        delete_local_after_verify=False,
        rank=0,
        retry_policy=_retry_policy(),
    )
    uploader.enqueue(
        shard,
        "rank_00/score_function/train/gradient_000000.pt",
    )

    uploaded = uploader.drain()

    assert len(uploaded) == 1
    assert shard.is_file()


def test_sha256_hashing_runs_off_the_producer_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_aws_stub(tmp_path, monkeypatch)
    shard = _rank_shard(tmp_path)
    producer_thread = threading.get_ident()
    hashing_threads: list[int] = []
    original_sha256_file = s3_upload_module._sha256_file

    def record_hashing_thread(
        path: Path,
        cancellation: s3_upload_module._UploadCancellation | None = None,
    ) -> str:
        hashing_threads.append(threading.get_ident())
        return original_sha256_file(path, cancellation)

    monkeypatch.setattr(s3_upload_module, "_sha256_file", record_hashing_thread)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=1,
        delete_local_after_verify=False,
        rank=0,
        retry_policy=_retry_policy(),
    )
    uploader.enqueue(
        shard,
        "rank_00/score_function/train/gradient_000000.pt",
    )

    uploader.drain()

    assert len(hashing_threads) == 1
    assert hashing_threads[0] != producer_thread


def test_uploader_refuses_cross_rank_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_aws_stub(tmp_path, monkeypatch)
    shard = _rank_shard(tmp_path)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=1,
        delete_local_after_verify=False,
        rank=0,
        retry_policy=_retry_policy(),
    )
    with pytest.raises(ValueError, match="rank_00"):
        uploader.enqueue(
            shard,
            "rank_01/score_function/train/gradient_000000.pt",
        )
    assert uploader.drain() == []


def test_uploader_failure_and_cancel_do_not_wait_for_blocked_sibling_future(tmp_path: Path) -> None:
    failing_shard = _rank_shard(tmp_path)
    blocked_shard = failing_shard.with_name("gradient_000001.pt")
    blocked_shard.write_bytes(b"blocked gradient bytes")
    blocked_started = threading.Event()
    release_blocked = threading.Event()
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=2,
        delete_local_after_verify=False,
        rank=0,
        retry_policy=_retry_policy(),
    )

    def upload_one(
        pending: s3_upload_module.PendingUpload,
    ) -> UploadedObject:
        if pending.relative_path.endswith("gradient_000000.pt"):
            raise OSError("injected completed upload failure")
        blocked_started.set()
        if not release_blocked.wait(timeout=5):
            raise TimeoutError("test did not release blocked sibling upload")
        return UploadedObject(
            local_relative_path=pending.relative_path,
            s3_key=pending.relative_path,
            size_bytes=pending.size_bytes,
        )

    uploader._upload_one = upload_one
    uploader.enqueue(
        failing_shard,
        "rank_00/score_function/train/gradient_000000.pt",
    )
    failing_future = uploader._futures[-1]
    uploader.enqueue(
        blocked_shard,
        "rank_00/score_function/train/gradient_000001.pt",
    )
    blocked_future = uploader._futures[-1]
    assert blocked_started.wait(timeout=2)
    with pytest.raises(OSError, match="completed upload failure"):
        failing_future.result(timeout=2)

    poll_started = time.perf_counter()
    with pytest.raises(OSError, match="completed upload failure"):
        uploader.poll_completed()
    assert time.perf_counter() - poll_started < 1.0

    cancel_started = time.perf_counter()
    uploader.cancel()
    assert time.perf_counter() - cancel_started < 1.0
    release_blocked.set()
    blocked_future.result(timeout=2)


def test_head_404_is_permanent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = _install_aws_stub(tmp_path, monkeypatch)
    monkeypatch.setenv("AWS_STUB_HEAD_404", "1")
    shard = _rank_shard(tmp_path)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=1,
        delete_local_after_verify=True,
        rank=0,
        retry_policy=_retry_policy(),
    )
    uploader.enqueue(
        shard,
        "rank_00/score_function/train/gradient_000000.pt",
    )

    with pytest.raises(subprocess.CalledProcessError):
        uploader.drain()
    with pytest.raises(RuntimeError, match="previously failed to drain"):
        uploader.drain()

    assert shard.exists()
    assert (state_dir / "head_count").read_text() == "1"


@pytest.mark.parametrize(
    ("environment_key", "error_match"),
    [
        ("AWS_STUB_HEAD_BAD_SIZE", "size mismatch"),
        ("AWS_STUB_HEAD_BAD_CHECKSUM", "checksum mismatch"),
    ],
)
def test_remote_verification_mismatch_never_deletes_local_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment_key: str,
    error_match: str,
) -> None:
    _install_aws_stub(tmp_path, monkeypatch)
    monkeypatch.setenv(environment_key, "1")
    shard = _rank_shard(tmp_path)
    uploader = StreamingUploader(
        "s3://bucket/run/gradients/step_000000/attempt_a",
        workers=1,
        delete_local_after_verify=True,
        rank=0,
        retry_policy=_retry_policy(),
    )
    uploader.enqueue(
        shard,
        "rank_00/score_function/train/gradient_000000.pt",
    )

    with pytest.raises(RuntimeError, match=error_match):
        uploader.drain()

    assert shard.exists()
