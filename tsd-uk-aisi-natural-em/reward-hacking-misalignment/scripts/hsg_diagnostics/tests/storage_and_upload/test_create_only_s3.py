import base64
import hashlib
import json
import subprocess
from pathlib import Path

import hsg_diagnostics.storage_and_upload.s3_upload as s3_upload_module
import pytest


class FakeAws:
    def __init__(self, objects: dict[str, bytes], *, is_truncated: bool = False) -> None:
        self.objects = objects
        self.is_truncated = is_truncated

    def __call__(self, **kwargs: object) -> subprocess.CompletedProcess[str]:
        command = kwargs["command"]
        if not isinstance(command, list):
            raise TypeError("command must be a list")
        operation = command[2]
        if operation == "list-objects-v2":
            prefix = command[command.index("--prefix") + 1]
            contents = [{"Key": key, "Size": len(content)} for key, content in self.objects.items() if key.startswith(prefix)]
            stdout = json.dumps({"IsTruncated": self.is_truncated, "Contents": contents})
        elif operation == "get-object":
            key = command[command.index("--key") + 1]
            content = self.objects[key]
            Path(command[-1]).write_bytes(content)
            stdout = json.dumps({"ContentLength": len(content)})
        else:
            raise AssertionError(f"unexpected AWS operation: {operation}")
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")


def _label_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "behaviors"
    label_dir = root / "unfaithful_cot" / "step_000001" / "labels"
    label_dir.mkdir(parents=True)
    return root, label_dir / "chunk_000000.jsonl", label_dir / "chunk_000001.jsonl"


def test_restore_downloads_remote_subset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, missing_remote, present_remote = _label_paths(tmp_path)
    remote_key = f"run/{present_remote.relative_to(root).as_posix()}"
    monkeypatch.setattr(
        s3_upload_module,
        "_run_aws_cli_with_retries",
        FakeAws({remote_key: b'{"remote":true}\n'}),
    )

    restored = s3_upload_module.restore_create_only_files(
        root=root,
        paths=[missing_remote, present_remote],
        s3_prefix="s3://bucket/run",
        workers=2,
    )

    assert restored == [present_remote]
    assert not missing_remote.exists()
    assert present_remote.read_bytes() == b'{"remote":true}\n'


def test_read_create_only_file_returns_remote_bytes_without_later_checksum_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, target, _ = _label_paths(tmp_path)
    remote_key = f"run/{target.relative_to(root).as_posix()}"
    monkeypatch.setattr(
        s3_upload_module,
        "_run_aws_cli_with_retries",
        FakeAws({remote_key: b'{"remote":true}\n'}),
    )

    content = s3_upload_module.read_create_only_file(
        root=root,
        path=target,
        s3_prefix="s3://bucket/run",
    )

    assert content == b'{"remote":true}\n'
    assert not target.exists()


def test_read_create_only_file_returns_none_for_absent_object(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, target, _ = _label_paths(tmp_path)

    def absent(**kwargs: object) -> subprocess.CompletedProcess[str]:
        command = kwargs["command"]
        if not isinstance(command, list):
            raise TypeError("command must be a list")
        raise subprocess.CalledProcessError(255, command, output="", stderr="NoSuchKey")

    monkeypatch.setattr(s3_upload_module, "_run_aws_cli_with_retries", absent)

    content = s3_upload_module.read_create_only_file(
        root=root,
        path=target,
        s3_prefix="s3://bucket/run",
    )

    assert content is None
    assert not target.exists()


def test_read_create_only_file_ignores_remote_checksum_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, target, _ = _label_paths(tmp_path)
    content = b'{"remote":true}\n'

    def corrupt(**kwargs: object) -> subprocess.CompletedProcess[str]:
        command = kwargs["command"]
        if not isinstance(command, list):
            raise TypeError("command must be a list")
        Path(command[-1]).write_bytes(content)
        stdout = json.dumps(
            {
                "ContentLength": len(content),
                "ChecksumSHA256": "not-used",
                "ChecksumType": "FULL_OBJECT",
            }
        )
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(s3_upload_module, "_run_aws_cli_with_retries", corrupt)

    assert (
        s3_upload_module.read_create_only_file(
            root=root,
            path=target,
            s3_prefix="s3://bucket/run",
        )
        == content
    )


def test_restore_rejects_unexpected_remote_chunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, expected, _ = _label_paths(tmp_path)
    label_parent = expected.parent.relative_to(root).as_posix()
    unexpected_key = f"run/{label_parent}/chunk_999999.jsonl"
    monkeypatch.setattr(
        s3_upload_module,
        "_run_aws_cli_with_retries",
        FakeAws({unexpected_key: b'{"unexpected":true}\n'}),
    )

    with pytest.raises(ValueError, match="Unexpected create-only S3 objects"):
        s3_upload_module.restore_create_only_files(
            root=root,
            paths=[expected],
            s3_prefix="s3://bucket/run",
            workers=1,
        )


def test_upload_rejects_existing_local_remote_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, target, _ = _label_paths(tmp_path)
    local_content = b'{"local":true}\n'
    remote_content = b'{"remote":true}\n'
    target.write_bytes(local_content)

    def existing_remote(**kwargs: object) -> dict[str, object]:
        del kwargs
        return {
            "ContentLength": len(remote_content),
            "ChecksumSHA256": base64.b64encode(hashlib.sha256(remote_content).digest()).decode("ascii"),
            "ChecksumType": "FULL_OBJECT",
        }

    monkeypatch.setattr(s3_upload_module, "_put_s3_object_if_absent", existing_remote)

    with pytest.raises(RuntimeError, match="size mismatch|checksum mismatch"):
        s3_upload_module.upload_create_only_files(
            root=root,
            paths=[target],
            s3_prefix="s3://bucket/run",
            workers=1,
        )


def test_upload_result_does_not_publish_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, target, _ = _label_paths(tmp_path)
    content = b'{"local":true}\n'
    target.write_bytes(content)

    def uploaded_remote(**kwargs: object) -> dict[str, object]:
        del kwargs
        return {
            "ContentLength": len(content),
            "ChecksumSHA256": base64.b64encode(hashlib.sha256(content).digest()).decode("ascii"),
            "ChecksumType": "FULL_OBJECT",
        }

    monkeypatch.setattr(s3_upload_module, "_put_s3_object_if_absent", uploaded_remote)

    [uploaded] = s3_upload_module.upload_create_only_files(
        root=root,
        paths=[target],
        s3_prefix="s3://bucket/run",
        workers=1,
    )

    assert uploaded.model_dump() == {
        "local_relative_path": target.relative_to(root).as_posix(),
        "s3_key": f"run/{target.relative_to(root).as_posix()}",
        "size_bytes": len(content),
    }


def test_restore_rejects_truncated_listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, target, _ = _label_paths(tmp_path)
    monkeypatch.setattr(
        s3_upload_module,
        "_run_aws_cli_with_retries",
        FakeAws({}, is_truncated=True),
    )

    with pytest.raises(RuntimeError, match="listing was unexpectedly truncated"):
        s3_upload_module.restore_create_only_files(
            root=root,
            paths=[target],
            s3_prefix="s3://bucket/run",
            workers=1,
        )
