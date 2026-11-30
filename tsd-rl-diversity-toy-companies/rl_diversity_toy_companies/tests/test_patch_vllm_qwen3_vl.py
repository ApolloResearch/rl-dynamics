from pathlib import Path

import pytest

from rl_diversity_toy_companies.vllm import patch_vllm_qwen3_vl


def test_is_qwen3_vl_patch_applied_detects_mapper_rule(tmp_path: Path) -> None:
    target = tmp_path / "qwen3_vl.py"
    target.write_text(patch_vllm_qwen3_vl.PATCHED, encoding="utf-8")

    is_patched = patch_vllm_qwen3_vl.is_qwen3_vl_patch_applied(target)

    assert is_patched


def test_is_qwen3_vl_patch_applied_detects_missing_mapper_rule(tmp_path: Path) -> None:
    target = tmp_path / "qwen3_vl.py"
    target.write_text(patch_vllm_qwen3_vl.UNPATCHED, encoding="utf-8")

    is_patched = patch_vllm_qwen3_vl.is_qwen3_vl_patch_applied(target)

    assert not is_patched


def test_apply_patch_adds_mapper_rule(tmp_path: Path) -> None:
    target = tmp_path / "qwen3_vl.py"
    target.write_text(patch_vllm_qwen3_vl.UNPATCHED, encoding="utf-8")

    outcome = patch_vllm_qwen3_vl.apply_patch(target)

    assert outcome == "patched"
    assert patch_vllm_qwen3_vl.is_qwen3_vl_patch_applied(target)
    assert (tmp_path / "qwen3_vl.py.bak").read_text(encoding="utf-8") == patch_vllm_qwen3_vl.UNPATCHED


def test_apply_patch_refreshes_stale_backup_from_older_vllm(tmp_path: Path) -> None:
    target = tmp_path / "qwen3_vl.py"
    target.write_text(patch_vllm_qwen3_vl.UNPATCHED, encoding="utf-8")
    backup = tmp_path / "qwen3_vl.py.bak"
    backup.write_text("mapper block from an older vllm install\n", encoding="utf-8")

    outcome = patch_vllm_qwen3_vl.apply_patch(target)

    assert outcome == "patched"
    assert backup.read_text(encoding="utf-8") == patch_vllm_qwen3_vl.UNPATCHED


def test_apply_patch_keeps_backup_matching_current_target(tmp_path: Path) -> None:
    target = tmp_path / "qwen3_vl.py"
    target.write_text(patch_vllm_qwen3_vl.UNPATCHED, encoding="utf-8")
    backup = tmp_path / "qwen3_vl.py.bak"
    backup.write_text(patch_vllm_qwen3_vl.UNPATCHED, encoding="utf-8")

    outcome = patch_vllm_qwen3_vl.apply_patch(target)

    assert outcome == "patched"
    assert backup.read_text(encoding="utf-8") == patch_vllm_qwen3_vl.UNPATCHED


def test_apply_patch_leaves_no_tmp_files(tmp_path: Path) -> None:
    target = tmp_path / "qwen3_vl.py"
    target.write_text(patch_vllm_qwen3_vl.UNPATCHED, encoding="utf-8")

    patch_vllm_qwen3_vl.apply_patch(target)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["qwen3_vl.py", "qwen3_vl.py.bak"]


def test_check_mode_exits_zero_when_mapper_rule_is_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "qwen3_vl.py"
    target.write_text(patch_vllm_qwen3_vl.PATCHED, encoding="utf-8")
    monkeypatch.setattr(patch_vllm_qwen3_vl, "find_qwen3_vl_path", lambda: target)

    with pytest.raises(SystemExit) as exc_info:
        patch_vllm_qwen3_vl.main(check=True)

    assert exc_info.value.code == 0


def test_check_mode_exits_nonzero_when_mapper_rule_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "qwen3_vl.py"
    target.write_text(patch_vllm_qwen3_vl.UNPATCHED, encoding="utf-8")
    monkeypatch.setattr(patch_vllm_qwen3_vl, "find_qwen3_vl_path", lambda: target)

    with pytest.raises(SystemExit) as exc_info:
        patch_vllm_qwen3_vl.main(check=True)

    assert exc_info.value.code == 1
