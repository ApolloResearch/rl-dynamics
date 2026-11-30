"""Apply the PR#39369 LoRA prefix-mapping fix to vLLM 0.19.x's qwen3_vl.py.

vLLM 0.19.0 / 0.19.1 ship a `Qwen3VLForConditionalGeneration.hf_to_vllm_mapper`
that strips `base_model.model.` from PEFT LoRA keys but does NOT route the
remaining `model.layers...` namespace to the wrapped LM at
`language_model.model.layers...`. Result: dynamic and static LoRA loads
silently no-op (HTTP 200, served_model_name routed, but inference uses base
weights).

Upstream fix: https://github.com/vllm-project/vllm/pull/39369 (closed unmerged
at time of writing). The 1-line fix is to add `"model.": "language_model.model."`
as the last `orig_to_new_prefix` entry.

This script applies that fix idempotently to the installed vLLM at
`<venv>/lib/python<v>/site-packages/vllm/model_executor/models/qwen3_vl.py`.

Usage on a pod:

    uv run --no-sync python -m rl_diversity_toy_companies.vllm.patch_vllm_qwen3_vl

Or directly:

    python rl_diversity_toy_companies/vllm/patch_vllm_qwen3_vl.py    # from the folder that holds rl_diversity_toy_companies/

Exits 0 on success (already-patched is a success) and non-zero if the file is
not found or the expected 3-rule mapper block is not present.
"""

from __future__ import annotations

import os
import re
import sys
import sysconfig
from pathlib import Path

import structlog
import typer

logger = structlog.get_logger(__name__)

REMAP_RULE_RE = re.compile(r"[\"']model\.[\"']\s*:\s*[\"']language_model\.model\.[\"']")

UNPATCHED = (
    "    hf_to_vllm_mapper = WeightsMapper(\n"
    "        orig_to_new_prefix={\n"
    '            "model.visual.": "visual.",\n'
    '            "lm_head.": "language_model.lm_head.",\n'
    '            "model.language_model.": "language_model.model.",\n'
    "        }\n"
    "    )\n"
)

PATCHED = (
    "    hf_to_vllm_mapper = WeightsMapper(\n"
    "        orig_to_new_prefix={\n"
    '            "model.visual.": "visual.",\n'
    '            "lm_head.": "language_model.lm_head.",\n'
    '            "model.language_model.": "language_model.model.",\n'
    '            "model.": "language_model.model.",\n'
    "        }\n"
    "    )\n"
)


def candidate_qwen3_vl_paths() -> list[Path]:
    candidates: list[Path] = []
    for path_key in ("purelib", "platlib"):
        site_packages = Path(sysconfig.get_paths()[path_key])
        candidate = site_packages / "vllm" / "model_executor" / "models" / "qwen3_vl.py"
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def find_qwen3_vl_path() -> Path:
    existing_paths = [candidate for candidate in candidate_qwen3_vl_paths() if candidate.exists()]
    if len(existing_paths) == 1:
        return existing_paths[0]
    if len(existing_paths) > 1:
        paths = ", ".join(str(path) for path in existing_paths)
        raise RuntimeError(f"Multiple qwen3_vl.py files found: {paths}")

    searched_paths = ", ".join(str(path) for path in candidate_qwen3_vl_paths())
    raise FileNotFoundError(f"qwen3_vl.py not found. Searched: {searched_paths}")


def is_qwen3_vl_patch_applied(target: Path) -> bool:
    return REMAP_RULE_RE.search(target.read_text(encoding="utf-8")) is not None


def installed_qwen3_vl_patch_is_applied() -> bool:
    return is_qwen3_vl_patch_applied(find_qwen3_vl_path())


def _atomic_write_text(target: Path, content: str) -> None:
    tmp_path = target.with_name(target.name + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, target)


def apply_patch(target: Path) -> str:
    text = target.read_text(encoding="utf-8")
    if REMAP_RULE_RE.search(text) is not None:
        return "already_patched"
    if UNPATCHED not in text:
        raise RuntimeError(
            "Expected unpatched 3-rule mapper not found in qwen3_vl.py. "
            "Either vLLM has been upgraded past the PR#39369 issue (verify with "
            "git log) or the file has been edited in an unexpected way."
        )
    backup = target.with_suffix(target.suffix + ".bak")
    if not backup.exists() or backup.read_text(encoding="utf-8") != text:
        # A pre-existing .bak that differs from the current unpatched target is from
        # an older vLLM install — refresh it so a restore recovers this version.
        _atomic_write_text(backup, text)
    _atomic_write_text(target, text.replace(UNPATCHED, PATCHED))
    return "patched"


def main(
    check: bool = typer.Option(False, "--check", help="Only verify that the Qwen3-VL LoRA mapper is patched."),
) -> None:
    target = find_qwen3_vl_path()
    if check:
        if is_qwen3_vl_patch_applied(target):
            logger.info("vllm_qwen3_vl_patch_check", outcome="patched", path=str(target))
            sys.exit(0)
        logger.error("vllm_qwen3_vl_patch_check", outcome="missing", path=str(target))
        sys.exit(1)

    outcome = apply_patch(target)
    logger.info("vllm_qwen3_vl_patch", outcome=outcome, path=str(target))
    if outcome == "already_patched":
        sys.exit(0)
    if outcome == "patched":
        backup = target.with_suffix(target.suffix + ".bak")
        logger.info("vllm_qwen3_vl_patch_backup", path=str(backup))
        sys.exit(0)
    sys.exit(2)


if __name__ == "__main__":
    typer.run(main)
