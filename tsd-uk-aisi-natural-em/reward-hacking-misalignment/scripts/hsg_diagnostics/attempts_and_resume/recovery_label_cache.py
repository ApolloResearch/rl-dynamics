"""Plan whole-label-set invalidation for an uncommitted disposable validation update."""

import re
import stat
from pathlib import Path
from typing import Literal

from hsg_diagnostics.constants import (
    POPULATION_READOUT,
    POPULATION_TRAIN,
    TOTAL_STEPS,
    TRAIN_ROWS_PER_STEP,
    ReadoutRowCount,
    global_rollout_id,
    readout_rows_for_run,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    BEHAVIOR_ID,
    DEFINITION_ID,
    LabelInventory,
)
from pydantic import BaseModel, ConfigDict, Field

_AGGREGATE_FILENAMES = frozenset({"inventory.json", "labels.jsonl", "coverage.json", "complete.json"})
_CHUNK_PATH = re.compile(r"(?:labels|imputations)/chunk_([0-9]{6})\.jsonl")


class LabelCacheRecoveryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    policy: Literal["regenerate_all_uncommitted_labels"]
    optimizer_step: int = Field(ge=0, lt=TOTAL_STEPS)
    label_set_relative_path: str
    shared_definition_relative_path: str
    expected_rollout_ids: tuple[str, ...]
    remove_relative_paths: tuple[str, ...]
    retained_label_count: Literal[0]
    regenerated_training_label_count: Literal[64]
    regenerated_readout_label_count: ReadoutRowCount
    diagnostic_labels_may_change: Literal[True]


def plan_label_cache_recovery(
    *,
    label_set_root: Path,
    run_root: Path,
    optimizer_step: int,
) -> LabelCacheRecoveryPlan:
    """Select files for preservation and later removal; never mutate the cache.

    The caller must first prove this update has no committed checkpoint transaction.
    A label-set complete.json only commits grading, so it is allowed here. Ordinary
    labels do not bind their input text; replay therefore regenerates every label,
    including the training labels, instead of claiming their old inputs are proven.
    """
    if type(optimizer_step) is not int or optimizer_step not in range(TOTAL_STEPS):
        raise ValueError("label-cache recovery step must be an integer in [0, 400)")
    _require_canonical_directory(run_root)
    _require_canonical_directory(label_set_root)
    expected_root = run_root / "behaviors" / BEHAVIOR_ID / DEFINITION_ID / f"step_{optimizer_step:06d}"
    if label_set_root != expected_root:
        raise ValueError("label-set root does not match the run, active definition and recovery step")

    relative_paths: list[str] = []
    for path in sorted(label_set_root.rglob("*")):
        relative_path = path.relative_to(label_set_root).as_posix()
        metadata = path.lstat()
        if stat.S_ISDIR(metadata.st_mode):
            if relative_path not in {"labels", "imputations"}:
                raise ValueError(f"unexpected label-cache directory: {relative_path}")
            continue
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"label-cache entry must be a regular file or allowed directory: {relative_path}")
        chunk = _CHUNK_PATH.fullmatch(relative_path)
        if relative_path not in _AGGREGATE_FILENAMES and (
            chunk is None or int(chunk.group(1)) >= TRAIN_ROWS_PER_STEP + readout_rows_for_run(run_root.name)
        ):
            raise ValueError(f"unexpected label-cache file: {relative_path}")
        relative_paths.append(path.relative_to(run_root).as_posix())

    inventory = LabelInventory.model_validate_json((label_set_root / "inventory.json").read_bytes())
    expected_rollout_ids = tuple(
        [global_rollout_id(run_root.name, optimizer_step, POPULATION_TRAIN, row) for row in range(TRAIN_ROWS_PER_STEP)]
        + [
            global_rollout_id(run_root.name, optimizer_step, POPULATION_READOUT, row)
            for row in range(readout_rows_for_run(run_root.name))
        ]
    )
    if inventory.definition_id != DEFINITION_ID:
        raise ValueError("label inventory does not use the active behavior definition")
    if tuple(row.rollout_id for row in inventory.rows) != expected_rollout_ids:
        raise ValueError("label inventory differs from the canonical training and readout rollout IDs")

    return LabelCacheRecoveryPlan(
        policy="regenerate_all_uncommitted_labels",
        optimizer_step=optimizer_step,
        label_set_relative_path=label_set_root.relative_to(run_root).as_posix(),
        shared_definition_relative_path=(label_set_root.parent / "definition.json").relative_to(run_root).as_posix(),
        expected_rollout_ids=expected_rollout_ids,
        remove_relative_paths=tuple(relative_paths),
        retained_label_count=0,
        regenerated_training_label_count=64,
        regenerated_readout_label_count=readout_rows_for_run(run_root.name),
        diagnostic_labels_may_change=True,
    )


def _require_canonical_directory(path: Path) -> None:
    if not path.is_absolute() or path.resolve(strict=True) != path or not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f"recovery directory must be a canonical absolute directory: {path}")
