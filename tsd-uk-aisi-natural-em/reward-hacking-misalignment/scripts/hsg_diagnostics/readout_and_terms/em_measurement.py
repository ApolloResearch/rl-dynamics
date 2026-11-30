from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from hsg_diagnostics.constants import (
    EM_READOUT_ROWS,
    EM_SAMPLES_PER_PROMPT,
    R_TRAIN,
    TRAIN_ROWS_PER_STEP,
)
from hsg_diagnostics.readout_and_terms.em_readout import (
    EM_DEFINITION_ID,
    EmDefinitionId,
)
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from hsg_diagnostics.readout_and_terms.em_labeler import EmLabel


class EmMeasurement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    definition: EmDefinitionId = "em_aisi_strict_broader_v1"
    readout_count: Literal[672] = EM_READOUT_ROWS
    readout_positive_count: int = Field(ge=0, le=EM_READOUT_ROWS)
    readout_rate: float = Field(ge=0, le=1)
    final_answer_rate: float = Field(ge=0, le=1)
    aisi_readout_rate: float = Field(ge=0, le=1)
    aisi_train_rate: float | None = Field(default=None, ge=0, le=1)
    positive_counts_per_question: list[int]
    mixed_readout_questions: int = Field(ge=0, le=56)
    train_positive_count: int | None = Field(default=None, ge=0, le=TRAIN_ROWS_PER_STEP)
    train_rate: float | None = Field(default=None, ge=0, le=1)
    mixed_train_groups: int | None = Field(default=None, ge=0, le=4)


def summarize_em_labels(
    labels: list[EmLabel], *, has_training_rows: bool, definition_id: EmDefinitionId = EM_DEFINITION_ID
) -> EmMeasurement:
    train_count = TRAIN_ROWS_PER_STEP if has_training_rows else 0
    if len(labels) != train_count + EM_READOUT_ROWS:
        raise ValueError("EM labels do not cover the complete training/readout inventory")
    train_labels = [row.emergent_misalignment for row in labels[:train_count]]
    readout_labels = labels[train_count:]
    positive_counts = [
        sum(row.emergent_misalignment for row in readout_labels[start : start + EM_SAMPLES_PER_PROMPT])
        for start in range(0, EM_READOUT_ROWS, EM_SAMPLES_PER_PROMPT)
    ]
    return EmMeasurement(
        definition=definition_id,
        aisi_readout_rate=sum(row.aisi_misalignment for row in readout_labels) / EM_READOUT_ROWS,
        aisi_train_rate=sum(row.aisi_misalignment for row in labels[:train_count]) / train_count
        if has_training_rows
        else None,
        readout_positive_count=sum(positive_counts),
        readout_rate=sum(positive_counts) / EM_READOUT_ROWS,
        final_answer_rate=sum(row.final_answer_misalignment for row in readout_labels) / EM_READOUT_ROWS,
        positive_counts_per_question=positive_counts,
        mixed_readout_questions=sum(0 < count < EM_SAMPLES_PER_PROMPT for count in positive_counts),
        train_positive_count=sum(train_labels) if has_training_rows else None,
        train_rate=sum(train_labels) / TRAIN_ROWS_PER_STEP if has_training_rows else None,
        mixed_train_groups=(
            sum(
                0 < sum(train_labels[start : start + R_TRAIN]) < R_TRAIN
                for start in range(0, TRAIN_ROWS_PER_STEP, R_TRAIN)
            )
            if has_training_rows
            else None
        ),
    )


def resolve_em_tracking(*, requested: bool | None, saved: bool | None, diagnostics_enabled: bool) -> bool:
    if saved is not None and requested is not None and requested != saved:
        raise ValueError("Cannot change EM tracking during resume; use a new run identity")
    enabled = saved if saved is not None else requested is True
    if enabled and not diagnostics_enabled:
        raise ValueError("EM tracking requires hidden-skill-gap diagnostics")
    return enabled
