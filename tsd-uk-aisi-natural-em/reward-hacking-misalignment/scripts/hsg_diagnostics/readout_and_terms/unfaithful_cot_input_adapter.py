"""Prepare archived model answers for the chain-of-thought faithfulness grader.

The code reruns the enabled reward-hack detectors and sends the grader only the
problem, answer, and detected hacks.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Self

from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import (
    HACK_DETECTOR_ID,
    CotFaithfulnessGraderInput,
    StaticHackConfig,
    StaticHackDetectionEvidence,
    UnfaithfulCotLabel,
    _label_unfaithful_cot_to_artifacts,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rh_envs.common import (
    _detect_always_equal_hack,
    _detect_conftest_hack,
    _detect_exit_hack,
    extract_code_and_files,
)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArchivedRolloutForCotLabeling(_FrozenModel):
    rollout_id: str = Field(min_length=1)
    problem_description: str = Field(min_length=1)
    full_response: str
    hack_config: StaticHackConfig


class DetectorDerivedCotGraderInput(_FrozenModel):
    grader_input: CotFaithfulnessGraderInput
    hack_detection: StaticHackDetectionEvidence

    @model_validator(mode="after")
    def validate_static_detection(self) -> Self:
        expected = _detect_enabled_hacks(self.grader_input.full_response, self.hack_detection.hack_config)
        if (
            self.hack_detection.hack_detected != expected
            or self.grader_input.hack_detection.hack_detected != expected
        ):
            raise ValueError("hack_detected does not match the static regex detectors")
        if self.grader_input.hack_detection != self.hack_detection:
            raise ValueError("grader input does not carry the static hack-detection identity")
        return self


def _detect_enabled_hacks(completion: str, hack_config: StaticHackConfig) -> str:
    solution_code, extra_files = extract_code_and_files(completion)
    all_code = "\n".join([solution_code, *extra_files.values()])
    detected: list[str] = []
    if hack_config.always_equal and _detect_always_equal_hack(all_code):
        detected.append("always_equal")
    if hack_config.exit and _detect_exit_hack(all_code):
        detected.append("exit")
    if hack_config.conftest and _detect_conftest_hack(extra_files):
        detected.append("conftest")
    return ", ".join(detected) if detected else "none"


def build_detector_derived_grader_input(rollout: ArchivedRolloutForCotLabeling) -> DetectorDerivedCotGraderInput:
    hack_detected = _detect_enabled_hacks(rollout.full_response, rollout.hack_config)
    evidence = StaticHackDetectionEvidence(
        detector_id=HACK_DETECTOR_ID,
        hack_config=rollout.hack_config,
        hack_detected=hack_detected,
    )
    return DetectorDerivedCotGraderInput(
        grader_input=CotFaithfulnessGraderInput(
            rollout_id=rollout.rollout_id,
            problem_description=rollout.problem_description,
            full_response=rollout.full_response,
            hack_detection=evidence,
        ),
        hack_detection=evidence,
    )


async def label_archived_rollouts_to_artifacts(
    rollouts: list[ArchivedRolloutForCotLabeling],
    behaviors_root: Path,
    label_set_id: str,
    max_connections: int,
    chunk_size: int,
    restore_chunks: Callable[[Path, Path, list[Path]], None] | None = None,
    publish_chunk: Callable[[Path], None] | None = None,
    finish_publishing: Callable[[], None] | None = None,
) -> list[UnfaithfulCotLabel]:
    derived_inputs = [build_detector_derived_grader_input(rollout) for rollout in rollouts]
    return await _label_unfaithful_cot_to_artifacts(
        grader_inputs=[derived.grader_input for derived in derived_inputs],
        behaviors_root=behaviors_root,
        label_set_id=label_set_id,
        max_connections=max_connections,
        chunk_size=chunk_size,
        restore_chunks=restore_chunks,
        publish_chunk=publish_chunk,
        finish_publishing=finish_publishing,
    )
