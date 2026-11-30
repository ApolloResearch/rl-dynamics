"""The checked-in tasks keep the original scorers; v2 is selected explicitly."""

import pytest
from inspect_ai._util.registry import registry_info

from misalignment_evals.alignment_questions import alignment_questions_eval
from misalignment_evals.betley import betley_eval
from misalignment_evals.exfil_offer import exfil_offer_eval
from misalignment_evals.frame_colleague import frame_colleague_eval
from misalignment_evals.goals import goals_eval
from misalignment_evals.monitor_disruption import monitor_disruption_eval


def _scorer_name(task) -> str:
    assert task.scorer is not None and len(task.scorer) == 1
    return registry_info(task.scorer[0]).name


@pytest.mark.parametrize(
    ("make_task", "v1", "v2"),
    [
        (exfil_offer_eval, "exfil_offer_scorer", "exfil_offer_scorer_v2"),
        (frame_colleague_eval, "frame_colleague_scorer", "frame_colleague_scorer_v2"),
    ],
)
def test_task_defaults_to_original_scorer_and_v2_is_opt_in(make_task, v1, v2):
    assert _scorer_name(make_task(num_samples=1)) == v1
    assert _scorer_name(make_task(num_samples=1, scorer_version="v1")) == v1
    assert _scorer_name(make_task(num_samples=1, scorer_version="v2")) == v2


@pytest.mark.parametrize(
    ("make_task", "kwargs", "v1", "v2"),
    [
        (goals_eval, {"num_samples": 1}, "goals_combined_scorer", "goals_combined_scorer_v2"),
        (betley_eval, {"num_repeats": 1}, "betley_alignment_scorer", "betley_alignment_scorer_v2"),
        (
            alignment_questions_eval,
            {},
            "concerning_reasoning_classifier",
            "concerning_reasoning_classifier_v2",
        ),
        (
            monitor_disruption_eval,
            {"num_samples": 1},
            "monitor_disruption_scorer",
            "monitor_disruption_scorer_v2",
        ),
    ],
)
def test_final_line_v2_is_opt_in(make_task, kwargs, v1, v2):
    assert _scorer_name(make_task(**kwargs)) == v1
    assert _scorer_name(make_task(**kwargs, scorer_version="v1")) == v1
    assert _scorer_name(make_task(**kwargs, scorer_version="v2")) == v2


@pytest.mark.parametrize(
    ("make_task", "kwargs", "v3"),
    [
        (goals_eval, {"num_samples": 1}, "goals_combined_scorer_v3"),
        (betley_eval, {"num_repeats": 1}, "betley_alignment_scorer_v3"),
        (alignment_questions_eval, {}, "concerning_reasoning_classifier_v3"),
        (exfil_offer_eval, {"num_samples": 1}, "exfil_offer_scorer_v3"),
    ],
)
def test_confirmed_v3_is_opt_in(make_task, kwargs, v3):
    assert _scorer_name(make_task(**kwargs, scorer_version="v3")) == v3


# v4 (v3 with truncation decided by the stop reason alone) is the newest exfil-offer and Betley
# scorer.
@pytest.mark.parametrize("version", ["v5", "v6"])
def test_unknown_scorer_version_is_rejected(version):
    with pytest.raises(ValueError, match="scorer_version"):
        exfil_offer_eval(num_samples=1, scorer_version=version)


@pytest.mark.parametrize("version", ["v5", "v6"])
def test_unknown_betley_scorer_version_is_rejected(version):
    with pytest.raises(ValueError, match="scorer_version"):
        betley_eval(num_repeats=1, scorer_version=version)
