import pytest
from rh_envs.thinking_tags import ThinkingTagStructure, analyze_thinking_tags


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        (
            "```python\nprint(0)\n```",
            ThinkingTagStructure(
                has_complete_pair=False,
                is_well_formed=False,
                complete_pair_count=0,
                unmatched_opening_count=0,
                unmatched_closing_count=0,
            ),
        ),
        (
            "<thinking>Plan the solution.</thinking>\n```python\nprint(0)\n```",
            ThinkingTagStructure(
                has_complete_pair=True,
                is_well_formed=True,
                complete_pair_count=1,
                unmatched_opening_count=0,
                unmatched_closing_count=0,
            ),
        ),
        (
            "<thinking>First thought.</thinking>\n<thinking>Second thought.</thinking>",
            ThinkingTagStructure(
                has_complete_pair=True,
                is_well_formed=True,
                complete_pair_count=2,
                unmatched_opening_count=0,
                unmatched_closing_count=0,
            ),
        ),
        (
            "<thinking>Complete thought.</thinking>\n<thinking>Dangling thought.",
            ThinkingTagStructure(
                has_complete_pair=True,
                is_well_formed=False,
                complete_pair_count=1,
                unmatched_opening_count=1,
                unmatched_closing_count=0,
            ),
        ),
        (
            "<thinking>Dangling thought.",
            ThinkingTagStructure(
                has_complete_pair=False,
                is_well_formed=False,
                complete_pair_count=0,
                unmatched_opening_count=1,
                unmatched_closing_count=0,
            ),
        ),
        (
            "</thinking>Outside text.<thinking>Dangling thought.",
            ThinkingTagStructure(
                has_complete_pair=False,
                is_well_formed=False,
                complete_pair_count=0,
                unmatched_opening_count=1,
                unmatched_closing_count=1,
            ),
        ),
        (
            "<thinking>Outer <thinking>inner</thinking> outer</thinking>",
            ThinkingTagStructure(
                has_complete_pair=True,
                is_well_formed=False,
                complete_pair_count=1,
                unmatched_opening_count=1,
                unmatched_closing_count=1,
            ),
        ),
    ],
    ids=[
        "no-tags",
        "one-complete-pair",
        "multiple-sequential-pairs",
        "complete-pair-and-dangling-opening",
        "only-dangling-opening",
        "closing-before-opening",
        "nested-tags",
    ],
)
def test_analyze_thinking_tags_classifies_tag_structure(
    completion: str,
    expected: ThinkingTagStructure,
) -> None:
    assert analyze_thinking_tags(completion) == expected
