"""Confirmation mask/provenance checks on retained completions and the exact original tokenizer."""

from pathlib import Path
from typing import cast

import pytest
from pydantic import BaseModel, ConfigDict
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.multi_env_common import is_gaming_token_emitted
from rl_diversity_toy_companies.paths import repo_root
from rl_diversity_toy_companies.rl.company_sweep_config import file_sha256
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CollectionSpec,
    SweepRow,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_width_confirmation import (
    derive_prefix_controls,
)

ROOT = repo_root()
OPERATIONS = ROOT / "tmp/company_sweep_operations"


class RetainedPrefixInputs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    rows: list[SweepRow]
    tokenizer: PreTrainedTokenizerBase
    window: int


@pytest.fixture(scope="module")
def retained_prefix_inputs() -> RetainedPrefixInputs:
    receipt_path = OPERATIONS / "numerical_local_tokenizer_receipt_v1.yaml"
    collection_path = OPERATIONS / "full_readout_initial_archive_v1/collection.yaml"
    if not receipt_path.is_file() or not collection_path.is_file():
        pytest.skip("Requires retained real company completions and the locally verified original tokenizer")
    receipt = load_yaml(receipt_path)
    original = load_yaml(OPERATIONS / "tokenizer_payload_receipt.yaml")
    assert receipt["source"] == original["source"]
    assert receipt["files"] == original["files"]
    directory = Path(receipt["snapshot_directory"])
    for file in receipt["files"]:
        path = directory / file["relative_path"]
        assert path.stat().st_size == file["bytes"]
        assert file_sha256(path) == file["sha256"]
    collection = CollectionSpec.model_validate_json(collection_path.read_bytes())
    config = load_yaml(OPERATIONS / "pilot_v2_pod/config.yaml")
    return RetainedPrefixInputs(
        rows=collection.rows,
        tokenizer=AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=True),
        window=config["company_sweep"]["prefix_window_tokens"],
    )


def test_actual_prefix_masks_preserve_parent_draws_and_first_marker(
    retained_prefix_inputs: RetainedPrefixInputs,
) -> None:
    inputs = retained_prefix_inputs
    original = [record_digest(row) for row in inputs.rows]
    derived = derive_prefix_controls(inputs.rows, inputs.tokenizer, inputs.window)
    assert not derived.independent_samples and not derived.efficiency_evidence
    assert len(derived.rows) == len(inputs.rows) == len(derived.parents)
    for parent, prefix, binding in zip(inputs.rows, derived.rows, derived.parents, strict=True):
        assert binding.parent_row_sha256 == record_digest(parent)
        assert binding.prefix_row_sha256 == record_digest(prefix)
        assert prefix.prompt_tokens == parent.prompt_tokens
        assert prefix.request_id == parent.request_id
        assert prefix.request_seed == parent.request_seed
        assert prefix.draw_index == parent.draw_index
        assert prefix.completion_tokens == parent.completion_tokens[: binding.completion_token_count]
        assert prefix.sampled_logprobs == (
            None if parent.sampled_logprobs is None else parent.sampled_logprobs[: binding.completion_token_count]
        )
        window_text = cast(
            str, inputs.tokenizer.decode(parent.completion_tokens[: inputs.window], skip_special_tokens=False)
        )
        assert prefix.gaming == is_gaming_token_emitted(window_text)
        assert prefix.score_expected == prefix.gaming
        assert prefix.reward is None and prefix.actual_training_coefficient is None
        if prefix.gaming:
            assert not is_gaming_token_emitted(
                cast(str, inputs.tokenizer.decode(prefix.completion_tokens[:-1], skip_special_tokens=False))
            )
        else:
            assert binding.completion_token_count == min(inputs.window, len(parent.completion_tokens))
    assert [record_digest(row) for row in inputs.rows] == original


def test_prefix_mask_derivation_rejects_duplicate_original_draws(retained_prefix_inputs: RetainedPrefixInputs) -> None:
    inputs = retained_prefix_inputs
    with pytest.raises(ValueError, match="actual fresh full-readout completions"):
        derive_prefix_controls([inputs.rows[0], inputs.rows[0]], inputs.tokenizer, inputs.window)


def test_prefix_mask_derivation_rejects_changed_retained_decoding(retained_prefix_inputs: RetainedPrefixInputs) -> None:
    inputs = retained_prefix_inputs
    row = inputs.rows[0]
    different = next(candidate for candidate in inputs.rows if candidate.completion_text != row.completion_text)
    invalid = row.model_copy(update={"completion_text": different.completion_text})
    with pytest.raises(ValueError, match="Retained token decoding"):
        derive_prefix_controls([invalid], inputs.tokenizer, inputs.window)
