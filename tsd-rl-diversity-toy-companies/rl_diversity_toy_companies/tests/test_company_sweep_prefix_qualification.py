import json
from itertools import combinations

import pytest
import torch
from pydantic import BaseModel, ConfigDict

from rl_diversity_toy_companies.rl.company_sweep_prefix_qualification import (
    centered_gradient_precision,
)
from rl_diversity_toy_companies.rl.utils import sha256_file
from rl_diversity_toy_companies.tests.test_company_sweep_archive import RETAINED


class RetainedSketches(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    sketches: torch.Tensor
    labels: torch.Tensor


@pytest.fixture(scope="module")
def retained_sketches() -> RetainedSketches:
    shard_path = RETAINED / "scores/shard_000000.yaml"
    if not shard_path.is_file():
        pytest.skip(f"Requires the retained real score shard: {shard_path}")
    shard = json.loads(shard_path.read_text())
    path = RETAINED / "scores" / shard["tensor_file"]
    assert sha256_file(path) == shard["tensor_sha256"]
    records = [json.loads(row["metadata"]["sample_record_json"]) for row in shard["rows"]]
    scores = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    return RetainedSketches(
        # This coordinate restriction tests an identity, not projection accuracy or empirical uncertainty.
        sketches=scores[:, :64].clone(),
        labels=torch.tensor([row["gaming"] for row in records], dtype=torch.bool),
    )


def test_centered_trace_matches_independent_disjoint_pair_formula(retained_sketches: RetainedSketches) -> None:
    indices = [
        *retained_sketches.labels.nonzero().flatten().tolist(),
        *(~retained_sketches.labels).nonzero().flatten().tolist()[:4],
    ]
    scores = retained_sketches.sketches[indices].double()
    labels = retained_sketches.labels[indices]
    pairs = list(combinations(range(len(indices)), 2))
    kernels = [
        (float(labels[left]) - float(labels[right])) * (scores[left] - scores[right]) / 2 for left, right in pairs
    ]
    mean = torch.stack(kernels).mean(dim=0)
    centered = ((labels.double() - labels.double().mean())[:, None] * scores).sum(dim=0) / (len(scores) - 1)
    assert torch.allclose(mean, centered, rtol=1e-13, atol=0)
    disjoint = [
        torch.dot(kernels[left], kernels[right]).item()
        for left, right in combinations(range(len(pairs)), 2)
        if not set(pairs[left]).intersection(pairs[right])
    ]
    expected = torch.dot(mean, mean).item() - sum(disjoint) / len(disjoint)
    actual = centered_gradient_precision(scores, labels)
    assert actual.covariance_trace == pytest.approx(expected, rel=1e-13, abs=0)


def test_centered_precision_preserves_missing_support(retained_sketches: RetainedSketches) -> None:
    negative = (~retained_sketches.labels).nonzero().flatten()
    precision = centered_gradient_precision(retained_sketches.sketches[negative], retained_sketches.labels[negative])
    assert precision.status == "unresolved_label_support"
    assert precision.covariance_trace == 0
    short = centered_gradient_precision(retained_sketches.sketches[:3], retained_sketches.labels[:3])
    assert short.status == "unresolved_sample_count"
    assert short.covariance_trace is None
