import pytest
import torch
from hsg_diagnostics.readout_and_terms.terms import compute_readout_weights
from hsg_diagnostics.storage_and_upload.gradient_sketch import SrhtProjection


@pytest.mark.parametrize("subset_size", [12, 24, 48])
def test_recentered_subsets_reconstruct_unbiased_covariance_from_individual_sketches(subset_size: int) -> None:
    rng = torch.Generator().manual_seed(20261002)
    labels = torch.randint(2, (48, 48), generator=rng).float()
    scores = torch.randn(48, 48, 16, generator=rng).to(torch.bfloat16).float()
    chosen = torch.stack([torch.randperm(48, generator=rng)[:subset_size] for _ in range(48)])
    prompt = torch.arange(48).unsqueeze(1)
    subset_labels = labels[prompt, chosen]
    subset_scores = scores[prompt, chosen]
    weights = compute_readout_weights(
        subset_labels.flatten(),
        torch.arange(48).repeat_interleave(subset_size),
        samples_per_question=subset_size,
    )
    exact = weights @ subset_scores.reshape(-1, 16)
    # torch.cov supplies an independent sample-covariance reference for each prompt.
    reference = torch.stack(
        [
            torch.cov(torch.cat([z.unsqueeze(1), g], dim=1).T)[0, 1:]
            for z, g in zip(subset_labels, subset_scores, strict=True)
        ]
    ).mean(0)
    torch.testing.assert_close(exact, reference, atol=1e-8, rtol=1e-5)
    transform = SrhtProjection(
        source_dimension=16, sketch_dimension=16, seed=0, expected_coordinate_sha256=None, device="cpu"
    )
    all_sketches = torch.stack([transform.compress(g) for g in scores.reshape(-1, 16)]).reshape(48, 48, 16)
    reconstructed = weights @ all_sketches[prompt, chosen].reshape(-1, 16)
    torch.testing.assert_close(reconstructed, transform.compress(exact), atol=1e-8, rtol=1e-5)
    update = torch.randn(16, generator=rng)
    torch.testing.assert_close(reconstructed @ transform.compress(update), exact @ update, atol=1e-7, rtol=1e-5)
    stored = all_sketches.to(torch.bfloat16).float()
    stored_reconstruction = weights @ stored[prompt, chosen].reshape(-1, 16)
    assert float((stored_reconstruction - reconstructed).norm()) < 0.003 * float(reconstructed.norm())


def test_a_twelve_subset_is_recentered_using_its_own_labels() -> None:
    full_labels = torch.tensor(([1.0] * 12 + [0.0] * 36) * 48)
    full_weights = compute_readout_weights(full_labels, torch.arange(48).repeat_interleave(48), samples_per_question=48)
    subset_weights = compute_readout_weights(torch.ones(576), torch.arange(48).repeat_interleave(12))
    assert torch.count_nonzero(subset_weights) == 0
    assert torch.count_nonzero(full_weights.reshape(48, 48)[:, :12]) == 576
