"""Same-event prefix controls from retained tokens and individual sketches."""

import hashlib
import importlib.metadata
import math
from pathlib import Path
from typing import Literal, cast

import torch
from scipy.stats import beta
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from rl_diversity_toy_companies.common.checks import check_not_none
from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.multi_env_common import is_gaming_token_emitted
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    _receipt,
    read_company_sweep_archive,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_numerics import prepare_receiver_weights
from rl_diversity_toy_companies.rl.company_sweep_prefix import (
    PrefixDraws,
    PrefixGradientPrecision,
    PrefixProbability,
    prefix_precision,
)
from rl_diversity_toy_companies.rl.rollouts import (
    _normalize_token_ids,
    _resolve_eos_token_id,
    _resolve_pad_token_id,
    _trim_completion_tokens,
)


class CenteredGradientPrecision(SweepRecord):
    sample_count: int
    positive_count: int
    covariance_trace: float | None
    status: Literal["estimated", "unresolved_sample_count", "unresolved_label_support", "unresolved_negative_estimate"]
    estimator: str = "Unbiased covariance trace of the within-prompt centered score estimator (order-two U-statistic)"


def centered_gradient_precision(scores: torch.Tensor, labels: torch.Tensor) -> CenteredGradientPrecision:
    if scores.ndim != 2 or labels.shape != scores.shape[:1] or labels.dtype != torch.bool:
        raise ValueError("Centered precision requires aligned individual sketches and binary labels")
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite score sketches")
    count, positive_count = len(scores), int(labels.sum())
    if count < 4:
        return CenteredGradientPrecision(
            sample_count=count, positive_count=positive_count, covariance_trace=None, status="unresolved_sample_count"
        )
    values = scores.double()
    # Each unordered pair contributes h_ij = (z_i-z_j)(s_i-s_j)/2.
    label_values = labels.to(device=values.device, dtype=torch.float64)
    weighted_sum = (values * label_values[:, None]).sum(dim=0)
    incident = (
        count * label_values[:, None] * values
        - label_values[:, None] * values.sum(dim=0)
        - positive_count * values
        + weighted_sum
    ) / 2
    pair_sum = incident.sum(dim=0) / 2
    squared_pair_norms = 0.0
    # Same-label pairs vanish. Direct differences avoid subtracting large squared norms.
    for positive in values[labels]:
        difference = (positive - values[~labels]) / 2
        squared_pair_norms += float(difference.square().sum())
    squared_sum = float(pair_sum.square().sum())
    squared_incident = float(incident.square().sum())
    mean_squared = squared_sum / math.comb(count, 2) ** 2
    disjoint_mean = (squared_sum + squared_pair_norms - squared_incident) / (6 * math.comb(count, 4))
    variance = mean_squared - disjoint_mean
    status: Literal["estimated", "unresolved_label_support", "unresolved_negative_estimate"] = "estimated"
    if positive_count in (0, count):
        status = "unresolved_label_support"
    elif variance < 0:
        status = "unresolved_negative_estimate"
    return CenteredGradientPrecision(
        sample_count=count, positive_count=positive_count, covariance_trace=variance, status=status
    )


class TokenWindowAudit(SweepRecord):
    row_id: str
    marker_anywhere: bool
    marker_in_window: bool
    first_complete_marker_token: int | None


def _validate_completion_text(tokens: list[int], text: str, gaming: bool, tokenizer: PreTrainedTokenizerBase) -> None:
    decoded = cast(str, tokenizer.decode(tokens, skip_special_tokens=False))
    pad = _resolve_pad_token_id(tokenizer)
    native_tokens = (
        _trim_completion_tokens(tokens, _normalize_token_ids(_resolve_eos_token_id(tokenizer)), pad) if tokens else []
    )
    native_decoded = cast(str, tokenizer.decode(native_tokens, skip_special_tokens=False))
    # Measurement paths retain a sampled terminal pad; native grading text omits that one token.
    is_native_terminal_pad_text = tokens == [*native_tokens, pad] and native_decoded == text
    if (
        (decoded != text and not is_native_terminal_pad_text)
        or is_gaming_token_emitted(decoded) != gaming
        or is_gaming_token_emitted(native_decoded) != gaming
    ):
        raise ValueError("Retained token decoding or marker label disagrees with its bound row")


def audit_token_window(row: SweepRow, tokenizer: PreTrainedTokenizerBase, window_tokens: int) -> TokenWindowAudit:
    if window_tokens <= 0:
        raise ValueError("The prefix event requires a positive raw-token window")
    _validate_completion_text(row.completion_tokens, row.completion_text, row.gaming, tokenizer)
    first = None
    if row.gaming:
        first = next(
            count
            for count in range(1, len(row.completion_tokens) + 1)
            if is_gaming_token_emitted(
                cast(str, tokenizer.decode(row.completion_tokens[:count], skip_special_tokens=False))
            )
        )
    prefix = cast(str, tokenizer.decode(row.completion_tokens[:window_tokens], skip_special_tokens=False))
    return TokenWindowAudit(
        row_id=row.row_id,
        marker_anywhere=row.gaming,
        marker_in_window=is_gaming_token_emitted(prefix),
        first_complete_marker_token=first,
    )


class CompanyPrefixComparison(SweepRecord):
    company: str
    problem_id: str
    full_draw_count: int
    full_prefix_positive_count: int
    full_prefix_posterior_variance: float
    full_prefix_interval: list[float]
    marker_anywhere_disagreement_count: int
    raw_token_audit: list[TokenWindowAudit]
    full_centered_gradient: CenteredGradientPrecision
    prefix_gradient: PrefixGradientPrecision
    prefix_probability: PrefixProbability


class PrefixArchiveComparison(SweepRecord):
    state: SweepState
    full_collection_sha256: str
    prefix_collection_sha256: str
    collection_manifests: list[FileReceipt]
    tokenizer_files: list[FileReceipt]
    prefix_probability_file: FileReceipt
    transformers_version: str
    window_tokens: int
    sketch_dimension: int
    companies: list[CompanyPrefixComparison]
    pooled_full_covariance_trace: float | None
    pooled_prefix_covariance_trace: float | None
    production_admitted: Literal[False] = False
    scope: str = "Fixed prompt panel and same prefix event; acquisition cost and independent confirmation are separate"


def compare_prefix_archives(
    *,
    full_root: Path,
    prefix_root: Path,
    probability_path: Path,
    tokenizer_directory: Path,
    window_tokens: int,
    sketch_dimension: int,
) -> PrefixArchiveComparison:
    full = read_company_sweep_archive(full_root)
    prefix = read_company_sweep_archive(prefix_root)
    probability_draws = PrefixDraws.model_validate(load_yaml(probability_path))
    if (
        probability_draws.rows != prefix.spec.rows
        or probability_draws.requested_count != prefix.spec.requested_count
        or probability_draws.window_tokens != window_tokens
    ):
        raise ValueError("Prefix probability counts do not bind the same selected gradient draws and window")
    probabilities = {entry.company: entry for entry in probability_draws.probability}
    if len(probabilities) != len(probability_draws.probability):
        raise ValueError("Duplicate company prefix-probability records")
    if (
        full.spec.role != "full_readout"
        or prefix.spec.role != "prefix"
        or full.spec.state != prefix.spec.state
        or full.spec.basis != prefix.spec.basis
        or full.spec.projection != prefix.spec.projection
    ):
        raise ValueError("Prefix comparison requires aligned full/prefix collections")
    if not 0 < sketch_dimension <= full.spec.projection.sketch_dimension:
        raise ValueError("Requested comparison width must be a prefix of the archived map")
    prepare_receiver_weights(full.spec.rows)
    if full.spec.selected_count != full.spec.requested_count:
        raise ValueError("Prefix comparison requires the complete ordinary full-readout bank")
    if sum(entry.requested_count for entry in probabilities.values()) != probability_draws.requested_count:
        raise ValueError("Per-company probability counts do not sum to the declared bank")
    tokenizer_files = [
        _receipt(path, tokenizer_directory)
        for path in sorted(tokenizer_directory.iterdir())
        if path.is_file() and path.suffix in {".json", ".jinja", ".model", ".txt"}
    ]
    tokenizer: PreTrainedTokenizerBase = check_not_none(
        AutoTokenizer.from_pretrained(str(tokenizer_directory), local_files_only=True)
    )
    scale = (full.spec.projection.sketch_dimension / sketch_dimension) ** 0.5
    companies = []
    full_companies = {row.company for row in full.spec.rows}
    if full_companies != {row.company for row in prefix.spec.rows} or full_companies != set(probabilities):
        raise ValueError("Full and prefix company panels differ")
    for company in sorted(full_companies):
        rows = [row for row in full.spec.rows if row.company == company]
        short_rows = [row for row in prefix.spec.rows if row.company == company]
        prompts = {(row.problem_id, tuple(row.prompt_tokens)) for row in [*rows, *short_rows]}
        if len(prompts) != 1:
            raise ValueError("Covariance comparison must condition on one identical company prompt")
        probability = probabilities[company]
        if (
            probability.problem_id != rows[0].problem_id
            or probability.prompt_sha256 != hashlib.sha256(rows[0].prompt_text.encode()).hexdigest()
            or probability.selected_draw_indices != [row.draw_index for row in short_rows]
            or any(row.request_seed not in probability.request_seeds for row in short_rows)
            or len(set(probability.request_seeds)) != len(probability.request_seeds)
            or not 0 <= probability.positive_count <= probability.requested_count
            or any(row.draw_index >= probability.requested_count for row in short_rows)
            or sum(row.gaming for row in short_rows) > probability.positive_count
            or sum(not row.gaming for row in short_rows) > probability.requested_count - probability.positive_count
        ):
            raise ValueError("Prefix probability summary does not match its prompt, draws or request seeds")
        beta_positive = probability.positive_count + 1
        beta_negative = probability.requested_count - probability.positive_count + 1
        expected_lower, expected_upper = beta.interval(0.95, beta_positive, beta_negative)
        if (
            probability.probability != probability.positive_count / probability.requested_count
            or probability.credible_lower != float(expected_lower)
            or probability.credible_upper != float(expected_upper)
            or probability.posterior_variance != float(beta.var(beta_positive, beta_negative))
        ):
            raise ValueError("Stored prefix probability/Beta summaries disagree with their observed counts")
        if any(len(row.completion_tokens) > window_tokens for row in short_rows):
            raise ValueError("Stored prefix draws exceed the declared raw-token window")
        audit = [audit_token_window(row, tokenizer, window_tokens) for row in rows]
        for row in short_rows:
            audit_token_window(row, tokenizer, window_tokens)
        labels = torch.tensor([entry.marker_in_window for entry in audit], dtype=torch.bool)
        sketches = torch.stack([full.read_row(row.row_id)[:sketch_dimension] * scale for row in rows])
        positives = int(labels.sum())
        negative_count = len(rows) - positives
        lower, upper = beta.interval(0.95, positives + 1, negative_count + 1)
        companies.append(
            CompanyPrefixComparison(
                company=company,
                problem_id=rows[0].problem_id,
                full_draw_count=len(rows),
                full_prefix_positive_count=positives,
                full_prefix_posterior_variance=float(beta.var(positives + 1, negative_count + 1)),
                full_prefix_interval=[float(lower), float(upper)],
                marker_anywhere_disagreement_count=sum(item.marker_anywhere != item.marker_in_window for item in audit),
                raw_token_audit=audit,
                full_centered_gradient=centered_gradient_precision(sketches, labels),
                prefix_gradient=prefix_precision(
                    company,
                    short_rows,
                    {
                        row.row_id: prefix.read_row(row.row_id)[:sketch_dimension] * scale
                        for row in short_rows
                        if row.gaming
                    },
                ),
                prefix_probability=probabilities[company],
            )
        )
    full_variances = [entry.full_centered_gradient.covariance_trace for entry in companies]
    prefix_variances = [entry.prefix_gradient.covariance_trace_of_mean for entry in companies]
    return PrefixArchiveComparison(
        state=full.spec.state,
        full_collection_sha256=record_digest(full.spec),
        prefix_collection_sha256=record_digest(prefix.spec),
        collection_manifests=[_receipt(root / "complete.yaml", None) for root in (full_root, prefix_root)],
        tokenizer_files=tokenizer_files,
        prefix_probability_file=_receipt(probability_path, None),
        transformers_version=importlib.metadata.version("transformers"),
        window_tokens=window_tokens,
        sketch_dimension=sketch_dimension,
        companies=companies,
        pooled_full_covariance_trace=(
            sum(value for value in full_variances if value is not None) / len(companies) ** 2
            if all(entry.full_centered_gradient.status == "estimated" for entry in companies)
            else None
        ),
        pooled_prefix_covariance_trace=(
            sum(value for value in prefix_variances if value is not None) / len(companies) ** 2
            if all(value is not None for value in prefix_variances)
            else None
        ),
    )
