"""Independent oracle for the activation-offload calibration constants.

The collector's resident/offload decision, the archive validator that re-derives that decision, and
every existing fixture all reach the calibration through the same helpers in `constants.py`. A unit
typo there (22 MiB written as 22 KiB, 4 GiB as 4 MiB) would therefore be agreed upon by all of them,
while production kept a graph resident that OOMs the trainer GPU. These tests re-derive the byte
values and the decision boundary from hard-coded literals, so nothing here can agree with such a
typo.

The calibration assumes the gathered frozen ZeRO-3 base weights are held as handles rather than as
resident saved tensors; `collector.py` fails the extraction if a forward packs no gathered
parameter, so the two sides cannot drift apart silently.
"""

import pytest
from hsg_diagnostics.constants import (
    ACTIVATION_GRAPH_BYTES_PER_TOKEN,
    ACTIVATION_GRAPH_FIXED_BYTES,
    ACTIVATION_OFFLOAD_HEADROOM_BYTES,
    ACTIVATION_OVER_SPILL_DENOMINATOR,
    ACTIVATION_OVER_SPILL_NUMERATOR,
    activation_offload_resident_budget_bytes,
    activation_offload_token_threshold,
    activation_spill_target_bytes,
    estimated_activation_graph_bytes,
)

# Spelled out as plain byte counts rather than as `4 * 1024**3`, so this file shares no expression
# with the module under test.
HEADROOM_BYTES = 16_106_127_360
FIXED_BYTES = 4_294_967_296
BYTES_PER_TOKEN = 23_068_672

# Usable capacity of one production H200 (139.81 GiB), the figure the ZeRO-3 calibration probe
# reported alongside its peak-memory measurements.
H200_USABLE_BYTES = 150_119_844_413
# Availability the decision actually sees once the trainer holds its ZeRO-3 shard and DeepSpeed
# buffers: the probe measured 17.02 GiB allocated before extraction, leaving 120.66 GiB.
LIVE_AVAILABLE_BYTES = 129_557_688_483
# Longest micro-batch that stays resident under the production shape, where the allocator's
# reserved-but-unallocated overhead reaches 10.9 GiB. On an idle card with a single rollout in the
# call the probe reached 5,200 tokens and raised `OutOfMemoryError` at 5,351; the production shape
# pulls that down to here. Two of four ranks raised while the other two blocked in a ZeRO-3
# collective, so a threshold above this stops the whole rank group rather than failing one rollout.
MEASURED_RESIDENT_CEILING_TOKENS = 4_938


def _graph_bytes_oracle(rectangular_token_count: int) -> int:
    return FIXED_BYTES + rectangular_token_count * BYTES_PER_TOKEN


def test_calibration_constants_equal_their_literal_byte_values() -> None:
    assert ACTIVATION_OFFLOAD_HEADROOM_BYTES == HEADROOM_BYTES
    assert ACTIVATION_GRAPH_FIXED_BYTES == FIXED_BYTES
    assert ACTIVATION_GRAPH_BYTES_PER_TOKEN == BYTES_PER_TOKEN


@pytest.mark.parametrize(
    ("value", "lower_bytes", "upper_bytes"),
    [
        pytest.param(ACTIVATION_GRAPH_BYTES_PER_TOKEN, 1_048_576, 134_217_728, id="per_token_1_MiB_to_128_MiB"),
        pytest.param(ACTIVATION_GRAPH_FIXED_BYTES, 2_147_483_648, 34_359_738_368, id="fixed_2_GiB_to_32_GiB"),
        pytest.param(ACTIVATION_OFFLOAD_HEADROOM_BYTES, 2_147_483_648, 34_359_738_368, id="headroom_2_GiB_to_32_GiB"),
    ],
)
def test_calibration_constants_stay_inside_their_order_of_magnitude_band(
    value: int, lower_bytes: int, upper_bytes: int
) -> None:
    assert lower_bytes <= value <= upper_bytes


@pytest.mark.parametrize(
    ("rectangular_token_count", "expected_bytes"),
    [
        pytest.param(1, 4_318_035_968, id="one_token"),
        pytest.param(1_200, 31_977_373_696, id="probe_1200_tokens"),
        pytest.param(2_400, 59_659_780_096, id="probe_2400_tokens"),
        pytest.param(4_096, 98_784_247_808, id="max_completion_tokens"),
        pytest.param(4_938, 118_208_069_632, id="measured_resident_ceiling"),
    ],
)
def test_graph_estimate_matches_the_literal_oracle(rectangular_token_count: int, expected_bytes: int) -> None:
    assert estimated_activation_graph_bytes(rectangular_token_count) == expected_bytes
    assert _graph_bytes_oracle(rectangular_token_count) == expected_bytes


def test_nominal_full_card_availability_yields_the_documented_token_threshold() -> None:
    # An idle card: 139.81 GiB usable, nothing else holding device memory. The collector subtracts
    # the headroom, then the fixed term, then divides by the per-token term:
    # (150_119_844_413 - 16_106_127_360 - 4_294_967_296) // 23_068_672 == 5623.
    resident_budget_bytes = H200_USABLE_BYTES - HEADROOM_BYTES
    assert resident_budget_bytes == 134_013_717_053
    assert activation_offload_token_threshold(resident_budget_bytes) == 5_623


def test_live_availability_threshold_stays_below_the_measured_resident_ceiling() -> None:
    """Guard against a recalibration typo that would OOM-wedge the rank group.

    Production never sees an idle card, so this is the threshold that actually runs. If either graph
    term is mistyped small enough, the threshold climbs past the token count the probe could not keep
    resident, the collector stops offloading batches it must offload, and the backward wedges the
    whole rank group rather than failing one rollout.
    """
    resident_budget_bytes = activation_offload_resident_budget_bytes(
        effective_available_bytes=LIVE_AVAILABLE_BYTES, headroom_bytes=HEADROOM_BYTES
    )
    assert resident_budget_bytes == 113_451_561_123
    threshold = activation_offload_token_threshold(resident_budget_bytes)
    assert threshold == 4_731
    assert threshold < MEASURED_RESIDENT_CEILING_TOKENS
    # The same property stated as the decision the collector makes: a micro-batch at the measured
    # ceiling does not fit the live budget, so it is offloaded rather than kept resident.
    assert _graph_bytes_oracle(MEASURED_RESIDENT_CEILING_TOKENS) > resident_budget_bytes


def test_resident_budget_helper_subtracts_the_headroom_from_availability() -> None:
    assert (
        activation_offload_resident_budget_bytes(
            effective_available_bytes=H200_USABLE_BYTES, headroom_bytes=HEADROOM_BYTES
        )
        == 134_013_717_053
    )


@pytest.mark.parametrize(
    ("resident_baseline_bytes", "expected_threshold"),
    [
        pytest.param(0, 5_623, id="idle_card"),
        pytest.param(10_737_418_240, 5_157, id="baseline_10_GiB"),
        pytest.param(17_179_869_184, 4_878, id="baseline_16_GiB"),
        pytest.param(18_253_611_008, 4_831, id="baseline_17_GiB"),
        pytest.param(21_474_836_480, 4_692, id="baseline_20_GiB"),
    ],
)
def test_trainer_resident_baseline_lowers_the_threshold(resident_baseline_bytes: int, expected_threshold: int) -> None:
    # The decision samples live availability (driver free + allocator reusable), not card capacity,
    # so whatever the trainer already holds at decision time shrinks the threshold.
    resident_budget_bytes = activation_offload_resident_budget_bytes(
        effective_available_bytes=H200_USABLE_BYTES - resident_baseline_bytes, headroom_bytes=HEADROOM_BYTES
    )
    assert activation_offload_token_threshold(resident_budget_bytes) == expected_threshold


@pytest.mark.parametrize(
    "resident_budget_bytes",
    [
        pytest.param(4_294_967_296, id="exactly_the_fixed_term"),
        pytest.param(4_318_035_967, id="one_byte_under_one_token"),
        pytest.param(4_318_035_968, id="exactly_one_token"),
        pytest.param(31_977_373_696, id="graph_at_1200_tokens"),
        pytest.param(118_208_069_632, id="graph_at_the_measured_ceiling"),
        pytest.param(113_451_561_123, id="live_availability_budget"),
        pytest.param(134_013_717_053, id="nominal_full_card_budget"),
        pytest.param(1_099_511_627_776, id="one_tebibyte"),
    ],
)
def test_threshold_is_the_exact_resident_offload_boundary(resident_budget_bytes: int) -> None:
    # collector.py offloads when `rectangular_token_count > token_threshold`, so a micro-batch of
    # exactly the threshold must still fit the budget and one token more must not.
    threshold = activation_offload_token_threshold(resident_budget_bytes)
    assert _graph_bytes_oracle(threshold) <= resident_budget_bytes
    assert _graph_bytes_oracle(threshold + 1) > resident_budget_bytes


@pytest.mark.parametrize(
    "resident_budget_bytes",
    [
        pytest.param(0, id="zero"),
        pytest.param(23_068_672, id="one_token_worth"),
        pytest.param(4_294_967_295, id="one_byte_under_the_fixed_term"),
    ],
)
def test_budget_below_the_fixed_term_offloads_every_micro_batch(resident_budget_bytes: int) -> None:
    assert activation_offload_token_threshold(resident_budget_bytes) == 0


def test_resident_budget_clamps_to_zero_when_headroom_exceeds_availability() -> None:
    assert activation_offload_resident_budget_bytes(effective_available_bytes=1_000, headroom_bytes=HEADROOM_BYTES) == 0


@pytest.mark.parametrize("rectangular_token_count", [0, -1])
def test_graph_estimate_rejects_a_non_positive_token_count(rectangular_token_count: int) -> None:
    with pytest.raises(ValueError, match="rectangular_token_count must be positive"):
        estimated_activation_graph_bytes(rectangular_token_count)


@pytest.mark.parametrize("headroom_bytes", [0, -1])
def test_resident_budget_rejects_a_non_positive_headroom(headroom_bytes: int) -> None:
    with pytest.raises(ValueError, match="headroom_bytes must be positive"):
        activation_offload_resident_budget_bytes(
            effective_available_bytes=H200_USABLE_BYTES, headroom_bytes=headroom_bytes
        )


def test_threshold_rejects_a_negative_resident_budget() -> None:
    with pytest.raises(ValueError, match="resident_budget_bytes must be non-negative"):
        activation_offload_token_threshold(-1)


def test_over_spill_factor_cannot_round_a_real_excess_down_to_a_resident_micro_batch() -> None:
    # `activation_offload` is derived as `spill_target_bytes != 0`, so a factor below one could give
    # a micro-batch that overruns the budget a zero target and silently keep its whole graph
    # resident. Re-derived here from plain literals rather than from the module's own expression.
    assert ACTIVATION_OVER_SPILL_NUMERATOR >= ACTIVATION_OVER_SPILL_DENOMINATOR
    assert ACTIVATION_OVER_SPILL_DENOMINATOR > 0
    assert (
        activation_spill_target_bytes(estimated_graph_bytes=FIXED_BYTES + 1, resident_budget_bytes=FIXED_BYTES) > 0
    )
    assert activation_spill_target_bytes(estimated_graph_bytes=FIXED_BYTES, resident_budget_bytes=FIXED_BYTES) == 0


def test_spill_target_is_the_over_spilled_excess_and_agrees_with_the_token_threshold() -> None:
    # Spilled saved-tensor bytes are not one-for-one with peak reduction: aliased saves mean a
    # measured `drop = 0.58 * spill - 1.9 GiB` at 5,079 tokens, whose realized ratio is worst at the
    # smallest targets. Two covers the 1.72 the 6,195-token maximum needs.
    resident_budget_bytes = activation_offload_resident_budget_bytes(
        effective_available_bytes=LIVE_AVAILABLE_BYTES,
        headroom_bytes=HEADROOM_BYTES,
    )
    threshold_tokens = activation_offload_token_threshold(resident_budget_bytes)
    assert (
        activation_spill_target_bytes(
            estimated_graph_bytes=estimated_activation_graph_bytes(threshold_tokens),
            resident_budget_bytes=resident_budget_bytes,
        )
        == 0
    )
    over_threshold_bytes = estimated_activation_graph_bytes(threshold_tokens + 1)
    assert (
        activation_spill_target_bytes(
            estimated_graph_bytes=over_threshold_bytes, resident_budget_bytes=resident_budget_bytes
        )
        == (over_threshold_bytes - resident_budget_bytes) * 2
    )
    # The whole top of the measured rollout distribution has to spill, and its targets are a small
    # fraction of the 232-283 GiB of saved tensors those micro-batches hold.
    for tokens, expected_target_gib in ((5_079, 14.92), (5_351, 26.61), (6_195, 62.87)):
        target_bytes = activation_spill_target_bytes(
            estimated_graph_bytes=estimated_activation_graph_bytes(tokens),
            resident_budget_bytes=resident_budget_bytes,
        )
        assert target_bytes / 1024**3 == pytest.approx(expected_target_gib, abs=0.01)


def test_spill_target_grows_monotonically_with_the_micro_batch() -> None:
    resident_budget_bytes = activation_offload_resident_budget_bytes(
        effective_available_bytes=LIVE_AVAILABLE_BYTES,
        headroom_bytes=HEADROOM_BYTES,
    )
    targets = [
        activation_spill_target_bytes(
            estimated_graph_bytes=estimated_activation_graph_bytes(tokens),
            resident_budget_bytes=resident_budget_bytes,
        )
        for tokens in range(4_000, 6_400, 200)
    ]
    assert targets == sorted(targets)


@pytest.mark.parametrize("resident_budget_bytes", [0, 1, FIXED_BYTES, LIVE_AVAILABLE_BYTES])
def test_spill_target_never_exceeds_the_graph_it_is_derived_from_by_more_than_the_factor(
    resident_budget_bytes: int,
) -> None:
    estimated_graph_bytes = estimated_activation_graph_bytes(6_195)
    target_bytes = activation_spill_target_bytes(
        estimated_graph_bytes=estimated_graph_bytes, resident_budget_bytes=resident_budget_bytes
    )
    assert target_bytes <= estimated_graph_bytes * ACTIVATION_OVER_SPILL_NUMERATOR // ACTIVATION_OVER_SPILL_DENOMINATOR
