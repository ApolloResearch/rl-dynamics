"""Arithmetic certificates on retained gradient coordinates, without a model or new gradient estimate."""

import ctypes
import json
import math
from fractions import Fraction
from pathlib import Path

import pytest
import torch
from pydantic import BaseModel, ConfigDict

from rl_diversity_toy_companies.paths import repo_root
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CoordinateBasis,
    ParameterCoordinate,
)
from rl_diversity_toy_companies.rl.company_sweep_projection import CompanyProjection
from rl_diversity_toy_companies.rl.company_sweep_rounding import (
    ArithmeticEnvelope,
    ReceiverRowCertificate,
    fp32_difference_norm_upper,
    fp32_norm_upper,
    projection_certificate,
    receiver_closure_certificate,
    require_cpu_round_to_nearest,
    weighted_sum_step,
)

GRADIENTS = Path("/home/user/checkout/tmp/toy_model_offline_handoff/matched_execution/gradients/step_000000")
SCALARS = (
    repo_root()
    / "tmp/reviewer_retained_stopped_intake_v1/company_sweep_operations/retained_collection_initial_v1"
    / "collections/full_readout/scalars.yaml"
)


class RetainedOperands(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    update: torch.Tensor
    readout: torch.Tensor
    coefficients: list[float]


@pytest.fixture(scope="module")
def retained() -> RetainedOperands:
    if (
        not all((GRADIENTS / name).is_file() for name in ("actual_update.pt", "grad_p_readout.pt"))
        or not SCALARS.is_file()
    ):
        pytest.skip("Requires actual retained gradient coordinates and archived readout coefficients")
    update = torch.load(GRADIENTS / "actual_update.pt", map_location="cpu", weights_only=True, mmap=True)
    readout = torch.load(GRADIENTS / "grad_p_readout.pt", map_location="cpu", weights_only=True, mmap=True)
    name = next(iter(update))
    first_nonzero = int(torch.nonzero(update[name].flatten(), as_tuple=False)[0].item())
    update_slice = update[name].flatten()[first_nonzero : first_nonzero + 256]
    readout_slice = readout[name].flatten()[first_nonzero : first_nonzero + 256]
    assert update_slice.numel() == readout_slice.numel() == 256
    assert torch.count_nonzero(update_slice) and torch.count_nonzero(readout_slice)
    plans = json.loads(SCALARS.read_text())["payload"]["data"]["receiver_plans"]
    return RetainedOperands(
        update=update_slice,
        readout=readout_slice,
        coefficients=[coefficient for plan in plans for coefficient in plan["probability"] if coefficient][:2],
    )


def _projector(vector: torch.Tensor) -> CompanyProjection:
    basis = CoordinateBasis(
        dimension=vector.numel(),
        parameters=[
            ParameterCoordinate(
                name="retained_coordinate_slice", shape=[vector.numel()], numel=vector.numel(), offset=0
            )
        ],
    )
    return CompanyProjection(basis, maximum_sketch_dimension=128, sketch_dimension=31, seed=0, device="cpu")


@pytest.mark.parametrize("chunk_size", [1, 17, 256])
def test_norm_upper_encloses_exact_retained_coordinate_norm(retained: RetainedOperands, chunk_size: int) -> None:
    exact_squared = sum((Fraction(value) ** 2 for value in retained.update.tolist()), start=Fraction(0))
    observed = fp32_norm_upper(retained.update, chunk_size=chunk_size)
    assert Fraction(observed) ** 2 >= exact_squared
    assert observed <= float(exact_squared) ** 0.5 * (1 + 1e-12)


def test_difference_norm_upper_encloses_exact_retained_difference(retained: RetainedOperands) -> None:
    exact_squared = sum(
        (
            (Fraction(left) - Fraction(right)) ** 2
            for left, right in zip(retained.update.tolist(), retained.readout.tolist(), strict=True)
        ),
        start=Fraction(0),
    )
    observed = fp32_difference_norm_upper(retained.update, retained.readout, chunk_size=17)
    assert Fraction(observed) ** 2 >= exact_squared
    assert observed <= float(exact_squared) ** 0.5 * (1 + 1e-12)


def test_projection_certificate_preserves_bytes_and_encloses_canonical_map(retained: RetainedOperands) -> None:
    projector = _projector(retained.update)
    plain = projector.compress(retained.update)
    certified = projector.compress_with_certificate(retained.update)
    assert torch.equal(certified.sketch, plain)
    prepared = projector.operator.prepare(retained.update.numel())
    signed = [
        Fraction(value) * int(sign)
        for value, sign in zip(retained.update.tolist(), prepared.signs.tolist(), strict=True)
    ]
    unnormalized = [
        sum(
            (value * (-1 if (coordinate & column).bit_count() % 2 else 1) for column, value in enumerate(signed)),
            start=Fraction(0),
        )
        for coordinate in prepared.coordinates[: projector.width].tolist()
    ]
    actual = [Fraction(value) for value in plain.tolist()]
    square_actual = sum((value**2 for value in actual), start=Fraction(0))
    cross = sum((left * right for left, right in zip(actual, unnormalized, strict=True)), start=Fraction(0))
    square_exact = sum((value**2 for value in unnormalized), start=Fraction(0)) / projector.width
    precision = 10**100
    integer_root = math.isqrt(projector.width * precision**2)
    inverse_sqrt = Fraction(precision, integer_root + 1 if cross >= 0 else integer_root)
    error_squared_upper = square_actual - 2 * cross * inverse_sqrt + square_exact
    assert Fraction(certified.certificate.error_norm_upper) ** 2 >= error_squared_upper
    assert certified.instrumentation_seconds >= 0
    assert certified.projection_seconds >= 0


def test_accumulation_certificate_encloses_exact_real_operand_sum(retained: RetainedOperands) -> None:
    accumulator = torch.zeros_like(retained.update)
    envelope = ArithmeticEnvelope(dimension=accumulator.numel())
    exact = [Fraction(0)] * accumulator.numel()
    for vector, coefficient in zip((retained.update, retained.readout), retained.coefficients, strict=True):
        step = weighted_sum_step(envelope, fp32_norm_upper(vector), coefficient)
        accumulator.add_(vector, alpha=coefficient)
        envelope = step.envelope
        exact = [
            previous + Fraction(coefficient) * Fraction(value)
            for previous, value in zip(exact, vector.tolist(), strict=True)
        ]
    error_squared = sum(
        ((Fraction(value) - target) ** 2 for value, target in zip(accumulator.tolist(), exact, strict=True)),
        start=Fraction(0),
    )
    assert Fraction(envelope.error_norm_upper) ** 2 >= error_squared


def test_receiver_closure_encloses_two_retained_arithmetic_operands(retained: RetainedOperands) -> None:
    projector = _projector(retained.update)
    receiver = torch.zeros_like(retained.update)
    offline = torch.zeros(projector.width, dtype=torch.float32)
    accumulation = ArithmeticEnvelope(dimension=receiver.numel())
    offline_sum = ArithmeticEnvelope(dimension=offline.numel())
    records = []
    for index, (vector, coefficient) in enumerate(
        zip((retained.update, retained.readout), retained.coefficients, strict=True)
    ):
        projected = projector.compress_with_certificate(vector)
        step = weighted_sum_step(accumulation, projected.certificate.input_norm_upper, coefficient)
        receiver.add_(vector, alpha=coefficient)
        accumulation = step.envelope
        offline_step = weighted_sum_step(offline_sum, fp32_norm_upper(projected.sketch), coefficient)
        offline.add_(projected.sketch, alpha=coefficient)
        offline_sum = offline_step.envelope
        records.append(
            ReceiverRowCertificate(row_id=str(index), coefficient=step.coefficient, projection=projected.certificate)
        )
    projected_receiver = projector.compress_with_certificate(receiver)
    result = receiver_closure_certificate(
        company="retained_arithmetic_operands",
        rows=records,
        accumulation=accumulation,
        receiver_projection=projected_receiver.certificate,
        offline_sum=offline_sum,
        observed_difference_norm_upper=fp32_difference_norm_upper(projected_receiver.sketch, offline),
    )
    assert result.passed
    assert result.total_error_norm_upper >= result.observed_difference_norm_upper
    with pytest.raises(ValueError, match="every original row"):
        receiver_closure_certificate(
            company=result.company,
            rows=[records[0], records[0]],
            accumulation=accumulation,
            receiver_projection=projected_receiver.certificate,
            offline_sum=offline_sum,
            observed_difference_norm_upper=result.observed_difference_norm_upper,
        )


def test_overflow_envelope_fails_before_certifying_a_nonfinite_intermediate() -> None:
    with pytest.raises(ArithmeticError, match="intermediate FP32 overflow"):
        projection_certificate(
            source_dimension=2,
            padded_dimension=2,
            maximum_width=1,
            selected_width=1,
            input_norm_upper=torch.finfo(torch.float32).max,
        )


def test_certificate_rejects_directed_cpu_rounding_and_restores_test_environment(retained: RetainedOperands) -> None:
    original = require_cpu_round_to_nearest()
    set_rounding = ctypes.CDLL(None).fesetround
    set_rounding.argtypes = [ctypes.c_int]
    set_rounding.restype = ctypes.c_int
    projector = _projector(retained.update)
    try:
        assert set_rounding(0x800) == 0
        with pytest.raises(ValueError, match="requires FE_TONEAREST"):
            projector.compress_with_certificate(retained.update)
    finally:
        assert set_rounding(original) == 0
    assert require_cpu_round_to_nearest() == original
