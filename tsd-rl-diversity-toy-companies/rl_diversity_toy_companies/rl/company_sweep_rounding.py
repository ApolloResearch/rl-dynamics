"""Outward scalar bounds for the unchanged FP32 sketch and receiver arithmetic."""

import ctypes
import math
import platform
from fractions import Fraction

import torch
from pydantic import Field

from rl_diversity_toy_companies.rl.company_sweep_contracts import SweepRecord

NORM_CHUNK_SIZE = 262_144
_U32 = Fraction(1, 2**24)
_U64 = Fraction(1, 2**53)
_T32 = Fraction(1, 2**126)
_MAX32 = Fraction((2**24 - 1) * 2**104)


def require_cpu_round_to_nearest() -> int:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("The certified CPU rounding-mode convention is bound to Linux x86_64")
    query = ctypes.CDLL(None).fegetround
    query.argtypes = []
    query.restype = ctypes.c_int
    observed = int(query())
    if observed != 0:
        raise ValueError(f"Certified arithmetic requires FE_TONEAREST, observed fegetround={observed}")
    return observed


def _fraction(value: float) -> Fraction:
    if not math.isfinite(value):
        raise ValueError("Certified arithmetic requires finite scalars")
    return Fraction(value)


def upper_float(value: Fraction) -> float:
    if value < 0:
        raise ValueError("An error or norm upper bound cannot be negative")
    result = float(value)
    if not math.isfinite(result):
        raise ArithmeticError("The scalar enclosure overflowed FP64")
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    if not math.isfinite(result):
        raise ArithmeticError("The outward scalar enclosure overflowed FP64")
    return result


def sqrt_upper(value: Fraction) -> float:
    result = math.sqrt(upper_float(value))
    while Fraction(result) ** 2 < value:
        result = math.nextafter(result, math.inf)
    return result


def _sqrt_lower(value: Fraction) -> Fraction:
    result = math.sqrt(float(value))
    while Fraction(result) ** 2 > value:
        result = math.nextafter(result, 0.0)
    return Fraction(result)


def _finite_fp32(norm_upper: Fraction) -> None:
    if norm_upper > _MAX32:
        raise ArithmeticError("The scalar envelope does not exclude intermediate FP32 overflow")


def _sum_squares_upper(values: torch.Tensor, *, products_are_exact: bool) -> Fraction:
    count = values.numel()
    operations = count - 1 if products_are_exact else count
    relative = operations * _U64
    if relative >= Fraction(1, 2):
        raise ArithmeticError("The FP64 reduction enclosure is undefined for this chunk length")
    gamma = relative / (1 - relative)
    observed = float(values.square().sum(dtype=torch.float64).item())
    return _fraction(observed) / (1 - gamma)


def fp32_norm_upper(vector: torch.Tensor, *, chunk_size: int = NORM_CHUNK_SIZE) -> float:
    if vector.dtype != torch.float32 or vector.ndim != 1 or chunk_size <= 0:
        raise ValueError("Norm certification requires a flat FP32 vector and positive chunk size")
    total = Fraction(0)
    for start in range(0, vector.numel(), chunk_size):
        widened = vector[start : start + chunk_size].double()
        if not torch.isfinite(widened).all():
            raise ValueError("A retained coordinate is not finite")
        total += _sum_squares_upper(widened, products_are_exact=True)
    # This also covers an implementation that flushes FP32 subnormals while widening.
    return upper_float(Fraction(sqrt_upper(total)) + Fraction(sqrt_upper(Fraction(vector.numel()))) * _T32)


def fp32_difference_norm_upper(left: torch.Tensor, right: torch.Tensor, *, chunk_size: int = NORM_CHUNK_SIZE) -> float:
    if left.dtype != torch.float32 or right.dtype != torch.float32 or left.ndim != 1 or left.shape != right.shape:
        raise ValueError("Difference certification requires matching flat FP32 vectors")
    if left.device != right.device or chunk_size <= 0:
        raise ValueError("Difference operands must share a device and positive chunk budget")
    total = Fraction(0)
    for start in range(0, left.numel(), chunk_size):
        difference = left[start : start + chunk_size].double() - right[start : start + chunk_size].double()
        if not torch.isfinite(difference).all():
            raise ValueError("The retained sketch difference is not finite")
        total += _sum_squares_upper(difference, products_are_exact=False)
    # Differences of widened FP32 values cannot underflow FP64. Their squares are normal too.
    rounding = Fraction(sqrt_upper(total)) / (1 - _U64)
    flushing = 2 * Fraction(sqrt_upper(Fraction(left.numel()))) * _T32
    return upper_float(rounding + flushing)


class CoefficientCast(SweepRecord):
    nominal: float
    represented_fp32: float
    represented_int32_bits: int


def coefficient_cast(value: float) -> CoefficientCast:
    _fraction(value)
    represented = torch.tensor(value, dtype=torch.float32, device="cpu")
    bits = int(represented.view(torch.int32).item())
    exponent = (bits >> 23) & 255
    mantissa = bits & (2**23 - 1)
    if exponent == 255:
        raise ArithmeticError("The coefficient cast is not finite FP32")
    exact = Fraction(mantissa if exponent == 0 else mantissa + 2**23) * Fraction(2) ** (
        -149 if exponent == 0 else exponent - 150
    )
    actual = float(-exact if bits < 0 else exact)
    return CoefficientCast(
        nominal=value,
        represented_fp32=actual,
        represented_int32_bits=bits,
    )


class ArithmeticEnvelope(SweepRecord):
    dimension: int = Field(gt=0)
    operation_count: int = Field(default=0, ge=0)
    computed_norm_upper: float = Field(default=0.0, ge=0)
    error_norm_upper: float = Field(default=0.0, ge=0)


def _multiplication_error(norm: Fraction, coefficient: Fraction, dimension: int) -> Fraction:
    absolute = abs(coefficient)
    flush_norm = Fraction(sqrt_upper(Fraction(dimension))) * _T32
    coefficient_flush = abs(coefficient) if abs(coefficient) < _T32 else Fraction(0)
    error = (
        _U32 * absolute * norm
        + (1 + _U32) * (absolute * flush_norm + coefficient_flush * (norm + flush_norm))
        + flush_norm
    )
    _finite_fp32(absolute * norm + error)
    return error


class WeightedSumStep(SweepRecord):
    coefficient: CoefficientCast
    envelope: ArithmeticEnvelope


def weighted_sum_step(previous: ArithmeticEnvelope, source_norm_upper: float, coefficient: float) -> WeightedSumStep:
    cast = coefficient_cast(coefficient)
    source = _fraction(source_norm_upper)
    if source < 0:
        raise ValueError("An input norm bound cannot be negative")
    current = _fraction(previous.computed_norm_upper)
    represented = _fraction(cast.represented_fp32)
    nominal = _fraction(coefficient)
    product_error = _multiplication_error(source, represented, previous.dimension)
    product_norm = abs(represented) * source + product_error
    addition_error = (
        _U32 * (current + product_norm) + (3 + 2 * _U32) * Fraction(sqrt_upper(Fraction(previous.dimension))) * _T32
    )
    computed_norm = current + product_norm + addition_error
    _finite_fp32(computed_norm)
    return WeightedSumStep(
        coefficient=cast,
        envelope=ArithmeticEnvelope(
            dimension=previous.dimension,
            operation_count=previous.operation_count + 1,
            computed_norm_upper=upper_float(computed_norm),
            error_norm_upper=upper_float(
                _fraction(previous.error_norm_upper)
                + abs(nominal - represented) * source
                + product_error
                + addition_error
            ),
        ),
    )


class ProjectionCertificate(SweepRecord):
    source_dimension: int
    padded_dimension: int
    maximum_width: int
    selected_width: int
    input_norm_upper: float
    sign_error_norm_upper: float
    hadamard_stages: int
    maximum_intermediate_norm_upper: float
    maximal_normalization: CoefficientCast
    selected_rescaling: CoefficientCast
    canonical_map_norm_upper: float
    canonical_coefficient_error_upper: float
    computed_norm_upper: float
    error_norm_upper: float
    arithmetic: str = (
        "Canonical selected-width SRHT; original FP32 operation order; IEEE round-to-nearest; "
        "input/output subnormal flushing allowed; unfused multiplication/addition envelopes also cover FMA; "
        "all scalar endpoints enclosed by exact rational comparisons."
    )


def projection_certificate(
    *,
    source_dimension: int,
    padded_dimension: int,
    maximum_width: int,
    selected_width: int,
    input_norm_upper: float,
) -> ProjectionCertificate:
    if (
        source_dimension <= 0
        or padded_dimension != 1 << (source_dimension - 1).bit_length()
        or not 0 < selected_width <= maximum_width <= padded_dimension
    ):
        raise ValueError("Projection certificate dimensions do not define the frozen nested SRHT")
    root_n = Fraction(sqrt_upper(Fraction(padded_dimension)))
    root_two = Fraction(sqrt_upper(Fraction(2)))
    source = _fraction(input_norm_upper)
    if source < 0:
        raise ValueError("An input norm bound cannot be negative")
    sign_error = Fraction(sqrt_upper(Fraction(source_dimension))) * _T32
    current, error = source + sign_error, sign_error
    maximum = current
    stages = padded_dimension.bit_length() - 1
    for _ in range(stages):
        local = _U32 * root_two * current + (3 + 2 * _U32) * root_n * _T32
        error = Fraction(upper_float(root_two * error + local))
        current = Fraction(upper_float(root_two * current + local))
        _finite_fp32(current)
        maximum = max(maximum, current)
    first = coefficient_cast(maximum_width**-0.5)
    second = coefficient_cast(math.sqrt(maximum_width / selected_width))
    for coefficient, width in ((first, maximum_width), (second, selected_width)):
        represented = _fraction(coefficient.represented_fp32)
        local = _multiplication_error(current, represented, width)
        error = Fraction(upper_float(abs(represented) * error + local))
        current = Fraction(upper_float(abs(represented) * current + local))
        maximum = max(maximum, current)
    product = _fraction(first.represented_fp32) * _fraction(second.represented_fp32)
    canonical_lower = 1 / Fraction(sqrt_upper(Fraction(selected_width)))
    canonical_upper = 1 / _sqrt_lower(Fraction(selected_width))
    coefficient_error = max(abs(product - canonical_lower), abs(product - canonical_upper))
    return ProjectionCertificate(
        source_dimension=source_dimension,
        padded_dimension=padded_dimension,
        maximum_width=maximum_width,
        selected_width=selected_width,
        input_norm_upper=input_norm_upper,
        sign_error_norm_upper=upper_float(sign_error),
        hadamard_stages=stages,
        maximum_intermediate_norm_upper=upper_float(maximum),
        maximal_normalization=first,
        selected_rescaling=second,
        canonical_map_norm_upper=sqrt_upper(Fraction(padded_dimension, selected_width)),
        canonical_coefficient_error_upper=upper_float(coefficient_error),
        computed_norm_upper=upper_float(current),
        error_norm_upper=upper_float(error + coefficient_error * root_n * source),
    )


class ReceiverRowCertificate(SweepRecord):
    row_id: str
    coefficient: CoefficientCast
    projection: ProjectionCertificate


class ReceiverClosureCertificate(SweepRecord):
    company: str
    ordered_rows: list[ReceiverRowCertificate]
    accumulation: ArithmeticEnvelope
    receiver_projection: ProjectionCertificate
    offline_sum: ArithmeticEnvelope
    individual_projection_error_upper: float
    total_error_norm_upper: float
    observed_difference_norm_upper: float
    passed: bool
    scope: str = "Same reconstructed rows; internal sketch closure only, independent of native-gradient accuracy"


def receiver_closure_certificate(
    *,
    company: str,
    rows: list[ReceiverRowCertificate],
    accumulation: ArithmeticEnvelope,
    receiver_projection: ProjectionCertificate,
    offline_sum: ArithmeticEnvelope,
    observed_difference_norm_upper: float,
) -> ReceiverClosureCertificate:
    if (
        accumulation.operation_count != len(rows)
        or offline_sum.operation_count != len(rows)
        or len({row.row_id for row in rows}) != len(rows)
        or accumulation.dimension != receiver_projection.source_dimension
        or offline_sum.dimension != receiver_projection.selected_width
    ):
        raise ValueError("Receiver closure must cover every original row in both ordered sums")
    individual = sum(
        (abs(_fraction(row.coefficient.nominal)) * _fraction(row.projection.error_norm_upper) for row in rows),
        start=Fraction(0),
    )
    total = (
        _fraction(receiver_projection.error_norm_upper)
        + _fraction(receiver_projection.canonical_map_norm_upper) * _fraction(accumulation.error_norm_upper)
        + individual
        + _fraction(offline_sum.error_norm_upper)
    )
    upper = upper_float(total)
    return ReceiverClosureCertificate(
        company=company,
        ordered_rows=rows,
        accumulation=accumulation,
        receiver_projection=receiver_projection,
        offline_sum=offline_sum,
        individual_projection_error_upper=upper_float(individual),
        total_error_norm_upper=upper,
        observed_difference_norm_upper=observed_difference_norm_upper,
        passed=observed_difference_norm_upper <= upper,
    )
