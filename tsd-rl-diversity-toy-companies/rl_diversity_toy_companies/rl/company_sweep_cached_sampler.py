"""Same-model FP32 cached sampling for the company campaign."""

import asyncio
import hashlib
import inspect
import math
import os
import resource
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, cast

import psutil
import torch
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import GenerationConfig, PreTrainedTokenizerBase, cache_utils
from transformers.integrations import sdpa_attention
from transformers.models.qwen3_5 import modeling_qwen3_5

from rl_diversity_toy_companies.rl.company_sweep_archive import (
    FileReceipt,
    _durable_model,
    _receipt,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CoordinateBasis,
    ParameterCoordinate,
    SweepRecord,
    record_digest,
)
from rl_diversity_toy_companies.rl.eval import SelfHostedEvalRequest
from rl_diversity_toy_companies.rl.grpo import (
    _get_decoder_model,
    _get_output_embedding_layer,
)
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutConfig,
    SamplerExchangeSink,
    _GeneratedRequestBatch,
    _GeneratedSample,
    _normalize_token_ids,
    _render_prompt_tokens,
    _resolve_eos_token_id,
    _resolve_pad_token_id,
    _trim_completion_tokens,
)
from rl_diversity_toy_companies.rl.types import TokensWithLogprobs

BACKEND = "transformers_cached_fp32_v1"

# Defining sources from the accepted original cached screen; environment binding also covers compiled dependencies.
_QUALIFIED_SOURCES = {
    "transformers.models.qwen3_5.modeling_qwen3_5": "aee59d55ee4e8ce0e50bf0e279796b85c2c66a28dfae55c3fcbb62fa9bcba048",
    "transformers.cache_utils": "a51d2cd525f4458941a20cb5b3b8a8d989d8ca5bcd451855a27bb41743fed586",
    "transformers.integrations.sdpa_attention": "87f933d1a2d8508df572da5c0748c6b24c22ff2b625796949957dcd86cc57564",
    "fla.ops.gated_delta_rule.fused_recurrent": "7c1c1aef1f45d2000f7d11e3eb665d9a50ddf1cca3396b27e2a2980a30148bc8",
    "causal_conv1d.causal_conv1d_interface": "aadfe5b6fb7d217ce507fe3701ae1edd6e16c1912f9cbde2bb92440371cfa379",
}


class CachedRequestEvidence(SweepRecord):
    backend: Literal["transformers_cached_fp32_v1"] = BACKEND
    runtime_receipt: FileReceipt
    parameter_sha256: str
    prompt_tokens: list[int]
    num_completions: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    temperature: float = Field(default=1.0, ge=1.0, le=1.0)
    top_p: float = Field(default=1.0, ge=1.0, le=1.0)
    do_sample: Literal[True] = True
    request_seed: int = Field(ge=0, lt=2**63)
    batch_size: int = Field(gt=0)
    maximum_prompt_tokens: int = Field(gt=0)
    source_tensor_reservation_bytes: int = Field(gt=0)
    maximum_cuda_allocated_bytes: int = Field(gt=0)
    maximum_process_current_rss_bytes: int = Field(gt=0)
    stop_token_ids: list[int]
    tokenizer_eos_token_ids: list[int]
    tokenizer_pad_token_id: int
    model_eos_token_ids: list[int]
    prefix_tokens: int | None
    retain_prefix_logprobs: bool


class CachedDrawEvidence(SweepRecord):
    draw_index: int = Field(ge=0)
    sub_batch_index: int = Field(ge=0)
    seed: int = Field(ge=0, lt=2**63)
    completion_tokens: list[int]
    sampled_logprobs: list[float]
    finish_reason: Literal["stop", "length"]
    stop_reason: int | None


class CudaMemoryObservation(SweepRecord):
    driver_free_bytes: int = Field(ge=0)
    device_total_bytes: int = Field(gt=0)
    allocated_bytes: int = Field(ge=0)
    reserved_bytes: int = Field(ge=0)
    peak_allocated_bytes: int = Field(ge=0)
    peak_reserved_bytes: int = Field(ge=0)
    process_current_rss_bytes: int = Field(ge=0)
    process_peak_rss_bytes: int = Field(ge=0)

    def unallocated_reserved_bytes(self) -> int:
        if self.reserved_bytes < self.allocated_bytes:
            raise ValueError("CUDA allocator reservation is smaller than its allocated bytes")
        return self.reserved_bytes - self.allocated_bytes


def observe_cuda_memory(device: torch.device) -> CudaMemoryObservation:
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return CudaMemoryObservation(
        driver_free_bytes=free,
        device_total_bytes=total,
        allocated_bytes=torch.cuda.memory_allocated(device),
        reserved_bytes=torch.cuda.memory_reserved(device),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        process_current_rss_bytes=psutil.Process().memory_info().rss,
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )


def require_observed_limits(
    observation: CudaMemoryObservation,
    maximum_cuda_allocated_bytes: int,
    maximum_process_current_rss_bytes: int,
) -> None:
    if min(maximum_cuda_allocated_bytes, maximum_process_current_rss_bytes) <= 0:
        raise ValueError("Cached sampling requires explicit positive allocator and current-RSS caps")
    if observation.peak_allocated_bytes > maximum_cuda_allocated_bytes:
        raise MemoryError("Cached sampling/scoring exceeded its frozen allocator cap")
    if observation.process_current_rss_bytes > maximum_process_current_rss_bytes:
        raise MemoryError("Cached sampling/scoring exceeded its frozen current-RSS cap")


def require_source_headroom(
    observation: CudaMemoryObservation,
    source_tensor_reservation_bytes: int,
    maximum_cuda_allocated_bytes: int,
) -> None:
    if source_tensor_reservation_bytes <= 0 or maximum_cuda_allocated_bytes <= 0:
        raise ValueError("Cached sampling requires explicit positive source reservation and allocator cap")
    # This is byte headroom, not a guarantee that fragmented cached blocks satisfy one contiguous allocation.
    available = observation.driver_free_bytes + observation.unallocated_reserved_bytes()
    if source_tensor_reservation_bytes > available:
        raise MemoryError("Cached sampler source reservation exceeds current device/allocator headroom")
    if (
        observation.allocated_bytes + source_tensor_reservation_bytes > maximum_cuda_allocated_bytes
        or observation.peak_allocated_bytes > maximum_cuda_allocated_bytes
    ):
        raise MemoryError("Cached sampler source reservation or observed allocation exceeds its frozen allocator cap")


class CachedResponseEvidence(SweepRecord):
    backend: Literal["transformers_cached_fp32_v1"] = BACKEND
    runtime_receipt: FileReceipt
    parameter_sha256: str
    draws: list[CachedDrawEvidence]
    model_forward_calls: int = Field(gt=0)
    synchronized_seconds: float = Field(ge=0)
    parameter_identity_seconds: float = Field(ge=0)
    memory_before: CudaMemoryObservation
    memory_after: CudaMemoryObservation
    memory_observation_scope: Literal["Allocator peaks since last trainer reset; process RSS peak since start"] = (
        "Allocator peaks since last trainer reset; process RSS peak since start"
    )


class PromotionEvidence(SweepRecord):
    parameter_names: list[str]
    parameter_aliases: list[list[str]]
    buffer_aliases: list[list[str]]
    original_parameter_dtypes: list[str]
    promoted_parameter_dtypes: list[str]
    exact_values_preserved: bool
    parameter_objects_preserved: bool


class BackendFlags(SweepRecord):
    math: bool
    flash: bool
    memory_efficient: bool
    cudnn: bool
    overrideable: bool
    fp16_bf16_math_reduction: bool
    priority_order: list[int]


def backend_flags() -> BackendFlags:
    return BackendFlags(
        math=torch.backends.cuda.math_sdp_enabled(),
        flash=torch.backends.cuda.flash_sdp_enabled(),
        memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
        cudnn=torch.backends.cuda.cudnn_sdp_enabled(),
        overrideable=torch._C._get_overrideable_sdp_enabled(),
        fp16_bf16_math_reduction=torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        priority_order=list(torch._C._get_sdp_priority_order()),
    )


def trainable_parameter_sha256(model: torch.nn.Module) -> str:
    coordinates = []
    offset = 0
    parameters = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    for name, value in parameters:
        coordinates.append(ParameterCoordinate(name=name, shape=list(value.shape), numel=value.numel(), offset=offset))
        offset += value.numel()
    basis = CoordinateBasis(parameters=coordinates, dimension=offset)
    digest = hashlib.sha256(record_digest(basis).encode())
    for _name, parameter in parameters:
        value = parameter.detach().cpu().contiguous()
        if not torch.isfinite(value).all():
            raise ValueError("Cached sampling requires finite trainable parameters")
        digest.update(str(value.dtype).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _aliases(named: Mapping[str, torch.Tensor]) -> list[list[str]]:
    groups: dict[int, list[str]] = {}
    for name, value in named.items():
        groups.setdefault(id(value), []).append(name)
    return [names for names in groups.values() if len(names) > 1]


def promote_exact_values(model: torch.nn.Module) -> PromotionEvidence:
    named = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    dtypes = sorted({str(value.dtype) for value in named.values()})
    storages: dict[str, int] = {}
    for value in [*model.parameters(), *model.buffers()]:
        if value.layout is not torch.strided or value.storage_offset() or not value.is_contiguous():
            raise ValueError("Promotion requires contiguous complete parameter/buffer storage")
        if value.is_complex() or (value.is_floating_point() and value.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("Only exact BF16-to-FP32 widening and existing FP32 values are supported")
        if value.untyped_storage().nbytes() != value.numel() * value.element_size():
            raise ValueError("Unsupported aliased storage extent")
        key = f"{value.device}:{value.untyped_storage().data_ptr()}"
        if key in storages and storages[key] != id(value):
            raise ValueError("Distinct tensor objects sharing storage require separately qualified support")
        storages[key] = id(value)
    for parameter in model.parameters():
        if type(parameter) is not torch.nn.Parameter or parameter.grad is not None:
            raise ValueError("Promotion must precede optimizer use on plain parameters")
        if parameter.requires_grad and parameter.dtype is not torch.float32:
            raise ValueError("The selected loaded trainable adapter must already use FP32")
    with torch.no_grad():
        for parameter in model.parameters():
            original = parameter.detach()
            if original.is_floating_point():
                parameter.data = original.float()
            if not torch.equal(parameter, original):
                raise ValueError("FP32 promotion changed a loaded numeric parameter value")
        converted: dict[int, torch.Tensor] = {}
        for module in model.modules():
            for name, value in module._buffers.items():
                if value is None:
                    continue
                if id(value) not in converted:
                    converted[id(value)] = value.float() if value.is_floating_point() else value
                actual = converted[id(value)]
                if not torch.equal(actual, value):
                    raise ValueError("FP32 promotion changed a loaded numeric buffer value")
                module._buffers[name] = actual
    after = dict(model.named_parameters(remove_duplicate=False))
    after_buffers = dict(model.named_buffers(remove_duplicate=False))
    if any(after[name] is not value for name, value in named.items()) or _aliases(after_buffers) != _aliases(buffers):
        raise ValueError("Promotion changed parameter identities or buffer aliases")
    return PromotionEvidence(
        parameter_names=list(named),
        parameter_aliases=_aliases(named),
        buffer_aliases=_aliases(buffers),
        original_parameter_dtypes=dtypes,
        promoted_parameter_dtypes=sorted({str(value.dtype) for value in after.values()}),
        exact_values_preserved=True,
        parameter_objects_preserved=True,
    )


class CallableEvidence(SweepRecord):
    defining_module: str
    qualified_name: str
    source_key: str


class NumericalSettings(SweepRecord):
    backend_flags: BackendFlags
    float32_matmul_precision: str
    cuda_matmul_allow_tf32: bool
    cudnn_allow_tf32: bool
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    deterministic_algorithms: bool
    deterministic_warn_only: bool
    fla_tilelang: str | None


def numerical_settings() -> NumericalSettings:
    return NumericalSettings(
        backend_flags=backend_flags(),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        fla_tilelang=os.environ.get("FLA_TILELANG"),
    )


class CachedRuntimeReceipt(SweepRecord):
    backend: Literal["transformers_cached_fp32_v1"] = BACKEND
    sources: dict[str, FileReceipt]
    callables: dict[str, CallableEvidence]
    torch_version: str
    torch_git_version: str
    torch_cuda_version: str
    parameter_sha256: str
    promotion: PromotionEvidence
    settings: NumericalSettings
    gdn_modules: list[str]
    attention_modules: list[str]
    minimum_prompt_tokens: int


class GdnCallables(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    chunk: Callable[..., object]
    recurrent: Callable[..., object]
    convolution_decode: Callable[..., object]
    convolution_prefill: Callable[..., object]


def gdn_callables(module: modeling_qwen3_5.Qwen3_5GatedDeltaNet) -> GdnCallables:
    if module.causal_conv1d_fn is None:
        raise ValueError("The cached runtime requires the installed fused convolution callable")
    return GdnCallables(
        chunk=module.chunk_gated_delta_rule,
        recurrent=module.recurrent_gated_delta_rule,
        convolution_decode=module.causal_conv1d_update,
        convolution_prefill=module.causal_conv1d_fn,
    )


class CachedModelRuntime(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: torch.nn.Module | None
    device: torch.device
    receipt: FileReceipt
    evidence: CachedRuntimeReceipt
    initial_parameter_sha256: str
    parameters: dict[str, torch.nn.Parameter]
    trainable_names: list[str]
    gdn_modules: dict[str, modeling_qwen3_5.Qwen3_5GatedDeltaNet]
    gdn_callables: dict[str, GdnCallables]
    attention_modules: dict[str, modeling_qwen3_5.Qwen3_5Attention]
    is_active: bool = True
    lock: asyncio.Lock = Field(default_factory=asyncio.Lock)

    def require_model(self) -> torch.nn.Module:
        if not self.is_active or self.model is None:
            raise ValueError("The cached runtime has no active model")
        return self.model

    def release_model(self) -> None:
        if self.is_active or self.lock.locked():
            raise ValueError("Close the model-lifetime context and sampler before releasing model references")
        self.model = None
        self.parameters.clear()
        self.gdn_modules.clear()
        self.gdn_callables.clear()
        self.attention_modules.clear()

    def parameter_sha256(self) -> str:
        return trainable_parameter_sha256(self.require_model())

    def validate_active(self) -> None:
        if not self.is_active or numerical_settings() != self.evidence.settings:
            raise ValueError("The cached model runtime is closed or its pinned numerical settings changed")
        if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
            raise ValueError("The cached model runtime requires autocast disabled")
        model = self.require_model()
        current = dict(model.named_parameters())
        if list(current) != list(self.parameters) or any(current[name] is not p for name, p in self.parameters.items()):
            raise ValueError("The cached runtime model parameters were replaced")
        if [name for name, value in current.items() if value.requires_grad] != self.trainable_names:
            raise ValueError("The cached runtime trainable parameter roster changed")
        if any(value.dtype != torch.float32 or value.device != self.device for value in current.values()):
            raise ValueError("The cached runtime model dtype or device changed")
        decoder = _get_decoder_model(model)
        if decoder.gradient_checkpointing:
            raise ValueError("The cached runtime decoder checkpointing setting changed")
        for name, module in self.gdn_modules.items():
            if gdn_callables(module) != self.gdn_callables[name]:
                raise ValueError(f"The cached runtime GDN callables changed: {name}")
        for module in self.attention_modules.values():
            if module.config._attn_implementation != "sdpa" or module.attention_dropout != 0:
                raise ValueError("The cached runtime full-attention settings changed")
            actual = modeling_qwen3_5.ALL_ATTENTION_FUNCTIONS.get_interface(
                "sdpa", modeling_qwen3_5.eager_attention_forward
            )
            if actual is not sdpa_attention.sdpa_attention_forward:
                raise ValueError("The cached runtime full-attention callable changed")
        if any(isinstance(module, torch.nn.Dropout) and module.p != 0 for module in model.modules()):
            raise ValueError("The cached runtime dropout setting changed")


def _defining_source(value: object) -> FileReceipt:
    unwrapped = inspect.unwrap(value) if callable(value) else value
    module = inspect.getmodule(unwrapped)
    if module is None or module.__file__ is None or module.__name__ not in _QUALIFIED_SOURCES:
        raise ValueError("Unqualified cached-runtime defining module")
    actual = _receipt(Path(module.__file__), None)
    if actual.sha256 != _QUALIFIED_SOURCES[module.__name__]:
        raise ValueError(f"Cached runtime defining source changed: {module.__name__}")
    return actual


def _callable_evidence(value: Callable[..., object], source_key: str) -> CallableEvidence:
    unwrapped = inspect.unwrap(value)
    return CallableEvidence(
        defining_module=unwrapped.__module__, qualified_name=unwrapped.__qualname__, source_key=source_key
    )


def _restore_numerical_settings(initial: NumericalSettings) -> None:
    flags = initial.backend_flags
    torch.backends.cuda.enable_math_sdp(flags.math)
    torch.backends.cuda.enable_flash_sdp(flags.flash)
    torch.backends.cuda.enable_mem_efficient_sdp(flags.memory_efficient)
    torch.backends.cuda.enable_cudnn_sdp(flags.cudnn)
    torch._C._set_sdp_use_overrideable(flags.overrideable)
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(flags.fp16_bf16_math_reduction)
    torch._C._set_sdp_priority_order(flags.priority_order)
    torch.set_float32_matmul_precision(initial.float32_matmul_precision)
    torch.backends.cuda.matmul.allow_tf32 = initial.cuda_matmul_allow_tf32
    torch.backends.cudnn.allow_tf32 = initial.cudnn_allow_tf32
    torch.backends.cudnn.benchmark = initial.cudnn_benchmark
    torch.backends.cudnn.deterministic = initial.cudnn_deterministic
    torch.use_deterministic_algorithms(initial.deterministic_algorithms, warn_only=initial.deterministic_warn_only)
    if initial.fla_tilelang is None:
        os.environ.pop("FLA_TILELANG", None)
    else:
        os.environ["FLA_TILELANG"] = initial.fla_tilelang


@contextmanager
def _pinned_execution(gdns: Mapping[str, modeling_qwen3_5.Qwen3_5GatedDeltaNet]) -> Iterator[NumericalSettings]:
    initial = numerical_settings()
    originals = {name: gdn_callables(module) for name, module in gdns.items()}
    try:
        with sdpa_kernel(SDPBackend.MATH):
            expected = initial.backend_flags.model_copy(
                update={
                    "math": True,
                    "flash": False,
                    "memory_efficient": False,
                    "cudnn": False,
                    "overrideable": False,
                }
            )
            if backend_flags() != expected:
                raise ValueError("SDPA context did not select only the qualified mathematical backend")
            for module in gdns.values():
                module.chunk_gated_delta_rule = modeling_qwen3_5.torch_chunk_gated_delta_rule
            selected = numerical_settings()
            yield selected
            if numerical_settings() != selected:
                raise ValueError("The model-lifetime runtime numerical settings changed")
    finally:
        for name, module in gdns.items():
            original = originals[name]
            module.chunk_gated_delta_rule = original.chunk
            setattr(module, "recurrent_gated_delta_rule", original.recurrent)
            module.causal_conv1d_update = original.convolution_decode
            module.causal_conv1d_fn = original.convolution_prefill
        _restore_numerical_settings(initial)
        if numerical_settings() != initial:
            raise ValueError("Model-lifetime runtime failed to restore original global settings")


@contextmanager
def cached_fp32_runtime(model: torch.nn.Module, receipt_directory: Path) -> Iterator[CachedModelRuntime]:
    if receipt_directory.exists():
        raise FileExistsError(receipt_directory)
    decoder = _get_decoder_model(model)
    if not isinstance(decoder, modeling_qwen3_5.Qwen3_5TextModel):
        raise ValueError("Cached runtime supports the selected Qwen3.5 text model only")
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise ValueError("Cached FP32 runtime requires autocast disabled")
    if str(torch.__version__) != "2.10.0+cu129" or torch.get_float32_matmul_precision() != "highest":
        raise ValueError("Cached runtime requires the qualified Torch/FP32 execution settings")
    if torch.backends.cuda.matmul.allow_tf32 or decoder.gradient_checkpointing:
        raise ValueError("Cached runtime requires full FP32 products and no decoder checkpointing")
    if (
        not torch.backends.cudnn.allow_tf32
        or torch.backends.cudnn.benchmark
        or torch.are_deterministic_algorithms_enabled()
        or os.environ.get("FLA_TILELANG") != "0"
    ):
        raise ValueError("Cached runtime numerical switches differ from the accepted cached diagnostic")
    devices = {parameter.device for parameter in model.parameters()}
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        raise ValueError("Cached runtime requires the single selected CUDA device")
    gdns = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, modeling_qwen3_5.Qwen3_5GatedDeltaNet)
    }
    attention = {
        name: module for name, module in model.named_modules() if isinstance(module, modeling_qwen3_5.Qwen3_5Attention)
    }
    layer_types = decoder.config.layer_types
    if (
        len(gdns) != layer_types.count("linear_attention")
        or not gdns
        or len(attention) != layer_types.count("full_attention")
        or not attention
        or len(gdns) + len(attention) != decoder.config.num_hidden_layers
    ):
        raise ValueError("The loaded hybrid decoder does not match its actual configuration")
    if {id(module) for module in gdns.values()} != {
        id(decoder.layers[i].linear_attn) for i, kind in enumerate(layer_types) if kind == "linear_attention"
    } or {id(module) for module in attention.values()} != {
        id(decoder.layers[i].self_attn) for i, kind in enumerate(layer_types) if kind == "full_attention"
    }:
        raise ValueError("The actual hybrid decoder layer roster differs from its configuration")
    sources = {
        "decoder": _defining_source(type(decoder)),
        "cache": _defining_source(cache_utils.DynamicCache),
        "attention": _defining_source(sdpa_attention.sdpa_attention_forward),
        "chunk_prefill": _defining_source(modeling_qwen3_5.torch_chunk_gated_delta_rule),
    }
    callables = {
        "chunk_prefill": _callable_evidence(modeling_qwen3_5.torch_chunk_gated_delta_rule, "chunk_prefill"),
        "attention": _callable_evidence(sdpa_attention.sdpa_attention_forward, "attention"),
    }
    for module in gdns.values():
        if module.chunk_gated_delta_rule is not modeling_qwen3_5.chunk_gated_delta_rule:
            raise ValueError("GDN prefill was already replaced before runtime installation")
        if (
            module.recurrent_gated_delta_rule is not modeling_qwen3_5.fused_recurrent_gated_delta_rule
            or module.causal_conv1d_update is not modeling_qwen3_5.causal_conv1d_update
            or module.causal_conv1d_fn is not modeling_qwen3_5.causal_conv1d_fn
        ):
            raise ValueError("GDN recurrent/convolution callables differ from the qualified installed route")
        for key, function in {
            "recurrent_decode": module.recurrent_gated_delta_rule,
            "convolution_decode": module.causal_conv1d_update,
            "convolution_prefill": module.causal_conv1d_fn,
        }.items():
            if not callable(function):
                raise ValueError("The cached runtime requires every declared installed callable")
            sources[key] = _defining_source(function)
            callables[key] = _callable_evidence(function, key)
    for module in attention.values():
        if module.config._attn_implementation != "sdpa" or module.attention_dropout != 0:
            raise ValueError("The loaded full-attention route must remain SDPA with zero dropout")
        actual = modeling_qwen3_5.ALL_ATTENTION_FUNCTIONS.get_interface(
            module.config._attn_implementation, modeling_qwen3_5.eager_attention_forward
        )
        if actual is not sdpa_attention.sdpa_attention_forward:
            raise ValueError("The loaded SDPA route differs from the qualified implementation")
    if any(isinstance(module, torch.nn.Dropout) and module.p != 0 for module in model.modules()):
        raise ValueError("The company runtime requires zero dropout")
    receipt_directory.mkdir(parents=True)
    initial_digest = trainable_parameter_sha256(model)
    promotion = promote_exact_values(model)
    if trainable_parameter_sha256(model) != initial_digest:
        raise ValueError("Exact promotion changed the selected adapter identity")
    runtime: CachedModelRuntime | None = None
    try:
        with _pinned_execution(gdns) as selected:
            assert torch.version.git_version is not None and torch.version.cuda is not None
            evidence = CachedRuntimeReceipt(
                sources=sources,
                callables=callables,
                torch_version=str(torch.__version__),
                torch_git_version=torch.version.git_version,
                torch_cuda_version=torch.version.cuda,
                parameter_sha256=initial_digest,
                promotion=promotion,
                settings=selected,
                gdn_modules=list(gdns),
                attention_modules=list(attention),
                minimum_prompt_tokens=max(module.conv_kernel_size for module in gdns.values()),
            )
            path = receipt_directory / "runtime.json"
            _durable_model(path, evidence)
            runtime = CachedModelRuntime(
                model=model,
                device=next(iter(devices)),
                receipt=_receipt(path, None),
                initial_parameter_sha256=initial_digest,
                evidence=evidence,
                parameters=dict(model.named_parameters()),
                trainable_names=[name for name, p in model.named_parameters() if p.requires_grad],
                gdn_modules=gdns,
                gdn_callables={name: gdn_callables(module) for name, module in gdns.items()},
                attention_modules=attention,
            )
            runtime.validate_active()
            yield runtime
            runtime.validate_active()
    finally:
        if runtime is not None:
            runtime.is_active = False


def draw_seed(request_seed: int, draw_index: int) -> int:
    if not 0 <= request_seed < 2**63 or draw_index < 0:
        raise ValueError("Draw identity requires a nonnegative request seed and original draw index")
    identity = f"{BACKEND}/draw/{request_seed}/{draw_index}"
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little") % (2**63)


def processed_batch(
    request: CachedRequestEvidence,
    response: CachedResponseEvidence,
    tokenizer: PreTrainedTokenizerBase,
    *,
    exchange_sink: SamplerExchangeSink | None = None,
) -> _GeneratedRequestBatch:
    if exchange_sink is not None:
        adapter = TypeAdapter(dict[str, JsonValue])
        exchange_sink(
            request=adapter.validate_python(request.model_dump(mode="json")),
            response=adapter.validate_python(response.model_dump(mode="json")),
        )
    require_observed_limits(
        response.memory_after, request.maximum_cuda_allocated_bytes, request.maximum_process_current_rss_bytes
    )
    if response.runtime_receipt != request.runtime_receipt or response.parameter_sha256 != request.parameter_sha256:
        raise ValueError("Cached response does not bind the requested runtime and parameter state")
    if len(response.draws) != request.num_completions:
        raise ValueError("Cached response draw count differs from the requested count")
    expected_calls = sum(
        max(len(draw.completion_tokens) for draw in response.draws[start : start + request.batch_size])
        for start in range(0, request.num_completions, request.batch_size)
    )
    if response.model_forward_calls != expected_calls:
        raise ValueError("Cached response forward count differs from the retained fixed-slot schedule")
    if (
        request.stop_token_ids != sorted(set(request.tokenizer_eos_token_ids + request.model_eos_token_ids))
        or not request.stop_token_ids
        or not request.prompt_tokens
        or (request.prefix_tokens is not None and request.max_tokens != request.prefix_tokens)
    ):
        raise ValueError("Cached request stopping/prefix metadata is inconsistent")
    if len(request.prompt_tokens) > request.maximum_prompt_tokens:
        raise ValueError("Cached request prompt exceeds its source-capacity geometry")
    samples = []
    for index, draw in enumerate(response.draws):
        if (
            draw.draw_index != index
            or draw.sub_batch_index != index // request.batch_size
            or draw.seed != draw_seed(request.request_seed, index)
        ):
            raise ValueError("Cached response original draw order or seed binding changed")
        if (
            not 0 < len(draw.completion_tokens) <= request.max_tokens
            or len(draw.sampled_logprobs) != len(draw.completion_tokens)
            or any(not math.isfinite(score) or score > 0 for score in draw.sampled_logprobs)
        ):
            raise ValueError("Cached response tokens/logprobs are incomplete or invalid")
        terminal = draw.completion_tokens[-1] in request.stop_token_ids
        if any(token in request.stop_token_ids for token in draw.completion_tokens[:-1]):
            raise ValueError("Cached response retained tokens after a stopping token")
        if (
            draw.finish_reason != ("stop" if terminal else "length")
            or draw.stop_reason != (draw.completion_tokens[-1] if terminal else None)
            or (not terminal and len(draw.completion_tokens) != request.max_tokens)
        ):
            raise ValueError("Cached response stopping metadata does not match its retained path")
        tokens = _trim_completion_tokens(
            draw.completion_tokens, set(request.tokenizer_eos_token_ids), request.tokenizer_pad_token_id
        )
        scores = draw.sampled_logprobs[: len(tokens)]
        samples.append(
            _GeneratedSample(
                completion_tokens=tokens,
                sampled_logprobs=scores if request.prefix_tokens is None or request.retain_prefix_logprobs else None,
                completion_text=cast(str, tokenizer.decode(tokens, skip_special_tokens=False)),
                finish_reason=draw.finish_reason,
                stop_reason=draw.stop_reason,
                measurement_completion=TokensWithLogprobs(
                    tokens=draw.completion_tokens, maybe_logprobs=draw.sampled_logprobs
                ),
            )
        )
    return _GeneratedRequestBatch(
        prompt_tokens=request.prompt_tokens,
        prompt_text=cast(str, tokenizer.decode(request.prompt_tokens, skip_special_tokens=False)),
        samples=samples,
    )


class _DrawState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    generator: torch.Generator
    stop_token_ids: list[int]
    tokens: list[int] = Field(default_factory=list)
    logprobs: list[float] = Field(default_factory=list)
    is_stopped: bool = False

    def record(self, token: int, logprob: float) -> None:
        if self.is_stopped or token < 0 or not math.isfinite(logprob) or logprob > 0:
            raise ValueError("A cached draw cannot retain invalid values or continue after stopping")
        self.tokens.append(token)
        self.logprobs.append(logprob)
        self.is_stopped = token in self.stop_token_ids

    def sample(self, logprobs: torch.Tensor) -> int:
        if self.is_stopped:
            # Retain the fixed cache slot, with no further scientific factors or RNG draws.
            return self.tokens[-1]
        token = int(torch.multinomial(logprobs.exp(), 1, generator=self.generator).item())
        self.record(token, float(logprobs[token].item()))
        return token


class CachedCompletionSampler:
    def __init__(
        self,
        runtime: CachedModelRuntime,
        tokenizer: PreTrainedTokenizerBase,
        *,
        batch_size: int,
        stop_token_ids: list[int],
        maximum_prompt_tokens: int,
        source_tensor_reservation_bytes: int,
        maximum_cuda_allocated_bytes: int,
        maximum_process_current_rss_bytes: int,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("Sampling batch size must be positive")
        self.runtime, self.tokenizer, self.batch_size = runtime, tokenizer, batch_size
        if (
            min(
                maximum_prompt_tokens,
                source_tensor_reservation_bytes,
                maximum_cuda_allocated_bytes,
                maximum_process_current_rss_bytes,
            )
            <= 0
        ):
            raise ValueError(
                "Cached sampling requires explicit positive prompt, source reservation and allocator limits"
            )
        self.maximum_prompt_tokens = maximum_prompt_tokens
        self.source_tensor_reservation_bytes = source_tensor_reservation_bytes
        self.maximum_cuda_allocated_bytes = maximum_cuda_allocated_bytes
        self.maximum_process_current_rss_bytes = maximum_process_current_rss_bytes
        if not stop_token_ids or stop_token_ids != sorted(set(stop_token_ids)) or any(t < 0 for t in stop_token_ids):
            raise ValueError("Stopping IDs must be nonnegative, sorted and unique")
        self.stop_token_ids = stop_token_ids.copy()
        self.is_closed = False

    async def aclose(self) -> None:
        async with self.runtime.lock:
            self.is_closed = True

    def observe_memory(self) -> CudaMemoryObservation:
        return observe_cuda_memory(self.runtime.device)

    def validate_memory(self, observation: CudaMemoryObservation) -> None:
        require_observed_limits(observation, self.maximum_cuda_allocated_bytes, self.maximum_process_current_rss_bytes)

    def check_capacity(self) -> CudaMemoryObservation:
        self.runtime.validate_active()
        observation = self.observe_memory()
        self.validate_memory(observation)
        require_source_headroom(observation, self.source_tensor_reservation_bytes, self.maximum_cuda_allocated_bytes)
        return observation

    async def generate_samples_for_request(
        self,
        request: SelfHostedEvalRequest,
        num_completions: int,
        rollout_config: RolloutConfig,
        *,
        prefix_tokens: int | None = None,
        seed: int | None = None,
        retain_prefix_logprobs: bool = False,
        exchange_sink: SamplerExchangeSink | None = None,
    ) -> _GeneratedRequestBatch:
        if rollout_config.temperature != 1 or rollout_config.top_p != 1 or not rollout_config.do_sample:
            raise ValueError("The company cached sampler supports the selected unrestricted temperature-one law only")
        if seed is None or not 0 <= seed < 2**63 or num_completions <= 0:
            raise ValueError("A bound request seed and positive draw count are required")
        prompt = _render_prompt_tokens(self.tokenizer, request.system_prompt, request.user_prompt)
        if len(prompt) > self.maximum_prompt_tokens:
            raise ValueError("Actual prompt exceeds the admitted cached-sampler source geometry")
        if len(prompt) < self.runtime.evidence.minimum_prompt_tokens:
            raise ValueError("Actual prompt is shorter than the qualified convolution prefill kernel")
        maximum = rollout_config.max_total_tokens - len(prompt)
        if maximum <= 0 or (prefix_tokens is not None and not 0 < prefix_tokens <= maximum):
            raise ValueError("Requested completion or prefix does not fit the selected token budget")
        maximum = maximum if prefix_tokens is None else prefix_tokens
        tokenizer_eos = sorted(_normalize_token_ids(_resolve_eos_token_id(self.tokenizer)))
        generation_config = cast(GenerationConfig, self.runtime.require_model().generation_config)
        model_eos = sorted(_normalize_token_ids(generation_config.eos_token_id))
        if not tokenizer_eos or not model_eos or self.stop_token_ids != sorted(set(tokenizer_eos + model_eos)):
            raise ValueError("Explicit stopping IDs differ from actual loaded model/tokenizer metadata")
        async with self.runtime.lock:
            if self.is_closed or not self.runtime.is_active:
                raise ValueError("The cached sampler/model runtime is closed")
            memory_before = self.check_capacity()
            identity_started = time.perf_counter()
            parameter_digest = self.runtime.parameter_sha256()
            identity_seconds = time.perf_counter() - identity_started
            evidence = CachedRequestEvidence(
                runtime_receipt=self.runtime.receipt,
                parameter_sha256=parameter_digest,
                prompt_tokens=prompt,
                num_completions=num_completions,
                max_tokens=maximum,
                request_seed=seed,
                batch_size=self.batch_size,
                maximum_prompt_tokens=self.maximum_prompt_tokens,
                source_tensor_reservation_bytes=self.source_tensor_reservation_bytes,
                maximum_cuda_allocated_bytes=self.maximum_cuda_allocated_bytes,
                maximum_process_current_rss_bytes=self.maximum_process_current_rss_bytes,
                stop_token_ids=self.stop_token_ids,
                tokenizer_eos_token_ids=tokenizer_eos,
                tokenizer_pad_token_id=_resolve_pad_token_id(self.tokenizer),
                model_eos_token_ids=model_eos,
                prefix_tokens=prefix_tokens,
                retain_prefix_logprobs=retain_prefix_logprobs,
            )
            response = self._generate(evidence, identity_seconds, memory_before)
            batch = processed_batch(evidence, response, self.tokenizer, exchange_sink=exchange_sink)
            self.runtime.validate_active()
            return batch

    def _generate(
        self,
        request: CachedRequestEvidence,
        identity_seconds: float,
        memory_before: CudaMemoryObservation,
    ) -> CachedResponseEvidence:
        model, device = self.runtime.require_model(), self.runtime.device
        decoder, head = _get_decoder_model(model), _get_output_embedding_layer(model)
        modes = {name: module.training for name, module in model.named_modules()}
        versions = {name: value._version for name, value in model.named_parameters()}
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        draws = []
        calls = 0
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        try:
            model.eval()
            with torch.no_grad():
                for start in range(0, request.num_completions, self.batch_size):
                    width = min(self.batch_size, request.num_completions - start)
                    cache = None
                    output = None
                    logits = None
                    logprobs = None
                    tokens = torch.tensor([request.prompt_tokens] * width, dtype=torch.long, device=device)
                    states = [
                        _DrawState(
                            generator=torch.Generator(device=device).manual_seed(
                                draw_seed(request.request_seed, start + i)
                            ),
                            stop_token_ids=request.stop_token_ids,
                        )
                        for i in range(width)
                    ]
                    try:
                        for index in range(request.max_tokens):
                            length = len(request.prompt_tokens) + index
                            output = decoder(
                                input_ids=tokens,
                                attention_mask=torch.ones((width, length), dtype=torch.long, device=device),
                                past_key_values=cache,
                                use_cache=True,
                            )
                            calls += 1
                            cache = output.past_key_values
                            if cache is None or cache.get_seq_length() != length:
                                raise ValueError("The hybrid cache does not contain the exact preceding tokens")
                            logits = head(output.last_hidden_state[:, -1, :]).float()
                            logprobs = torch.log_softmax(logits, dim=-1)
                            next_tokens = [state.sample(logprobs[slot]) for slot, state in enumerate(states)]
                            output = logits = logprobs = None
                            if all(state.is_stopped for state in states):
                                break
                            tokens = torch.tensor(next_tokens, dtype=torch.long, device=device).unsqueeze(1)
                        for slot, state in enumerate(states):
                            draws.append(
                                CachedDrawEvidence(
                                    draw_index=start + slot,
                                    sub_batch_index=start // self.batch_size,
                                    seed=draw_seed(request.request_seed, start + slot),
                                    completion_tokens=state.tokens,
                                    sampled_logprobs=state.logprobs,
                                    finish_reason="stop" if state.is_stopped else "length",
                                    stop_reason=state.tokens[-1] if state.is_stopped else None,
                                )
                            )
                    finally:
                        del cache, output, logits, logprobs, tokens, states
            torch.cuda.synchronize(device)
        finally:
            for name, module in model.named_modules():
                module.training = modes[name]
            rng_unchanged = torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(
                cuda_rng, torch.cuda.get_rng_state(device)
            )
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, device)
            if not rng_unchanged or versions != {name: value._version for name, value in model.named_parameters()}:
                raise ValueError("Cached sampling changed the global RNG or live parameter versions")
        memory_after = self.observe_memory()
        return CachedResponseEvidence(
            runtime_receipt=self.runtime.receipt,
            parameter_sha256=request.parameter_sha256,
            draws=draws,
            model_forward_calls=calls,
            synchronized_seconds=time.perf_counter() - started,
            parameter_identity_seconds=identity_seconds,
            memory_before=memory_before,
            memory_after=memory_after,
        )
