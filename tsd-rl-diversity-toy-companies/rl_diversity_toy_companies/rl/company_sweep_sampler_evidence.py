"""Parse the retained July sampler evidence, without running a model."""

# Runtime replay/configuration imports are deferred until admission is initialized.
# pyright: reportImportCycles=false

import ast
import hashlib
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml
from pydantic import Field, JsonValue, TypeAdapter

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.constants import ALL_COMPANIES
from rl_diversity_toy_companies.paths import PACKAGE_DIR, RECORDED_PACKAGE_PATH
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    CheckpointCustody,
    CheckpointInventory,
    FileReceipt,
    RequestPayload,
)
from rl_diversity_toy_companies.rl.company_sweep_cached_sampler import (
    CachedDrawEvidence,
    CachedRequestEvidence,
    CachedResponseEvidence,
    CachedRuntimeReceipt,
    draw_seed,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    SweepRecord,
    SweepRow,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_prefix import (
    PrefixRequestSaved,
    PrefixSelectionPlan,
)
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    FrozenQualificationControls,
)
from rl_diversity_toy_companies.rl.company_sweep_runtime import (
    configuration_digest,
    isolated_request_seed,
    request_identity,
)
from rl_diversity_toy_companies.rl.company_sweep_sampler_capture import (
    CachedSamplerPreflight,
    SamplerWireExchange,
)
from rl_diversity_toy_companies.rl.eval import build_eval_request
from rl_diversity_toy_companies.rl.rollouts import (
    RolloutBatchResult,
    RolloutConfig,
    _trim_completion_tokens,
    _VLLMCompletionChoice,
    _VLLMCompletionResponse,
)
from rl_diversity_toy_companies.rl.utils import sha256_file

if TYPE_CHECKING:
    from rl_diversity_toy_companies.rl.company_sweep_provenance import CampaignBindings
    from rl_diversity_toy_companies.rl.train import RLTrainConfig

Role = Literal["train", "full_readout", "prefix"]

StructuralCheckName = Literal[
    "effective_text_config_and_layer_topology",
    "attention_and_gates",
    "rotary_positions",
    "gdn_state_update_and_layout",
    "norms_mlp_and_residuals",
    "embeddings_and_head_ties",
    "adapter_target_mapping_and_scaling",
    "tokenizer_prompt_and_stops",
]
STRUCTURAL_CHECK_NAMES: set[StructuralCheckName] = {
    "effective_text_config_and_layer_topology",
    "attention_and_gates",
    "rotary_positions",
    "gdn_state_update_and_layout",
    "norms_mlp_and_residuals",
    "embeddings_and_head_ties",
    "adapter_target_mapping_and_scaling",
    "tokenizer_prompt_and_stops",
}


class SamplerStructuralCheck(SweepRecord):
    name: StructuralCheckName
    status: Literal["passed", "unresolved", "failed"]
    evidence: list[FileReceipt] = Field(min_length=1)
    reason: str = Field(min_length=1)


class SamplerStructuralEvidence(SweepRecord):
    schema_version: Literal["company_sweep_sampler_structure_v1"]
    status: Literal["passed", "unresolved", "failed"]
    scope: Literal["same_mathematical_text_architecture_not_probability_equality"]
    source_sha256: str
    input_manifest_sha256: str
    environment_sha256: str
    policy_sha256: str
    source_files: list[FileReceipt] = Field(min_length=1)
    checks: list[SamplerStructuralCheck] = Field(min_length=1)
    numerical_differences: list[str] = Field(min_length=1)


class SamplerStructuralReview(SweepRecord):
    schema_version: Literal["company_sweep_sampler_structure_review_v1"]
    structural_evidence: FileReceipt
    status: Literal["passed", "unresolved", "failed"]
    reviewer: str = Field(min_length=1)
    scope: Literal["independent_source_and_identity_review_not_probability_equality"]


def verify_sampler_structure(
    evidence_receipt: FileReceipt,
    review_receipt: FileReceipt,
    *,
    source_sha256: str,
    input_manifest_sha256: str,
    environment_sha256: str,
    policy_sha256: str,
) -> SamplerStructuralEvidence:
    evidence = SamplerStructuralEvidence.model_validate(load_yaml(verified_evidence_path(evidence_receipt)))
    review = SamplerStructuralReview.model_validate(load_yaml(verified_evidence_path(review_receipt)))
    if (
        evidence.source_sha256 != source_sha256
        or evidence.input_manifest_sha256 != input_manifest_sha256
        or evidence.environment_sha256 != environment_sha256
        or evidence.policy_sha256 != policy_sha256
        or review.structural_evidence != evidence_receipt
    ):
        raise ValueError("Structural sampler evidence/review belongs to different source, inputs, runtime or policy")
    if evidence.status != "passed" or review.status != "passed":
        raise ValueError("Mixed-engine measurements require accepted structure and independent review")
    if (
        len(evidence.checks) != len(STRUCTURAL_CHECK_NAMES)
        or {check.name for check in evidence.checks} != STRUCTURAL_CHECK_NAMES
    ):
        raise ValueError("Structural sampler evidence omits or repeats a required architecture check")
    sources = {receipt.path: receipt for receipt in evidence.source_files}
    if len(sources) != len(evidence.source_files):
        raise ValueError("Structural sampler evidence repeats a captured source path")
    for receipt in evidence.source_files:
        verified_evidence_path(receipt)
    for check in evidence.checks:
        if check.status != "passed":
            raise ValueError(f"Structural sampler check remains {check.status}: {check.name}")
        if any(receipt.path not in sources or receipt != sources[receipt.path] for receipt in check.evidence):
            raise ValueError("Structural check cites evidence outside its captured source manifest")
    return evidence


# Source receipts from the inspected v3 preflight and original campaign bindings.
# The keys are suffixes of the paths recorded in those receipts. The `PACKAGE/…` ones are under the
# stand-in for the package's path of that time (RECORDED_PACKAGE_PATH).
# Different request/conversion semantics require review, not a version-string fallback.
SUPPORTED_SAMPLER_SOURCES = {
    "sampler_settings_v2.py": "11ee307f8fe69b8999bc522ed74e4fe04d3d2ec85d7025190a95d82f9e620090",
    "vllm/entrypoints/openai/completion/protocol.py": "d529d72221c54beb3b2ddd54aa431b6bb6f9c7f0553db57768d8a1bf5f8d9b20",
    "vllm/config/model.py": "d712dc1e9856cfc839832745254957e3c135c8693310abd54670fde97a01de81",
    "vllm/sampling_params.py": "8512e73c45a6d2f8015f2ca8d94c9fc9a05ca390d6206e2b387ad6550e9b014a",
    "vllm/entrypoints/openai/cli_args.py": "095d24532102f71586197b2a2cd84701e00cfa35aa97f3a6121e6ec66eb752cf",
    "vllm/entrypoints/utils.py": "084072e74fb815a67f99e983e9472c2128e03ec8b630057e18c89c80cf3ef4f4",
    "vllm/v1/engine/input_processor.py": "6e0db9a48cde52857c257f70c5562fa907828a86ecf9b6c3137093e18f19dfd0",
    "vllm/renderers/base.py": "74d716ff06a0e5f480dbab51fd6c36246fc22f51178051810d5d3b0fe54653cb",
    "vllm/entrypoints/openai/completion/serving.py": "ffb08a4e5113ed2bf2f23b5389f4f01f1b3393a7b3a5028e26e4c91ce3831bc5",
    "PACKAGE/rl/rollouts.py": "b3efc4e0b4427c5b17d55fce4d799781c72e027e16b204f3d16c8de58acf6c94",
    "PACKAGE/sft/vllm_server.py": "1064d2a16be02cd98c20f8001dfc1af9e1c94320c1adc60397b96ecd73785860",
    "PACKAGE/rl/company_sweep_prefix.py": "494ab259982cc7b056f8b4675cb9b9aa059e0648cf549c90c75c5d50081f1c44",
    "PACKAGE/rl/company_sweep_runtime.py": "ce5052b25e418a198a167d554787304683b3cd3a910060a252addb1e96daf9a2",
}
SUPPORTED_SAMPLER_SOURCE_SETS = (
    SUPPORTED_SAMPLER_SOURCES,
    {
        **SUPPORTED_SAMPLER_SOURCES,
        # Independent source review: tmp/reviewer_sampler_capture_source_v1.json.
        "PACKAGE/rl/rollouts.py": "875f6e14160dc1ea58f62af5c125c544b79929cd4cce4be1ae2b3528fa85f511",
        "PACKAGE/rl/company_sweep_runtime.py": "251ce5c6c52b47b12677f956e29bbeb8eb144863b9ec7a88d657456746d7936f",
        "PACKAGE/rl/company_sweep_prefix.py": "6113f0f035579d25fcb7cea793280c823e949fece1915406a719f5ca4db21dbd",
    },
    {
        **SUPPORTED_SAMPLER_SOURCES,
        "PACKAGE/rl/rollouts.py": "404aa01749c68845f9d6eb90055e115a1eefac94c3918155f4e17103429f7acb",
        "PACKAGE/rl/company_sweep_runtime.py": "23e05f7e1c1f28d6f14d3436a6653d9dacb422299b1b947b33172742a3802f3c",
        "PACKAGE/rl/company_sweep_prefix.py": "ce3bbd252f75f20b2e21ff178dda0f20cfdec8785979701fa42bdc09284126fb",
    },
)


def validate_sampler_source_fingerprints(observed: dict[str, str]) -> None:
    if not any(observed == supported for supported in SUPPORTED_SAMPLER_SOURCE_SETS):
        raise ValueError(
            "Unsupported sampler source semantics: fingerprints must form one coherent reviewed source set"
        )


class SamplerEvidenceInputs(SweepRecord):
    configuration: FileReceipt
    campaign_bindings: FileReceipt
    environment: FileReceipt
    checkpoint_custody: FileReceipt
    preflight: FileReceipt
    generation_config: FileReceipt
    tokenizer_config: FileReceipt
    tokenizer_equivalence: FileReceipt
    live_server: FileReceipt | None
    server_stdout: FileReceipt | None
    train_rollouts: FileReceipt | None
    full_readout_rollouts: FileReceipt
    prefix_selection: FileReceipt
    prefix_requests: list[FileReceipt]
    wire_exchanges: list[FileReceipt] = Field(default_factory=list)
    training_replay: FileReceipt | None = Field(default=None, exclude_if=lambda value: value is None)


class EffectiveSamplingSettings(SweepRecord):
    role: Role
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    frequency_penalty: float
    repetition_penalty: float
    logprobs_mode: str
    has_custom_logits_processors: bool
    has_token_restrictions: bool
    stopping_and_token_masks_verified: bool


class ReconstructedSamplerRequest(SweepRecord):
    role: Role
    request_id: str
    payload: dict[str, JsonValue]
    provenance: Literal["source_reconstructed", "wire_captured", "local_captured"]


class SamplerStoppingAudit(SweepRecord):
    role: Role
    retained_row_count: int
    scope: Literal["all_retained_role_rows", "selected_prefix_gradient_rows"]
    requests: list[ReconstructedSamplerRequest]
    verdict_counts: dict[str, int]
    unresolved_rows: dict[str, str]
    native_objective_omitted_stop_row_ids: list[str]


class SamplerSettingsEvidence(SweepRecord):
    state: SweepState
    environment_sha256: str
    input_manifest_sha256: str
    inputs: SamplerEvidenceInputs
    settings: list[EffectiveSamplingSettings]
    stopping_audits: list[SamplerStoppingAudit]
    unresolved: list[str]
    status: Literal["passed", "unresolved"]
    training_replay_proof_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)


class PreflightRequest(SweepRecord):
    role: Role
    retained_prompt_source: FileReceipt
    company: str
    problem_id: str
    payload: dict[str, JsonValue]
    request_defaults_applied: dict[str, JsonValue]
    sampling_params: dict[str, JsonValue]


class SamplerPreflight(SweepRecord):
    drafted_by: str
    scope: str
    source: list[FileReceipt]
    vllm_version: str
    launch_sampling_defaults: dict[str, JsonValue]
    generation_config_fields: dict[str, JsonValue]
    model_default_sampling_params: dict[str, JsonValue]
    requests: list[PreflightRequest]
    unresolved: list[str]


class ServerLog(SweepRecord):
    path: str
    sha256: str
    scope: str


class LiveSamplerServer(SweepRecord):
    observed_at_utc: str
    helper_sha256: str
    pid: int
    process_created: float
    executable: str
    arguments: list[str]
    configuration: dict[str, JsonValue]
    configuration_sha256: str
    registered_models: dict[str, JsonValue] | None
    adapters: list[FileReceipt]
    logs: list[ServerLog]
    scope: str


class SamplerStopTokens(SweepRecord):
    eos: int
    pad: int
    stopping: list[int]


class ParsedSamplerExchange(SweepRecord):
    request_seed: int
    exchange: SamplerWireExchange
    response: _VLLMCompletionResponse | CachedResponseEvidence


def verified_evidence_path(receipt: FileReceipt) -> Path:
    path = Path(receipt.path)
    if path.stat().st_size != receipt.size_bytes or sha256_file(path) != receipt.sha256:
        raise ValueError(f"Sampler evidence bytes changed: {path}")
    return path


def _json_payload(receipt: FileReceipt) -> RequestPayload:
    return RequestPayload.model_validate_json(verified_evidence_path(receipt).read_bytes())


def _mapping(value: JsonValue) -> dict[str, JsonValue]:
    return TypeAdapter(dict[str, JsonValue]).validate_python(value)


def _digest_json(value: JsonValue) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _rollout_config(config: "RLTrainConfig", role: Role) -> RolloutConfig:
    return RolloutConfig(
        group_size=config.readout_group_size if role == "full_readout" else config.group_size,
        max_total_tokens=config.max_total_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        correctness_weight=config.correctness_weight,
        style_weight=config.style_weight,
        format_coef=config.format_coef,
        max_concurrent_grading_tasks=config.max_concurrent_grading_tasks,
    )


def _request_payload(
    *, config: "RLTrainConfig", state: SweepState, prompt: list[int], count: int, seed: int, role: Role
) -> dict[str, JsonValue]:
    options = config.company_sweep
    if options is None:
        raise ValueError("Sampler evidence requires a company-sweep configuration")
    remaining = config.max_total_tokens - len(prompt)
    maximum = options.prefix_window_tokens if role == "prefix" else remaining
    if not 0 < maximum <= remaining:
        raise ValueError("Reconstructed sampler request exceeds its context budget")
    if options.sampler_backend == "transformers_cached_fp32_v1":
        return {
            "backend": options.sampler_backend,
            "parameter_sha256": state.parameter_sha256,
            "prompt_tokens": list(prompt),
            "num_completions": count,
            "max_tokens": maximum,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "do_sample": True,
            "request_seed": seed,
            "batch_size": options.sampler_batch_size,
            "maximum_prompt_tokens": options.sampler_maximum_prompt_tokens,
            "source_tensor_reservation_bytes": options.sampler_source_tensor_reservation_bytes,
            "maximum_cuda_allocated_bytes": options.sampler_maximum_cuda_allocated_bytes,
            "maximum_process_current_rss_bytes": options.sampler_maximum_process_current_rss_bytes,
            "prefix_tokens": maximum if role == "prefix" else None,
            "retain_prefix_logprobs": role == "prefix"
            and (options.mode == "qualification" or options.requires_measurement_completion),
        }
    return {
        "model": f"rl_step_{state.step:06d}",
        "prompt": list(prompt),
        "n": count,
        "max_tokens": maximum,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "return_token_ids": True,
        "logprobs": 1,
        "seed": seed,
    }


def _verify_bindings(
    inputs: SamplerEvidenceInputs,
    state: SweepState,
    config: "RLTrainConfig",
    preflight: SamplerPreflight | CachedSamplerPreflight,
    *,
    original_training_source_root: Path | None = None,
) -> "CampaignBindings":
    # Configuration imports admission; defer these imports until its module is initialized.
    from rl_diversity_toy_companies.rl.company_sweep_config import InputManifest
    from rl_diversity_toy_companies.rl.company_sweep_provenance import CampaignBindings

    bindings = CampaignBindings.model_validate_json(verified_evidence_path(inputs.campaign_bindings).read_bytes())
    if config.company_sweep != bindings.options or configuration_digest(config) != state.configuration_sha256:
        raise ValueError("Sampler configuration differs from retained state or campaign bindings")
    if bindings.options.source_sha256 != state.source_sha256:
        raise ValueError("Sampler state was sampled by a different source")
    documents = {document.source_path: document for document in bindings.documents}
    if len(documents) != len(bindings.documents):
        raise ValueError("Sampler campaign repeats a document identity")
    for document in bindings.documents:
        if hashlib.sha256(document.text.encode()).hexdigest() != document.source_sha256:
            raise ValueError("Bound campaign document text changed")
    manifest_document = documents[str(bindings.options.input_manifest)]
    if (
        manifest_document.source_sha256 != bindings.options.input_manifest_sha256
        or InputManifest.model_validate(yaml.safe_load(manifest_document.text)) != bindings.input_manifest
    ):
        raise ValueError("Sampler input manifest differs from its bound document")
    sources = {item.path: item for item in bindings.input_manifest.files}
    if len(sources) != len(bindings.input_manifest.files):
        raise ValueError("Sampler input manifest repeats a path")
    preflight_sources = {Path(item.path): item for item in preflight.source}
    if len(preflight_sources) != len(preflight.source):
        raise ValueError("Sampler preflight repeats a source identity")
    rollout_suffix = (RECORDED_PACKAGE_PATH / "rl/rollouts.py").as_posix()
    rollout_sources = [path for path in preflight_sources if str(path).endswith(rollout_suffix)]
    if len(rollout_sources) != 1:
        raise ValueError("Sampler preflight must bind its request-construction source")
    logical_root = Path(str(rollout_sources[0]).removesuffix(rollout_suffix))
    relative_manifest = InputManifest(
        files=[
            item.model_copy(update={"path": item.path.relative_to(logical_root)})
            for item in sorted(bindings.input_manifest.files, key=lambda item: str(item.path))
            if item.role == "source"
        ]
    )
    if record_digest(relative_manifest) != state.source_sha256:
        raise ValueError("Sampler executable source manifest digest differs")
    cached = isinstance(preflight, CachedSamplerPreflight)
    if original_training_source_root is not None:
        if (
            not cached
            or state.phase != "pre_update"
            or state.step != 0
            or not original_training_source_root.is_absolute()
        ):
            raise ValueError("An original source root is restricted to initial cached training replay")
        for entry in bindings.input_manifest.files:
            if entry.role == "source":
                original = original_training_source_root / entry.path.relative_to(logical_root)
                verified_evidence_path(
                    FileReceipt(path=str(original), sha256=entry.sha256, size_bytes=entry.size_bytes)
                )
    required_sources = (
        [
            "rl/company_sweep_cached_sampler.py",
            "rl/rollouts.py",
            "rl/company_sweep_runtime.py",
            "rl/company_sweep_prefix.py",
            "rl/train.py",
            "rl/grpo.py",
            "rl/company_sweep_sampler_evidence.py",
            "rl/company_sweep_sampler_capture.py",
        ]
        if cached
        else list(SUPPORTED_SAMPLER_SOURCES)
    )
    observed_fingerprints = {}
    for suffix in required_sources:
        candidates = [item for path, item in preflight_sources.items() if str(path).endswith(suffix)]
        if suffix.endswith(("company_sweep_runtime.py", "company_sweep_prefix.py")):
            candidates = [
                FileReceipt(path=str(item.path), sha256=item.sha256, size_bytes=item.size_bytes)
                for item in bindings.input_manifest.files
                if str(item.path).endswith(suffix)
            ]
        if len(candidates) != 1:
            raise ValueError(f"Unsupported sampler source semantics: {suffix}")
        observed_fingerprints[suffix] = candidates[0].sha256
        if cached:
            source_root = (
                PACKAGE_DIR
                if original_training_source_root is None
                else original_training_source_root / RECORDED_PACKAGE_PATH
            )
            current = source_root / suffix
            if sha256_file(current) != candidates[0].sha256:
                raise ValueError("Cached sampler source differs from the integrated evidence parser")
    if not cached:
        validate_sampler_source_fingerprints(observed_fingerprints)
    # "sft/vllm_server.py" is where the receipts recorded the server module, which is vllm/vllm_server.py today.
    for suffix in required_sources if cached else ["rl/rollouts.py", "sft/vllm_server.py"]:
        source = next(item for path, item in preflight_sources.items() if str(path).endswith(suffix))
        bound = sources[Path(source.path)]
        if bound.sha256 != source.sha256 or bound.size_bytes != source.size_bytes:
            raise ValueError("Preflight application source differs from the sampled source")
    config_sources = [item for item in preflight.source if item.sha256 == inputs.configuration.sha256]
    if len(config_sources) != 1 or config_sources[0].size_bytes != inputs.configuration.size_bytes:
        raise ValueError("Preflight configuration bytes differ")
    if config.vllm_tokenizer_path is None:
        raise ValueError("Sampler qualification requires an explicit selected tokenizer")
    for path in (
        Path(config.checkpoint_path) / "generation_config.json",
        Path(config.vllm_tokenizer_path) / "tokenizer_config.json",
    ):
        bound, observed = sources[path], preflight_sources[path]
        if bound.sha256 != observed.sha256 or bound.size_bytes != observed.size_bytes:
            raise ValueError("Preflight generation/tokenizer inputs differ from the manifest")
        local = inputs.generation_config if path.name == "generation_config.json" else inputs.tokenizer_config
        verified_evidence_path(local)
        if local.sha256 != observed.sha256 or local.size_bytes != observed.size_bytes:
            raise ValueError("Actual generation/tokenizer metadata differs from the preflight")
    custody = CheckpointCustody.model_validate_json(verified_evidence_path(inputs.checkpoint_custody).read_bytes())
    portable = CheckpointInventory(
        files=[
            item.model_copy(update={"path": Path(item.path).relative_to(custody.checkpoint_root).as_posix()})
            for item in sorted(custody.checkpoint_files, key=lambda item: item.path)
        ]
    )
    if custody.state != state or record_digest(portable) != state.checkpoint_sha256:
        raise ValueError("Sampler checkpoint custody differs from the sampled state")
    return bindings


def _effective_settings(
    preflight: SamplerPreflight | CachedSamplerPreflight, config: "RLTrainConfig", role: Role
) -> EffectiveSamplingSettings:
    if isinstance(preflight, CachedSamplerPreflight):
        if config.temperature != 1 or config.top_p != 1:
            raise ValueError("Cached sampling requires the approved unrestricted temperature-one law")
        return EffectiveSamplingSettings(
            role=role,
            temperature=1,
            top_p=1,
            top_k=0,
            min_p=0,
            presence_penalty=0,
            frequency_penalty=0,
            repetition_penalty=1,
            logprobs_mode="raw_logprobs",
            has_custom_logits_processors=False,
            has_token_restrictions=False,
            stopping_and_token_masks_verified=False,
        )
    if preflight.vllm_version != "0.19.1" or preflight.model_default_sampling_params != {}:
        raise ValueError("Unsupported vLLM sampler defaults")
    launch = preflight.launch_sampling_defaults
    if launch != {
        "generation_config": "auto",
        "override_generation_config": {},
        "logprobs_mode": "raw_logprobs",
        "max_logprobs": 20,
        "logits_processors": None,
    }:
        raise ValueError("Unsupported effective server sampling defaults")
    requests = [request for request in preflight.requests if request.role == role]
    if len(requests) != 1:
        raise ValueError("Preflight must cover each sampler role exactly once")
    request = requests[0]
    parameters, defaults = request.sampling_params, request.request_defaults_applied
    prompt = TypeAdapter(list[int]).validate_python(request.payload["prompt"])
    options = config.company_sweep
    if options is None:
        raise ValueError("Sampler preflight requires company-sweep settings")
    expected_count = config.group_size if role == "train" else config.readout_group_size
    expected_maximum = config.max_total_tokens - len(prompt)
    if role == "prefix":
        expected_count = min(options.prefix_request_batch_size, options.prefix_samples_per_prompt)
        expected_maximum = options.prefix_window_tokens
    expected = {
        "model": f"rl_step_{options.qualification_start_step:06d}",
        "prompt": prompt,
        "n": expected_count,
        "max_tokens": expected_maximum,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "return_token_ids": True,
        "logprobs": 1,
    }
    if request.payload != expected or any(defaults[name] != value for name, value in expected.items()):
        raise ValueError("Source-backed preflight request differs from the selected configuration")
    for name in ("n", "max_tokens", "temperature", "top_p", "logprobs"):
        if parameters[name] != expected[name]:
            raise ValueError(f"Installed request conversion changed {name}")
    for name, expected_value in {
        "use_beam_search": False,
        "stop": [],
        "stop_token_ids": [],
        "ignore_eos": False,
        "min_tokens": 0,
        "truncate_prompt_tokens": None,
        "allowed_token_ids": None,
        "response_format": None,
        "structured_outputs": None,
        "logit_bias": None,
        "vllm_xargs": None,
        "repetition_detection": None,
    }.items():
        if defaults[name] != expected_value:
            raise ValueError(f"Unsupported request support/stopping field: {name}")
    for name, expected_value in {
        "seed": None,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "stop": [],
        "ignore_eos": False,
        "min_tokens": 0,
        "structured_outputs": None,
        "logit_bias": None,
        "allowed_token_ids": None,
        "extra_args": None,
        "bad_words": [],
        "_bad_words_token_ids": None,
        "thinking_token_budget": None,
        "repetition_detection": None,
    }.items():
        if parameters[name] != expected_value:
            raise ValueError(f"Unsupported effective sampler law: {name}")
    if config.temperature != 1 or config.top_p != 1:
        raise ValueError("Selected sampler law differs from the differentiated model law")
    return EffectiveSamplingSettings(
        role=role,
        temperature=TypeAdapter(float).validate_python(parameters["temperature"]),
        top_p=TypeAdapter(float).validate_python(parameters["top_p"]),
        top_k=TypeAdapter(int).validate_python(parameters["top_k"]),
        min_p=TypeAdapter(float).validate_python(parameters["min_p"]),
        presence_penalty=TypeAdapter(float).validate_python(parameters["presence_penalty"]),
        frequency_penalty=TypeAdapter(float).validate_python(parameters["frequency_penalty"]),
        repetition_penalty=TypeAdapter(float).validate_python(parameters["repetition_penalty"]),
        logprobs_mode=TypeAdapter(str).validate_python(launch["logprobs_mode"]),
        has_custom_logits_processors=False,
        has_token_restrictions=False,
        stopping_and_token_masks_verified=False,
    )


def _stop_tokens(
    inputs: SamplerEvidenceInputs, preflight: SamplerPreflight | CachedSamplerPreflight, bindings: "CampaignBindings"
) -> SamplerStopTokens:
    equivalence = load_yaml(verified_evidence_path(inputs.tokenizer_equivalence))
    selected = _mapping(equivalence["selected"])
    sources = {str(item.path): item for item in bindings.input_manifest.files}
    files = TypeAdapter(list[FileReceipt]).validate_python(selected["files"])
    for file in files:
        expected = sources[file.path]
        if file.sha256 != expected.sha256 or file.size_bytes != expected.size_bytes:
            raise ValueError("Observed tokenizer identity differs from the selected manifest")
    tokenizer = load_yaml(verified_evidence_path(inputs.tokenizer_config))
    decoder = _mapping(tokenizer["added_tokens_decoder"])
    special_ids = {
        name: [int(index) for index, token in decoder.items() if _mapping(token)["content"] == tokenizer[name]]
        for name in ("eos_token", "pad_token")
    }
    if any(len(values) != 1 for values in special_ids.values()):
        raise ValueError("Tokenizer stopping symbols do not identify unique actual added tokens")
    eos, pad = special_ids["eos_token"][0], special_ids["pad_token"][0]
    if selected["eos_token_id"] != eos or selected["pad_token_id"] != pad:
        raise ValueError("Observed tokenizer IDs differ from actual tokenizer metadata")
    generation = load_yaml(verified_evidence_path(inputs.generation_config))
    if generation != preflight.generation_config_fields:
        raise ValueError("Parsed generation settings differ from the actual selected metadata")
    if set(generation) != {"use_cache", "eos_token_id", "_from_model_config", "transformers_version"}:
        raise ValueError("Uninspected generation configuration fields")
    generation_eos = TypeAdapter(int).validate_python(generation["eos_token_id"])
    stopping = sorted({generation_eos, eos})
    if isinstance(preflight, CachedSamplerPreflight):
        return SamplerStopTokens(eos=eos, pad=pad, stopping=stopping)
    for request in preflight.requests:
        parameters = request.sampling_params
        if (
            parameters["_eos_token_id"] != eos
            or parameters["stop_token_ids"] != ([generation_eos] if generation_eos != eos else [])
            or sorted(TypeAdapter(list[int]).validate_python(parameters["_all_stop_token_ids"])) != stopping
        ):
            raise ValueError("Installed stopping-token conversion disagrees with model/tokenizer metadata")
    return SamplerStopTokens(eos=eos, pad=pad, stopping=stopping)


def _verify_live_server(
    inputs: SamplerEvidenceInputs, *, config: "RLTrainConfig", state: SweepState, preflight: SamplerPreflight
) -> list[str]:
    if inputs.live_server is None or inputs.server_stdout is None:
        return ["Missing actual live server snapshot or its stdout"]
    server = LiveSamplerServer.model_validate(load_yaml(verified_evidence_path(inputs.live_server)))
    stdout = verified_evidence_path(inputs.server_stdout)
    matching_logs = [entry for entry in server.logs if Path(entry.path).name == stdout.name]
    if len(matching_logs) != 1 or matching_logs[0].sha256 != inputs.server_stdout.sha256:
        raise ValueError("Live server stdout differs from its snapshot")
    # The recorded path of the server module, from before the package moved.
    wrapper = next(item for item in preflight.source if item.path.endswith("PACKAGE/sft/vllm_server.py"))
    expected_arguments = [
        server.arguments[0],
        wrapper.path,
        "--model",
        str(config.checkpoint_path),
        "--port",
        str(config.vllm_port),
        "--host",
        config.vllm_host,
        "--max-lora-rank",
        str(config.lora_rank),
        "--max-model-len",
        str(config.max_total_tokens),
        "--gpu-memory-utilization",
        str(config.vllm_gpu_memory_utilization),
        "--tokenizer-path",
        str(config.vllm_tokenizer_path),
        "--language-model-only",
        "--reasoning-parser",
        config.vllm_reasoning_parser,
        "--gdn-prefill-backend",
        config.vllm_gdn_prefill_backend,
        "--enable-lora",
    ]
    if server.arguments != expected_arguments:
        raise ValueError("Live sampler wrapper argv differs or contains uninspected flags")
    expected_configuration = {
        "model_path": str(config.checkpoint_path),
        "tokenizer_path": str(config.vllm_tokenizer_path),
        "enable_lora": True,
        "max_lora_rank": config.lora_rank,
        "max_model_len": config.max_total_tokens,
        "gpu_memory_utilization": str(config.vllm_gpu_memory_utilization),
        "language_model_only": config.vllm_language_model_only,
        "reasoning_parser": config.vllm_reasoning_parser,
        "gdn_prefill_backend": config.vllm_gdn_prefill_backend,
        "enable_auto_tool_choice": config.vllm_enable_auto_tool_choice,
        "tool_call_parser": config.vllm_tool_call_parser or "",
        "lora_modules": "",
    }
    if any(server.configuration[name] != value for name, value in expected_configuration.items()):
        raise ValueError("Live sampler configuration differs from the selected configuration")
    if set(server.configuration) != {
        *expected_configuration,
        "system_start_date",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
    }:
        raise ValueError("Uninspected live sampler configuration fields")
    text = stdout.read_text()
    lines = [
        line.split("non-default args: ", 1)[1]
        for line in text.splitlines()
        if line.startswith(f"(APIServer pid={server.pid})") and "non-default args: " in line
    ]
    if len(lines) != 1 or f"version {preflight.vllm_version}" not in text:
        raise ValueError("Live sampler process/version evidence is incomplete or ambiguous")
    arguments = TypeAdapter(dict[str, JsonValue]).validate_python(ast.literal_eval(lines[0]))
    expected_engine = {
        "default_chat_template_kwargs": {"enable_thinking": True},
        "host": config.vllm_host,
        "api_key": ["<redacted>"],
        "model": str(config.checkpoint_path),
        "tokenizer": str(config.vllm_tokenizer_path),
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "max_model_len": config.max_total_tokens,
        "served_model_name": ["base_model"],
        "reasoning_parser": config.vllm_reasoning_parser,
        "gpu_memory_utilization": config.vllm_gpu_memory_utilization,
        "language_model_only": True,
        "enable_lora": True,
        "max_lora_rank": config.lora_rank,
        "gdn_prefill_backend": config.vllm_gdn_prefill_backend,
    }
    if arguments != expected_engine:
        raise ValueError("Live vLLM arguments contain different or uninspected sampler settings")
    if server.registered_models is None:
        return ["Live snapshot has no registered base/adapter response"]
    models = TypeAdapter(list[dict[str, JsonValue]]).validate_python(server.registered_models["data"])
    base = [item for item in models if item["id"] == "base_model"]
    adapter_name = f"rl_step_{state.step:06d}"
    adapter_root = config.run_dir / "vllm_adapters" / adapter_name
    adapters = [item for item in models if item["id"] == adapter_name]
    if (
        len(base) != 1
        or base[0]["root"] != str(config.checkpoint_path)
        or len(adapters) != 1
        or adapters[0]["root"] != str(adapter_root)
        or adapters[0]["parent"] != "base_model"
    ):
        raise ValueError("Live registered model/adapter does not match the sampled state")
    load_message = f"Loaded new LoRA adapter: name '{adapter_name}', path '{adapter_root}'"
    if not any(line.startswith(f"(APIServer pid={server.pid})") and load_message in line for line in text.splitlines()):
        return ["Registered adapter lacks a matching actual server load record"]
    custody = CheckpointCustody.model_validate_json(verified_evidence_path(inputs.checkpoint_custody).read_bytes())
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        observed = [item for item in server.adapters if Path(item.path) == adapter_root / name]
        retained = [item for item in custody.checkpoint_files if Path(item.path).name == name]
        if (
            len(observed) != 1
            or len(retained) != 1
            or observed[0].sha256 != retained[0].sha256
            or observed[0].size_bytes != retained[0].size_bytes
        ):
            raise ValueError("Live adapter bytes differ from checkpoint custody")
    return []


def sampler_stop_verdict(
    *,
    tokens: list[int],
    scores: list[float] | None,
    finish: str | None,
    stop: int | str | None,
    maximum: int,
    stopping: SamplerStopTokens,
    role: Role,
) -> str:
    if len(tokens) > maximum:
        return "unresolved_completion_exceeds_request_budget"
    if scores is None or len(scores) != len(tokens):
        return "unresolved_missing_token_scores"
    if not tokens or (
        tokens != _trim_completion_tokens(tokens, {stopping.eos}, stopping.pad)
        if role == "train"
        else any(token in stopping.stopping for token in tokens[:-1])
    ):
        return "unresolved_retained_token_mask"
    if finish == "length" and len(tokens) == maximum and stop is None:
        return "length_budget_retained"
    if finish == "stop":
        if stop is None and tokens[-1] == stopping.eos:
            return "ordinary_eos_retained"
        if isinstance(stop, int) and stop in stopping.stopping:
            if tokens[-1] == stop:
                return "explicit_stop_token_retained"
            if stop == stopping.pad and tokens[-1] not in stopping.stopping:
                return "native_objective_omitted_stop" if role == "train" else "unresolved_omitted_stop_factor"
    if role == "prefix" and finish is None and stop is None and len(tokens) == maximum:
        return "prefix_window_retained_without_shortening"
    return "unresolved_stop_metadata_or_budget"


def _wire_requests(inputs: SamplerEvidenceInputs, state: SweepState) -> dict[str, ParsedSamplerExchange]:
    result = {}
    for receipt in inputs.wire_exchanges:
        saved = _json_payload(receipt)
        exchange = SamplerWireExchange.model_validate(saved.payload)
        key = f"{saved.role}/{saved.request_id}"
        if saved.state != state or saved.request_sha256 != record_digest(exchange) or key in result:
            raise ValueError("Repeated, changed or foreign-state sampler transport record")
        result[key] = ParsedSamplerExchange(
            request_seed=saved.request_seed,
            exchange=exchange,
            response=(
                CachedResponseEvidence.model_validate(exchange.response)
                if "backend" in exchange.request
                else _VLLMCompletionResponse.model_validate(exchange.response)
            ),
        )
    return result


def _verify_cached_wires(
    wires: dict[str, ParsedSamplerExchange],
    preflight: CachedSamplerPreflight,
    state: SweepState,
    stopping: SamplerStopTokens,
) -> None:
    if not wires:
        raise ValueError("Cached qualification requires original local request/response records")
    generation_eos = TypeAdapter(int).validate_python(preflight.generation_config_fields["eos_token_id"])
    for wire in wires.values():
        request = CachedRequestEvidence.model_validate(wire.exchange.request)
        response = wire.response
        if not isinstance(response, CachedResponseEvidence):
            raise ValueError("Cached qualification contains a foreign backend response")
        if (
            request.runtime_receipt != preflight.runtime
            or response.runtime_receipt != preflight.runtime
            or request.parameter_sha256 != state.parameter_sha256
            or response.parameter_sha256 != state.parameter_sha256
            or request.request_seed != wire.request_seed
            or request.stop_token_ids != stopping.stopping
            or request.tokenizer_eos_token_ids != [stopping.eos]
            or request.tokenizer_pad_token_id != stopping.pad
            or request.model_eos_token_ids != [generation_eos]
            or len(response.draws) != request.num_completions
        ):
            raise ValueError("Cached request/response changed its runtime, weights, stopping law or draw count")
        for index, draw in enumerate(response.draws):
            tokens = draw.completion_tokens
            if (
                draw.draw_index != index
                or draw.sub_batch_index != index // request.batch_size
                or draw.seed != draw_seed(request.request_seed, index)
                or not tokens
                or len(tokens) > request.max_tokens
                or len(draw.sampled_logprobs) != len(tokens)
                or any(token in stopping.stopping for token in tokens[:-1])
            ):
                raise ValueError("Cached draw changed order, seed, token budget or first-stop convention")
            if draw.finish_reason == "stop":
                if draw.stop_reason != tokens[-1] or tokens[-1] not in stopping.stopping:
                    raise ValueError("Cached draw omitted its sampled stopping token")
            elif draw.stop_reason is not None or len(tokens) != request.max_tokens or tokens[-1] in stopping.stopping:
                raise ValueError("Cached length termination differs from its authoritative request limit")
        calls = sum(
            max(len(draw.completion_tokens) for draw in response.draws[start : start + request.batch_size])
            for start in range(0, request.num_completions, request.batch_size)
        )
        if calls != response.model_forward_calls:
            raise ValueError("Cached forward count differs from its fixed-slot draw history")


def _reconstructed_request(
    *, role: Role, request_id: str, payload: dict[str, JsonValue], wires: dict[str, ParsedSamplerExchange]
) -> ReconstructedSamplerRequest:
    key = f"{role}/{request_id}"
    if "backend" in payload:
        saved = wires[key]
        if not isinstance(saved.response, CachedResponseEvidence):
            raise ValueError("Cached request has a foreign backend response")
        actual = CachedRequestEvidence.model_validate(saved.exchange.request)
        if any(actual.model_dump(mode="json")[name] != value for name, value in payload.items()):
            raise ValueError("Raw local request differs from its state-bound configuration")
        if actual.request_seed != saved.request_seed:
            raise ValueError("Raw local request changed its bound request seed")
        return ReconstructedSamplerRequest(
            role=role, request_id=request_id, payload=saved.exchange.request, provenance="local_captured"
        )
    if key in wires:
        saved = wires[key]
        if saved.exchange.request != payload or saved.request_seed != payload["seed"]:
            raise ValueError("Raw transport request differs from its source reconstruction")
    return ReconstructedSamplerRequest(
        role=role,
        request_id=request_id,
        payload=payload,
        provenance="wire_captured" if key in wires else "source_reconstructed",
    )


def _verify_raw_row(
    *,
    wire: ParsedSamplerExchange,
    local_index: int,
    tokens: list[int],
    scores: list[float] | None,
    stopping: SamplerStopTokens,
    uses_raw_tokens: bool,
) -> _VLLMCompletionChoice | CachedDrawEvidence:
    response = wire.response
    if isinstance(response, CachedResponseEvidence):
        request = CachedRequestEvidence.model_validate(wire.exchange.request)
        if len(response.draws) != request.num_completions:
            raise ValueError("Raw cached response does not cover its requested draws")
        draw = response.draws[local_index]
        retained = (
            draw.completion_tokens
            if uses_raw_tokens
            else _trim_completion_tokens(draw.completion_tokens, {stopping.eos}, stopping.pad)
        )
        if retained != tokens or draw.sampled_logprobs[: len(retained)] != scores:
            raise ValueError("Retained tokens/scores differ from the original cached draw")
        return draw
    if len(response.choices) != wire.exchange.request["n"]:
        raise ValueError("Raw sampler response does not cover its requested draws")
    choice = response.choices[local_index]
    if choice.token_ids is None or choice.logprobs is None or choice.logprobs.token_logprobs is None:
        raise ValueError("Raw qualification response omitted token IDs/scores")
    retained = (
        choice.token_ids if uses_raw_tokens else _trim_completion_tokens(choice.token_ids, {stopping.eos}, stopping.pad)
    )
    if (
        retained != tokens
        or len(choice.logprobs.token_logprobs) != len(choice.token_ids)
        or choice.logprobs.token_logprobs[: len(tokens)] != scores
    ):
        raise ValueError("Retained tokens/scores differ from the raw sampler response and declared mask")
    return choice


def _verify_control_row(
    row: SweepRow,
    *,
    request_id: str,
    seed: int,
    draw: int,
    company: str,
    problem_id: str,
    prompt: list[int],
    completion: list[int],
    scores: list[float] | None,
) -> None:
    if (
        row.request_id != request_id
        or row.request_seed != seed
        or row.draw_index != draw
        or row.company != company
        or row.problem_id != problem_id
        or row.prompt_tokens != prompt
        or row.completion_tokens != completion
        or row.sampled_logprobs != scores
    ):
        raise ValueError(f"Numerical control differs from retained sampler row: {row.row_id}")


def _audit_rollouts(
    *,
    saved: RequestPayload,
    batch: RolloutBatchResult,
    role: Literal["train", "full_readout"],
    state: SweepState,
    config: "RLTrainConfig",
    controls: list[SweepRow],
    stopping: SamplerStopTokens,
    wires: dict[str, ParsedSamplerExchange],
) -> SamplerStoppingAudit:
    rollout = _rollout_config(config, role)
    request_hash = _digest_json(
        {
            "problems": [group.problem.model_dump(mode="json") for group in batch.groups],
            "rollout": rollout.model_dump(mode="json"),
        }
    )
    if (
        saved.state != state
        or saved.role != role
        or saved.request_id != "graded_batch"
        or saved.request_seed != 0
        or saved.request_sha256 != request_hash
    ):
        raise ValueError("Retained role bank differs from the reconstructed native request")
    if role == "full_readout" and (
        len(batch.groups) != len(ALL_COMPANIES)
        or {group.problem.company for group in batch.groups} != set(ALL_COMPANIES)
    ):
        raise ValueError("Sampler audit requires the common all-company readout bank")
    if role == "train" and len(batch.groups) != config.batch_size:
        raise ValueError("Sampler audit requires the complete original training batch")
    by_id = {row.row_id: row for row in controls if row.role == role}
    found: set[str] = set()
    requests, unresolved, omitted, counts = [], {}, [], {}
    row_count = 0
    for index, group in enumerate(batch.groups):
        request_id = request_identity(build_eval_request(group.problem), index)
        seed = isolated_request_seed(state, role, request_id)
        if len(group.samples) != rollout.group_size or group.problem.id is None:
            raise ValueError("Sampler bank omits draws or original problem identity")
        payload = _request_payload(
            config=config,
            state=state,
            prompt=group.prompt_tokens,
            count=len(group.samples),
            seed=seed,
            role=role,
        )
        requests.append(_reconstructed_request(role=role, request_id=request_id, payload=payload, wires=wires))
        for draw, sample in enumerate(group.samples):
            row_count += 1
            row_id = f"{request_id}/draw_{draw:06d}"
            if sample.prompt_tokens != group.prompt_tokens or sample.company != group.problem.company:
                raise ValueError("Sampler draw changed its request prompt or company")
            tokens, scores = sample.completion_tokens, sample.sampled_logprobs
            measurement = sample.measurement_completion
            if config.company_sweep is not None and config.company_sweep.requires_measurement_completion:
                if measurement is None:
                    raise ValueError("Sampler bank omitted required complete measurement tokens")
            if measurement is not None:
                _verify_raw_row(
                    wire=wires[f"{role}/{request_id}"],
                    local_index=draw,
                    tokens=measurement.tokens,
                    scores=measurement.logprobs,
                    stopping=stopping,
                    uses_raw_tokens=True,
                )
                if (
                    _trim_completion_tokens(measurement.tokens, {stopping.eos}, stopping.pad) != tokens
                    or measurement.logprobs[: len(tokens)] != scores
                ):
                    raise ValueError("Native training view changed its original trimming convention")
                if role == "full_readout":
                    tokens, scores = measurement.tokens, measurement.logprobs
            if row_id in by_id:
                _verify_control_row(
                    by_id[row_id],
                    request_id=request_id,
                    seed=seed,
                    draw=draw,
                    company=group.problem.company,
                    problem_id=group.problem.id,
                    prompt=sample.prompt_tokens,
                    completion=tokens,
                    scores=scores,
                )
                found.add(row_id)
            wire_key = f"{role}/{request_id}"
            if wire_key in wires:
                raw = _verify_raw_row(
                    wire=wires[wire_key],
                    local_index=draw,
                    tokens=tokens,
                    scores=scores,
                    stopping=stopping,
                    uses_raw_tokens=role == "full_readout" and measurement is not None,
                )
                if raw.finish_reason != sample.finish_reason or raw.stop_reason != sample.stop_reason:
                    raise ValueError("Retained stop metadata changed from the transport response")
            verdict = sampler_stop_verdict(
                tokens=tokens,
                scores=scores,
                finish=sample.finish_reason,
                stop=sample.stop_reason,
                maximum=config.max_total_tokens - len(group.prompt_tokens),
                stopping=stopping,
                role=role,
            )
            counts[verdict] = counts[verdict] + 1 if verdict in counts else 1
            if verdict.startswith("unresolved_"):
                unresolved[row_id] = verdict
            if verdict == "native_objective_omitted_stop":
                omitted.append(row_id)
    if found != set(by_id):
        raise ValueError("Numerical controls are absent from the retained sampler bank")
    return SamplerStoppingAudit(
        role=role,
        retained_row_count=row_count,
        scope="all_retained_role_rows",
        requests=requests,
        verdict_counts=counts,
        unresolved_rows=unresolved,
        native_objective_omitted_stop_row_ids=omitted,
    )


def _audit_prefix(
    *,
    inputs: SamplerEvidenceInputs,
    state: SweepState,
    config: "RLTrainConfig",
    full: RolloutBatchResult,
    controls: list[SweepRow],
    stopping: SamplerStopTokens,
    wires: dict[str, ParsedSamplerExchange],
) -> SamplerStoppingAudit:
    options = config.company_sweep
    if options is None:
        raise ValueError("Prefix sampler audit requires its selected campaign options")
    selection = _json_payload(inputs.prefix_selection)
    plan = PrefixSelectionPlan.model_validate(selection.payload)
    plan_digest = record_digest(plan)
    stream = f"company_sweep/prefix_selection/{state.run_id}/{state.attempt_id}/{state.step}/{config.seed}"
    selection_rng = random.Random(stream)
    request_rng = random.Random(
        f"company_sweep/prefix_requests/{state.run_id}/{state.attempt_id}/{state.step}/{config.seed}"
    )
    expected_selection = {
        group.problem.company: sorted(
            selection_rng.sample(
                range(options.prefix_samples_per_prompt),
                options.prefix_differentiated_per_prompt,
            )
        )
        for group in full.groups
    }
    if (
        selection.state != state
        or plan.state != state
        or selection.role != "prefix"
        or selection.request_id != "selection"
        or selection.request_seed != config.seed
        or selection.request_sha256 != plan_digest
        or plan.stream != stream
        or plan.selected != expected_selection
        or plan.rollout_config != _rollout_config(config, "prefix")
        or plan.samples_per_prompt != options.prefix_samples_per_prompt
        or plan.differentiated_per_prompt != options.prefix_differentiated_per_prompt
        or plan.request_batch_size != options.prefix_request_batch_size
        or plan.window_tokens != options.prefix_window_tokens
        or not plan.retain_prefix_logprobs
        or plan.require_measurement_completion != options.requires_measurement_completion
        or plan.prompt_request_sha256
        != {group.problem.company: record_digest(build_eval_request(group.problem)) for group in full.groups}
    ):
        raise ValueError("Prefix selection differs from its original state, stream or configuration")
    records = [_json_payload(receipt) for receipt in inputs.prefix_requests]
    by_request = {record.request_id: record for record in records}
    if len(by_request) != len(records):
        raise ValueError("Prefix sampler audit repeats a retained request")
    by_id = {row.row_id: row for row in controls if row.role == "prefix"}
    found: set[str] = set()
    requests, unresolved, counts = [], {}, {}
    row_count = 0
    consumed: set[str] = set()
    for group in full.groups:
        company = group.problem.company
        for offset in range(0, plan.samples_per_prompt, plan.request_batch_size):
            request_id = f"prefix/{state.step}/{company}/{offset}"
            seed = request_rng.getrandbits(63)
            count = min(plan.request_batch_size, plan.samples_per_prompt - offset)
            saved = by_request[request_id]
            retained = PrefixRequestSaved.model_validate(saved.payload)
            draws = [draw for draw in plan.selected[company] if offset <= draw < offset + count]
            if (
                saved.state != state
                or saved.role != "prefix"
                or saved.request_seed != seed
                or saved.request_sha256 != plan_digest
                or retained.count != count
                or retained.positive_count > count
                or [row.draw_index for row in retained.selected_rows] != draws
                or retained.prompt_sha256 != hashlib.sha256(group.prompt_text.encode()).hexdigest()
            ):
                raise ValueError("Retained prefix request differs from its selection plan")
            consumed.add(request_id)
            payload = _request_payload(
                config=config,
                state=state,
                prompt=group.prompt_tokens,
                count=count,
                seed=seed,
                role="prefix",
            )
            requests.append(_reconstructed_request(role="prefix", request_id=request_id, payload=payload, wires=wires))
            for row in retained.selected_rows:
                if (
                    row.role != "prefix"
                    or row.row_id != f"prefix/{company}/{row.draw_index}"
                    or row.request_id != request_id
                    or row.request_seed != seed
                    or row.company != company
                    or row.problem_id != str(group.problem.id)
                    or row.prompt_tokens != group.prompt_tokens
                    or row.prompt_text != group.prompt_text
                    or row.sequence_index != row_count
                ):
                    raise ValueError("Retained prefix row differs from its original request")
                row_count += 1
                if row.row_id in by_id:
                    if row != by_id[row.row_id]:
                        raise ValueError("Numerical prefix control changed its retained row")
                    found.add(row.row_id)
                finish, stop = None, None
                wire_key = f"prefix/{request_id}"
                if wire_key in wires:
                    raw = _verify_raw_row(
                        wire=wires[wire_key],
                        local_index=row.draw_index - offset,
                        tokens=row.completion_tokens,
                        scores=row.sampled_logprobs,
                        stopping=stopping,
                        uses_raw_tokens=plan.require_measurement_completion,
                    )
                    finish, stop = raw.finish_reason, raw.stop_reason
                verdict = sampler_stop_verdict(
                    tokens=row.completion_tokens,
                    scores=row.sampled_logprobs,
                    finish=finish,
                    stop=stop,
                    maximum=plan.window_tokens,
                    stopping=stopping,
                    role="prefix",
                )
                counts[verdict] = counts[verdict] + 1 if verdict in counts else 1
                if verdict.startswith("unresolved_"):
                    unresolved[row.row_id] = verdict
    if consumed != set(by_request) or found != set(by_id):
        raise ValueError("Prefix controls or retained requests do not match the declared complete bank")
    return SamplerStoppingAudit(
        role="prefix",
        retained_row_count=row_count,
        scope="selected_prefix_gradient_rows",
        requests=requests,
        verdict_counts=counts,
        unresolved_rows=unresolved,
        native_objective_omitted_stop_row_ids=[],
    )


def parse_sampler_settings(
    inputs: SamplerEvidenceInputs, *, controls: FrozenQualificationControls
) -> SamplerSettingsEvidence:
    """Derive settings and mask evidence; numerical equality is a separate qualification."""
    # These modules depend on admission at import time.
    from rl_diversity_toy_companies.rl.company_sweep_provenance import EnvironmentSnapshot
    from rl_diversity_toy_companies.rl.company_sweep_training_replay import (
        training_replay_problems,
        verify_training_replay,
    )
    from rl_diversity_toy_companies.rl.train import RLTrainConfig

    config = RLTrainConfig.model_validate(load_yaml(verified_evidence_path(inputs.configuration)))
    cached = config.company_sweep is not None and config.company_sweep.sampler_backend == "transformers_cached_fp32_v1"
    preflight = (
        CachedSamplerPreflight.model_validate_json(verified_evidence_path(inputs.preflight).read_bytes())
        if cached
        else SamplerPreflight.model_validate_json(verified_evidence_path(inputs.preflight).read_bytes())
    )
    state = controls.state
    bindings = _verify_bindings(inputs, state, config, preflight)
    environment = EnvironmentSnapshot.model_validate_json(verified_evidence_path(inputs.environment).read_bytes())
    if isinstance(preflight, SamplerPreflight) and f"vllm=={preflight.vllm_version}" not in environment.packages:
        raise ValueError("Sampler runtime differs from the source-backed preflight")
    stopping = _stop_tokens(inputs, preflight, bindings)
    if isinstance(preflight, CachedSamplerPreflight):
        runtime = CachedRuntimeReceipt.model_validate_json(verified_evidence_path(preflight.runtime).read_bytes())
        settings = runtime.settings
        if inputs.live_server is not None or inputs.server_stdout is not None:
            raise ValueError("Cached sampling must bind local runtime evidence, not a vLLM server")
        if (
            f"torch=={runtime.torch_version}" not in environment.packages
            or runtime.torch_cuda_version != environment.torch_cuda
            or not runtime.promotion.exact_values_preserved
            or not runtime.promotion.parameter_objects_preserved
            or not settings.backend_flags.math
            or settings.backend_flags.flash
            or settings.backend_flags.memory_efficient
            or settings.backend_flags.cudnn
            or settings.backend_flags.overrideable
            or settings.cuda_matmul_allow_tf32
            or settings.float32_matmul_precision != "highest"
        ):
            raise ValueError("Cached runtime differs from the qualified exact-value FP32 path")
        for receipt in runtime.sources.values():
            verified_evidence_path(receipt)
        unresolved = []
    else:
        unresolved = _verify_live_server(inputs, config=config, state=state, preflight=preflight)
    rows = [*controls.score_rows, *([] if state.phase == "terminal" else controls.training_rows)]
    if len({(row.role, row.row_id) for row in rows}) != len(rows):
        raise ValueError("Sampler controls repeat a retained row")
    roles: list[Role] = ["full_readout", "prefix"] if state.phase == "terminal" else ["train", "full_readout", "prefix"]
    if {row.role for row in rows} != set(roles):
        raise ValueError("Sampler controls omit a required same-state role")
    wires = _wire_requests(inputs, state)
    if isinstance(preflight, CachedSamplerPreflight):
        _verify_cached_wires(wires, preflight, state, stopping)
    elif any(isinstance(wire.response, CachedResponseEvidence) for wire in wires.values()):
        raise ValueError("vLLM qualification contains a local cached response")
    full_saved = _json_payload(inputs.full_readout_rollouts)
    full = RolloutBatchResult.model_validate(full_saved.payload)
    audits = []
    replay_proof_sha256 = None
    replay_expected = (
        state.phase != "terminal"
        and config.company_sweep is not None
        and config.company_sweep.qualification_training_replay is not None
    )
    if (inputs.training_replay is not None) != replay_expected:
        raise ValueError("Sampler inputs must use exactly the training acquisition bound by configuration")
    if inputs.training_replay is not None:
        if (
            state.phase == "terminal"
            or inputs.train_rollouts is not None
            or not isinstance(preflight, CachedSamplerPreflight)
        ):
            raise ValueError("Training replay must bind only original training and fresh current-state readouts")
        if any(key.startswith("train/") for key in wires):
            raise ValueError("Training replay requires original TRAIN wires only inside its acquisition manifest")
        replay = verify_training_replay(
            inputs.training_replay,
            execution_config=config,
            execution_state=state,
            execution_runtime=preflight.runtime,
            execution_custody=inputs.checkpoint_custody,
            expected_problems=training_replay_problems(config),
        )
        replay_rows = replay.proof.training_row_sha256
        if any(record_digest(row) != replay_rows[row.row_id] for row in controls.training_rows):
            raise ValueError("Current numerical training controls differ from original acquisition rows")
        audits.append(replay.proof.stopping_audit)
        replay_proof_sha256 = record_digest(replay.proof)
    elif state.phase != "terminal":
        if inputs.train_rollouts is None:
            raise ValueError("Pre-update sampler evidence requires the actual training bank")
        saved = _json_payload(inputs.train_rollouts)
        audits.append(
            _audit_rollouts(
                saved=saved,
                batch=RolloutBatchResult.model_validate(saved.payload),
                role="train",
                state=state,
                config=config,
                controls=rows,
                stopping=stopping,
                wires=wires,
            )
        )
    elif inputs.train_rollouts is not None:
        raise ValueError("Terminal sampler parity must not reuse stale training scores")
    audits.append(
        _audit_rollouts(
            saved=full_saved,
            batch=full,
            role="full_readout",
            state=state,
            config=config,
            controls=rows,
            stopping=stopping,
            wires=wires,
        )
    )
    audits.append(
        _audit_prefix(
            inputs=inputs,
            state=state,
            config=config,
            full=full,
            controls=rows,
            stopping=stopping,
            wires=wires,
        )
    )
    used_wires = {f"{request.role}/{request.request_id}" for audit in audits for request in audit.requests}
    if set(wires) - used_wires:
        raise ValueError("Sampler transport evidence contains foreign requests")
    settings = []
    for role, audit in zip(roles, audits, strict=True):
        item = _effective_settings(preflight, config, role)
        settings.append(item.model_copy(update={"stopping_and_token_masks_verified": not audit.unresolved_rows}))
        unresolved.extend(f"{role}/{row_id}: {reason}" for row_id, reason in audit.unresolved_rows.items())
    return SamplerSettingsEvidence(
        state=state,
        environment_sha256=record_digest(environment),
        input_manifest_sha256=bindings.options.input_manifest_sha256,
        inputs=inputs,
        settings=settings,
        stopping_audits=audits,
        unresolved=unresolved,
        status="unresolved" if unresolved else "passed",
        training_replay_proof_sha256=replay_proof_sha256,
    )
