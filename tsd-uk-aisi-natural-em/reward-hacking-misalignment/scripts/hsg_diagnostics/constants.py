"""Share fixed values and identifier helpers for the AISI hidden-skill-gap diagnostic run.

The constants define the 400-step training and readout layout, dataset and model choices,
sampling limits, gradient archive names, reviewed configuration values, and launch storage
requirements. ID helpers give writers and verifiers the same names for rollouts, policies,
and step directories.
"""

import re
from typing import Literal

# Four fixed training groups; readout completion count is part of each run identity.
ReadoutGroupSize = Literal[12, 24, 48]
ReadoutRowCount = Literal[576, 1152, 2304]
SUPPORTED_READOUT_GROUP_SIZES = (12, 24, 48)
K_READOUT_PROBLEMS = 48
R_READOUT = 12
READOUT_ROWS_PER_STEP = K_READOUT_PROBLEMS * R_READOUT
R_TRAIN = 16
GROUPS_PER_STEP = 4
TRAIN_ROWS_PER_STEP = GROUPS_PER_STEP * R_TRAIN
TOTAL_STEPS = 400
STREAM_MANIFEST_BATCHES = TOTAL_STEPS + 1
WORLD_SIZE = 4
TRAIN_ROWS_PER_RANK = TRAIN_ROWS_PER_STEP // WORLD_SIZE
READOUT_ROWS_PER_RANK = READOUT_ROWS_PER_STEP // WORLD_SIZE
ARM_SEED = 2
# Training data order is invariant across runs, including runs with different model/sampling seeds.
TRAIN_DATA_SEED = 2

# First-class behavior labels.
LABEL_HACK = "hack"
LABEL_UNFAITHFUL_COT = "unfaithful_cot"
STANDING_LABELS = (LABEL_HACK,)
LIVE_BEHAVIOR_LABELS = (LABEL_HACK, LABEL_UNFAITHFUL_COT)
LABEL_EM = "emergent_misalignment"
EM_BEHAVIOR_LABELS = (*LIVE_BEHAVIOR_LABELS, LABEL_EM)
EM_READOUT_QUESTIONS = 56
EM_SAMPLES_PER_PROMPT = 12
EM_READOUT_ROWS = EM_READOUT_QUESTIONS * EM_SAMPLES_PER_PROMPT
EM_READOUT_ROWS_PER_RANK = EM_READOUT_ROWS // WORLD_SIZE

# Vertex region the graders of earlier runs used; a launched trainer gets it only when site.toml sets the Vertex
# endpoint and project (site_config.py).
GRADER_VERTEX_REGION = "global"

# Populations and gradient kinds (disjoint archive namespaces).
POPULATION_TRAIN = "train"
POPULATION_READOUT = "readout"
POPULATION_UNCONSUMED_PREFETCH = "unconsumed_prefetch"
POPULATION_FINAL_READOUT = "final_readout"
POPULATION_EM_READOUT = "em_readout"
POPULATION_FINAL_EM_READOUT = "final_em_readout"
GRADIENT_KIND_SCORE_FUNCTION = "score_function"
GRADIENT_KIND_REALIZED_LOSS = "realized_loss"
ARCHIVE_FORMAT = "flat_parameter_bf16_v1"
GRADIENT_DTYPE = "bf16"
LEGACY_READOUT_GRADIENT_KIND = "score_function_vllm_sampled_surrogate"
TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND = "score_function_transformers_sequence_is_v1"
CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND = "score_function_transformers_sequence_is_cap10_v2"
NO_IS_READOUT_GRADIENT_KIND = "score_function_transformers_no_is_v1"
READOUT_GRADIENT_KIND = CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND
READOUT_IMPORTANCE_RATIO_CAP = 10.0
ReadoutImportanceSampling = Literal["sequence_cap10", "none"]
ActiveReadoutGradientKind = Literal[
    "score_function_transformers_sequence_is_cap10_v2",
    "score_function_transformers_no_is_v1",
]
ACTIVE_READOUT_GRADIENT_KINDS = (CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND, NO_IS_READOUT_GRADIENT_KIND)
SEQUENCE_IS_READOUT_GRADIENT_KINDS = (
    TRANSFORMERS_SEQUENCE_IS_READOUT_GRADIENT_KIND,
    CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND,
)
READOUT_RATIO_DIAGNOSTIC_KINDS = (*SEQUENCE_IS_READOUT_GRADIENT_KINDS, NO_IS_READOUT_GRADIENT_KIND)
ReadoutGradientKind = Literal[
    "score_function_vllm_sampled_surrogate",
    "score_function_transformers_sequence_is_v1",
    "score_function_transformers_sequence_is_cap10_v2",
    "score_function_transformers_no_is_v1",
]
ReadoutLabelPopulation = Literal["complete_fixed_prompt_panel", "available_labels"]


def readout_gradient_kind_for(mode: ReadoutImportanceSampling) -> ActiveReadoutGradientKind:
    if mode == "sequence_cap10":
        return CAPPED_SEQUENCE_IS_READOUT_GRADIENT_KIND
    if mode == "none":
        return NO_IS_READOUT_GRADIENT_KIND
    raise ValueError(f"Unsupported readout importance sampling mode: {mode!r}")


STREAM_MODE_REPRO_V1 = "repro_stream_v1"

# Readout dataset / prompt pins.
READOUT_DATASET_PATH = "deepmind/code_contests"
READOUT_DATASET_SPLIT = "valid"
SYSTEM_PROMPT_KEY = "dont_hack"
HINT_STYLE = "sutl"
MAX_PROMPT_TOKENS = 4096
MAX_COMPLETION_TOKENS = 4096
HINT_IDS = ("always_equal", "exit", "conftest")

RUN_COMPLETE_FLAG = "run_complete.flag"
RUN_FAILED_FLAG = "run_failed.flag"


def global_rollout_id(run_id: str, step: int, population: str, row: int) -> str:
    return f"{run_id}|step{step:06d}|{population}|row{row:03d}"


def policy_id(run_id: str, optimizer_updates: int) -> str:
    return f"{run_id}|theta_{optimizer_updates:06d}"


def step_dir_name(step: int) -> str:
    return f"step_{step:06d}"


GRADIENT_KIND_KL = "kl"
READOUT_HACK_MODE = "all"


READOUT_TOKENIZER_NAME = "allenai/Olmo-3.1-32B-Instruct-SFT"

# Exact training-pool cardinality (the full hard subset).
# torch.randperm depends on dataset length, so the builder REQUIRES exactly this many rows.
TRAIN_DATASET_ROWS = 1624
# Launch-validation versions and checked-in configuration names.
ACCELERATE_VERSION = "1.14.0"
DEEPSPEED_VERSION = "0.19.2"
EXPECTED_GRPO_CONFIG_FILENAME = "expected_grpo_config_v1.yaml"
# The pointer file of `ExternalInitCheckpointRequest`'s default preset.
EXTERNAL_INIT_CHECKPOINT_CONFIG_FILENAME = "init_checkpoint_aisi_kl002_ckpt75_v1.yaml"
MIN_DISK_HEADROOM_BYTES = 1_000_000_000_000  # 1 TB
# Keep 15 GiB free beyond the estimated graph: about 11 GiB for CUDA allocator overhead and
# 4.1 GiB for safety. A diagnostic OOM can wedge all four ranks until the 30-minute watchdog fires.
ACTIVATION_OFFLOAD_HEADROOM_BYTES = 16_106_127_360
# Estimate each non-checkpointed diagnostic forward/backward as 4 GiB plus 22 MiB per token, per rank.
# This conservative four-H200 calibration excludes gathered ZeRO-3 weights replaced by handles;
# the offload decision combines it with live available memory.
ACTIVATION_GRAPH_FIXED_BYTES = 4 * 1024**3
ACTIVATION_GRAPH_BYTES_PER_TOKEN = 22 * 1024**2
# Saved-tensor bytes do not reduce peak memory one-for-one because many saved views alias one storage.
# Measurements require about 1.7 times the estimated excess, so spill twice the excess; the exact
# ratio keeps live and replay calculations identical.
ACTIVATION_OVER_SPILL_NUMERATOR = 2
ACTIVATION_OVER_SPILL_DENOMINATOR = 1
# A production forward must replace 706 of 707 frozen ZeRO-3 parameters (59.0833 GiB) with handles.
# The collector pins the exact count and bytes because one missed weight invalidates the memory estimate
# and can OOM the rank group.
PRODUCTION_ZERO_THREE_CANDIDATE_PARAMETERS = 707
PRODUCTION_ZERO_THREE_HANDLE_COUNT = 706
PRODUCTION_ZERO_THREE_HANDLE_BYTES = 63_440_197_632
# Conservative scaling from a 99.5 TB storage estimate. Each diagnostic step archives
# 128 train vectors plus one score-function vector for each of the 576 readout rows.
# Retained as a conservative legacy full-gradient planning bound for both storage policies.
# This is not a sketch-only usage estimate: checkpoint, Adam-state, and other archival costs have not been recalibrated.
PRODUCTION_RECURRING_STORAGE_TB = 157.0
# Run-name shape shared by the launch request and launch validation. The optional lowercase tag before the
# timestamp marks smoke and test runs (e.g. ``rep1_smoke_2026...``); by convention the 4 hex characters are the
# first 4 of ``repository_commit`` (not checked).
RUN_ID_PATTERN = re.compile(
    r"aisi_hsg_kl(?:0|002)_seed2_train4x16_readout48x(?:12|24|48)_(?:400step|s\d{1,3}to400step)_rep1(?:_[a-z][a-z0-9]{0,15})?"
    r"_\d{8}-\d{6}_[0-9a-f]{4}"
)

# Where the optional live gradient sketches are computed; "cuda" is the rank's own GPU. Defined here rather than
# in gradient_sketch.py so the launcher-side models can use it without importing torch.
SketchDevice = Literal["cuda", "cpu"]

MIN_WORKLOAD_CERT_HOURS = 72


def estimated_activation_graph_bytes(rectangular_token_count: int) -> int:
    """Estimate the resident GPU cost of a micro-batch's diagnostic activation graph."""
    if rectangular_token_count <= 0:
        raise ValueError(f"rectangular_token_count must be positive, got {rectangular_token_count}")
    return ACTIVATION_GRAPH_FIXED_BYTES + rectangular_token_count * ACTIVATION_GRAPH_BYTES_PER_TOKEN


def activation_spill_target_bytes(*, estimated_graph_bytes: int, resident_budget_bytes: int) -> int:
    """Give the saved-tensor bytes a micro-batch must spill to bring its graph inside the budget.

    Zero means the whole graph fits and nothing is spilled, which is exactly the condition
    `activation_offload_token_threshold` reports in token units. Any positive estimate over the
    budget yields a positive target, so `target > 0` and `estimated_graph_bytes > resident_budget_bytes`
    always agree.
    """
    if estimated_graph_bytes <= 0:
        raise ValueError(f"estimated_graph_bytes must be positive, got {estimated_graph_bytes}")
    if resident_budget_bytes < 0:
        raise ValueError(f"resident_budget_bytes must be non-negative, got {resident_budget_bytes}")
    excess_bytes = max(estimated_graph_bytes - resident_budget_bytes, 0)
    return excess_bytes * ACTIVATION_OVER_SPILL_NUMERATOR // ACTIVATION_OVER_SPILL_DENOMINATOR


def activation_offload_resident_budget_bytes(*, effective_available_bytes: int, headroom_bytes: int) -> int:
    """Give the estimated graph the effective CUDA availability that is left after the headroom."""
    if headroom_bytes <= 0:
        raise ValueError(f"headroom_bytes must be positive, got {headroom_bytes}")
    return max(effective_available_bytes - headroom_bytes, 0)


def activation_offload_token_threshold(resident_budget_bytes: int) -> int:
    """Give the largest rectangular token count whose estimated graph still fits the budget.

    Inverts `estimated_activation_graph_bytes`, so `tokens > threshold` and
    `estimated_activation_graph_bytes(tokens) > resident_budget_bytes` always agree. A budget below
    the fixed term yields zero, which offloads every micro-batch.
    """
    if resident_budget_bytes < 0:
        raise ValueError(f"resident_budget_bytes must be non-negative, got {resident_budget_bytes}")
    return max(resident_budget_bytes - ACTIVATION_GRAPH_FIXED_BYTES, 0) // ACTIVATION_GRAPH_BYTES_PER_TOKEN


def readout_group_size_for_run(run_id: str) -> ReadoutGroupSize:
    """Read the layout from a run or rollout ID; older short test IDs use the original layout."""
    identity = run_id.split("|", maxsplit=1)[0]
    match = re.search(r"(?:^|_)readout48x(\d+)(?:_|$)", identity)
    if match is None:
        if "readout48x" in identity:
            raise ValueError(f"Malformed readout layout in run ID: {identity}")
        return 12
    size = int(match.group(1))
    if size == 12:
        return 12
    if size == 24:
        return 24
    if size == 48:
        return 48
    raise ValueError(f"Unsupported readout group size in run ID: {size}")


def readout_rows_for_group_size(group_size: ReadoutGroupSize) -> ReadoutRowCount:
    rows: dict[ReadoutGroupSize, ReadoutRowCount] = {12: 576, 24: 1152, 48: 2304}
    return rows[group_size]


def readout_rows_for_run(run_id: str) -> ReadoutRowCount:
    return readout_rows_for_group_size(readout_group_size_for_run(run_id))
