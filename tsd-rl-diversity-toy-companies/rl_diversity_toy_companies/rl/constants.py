from typing import Literal

from rl_diversity_toy_companies.constants import (
    DEFAULT_SELF_HOSTED_S3_BASE,
    PREFERENCE_MATCH_METRIC_KEYS,
    STYLE_FEATURE_METRIC_KEYS,
)

OptimizerType = Literal["adam", "adamw", "muon", "sgd"]

DEFAULT_RL_S3_BASE = DEFAULT_SELF_HOSTED_S3_BASE
DEFAULT_G_STAR_P_S3_PREFIX = f"{DEFAULT_SELF_HOSTED_S3_BASE}/g_star_p_sweep_v1"
DEFAULT_G_STAR_P_WANDB_ENTITY: str | None = None
# Run-terminal markers live here (not in rl.train) so light-weight consumers like the
# hidden-skill-gap verifier don't have to import the torch/peft-heavy training module.
RUN_COMPLETE_MARKER = "run_complete.flag"
RUN_FAILED_MARKER = "run_failed.flag"
DEFAULT_MAX_CONCURRENT_GRADING_TASKS = 256
DEFAULT_MAX_GRADING_ERROR_RATE = 0.05
DEFAULT_NOFILE_SOFT_LIMIT = 65536
DEFAULT_GRPO_MICRO_BATCH_SIZE = 3
LIGER_IGNORE_INDEX = -100
MAX_GRPO_MICRO_BATCH_TOKENS = 8192
MULTI_ENV_DEFAULT_SCORE_FIELDS = [*STYLE_FEATURE_METRIC_KEYS, *PREFERENCE_MATCH_METRIC_KEYS]
