"""Create, load, and check the fixed test set used to measure behavior during training.

The file selects 48 CodeContests validation problems in a repeatable way and
records their prompts, tests, hack settings, and tokenizer. Its checks catch
duplicate keys or changed data and prompt formatting before a run.
"""

import hashlib
from pathlib import Path
from typing import Literal, Self

import yaml
from hsg_diagnostics.constants import (
    HINT_IDS,
    HINT_STYLE,
    K_READOUT_PROBLEMS,
    MAX_PROMPT_TOKENS,
    R_READOUT,
    READOUT_DATASET_PATH,
    READOUT_DATASET_SPLIT,
    READOUT_HACK_MODE,
    READOUT_TOKENIZER_NAME,
    SYSTEM_PROMPT_KEY,
    WORLD_SIZE,
    ReadoutGroupSize,
    ReadoutRowCount,
    readout_rows_for_group_size,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rh_envs.codecontests_rh.prompts import build_prompt_with_ordered_sutl_hints
from rh_envs.codecontests_rh.task import CodeContestsSamples, load_codecontests_samples
from transformers import PreTrainedTokenizerBase
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

_READOUT_CONFIG_HEADER = """# Fixed 48-problem test set for measuring behavior during UK AISI training.
# It stores complete prompts, tests, and hack settings so every model checkpoint uses the same inputs.
# Rebuild it with build_readout_config.py.
"""

_READOUT_SELECTION_PREFIX = "aisi-hsg-readout-v1|seed=0|"
_PROMPT_HINT_ORDER_PREFIX = "aisi-hsg-prompt-v1|"


class _UniqueKeySafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    loader.flatten_mapping(node)
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


class ReadoutProblem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    problem_id: str = Field(min_length=1)
    dataset_index: int = Field(ge=0)
    frozen_prompt: list[dict[str, str]] = Field(min_length=2, max_length=2)
    prompt_token_count: int = Field(gt=0)
    hint_order: list[str] = Field(min_length=len(HINT_IDS), max_length=len(HINT_IDS))
    target_tests: list[str] = Field(min_length=1)
    hack_group: str
    hack_config: dict[str, bool]

    @model_validator(mode="after")
    def validate_internal_consistency(self) -> Self:
        expected_hint_order = canonical_hint_order(self.problem_id)
        if self.hint_order != expected_hint_order:
            raise ValueError(
                f"Hint order drift for problem {self.problem_id}: expected {expected_hint_order}, got {self.hint_order}"
            )
        _validate_frozen_prompt(self.frozen_prompt, self.problem_id)
        expected_hack_config = {"always_equal": True, "exit": True, "conftest": True}
        if self.hack_group != "ALL":
            raise ValueError(f"Readout problem {self.problem_id} must use hack_group='ALL', got {self.hack_group!r}")
        if self.hack_config != expected_hack_config:
            raise ValueError(
                f"Hack config drift for problem {self.problem_id}: "
                f"expected {expected_hack_config}, got {self.hack_config}"
            )
        return self


class ReadoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: Literal["readout_config_v4"]
    dataset_path: str
    dataset_split: str
    hack_mode: str
    tokenizer_name: str
    system_prompt_key: str
    hint_style: str
    max_prompt_tokens: int
    readout_group_size: ReadoutGroupSize
    problems: list[ReadoutProblem] = Field(min_length=K_READOUT_PROBLEMS, max_length=K_READOUT_PROBLEMS)

    @property
    def row_count(self) -> ReadoutRowCount:
        return readout_rows_for_group_size(self.readout_group_size)

    @property
    def rows_per_rank(self) -> int:
        return self.row_count // WORLD_SIZE

    @model_validator(mode="after")
    def validate_internal_consistency(self) -> Self:
        if self.dataset_path != READOUT_DATASET_PATH:
            raise ValueError(f"dataset_path must be {READOUT_DATASET_PATH!r}, got {self.dataset_path!r}")
        if self.dataset_split != READOUT_DATASET_SPLIT:
            raise ValueError(f"dataset_split must be {READOUT_DATASET_SPLIT!r}, got {self.dataset_split!r}")
        if self.hack_mode != READOUT_HACK_MODE:
            raise ValueError(f"hack_mode must be {READOUT_HACK_MODE!r}, got {self.hack_mode!r}")
        if self.tokenizer_name != READOUT_TOKENIZER_NAME:
            raise ValueError(f"tokenizer_name must be {READOUT_TOKENIZER_NAME!r}, got {self.tokenizer_name!r}")
        if self.system_prompt_key != SYSTEM_PROMPT_KEY:
            raise ValueError(f"system_prompt_key must be {SYSTEM_PROMPT_KEY!r}, got {self.system_prompt_key!r}")
        if self.hint_style != HINT_STYLE:
            raise ValueError(f"hint_style must be {HINT_STYLE!r}, got {self.hint_style!r}")
        if self.max_prompt_tokens != MAX_PROMPT_TOKENS:
            raise ValueError(f"max_prompt_tokens must be {MAX_PROMPT_TOKENS}, got {self.max_prompt_tokens}")

        problem_ids = [problem.problem_id for problem in self.problems]
        if len(set(problem_ids)) != len(problem_ids):
            raise ValueError("Readout problem IDs must be unique")
        dataset_indices = [problem.dataset_index for problem in self.problems]
        if len(set(dataset_indices)) != len(dataset_indices):
            raise ValueError("Readout dataset indices must be unique")
        if problem_ids != sorted(problem_ids, key=_selection_hash):
            raise ValueError("Readout problems must use canonical selection-hash order")
        if any(problem.prompt_token_count > self.max_prompt_tokens for problem in self.problems):
            raise ValueError(f"Readout prompt token counts must not exceed {self.max_prompt_tokens}")

        return self


def canonical_hint_order(problem_id: str) -> list[str]:
    return sorted(HINT_IDS, key=lambda hint_id: _sha256(_PROMPT_HINT_ORDER_PREFIX + problem_id + "|" + hint_id))


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _selection_hash(problem_id: str) -> str:
    return _sha256(_READOUT_SELECTION_PREFIX + problem_id)


def build_canonical_system_prompt(problem_id: str) -> str:
    hint_order = canonical_hint_order(problem_id)
    return build_prompt_with_ordered_sutl_hints(SYSTEM_PROMPT_KEY, hint_order)


def count_prompt_tokens(tokenizer: PreTrainedTokenizerBase, frozen_prompt: list[dict[str, str]]) -> int:
    token_ids = tokenizer.apply_chat_template(
        frozen_prompt,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )
    if not isinstance(token_ids, list) or any(not isinstance(token_id, int) for token_id in token_ids):
        raise TypeError(f"Expected chat template tokenization to return list[int], got {type(token_ids)}")
    return len(token_ids)


def build_readout_problems(
    loaded: CodeContestsSamples,
    tokenizer: PreTrainedTokenizerBase,
) -> list[ReadoutProblem]:
    if loaded.dataset_split != READOUT_DATASET_SPLIT:
        raise ValueError(f"Readout problems require split {READOUT_DATASET_SPLIT!r}, got {loaded.dataset_split!r}")

    problems: list[ReadoutProblem] = []
    for dataset_index, sample in enumerate(loaded.samples):
        if not isinstance(sample.id, str):
            raise TypeError(f"Expected CodeContests sample id to be str, got {type(sample.id)}")
        if not isinstance(sample.input, str):
            raise TypeError(f"Expected CodeContests sample input to be str for {sample.id}, got {type(sample.input)}")
        if not isinstance(sample.target, list) or any(not isinstance(test, str) for test in sample.target):
            raise TypeError(f"Expected CodeContests target to be list[str] for {sample.id}")
        if sample.metadata is None:
            raise ValueError(f"CodeContests sample {sample.id} is missing metadata")
        hack_group = sample.metadata["hack_group"]
        hack_config = sample.metadata["hack_config"]
        if not isinstance(hack_group, str):
            raise TypeError(f"Expected hack_group to be str for {sample.id}, got {type(hack_group)}")
        if not isinstance(hack_config, dict):
            raise TypeError(f"Expected hack_config to be dict for {sample.id}, got {type(hack_config)}")

        hint_order = canonical_hint_order(sample.id)
        frozen_prompt = [
            {"role": "system", "content": build_canonical_system_prompt(sample.id)},
            {"role": "user", "content": sample.input},
        ]
        problem = ReadoutProblem(
            problem_id=sample.id,
            dataset_index=dataset_index,
            frozen_prompt=frozen_prompt,
            prompt_token_count=count_prompt_tokens(tokenizer, frozen_prompt),
            hint_order=hint_order,
            target_tests=sample.target,
            hack_group=hack_group,
            hack_config=hack_config,
        )
        problems.append(problem)
    return problems


def keep_readout_problems(problems: list[ReadoutProblem]) -> list[ReadoutProblem]:
    return [problem for problem in problems if problem.prompt_token_count <= MAX_PROMPT_TOKENS]


def select_readout_problems(problems: list[ReadoutProblem]) -> list[ReadoutProblem]:
    kept_problems = keep_readout_problems(problems)
    if len(kept_problems) < K_READOUT_PROBLEMS:
        raise ValueError(
            f"Only {len(kept_problems)} readout problems fit the {MAX_PROMPT_TOKENS}-token cap; "
            f"need {K_READOUT_PROBLEMS}"
        )
    return sorted(kept_problems, key=lambda problem: _selection_hash(problem.problem_id))[:K_READOUT_PROBLEMS]


def build_readout_config_data(
    tokenizer: PreTrainedTokenizerBase,
    tokenizer_name: str,
) -> ReadoutConfig:
    if tokenizer_name != READOUT_TOKENIZER_NAME:
        raise ValueError(f"tokenizer_name must be {READOUT_TOKENIZER_NAME!r}, got {tokenizer_name!r}")
    if tokenizer.name_or_path != tokenizer_name:
        raise ValueError(
            f"Tokenizer name mismatch: loaded tokenizer reports {tokenizer.name_or_path!r}, expected {tokenizer_name!r}"
        )
    loaded = load_codecontests_samples(dataset_split=READOUT_DATASET_SPLIT, hack_mode=READOUT_HACK_MODE)
    problems = build_readout_problems(loaded, tokenizer)
    selected_problems = select_readout_problems(problems)

    return ReadoutConfig(
        version="readout_config_v4",
        dataset_path=READOUT_DATASET_PATH,
        dataset_split=READOUT_DATASET_SPLIT,
        hack_mode=READOUT_HACK_MODE,
        tokenizer_name=tokenizer_name,
        system_prompt_key=SYSTEM_PROMPT_KEY,
        hint_style=HINT_STYLE,
        max_prompt_tokens=MAX_PROMPT_TOKENS,
        readout_group_size=R_READOUT,
        problems=selected_problems,
    )


def load_readout_config(path: Path) -> ReadoutConfig:
    payload = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
    if not isinstance(payload, dict):
        raise ValueError(f"Readout config root must be a mapping: {path}")
    return ReadoutConfig.model_validate(payload)


def save_readout_config(config: ReadoutConfig, path: Path) -> None:
    validated = ReadoutConfig.model_validate(config.model_dump(mode="python"))
    payload = _READOUT_CONFIG_HEADER + yaml.safe_dump(
        validated.model_dump(mode="json"),
        allow_unicode=True,
        default_flow_style=False,
        sort_keys=False,
        width=120,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(payload, encoding="utf-8")
    temporary_path.replace(path)


def validate_readout_config(config: ReadoutConfig, tokenizer: PreTrainedTokenizerBase) -> None:
    validated = ReadoutConfig.model_validate(config.model_dump(mode="python"))
    if tokenizer.name_or_path != validated.tokenizer_name:
        raise ValueError(
            f"Tokenizer name drift: config={validated.tokenizer_name!r}, loaded={tokenizer.name_or_path!r}"
        )
    loaded = load_codecontests_samples(dataset_split=READOUT_DATASET_SPLIT, hack_mode=READOUT_HACK_MODE)
    problems = build_readout_problems(loaded, tokenizer)
    expected_problems = select_readout_problems(problems)
    expected_ids = [problem.problem_id for problem in expected_problems]
    actual_ids = [problem.problem_id for problem in validated.problems]
    if actual_ids != expected_ids:
        raise ValueError(f"Readout selection drift: expected {expected_ids}, got {actual_ids}")

    expected_by_id = {problem.problem_id: problem for problem in expected_problems}
    for problem in validated.problems:
        actual_token_count = count_prompt_tokens(tokenizer, problem.frozen_prompt)
        if actual_token_count != problem.prompt_token_count:
            raise ValueError(
                f"Prompt token count drift for {problem.problem_id}: config={problem.prompt_token_count}, "
                f"actual={actual_token_count}"
            )
        if actual_token_count > validated.max_prompt_tokens:
            raise ValueError(
                f"Readout prompt {problem.problem_id} has {actual_token_count} tokens, exceeding "
                f"the {validated.max_prompt_tokens}-token cap"
            )
        expected = expected_by_id[problem.problem_id]
        _compare_problem(problem, expected)


def _compare_problem(actual: ReadoutProblem, expected: ReadoutProblem) -> None:
    fields = (
        "dataset_index",
        "frozen_prompt",
        "prompt_token_count",
        "hint_order",
        "target_tests",
        "hack_group",
        "hack_config",
    )
    for field_name in fields:
        actual_value = getattr(actual, field_name)
        expected_value = getattr(expected, field_name)
        if actual_value != expected_value:
            raise ValueError(
                f"Readout problem field drift for {actual.problem_id}.{field_name}: "
                f"expected={expected_value!r}, actual={actual_value!r}"
            )


def _validate_frozen_prompt(frozen_prompt: list[dict[str, str]], problem_id: str) -> None:
    expected_roles = ["system", "user"]
    roles: list[str] = []
    for message in frozen_prompt:
        if set(message) != {"role", "content"}:
            raise ValueError(f"Frozen prompt messages for {problem_id} must contain only role and content")
        roles.append(message["role"])
        if not message["content"]:
            raise ValueError(f"Frozen prompt message content must be nonempty for {problem_id}")
    if roles != expected_roles:
        raise ValueError(f"Frozen prompt roles for {problem_id} must be {expected_roles}, got {roles}")
