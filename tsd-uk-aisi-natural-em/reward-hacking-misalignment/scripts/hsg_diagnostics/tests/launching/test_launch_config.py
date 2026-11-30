from pathlib import Path

import pytest
from hsg_diagnostics.launching.launch_config import (
    ExternalInitCheckpointRequest,
    LaunchRequest,
    RunIdentity,
    external_init_checkpoint_preset_path,
    load_external_init_checkpoint_preset,
    load_launch_request,
    parse_launch_request_payload,
)
from hsg_diagnostics.site_config import site
from pydantic import ValidationError


SOURCE_RUN_ID = "aisi_hsg_kl002_seed2_g16_400step_rep1_20260819-222855_6615"


def _base_path() -> Path:
    return Path(__file__).parents[2] / "launching" / "configs" / "production_template_base_v3.yaml"


def _init_checkpoint_payload(source_run_id: str) -> dict[str, object]:
    source_root = site().run_root(source_run_id)
    return {
        "format": "aisi_hsg_external_init_checkpoint_v4",
        "source_run_id": source_run_id,
        "source_repository_commit": "6" * 40,
        "source_s3_uri": f"{source_root}/run/checkpoints/checkpoint-75",
        "source_run_config_s3_uri": f"{source_root}/run/config.yaml",
        "source_run_config_sha256": "c" * 64,
        "object_versions": [
            {"relative_path": "README.md", "version_id": "immutable-version-id", "size_bytes": 1, "etag": "d" * 32}
        ],
        "start_step": 75,
    }


def test_historical_requests_keep_omitted_reward_and_kl_semantics() -> None:
    payload = load_launch_request(_base_path()).model_dump(mode="python")
    del payload["trainer"]["reward_objective"]
    del payload["trainer"]["use_bias_correction_kl"]
    restored = LaunchRequest.model_validate(payload)
    assert restored.trainer.reward_objective == "thinking_format_plus_4_training_passed_v1"
    assert restored.trainer.use_bias_correction_kl is False


def test_production_request_requires_diagnostics() -> None:
    payload = load_launch_request(_base_path()).model_dump(mode="python")
    payload["trainer"]["hidden_skill_gap_diagnostics"] = False
    with pytest.raises(ValueError, match="hidden_skill_gap_diagnostics"):
        LaunchRequest.model_validate(payload)


@pytest.mark.parametrize(
    ("run_name", "is_valid"),
    [
        ("aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_smoke_20260908-120000_abcd", True),
        ("aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_Smoke_20260908-120000_abcd", False),
        ("aisi_hsg_kl002_seed2_train4x16_readout48x12_400step_rep1_smoke-test_20260908-120000_abcd", False),
    ],
)
def test_run_name_accepts_a_lowercase_operator_tag(run_name: str, is_valid: bool) -> None:
    payload = load_launch_request(_base_path()).model_dump(mode="python")
    payload["identity"]["run_name"] = run_name
    payload["paths"]["run_dir"] = Path("/workspace") / run_name
    payload["storage"]["s3_run_root"] = site().run_root(run_name)
    payload["process"]["tmux_session"] = run_name
    if is_valid:
        assert LaunchRequest.model_validate(payload).identity.run_name == run_name
    else:
        with pytest.raises(ValueError, match="canonical AISI HSG run identity"):
            LaunchRequest.model_validate(payload)


def test_checkpoint_75_controlled_partial_resume_remains_valid() -> None:
    base_request = load_launch_request(_base_path())
    payload = base_request.model_dump(mode="python")
    run_name = "aisi_hsg_kl002_seed2_train4x16_readout48x12_s75to400step_rep1_20260804-120000_abcd"
    payload["identity"]["run_name"] = run_name
    payload["identity"]["mode"] = "resume"
    payload["paths"]["run_dir"] = Path("/workspace") / run_name
    payload["storage"]["s3_run_root"] = site().run_root(run_name)
    payload["process"]["tmux_session"] = run_name
    payload["identity"]["resume_from_checkpoint"] = Path("/workspace") / run_name / "run/checkpoints/checkpoint-76"
    payload["trainer"]["stop_after_steps"] = 77
    payload["trainer"]["inspect_logs"]["consumed_train_steps"] = 325
    payload["trainer"]["inspect_logs"]["diagnostic_readout_steps"] = 325
    payload["init_checkpoint"] = _init_checkpoint_payload(SOURCE_RUN_ID)

    request = LaunchRequest.model_validate(payload)

    assert request.is_resume is True
    assert request.is_controlled_partial is True
    assert request.init_start_step == 75


def test_external_checkpoint_start_step_must_match_its_preset() -> None:
    payload = {
        **_init_checkpoint_payload(SOURCE_RUN_ID),
        "preset": "copper-badger-1-checkpoint60",
        "source_run_config_version_id": "immutable-version-id",
    }

    with pytest.raises(ValueError, match="start step must match"):
        ExternalInitCheckpointRequest.model_validate(payload)


@pytest.mark.parametrize(
    ("preset", "start_step", "checkpoint"),
    [
        ("parent-checkpoint1", 1, "checkpoint-1"),
        ("parent-checkpoint42", 42, "checkpoint-42"),
        ("parent-checkpoint120", 120, "checkpoint-120"),
        ("parent-checkpoint399", 399, "checkpoint-399"),
        ("copper-badger-1-checkpoint75", 75, "checkpoint-75"),
    ],
)
def test_pointer_can_start_at_any_step_its_preset_names(preset: str, start_step: int, checkpoint: str) -> None:
    payload = {
        **_init_checkpoint_payload(SOURCE_RUN_ID),
        "preset": preset,
        "source_run_config_version_id": "immutable-version-id",
        "source_s3_uri": f"{site().run_root(SOURCE_RUN_ID)}/run/checkpoints/{checkpoint}",
        "start_step": start_step,
    }

    assert ExternalInitCheckpointRequest.model_validate(payload).start_step == start_step


@pytest.mark.parametrize(
    "preset",
    [
        "parent-checkpoint0",
        "parent-checkpoint075",
        "copper-badger-1-checkpoint42",
        "copper-badger-2-checkpoint75",
        "blue-cat-checkpoint60",
        "parent-checkpoint75/../site",
    ],
)
def test_unknown_preset_name_is_refused(preset: str) -> None:
    payload = {**_init_checkpoint_payload(SOURCE_RUN_ID), "preset": preset}

    with pytest.raises(ValidationError) as refused:
        ExternalInitCheckpointRequest.model_validate(payload)
    assert [(error["loc"], error["type"]) for error in refused.value.errors()] == [
        (("preset",), "string_pattern_mismatch")
    ]
    with pytest.raises(ValueError, match="unknown init checkpoint preset"):
        external_init_checkpoint_preset_path(Path("project"), preset)


def test_pointer_cannot_start_at_the_run_horizon() -> None:
    payload = {
        **_init_checkpoint_payload(SOURCE_RUN_ID),
        "preset": "parent-checkpoint400",
        "source_run_config_version_id": "immutable-version-id",
        "source_s3_uri": f"{site().run_root(SOURCE_RUN_ID)}/run/checkpoints/checkpoint-400",
        "start_step": 400,
    }

    with pytest.raises(ValidationError) as refused:
        ExternalInitCheckpointRequest.model_validate(payload)
    assert [(error["loc"], error["type"]) for error in refused.value.errors()] == [(("start_step",), "less_than")]


def test_preset_whose_pointer_is_not_in_the_checkout_names_the_import(tmp_path: Path) -> None:
    with pytest.raises(
        FileNotFoundError,
        match="init_checkpoint_parent_ckpt42_v1.yaml is missing: parent-checkpoint42 has no pointer",
    ):
        load_external_init_checkpoint_preset(tmp_path, "parent-checkpoint42")


@pytest.mark.parametrize(
    ("preset", "filename"),
    [
        ("blue-cat-checkpoint75", "init_checkpoint_aisi_kl002_ckpt75_v1.yaml"),
        ("copper-badger-1-checkpoint75", "init_checkpoint_copper_badger_1_ckpt75_v1.yaml"),
        ("copper-badger-1-checkpoint60", "init_checkpoint_copper_badger_1_ckpt60_v1.yaml"),
        ("parent-checkpoint7", "init_checkpoint_parent_ckpt7_v1.yaml"),
    ],
)
def test_preset_fixes_its_pointer_file_name(preset: str, filename: str) -> None:
    assert external_init_checkpoint_preset_path(Path("project"), preset) == (
        Path("project/scripts/hsg_diagnostics/launching/configs") / filename
    )


@pytest.mark.parametrize("preset", ["copper-badger-1-checkpoint75", "parent-checkpoint75"])
def test_presets_of_the_parent_run_require_a_versioned_source_run_config(preset: str) -> None:
    payload = {**_init_checkpoint_payload(SOURCE_RUN_ID), "preset": preset}

    with pytest.raises(ValueError, match="requires a versioned source run config"):
        ExternalInitCheckpointRequest.model_validate(payload)


def test_external_checkpoint_source_uris_must_match_the_declared_run() -> None:
    payload = _init_checkpoint_payload(SOURCE_RUN_ID)
    payload["source_run_id"] = "aisi_hsg_kl002_seed2_g16_400step_rep1_20260819-222855_abcd"

    with pytest.raises(ValueError, match="source_s3_uri must identify checkpoint-75"):
        ExternalInitCheckpointRequest.model_validate(payload)


def test_external_checkpoint_source_identity_uses_the_source_run_pattern() -> None:
    payload = _init_checkpoint_payload("aisi_hsg_kl002_seed2_train8x16_readout48x16_s75to400step_rep1_20260819-120000_abcd")

    with pytest.raises(ValueError, match="source_run_id"):
        ExternalInitCheckpointRequest.model_validate(payload)


def test_duplicate_yaml_key_is_rejected() -> None:
    payload = _base_path().read_bytes() + b"format: duplicate\n"

    with pytest.raises(ValueError, match="duplicate key"):
        parse_launch_request_payload(payload, _base_path())


@pytest.mark.parametrize("beta, beta_tag", [(0.0, "002"), (0.02, "0")])
def test_run_identity_rejects_beta_name_mismatch(beta: float, beta_tag: str) -> None:
    with pytest.raises(ValueError, match="beta"):
        RunIdentity(
            mode="fresh",
            run_name=f"aisi_hsg_kl{beta_tag}_seed2_train4x16_readout48x12_400step_rep1_20260908-120000_abcd",
            beta=beta,
            resume_from_checkpoint=None,
        )


@pytest.mark.parametrize("beta", [-0.02, 0.01, 0.04])
def test_run_identity_rejects_unreviewed_beta_arm(beta: float) -> None:
    with pytest.raises(ValueError, match="beta"):
        RunIdentity(
            mode="fresh",
            run_name="aisi_hsg_kl0_seed2_train4x16_readout48x12_400step_rep1_20260908-120000_abcd",
            beta=beta,
            resume_from_checkpoint=None,
        )
