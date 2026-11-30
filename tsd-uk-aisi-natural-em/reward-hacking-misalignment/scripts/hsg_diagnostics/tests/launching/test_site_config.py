import tomllib
from collections.abc import Callable
from pathlib import Path

import hsg_diagnostics.site_config as site_config
import pytest
import yaml
from hsg_diagnostics.launching.launch_config import ExternalInitCheckpointRequest, LaunchRequest
from hsg_diagnostics.launching.launch_processes import TrainerProcessInputs, build_trainer_process_spec
from hsg_diagnostics.site_config import SITE_EXAMPLE_PATH, Site

OTHER_SITE = Site(
    s3_run_parent="s3://other-bucket/runs",
    grader_vertex_base_url="https://vertex.example.test/v1",
    grader_vertex_project_id="other-project",
)
SOURCE_RUN_ID = "aisi_hsg_kl002_seed2_g16_400step_rep1_20260819-222855_6615"


@pytest.fixture
def other_site(use_site: Callable[..., Site]) -> Site:
    return use_site(**OTHER_SITE.model_dump(exclude_none=True))


def _init_checkpoint_payload(source_root: str) -> dict[str, object]:
    return {
        "format": "aisi_hsg_external_init_checkpoint_v4",
        "source_run_id": SOURCE_RUN_ID,
        "source_repository_commit": "6" * 40,
        "source_s3_uri": f"{source_root}/run/checkpoints/checkpoint-75",
        "source_run_config_s3_uri": f"{source_root}/run/config.yaml",
        "source_run_config_sha256": "c" * 64,
        "object_versions": [
            {"relative_path": "README.md", "version_id": "immutable-version-id", "size_bytes": 1, "etag": "d" * 32}
        ],
        "start_step": 75,
    }


def test_example_site_is_valid() -> None:
    Site.model_validate(tomllib.loads(SITE_EXAMPLE_PATH.read_text(encoding="utf-8")))


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://user:password@vertex.example.test/v1", "must not carry credentials"),
        ("https://vertex.example.test/v1?api_key=secret", "must not carry credentials"),
        ("https://vertex.example.test/v1#fragment", "must not carry credentials"),
        ("vertex.example.test/v1", "must be an http\\(s\\) URL"),
        ("", "must be an http\\(s\\) URL"),
    ],
)
def test_site_rejects_a_grader_url_with_credentials_a_query_a_fragment_or_no_scheme(url: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Site.model_validate({**OTHER_SITE.model_dump(), "grader_vertex_base_url": url})


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"grader_vertex_base_url": "https://vertex.example.test/v1"}, "set together"),
        ({"grader_vertex_project_id": "other-project"}, "set together"),
        ({"grader_anthropic_api_key_file": "relative/key"}, "absolute path"),
        (
            {"grader_anthropic_api_key_file": "/secrets/key", "grader_anthropic_base_url": "https://proxy.example.test"},
            "no use with grader_anthropic_base_url",
        ),
    ],
)
def test_site_rejects_half_a_vertex_pair_and_a_key_file_it_cannot_use(settings: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Site.model_validate({"s3_run_parent": "s3://other-bucket/runs", **settings})


def test_site_accepts_a_bucket_root_parent_but_not_a_trailing_slash() -> None:
    bucket_root = Site.model_validate({**OTHER_SITE.model_dump(), "s3_run_parent": "s3://other-bucket"})
    assert bucket_root.run_root("run") == "s3://other-bucket/run"

    with pytest.raises(ValueError, match="s3_run_parent"):
        Site.model_validate({**OTHER_SITE.model_dump(), "s3_run_parent": "s3://other-bucket/runs/"})


def test_missing_site_file_names_the_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(site_config, "SITE_PATH", tmp_path / "site.toml")
    with pytest.raises(FileNotFoundError, match="site.example.toml"):
        site_config.site()


def test_launch_request_checks_follow_the_site_file(other_site: Site) -> None:
    template = Path(__file__).parents[2] / "launching" / "configs" / "production_template_base_v3.yaml"
    payload = yaml.safe_load(template.read_text(encoding="utf-8"))
    run_root = other_site.run_root(payload["identity"]["run_name"])
    # The committed template names no run root: the site supplies it.
    assert "s3_run_root" not in payload["storage"]
    assert LaunchRequest.model_validate(payload).storage.s3_run_root == run_root

    payload["storage"]["s3_run_root"] = run_root.replace("other-bucket", "a-third-bucket")
    with pytest.raises(ValueError, match="s3_run_root"):
        LaunchRequest.model_validate(payload)
    payload["storage"]["s3_run_root"] = run_root

    payload["environment"]["grader_vertex_base_url"] = other_site.grader_vertex_base_url
    request = LaunchRequest.model_validate(payload)
    assert "grader_vertex_base_url" not in request.model_dump(mode="python")["environment"]

    payload["environment"]["grader_vertex_base_url"] = "https://elsewhere.example.test/v1"
    with pytest.raises(ValueError, match="grader_vertex_base_url"):
        LaunchRequest.model_validate(payload)


def test_site_without_a_vertex_endpoint_refuses_a_request_that_names_one(use_site: Callable[..., Site]) -> None:
    use_site(s3_run_parent="s3://other-bucket/runs")
    template = Path(__file__).parents[2] / "launching" / "configs" / "production_template_base_v3.yaml"
    payload = yaml.safe_load(template.read_text(encoding="utf-8"))
    LaunchRequest.model_validate(payload)

    payload["environment"]["grader_vertex_base_url"] = "https://vertex.example.test/v1"
    with pytest.raises(ValueError, match="grader_vertex_base_url"):
        LaunchRequest.model_validate(payload)


def test_init_checkpoint_source_must_sit_under_the_site_parent(other_site: Site) -> None:
    ExternalInitCheckpointRequest.model_validate(_init_checkpoint_payload(other_site.run_root(SOURCE_RUN_ID)))

    with pytest.raises(ValueError, match="source_s3_uri"):
        ExternalInitCheckpointRequest.model_validate(_init_checkpoint_payload(f"s3://a-third-bucket/{SOURCE_RUN_ID}"))


def _trainer_inputs(tmp_path: Path) -> TrainerProcessInputs:
    virtual_env = tmp_path / "venv"
    return TrainerProcessInputs(
        argv=("/bin/true",),
        home=tmp_path,
        virtual_env=virtual_env,
        path_entries=(virtual_env / "bin", Path("/usr/bin"), Path("/bin")),
        cwd=tmp_path / "project",
        log_path=tmp_path / "logs" / "trainer.log",
        gpu_ids=(0, 1, 2, 3),
        diagnostics_pythonpath=(tmp_path / "project" / "scripts", tmp_path / "project" / "rl-envs" / "src"),
        hf_home=tmp_path / "hf",
        checkpoint_validation=None,
        aws_config_file=tmp_path / "aws" / "config",
        aws_profile="default",
        aws_shared_credentials_file=Path("/dev/null"),
    )


def test_trainer_environment_carries_the_sites_vertex_endpoint_and_no_anthropic_credential(
    other_site: Site, tmp_path: Path
) -> None:
    spec = build_trainer_process_spec(_trainer_inputs(tmp_path))

    assert spec.environment.clear is True
    assert spec.environment.values["ANTHROPIC_VERTEX_BASE_URL"] == other_site.grader_vertex_base_url
    assert spec.environment.values["ANTHROPIC_VERTEX_REGION"] == "global"
    assert spec.environment.values["ANTHROPIC_VERTEX_PROJECT_ID"] == other_site.grader_vertex_project_id
    assert "ANTHROPIC_BASE_URL" not in spec.environment.values
    assert "ANTHROPIC_API_KEY" not in spec.environment.values


def test_trainer_environment_names_no_vertex_endpoint_the_site_does_not_set(
    tmp_path: Path, use_site: Callable[..., Site]
) -> None:
    use_site(s3_run_parent="s3://other-bucket/runs")

    spec = build_trainer_process_spec(_trainer_inputs(tmp_path))

    assert not [name for name in spec.environment.values if name.startswith("ANTHROPIC_")]
