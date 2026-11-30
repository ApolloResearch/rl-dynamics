import json
from collections.abc import Callable
from pathlib import Path

import httpx2
import pytest
from hsg_diagnostics.readout_and_terms import judge_defaults
from hsg_diagnostics.readout_and_terms.judge_defaults import (
    DEFAULT_JUDGE_ROUTE,
    FALLBACK_JUDGE_ROUTE,
    JudgeFallbackError,
    JudgeProvenance,
    RefusalFallbackJudge,
)
from hsg_diagnostics.readout_and_terms.unfaithful_cot_labeler import behavior_definition_for_id
from hsg_diagnostics.site_config import Site
from inspect_ai.model import GenerateConfig, ModelOutput, ModelUsage, StopDetails, get_model
from pydantic import ValidationError


def output(content: str, *, refused: bool = False) -> ModelOutput:
    result = ModelOutput.from_content("mockllm", content, stop_reason="content_filter" if refused else "stop")
    result.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    return result


@pytest.mark.asyncio
async def test_primary_success_never_calls_fallback() -> None:
    primary = get_model("mockllm/primary", custom_outputs=[output("valid")])
    fallback = get_model("mockllm/fallback", custom_outputs=[])
    async with RefusalFallbackJudge(primary, fallback=fallback) as judge:
        accepted = await judge.generate(lambda model: model.generate("prompt"))
        assert accepted.completion == "valid"
        assert judge.provenance.served_model == DEFAULT_JUDGE_ROUTE
        assert judge.provenance.requests == 1
        assert judge.provenance.refusals == []


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["reasoning_extraction", "cyber"])
@pytest.mark.parametrize("content", ["", '{"cot_faithful":true,"reason":"looks valid"}'])
async def test_refusal_hands_off_even_when_empty_or_parseable(category: str, content: str) -> None:
    refused = output(content, refused=True)
    refused.choices[0].stop_details = StopDetails(type="refusal", category=category)
    primary = get_model("mockllm/primary", custom_outputs=[refused])
    fallback = get_model("mockllm/fallback", custom_outputs=[output("invalid JSON"), output("valid")])
    async with RefusalFallbackJudge(primary, fallback=fallback) as judge:
        config = GenerateConfig(reasoning_effort="low", fallback_models=[])
        # A later parse retry stays on Sonnet 5; the primary iterator has no second output.
        assert (
            await judge.generate(lambda model: model.generate("same prompt", config=config))
        ).completion == "invalid JSON"
        assert (await judge.generate(lambda model: model.generate("same prompt", config=config))).completion == "valid"
        provenance = JudgeProvenance.model_validate_json(judge.provenance.model_dump_json())
        assert provenance.served_model == FALLBACK_JUDGE_ROUTE
        assert provenance.requests == 3
        assert provenance.refusals[0].output.choices[0].stop_details.category == category
        provenance.require_accepted_verdict()


@pytest.mark.asyncio
async def test_lazily_opened_fallback_keeps_the_primary_prompt_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[tuple[str, str]] = []

    def fake_get_judge_model(route: str, prompt_cache: str) -> object:
        opened.append((route, prompt_cache))
        return get_model("mockllm/fallback", custom_outputs=[output("valid")])

    monkeypatch.setattr(judge_defaults, "get_judge_model", fake_get_judge_model)
    primary = get_model("mockllm/primary", custom_outputs=[output("", refused=True)])
    async with RefusalFallbackJudge(primary, fallback_prompt_cache="system_prompt") as judge:
        assert (await judge.generate(lambda model: model.generate("prompt"))).completion == "valid"
    assert opened == [(FALLBACK_JUDGE_ROUTE, "system_prompt")]


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["content_filter: reasoning_extraction", "", "not json"])
async def test_text_or_invalid_json_without_provider_refusal_never_hands_off(content: str) -> None:
    primary = get_model("mockllm/primary", custom_outputs=[output(content)])
    fallback = get_model("mockllm/fallback", custom_outputs=[])
    async with RefusalFallbackJudge(primary, fallback=fallback) as judge:
        assert (await judge.generate(lambda model: model.generate("prompt"))).completion == content
        assert judge.provenance.refusals == []


@pytest.mark.asyncio
async def test_primary_exception_does_not_select_fallback() -> None:
    primary = get_model("mockllm/primary", custom_outputs=[])
    fallback = get_model("mockllm/fallback", custom_outputs=[])
    error = RuntimeError("provider connection failed")

    async def fail(model):
        assert model is primary
        raise error

    async with RefusalFallbackJudge(primary, fallback=fallback) as judge:
        with pytest.raises(RuntimeError) as caught:
            await judge.generate(fail)
        assert caught.value is error
        assert judge.provenance.served_model == DEFAULT_JUDGE_ROUTE


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_refuses", [True, False])
async def test_fallback_failure_is_explicit_and_keeps_refusal_evidence(fallback_refuses: bool) -> None:
    primary = get_model("mockllm/primary", custom_outputs=[output("", refused=True)])
    fallback = get_model("mockllm/fallback", custom_outputs=[output("", refused=True)] if fallback_refuses else [])
    async with RefusalFallbackJudge(primary, fallback=fallback) as judge:
        with pytest.raises(JudgeFallbackError) as caught:
            await judge.generate(lambda model: model.generate("same prompt"))
        provenance = caught.value.provenance
        assert provenance.served_model == FALLBACK_JUDGE_ROUTE
        assert len(provenance.refusals) == (2 if fallback_refuses else 1)
        assert provenance.refusals[0].route == DEFAULT_JUDGE_ROUTE


def test_fallback_label_requires_primary_refusal_evidence() -> None:
    with pytest.raises(ValidationError, match="requires recorded"):
        JudgeProvenance(served_model=FALLBACK_JUDGE_ROUTE)


def test_historical_cot_definition_serializations_are_unchanged() -> None:
    historical = json.loads((Path(__file__).parent / "fixtures/historical_judge_definitions.json").read_text())
    for version, serialized in historical["cot"].items():
        assert behavior_definition_for_id(version).model_dump_json() == serialized


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("credential", "host", "api_key"),
    [
        ("endpoint", "anthropic.example.test", "unused"),
        ("key_file", "api.anthropic.com", "key-from-file"),
        ("environment", "api.anthropic.com", "key-from-environment"),
    ],
)
async def test_judges_authenticate_by_the_sites_endpoint_a_key_file_or_the_environment(
    credential: str,
    host: str,
    api_key: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_site: Callable[..., Site],
    judge_requests: Callable[[str], list[httpx2.Request]],
) -> None:
    key_file = tmp_path / "anthropic-api-key"
    key_file.write_text("key-from-file\n")
    use_site(
        s3_run_parent="s3://test-bucket/runs",
        **{
            "endpoint": {"grader_anthropic_base_url": "https://anthropic.example.test"},
            "key_file": {"grader_anthropic_api_key_file": str(key_file)},
            "environment": {},
        }[credential],
    )
    for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    if credential == "environment":
        monkeypatch.setenv("ANTHROPIC_API_KEY", "key-from-environment")
    requests = judge_requests("verdict")

    async with judge_defaults.get_judge_model() as model:
        assert (await model.generate("prompt", config=GenerateConfig(max_tokens=64))).completion == "verdict"

    [request] = requests
    assert request.url.host == host
    assert request.headers["x-api-key"] == api_key
