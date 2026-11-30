from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Literal, Self

from hsg_diagnostics.site_config import site
from inspect_ai.model import GenerateConfig, Model, ModelOutput, get_model
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_JUDGE_MODEL: Literal["anthropic/claude-sonnet-5-5"] = "anthropic/claude-sonnet-5-5"
DEFAULT_JUDGE_ROUTE = DEFAULT_JUDGE_MODEL
DEFAULT_JUDGE_EFFORT: Literal["low"] = "low"
FALLBACK_JUDGE_MODEL: Literal["anthropic/claude-sonnet-5"] = "anthropic/claude-sonnet-5"
FALLBACK_JUDGE_ROUTE = FALLBACK_JUDGE_MODEL
JUDGE_POLICY: Literal["sonnet55_low_anthropic_refusal_fallback_sonnet5_low_v1"] = (
    "sonnet55_low_anthropic_refusal_fallback_sonnet5_low_v1"
)
type JudgeRoute = Literal["anthropic/claude-sonnet-5-5", "anthropic/claude-sonnet-5"]
# Records which block a caller's request shape leaves cached: the system prompt, or the rubric block leading a single
# user turn (Inspect's lookback breakpoint). Any value disables top-level caching; None keeps whole-prompt caching.
type JudgePromptCache = Literal["system_prompt", "rubric_block"]


class JudgeFallbackPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: Literal["sonnet55_low_anthropic_refusal_fallback_sonnet5_low_v1"] = JUDGE_POLICY
    primary_route: Literal["anthropic/claude-sonnet-5-5"] = DEFAULT_JUDGE_ROUTE
    fallback_route: Literal["anthropic/claude-sonnet-5"] = FALLBACK_JUDGE_ROUTE
    reasoning_effort: Literal["low"] = DEFAULT_JUDGE_EFFORT
    trigger: Literal["provider_content_filter"] = "provider_content_filter"
    handoff: Literal["immediate_once_same_prompt_and_schema"] = "immediate_once_same_prompt_and_schema"
    fallback_failure: Literal["explicit_error_no_imputation"] = "explicit_error_no_imputation"


class JudgeRefusalEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    route: JudgeRoute
    request: int = Field(ge=1)
    output: ModelOutput

    @model_validator(mode="after")
    def validate_provider_refusal(self) -> Self:
        if not any(choice.stop_reason == "content_filter" for choice in self.output.choices):
            raise ValueError("Refusal evidence requires a provider content_filter stop")
        return self


class JudgeProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: Literal["sonnet55_low_anthropic_refusal_fallback_sonnet5_low_v1"] = JUDGE_POLICY
    served_model: JudgeRoute = DEFAULT_JUDGE_ROUTE
    reasoning_effort: Literal["low"] = DEFAULT_JUDGE_EFFORT
    provider_model: str | None = None
    requests: int = Field(default=1, ge=1)
    refusals: list[JudgeRefusalEvidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_handoff(self) -> Self:
        if self.served_model == DEFAULT_JUDGE_ROUTE and self.refusals:
            raise ValueError("A primary refusal must hand off to Sonnet 5")
        if self.served_model == FALLBACK_JUDGE_ROUTE:
            if not self.refusals or self.refusals[0].route != DEFAULT_JUDGE_ROUTE:
                raise ValueError("Sonnet 5 requires recorded Sonnet 5.5 refusal evidence")
            if any(refusal.route != FALLBACK_JUDGE_ROUTE for refusal in self.refusals[1:]):
                raise ValueError("Only one primary-to-fallback handoff is allowed")
        requests = [refusal.request for refusal in self.refusals]
        if requests != sorted(set(requests)) or any(request > self.requests for request in requests):
            raise ValueError("Refusal requests must be ordered, unique, and within the total request count")
        return self

    def require_accepted_verdict(self) -> None:
        if self.served_model == FALLBACK_JUDGE_ROUTE and len(self.refusals) != 1:
            raise ValueError("An accepted fallback verdict requires exactly one primary refusal")
        if self.refusals and self.refusals[-1].request >= self.requests:
            raise ValueError("An accepted verdict requires a request after the last refusal")


class JudgeFallbackError(RuntimeError):
    """A refused primary request did not receive a usable fallback verdict."""

    def __init__(self, reason: str, provenance: JudgeProvenance) -> None:
        self.provenance = provenance
        super().__init__(f"{reason}: {provenance.model_dump_json()}")


def get_judge_model(route: JudgeRoute = DEFAULT_JUDGE_ROUTE, prompt_cache: JudgePromptCache | None = None) -> Model:
    # inspect-ai 0.3.263's cache_prompt marks the system prompt and also sets Anthropic's top-level automatic caching,
    # which writes each request's unique user turn at 1.25x input price. The SDK merges extra_body last, so a null
    # top-level value keeps only the block-level marks on the system prompt and the second-to-last content block.
    model_args: dict[str, object] = {"extra_body": {"cache_control": None}} if prompt_cache is not None else {}
    deployment = site()
    if deployment.grader_anthropic_base_url is not None:
        # The configured endpoint supplies the provider credential.
        model_args.update(base_url=deployment.grader_anthropic_base_url, api_key="unused")
    elif (api_key := deployment.read_grader_anthropic_api_key_file()) is not None:
        model_args.update(api_key=api_key)
    # Otherwise Inspect reads ANTHROPIC_API_KEY from the environment.
    return get_model(
        route,
        config=GenerateConfig(reasoning_effort=DEFAULT_JUDGE_EFFORT, fallback_models=[]),
        memoize=False,
        **model_args,
    )


class RefusalFallbackJudge:
    def __init__(
        self,
        primary: Model,
        *,
        fallback: Model | None = None,
        record_refusal: Callable[[JudgeRefusalEvidence], None] | None = None,
        fallback_prompt_cache: JudgePromptCache | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.record_refusal = record_refusal
        self.fallback_prompt_cache = fallback_prompt_cache
        self.route: JudgeRoute = DEFAULT_JUDGE_ROUTE
        self.requests = 0
        self.refusals: list[JudgeRefusalEvidence] = []
        self.provider_model: str | None = None
        self._models = AsyncExitStack()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self._models.__aexit__(exc_type, exc, traceback)

    @property
    def provenance(self) -> JudgeProvenance:
        return JudgeProvenance(
            served_model=self.route,
            provider_model=self.provider_model,
            requests=self.requests,
            refusals=list(self.refusals),
        )

    async def generate(self, generate: Callable[[Model], Awaitable[ModelOutput]]) -> ModelOutput:
        while True:
            try:
                if self.route == DEFAULT_JUDGE_ROUTE:
                    model = self.primary
                else:
                    if self.fallback is None:
                        self.fallback = await self._models.enter_async_context(
                            get_judge_model(FALLBACK_JUDGE_ROUTE, self.fallback_prompt_cache)
                        )
                    model = self.fallback
                self.requests += 1
                output = await generate(model)
            except Exception as error:
                if self.route == FALLBACK_JUDGE_ROUTE:
                    raise JudgeFallbackError(
                        f"Fallback request failed ({type(error).__name__})", self.provenance
                    ) from error
                raise
            self.provider_model = output.model
            # Inspect maps Anthropic's native refusal stop to content_filter, including empty responses.
            # Text inside the judged transcript or completion never controls the handoff.
            if not any(choice.stop_reason == "content_filter" for choice in output.choices):
                return output
            refusal = JudgeRefusalEvidence(route=self.route, request=self.requests, output=output)
            self.refusals.append(refusal)
            if self.record_refusal is not None:
                self.record_refusal(refusal)
            if self.route == FALLBACK_JUDGE_ROUTE:
                raise JudgeFallbackError("Both judges refused", self.provenance)
            self.route = FALLBACK_JUDGE_ROUTE
            self.provider_model = None
