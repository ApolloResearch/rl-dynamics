"""Deployment-specific values, read from `site.toml` next to this module; see `site.example.toml`."""

import tomllib
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SITE_PATH = Path(__file__).with_name("site.toml")
SITE_EXAMPLE_PATH = Path(__file__).with_name("site.example.toml")


class Site(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Every run root, and every init checkpoint's source run, is `run_root(run_id)`. A bucket root is allowed; a
    # trailing slash is not, because `run_root` joins with `/`.
    s3_run_parent: str = Field(pattern=r"^s3://[^/]+(/.+[^/])?$")
    # How the CoT and EM judges reach Anthropic's API, one of:
    # - `grader_anthropic_base_url`: an endpoint that supplies the provider credential itself (a proxy);
    # - `grader_anthropic_api_key_file`: Anthropic's API with the key in this file;
    # - neither: Anthropic's API with the process's ANTHROPIC_API_KEY, which does not reach a launched trainer
    #   (the launcher starts it in a cleared environment), so `_require_judge_credentials` in launch.py refuses
    #   to launch.
    grader_anthropic_base_url: str | None = None
    grader_anthropic_api_key_file: Path | None = None
    # Anthropic-on-Vertex endpoint the graders of earlier runs called, and the Google project behind it. Inspect's
    # Vertex provider builds the rawPredict path beneath the base URL; the endpoint must supply the Google
    # credential itself. No current grader calls it: a deployment sets the pair to give a launched trainer the
    # environment those runs had.
    grader_vertex_base_url: str | None = None
    grader_vertex_project_id: str | None = Field(default=None, min_length=1)

    @field_validator("grader_vertex_base_url", "grader_anthropic_base_url")
    @classmethod
    def validate_grader_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("a grader base URL must be an http(s) URL with a host")
        if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
            raise ValueError("a grader base URL must not carry credentials, a query or a fragment")
        return value

    @model_validator(mode="after")
    def validate_grader_settings(self) -> Self:
        if (self.grader_vertex_base_url is None) != (self.grader_vertex_project_id is None):
            raise ValueError("grader_vertex_base_url and grader_vertex_project_id are set together or not at all")
        if self.grader_anthropic_api_key_file is not None:
            if self.grader_anthropic_base_url is not None:
                raise ValueError(
                    "grader_anthropic_api_key_file has no use with grader_anthropic_base_url, "
                    "whose endpoint supplies the credential"
                )
            if not self.grader_anthropic_api_key_file.is_absolute():
                raise ValueError("grader_anthropic_api_key_file must be an absolute path")
        return self

    def read_grader_anthropic_api_key_file(self) -> str | None:
        key_file = self.grader_anthropic_api_key_file
        if key_file is None:
            return None
        if not key_file.is_file() or not (key := key_file.read_text(encoding="utf-8").strip()):
            raise ValueError(f"grader_anthropic_api_key_file is missing or empty: {key_file}")
        return key

    def run_root(self, run_id: str) -> str:
        return f"{self.s3_run_parent}/{run_id}"


def site() -> Site:
    # Read on every call, so modules import without a site.toml.
    if not SITE_PATH.exists():
        raise FileNotFoundError(
            f"{SITE_PATH} is missing: copy {SITE_EXAMPLE_PATH.name} to {SITE_PATH.name}, fill it in and commit it"
        )
    return Site.model_validate(tomllib.loads(SITE_PATH.read_text(encoding="utf-8")))
