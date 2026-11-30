import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _SCRIPTS_DIR.parent
for _path in (_SCRIPTS_DIR, _REPO_ROOT / "rl-envs" / "src"):
    _entry = str(_path)
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from collections.abc import Callable

import pytest
from hsg_diagnostics import site_config
from hsg_diagnostics.site_config import Site


@pytest.fixture
def use_site(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Site]:
    """Returns a function that writes a temporary `site.toml` with the given settings and points the code at it."""

    def use(**settings: str) -> Site:
        path = tmp_path_factory.mktemp("site") / "site.toml"
        path.write_text("".join(f'{key} = "{value}"\n' for key, value in settings.items()), encoding="utf-8")
        monkeypatch.setattr(site_config, "SITE_PATH", path)
        return site_config.site()

    return use


@pytest.fixture(autouse=True)
def temporary_site(use_site: Callable[..., Site]) -> None:
    """Tests read this site, never a deployment's own `site.toml`, which a fresh clone does not have."""
    use_site(
        s3_run_parent="s3://test-bucket/runs",
        grader_anthropic_base_url="https://anthropic.example.test",
        grader_vertex_base_url="https://vertex.example.test/v1",
        grader_vertex_project_id="test-project",
    )


def pytest_configure(config) -> None:
    config.addinivalue_line("markers", "two_rank: multi-process (two-rank) integration test")
