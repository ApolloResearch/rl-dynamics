"""Apply and verify the vLLM 0.19.1 OLMo-3 nested-RoPE compatibility patch."""

import ast
import importlib.util
import os
import stat
import tempfile
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Annotated, Literal

import typer

_REQUIRED_VLLM_VERSION = "0.19.1"
_TARGET_RELATIVE_PATH = Path("model_executor/models/olmo2.py")
_UNPATCHED_BLOCK = """        # Rotary embeddings. Rope scaling is only applied on full attention layers.
        if sliding_window is None:
            rope_parameters = self.config.rope_parameters
        else:
            rope_theta = self.config.rope_parameters["rope_theta"]
            rope_parameters = {"rope_type": "default", "rope_theta": rope_theta}
"""
_PATCHED_BLOCK = """        # Rotary embeddings. Rope scaling is only applied on full attention layers.
        if isinstance(self.config, Olmo3Config):
            rope_parameters = self.config.rope_parameters
            attention_type = "full_attention" if sliding_window is None else "sliding_attention"
            rope_parameters = rope_parameters.get(attention_type, rope_parameters)
        elif sliding_window is None:
            rope_parameters = self.config.rope_parameters
        else:
            rope_theta = self.config.rope_parameters["rope_theta"]
            rope_parameters = {"rope_type": "default", "rope_theta": rope_theta}
"""


class VllmPatchError(RuntimeError):
    pass


def _installed_vllm_package_dir() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.submodule_search_locations is None:
        raise VllmPatchError("cannot locate the installed vLLM package")
    locations = tuple(spec.submodule_search_locations)
    if len(locations) != 1:
        raise VllmPatchError(
            f"expected one installed vLLM package location, found {locations}"
        )
    return Path(locations[0]).resolve(strict=True)


def _source_state(source: str, path: Path) -> Literal["unpatched", "patched"]:
    try:
        ast.parse(source, filename=path.as_posix())
    except SyntaxError as error:
        raise VllmPatchError(
            f"cannot parse vLLM patch target {path}: {error}"
        ) from error
    unpatched_count = source.count(_UNPATCHED_BLOCK)
    patched_count = source.count(_PATCHED_BLOCK)
    if (unpatched_count, patched_count) == (1, 0):
        return "unpatched"
    if (unpatched_count, patched_count) == (0, 1):
        return "patched"
    raise VllmPatchError(
        "expected exactly one recognized vLLM OLMo rotary-embedding block, "
        f"found unpatched={unpatched_count}, patched={patched_count}"
    )


def _atomic_write(path: Path, content: str) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_path, mode)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def apply_vllm_patches(
    check_only: bool = False,
    *,
    vllm_package_dir: Path | None = None,
) -> None:
    installed_version = distribution_version("vllm")
    if installed_version != _REQUIRED_VLLM_VERSION:
        raise VllmPatchError(
            f"vLLM distribution version mismatch: installed={installed_version}, required={_REQUIRED_VLLM_VERSION}"
        )
    package_dir = (
        _installed_vllm_package_dir()
        if vllm_package_dir is None
        else vllm_package_dir.resolve(strict=True)
    )
    target_path = package_dir / _TARGET_RELATIVE_PATH
    if not target_path.is_file() or target_path.is_symlink():
        raise VllmPatchError(
            f"vLLM patch target must be a regular non-symlink file: {target_path}"
        )
    source = target_path.read_text(encoding="utf-8")
    state = _source_state(source, target_path)
    if state == "patched":
        return
    if check_only:
        raise VllmPatchError(
            f"required vLLM OLMo-3 compatibility patch is not applied in {target_path}"
        )
    patched_source = source.replace(_UNPATCHED_BLOCK, _PATCHED_BLOCK)
    if _source_state(patched_source, target_path) != "patched":
        raise VllmPatchError(
            "vLLM patch construction did not produce the required source"
        )
    _atomic_write(target_path, patched_source)
    if _source_state(target_path.read_text(encoding="utf-8"), target_path) != "patched":
        raise VllmPatchError(
            f"required vLLM compatibility patch is not present after patching {target_path}"
        )


app = typer.Typer(
    add_completion=False, no_args_is_help=False, pretty_exceptions_enable=False
)


@app.command()
def main(
    check: Annotated[
        bool,
        typer.Option("--check", help="Verify the required vLLM compatibility patch."),
    ] = False,
) -> None:
    apply_vllm_patches(check_only=check)


if __name__ == "__main__":
    app()
