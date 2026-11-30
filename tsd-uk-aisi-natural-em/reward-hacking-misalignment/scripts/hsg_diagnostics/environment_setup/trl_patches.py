"""Apply and verify the pinned TRL runtime compatibility patches."""

import ast
import importlib.util
import os
import stat
import tempfile
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Annotated, Literal

import typer

_REQUIRED_TRL_VERSION = "1.7.1"
_TARGET_RELATIVE_PATH = Path("scripts/vllm_serve.py")
_MODEL_UTILS_RELATIVE_PATH = Path("trainer/utils.py")
_PATCH_KEYWORD = "disable_custom_all_reduce"
_UNPATCHED_CONFIG_LOOKUP = '        config = AutoConfig.from_pretrained(model_id, trust_remote_code=kwargs.get("trust_remote_code", False))\n'
_PATCHED_CONFIG_LOOKUP = """        config = AutoConfig.from_pretrained(
            model_id,
            trust_remote_code=kwargs.get("trust_remote_code", False),
            revision=kwargs.get("revision"),
            local_files_only=kwargs.get("local_files_only", False),
        )
"""


class TrlPatchError(RuntimeError):
    pass


def _installed_trl_package_dir() -> Path:
    spec = importlib.util.find_spec("trl")
    if spec is None or spec.submodule_search_locations is None:
        raise TrlPatchError("cannot locate the installed TRL package")
    locations = tuple(spec.submodule_search_locations)
    if len(locations) != 1:
        raise TrlPatchError(
            f"expected one installed TRL package location, found {locations}"
        )
    return Path(locations[0]).resolve(strict=True)


def _is_named_call(call: ast.Call, name: str) -> bool:
    return isinstance(call.func, ast.Name) and call.func.id == name


def _keyword(call: ast.Call, name: str) -> tuple[ast.keyword, ...]:
    return tuple(keyword for keyword in call.keywords if keyword.arg == name)


def _target_llm_call(tree: ast.AST) -> ast.Call:
    candidates: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_named_call(node, "LLM"):
            continue
        logprobs_keywords = _keyword(node, "logprobs_mode")
        speculative_keywords = _keyword(node, "speculative_config")
        if (
            len(logprobs_keywords) == 1
            and isinstance(logprobs_keywords[0].value, ast.Constant)
            and logprobs_keywords[0].value.value == "processed_logprobs"
            and len(speculative_keywords) == 1
        ):
            candidates.append(node)
    if len(candidates) != 1:
        raise TrlPatchError(
            "expected exactly one TRL LLM call with processed log probabilities and speculative configuration, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def _source_state(
    source: str, path: Path
) -> tuple[Literal["unpatched", "patched"], ast.keyword]:
    try:
        tree = ast.parse(source, filename=path.as_posix())
    except SyntaxError as error:
        raise TrlPatchError(f"cannot parse TRL patch target {path}: {error}") from error
    call = _target_llm_call(tree)
    speculative_keyword = _keyword(call, "speculative_config")[0]
    patch_keywords = _keyword(call, _PATCH_KEYWORD)
    if not patch_keywords:
        return "unpatched", speculative_keyword
    if len(patch_keywords) != 1:
        raise TrlPatchError(f"TRL target contains duplicate {_PATCH_KEYWORD} arguments")
    value = patch_keywords[0].value
    if not isinstance(value, ast.Constant) or value.value is not True:
        raise TrlPatchError(
            f"TRL target sets {_PATCH_KEYWORD} to a value other than literal True"
        )
    return "patched", speculative_keyword


def _patched_source(source: str, path: Path, anchor: ast.keyword) -> str:
    if anchor.value.end_lineno is None:
        raise TrlPatchError(
            "Python parser did not report the end of the speculative_config argument"
        )
    lines = source.splitlines(keepends=True)
    anchor_index = anchor.value.end_lineno - 1
    if anchor_index >= len(lines):
        raise TrlPatchError(
            "TRL parser reported a speculative_config location outside the source"
        )
    anchor_line = lines[anchor.lineno - 1]
    indentation = anchor_line[: len(anchor_line) - len(anchor_line.lstrip())]
    newline = "\r\n" if anchor_line.endswith("\r\n") else "\n"
    lines.insert(anchor_index + 1, f"{indentation}{_PATCH_KEYWORD}=True,{newline}")
    patched = "".join(lines)
    state, _ = _source_state(patched, path)
    if state != "patched":
        raise TrlPatchError(
            "semantic TRL patch construction did not produce the required call"
        )
    return patched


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


def _model_utils_state(source: str, path: Path) -> Literal["unpatched", "patched"]:
    try:
        ast.parse(source, filename=path.as_posix())
    except SyntaxError as error:
        raise TrlPatchError(
            f"cannot parse TRL model-loading patch target {path}: {error}"
        ) from error
    unpatched_count = source.count(_UNPATCHED_CONFIG_LOOKUP)
    patched_count = source.count(_PATCHED_CONFIG_LOOKUP)
    if (unpatched_count, patched_count) == (1, 0):
        return "unpatched"
    if (unpatched_count, patched_count) == (0, 1):
        return "patched"
    raise TrlPatchError(
        "expected exactly one recognized TRL architecture-config lookup, "
        f"found unpatched={unpatched_count}, patched={patched_count}"
    )


def apply_trl_patches(
    check_only: bool = False,
    *,
    trl_package_dir: Path | None = None,
) -> None:
    installed_version = distribution_version("trl")
    if installed_version != _REQUIRED_TRL_VERSION:
        raise TrlPatchError(
            f"TRL distribution version mismatch: installed={installed_version}, required={_REQUIRED_TRL_VERSION}"
        )
    package_dir = (
        _installed_trl_package_dir()
        if trl_package_dir is None
        else trl_package_dir.resolve(strict=True)
    )
    target_path = package_dir / _TARGET_RELATIVE_PATH
    if not target_path.is_file() or target_path.is_symlink():
        raise TrlPatchError(
            f"TRL patch target must be a regular non-symlink file: {target_path}"
        )
    model_utils_path = package_dir / _MODEL_UTILS_RELATIVE_PATH
    if not model_utils_path.is_file() or model_utils_path.is_symlink():
        raise TrlPatchError(
            f"TRL model-loading patch target must be a regular non-symlink file: {model_utils_path}"
        )
    target_source = target_path.read_text(encoding="utf-8")
    target_state, anchor = _source_state(target_source, target_path)
    model_utils_source = model_utils_path.read_text(encoding="utf-8")
    model_utils_state = _model_utils_state(model_utils_source, model_utils_path)
    if target_state == "patched" and model_utils_state == "patched":
        return
    if check_only:
        missing = []
        if target_state != "patched":
            missing.append(target_path.as_posix())
        if model_utils_state != "patched":
            missing.append(model_utils_path.as_posix())
        raise TrlPatchError(
            f"required TRL compatibility patches are not applied in {missing}"
        )
    if target_state == "unpatched":
        _atomic_write(target_path, _patched_source(target_source, target_path, anchor))
    if model_utils_state == "unpatched":
        patched_model_utils = model_utils_source.replace(
            _UNPATCHED_CONFIG_LOOKUP, _PATCHED_CONFIG_LOOKUP
        )
        if _model_utils_state(patched_model_utils, model_utils_path) != "patched":
            raise TrlPatchError(
                "TRL model-loading patch construction did not produce the required source"
            )
        _atomic_write(model_utils_path, patched_model_utils)
    final_state, _ = _source_state(target_path.read_text(encoding="utf-8"), target_path)
    if final_state != "patched":
        raise TrlPatchError(
            f"required TRL workaround is not present after patching {target_path}"
        )
    if (
        _model_utils_state(
            model_utils_path.read_text(encoding="utf-8"), model_utils_path
        )
        != "patched"
    ):
        raise TrlPatchError(
            f"required TRL model-loading patch is not present after patching {model_utils_path}"
        )


app = typer.Typer(
    add_completion=False, no_args_is_help=False, pretty_exceptions_enable=False
)


@app.command()
def main(
    check: Annotated[
        bool, typer.Option("--check", help="Verify the required TRL workaround.")
    ] = False,
) -> None:
    apply_trl_patches(check_only=check)


if __name__ == "__main__":
    app()
