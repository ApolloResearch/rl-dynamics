"""Create and check the explicit Python environment used by an HSG launch."""

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self

import typer
import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

SYSTEM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def _parse_path(value: object) -> Path:
    if isinstance(value, Path):
        return value
    if type(value) is not str or not value or "\x00" in value:
        raise ValueError("environment paths must be nonempty strings without null bytes")
    return Path(value)


RequestPath = Annotated[Path, BeforeValidator(_parse_path)]


class EnvironmentSetupError(RuntimeError):
    pass


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class EnvironmentSetupRequest(_FrozenModel):
    schema_version: Literal[1]
    format: Literal["aisi_hsg_environment_setup_v1"]
    project_dir: RequestPath
    virtual_env: RequestPath
    hf_home: RequestPath
    constraints_file: RequestPath
    uv_executable: RequestPath
    python_version: Literal["3.12.3"]
    expected_cuda_devices: Literal[8]
    minimum_free_bytes: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_paths(self) -> Self:
        for name in ("project_dir", "virtual_env", "hf_home", "constraints_file", "uv_executable"):
            path = getattr(self, name)
            if not path.is_absolute() or ".." in path.parts:
                raise ValueError(f"{name} must be an absolute path without parent traversal")
            if path.resolve(strict=False) != path:
                raise ValueError(f"{name} must use its canonical resolved path")
        if self.virtual_env.parent == self.virtual_env:
            raise ValueError("virtual_env must not be the filesystem root")
        if self.virtual_env.is_relative_to(self.project_dir) or self.project_dir.is_relative_to(self.virtual_env):
            raise ValueError("virtual_env and project_dir must be disjoint")
        if self.virtual_env.is_relative_to(self.hf_home) or self.hf_home.is_relative_to(self.virtual_env):
            raise ValueError("virtual_env and hf_home must be disjoint")
        if not self.constraints_file.is_relative_to(self.project_dir):
            raise ValueError("constraints_file must be inside project_dir")
        return self

    @property
    def python_interpreter(self) -> Path:
        return self.virtual_env / "bin" / "python"

    @property
    def trl_executable(self) -> Path:
        return self.virtual_env / "bin" / "trl"


class Command(_FrozenModel):
    label: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    argv: tuple[str, ...] = Field(min_length=1)
    cwd: Path
    environment: Mapping[str, str]

    @model_validator(mode="after")
    def validate_command(self) -> Self:
        if not Path(self.argv[0]).is_absolute():
            raise ValueError("command executable must be absolute")
        if not self.cwd.is_absolute():
            raise ValueError("command cwd must be absolute")
        if any(not argument or "\x00" in argument for argument in self.argv):
            raise ValueError("command arguments must be nonempty and contain no null bytes")
        return self


class CommandRunner(Protocol):
    def run(self, command: Command) -> None: ...


class SubprocessCommandRunner:
    def run(self, command: Command) -> None:
        result = subprocess.run(
            command.argv,
            cwd=command.cwd,
            env=dict(command.environment),
            check=False,
            text=True,
            capture_output=True,
        )
        if result.returncode != 0:
            raise EnvironmentSetupError(
                f"environment command {command.label!r} exited {result.returncode}: "
                f"stdout={result.stdout!r}, stderr={result.stderr!r}"
            )


class EnvironmentSetupResult(_FrozenModel):
    virtual_env: Path
    python_interpreter: Path
    hf_home: Path
    commands_run: tuple[str, ...]


def _environment(request: EnvironmentSetupRequest) -> dict[str, str]:
    pythonpath = os.pathsep.join(
        (
            (request.project_dir / "scripts").as_posix(),
            (request.project_dir / "rl-envs" / "src").as_posix(),
        )
    )
    return {
        "HOME": Path.home().resolve().as_posix(),
        "PATH": SYSTEM_PATH,
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": pythonpath,
        "HF_HOME": request.hf_home.as_posix(),
        "HF_HUB_CACHE": (request.hf_home / "hub").as_posix(),
        "HF_DATASETS_CACHE": (request.hf_home / "datasets").as_posix(),
        "TRANSFORMERS_CACHE": (request.hf_home / "transformers").as_posix(),
        "HF_XET_HIGH_PERFORMANCE": "1",
        "UV_EXTRA_INDEX_URL": "https://download.pytorch.org/whl/cu129",
        "UV_INDEX_STRATEGY": "unsafe-best-match",
    }


def _command(
    request: EnvironmentSetupRequest,
    label: str,
    argv: tuple[str, ...],
    environment: Mapping[str, str],
) -> Command:
    return Command(label=label, argv=argv, cwd=request.project_dir, environment=environment)


def _require_inputs(request: EnvironmentSetupRequest) -> None:
    if not request.project_dir.is_dir():
        raise EnvironmentSetupError(f"project_dir is not a directory: {request.project_dir}")
    if not request.constraints_file.is_file():
        raise EnvironmentSetupError(f"constraints_file is not a file: {request.constraints_file}")
    if not request.uv_executable.is_file():
        raise EnvironmentSetupError(f"uv_executable is not a file: {request.uv_executable}")
    if request.virtual_env.exists() or request.virtual_env.is_symlink():
        raise EnvironmentSetupError(f"virtual_env must not exist before setup: {request.virtual_env}")
    request.virtual_env.parent.mkdir(parents=True, exist_ok=True)
    request.hf_home.mkdir(parents=True, exist_ok=True)
    free_bytes = os.statvfs(request.virtual_env.parent).f_bavail * os.statvfs(request.virtual_env.parent).f_frsize
    if free_bytes < request.minimum_free_bytes:
        raise EnvironmentSetupError(
            f"environment filesystem has {free_bytes} free bytes, below required {request.minimum_free_bytes}"
        )


def setup_environment(
    request: EnvironmentSetupRequest,
    runner: CommandRunner | None = None,
) -> EnvironmentSetupResult:
    _require_inputs(request)
    command_runner = SubprocessCommandRunner() if runner is None else runner
    environment = _environment(request)
    commands = (
        _command(
            request,
            "check-uv-version",
            (request.uv_executable.as_posix(), "--version", "--quiet"),
            environment,
        ),
        _command(
            request,
            "create-environment",
            (
                request.uv_executable.as_posix(),
                "venv",
                "--python",
                request.python_version,
                request.virtual_env.as_posix(),
            ),
            environment,
        ),
        _command(
            request,
            "install-constraints",
            (
                request.uv_executable.as_posix(),
                "pip",
                "sync",
                "--python",
                request.python_interpreter.as_posix(),
                request.constraints_file.as_posix(),
            ),
            environment,
        ),
        _command(
            request,
            "apply-trl-workaround",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-m",
                "hsg_diagnostics.environment_setup.trl_patches",
            ),
            environment,
        ),
        _command(
            request,
            "apply-trl-lora-generation",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-m",
                "hsg_diagnostics.environment_setup.trl_lora_patches",
            ),
            environment,
        ),
        _command(
            request,
            "apply-vllm-olmo3-compatibility",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-m",
                "hsg_diagnostics.environment_setup.vllm_patches",
            ),
            environment,
        ),
        _command(
            request,
            "check-packages",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-c",
                (
                    "import importlib.metadata as metadata; "
                    "expected = {'transformers': '5.15.0', 'trl': '1.7.1', 'vllm': '0.19.1', "
                    "'safetensors': '0.8.0'}; "
                    "actual = {name: metadata.version(name) for name in expected}; "
                    "assert actual == expected, (actual, expected)"
                ),
            ),
            environment,
        ),
        _command(
            request,
            "check-runtime",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-c",
                (
                    "import sys, torch, transformers, trl, vllm; "
                    f"assert sys.version_info[:3] == (3, 12, 3); "
                    f"assert torch.cuda.device_count() == {request.expected_cuda_devices}"
                ),
            ),
            environment,
        ),
        _command(
            request,
            "check-olmo3-rope",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-m",
                "hsg_diagnostics.olmo3_rope",
            ),
            environment,
        ),
        _command(
            request,
            "check-trl-workaround",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-m",
                "hsg_diagnostics.environment_setup.trl_patches",
                "--check",
            ),
            environment,
        ),
        _command(
            request,
            "check-trl-lora-generation",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-m",
                "hsg_diagnostics.environment_setup.trl_lora_patches",
                "--check",
            ),
            environment,
        ),
        _command(
            request,
            "check-vllm-olmo3-compatibility",
            (
                request.python_interpreter.as_posix(),
                "-B",
                "-m",
                "hsg_diagnostics.environment_setup.vllm_patches",
                "--check",
            ),
            environment,
        ),
    )
    for command in commands:
        command_runner.run(command)
    return EnvironmentSetupResult(
        virtual_env=request.virtual_env,
        python_interpreter=request.python_interpreter,
        hf_home=request.hf_home,
        commands_run=tuple(command.label for command in commands),
    )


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


def load_environment_setup_request(path: Path) -> EnvironmentSetupRequest:
    resolved_path = path.expanduser().resolve(strict=True)
    payload = yaml.load(resolved_path.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
    return EnvironmentSetupRequest.model_validate(payload)


app = typer.Typer(add_completion=False, no_args_is_help=True, pretty_exceptions_enable=False)


@app.command("setup")
def setup_command(request: Annotated[Path, typer.Option("--request", exists=True, dir_okay=False)]) -> None:
    result = setup_environment(load_environment_setup_request(request))
    typer.echo(result.model_dump_json())


if __name__ == "__main__":
    app()
