import ast
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "reward-hacking-misalignment" / "scripts"
# The roots the examples put on sys.path (predict_behavior_change.py): keep the two in step.
_OWN_ROOTS = [_SCRIPTS, _ROOT / "reward-hacking-misalignment" / "rl-envs" / "src"]
_CONSTRAINTS = _SCRIPTS / "hsg_diagnostics" / "environment_setup" / "configs" / "constraints_hsg.txt"
_REQUIREMENTS = _ROOT / "examples" / "requirements.txt"
# Packages whose import name is not their requirement's name.
_IMPORT_NAMES = {"pyyaml": "yaml"}


def _pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in path.read_text().splitlines():
        requirement = line.split("#", maxsplit=1)[0].strip()
        if "==" in requirement:
            name, version = requirement.split("==", maxsplit=1)
            # A build tag ("+cpu", "+cu129") names a build of the same version.
            pins[name.strip().lower()] = version.split("+", maxsplit=1)[0].strip()
    return pins


def _own_files(module: str) -> list[Path]:
    """The files that importing ``module`` runs, if it is one of the project's own."""
    files: list[Path] = []
    parts = module.split(".")
    for root in _OWN_ROOTS:
        for depth in range(1, len(parts) + 1):
            path = root.joinpath(*parts[:depth])
            files += [file for file in (path.with_suffix(".py"), path / "__init__.py") if file.is_file()]
    return files


def _imports_at_load(file: Path) -> set[str]:
    """What a file imports when it is loaded: its top-level import statements, not those inside a function or an if."""
    modules: set[str] = set()
    for node in ast.parse(file.read_text()).body:
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return modules


def test_examples_pin_the_training_environments_versions() -> None:
    training = _pins(_CONSTRAINTS)
    examples = _pins(_REQUIREMENTS)

    assert "torch" in examples
    assert examples == {name: training[name] for name in examples}


def test_examples_requirements_cover_what_the_example_imports() -> None:
    third_party: set[str] = set()
    seen: set[Path] = set()
    pending = sorted((_ROOT / "examples").glob("*.py"))
    while pending:
        file = pending.pop()
        if file in seen:
            continue
        seen.add(file)
        for module in _imports_at_load(file):
            if own_files := _own_files(module):
                pending += own_files
            elif (top_level := module.split(".", maxsplit=1)[0]) not in sys.stdlib_module_names:
                third_party.add(top_level)

    required = {_IMPORT_NAMES.get(name, name) for name in _pins(_REQUIREMENTS)}
    # The examples reach einops only through the trainer's archive module: finding it shows that the walk follows
    # the code.
    assert "einops" in third_party
    assert third_party <= required
