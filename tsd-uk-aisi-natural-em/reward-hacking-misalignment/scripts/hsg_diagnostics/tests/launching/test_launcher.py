import os
import subprocess
from pathlib import Path


PROJECT_DIR = Path(__file__).parents[4]
LAUNCHER = PROJECT_DIR / "scripts" / "run_aisi_hsg_instrumented.sh"


def test_shell_launcher_is_an_exec_only_compatibility_shim() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")

    assert source.startswith("#!/usr/bin/env bash\nset -euo pipefail\n")
    assert source.count("\nexec ") == 1
    assert "python -m hsg_diagnostics.launch launch \"$@\"" in source
    for forbidden in (
        "if [[",
        "case ",
        "function ",
        "trap ",
        "tmux ",
        "aws ",
        "curl ",
        "run_failed.flag",
        "run_complete.flag",
        "vllm-serve",
        "accelerate launch",
    ):
        assert forbidden not in source


def test_shell_launcher_has_valid_bash_syntax() -> None:
    subprocess.run(["bash", "-n", LAUNCHER], check=True)


def test_shell_launcher_forwards_arguments_and_pythonpath_to_python_cli(tmp_path: Path) -> None:
    capture_path = tmp_path / "uv-invocation"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "printf '%s\\n' \"$PWD\" \"${PYTHONPATH:?}\" \"$@\" >\"${CAPTURE_PATH:?}\"\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    environment = {
        **os.environ,
        "CAPTURE_PATH": capture_path.as_posix(),
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
    }

    subprocess.run(
        [
            LAUNCHER,
            "--request",
            "/workspace/request.yaml",
            "--json",
        ],
        check=True,
        env=environment,
    )

    lines = capture_path.read_text(encoding="utf-8").splitlines()
    assert lines == [
        PROJECT_DIR.as_posix(),
        f"{PROJECT_DIR}/scripts:{PROJECT_DIR}/rl-envs/src",
        "run",
        "--active",
        "--no-sync",
        "python",
        "-m",
        "hsg_diagnostics.launch",
        "launch",
        "--request",
        "/workspace/request.yaml",
        "--json",
    ]
