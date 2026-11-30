"""Seal experiment files and the shared source read from this checkout before a run."""

import subprocess

from em_checkpoint_replay.processing.core import ROOT, SCRIPTS_DIR, file_hash, read, save


def main():
    files = {}
    for directory in ("configs", "processing", "tests"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.name != "bundle-manifest.json":
                files[str(path.relative_to(ROOT))] = file_hash(path)
    for name in ("README.md", "run.sh"):
        if (ROOT / name).exists():
            files[name] = file_hash(ROOT / name)
    reference = read(ROOT / "configs/source-reference.json")
    subprocess.run(["git", "merge-base", "--is-ancestor", reference["base_commit"], "HEAD"], cwd=ROOT, check=True)
    shared_files = {
        str(path.relative_to(SCRIPTS_DIR)): file_hash(path)
        for path in sorted((SCRIPTS_DIR / "hsg_diagnostics").rglob("*"))
        if path.is_file() and "tests" not in path.parts and "__pycache__" not in path.parts
    }
    save(
        ROOT / "configs/bundle-manifest.json",
        {
            "version": 2,
            "source_reference": reference,
            "files": files,
            "shared_source_files": shared_files,
        },
    )
    print(f"Sealed {len(files)} experiment files and {len(shared_files)} repository source files")


if __name__ == "__main__":
    main()
