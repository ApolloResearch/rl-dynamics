from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
# The path prefix by which the records of Apollo's September and October 2026 runs name this package's files:
# where the package was at the time. This public copy names a stand-in for it: the records are not published, so
# the code that verifies them cannot pass here.
RECORDED_PACKAGE_PATH = Path("INTERNAL_REPO/PACKAGE")


def repo_root() -> Path:
    """The git checkout this package sits in, where runs keep `tmp/` and list their sources with git.

    Outside a checkout it is the project folder, the one that holds this package.
    """
    for parent in PACKAGE_DIR.parents:
        if (parent / ".git").exists():
            return parent
    return PACKAGE_DIR.parent


def package_path_in_repo() -> Path:
    """Where this package is inside its repository: how a run's recorded source paths begin."""
    return PACKAGE_DIR.relative_to(repo_root())
