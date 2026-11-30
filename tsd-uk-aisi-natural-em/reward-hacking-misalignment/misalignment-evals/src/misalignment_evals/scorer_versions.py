"""Select between an original scorer and its fixed ``_v2`` successor by name."""

from collections.abc import Callable

from inspect_ai.scorer import Scorer

SCORER_VERSIONS = ("v1", "v2", "v3", "v4")


def select_scorer_version(
    version: str,
    v1: Callable[[], Scorer],
    v2: Callable[[], Scorer],
    v3: Callable[[], Scorer] | None = None,
    v4: Callable[[], Scorer] | None = None,
) -> Scorer:
    if version not in SCORER_VERSIONS:
        raise ValueError(f"scorer_version must be one of {SCORER_VERSIONS}, got {version!r}")
    later = {"v3": v3, "v4": v4}
    if version in later:
        factory = later[version]
        if factory is None:
            raise ValueError(f"scorer_version {version!r} is not available for this task")
        return factory()
    return v1() if version == "v1" else v2()
