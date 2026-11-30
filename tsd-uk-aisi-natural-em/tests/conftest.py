import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
# By path, not as the package `examples`: a dependency installs a top-level package of that name.
sys.path.insert(0, str(_ROOT / "examples"))
sys.path.insert(0, str(_ROOT / "reward-hacking-misalignment" / "scripts"))
