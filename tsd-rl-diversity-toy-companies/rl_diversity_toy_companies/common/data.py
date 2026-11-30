import json
from pathlib import Path
from typing import Any

import yaml


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            objects.append(json.loads(line))
    return objects


def load_yaml(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class _ApexSafeDumper(yaml.SafeDumper):
    def check_simple_key(self) -> bool:
        if isinstance(self.event, yaml.events.ScalarEvent) and self.event.value == "":
            return True
        return super().check_simple_key()


def save_yaml(
    path: str | Path,
    data: Any,
    sort_keys: bool = True,
    default_flow_style: bool | None = False,
    mkdir: bool = False,
) -> None:
    if mkdir:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, Dumper=_ApexSafeDumper, sort_keys=sort_keys, default_flow_style=default_flow_style)
