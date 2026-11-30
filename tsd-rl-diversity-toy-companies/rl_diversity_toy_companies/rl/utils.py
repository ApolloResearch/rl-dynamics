from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

import torch
from transformers import PreTrainedTokenizerBase


@runtime_checkable
class SupportsTrainingModel(Protocol):
    def __call__(self, *args: object, **kwargs: object) -> object: ...

    def train(self, mode: bool = True) -> SupportsTrainingModel: ...

    def parameters(self) -> Iterator[torch.nn.Parameter]: ...

    def zero_grad(self, set_to_none: bool = False) -> None: ...

    def save_pretrained(self, save_directory: str | Path, **kwargs: object) -> None: ...

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, torch.nn.Parameter]]: ...


def as_torch_module(model: SupportsTrainingModel) -> torch.nn.Module:
    return cast(torch.nn.Module, model)


def get_model_device(model: SupportsTrainingModel) -> torch.device:
    return next(model.parameters()).device


def get_pad_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    pad_token_id = tokenizer.pad_token_id
    if isinstance(pad_token_id, int):
        return pad_token_id

    eos_token_id = tokenizer.eos_token_id
    if isinstance(eos_token_id, int):
        return eos_token_id
    if pad_token_id is not None:
        raise TypeError(f"Unsupported pad_token_id type: {type(pad_token_id).__name__}")
    if eos_token_id is not None:
        raise TypeError(f"Unsupported eos_token_id type: {type(eos_token_id).__name__}")
    raise ValueError("Tokenizer must define pad_token_id or eos_token_id")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    # allow_nan=False: a NaN/Inf value must fail the writer loudly instead of producing a file
    # that Python round-trips but strict JSON consumers reject.
    atomic_write_text(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def coerce_float(value: object) -> float:
    if isinstance(value, bool | int | float):
        return float(value)
    raise TypeError(f"Expected numeric value, got {type(value).__name__}")


def metadata_float(metadata: Mapping[str, object], key: str) -> float:
    return coerce_float(metadata[key])
