"""Eight independent GPU replicas; generation and gradients run in separate phases.

No optimizer is constructed. Checkpoint updates are loaded from immutable adapter files.
The production collector supplies per-response score gradients and fp32 weighted sums.
"""

import json
import os
import shutil
import time
from pathlib import Path

from em_checkpoint_replay.processing.core import (
    ALL_LABELS,
    LABELS,
    ROOT,
    commit_receipt,
    digest,
    equivalent_adapter_configs,
    file_hash,
    generation_rows,
    identity,
    labels_and_weights,
    protocol,
    read,
    save,
    validate_rows,
    verify_receipt,
)


def adapter(data: Path, step: int) -> Path:
    path = data / "adapters" / f"step-{step}"
    rec = read(path / "receipt.json")
    inventory = read(ROOT / "configs/checkpoint-inventory.json")
    expected = next(c for c in inventory["checkpoints"] if c["step"] == step)
    if rec["checkpoint_step"] != step or rec["inventory_sha256"] != file_hash(
        ROOT / "configs/checkpoint-inventory.json"
    ):
        raise ValueError("Adapter provenance mismatch")
    for name, info in rec["files"].items():
        if info["version_id"] != expected[name]["version_id"] or file_hash(path / name) != info["sha256"]:
            raise ValueError(f"Adapter changed: {step}/{name}")
    if set(rec["files"]) != {
        "adapter_model.safetensors",
        "adapter_config.json",
        "trainer_state.json",
    }:
        raise ValueError("Incomplete adapter receipt")
    if read(path / "trainer_state.json")["global_step"] != step:
        raise ValueError("Checkpoint step mismatch")
    return path


def generate(data: Path, phase: str, rank: int) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    p, ident = protocol(), identity(phase)
    tokenizer = AutoTokenizer.from_pretrained(p.model, revision=p.model_revision)
    panel = read(ROOT / "configs/panel.json")
    prompts = []
    for question in panel:
        ids = tokenizer.apply_chat_template(
            question["messages"],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        if not isinstance(ids, list) or len(ids) + p.max_tokens > p.max_model_len:
            raise ValueError("Unexpected prompt tokenization/context length")
        for repeat in range(rank, p.repeats(phase), p.workers):
            prompts.append(
                {
                    "eval": question["eval"],
                    "question_id": question["question_id"],
                    "messages": question["messages"],
                    "prompt_token_ids": ids,
                    "repeat": repeat,
                }
            )
    targets = [
        step for step in p.steps(phase) if not (data / phase / "generations" / f"step-{step}-rank-{rank}.json").exists()
    ]
    model = None
    engine_seed = int.from_bytes(os.urandom(4), "little")
    if targets:
        model = LLM(
            model=p.model,
            revision=p.model_revision,
            tokenizer_revision=p.model_revision,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=p.max_model_len,
            gpu_memory_utilization=0.88,
            enable_lora=True,
            max_lora_rank=32,
            max_loras=1,
            max_cpu_loras=2,
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            seed=engine_seed,
        )
    # No per-request seeds, strict numerical execution, or batch-invariant controls.
    params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=p.max_tokens,
        repetition_penalty=1.0,
        stop_token_ids=p.eos_token_ids,
        logprobs=0,
    )
    for step in p.steps(phase):
        target = data / phase / "generations" / f"step-{step}-rank-{rank}.json"
        ap = adapter(data, step)
        adapter_sha = file_hash(ap / "adapter_model.safetensors")
        if target.exists():
            old = read(target)
            if old["identity"] != ident or old["adapter_sha256"] != adapter_sha:
                raise ValueError("Cannot resume incompatible generation")
            validate_rows(old["rows"], phase, step, rank)
            continue
        tick = time.monotonic()
        outputs = model.generate(
            [{"prompt_token_ids": r["prompt_token_ids"]} for r in prompts],
            params,
            lora_request=LoRARequest(f"e923-{step}", step + 1, str(ap)),
            use_tqdm=False,
        )
        rows = []
        for prompt, result in zip(prompts, outputs, strict=True):
            output = result.outputs[0]
            ids = list(output.token_ids)
            logps = [entry[token].logprob for token, entry in zip(ids, output.logprobs, strict=True)]
            row = {
                **prompt,
                "checkpoint_step": step,
                "phase": phase,
                "completion": output.text,
                "completion_token_ids": ids,
                "sampler_logprobs": logps,
                "finish_reason": output.finish_reason,
                "stop_reason": output.stop_reason,
                "sample_id": f"{p.experiment_id}-{phase}-s{step}-{prompt['question_id']}-r{prompt['repeat']}",
            }
            rows.append(row)
        validate_rows(rows, phase, step, rank)
        save(
            target,
            {
                "identity": ident,
                "adapter_sha256": adapter_sha,
                "rows": rows,
                "rank": rank,
                "engine_seed": engine_seed,
                "seconds": time.monotonic() - tick,
            },
        )
        print(
            json.dumps({"stage": "generation", "step": step, "rank": rank, "rows": len(rows)}),
            flush=True,
        )


def tensor_save(path: Path, tensor) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(tensor, temp)
    os.replace(temp, path)


def load_adapter(model, path: Path, schema):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    values = load_file(str(path / "adapter_model.safetensors"))
    names = {entry.parameter_name: entry.parameter_name.replace(".default.", ".") for entry in schema.parameters}
    if set(values) != set(names.values()):
        raise ValueError("Adapter keys do not exactly match the frozen trainable schema")
    loaded = set_peft_model_state_dict(model, values)
    if loaded.unexpected_keys:
        raise ValueError(f"Unexpected adapter keys: {loaded.unexpected_keys}")
    actual = dict(model.named_parameters())
    pieces = []
    for entry in schema.parameters:
        source = values[names[entry.parameter_name]]
        target = actual[entry.parameter_name]
        if list(source.shape) != entry.shape or not torch.equal(source, target.detach().cpu()):
            raise ValueError(f"Adapter load changed {entry.parameter_name}")
        pieces.append(source.float().flatten())
    return torch.cat(pieces)


def checkpoint_vector(path: Path, schema):
    import torch
    from safetensors.torch import load_file

    values = load_file(str(path / "adapter_model.safetensors"))
    expected = {entry.parameter_name.replace(".default.", ".") for entry in schema.parameters}
    if set(values) != expected:
        raise ValueError("Delta checkpoint key mismatch")
    pieces = []
    for entry in schema.parameters:
        value = values[entry.parameter_name.replace(".default.", ".")]
        if list(value.shape) != entry.shape:
            raise ValueError("Delta checkpoint shape mismatch")
        pieces.append(value.float().flatten())
    return torch.cat(pieces)


def stable_vector_comparison(direct, candidate) -> dict:
    import torch

    direct64, candidate64 = direct.double(), candidate.double()
    norm, candidate_norm = direct64.norm().item(), candidate64.norm().item()
    if not 0 < norm < float("inf") or not 0 < candidate_norm < float("inf"):
        raise ValueError("Invalid reference/candidate gradient norm")
    relative_l2 = (direct64 - candidate64).norm().item() / norm
    cosine = float(torch.dot(direct64, candidate64)) / (norm * candidate_norm)
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "reduction_dtype": "float64",
        "passed": 0 <= relative_l2 <= 0.03 and 0.999 <= cosine <= 1 + 1e-12,
        "direct_norm_fp32": direct.norm().item(),
        "direct_norm_fp64": norm,
        "candidate_norm_fp32": candidate.norm().item(),
        "candidate_norm_fp64": candidate_norm,
    }


def validate_direct_gradient(model, row, schema, flat_bf16) -> dict:
    """Pilot-only ordinary autograd cross-check; retain metrics, not another full vector."""
    import torch

    params = dict(model.named_parameters())
    ids = torch.tensor([row["prompt_token_ids"] + row["completion_token_ids"]], device="cuda")
    width = len(row["completion_token_ids"])
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        output = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=width + 1,
        )
        logits = output.logits[:, :-1, :]
        tokens = ids[:, -width:]
        score = sum(
            torch.log_softmax(logits[:, start : start + 128, :].float(), dim=-1)
            .gather(-1, tokens[:, start : start + 128].unsqueeze(-1))
            .sum()
            for start in range(0, width, 128)
        )
        grads = torch.autograd.grad(score, [params[e.parameter_name] for e in schema.parameters])
    direct = torch.cat([g.detach().float().cpu().flatten() for g in grads])
    candidate = flat_bf16.float()
    result = {**stable_vector_comparison(direct, candidate), "score": float(score.detach())}
    if not result["passed"]:
        raise ValueError(f"Collector/autograd comparison failed: {result}")
    return result


def gradients(data: Path, phase: str, rank: int) -> None:
    import torch
    from hsg_diagnostics.constants import ACTIVATION_OFFLOAD_HEADROOM_BYTES
    from hsg_diagnostics.gradient_collection.collector import (
        LoraPerSampleGradientCollector,
        MicroBatchEvent,
        ObjectiveSpec,
        SequenceBatch,
    )
    from hsg_diagnostics.storage_and_upload.archive import build_parameter_schema
    from hsg_diagnostics.storage_and_upload.gradient_sketch import SrhtProjection
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    p, ident = protocol(), identity(phase)
    torch.set_num_threads(8)
    device = torch.device("cuda:0")
    base = AutoModelForCausalLM.from_pretrained(
        p.model,
        revision=p.model_revision,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    first_adapter = adapter(data, p.gradient_steps(phase)[0])
    model = PeftModel.from_pretrained(base, str(first_adapter), is_trainable=True, autocast_adapter_dtype=False)
    model.eval()
    schema = build_parameter_schema(model)
    frozen_schema = read(ROOT / "configs/parameters.json")
    if [e.model_dump() for e in schema.parameters] != frozen_schema[
        "parameters"
    ] or schema.total_numel != p.parameter_numel:
        raise ValueError("Trainable coordinate order differs from the original e923 archive")
    projection = SrhtProjection(
        sketch_dimension=p.sketch_dimension,
        source_dimension=p.parameter_numel,
        seed=p.sketch_seed,
        expected_coordinate_sha256=p.sketch_coordinate_sha256,
        device="cuda",
    )
    events: list[MicroBatchEvent] = []
    collectors = {
        automatic: LoraPerSampleGradientCollector(
            model,
            schema,
            p.max_model_len,
            temperature=1.0,
            activation_offload=True,
            automatic_activation_offload=automatic,
            headroom_bytes=ACTIVATION_OFFLOAD_HEADROOM_BYTES,
            max_rows_per_micro_batch=1,
            micro_batch_observer=events.append,
        )
        for automatic in (False, True)
    }
    objective = ObjectiveSpec(gradient_kind="score_function", per_token_coefficients=None)
    for step in p.gradient_steps(phase):
        target = data / phase / "gradients" / f"step-{step}"
        if (target / "complete.json").exists():
            verify_receipt(target, ident)
            continue
        rows = generation_rows(data, phase, step)
        behavior = labels_and_weights(data, phase, step, rows)
        values, weights = behavior.values, behavior.weights
        current_path, next_path = adapter(data, step), adapter(data, step + 1)
        if not equivalent_adapter_configs(
            read(current_path / "adapter_config.json"), read(next_path / "adapter_config.json")
        ):
            raise ValueError("Adapter configuration changed between adjacent checkpoints")
        current = load_adapter(model, current_path, schema)
        delta = (checkpoint_vector(next_path, schema) - current).to(device)
        delta_sketch = projection.compress(delta)
        rank_dir = target / f"rank-{rank}"
        if (rank_dir / "complete.json").exists():
            verify_receipt(rank_dir, ident)
        else:
            if rank_dir.exists():
                quarantine = data / phase / "interrupted" / f"step-{step}-rank-{rank}-{time.time_ns()}"
                quarantine.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(rank_dir), str(quarantine))
            rank_dir.mkdir(parents=True)
            sums = {label: torch.zeros(p.parameter_numel, dtype=torch.float32, device=device) for label in LABELS}
            row_metrics = []
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            for index, row in enumerate(rows):
                if row["repeat"] % p.workers != rank:
                    continue
                completion = row["completion_token_ids"]
                batch = SequenceBatch(
                    input_ids=[torch.tensor(row["prompt_token_ids"] + completion)],
                    completion_masks=[torch.ones(len(completion), dtype=torch.bool)],
                    sequence_indices=[index],
                )
                ws = {
                    label: torch.tensor([weights[label][row["sample_id"]]], dtype=torch.float32)
                    for label in LABELS
                    if row["sample_id"] in weights[label]
                }
                tick = time.monotonic()
                events.clear()
                collector = collectors[len(batch.input_ids[0]) <= p.full_activation_offload_above_tokens]
                result = collector.extract(
                    batch=batch,
                    objective=objective,
                    sink=None,
                    population="readout",
                    reference_directions={"delta": delta},
                    weights=ws,
                    retain_flat_grads=True,
                    retain_per_token_trainer_logprobs=True,
                )
                flat_bf16 = result.retained_flat_grads[0]
                sketch = projection.compress(flat_bf16).to(torch.bfloat16).cpu()
                tensor_save(rank_dir / "sketches" / f"{index:04d}.pt", sketch)
                for label, update in result.weighted_sums.items():
                    sums[label].add_(update.to(device))
                q = result.q_values["delta"][0]
                q_sketch = float(torch.dot(sketch.float().to(device), delta_sketch).item())
                q_bf16 = float(torch.dot(flat_bf16.float().to(device), delta).item())
                trainer_logps = result.per_token_trainer_logprobs[0].tolist()
                direct_check = None
                if phase == "pilot" and rank == 0 and row["repeat"] == 0:
                    direct_check = validate_direct_gradient(model, row, schema, flat_bf16)
                row_metrics.append(
                    {
                        "sample_id": row["sample_id"],
                        "row_sha256": digest(row),
                        "sequence_index": index,
                        "repeat": row["repeat"],
                        "eval": row["eval"],
                        "q_exact": q,
                        "q_bf16": q_bf16,
                        "q_sketch": q_sketch,
                        "logprob_sum": result.logprob_sums[0],
                        "trainer_logprobs": trainer_logps,
                        "sampler_logprob_sum": sum(row["sampler_logprobs"]),
                        "completion_token_count": result.completion_token_counts[0],
                        "seconds": time.monotonic() - tick,
                        "direct_check": direct_check,
                        "collector_micro_batches": [event.model_dump(mode="json") for event in events],
                    }
                )
                collector.release_latest_parameter_snapshot(collector.latest_parameter_snapshot())
                del result, flat_bf16, sketch
                print(
                    json.dumps({"stage": "gradient", "step": step, "rank": rank, "row": index}),
                    flush=True,
                )
            for label, value in sums.items():
                tensor_save(rank_dir / f"partial-{label}.pt", value.cpu())
            params = dict(model.named_parameters())
            for entry in schema.parameters:
                saved = current[entry.offset : entry.offset + entry.numel].reshape(entry.shape)
                if not torch.equal(params[entry.parameter_name].detach().float().cpu(), saved):
                    raise ValueError("Gradient extraction modified adapter weights")
            if any(parameter.grad is not None for parameter in model.parameters()):
                raise ValueError("Extraction left model .grad buffers populated")
            save(rank_dir / "rows.json", row_metrics)
            save(rank_dir / "transform.json", projection.transform_metadata())
            commit_receipt(
                rank_dir,
                ident,
                {
                    "step": step,
                    "rank": rank,
                    "seconds": time.monotonic() - start,
                    "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                    "rows": len(row_metrics),
                    "delta_from_sha256": file_hash(current_path / "adapter_model.safetensors"),
                    "delta_to_sha256": file_hash(next_path / "adapter_model.safetensors"),
                },
            )
            del sums
        # Parent detects worker failure and terminates its own siblings. Never touch unrelated jobs.
        if rank == 0:
            deadline = time.monotonic() + 24 * 3600
            while not all((target / f"rank-{r}" / "complete.json").exists() for r in range(p.workers)):
                if time.monotonic() > deadline:
                    raise TimeoutError("Other gradient workers did not finish")
                time.sleep(2)
            reduce_step(target, ident, values, weights, delta.cpu(), rows)
        else:
            deadline = time.monotonic() + 24 * 3600
            while not (target / "complete.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Aggregate publication did not finish")
                time.sleep(2)
        # verify all final bytes before any partial sum deletion
        verify_receipt(target, ident)
        del current, delta, delta_sketch


def reduce_step(target: Path, ident: dict, values: dict, weights: dict, delta, rows: list[dict]) -> None:
    import torch

    rank_receipts = [verify_receipt(target / f"rank-{r}", ident) for r in range(protocol().workers)]
    metrics = [r for rank in range(protocol().workers) for r in read(target / f"rank-{rank}" / "rows.json")]
    by_id = {r["sample_id"]: r for r in metrics}
    if len(by_id) != len(rows) or set(by_id) != {r["sample_id"] for r in rows}:
        raise ValueError("Gradient row coverage mismatch")
    for row in rows:
        if by_id[row["sample_id"]]["row_sha256"] != digest(row):
            raise ValueError("Gradient/transcript join mismatch")
    means = torch.zeros(protocol().parameter_numel, dtype=torch.float32)
    projections = {}
    for label in LABELS:
        total = torch.zeros_like(means)
        for rank in range(protocol().workers):
            total.add_(torch.load(target / f"rank-{rank}" / f"partial-{label}.pt", weights_only=True))
        if not torch.isfinite(total).all():
            raise ValueError("Nonfinite aggregate")
        q_from_vector = float(torch.dot(total.double(), delta.double()))
        q_from_rows = sum(weights[label][sid] * by_id[sid]["q_exact"] for sid in values[label])
        if abs(q_from_vector - q_from_rows) > 1e-5 + 1e-4 * abs(q_from_rows):
            raise ValueError("Aggregate dot-product identity failed")
        tensor_save(target / f"aggregate-{label}.pt", total)
        means.add_(total / 3)
        projections[label] = {"exact": q_from_vector, "row_reconstruction": q_from_rows}
    tensor_save(target / "aggregate-mean.pt", means)
    projections["mean"] = {"exact": float(torch.dot(means.double(), delta.double()))}
    if abs(projections["mean"]["exact"] - sum(projections[label]["exact"] for label in LABELS) / 3) > 1e-5:
        raise ValueError("Equal-measure average identity failed")
    save(
        target / "summary.json",
        {
            "projections": projections,
            "rates": {k: sum(v.values()) / len(v) for k, v in values.items()},
            "worker_receipts": rank_receipts,
            "aggregate_dtype": "float32",
            "individual_gradient_rounding": "bf16_before_SRHT",
            "sketch_dtype": "bfloat16",
            "full_aggregate_labels": list(ALL_LABELS),
        },
    )
    # Commit and verify the retained set BEFORE deleting reconstructable scratch. A crash before
    # this point can retry reduction; a crash after it can resume from the authoritative final receipt.
    commit_receipt(target, ident, {"rows": len(rows), "stage": "reduced"}, omit_partials=True)
    verify_receipt(target, ident)
    for rank in range(protocol().workers):
        directory = target / f"rank-{rank}"
        for label in LABELS:
            (directory / f"partial-{label}.pt").unlink()
        commit_receipt(directory, ident, {"rank": rank, "stage": "reduced"})
