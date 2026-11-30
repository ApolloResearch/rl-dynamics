"""Reviewable CLI. `plan` and tests are offline; other commands are explicit execution stages."""

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from urllib.parse import ParseResult, urlparse

import typer
from hsg_diagnostics.site_config import site

from em_checkpoint_replay.processing.core import (
    LABELS,
    ROOT,
    SCRIPTS_DIR,
    assigned_gpu_indices,
    file_hash,
    fold_projection,
    generation_rows,
    identity,
    labels_and_weights,
    lock,
    mixed_probability,
    protocol,
    read,
    save,
    verify_bundle,
    verify_receipt,
)

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


@app.command()
def plan():
    """Offline workload and disk calculation; does not load model weights or call a grader."""
    p = protocol()
    verify_bundle()
    result = {
        "experiment_id": p.experiment_id,
        "mode": "checkpoint replay, no training",
        "phases": {},
    }
    for phase in ("pilot", "main"):
        n, updates = 2 * p.repeats(phase), len(p.gradient_steps(phase))
        per_step = n * p.sketch_dimension * 2 + 4 * p.parameter_numel * 4
        result["phases"][phase] = {
            "generation_steps": p.steps(phase),
            "gradient_steps": p.gradient_steps(phase),
            "responses_per_prompt": p.repeats(phase),
            "unique_responses_per_checkpoint": n,
            "total_unique_responses": n * len(p.steps(phase)),
            "rubric_jobs_before_retries": 2 * n * len(p.steps(phase)),
            "individual_score_gradients": n * updates,
            "gradient_archive_gib": per_step * updates / 2**30,
        }
    result["disk"] = {
        "minimum_free_gib": 1280,
        "main_gradients_gib": 720,
        "pilot_gradients_gib": 18,
        "adapters_gib_approx": 46,
        "model_cache_gib_approx": 65,
        "active_partial_sums_gib": 24,
        "note": "Remainder covers rollouts, logs, interrupted attempts and headroom; no auto-pruning of evidence",
    }
    print(json.dumps(result, indent=2))


def require_assignment(path: Path) -> dict:
    assignment = read(path)
    if assignment["hostname"] != socket.gethostname() or len(assignment["gpu_uuids"]) != 8:
        raise ValueError("Assignment must identify this host and its eight GPUs")
    end = datetime.fromisoformat(assignment["available_until_utc"])
    if end.tzinfo is None or end <= datetime.now(UTC):
        raise ValueError("Assigned compute window is absent or expired")
    if not assignment["allocation_reference"]:
        raise ValueError("Missing assigned allocation reference")
    return assignment


@app.command()
def preflight(data: Path, assignment: Path):
    """Check assigned GPU node and pinned runtime; never installs or changes another environment."""
    import psutil
    import torch

    verify_bundle()
    assigned = require_assignment(assignment)
    query = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus = [line.split(", ") for line in query.strip().splitlines()]
    if len(gpus) != 8 or {g[0] for g in gpus} != set(assigned["gpu_uuids"]):
        raise ValueError("GPU inventory differs from assignment")
    if any("B200" not in g[1] or int(g[2]) < 170 * 1024 for g in gpus):
        raise ValueError("Expected eight B200 GPUs with at least 170 GiB each")
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if active:
        raise ValueError("Assigned node already has GPU processes; inspect ownership before continuing")
    data.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(data).free < 1280 * 2**30 or psutil.virtual_memory().total < 512 * 2**30:
        raise ValueError("Need 1280 GiB free disk and 512 GiB host RAM for conservative preparation")
    expected = {
        "torch": "2.10.0+cu129",
        "vllm": "0.19.1",
        "transformers": "5.15.0",
        "peft": "0.18.1",
        "deepspeed": "0.19.2",
        "numpy": "2.2.6",
    }
    observed = {k: version(k) for k in expected}
    if observed != expected:
        raise ValueError(f"Runtime differs from frozen tested-family constraints: {observed}")
    from hsg_diagnostics.gradient_collection.collector import (
        LoraPerSampleGradientCollector,
    )

    if not callable(LoraPerSampleGradientCollector.extract):
        raise ValueError("Frozen gradient collector import failed")

    from hsg_diagnostics.environment_setup.vllm_patches import apply_vllm_patches

    apply_vllm_patches(check_only=True)
    save(
        data / "preflight.json",
        {
            "bundle_sha256": verify_bundle(),
            "assignment": assigned,
            "gpus": gpus,
            "versions": observed,
            "cuda": torch.version.cuda,
            "free_disk_bytes": shutil.disk_usage(data).free,
            "checked_utc": datetime.now(UTC).isoformat(),
        },
    )
    print("Assigned-node preflight passed")


@app.command()
def fetch(data: Path, phase: str = "pilot"):
    """Download exact S3 object versions using existing controller credentials."""
    from concurrent.futures import ThreadPoolExecutor

    import boto3
    from boto3.s3.transfer import TransferConfig

    p = protocol()
    verify_bundle()
    desired = set(p.steps(phase)) | {s + 1 for s in p.gradient_steps(phase)}
    inventory = read(ROOT / "configs/checkpoint-inventory.json")
    client = boto3.client("s3")

    def one(cell):
        directory = data / "adapters" / f"step-{cell['step']}"
        receipt_path = directory / "receipt.json"
        previous = read(receipt_path) if receipt_path.exists() else None
        directory.mkdir(parents=True, exist_ok=True)
        rec = {
            "checkpoint_step": cell["step"],
            "inventory_sha256": file_hash(ROOT / "configs/checkpoint-inventory.json"),
            "files": {},
        }
        for name in (
            "adapter_model.safetensors",
            "adapter_config.json",
            "trainer_state.json",
        ):
            info, target = cell[name], directory / name
            if previous:
                if previous["inventory_sha256"] != rec["inventory_sha256"]:
                    raise ValueError("Inventory changed during resume")
                prior = previous["files"][name]
                if prior["version_id"] != info["version_id"] or file_hash(target) != prior["sha256"]:
                    raise ValueError("Existing checkpoint is corrupt or incompatible")
            else:
                uri = urlparse(info["uri"])
                temp = target.with_suffix(".download")
                client.download_file(
                    uri.netloc,
                    uri.path.lstrip("/"),
                    str(temp),
                    ExtraArgs={"VersionId": info["version_id"]},
                    Config=TransferConfig(max_concurrency=4),
                )
                if temp.stat().st_size != info["bytes"]:
                    raise ValueError("Object size mismatch")
                os.replace(temp, target)
            rec["files"][name] = {**info, "sha256": file_hash(target)}
        if read(directory / "trainer_state.json")["global_step"] != cell["step"]:
            raise ValueError("Checkpoint identity mismatch")
        save(receipt_path, rec)

    with lock(data / "fetch.lock"), ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one, [c for c in inventory["checkpoints"] if c["step"] in desired]))
    print(f"Verified {len(desired)} checkpoints")


def require_main_gate(data: Path):
    gate = read(data / "pilot-gate.json")
    if not gate["passed"] or gate["bundle_sha256"] != verify_bundle():
        raise ValueError("Main pass requires a passing pilot for this frozen bundle")
    for name, sha in gate["evidence_sha256"].items():
        if file_hash(data / name) != sha:
            raise ValueError("Pilot evidence changed")


@app.command()
def gpu_stage(stage: str, data: Path, assignment: Path, phase: str = "pilot"):
    """Start only this experiment's eight local workers on the assigned node, with per-worker logs."""
    if stage not in {"generate", "gradients"}:
        raise ValueError(stage)
    assigned = require_assignment(assignment)
    preflight_receipt = read(data / "preflight.json")
    if preflight_receipt["assignment"] != assigned or preflight_receipt["bundle_sha256"] != verify_bundle():
        raise ValueError("Run preflight for the current assignment first")
    identity(phase)
    # vLLM 0.19.1's NVML path requires numeric CUDA_VISIBLE_DEVICES values.
    devices = assigned_gpu_indices(
        assigned["gpu_uuids"],
        subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True),
    )
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
        raise ValueError("GPU processes appeared after preflight; inspect ownership before launch")
    if phase == "main":
        require_main_gate(data)
        remaining = (datetime.fromisoformat(assigned["available_until_utc"]) - datetime.now(UTC)).total_seconds() / 3600
        estimate = read(data / "pilot-gate.json")["estimated_main_gpu_hours"]
        if estimate > 0.75 * remaining:
            raise ValueError("Remaining allocation no longer satisfies the conservative pilot runtime gate")
    children, handles = [], []
    logdir = data / phase / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    with lock(data / "gpu-stage.lock"):
        try:
            for rank in range(protocol().workers):
                handle = (logdir / f"{stage}-rank-{rank}.log").open("a")
                handles.append(handle)
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=devices[rank],
                    CUDA_DEVICE_ORDER="PCI_BUS_ID",
                    VLLM_WORKER_MULTIPROC_METHOD="spawn",
                    EM_REPLAY_GPU_UUID=assigned["gpu_uuids"][rank],
                    OMP_NUM_THREADS="8",
                    MKL_NUM_THREADS="8",
                    TOKENIZERS_PARALLELISM="false",
                    PYTHONUNBUFFERED="1",
                )
                children.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "em_checkpoint_replay.processing.replay",
                            "worker",
                            stage,
                            str(data.resolve()),
                            phase,
                            str(rank),
                        ],
                        env=env,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        cwd=SCRIPTS_DIR,
                    )
                )
            while any(c.poll() is None for c in children):
                if any(c.poll() not in (None, 0) for c in children):
                    raise RuntimeError("A GPU worker failed; see rank logs. Completed artifacts remain reusable.")
                if datetime.now(UTC) >= datetime.fromisoformat(assigned["available_until_utc"]):
                    raise RuntimeError("Assigned compute window ended")
                time.sleep(2)
            if any(c.returncode != 0 for c in children):
                raise RuntimeError("GPU worker failed")
        finally:
            for child in children:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
            for child in children:
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            for handle in handles:
                handle.close()


@app.command(hidden=True)
def worker(stage: str, data: Path, phase: str, rank: int):
    import torch

    from em_checkpoint_replay.processing import gpu

    if stage not in {"generate", "gradients"} or not 0 <= rank < 8:
        raise ValueError("Invalid worker invocation")
    if str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") != os.environ[
        "EM_REPLAY_GPU_UUID"
    ].removeprefix("GPU-"):
        raise ValueError("CUDA ordinal resolved to a different GPU than the assigned UUID")
    getattr(gpu, stage)(data, phase, rank)


@app.command()
def grade(data: Path, phase: str = "pilot"):
    """Run on the authenticated controller after syncing generation artifacts from the assigned node."""
    from em_checkpoint_replay.processing import judge

    identity(phase)
    if phase == "main":
        require_main_gate(data)
    with lock(data / "grade.lock"):
        asyncio.run(judge.grade(data, phase))


@app.command()
def analyze(data: Path, phase: str = "pilot"):
    """Exact adjacent-update predictions plus disjoint-half measurement-noise diagnostics."""
    p, ident = protocol(), identity(phase)
    all_values, all_rows, gradient_metrics, results = {}, {}, {}, []
    for step in p.steps(phase):
        rows = generation_rows(data, phase, step)
        values = labels_and_weights(data, phase, step, rows).values
        all_values[step], all_rows[step] = values, rows
        if step < 150:
            target = data / phase / "gradients" / f"step-{step}"
            verify_receipt(target, ident)
            gradient_metrics[step] = {
                r["sample_id"]: r for rank in range(p.workers) for r in read(target / f"rank-{rank}" / "rows.json")
            }
    for step in p.gradient_steps(phase):
        entry = {"step": step, "delta_to": step + 1, "measures": {}}
        rows = all_rows[step]
        for label in LABELS:
            values = all_values[step][label]
            selected = [r for r in rows if r["sample_id"] in values]
            zs = [values[r["sample_id"]] for r in selected]
            qs = [gradient_metrics[step][r["sample_id"]]["q_exact"] for r in selected]
            result = {
                "rate": sum(zs) / len(zs),
                "n": len(zs),
                "positive": sum(zs),
                "prediction": fold_projection(zs, qs),
                "mixed_batch_100_plugin": mixed_probability(sum(zs) / len(zs)),
                "folds": {},
            }
            for fold in (0, 1):
                # Contiguous half split ensures each GPU contributes to both halves.
                subset = [i for i, r in enumerate(selected) if r["repeat"] // (p.repeats(phase) // 2) == fold]
                zf, qf = [zs[i] for i in subset], [qs[i] for i in subset]
                result["folds"][str(fold)] = {
                    "rate": sum(zf) / len(zf),
                    "n": len(zf),
                    "prediction": fold_projection(zf, qf),
                }
            if step + 1 in all_values:
                next_values = all_values[step + 1][label]
                result["observed_delta"] = sum(next_values.values()) / len(next_values) - result["rate"]
                for fold in (0, 1):
                    other = 1 - fold
                    next_subset = [
                        r
                        for r in all_rows[step + 1]
                        if r["sample_id"] in next_values and r["repeat"] // (p.repeats(phase) // 2) == other
                    ]
                    next_rate = sum(next_values[r["sample_id"]] for r in next_subset) / len(next_subset)
                    result["folds"][str(fold)]["observed_delta_other_fold"] = (
                        next_rate - result["folds"][str(other)]["rate"]
                    )
            entry["measures"][label] = result
        entry["mean"] = {
            key: sum(entry["measures"][label][key] for label in LABELS) / 3 for key in ("rate", "prediction")
        }
        if step + 1 in all_values:
            entry["mean"]["observed_delta"] = sum(entry["measures"][label]["observed_delta"] for label in LABELS) / 3
        entry["mean"]["folds"] = {}
        for fold in ("0", "1"):
            keys = list(entry["measures"][LABELS[0]]["folds"][fold])
            entry["mean"]["folds"][fold] = {
                key: sum(entry["measures"][label]["folds"][fold][key] for label in LABELS) / 3
                for key in keys
                if key != "n"
            }
        results.append(entry)
    save(
        data / phase / "analysis.json",
        {
            "identity": ident,
            "steps": results,
            "interpretation": "Raw full-sample association shares measurement noise. Cross-fit pairs use disjoint halves; halves and adjacent updates remain dependent. No causal attribution or formal outperforming-baselines claim.",
        },
    )
    print(f"Analyzed {len(results)} gradient checkpoints")


@app.command()
def assess_pilot(data: Path, assignment: Path):
    """Numerical and conservative wall-time gate; sample-noise diagnostics remain visible."""
    import statistics

    assigned = require_assignment(assignment)
    analyze(data, "pilot")
    files = {"pilot/analysis.json": file_hash(data / "pilot/analysis.json")}
    (
        direct_checks,
        worker_seconds,
        generation_seconds,
        sketch_errors,
        rounding_errors,
    ) = [], [], [], [], []
    p = protocol()
    for step in p.pilot_steps:
        target = data / "pilot/gradients" / f"step-{step}"
        summary = read(target / "summary.json")
        key = str((target / "complete.json").relative_to(data))
        files[key] = file_hash(data / key)
        worker_seconds.append(max(r["seconds"] for r in summary["worker_receipts"]))
        generation_seconds.append(
            max(read(data / "pilot/generations" / f"step-{step}-rank-{r}.json")["seconds"] for r in range(p.workers))
        )
        metrics = [r for rank in range(p.workers) for r in read(target / f"rank-{rank}" / "rows.json")]
        direct_checks.extend(r["direct_check"] for r in metrics if r["direct_check"] is not None)
        rms_exact = (sum(r["q_exact"] ** 2 for r in metrics) / len(metrics)) ** 0.5
        sketch_errors.append(
            (sum((r["q_sketch"] - r["q_exact"]) ** 2 for r in metrics) / len(metrics)) ** 0.5 / max(rms_exact, 1e-30)
        )
        rounding_errors.append(
            (sum((r["q_bf16"] - r["q_exact"]) ** 2 for r in metrics) / len(metrics)) ** 0.5 / max(rms_exact, 1e-30)
        )
    # 256 rather than 128 responses per prompt; +30% margin plus 2 hours setup/archive time.
    estimated_gpu_hours = (
        1.3 * 2 * (statistics.mean(worker_seconds) * 90 + statistics.mean(generation_seconds) * 91) / 3600 + 2
    )
    remaining_hours = (
        datetime.fromisoformat(assigned["available_until_utc"]) - datetime.now(UTC)
    ).total_seconds() / 3600
    checks = {
        "six_autograd_comparisons": len(direct_checks) == 6 and all(c["passed"] for c in direct_checks),
        "sketch_projection_relative_rms_le_10_percent": max(sketch_errors) <= 0.10,
        "bf16_projection_relative_rms_le_1_percent": max(rounding_errors) <= 0.01,
        "fits_assigned_window_with_25_percent_reserve": estimated_gpu_hours <= 0.75 * remaining_hours,
    }
    gate = {
        "bundle_sha256": verify_bundle(),
        "passed": all(checks.values()),
        "checks": checks,
        "evidence_sha256": files,
        "estimated_main_gpu_hours": estimated_gpu_hours,
        "remaining_assigned_hours": remaining_hours,
        "sketch_relative_rms": sketch_errors,
        "bf16_relative_rms": rounding_errors,
        "direct_checks": direct_checks,
        "note": "Estimate excludes grader latency; fit within remaining window must be refreshed after controller grading. Label coverage was required by analyze. Inspect split-half dispersion in pilot/analysis.json before interpretation.",
    }
    save(data / "pilot-gate.json", gate)
    print(json.dumps(gate, indent=2))
    if not gate["passed"]:
        raise RuntimeError("Pilot gate failed. Investigate before changing the frozen design or main launch.")


def require_archive_destination(destination: str) -> ParseResult:
    uri = urlparse(destination)
    bucket = urlparse(site().s3_run_parent).netloc
    if uri.scheme != "s3" or uri.netloc != bucket or protocol().experiment_id not in uri.path:
        raise ValueError(f"Use a new experiment-specific prefix in the site's bucket, {bucket}")
    return uri


@app.command()
def archive(data: Path, phase: str, destination: str):
    """Upload completed phase evidence to an explicit prefix in the site's bucket, with validated SHA256."""
    import base64
    from concurrent.futures import ThreadPoolExecutor

    import boto3

    identity(phase)
    uri = require_archive_destination(destination)
    analyze(data, phase)
    client = boto3.client("s3")
    paths = [
        (p, str(p.relative_to(data)))
        for p in (data / phase).rglob("*")
        if p.is_file()
        and p.suffix not in {".tmp", ".lock"}
        and "interrupted" not in p.parts
        and not p.name.startswith("partial-")
    ]
    source_names = set(read(ROOT / "configs/bundle-manifest.json")["files"])
    source_names.add("configs/bundle-manifest.json")
    paths.extend((ROOT / name, "source/run/" + name) for name in sorted(source_names))
    shared_files = read(ROOT / "configs/bundle-manifest.json")["shared_source_files"]
    paths.extend((SCRIPTS_DIR / name, "source/repository/" + name) for name in sorted(shared_files))

    def one(item):
        path, relative_name = item
        sha = file_hash(path)
        checksum = base64.b64encode(bytes.fromhex(sha)).decode()
        key = uri.path.strip("/") + "/" + relative_name
        with path.open("rb") as body:
            response = client.put_object(
                Bucket=uri.netloc,
                Key=key,
                Body=body,
                ChecksumAlgorithm="SHA256",
                ChecksumSHA256=checksum,
            )
        remote = client.head_object(
            Bucket=uri.netloc,
            Key=key,
            VersionId=response["VersionId"],
            ChecksumMode="ENABLED",
        )
        if remote["ContentLength"] != path.stat().st_size or remote["ChecksumSHA256"] != checksum:
            raise ValueError("Remote archive checksum mismatch")
        return {
            "path": relative_name,
            "sha256": sha,
            "uri": f"s3://{uri.netloc}/{key}",
            "version_id": response["VersionId"],
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        receipts = list(pool.map(one, paths))
    save(
        data / f"{phase}-archive-receipt.json",
        {"identity": identity(phase), "objects": receipts},
    )
    print(f"Verified {len(receipts)} archived objects; retained all local evidence")


if __name__ == "__main__":
    app()
