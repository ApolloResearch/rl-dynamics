"""Serial execution and verified rolling offload of the admitted roster."""

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import structlog
import typer
from mypy_boto3_s3 import S3Client
from pydantic import Field

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.common.utils.aws.s3.client import make_s3_client
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    CheckpointCustody,
    FileReceipt,
    RunAcceptance,
    _durable_model,
    _receipt,
    _sync_directory,
    _verify_file,
    read_checkpoint_custody,
    verify_run_acceptance_tree,
)
from rl_diversity_toy_companies.rl.company_sweep_cli import (
    derive_training_configuration,
    prepare_resume,
)
from rl_diversity_toy_companies.rl.company_sweep_config import (
    CAMPAIGN_PATH,
    CompanySweepOptions,
    HistoricalRow,
    file_sha256,
    historical_roster,
    verify_input_manifest,
)
from rl_diversity_toy_companies.rl.company_sweep_contracts import (
    CollectionSpec,
    SweepRecord,
    SweepState,
    record_digest,
)
from rl_diversity_toy_companies.rl.company_sweep_publication import (
    RunEviction,
    SnapshotPublication,
    SnapshotRestore,
    SweepSnapshot,
    _create_only_upload,
    _remote_snapshot,
    _s3_prefix,
    _verify_remote,
    _verify_snapshot_tree,
    evict_completed_sweep_run,
    publish_sweep_snapshot,
    restore_sweep_snapshot,
    resume_sweep_eviction,
    sweep_run_lease,
)
from rl_diversity_toy_companies.rl.company_sweep_runtime import configuration_digest
from rl_diversity_toy_companies.rl.train import RLTrainConfig

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
logger = structlog.get_logger(__name__)


class QueueEntry(SweepRecord):
    historical_run_name: str
    run_id: str
    configuration: Path
    configuration_sha256: str


class CompanyQueue(SweepRecord):
    queue_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    roster_sha256: str
    entries: list[QueueEntry] = Field(min_length=1)
    held: list[HistoricalRow]


class QueueExecution(SweepRecord):
    queue_sha256: str
    entry: QueueEntry
    started_at_utc: str
    command: list[str]
    launch_protocol: Literal["durable_log_before_spawn_v1"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class QueueCompletion(SweepRecord):
    execution_sha256: str
    publication: SnapshotPublication
    restore_sha256: str
    original_eviction_sha256: str
    restored_eviction_sha256: str
    completed_at_utc: str


class QueueExit(SweepRecord):
    returncode: int
    finished_at_utc: str


class QueueReconciliation(SweepRecord):
    execution_sha256: str
    acceptance: RunAcceptance
    completion_marker_sha256: str
    observed_at_utc: str


class QueueRestoreCapacity(SweepRecord):
    snapshot_sha256: str
    snapshot_bytes: int
    reserved_free_bytes: int
    available_bytes: int


class QueueAttempt(SweepRecord):
    queue_sha256: str
    ordinal: int = Field(gt=0)
    predecessor_execution: FileReceipt
    predecessor_exit: FileReceipt | None
    predecessor_custody: FileReceipt
    predecessor_publication: SnapshotPublication
    custody: CheckpointCustody
    entry: QueueEntry


class ActiveQueueRun(SweepRecord):
    entry: QueueEntry
    config: RLTrainConfig
    operation: Path


class QueueLedgerIdentity(SweepRecord):
    queue: FileReceipt
    configurations: list[FileReceipt]
    s3_uri: str


class QueueLedgerSnapshot(SweepRecord):
    queue_sha256: str
    original_root: str
    previous_ledger_sha256: str | None
    files: list[FileReceipt]
    omitted_open_logs: list[str]


class QueueLedgerPublication(SweepRecord):
    ledger: QueueLedgerSnapshot
    publication: SnapshotPublication
    restore: SnapshotRestore


def _share_ledger_files(tree: Path, files: list[FileReceipt], blob_root: Path) -> None:
    blob_root.mkdir(parents=True, exist_ok=True)
    for file in files:
        target = _verify_file(file, tree)
        blob = blob_root / file.sha256
        if not blob.exists() and not blob.is_symlink():
            with target.open("rb") as handle:
                os.fsync(handle.fileno())
            os.link(target, blob)
            _sync_directory(blob_root)
        _verify_file(file.model_copy(update={"path": file.sha256}), blob_root)
        if not target.samefile(blob):
            temporary = target.with_name(f".{target.name}.share-{uuid.uuid4().hex}.tmp")
            os.link(blob, temporary)
            temporary.replace(target)
            _sync_directory(target.parent)


def publish_queue_ledger(manifest: Path, *, client: S3Client | None = None) -> QueueLedgerPublication:
    """Publish queue metadata separately from the scientific and temporary restored trees."""
    manifest = manifest.resolve()
    root = manifest.parent
    queue = CompanyQueue.model_validate(load_yaml(manifest))
    configs = []
    for entry in queue.entries:
        if file_sha256(entry.configuration) != entry.configuration_sha256:
            raise ValueError("Queue configuration changed before ledger publication")
        configs.append(RLTrainConfig.model_validate(load_yaml(entry.configuration)))
    if any(config.s3_base_path is None for config in configs):
        raise ValueError("Queue ledger requires bound S3 destinations")
    prefixes = {str(config.s3_base_path).rsplit("/", 2)[0] for config in configs}
    if len(prefixes) != 1:
        raise ValueError("Queue ledger requires one campaign destination")
    s3_uri = f"{prefixes.pop()}/queue-ledgers/{queue.queue_id}"
    identity = QueueLedgerIdentity(
        queue=_receipt(manifest, root),
        configurations=[_receipt(entry.configuration, root) for entry in queue.entries],
        s3_uri=s3_uri,
    )
    local = root / ".queue_ledger"
    if any((local / "readbacks").glob(".*.restore-*")):
        raise ValueError("Interrupted queue ledger readback requires operator verification before another publication")
    identity_path = local / "identity.yaml"
    if identity_path.exists() and QueueLedgerIdentity.model_validate(load_yaml(identity_path)) != identity:
        raise ValueError("Immutable queue identity changed")
    _durable_model(identity_path, identity)
    active_client = make_s3_client() if client is None else client
    prefix = _s3_prefix(s3_uri)
    _create_only_upload(
        active_client, "YOUR_S3_BUCKET", f"{prefix}/identity.yaml", identity_path, _receipt(identity_path, None)
    )
    head_path = local / "ledger.yaml"
    previous_digest = None
    if head_path.exists():
        previous = QueueLedgerSnapshot.model_validate(load_yaml(head_path))
        previous_digest = record_digest(previous)
        response = active_client.get_object(
            Bucket="YOUR_S3_BUCKET", Key=f"{prefix}/ledgers/{previous_digest}.yaml"
        )
        with response["Body"] as stream:
            retained = QueueLedgerPublication.model_validate_json(stream.read())
        if (
            retained.ledger != previous
            or previous.queue_sha256 != record_digest(queue)
            or previous.original_root != str(root)
        ):
            raise ValueError("Queue ledger head differs from its remote receipt or original identity")
        for file in previous.files:
            current = root / file.path
            if current.name not in {"original_eviction.yaml", "restored_eviction.yaml"}:
                _verify_file(file, root)
                continue
            if _receipt(current, root) == file:
                continue
            response = active_client.get_object(Bucket="YOUR_S3_BUCKET", Key=f"{prefix}/blobs/{file.sha256}")
            with response["Body"] as stream:
                raw = stream.read()
            if len(raw) != file.size_bytes or hashlib.sha256(raw).hexdigest() != file.sha256:
                raise ValueError("Retained queue eviction bytes changed")
            before = RunEviction.model_validate_json(raw)
            after = RunEviction.model_validate(load_yaml(current))
            if before.status != "verified_before_eviction" or after != before.model_copy(update={"status": "evicted"}):
                raise ValueError("Queue ledger permits only the recorded eviction completion transition")
    paths = [manifest, *(entry.configuration for entry in queue.entries), identity_path]
    omitted = []
    for path in sorted((root / "operations").rglob("*")):
        relative = path.relative_to(root)
        if any(part == "restored" or ".restore-" in part for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError("Queue ledger cannot follow symlinks")
        if path.is_dir() or path.name.endswith(".company-sweep.lock"):
            continue
        if not path.is_file() or path.suffix not in {".yaml", ".json", ".log"}:
            raise ValueError(f"Unexpected queue ledger payload: {path}")
        if (
            path.name == "training.log"
            and not (path.parent / "exit.json").exists()
            and not (path.parent / "reconciliation.yaml").exists()
        ):
            omitted.append(relative.as_posix())
            continue
        paths.append(path)
    ledger = QueueLedgerSnapshot(
        queue_sha256=record_digest(queue),
        original_root=str(root),
        previous_ledger_sha256=previous_digest,
        files=[_receipt(path, root) for path in sorted(set(paths))],
        omitted_open_logs=omitted,
    )
    digest = record_digest(ledger)
    payload = local / "exports" / digest
    payload.mkdir(parents=True, exist_ok=True)
    for file in ledger.files:
        source = _verify_file(file, root)
        destination = payload / file.path
        if destination.exists():
            _verify_file(file, payload)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            _verify_file(file, payload)
    _durable_model(payload / ".queue_ledger/ledger.yaml", ledger)
    shared_files = [*ledger.files, _receipt(payload / ".queue_ledger/ledger.yaml", payload)]
    _share_ledger_files(payload, shared_files, local / "blobs")
    publication = publish_sweep_snapshot(payload, s3_uri, client=active_client)
    restored = local / "readbacks" / digest
    restore_path = local / "readbacks" / f"{digest}.yaml"
    if not restored.exists():
        restore = restore_sweep_snapshot(
            s3_uri, publication.snapshot_sha256, restored, restore_path, client=active_client
        )
    else:
        snapshot = _remote_snapshot(active_client, s3_uri, publication.snapshot_sha256)
        _verify_snapshot_tree(restored, snapshot)
        restore = SnapshotRestore(
            s3_uri=s3_uri,
            snapshot_sha256=publication.snapshot_sha256,
            destination=str(restored),
            file_count=len(snapshot.files),
            verified_bytes=publication.verified_bytes,
            acceptance=None,
        )
        if restore_path.exists() and SnapshotRestore.model_validate(load_yaml(restore_path)) != restore:
            raise ValueError("Queue ledger restore receipt changed")
        _durable_model(restore_path, restore)
    _share_ledger_files(restored, shared_files, local / "blobs")
    receipt = QueueLedgerPublication(ledger=ledger, publication=publication, restore=restore)
    receipt_path = local / "publications" / f"{digest}.yaml"
    if receipt_path.exists() and QueueLedgerPublication.model_validate(load_yaml(receipt_path)) != receipt:
        raise ValueError("Queue ledger publication receipt changed")
    _durable_model(receipt_path, receipt)
    _create_only_upload(
        active_client,
        "YOUR_S3_BUCKET",
        f"{prefix}/ledgers/{digest}.yaml",
        receipt_path,
        _receipt(receipt_path, None),
    )
    for file in ledger.files:
        _verify_file(file, root)
    _durable_model(head_path, ledger)
    return receipt


def _verify_execution(queue: CompanyQueue, active: ActiveQueueRun) -> QueueExecution:
    execution = QueueExecution.model_validate(load_yaml(active.operation / "execution.yaml"))
    if execution.queue_sha256 != record_digest(queue) or execution.entry != active.entry:
        raise ValueError("Execution differs from its immutable queue/configuration binding")
    return execution


def _has_completion(queue: CompanyQueue, active: ActiveQueueRun) -> bool:
    path = active.operation / "complete.yaml"
    if not path.exists():
        return False
    completion = QueueCompletion.model_validate(load_yaml(path))
    execution = _verify_execution(queue, active)
    if (
        completion.execution_sha256 != record_digest(execution)
        or completion.restore_sha256 != file_sha256(active.operation / "restore.yaml")
        or completion.original_eviction_sha256 != file_sha256(active.operation / "original_eviction.yaml")
        or completion.restored_eviction_sha256 != file_sha256(active.operation / "restored_eviction.yaml")
    ):
        raise ValueError("Completed queue entry differs from its durable recovery records")
    return True


def resolve_queue_run(
    queue: CompanyQueue, entry: QueueEntry, config: RLTrainConfig, operations: Path
) -> ActiveQueueRun:
    active = ActiveQueueRun(entry=entry, config=config, operation=operations / entry.run_id)
    attempts = [
        QueueAttempt.model_validate(load_yaml(path)) for path in (active.operation / "attempts").glob("*/attempt.yaml")
    ]
    attempts.sort(key=lambda attempt: attempt.ordinal)
    for ordinal, attempt in enumerate(attempts, start=1):
        _verify_execution(queue, active)
        if _has_completion(queue, active) or attempt.ordinal != ordinal or attempt.queue_sha256 != record_digest(queue):
            raise ValueError("Fresh attempts must extend an unfinished queue execution in order")
        if attempt.predecessor_execution != _receipt(active.operation / "execution.yaml", operations.parent):
            raise ValueError("Attempt predecessor execution changed")
        exit_path = active.operation / "exit.json"
        observed_exit = _receipt(exit_path, operations.parent) if exit_path.exists() else None
        if attempt.predecessor_exit != observed_exit:
            raise ValueError("Attempt predecessor exit evidence changed")
        if observed_exit is not None and QueueExit.model_validate(load_yaml(exit_path)).returncode == 0:
            raise ValueError("Successful execution requires offload recovery, not another training attempt")
        path = attempt.entry.configuration
        if file_sha256(path) != attempt.entry.configuration_sha256:
            raise ValueError("Fresh attempt configuration changed")
        resumed = RLTrainConfig.model_validate(load_yaml(path))
        options = resumed.company_sweep
        previous = active.config.company_sweep
        if options is None or previous is None:
            raise ValueError("Attempt requires company configuration identities")
        operation = operations / entry.run_id / "attempts" / options.attempt_id
        custody = attempt.custody
        if (
            path != operation / "configuration.yaml"
            or attempt.entry.run_id != entry.run_id
            or attempt.entry.historical_run_name != entry.historical_run_name
            or resumed.run_dir != config.run_dir.parent / options.attempt_id
            or configuration_digest(resumed) != configuration_digest(config)
            or custody.state.configuration_sha256 != configuration_digest(active.config)
            or custody.state.run_id != previous.run_id
            or custody.state.attempt_id != previous.attempt_id
            or custody.state.source_sha256 != previous.source_sha256
            or resumed.resume_from != config.run_dir.parent / custody.checkpoint_root
            or options.predecessor_custody != Path(attempt.predecessor_custody.path)
            or resumed.s3_base_path != str(active.config.s3_base_path).rsplit("/", 1)[0] + "/" + options.attempt_id
            or attempt.predecessor_publication.s3_uri != active.config.s3_base_path
        ):
            raise ValueError("Attempt changed its predecessor, source, scientific configuration or logical run")
        copied_custody = operation / "predecessor_custody.json"
        _verify_file(attempt.predecessor_custody.model_copy(update={"path": str(copied_custody)}), None)
        if CheckpointCustody.model_validate_json(copied_custody.read_bytes()) != custody:
            raise ValueError("Retained predecessor custody changed")
        active = ActiveQueueRun(entry=attempt.entry, config=resumed, operation=operation)
    return active


def register_queue_attempt(
    queue: CompanyQueue,
    active: ActiveQueueRun,
    operations: Path,
    attempt_id: str,
    resume_from: Path,
    predecessor_custody: Path,
    *,
    client: S3Client | None = None,
) -> QueueAttempt:
    _verify_execution(queue, active)
    if _has_completion(queue, active):
        raise ValueError("Completed queue entries cannot acquire another attempt")
    exit_path = active.operation / "exit.json"
    if exit_path.exists() and QueueExit.model_validate(load_yaml(exit_path)).returncode == 0:
        raise ValueError("Successful execution requires offload recovery")
    options = active.config.company_sweep
    if options is None or active.config.s3_base_path is None:
        raise ValueError("Attempt requires a bound company configuration")
    CompanySweepOptions.model_validate({**options.model_dump(), "attempt_id": attempt_id})
    logical_root = active.config.run_dir.parent.resolve()
    predecessor_custody = predecessor_custody.resolve()
    if not predecessor_custody.is_relative_to(logical_root):
        raise ValueError("Attempt predecessor is outside the original logical run")
    custody = read_checkpoint_custody(predecessor_custody, artifact_root=logical_root)
    if (
        custody.state.run_id != options.run_id
        or custody.state.attempt_id != options.attempt_id
        or custody.state.configuration_sha256 != configuration_digest(active.config)
        or custody.state.source_sha256 != options.source_sha256
        or resume_from.resolve() != logical_root / custody.checkpoint_root
    ):
        raise ValueError("Checkpoint custody differs from the executed configuration or resume path")
    operation = operations / active.entry.run_id / "attempts" / attempt_id
    if (logical_root / attempt_id).exists() or operation.exists():
        raise FileExistsError("Recovery requires a fresh attempt and operation identity")
    publication = publish_sweep_snapshot(logical_root, active.config.s3_base_path, client=client)
    operation.mkdir(parents=True)
    configuration = operation / "configuration.yaml"
    prepare_resume(active.entry.configuration, attempt_id, resume_from, predecessor_custody, configuration)
    resumed = RLTrainConfig.model_validate(load_yaml(configuration))
    if configuration_digest(resumed) != configuration_digest(active.config):
        raise ValueError("Resume preparation changed the scientific configuration")
    shutil.copyfile(predecessor_custody, operation / "predecessor_custody.json")
    record = QueueAttempt(
        queue_sha256=record_digest(queue),
        ordinal=len(list((operations / active.entry.run_id / "attempts").glob("*/attempt.yaml"))) + 1,
        predecessor_execution=_receipt(active.operation / "execution.yaml", operations.parent),
        predecessor_exit=_receipt(exit_path, operations.parent) if exit_path.exists() else None,
        predecessor_custody=_receipt(predecessor_custody, None),
        predecessor_publication=publication,
        custody=custody,
        entry=QueueEntry(
            historical_run_name=active.entry.historical_run_name,
            run_id=active.entry.run_id,
            configuration=configuration,
            configuration_sha256=file_sha256(configuration),
        ),
    )
    _durable_model(operation / "attempt.yaml", record)
    return record


def _pending_queue_run(queue: CompanyQueue, configs: list[RLTrainConfig], operations: Path) -> ActiveQueueRun:
    for entry, config in zip(queue.entries, configs, strict=True):
        active = resolve_queue_run(queue, entry, config, operations)
        if not _has_completion(queue, active):
            return active
    raise ValueError("Queue has no unfinished entry")


@app.command()
def resume_entry(manifest: Path, run_id: str, attempt_id: str, resume_from: Path, predecessor_custody: Path) -> None:
    """Prepare an explicit checkpoint-bound attempt; a later queue run starts it."""
    manifest = manifest.resolve()
    queue = CompanyQueue.model_validate(load_yaml(manifest))
    configs = validate_queue(queue)
    operations = manifest.parent / "operations"
    campaign = configs[0].run_dir.parent.parent.resolve()
    with sweep_run_lease(campaign / "single_gpu_queue"), sweep_run_lease(campaign / "single_gpu_workload"):
        active = _pending_queue_run(queue, configs, operations)
        if active.entry.run_id != run_id:
            raise ValueError("Recovery must preserve the first unfinished roster entry")
        with sweep_run_lease(active.config.run_dir.parent):
            register_queue_attempt(queue, active, operations, attempt_id, resume_from, predecessor_custody)
        publish_queue_ledger(manifest)


@app.command()
def prepare(template: Path, queue_id: str, output: Path) -> None:
    """Expand one admitted production configuration over the existing ordered roster."""
    original = RLTrainConfig.model_validate(load_yaml(template))
    options = original.company_sweep
    if options is None or options.mode != "production" or original.resume_from is not None:
        raise ValueError("Queue preparation requires an admitted fresh production configuration")
    if original.s3_base_path is None or original.vllm_tokenizer_path is None:
        raise ValueError("Queue template must bind local inputs and its S3 destination")
    verify_input_manifest(options, original.model_dump(mode="json"))
    roster = historical_roster()
    # Validate the name before it can become a directory or S3 path component.
    CompanySweepOptions.model_validate({**options.model_dump(), "run_id": queue_id})
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    held = []
    for index, row in enumerate(roster.runs):
        if row.roster_status == "held_by_project_plan":
            held.append(row)
            continue
        identity = f"{queue_id}_m{row.M}_row{index:03d}"
        selected = CompanySweepOptions.model_validate(
            {
                **options.model_dump(),
                "run_id": identity,
                "attempt_id": "initial_v1",
                "historical_run_name": row.run_name,
                "predecessor_custody": None,
            }
        )
        config = derive_training_configuration(
            selected,
            Path(original.checkpoint_path),
            Path(original.vllm_tokenizer_path),
            original.run_dir.parent.parent,
            original.s3_base_path.rsplit("/", 2)[0],
            None,
        )
        path = output / f"{identity}.yaml"
        _durable_model(path, config)
        entries.append(
            QueueEntry(
                historical_run_name=row.run_name,
                run_id=identity,
                configuration=path,
                configuration_sha256=file_sha256(path),
            )
        )
    _durable_model(
        output / "queue.yaml",
        CompanyQueue(
            queue_id=queue_id,
            roster_sha256=file_sha256(CAMPAIGN_PATH / "reproduction_roster.yaml"),
            entries=entries,
            held=held,
        ),
    )
    publish_queue_ledger(output / "queue.yaml")


def validate_queue(queue: CompanyQueue) -> list[RLTrainConfig]:
    if file_sha256(CAMPAIGN_PATH / "reproduction_roster.yaml") != queue.roster_sha256:
        raise ValueError("Historical roster changed after queue preparation")
    roster = historical_roster()
    selected = [row for row in roster.runs if row.roster_status != "held_by_project_plan"]
    if [entry.historical_run_name for entry in queue.entries] != [row.run_name for row in selected]:
        raise ValueError("Queue must preserve every eligible roster row in its original order")
    if queue.held != [row for row in roster.runs if row.roster_status == "held_by_project_plan"]:
        raise ValueError("Queue holds differ from the campaign")
    if len({entry.run_id for entry in queue.entries}) != len(queue.entries):
        raise ValueError("Queue repeats an output identity")
    configs = []
    for entry in queue.entries:
        if file_sha256(entry.configuration) != entry.configuration_sha256:
            raise ValueError(f"Queue configuration changed: {entry.configuration}")
        config = RLTrainConfig.model_validate(load_yaml(entry.configuration))
        options = config.company_sweep
        if (
            options is None
            or options.mode != "production"
            or options.run_id != entry.run_id
            or options.historical_run_name != entry.historical_run_name
            or config.run_dir.parent.name != entry.run_id
            or config.resume_from is not None
        ):
            raise ValueError("Queue entry must bind one fresh production run")
        configs.append(config)
    return configs


def offload_completed_run(
    config: RLTrainConfig, operation: Path, *, client: S3Client | None = None
) -> SnapshotPublication:
    if config.s3_base_path is None or config.company_sweep is None:
        raise ValueError("Queue run has no bound campaign destination")
    publication_path = operation / "publication.yaml"
    if publication_path.exists():
        publication = SnapshotPublication.model_validate(load_yaml(publication_path))
    else:
        with sweep_run_lease(config.run_dir.parent):
            acceptance = RunAcceptance.model_validate_json(
                (config.run_dir / "company_sweep_acceptance.yaml").read_text()
            )
            if config.company_sweep.mode == "production":
                complete = _verify_file(acceptance.collections[0], config.run_dir.parent)
                collection = CollectionSpec.model_validate(
                    json.loads(complete.with_name("collection.yaml").read_bytes())
                )
                verify_completed_configuration(config, acceptance, collection.state)
            publication = publish_sweep_snapshot(
                config.run_dir.parent, config.s3_base_path, acceptance=acceptance, client=client
            )
        _durable_model(publication_path, publication)
    if publication.s3_uri != config.s3_base_path:
        raise ValueError("Retained publication has a different destination")
    client = make_s3_client() if client is None else client
    snapshot = _remote_snapshot(client, publication.s3_uri, publication.snapshot_sha256)
    if (
        snapshot.acceptance is None
        or snapshot.acceptance.run_id != config.company_sweep.run_id
        or snapshot.acceptance.attempt_id != config.company_sweep.attempt_id
        or sum(file.size_bytes for file in snapshot.files) != publication.verified_bytes
    ):
        raise ValueError("Remote snapshot does not bind this completed queue run")
    if config.company_sweep.mode == "production":
        collection_path = Path(snapshot.acceptance.collections[0].path).with_name("collection.yaml").as_posix()
        collection_file = next(file for file in snapshot.files if file.path == collection_path)
        prefix = publication.inventory_key.rsplit("/snapshots/", 1)[0]
        response = client.get_object(Bucket="YOUR_S3_BUCKET", Key=f"{prefix}/blobs/{collection_file.sha256}")
        with response["Body"] as stream:
            raw = stream.read()
        if len(raw) != collection_file.size_bytes or hashlib.sha256(raw).hexdigest() != collection_file.sha256:
            raise ValueError("Remote collection bytes differ from the accepted snapshot")
        collection = CollectionSpec.model_validate(json.loads(raw))
        verify_completed_configuration(config, snapshot.acceptance, collection.state)
    restored = operation / "restored"
    restore_path = operation / "restore.yaml"
    completed_evictions = all(
        (operation / f"{name}_eviction.yaml").exists()
        and RunEviction.model_validate(load_yaml(operation / f"{name}_eviction.yaml")).status == "evicted"
        for name in ("original", "restored")
    )
    if completed_evictions:
        _verify_eviction(operation / "original_eviction.yaml", config.run_dir.parent, snapshot)
        _verify_eviction(operation / "restored_eviction.yaml", restored, snapshot)
        prefix = publication.inventory_key.rsplit("/snapshots/", 1)[0]
        verified = set()
        for file in snapshot.files:
            if file.sha256 not in verified:
                _verify_remote(client, "YOUR_S3_BUCKET", f"{prefix}/blobs/{file.sha256}", file)
                verified.add(file.sha256)
        return publication
    if not restored.exists() and not (operation / "restored_eviction.yaml").exists():
        capacity = QueueRestoreCapacity(
            snapshot_sha256=publication.snapshot_sha256,
            snapshot_bytes=publication.verified_bytes,
            reserved_free_bytes=config.company_sweep.minimum_disk_free_bytes,
            available_bytes=shutil.disk_usage(operation).free,
        )
        _durable_model(operation / f"restore_capacity_{uuid.uuid4().hex}.yaml", capacity)
        if capacity.available_bytes < capacity.snapshot_bytes + capacity.reserved_free_bytes:
            raise OSError("Insufficient free disk for actual snapshot restoration plus the campaign reserve")
        restore_sweep_snapshot(publication.s3_uri, publication.snapshot_sha256, restored, restore_path, client=client)
    elif restored.exists() and not restore_path.exists():
        # A crash can follow the durable restore rename but precede its external receipt.
        with sweep_run_lease(restored):
            _verify_snapshot_tree(restored, snapshot)
            _durable_model(
                restore_path,
                SnapshotRestore(
                    s3_uri=publication.s3_uri,
                    snapshot_sha256=publication.snapshot_sha256,
                    destination=str(restored),
                    file_count=len(snapshot.files),
                    verified_bytes=publication.verified_bytes,
                    acceptance=snapshot.acceptance,
                ),
            )
    for root, name in ((config.run_dir.parent, "original_eviction"), (restored, "restored_eviction")):
        receipt = operation / f"{name}.yaml"
        if receipt.exists():
            previous = RunEviction.model_validate(load_yaml(receipt))
            if previous.snapshot != snapshot or previous.run_root != str(root):
                raise ValueError("Interrupted eviction belongs to a different snapshot or path")
            if previous.status == "verified_before_eviction":
                _durable_model(operation / f"{name}_interrupted_{record_digest(previous)}.yaml", previous)
                destination = operation / f"{name}_retry_{uuid.uuid4().hex}.yaml"
                completed = resume_sweep_eviction(receipt, destination, client=client)
                _durable_model(receipt, completed)
        elif root.exists():
            evict_completed_sweep_run(root, restore_path, receipt, client=client)
        _verify_eviction(receipt, root, snapshot)
    return publication


def _verify_eviction(receipt: Path, root: Path, snapshot: SweepSnapshot) -> None:
    record = RunEviction.model_validate(load_yaml(receipt))
    if root.exists() or record.run_root != str(root) or record.snapshot != snapshot or record.status != "evicted":
        raise ValueError("Eviction evidence does not match the absent local tree and accepted snapshot")


def _finish_entry(
    config: RLTrainConfig, operation: Path, execution: QueueExecution, *, client: S3Client | None = None
) -> None:
    if (operation / "complete.yaml").exists():
        raise FileExistsError("Queue entry already has a completion record")
    if (operation / "exit.json").exists():
        result = QueueExit.model_validate(load_yaml(operation / "exit.json"))
        if result.returncode:
            raise ValueError("Offload recovery requires a completed trainer; use a fresh attempt for training recovery")
    else:
        reconciliation = QueueReconciliation.model_validate(load_yaml(operation / "reconciliation.yaml"))
        if reconciliation.execution_sha256 != record_digest(execution):
            raise ValueError("Completion reconciliation belongs to a different execution")
    publication = offload_completed_run(config, operation, client=client)
    _durable_model(
        operation / "complete.yaml",
        QueueCompletion(
            execution_sha256=record_digest(execution),
            publication=publication,
            restore_sha256=file_sha256(operation / "restore.yaml"),
            original_eviction_sha256=file_sha256(operation / "original_eviction.yaml"),
            restored_eviction_sha256=file_sha256(operation / "restored_eviction.yaml"),
            completed_at_utc=datetime.now(UTC).isoformat(),
        ),
    )


@app.command()
def finish_offload(manifest: Path, run_id: str, reconcile_missing_exit: bool = False) -> None:
    """Reconcile interrupted offload stages without repeating training or discarding evidence."""
    queue = CompanyQueue.model_validate(load_yaml(manifest))
    configs = validate_queue(queue)
    operations = manifest.resolve().parent / "operations"
    root = configs[0].run_dir.parent.parent.resolve()
    with sweep_run_lease(root / "single_gpu_queue"), sweep_run_lease(root / "single_gpu_workload"):
        active = _pending_queue_run(queue, configs, operations)
        if active.entry.run_id != run_id:
            raise ValueError("Offload must preserve the first unfinished roster entry")
        config, operation = active.config, active.operation
        execution = _verify_execution(queue, active)
        if reconcile_missing_exit:
            reconcile_completed_execution(config, operation, execution)
        publish_queue_ledger(manifest)
        _finish_entry(config, operation, execution)
        publish_queue_ledger(manifest)


def reconcile_completed_execution(config: RLTrainConfig, operation: Path, execution: QueueExecution) -> None:
    """Recover artifact completion without inventing an unobserved process exit status."""
    if (operation / "exit.json").exists() or (operation / "reconciliation.yaml").exists():
        raise FileExistsError("Execution already has an exit or reconciliation record")
    options = config.company_sweep
    if options is None or options.mode != "production":
        raise ValueError("Queue reconciliation requires a production configuration")
    with sweep_run_lease(config.run_dir.parent):
        marker = config.run_dir / "run_complete.flag"
        acceptance = RunAcceptance.model_validate_json((config.run_dir / "company_sweep_acceptance.yaml").read_text())
        complete = _verify_file(acceptance.collections[0], config.run_dir.parent)
        collection = CollectionSpec.model_validate(json.loads(complete.with_name("collection.yaml").read_bytes()))
        verify_completed_configuration(config, acceptance, collection.state)
        verified = verify_run_acceptance_tree(
            config.run_dir.parent, options.attempt_id, acceptance.scheduled_steps, acceptance.terminal_step
        )
        if acceptance != verified or acceptance.run_id != options.run_id:
            raise ValueError("Completed artifacts differ from the queue run acceptance")
        _durable_model(
            operation / "reconciliation.yaml",
            QueueReconciliation(
                execution_sha256=record_digest(execution),
                acceptance=acceptance,
                completion_marker_sha256=file_sha256(marker),
                observed_at_utc=datetime.now(UTC).isoformat(),
            ),
        )


def verify_completed_configuration(config: RLTrainConfig, acceptance: RunAcceptance, state: SweepState) -> None:
    options = config.company_sweep
    if (
        options is None
        or config.max_steps is None
        or acceptance.run_id != options.run_id
        or acceptance.attempt_id != options.attempt_id
        or acceptance.scheduled_steps != list(range(config.max_steps))
        or acceptance.terminal_step != config.max_steps
        or state.configuration_sha256 != configuration_digest(config)
        or state.source_sha256 != options.source_sha256
    ):
        raise ValueError("Completed artifacts do not bind the selected production configuration and full schedule")


def _training_command(entry: QueueEntry) -> list[str]:
    return [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "rl_diversity_toy_companies.rl.company_sweep_cli",
        "run",
        str(entry.configuration),
    ]


def launch_reserved_queue_execution(
    manifest: Path, queue: CompanyQueue, active: ActiveQueueRun, *, client: S3Client | None = None
) -> QueueExit:
    """Caller holds the queue lease; absence of a durable log proves this protocol never spawned."""
    config, operation = active.config, active.operation
    with ExitStack() as handles:
        with (
            sweep_run_lease(config.run_dir.parent.parent / "single_gpu_workload"),
            sweep_run_lease(config.run_dir.parent),
        ):
            if CompanyQueue.model_validate(load_yaml(manifest)) != queue:
                raise ValueError("Reserved launch differs from its original queue")
            execution = _verify_execution(queue, active)
            if execution.launch_protocol != "durable_log_before_spawn_v1":
                raise ValueError("Legacy execution cannot prove that an absent log means unlaunched")
            if execution.command != _training_command(active.entry):
                raise ValueError("Reserved launch command differs from the bound trainer invocation")
            if (
                file_sha256(active.entry.configuration) != active.entry.configuration_sha256
                or RLTrainConfig.model_validate(load_yaml(active.entry.configuration)) != config
            ):
                raise ValueError("Reserved launch configuration changed")
            forbidden = [
                config.run_dir,
                *(operation / name for name in ("training.log", "exit.json", "complete.yaml", "reconciliation.yaml")),
            ]
            if any(path.exists() or path.is_symlink() for path in forbidden):
                raise FileExistsError(
                    "Reserved execution has launch or outcome evidence; explicit checkpoint recovery required"
                )
            if config.resume_from is not None:
                attempt = QueueAttempt.model_validate(load_yaml(operation / "attempt.yaml"))
                path = _verify_file(attempt.predecessor_custody, None)
                if read_checkpoint_custody(path, artifact_root=config.run_dir.parent) != attempt.custody:
                    raise ValueError("Resume checkpoint custody changed before launch")
            publish_queue_ledger(manifest, client=client)
            log = handles.enter_context((operation / "training.log").open("xb"))
            os.fsync(log.fileno())
            _sync_directory(operation)
        # The trainer acquires these same workload/run leases before model work.
        logger.info("company_queue_run", run_id=active.entry.run_id, log=str(operation / "training.log"))
        result = subprocess.run(execution.command, stdout=log, stderr=subprocess.STDOUT, check=False)
        os.fsync(log.fileno())
    observed = QueueExit(returncode=result.returncode, finished_at_utc=datetime.now(UTC).isoformat())
    _durable_model(operation / "exit.json", observed)
    publish_queue_ledger(manifest, client=client)
    return observed


@app.command()
def retry_unlaunched(manifest: Path, run_id: str) -> None:
    """Retry only a reserved intent whose durable-log protocol proves no trainer was spawned."""
    manifest = manifest.resolve()
    queue = CompanyQueue.model_validate(load_yaml(manifest))
    configs = validate_queue(queue)
    operations = manifest.parent / "operations"
    campaign = configs[0].run_dir.parent.parent.resolve()
    with sweep_run_lease(campaign / "single_gpu_queue"):
        active = _pending_queue_run(queue, configs, operations)
        if active.entry.run_id != run_id:
            raise ValueError("Recovery must preserve the first unfinished roster entry")
        observed = launch_reserved_queue_execution(manifest, queue, active)
        if observed.returncode:
            raise RuntimeError(f"Queue stopped after {run_id}: exit {observed.returncode}")
        _finish_entry(active.config, active.operation, _verify_execution(queue, active))
        publish_queue_ledger(manifest)


@app.command()
def run(manifest: Path) -> None:
    """Run serially in pod tmux; a failed or interrupted entry requires explicit recovery."""
    queue = CompanyQueue.model_validate(load_yaml(manifest))
    configs = validate_queue(queue)
    operations = manifest.resolve().parent / "operations"
    operations.mkdir(exist_ok=True)
    run_roots = {config.run_dir.parent.parent.resolve() for config in configs}
    if len(run_roots) != 1:
        raise ValueError("One queue must use one canonical campaign run root")
    with sweep_run_lease(run_roots.pop() / "single_gpu_queue"):
        for entry, config in zip(queue.entries, configs, strict=True):
            active = resolve_queue_run(queue, entry, config, operations)
            if _has_completion(queue, active):
                publish_queue_ledger(manifest)
                continue
            entry, config, operation = active.entry, active.config, active.operation
            if (operation / "execution.yaml").exists() or config.run_dir.exists():
                raise FileExistsError(f"Unfinished entry requires recovery before queue continuation: {entry.run_id}")
            if config.resume_from is None:
                if operation.exists() or config.run_dir.parent.exists():
                    raise FileExistsError(f"Unfinished entry requires explicit recovery: {entry.run_id}")
                operation.mkdir()
            execution = QueueExecution(
                queue_sha256=record_digest(queue),
                entry=entry,
                started_at_utc=datetime.now(UTC).isoformat(),
                command=_training_command(entry),
                launch_protocol="durable_log_before_spawn_v1",
            )
            _durable_model(operation / "execution.yaml", execution)
            observed = launch_reserved_queue_execution(manifest, queue, active)
            if observed.returncode:
                raise RuntimeError(f"Queue stopped after {entry.run_id}: exit {observed.returncode}")
            _finish_entry(config, operation, execution)
            publish_queue_ledger(manifest)


if __name__ == "__main__":
    app()
