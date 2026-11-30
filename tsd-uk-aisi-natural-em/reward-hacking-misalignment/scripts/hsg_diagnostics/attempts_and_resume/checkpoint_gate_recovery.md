# Recover a disposable checkpoint publication test

This is an operator-run procedure for the explicit checkpoint publication gate, with four trainer
ranks, sketch-only archives, continuous exact attribution and native EC2 instance-profile access.
It does not replace investigation of arbitrary production crashes or restart training automatically.
Use a new disposable run identity. Keep the normal 400-step schedule and fixed training data order.
Mandatory readout sequence importance sampling applies to this test too. Recovery rejects legacy non-IS run
configuration or the previous committed readout summary before quarantining or retiring any data.
It likewise rejects a run whose saved configuration disagrees with the request on EM tracking, or was
saved under an EM definition other than the current one: such a run cannot be resumed.

For a gate at checkpoint `K+1`, resume checkpoint `K`. That complete checkpoint contains attribution
through diagnostic update `K-1` and the pending training batch for update `K`. The interrupted update
may already have graded its training/readout responses, even though its checkpoint was never committed.

## Investigate and preserve the failure

1. Preserve all four gate readiness records, trainer/launcher logs, metrics and process-interruption
   evidence. A gate timeout is different from an observed process interruption; record which occurred.
   Signal only a verified trainer process group when inducing the authorized test failure. Leave the
   supervisor alive to release its services and publish the failed terminal locally and in S3.
2. Require the failed attempt's tmux session, rank PIDs, vLLM PID file and all compute processes on the
   allocated GPUs to be absent. Do not launch a successor during recovery. The helper refuses ambiguous
   ownership; it never kills processes or repairs missing terminal/election records.
3. Keep the failed attempt's exact launch request. Store the request copy, plan and recovery archive
   outside the run/upload tree. The local archive must be on the same filesystem for directory renames.
   Preserve provisional gradient attempt directories and diagnostic logs in place. If diagnostic scratch
   is needed to investigate the failure, preserve it separately before the normal launcher clears it.

## Review and apply the narrow plan

Run from the pinned project environment (`PYTHONPATH=scripts:rl-envs/src`, with the actual worker
`VIRTUAL_ENV`). Set `PYTHONDONTWRITEBYTECODE=1` before importing the helper, so imports do not add
`__pycache__` files to the frozen source tree. The executing project must match `paths.project_dir` in the failed request: use the
original clean Git checkout with its original request, or the frozen worker source with its immutable
worker request. Both must be at the failed request's `repository_commit`. The CLI checks source identity before AWS
access; do not rewrite the failed request to bypass a mismatch. First inspect the command help:

```sh
export PYTHONDONTWRITEBYTECODE=1
uv run --active --no-sync python -m hsg_diagnostics.attempts_and_resume.recover_checkpoint_gate --help
uv run --active --no-sync python -m hsg_diagnostics.attempts_and_resume.recover_checkpoint_gate plan \
  --request /workspace/validation/failed-request.yaml \
  --output /workspace/validation/recovery-plan.json
```

`plan` reads local/S3 state and creates only the outside-run plan file. It checks the elected failed
attempt, the unreleased four-rank gate, the previous checkpoint structure, all local checkpoint payload
checksums (including exact attribution), matching remote manifest/sidecars/completion, and absence of
committed update-`K` artifacts. Hashing streams files and adds recovery-time disk I/O.
Large completed S3 payloads are not downloaded again: their validation uses the existing manifest and
successful completion-publication contract. This is not a fresh byte-for-byte audit of all remote history.

Inspect the plan's attempt ID, `K`, protected checkpoint inventory, local roots, S3 keys/VersionIds,
label policy and byte totals. The only roots eligible for quarantine are:

| Path relative to the outer run | Meaning |
| --- | --- |
| `run/checkpoints/checkpoint-(K+1)` | Unfinished model/optimizer/attribution state |
| `run/async_state/checkpoint-(K+1)` | Unfinished pending-batch sidecars |
| `run/rollouts/readout/step_K` | Abandoned readout data, six-digit step |
| `run/eval_logs/readout/step_K.eval` | Matching abandoned eval, if present |
| `run/rollouts/rankNN/stepKKKK.jsonl` | Four optional training logs that resume can overwrite |
| `behaviors/unfaithful_cot/<active definition>/step_K` | Entire uncommitted label set |
| `behaviors/emergent_misalignment/<active definition>/step_K` | In a run that tracks EM: its uncommitted EM readout, labels and log-probabilities |

The helper deliberately regenerates **all 64 training and 576 readout CoT labels** for this disposable
update. It keeps the checkpoint-restored training responses/rewards and completed attribution history.
Fresh labels can change the replayed update's CoT S/C decomposition and later diagnostic attribution.
In a run that tracks EM (`trainer.track_em` in the request), the replayed update also samples a new EM
readout and regenerates all 64 training and 672 readout EM labels, so that update's EM rate and EM S/C
decomposition can change too. The plan file's label policy covers only the CoT labels; the EM counts are
in the summary `plan` prints.
This is not an identical stochastic replay claim. Shared definitions and completed label sets stay intact.

Apply only the digest printed by the reviewed plan:

```sh
uv run --active --no-sync python -m hsg_diagnostics.attempts_and_resume.recover_checkpoint_gate apply \
  --request /workspace/validation/failed-request.yaml \
  --plan /workspace/validation/recovery-plan.json \
  --expected-plan-sha256 REVIEWED_SHA256 \
  --archive-directory /workspace/validation/recovery-archive
```

Local roots are hash-checked and renamed into `recovery-archive/quarantine`; this requires no extra
whole-tensor RAM or local copying. The operation proceeds per root, so interruption can leave a partial
quarantine. Reusing the same plan/archive safely recognizes roots already moved. Remote payloads are
streamed in bounded chunks into the archive and rechecked before **any** S3 retirement. Budget free
archive disk space for the plan's remote byte total, plus metadata; keep that evidence after the test.

The bucket must have versioning enabled. Retirement creates conditional delete markers and preserves
original data versions; receipts record both. AWS conditions deletion on ETag, not VersionId, so this
is not an atomic transaction against concurrent writers. The helper checks quiescence and version
changes and refuses unsafe retries. See the [AWS DeleteObject contract](https://docs.aws.amazon.com/AmazonS3/latest/API/API_DeleteObject.html).

After interruption, use the same exact plan and archive. A known completed rename or receipted S3
marker can be verified and resumed. An interrupted local record write, partial download, missing receipt after an uncertain delete, a
changed source/version or another attempt requires investigation. Never clear receipts, create a new
plan around already-retired keys, or delete original VersionIds merely to make a retry pass.

## Restart and assess

Require the final `complete.json` plus `s3/receipt.json`, unchanged checkpoint `K`, and absence of
abandoned active keys. Create a new ordinary **resume** request for checkpoint `K`, gate disabled and
a fresh metrics directory. Run the standard launch `plan` and `validate`, then launch the authorized
continuation. The helper does not modify the failed request or create this successor itself.

Check exact attribution restoration, original epoch continuity and subsequent committed updates.
Verify regenerated labels correspond to the new readout, all 640 labels complete (and all 736 EM labels
in a run that tracks EM), and sketch-only archives remain enabled. Report inherited-memory residuals with
the declared numerical tolerance.
Measure checkpoint size/save/load/upload/RSS separately from the induced fault and recovery overhead.
CPU filesystem/S3 simulation tests do not establish real DeepSpeed recovery, AWS permissions, production
label freshness or checkpoint costs. Those conclusions require the actual GPU test receipts.
