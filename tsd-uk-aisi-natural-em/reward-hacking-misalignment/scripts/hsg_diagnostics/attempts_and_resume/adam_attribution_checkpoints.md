# Adam attribution across checkpoints

Gradient archives retain their configured sketch representation. Adam channel attribution keeps its
existing exact, rank-local CPU FP32 first moments and saves them alongside the optimizer at every
completed diagnostic update. No gradient history is needed to resume these moments.

For checkpoint `k`, attribution includes diagnostic update `k - 1`. Each trainer rank writes
`checkpoints/checkpoint-k/adam_attribution/rankNNNNN.pt` before the async manifest is published.
The manifest records each file's size and SHA256. Failed writes, missing ranks, and checksum mismatches
prevent checkpoint completion or restoration. Temporary writes stay outside the checkpoint tree.
Identical repeated writes are accepted; different bytes cannot overwrite an existing rank file.

On same-run resume, the runner restores attribution after Adam's state is loaded and before starting
future work. The payload validates its version, parameter schema, rank/world size, ZeRO subgroup layout,
optimizer counter and hyperparameters. The next diagnostic update also validates the label set and
consecutive update counters before advancing moments.

New forks also restore the parent's saved channel moments and original epoch by default. The launcher
requires every rank's attribution file in the pinned parent inventory and checks the parent's accounting
and unfaithful-CoT definition. The runner restores the moments after loading the optimizer, before generating
the child's first batch. It publishes the child's bootstrap attribution as exact, preserving the original
parent file bytes. A restart from that bootstrap checkpoint uses the ordinary exact restore path.

Missing or incompatible state stops startup rather than silently discarding the split. For a deliberately
new attribution epoch, set `init_checkpoint.adam_attribution_policy: reset` in the launch request
(`--init-adam-attribution-policy reset` for the runner). The default is `preserve`. A pointer written by
`launching/import_published_checkpoint.py` lists no attribution files, so it sets `reset`. The run config records
this choice; ordinary resumes cannot change it. Historical forks without this field retain their
original reset behavior at the bootstrap boundary, while their later exact checkpoints restore normally.
Changing only the readout weighting does not invalidate the saved component momentum vectors.

The async manifest's `adam_attribution_state` describes the checkpoint:

| Value | Resume behavior |
| --- | --- |
| `exact` | Restore the channel moments and original attribution epoch. |
| `empty` | No retained channel moments, as at a fresh start or after an intentionally unmeasured update. |
| `external` | An explicit reset or historical fork preserves source bytes without restoring their channel history. Valid only at its nonzero bootstrap step. A preserving fork rejects this state. |
| Absent (legacy) | Start a new epoch and report earlier optimizer momentum as inherited memory. |

With measurement on every update and a fresh optimizer, restarts therefore introduce no additional
inherited-memory contribution. Existing inherited momentum remains explicitly represented when
resuming a legacy or externally initialized run. Skipped diagnostic updates start a new epoch because
their missing channel gradients cannot be attributed retrospectively from optimizer state alone.

## Resource cost

For `L` behavior labels and `P_rank` local FP32 optimizer coordinates (including partition padding),
the retained channel state and tensor payload occupy `4 * (2L + 2) * P_rank` bytes per rank, plus small
serialization metadata. This CPU state already existed before persistence; checkpointing adds storage
and disk/upload I/O, without adding a persistent GPU allocation or a second full CPU tensor copy.
Finite-value validation temporarily allocates Boolean tensors per subgroup. Checksums stream bytes.
Each rank verifies its own attribution checksum during distributed restore; offline verification checks
all ranks. Retaining every checkpoint multiplies the disk/S3 cost by the checkpoint count.

## Validation scope

CPU tests compare every channel with uninterrupted Adam updates through repeated save/load cycles,
including clipping, changing learning rates, multiple labels and nonzero inherited moments. Lifecycle
tests execute production checkpoint methods with simulated collectives and real file/manifest
validation. Fork tests cover startup, bootstrap recovery, subsequent resumes, immutable parent bytes,
explicit resets, and missing or mismatched labels before generation. These tests do not establish
end-to-end DeepSpeed/TRL or GPU resume equality; that requires
a matched interrupted/uninterrupted run in the training environment.

For the disposable interrupted-publication test, use the
[checkpoint gate recovery procedure](checkpoint_gate_recovery.md). It preserves unfinished local/S3
artifacts and clears the uncommitted label set before ordinary resume; checkpoint persistence alone
does not remove abandoned label caches.
