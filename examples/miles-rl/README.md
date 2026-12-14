# Miles RL with Lance in the training path

Train with [Miles](https://github.com/radixark/miles) (RL post-training: FSDP trainer + SGLang rollout) so that the
training data **goes through Lance**, and what the trainer computes is **written back to Lance**. No fork of Miles:
everything plugs in through Miles' existing extension points.

```
SGLang generates a group ─► LanceDataBuffer.put ─► buffer.lancedb/groups   (typed columns + verified payload)
                                                          │
trainer asks for a batch ─► LanceDataBuffer.get ◄─────────┘  read back, sha256 checked, served logged
                              │
                              ├─► rollout_log hook ─► rollouts.lance   (lance-context RolloutStore)
                              └─► FSDP trainer ─► observer ─► signals.lancedb   (reward, mask, advantages per token)
```

| Piece | Miles extension point | What it writes |
|---|---|---|
| `lance_miles.buffer.LanceDataBuffer` | `--custom-async-data-buffer-path` | `groups`: every generated group, with typed columns (sample index, tokens, response length, rollout logprobs, rewards, weight versions) and a pickled payload + sha256. `served`: which groups each training step got. |
| `lance_miles.rollout_log.log_rollout_data` | `--custom-rollout-log-function-path` | One `RolloutStore` row per sample that goes into training conversion, with a content hash. |
| `lance_miles.observer.LanceObserver` | `miles.observers` entry point (installing this package registers it) | `training_signals`: per sample per step, the reward as trained on (after GRPO normalization), loss mask, and per-token log probs, advantages, etc. `train_metrics`: loss, grad norm, ... |
| `lance_miles.verify` | — | Checks after a run: the samples that reached training are exactly the ones Lance served, by content; the trainer's signals cover exactly those samples. |

What stays in Miles: which groups to train on, staleness filtering and backpressure are Miles' in-memory logic. Lance
holds and verifies the data, and records what was chosen. "Served" means handed to Miles' rollout executor, which
turns it into tensors for the trainer; it is not a trainer receipt (`training_signals` is). `groups` has no loss mask
column: Miles fills the mask in during conversion, after `put`; the mask the trainer used is in `training_signals`.

## Run it

Needs 2 GPUs: Miles does not colocate the FSDP trainer with fully-async rollout.

Miles' GPU stack (CUDA, PyTorch, SGLang, Ray) is not something `pip` can resolve; Miles ships it as a Docker image.
The verified runs below used `radixark/miles@sha256:7f695fc10503f34d7dc045c44e46ef20a3cc967aa61ab296cea8e78c4c652d50`
(`dev-202612081956`) with Miles checked out at `c6facb7` inside it. `--no-deps` keeps pip from replacing the image's
CUDA builds; that only works because the image already holds Miles' dependencies. Inside the container:

```bash
cd /root/miles && git fetch --depth=1 origin c6facb7b8aa984e9f8b83488ac867b2e74f11ce5 \
  && git checkout --detach FETCH_HEAD && pip install -e . --no-deps
# That image has opentelemetry-api 1.46.1 next to sdk 1.45.2, and Ray's dashboard agent fails to start
# (radixark/miles#5156; newer images fix it, #5198).
pip install opentelemetry-api==1.45.2
pip install -e /path/to/lance-context/examples/miles-rl   # brings lance-context and lancedb
lance-miles-example --miles-dir /root/miles --model /path/to/Qwen3-0.6B --out ./run1
```

The task is multiplication answered as `<answer>N</answer>` (format 0.1, correct +1.0), 2 steps × 8 prompts × 8
samples, plus a held-out eval set before and after. Afterwards `run1/summary.json` holds what `lance_miles.verify`
found. The environment variables that point the hooks at their tables (`LANCE_BUFFER_URI`, `LANCE_ROLLOUT_URI`,
`LANCE_SIGNALS_URI`, `LANCE_RUN_ID`, `LANCE_EVAL_LOG`) are set for the driver; the observer returns them from
`start_run`, so Miles sets them in every Ray worker it launches, also on a Ray cluster that was already running. It
refuses the run without `LANCE_RUN_ID`; a hook whose own variable is missing raises when it starts in its worker. Workers Miles does not launch itself (a Kubernetes run's)
do not get them: set them in the pod spec.

CPU tests (no GPU; the buffer tests use Miles' real `DefaultDataBuffer`):

```bash
cd examples/miles-rl
MILES_SRC=/path/to/miles uv run --extra tests pytest
```

CI runs the same tests against Miles `c6facb7` (`.github/workflows/examples-miles-rl.yml`).

## What has been verified

The adapter was run on Modal (2× A100-40GB, Qwen3-0.6B, Miles `c6facb7`) inside a multi-generation loop, with the same
hooks and flags as `run.py`. This script itself is a trimmed version of that loop and has not yet been run as-is on GPU.

- **Training data through Lance, 3 generations** (each starting from the previous checkpoint, 14 min total). In every
  generation, every sample that reached training conversion matched, by content, a group Lance served at that step.
  Each generation wrote 33 groups and served 16: the rest were generated faster than training consumed them.
- **Training write-back, 2 generations.** `training_signals` held exactly the served samples (128 per generation,
  64 per step), each with loss mask, reward and per-token advantages. Advantages equalled the normalized reward on
  every token, 128/128. The current `check_signals` (whole response covered, arrays complete and finite) passes on
  both generations' tables as downloaded.
- Reading the tables answered questions the logs did not: every group in a generation was generated by the starting
  weights (async rollout finished before the first update arrived), and in all-wrong groups GRPO's std normalization
  turns the 0.0-vs-0.1 format difference into full-size advantages (e.g. −2.47).

## Limits

- One `LANCE_RUN_ID` per attempt: the buffer refuses a run id that already has rows. To resume from a Miles
  checkpoint, start with a new `LANCE_RUN_ID` and Miles' `--load`. The buffer writes the groups the checkpoint still
  held to `groups` again under the new run's keys (`restored_from` holds the old key). `served.get_index` restarts at
  0 in the new run while Miles' step goes on, so pass `first_step` to `check_buffer` / `check_signals`. Resume
  assumes Miles' default `--update-weights-interval 1`: with a larger interval, a step prefetched before the
  checkpoint is replayed from the checkpoint without passing through this buffer. Tested on CPU with Miles' real
  `DefaultDataBuffer`; a resumed GPU run has not been done with this buffer yet.
- Single-turn text GRPO. Multi-turn, MoE routing and multimodal fields stay in the pickled payload, not in columns.
- Selection is still Miles' (see above). Making Lance choose the batch needs a reserved → applied → durable state
  per group, tied to committed checkpoints, so a crash neither loses nor double-trains a group.
- Checkpoint manifests (file hashes, parent, the batches trained) are not written by the plugin: Miles' FSDP save has
  no post-save hook, so a driver script has to publish them after saving.
- Embedded `RolloutStore` tables read as empty from LanceDB/pylance until their MemWAL generations are merged
  ([#1297](https://github.com/lance-format/lance-context/issues/1297)). `rollout_log` calls
  `RolloutStore.cleanup_wal()` after each step when the installed lance-context has it
  ([#1300](https://github.com/lance-format/lance-context/pull/1300)). The buffer and signals tables are plain
  LanceDB tables and readable by any Lance reader today.
- Without `cleanup_wal()`, `rollout_log` also gets slower every step: checking which rows already exist takes one
  `RolloutStore.get()` per row, and each scans every unmerged step (64 rows: 0.2 s after one step, 3 s after twelve,
  on an M1 Pro). With it, the check is one LanceDB query after the merge, about 50–70 ms per step out to 100 steps.
- `lance_miles.verify` assumes one training GPU: each sample's signals must cover its whole response on one rank.
  With context parallelism the ranks' positions have to be joined first.
- Scope: single-turn text GRPO. Multi-turn samples, MoE routing replay and multimodal inputs stay in the pickled
  payload only.
