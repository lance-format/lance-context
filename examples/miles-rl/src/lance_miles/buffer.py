"""Miles fully-async data buffer whose groups reach the trainer by way of a Lance table.

    export LANCE_BUFFER_URI=/data/run/g0/buffer.lancedb LANCE_RUN_ID=g0-a1
    python train_async.py --fully-async ... --custom-async-data-buffer-path lance_miles.buffer.LanceDataBuffer

put(): every finished group is pickled and appended to the `groups` table before Miles' filters see it,
so the table is an audit log of everything generated, including groups Miles later rejects or drops as stale.
get(): Miles' default logic picks which groups to train on (filters, staleness, capacity); the groups
handed on are then read back from Lance, checked against the digest written at put time, and unpickled.
The served group keys are appended to the `served` table with the get index.

Besides the pickle (the cold, complete copy that get() unpickles so Miles' default converter runs
unchanged), each group row has typed hot columns: per-sample Miles sample index, tokens, response length,
rollout logprobs. No loss mask: Miles fills it in later, during conversion, so at put() time it is empty; the mask the
trainer used is in training_signals. They are queryable without unpickling, and sample_indices joins training_signals (lance_miles.observer).
Scope: single-turn text GRPO; not every Sample field is a column (multi-turn, MoE routing, multimodal stay in the pickle).

Scope: the training payload goes through Lance (written, read back, verified). Queueing, selection and
backpressure are still Miles' in-memory logic, which also still holds the objects. "Served" means handed
to the rollout executor, which converts it to tensors for the trainer; it is not a trainer receipt.

Keys are LANCE_RUN_ID plus counters that start at 0, so the buffer refuses a run id that already has rows: use a new
run id per attempt. To resume from a Miles checkpoint, start the new attempt with a new LANCE_RUN_ID and Miles' --load.
load_state_dict() writes the groups the checkpoint still held to the groups table again, under the new run's keys,
with restored_from set to their key in the earlier run. served.get_index counts gets within one run id, so a resumed
run starts it at 0 while Miles' step goes on; pass first_step to lance_miles.verify. Resume assumes Miles'
default --update-weights-interval 1: with a larger interval, a step prefetched before the checkpoint is replayed from
Miles' checkpoint and never passes through this buffer (verify then fails on that step's training signals).
"""

import asyncio
import hashlib
import pickle

from miles.rollout.fully_async_data_buffer import DefaultDataBuffer, first_sample

from .fingerprint import sample_fingerprint, scalar_reward
from .observer import require_env

KEY = "lance_buffer_key"


def _schemas():
    import pyarrow as pa

    return {
        "groups": pa.schema(
            [
                ("key", pa.string()),
                ("run_id", pa.string()),
                ("seq", pa.int64()),
                ("task_id", pa.string()),
                ("prompt_table_version", pa.int64()),
                ("rewards", pa.list_(pa.float64())),
                ("statuses", pa.list_(pa.string())),
                ("weight_versions", pa.list_(pa.string())),
                ("sample_fingerprints", pa.list_(pa.string())),
                ("sample_indices", pa.list_(pa.int64())),
                ("tokens", pa.list_(pa.list_(pa.int64()))),
                ("response_lengths", pa.list_(pa.int64())),
                ("rollout_log_probs", pa.list_(pa.list_(pa.float32()))),
                ("restored_from", pa.string()),
                ("payload_sha256", pa.string()),
                ("payload", pa.large_binary()),
            ]
        ),
        "served": pa.schema(
            [
                ("key", pa.string()),
                ("run_id", pa.string()),
                ("get_index", pa.int64()),
                ("current_version", pa.string()),
            ]
        ),
    }


def _samples(group):
    for item in group:
        yield from (item if isinstance(item, list) else [item])


def _versions(sample):
    return sorted(
        {span.version for call in sample.weight_versions or [] for span in call.spans}
    )


class LanceDataBuffer(DefaultDataBuffer):
    def __init__(self, input):
        super().__init__(input)
        import lancedb

        self._db = lancedb.connect(require_env("LANCE_BUFFER_URI"))
        self._run_id = require_env("LANCE_RUN_ID")
        quoted = self._run_id.replace("'", "''")
        for name in set(self._db.list_tables().tables) & set(_schemas()):
            if self._db.open_table(name).count_rows(f"run_id = '{quoted}'"):
                raise RuntimeError(
                    f"{name} already holds rows of LANCE_RUN_ID={self._run_id}; "
                    "this buffer only starts fresh runs, use a new run id"
                )
        self._seq = 0
        self._gets = 0
        self._tables = {}
        # put() runs in Miles' producer task and get() in the drain task, on one event loop. Both hand table
        # IO to threads, so without this lock two threads could open, create or append at once.
        self._io = asyncio.Lock()

    def load_state_dict(self, state):
        # Miles restores before the producer starts, so nothing else uses the tables yet.
        super().load_state_dict(
            state
        )  # Miles' rules: some groups are dropped instead of restored.
        if self._buffer:
            self._append(
                "groups", [self._row(entry, restored=True) for entry in self._buffer]
            )

    def _append(self, name, rows):
        if name not in self._tables:
            names = self._db.list_tables().tables
            self._tables[name] = self._db.open_table(name) if name in names else None
        if self._tables[name] is None:
            self._tables[name] = self._db.create_table(
                name, data=rows, schema=_schemas()[name]
            )
        else:
            self._tables[name].add(rows)

    async def put(self, input):
        if (
            not input.group
        ):  # Nothing to archive; let Miles decide what an empty group means.
            return await super().put(input)
        row = self._row(input)
        async with self._io:
            await asyncio.to_thread(self._append, "groups", [row])
        await super().put(input)

    def _row(self, input, restored=False):
        """Key the group for this run (in its samples' metadata too) and build its groups row."""
        head = first_sample(input.group)
        restored_from = (head.metadata or {}).get(KEY) if restored else None
        key = f"{self._run_id}:{self._seq}"
        self._seq += 1
        for sample in _samples(input.group):
            if sample.metadata is None:
                sample.metadata = {}
            sample.metadata[KEY] = key
        payload = pickle.dumps(input, protocol=pickle.HIGHEST_PROTOCOL)
        reward_key = getattr(self._args, "reward_key", None)
        rewards = [scalar_reward(s.reward, reward_key) for s in _samples(input.group)]
        rewards = [r if isinstance(r, (int, float)) else None for r in rewards]
        row = {
            "key": key,
            "run_id": self._run_id,
            "seq": self._seq - 1,
            "restored_from": restored_from,
            "task_id": str(head.metadata.get("task_id", "")),
            "prompt_table_version": int(head.metadata.get("prompt_table_version", -1)),
            "rewards": [float("nan") if r is None else float(r) for r in rewards],
            "statuses": [s.status.value for s in _samples(input.group)],
            "weight_versions": sorted(
                {str(v) for s in _samples(input.group) for v in _versions(s)}
            ),
            "sample_fingerprints": [
                sample_fingerprint(
                    s.prompt,
                    s.tokens,
                    s.response_length,
                    r,
                    s.rollout_log_probs,
                    s.loss_mask,
                )
                for s, r in zip(_samples(input.group), rewards)
            ],
            "sample_indices": [
                -1 if s.index is None else int(s.index) for s in _samples(input.group)
            ],
            "tokens": [[int(t) for t in s.tokens] for s in _samples(input.group)],
            "response_lengths": [int(s.response_length) for s in _samples(input.group)],
            "rollout_log_probs": [
                None
                if s.rollout_log_probs is None
                else [float(x) for x in s.rollout_log_probs]
                for s in _samples(input.group)
            ],
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "payload": payload,
        }
        return row

    async def get(self, *, num_groups, **context):
        chosen = await super().get(num_groups=num_groups, **context)
        keys = [first_sample(entry.group).metadata[KEY] for entry in chosen]
        async with self._io:
            rows = await asyncio.to_thread(self._read, keys)
        served = []
        for key in keys:
            row = rows[key]
            if hashlib.sha256(row["payload"]).hexdigest() != row["payload_sha256"]:
                raise RuntimeError(f"Lance buffer payload digest mismatch for {key}")
            group = pickle.loads(row["payload"])
            indices = [
                -1 if s.index is None else int(s.index) for s in _samples(group.group)
            ]
            if indices != list(
                row["sample_indices"]
            ):  # The hot columns must describe the payload served.
                raise RuntimeError(
                    f"Lance buffer hot columns disagree with the payload for {key}"
                )
            served.append(group)
        served_rows = [
            {
                "key": k,
                "run_id": self._run_id,
                "get_index": self._gets,
                "current_version": str(context.get("current_version")),
            }
            for k in keys
        ]
        async with self._io:
            await asyncio.to_thread(self._append, "served", served_rows)
        self._gets += 1
        return served

    def _read(self, keys):
        quoted = ", ".join("'" + k.replace("'", "''") + "'" for k in keys)
        table = self._db.open_table(
            "groups"
        )  # Reopen: see the latest version, as another reader would.
        rows = (
            table.search()
            .where(f"key IN ({quoted})")
            .select(["key", "payload", "payload_sha256", "sample_indices"])
            .limit(len(keys) + 1)
            .to_list()
        )
        found = {r["key"]: r for r in rows}
        if len(rows) != len(found):
            raise RuntimeError(
                f"Lance buffer holds duplicate keys among {sorted(keys)[:3]}"
            )
        missing = set(keys) - set(found)
        if missing:
            raise RuntimeError(
                f"Lance buffer is missing groups the trainer asked for: {sorted(missing)[:3]}"
            )
        return found
