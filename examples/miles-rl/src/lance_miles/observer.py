"""What the trainer computed, written back to Lance through Miles' observer plugin interface (no fork).

Miles discovers observers through the `miles.observers` entry point; this package registers one in pyproject.toml,
so installing it in the environment that runs Miles is all it takes.

    LANCE_SIGNALS_URI=/data/run/g0/signals.lancedb LANCE_RUN_ID=g0-a1 python train_async.py ...

Tables (append-only; one LanceDB directory per generation):
- training_signals: one row per trained sample per rollout step, from the FSDP actor's `train_tokens` report
  (fsdp_utils/actor.py `_after_rollout`): reward as trained on (after GRPO normalization), loss mask, and the
  per-token log_probs, rollout_log_probs, ref_log_probs, entropy, advantages, returns the step actually used.
- train_metrics: every `metrics` report from the train process (loss, KL, grad_norm, lr, ...), as JSON.

Checkpoint manifests are not written here: Miles' FSDP save has no post-save hook, so a driver script has to publish
them after the files are saved (see the README).

Disabled (Miles runs as if it were not installed) unless LANCE_SIGNALS_URI is set. Miles isolates observer errors:
a failing write is logged and training goes on, so check the row counts afterwards (lance_miles.verify).
"""
import json
import os
import threading

try:  # Miles' no-op defaults for every event we do not handle (it calls each method on each observer).
    from miles.utils.observers import Observer as _Base
except ImportError:  # Unit tests without Miles.
    _Base = object

KEY = "LANCE_SIGNALS_URI"
_F32 = ("log_probs", "rollout_log_probs", "ref_log_probs", "entropy", "ref_entropy", "advantages", "returns")


def _schemas():
    import pyarrow as pa

    f32 = pa.list_(pa.float32())
    return {
        "training_signals": pa.schema([
            ("run_id", pa.string()), ("rollout_id", pa.int64()), ("sample_index", pa.int64()), ("rank", pa.int64()),
            ("response_length", pa.int64()), ("total_length", pa.int64()), ("reward", pa.float64()),
            ("truncated", pa.bool_()), ("loss_mask", pa.list_(pa.int8())), ("positions", pa.list_(pa.int32())),
            *((name, f32) for name in _F32),
        ]),
        "train_metrics": pa.schema([
            ("run_id", pa.string()), ("role", pa.string()), ("rank", pa.int64()), ("step_key", pa.string()),
            ("step", pa.int64()), ("metrics_json", pa.string()),
        ]),
    }


def _list(values, cast):
    return None if values is None else [cast(x) for x in values.tolist()]


class LanceObserver(_Base):
    """The Miles Observer methods this PoC needs; the rest are Miles' no-op defaults."""

    def __init__(self):
        self._uri = os.environ.get(KEY)
        self._run_id = os.environ.get("LANCE_RUN_ID", "")
        self._role, self._rank = "", -1
        self._db = None
        self._lock = threading.Lock()  # end_process may run on its own thread while an event is reported

    def enabled(self):
        return bool(self._uri)

    def start_run(self, run):
        # Workers the driver launches get these; they usually inherit them anyway.
        return {KEY: self._uri, "LANCE_RUN_ID": self._run_id}

    def start_process(self, process):
        self._role, self._rank = process["role"], process["rank"]

    def _append(self, name, rows):
        import lancedb

        with self._lock:
            if self._db is None:
                self._db = lancedb.connect(self._uri)
            if name in self._db.list_tables().tables:
                self._db.open_table(name).add(rows)
            else:
                # Several processes may race to create it; the loser appends.
                try:
                    self._db.create_table(name, data=rows, schema=_schemas()[name])
                except (ValueError, OSError):
                    self._db.open_table(name).add(rows)

    def train_tokens(self, rollout_id, *, rows):
        self._append("training_signals", [{
            "run_id": self._run_id, "rollout_id": int(rollout_id), "sample_index": int(r["sample_index"]),
            "rank": int(r["rank"]), "response_length": int(r["response_length"]),
            "total_length": int(r["total_length"]), "reward": float(r["reward"]), "truncated": r["truncated"],
            "loss_mask": _list(r["loss_mask"], int), "positions": _list(r["positions"], int),
            **{name: _list(r.get(name), float) for name in _F32},
        } for r in rows])

    def metrics(self, metrics, *, step_key, step):
        if self._role != "train":  # The rollout manager logs rollout metrics; lance_miles.rollout_log archives rollouts.
            return
        self._append("train_metrics", [{
            "run_id": self._run_id, "role": self._role, "rank": int(self._rank), "step_key": step_key,
            "step": None if step is None else int(step), "metrics_json": json.dumps(metrics, default=str, sort_keys=True),
        }])
