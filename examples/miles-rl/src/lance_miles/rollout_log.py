"""Archive the rollouts Miles selected for training in a lance-context RolloutStore.

    export LANCE_ROLLOUT_URI=/data/rollouts.lance LANCE_RUN_ID=g0_attempt1
    python train_async.py ... --custom-rollout-log-function-path lance_miles.rollout_log.log_rollout_data

The variables must reach the Ray process that runs the rollout executor (lance_miles.observer passes them on).
Use a new LANCE_RUN_ID for every attempt: embedded RolloutStore has a crash window between add() and flush() where
unflushed WAL rows are invisible on reopen, and embedded multi-process writes can fence each other.
Writes are synchronous, and an error stops the rollout instead of losing data.
Rewards are the values before normalization; advantages do not exist yet at this point.
"""

import json
import math
import posixpath
import struct
from collections import Counter
from dataclasses import asdict

from lance_context import RolloutStore

from .fingerprint import digest, scalar_reward
from .observer import require_env

_stores = {}
# Replay arrays can be far larger than the text. Record that they existed, but do not copy them.
_NOT_ARCHIVED = (
    "multimodal_inputs",
    "multimodal_train_inputs",
    "rollout_topk_token_ids",
    "rollout_topk_log_probs",
    "rollout_sampling_mask",
    "rollout_routed_experts",
    "rollout_indexer_topk",
)
_AUTO_STORE_FIELDS = ("content_type", "created_at")
_F32_SCALAR_FIELDS = ("raw_reward", "reward", "advantage", "score")
_F32_LIST_FIELDS = ("output_logprobs", "input_logprobs", "ref_logprobs")


def _to_f32(value, label):
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{label}: non-finite float value {value!r}")
    packed = struct.unpack("<f", struct.pack("<f", val))[0]
    if not math.isfinite(packed):
        raise ValueError(f"{label}: value overflows float32 {value!r}")
    return 0.0 if packed == 0.0 else packed


def record_content_sha256(record):
    """Canonical SHA256 over a RolloutStore record, invariant across Arrow float32 storage round-trips.

    Note: pass a full record (from to_records(), store.list(), or store.get_trajectory());
    lance-context 0.6.7's store.get(id) omits model_input_string and several text columns.
    """
    normalized = {
        k: v for k, v in record.items() if v is not None and k not in _AUTO_STORE_FIELDS
    }
    rid = record.get("id", "?")
    for field in _F32_SCALAR_FIELDS:
        if field in normalized:
            normalized[field] = _to_f32(normalized[field], f"{rid}: {field}")
    for field in _F32_LIST_FIELDS:
        if field in normalized:
            normalized[field] = [
                _to_f32(x, f"{rid}: {field}") for x in normalized[field]
            ]
    meta = normalized.get("metadata")
    if isinstance(meta, dict):
        meta = {k: v for k, v in meta.items() if k != "content_sha256"}
        normalized["metadata"] = meta
    normalized = json.loads(json.dumps(normalized, default=str, allow_nan=False))
    return digest(normalized)


def _fetch_full_row(store, rid, fallback_row):
    """Work around lance-context 0.6.7 store.get(id) omitting model_input_string/text columns."""
    rollout_id = fallback_row.get("rollout_id")
    if rollout_id is not None and hasattr(store, "get_trajectory"):
        for row in store.get_trajectory(rollout_id):
            if row.get("id") == rid:
                return row
    return fallback_row


def _stable_problem_id(run_id, step, sample):
    """Prefer a stable prompt/task ID for cross-step RolloutStore filtering; fall back to step group."""
    if isinstance(sample.metadata, dict):
        task_id = sample.metadata.get("task_id")
        if (
            isinstance(task_id, (str, int))
            and not isinstance(task_id, bool)
            and str(task_id)
        ):
            return str(task_id)
    return (
        None if sample.group_index is None else f"{run_id}:{step}:{sample.group_index}"
    )


def to_records(run_id, step, samples, reward_key=None):
    records, segments = [], Counter()
    for position, sample in enumerate(samples):
        rollout = next(
            (x for x in (sample.rollout_id, sample.index) if x is not None),
            f"position{position}",
        )
        model = sample.trainer_model_id
        prefix = ":".join(
            str(x) for x in (run_id, model, step, rollout) if x is not None
        )
        segment = segments[
            prefix
        ]  # One rollout can be split into several training samples.
        segments[prefix] += 1
        split = len(sample.tokens) - sample.response_length
        if split < 0:
            raise ValueError(f"{prefix}: response is longer than the token list")
        for name in ("loss_mask", "rollout_log_probs"):
            values = getattr(sample, name)
            if values is not None and len(values) != sample.response_length:
                raise ValueError(f"{prefix}: {name} does not match response_length")
        reward = scalar_reward(sample.reward, reward_key)
        raw_reward = (
            None if reward is None else _to_f32(reward, f"{prefix}: raw_reward")
        )
        output_logprobs = (
            None
            if sample.rollout_log_probs is None
            else [
                _to_f32(x, f"{prefix}: rollout_log_probs")
                for x in sample.rollout_log_probs
            ]
        )
        calls = [asdict(call) for call in sample.weight_versions]
        versions = sorted({span["version"] for call in calls for span in call["spans"]})
        group_id = (
            None
            if sample.group_index is None
            else f"{run_id}:{step}:{sample.group_index}"
        )
        record = {
            "id": f"{prefix}:{segment}",
            "rollout_id": prefix,
            "sequence_order": segment,
            "role": "assistant",
            "problem_id": _stable_problem_id(run_id, step, sample),
            "content": sample.response,
            "model_input_string": sample.prompt
            if isinstance(sample.prompt, str)
            else json.dumps(sample.prompt),
            "input_tokens": list(sample.tokens[:split]),
            "output_tokens": list(sample.tokens[split:]),
            "num_input_tokens": split,
            "num_output_tokens": sample.response_length,
            "output_logprobs": output_logprobs,
            "loss_mask": sample.loss_mask,
            "raw_reward": raw_reward,
            "include_in_training": not sample.remove_sample,
            # One value can be filtered on. Several mean the weights changed during this rollout.
            "policy_version": ",".join(versions) or None,
            "metadata": {
                "run_id": run_id,
                "step": step,
                "group_id": group_id,
                "status": sample.status.value,
                "label": sample.label,
                "reward": sample.reward,
                "weight_versions": calls,
                "sample": sample.metadata,
                "not_archived": [
                    n for n in _NOT_ARCHIVED if getattr(sample, n) is not None
                ],
            },
        }
        # Known limit: unknown metadata objects become strings; define a typed schema if users need them back.
        record = json.loads(
            json.dumps(
                {k: v for k, v in record.items() if v is not None},
                default=str,
                allow_nan=False,
            )
        )
        record["metadata"]["content_sha256"] = record_content_sha256(record)
        records.append(record)
    return records


def _stored(store, uri, ids):
    """The rows already stored under these ids.

    With RolloutStore.cleanup_wal() (lance-context#1300) everything is merged first and one LanceDB query reads them:
    about 20 ms for 64 ids whatever the table holds. Without it, one store.get() per id, and every get scans every
    unmerged step written so far: 64 ids took 0.2 s after one step and 3 s after twelve.
    """
    if not ids:  # "id IN ()" is not valid SQL.
        return {}
    if uri is None or not hasattr(store, "cleanup_wal"):
        return {rid: row for rid in ids if (row := store.get(rid)) is not None}
    while store.cleanup_wal():  # One call merges at most 8 generations; rows left unmerged would be missed below.
        pass
    import lancedb

    parent, name = posixpath.split(uri.rstrip("/"))
    db = lancedb.connect(parent or ".")
    name = name.removesuffix(".lance")
    if name not in db.list_tables().tables:
        return {}
    quoted = ", ".join("'" + rid.replace("'", "''") + "'" for rid in ids)
    rows = (
        db.open_table(name)
        .search()
        .where(f"id IN ({quoted})")
        .select(["id", "metadata"])
        .limit(len(ids) + 1)
        .to_list()
    )
    return {
        r["id"]: {**r, "metadata": json.loads(r["metadata"]) if r["metadata"] else None}
        for r in rows
    }


def write(store, records, uri=None):
    """Skip rows that are already stored. Refuse duplicates within a batch or content conflicts.

    uri: where store was opened; lets the lookup of existing rows be one query (see _stored)."""
    ids = [record["id"] for record in records]
    duplicates = sorted(rid for rid, n in Counter(ids).items() if n > 1)
    if duplicates:
        raise ValueError(f"{duplicates[0]}: duplicate record id within batch")
    stored = _stored(store, uri, ids)
    new = []
    for record in records:
        rid = record["id"]
        new_meta = (
            record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        )
        expected_sha = new_meta.get("content_sha256") or record_content_sha256(record)
        old = stored.get(rid)
        if old is None:
            new.append(record)
        else:
            old_meta = (
                old.get("metadata") if isinstance(old.get("metadata"), dict) else {}
            )
            old_sha = old_meta.get("content_sha256")
            if old_sha is None:
                old_sha = record_content_sha256(
                    _fetch_full_row(store, rid, store.get(rid))
                )
            if old_sha != expected_sha:
                raise ValueError(
                    f"{rid} already exists with different content; use a new LANCE_RUN_ID"
                )
    if new:
        store.add(new)
        store.flush()
    return len(new)


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    uri = require_env("LANCE_ROLLOUT_URI")
    if uri not in _stores:
        _stores[uri] = RolloutStore.open(uri)
    store = _stores[uri]
    write(
        store,
        to_records(
            require_env("LANCE_RUN_ID"),
            rollout_id,
            samples,
            getattr(args, "reward_key", None),
        ),
        uri,
    )
    # Merge this step's MemWAL generations so LanceDB/pylance see the rows (lance-context#1297). Older
    # lance-context releases have no cleanup_wal(); there only RolloutStore itself can read the table.
    if hasattr(store, "cleanup_wal"):
        while store.cleanup_wal():
            pass
    return False  # Keep Miles' own metrics.
