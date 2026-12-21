"""Checks to run after a training run: did training use exactly what Lance served, and did the signals land?

    from lance_miles.verify import check_buffer, check_signals
    rows = [r for r in RolloutStore.open(rollout_uri).list() if r["metadata"]["run_id"] == run_id]
    check_buffer(buffer_uri, rows, run_id, steps=2, groups_per_step=8)
    check_signals(buffer_uri, signals_uri, run_id)

Both raise RuntimeError on a mismatch and return a summary dict otherwise.
"""

import hashlib
import math
from collections import Counter, defaultdict

from .observer import _F32


def _tables(uri, *names):
    import lancedb

    db = lancedb.connect(uri)
    existing = set(db.list_tables().tables)
    return [db.open_table(n) if n in existing else None for n in names]


def check_buffer(buffer_uri, rows, run_id, steps, groups_per_step, first_step=0):
    """Every training row archived by lance_miles.rollout_log must be a sample of a group Lance served at that step,
    with the same content (fingerprints), and every served group must still match its stored digest.

    rows: this run's records from the RolloutStore. The rollout log hook runs after the buffer and before tensors are
    built, so this proves what Lance served is what went into training conversion.
    first_step: Miles' step of this run's first get; nonzero for a run resumed from a checkpoint."""
    from .buffer import KEY
    from .fingerprint import record_fingerprint

    groups_t, served_t = _tables(buffer_uri, "groups", "served")
    groups = {r["key"]: r for r in groups_t.to_arrow().to_pylist()}
    served = [s for s in served_t.to_arrow().to_pylist() if s["run_id"] == run_id]
    keys = [c["key"] for c in served]
    if len(keys) != len(set(keys)) or len(keys) != steps * groups_per_step:
        raise RuntimeError(
            f"{run_id}: expected {steps * groups_per_step} distinct served groups, got {len(keys)}"
        )
    per_get = Counter(c["get_index"] for c in served)
    if per_get != {i: groups_per_step for i in range(steps)}:
        raise RuntimeError(f"{run_id}: served groups per training step {dict(per_get)}")
    for key in keys:
        g = groups.get(key)
        if g is None or hashlib.sha256(g["payload"]).hexdigest() != g["payload_sha256"]:
            raise RuntimeError(
                f"{run_id}: served group {key} missing or corrupt in Lance"
            )
    archived = defaultdict(list)
    for r in rows:
        archived[
            (r["metadata"]["step"] - first_step, r["metadata"]["sample"].get(KEY))
        ].append(record_fingerprint(r))
    expected = {
        (c["get_index"], c["key"]): sorted(groups[c["key"]]["sample_fingerprints"])
        for c in served
    }
    if {k: sorted(v) for k, v in archived.items()} != expected:
        bad = sorted(set(archived) ^ set(expected)) or [
            k for k in expected if sorted(archived[k]) != expected[k]
        ]
        raise RuntimeError(
            f"{run_id}: archived training rows differ from the groups Lance served: {bad[:3]}"
        )
    trained = Counter(groups[c["key"]]["task_id"] for c in served)
    # A resumed run shares the table with earlier ones.
    written = sum(g["run_id"] == run_id for g in groups.values())
    return {
        "groups_written": written,
        "groups_served": len(keys),
        # Rejected by Miles' filters, dropped as stale, or still queued when training ended.
        "groups_written_not_served": written - len(keys),
        "archived_rows_match_served_content": True,
        "tasks_served_twice_or_more": sorted(t for t, n in trained.items() if n > 1),
        "served_weight_versions_vs_current": sorted(
            {
                (tuple(groups[c["key"]]["weight_versions"]), c["current_version"])
                for c in served
            }
        ),
    }


def check_signals(buffer_uri, signals_uri, run_id, first_step=0):
    """The samples the trainer reported (lance_miles.observer) must be exactly the samples Lance served at that step:
    one training_signals row each, none extra, each the content Lance served under that sample index (total length,
    and rollout logprobs), each covering its whole response (positions 0..response_length-1,
    since this example trains on one GPU without context parallelism), with log_probs and advantages present, every
    per-token array as long as positions, and every value finite. Also summarizes GRPO shape: trained rewards per
    group, zero-advantage groups. The GRPO shape is reported, not enforced (it depends on Miles' reward settings).
    first_step: as in check_buffer."""
    groups_t, served_t = _tables(buffer_uri, "groups", "served")
    (signals_t, metrics_t) = _tables(signals_uri, "training_signals", "train_metrics")
    if signals_t is None:
        raise RuntimeError(
            f"{run_id}: no training_signals table (is the observer installed and LANCE_SIGNALS_URI set?)"
        )
    groups = {
        r["key"]: r for r in groups_t.to_arrow().drop_columns(["payload"]).to_pylist()
    }
    expected = {}
    for s in served_t.to_arrow().to_pylist():
        if s["run_id"] == run_id:
            g = groups[s["key"]]
            for i, idx in enumerate(g["sample_indices"]):
                k = (s["get_index"] + first_step, idx)
                if k in expected:
                    raise RuntimeError(
                        f"{run_id}: sample index {idx} served twice at step {k[0]}"
                    )
                expected[k] = (g, i)
    sig = [r for r in signals_t.to_arrow().to_pylist() if r["run_id"] == run_id]
    got = Counter((r["rollout_id"], r["sample_index"]) for r in sig)
    if set(got) != set(expected) or any(n != 1 for n in got.values()):
        raise RuntimeError(
            f"{run_id}: training_signals != served samples; extra {sorted(set(got) - set(expected))[:3]}, "
            f"missing {sorted(set(expected) - set(got))[:3]}"
        )
    by_group, advantage_not_reward = defaultdict(list), 0
    for r in sig:
        g, i = expected[(r["rollout_id"], r["sample_index"])]
        if (
            len(r["loss_mask"]) != r["response_length"]
            or g["response_lengths"][i] != r["response_length"]
        ):
            raise RuntimeError(
                f"{run_id}: sample {r['sample_index']} response length / loss mask mismatch"
            )
        stored, reported = g["rollout_log_probs"][i], r["rollout_log_probs"]
        # The example trains with --use-rollout-logprobs, so both sides must have them.
        if stored is None or reported is None:
            raise RuntimeError(
                f"{run_id}: sample {r['sample_index']} at step {r['rollout_id']} has no rollout_log_probs"
            )
        if (
            len(g["tokens"][i]) != r["total_length"]
            or len(stored) != len(reported)
            or any(abs(a - b) > 1e-6 for a, b in zip(stored, reported))
        ):
            raise RuntimeError(
                f"{run_id}: sample {r['sample_index']} at step {r['rollout_id']} is not the content "
                "Lance served under that index"
            )
        bad = _signal_problem(r)
        if bad:
            raise RuntimeError(
                f"{run_id}: sample {r['sample_index']} at step {r['rollout_id']}: {bad}"
            )
        advantage_not_reward += any(
            abs(a - r["reward"]) > 1e-4 for a in r["advantages"]
        )
        by_group[(r["rollout_id"], g["key"])].append(
            max(map(abs, r["advantages"]), default=0.0)
        )
    metrics = (
        [m for m in metrics_t.to_arrow().to_pylist() if m["run_id"] == run_id]
        if metrics_t is not None
        else []
    )
    return {
        "rows": len(sig),
        "rows_per_step": dict(Counter(r["rollout_id"] for r in sig)),
        "signals_version": signals_t.version,
        "groups": len(by_group),
        "groups_with_zero_advantage": sum(
            all(abs(x) < 1e-6 for x in v) for v in by_group.values()
        ),
        "samples_advantage_not_reward": advantage_not_reward,
        "metric_rows": len(metrics),
    }


def _signal_problem(r):
    """What is wrong with one training_signals row, or None."""
    # One rank per sample; with context parallelism, join the ranks' positions before this check.
    if r["positions"] != list(range(r["response_length"])):
        return "positions do not cover the whole response"
    for name in ("log_probs", "advantages"):
        if r[name] is None:
            return f"no {name}"
    for name in _F32:
        if r[name] is not None and len(r[name]) != len(r["positions"]):
            return (
                f"{name} has {len(r[name])} values for {len(r['positions'])} positions"
            )
    if not all(
        math.isfinite(x) for name in _F32 for x in r[name] or ()
    ) or not math.isfinite(r["reward"]):
        return "non-finite value"
    return None
