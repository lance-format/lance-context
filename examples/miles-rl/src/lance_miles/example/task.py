"""A small RL task with an exact reward: multiplication answered as <answer>N</answer>.

Format right scores 0.1, the right number adds 1.0. Products of a two-digit odd number and a three-digit number are
hard enough that Qwen3-0.6B gets some right and some wrong, which is what gives GRPO a signal.
"""

import json
import random
import re


def score(text, label):
    match = re.fullmatch(r"\s*<answer>\s*(-?\d+)\s*</answer>\s*", text)
    return 0.0 if match is None else 0.1 + float(int(match.group(1)) == int(label))


async def reward(args, sample, **kwargs):
    """--custom-rm-path lance_miles.example.task.reward"""
    return score(sample.response, sample.label)


def prompt_rows(n_eval=24):
    """104 prompts after a fixed shuffle: the first n_eval are a held-out eval set, the rest are for training."""
    rows = [
        {
            "id": f"mul-{a}-{b}",
            "prompt": f"Compute {a} * {b}. Reply only as <answer>NUMBER</answer>.",
            "label": str(a * b),
        }
        for a in range(11, 37, 2)
        for b in (113, 127, 142, 157, 211, 233, 278, 346)
    ]
    random.Random(20261209).shuffle(rows)
    return rows[:n_eval], rows[n_eval:]


def write_prompts(db_uri, name, rows):
    """Store prompts as a LanceDB table, read that exact version back, and return it as the JSONL Miles reads.

    Every sample then carries metadata.prompt_table_version, so a rollout traces back to the prompt version."""
    import lancedb

    table = lancedb.connect(db_uri).create_table(name, data=rows, mode="overwrite")
    version = table.version
    table.checkout(version)
    restored = sorted(table.to_arrow().to_pylist(), key=lambda r: r["id"])
    return version, "".join(
        json.dumps(
            {
                "prompt": r["prompt"],
                "label": r["label"],
                "metadata": {"task_id": r["id"], "prompt_table_version": version},
            },
            sort_keys=True,
        )
        + "\n"
        for r in restored
    )
