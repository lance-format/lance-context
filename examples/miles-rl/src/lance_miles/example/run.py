"""Run a short Miles fully-async GRPO job whose training data goes through Lance, then verify it.

    lance-miles-example --miles-dir /root/miles --model /models/Qwen3-0.6B --out /data/run1

Needs 2 GPUs (Miles does not colocate FSDP training with fully-async rollout), Miles installed from --miles-dir,
and this package installed in the same environment. Writes under --out:
    prompts.lancedb    prompt tables (train + eval), versioned
    buffer.lancedb     groups (every generated group: typed columns + verified payload) and served (per step)
    rollouts.lance     lance-context RolloutStore: every sample that went into training conversion
    signals.lancedb    training_signals (per sample, per token) and train_metrics, from the observer plugin
    train-<run-id>.log Miles' output
    summary.json       what lance_miles.verify found
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

STEPS, GROUPS_PER_STEP, SAMPLES_PER_GROUP = 2, 8, 8


def command(python, out, model, eval_jsonl):
    return [
        python,
        "train_async.py",
        "--fully-async",
        "--train-backend",
        "fsdp",
        "--hf-checkpoint",
        str(model),
        "--prompt-data",
        str(out / "train.jsonl"),
        "--input-key",
        "prompt",
        "--label-key",
        "label",
        "--apply-chat-template",
        "--apply-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--rollout-shuffle",
        "--rollout-skip-special-tokens",
        # The three Lance hooks. The observer needs no flag: Miles finds it through its entry point.
        "--custom-async-data-buffer-path",
        "lance_miles.buffer.LanceDataBuffer",
        "--custom-rollout-log-function-path",
        "lance_miles.rollout_log.log_rollout_data",
        "--custom-rm-path",
        "lance_miles.example.task.reward",
        "--num-rollout",
        str(STEPS),
        "--rollout-batch-size",
        str(GROUPS_PER_STEP),
        "--n-samples-per-prompt",
        str(SAMPLES_PER_GROUP),
        "--global-batch-size",
        str(GROUPS_PER_STEP * SAMPLES_PER_GROUP),
        "--rollout-max-response-len",
        "48",
        "--rollout-temperature",
        "1",
        "--rollout-top-p",
        "1",
        "--rollout-top-k",
        "-1",
        "--advantage-estimator",
        "grpo",
        "--eps-clip",
        "0.2",
        # Async: a group may come from weights one update old; use the generating policy's logprobs.
        "--use-rollout-logprobs",
        "--max-weight-staleness",
        "1",
        "--optimizer",
        "adam",
        "--lr",
        "1e-6",
        "--lr-decay-style",
        "constant",
        "--weight-decay",
        "0",
        "--seed",
        "1",
        "--rollout-seed",
        "1",
        "--attn-implementation",
        "sdpa",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "1024",
        "--actor-num-nodes",
        "1",
        "--actor-num-gpus-per-node",
        "1",
        "--num-gpus-per-node",
        "2",
        "--rollout-num-gpus",
        "1",
        "--rollout-num-gpus-per-engine",
        "1",
        # SGLang settings used on the A100 runs this example comes from.
        "--sglang-attention-backend",
        "triton",
        "--sglang-mem-fraction-static",
        "0.45",
        "--sglang-context-length",
        "1024",
        "--sglang-disable-decode-cuda-graph",
        "--sglang-disable-prefill-cuda-graph",
        "--update-weight-buffer-size",
        "134217728",
        "--check-weight-update-equal",
        # Miles' own fully-async test: the default retract pause mode can deadlock flush_cache under load.
        "--pause-generation-mode",
        "in_place",
        "--namespaced-radix-cache",
        "--eval-prompt-data",
        "fixed",
        str(eval_jsonl),
        "--eval-interval",
        str(STEPS),
        "--n-samples-per-eval-prompt",
        "8",
        "--eval-max-response-len",
        "48",
        "--eval-temperature",
        "1",
        "--custom-eval-rollout-log-function-path",
        "lance_miles.example.eval_log.log_eval_rollout_data",
        "--save",
        str(out / "checkpoint"),
        "--save-interval",
        str(STEPS),
        "--no-save-optim",
    ]


def main():
    from lance_context import RolloutStore

    from lance_miles.example.task import prompt_rows, write_prompts
    from lance_miles.verify import check_buffer, check_signals

    parser = argparse.ArgumentParser()
    parser.add_argument("--miles-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--run-id", default="run1", help="new id per attempt, including a resumed one"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    eval_rows, train_rows = prompt_rows()
    train_rows = train_rows[: STEPS * GROUPS_PER_STEP]
    _, train_jsonl = write_prompts(str(out / "prompts.lancedb"), "train", train_rows)
    _, eval_jsonl = write_prompts(str(out / "prompts.lancedb"), "eval", eval_rows)
    (out / "train.jsonl").write_text(train_jsonl)
    (out / "eval.jsonl").write_text(eval_jsonl)

    env = {
        **os.environ,
        "LANCE_RUN_ID": args.run_id,
        "LANCE_BUFFER_URI": str(out / "buffer.lancedb"),
        "LANCE_ROLLOUT_URI": str(out / "rollouts.lance"),
        "LANCE_SIGNALS_URI": str(out / "signals.lancedb"),
        "LANCE_EVAL_LOG": str(out / "eval_results.jsonl"),
    }
    # A failed rerun must not leave the last run's summary.
    (out / "summary.json").unlink(missing_ok=True)
    with (out / f"train-{args.run_id}.log").open("w") as log:
        subprocess.run(
            command(sys.executable, out, args.model.resolve(), out / "eval.jsonl"),
            cwd=args.miles_dir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )

    rows = [
        r
        for r in RolloutStore.open(str(out / "rollouts.lance")).list()
        if r["metadata"]["run_id"] == args.run_id
    ]
    summary = {
        "buffer": check_buffer(
            str(out / "buffer.lancedb"), rows, args.run_id, STEPS, GROUPS_PER_STEP
        ),
        "signals": check_signals(
            str(out / "buffer.lancedb"), str(out / "signals.lancedb"), args.run_id
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
