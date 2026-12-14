"""--custom-eval-rollout-log-function-path for the example task: append eval accuracy to LANCE_EVAL_LOG as JSON lines.

A reward above 1 means a correct answer (format 0.1 + correct 1.0). Returns False so Miles still logs its own metrics.
"""

import json
import os


def log_eval_rollout_data(rollout_id, args, data, extra_metrics):
    path = os.environ.get("LANCE_EVAL_LOG")
    if path:
        with open(path, "a") as out:
            for name, value in data.items():
                rewards = [r for r in value["rewards"] if r is not None]
                out.write(
                    json.dumps(
                        {
                            "run_id": os.environ.get("LANCE_RUN_ID"),
                            "rollout_id": rollout_id,
                            "set": name,
                            "samples": len(value["rewards"]),
                            "missing_reward": len(value["rewards"]) - len(rewards),
                            "correct": sum(r > 1 for r in rewards),
                            "format_valid": sum(r > 0 for r in rewards),
                        }
                    )
                    + "\n"
                )
    return False
