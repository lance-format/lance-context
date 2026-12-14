"""Content fingerprints that a Miles Sample (in the buffer) and a RolloutStore record (in the archive) both produce.

They let a check prove that the samples which reached training are the samples Lance served, without trusting ids.
Floats go through float32 first, because Lance stores them that way.
"""

import hashlib
import json
import struct


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _f32(value):
    # + 0.0 turns -0.0 into 0.0.
    return struct.unpack("<f", struct.pack("<f", float(value)))[0] + 0.0


def scalar_reward(reward, reward_key=None):
    """The reward a sample was scored with, as the buffer and the archive both record it: a dict reward
    (Miles' --reward-key) gives reward[reward_key], or None when no key is set."""
    if isinstance(reward, dict):
        return reward[reward_key] if reward_key else None
    return reward


def sample_fingerprint(prompt, tokens, response_length, reward, logprobs, loss_mask):
    """What a trained sample is made of: prompt, tokens, response length, reward, rollout logprobs, loss mask."""
    return digest(
        {
            "prompt": prompt if isinstance(prompt, str) else json.dumps(prompt),
            "tokens": [int(t) for t in tokens],
            "response_length": int(response_length),
            "reward": None if reward is None else _f32(reward),
            "logprobs": None if logprobs is None else [_f32(x) for x in logprobs],
            "loss_mask": None if loss_mask is None else [int(x) for x in loss_mask],
        }
    )


def record_fingerprint(record):
    """The same fingerprint, from a record written by lance_miles.rollout_log."""
    return sample_fingerprint(
        record["model_input_string"],
        record["input_tokens"] + record["output_tokens"],
        record["num_output_tokens"],
        record.get("raw_reward"),
        record.get("output_logprobs"),
        record.get("loss_mask"),
    )
