"""CPU tests. The buffer tests run Miles' real DefaultDataBuffer: set MILES_SRC to a Miles checkout.

MILES_SRC=/path/to/miles uv run --extra tests pytest
"""

import asyncio
import os
import sys
import tempfile
import unittest
from argparse import Namespace

if os.environ.get("MILES_SRC"):
    sys.path.insert(0, os.environ["MILES_SRC"])

needs_miles = unittest.skipUnless(
    os.environ.get("MILES_SRC"), "needs a Miles checkout (MILES_SRC)"
)
ARGS = Namespace(
    async_data_buffer_capacity_factor=1000.0,
    async_data_buffer_selection="fifo",
    dynamic_sampling_filter_path=None,
    enable_sample_ownership_checker=False,
    max_weight_staleness=None,
    reward_key=None,
    rollout_batch_size=2,
    rollout_seed=0,
    use_output_store=False,
)


class Task(unittest.TestCase):
    def test_reward(self):
        from lance_miles.example.task import score

        self.assertEqual(score("<answer>12</answer>", "12"), 1.1)
        self.assertEqual(score("<answer>13</answer>", "12"), 0.1)
        self.assertEqual(score("12", "12"), 0.0)

    def test_fingerprint_treats_negative_zero_as_zero(self):
        from lance_miles.fingerprint import sample_fingerprint

        self.assertEqual(
            sample_fingerprint("p", [1], 1, -0.0, [-0.0], [1]),
            sample_fingerprint("p", [1], 1, 0.0, [0.0], [1]),
        )

    def test_eval_prompts_are_never_trained_on(self):
        from lance_miles.example.task import prompt_rows

        eval_rows, train_rows = prompt_rows()
        self.assertFalse({r["id"] for r in eval_rows} & {r["id"] for r in train_rows})

    def test_observer_is_registered_and_off_without_its_env_var(self):
        from importlib.metadata import entry_points

        from lance_miles.observer import LanceObserver

        found = {e.name: e.value for e in entry_points(group="miles.observers")}
        self.assertEqual(found.get("lance"), "lance_miles.observer:LanceObserver")
        for name in (
            "LANCE_RUN_ID",
            "LANCE_BUFFER_URI",
            "LANCE_ROLLOUT_URI",
            "LANCE_SIGNALS_URI",
            "LANCE_EVAL_LOG",
        ):
            os.environ.pop(name, None)
        self.assertFalse(LanceObserver().enabled())

    def test_observer_forwards_every_hook_variable_and_refuses_a_missing_one(self):
        from unittest import mock

        from lance_miles.observer import LanceObserver, RunRefusedError

        args = {
            "custom_async_data_buffer_path": "lance_miles.buffer.LanceDataBuffer",
            "custom_rollout_log_function_path": "lance_miles.rollout_log.log_rollout_data",
        }
        env = {
            "LANCE_RUN_ID": "r1",
            "LANCE_BUFFER_URI": "/b",
            "LANCE_ROLLOUT_URI": "/r",
            "LANCE_SIGNALS_URI": "/s",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(LanceObserver().start_run({"args": args}), env)
        with mock.patch.dict(os.environ, {**env, "LANCE_BUFFER_URI": ""}, clear=True):
            with self.assertRaisesRegex(RunRefusedError, "LANCE_BUFFER_URI"):
                LanceObserver().start_run({"args": args})


def make_group(Sample, i, size=2, rewards=None):
    rewards = rewards or [[0.1, 1.1][(i + j) % 2] for j in range(size)]
    return [
        Sample(
            group_index=i,
            index=i * 10 + j,
            prompt=f"p{i}",
            response="<answer>1</answer>",
            tokens=[1, 2, 3, 4 + j],
            response_length=2,
            reward=rewards[j],
            rollout_log_probs=[-0.5, -0.5],
            loss_mask=[1, 1],
            status=Sample.Status.COMPLETED,
            label="1",
            metadata={"task_id": f"t{i}", "prompt_table_version": 1},
        )
        for j in range(size)
    ]


def serve(buffer, groups, steps, per_step):
    from miles.rollout.fully_async_data_buffer import DataBufferInput

    async def go():
        for g in groups:
            await buffer.put(DataBufferInput(prompt_group=g, group=g))
        return [
            await buffer.get(num_groups=per_step, current_version=1)
            for _ in range(steps)
        ]

    return asyncio.run(go())


def fake_train_tokens(served):
    """What Miles' FSDP actor reports for GRPO: reward minus the group mean, as the advantage on every token."""
    import numpy as np

    rows = []
    for entry in served:
        mean = sum(s.reward for s in entry.group) / len(entry.group)
        for s in entry.group:
            n = s.response_length
            rows.append(
                {
                    "sample_index": s.index,
                    "rank": 0,
                    "response_length": n,
                    "total_length": len(s.tokens),
                    "reward": s.reward - mean,
                    "truncated": False,
                    "loss_mask": np.ones(n, dtype=np.int64),
                    "positions": np.arange(n),
                    "log_probs": np.full(n, -0.5, dtype=np.float32),
                    "rollout_log_probs": np.array(
                        s.rollout_log_probs, dtype=np.float32
                    ),
                    "ref_log_probs": None,
                    "entropy": None,
                    "ref_entropy": None,
                    "advantages": np.full(n, s.reward - mean, dtype=np.float32),
                    "returns": None,
                }
            )
    return rows


@needs_miles
class Buffer(unittest.TestCase):
    def setUp(self):
        from lance_miles.buffer import LanceDataBuffer
        from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput
        from miles.utils.types import Sample

        self.Sample = Sample
        self.dir = tempfile.TemporaryDirectory()
        self.uri = os.path.join(self.dir.name, "buffer.lancedb")
        os.environ.update(
            LANCE_BUFFER_URI=self.uri,
            LANCE_RUN_ID="r1",
            LANCE_SIGNALS_URI=os.path.join(self.dir.name, "signals.lancedb"),
        )
        self.buffer = LanceDataBuffer(
            DataBufferConstructorInput(args=ARGS, unused_handler_fn=lambda *a: None)
        )

    def tearDown(self):
        self.dir.cleanup()

    def test_trainer_gets_groups_read_back_from_lance_and_tampering_stops_it(self):
        import lancedb

        originals = [make_group(self.Sample, i) for i in range(3)]
        (served,) = serve(self.buffer, originals, steps=1, per_step=2)
        # Unpickled from Lance, not the in-memory object.
        self.assertIsNot(served[0].group[0], originals[0][0])
        self.assertEqual(served[0].group[0].tokens, [1, 2, 3, 4])
        groups = lancedb.connect(self.uri).open_table("groups")
        row = groups.to_arrow().to_pylist()[1]
        self.assertEqual(
            (row["sample_indices"], row["tokens"]),
            ([10, 11], [[1, 2, 3, 4], [1, 2, 3, 5]]),
        )
        groups.update(where="task_id = 't2'", values={"payload_sha256": "0" * 64})
        self.buffer._tables.clear()
        with self.assertRaises(RuntimeError):
            serve(self.buffer, [], steps=1, per_step=1)

    def test_refuses_a_run_id_that_already_has_rows(self):
        from lance_miles.buffer import LanceDataBuffer
        from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput

        serve(self.buffer, [make_group(self.Sample, 0)], steps=1, per_step=1)
        with self.assertRaisesRegex(RuntimeError, "already holds rows"):
            LanceDataBuffer(
                DataBufferConstructorInput(args=ARGS, unused_handler_fn=lambda *a: None)
            )

    def test_resume_from_a_checkpoint_under_a_new_run_id(self):
        import pickle

        import lancedb
        from lance_miles.buffer import LanceDataBuffer
        from lance_miles.observer import LanceObserver
        from lance_miles.rollout_log import to_records
        from lance_miles.verify import check_buffer, check_signals
        from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput

        serve(
            self.buffer,
            [make_group(self.Sample, i) for i in range(3)],
            steps=1,
            per_step=2,
        )
        # Miles' checkpoint after step 0: t2 queued.
        state = pickle.loads(pickle.dumps(self.buffer.state_dict()))
        os.environ["LANCE_RUN_ID"] = "r1b"
        resumed = LanceDataBuffer(
            DataBufferConstructorInput(args=ARGS, unused_handler_fn=lambda *a: None)
        )
        resumed.load_state_dict(state)
        (served,) = serve(resumed, [make_group(self.Sample, 3)], steps=1, per_step=2)
        self.assertEqual([e.group[0].metadata["task_id"] for e in served], ["t2", "t3"])
        rows = [
            r
            for r in lancedb.connect(self.uri)
            .open_table("groups")
            .to_arrow()
            .to_pylist()
            if r["run_id"] == "r1b"
        ]
        self.assertEqual(
            [(r["key"], r["restored_from"]) for r in rows],
            [("r1b:0", "r1:2"), ("r1b:1", None)],
        )
        # Miles goes on at step 1.
        archived = to_records("r1b", 1, [x for e in served for x in e.group])
        result = check_buffer(
            self.uri, archived, "r1b", steps=1, groups_per_step=2, first_step=1
        )
        self.assertTrue(result["archived_rows_match_served_content"])
        # r1's three groups in the same table are not counted.
        self.assertEqual(result["groups_written"], 2)
        observer = LanceObserver()
        observer.start_process({"role": "train", "node": "x", "rank": 0, "gpus": [0]})
        observer.train_tokens(1, rows=fake_train_tokens(served))
        self.assertEqual(
            check_signals(
                self.uri, os.environ["LANCE_SIGNALS_URI"], "r1b", first_step=1
            )["rows"],
            4,
        )
        # Without first_step the steps do not line up.
        with self.assertRaises(RuntimeError):
            check_signals(self.uri, os.environ["LANCE_SIGNALS_URI"], "r1b")

    def test_dict_rewards_use_reward_key_in_buffer_and_archive_alike(self):
        from lance_miles.buffer import LanceDataBuffer
        from lance_miles.rollout_log import to_records
        from lance_miles.verify import check_buffer
        from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput

        args = Namespace(**{**vars(ARGS), "reward_key": "score"})
        os.environ["LANCE_RUN_ID"] = "r2"
        buffer = LanceDataBuffer(
            DataBufferConstructorInput(args=args, unused_handler_fn=lambda *a: None)
        )
        groups = [
            make_group(self.Sample, i, rewards=[{"score": 1.0}, {"score": 0.1}])
            for i in range(2)
        ]
        (served,) = serve(buffer, groups, steps=1, per_step=2)
        rows = to_records(
            "r2", 0, [x for e in served for x in e.group], reward_key="score"
        )
        self.assertTrue(
            check_buffer(self.uri, rows, "r2", steps=1, groups_per_step=2)[
                "archived_rows_match_served_content"
            ]
        )

    def test_rollout_log_skips_rows_already_stored_and_refuses_changed_ones(self):
        from lance_context import RolloutStore
        from lance_miles.rollout_log import record_content_sha256, to_records, write

        uri = os.path.join(self.dir.name, "rollouts.lance")
        store = RolloutStore.open(uri)
        records = to_records(
            "r1", 0, make_group(self.Sample, 0) + make_group(self.Sample, 1)
        )
        self.assertEqual(write(store, records, uri), 4)
        self.assertEqual(write(store, records, uri), 0)
        self.assertEqual(
            write(
                store, records + to_records("r1", 1, make_group(self.Sample, 2)), uri
            ),
            2,
        )
        self.assertEqual(len(store.list()), 6)
        changed = [dict(records[0], content="other")]
        changed[0]["metadata"] = dict(
            changed[0]["metadata"], content_sha256=record_content_sha256(changed[0])
        )
        with self.assertRaisesRegex(ValueError, "different content"):
            write(store, changed, uri)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            write(store, records[:1] * 2, uri)

    def test_check_buffer_catches_archived_rows_that_differ_from_served_groups(self):
        from lance_miles.rollout_log import record_content_sha256, to_records
        from lance_miles.verify import check_buffer

        served = serve(
            self.buffer,
            [make_group(self.Sample, i) for i in range(5)],
            steps=2,
            per_step=2,
        )
        rows = [
            r
            for step, s in enumerate(served)
            for r in to_records("r1", step, [x for e in s for x in e.group])
        ]
        result = check_buffer(self.uri, rows, "r1", steps=2, groups_per_step=2)
        self.assertTrue(result["archived_rows_match_served_content"])
        self.assertEqual(result["groups_written_not_served"], 1)
        # Change one archived row and recompute its own digest: the content check still catches it.
        rows[0]["input_tokens"] = [999999]
        rows[0]["metadata"]["content_sha256"] = record_content_sha256(rows[0])
        with self.assertRaises(RuntimeError):
            check_buffer(self.uri, rows, "r1", steps=2, groups_per_step=2)

    def test_training_signals_match_served_samples(self):
        from lance_miles.observer import LanceObserver
        from lance_miles.verify import check_signals

        observer = LanceObserver()
        observer.start_process({"role": "train", "node": "x", "rank": 0, "gpus": [0]})
        groups = [make_group(self.Sample, i) for i in range(3)] + [
            make_group(self.Sample, 3, rewards=[1.1, 1.1])
        ]
        for step, served in enumerate(serve(self.buffer, groups, steps=2, per_step=2)):
            observer.train_tokens(step, rows=fake_train_tokens(served))
            observer.metrics({"train/loss": 0.1}, step_key="train/step", step=step)
        signals_uri = os.environ["LANCE_SIGNALS_URI"]
        result = check_signals(self.uri, signals_uri, "r1")
        self.assertEqual((result["rows"], result["groups_with_zero_advantage"]), (8, 1))
        self.assertEqual(
            (result["samples_advantage_not_reward"], result["metric_rows"]), (0, 2)
        )
        observer.train_tokens(
            1, rows=[{**fake_train_tokens(served)[0], "sample_index": 999}]
        )
        with self.assertRaises(RuntimeError):  # A sample Lance never served.
            check_signals(self.uri, signals_uri, "r1")

    def test_check_signals_rejects_partial_or_non_finite_signals(self):
        import numpy as np
        from lance_miles.observer import LanceObserver
        from lance_miles.verify import check_signals

        empty = np.array([], dtype=np.float32)
        cases = {
            "positions do not cover": {
                "positions": np.array([], dtype=np.int64),
                "advantages": empty,
                "log_probs": empty,
            },
            "no advantages": {"advantages": None},
            "no rollout_log_probs": {"rollout_log_probs": None},
            "non-finite": {"advantages": np.array([0.5, np.nan], dtype=np.float32)},
            # Another sample's content reported under this index (e.g. indices swapped within a group).
            "not the content": {
                "rollout_log_probs": np.array([-0.1, -0.9], dtype=np.float32)
            },
        }
        (served,) = serve(
            self.buffer, [make_group(self.Sample, 0)], steps=1, per_step=1
        )
        for i, (message, change) in enumerate(cases.items()):
            with self.subTest(message):
                signals_uri = os.path.join(self.dir.name, f"signals{i}.lancedb")
                os.environ["LANCE_SIGNALS_URI"] = signals_uri
                rows = fake_train_tokens(served)
                rows[0].update(change)
                LanceObserver().train_tokens(0, rows=rows)
                with self.assertRaisesRegex(RuntimeError, message):
                    check_signals(self.uri, signals_uri, "r1")

    def test_zero_advantage_groups_are_counted_from_advantages(self):
        import numpy as np
        from lance_miles.observer import LanceObserver
        from lance_miles.verify import check_signals

        (served,) = serve(
            self.buffer, [make_group(self.Sample, 0)], steps=1, per_step=1
        )
        rows = [
            {**r, "advantages": np.zeros(r["response_length"], dtype=np.float32)}
            for r in fake_train_tokens(served)
        ]
        LanceObserver().train_tokens(0, rows=rows)
        self.assertEqual(
            check_signals(self.uri, os.environ["LANCE_SIGNALS_URI"], "r1")[
                "groups_with_zero_advantage"
            ],
            1,
        )

    def test_check_signals_refuses_a_sample_index_served_twice_in_one_step(self):
        from lance_miles.observer import LanceObserver
        from lance_miles.verify import check_signals

        (served,) = serve(
            self.buffer,
            [make_group(self.Sample, 0), make_group(self.Sample, 0)],
            steps=1,
            per_step=2,
        )
        LanceObserver().train_tokens(0, rows=fake_train_tokens(served)[:2])
        with self.assertRaisesRegex(RuntimeError, "served twice"):
            check_signals(self.uri, os.environ["LANCE_SIGNALS_URI"], "r1")


if __name__ == "__main__":
    unittest.main()
