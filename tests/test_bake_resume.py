"""CPU check for the one-key bake checkpoint. Run: python -m unittest discover tests"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402


def _hit(prompt, answer, variant, donor_layer, echo_layer=5, recipient_layer=7):
    echo = np.arange(4, dtype=np.float32) + variant
    delta = np.ones(4, dtype=np.float32) * (variant + 1)
    return {
        "prompt": prompt,
        "answer": answer,
        "donor_layer": donor_layer,
        "echo_layer": echo_layer,
        "recipient_layer": recipient_layer,
        "variant": variant,
        "template": "Say {answer}.",
        "accuracy": 0.5,
        "delta": delta,
        "by_answer": {
            st.normalize_text(answer): {"keys": {str(echo_layer): echo.copy()}}
        },
    }


class BakeResumeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.facts_path = root / "facts.json"
        self.prompts_path = root / "prompts.json"
        self.facts_path.write_text("[]", encoding="utf-8")
        self.prompts_path.write_text("[]", encoding="utf-8")
        self.run_dir = root / "run"
        self.run_dir.mkdir()
        self.attempts = [
            [
                _hit("capital of France?", "Paris", 0, 3),
                _hit("capital of France?", "Paris", 1, None),
            ],
            [
                _hit("capital of Spain?", "Madrid", 0, 3, recipient_layer=9),
                _hit("capital of Spain?", "Madrid", 2, 4, recipient_layer=9),
            ],
        ]
        self.pairs = [
            (
                {"prompt": "capital of France?", "subject": "France", "answer": "Paris"},
                {"answer": "Paris"},
            ),
            (
                {"prompt": "capital of Spain?", "subject": "Spain", "answer": "Madrid"},
                {"answer": "Madrid"},
            ),
        ]
        self.args = argparse.Namespace(
            facts=self.facts_path,
            prompts=self.prompts_path,
            recipient="library/weights/SmolLM2-1.7B",
            protocol="correct",
            seed=0,
        )
        self.plan = st._make_bake_plan(
            self.args, self.attempts, self.pairs, 7, 1, 2, 4, 10
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_plan_and_cursor_round_trip(self):
        st._atomic_write_json(self.run_dir / st.BAKE_PLAN_NAME, self.plan)
        loaded = st._read_bake_plan(self.run_dir)
        self.assertEqual(loaded["facts"][0]["prompt"], "capital of France?")
        self.assertEqual(
            [len(fact["cells"]) for fact in loaded["facts"]],
            [2, 2],
        )
        for attempts, fact in zip(self.attempts, loaded["facts"]):
            for hit, cell in zip(attempts, fact["cells"]):
                rebuilt = st._hit_from_plan_cell(fact["prompt"], cell)
                self.assertEqual(st._cell_identity(hit), st._cell_identity(rebuilt))
                original = st._echo_plus_delta(
                    hit["answer"], hit["by_answer"], hit["echo_layer"], hit["delta"]
                )
                again = st._echo_plus_delta(
                    rebuilt["answer"],
                    rebuilt["by_answer"],
                    rebuilt["echo_layer"],
                    rebuilt["delta"],
                )
                np.testing.assert_array_equal(original, again)

        cursor = st._fresh_cursor(loaded)
        self.assertEqual(st._next_bake_cell(loaded, cursor), (0, 0))
        # A cell that dies while events still say "scoring" was never decided.
        self.assertEqual(st._next_bake_cell(loaded, cursor), (0, 0))
        cursor = st._cursor_after_cell(
            cursor, loaded, 0, 0, kept=False, full_hits=cursor["full_hits"]
        )
        self.assertEqual(cursor["decided"], [0])
        self.assertEqual(cursor["full_hits"], 4)
        self.assertEqual(st._next_bake_cell(loaded, cursor), (0, 1))
        st._atomic_write_json(self.run_dir / st.BAKE_CURSOR_NAME, cursor)
        unbaked, unbaked_weights = st._load_resume_checkpoint(self.run_dir, loaded)
        self.assertEqual(st._next_bake_cell(loaded, unbaked), (0, 1))
        self.assertEqual(unbaked_weights, {})
        cursor = st._cursor_after_cell(
            cursor, loaded, 0, 1, kept=True, full_hits=11
        )
        self.assertEqual(cursor["pinned"], ["capital of France?"])
        self.assertEqual(cursor["kept"], [{"fact_index": 0, "cell_index": 1}])
        self.assertEqual(cursor["full_hits"], 11)
        self.assertEqual(st._next_bake_cell(loaded, cursor), (1, 0))
        cursor = st._cursor_after_cell(
            cursor, loaded, 1, 0, kept=False, full_hits=11, skip_rest=True
        )
        self.assertEqual(cursor["decided"], [])
        self.assertEqual(cursor["full_hits"], 11)
        self.assertIsNone(st._next_bake_cell(loaded, cursor))

        st._atomic_write_json(self.run_dir / st.BAKE_CURSOR_NAME, cursor)
        st._write_kept_down_proj(
            self.run_dir / st.BAKE_WEIGHT_NAME,
            7,
            torch.ones(2, 3),
            cursor,
        )
        round_trip, tensors = st._load_resume_checkpoint(self.run_dir, loaded)
        self.assertEqual(round_trip["next_fact"], cursor["next_fact"])
        self.assertEqual(round_trip["pinned"], cursor["pinned"])
        self.assertEqual(round_trip["kept"], cursor["kept"])
        self.assertEqual(round_trip["full_hits"], 11)
        torch.testing.assert_close(tensors[7], torch.ones(2, 3))
        self.assertIsNone(st._next_bake_cell(loaded, round_trip))

    def test_resume_tries_the_unfinished_cell(self):
        plan = self.plan
        cursor = st._fresh_cursor(plan)
        cursor = st._cursor_after_cell(
            cursor, plan, 0, 0, kept=False, full_hits=cursor["full_hits"]
        )
        # Cell 1 was scoring when the process died, so it is not in decided.
        self.assertEqual(st._next_bake_cell(plan, cursor), (0, 1))
        kept = st._cursor_after_cell(cursor, plan, 0, 1, kept=True, full_hits=9)
        self.assertEqual(st._next_bake_cell(plan, kept), (1, 0))

    def test_weight_cursor_wins_when_it_is_newer(self):
        plan = self.plan
        early = st._cursor_after_cell(
            st._fresh_cursor(plan), plan, 0, 0, kept=False, full_hits=4
        )
        kept = st._cursor_after_cell(early, plan, 0, 1, kept=True, full_hits=11)
        st._atomic_write_json(self.run_dir / st.BAKE_PLAN_NAME, plan)
        st._atomic_write_json(self.run_dir / st.BAKE_CURSOR_NAME, early)
        weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        st._write_kept_down_proj(
            self.run_dir / st.BAKE_WEIGHT_NAME, 7, weight, kept
        )
        # The cursor file still says cell 1 is next. The matrix was already kept.
        loaded_plan = st._read_bake_plan(self.run_dir)
        cursor, tensors = st._load_resume_checkpoint(self.run_dir, loaded_plan)
        self.assertEqual(st._next_bake_cell(loaded_plan, cursor), (1, 0))
        self.assertEqual(cursor["kept"], [{"fact_index": 0, "cell_index": 1}])
        self.assertEqual(cursor["full_hits"], 11)
        torch.testing.assert_close(tensors[7], weight)

    def test_kept_cursor_without_weights_is_refused(self):
        cursor = st._cursor_after_cell(
            st._fresh_cursor(self.plan), self.plan, 0, 0, kept=True, full_hits=8
        )
        st._atomic_write_json(self.run_dir / st.BAKE_CURSOR_NAME, cursor)
        with self.assertRaises(RuntimeError) as caught:
            st._load_resume_checkpoint(self.run_dir, self.plan)
        self.assertIn(st.BAKE_WEIGHT_NAME, str(caught.exception))

    def test_missing_plan_is_refused(self):
        (self.run_dir / "events.jsonl").write_text('{"type": "run_start"}\n', encoding="utf-8")
        with self.assertRaises(RuntimeError) as caught:
            st._read_bake_plan(self.run_dir)
        message = str(caught.exception)
        self.assertIn("no bake plan", message)
        self.assertIn("nothing to continue", message)

    def test_plan_must_match_the_invocation(self):
        st._atomic_write_json(self.run_dir / st.BAKE_PLAN_NAME, self.plan)
        other = argparse.Namespace(**vars(self.args))
        other.seed = 1
        with self.assertRaises(RuntimeError) as caught:
            st._check_resume_plan(self.plan, other, self.run_dir)
        self.assertIn("seed", str(caught.exception))
        self.facts_path.write_text("[{}]", encoding="utf-8")
        with self.assertRaises(RuntimeError) as caught:
            st._check_resume_plan(self.plan, self.args, self.run_dir)
        self.assertIn("facts", str(caught.exception))

    def test_resume_appends_events(self):
        path = self.run_dir / "events.jsonl"
        path.write_text('{"type": "run_start"}', encoding="utf-8")
        sink = st.EventSink(path, append=True)
        sink.emit("resume", ok=True)
        sink.close()
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([line["type"] for line in lines], ["run_start", "resume"])


if __name__ == "__main__":
    unittest.main()
