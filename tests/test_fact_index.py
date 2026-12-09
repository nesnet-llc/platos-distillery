"""Fact catalog, saved-run extract, and fact-test request checks.

Run: python -m unittest tests.test_fact_index
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fact_index  # noqa: E402
import viz_server as viz  # noqa: E402


FRANCE = {
    "relation": "capital",
    "prompt": "France's capital city is",
    "subject": "France",
    "answer": "Paris",
    "source_prompt": "The capital of France is",
}
FRANCE_ALT = {
    "relation": "capital",
    "prompt": "The capital city of France is",
    "subject": "France",
    "answer": "Paris",
    "source_prompt": "The capital of France is",
}
LONDON = {
    "relation": "capital",
    "prompt": "The capital of the United Kingdom is",
    "subject": "the United Kingdom",
    "answer": "London",
    "source_prompt": "The capital of the United Kingdom is",
}


class GroupFactsTest(unittest.TestCase):
    def test_groups_prompts_and_prefers_the_quick_file(self):
        rows = fact_index.group_fact_rows(
            [
                ("facts_training_500.json", [FRANCE, FRANCE_ALT, LONDON]),
                ("facts_quick.json", [FRANCE, dict(FRANCE, prompt="The capital of France is")]),
            ],
            {"facts_training_500.json": 1500, "facts_quick.json": 4},
        )
        france = next(row for row in rows if row["subject"] == "France")
        self.assertEqual(france["answer"], "Paris")
        self.assertEqual(france["facts_file"], "facts_quick.json")
        self.assertEqual(
            france["prompts"],
            [
                "France's capital city is",
                "The capital city of France is",
                "The capital of France is",
            ],
        )
        self.assertEqual(france["files"], ["facts_training_500.json", "facts_quick.json"])
        self.assertEqual(france["source_prompt"], "The capital of France is")
        self.assertEqual(len([row for row in rows if row["answer"] == "Paris"]), 1)
        again = fact_index.fact_id("capital", "France", "Paris")
        self.assertEqual(france["id"], again)

    def test_catalog_has_one_france(self):
        rows = fact_index.catalog(viz.FACTS_DIR)
        france = [row for row in rows if row["subject"] == "France" and row["answer"] == "Paris"]
        self.assertEqual(len(france), 1)
        self.assertIn("facts_quick.json", france[0]["files"])
        self.assertEqual(france[0]["facts_file"], "facts_quick.json")
        self.assertGreaterEqual(len(france[0]["prompts"]), 3)
        ids = [row["id"] for row in rows]
        self.assertEqual(len(ids), len(set(ids)))


def _event(payload: dict) -> str:
    return json.dumps(payload) + "\n"


class ExtractEventsTest(unittest.TestCase):
    def test_pulls_cells_and_bakes_by_pass(self):
        folder = Path(self.id().split(".")[-1])
        # The temp directory is created by the test harness below.
        del folder
        with self._dir() as path:
            events = path / "events.jsonl"
            events.write_text(
                "".join(
                    [
                        _event({"type": "pass", "status": "start", "pass_index": 1}),
                        _event({
                            "type": "recall",
                            "role": "donor",
                            "prompt": FRANCE["prompt"],
                            "generation": "donor",
                            "known": True,
                        }),
                        _event({
                            "type": "full_accuracy",
                            "pass_index": 1,
                            "prompt": FRANCE["prompt"],
                            "generation": "from the file score",
                            "hit": False,
                        }),
                        _event({
                            "type": "recall",
                            "role": "recipient",
                            "prompt": FRANCE["prompt"],
                            "generation": "Lyon",
                            "known": False,
                        }),
                        _event({
                            "type": "swap",
                            "condition": "echo_delta_0",
                            "echo_layer": 5,
                            "recipient_layer": 7,
                            "prompt": FRANCE["prompt"],
                            "generation": "Lyon",
                            "hit": False,
                        }),
                        _event({
                            "type": "swap",
                            "condition": "echo_delta_1",
                            "echo_layer": 5,
                            "recipient_layer": 7,
                            "prompt": FRANCE["prompt"],
                            "generation": "Paris",
                            "hit": True,
                        }),
                        _event({
                            "type": "swap",
                            "condition": "echo_delta_2",
                            "echo_layer": 5,
                            "recipient_layer": 7,
                            "prompt": FRANCE["prompt"],
                            "generation": "Nope",
                            "hit": False,
                        }),
                        _event({
                            "type": "write_step",
                            "status": "writing",
                            "pass_index": 1,
                            "prompt": FRANCE["prompt"],
                        }),
                        _event({
                            "type": "write_step",
                            "status": "done",
                            "pass_index": 1,
                            "prompt": FRANCE["prompt"],
                            "hit": True,
                            "generation": "Paris",
                            "echo_layer": 5,
                            "recipient_layer": 7,
                        }),
                        _event({
                            "type": "baked_score",
                            "prompt": FRANCE["prompt"],
                            "generation": "Paris again",
                            "hit": True,
                        }),
                        _event({"type": "pass", "status": "start", "pass_index": 2}),
                        _event({
                            "type": "recall",
                            "role": "recipient",
                            "prompt": FRANCE["prompt"],
                            "generation": "Paris",
                            "known": True,
                        }),
                        _event({
                            "type": "write_step",
                            "status": "unbaked",
                            "pass_index": 2,
                            "prompt": FRANCE_ALT["prompt"],
                            "hit": False,
                            "generation": "Lyon",
                            "echo_layer": 9,
                            "recipient_layer": 3,
                        }),
                    ]
                ),
                encoding="utf-8",
            )
            tree = fact_index.extract_events(events)
            fact = {
                "prompts": [FRANCE["prompt"], FRANCE_ALT["prompt"]],
            }
            card = fact_index.card_from_tree(
                tree,
                fact,
                run_id="20260101-000000",
                recipient="library/weights/SmolLM2-1.7B",
                status="done",
            )
            self.assertIsNotNone(card)
            self.assertEqual(card["label"], "SmolLM2-1.7B")
            self.assertEqual(card["pass_ids"], ["1", "2"])
            first = card["passes"]["1"]["prompts"][0]
            self.assertEqual(first["before"]["generation"], "Lyon")
            self.assertFalse(first["before"]["hit"])
            self.assertEqual(len(first["cells"]), 1)
            self.assertTrue(first["cells"][0]["hit"])
            self.assertEqual(first["cells"][0]["generation"], "Paris")
            self.assertEqual(first["bake"]["status"], "kept")
            self.assertEqual(first["bake"]["generation"], "Paris again")
            second = card["passes"]["2"]["prompts"]
            self.assertEqual(second[0]["before"]["generation"], "Paris")
            self.assertEqual(second[1]["bake"]["status"], "unbaked")
            self.assertEqual(second[1]["prompt"], FRANCE_ALT["prompt"])

            cache = path / "cache.json"
            run_events = path / "run" / "events.jsonl"
            run_events.parent.mkdir()
            run_events.write_text(events.read_text(encoding="utf-8"), encoding="utf-8")
            first_tree = fact_index.load_run_tree(run_events, cache)
            self.assertIn(FRANCE["prompt"], first_tree)
            cached_text = cache.read_text(encoding="utf-8")
            second_tree = fact_index.load_run_tree(run_events, cache)
            self.assertEqual(cache.read_text(encoding="utf-8"), cached_text)
            self.assertEqual(second_tree[FRANCE["prompt"]]["1"]["before"]["generation"], "Lyon")
            with run_events.open("a", encoding="utf-8") as handle:
                handle.write(_event({
                    "type": "swap",
                    "condition": "echo_delta_0",
                    "echo_layer": 1,
                    "recipient_layer": 2,
                    "prompt": FRANCE["prompt"],
                    "generation": "new",
                    "hit": True,
                }))
            third = fact_index.load_run_tree(run_events, cache)
            cells = third[FRANCE["prompt"]]["2"]["cells"]
            self.assertIn("1:2", cells)

    def test_attention_slot_keep_after_unbaked_weights(self):
        with self._dir() as path:
            events = path / "events.jsonl"
            base = {"type": "write_step", "pass_index": 1, "prompt": FRANCE["prompt"], "echo_layer": 17, "recipient_layer": 5}
            events.write_text(
                _event({"type": "pass", "status": "start", "pass_index": 1})
                + _event({**base, "status": "unbaked", "hit": False, "generation": "Lyon", "mechanism": "mlp"})
                + _event({**base, "status": "done", "hit": True, "generation": "Paris", "mechanism": "attn"}),
                encoding="utf-8",
            )
            bake = fact_index.extract_events(events)[FRANCE["prompt"]]["1"]["bake"]
            self.assertEqual(bake["status"], "kept")
            self.assertEqual(bake["mechanism"], "attn")

    def _dir(self):
        return tempfile_dir()


class tempfile_dir:
    def __enter__(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        return Path(self._tmp.name)

    def __exit__(self, *args):
        self._tmp.cleanup()


class FactTestRequestTest(unittest.TestCase):
    def _france(self) -> dict:
        rows = fact_index.catalog(viz.FACTS_DIR)
        return next(row for row in rows if row["subject"] == "France" and row["answer"] == "Paris")

    def _payload(self, **overrides) -> dict:
        fact = self._france()
        body = {
            "fact_id": fact["id"],
            "facts": fact["facts_file"],
            "prompts": "prompts_all.json",
            "recipients": [viz.DEFAULT_RECIPIENT],
            "echo_layers": [0],
            "recipient_layers": [0],
            "echo_pool": "mean",
            "echo_scale": 1,
            "key_prefixes": 0,
            "weight_update": "preserved",
            "start_weight": 0,
            "batch_size": 256,
            "trial": True,
            "bake": False,
        }
        body.update(overrides)
        return body

    def test_unknown_model_is_refused(self):
        with mock.patch.object(viz.subprocess, "Popen", side_effect=AssertionError("started")):
            code, body = viz.start_fact_test(self._payload(recipients=["not-a-model"]))
        self.assertEqual(code, 400)
        self.assertIn("model", body["error"].lower())

    def test_busy_job_is_refused(self):
        with mock.patch.object(viz, "_job_busy", return_value=True), \
             mock.patch.object(viz.subprocess, "Popen", side_effect=AssertionError("started")):
            code, body = viz.start_fact_test(self._payload())
        self.assertEqual(code, 409)
        self.assertIn("already", body["error"].lower())


if __name__ == "__main__":
    unittest.main()
