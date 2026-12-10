"""The dashboard's Edits file tab: GET /api/runs/<id>/edits lists a run's
edits.safetensors in order without loading its tensors.

Run: python -m unittest tests.test_edits_tab
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import edit_log  # noqa: E402
import viz_server as vs  # noqa: E402


def _write_run(run_dir: Path) -> None:
    edits = edit_log.EditFile({"recipient": "library/weights/SmolLM2-1.7B", "run_id": run_dir.name})
    edits.add_op(
        {"kind": "down_proj", "layer": 2, "alpha": 0.5, "rank": 1, "n_fixed": 0, "pass_index": 1,
         "label": {"prompt": "The capital of Tanzania is", "answer": "Dodoma", "cell": "echo L7 · recipient L2 · prompt 4"}},
        {"u": torch.ones(4, 1), "v": torch.ones(1, 8)},
    )
    edits.add_op(
        {"kind": "neuron", "layer": 0, "pass_index": 1,
         "label": {"prompt": "Hungary's capital city is", "answer": "Budapest"}},
        {"gate": torch.ones(4), "up": torch.ones(4), "down": torch.ones(4)},
    )
    edits.add_op({"kind": "pass_end", "pass_index": 1}, {})
    edits.add_op(
        {"kind": "neuron", "layer": 3, "pass_index": 2, "label": {"prompt": "Who wrote Dune?", "answer": "Frank Herbert"}},
        {"gate": torch.ones(4), "up": torch.ones(4), "down": torch.ones(4)},
    )
    edits.write(run_dir)


class EditsListingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.results = Path(self.tmp.name)
        self.run_dir = self.results / "runs" / "20261210-010000"
        self.run_dir.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_listing_is_in_order_by_pass(self):
        _write_run(self.run_dir)
        edits = edit_log.read_ops(self.run_dir)
        self.assertEqual(edits.tensors, {})
        listed = edit_log.listing(edits)
        self.assertEqual([p["pass_index"] for p in listed["passes"]], [1, 2])
        first, second = listed["passes"]
        self.assertTrue(first["saved"])
        self.assertFalse(second["saved"])
        self.assertEqual((first["n_weight"], first["n_neuron"]), (1, 1))
        rows = first["steps"] + second["steps"]
        self.assertEqual([r["order"] for r in rows], [1, 2, 3])
        self.assertEqual([r["kind"] for r in rows], ["weight", "neuron", "neuron"])
        self.assertEqual(rows[0]["alpha"], 0.5)
        self.assertEqual(rows[0]["answer"], "Dodoma")
        self.assertEqual(rows[2]["layer"], 3)

    def test_compact_download(self):
        with mock.patch.object(vs, "RESULTS_DIR", self.results):
            self.assertEqual(vs.run_edits_compact("20261210-010000")[0], 404)
            _write_run(self.run_dir)
            status, text = vs.run_edits_compact("20261210-010000")
            self.assertEqual(status, 200)
            data = json.loads(text)
            self.assertEqual(data["edits"][1], ["model.layers.0.mlp.neuron", [1.0] * 4, [1.0] * 4, [1.0] * 4])
            self.assertEqual(data["edits"][2], "pass")
            self.assertEqual(vs.run_edits_compact("../x")[0], 404)

    def test_api(self):
        with mock.patch.object(vs, "RESULTS_DIR", self.results):
            status, body = vs.run_edits("20261210-010000")
            self.assertEqual((status, body["exists"]), (200, False))
            _write_run(self.run_dir)
            status, body = vs.run_edits("20261210-010000")
            self.assertEqual(status, 200)
            self.assertTrue(body["exists"])
            self.assertEqual(sum(len(p["steps"]) for p in body["passes"]), 3)
            self.assertEqual(vs.run_edits("nope")[0], 404)
            self.assertEqual(vs.run_edits("../runs")[0], 404)
            self.assertEqual(vs.run_edits("a/b")[0], 404)



if __name__ == "__main__":
    unittest.main()
