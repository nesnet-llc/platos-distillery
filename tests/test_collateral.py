"""CPU checks for the log-only collateral score. Run: python -m unittest discover tests"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import distill as st  # noqa: E402
from test_bake_resume import _hit  # noqa: E402
from test_echo_pool import WordTokenizer  # noqa: E402
from test_start_weight import _model, _windows  # noqa: E402


def _random_pair(d: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(4 * d, d))
    cov = torch.as_tensor(a.T @ a / (4 * d), dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(cov)
    return evals, evecs


class FakeEvents:
    def __init__(self):
        self.items = []

    def emit(self, kind, **fields):
        self.items.append((kind, fields))


class CollateralDirectionsTest(unittest.TestCase):
    def test_own_push_is_one(self):
        pair = _random_pair(6)
        keys = np.random.default_rng(1).normal(size=(3, 6))
        for preserved in (False, True):
            U = st.collateral_directions(keys, pair, preserved)
            own = (U * torch.as_tensor(keys)).sum(dim=1)
            np.testing.assert_allclose(own.numpy(), np.ones(3), rtol=1e-10)

    def test_ratio_matches_the_write_it_predicts(self):
        d_in, d_out = 6, 4
        pair = _random_pair(d_in, seed=2)
        rng = np.random.default_rng(3)
        W = torch.as_tensor(rng.normal(size=(d_out, d_in)))
        k = rng.normal(size=(1, d_in))
        others = rng.normal(size=(5, d_in))
        r = rng.normal(size=(1, d_out))
        # Preserved solve: one bare column with its ridge.
        delta, _info = st.preserved_weight_update(
            W, k, r, np.array([st.PRESERVED_BARE_RIDGE]), pair
        )
        U = st.collateral_directions(k, pair, preserved=True)
        own = float(torch.linalg.norm(delta @ torch.as_tensor(k[0])))
        for row in others:
            moved = float(torch.linalg.norm(delta @ torch.as_tensor(row)))
            self.assertAlmostEqual(moved / own, abs(float(U[0] @ torch.as_tensor(row))), places=8)
        # Classic solve: exact least squares on the raw covariance.
        v = k @ W.numpy().T + r
        new_w, _rel, _dropped = st.memit_least_squares(W, None, k, v, pair)
        delta = new_w - W
        U = st.collateral_directions(k, pair, preserved=False)
        own = float(torch.linalg.norm(delta @ torch.as_tensor(k[0])))
        for row in others:
            moved = float(torch.linalg.norm(delta @ torch.as_tensor(row)))
            self.assertAlmostEqual(moved / own, abs(float(U[0] @ torch.as_tensor(row))), places=8)


class CollateralRatiosTest(unittest.TestCase):
    def test_largest_token_push_ignores_padding(self):
        model = _model()
        tok = WordTokenizer()
        texts = ["Paris is the capital of France", "Rome", "a b c d e f g h"]
        layer = 1
        rng = np.random.default_rng(4)
        U = torch.as_tensor(rng.normal(size=(2, 64)))
        got = st.collateral_ratios(model, tok, texts, layer, 2, U)
        self.assertEqual(got.shape, (3, 2))
        down = model.model.layers[layer].mlp.down_proj
        for i, text in enumerate(texts):
            ids = torch.tensor([tok(text)["input_ids"]])
            found = {}
            handle = down.register_forward_pre_hook(
                lambda _m, args: found.__setitem__("k", args[0][0].detach())
            )
            try:
                with torch.no_grad():
                    model(input_ids=ids)
            finally:
                handle.remove()
            expected = (found["k"].double() @ U.T).abs().amax(dim=0).numpy()
            np.testing.assert_allclose(got[i], expected, rtol=1e-4, atol=1e-5)


class SummarizeCollateralTest(unittest.TestCase):
    def test_counts_skip_the_own_prompt(self):
        prompts = ["a", "b", "c", "own"]
        summary = st.summarize_collateral(np.array([0.1, 0.6, 0.5, 9.0]), prompts, "own")
        self.assertEqual(summary["at_risk"], 2)
        self.assertEqual(summary["n"], 3)
        self.assertAlmostEqual(summary["max"], 0.6)
        self.assertEqual(summary["top"][0]["prompt"], "b")

    def test_empty(self):
        summary = st.summarize_collateral(np.zeros(0), [], "own")
        self.assertEqual(summary["at_risk"], 0)
        self.assertIsNone(summary["median"])


class LogCollateralTest(unittest.TestCase):
    def setUp(self):
        self.model = _model()
        self.tok = WordTokenizer()
        windows = _windows()
        patcher = mock.patch.object(st, "load_ordinary_windows", lambda *a, **k: windows)
        patcher.start()
        self.addCleanup(patcher.stop)
        st._LAYER_COV.pop(self.model, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _args(self, mode="log"):
        return SimpleNamespace(
            collateral=mode,
            batch_size=4,
            cache_dir=Path(self.tmp.name),
            weight_update="preserved",
            start_weight=0.0,
            run_dir=Path(self.tmp.name),
        )

    def _inputs(self):
        hits = [
            _hit("Who wrote Dune?", "Herbert", 0, None, echo_layer=1, recipient_layer=1),
            _hit("Who wrote Dune?", "Herbert", 1, None, echo_layer=2, recipient_layer=1),
            _hit("Who wrote Dune?", "Herbert", 0, None, echo_layer=1, recipient_layer=2),
            _hit("C stands for the element", "Carbon", 0, None, echo_layer=1, recipient_layer=1),
        ]
        pairs = [
            ({"prompt": "Who wrote Dune?", "subject": "Dune"}, {"answer": "Herbert"}),
            ({"prompt": "C stands for the element", "subject": "C"}, {"answer": "Carbon"}),
        ]
        rows = [
            {"prompt": "Who wrote Emma?", "generation": " Jane Austen", "hit": True},
            {"prompt": "France's capital city is", "generation": " Paris", "hit": True},
            {"prompt": "H stands for the element", "generation": " hydrogen", "hit": True},
            {"prompt": "Who wrote Dune?", "generation": " nobody", "hit": False},
        ]
        return hits, pairs, rows

    def test_scores_attach_print_and_save(self):
        hits, pairs, rows = self._inputs()
        events = FakeEvents()
        st._log_collateral(self._args(), events, self.model, self.tok, hits, pairs, rows, 1)
        for hit in hits:
            score = hit["collateral"]
            self.assertEqual(score["n"], 3)
            self.assertGreaterEqual(score["at_risk"], 0)
        # Cells of one fact at one layer share the score.
        self.assertEqual(hits[0]["collateral"], hits[1]["collateral"])
        emitted = [fields for kind, fields in events.items if kind == "collateral"]
        self.assertEqual(len(emitted), 3)
        saved = json.loads((Path(self.tmp.name) / st.COLLATERAL_FILE).read_text(encoding="utf-8"))
        self.assertEqual(saved["1"]["n_answered"], 3)
        self.assertEqual(len(saved["1"]["entries"]), 3)
        fields = st._collateral_fields(hits[0])
        self.assertEqual(fields["collateral_n"], 3)

    def test_off_does_nothing(self):
        hits, pairs, rows = self._inputs()
        events = FakeEvents()
        st._log_collateral(self._args("off"), events, self.model, self.tok, hits, pairs, rows, 1)
        self.assertNotIn("collateral", hits[0])
        self.assertEqual(events.items, [])
        self.assertEqual(st._collateral_fields(hits[0]), {})

    def test_failure_is_printed_not_raised(self):
        hits, pairs, rows = self._inputs()
        events = FakeEvents()
        with mock.patch.object(st, "score_collateral", side_effect=RuntimeError("boom")):
            st._log_collateral(self._args(), events, self.model, self.tok, hits, pairs, rows, 1)
        self.assertNotIn("collateral", hits[0])


class CollateralPlanTest(unittest.TestCase):
    def test_plan_cells_keep_the_score(self):
        hit = _hit("Who wrote Dune?", "Herbert", 0, None)
        hit["collateral"] = {"at_risk": 4, "n": 10, "median": 0.1, "p90": 0.4, "max": 0.9, "top": []}
        cell = st._cell_plan_record(hit)
        back = st._hit_from_plan_cell(hit["prompt"], json.loads(json.dumps(cell)))
        self.assertEqual(back["collateral"], hit["collateral"])
        plain = st._cell_plan_record(_hit("Who wrote Dune?", "Herbert", 0, None))
        self.assertNotIn("collateral", plain)
        self.assertNotIn("collateral", st._hit_from_plan_cell("Who wrote Dune?", plain))

    def test_flag(self):
        self.assertEqual(st.parse_args([]).collateral, "log")
        self.assertEqual(st.parse_args(["--collateral", "off"]).collateral, "off")
        with self.assertRaises(SystemExit):
            st.parse_args(["--collateral", "on"])


if __name__ == "__main__":
    unittest.main()
