"""A neuron that cannot meet the WikiText leak budget is not scored, and its
recipient layer gets no more tries of that fit (subject token, or the token
after it) for that fact. Weight cells stay."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlp_neurons as mn  # noqa: E402
import distill as st  # noqa: E402
from test_neuron_fallback import FACTS, LAYER, Events, _hit  # noqa: E402
from test_neuron_fallback import _model_with_constant_dim, _Tok  # noqa: E402

OTHER = LAYER + 1


class AddNeuronTest(unittest.TestCase):
    def test_over_budget_adds_nothing(self):
        model, tok = _model_with_constant_dim(), _Tok()
        rng = np.random.default_rng(0)
        windows = [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(4)]
        memory = st.neuron_memory_for(model)
        z_star = _hit(model, tok, FACTS[0], 0)["by_answer"][st.normalize_text(FACTS[0]["answer"])]["keys"]["2"]
        info = mn.add_neuron(memory, tok, windows, FACTS[0]["prompt"], FACTS[0]["subject"],
                             LAYER, z_star, {}, leak=-1.0)
        self.assertEqual(info["status"], "over-leak")
        self.assertEqual(info["leak_budget"], -1.0)
        self.assertEqual(memory.n_neurons(), 0)


class BakeSkipTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        facts_path = root / "facts.json"
        facts_path.write_text(json.dumps(FACTS), encoding="utf-8")
        self.run_dir = root / "run"
        self.run_dir.mkdir()
        self.model, self.tok = _model_with_constant_dim(), _Tok()
        rng = np.random.default_rng(0)
        self.windows = [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(8)]
        self.args = st.parse_args(
            ["--facts", str(facts_path), "--prompts", str(facts_path), "--recipient", "tiny",
             "--device", "cpu", "--weight-update", "classic", "--skip-loss-pct", "0"]
        )
        self.args.run_dir = self.run_dir
        self.args.resume = None

    def tearDown(self):
        self.tmp.cleanup()

    def _cell(self, fact, variant, layer):
        return dict(_hit(self.model, self.tok, fact, variant), recipient_layer=layer)

    def _bake(self, attempts, add):
        tries = []

        def baseline(model, tok, facts, *a, **k):
            rows = [dict(f, index=i, generation="x", hit=False) for i, f in enumerate(facts)]
            return {"hits": 0, "n": len(facts), "accuracy": 0.0, "rows": rows}

        def score(model, tok, facts, before, target, *a, heading="", **k):
            kind = "weight"
            if "MLP neuron" in heading:
                kind = "next" if "after the subject" in heading else "neuron"
            tries.append((kind, target))
            rows = [dict(f, index=i, generation="x", hit=False) for i, f in enumerate(facts)]
            return {"stopped": False, "hits": before - 1, "hits_at_most": before - 1,
                    "scored": len(facts), "n": len(facts), "rows": rows}

        pairs = [({"prompt": f["prompt"], "subject": f["subject"], "answer": f["answer"]},
                  {"answer": f["answer"]}) for f in FACTS[:2]]
        events = Events()
        with mock.patch.object(st, "bake_echo_delta", return_value={"wrote": True, "n_keys": 1}), \
                mock.patch.object(st, "score_bake_try", side_effect=score), \
                mock.patch.object(st, "score_full_fact_accuracy", side_effect=baseline), \
                mock.patch.object(st, "load_ordinary_windows", return_value=self.windows), \
                mock.patch.object(mn, "add_neuron", side_effect=add), \
                mock.patch("builtins.print"):
            st._stack_one_layer(
                self.args, events, self.model, self.tok, pairs, attempts, LAYER, FACTS, 1,
                self.run_dir / "save", 2, set(), {}, set(), [], {}, 0, 3, 0,
            )
        return tries, events

    def _over(self):
        return {"status": "over-leak", "theta": 1.0, "own_ratio": 1.0, "threshold_share": 0.97,
                "wikitext_leak": 0.4, "leak_budget": 0.05, "e_dot_x": 1.0}

    def test_each_fit_has_its_own_leak_skip(self):
        # Subject fit over budget at LAYER; next-token fit over budget at OTHER.
        attempts = [[self._cell(FACTS[0], 0, LAYER), self._cell(FACTS[0], 1, LAYER),
                     self._cell(FACTS[0], 2, OTHER), self._cell(FACTS[0], 3, OTHER)]]
        added = []
        real_add = mn.add_neuron

        def add(memory, tok, windows, prompt, subject, layer, *a, offset=0, **k):
            added.append((int(layer), offset))
            if (int(layer), offset) in ((LAYER, 0), (OTHER, 1)):
                return self._over()
            return real_add(memory, tok, windows, prompt, subject, layer, *a, offset=offset,
                            **{**k, "leak": float("inf")})

        tries, _events = self._bake(attempts, add)
        # The subject's leak at LAYER does not skip the next-token fit there.
        self.assertEqual(added, [(LAYER, 0), (LAYER, 1), (LAYER, 1), (OTHER, 0), (OTHER, 1), (OTHER, 0)])
        a = FACTS[0]["prompt"]
        self.assertEqual([kind for kind, _p in tries if kind != "weight"].count("neuron"), 2)
        self.assertTrue(all(p == a for _k, p in tries))

    def test_leaky_layer_is_skipped_for_the_rest_of_the_fact(self):
        attempts = [
            [self._cell(FACTS[0], 0, LAYER), self._cell(FACTS[0], 1, LAYER), self._cell(FACTS[0], 2, OTHER)],
            [self._cell(FACTS[1], 0, LAYER)],
        ]
        added = []
        real_add = mn.add_neuron

        def add(memory, tok, windows, prompt, subject, layer, *a, offset=0, **k):
            added.append((prompt, int(layer), offset))
            if int(layer) == LAYER:
                return self._over()
            return real_add(memory, tok, windows, prompt, subject, layer, *a, offset=offset,
                            **{**k, "leak": float("inf")})

        tries, events = self._bake(attempts, add)
        a, b = FACTS[0]["prompt"], FACTS[1]["prompt"]
        # Both over-budget fits are never scored; the second LAYER cell gets
        # its weight try but no neuron; the other layer still gets both fits.
        self.assertEqual(tries, [("weight", a), ("weight", a), ("weight", a), ("neuron", a), ("next", a),
                                 ("weight", b)])
        self.assertEqual(added, [(a, LAYER, 0), (a, LAYER, 1), (a, OTHER, 0), (a, OTHER, 1),
                                 (b, LAYER, 0), (b, LAYER, 1)])
        unsolved = [f for kind, f in events.items
                    if kind == "write_step" and f.get("mechanism") == "neuron" and f.get("attn_unsolved")]
        self.assertEqual(len(unsolved), 4)
        self.assertIn("leak budget", unsolved[0]["attn_unsolved"])

if __name__ == "__main__":
    unittest.main()
