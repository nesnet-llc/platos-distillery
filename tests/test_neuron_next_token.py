"""The second neuron fit: on the first token after the subject (mlp_neurons offset 1)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlp_neurons as mn  # noqa: E402
import distill as st  # noqa: E402
from test_neuron_fallback import FACTS, LAYER, Events, _hit  # noqa: E402
from test_neuron_fallback import _model_with_constant_dim, _Tok  # noqa: E402

FACT = FACTS[0]  # "Ruritania has the capital": the token after the subject is "has"
LAST = {"prompt": "the capital is Ruritania", "subject": "Ruritania", "answer": "Strel", "relation": "capital"}


def _out_at(model, tok, prompt, subject, offset):
    batch = st.collate_prompts(tok, [prompt], torch.device("cpu"), [subject])
    pos = int(batch["positions"][0]) + offset
    seen = {}

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        seen["z"] = hidden[0, pos].detach().clone()

    handle = model.model.layers[LAYER].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                  position_ids=batch["position_ids"])
    finally:
        handle.remove()
    return seen["z"].numpy()


class NextTokenFitTest(unittest.TestCase):
    def setUp(self):
        self.model, self.tok = _model_with_constant_dim(), _Tok()
        rng = np.random.default_rng(0)
        self.windows = [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(4)]
        self.z_star = _hit(self.model, self.tok, FACT, 0)["by_answer"][
            st.normalize_text(FACT["answer"])]["keys"]["2"]

    def tearDown(self):
        st._NEURON_MEMORY.pop(self.model, None)

    def test_layer_output_at_the_later_token_is_z_star(self):
        memory = st.neuron_memory_for(self.model)
        info = mn.add_neuron(memory, self.tok, self.windows, FACT["prompt"], FACT["subject"],
                             LAYER, self.z_star, {}, leak=float("inf"), offset=1)
        self.assertEqual(info["status"], "added")
        z = _out_at(self.model, self.tok, FACT["prompt"], FACT["subject"], 1)
        self.assertLess(np.linalg.norm(z - self.z_star) / np.linalg.norm(self.z_star), 0.01)

    def test_later_fit_uses_its_own_leak_result(self):
        memory = st.neuron_memory_for(self.model)
        info = mn.add_neuron(memory, self.tok, self.windows, FACT["prompt"], FACT["subject"],
                             LAYER, self.z_star, {}, leak=-1.0, offset=1)
        self.assertEqual(info["status"], "over-leak")
        self.assertEqual(memory.n_neurons(), 0)

    def test_subject_last_has_no_later_token(self):
        self.assertTrue(mn.has_token_after_subject(self.tok, FACT["prompt"], FACT["subject"]))
        self.assertFalse(mn.has_token_after_subject(self.tok, LAST["prompt"], LAST["subject"]))
        with self.assertRaises(ValueError):
            mn._at_subject(self.model, self.tok, LAST["prompt"], LAST["subject"], LAYER, 1)


class BakeOrderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.facts = [FACT, LAST]
        facts_path = root / "facts.json"
        facts_path.write_text(json.dumps(self.facts), encoding="utf-8")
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

    def test_later_fit_follows_a_subject_neuron_that_does_not_stay(self):
        attempts = [[_hit(self.model, self.tok, f, 0)] for f in self.facts]
        pairs = [({"prompt": f["prompt"], "subject": f["subject"], "answer": f["answer"]},
                  {"answer": f["answer"]}) for f in self.facts]
        tries, offsets = [], []
        real_add = mn.add_neuron

        def add(*a, offset=0, **k):
            offsets.append((a[3], offset))
            return real_add(*a, offset=offset, **{**k, "leak": float("inf")})

        def baseline(model, tok, facts, *a, **k):
            rows = [dict(f, index=i, generation="x", hit=False) for i, f in enumerate(facts)]
            return {"hits": 0, "n": len(facts), "accuracy": 0.0, "rows": rows}

        def score(model, tok, facts, before, target, *a, heading="", **k):
            kind = "weight"
            if "MLP neuron" in heading:
                kind = "next" if "after the subject" in heading else "neuron"
            tries.append((kind, target))
            good = kind == "next"
            hits = before + (1 if good else -1)
            rows = [dict(f, index=i, generation="x", hit=good and f["prompt"] == target) for i, f in enumerate(facts)]
            return {"stopped": False, "hits": hits, "hits_at_most": hits, "scored": len(facts),
                    "n": len(facts), "rows": rows}

        events = Events()
        with mock.patch.object(st, "bake_echo_delta", return_value={"wrote": True, "n_keys": 1}), \
                mock.patch.object(st, "score_bake_try", side_effect=score), \
                mock.patch.object(st, "score_full_fact_accuracy", side_effect=baseline), \
                mock.patch.object(st, "load_ordinary_windows", return_value=self.windows), \
                mock.patch.object(mn, "add_neuron", side_effect=add), \
                mock.patch("builtins.print"):
            _bundles, hits, _n, _ = st._stack_one_layer(
                self.args, events, self.model, self.tok, pairs, attempts, LAYER, self.facts, 1,
                self.run_dir / "save", 2, set(), {}, set(), [], {}, 0, 2, 0,
            )
        # The first fact keeps its next-token neuron; the second has its
        # subject last, so it stops after the subject fit.
        self.assertEqual(offsets, [(FACT["prompt"], 0), (FACT["prompt"], 1), (LAST["prompt"], 0)])
        self.assertEqual(tries, [("weight", FACT["prompt"]), ("neuron", FACT["prompt"]),
                                 ("next", FACT["prompt"]), ("weight", LAST["prompt"]),
                                 ("neuron", LAST["prompt"])])
        self.assertEqual(hits, 1)
        memory = st.neuron_memory_for(self.model, create=False)
        self.assertEqual(memory.n_neurons(), 1)
        self.assertEqual(memory.neurons[LAYER][0]["label"]["token_offset"], 1)
        done = [f for kind, f in events.items if kind == "write_step" and f.get("status") == "done"]
        self.assertEqual([(f["mechanism"], f.get("neuron_offset")) for f in done], [("neuron", 1)])


if __name__ == "__main__":
    unittest.main()
