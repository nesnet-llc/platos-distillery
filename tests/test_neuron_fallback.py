"""CPU checks for the bake's MLP neuron fallback (always on).

Run: python -m unittest tests.test_neuron_fallback
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlp_neurons as mn  # noqa: E402
import distill as st  # noqa: E402
from test_echo_pool import WordTokenizer  # noqa: E402
from test_start_spill import _model  # noqa: E402

LAYER = 1
FACTS = [
    {"prompt": "Ruritania has the capital", "subject": "Ruritania", "answer": "Strel", "relation": "capital"},
    {"prompt": "Freedonia has the capital", "subject": "Freedonia", "answer": "Zenda", "relation": "capital"},
    {"prompt": "seven eight nine ten", "subject": "seven", "answer": "x", "relation": "other"},
]


class Events:
    def __init__(self):
        self.items = []

    def emit(self, kind, **fields):
        self.items.append((kind, fields))


def _hit(model, tok, fact, variant):
    z0 = _block_out(model, tok, fact["prompt"], fact["subject"])
    z_star = z0 + np.random.default_rng(variant).normal(size=z0.shape).astype(np.float32) * np.linalg.norm(z0) / 4
    return {
        "prompt": fact["prompt"],
        "answer": fact["answer"],
        "donor_layer": None,
        "echo_layer": 2,
        "recipient_layer": LAYER,
        "variant": variant,
        "template": "Say {answer}.",
        "accuracy": 1.0,
        "delta": np.zeros_like(z_star),
        "by_answer": {st.normalize_text(fact["answer"]): {"keys": {"2": z_star}}},
    }


def _block_out(model, tok, prompt, subject):
    batch = st.collate_prompts(tok, [prompt], torch.device("cpu"), [subject])
    pos = int(batch["positions"][0])
    seen = {}

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        seen["z"] = hidden[0, pos].detach().clone()

    handle = model.model.layers[LAYER].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], position_ids=batch["position_ids"])
    finally:
        handle.remove()
    return seen["z"].numpy()


def _model_with_constant_dim():
    """Tiny model whose residual carries one large, nearly constant dimension,
    like the massive activations of real LLMs. The neuron's bias unit uses it."""
    model = _model()
    with torch.no_grad():
        model.model.embed_tokens.weight[:, 0] += 30.0
    return model


def loose_leak():
    """The tiny models' random WikiText reaches over the real 5% leak budget,
    so these bakes test the neuron itself with no leak budget."""
    real = mn.add_neuron
    return mock.patch.object(mn, "add_neuron", lambda *a, **k: real(*a, **{**k, "leak": float("inf")}))


class _Tok(WordTokenizer):
    def save_pretrained(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)


class NeuronFallbackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.facts_path = root / "facts.json"
        self.facts_path.write_text(json.dumps(FACTS), encoding="utf-8")
        self.run_dir = root / "run"
        self.run_dir.mkdir()
        self.model, self.tok = _model_with_constant_dim(), _Tok()
        rng = np.random.default_rng(0)
        self.windows = [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(8)]

    def tearDown(self):
        self.tmp.cleanup()

    def _args(self, *extra):
        args = st.parse_args(
            ["--facts", str(self.facts_path), "--prompts", str(self.facts_path), "--recipient", "tiny",
             "--device", "cpu", "--weight-update", "classic", "--skip-loss-pct", "0", *extra]
        )
        args.run_dir = self.run_dir
        args.resume = None
        return args

    def _run(self, args):
        events = Events()
        attempts = [[_hit(self.model, self.tok, FACTS[0], 0)], [_hit(self.model, self.tok, FACTS[1], 0)]]
        pairs = [({"prompt": f["prompt"], "subject": f["subject"], "answer": f["answer"]}, {"answer": f["answer"]}) for f in FACTS[:2]]
        tries = []

        def baseline(model, tok, facts, *a, **k):
            rows = [dict(f, index=i, generation="x", hit=False) for i, f in enumerate(facts)]
            return {"hits": 0, "n": len(facts), "accuracy": 0.0, "rows": rows}

        def score(model, tok, facts, before, target, *a, heading="", **k):
            neuron = "MLP neuron" in heading
            tries.append(("neuron" if neuron else "mlp", target))
            good = neuron and target == FACTS[0]["prompt"]
            hits = before + (1 if good else -1)
            rows = [dict(f, index=i, generation="x", hit=good and f["prompt"] == target) for i, f in enumerate(facts)]
            return {"stopped": False, "hits": hits, "hits_at_most": hits, "scored": len(facts), "n": len(facts), "rows": rows}

        report = {"wrote": True, "n_keys": 1}
        with mock.patch.object(st, "bake_echo_delta", return_value=report), mock.patch.object(
            st, "score_bake_try", side_effect=score
        ), mock.patch.object(st, "score_full_fact_accuracy", side_effect=baseline), mock.patch.object(
            st, "load_ordinary_windows", return_value=self.windows
        ), loose_leak():
            bundles, hits, n, _ = st._stack_one_layer(
                args, events, self.model, self.tok, pairs, attempts, LAYER, FACTS, 1,
                self.run_dir / "save", 2, set(), {}, set(), [], {}, 0, 3, 0,
            )
        self.attempts = attempts
        return bundles, hits, events, tries

    def test_neuron_is_tried_after_the_weight_step_and_kept(self):
        bundles, hits, events, tries = self._run(self._args())
        # Freedonia's subject neuron does not stay, so its next-token neuron is tried too.
        self.assertEqual(tries, [("mlp", FACTS[0]["prompt"]), ("neuron", FACTS[0]["prompt"]),
                                 ("mlp", FACTS[1]["prompt"]), ("neuron", FACTS[1]["prompt"]),
                                 ("neuron", FACTS[1]["prompt"])])
        self.assertEqual(hits, 1)
        steps = [(f["status"], f.get("mechanism", "mlp")) for kind, f in events.items
                 if kind == "write_step" and f["status"] != "scoring"]
        self.assertEqual(steps[:4], [("writing", "mlp"), ("unbaked", "mlp"), ("writing", "neuron"), ("done", "neuron")])
        self.assertEqual(steps[-1], ("unbaked", "neuron"))
        facts = [fact for _layer, _report, layer_facts in bundles for fact in layer_facts]
        self.assertEqual([(f["prompt"], f.get("mechanism")) for f in facts], [(FACTS[0]["prompt"], "neuron")])
        memory = st.neuron_memory_for(self.model, create=False)
        self.assertEqual(memory.n_neurons(), 1)
        z_star = self.attempts[0][0]["by_answer"][st.normalize_text(FACTS[0]["answer"])]["keys"]["2"]
        z = _block_out(self.model, self.tok, FACTS[0]["prompt"], FACTS[0]["subject"])
        self.assertLess(np.linalg.norm(z - z_star) / np.linalg.norm(z_star), 0.01)
        cursor = json.loads((self.run_dir / st.BAKE_CURSOR_NAME).read_text(encoding="utf-8"))
        self.assertEqual(cursor["kept"], [{"fact_index": 0, "cell_index": 0, "mechanism": "neuron"}])
        self.assertTrue((self.run_dir / mn.NEURON_FILE).is_file())

    def test_resume_puts_back_kept_neurons(self):
        self._run(self._args())
        plan = st._read_bake_plan(self.run_dir)
        cursor, tensors = st._load_resume_checkpoint(self.run_dir, plan)
        self.assertEqual(tensors, {})
        fresh = _model_with_constant_dim()
        self.assertEqual(st._restore_run_neurons(fresh, self.run_dir, plan, cursor), 1)
        prompt = FACTS[0]["prompt"]
        batch = st.collate_prompts(self.tok, [prompt], torch.device("cpu"))
        with torch.no_grad():
            torch.testing.assert_close(self.model(input_ids=batch["input_ids"]).logits,
                                       fresh(input_ids=batch["input_ids"]).logits)
        cursor["kept"] = []
        self.assertEqual(st._restore_run_neurons(_model_with_constant_dim(), self.run_dir, plan, cursor), 0)

    def test_save_is_a_plain_wider_checkpoint(self):
        self._run(self._args())
        width = int(self.model.config.intermediate_size)
        save = Path(self.tmp.name) / "edited"
        st._save_edited(self.model, self.tok, save)
        config = json.loads((save / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["intermediate_size"], width + 1)
        self.assertFalse((save / mn.NEURON_FILE).exists())
        plain = AutoModelForCausalLM.from_pretrained(save)
        self.assertEqual(plain.model.layers[0].mlp.down_proj.weight.shape[1], width + 1)
        prompt = FACTS[0]["prompt"]
        batch = st.collate_prompts(self.tok, [prompt], torch.device("cpu"))
        with torch.no_grad():
            torch.testing.assert_close(self.model(input_ids=batch["input_ids"]).logits,
                                       plain(input_ids=batch["input_ids"]).logits, rtol=1e-4, atol=1e-4)

    def test_output_at_matches_the_hook(self):
        self._run(self._args())
        memory = st.neuron_memory_for(self.model, create=False)
        mlp = self.model.model.layers[LAYER].mlp
        x = torch.randn(3, mlp.gate_proj.weight.shape[1]) * 3
        x[:, 0] += 30.0
        with torch.no_grad():
            with_hook = mlp(x)
            handle = memory._hooks.pop(LAYER)
            handle.remove()
            without = mlp(x)
        torch.testing.assert_close(with_hook - without, memory.output_at(LAYER, x), rtol=1e-4, atol=1e-4)

    def test_resume_keeps_the_runs_own_fallback_unless_given(self):
        args = self._args()
        plan = dict(st._invocation_stamp(args))
        plan.pop("fallback")  # a plan from before the fallback existed
        st._check_resume_plan(plan, args, self.run_dir)
        self.assertEqual(args.fallback, "off")
        given = self._args("--fallback", "neuron")
        with self.assertRaises(RuntimeError):
            st._check_resume_plan(plan, given, self.run_dir)

    def test_default_is_neuron(self):
        args = self._args()
        self.assertEqual(args.fallback, "neuron")
        self.assertEqual(st.edited_save_dir(args).name, "edited")


if __name__ == "__main__":
    unittest.main()
