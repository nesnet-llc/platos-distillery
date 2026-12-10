"""CPU checks that the run speedups change no decision.

Covers the bake try's target-first stop, the collateral scoring order, the
last-step-only loss check, the grouped and disk-cached key covariance, and
the cached WikiText and first-token reads.

Run: python -m unittest tests.test_run_speedups
"""

from __future__ import annotations

import hashlib
import json
import random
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
from test_neuron_fallback import Events, _block_out  # noqa: E402
from test_echo_pool import WordTokenizer  # noqa: E402
from test_neuron_fallback import _model_with_constant_dim  # noqa: E402
from test_start_spill import _model  # noqa: E402


def _facts(n: int) -> list[dict]:
    relations = ["capital", "author", "element"]
    return [
        {"prompt": f"prompt {i}", "subject": f"S{i % 7}", "relation": relations[i % 3], "answer": f"A{i}"}
        for i in range(n)
    ]


class _Model:
    """Stands in for a model; only used as a weak-ref key."""


def _score(facts, before_hits, after, batch_size, prior, *, loss_limit=None, gate=False, risk=None):
    model = _Model()
    if prior is not None:
        st._PRIOR_VERDICTS[model] = prior

    def fake_generate(_model, _tok, prompts, _max_new, _batch, **_kw):
        return ["yes" if after[p] else "no" for p in prompts]

    def fake_judge(text, _answer, **_kw):
        return text == "yes"

    with mock.patch.object(st, "generate_texts", side_effect=fake_generate) as gen, \
            mock.patch.object(st, "_judge_hit", side_effect=fake_judge), \
            mock.patch("builtins.print"):
        result = st.score_bake_try(
            model, None, facts, before_hits, facts[0]["prompt"], 12, batch_size,
            heading="test", loss_limit=loss_limit, target_gate=gate, risk=risk,
        )
    calls = [list(call.args[2]) for call in gen.call_args_list]
    return result, calls


def _decision(result, before_hits, target, limit):
    """What the bake does with a scored try: (stays, skip-loss fires)."""
    row = next(r for r in result["rows"] if r["prompt"] == target)
    impact = int(result["hits_at_most"]) - before_hits
    stays = st._bake_step_stays(bool(result["stopped"]), impact, bool(row["hit"]))
    big = limit is not None and -impact > limit
    return stays, big


class TargetGateTest(unittest.TestCase):
    def test_same_decisions_as_without_the_gate(self):
        rng = random.Random(1)
        prompts_with = prompts_without = 0
        for trial in range(600):
            n = rng.randint(2, 150)
            facts = _facts(n)
            prior = {f["prompt"]: rng.random() < 0.6 for f in facts}
            prior[facts[0]["prompt"]] = False  # the bake target was a miss
            before_hits = sum(prior.values())
            after = {}
            for f in facts:
                flip = rng.random() < rng.choice([0.0, 0.02, 0.1, 0.5])
                after[f["prompt"]] = prior[f["prompt"]] != flip
            after[facts[0]["prompt"]] = rng.random() < 0.5
            limit = rng.choice([None, 0.02 * n, 0.1 * n])
            batch = rng.choice([1, 7, 32, 200])
            risk = {f["prompt"]: rng.random() for f in facts} if rng.random() < 0.5 else None
            use_prior = prior if trial % 6 else None
            old, old_calls = _score(facts, before_hits, after, batch, use_prior, loss_limit=limit)
            new, new_calls = _score(
                facts, before_hits, after, batch, use_prior, loss_limit=limit, gate=True, risk=risk
            )
            target = facts[0]["prompt"]
            self.assertEqual(
                _decision(new, before_hits, target, limit),
                _decision(old, before_hits, target, limit),
                f"trial {trial}",
            )
            if not new["stopped"]:
                self.assertEqual(new["hits"], sum(after.values()))
            if new.get("target_missed"):
                self.assertFalse(after[target])
                if limit is None:
                    self.assertEqual(new_calls, [[target]])
            prompts_with += sum(len(c) for c in new_calls)
            prompts_without += sum(len(c) for c in old_calls)
        self.assertLess(prompts_with, prompts_without)

    def test_a_target_miss_scores_one_prompt(self):
        facts = _facts(300)
        prior = {f["prompt"]: i % 2 == 1 for i, f in enumerate(facts)}
        after = dict(prior)
        result, calls = _score(facts, sum(prior.values()), after, 72, prior, gate=True)
        self.assertTrue(result["stopped"] and result["target_missed"])
        self.assertEqual(result["scored"], 1)
        self.assertEqual(calls, [[facts[0]["prompt"]]])

    def test_a_target_hit_is_scored_like_before(self):
        facts = _facts(50)
        prior = {f["prompt"]: i % 2 == 1 for i, f in enumerate(facts)}
        after = dict(prior)
        after[facts[0]["prompt"]] = True
        result, calls = _score(facts, sum(prior.values()), after, 16, prior, gate=True)
        self.assertFalse(result["stopped"])
        self.assertEqual(result["hits"], sum(after.values()))
        self.assertEqual(calls[0], [facts[0]["prompt"]])
        self.assertEqual(sorted(p for c in calls for p in c), sorted(f["prompt"] for f in facts))


class RiskOrderTest(unittest.TestCase):
    def test_hits_with_a_ratio_go_first_highest_first(self):
        facts = _facts(9)
        prior = {fact["prompt"]: i % 2 == 0 for i, fact in enumerate(facts)}
        risk = {"prompt 2": 0.1, "prompt 6": 0.9, "prompt 8": 0.5}
        order = st._try_score_order(facts, "prompt 7", prior, risk)
        self.assertEqual(order[:4], [7, 1, 3, 5])
        # ratio order, then the rest by subject/relation (0 shares S0, then 4).
        self.assertEqual(order[4:], [6, 8, 2, 0, 4])

    def test_without_risk_order_is_unchanged(self):
        facts = _facts(9)
        prior = {fact["prompt"]: i % 2 == 0 for i, fact in enumerate(facts)}
        self.assertEqual(
            st._try_score_order(facts, "prompt 7", prior, None),
            st._try_score_order(facts, "prompt 7", prior),
        )


class CovarianceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        self.windows = [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(6)]
        self.patch = mock.patch.object(st, "load_ordinary_windows", lambda *a, **k: self.windows)
        self.patch.start()
        self.quiet = mock.patch("builtins.print")
        self.quiet.start()
        st._COV_DISK["on"] = True

    def tearDown(self):
        self.quiet.stop()
        self.patch.stop()
        self.tmp.cleanup()

    def _one_by_one(self, model, layers):
        with mock.patch.object(st, "_COV_DISK", {"on": False}):
            st._LAYER_COV.pop(model, None)
            out = {l: st.layer_key_covariance(model, WordTokenizer(), l, Path(self.tmp.name)) for l in layers}
            st._LAYER_COV.pop(model, None)
        return out

    def _assert_same(self, a, b):
        (ea, va), na = a
        (eb, vb), nb = b
        self.assertEqual(na, nb)
        self.assertTrue(torch.equal(ea, eb))
        self.assertTrue(torch.equal(va, vb))

    def test_grouped_pass_matches_one_layer_reads(self):
        model = _model()
        layers = [0, 1, 2]
        single = self._one_by_one(model, layers)
        cache = Path(self.tmp.name) / "c"
        with mock.patch.object(st, "_COV_DISK", {"on": False}):
            st.ensure_key_covariances(model, WordTokenizer(), layers, cache)
        for layer in layers:
            grouped = st.layer_key_covariance(model, WordTokenizer(), layer, cache)
            self._assert_same(grouped, single[layer])

    def test_disk_cache_round_trip_and_weight_change(self):
        cache = Path(self.tmp.name)
        model = _model()
        single = self._one_by_one(model, [0, 2])
        st.ensure_key_covariances(model, WordTokenizer(), [0, 2], cache)
        self.assertEqual(len(list((cache / "key_cov").glob("*.pt"))), 2)
        st._LAYER_COV.pop(model, None)
        with mock.patch.object(st, "estimate_key_covariances", side_effect=AssertionError("recomputed")), \
                mock.patch.object(st, "estimate_key_covariance", side_effect=AssertionError("recomputed")):
            st.ensure_key_covariances(model, WordTokenizer(), [0, 2], cache)
            self._assert_same(st.layer_key_covariance(model, WordTokenizer(), 2, cache), single[2])
        # A changed weight below layer 2 must not reuse layer 2's file.
        st._LAYER_COV.pop(model, None)
        with torch.no_grad():
            model.model.layers[1].mlp.down_proj.weight[0, 0] += 0.5
        digests = st._cov_disk_digests(model, [0, 2], self.windows)
        self.assertIsNotNone(st._cov_disk_load(cache, digests[0]))
        self.assertIsNone(st._cov_disk_load(cache, digests[2]))

    def test_no_disk_cache_while_hooks_are_on(self):
        model = _model()
        handle = model.model.layers[0].mlp.register_forward_hook(lambda *a: None)
        try:
            self.assertEqual(st._cov_disk_digests(model, [1], self.windows), {})
        finally:
            handle.remove()
        self.assertEqual(set(st._cov_disk_digests(model, [1], self.windows)), {1})


    def test_transformers_output_hooks_do_not_block_the_cache(self):
        # A forward that asks for hidden states leaves transformers' passive
        # output-capturing hooks on every layer; they never change outputs.
        model = _model()
        with torch.no_grad():
            model(input_ids=torch.tensor([[1, 2, 3]]), output_hidden_states=True)
        installed = [
            fn for module in model.model.modules()
            for fn in list(module._forward_hooks.values()) + list(module._forward_pre_hooks.values())
        ]
        if not installed:
            self.skipTest("this transformers version leaves no output hooks")
        self.assertTrue(all(st._passive_library_hook(fn) for fn in installed))
        self.assertFalse(st._model_has_hooked_memory(model))
        self.assertEqual(set(st._cov_disk_digests(model, [1], self.windows)), {1})
        self.assertIsNotNone(st._lower_layers_stamp(model, 2))

class CachedReadsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.windows = [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(6)]

    def test_window_inputs_match_and_refresh_on_lower_changes(self):
        model = _model()
        memory = mn.NeuronMemory(model)
        proj = torch.randn(model.config.hidden_size)
        e = torch.randn(model.config.hidden_size)
        plain = mn._ab_on_windows(model, self.windows, 2, proj, e, 4)
        cached = mn._ab_on_windows(model, self.windows, 2, proj, e, 4, memory)
        again = mn._ab_on_windows(model, self.windows, 2, proj, e, 4, memory)
        for a, b in ((plain, cached), (plain, again)):
            self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        held = memory.window_inputs[2][2]
        mn._ab_on_windows(model, self.windows, 2, proj, e, 4, memory)
        self.assertIs(memory.window_inputs[2][2], held)
        # A write at the same layer keeps the read; one below refreshes it.
        with torch.no_grad():
            model.model.layers[2].mlp.down_proj.weight.mul_(1.5)
        mn._ab_on_windows(model, self.windows, 2, proj, e, 4, memory)
        self.assertIs(memory.window_inputs[2][2], held)
        with torch.no_grad():
            model.model.layers[0].mlp.down_proj.weight.mul_(1.5)
        fresh = mn._ab_on_windows(model, self.windows, 2, proj, e, 4, memory)
        self.assertIsNot(memory.window_inputs[2][2], held)
        plain = mn._ab_on_windows(model, self.windows, 2, proj, e, 4)
        self.assertTrue(torch.equal(fresh[0], plain[0]))
        # A neuron below the layer refreshes it too.
        held = memory.window_inputs[2][2]
        d = model.config.hidden_size
        memory.add(1, np.ones(d), np.ones(d), np.ones(d), {})
        with_neuron = mn._ab_on_windows(model, self.windows, 2, proj, e, 4, memory)
        self.assertIsNot(memory.window_inputs[2][2], held)
        self.assertTrue(torch.equal(with_neuron[0], mn._ab_on_windows(model, self.windows, 2, proj, e, 4)[0]))

    def test_first_token_keys_cache(self):
        model = _model()
        tok = WordTokenizer()
        prompts = ["alpha beta", "gamma delta", "alpha zeta"]
        st._FIRST_KEYS.pop(model, None)
        first = st.first_token_keys(model, tok, prompts, 1, 2)
        second = st.first_token_keys(model, tok, prompts, 1, 2)
        self.assertEqual(first[0], second[0])
        self.assertTrue(np.array_equal(first[1], second[1]))
        with torch.no_grad():
            model.model.layers[0].mlp.down_proj.weight.mul_(2.0)
        changed = st.first_token_keys(model, tok, prompts, 1, 2)
        st._FIRST_KEYS.pop(model, None)
        fresh = st.first_token_keys(model, tok, prompts, 1, 2)
        self.assertTrue(np.array_equal(changed[1], fresh[1]))
        self.assertFalse(np.array_equal(changed[1], first[1]))


# ---------------------------------------------------------------------------
# A whole stacked bake, with and without the skips
# ---------------------------------------------------------------------------

BAKE_FACTS = [
    {"prompt": f"{w} has the capital", "subject": w, "answer": f"C{i}", "relation": "capital"}
    for i, w in enumerate(
        "Ruritania Freedonia Latveria Genovia Elbonia Kreplachistan Zubrowka Sokovia Wakanda "
        "Bialya Qumar Markovia Kasnia Corto Tomainia Osterlich Grand Fenwick Krakozhia".split()
    )
]


def _bake_hit(model, tok, fact, variant, layer):
    batch = st.collate_prompts(tok, [fact["prompt"]], torch.device("cpu"), [fact["subject"]])
    pos = int(batch["positions"][0])
    seen = {}

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        seen["z"] = hidden[0, pos].detach().clone()

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                  position_ids=batch["position_ids"], use_cache=False)
    finally:
        handle.remove()
    z0 = seen["z"].numpy()
    z_star = z0 + np.random.default_rng(variant).normal(size=z0.shape).astype(np.float32) * np.linalg.norm(z0) / 4
    return {
        "prompt": fact["prompt"], "answer": fact["answer"], "donor_layer": None, "echo_layer": 2,
        "recipient_layer": layer, "variant": variant, "template": "Say {answer}.", "accuracy": 1.0,
        "delta": np.zeros_like(z_star),
        "by_answer": {st.normalize_text(fact["answer"]): {"keys": {"2": z_star}}},
        "subject": fact["subject"],
    }


class _Tok(WordTokenizer):
    def save_pretrained(self, folder):
        Path(folder).mkdir(parents=True, exist_ok=True)


def _state(model) -> str:
    parts = [float(layer.mlp.down_proj.weight.detach().double().sum()) for layer in model.model.layers]
    memory = st._NEURON_MEMORY.get(model)
    if memory is not None:
        for index in sorted(memory.neurons):
            for item in memory.neurons[index]:
                parts.append(float(item["down"].double().sum()))
    return repr([round(p, 6) for p in parts])


class StackedBakeTest(unittest.TestCase):
    """The same keeps, skips and final weights with the speedups as without them."""

    def _bake(self, speedups: bool, seed: int):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        facts_path = root / "facts.json"
        facts_path.write_text(json.dumps(BAKE_FACTS), encoding="utf-8")
        run_dir = root / "run"
        run_dir.mkdir()
        model, tok = _model_with_constant_dim(), _Tok()
        base = _state(model)
        rng = np.random.default_rng(seed)
        base_hits = {f["prompt"] for f in BAKE_FACTS if rng.random() < 0.5}
        targets = [f for f in BAKE_FACTS if f["prompt"] not in base_hits][:6]
        windows = [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(8)]
        args = st.parse_args(
            ["--facts", str(facts_path), "--prompts", str(facts_path), "--recipient", "tiny",
             "--device", "cpu", "--weight-update", "preserved", "--skip-loss-pct", "6",
             "--batch-size", "4"]
        )
        args.run_dir = run_dir
        args.resume = None
        attempts = [
            [_bake_hit(model, tok, f, v, layer) for v, layer in ((0, 0), (1, 0), (2, 1), (3, 1))]
            for f in targets
        ]
        pairs = [({"prompt": f["prompt"], "subject": f["subject"], "answer": f["answer"]},
                  {"answer": f["answer"]}) for f in BAKE_FACTS]
        generated = {"prompts": 0}

        def fake_generate(m, _tok, prompts, _max_new, _batch, *a, **k):
            state = _state(m)
            out = []
            for p in prompts:
                if state == base:
                    out.append("yes" if p in base_hits else "no")
                    continue
                r = int(hashlib.sha256(f"{seed}|{p}|{state}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                if p in base_hits:
                    out.append("no" if r < 0.05 else "yes")
                else:
                    out.append("yes" if r < 0.35 else "no")
            generated["prompts"] += len(prompts)
            on_batch = k.get("on_batch")
            if on_batch is not None:
                on_batch(len(prompts), len(prompts))
            return out

        def fake_bake(m, _tok, _pairs, *, recipient_layer, write_prompts, alpha=1.0, keep_retry=False, **_kw):
            prompt = next(iter(write_prompts))
            weight = m.model.layers[recipient_layer].mlp.down_proj.weight
            g = torch.Generator().manual_seed(int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16))
            delta = torch.randn(weight.shape, generator=g, dtype=torch.float64) * 0.01
            base_w = weight.detach().to(torch.float64).clone()
            with torch.no_grad():
                weight.copy_((base_w + alpha * delta).to(weight.dtype))
            report = {"wrote": True, "n_keys": 1, "rejected": False}
            if keep_retry:
                report["update_retry"] = {"base": base_w, "delta": delta}
            return report

        def fake_reinstall(m, _tok, state, layer, alpha, _batch):
            weight = m.model.layers[layer].mlp.down_proj.weight
            with torch.no_grad():
                weight.copy_((state["base"] + alpha * state["delta"]).to(weight.dtype))
            return {"alpha": alpha, "rejected": False, "wrote": True}

        real_score = st.score_bake_try

        def old_score(*a, **k):
            k["target_gate"] = False
            k["risk"] = None
            return real_score(*a, **k)

        events = Events()
        patches = [
            mock.patch.object(st, "generate_texts", side_effect=fake_generate),
            mock.patch.object(st, "_judge_hit", side_effect=lambda text, _a, **_k: text == "yes"),
            mock.patch.object(st, "bake_echo_delta", side_effect=fake_bake),
            mock.patch.object(st, "_reinstall_preserved", side_effect=fake_reinstall),
            mock.patch.object(st, "load_ordinary_windows", return_value=windows),
            mock.patch("builtins.print"),
        ]
        if not speedups:
            patches.append(mock.patch.object(st, "score_bake_try", side_effect=old_score))
            patches.append(mock.patch.object(st, "_collateral_risk", return_value=None))
        else:
            risk = {f["prompt"]: float(rng.random()) for f in BAKE_FACTS}
            patches.append(mock.patch.object(st, "_collateral_risk", return_value=risk))
        for p in patches:
            p.start()
        try:
            baseline = st.score_full_fact_accuracy(model, tok, BAKE_FACTS, 12, 4, events, 1)
            st._stack_one_layer(
                args, events, model, tok, pairs, attempts, 0, BAKE_FACTS, 1,
                root / "save", len(attempts), set(), {}, set(), [], {},
                baseline["hits"], baseline["n"], 0,
            )
        finally:
            for p in reversed(patches):
                p.stop()
        outcome = [
            (f["prompt"], f.get("recipient_layer"), f.get("mechanism"), f["status"], f.get("hit"),
             f.get("skipped_rest"))
            for kind, f in events.items
            if kind == "write_step" and f["status"] in ("done", "unbaked", "solved")
        ]
        steps = [f for kind, f in events.items if kind == "bake_step"]
        return outcome, _state(model), generated["prompts"], steps

    def test_same_outcome_with_fewer_prompts(self):
        fewer = 0
        for seed in range(6):
            new, new_state, new_prompts, steps = self._bake(True, seed)
            old, old_state, old_prompts, _ = self._bake(False, seed)
            self.assertEqual(new, old, f"seed {seed}")
            self.assertEqual(new_state, old_state, f"seed {seed}")
            self.assertLessEqual(new_prompts, old_prompts)
            fewer += old_prompts - new_prompts
            self.assertTrue(steps)
            self.assertTrue(any(s["mechanism"] == "weight" and s["alpha"] is not None for s in steps))
            self.assertTrue(any(s.get("kept") for s in steps) or not any(o[3] == "done" for o in new))
        self.assertGreater(fewer, 0)


if __name__ == "__main__":
    unittest.main()
