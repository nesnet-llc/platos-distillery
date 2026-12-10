"""CPU checks for the run's edit file (edit_log.py) and apply_edits.py.

A real two-pass stacked bake on a tiny model (weight steps at α=1 and a
smaller α, a kept MLP neuron, a second pass on the widened checkpoint), then
the edits are replayed on the base model and must give the saved checkpoint
bit for bit.

Run: python -m unittest tests.test_edit_log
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

import apply_edits  # noqa: E402
import edit_log  # noqa: E402
import distill as st  # noqa: E402
from test_neuron_fallback import FACTS, LAYER, Events, _hit  # noqa: E402
from test_neuron_fallback import _model_with_constant_dim, _Tok, loose_leak  # noqa: E402


def _load(name, dtype, cache_dir=None):
    model = AutoModelForCausalLM.from_pretrained(str(name), dtype=dtype).eval()
    return model, _Tok()


class CompactFactorsTest(unittest.TestCase):
    def test_prefix_copies_and_held_keys_make_one_column(self):
        rng = np.random.default_rng(0)
        r = torch.tensor(rng.normal(size=(6, 1)))
        R = torch.cat([r, r, r, torch.zeros(6, 2)], dim=1)
        S = torch.tensor(rng.normal(size=(5, 9)))
        u, v = edit_log.compact_factors(R, S)
        self.assertEqual(tuple(u.shape), (6, 1))
        self.assertEqual(tuple(v.shape), (1, 9))
        torch.testing.assert_close(u @ v, R @ S, rtol=1e-12, atol=1e-12)

    def test_distinct_columns_stay(self):
        rng = np.random.default_rng(1)
        R = torch.tensor(rng.normal(size=(4, 3)))
        S = torch.tensor(rng.normal(size=(3, 7)))
        u, v = edit_log.compact_factors(R, S)
        self.assertEqual(u.shape[1], 3)
        torch.testing.assert_close(u @ v, R @ S, rtol=1e-12, atol=1e-12)

    def test_fixes_make_the_replay_exact(self):
        rng = np.random.default_rng(2)
        before = torch.tensor(rng.normal(size=(8, 12)), dtype=torch.float16)
        u = torch.tensor(rng.normal(size=(8, 1)))
        v = torch.tensor(rng.normal(size=(1, 12)))
        after = edit_log.replay_down_proj(before, u, v, 0.5).clone()
        after.view(-1)[[3, 17]] += 1  # the run rounded two elements differently
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            op = edit_log.record_down_proj(
                None, run_dir, layer=0, before=before, after=after,
                factors={"u": u, "v": v, "alpha": 0.5}, pass_index=1,
            )
            self.assertEqual(op["n_fixed"], 2)
            edits = edit_log.EditFile.read(run_dir)

            class _M:  # the smallest model shape apply_down_proj reads
                pass

            linear = torch.nn.Linear(12, 8, bias=False).half()
            with torch.no_grad():
                linear.weight.copy_(before)
            model = _M()
            model.model = _M()
            layer = _M()
            layer.mlp = _M()
            layer.mlp.down_proj = linear
            model.model.layers = [layer]
            edit_log.apply_down_proj(model, edits, edits.ops[0])
            self.assertTrue(torch.equal(linear.weight.detach(), after))


class ReplayTest(unittest.TestCase):
    dtype = torch.float16

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.facts_path = self.root / "facts.json"
        self.facts_path.write_text(json.dumps(FACTS), encoding="utf-8")
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.base = self.root / "base"
        base = _model_with_constant_dim().to(self.dtype)
        base.save_pretrained(self.base)
        rng = np.random.default_rng(0)
        self.windows = [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(8)]

    def tearDown(self):
        self.tmp.cleanup()

    def _args(self, *extra):
        args = st.parse_args(
            ["--facts", str(self.facts_path), "--prompts", str(self.facts_path), "--recipient", str(self.base),
             "--device", "cpu", "--skip-loss-pct", "0", "--cache-dir", str(self.root / "cache"), *extra]
        )
        args.run_dir = self.run_dir
        args.resume = None
        return args

    def _bake(self, args, model, tok, pass_index, rules, facts_idx, seed):
        """rules: prompt -> 'w1' (keep α=1), 'w2' (keep the second α), 'neuron'."""
        attempts = [[_hit(model, tok, FACTS[i], seed)] for i in facts_idx]
        pairs = [({"prompt": f["prompt"], "subject": f["subject"], "answer": f["answer"], "index": i},
                  {"answer": f["answer"]}) for i, f in enumerate(FACTS)]
        steps: dict[str, int] = {}

        def baseline(model, tok, facts, *a, **k):
            rows = [dict(f, index=i, generation="x", hit=False) for i, f in enumerate(facts)]
            return {"hits": 0, "n": len(facts), "accuracy": 0.0, "rows": rows}

        def score(model, tok, facts, before, target, *a, heading="", **k):
            rule = rules.get(target)
            if "MLP neuron" in heading:
                good = rule == "neuron"
            else:
                steps[target] = steps.get(target, 0) + 1
                good = (rule == "w1" and steps[target] == 1) or (rule == "w2" and steps[target] == 2)
            hits = before + (1 if good else -1)
            rows = [dict(f, index=i, generation="x", hit=good and f["prompt"] == target) for i, f in enumerate(facts)]
            return {"stopped": False, "hits": hits, "hits_at_most": hits, "scored": len(facts), "n": len(facts), "rows": rows}

        with mock.patch.object(st, "score_bake_try", side_effect=score), mock.patch.object(
            st, "score_full_fact_accuracy", side_effect=baseline
        ), mock.patch.object(st, "load_ordinary_windows", return_value=self.windows), loose_leak():
            st._stack_one_layer(
                args, Events(), model, tok, pairs, attempts, LAYER, FACTS, pass_index,
                self.run_dir / "save", len(attempts), set(), {}, set(), [], {}, 0, 3, 0,
            )

    def _two_passes(self, *extra, first="w2"):
        args = self._args(*extra)
        model, tok = _load(self.base, self.dtype)
        self._bake(args, model, tok, 1, {FACTS[0]["prompt"]: first, FACTS[1]["prompt"]: "neuron"}, [0, 1], 0)
        save1 = self.root / "save1"
        st._save_edited(model, tok, save1)
        st._record_edit(args, "pass_end", model=model, pass_index=1, saved_to=save1)
        model, tok = _load(save1, self.dtype)
        self._bake(args, model, tok, 2, {FACTS[2]["prompt"]: "w1"}, [2], 3)
        save2 = self.root / "save2"
        st._save_edited(model, tok, save2)
        st._record_edit(args, "pass_end", model=model, pass_index=2, saved_to=save2)
        return save2

    def _replay(self, out):
        edits = edit_log.EditFile.read(self.run_dir)
        with mock.patch.object(apply_edits, "load_for_replay", side_effect=_load):
            apply_edits.replay(edits, str(self.base), out, self.root / "cache")
        return edits

    def test_replay_gives_the_saved_checkpoint_bit_for_bit(self):
        save2 = self._two_passes()
        edits = edit_log.EditFile.read(self.run_dir)
        kinds = [(op["kind"], op["pass_index"]) for op in edits.ops]
        self.assertEqual(
            kinds,
            [("down_proj", 1), ("neuron", 1), ("pass_end", 1), ("down_proj", 2), ("pass_end", 2)],
        )
        first = edits.ops[0]
        self.assertEqual(first["alpha"], st.PRESERVED_ALPHAS[1])
        self.assertEqual(first["rank"], 1)
        self.assertEqual(edits.header["recipient"], str(self.base))
        # Pass 2 wrote into the matrix the pass-1 neuron widened.
        self.assertEqual(edits.ops[3]["shape"][1], 65)
        out = self.root / "replayed"
        self._replay(out)
        self.assertEqual(apply_edits.compare_checkpoints(out, save2), [])
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["intermediate_size"], 65)
        self.assertFalse((self.root / "replayed.pass1").exists())

    def test_classic_update_replays_too(self):
        if self.dtype != torch.float32:
            self.skipTest("the classic step is rejected in float16 on this tiny model")
        save2 = self._two_passes("--weight-update", "classic", first="w1")
        edits = edit_log.EditFile.read(self.run_dir)
        self.assertEqual([op["kind"] for op in edits.ops].count("down_proj"), 2)
        out = self.root / "replayed"
        self._replay(out)
        self.assertEqual(apply_edits.compare_checkpoints(out, save2), [])

    def test_a_different_base_is_refused(self):
        self._two_passes()
        other = _model_with_constant_dim()
        with torch.no_grad():
            other.model.layers[LAYER].mlp.down_proj.weight[0, 0] += 1.0
        other.to(self.dtype).save_pretrained(self.base)
        with self.assertRaisesRegex(RuntimeError, "not the matrix this edit was made on"):
            self._replay(self.root / "replayed")

    def test_resume_drops_steps_the_cursor_did_not_keep(self):
        args = self._args()
        model, tok = _load(self.base, self.dtype)
        self._bake(args, model, tok, 1, {FACTS[0]["prompt"]: "w1", FACTS[1]["prompt"]: "w1"}, [0, 1], 0)
        plan = st._read_bake_plan(self.run_dir)
        edits = edit_log.EditFile.read(self.run_dir)
        self.assertEqual([op["fact_index"] for op in edits.ops], [0, 1])
        dropped = edit_log.prune_to_cursor(self.run_dir, plan["plan_id"], {(0, 0)})
        self.assertEqual(dropped, 1)
        edits = edit_log.EditFile.read(self.run_dir)
        self.assertEqual([op["fact_index"] for op in edits.ops], [0])
        self.assertEqual(len(edits.tensors), 2)

    def test_a_new_plan_clears_its_pass(self):
        args = self._args()
        model, tok = _load(self.base, self.dtype)
        self._bake(args, model, tok, 1, {FACTS[0]["prompt"]: "w1"}, [0], 0)
        self.assertEqual(len(edit_log.EditFile.read(self.run_dir).ops), 1)
        model, tok = _load(self.base, self.dtype)
        self._bake(args, model, tok, 1, {}, [0], 0)
        self.assertEqual(edit_log.EditFile.read(self.run_dir).ops, [])

    def test_list_and_cli(self):
        save2 = self._two_passes()
        out = self.root / "cli"
        with mock.patch.object(apply_edits, "load_for_replay", side_effect=_load):
            apply_edits.main([str(self.run_dir), "--out", str(out), "--check", str(save2)])
        lines = edit_log.summary_lines(edit_log.EditFile.read(self.run_dir))
        self.assertIn("pass 1: 1 weight step(s), 1 neuron(s); saved", lines)

    def test_compact_json_replays_bit_for_bit(self):
        save2 = self._two_passes()
        text = edit_log.compact_json(edit_log.EditFile.read(self.run_dir))
        data = json.loads(text)
        self.assertEqual(data["base"], str(self.base))
        kinds = [e if e == "pass" else e[0].rsplit(".", 1)[-1] if "neuron" in e[0] else "weight" for e in data["edits"]]
        self.assertEqual(kinds, ["weight", "neuron", "pass", "weight"])
        first = data["edits"][0]
        self.assertEqual(len(first), 5)
        self.assertTrue(first[0].endswith(".mlp.down_proj.weight"))
        self.assertEqual(first[1], st.PRESERVED_ALPHAS[1])
        path = self.root / "edits.json"
        path.write_text(text, encoding="utf-8")
        out = self.root / "from-json"
        with mock.patch.object(apply_edits, "load_for_replay", side_effect=_load):
            apply_edits.main([str(path), "--out", str(out), "--check", str(save2)])
        self.assertEqual(apply_edits.compare_checkpoints(out, save2), [])
        exported = self.root / "cli.json"
        apply_edits.main([str(self.run_dir), "--json", str(exported)])
        self.assertEqual(exported.read_text(encoding="utf-8"), text)


class ReplayFloat32Test(ReplayTest):
    dtype = torch.float32


if __name__ == "__main__":
    unittest.main()
