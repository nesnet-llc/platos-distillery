"""CPU checks for --key-prefixes. Run: python -m unittest discover tests"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import distill as st  # noqa: E402
import viz_server  # noqa: E402
from test_echo_pool import WordTokenizer, tiny_model  # noqa: E402

class ArgsTest(unittest.TestCase):
    def test_defaults_unchanged(self):
        args = st.parse_args([])
        self.assertEqual(args.key_prefixes, 0)
        self.assertEqual(st.key_prefix_texts(args), [])

    def test_flags(self):
        args = st.parse_args(["--key-prefixes", "10"])
        self.assertEqual(len(st.key_prefix_texts(args)), 10)
        with self.assertRaises(SystemExit):
            st.parse_args(["--key-prefixes", "7"])

    def test_resume_stamp_agrees(self):
        args = st.parse_args(["--key-prefixes", "5"])
        with mock.patch.object(st, "_sha256_file", lambda p: "x"):
            plan = st._invocation_stamp(args)
            st._check_resume_plan(plan, args, Path("run"))
            off = st.parse_args([])
            with self.assertRaises(RuntimeError) as err:
                st._check_resume_plan(plan, off, Path("run"))
        self.assertIn("key prefixes", str(err.exception))

    def test_old_plan_counts_as_bare_key(self):
        args = st.parse_args([])
        with mock.patch.object(st, "_sha256_file", lambda p: "x"):
            plan = st._invocation_stamp(args)
        plan.pop("key_prefixes")
        with mock.patch.object(st, "_sha256_file", lambda p: "x"):
            st._check_resume_plan(plan, args, Path("run"))


def _identity_cov(model, tokenizer, layer, cache_dir):
    d = model.model.layers[layer].mlp.down_proj.weight.shape[1]
    return (torch.ones(d, dtype=torch.float64), torch.eye(d, dtype=torch.float64)), 0


class PrefixKeyBakeTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.tok = WordTokenizer()
        self.layer = 1
        self.prompt = "H stands for the element"
        self.query = {"prompt": self.prompt, "subject": "H", "answer": "hydrogen", "known": False}
        rng = np.random.default_rng(1)
        z0 = st.capture_layer_at_subject(
            self.model, self.tok, [self.prompt], ["H"], self.layer, 4
        )[0]
        self.z_star = (z0 + rng.normal(size=z0.shape)).astype(np.float32)

    def _bake(self, prefixes):
        with mock.patch.object(st, "layer_key_covariance", _identity_cov):
            return st.bake_echo_delta(
                self.model,
                self.tok,
                [(self.query, self.query)],
                donor_layer=None,
                echo_layer=None,
                recipient_layer=self.layer,
                max_new_tokens=4,
                batch_size=4,
                cache_dir=Path("."),
                save_dir=Path("."),
                events=st.EventSink(None),
                write_prompts={self.prompt},
                z_by_prompt={self.prompt: self.z_star},
                save=False,
                score=False,
                key_prefixes=prefixes,
            )

    def test_bare_key_hits_z_star(self):
        report = self._bake(None)
        self.assertTrue(report["wrote"])
        self.assertEqual(report["n_key_contexts"], 1)
        z = st.capture_layer_at_subject(self.model, self.tok, [self.prompt], ["H"], self.layer, 4)
        np.testing.assert_allclose(z[0], self.z_star, rtol=1e-3, atol=1e-3)

    def test_averaged_key_is_written_with_the_bare_change(self):
        prefixes = list(st.KEY_PREFIXES[:5])
        W = self.model.model.layers[self.layer].mlp.down_proj.weight.detach().clone()
        h, k = st.capture_subject_mlp(self.model, self.tok, [self.prompt], ["H"], self.layer, 4)
        ctx = [st.prefixed_prompt(p, self.prompt) for p in prefixes]
        _hc, kc = st.capture_subject_mlp(self.model, self.tok, ctx, ["H"] * 5, self.layer, 4)
        k_avg = (k[0] + kc.sum(axis=0)) / 6
        report = self._bake(prefixes)
        self.assertTrue(report["wrote"])
        self.assertEqual(report["n_key_contexts"], 6)
        self.assertLess(report["key_context_cos"], 1.0)
        W_new = self.model.model.layers[self.layer].mlp.down_proj.weight.detach()
        # The averaged key moves by exactly what the bare key needed.
        want = self.z_star - h[0] - (W @ torch.as_tensor(k[0])).numpy()
        got = ((W_new - W) @ torch.as_tensor(k_avg, dtype=torch.float32)).numpy()
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3)
        # The bare prompt lands where the solve predicts, which is not z* exactly.
        z = st.capture_layer_at_subject(self.model, self.tok, [self.prompt], ["H"], self.layer, 4)
        self.assertGreater(report["bare_target_rel_error"], 0.0)
        pred = st.predicted_block_output(h, k, W_new, None)
        np.testing.assert_allclose(z, pred, rtol=1e-3, atol=1e-3)


class VizServerTest(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(viz_server.KEY_PREFIX_CHOICES, st.KEY_PREFIX_CHOICES)
        opts = viz_server.run_options()["defaults"]
        self.assertEqual(opts["key_prefixes"], 0)


if __name__ == "__main__":
    unittest.main()
