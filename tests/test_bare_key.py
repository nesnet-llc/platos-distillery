"""The bake key is the bare prompt's subject key (bake key prefixes were removed).

Run: python -m unittest discover tests"""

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
from test_echo_pool import WordTokenizer, tiny_model  # noqa: E402


class ArgsTest(unittest.TestCase):
    def test_no_key_prefix_flag(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            st.parse_args(["--key-prefixes", "10"])

    def test_plan_with_prefixes_does_not_resume(self):
        args = st.parse_args([])
        with mock.patch.object(st, "_sha256_file", lambda p: "x"):
            plan = st._invocation_stamp(args)
            self.assertEqual(plan["key_prefixes"], 0)
            st._check_resume_plan(plan, args, Path("run"))
            plan["key_prefixes"] = 10
            with self.assertRaises(RuntimeError) as err:
                st._check_resume_plan(plan, args, Path("run"))
        self.assertIn("key prefixes", str(err.exception))

    def test_old_plan_counts_as_bare_key(self):
        args = st.parse_args([])
        with mock.patch.object(st, "_sha256_file", lambda p: "x"):
            plan = st._invocation_stamp(args)
            plan.pop("key_prefixes")
            st._check_resume_plan(plan, args, Path("run"))


def _identity_cov(model, tokenizer, layer, cache_dir):
    d = model.model.layers[layer].mlp.down_proj.weight.shape[1]
    return (torch.ones(d, dtype=torch.float64), torch.eye(d, dtype=torch.float64)), 0


class BareKeyBakeTest(unittest.TestCase):
    def test_bare_key_hits_z_star(self):
        model, tok, layer = tiny_model(), WordTokenizer(), 1
        prompt = "H stands for the element"
        query = {"prompt": prompt, "subject": "H", "answer": "hydrogen", "known": False}
        z0 = st.capture_layer_at_subject(model, tok, [prompt], ["H"], layer, 4)[0]
        z_star = (z0 + np.random.default_rng(1).normal(size=z0.shape)).astype(np.float32)
        with mock.patch.object(st, "layer_key_covariance", _identity_cov):
            report = st.bake_echo_delta(
                model, tok, [(query, query)], donor_layer=None, echo_layer=None,
                recipient_layer=layer, max_new_tokens=4, batch_size=4, cache_dir=Path("."),
                save_dir=Path("."), events=st.EventSink(None), write_prompts={prompt},
                z_by_prompt={prompt: z_star}, save=False, score=False,
            )
        self.assertTrue(report["wrote"])
        self.assertEqual(report["n_key_contexts"], 1)
        z = st.capture_layer_at_subject(model, tok, [prompt], ["H"], layer, 4)
        np.testing.assert_allclose(z[0], z_star, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
