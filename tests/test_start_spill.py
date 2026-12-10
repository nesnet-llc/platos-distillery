"""CPU checks for the start-spill readout and the bake covariance (prompt starts were removed).

Run: python -m unittest discover tests"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import distill as st  # noqa: E402
import viz_server  # noqa: E402
from test_echo_pool import WordTokenizer  # noqa: E402


class BosWordTokenizer(WordTokenizer):
    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        out = super().__call__(text, add_special_tokens, return_offsets_mapping)
        if add_special_tokens:
            out["input_ids"] = [99] + out["input_ids"]
            if return_offsets_mapping:
                out["offset_mapping"] = [(0, 0)] + out["offset_mapping"]
        return out


def _model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=100,
        hidden_size=16,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return LlamaForCausalLM(config).eval()


def _windows(n: int = 40):
    rng = np.random.default_rng(0)
    return [[int(t) for t in rng.integers(1, 99, size=st.ORDINARY_SEQ_LEN)] for _ in range(n)]


def _cov_matrix(eigenpair):
    evals, evecs = eigenpair
    return evecs @ torch.diag(evals) @ evecs.T


class SpecialPrefixTest(unittest.TestCase):
    def test_special_prefix(self):
        self.assertEqual(st.special_prefix_ids(WordTokenizer()), [])
        self.assertEqual(st.special_prefix_ids(BosWordTokenizer()), [99])


class CovarianceTest(unittest.TestCase):
    def test_wikitext_covariance_only_and_cached(self):
        model, tok, windows = _model(), WordTokenizer(), _windows()
        st._LAYER_COV.pop(model, None)
        with mock.patch.object(st, "load_ordinary_windows", lambda *a, **k: windows), \
                mock.patch.object(st, "_COV_DISK", {"on": False}):
            pair, n = st.layer_key_covariance(model, tok, 1, Path("."))
            again, _ = st.layer_key_covariance(model, tok, 1, Path("."))
        self.assertIs(pair, again)
        self.assertEqual(n, len(windows) * st.ORDINARY_SEQ_LEN)
        expected = st.estimate_key_covariance(model, tok, 1, windows, 4)
        got = _cov_matrix(pair)
        # The eigenvalues are floored, so compare only the largest directions.
        scale = float(expected.abs().max())
        self.assertLess(float((got - expected).abs().max()) / scale, 0.05)


class FirstTokenKeysTest(unittest.TestCase):
    def test_first_token_key_matches_the_prompt_key(self):
        model = _model()
        tok = BosWordTokenizer()
        prompts = ["C stands for the element", "C is the chemical element", "H stands for the element"]
        firsts, keys = st.first_token_keys(model, tok, prompts, 1, 8)
        self.assertEqual(len(firsts), 2)
        _h, k_prompt = st.capture_subject_mlp(model, tok, prompts[:1], ["C"], 1, 8)
        np.testing.assert_allclose(keys[0], k_prompt[0], rtol=1e-4, atol=1e-5)


class StartSpillTest(unittest.TestCase):
    def test_ratios(self):
        delta = torch.zeros(2, 3, dtype=torch.float64)
        delta[0, 0] = 2.0
        own = np.array([[1.0, 0.0, 0.0]])
        others = np.array([[1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        spill = st.start_spill(delta, own, others)
        self.assertAlmostEqual(spill["median"], 0.25)
        self.assertEqual(spill["over_cutoff"], 2)
        self.assertEqual(spill["n"], 4)

    def test_nothing_to_measure(self):
        delta = torch.zeros(2, 3, dtype=torch.float64)
        self.assertIsNone(st.start_spill(delta, np.ones((1, 3)), np.ones((2, 3))))
        self.assertIsNone(st.start_spill(delta, np.ones((1, 3)), None))


class PromptStartsRemovedTest(unittest.TestCase):
    def test_no_flag(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            st.parse_args(["--start-weight", "0.5"])

    def test_plan_with_prompt_starts_does_not_resume(self):
        args = st.parse_args([])
        with mock.patch.object(st, "_sha256_file", lambda _path: "x"):
            plan = dict(st._invocation_stamp(args))
            self.assertEqual(plan["start_weight"], 0.0)
            st._check_resume_plan(plan, args, Path("run"))
            plan["start_weight"] = None  # a plan from before the setting existed
            st._check_resume_plan(plan, args, Path("run"))
            plan["start_weight"] = 0.5
            with self.assertRaisesRegex(RuntimeError, "prompt-start weight"):
                st._check_resume_plan(plan, args, Path("run"))


class RunServerTest(unittest.TestCase):
    def _start(self, **extra):
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        facts_dir = tmp / "facts"
        prompts_dir = tmp / "prompts"
        facts_dir.mkdir()
        prompts_dir.mkdir()
        (facts_dir / "f.json").write_text("[]", encoding="utf-8")
        (prompts_dir / "p.json").write_text("[]", encoding="utf-8")
        launched = {}

        class FakeProc:
            pid = 1

            def poll(self):
                return None

        def fake_popen(command, **kwargs):
            launched["command"] = command
            launched["settings"] = kwargs["env"]["PLATO_RUN_SETTINGS"]
            return FakeProc()

        payload = {
            "facts": "f.json",
            "prompts": "p.json",
            "donor": "none",
            "recipient": "r",
            "passes": 1,
            "echo_layers": [1],
            "recipient_layers": [0],
            **extra,
        }
        with mock.patch.multiple(
            viz_server,
            FACTS_DIR=facts_dir,
            PROMPTS_DIR=prompts_dir,
            RESULTS_DIR=tmp / "results",
            list_facts=lambda: [{"id": "f.json"}],
            list_prompts=lambda: [{"id": "p.json"}],
            list_weights=lambda: [{"id": "r"}],
            model_n_layers=lambda _m: 4,
            _run_pids=lambda: [],
            _benchmark_pids=lambda: [],
            # Both would otherwise run PowerShell through the patched Popen.
            _fact_test_pids=lambda: [],
            open_run_console=lambda: None,
            _save_watch=lambda *a, **k: None,
            _run_proc=None,
        ), mock.patch.object(viz_server.subprocess, "Popen", fake_popen), mock.patch.object(
            viz_server.threading, "Thread"
        ):
            code, body = viz_server.start_run(payload)
        return code, body, launched

    def test_run_starts_without_a_start_weight(self):
        code, _body, launched = self._start()
        self.assertEqual(code, 200)
        self.assertNotIn("--start-weight", launched["command"])
        self.assertNotIn("start_weight", launched["settings"])

    def test_form_has_no_prompt_starts(self):
        self.assertNotIn("start_weight", viz_server.run_options()["defaults"])
        html = (Path(__file__).resolve().parent.parent / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("StartWeight", html)

if __name__ == "__main__":
    unittest.main()
