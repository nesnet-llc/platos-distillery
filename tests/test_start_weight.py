"""CPU checks for --start-weight and the start-spill readout. Run: python -m unittest discover tests"""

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


class StartWindowsTest(unittest.TestCase):
    def test_chunks_cover_each_window_behind_the_special_tokens(self):
        window = list(range(1, 17))
        plain = st.start_windows(WordTokenizer(), [window], length=8)
        self.assertEqual(plain, [list(range(1, 9)), list(range(9, 17))])
        bos = st.start_windows(BosWordTokenizer(), [window], length=8)
        self.assertEqual(bos[0], [99] + list(range(1, 9)))
        self.assertEqual(len(bos), 2)

    def test_special_prefix(self):
        self.assertEqual(st.special_prefix_ids(WordTokenizer()), [])
        self.assertEqual(st.special_prefix_ids(BosWordTokenizer()), [99])


class StartCovarianceTest(unittest.TestCase):
    def setUp(self):
        self.model = _model()
        self.tok = WordTokenizer()
        self.windows = _windows()
        patcher = mock.patch.object(st, "load_ordinary_windows", lambda *a, **k: self.windows)
        patcher.start()
        self.addCleanup(patcher.stop)
        st._LAYER_COV.pop(self.model, None)

    def test_zero_weight_matches_the_wikitext_covariance(self):
        pair, n = st.layer_key_covariance(self.model, self.tok, 1, Path("."))
        again, _ = st.layer_key_covariance(self.model, self.tok, 1, Path("."), 0.0)
        self.assertIs(pair, again)
        self.assertEqual(n, len(self.windows) * st.ORDINARY_SEQ_LEN)

    def test_mix_is_the_weighted_sum_of_both_covariances(self):
        w = 0.5
        mixed, n = st.layer_key_covariance(self.model, self.tok, 1, Path("."), w)
        ordinary = st.estimate_key_covariance(self.model, self.tok, 1, self.windows, 4)
        starts = st.estimate_key_covariance(
            self.model, self.tok, 1, st.start_windows(self.tok, self.windows), 64
        )
        expected = (1 - w) * ordinary + w * starts
        got = _cov_matrix(mixed)
        scale = float(expected.abs().max())
        self.assertLess(float((got - expected).abs().max()) / scale, 1e-6)
        self.assertEqual(n, 2 * len(self.windows) * st.ORDINARY_SEQ_LEN)
        # Cached per weight, separately from the plain covariance.
        plain, _ = st.layer_key_covariance(self.model, self.tok, 1, Path("."))
        self.assertIsNot(plain, mixed)
        self.assertIs(st.layer_key_covariance(self.model, self.tok, 1, Path("."), w)[0], mixed)

    def test_weight_out_of_range_is_refused(self):
        with self.assertRaises(ValueError):
            st.layer_key_covariance(self.model, self.tok, 1, Path("."), 1.0)

    def test_start_keys_spill_less_onto_other_first_tokens(self):
        prompts = [f"w{i} stands for the thing" for i in range(60)]
        firsts, keys = st.first_token_keys(self.model, self.tok, prompts, 1, 16)
        self.assertEqual(len(firsts), len(set(firsts)))
        k = keys[:1]
        W = self.model.model.layers[1].mlp.down_proj.weight
        rng = np.random.default_rng(1)
        v = k @ W.detach().numpy().T + rng.normal(size=(1, W.shape[0]))
        spills = []
        for w in (0.0, 0.5):
            pair, _ = st.layer_key_covariance(self.model, self.tok, 1, Path("."), w)
            new_w, _rel, _dropped = st.memit_least_squares(W, None, k, v, pair)
            spill = st.start_spill(new_w - W.detach().double(), k, keys[1:])
            spills.append(spill["median"])
        self.assertLess(spills[1], spills[0])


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


class StartWeightArgsTest(unittest.TestCase):
    def test_default_and_choices(self):
        self.assertEqual(st._start_weight(st.parse_args([])), 0.0)
        self.assertEqual(st._start_weight(st.parse_args(["--start-weight", "0.5"])), 0.5)
        with self.assertRaises(SystemExit):
            st.parse_args(["--start-weight", "0.3"])

    def test_resume_refuses_a_different_start_weight(self):
        args = st.parse_args(["--start-weight", "0.5"])
        with mock.patch.object(st, "_sha256_file", lambda _path: "x"):
            plan = dict(st._invocation_stamp(args))
            self.assertEqual(plan["start_weight"], 0.5)
            st._check_resume_plan(plan, args, Path("run"))
            plan["start_weight"] = None
            with self.assertRaisesRegex(RuntimeError, "prompt-start weight"):
                st._check_resume_plan(plan, args, Path("run"))
            st._check_resume_plan(plan, st.parse_args([]), Path("run"))


class StartWeightServerTest(unittest.TestCase):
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
            _fact_test_pids=lambda: [],
            _save_watch=lambda *a, **k: None,
            _run_proc=None,
        ), mock.patch.object(viz_server.subprocess, "Popen", fake_popen), mock.patch.object(
            viz_server.threading, "Thread"
        ):
            code, body = viz_server.start_run(payload)
        return code, body, launched

    def test_off_adds_no_flag(self):
        code, _body, launched = self._start()
        self.assertEqual(code, 200)
        self.assertNotIn("--start-weight", launched["command"])

    def test_half_is_passed_and_saved(self):
        code, _body, launched = self._start(start_weight=0.5)
        self.assertEqual(code, 200)
        i = launched["command"].index("--start-weight")
        self.assertEqual(launched["command"][i + 1], "0.5")
        self.assertIn('"start_weight": 0.5', launched["settings"])

    def test_unknown_weight_is_refused(self):
        code, body, _launched = self._start(start_weight=0.3)
        self.assertEqual(code, 400)
        self.assertIn("prompt starts", body["error"])

    def test_form_has_the_field_and_default(self):
        self.assertEqual(viz_server.run_options()["defaults"]["start_weight"], 0)
        html = (Path(__file__).resolve().parent.parent / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="runStartWeight"', html)
        self.assertIn('start_weight: Number(el("runStartWeight").value)', html)


if __name__ == "__main__":
    unittest.main()
