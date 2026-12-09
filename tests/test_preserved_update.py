"""CPU checks for the preserved weight update. Run: python -m unittest discover tests"""

from __future__ import annotations

import argparse
import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402
import viz_server  # noqa: E402


def _identity_pair(width: int):
    return torch.ones(width, dtype=torch.float64), torch.eye(width, dtype=torch.float64)


class PreservedSolveTest(unittest.TestCase):
    def test_free_bare_key_steps_toward_its_target(self):
        width = 4
        k = np.zeros((1, width), dtype=np.float64)
        k[0, 0] = 1.0
        residual = np.array([[3.0, -1.0, 2.0]], dtype=np.float64)
        weight = torch.zeros(3, width, dtype=torch.float64)
        delta, info = st.preserved_weight_update(
            weight,
            k,
            residual,
            np.array([st.PRESERVED_BARE_RIDGE]),
            _identity_pair(width),
        )
        achieved = info["achieved"].numpy()
        np.testing.assert_allclose(achieved, residual / 1.05, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose((delta @ torch.tensor(k.T)).T, achieved, rtol=1e-6, atol=1e-6)

    def test_parallel_kept_key_holds_and_shrinks_the_bare_step(self):
        width = 4
        k = np.zeros((2, width), dtype=np.float64)
        k[:, 0] = 1.0
        residual = np.zeros((2, 3), dtype=np.float64)
        residual[0] = np.array([4.0, -2.0, 1.0])
        weight = torch.zeros(3, width, dtype=torch.float64)
        free, _free_info = st.preserved_weight_update(
            weight,
            k[:1],
            residual[:1],
            np.array([st.PRESERVED_BARE_RIDGE]),
            _identity_pair(width),
        )
        held, _held_info = st.preserved_weight_update(
            weight,
            k,
            residual,
            np.array([st.PRESERVED_BARE_RIDGE, st.PRESERVED_KEPT_RIDGE]),
            _identity_pair(width),
        )
        bare = (held @ torch.tensor(k[0])).numpy()
        kept = (held @ torch.tensor(k[1])).numpy()
        free_step = (free @ torch.tensor(k[0])).numpy()
        self.assertLess(np.linalg.norm(bare), 0.5 * np.linalg.norm(free_step))
        self.assertLess(np.linalg.norm(kept), 0.1 * np.linalg.norm(residual[0]))

    def test_alpha_scales_the_step(self):
        width = 4
        k = np.eye(width, dtype=np.float64)[:2]
        residual = np.array([[1.0, 0.5, -0.25], [0.0, 2.0, 1.0]], dtype=np.float64)
        ridges = np.array([st.PRESERVED_BARE_RIDGE, st.PRESERVED_PREFIX_RIDGE])
        weight = torch.zeros(3, width, dtype=torch.float64)
        pair = _identity_pair(width)
        full, _info = st.preserved_weight_update(weight, k, residual, ridges, pair)
        quarter, _info = st.preserved_weight_update(weight, k, 0.25 * residual, ridges, pair)
        np.testing.assert_allclose(quarter.numpy(), 0.25 * full.numpy(), rtol=1e-6, atol=1e-6)

    def test_classic_least_squares_still_hits_exactly(self):
        width = 4
        keys = np.eye(width, dtype=np.float32)[:2]
        values = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, -1.0]], dtype=np.float32)
        weight = torch.zeros(3, width, dtype=torch.float32)
        new_w, rel, dropped = st.memit_least_squares(
            weight, None, keys, values, _identity_pair(width)
        )
        self.assertLess(rel, 1e-8)
        self.assertEqual(dropped, [])
        got = (new_w @ torch.tensor(keys.T, dtype=torch.float64)).T.numpy()
        np.testing.assert_allclose(got, values, rtol=1e-6, atol=1e-6)

    def test_preserved_floor_does_not_change_the_cached_pair(self):
        evals = torch.tensor([1.0, 1e-8], dtype=torch.float64)
        original = evals.clone()
        floored = st.preserved_eigenvalues(evals)
        torch.testing.assert_close(evals, original)
        self.assertGreater(float(floored[1]), float(original[1]))
        self.assertAlmostEqual(float(floored[1]), 0.05 * float(original.mean()), places=6)


class PreservedResumeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.facts = root / "facts.json"
        self.prompts = root / "prompts.json"
        self.facts.write_text("[]", encoding="utf-8")
        self.prompts.write_text("[]", encoding="utf-8")
        self.run_dir = root

    def tearDown(self):
        self.tmp.cleanup()

    def _args(self, **extra):
        base = dict(
            facts=self.facts,
            prompts=self.prompts,
            recipient="library/weights/SmolLM2-1.7B",
            echo_layers=[5, 7, 9],
            recipient_layers=[5, 7, 9],
            protocol="correct",
            seed=0,
        )
        return argparse.Namespace(**{**base, **extra})

    def test_missing_choice_resumes_as_classic(self):
        recorded = self._args()
        self.assertEqual(st._weight_update_mode(recorded), "classic")
        plan = st._invocation_stamp(recorded)
        self.assertEqual(plan["weight_update"], "classic")
        plan.pop("weight_update")
        st._check_resume_plan(plan, self._args(weight_update="classic"), self.run_dir)
        with self.assertRaisesRegex(RuntimeError, "weight update"):
            st._check_resume_plan(plan, self._args(weight_update="preserved"), self.run_dir)

    def test_preserved_plan_refuses_a_classic_resume(self):
        plan = st._invocation_stamp(self._args(weight_update="preserved"))
        st._check_resume_plan(plan, self._args(weight_update="preserved"), self.run_dir)
        with self.assertRaisesRegex(RuntimeError, "weight update"):
            st._check_resume_plan(plan, self._args(weight_update="classic"), self.run_dir)

    def test_cli_default_is_preserved_and_bake_default_stays_classic(self):
        self.assertEqual(st.parse_args([]).weight_update, "preserved")
        default = inspect.signature(st.bake_echo_delta).parameters["weight_update"].default
        self.assertEqual(default, "classic")
        self.assertEqual(st.PRESERVED_ALPHAS, (1.0, 0.75, 0.5, 0.25, 0.125))

    def test_a_miss_that_raises_the_file_does_not_stay(self):
        self.assertTrue(st._bake_step_stays(False, 1, True))
        self.assertFalse(st._bake_step_stays(False, 1, False))
        self.assertFalse(st._bake_step_stays(False, 0, True))
        self.assertFalse(st._bake_step_stays(False, -1, True))
        self.assertFalse(st._bake_step_stays(True, 1, True))


class PreservedDialogTest(unittest.TestCase):
    def test_dialog_default_is_preserved(self):
        page = Path(__file__).resolve().parent.parent.joinpath("index.html").read_text(encoding="utf-8")
        self.assertIn('id="runWeightUpdate"', page)
        self.assertIn('<option value="preserved" selected>Preserved</option>', page)
        self.assertIn('<option value="classic">Current</option>', page)
        self.assertEqual(viz_server.run_options()["defaults"]["weight_update"], "preserved")

    def test_server_rejects_an_unknown_mode(self):
        code, body = viz_server.start_run({"weight_update": "shrunk"})
        self.assertEqual(code, 400)
        self.assertIn("weight update", body["error"].lower())

    def test_resume_without_a_choice_is_classic(self):
        self.assertEqual(viz_server.choose_weight_update({}), "preserved")
        self.assertEqual(viz_server.choose_weight_update({"resume": "runs/old"}), "classic")
        self.assertEqual(
            viz_server.choose_weight_update({"resume": "runs/old", "weight_update": "preserved"}),
            "preserved",
        )


if __name__ == "__main__":
    unittest.main()
