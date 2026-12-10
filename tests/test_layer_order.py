"""CPU checks for --layer-order (bottom up or top down). Run: python -m unittest discover tests"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import distill as st  # noqa: E402
import viz_server  # noqa: E402
import test_start_spill  # noqa: E402


def _hit(layer: int, accuracy: float, echo: int = 1) -> dict:
    return {
        "prompt": "p",
        "recipient_layer": layer,
        "echo_layer": echo,
        "variant": 0,
        "donor_layer": None,
        "accuracy": accuracy,
        "template": "t",
    }


class OrderTest(unittest.TestCase):
    def setUp(self):
        self.winning = _hit(3, 0.9)
        self.hits = [_hit(0, 0.5), _hit(6, 0.4), _hit(6, 0.8, echo=2), _hit(3, 0.9)]

    def _layers(self, down):
        cells = st._ordered_fact_attempts(self.winning, self.hits, down)
        return [(c["recipient_layer"], c["accuracy"]) for c in cells]

    def test_bottom_up_is_the_default(self):
        self.assertEqual(st._ordered_fact_attempts(self.winning, self.hits), st._ordered_fact_attempts(self.winning, self.hits, False))
        self.assertEqual(self._layers(False), [(0, 0.5), (3, 0.9), (6, 0.8), (6, 0.4)])

    def test_top_down_starts_at_the_highest_layer(self):
        self.assertEqual(self._layers(True), [(6, 0.8), (6, 0.4), (3, 0.9), (0, 0.5)])


class ArgsTest(unittest.TestCase):
    def test_default_and_choices(self):
        self.assertEqual(st._layer_order(st.parse_args([])), "up")
        self.assertEqual(st._layer_order(st.parse_args(["--layer-order", "down"])), "down")
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            st.parse_args(["--layer-order", "sideways"])

    def test_resume(self):
        with mock.patch.object(st, "_sha256_file", lambda _path: "x"):
            down = st.parse_args(["--layer-order", "down"])
            plan = dict(st._invocation_stamp(down))
            self.assertEqual(plan["layer_order"], "down")
            # Not given on resume: keep the run's own order.
            args = st.parse_args([])
            st._check_resume_plan(plan, args, Path("run"))
            self.assertEqual(st._layer_order(args), "down")
            # Given and different: refused.
            with self.assertRaisesRegex(RuntimeError, "layer order"):
                st._check_resume_plan(plan, st.parse_args(["--layer-order", "up"]), Path("run"))
            # A plan from before the setting went up.
            plan["layer_order"] = None
            st._check_resume_plan(plan, st.parse_args(["--layer-order", "up"]), Path("run"))


class ServerTest(test_start_spill.RunServerTest):
    def test_run_starts_without_a_start_weight(self):  # covered in test_start_spill
        pass

    def test_form_has_no_prompt_starts(self):  # covered in test_start_spill
        pass

    def test_default_is_bottom_up(self):
        code, _body, launched = self._start()
        self.assertEqual(code, 200)
        i = launched["command"].index("--layer-order")
        self.assertEqual(launched["command"][i + 1], "up")
        self.assertIn('"layer_order": "up"', launched["settings"])

    def test_top_down_is_passed_and_saved(self):
        code, _body, launched = self._start(layer_order="down")
        self.assertEqual(code, 200)
        i = launched["command"].index("--layer-order")
        self.assertEqual(launched["command"][i + 1], "down")
        self.assertIn('"layer_order": "down"', launched["settings"])

    def test_unknown_order_is_refused(self):
        code, body, _launched = self._start(layer_order="sideways")
        self.assertEqual(code, 400)
        self.assertIn("layer order", body["error"])

    def test_form_has_the_field(self):
        self.assertEqual(viz_server.run_options()["defaults"]["layer_order"], "up")
        html = (Path(__file__).resolve().parent.parent / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="runLayerOrder"', html)
        self.assertIn('layer_order: el("runLayerOrder").value', html)


if __name__ == "__main__":
    unittest.main()
