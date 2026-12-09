"""CPU checks for --echo-layers / --recipient-layers. Run: python -m unittest discover tests"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402
import viz_server as vs  # noqa: E402


def _parse(*argv):
    return st.parse_args(["--facts", "f.json", *argv])


def _parse_fails(*argv) -> str:
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        with unittest.TestCase().assertRaises(SystemExit):
            _parse(*argv)
    return err.getvalue()


class ParseLayersTest(unittest.TestCase):
    def test_defaults(self):
        args = _parse()
        self.assertEqual(args.echo_layers, [7, 17, 19, 21])
        self.assertEqual(args.recipient_layers, [0, 1, 2, 3, 4, 5, 6])

    def test_cli_defaults_match_dashboard(self):
        self.assertEqual(tuple(st.DEFAULT_ECHO_LAYERS), tuple(vs.DEFAULT_ECHO_LAYERS))
        self.assertEqual(tuple(st.DEFAULT_RECIPIENT_LAYERS), tuple(vs.DEFAULT_RECIPIENT_LAYERS))

    def test_opt_in_layers_sorted(self):
        args = _parse("--echo-layers", "11,5", "--recipient-layers", "9,4")
        self.assertEqual(args.echo_layers, [5, 11])
        self.assertEqual(args.recipient_layers, [4, 9])

    def test_rejected_lists(self):
        for flag, value in (
            ("--echo-layers", "-1"),
            ("--echo-layers", "5,5"),
            ("--echo-layers", ""),
            ("--echo-layers", ","),
            ("--echo-layers", "x"),
            ("--recipient-layers", "-3"),
            ("--recipient-layers", "4.5"),
            ("--recipient-layers", "7,7"),
            ("--recipient-layers", ""),
        ):
            with self.subTest(flag=flag, value=value):
                self.assertIn(flag, _parse_fails(flag, value))

    def test_e13_and_r3(self):
        args = _parse("--echo-layers", "13,5", "--recipient-layers", "3,9")
        self.assertEqual(args.echo_layers, [5, 13])
        self.assertEqual(args.recipient_layers, [3, 9])
        args = _parse("--echo-layers", "0,23,12", "--recipient-layers", "1,2")
        self.assertEqual(args.echo_layers, [0, 12, 23])
        self.assertEqual(args.recipient_layers, [1, 2])

    def test_out_of_range_for_model(self):
        with self.assertRaises(SystemExit):
            st.cube_layers(10, "Repeat after me", [5, 11])
        self.assertEqual(st.cube_layers(24, "Recipient", [4, 9]), [4, 9])

    def test_scored_order_keeps_all_selected(self):
        self.assertEqual(st._scored_recipient_layers([4, 5, 7, 9]), [9, 7, 5, 4])

    def test_every_cell_and_prompt_tried_lowest_layer_first(self):
        def hit(layer, acc, variant=0):
            return {"prompt": "p", "answer": "a", "donor_layer": 5, "echo_layer": 7,
                    "recipient_layer": layer, "variant": variant, "accuracy": acc}
        winner = hit(5, 0.6)
        others = [
            hit(3, 0.2), hit(9, 0.1), hit(3, 0.4, variant=1), hit(4, 0.9),
            hit(5, 0.6),                      # the winner again: tried once
            {**hit(1, 0.8), "prompt": "q"},   # another fact: not tried here
        ]
        order = st._ordered_fact_attempts(winner, others)
        self.assertEqual(
            [(h["recipient_layer"], h["accuracy"], h["variant"]) for h in order],
            [(3, 0.4, 1), (3, 0.2, 0), (4, 0.9, 0), (5, 0.6, 0), (9, 0.1, 0)],
        )
        self.assertIs(order[3], winner)

    def test_every_fact_any_cell_hit_is_a_bake_target(self):
        import numpy as np

        def hit(prompt, layer, acc, variant=0, echo=19):
            return {"prompt": prompt, "answer": prompt.upper(), "donor_layer": None,
                    "echo_layer": echo, "recipient_layer": layer, "variant": variant,
                    "accuracy": acc}

        best = {
            "donor_layer": None, "echo_layer": 19, "recipient_layer": 6,
            "echo_delta_variant": 3, "echo_delta_template": "Repeat: {answer}",
            "echo_delta_accuracy": 0.25, "delta": np.zeros(2), "echo_by_answer": {},
            "echo_delta_rows": [
                {"query": "a", "donor_answer": "A", "hit": True},
                {"query": "b", "donor_answer": "B", "hit": False},
                {"query": "c", "donor_answer": "C", "hit": True},
            ],
        }
        hits = [
            hit("a", 6, 0.25, variant=3),
            hit("b", 6, 0.24, variant=2),   # same cell, another prompt
            hit("b", 4, 0.10),
            hit("d", 3, 0.05),              # only another cell hit it
            hit("e", 9, 0.30),
        ]
        by_layer = st._all_hit_facts(best, hits)
        self.assertEqual(list(by_layer), [6])
        prompts = [fact["prompt"] for fact in by_layer[6]]
        self.assertEqual(prompts, ["a", "c", "e", "b", "d"])
        lead_b = next(fact for fact in by_layer[6] if fact["prompt"] == "b")
        self.assertEqual((lead_b["recipient_layer"], lead_b["variant"]), (6, 2))
        attempts = st._ordered_fact_attempts(lead_b, hits)
        self.assertEqual(
            [(h["recipient_layer"], h["variant"]) for h in attempts], [(4, 0), (6, 2)]
        )

    def test_no_hits_anywhere_bakes_nothing(self):
        best = {"recipient_layer": 6, "echo_delta_rows": []}
        self.assertEqual(st._all_hit_facts(best, []), {})

    def test_cube_layers_constant_unchanged(self):
        self.assertEqual(st.CUBE_LAYERS, (5, 7, 9))


class ResumeStampTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.run_dir = root
        facts = root / "facts.json"
        prompts = root / "prompts.json"
        facts.write_text("[]", encoding="utf-8")
        prompts.write_text("[]", encoding="utf-8")
        self.base = dict(
            facts=facts,
            prompts=prompts,
            recipient="library/weights/SmolLM2-1.7B",
            protocol="correct",
            seed=0,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _args(self, **extra):
        return argparse.Namespace(**{**self.base, **extra})

    def test_stamp_has_layer_lists(self):
        stamp = st._invocation_stamp(
            self._args(echo_layers=[5, 11], recipient_layers=[4, 9])
        )
        self.assertEqual(stamp["echo_layers"], [5, 11])
        self.assertEqual(stamp["recipient_layers"], [4, 9])

    def test_old_plan_without_lists_matches_defaults(self):
        plan = st._invocation_stamp(self._args(echo_layers=[5, 7, 9], recipient_layers=[5, 7, 9]))
        del plan["echo_layers"], plan["recipient_layers"]
        st._check_resume_plan(
            plan, self._args(echo_layers=[5, 7, 9], recipient_layers=[5, 7, 9]), self.run_dir
        )
        with self.assertRaisesRegex(RuntimeError, "echo layers"):
            st._check_resume_plan(
                plan, self._args(echo_layers=[5, 7, 9, 11], recipient_layers=[5, 7, 9]), self.run_dir
            )
        with self.assertRaisesRegex(RuntimeError, "recipient layers"):
            st._check_resume_plan(
                plan, self._args(echo_layers=[5, 7, 9], recipient_layers=[4, 5, 7, 9]), self.run_dir
            )

    def test_old_plan_with_write_layer_and_try_order_still_resumes(self):
        # A plan saved before these were removed keeps its own try order in
        # its attempt lists, so it resumes whatever it recorded.
        args = self._args(echo_layers=[5, 7, 9], recipient_layers=[5, 7, 9])
        plan = st._invocation_stamp(args)
        self.assertNotIn("try_order", plan)
        self.assertNotIn("write_layer", plan)
        for old in ({"write_layer": "auto", "try_order": "down"},
                    {"write_layer": 7, "try_order": "up"}):
            st._check_resume_plan({**plan, **old}, args, self.run_dir)

    def test_new_plan_must_match_lists(self):
        plan = st._invocation_stamp(self._args(echo_layers=[5, 11], recipient_layers=[4]))
        st._check_resume_plan(
            plan, self._args(echo_layers=[5, 11], recipient_layers=[4]), self.run_dir
        )
        with self.assertRaisesRegex(RuntimeError, "echo layers"):
            st._check_resume_plan(
                plan, self._args(echo_layers=[5, 7, 9], recipient_layers=[4]), self.run_dir
            )


class SkipLossPerLayerTest(unittest.TestCase):
    def test_big_loss_skips_only_same_layer_cells(self):
        cells = [{"recipient_layer": layer} for layer in (5, 5, 4, 3)]
        plan = {
            "plan_id": "p",
            "full_hits": 10,
            "full_n": 1500,
            "facts": [{"prompt": "a?", "cells": cells}, {"prompt": "b?", "cells": cells[:1]}],
        }
        cursor = st._fresh_cursor(plan)
        self.assertEqual(st._next_bake_cell(plan, cursor), (0, 0))
        # R5 try lost more than 2%: the other R5 cell is skipped, R4 is next.
        cursor = st._cursor_after_cell(
            cursor, plan, 0, 0, kept=False, full_hits=10, skip_cells=[1]
        )
        self.assertEqual(cursor["decided"], [0, 1])
        self.assertEqual(st._next_bake_cell(plan, cursor), (0, 2))
        cursor = st._cursor_after_cell(cursor, plan, 0, 2, kept=False, full_hits=10)
        self.assertEqual(st._next_bake_cell(plan, cursor), (0, 3))
        cursor = st._cursor_after_cell(cursor, plan, 0, 3, kept=False, full_hits=10)
        self.assertEqual(cursor["next_fact"], 1)
        self.assertEqual(cursor["decided"], [])
        self.assertEqual(st._next_bake_cell(plan, cursor), (1, 0))

    def test_already_solved_fact_is_skipped_without_a_pin(self):
        cells = [{"recipient_layer": 0}, {"recipient_layer": 1}]
        plan = {
            "plan_id": "p",
            "full_hits": 102,
            "full_n": 147,
            "facts": [
                {"prompt": "Cd stands for the element", "cells": cells},
                {"prompt": "Who invented the cotton gin?", "cells": cells[:1]},
            ],
        }
        cursor = st._cursor_after_cell(
            st._fresh_cursor(plan), plan, 0, 0, kept=False, full_hits=102, skip_rest=True
        )
        self.assertEqual(cursor["next_fact"], 1)
        self.assertEqual(cursor["pinned"], [])
        self.assertEqual(cursor["kept"], [])
        self.assertEqual(cursor["full_hits"], 102)
        self.assertEqual(cursor["decided"], [])
        self.assertEqual(st._next_bake_cell(plan, cursor), (1, 0))

    def test_skipping_the_last_layer_finishes_the_fact(self):
        cells = [{"recipient_layer": 5}, {"recipient_layer": 5}]
        plan = {"plan_id": "p", "full_hits": 0, "full_n": 10,
                "facts": [{"prompt": "a?", "cells": cells}]}
        cursor = st._cursor_after_cell(
            st._fresh_cursor(plan), plan, 0, 0, kept=False, full_hits=0, skip_cells=[1]
        )
        self.assertIsNone(st._next_bake_cell(plan, cursor))


class VizServerLayersTest(unittest.TestCase):
    def test_layer_list_arg(self):
        self.assertEqual(vs.layer_list_arg([11, 5], 24), "5,11")
        self.assertEqual(vs.layer_list_arg([0, 23], 24), "0,23")
        self.assertIsNone(vs.layer_list_arg([24], 24))
        self.assertEqual(vs.layer_list_arg([40], None), "40")
        self.assertIsNone(vs.layer_list_arg([-1], None))
        self.assertIsNone(vs.layer_list_arg([], 24))
        self.assertIsNone(vs.layer_list_arg([5, 5], 24))
        self.assertIsNone(vs.layer_list_arg(["5"], 24))
        self.assertIsNone(vs.layer_list_arg("5,7", 24))

    def test_model_n_layers_reads_config(self):
        import json as _json
        with tempfile.TemporaryDirectory(dir=vs.ROOT) as tmp:
            Path(tmp, "config.json").write_text(_json.dumps({"num_hidden_layers": 30}))
            model_id = Path(tmp).relative_to(vs.ROOT).as_posix()
            self.assertEqual(vs.model_n_layers(model_id), 30)
        self.assertIsNone(vs.model_n_layers("no/such-model-here"))

    def test_defaults_in_run_options(self):
        self.assertEqual(vs.DEFAULT_ECHO_LAYERS, (7, 17, 19, 21))
        self.assertEqual(vs.DEFAULT_RECIPIENT_LAYERS, (0, 1, 2, 3, 4, 5, 6))
        defaults = vs.run_options()["defaults"]
        self.assertEqual(defaults["passes"], 1)
        self.assertEqual(defaults["echo_pool"], "mean")
        self.assertFalse(hasattr(vs, "write_layer_arg"))
        self.assertFalse(hasattr(vs, "TRY_ORDERS"))


if __name__ == "__main__":
    unittest.main()
