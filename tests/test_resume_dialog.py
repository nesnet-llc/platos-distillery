"""CPU checks for the dashboard's Resume dialog. Run: python -m unittest discover tests"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402
import viz_server as vs  # noqa: E402


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ResumeDialogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.results = root / "results"
        self.facts_dir = root / "facts"
        self.prompts_dir = root / "prompts"
        self.facts = self.facts_dir / "facts_a.json"
        _write(self.facts, [{"prompt": "x", "answer": "y"}])
        _write(self.prompts_dir / "prompts_t.json", ["{answer}"])
        self.patches = [
            mock.patch.object(vs, "RESULTS_DIR", self.results),
            mock.patch.object(vs, "FACTS_DIR", self.facts_dir),
            mock.patch.object(vs, "PROMPTS_DIR", self.prompts_dir),
            mock.patch.object(vs, "_job_busy", return_value=False),
        ]
        for patch in self.patches:
            patch.start()
        self.index: list[dict] = []

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.tmp.cleanup()

    def _run(self, run_id, status="stopped", plan=True, settings=None, cells=0):
        run_dir = self.results / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "events.jsonl").write_text(
            json.dumps({"type": "run_start", "no_donor": True, "passes": 1,
                        "echo_pool": "mean", "echo_scale": 1.0}) + "\n",
            encoding="utf-8",
        )
        if plan:
            sha = hashlib.sha256(self.facts.read_bytes()).hexdigest()
            _write(run_dir / "bake_plan.json", {
                "facts": [{"prompt": "x", "cells": [{"echo": [0.5] * 50}]}],
                "facts_sha256": sha,
                "prompts": str(self.prompts_dir / "prompts_t.json"),
                "recipient": "library/weights/SmolLM2-1.7B",
                "echo_layers": [16, 17],
                "recipient_layers": [0, 1],
                "key_prefixes": 0,
                "n_targets": 326,
            })
            _write(run_dir / "bake_cursor.json", {
                "next_fact": 31, "kept": [{}, {}], "full_hits": 999, "full_n": 1500,
            })
        if settings is not None:
            _write(run_dir / vs.RUN_SETTINGS_NAME, settings)
        for i in range(cells):
            _write(run_dir / "cube_cells" / f"c{i}.json", {})
        self.index.append({"id": run_id, "started": run_id, "status": status})
        _write(self.results / "runs" / "index.json", self.index)
        return run_dir

    def test_plan_stamp_reads_only_the_tail(self):
        run_dir = self._run("r1")
        stamp = vs._plan_stamp(run_dir / "bake_plan.json")
        self.assertEqual(stamp["echo_layers"], [16, 17])
        self.assertEqual(stamp["n_targets"], 326)
        self.assertNotIn("facts", stamp)

    def test_lists_unfinished_runs_with_a_checkpoint(self):
        self._run("old-bake")
        self._run("finished", status="done")
        self._run("empty", plan=False)
        self._run("cube-only", plan=False, cells=3)
        self._run("saved", plan=False, cells=2, settings={"facts": "facts_a.json"})
        rows = {row["id"]: row for row in vs.resumable_runs()["runs"]}
        self.assertEqual(set(rows), {"old-bake", "cube-only", "saved"})
        bake = rows["old-bake"]
        self.assertEqual(bake["stage"], "Bake: fact 32 of 326, 2 kept, 999/1500 correct")
        self.assertTrue(bake["resumable"])
        self.assertEqual(bake["settings"]["facts"], "facts_a.json")
        self.assertEqual(bake["settings"]["prompts"], "prompts_t.json")
        self.assertEqual(bake["settings"]["donor"], "none")
        self.assertEqual(bake["settings"]["recipient_layers"], [0, 1])
        self.assertNotIn("key_prefixes", bake["settings"])
        self.assertFalse(rows["cube-only"]["resumable"])
        self.assertIn("before runs saved their settings", rows["cube-only"]["reason"])
        self.assertTrue(rows["saved"]["resumable"])
        self.assertEqual(rows["saved"]["stage"], "Cube: 2 cells saved")

    def test_prefixed_bake_key_cannot_resume(self):
        run_dir = self._run("r1")
        plan = json.loads((run_dir / "bake_plan.json").read_text(encoding="utf-8"))
        plan["key_prefixes"] = 10
        _write(run_dir / "bake_plan.json", plan)
        row = vs.resumable_runs()["runs"][0]
        self.assertFalse(row["resumable"])
        self.assertIn("prefixes", row["reason"])

    def test_missing_facts_file_cannot_resume(self):
        self._run("r1")
        self.facts.unlink()
        row = vs.resumable_runs()["runs"][0]
        self.assertFalse(row["resumable"])
        self.assertIn("questions file", row["reason"])

    def test_old_settings_stay_on_the_exact_solve(self):
        self.assertNotIn("weight_update", vs.RESUME_OVERRIDES)
        self._run("r1", settings={"facts": "facts_a.json", "donor": "none"})
        with mock.patch.object(vs, "start_run", return_value=(200, {"ok": True})) as start:
            code, _ = vs.resume_run({
                "id": "r1",
                "weight_update": "preserved",
                "batch_size": 128,
                "auto_restart": True,
            })
        self.assertEqual(code, 200)
        # The dialog cannot switch the solver; a file that never recorded one stays classic.
        self.assertEqual(start.call_args.args[0]["weight_update"], "classic")
        run_dir = self._run("from-plan")

        def recorded(run_id):
            row = next(row for row in vs.resumable_runs()["runs"] if row["id"] == run_id)
            return row["settings"]["weight_update"]

        self.assertEqual(recorded("from-plan"), "classic")
        plan_path = run_dir / "bake_plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        plan["weight_update"] = "preserved"
        _write(plan_path, plan)
        self.assertEqual(recorded("from-plan"), "preserved")

    def test_resume_uses_saved_settings_and_only_the_overrides(self):
        run_dir = self._run("r1")
        with mock.patch.object(vs, "start_run", return_value=(200, {"ok": True})) as start:
            code, _ = vs.resume_run({
                "id": "r1", "batch_size": 256, "auto_restart": False,
                "donor": "library/weights/Qwen2.5-1.5B",
            })
        self.assertEqual(code, 200)
        body = start.call_args.args[0]
        self.assertEqual(body["donor"], "none")
        self.assertEqual(body["batch_size"], 256)
        self.assertFalse(body["auto_restart"])
        self.assertEqual(Path(body["resume"]), vs._runs_dir() / "r1")
        self.assertEqual(Path(body["resume"]).resolve(), run_dir.resolve())

    def test_resume_refuses_unknown_and_unreadable_runs(self):
        self._run("cube-only", plan=False, cells=1)
        with mock.patch.object(vs, "start_run") as start:
            self.assertEqual(vs.resume_run({"id": "nope"})[0], 404)
            self.assertEqual(vs.resume_run({"id": "cube-only"})[0], 400)
        start.assert_not_called()

    def test_run_saves_dashboard_settings(self):
        run_dir = Path(self.tmp.name) / "run"
        run_dir.mkdir()
        with mock.patch.dict(os.environ, {"PLATO_RUN_SETTINGS": json.dumps({"facts": "f.json"})}):
            st._save_run_settings(run_dir)
        self.assertEqual(
            json.loads((run_dir / st.RUN_SETTINGS_NAME).read_text(encoding="utf-8")),
            {"facts": "f.json"},
        )
        other = Path(self.tmp.name) / "other"
        other.mkdir()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PLATO_RUN_SETTINGS", None)
            st._save_run_settings(other)
        self.assertFalse((other / st.RUN_SETTINGS_NAME).exists())


if __name__ == "__main__":
    unittest.main()
