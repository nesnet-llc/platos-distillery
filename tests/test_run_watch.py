"""The dashboard restarts a bake that exits on its own. Run: python -m unittest tests.test_run_watch"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import viz_server as viz  # noqa: E402


class RestartChoiceTest(unittest.TestCase):
    def test_a_clean_exit_stays_stopped(self):
        self.assertEqual(
            viz.restart_choice(
                returncode=0,
                user_stop=False,
                auto=True,
                has_plan=True,
                elapsed=100,
                fast_exits=0,
            ),
            "leave",
        )

    def test_stop_button_is_not_a_crash(self):
        self.assertEqual(
            viz.restart_choice(
                returncode=1,
                user_stop=True,
                auto=True,
                has_plan=True,
                elapsed=100,
                fast_exits=0,
            ),
            "leave",
        )

    def test_checkbox_off_leaves_a_crash(self):
        self.assertEqual(
            viz.restart_choice(
                returncode=1,
                user_stop=False,
                auto=False,
                has_plan=True,
                elapsed=100,
                fast_exits=0,
            ),
            "leave",
        )

    def test_checkpoint_resumes(self):
        self.assertEqual(
            viz.restart_choice(
                returncode=1,
                user_stop=False,
                auto=True,
                has_plan=True,
                elapsed=100,
                fast_exits=0,
            ),
            "resume",
        )

    def test_crash_before_a_checkpoint_starts_over(self):
        self.assertEqual(
            viz.restart_choice(
                returncode=None,
                user_stop=False,
                auto=True,
                has_plan=False,
                elapsed=100,
                fast_exits=0,
            ),
            "relaunch",
        )

    def test_crash_with_a_run_folder_resumes_without_a_plan(self):
        self.assertEqual(
            viz.restart_choice(
                returncode=3221225477,
                user_stop=False,
                auto=True,
                has_plan=False,
                elapsed=100,
                fast_exits=0,
                has_run_dir=True,
            ),
            "resume",
        )

    def test_third_instant_exit_stops(self):
        self.assertEqual(
            viz.restart_choice(
                returncode=1,
                user_stop=False,
                auto=True,
                has_plan=True,
                elapsed=1,
                fast_exits=2,
            ),
            "leave",
        )

    def test_a_slow_crash_still_resumes(self):
        self.assertEqual(
            viz.restart_choice(
                returncode=1,
                user_stop=False,
                auto=True,
                has_plan=True,
                elapsed=viz.FAST_EXIT_SECONDS,
                fast_exits=2,
            ),
            "resume",
        )


class RestartLimitTest(unittest.TestCase):
    def test_new_cube_cells_reset_the_stall_count(self):
        restarts, stalls, reason = viz.restart_limit(
            restarts=4, stalls=2, before=[10, ""], now=[11, ""]
        )
        self.assertEqual((restarts, stalls, reason), (5, 0, None))

    def test_a_moved_bake_cursor_counts_as_progress(self):
        _, stalls, reason = viz.restart_limit(
            restarts=0, stalls=2, before=[40, '{"fact": 3}'], now=[40, '{"fact": 4}']
        )
        self.assertEqual((stalls, reason), (0, None))

    def test_restarts_without_progress_give_up(self):
        stalls = 0
        reason = None
        for _ in range(viz.MAX_STALLED_RESTARTS):
            _, stalls, reason = viz.restart_limit(
                restarts=0, stalls=stalls, before=[7, ""], now=[7, ""]
            )
        self.assertEqual(stalls, viz.MAX_STALLED_RESTARTS)
        self.assertIn("without saving any new progress", reason)

    def test_first_crash_has_no_baseline(self):
        _, stalls, reason = viz.restart_limit(restarts=0, stalls=0, before=None, now=[0, ""])
        self.assertEqual((stalls, reason), (0, None))

    def test_total_restart_cap(self):
        _, _, reason = viz.restart_limit(
            restarts=viz.MAX_RESTARTS, stalls=0, before=[1, ""], now=[2, ""]
        )
        self.assertIn(f"{viz.MAX_RESTARTS} times", reason)

    def test_progress_counts_saved_cells_and_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self.assertEqual(viz.run_progress(run_dir), [0, ""])
            (run_dir / "cube_cells").mkdir()
            (run_dir / "cube_cells" / "a.json").write_text("{}", encoding="utf-8")
            (run_dir / "cube_cells" / "b.json").write_text("{}", encoding="utf-8")
            (run_dir / "bake_cursor.json").write_text('{"fact": 1}', encoding="utf-8")
            self.assertEqual(viz.run_progress(run_dir), [2, '{"fact": 1}'])
        self.assertIsNone(viz.run_progress(None))


class RestartLaunchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.results = Path(self.tmp.name)
        self.runs = self.results / "runs"
        self.run_dir = self.runs / "20260101-000000"
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "bake_plan.json").write_text("{}\n", encoding="utf-8")
        index = [
            {
                "id": self.run_dir.name,
                "started": "2026-01-01T00:00:00",
                "status": "running",
            }
        ]
        (self.runs / "index.json").write_text(json.dumps(index), encoding="utf-8")
        self.old_results = viz.RESULTS_DIR
        self.old_pause = viz.RESTART_PAUSE_SECONDS
        self.old_start = viz.start_run
        self.old_pids = viz._run_pids
        self.old_stop = viz._user_stop
        self.old_proc = viz._run_proc
        viz.RESULTS_DIR = self.results
        viz.RESTART_PAUSE_SECONDS = 0
        viz._run_pids = lambda: []
        viz._user_stop = False
        viz._run_proc = None
        self.calls = []

        def fake_start(payload, append_logs=False, note=None):
            self.calls.append((payload, append_logs, note))
            return 200, {"ok": True}

        viz.start_run = fake_start

    def tearDown(self):
        viz.RESULTS_DIR = self.old_results
        viz.RESTART_PAUSE_SECONDS = self.old_pause
        viz.start_run = self.old_start
        viz._run_pids = self.old_pids
        viz._user_stop = self.old_stop
        viz._run_proc = self.old_proc
        viz._queued_fast_exits = None
        viz._queued_restart_state = None
        self.tmp.cleanup()

    def test_crash_resumes_the_checkpoint(self):
        watch = {
            "auto": True,
            "payload": {
                "facts": "facts_training_500.json",
                "auto_restart": True,
                "resume": str(self.run_dir),
            },
            "started": time.time() - 100,
            "fast_exits": 0,
        }
        viz._maybe_restart(watch, 1)
        self.assertEqual(len(self.calls), 1)
        payload, append_logs, note = self.calls[0]
        self.assertEqual(payload["resume"], str(self.run_dir))
        self.assertTrue(append_logs)
        self.assertIn(self.run_dir.name, note)

    def test_cube_crash_resumes_in_the_same_folder(self):
        (self.run_dir / "bake_plan.json").unlink()
        cells = self.run_dir / "cube_cells"
        cells.mkdir()
        for name in ("a", "b", "c"):
            (cells / f"{name}.json").write_text("{}", encoding="utf-8")
        launched = time.time() - 100
        index = json.loads((self.runs / "index.json").read_text(encoding="utf-8"))
        index[0]["started"] = datetime.fromtimestamp(launched + 2).isoformat(timespec="seconds")
        (self.runs / "index.json").write_text(json.dumps(index), encoding="utf-8")
        watch = {
            "auto": True,
            "payload": {"facts": "facts_training_500.json", "auto_restart": True},
            "started": launched,
            "fast_exits": 0,
        }
        viz._maybe_restart(watch, 3221225477)
        self.assertEqual(len(self.calls), 1)
        payload, _append_logs, note = self.calls[0]
        self.assertEqual(payload["resume"], str(self.run_dir.resolve()))
        self.assertIn("reusing 3 saved cube cells", note)
        self.assertEqual(
            viz._queued_restart_state,
            {"restarts": 1, "stalls": 0, "progress": [3, ""]},
        )

    def test_no_progress_crashes_stop_restarting(self):
        (self.run_dir / "bake_plan.json").unlink()
        watch = {
            "auto": True,
            "payload": {"auto_restart": True, "resume": str(self.run_dir)},
            "started": time.time() - 100,
            "fast_exits": 0,
            "restarts": 5,
            "stalls": viz.MAX_STALLED_RESTARTS - 1,
            "progress": [0, ""],
        }
        viz._maybe_restart(watch, 1)
        self.assertEqual(self.calls, [])
        log = (self.results / "viz_run.log").read_text(encoding="utf-8")
        self.assertIn("without saving any new progress", log)

    def test_finished_run_is_not_started_again(self):
        index = json.loads((self.runs / "index.json").read_text(encoding="utf-8"))
        index[0]["status"] = "done"
        (self.runs / "index.json").write_text(json.dumps(index), encoding="utf-8")
        watch = {
            "auto": True,
            "payload": {"auto_restart": True, "resume": str(self.run_dir)},
            "started": time.time() - 100,
            "fast_exits": 0,
        }
        viz._maybe_restart(watch, None)
        self.assertEqual(self.calls, [])

    def test_stop_during_the_pause_does_not_launch(self):
        viz._user_stop = True
        watch = {
            "auto": True,
            "payload": {"auto_restart": True, "resume": str(self.run_dir)},
            "started": time.time() - 100,
            "fast_exits": 0,
        }
        viz._maybe_restart(watch, 1)
        self.assertEqual(self.calls, [])
