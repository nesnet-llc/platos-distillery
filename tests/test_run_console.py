"""The run output window and the log command. Run: python -m unittest discover tests"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import viz_server  # noqa: E402


class FakeProc:
    pid = 7

    def __init__(self, alive=True):
        self.alive = alive

    def poll(self):
        return None if self.alive else 0


class RunConsoleTest(unittest.TestCase):
    def setUp(self):
        self.old_console = viz_server._console_proc
        viz_server._console_proc = None

    def tearDown(self):
        viz_server._console_proc = self.old_console

    def test_log_command_follows_the_run_log(self):
        command = viz_server.run_log_command()
        self.assertTrue(command.startswith("Get-Content -LiteralPath '"))
        self.assertIn("viz_run.log", command)
        self.assertTrue(command.endswith("-Wait -Tail 50"))

    def test_no_window_off_windows(self):
        with mock.patch.object(viz_server.sys, "platform", "linux"), mock.patch.object(
            viz_server.subprocess, "Popen"
        ) as popen:
            self.assertFalse(viz_server.open_run_console())
        popen.assert_not_called()

    def test_opens_a_new_console_that_reads_both_logs(self):
        launched = {}

        def fake_popen(command, **kwargs):
            launched["command"] = command
            launched["kwargs"] = kwargs
            return FakeProc()

        with mock.patch.object(viz_server.sys, "platform", "win32"), mock.patch.object(
            viz_server.subprocess, "CREATE_NEW_CONSOLE", 16, create=True
        ), mock.patch.object(viz_server.subprocess, "Popen", fake_popen), mock.patch.object(
            viz_server, "_run_console_pids", lambda: []
        ), mock.patch.dict(viz_server.os.environ, {}, clear=False):
            viz_server.os.environ.pop("PLATO_RUN_CONSOLE", None)
            self.assertTrue(viz_server.open_run_console())
        command = launched["command"]
        self.assertEqual(launched["kwargs"]["creationflags"], 16)
        # The run's own output is not piped through the window.
        self.assertNotIn("stdout", launched["kwargs"])
        self.assertTrue(command[command.index("-File") + 1].endswith("run_console.ps1"))
        self.assertTrue(command[command.index("-Log") + 1].endswith("viz_run.log"))
        self.assertTrue(command[command.index("-Err") + 1].endswith("viz_run.err"))
        # Never matched by the distill.py process scan that Stop and restart use.
        self.assertFalse(any("distill.py" in part for part in command))

    def test_an_open_window_is_reused(self):
        viz_server._console_proc = FakeProc(alive=True)
        with mock.patch.object(viz_server.sys, "platform", "win32"), mock.patch.object(
            viz_server.subprocess, "Popen"
        ) as popen:
            self.assertTrue(viz_server.open_run_console())
        popen.assert_not_called()

    def test_window_from_an_earlier_server_is_reused(self):
        viz_server._console_proc = FakeProc(alive=False)
        with mock.patch.object(viz_server.sys, "platform", "win32"), mock.patch.object(
            viz_server, "_run_console_pids", lambda: [99]
        ), mock.patch.object(viz_server.subprocess, "Popen") as popen:
            self.assertTrue(viz_server.open_run_console())
        popen.assert_not_called()

    def test_env_switch_turns_it_off(self):
        with mock.patch.object(viz_server.sys, "platform", "win32"), mock.patch.dict(
            viz_server.os.environ, {"PLATO_RUN_CONSOLE": "0"}
        ), mock.patch.object(viz_server.subprocess, "Popen") as popen:
            self.assertFalse(viz_server.open_run_console())
        popen.assert_not_called()


class StartRunConsoleTest(unittest.TestCase):
    def _start(self, append_logs):
        tmp = Path(tempfile.mkdtemp())
        facts_dir = tmp / "facts"
        prompts_dir = tmp / "prompts"
        facts_dir.mkdir()
        prompts_dir.mkdir()
        (tmp / "results").mkdir()
        (facts_dir / "f.json").write_text("[]", encoding="utf-8")
        (prompts_dir / "p.json").write_text("[]", encoding="utf-8")
        payload = {
            "facts": "f.json",
            "prompts": "p.json",
            "donor": "none",
            "recipient": "r",
            "passes": 1,
            "echo_layers": [1],
            "recipient_layers": [0],
        }
        opened = []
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
            open_run_console=lambda: opened.append(True) or True,
        ), mock.patch.object(
            viz_server.subprocess, "Popen", lambda command, **kwargs: FakeProc()
        ), mock.patch.object(viz_server.threading, "Thread"):
            code, body = viz_server.start_run(payload, append_logs=append_logs)
        return code, body, opened

    def test_dashboard_start_opens_the_window_and_returns_the_command(self):
        code, body, opened = self._start(append_logs=False)
        self.assertEqual(code, 200)
        self.assertEqual(opened, [True])
        self.assertIn("viz_run.log", body["log_command"])

    def test_auto_restart_does_not_open_another(self):
        code, _body, opened = self._start(append_logs=True)
        self.assertEqual(code, 200)
        self.assertEqual(opened, [])


if __name__ == "__main__":
    unittest.main()
