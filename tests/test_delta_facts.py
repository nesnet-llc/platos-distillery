"""No-donor Δ averages over the recipient's hits; --delta-facts over another file's hits."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import distill as st  # noqa: E402
import viz_server  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BIG = ROOT / "library" / "facts" / "facts_quick.json"


def _rec(i, known, subject="s", answer="a"):
    return {"index": i, "prompt": f"p{i}", "subject": subject, "answer": answer,
            "relation": "r", "known": known, "keys": {"0": np.zeros(2, np.float32)}}


class _Stop(Exception):
    pass


class FlagTest(unittest.TestCase):
    def test_needs_no_donor_and_a_file(self):
        with mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                st.parse_args(["--delta-facts", str(BIG)])
            with self.assertRaises(SystemExit):
                st.parse_args(["--no-donor", "--delta-facts", "missing.json"])
        args = st.parse_args(["--no-donor", "--delta-facts", str(BIG)])
        self.assertEqual(args.delta_facts, BIG)
        self.assertIsNone(st.parse_args(["--no-donor"]).delta_facts)

    def test_resume_refuses_a_different_delta_file(self):
        args = st.parse_args(["--no-donor", "--delta-facts", str(BIG)])
        with mock.patch.object(st, "_sha256_file", lambda _path: "x"):
            plan = dict(st._invocation_stamp(args))
        self.assertTrue(plan["delta_facts_sha256"])
        with mock.patch.object(st, "_sha256_file", lambda _path: "x"):
            st._check_resume_plan(dict(plan), args, Path("run"))
            plan["delta_facts_sha256"] = None
            with self.assertRaisesRegex(RuntimeError, "Δ facts file"):
                st._check_resume_plan(plan, args, Path("run"))

    def test_cube_cells_depend_on_the_delta_file(self):
        plain = st._cube_settings(st.parse_args(["--no-donor"]))
        other = st._cube_settings(st.parse_args(["--no-donor", "--delta-facts", str(BIG)]))
        self.assertNotEqual(plain, other)


class DeltaHitsTest(unittest.TestCase):
    def _hits(self, records):
        args = st.parse_args(["--no-donor"])
        data = {"records": records, "n_layers": 1}
        with mock.patch.object(st, "extract_for_model", return_value=data), \
                mock.patch.object(st, "check_fact_subjects"), mock.patch("builtins.print"):
            return st._delta_file_hits(args, None, None, BIG)

    def test_only_the_hits(self):
        records = [_rec(0, True), _rec(1, False), _rec(2, True)]
        self.assertEqual([r["index"] for r in self._hits(records)], [0, 2])

    def test_no_hit_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "no Δ to average"):
            self._hits([_rec(0, False)])


class TransferTest(unittest.TestCase):
    """The run's misses are written; Δ averages over hits."""

    def _transfer(self, run_recs, argv, delta_recs=None):
        seen = {}

        def fake_echo(_model, _tok, records, *_a, **_k):
            seen["echo"] = [r["answer"] for r in records]
            return [{"variant": 0, "template": "t", "by_answer": {}}]

        def fake_delta(records, mapped, _by_answer, _layer):
            seen["delta"] = [r["answer"] for r in records]
            raise _Stop

        args = st.parse_args(["--no-donor", *argv, "--echo-layers", "0", "--recipient-layers", "0"])
        args.echo_prompts = ["t"]
        rec_data = {"records": run_recs, "n_layers": 1}
        baseline = {"rows": [{"prompt": r["prompt"], "generation": ""} for r in run_recs]}
        with mock.patch.object(st, "extract_for_model", return_value=rec_data), \
                mock.patch.object(st, "_delta_file_hits", return_value=delta_recs), \
                mock.patch.object(st, "extract_echo_keys", side_effect=fake_echo), \
                mock.patch.object(st, "keyspace_for_model", return_value=([], None, None)), \
                mock.patch.object(st, "echo_keyspace", return_value=[]), \
                mock.patch.object(st, "mean_donor_echo_delta", side_effect=fake_delta), \
                mock.patch("builtins.print"), tempfile.TemporaryDirectory() as tmp:
            args.run_dir = Path(tmp)
            with self.assertRaises(_Stop):
                st._recipient_transfer(
                    args, st.EventSink(None), np.random.default_rng(0), run_recs, None,
                    None, None, "m", run_recs, baseline, 1,
                )
        return seen

    def test_delta_averages_over_the_runs_own_hits(self):
        run_recs = [_rec(0, True, "s0", "a0"), _rec(1, False, "s1", "a1"), _rec(2, True, "s2", "a2")]
        seen = self._transfer(run_recs, [])
        self.assertEqual(seen["delta"], ["a0", "a2"])

    def test_delta_averages_over_the_other_files_hits(self):
        run_recs = [_rec(0, True, "s0", "a0"), _rec(1, False, "s1", "a1")]
        delta_recs = [_rec(0, True, "d0", "b0"), _rec(1, True, "d1", "b1"), _rec(2, True, "d2", "b2")]
        seen = {}

        def fake_echo(_model, _tok, records, *_a, **_k):
            seen["echo"] = [r["answer"] for r in records]
            return [{"variant": 0, "template": "t", "by_answer": {}}]

        def fake_delta(records, mapped, _by_answer, _layer):
            seen["delta"] = [r["answer"] for r in records]
            seen["mapped"] = sorted(mapped)
            raise _Stop

        args = st.parse_args(["--no-donor", "--delta-facts", str(BIG),
                              "--echo-layers", "0", "--recipient-layers", "0"])
        args.echo_prompts = ["t"]
        rec_data = {"records": run_recs, "n_layers": 1}
        baseline = {"rows": [{"prompt": r["prompt"], "generation": ""} for r in run_recs]}
        with mock.patch.object(st, "extract_for_model", return_value=rec_data), \
                mock.patch.object(st, "_delta_file_hits", return_value=delta_recs), \
                mock.patch.object(st, "extract_echo_keys", side_effect=fake_echo), \
                mock.patch.object(st, "keyspace_for_model", return_value=([], None, None)), \
                mock.patch.object(st, "echo_keyspace", return_value=[]), \
                mock.patch.object(st, "mean_donor_echo_delta", side_effect=fake_delta), \
                mock.patch("builtins.print"), tempfile.TemporaryDirectory() as tmp:
            args.run_dir = Path(tmp)
            with self.assertRaises(_Stop):
                st._recipient_transfer(
                    args, st.EventSink(None), np.random.default_rng(0), run_recs, None,
                    None, None, "m", run_recs, baseline, 1,
                )
        self.assertEqual(seen["delta"], ["b0", "b1", "b2"])
        self.assertEqual(seen["mapped"], [0, 1, 2])
        # The run's own answers come first, so they keep their own echo prompt.
        self.assertEqual(seen["echo"][:2], ["a1", "a1"])
        self.assertEqual(seen["echo"][-3:], ["b0", "b1", "b2"])


class ServerTest(unittest.TestCase):
    def _start(self, **extra):
        tmp = Path(tempfile.mkdtemp())
        facts_dir, prompts_dir = tmp / "facts", tmp / "prompts"
        facts_dir.mkdir()
        prompts_dir.mkdir()
        for name in ("f.json", "big.json"):
            (facts_dir / name).write_text("[]", encoding="utf-8")
        (prompts_dir / "p.json").write_text("[]", encoding="utf-8")
        launched = {}

        class FakeProc:
            pid = 1

            def poll(self):
                return None

        def fake_popen(command, **kwargs):
            launched["command"] = command
            launched["settings"] = json.loads(kwargs["env"]["PLATO_RUN_SETTINGS"])
            return FakeProc()

        payload = {"facts": "f.json", "prompts": "p.json", "donor": "none", "recipient": "r",
                   "passes": 1, "echo_layers": [1], "recipient_layers": [0], **extra}
        with mock.patch.multiple(
            viz_server,
            FACTS_DIR=facts_dir,
            PROMPTS_DIR=prompts_dir,
            RESULTS_DIR=tmp / "results",
            list_facts=lambda: [{"id": "f.json"}, {"id": "big.json"}],
            list_prompts=lambda: [{"id": "p.json"}],
            list_weights=lambda: [{"id": "r"}],
            model_n_layers=lambda _m: 4,
            _run_pids=lambda: [],
            _benchmark_pids=lambda: [],
            _fact_test_pids=lambda: [],
            open_run_console=lambda: None,
            _save_watch=lambda *a, **k: None,
            _run_proc=None,
        ), mock.patch.object(viz_server.subprocess, "Popen", fake_popen), mock.patch.object(
            viz_server.threading, "Thread"
        ):
            code, body = viz_server.start_run(payload)
        return code, body, launched, facts_dir

    def test_default_adds_no_flag(self):
        code, _body, launched, _dir = self._start()
        self.assertEqual(code, 200)
        self.assertNotIn("--delta-facts", launched["command"])
        self.assertNotIn("delta_facts", launched["settings"])

    def test_chosen_file_is_passed_and_saved(self):
        code, _body, launched, facts_dir = self._start(delta_facts="big.json")
        self.assertEqual(code, 200)
        i = launched["command"].index("--delta-facts")
        self.assertEqual(launched["command"][i + 1], str(facts_dir / "big.json"))
        self.assertEqual(launched["settings"]["delta_facts"], "big.json")

    def test_unknown_file_is_refused(self):
        code, body, _launched, _dir = self._start(delta_facts="nope.json")
        self.assertEqual(code, 400)
        self.assertIn("Δ", body["error"])

    def test_form_has_the_field(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="runDeltaFacts"', html)
        self.assertIn('delta_facts: el("runDeltaFacts").value', html)


if __name__ == "__main__":
    unittest.main()
