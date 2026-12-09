"""CPU checks for the cube cell checkpoint and the before-bake resume.

Run: python -m unittest discover tests
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import distill as st  # noqa: E402
from test_echo_pool import WordTokenizer, tiny_model  # noqa: E402


class DecodingTokenizer(WordTokenizer):
    def batch_decode(self, rows, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in row) for row in rows]


def _args(root: Path, **over) -> argparse.Namespace:
    facts = root / "facts.json"
    prompts = root / "prompts.json"
    if not facts.exists():
        facts.write_text('[{"prompt": "a"}]', encoding="utf-8")
        prompts.write_text('["Say {answer}."]', encoding="utf-8")
    base = dict(
        facts=facts,
        prompts=prompts,
        donor=None,
        no_donor=True,
        protocol="correct",
        seed=0,
        max_test_pairs=0,
        echo_layers=[0, 1],
        recipient_layers=[1, 2],
        echo_pool="last",
        echo_scale=1.0,
        device="cpu",
        run_dir=root / "run",
    )
    base.update(over)
    return argparse.Namespace(**base)


SUBJECTS = ["France", "Spain", "Peru"]
PAIRS = [
    (
        {"prompt": f"The capital of {s} is", "subject": s, "answer": s, "index": i},
        {"answer": s, "subject": s, "index": i},
    )
    for i, s in enumerate(SUBJECTS)
]
CELLS = [(None, 0, 1), (None, 1, 1), (None, 0, 2)]


def _conditions(cell, scale=1.0):
    _d, lE, lB = cell
    out = []
    for variant in range(2):
        def getter(donor, _v=variant, _e=lE, _b=lB):
            rng = np.random.default_rng(100 * _v + 10 * _e + _b + donor["index"])
            return (scale * rng.standard_normal(16)).astype(np.float32)

        out.append((f"v{variant}", f"echo_delta_{variant}", getter))
    return out


class CubeCellStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model = tiny_model()
        self.tok = DecodingTokenizer()

    def tearDown(self):
        self.tmp.cleanup()

    def _cube(self, store, scale=1.0):
        return [
            store.texts(cell, self.model, self.tok, PAIRS, _conditions(cell, scale), 4, 2, [cell[2]])
            for cell in CELLS
        ]

    def _reference(self):
        return [
            st._generate_condition_texts(
                self.model, self.tok, PAIRS, _conditions(cell), 4, 2, [cell[2]]
            )
            for cell in CELLS
        ]

    def test_crash_mid_cube_then_resume_matches_uninterrupted(self):
        reference = self._reference()
        args = _args(self.root)
        real = st.generate_texts
        calls = {"n": 0}

        def crash_on_second(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("CUDA error: simulated crash")
            return real(*a, **k)

        store = st.CubeCellStore(args, "library/weights/tiny", 1)
        with mock.patch.object(st, "generate_texts", crash_on_second):
            with self.assertRaises(RuntimeError):
                self._cube(store)
        self.assertEqual(len(list((self.root / "run" / st.CUBE_CELLS_DIR).glob("*.json"))), 1)

        calls["n"] = 0
        counted = {"n": 0}

        def counting(*a, **k):
            counted["n"] += 1
            return real(*a, **k)

        resumed = st.CubeCellStore(args, "library/weights/tiny", 1)
        with mock.patch.object(st, "generate_texts", counting):
            texts = self._cube(resumed)
        self.assertEqual(texts, reference)
        self.assertEqual(resumed.reused, 1)
        self.assertEqual(resumed.written, 2)
        self.assertEqual(counted["n"], 2)

        again = st.CubeCellStore(args, "library/weights/tiny", 1)
        with mock.patch.object(st, "generate_texts", side_effect=AssertionError("generated")):
            self.assertEqual(self._cube(again), reference)
        self.assertEqual(again.reused, 3)

    def _misses_after(self, args=None, label="library/weights/tiny", pass_index=1, scale=1.0):
        self._cube(st.CubeCellStore(_args(self.root), "library/weights/tiny", 1))
        store = st.CubeCellStore(args or _args(self.root), label, pass_index)
        self._cube(store, scale)
        return store.reused

    def test_changed_settings_do_not_reuse(self):
        self.assertEqual(self._misses_after(args=_args(self.root, echo_scale=1.5)), 0)

    def test_changed_seed_does_not_reuse(self):
        self.assertEqual(self._misses_after(args=_args(self.root, seed=1)), 0)

    def test_changed_facts_file_does_not_reuse(self):
        self._cube(st.CubeCellStore(_args(self.root), "library/weights/tiny", 1))
        (self.root / "facts.json").write_text('[{"prompt": "b"}]', encoding="utf-8")
        store = st.CubeCellStore(_args(self.root), "library/weights/tiny", 1)
        self._cube(store)
        self.assertEqual(store.reused, 0)

    def test_other_checkpoint_or_pass_does_not_reuse(self):
        self.assertEqual(self._misses_after(label="library/weights/other"), 0)
        self.assertEqual(self._misses_after(pass_index=2), 0)

    def test_resaved_checkpoint_folder_does_not_reuse(self):
        ckpt = self.root / "edited"
        ckpt.mkdir()
        weights = ckpt / "model.safetensors"
        weights.write_bytes(b"one")
        args = _args(self.root)
        self._cube(st.CubeCellStore(args, str(ckpt), 2))
        weights.write_bytes(b"three")
        store = st.CubeCellStore(args, str(ckpt), 2)
        self._cube(store)
        self.assertEqual(store.reused, 0)

    def test_changed_vectors_do_not_reuse(self):
        self.assertEqual(self._misses_after(scale=1.01), 0)

    def test_last_bit_vector_jitter_still_reuses(self):
        self.assertEqual(self._misses_after(scale=1.0 + 1e-5), len(CELLS))

    def test_no_run_dir_writes_nothing(self):
        store = st.CubeCellStore(_args(self.root, run_dir=None), "x", 1)
        self.assertEqual(self._cube(store), self._reference())
        self.assertFalse((self.root / "run").exists())

    def _judge_cube(self, store, sink):
        out = []
        for cell in CELLS:
            conditions = _conditions(cell)
            texts = store.texts(cell, self.model, self.tok, PAIRS, conditions, 4, 2, [cell[2]])
            results = st.evaluate_conditions(
                PAIRS, conditions, texts, cell[2], sink, cell[0], cell[1],
                saved_hits=store.saved_hits,
            )
            store.save_hits(results)
            out.append([[row["hit"] for row in r["rows"]] for r in results])
        return out

    def test_resume_reuses_saved_verdicts_without_judging(self):
        args = _args(self.root)
        sink = mock.MagicMock()
        calls = {"n": 0}

        def judge(text, answer, **_kw):
            calls["n"] += 1
            return calls["n"] % 3 == 0

        with mock.patch.object(st, "_judge_hit", judge):
            first = self._judge_cube(st.CubeCellStore(args, "x", 1), sink)
        judged = calls["n"]
        self.assertEqual(judged, len(CELLS) * 2 * len(PAIRS))
        for path in (self.root / "run" / st.CUBE_CELLS_DIR).glob("*.json"):
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["judge"], st.answer_judge.VERSION)
            self.assertEqual(len(saved["hits"]), len(saved["texts"]))

        resumed = st.CubeCellStore(args, "x", 1)
        with mock.patch.object(st, "_judge_hit", side_effect=AssertionError("judged again")):
            again = self._judge_cube(resumed, sink)
        self.assertEqual(again, first)
        self.assertEqual(resumed.reused, len(CELLS))

    def test_cells_without_verdicts_are_judged_once_then_saved(self):
        args = _args(self.root)
        self._cube(st.CubeCellStore(args, "x", 1))
        sink = mock.MagicMock()
        with mock.patch.object(st, "_judge_hit", return_value=True) as judge:
            self._judge_cube(st.CubeCellStore(args, "x", 1), sink)
        self.assertEqual(judge.call_count, len(CELLS) * 2 * len(PAIRS))
        with mock.patch.object(st, "_judge_hit", side_effect=AssertionError("judged again")):
            self._judge_cube(st.CubeCellStore(args, "x", 1), sink)

    def test_other_judge_version_judges_again(self):
        args = _args(self.root)
        sink = mock.MagicMock()
        with mock.patch.object(st, "_judge_hit", return_value=False):
            self._judge_cube(st.CubeCellStore(args, "x", 1), sink)
        for path in (self.root / "run" / st.CUBE_CELLS_DIR).glob("*.json"):
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["judge"] = "answer_judge-0"
            path.write_text(json.dumps(saved), encoding="utf-8")
        with mock.patch.object(st, "_judge_hit", return_value=True) as judge:
            out = self._judge_cube(st.CubeCellStore(args, "x", 1), sink)
        self.assertTrue(judge.called)
        self.assertTrue(all(all(all(hits) for hits in cell) for cell in out))

    def test_corrupt_cell_file_is_regenerated(self):
        args = _args(self.root)
        self._cube(st.CubeCellStore(args, "x", 1))
        for path in (self.root / "run" / st.CUBE_CELLS_DIR).glob("*.json"):
            path.write_text("{not json", encoding="utf-8")
        store = st.CubeCellStore(args, "x", 1)
        self.assertEqual(self._cube(store), self._reference())
        self.assertEqual(store.reused, 0)


class RestartRouteTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.results = Path(self.tmp.name)
        self.run_dir = self.results / "runs" / "20261206-010101"
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "events.jsonl").write_text(
            '{"type": "run_start"}\n{"type": "stage", "stage": "swap_and_s', encoding="utf-8"
        )
        st._write_run_index(
            self.results,
            [st._run_entry(self.run_dir.name, "t", None, "r", "correct", 3, "error", "x")],
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _args(self):
        return argparse.Namespace(
            resume=self.run_dir, events=None, one_fact=True, multi_layers="5,7"
        )

    def test_no_bake_plan_restarts_in_the_same_folder(self):
        seen = {}

        def fake_run(args, events):
            seen["resume"] = args.resume
            seen["run_dir"] = args.run_dir
            seen["run_id"] = args.run_id
            events.emit("run_start")
            return {"baked": {"hits": 1, "n": 2, "accuracy": 0.5}}

        with mock.patch.object(st, "_run", fake_run):
            st._resume_run(self._args())
        self.assertIsNone(seen["resume"])
        self.assertEqual(seen["run_dir"], self.run_dir.resolve())
        self.assertEqual(seen["run_id"], self.run_dir.name)
        lines = (self.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[0])["type"], "run_start")
        records = [json.loads(line) for line in lines[2:]]
        self.assertEqual([r["type"] for r in records], ["resume", "run_start"])
        self.assertTrue(records[0]["restart"])
        entry = st._read_run_index(self.results)[0]
        self.assertEqual(entry["status"], "done")

    def test_restart_records_where_the_dashboard_starts_reading(self):
        before = (self.run_dir / "events.jsonl").stat().st_size

        def fake_run(args, events):
            events.emit("run_start")
            return {"baked": {"hits": 1, "n": 2, "accuracy": 0.5}}

        with mock.patch.object(st, "_run", fake_run):
            st._resume_run(self._args())
        entry = st._read_run_index(self.results)[0]
        self.assertEqual(entry["events_offset"], before)
        data = (self.run_dir / "events.jsonl").read_bytes()[before:].decode("utf-8")
        first = next(line for line in data.splitlines() if line.strip())
        self.assertEqual(json.loads(first)["type"], "resume")

    def test_crash_again_marks_error(self):
        def crash(args, events):
            raise RuntimeError("boom")

        with mock.patch.object(st, "_run", crash):
            with self.assertRaises(RuntimeError):
                st._resume_run(self._args())
        self.assertEqual(st._read_run_index(self.results)[0]["status"], "error")

    def test_finished_run_is_not_restarted(self):
        (self.run_dir / "summary.json").write_text("{}", encoding="utf-8")
        with mock.patch.object(st, "_run", side_effect=AssertionError("ran")):
            with self.assertRaises(RuntimeError):
                st._resume_run(self._args())


if __name__ == "__main__":
    unittest.main()
