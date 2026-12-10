"""CPU checks for the bake try's early stop. Run: python -m unittest discover tests"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402

from test_echo_pool import WordTokenizer, tiny_model  # noqa: E402


def _facts(n: int) -> list[dict]:
    relations = ["capital", "author", "element"]
    return [
        {
            "prompt": f"prompt {i}",
            "subject": f"S{i % 7}",
            "relation": relations[i % 3],
            "answer": f"A{i}",
        }
        for i in range(n)
    ]


class _Model:
    """Stands in for a model; only used as a weak-ref key."""


class AlreadySolvedTest(unittest.TestCase):
    def test_known_hit_is_already_solved(self):
        model = _Model()
        st._remember_verdicts(model, [
            {"prompt": "Cd stands for the element", "hit": True, "generation": " cadmium"},
            {"prompt": "K stands for the element", "hit": False, "generation": " of the set"},
        ])
        self.assertTrue(st._fact_already_solved(model, "Cd stands for the element"))
        self.assertFalse(st._fact_already_solved(model, "K stands for the element"))
        self.assertFalse(st._fact_already_solved(model, "not in the file"))
        self.assertEqual(st._known_generation(model, "Cd stands for the element"), " cadmium")

    def test_without_a_score_nothing_is_solved(self):
        self.assertFalse(st._fact_already_solved(_Model(), "Cd stands for the element"))
        self.assertEqual(st._known_generation(_Model(), "Cd stands for the element"), "")


class TryOrderTest(unittest.TestCase):
    def test_target_then_misses_then_nearest_hits(self):
        facts = _facts(9)
        prior = {fact["prompt"]: i % 2 == 0 for i, fact in enumerate(facts)}
        # Target is prompt 7 (S0, author). Hits are 0, 2, 4, 6, 8.
        order = st._try_score_order(facts, "prompt 7", prior)
        self.assertEqual(order[0], 7)
        misses = [i for i in order[1:] if not prior[facts[i]["prompt"]]]
        self.assertEqual(order[1 : 1 + len(misses)], [1, 3, 5])
        hits = order[1 + len(misses) :]
        # prompt 0 shares subject S0 with the target, prompt 4 its relation.
        self.assertEqual(hits[0], 0)
        self.assertEqual(hits[1], 4)
        self.assertEqual(sorted(order), list(range(9)))

    def test_without_verdicts_every_prompt_is_scored_in_file_order(self):
        facts = _facts(5)
        self.assertEqual(st._try_score_order(facts, "prompt 3", None), [3, 0, 1, 2, 4])


class EarlyStopDecisionTest(unittest.TestCase):
    """The early stop must make the same keep decision as a full score."""

    def _run(self, facts, before_hits, after, batch_size, prior, loss_limit=None):
        model = _Model()
        if prior is not None:
            st._PRIOR_VERDICTS[model] = prior

        def fake_generate(_model, _tok, prompts, _max_new, _batch, **_kw):
            return ["yes" if after[p] else "no" for p in prompts]

        def fake_judge(text, _answer, **_kw):
            return text == "yes"

        with mock.patch.object(st, "generate_texts", side_effect=fake_generate) as gen, \
                mock.patch.object(st, "_judge_hit", side_effect=fake_judge), \
                mock.patch("builtins.print"):
            result = st.score_bake_try(
                model, None, facts, before_hits, facts[0]["prompt"], 12, batch_size,
                heading="test", loss_limit=loss_limit,
            )
        prompts_scored = sum(len(call.args[2]) for call in gen.call_args_list)
        return result, prompts_scored

    def test_random_tries_match_full_scoring(self):
        rng = random.Random(0)
        saved = 0
        total = 0
        for trial in range(400):
            n = rng.randint(1, 120)
            facts = _facts(n)
            prior = {f["prompt"]: rng.random() < 0.6 for f in facts}
            before_hits = sum(prior.values())
            after = {}
            for f in facts:
                flip = rng.random() < rng.choice([0.0, 0.02, 0.1, 0.5])
                after[f["prompt"]] = prior[f["prompt"]] != flip
            if rng.random() < 0.3:
                after[facts[0]["prompt"]] = True
            true_hits = sum(after.values())
            use_prior = prior if trial % 5 else None
            limit = rng.choice([None, 0.02 * n, 0.1 * n])
            result, scored = self._run(
                facts, before_hits, after, rng.choice([1, 7, 32, 200]), use_prior, limit
            )
            if limit is not None and before_hits - result["hits_at_most"] > limit:
                self.assertGreater(before_hits - true_hits, limit, f"trial {trial}")
            kept_full = true_hits > before_hits
            kept_fast = (not result["stopped"]) and result["hits"] > before_hits
            self.assertEqual(kept_fast, kept_full, f"trial {trial}")
            if result["stopped"]:
                self.assertLessEqual(true_hits, result["hits_at_most"])
                self.assertLessEqual(result["hits_at_most"], before_hits)
                self.assertLess(result["scored"], n)
            else:
                self.assertEqual(result["hits"], true_hits)
                self.assertEqual(len(result["rows"]), n)
                self.assertEqual([r["index"] for r in result["rows"]], list(range(n)))
            self.assertTrue(any(r["prompt"] == facts[0]["prompt"] for r in result["rows"]))
            self.assertEqual(scored, result["scored"])
            saved += n - scored
            total += n
        self.assertGreater(saved, 0)

    def test_typical_reject_stops_early(self):
        facts = _facts(1500)
        prior = {f["prompt"]: i < 950 for i, f in enumerate(facts)}
        after = dict(prior)
        target = facts[1200]["prompt"]
        facts = [facts[1200]] + facts[:1200] + facts[1201:]
        after[target] = True
        for i in (10, 300, 700):
            after[f"prompt {i}"] = False
        result, scored = self._run(facts, 950, after, 72, prior)
        self.assertTrue(result["stopped"])
        # Target and 549 other misses, then hits until the first loss.
        self.assertLessEqual(scored, 720)

    def test_a_big_loss_is_proven_for_the_skip_rule(self):
        facts = _facts(1500)
        prior = {f["prompt"]: i < 950 for i, f in enumerate(facts)}
        after = dict(prior)
        for i in range(0, 950, 10):  # loses 95 prompts, spread out
            after[f"prompt {i}"] = False
        result, scored = self._run(facts, 950, after, 72, prior, loss_limit=30)
        self.assertTrue(result["stopped"])
        self.assertGreater(950 - result["hits_at_most"], 30)
        self.assertLess(scored, 1500)
        # Without the limit it stops at the first losses.
        quick, quick_scored = self._run(facts, 950, after, 72, prior)
        self.assertLess(quick_scored, scored)

    def test_a_small_loss_does_not_keep_scoring(self):
        facts = _facts(1500)
        prior = {f["prompt"]: i < 950 for i, f in enumerate(facts)}
        after = dict(prior)
        for i in (100, 500, 900):
            after[f"prompt {i}"] = False
        result, scored = self._run(facts, 950, after, 72, prior, loss_limit=30)
        self.assertTrue(result["stopped"])
        self.assertLessEqual(scored, 1000)

    def test_a_kept_try_is_scored_in_full(self):
        facts = _facts(200)
        prior = {f["prompt"]: i % 2 == 0 for i, f in enumerate(facts)}
        after = dict(prior)
        after[facts[1]["prompt"]] = True
        after[facts[3]["prompt"]] = True
        after[facts[0]["prompt"]] = False
        result, scored = self._run(facts, 100, after, 16, prior)
        self.assertFalse(result["stopped"])
        self.assertEqual(result["hits"], 101)
        self.assertEqual(scored, 200)


class TinyModelTest(unittest.TestCase):
    def test_full_try_matches_the_full_file_score(self):
        class Tok(WordTokenizer):
            def decode(self, row, skip_special_tokens=True):
                return " ".join(str(int(t)) for t in row)

            def batch_decode(self, rows, skip_special_tokens=True):
                return [self.decode(row) for row in rows]

        model = tiny_model()
        tok = Tok()
        facts = [
            {"prompt": f"The {w} of thing {i} is", "subject": f"thing {i}",
             "relation": "capital", "answer": "7"}
            for i, w in enumerate(["capital", "home", "seat", "city", "town",
                                   "place", "heart", "core", "hub", "base"])
        ]
        events = st.EventSink(None)
        with mock.patch("builtins.print"):
            full = st.score_full_fact_accuracy(model, tok, facts, 4, 3, events, 1)
            st._remember_verdicts(model, full["rows"])
            fast = st.score_bake_try(
                model, tok, facts, -1, facts[4]["prompt"], 4, 3, heading="test"
            )
        self.assertFalse(fast["stopped"])
        # A try stops each prompt once it names its answer, so its text is
        # the start of the full score's text.
        for fast_row, full_row in zip(fast["rows"], full["rows"]):
            self.assertTrue(full_row["generation"].startswith(fast_row["generation"]))
        self.assertEqual(fast["hits"], full["hits"])


if __name__ == "__main__":
    unittest.main()
