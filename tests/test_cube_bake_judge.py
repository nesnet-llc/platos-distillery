"""CPU check that the cube and the bake score with answer_judge.

Run: python -m unittest discover tests
"""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402


def _fact(index: int, relation: str, subject: str, answer: str, prompt: str) -> dict:
    return {
        "index": index,
        "relation": relation,
        "prompt": prompt,
        "subject": subject,
        "answer": answer,
        "known": False,
        "generation": "",
    }


def _score(scored, texts, pool):
    with redirect_stdout(io.StringIO()):
        return st.evaluate_conditions(
            scored,
            [("echo+Δ", "echo_delta_0", None)],
            texts,
            7,
            st.EventSink(None),
            5,
            5,
            emit=False,
            pool=pool,
        )


class CubeBakeJudgeTest(unittest.TestCase):
    def test_cube_cell_uses_the_first_answer_judge(self):
        ukraine = _fact(0, "capital", "Ukraine", "Kyiv", "Ukraine's capital city is")
        france = _fact(1, "capital", "France", "Paris", "The capital city of France is")
        iron = _fact(2, "element", "Fe", "iron", "The symbol Fe stands for")
        mercury = _fact(3, "element", "Hg", "mercury", "The symbol Hg stands for")
        capitals = st._answer_pool([ukraine, france])
        elements = st._answer_pool([iron, mercury])

        alias = _score([(ukraine, ukraine)], ["Kiev, which is located in the north"], capitals)
        later = _score(
            [(iron, iron)],
            ["a metal. The chemical element iron is a metal"],
            elements,
        )
        other_first = _score([(iron, iron)], ["mercury, and Fe is iron"], elements)
        swap_miss = _score([(ukraine, france)], ["Kyiv."], capitals)
        swap_hit = _score([(ukraine, france)], ["Paris."], capitals)

        self.assertTrue(alias[0]["rows"][0]["hit"])
        self.assertEqual(alias[0]["hits"], 1)
        self.assertFalse(later[0]["rows"][0]["hit"])
        self.assertFalse(other_first[0]["rows"][0]["hit"])
        self.assertFalse(swap_miss[0]["rows"][0]["hit"])
        self.assertTrue(swap_hit[0]["rows"][0]["hit"])
        self.assertTrue(swap_hit[0]["rows"][0]["mentioned"])


if __name__ == "__main__":
    unittest.main()
