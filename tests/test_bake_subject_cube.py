"""CPU check: with --bake-subject the cube generates trial answers only for
that subject's prompts (Δ is still fitted on every miss).

Run: python -m unittest tests.test_bake_subject_cube
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402


class BakeSubjectTrialTest(unittest.TestCase):
    def test_only_the_subject_is_kept_in_order(self):
        pairs = [
            ({"prompt": "a", "subject": "Hungary"}, {"answer": "Budapest"}),
            ({"prompt": "b", "subject": "Slovakia"}, {"answer": "Bratislava"}),
            ({"prompt": "c", "subject": "Hungary"}, {"answer": "Budapest"}),
            ({"prompt": "d"}, {"answer": "x"}),
        ]
        kept = st.only_subject_pairs(pairs, ["Hungary"])
        self.assertEqual([q["prompt"] for q, _d in kept], ["a", "c"])
        self.assertEqual(len(st.only_subject_pairs(pairs, None)), 4)
        self.assertEqual(st.only_subject_pairs(pairs, ["Nowhere"]), [])


if __name__ == "__main__":
    unittest.main()
