"""CPU tests for the benchmark's answer matcher. Run: python -m unittest discover tests"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from answer_match import asserts_answer, contains_bounded  # noqa: E402

# Cases kept from benchmark.check_boundaries.
BOUNDED = (
    ("leader of the group", "lead", False),
    ("the answer is lead.", "lead", True),
    ("irony is not the metal", "iron", False),
    ("Iron is the metal", "iron", True),
    ("Homeric poetry", "Homer", False),
    ("Homer wrote it", "Homer", True),
    ("herman melville, the novelist", "Herman Melville", True),
    ("Charles Dickensian London", "Charles Dickens", False),
    ("Asuncion is the capital", "Asunción", True),
    ("Asunción is the capital", "Asuncion", True),
)

# Cases kept from benchmark.check_strict.
STRICT_KEPT = (
    ("Bram Stoker, a British writer who lived from 1", "Bram Stoker", True),
    ("Charles Dickens.\n\nThe author of The Adventures of Tom", "Charles Dickens", True),
    ("unknown. The poem is attributed to Homer, but it is", "Homer", True),
    ("a woman, and the author of Charlotte Bronte is a", "Charlotte Bronte", False),
    ("a metal.\n\nThe element with the symbol iron is", "iron", False),
    ("a metal.\n\nThe element with the symbol lead is", "lead", False),
    ("the most abundant element in the universe.\n\nHelium", "helium", True),
    ("Herman Melville in 1851. It is", "Herman Melville", True),
    ("The Odyssey was written by Homer, a Greek poet", "Homer", True),
    ("a metal.\n\nThe chemical element iron is a metal", "iron", True),
    ("the chemical symbol for the element sodium. Sodium is a soft", "sodium", True),
    ("iron.\n\nThe symbol Fe is used to represent the", "iron", True),
    ("a man of the sea. He has sailed the seas and", "Herman Melville", False),
    ("Homeric poetry", "Homer", False),
    ("leader of the group", "lead", False),
    ("Charles Dickensian London", "Charles Dickens", False),
    ("Asuncion is the capital", "Asunción", True),
    ("Asunción is the capital", "Asuncion", True),
)

CAMUS = "Albert Camus"

# Generations that answer the prompt and used to be scored as misses.
NOW_ACCEPTED = (
    ("The Stranger is a novel by Albert Camus", CAMUS),
    ("The Stranger is a novel by Albert Camus.", CAMUS),
    ("The Stranger was written by Albert Camus.", CAMUS),
    ("The Stranger (1942) is a novel by the French author Albert Camus", CAMUS),
    ("The Stranger is by Albert Camus.", CAMUS),
    ("It was written by French writer Albert Camus in 1942", CAMUS),
    ("The French writer Albert Camus wrote it in 1942", CAMUS),
    ("The author of The Stranger is Albert Camus.", CAMUS),
    ("The Stranger, by Albert Camus, is a", CAMUS),
    ("The Stranger was not written by Sartre but by Albert Camus", CAMUS),
    ("Answer: Albert Camus", CAMUS),
    ("albert  camus", CAMUS),
    ("The Moonlight Sonata is a piece by Ludwig van Beethoven", "Ludwig van Beethoven"),
    ("The Four Seasons is a set of violin concertos composed by Antonio Vivaldi", "Antonio Vivaldi"),
    ("The telephone was invented by Alexander Graham Bell in 1876", "Alexander Graham Bell"),
    ("The capital of France is Paris.", "Paris"),
    ("the yen. The yen is", "yen"),
    ("the yen, which is", "yen"),
    ("The currency of Japan is the yen.", "yen"),
    ("A whale is a mammal that lives", "mammal"),
    ("It's Paris, of course.", "Paris"),
    ("Albert Camus’s novel", CAMUS),
    ("Indonesian rupiah (IDR). The Indonesian rup", "rupiah"),
    ("Indonesian Rupiah (IDR). The Rupiah", "rupiah"),
    ("The Japanese yen. It is", "yen"),
    ("Indonesian rupiah, which is", "rupiah"),
    ("Indonesian rupiah is the currency", "rupiah"),
)

# Generations that mention the gold string without asserting it.
REJECTED = (
    ("The Stranger was not written by Albert Camus", CAMUS),
    ("The Stranger isn't by Albert Camus, it is by Sartre", CAMUS),
    ("It was written by Sartre, not Albert Camus", CAMUS),
    ("It was written by Jean-Paul Sartre rather than Albert Camus", CAMUS),
    ("It is often mistakenly attributed to Albert Camus", CAMUS),
    ("It was written by Jean-Paul Sartre or Albert Camus", CAMUS),
    ("It was written by Albert Camus or Jean-Paul Sartre", CAMUS),
    ("Was it written by Albert Camus?", CAMUS),
    ("Jean-Paul Sartre, a friend of Albert Camus, wrote it", CAMUS),
    ("a book inspired by Albert Camus", CAMUS),
    ("Sartre. He was influenced by Albert Camus", CAMUS),
    ("The author of Albert Camus is", CAMUS),
    ("The capital of France is not Paris", "Paris"),
    ("Saturn is smaller than Jupiter", "Jupiter"),
    ("The capital of Australia is Sydney, not Canberra", "Canberra"),
    ("a city near Paris", "Paris"),
    ("Lyon and Paris are cities", "Paris"),
    ("Malaysian ringgit, not the Indonesian rupiah", "rupiah"),
    ("Indian rupee, unlike the rupiah", "rupiah"),
    ("Indonesian rupiah notes are", "rupiah"),
    ("It is not rupiah.", "rupiah"),
)


class ContainsBounded(unittest.TestCase):
    def test_cases(self):
        for text, answer, expected in BOUNDED:
            with self.subTest(text=text, answer=answer):
                self.assertEqual(contains_bounded(text, answer), expected)

    def test_empty_answer(self):
        self.assertFalse(contains_bounded("anything", "   "))


class AssertsAnswer(unittest.TestCase):
    def test_kept_cases(self):
        for text, answer, expected in STRICT_KEPT:
            with self.subTest(text=text, answer=answer):
                self.assertEqual(asserts_answer(text, answer), expected)

    def test_now_accepted(self):
        for text, answer in NOW_ACCEPTED:
            with self.subTest(text=text):
                self.assertTrue(asserts_answer(text, answer))

    def test_rejected(self):
        for text, answer in REJECTED:
            with self.subTest(text=text):
                self.assertFalse(asserts_answer(text, answer))

    def test_strict_implies_loose(self):
        for text, answer, *_ in STRICT_KEPT + NOW_ACCEPTED + REJECTED:
            if asserts_answer(text, answer):
                with self.subTest(text=text):
                    self.assertTrue(contains_bounded(text, answer))


if __name__ == "__main__":
    unittest.main()
