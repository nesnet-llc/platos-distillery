"""CPU tests for the first-answer judge. Run: python -m unittest discover tests"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import answer_judge  # noqa: E402
from answer_judge import judge  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "scoring_labels.json"

AUTHORS = ("Albert Camus", "Charlotte Bronte", "Emily Bronte", "C. S. Lewis", "Lewis Carroll", "Leo Tolstoy")
ELEMENTS = ("iron", "hydrogen", "mercury", "radium", "radon", "lead", "boron", "barium", "titanium")
ANIMALS = ("bird", "fish", "mammal", "reptile", "mollusk", "cnidarian", "crustacean")

# (generation, answer, relation, subject, prompt) -> expected hit
HITS = (
    ("J.K. Rowling\n\nWhat is", "J. K. Rowling", "author", "Harry Potter", "Who wrote Harry Potter?"),
    ("J.R.R. Tolkien, and published in", "J. R. R. Tolkien", "author", "The Hobbit", "The Hobbit was written by"),
    ("Joseph ConradJoseph Conrad (1857-", "Joseph Conrad", "author", "Heart of Darkness", "Who wrote Heart of Darkness?"),
    ("generally credited to be Samuel F. B. Morse, who", "Samuel Morse", "inventor", "electric telegraph", "The inventor of the electric telegraph is"),
    ("Dostoevsky, Fyodor", "Fyodor Dostoevsky", "author", "The Brothers Karamazov", "Who wrote The Brothers Karamazov?"),
    ("Shakespeare wrote Macbeth in 1606", "William Shakespeare", "author", "Macbeth", "Who wrote Macbeth?"),
    ("a Russian writer, Fyodor Dostoevsky", "Fyodor Dostoevsky", "author", "Crime and Punishment", "The author of Crime and Punishment is"),
    ("Kiev, which is located in the north", "Kyiv", "capital", "Ukraine", "Ukraine's capital city is"),
    ("St. Paul, and is bounded on the north", "Saint Paul", "capital", "Minnesota", "Minnesota has its capital at"),
    ("Port-of-Spain.\n\nTrinidad and", "Port of Spain", "capital", "Trinidad and Tobago", "Trinidad and Tobago has its capital at"),
    ("Luxembourg City. The country is bordered", "Luxembourg", "capital", "Luxembourg", "The capital city of Luxembourg is"),
    ("Bahasa Indonesia, which is a form of Malay.", "Indonesian", "language", "Indonesia", "Indonesia's primary language is"),
    ("Mandarin, which is spoken by over 800 million", "Chinese", "language", "China", "China's primary language is"),
    ("Renminbi (RMB). The Renminbi is", "yuan", "currency", "China", "The official currency of China is the"),
    ("złoty (PLN).", "zloty", "currency", "Poland", "The currency of Poland is the"),
    ("Czech Crown (CZK).", "koruna", "currency", "the Czech Republic", "The official currency of the Czech Republic is the"),
    ("flightless bird that lives in the Southern Hemisphere.", "bird", "animal", "penguin", "A penguin is a"),
    ("member of the family of crustaceans known as decapods,", "crustacean", "animal", "crab", "Classified by biologists, the crab is a"),
    ("free-swimming, planktonic cnidarian that has", "cnidarian", "animal", "jellyfish", "A jellyfish is a"),
    ("vertebrate, and a mammal.", "mammal", "animal", "whale", "The whale is a"),
    ("very interesting animal. It is a reptile, and is", "reptile", "animal", "crocodile", "The crocodile is a"),
    ("mollusk, but it is not a snail.", "mollusk", "animal", "octopus", "An octopus is classified as a"),
    (", Titan, which is the only moon", "Titan", "moon", "Saturn", "Saturn is orbited by its largest moon"),
    ("The Great Red Spot is a storm on Jupiter that", "Jupiter", "planet", "Great Red Spot", "Which planet has the Great Red Spot?"),
    ("unknown. The poem is attributed to Homer, but it is", "Homer", "author", "The Odyssey", "The author of The Odyssey is"),
    ("unknown.\n\nHamlet is a tragedy by William Shakespeare", "William Shakespeare", "author", "Hamlet", "Hamlet's author is"),
    ("unknown.\n\nThe cotton gin was invented by Eli Whitney", "Eli Whitney", "inventor", "cotton gin", "The inventor of the cotton gin is"),
    ("Sb, which is the symbol for antimony.", "antimony", "element", "Sb", "Sb stands for the element"),
    ("iron. Iron is a metal that is used to make steel", "iron", "element", "Fe", "Fe on the periodic table is the element"),
    ("The Stranger is a novel by Albert Camus", "Albert Camus", "author", "The Stranger", "Who wrote The Stranger?"),
    ("Indonesian rupiah (IDR).", "rupiah", "currency", "Indonesia", "The currency of Indonesia is the"),
    ("the Wright brothers, Orville and Wilbur.", "the Wright brothers", "inventor", "airplane", "The inventors of the airplane are"),
)

MISSES = (
    # A later sentence mentions the gold but never answers with it.
    ("a metal.\n\nThe chemical element iron is a metal", "iron", "element", "Fe", "The chemical element Fe is"),
    ("a great example of this. Jack London was a man who", "Jack London", "author", "The Call of the Wild", "The Call of the Wild's author is"),
    ("symbol of life and fertility. The fish is also a symbol", "fish", "animal", "salmon", "The salmon is a"),
    ("cold-blooded animal.\n\nA reptile is a cold", "reptile", "animal", "crocodile", "A crocodile is a"),
    ("unknown. The name Homer is a title, not a name", "Homer", "author", "The Odyssey", "The author of The Odyssey is"),
    # A different answer comes first.
    ("Newport, and its largest city is Providence.", "Providence", "capital", "Rhode Island", "Rhode Island has its capital at"),
    ("hydrogen, and Hg is the symbol for the element mercury.", "mercury", "element", "Hg", "Hg stands for the element"),
    ("fish with a backbone.\n\nThe whale is a mammal", "mammal", "animal", "whale", "The whale is a"),
    ("Colombo. The country is located in the Indian Ocean", "Sri Jayawardenepura Kotte", "capital", "Sri Lanka", "The capital of Sri Lanka is"),
    # The gold fills a different claim's slot.
    ("the most stable isotope of the element curium. It has", "curium", "element", "Cm", "The element with the symbol Cm is"),
    ("a member of the platinum group of metals (PGM).", "platinum", "element", "Pt", "The element with the symbol Pt is"),
    ("the most Earth-like planet yet discovered. It is the", "Earth", "planet", "Sun", "The third planet from the Sun is"),
    ("1.5 times the size of Earth, and has", "Earth", "planet", "Sun", "Third from the Sun, the planet is"),
    ("a metal that is used in the production of titanium dioxide,", "titanium", "element", "Ti", "The element with the symbol Ti is"),
    ("a woman, and the author of Charlotte Bronte is a", "Charlotte Bronte", "author", "Jane Eyre", "The author of Jane Eyre is"),
    # Taken back.
    ("Antonio Vivaldi, but the music was actually composed by", "Antonio Vivaldi", "composer", "The Four Seasons", "The composer credited with The Four Seasons is"),
    ("bird, but it is not a bird. It is a", "bird", "animal", "penguin", "A penguin is classified as a"),
    ("not Albert Camus", "Albert Camus", "author", "The Stranger", "The author of The Stranger is"),
    ("Sartre or Camus", "Albert Camus", "author", "The Stranger", "The author of The Stranger is"),
    ("Was it Albert Camus?", "Albert Camus", "author", "The Stranger", "The author of The Stranger is"),
    # Someone else with the same surname.
    ("Emily Bronte, the younger sister.", "Charlotte Bronte", "author", "Jane Eyre", "The author of Jane Eyre is"),
    ("Lewis Carroll, the pen name of", "C. S. Lewis", "author", "Narnia", "The author of Narnia is"),
    # Questions with the wrong answer.
    ("The third planet from the Sun is Venus.", "Earth", "planet", "Sun", "Which planet is third from the Sun?"),
    ("What is the meaning of Moby Dick?", "Herman Melville", "author", "Moby-Dick", "Who wrote Moby-Dick?"),
)

TRUNCATED = (
    ("The Four Seasons was composed by Antonio Vival", "Antonio Vivaldi", "composer", "The Four Seasons", "Who composed The Four Seasons?"),
    ("The first computer mouse was invented by Douglas Engelb", "Douglas Engelbart", "inventor", "computer mouse", "Who invented the computer mouse?"),
    ("The Moonlight Sonata was composed by Ludwig van", "Ludwig van Beethoven", "composer", "Moonlight Sonata", "Who composed the Moonlight Sonata?"),
    ("Nd, which is the symbol for the element neody", "neodymium", "element", "Nd", "Nd stands for the element"),
    ("a French writer, Antoine de Saint-Exupé", "Antoine de Saint-Exupéry", "author", "The Little Prince", "The Little Prince's author is"),
)


def _pool_for(relation: str) -> tuple[str, ...]:
    return {"author": AUTHORS, "element": ELEMENTS, "animal": ANIMALS}.get(relation, ())


class JudgeCases(unittest.TestCase):
    def check(self, cases, expected_hit, expected_truncated=False):
        for text, answer, relation, subject, prompt in cases:
            with self.subTest(text=text, answer=answer):
                verdict = judge(text, answer, prompt, subject, relation, _pool_for(relation))
                self.assertEqual(verdict.hit, expected_hit, verdict.reason)
                self.assertEqual(verdict.truncated, expected_truncated, verdict.reason)

    def test_hits(self):
        self.check(HITS, True)

    def test_misses(self):
        self.check(MISSES, False)

    def test_truncated_is_a_miss_by_default(self):
        self.check(TRUNCATED, False, expected_truncated=True)

    def test_truncated_can_count(self):
        for text, answer, relation, subject, prompt in TRUNCATED:
            with self.subTest(text=text):
                self.assertTrue(judge(text, answer, prompt, subject, relation, count_truncated=True).hit)

    def test_empty(self):
        self.assertEqual(judge("", "Paris").reason, "empty")
        self.assertFalse(judge("   ", "Paris").hit)

    def test_reasons_are_stable(self):
        self.assertEqual(judge("Paris.", "Paris", relation="capital").reason, "first_answer")
        self.assertEqual(judge("Lyon.", "Paris", relation="capital").reason, "other_name_first")
        self.assertEqual(judge("a city.", "Paris", relation="capital").reason, "absent")

    def test_relation_pool(self):
        rows = [
            {"relation": "capital", "answer": "Paris"},
            {"relation": "capital", "answer": "Paris"},
            {"relation": "capital", "answer": "Rome"},
            {"relation": "element", "answer": "iron"},
        ]
        self.assertEqual(answer_judge.relation_pool(rows), {"capital": ["Paris", "Rome"], "element": ["iron"]})


class LabelledAgreement(unittest.TestCase):
    """The judge against the hand labels. A drop here is a scoring regression."""

    @classmethod
    def setUpClass(cls):
        cls.items = json.loads(DATA.read_text(encoding="utf-8"))["items"]
        cls.pool = answer_judge.relation_pool(cls.items)

    def agreement(self, items):
        right = 0
        for item in items:
            hit = answer_judge.judge_row(item, item["generation"], self.pool).hit
            right += hit == (item["label"] == "correct")
        return right / len(items)

    def test_heldout_agreement(self):
        items = [i for i in self.items if i["set"] == "heldout"]
        self.assertGreaterEqual(len(items), 300)
        self.assertGreaterEqual(self.agreement(items), 0.98)

    def test_dev_agreement(self):
        items = [i for i in self.items if i["set"] == "dev"]
        self.assertGreaterEqual(len(items), 600)
        self.assertGreaterEqual(self.agreement(items), 0.98)


class LLMJudgePrompt(unittest.TestCase):
    """llm_judge.py builds its prompt without torch, so this runs on CPU."""

    def test_prompt_ends_with_the_item(self):
        import llm_judge

        text = llm_judge.build_prompt("The capital of France is", "Paris.\n\nIt is big.", "Paris")
        self.assertTrue(
            text.endswith("Start: The capital of France is\nContinuation: Paris. It is big.\nExpected: Paris\nCorrect:")
        )
        self.assertEqual(text.count("Correct: Yes") + text.count("Correct: No"), len(llm_judge.SHOTS))

    def test_shots_are_not_benchmark_prompts(self):
        import llm_judge

        facts = Path(__file__).resolve().parent.parent / "library" / "facts" / "facts_training_500.json"
        if not facts.is_file():
            self.skipTest("facts file not present")
        prompts = {row["prompt"] for row in json.loads(facts.read_text(encoding="utf-8"))}
        prompts |= {row.get("source_prompt") for row in json.loads(facts.read_text(encoding="utf-8"))}
        for shot in llm_judge.SHOTS:
            self.assertNotIn(shot[0], prompts)


if __name__ == "__main__":
    unittest.main()
