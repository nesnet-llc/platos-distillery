"""CPU checks for {subject} in echo prompt templates."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402
import viz_server  # noqa: E402


class PromptSubjectTest(unittest.TestCase):
    def test_template_accepts_subject_and_rejects_other_fields(self):
        st.check_prompt_template("The capital of {subject} is {answer}")
        st.check_prompt_template("Who wrote {subject}?")
        st.check_prompt_template("{question} {answer}")
        with self.assertRaises(SystemExit):
            st.check_prompt_template("The capital of {subject} is {city}")
        with self.assertRaises(SystemExit):
            st.check_prompt_template("No placeholder here")

    def test_fill_uses_the_fact_subject(self):
        filled = st.fill_prompt_template(
            "The capital of {subject} is {answer}",
            "Paris",
            "France's capital city is",
            "France",
        )
        self.assertEqual(filled, "The capital of France is Paris")
        with self.assertRaises(RuntimeError):
            st.fill_prompt_template("The capital of {subject} is {answer}", "Paris", "", "")

    def test_subject_templates_do_not_share_an_answer(self):
        records = [
            {"subject": "France", "answer": "Paris", "prompt": "France's capital is"},
            {"subject": "Texas", "answer": "Paris", "prompt": "Texas's city is"},
            {"subject": "France", "answer": "Paris", "prompt": "The capital of France is"},
        ]
        shared = st.distinct_echo_rows(records)
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0]["question"], "France's capital is")
        split = st.distinct_echo_rows(records, by_subject=True)
        self.assertEqual(
            [(row["subject"], row["question"]) for row in split],
            [("France", "France's capital is"), ("Texas", "Texas's city is")],
        )

    def test_echo_lookup_uses_subject_only_when_the_map_does(self):
        france = np.array([1.0, 0.0], dtype=np.float32)
        texas = np.array([0.0, 1.0], dtype=np.float32)
        by_subject = {
            st._echo_cache_key("Paris", "France", True): {
                "keys": {"5": france},
                "by_subject": True,
            },
            st._echo_cache_key("Paris", "Texas", True): {
                "keys": {"5": texas},
                "by_subject": True,
            },
        }
        np.testing.assert_array_equal(
            st._echo_state("Paris", by_subject, 5, "Texas"),
            texas,
        )
        by_answer = {st.normalize_text("Paris"): {"keys": {"5": france}}}
        np.testing.assert_array_equal(
            st._echo_state("Paris", by_answer, 5, "Texas"),
            france,
        )

    def test_dashboard_lists_a_subject_template(self):
        templates = viz_server.prompt_templates(
            [
                {"template": "Who wrote {subject}?"},
                "The capital of {subject} is {answer}",
                {"template": "{answer}"},
            ]
        )
        self.assertEqual(
            templates,
            [
                "Who wrote {subject}?",
                "The capital of {subject} is {answer}",
                "{answer}",
            ],
        )
        self.assertIsNone(viz_server.prompt_templates(["The capital of {place} is {answer}"]))


if __name__ == "__main__":
    unittest.main()
