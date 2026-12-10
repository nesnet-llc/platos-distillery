"""The target-alone bake check stops generating once it names the gold answer."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import distill as st  # noqa: E402


class NumberWordTokenizer:
    """Token n is the word "wn"; 0 is end of text and padding."""

    is_fast = True
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        ids = [int(word[1:]) for word in text.split()]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        words = [f"w{int(i)}" for i in ids if not (skip_special_tokens and int(i) == 0)]
        return "".join(" " + word for word in words)

    def batch_decode(self, rows, skip_special_tokens=True):
        return [self.decode(row, skip_special_tokens) for row in rows]


def _model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    return LlamaForCausalLM(config).eval()


class NamesGoldAnswerTest(unittest.TestCase):
    def test_needs_a_character_after_the_answer(self):
        self.assertFalse(st._names_gold_answer(" Budapest", "Budapest"))
        self.assertTrue(st._names_gold_answer(" Budapest.", "Budapest"))
        self.assertTrue(st._names_gold_answer(" Budapest is", "Budapest"))

    def test_a_longer_word_is_not_the_answer(self):
        self.assertFalse(st._names_gold_answer(" Parisian", "Paris"))
        self.assertTrue(st._names_gold_answer(" Paris,", "Paris"))

    def test_other_answers_do_not_stop(self):
        self.assertFalse(st._names_gold_answer(" Lyon is a city.", "Paris"))
        self.assertFalse(st._names_gold_answer("", "Paris"))


class GenerateStopTest(unittest.TestCase):
    def setUp(self):
        self.model = _model()
        self.tok = NumberWordTokenizer()
        self.prompt = "w5 w7 w9"

    def _generate(self, stop=None):
        return st.generate_texts(
            self.model, self.tok, [self.prompt], 12, 0, stop_at_answers=stop
        )[0]

    def test_stops_one_token_after_the_answer(self):
        full = self._generate()
        words = full.split()
        self.assertGreaterEqual(len(words), 5, full)
        # The first word that does not appear earlier in the continuation.
        at = next(i for i in range(2, len(words) - 1) if words[i] not in words[:i])
        stopped = self._generate([(words[at], "")])
        self.assertEqual(stopped, "".join(" " + w for w in words[: at + 2]))
        self.assertTrue(full.startswith(stopped))

    def test_batch_rows_stop_on_their_own(self):
        prompts = [self.prompt, "w3 w11"]
        full = st.generate_texts(self.model, self.tok, prompts, 12, 0)
        words = full[0].split()
        at = next(i for i in range(2, len(words) - 1) if words[i] not in words[:i])
        stopped = st.generate_texts(
            self.model, self.tok, prompts, 12, 0,
            stop_at_answers=[(words[at], ""), ("w99", "")],
        )
        self.assertEqual(stopped[0], "".join(" " + w for w in words[: at + 2]))
        self.assertEqual(stopped[1], full[1])

    def test_without_the_answer_runs_to_the_end(self):
        full = self._generate()
        self.assertEqual(self._generate([("w99", "")]), full)

    def test_one_stop_answer_per_prompt(self):
        with self.assertRaises(ValueError):
            st.generate_texts(self.model, self.tok, [self.prompt], 4, 0, stop_at_answers=[])


class _Model:
    """Stands in for a model; only used as a weak-ref key."""


class ScoreBakeTryStopTest(unittest.TestCase):
    def test_every_prompt_stops_at_its_own_answer(self):
        facts = [
            {"prompt": f"p{i}", "subject": f"s{i}", "answer": f"a{i}", "relation": "r"}
            for i in range(4)
        ]
        calls = []

        def fake_generate(_model, _tok, prompts, _max_new, _batch, **kw):
            calls.append((list(prompts), kw.get("stop_at_answers")))
            return ["yes" for _ in prompts]

        with mock.patch.object(st, "generate_texts", side_effect=fake_generate), \
                mock.patch.object(st, "_judge_hit", side_effect=lambda text, _a, **_k: text == "yes"), \
                mock.patch("builtins.print"):
            st.score_bake_try(
                _Model(), None, facts, 0, "p0", 16, 8, heading="test", target_gate=True
            )
        self.assertEqual(calls[0], (["p0"], [("a0", "r")]))
        self.assertGreater(len(calls), 1)
        for prompts, stop in calls[1:]:
            self.assertEqual(stop, [(f"a{p[1:]}", "r") for p in prompts])


if __name__ == "__main__":
    unittest.main()
