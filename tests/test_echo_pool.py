"""CPU checks for --echo-pool and --echo-scale. Run: python -m unittest discover tests"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402


class WordTokenizer:
    """One token per word or punctuation mark, with character offsets."""

    is_fast = True
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        ids, offsets = [], []
        for match in re.finditer(r"\w+|[^\w\s]", text):
            ids.append(1 + (sum(map(ord, match.group())) % 95))
            offsets.append(match.span())
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


class SlowWordTokenizer(WordTokenizer):
    is_fast = False

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        if return_offsets_mapping:
            raise NotImplementedError
        return super().__call__(text, add_special_tokens)


def tiny_model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=100,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(config).eval()


class AnswerSpanTest(unittest.TestCase):
    def test_span_is_the_last_answer_field(self):
        prompt, span = st.fill_prompt_with_answer_span(
            "{question} the {answer}", "Saint Paul", "The capital of Minnesota is"
        )
        self.assertEqual(prompt, "The capital of Minnesota is the Saint Paul")
        self.assertEqual(prompt[span[0] : span[1]], "Saint Paul")
        prompt, span = st.fill_prompt_with_answer_span("{answer}, {answer}", "Bern", "")
        self.assertEqual(span, (6, 10))

    def test_template_without_answer_has_no_span(self):
        prompt, span = st.fill_prompt_with_answer_span("About {subject}", "Bern", "", "Switzerland")
        self.assertEqual(prompt, "About Switzerland")
        self.assertIsNone(span)

    def test_token_indices_fast_and_slow_agree(self):
        prompt, span = st.fill_prompt_with_answer_span(
            "The answer is {answer}.", "Ludwig van Beethoven", ""
        )
        self.assertEqual(st.answer_token_indices(WordTokenizer(), prompt, span), [3, 4, 5])
        self.assertEqual(st.answer_token_indices(SlowWordTokenizer(), prompt, span), [3, 4, 5])
        self.assertIsNone(st.answer_token_indices(WordTokenizer(), prompt, None))


class PooledKeysTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.tok = WordTokenizer()
        rows = [("Paris", "q one"), ("Ludwig van Beethoven", "a much longer question here")]
        filled = [
            st.fill_prompt_with_answer_span("{question} the {answer}", a, q) for a, q in rows
        ]
        self.prompts = [p for p, _ in filled]
        self.spans = [s for _, s in filled]

    def _hidden(self, prompt):
        ids = torch.tensor([self.tok(prompt)["input_ids"]])
        with torch.inference_mode():
            out = self.model(input_ids=ids, output_hidden_states=True)
        return [h[0].numpy() for h in out.hidden_states[1:]]

    def test_mean_pools_every_answer_token(self):
        keys, counts = st.pooled_token_keys(
            self.model, self.tok, self.prompts, self.spans, "mean", batch_size=8
        )
        self.assertEqual(counts, [1, 3])
        hidden = self._hidden(self.prompts[1])
        for layer in range(3):
            np.testing.assert_allclose(
                keys[1][str(layer)], hidden[layer][-3:].mean(axis=0), rtol=1e-4, atol=1e-5
            )

    def test_first_last_reads_two_tokens(self):
        keys, counts = st.pooled_token_keys(
            self.model, self.tok, self.prompts, self.spans, "first-last", batch_size=8
        )
        self.assertEqual(counts, [1, 2])
        hidden = self._hidden(self.prompts[1])
        want = (hidden[2][-3] + hidden[2][-1]) / 2
        np.testing.assert_allclose(keys[1]["2"], want, rtol=1e-4, atol=1e-5)

    def test_one_token_answer_matches_the_last_token_echo(self):
        last = st.last_token_keys(self.model, self.tok, self.prompts, batch_size=8)
        for pool in ("mean", "first-last"):
            keys, _counts = st.pooled_token_keys(
                self.model, self.tok, self.prompts, self.spans, pool, batch_size=8
            )
            np.testing.assert_allclose(keys[0]["1"], last[0]["1"], rtol=1e-5, atol=1e-6)

    def test_missing_span_reads_the_last_token(self):
        last = st.last_token_keys(self.model, self.tok, self.prompts, batch_size=8)
        keys, counts = st.pooled_token_keys(
            self.model, self.tok, self.prompts, [None, None], "mean", batch_size=8
        )
        self.assertEqual(counts, [0, 0])
        np.testing.assert_allclose(keys[1]["2"], last[1]["2"], rtol=1e-5, atol=1e-6)


class EchoScaleTest(unittest.TestCase):
    def test_scale_keeps_delta_and_stretches_the_answer_part(self):
        rng = np.random.default_rng(0)
        records, by_answer, own = [], {}, {}
        for i in range(6):
            answer = f"answer {i % 4}"
            records.append({"index": i, "answer": answer, "subject": f"s{i}"})
            own[i] = rng.normal(size=8).astype(np.float32)
            by_answer.setdefault(
                st.normalize_text(answer), {"keys": {"5": rng.normal(size=8).astype(np.float32)}}
            )
        before = {k: v["keys"]["5"].copy() for k, v in by_answer.items()}
        delta_before = st.mean_donor_echo_delta(records, own, by_answer, 5)
        mean = np.mean([before[st.normalize_text(r["answer"])] for r in records], axis=0)
        st.scale_echo_answer_part([{"by_answer": by_answer}], records, 2.0)
        delta_after = st.mean_donor_echo_delta(records, own, by_answer, 5)
        np.testing.assert_allclose(delta_after, delta_before, rtol=1e-4, atol=1e-5)
        for key, row in by_answer.items():
            np.testing.assert_allclose(
                row["keys"]["5"], mean + 2.0 * (before[key] - mean), rtol=1e-4, atol=1e-5
            )

    def test_flags(self):
        self.assertEqual(st.parse_args([]).echo_pool, "mean")
        self.assertEqual(st.parse_args([]).echo_scale, 1.0)
        args = st.parse_args(["--echo-pool", "last", "--echo-scale", "2"])
        self.assertEqual((args.echo_pool, args.echo_scale), ("last", 2.0))


if __name__ == "__main__":
    unittest.main()
