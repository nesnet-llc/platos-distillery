"""CPU check that the no-donor Δ matches the donor Δ. Run: python -m unittest discover tests"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402


class NoDonorDeltaTest(unittest.TestCase):
    def test_own_keys_give_the_donor_delta(self):
        # The Procrustes map is fit on the same facts Δ averages over, so the
        # mean mapped donor key is the recipient's mean key and Δ is the same.
        rng = np.random.default_rng(0)
        n, d_donor, d_rec = 12, 6, 8
        records = []
        echo_by_answer = {}
        for i in range(n):
            answer = f"answer {i}"
            records.append(
                {
                    "index": i,
                    "answer": answer,
                    "keys": {"7": rng.normal(size=d_rec).astype(np.float32)},
                }
            )
            echo_by_answer[st.normalize_text(answer)] = {
                "keys": {"5": rng.normal(size=d_rec).astype(np.float32)}
            }
        donor = {
            i: {"keys": {"5": rng.normal(size=d_donor).astype(np.float32)}} for i in range(n)
        }
        Z_A = st.keys_matrix([donor[r["index"]] for r in records], 5)
        Z_B = st.keys_matrix(records, 7)
        mu_A, mu_B, R, s = st.fit_procrustes(Z_A, Z_B)
        mapped = st._mapped_donor_keys((records,), donor, 5, mu_A, mu_B, R, s)
        with_donor = st.mean_donor_echo_delta(records, mapped, echo_by_answer, 5)
        own = st._own_recipient_keys((records,), 7)
        no_donor = st.mean_donor_echo_delta(records, own, echo_by_answer, 5)
        np.testing.assert_allclose(no_donor, with_donor, rtol=1e-5, atol=1e-5)

    def test_large_keys_keep_one_shared_offset(self):
        rng = np.random.default_rng(0)
        echo = rng.normal(scale=4000, size=(24, 32)).astype(np.float32)
        mapped = rng.normal(scale=4000, size=(24, 32)).astype(np.float32)
        records = [
            {"index": i, "answer": f"a{i}", "subject": f"s{i}"} for i in range(len(echo))
        ]
        by_answer = {
            st.normalize_text(f"a{i}"): {"keys": {"5": echo[i]}} for i in range(len(echo))
        }
        own = {i: mapped[i] for i in range(len(echo))}
        delta = st.mean_donor_echo_delta(records, own, by_answer, 5)
        self.assertEqual(delta.dtype, np.float32)
        self.assertEqual(delta.shape, (32,))


if __name__ == "__main__":
    unittest.main()
