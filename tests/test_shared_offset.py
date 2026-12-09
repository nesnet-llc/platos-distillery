"""The echo+Δ sanity check tolerates float32 rounding at deep-layer scale. Run: python -m unittest discover tests"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import distill as st  # noqa: E402


def _big_vectors(seed=0, n=40, d=2048):
    rng = np.random.default_rng(seed)
    echo = rng.normal(scale=50, size=(n, d)).astype(np.float32)
    mapped = rng.normal(scale=50, size=(n, d)).astype(np.float32)
    # Deep layers have a few huge channels.
    echo[:, 7] += 3000
    mapped[:, 11] -= 9000
    return echo, mapped


class SharedOffsetTest(unittest.TestCase):
    def test_deep_layer_scale_passes(self):
        echo, mapped = _big_vectors()
        records = [{"index": i, "answer": f"a{i}", "subject": ""} for i in range(len(echo))]
        by_answer = {st.normalize_text(f"a{i}"): {"keys": {"21": echo[i]}} for i in range(len(echo))}
        mapped_by_index = {i: mapped[i] for i in range(len(echo))}
        # Raised before the scaled tolerance: max abs about 2e-4.
        st.mean_donor_echo_delta(records, mapped_by_index, by_answer, 21)

    def test_a_real_offset_error_still_trips(self):
        echo, mapped = _big_vectors(1)
        delta = (mapped.astype(np.float64) - echo).mean(axis=0).astype(np.float32)
        z_star = (echo + delta).astype(np.float32)
        z_star[3, 100] += 0.5
        with self.assertRaises(RuntimeError):
            st._check_shared_offset(echo, mapped, delta, z_star, list(range(len(echo))))


if __name__ == "__main__":
    unittest.main()
