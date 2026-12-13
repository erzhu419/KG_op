"""Soundness tests for all 5 H1 mechanism ablations against brute-force optima."""
from itertools import combinations
from time import process_time
import unittest

import numpy as np

from ckp_phase1.ablation import ABLATIONS, solve_ablation
from ordered.warm import exact_score, warm


class TestH1Ablations(unittest.TestCase):
    def test_all_five_ablations_bruteforce_soundness(self):
        rng = np.random.default_rng(4444)
        for trial in range(12):
            n = 7 if trial < 6 else 8
            C = rng.integers(0, 20, size=n, dtype=np.int64)
            P = np.zeros((n, n), dtype=np.int64)
            for i, j in combinations(range(n), 2):
                if rng.random() < 0.7:
                    P[i, j] = int(rng.integers(0, 20))
            D = np.zeros((n, n, n), dtype=np.int64)
            for i, j, k in combinations(range(n), 3):
                if rng.random() < 0.7:
                    D[i, j, k] = int(rng.integers(0, 25))
            W = rng.integers(5, 25, size=n, dtype=np.int64)
            B = int(W.sum() * (0.4 + 0.1 * (trial % 4)))
            opt = 0
            for mask in range(1 << n):
                bits = [(mask >> i) & 1 for i in range(n)]
                if int(np.dot(W, bits)) <= B:
                    opt = max(opt, exact_score(C, P, D, W, B, bits))
            wbits, wscore = warm(C, P, D, W, B)
            for mode in ABLATIONS:
                out = solve_ablation(mode, C, P, D, W, B,
                                     deadline=process_time() + 5.0,
                                     warm_bits=list(wbits), warm_score=wscore,
                                     finish_reserve=0.2)
                self.assertGreaterEqual(out['certified_upper'], opt, f'{mode} trial {trial}')
                self.assertLessEqual(out['best_score'], opt)
                self.assertEqual(exact_score(C, P, D, W, B, out['best_bits']), out['best_score'])


if __name__ == '__main__':
    unittest.main()
