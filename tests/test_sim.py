"""Tests for the cache simulators in scripts/expert_analyze.py and scripts/expert_sim.py."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from expert_analyze import Trace, reuse, sim_belady, sim_lfu, sim_lru, sim_static, skew  # noqa: E402
from expert_sim import simulate  # noqa: E402


def make_trace(routes, n_expert=4, k=2):
    meta = {"model": "test.gguf", "n_layer": len(routes), "n_expert": n_expert, "n_expert_used": k,
            "expert_bytes": len(routes) * n_expert * 1_000_000, "other_bytes": 0, "token_embd_bytes": 0}
    return Trace("test", meta, routes)


class CachePolicies(unittest.TestCase):
    seq = [(0, 1), (0, 1), (2, 3), (0, 1), (2, 3)]

    def test_lru_counts_repeats(self):
        self.assertEqual(sim_lru(self.seq, 2), 2)   # only the immediate repeat hits
        self.assertEqual(sim_lru(self.seq, 4), 6)   # everything fits after first use

    def test_lfu_keeps_frequent(self):
        self.assertEqual(sim_lfu(self.seq, 4), 6)

    def test_static_hot_set(self):
        self.assertEqual(sim_static(self.seq, 2, [0, 1, 2, 3]), 6)   # 0 and 1 appear in 3 tokens

    def test_belady_is_an_upper_bound(self):
        rng = random.Random(7)
        seq = [tuple(rng.sample(range(8), 2)) for _ in range(300)]
        for n in (2, 4, 6):
            best = sim_belady(seq, n)
            self.assertGreaterEqual(best, sim_lru(seq, n))
            self.assertGreaterEqual(best, sim_lfu(seq, n))


class TraceStats(unittest.TestCase):
    def test_uniform_skew_and_reuse(self):
        routes = [[(t % 4, (t + 1) % 4) for t in range(400)]]
        tr = make_trace(routes)
        s = skew(tr, tops=(2, 4))
        self.assertAlmostEqual(s["top4"], 1.0)
        self.assertAlmostEqual(s["top2"], 0.5)
        self.assertAlmostEqual(reuse(tr, 1), 0.5)   # one of two experts carries over each step

    def test_simulate_full_cache_has_no_demand_reads_after_warmup(self):
        routes = [[(0, 1)] * 50, [(2, 3)] * 50]
        r = simulate(make_trace(routes), n=4, m=0, kind="cooc", compute_ms=1.0, bw_gbs=4.0)
        self.assertGreater(r["hit"], 0.95)


if __name__ == "__main__":
    unittest.main()
