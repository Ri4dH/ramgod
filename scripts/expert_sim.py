#!/usr/bin/env python3
"""Cache + prefetch simulator for MoE expert streaming (step 3).

Replays expert traces token by token, layer by layer:
  * a per-layer LFU cache of N experts (what stays in RAM)
  * optional prefetch: once layer L has routed token t, predict layer L+1's experts and start reading
    the m best guesses that are not cached
  * a timing model: per layer, compute takes `compute_ms`; demand misses stall at the SSD rate;
    prefetch reads overlap the compute of the current layer, and whatever doesn't fit adds a stall

Predictors for layer L+1 at token t (online, learned from tokens seen so far):
  cooc   experts at L+1 that co-occurred most with token t's experts at L
  prev   token t-1's experts at L+1
  mix    cooc score + recency bonus for token t-1's experts

Usage: expert_sim.py traces/prose traces/code ... [--sizes 8,10,12] [--m 0,2,4,8]
       [--compute-ms 2.0] [--bw 4.3] [--report docs/reports/expert-sim.md]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from expert_analyze import Trace, load  # noqa: E402


class LFU:
    def __init__(self, n: int):
        self.n, self.cache, self.count, self.last = n, set(), Counter(), {}

    def touch(self, experts, t):
        for e in experts:
            self.count[e] += 1
            self.last[e] = t

    def insert(self, e, protect):
        if e in self.cache:
            return
        if len(self.cache) >= self.n:
            cands = [x for x in self.cache if x not in protect]
            if not cands:
                return
            self.cache.remove(min(cands, key=lambda x: (self.count[x], self.last.get(x, -1))))
        self.cache.add(e)


def predict(kind, cooc_row_sets, prev_next, cur, n_expert):
    """Return experts of the next layer ranked best-first."""
    score = Counter()
    if kind in ("cooc", "mix"):
        for a in cur:
            score.update(cooc_row_sets[a])
    if kind in ("prev", "mix"):
        bonus = 1e9 if kind == "prev" else max(score.values(), default=1) * 0.5
        for e in prev_next:
            score[e] += bonus
    return [e for e, _ in score.most_common(n_expert)]


def simulate(tr: Trace, n: int, m: int, kind: str, compute_ms: float, bw_gbs: float) -> dict:
    L, T, eb = tr.n_layer, tr.n_tokens, tr.expert_bytes
    caches = [LFU(n) for _ in range(L)]
    cooc = [[Counter() for _ in range(tr.n_expert)] for _ in range(L)]   # cooc[L][a][b]: a at L, b at L+1
    io_ms = eb / (bw_gbs * 1e9) * 1e3                                    # ms to read one expert
    demand = prefetched = useful = 0
    total_ms = 0.0
    for t in range(T):
        incoming: set[int] = set()        # experts prefetched for this layer by the previous layer
        carry_ms = 0.0                    # prefetch I/O still running when this layer starts
        for l in range(L):
            cur = tr.routes[l][t]
            c = caches[l]
            miss = [e for e in cur if e not in c.cache]
            useful += sum(e in incoming for e in cur)
            demand_here = len(miss)
            demand += demand_here
            c.touch(cur, t)
            for e in miss:
                c.insert(e, set(cur))
            # wait for in-flight prefetch, then read demand misses, then compute
            layer_ms = carry_ms + demand_here * io_ms + compute_ms
            carry_ms = 0.0
            incoming = set()
            if l + 1 < L:
                if m > 0 and t > 0:
                    prev_next = tr.routes[l + 1][t - 1]
                    ranked = predict(kind, cooc[l], prev_next, cur, tr.n_expert)
                    nxt = caches[l + 1]
                    picks = [e for e in ranked if e not in nxt.cache][:m]
                    for e in picks:
                        nxt.insert(e, set())
                    incoming = set(picks)
                    prefetched += len(picks)
                    carry_ms = max(0.0, len(picks) * io_ms - compute_ms)   # overlaps this layer's compute
                for a in cur:                                              # learn after predicting
                    cooc[l][a].update(tr.routes[l + 1][t])
            total_ms += layer_ms
    acc = T * L * tr.k
    return {"n": n, "m": m, "kind": kind if m else "-", "demand_mb": demand * eb / 1e6 / T,
            "prefetch_mb": prefetched * eb / 1e6 / T, "useful": useful / prefetched if prefetched else 0.0,
            "hit": 1 - demand / acc, "ms_tok": total_ms / T,
            "ram_gb": (n * L * eb + tr.meta["other_bytes"]) / 1e9}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--sizes", default="8,10,12")
    ap.add_argument("--m", default="0,2,4,8", help="prefetch widths (experts per layer)")
    ap.add_argument("--kinds", default="cooc,prev,mix")
    ap.add_argument("--compute-ms", type=float, default=2.0, help="compute per layer per token (ms)")
    ap.add_argument("--bw", type=float, default=4.3, help="SSD read rate for expert reads (GB/s)")
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]
    ms = [int(x) for x in a.m.split(",")]
    kinds = a.kinds.split(",")
    lines = ["# Cache + prefetch simulation", "",
             f"LFU cache of N experts per layer; prefetch m experts for layer L+1 once layer L has routed. "
             f"Timing: {a.compute_ms:g} ms compute per layer, expert reads at {a.bw:g} GB/s, "
             f"prefetch overlaps one layer of compute.", ""]
    for p in a.traces:
        tr = load(p, "all")
        lines += [f"## {tr.name} ({tr.n_tokens} tokens)", "",
                  "| N | m | Predictor | RAM GB | Hit rate | Demand MB/tok | Prefetch MB/tok | Prefetch useful | ms/token | tok/s |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for n in sizes:
            for m in ms:
                for kind in (kinds if m else ["-"]):
                    r = simulate(tr, n, m, kind, a.compute_ms, a.bw)
                    lines.append(f"| {n} | {m} | {r['kind']} | {r['ram_gb']:.1f} | {r['hit']:.1%} | {r['demand_mb']:,.0f} | "
                                 f"{r['prefetch_mb']:,.0f} | {r['useful']:.0%} | {r['ms_tok']:,.0f} | {1e3 / r['ms_tok']:.2f} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.report:
        a.report.write_text(text)
        print(f"wrote {a.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
