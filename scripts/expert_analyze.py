#!/usr/bin/env python3
"""Analyse expert routing traces written by expert_trace.

For each trace (<name>.csv + <name>.meta.json):
  * skew: how much of the routing the most-used experts take (uniform = N/n_expert)
  * reuse: share of a token's experts that the previous token also used (random = k/n_expert)
  * cache: per-layer expert cache of N slots (LRU, LFU, static hot set, Belady optimum):
           hit rate, SSD bytes per token, RAM needed, and an I/O-only tok/s bound

Usage: expert_analyze.py traces/prose traces/code ... [--phase prefill|gen|all] [--sizes 4,8,12,16]
       [--bw 2.0,0.415] [--report docs/reports/expert-trace.md]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Trace:
    name: str
    meta: dict
    routes: list[list[tuple[int, ...]]]   # routes[layer][token] = experts picked

    @property
    def n_layer(self) -> int: return self.meta["n_layer"]
    @property
    def n_expert(self) -> int: return self.meta["n_expert"]
    @property
    def k(self) -> int: return self.meta["n_expert_used"]
    @property
    def n_tokens(self) -> int: return len(self.routes[0])
    @property
    def expert_bytes(self) -> float: return self.meta["expert_bytes"] / (self.n_layer * self.n_expert)


def load(prefix: str, phase: str) -> Trace:
    meta = json.loads(Path(prefix + ".meta.json").read_text())
    rows: dict[int, dict[int, tuple[int, ...]]] = {}
    with open(prefix + ".csv") as f:
        for r in csv.DictReader(f):
            if phase != "all" and r["phase"] != phase:
                continue
            experts = tuple(int(r[f"e{i}"]) for i in range(meta["n_expert_used"]))
            rows.setdefault(int(r["layer"]), {})[int(r["token"])] = experts
    if not rows:
        raise SystemExit(f"{prefix}: no rows for phase {phase!r}")
    routes = [[rows[l][t] for t in sorted(rows[l])] for l in range(meta["n_layer"])]
    return Trace(Path(prefix).name + ("" if phase == "all" else f" ({phase})"), meta, routes)


# ---------------------------------------------------------------- statistics
def skew(tr: Trace, tops=(4, 8, 16)) -> dict[str, float]:
    """Average over layers of the routing share taken by the top-N experts, plus normalised entropy."""
    shares = {n: 0.0 for n in tops}
    ent = 0.0
    for layer in tr.routes:
        c = Counter(e for tok in layer for e in tok)
        total = sum(c.values())
        ranked = sorted(c.values(), reverse=True)
        for n in tops:
            shares[n] += sum(ranked[:n]) / total
        ent += -sum(v / total * math.log(v / total) for v in ranked) / math.log(tr.n_expert)
    out = {f"top{n}": shares[n] / tr.n_layer for n in tops}
    out["entropy"] = ent / tr.n_layer
    return out


def reuse(tr: Trace, window: int = 1) -> float:
    """Share of each token's experts already used by one of the previous `window` tokens."""
    hit = total = 0
    for layer in tr.routes:
        for t in range(window, len(layer)):
            recent = set().union(*layer[t - window:t])
            hit += sum(e in recent for e in layer[t])
            total += len(layer[t])
    return hit / total if total else 0.0


# ---------------------------------------------------------------- cache simulation
def sim_lru(seq, n):
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    for tok in seq:
        for e in tok:
            if e in cache:
                hits += 1
                cache.move_to_end(e)
        for e in tok:
            if e not in cache:
                if len(cache) >= n:
                    victim = next(x for x in cache if x not in tok)
                    del cache[victim]
                cache[e] = None
    return hits


def sim_lfu(seq, n):
    cache: set[int] = set()
    count: Counter = Counter()
    last: dict[int, int] = {}
    hits = 0
    for t, tok in enumerate(seq):
        for e in tok:
            count[e] += 1
            last[e] = t
            if e in cache:
                hits += 1
        for e in tok:
            if e not in cache:
                if len(cache) >= n:
                    victim = min((x for x in cache if x not in tok), key=lambda x: (count[x], last[x]))
                    cache.remove(victim)
                cache.add(e)
    return hits


def sim_static(seq, n, ranking):
    """Fixed hot set of the n top-ranked experts; everything else is read from SSD every time."""
    hot = set(ranking[:n])
    return sum(e in hot for tok in seq for e in tok)


def sim_belady(seq, n):
    """Optimal offline policy with bypass (upper bound): on a miss, evict the cached expert whose next
    use is furthest away, unless the missing expert's own next use is further still. In that case it
    is used from a scratch buffer and not cached."""
    nxt: list[dict[int, int]] = [dict() for _ in seq]
    upcoming: dict[int, int] = {}
    for t in range(len(seq) - 1, -1, -1):
        nxt[t] = dict(upcoming)
        for e in seq[t]:
            upcoming[e] = t
    cache: set[int] = set()
    hits = 0
    for t, tok in enumerate(seq):
        hits += sum(e in cache for e in tok)
        for e in tok:
            if e not in cache:
                if len(cache) >= n:
                    far = lambda x: nxt[t].get(x, math.inf)  # noqa: E731
                    victim = max((x for x in cache if x not in tok), key=far)
                    if far(e) >= far(victim):
                        continue
                    cache.remove(victim)
                cache.add(e)
    return hits


def ranking(traces: list[Trace], layer: int) -> list[int]:
    c = Counter(e for tr in traces for tok in tr.routes[layer] for e in tok)
    return [e for e, _ in c.most_common()]


def cache_table(tr: Trace, others: list[Trace], sizes: list[int]) -> list[dict]:
    rows = []
    total = tr.n_tokens * tr.k * tr.n_layer
    for n in sizes:
        if n < tr.k or n > tr.n_expert:
            continue
        hits = Counter()
        for l, seq in enumerate(tr.routes):
            hits["LRU"] += sim_lru(seq, n)
            hits["LFU"] += sim_lfu(seq, n)
            if others:
                hits["static, ranked on other texts"] += sim_static(seq, n, ranking(others, l))
            hits["static, ranked on this text (optimistic)"] += sim_static(seq, n, ranking([tr], l))
            hits["Belady + bypass (optimal bound)"] += sim_belady(seq, n)
        for policy, h in hits.items():
            miss = 1 - h / total
            rows.append({"n": n, "policy": policy, "hit": h / total,
                         "mb_tok": miss * tr.k * tr.n_layer * tr.expert_bytes / 1e6,
                         "ram_gb": (n * tr.n_layer * tr.expert_bytes + tr.meta["other_bytes"]) / 1e9})
    return rows


# ---------------------------------------------------------------- report
def report(traces: list[Trace], sizes: list[int], bws: list[float]) -> str:
    t0 = traces[0]
    no_cache_mb = t0.k * t0.n_layer * t0.expert_bytes / 1e6
    out = ["# Expert routing trace", "",
           f"Model: `{Path(t0.meta['model']).name}`: {t0.n_layer} layers, {t0.n_expert} experts, top-{t0.k}. "
           f"One expert = {t0.expert_bytes / 1e6:.2f} MB. Non-expert weights = {t0.meta['other_bytes'] / 1e9:.2f} GB "
           f"(+ {t0.meta['token_embd_bytes'] / 1e9:.2f} GB embeddings, one row per token).",
           f"With no expert cache, each token reads {no_cache_mb:,.0f} MB of experts.", "",
           "## Skew and reuse", "",
           f"Uniform routing would give top-4 = {4 / t0.n_expert:.0%}, top-8 = {8 / t0.n_expert:.0%}, "
           f"top-16 = {16 / t0.n_expert:.0%}, entropy = 1.00, reuse = {t0.k / t0.n_expert:.1%}.", "",
           "| Trace | Tokens | Top-4 share | Top-8 share | Top-16 share | Entropy | Reuse (prev token) | Reuse (prev 4) | Reuse (prev 16) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tr in traces:
        s = skew(tr)
        out.append(f"| {tr.name} | {tr.n_tokens} | {s['top4']:.0%} | {s['top8']:.0%} | {s['top16']:.0%} | "
                   f"{s['entropy']:.2f} | {reuse(tr, 1):.1%} | {reuse(tr, 4):.1%} | {reuse(tr, 16):.1%} |")
    bw_cols = " | ".join(f"I/O-only tok/s @ {b:g} GB/s" for b in bws)
    for tr in traces:
        others = [o for o in traces if o is not tr and "gen" not in o.name]
        out += ["", f"## Cache simulation: {tr.name}", "",
                "Per-layer cache of N experts. RAM = cached experts + non-expert weights. "
                "tok/s ignores compute and assumes expert reads run at the given SSD rate. "
                "Static sets start preloaded; the other policies start empty.", "",
                f"| N per layer | Policy | Hit rate | Expert MB read / token | RAM (GB) | {bw_cols} |",
                "|---:|---|---:|---:|---:|" + "---:|" * len(bws)]
        for r in cache_table(tr, others, sizes):
            speeds = " | ".join(f"{b * 1e3 / r['mb_tok']:.1f}" if r["mb_tok"] > 0 else "∞" for b in bws)
            out.append(f"| {r['n']} | {r['policy']} | {r['hit']:.1%} | {r['mb_tok']:,.0f} | {r['ram_gb']:.1f} | {speeds} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+", help="trace prefixes (without .csv)")
    ap.add_argument("--phase", default="all", choices=["prefill", "gen", "all"])
    ap.add_argument("--sizes", default="4,8,12,16")
    ap.add_argument("--bw", default="2.0,0.415", help="SSD read rates in GB/s for the tok/s columns")
    ap.add_argument("--report", type=Path, help="also write the markdown here")
    a = ap.parse_args()
    traces = [load(p, a.phase) for p in a.traces]
    text = report(traces, [int(x) for x in a.sizes.split(",")], [float(x) for x in a.bw.split(",")])
    print(text)
    if a.report:
        a.report.write_text(text)
        print(f"wrote {a.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
