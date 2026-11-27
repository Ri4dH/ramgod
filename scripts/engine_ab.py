#!/usr/bin/env python3
"""Alternating A/B benchmark of ramgod configurations.

Single runs vary ±25% with whatever else is using RAM, so configs are run in rounds
(A B C A B C ...) and summarised by their median. Results go to runs/ab-<stamp>/ and a markdown
table is printed (and written to docs/reports/engine-ab-<stamp>.md).

Usage (from ~/ramgod):
  python3 scripts/engine_ab.py --model ~/models/gpt-oss-20b-Q4_K_M.gguf --rounds 3
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "ramgod"

CONFIGS = {
    "llama.cpp (no hook)": ["--mode", "none"],
    "fetch": ["--mode", "fetch", "--io", "pread", "--pregate", "0"],
    "fetch + zero-copy": ["--mode", "fetch", "--io", "advise", "--pregate", "0"],
    "fetch + pregate 4": ["--mode", "fetch", "--io", "pread", "--pregate", "4"],
    "fetch + zero-copy + pregate 4 (default)": ["--mode", "fetch", "--io", "advise", "--pregate", "4"],
    "fetch + zero-copy + pregate 6": ["--mode", "fetch", "--io", "advise", "--pregate", "6"],
}
CONFIGS["default"] = []
CONFIGS["default (no prefault)"] = ["--no-prefault"]
CONFIGS["default + 2 layers ahead"] = ["--pregate-ahead", "2"]
CONFIGS["default + pin 4"] = ["--cache", "4", "--pin"]
CONFIGS["default + pin 6"] = ["--cache", "6", "--pin"]
CONFIGS["default + pin 8"] = ["--cache", "8", "--pin"]
CONFIGS["pin 8 + ahead 2 (m2=2)"] = ["--cache", "8", "--pin", "--pregate-ahead", "2", "--pregate-m2", "2"]
CONFIGS["pin 8 + ahead 2 (m2=4)"] = ["--cache", "8", "--pin", "--pregate-ahead", "2", "--pregate-m2", "4"]
CONFIGS["ahead 2 (m2=2)"] = ["--pregate-ahead", "2", "--pregate-m2", "2"]
CONFIGS["default -t 3"] = ["-t", "3"]
CONFIGS["default -t 6"] = ["-t", "6"]
CONFIGS["default -t 8"] = ["-t", "8"]
CONFIGS["default --pregate 4"] = ["--pregate", "4"]
CONFIGS["default --pregate 6"] = ["--pregate", "6"]
CONFIGS["default --chunk-mb 1"] = ["--chunk-mb", "1"]
CONFIGS["default --chunk-mb 2"] = ["--chunk-mb", "2"]
CONFIGS["default --io-threads 16 --chunk-mb 1"] = ["--io-threads", "16", "--chunk-mb", "1"]
CONFIGS["default + moe-cache 512"] = ["--moe-cache-mib", "512"]
CONFIGS["default --two-sync"] = ["--two-sync"]
CONFIGS["default --chunk-mb 3"] = ["--chunk-mb", "3"]
CONFIGS["default --prefault"] = ["--prefault"]
CONFIGS["llama.cpp + lazy on"] = ["--mode", "none", "--lazy", "on"]
DEFAULT = ["llama.cpp (no hook)", "default"]


def config_args(name: str) -> list[str]:
    """A known config, or "default <ramgod flags...>" for an ad-hoc one."""
    if name in CONFIGS:
        return CONFIGS[name]
    if name.startswith("default "):
        return name.split()[1:]
    raise SystemExit(f"unknown config {name!r}; known: {', '.join(CONFIGS)} (or 'default <flags>')")


def run(model: str, name: str, args: list[str], n_gen: int, out: Path, prompt: str | None = None) -> dict | None:
    cmd = [str(BIN), "run", "-m", model, "-n", str(n_gen), "-q", "--json", str(out), *(["-p", prompt] if prompt else []), *args]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not out.exists():
        print(f"  {name}: failed ({p.stderr.strip().splitlines()[-1:] or ['?']})")
        return None
    d = json.loads(out.read_text())
    print(f"  {name:32s} {d['steady_tok_s']:5.2f} tok/s  {d['fetch_mb_per_token']:6.0f} MB/tok  "
          f"wait {d['fetch_wait_s_per_token']:.3f} s  compute {d.get('between_ms_per_layer', 0):.2f} ms/layer  swap-out {d['swapout_mb']:.0f} MB", flush=True)
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("-n", "--n-gen", type=int, default=48)
    ap.add_argument("--prompt", help="prompt (default: ramgod's built-in one)")
    ap.add_argument("--only", help="comma-separated config names to run (default: %s)" % ", ".join(DEFAULT))
    a = ap.parse_args()
    if not BIN.exists():
        raise SystemExit(f"{BIN} not found: build it with make")
    names = a.only.split(",") if a.only else DEFAULT
    for n in names:
        config_args(n)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = ROOT / "runs" / f"ab-{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {n: [] for n in names}
    for r in range(1, a.rounds + 1):
        print(f"round {r}/{a.rounds}")
        for i, name in enumerate(names):
            d = run(a.model, name, config_args(name), a.n_gen, outdir / f"r{r}-{i}.json", a.prompt)
            if d:
                results[name].append(d)

    med = lambda xs: statistics.median(xs) if xs else float("nan")  # noqa: E731
    lines = [f"# ramgod A/B ({stamp}, {a.rounds} rounds, {a.n_gen} tokens, median)", "",
             "| Config | tok/s | min–max | Expert MB read / token | Wait s / token | Compute ms / layer | Swap-out MB |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        rs = results[name]
        tps = [d["steady_tok_s"] for d in rs]
        lines.append(f"| {name} | {med(tps):.2f} | {min(tps, default=0):.2f}–{max(tps, default=0):.2f} | "
                     f"{med([d['fetch_mb_per_token'] for d in rs]):.0f} | {med([d['fetch_wait_s_per_token'] for d in rs]):.3f} | "
                     f"{med([d.get('between_ms_per_layer', 0) for d in rs]):.2f} | {med([d['swapout_mb'] for d in rs]):.0f} |")
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    report = ROOT / "docs" / "reports" / f"engine-ab-{stamp}.md"
    report.write_text(text)
    print(f"wrote {report} (raw runs in {outdir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
