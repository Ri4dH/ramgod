#!/usr/bin/env python3
"""Baseline benchmark for running LLMs larger than RAM by streaming weights from SSD.

Measures:
  1. Raw SSD read bandwidth (page cache bypassed via F_NOCACHE) at several block sizes,
     reading an existing large file (no test file is written).
  2. llama.cpp generation speed (tokens/s) for a set of configs, plus SSD bytes read
     per generated token (from vm_stat pageins), the metric an offload engine must cut.

Usage:
  python3 scripts/offload_bench.py ssd  --file ~/models/big.gguf
  python3 scripts/offload_bench.py llm  --small ~/models/small.gguf --big ~/models/big.gguf
  python3 scripts/offload_bench.py all  --small ... --big ...   (writes docs/reports/offload-baseline.md)
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)  # Darwin: turn off page caching for this fd
REPO = Path(__file__).resolve().parent.parent
REPORT = REPO / "docs" / "reports" / "offload-baseline.md"


# ---------------------------------------------------------------- system info
def sysctl(name: str) -> str:
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()


def page_size() -> int:
    return int(sysctl("hw.pagesize") or 16384)


def system_summary() -> str:
    ram_gb = int(sysctl("hw.memsize")) / 2**30
    free = subprocess.run(["df", "-h", "/"], capture_output=True, text=True).stdout.splitlines()[-1].split()[3]
    return (f"{sysctl('machdep.cpu.brand_string')}, {ram_gb:.0f} GB RAM, macOS {platform.mac_ver()[0]}, "
            f"disk free {free}")


def vm_counters() -> dict[str, int]:
    """File pageins plus swap traffic, in pages."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    counters = {}
    for key in ("Pageins", "Swapins", "Swapouts"):
        m = re.search(rf"{key}:\s+(\d+)", out)
        counters[key] = int(m.group(1)) if m else 0
    return counters


def disk_free_gb() -> float:
    st = os.statvfs("/")
    return st.f_bavail * st.f_frsize / 1e9


def swap_used_mb() -> float:
    out = sysctl("vm.swapusage")  # "total = 2048.00M  used = 1234.50M  free = ..."
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) if m else 0.0


# ---------------------------------------------------------------- SSD bench
@dataclass
class SsdResult:
    label: str
    block: int
    pattern: str
    mb_s: float
    iops: float
    spread: tuple[float, float] = (0.0, 0.0)


def _ssd_test(path: Path, block: int, pattern: str, seconds: float) -> SsdResult:
    size = path.stat().st_size
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        slots = max(1, size // block - 1)
        rng = random.Random(1234 + block)
        off = rng.randrange(slots) * block if pattern == "seq" else 0
        buf = bytearray(block)
        n, total = 0, 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            if pattern == "rand":
                off = rng.randrange(slots) * block
            total += os.preadv(fd, [buf], off)
            n += 1
            if pattern == "seq":
                off += block
                if off + block > size:
                    off = 0
        dt_s = time.perf_counter() - t0
    finally:
        os.close(fd)
    label = f"{block // 1024} KB {'random' if pattern == 'rand' else 'sequential'}"
    if block >= 1 << 20:
        label = f"{block >> 20} MB {'random' if pattern == 'rand' else 'sequential'}"
    return SsdResult(label, block, pattern, total / dt_s / 1e6, n / dt_s)


def run_ssd(path: Path, seconds: float = 3.0, trials: int = 3) -> list[SsdResult]:
    tests = [(4 << 10, "rand"), (16 << 10, "rand"), (64 << 10, "rand"),
             (1 << 20, "rand"), (8 << 20, "rand"), (8 << 20, "seq")]
    results = []
    for block, pattern in tests:
        runs = sorted((_ssd_test(path, block, pattern, seconds) for _ in range(trials)), key=lambda x: x.mb_s)
        r = runs[len(runs) // 2]  # median
        r.spread = (runs[0].mb_s, runs[-1].mb_s)
        print(f"  ssd {r.label:<22} {r.mb_s:8.0f} MB/s  {r.iops:9.0f} IOPS  "
              f"(range {r.spread[0]:.0f}-{r.spread[1]:.0f})", flush=True)
        results.append(r)
    return results


# ---------------------------------------------------------------- LLM bench
@dataclass
class LlmConfig:
    name: str
    model: Path
    args: list[str]
    note: str


@dataclass
class LlmResult:
    cfg: LlmConfig
    samples_ts: list[float] = field(default_factory=list)
    pageins: int = 0
    swapins: int = 0
    swapouts: int = 0
    tokens: int = 0
    swap_delta_mb: float = 0.0
    wall_s: float = 0.0
    error: str = ""

    @property
    def first(self) -> float:
        return self.samples_ts[0] if self.samples_ts else 0.0

    @property
    def steady(self) -> float:
        rest = self.samples_ts[1:] or self.samples_ts
        return sum(rest) / len(rest) if rest else 0.0

    @property
    def mb_per_token(self) -> float:
        """SSD reads per token from file pageins (the model's mmap reads; swap excluded)."""
        return self.pageins * page_size() / 1e6 / self.tokens if self.tokens else 0.0

    @property
    def swap_in_mb(self) -> float:
        return self.swapins * page_size() / 1e6

    @property
    def mb_written(self) -> float:
        return self.swapouts * page_size() / 1e6

    @property
    def ssd_mb_s(self) -> float:
        return self.mb_per_token * self.steady


def configs(small: Path, big: Path) -> list[LlmConfig]:
    return [
        LlmConfig("small, fully in RAM (GPU)", small, ["-ngl", "99"],
                  "in-RAM speed ceiling for this machine"),
        LlmConfig("big, mmap, CPU only", big, ["-ngl", "0", "-lm", "mmap", "--repack", "0"],
                  "naive 'storage as RAM': OS pages weights in from SSD"),
        LlmConfig("big, mmap, attn on GPU + experts on CPU", big,
                  ["-ngl", "99", "-ncmoe", "99", "-lm", "mmap", "--repack", "0"],
                  "current llama.cpp best practice for MoE offload; the number to beat"),
    ]


def run_llm(cfg: LlmConfig, n_gen: int, reps: int, timeout: int) -> LlmResult:
    cmd = ["llama-bench", "-m", str(cfg.model), "-p", "0", "-n", str(n_gen),
           "-r", str(reps), "--no-warmup", "-o", "json", *cfg.args]
    print(f"  llm {cfg.name}: {' '.join(cmd)}", flush=True)
    res = LlmResult(cfg)
    if disk_free_gb() < 4:
        res.error = f"skipped: only {disk_free_gb():.1f} GB disk free (swap could fill the disk)"
        print(f"      {res.error}", flush=True)
        return res
    c0, s0, t0 = vm_counters(), swap_used_mb(), time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        res.error = f"timed out after {timeout}s"
        return res
    res.wall_s = time.perf_counter() - t0
    c1 = vm_counters()
    res.pageins = c1["Pageins"] - c0["Pageins"]
    res.swapins = c1["Swapins"] - c0["Swapins"]
    res.swapouts = c1["Swapouts"] - c0["Swapouts"]
    res.swap_delta_mb = swap_used_mb() - s0
    if proc.returncode != 0:
        res.error = (proc.stderr.strip().splitlines() or ["unknown error"])[-1]
        return res
    try:
        rows = json.loads(proc.stdout)
        row = next(r for r in rows if r.get("n_gen", 0) > 0)
        res.samples_ts = [float(x) for x in row.get("samples_ts", [row.get("avg_ts", 0)])]
        res.tokens = n_gen * len(res.samples_ts)
    except (json.JSONDecodeError, StopIteration) as e:
        res.error = f"could not parse llama-bench output: {e}"
    print(f"      first {res.first:.2f} t/s, steady {res.steady:.2f} t/s, "
          f"{res.mb_per_token:.0f} MB read/token, {res.mb_written:.0f} MB swap written", flush=True)
    return res


# ---------------------------------------------------------------- report
def write_report(ssd: list[SsdResult], llm: list[LlmResult], ssd_file: Path, n_gen: int, reps: int) -> None:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"# SSD offload baseline ({now})", "", f"**Machine:** {system_summary()}", ""]
    if ssd:
        lines += [f"## SSD read bandwidth (page cache bypassed, file: `{ssd_file.name}`)", "",
                  "| Pattern (1 thread, QD1) | MB/s (median of 3) | Range | IOPS |", "|---|---:|---:|---:|"]
        lines += [f"| {r.label} | {r.mb_s:,.0f} | {r.spread[0]:,.0f}-{r.spread[1]:,.0f} | {r.iops:,.0f} |" for r in ssd]
        lines.append("")
    if llm:
        lines += [f"## llama.cpp generation ({n_gen} tokens x {reps} reps, no warmup)", "",
                  "| Config | Model | First run t/s | Steady t/s | Model MB read / token | Model SSD MB/s | Swap in / out (system-wide) | Note |",
                  "|---|---|---:|---:|---:|---:|---:|---|"]
        for r in llm:
            if r.error:
                lines.append(f"| {r.cfg.name} | `{r.cfg.model.name}` | error | | | | | {r.error} |")
                continue
            lines.append(f"| {r.cfg.name} | `{r.cfg.model.name}` | {r.first:.2f} | {r.steady:.2f} | "
                         f"{r.mb_per_token:,.0f} | {r.ssd_mb_s:,.0f} | {r.swap_in_mb:,.0f} / {r.mb_written:,.0f} MB | {r.cfg.note} |")
        lines += ["", "Model MB/token = vm_stat file pageins x page size / tokens generated; it includes model load, "
                  "so it overstates steady-state reads (heavily for the small model, which is in RAM). "
                  "It is the metric to drive down. Swap counters are system-wide: they mostly reflect "
                  "other apps being pushed out of RAM, not llama.cpp. The small model's first-run figure "
                  "includes Metal shader compilation.", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines))
    print(f"\nReport written to {REPORT}")


# ---------------------------------------------------------------- CLI
def existing(p: str) -> Path:
    path = Path(p).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"not a file: {path}")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["ssd", "llm", "all"])
    ap.add_argument("--file", type=existing, help="large file for SSD test (default: --big)")
    ap.add_argument("--small", type=existing, help="model that fits in RAM")
    ap.add_argument("--big", type=existing, help="model larger than RAM (MoE)")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per llama-bench config")
    a = ap.parse_args()

    print(system_summary())
    ssd_file = a.file or a.big
    ssd_res: list[SsdResult] = []
    llm_res: list[LlmResult] = []
    if a.mode in ("ssd", "all"):
        if not ssd_file:
            ap.error("ssd mode needs --file or --big")
        ssd_res = run_ssd(ssd_file)
    if a.mode in ("llm", "all"):
        if not (a.small and a.big):
            ap.error("llm mode needs --small and --big")
        llm_res = [run_llm(c, a.n_gen, a.reps, a.timeout) for c in configs(a.small, a.big)]
    write_report(ssd_res, llm_res, ssd_file or Path("-"), a.n_gen, a.reps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
