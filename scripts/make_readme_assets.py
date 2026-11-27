#!/usr/bin/env python3
"""Generate the README images in docs/images/ (light + dark SVGs) from real benchmark runs.

  race-*.svg   animated replay: llama.cpp vs ramgod generating the same text, each token appearing
               at the time it was actually produced in an A/B run (real time, not sped up)
  speed-*.svg  tokens/s bar chart for both test models
  time-*.svg   where one token's time goes: compute vs waiting on the SSD
  how-*.svg    diagram of the per-layer pipeline (not to scale)

Usage: python3 scripts/make_readme_assets.py --ab docs/reports/ab-20261127-121259 --pieces docs/images/race-text.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# Colors: validated categorical slots (dataviz reference palette), light and dark steps.
THEMES = {
    "light": dict(surface="#ffffff", page="#f6f8fa", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  axis="#c2c2c2", ramgod="#257de0", llama="#f47230", compute="#6a4ce2", wait="#00b894",
                  term="#0d1117", term_ink="#e6edf3", term_dim="#7d8590", border="rgba(11,11,11,0.10)"),
    "dark": dict(surface="#191919", page="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 axis="#474747", ramgod="#338ced", llama="#e76624", compute="#9887ef", wait="#00a888",
                 term="#010409", term_ink="#e6edf3", term_dim="#7d8590", border="rgba(255,255,255,0.10)"),
}


def svg(w: int, h: int, body: str, title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>{body}</svg>\n')


def text(x, y, s, c, size=13, weight=400, anchor="start", font=SANS, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{c}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}" {extra}>{escape(s)}</text>')


def hbar(x, y, w, h, c, r=4):
    """Bar anchored at the baseline on the left, 4px rounded data end on the right."""
    r = min(r, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{c}"/>')


# ---------------------------------------------------------------- data
def load_ab(ab_dir: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for f in sorted(ab_dir.glob("r*-*.json")):
        d = json.loads(f.read_text())
        key = "llama" if d["mode"] == "none" else ("ramgod" if d.get("pregate") else "ramgod-nopregate")
        runs.setdefault(key, []).append(d)
    return runs


def median_run(rs: list[dict]) -> dict:
    return sorted(rs, key=lambda d: d["steady_tok_s"])[len(rs) // 2]


# ---------------------------------------------------------------- race (animated)
def wrap_tokens(pieces: list[str], cols: int) -> list[tuple[int, int, str]]:
    """Lay tokens out on a monospace grid with word wrapping. Returns (line, col, text) per token."""
    out, line, col, placed = [], 0, 0, False
    for p in pieces:
        if p.startswith("<|"):
            out.append((line, col, ""))
            continue
        parts = p.split("\n")
        for i, part in enumerate(parts):
            if i > 0 and placed:   # newlines before the first visible text are dropped
                line, col = line + 1, 0
            if col + len(part) > cols and col > 0:
                line, col = line + 1, 0
                part = part.lstrip(" ")
            out.append((line, col, part)) if i == len(parts) - 1 else None
            col += len(part)
            placed = placed or bool(part.strip())
    return out


def race(t: dict, pieces: list[str], llama: dict, ram: dict, prompt: str, loop_s: float = 32.0) -> str:
    W, H, pad, gap = 940, 300, 20, 16
    pw = (W - 2 * pad - gap) // 2
    cw, lh, fs = 7.25, 18, 12          # monospace cell width at 12px, line height
    cols = int((pw - 28) / cw)
    lay = wrap_tokens(pieces, cols)
    body = [f'<rect width="{W}" height="{H}" rx="12" fill="{t["page"]}"/>',
            '<rect id="clock" width="0" height="0"><animate id="loop" attributeName="x" values="0;0" '
            f'dur="{loop_s}s" begin="0s;loop.end"/></rect>']
    panels = [("llama.cpp", "-ncmoe 99 --repack 0 -lm mmap", llama, t["llama"]),
              ("ramgod", "default settings", ram, t["ramgod"])]
    for i, (name, sub, run, color) in enumerate(panels):
        x0, y0 = pad + i * (pw + gap), pad
        ph = H - 2 * pad - 26
        body.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="10" fill="{t["term"]}"/>')
        for k, dot in enumerate(("#ff5f57", "#febc2e", "#28c840")):
            body.append(f'<circle cx="{x0 + 16 + k * 16}" cy="{y0 + 15}" r="5" fill="{dot}"/>')
        body.append(text(x0 + 70, y0 + 19, name, color, 13, 700, font=MONO))
        body.append(text(x0 + 70 + len(name) * 8.2 + 8, y0 + 19, sub, t["term_dim"], 11, font=MONO))
        tx, ty = x0 + 14, y0 + 48
        words, plines = ("> " + prompt).split(" "), [""]
        for w in words:   # wrap the prompt to the panel
            if len(plines[-1]) + len(w) + 1 > cols:
                plines.append("  ")
            plines[-1] += (" " if plines[-1].strip() else "") + w
        for k, pl in enumerate(plines):
            body.append(text(tx, ty + k * lh, pl, t["term_dim"], fs, font=MONO))
        ty += (len(plines) - 1) * lh
        times, acc = [], 0.0
        for s in run["token_s"]:
            acc += s
            times.append(acc)
        shown = 0
        for (line, col, part), at in zip(lay, times):
            if at >= loop_s - 2:
                break
            shown += 1
            if not part:
                continue
            yy = ty + 2 * lh + line * lh
            if yy > y0 + ph - 40:
                break
            body.append(f'<text x="{tx + col * cw:.1f}" y="{yy}" fill="{t["term_ink"]}" font-family="{MONO}" '
                        f'font-size="{fs}" xml:space="preserve" visibility="hidden">{escape(part)}'
                        f'<set attributeName="visibility" to="visible" begin="loop.begin+{at:.2f}s" '
                        f'dur="{loop_s - at:.2f}s"/></text>')
        # live token counter, one element per count
        cy = y0 + ph - 14
        for n in range(shown + 1):
            start = 0.0 if n == 0 else times[n - 1]
            end = times[n] if n < shown else loop_s
            body.append(f'<text x="{x0 + 14}" y="{cy}" fill="{t["term_dim"]}" font-family="{MONO}" font-size="12" '
                        f'visibility="hidden">{n} tokens<set attributeName="visibility" to="visible" '
                        f'begin="loop.begin+{start:.2f}s" dur="{max(end - start, 0.01):.2f}s"/></text>')
        if shown == len(lay):   # finished inside the loop: say when
            body.append(f'<text x="{x0 + 110}" y="{cy}" fill="{color}" font-family="{MONO}" font-size="12" '
                        f'font-weight="700" visibility="hidden">✓ done in {times[shown - 1]:.1f} s'
                        f'<set attributeName="visibility" to="visible" begin="loop.begin+{times[shown - 1]:.2f}s" '
                        f'dur="{loop_s - times[shown - 1]:.2f}s"/></text>')
        body.append(text(x0 + pw - 14, cy, f"{run['steady_tok_s']:.2f} tok/s", color, 13, 700, "end", MONO))
    body.append(text(W / 2, H - 14, "gpt-oss-20b (11.6 GB) on an 8 GB M1 MacBook · real-time replay of measured "
                     "token timings · same greedy output", t["ink2"], 12, anchor="middle"))
    return svg(W, H, "".join(body), "llama.cpp vs ramgod generating the same text, real-time replay")


# ---------------------------------------------------------------- speed chart
def speed(t: dict, models: list[tuple[str, float, float]]) -> str:
    W, left, right, top = 900, 230, 190, 74
    bh, inner, group_gap = 22, 8, 26
    rows = len(models) * 3
    H = top + rows * (bh + inner) + len(models) * group_gap + 66
    xmax = 4.0
    sx = lambda v: left + v / xmax * (W - left - right)  # noqa: E731
    b = [f'<rect width="{W}" height="{H}" rx="12" fill="{t["surface"]}" stroke="{t["border"]}"/>',
         text(24, 34, "Generation speed on an 8 GB M1 MacBook", t["ink"], 17, 700),
         text(24, 56, "tokens per second, higher is better · median of alternating back-to-back runs", t["ink2"], 12)]
    lx = W - 24
    for name, c in (("llama.cpp", t["llama"]), ("ramgod", t["ramgod"])):
        b.append(text(lx, 34, name, t["ink2"], 12, anchor="end"))
        lx -= len(name) * 6.8 + 8
        b.append(f'<rect x="{lx - 12:.1f}" y="24" width="12" height="12" rx="3" fill="{c}"/>')
        lx -= 30
    y = top
    plot_top = y
    for model, llama_v, ram_v in models:
        b.append(text(24, y + 14, model, t["ink"], 13, 700))
        entries = [("llama.cpp, default settings", None, t["llama"]),
                   ("llama.cpp, best settings", llama_v, t["llama"]),
                   ("ramgod", ram_v, t["ramgod"])]
        y += 22
        for label, v, c in entries:
            b.append(text(left - 12, y + bh / 2 + 4, label, t["ink2"], 12, anchor="end"))
            if v is None:
                b.append(text(left + 4, y + bh / 2 + 4, "✕  fails: out of GPU memory", t["ink2"], 12))
            else:
                b.append(hbar(left, y, sx(v) - left, bh, c))
                lab = f"{v:.2f}"
                if c == t["ramgod"]:
                    lab += f"  ·  {v / llama_v:.1f}× faster"
                b.append(text(sx(v) + 8, y + bh / 2 + 4, lab, t["ink"], 12, 700 if c == t["ramgod"] else 400))
            y += bh + inner
        y += group_gap
    plot_bot = y - group_gap
    for v in range(0, int(xmax) + 1):
        xx = sx(v)
        b.insert(3, f'<line x1="{xx:.1f}" y1="{plot_top + 18}" x2="{xx:.1f}" y2="{plot_bot}" '
                    f'stroke="{t["axis"] if v == 0 else t["grid"]}" stroke-width="1"/>')
        b.append(text(xx, plot_bot + 18, str(v), t["ink2"], 11, anchor="middle"))
    b.append(text(left + (W - left - right) / 2, plot_bot + 36, "tokens / s", t["ink2"], 11, anchor="middle"))
    return svg(W, H, "".join(b), "Generation speed: llama.cpp vs ramgod on an 8 GB M1")


# ---------------------------------------------------------------- time breakdown
def timechart(t: dict, llama_s: float, ram_s: float, ram_wait: float) -> str:
    W, H, left, right, top, bh = 900, 262, 130, 70, 92, 30
    compute = ram_s - ram_wait
    xmax = (int(llama_s / 0.25) + 1) * 0.25 + 0.1   # room for the total label past the longest bar
    ticks = [k * 0.25 for k in range(int((xmax - 0.1) / 0.25) + 1)]
    sx = lambda v: left + v / xmax * (W - left - right)  # noqa: E731
    b = [f'<rect width="{W}" height="{H}" rx="12" fill="{t["surface"]}" stroke="{t["border"]}"/>',
         text(24, 34, "Where one token's time goes (gpt-oss-20b)", t["ink"], 17, 700),
         text(24, 56, "seconds per token · the math is the same in both; the difference is waiting for the SSD",
              t["ink2"], 12)]
    lx = W - 24
    for name, c in (("waiting on SSD", t["wait"]), ("compute", t["compute"])):
        b.append(text(lx, 34, name, t["ink2"], 12, anchor="end"))
        lx -= len(name) * 6.8 + 8
        b.append(f'<rect x="{lx - 12:.1f}" y="24" width="12" height="12" rx="3" fill="{c}"/>')
        lx -= 30
    rows = [("llama.cpp", llama_s - compute, "16 KB page faults, ~0.4 GB/s"),
            ("ramgod", ram_wait, "parallel 4 MB reads + prefetch")]
    for v in ticks:
        b.append(f'<line x1="{sx(v):.1f}" y1="{top - 8}" x2="{sx(v):.1f}" y2="{top + 2 * (bh + 22)}" '
                 f'stroke="{t["axis"] if v == 0 else t["grid"]}"/>')
        b.append(text(sx(v), top + 2 * (bh + 22) + 16, f"{v:g} s", t["ink2"], 11, anchor="middle"))
    y = top
    for name, wait, note in rows:
        b.append(text(left - 12, y + bh / 2 + 5, name, t["ink"], 13, 700, "end"))
        x1 = sx(compute)
        b.append(f'<rect x="{left}" y="{y}" width="{x1 - left - 1:.1f}" height="{bh}" fill="{t["compute"]}"/>')
        b.append(hbar(x1 + 1, y, sx(compute + wait) - x1 - 1, bh, t["wait"]))
        total = compute + wait
        b.append(text(sx(total) + 8, y + bh / 2 + 5, f"{total:.2f} s", t["ink"], 12, 700))
        b.append(text(x1 + 8, y + bh + 14, f"waiting {wait:.2f} s: {note}", t["ink2"], 11))
        y += bh + 22
    b.append(text(24, H - 14, f"compute = ramgod's measured non-waiting time ({compute:.2f} s), assumed equal for "
                  "llama.cpp, which runs the same kernels", t["ink2"], 11))
    return svg(W, H, "".join(b), "Time per token: compute vs waiting on the SSD")


# ---------------------------------------------------------------- how it works
def how(t: dict) -> str:
    W, H = 900, 300
    b = [f'<rect width="{W}" height="{H}" rx="12" fill="{t["surface"]}" stroke="{t["border"]}"/>',
         text(24, 34, "One token, layer by layer (not to scale)", t["ink"], 17, 700)]
    rows = [("llama.cpp", 92, False), ("ramgod", 196, True)]
    x0, lw = 130, 240
    for name, y, ours in rows:
        b.append(text(x0 - 14, y + 20, name, t["ink"], 13, 700, "end"))
        for L in range(3):
            lx = x0 + L * (lw + 12)
            b.append(text(lx, y - 8, f"layer {L + 1}", t["ink2"], 11))
            b.append(f'<rect x="{lx}" y="{y}" width="42" height="30" rx="4" fill="{t["compute"]}"/>')
            b.append(text(lx + 21, y + 19, "attn", "#ffffff", 11, 600, "middle"))
            b.append(f'<rect x="{lx + 44}" y="{y}" width="24" height="30" rx="4" fill="{t["compute"]}" opacity="0.7"/>')
            b.append(text(lx + 56, y + 19, "R", "#ffffff", 11, 700, "middle"))
            if not ours:   # experts interleaved with many small page-fault stalls
                cx = lx + 70
                for k in range(9):
                    b.append(f'<rect x="{cx}" y="{y}" width="10" height="30" fill="{t["wait"]}"/>')
                    b.append(f'<rect x="{cx + 11}" y="{y}" width="7" height="30" fill="{t["compute"]}"/>')
                    cx += 19
            else:          # one short parallel read of the missing experts, then the experts at full speed
                b.append(f'<rect x="{lx + 70}" y="{y}" width="38" height="30" rx="4" fill="{t["wait"]}"/>')
                b.append(f'<rect x="{lx + 110}" y="{y}" width="70" height="30" rx="4" fill="{t["compute"]}"/>')
                b.append(text(lx + 145, y + 19, "experts", "#ffffff", 11, 600, "middle"))
                if L < 2:  # prefetch of the next layer's predicted experts, overlapping this layer's compute
                    b.append(f'<rect x="{lx + 72}" y="{y + 36}" width="{lw - 20}" height="10" rx="5" '
                             f'fill="{t["wait"]}" opacity="0.45"/>')
                    b.append(text(lx + 76, y + 60, "prefetch layer " + str(L + 2) + "'s predicted experts",
                                  t["ink2"], 10))
    b.append(text(x0, 150, "experts run while their weights page-fault in, 16 KB at a time", t["ink2"], 11))
    for i, (name, c) in enumerate((("compute (R = router)", t["compute"]), ("reading from SSD", t["wait"]))):
        b.append(f'<rect x="{24 + i * 190}" y="{H - 30}" width="12" height="12" rx="3" fill="{c}"/>')
        b.append(text(42 + i * 190, H - 20, name, t["ink2"], 12))
    return svg(W, H, "".join(b), "Per-layer pipeline: llama.cpp page faults vs ramgod reads and prefetch")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ab", type=Path, required=True, help="gpt-oss A/B run directory (llama.cpp + default)")
    ap.add_argument("--pieces", type=Path, required=True, help="ramgod run JSON containing generated pieces")
    ap.add_argument("--qwen", default="1.12,3.54", help="Qwen3 llama.cpp,ramgod tok/s (from its A/B report)")
    a = ap.parse_args()
    runs = load_ab(a.ab)
    llama, ram = median_run(runs["llama"]), median_run(runs["ramgod"])
    pieces = json.loads(a.pieces.read_text())["pieces"]
    prompt = "Explain how a solid-state drive stores data, in simple terms."
    lt = statistics.median(d["steady_tok_s"] for d in runs["llama"])
    rt = statistics.median(d["steady_tok_s"] for d in runs["ramgod"])
    wait = statistics.median(d["fetch_wait_s_per_token"] for d in runs["ramgod"])
    q_llama, q_ram = (float(x) for x in a.qwen.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, th in THEMES.items():
        (OUT / f"race-{name}.svg").write_text(race(th, pieces, llama, ram, prompt))
        (OUT / f"speed-{name}.svg").write_text(speed(th, [("gpt-oss-20b · 11.6 GB", lt, rt),
                                                          ("Qwen3-30B-A3B · 18.6 GB", q_llama, q_ram)]))
        (OUT / f"time-{name}.svg").write_text(timechart(th, 1 / lt, 1 / rt, wait))
        (OUT / f"how-{name}.svg").write_text(how(th))
    print(f"gpt-oss: llama.cpp {lt:.2f} tok/s, ramgod {rt:.2f} tok/s ({rt / lt:.1f}x), wait {wait:.3f} s/token")
    print(f"wrote {sorted(p.name for p in OUT.glob('*.svg'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
