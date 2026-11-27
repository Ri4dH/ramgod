#!/usr/bin/env python3
"""Train a per-layer correction for ramgod's next-layer expert predictor ("pre-gating").

The predictor applies layer L+1's router to layer L's hidden state. That misses ~13% of the experts,
because layer L's own experts still change the hidden state before layer L+1 routes. This fits, per
layer, a linear correction (ridge regression) so that
    logits_{L+1} ~ (W_{L+1} + A_L) . h_L + (b_{L+1} + c_L),   h_L = norm_{L+1}(rmsnorm(x_L))
where x_L is layer L's residual stream (ffn_inp-L). The runtime cost is unchanged: the engine applies
W + A instead of W. The targets are exact: logits_{L+1} is computed from the recorded x_{L+1}.

  record       run the model over local text (Python's sources, man pages, docs), save hidden states
  record-chat  record the model answering a dozen prompts (decoding: what the predictor runs on)
  fit     fit A_L, c_L on the training texts, report recall on held-out texts, write the sidecar
          <model>.pregate (loaded automatically by ramgod when present next to the model)

Usage (from ~/ramgod):
  python3 scripts/pregate_train.py record --model ~/models/gpt-oss-20b-Q4_K_M.gguf
  python3 scripts/pregate_train.py record-chat --model ~/models/gpt-oss-20b-Q4_K_M.gguf
  python3 scripts/pregate_train.py fit --model ~/models/gpt-oss-20b-Q4_K_M.gguf --write
"""
from __future__ import annotations

import argparse
import functools
import glob
import os
import struct
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "ramgod"
CHUNK_CHARS = 5000          # ~1,300-1,600 tokens: one prompt per ramgod run
HELD_OUT = {"prose": ROOT / "data" / "prose.txt", "code": ROOT / "data" / "code.txt", "docs": ROOT / "data" / "docs.txt"}


# ---------------------------------------------------------------- training text (local files only)
def training_texts(max_chars: int) -> list[tuple[str, str]]:
    """(name, text) from files already on this machine; the held-out sources are excluded."""
    out: list[tuple[str, str]] = []
    lib = Path(sysconfig.get_paths()["stdlib"])
    code = sorted(p for p in lib.glob("*.py") if p.name not in ("decoder.py",))
    for p in code[::3]:   # a spread of the standard library, not json/decoder.py (held out)
        out.append(("code:" + p.name, p.read_text(errors="ignore")))
    for cmd in ("bash", "git", "ssh", "curl", "rsync", "make", "tar", "find", "grep", "less"):
        r = subprocess.run(f"man -P cat {cmd} 2>/dev/null | col -b", shell=True, capture_output=True, text=True)
        if r.stdout.strip():
            out.append(("docs:" + cmd, r.stdout))
    for pattern in (str(Path.home() / "bench-others" / "*" / "docs" / "*.md"), str(ROOT / "docs" / "HANDOFF.md"), str(ROOT / "README.md")):
        for p in sorted(glob.glob(pattern))[::2]:
            out.append(("prose:" + Path(p).name, Path(p).read_text(errors="ignore")))
    # interleave kinds and cap the total
    kinds: dict[str, list[tuple[str, str]]] = {}
    for name, t in out:
        kinds.setdefault(name.split(":")[0], []).append((name, t))
    mixed, total = [], 0
    while any(kinds.values()) and total < max_chars:
        for k in list(kinds):
            if kinds[k] and total < max_chars:
                name, t = kinds[k].pop(0)
                t = t[len(t) // 3: len(t) // 3 + CHUNK_CHARS]   # one chunk from the middle of each file
                mixed.append((name, t))
                total += len(t)
    return mixed


# decoding: the model's own answers (chat template), the distribution the predictor runs on
CHAT_PROMPTS = [
    "Write a Python function that merges two sorted lists, with a short explanation.",
    "Explain how vaccines train the immune system, for a curious teenager.",
    "Plan a three-day trip to Lisbon on a small budget.",
    "What are the trade-offs between SQL and NoSQL databases?",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "How does a transformer neural network work? Keep it concrete.",
    "Give me a weekly workout plan for a beginner with no equipment.",
    "Explain the causes of the French Revolution in a few paragraphs.",
    # held out (test)
    "Write a bash script that backs up a folder to a dated tar.gz file.",
    "Why is the sky blue, and why are sunsets red?",
    "Compare renting and buying a home, with the main financial factors.",
    "Summarize the plot of a classic detective novel you know well, then explain why it works.",
]


def record_chat(a: argparse.Namespace) -> int:
    outdir = ROOT / "runs" / "pregate" / Path(a.model).stem
    for i, prompt in enumerate(CHAT_PROMPTS):
        split = "test_chat" if i >= len(CHAT_PROMPTS) - 4 else "train_chat"
        (outdir / split).mkdir(parents=True, exist_ok=True)
        dst = outdir / split / f"{i:04d}.bin"
        if dst.exists():
            continue
        cmd = [str(BIN), "run", "-m", a.model, "-p", prompt, "-n", str(a.tokens), "-q", "--record", str(dst)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        print(f"  {split} {i:04d} {'ok' if p.returncode == 0 else 'FAILED ' + p.stderr[-200:]}  {prompt[:60]}", flush=True)
    return 0


def chunks(text: str) -> list[str]:
    return [text[i:i + CHUNK_CHARS] for i in range(0, len(text), CHUNK_CHARS) if len(text[i:i + CHUNK_CHARS]) > 500]


def record(a: argparse.Namespace) -> int:
    outdir = ROOT / "runs" / "pregate" / Path(a.model).stem
    for split, items in (("test", [(k, p.read_text(errors="ignore")) for k, p in HELD_OUT.items() if p.exists()]),
                         ("train", training_texts(a.train_chars))):
        (outdir / split).mkdir(parents=True, exist_ok=True)
        n = 0
        for name, text in items:
            for c in chunks(text):
                dst = outdir / split / f"{n:04d}.bin"
                n += 1
                if dst.exists():
                    continue
                src = outdir / split / f"{n - 1:04d}.txt"
                src.write_text(c)
                cmd = [str(BIN), "run", "-m", a.model, "-f", str(src), "--raw", "-n", "1", "-q", "-c", "2560", "--record", str(dst)]
                p = subprocess.run(cmd, capture_output=True, text=True)
                print(f"  {split} {n - 1:04d} {name:28s} {'ok' if p.returncode == 0 else 'FAILED ' + p.stderr[-200:]}", flush=True)
    return 0


# ---------------------------------------------------------------- data
@functools.lru_cache(maxsize=None)
def index_records(path: Path) -> list[dict[int, tuple[int, int, int]]]:
    """One dict per evaluated batch: layer -> (byte offset of its f16 rows, n_tokens, n_embd)."""
    size = path.stat().st_size
    batches: list[dict[int, tuple[int, int, int]]] = []
    with open(path, "rb") as f:
        o = 0
        while o + 12 <= size:
            f.seek(o)
            layer, n_tok, n_embd = struct.unpack("<iii", f.read(12))
            if layer == 0 or not batches or layer in batches[-1]:
                batches.append({})
            batches[-1][layer] = (o + 12, n_tok, n_embd)
            o += 12 + n_tok * n_embd * 2
    return batches


def load_pair(dirpaths: Path | list[Path], L: int) -> tuple[np.ndarray, np.ndarray]:
    """(x_L, x_{L+1}) [n, n_embd] float32 over every batch of every recorded file in the directories."""
    xs, ys = [], []
    dirs = dirpaths if isinstance(dirpaths, list) else [dirpaths]
    for f in sorted(f for d in dirs for f in d.glob("*.bin")):
        for b in index_records(f):
            if L in b and L + 1 in b and b[L][1] == b[L + 1][1]:
                for dst, (off, n, d) in ((xs, b[L]), (ys, b[L + 1])):
                    dst.append(np.fromfile(f, dtype=np.float16, count=n * d, offset=off).reshape(n, d).astype(np.float32))
    return np.concatenate(xs), np.concatenate(ys)


def read_gguf(path: str) -> tuple[dict, dict]:
    """Minimal GGUF reader: metadata dict and {tensor name: (ggml type, shape, absolute offset)}."""
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))  # noqa: E731
    assert f.read(4) == b"GGUF", "not a GGUF file"
    _version, n_tensors, n_kv = rd("IQQ")
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(t: int):
        if t in scalar:
            return rd(scalar[t])[0]
        if t == 8:
            n = rd("Q")[0]
            return f.read(n).decode("utf-8", "replace")
        if t == 9:
            et, n = rd("IQ")
            return [value(et) for _ in range(n)]
        raise ValueError(f"gguf value type {t}")

    meta = {}
    for _ in range(n_kv):
        n = rd("Q")[0]
        key = f.read(n).decode()
        meta[key] = value(rd("I")[0])
    infos = {}
    for _ in range(n_tensors):
        n = rd("Q")[0]
        name = f.read(n).decode()
        nd = rd("I")[0]
        shape = rd("Q" * nd)
        typ, off = rd("IQ")
        infos[name] = (typ, shape, off)
    align = int(meta.get("general.alignment", 32))
    base = (f.tell() + align - 1) // align * align
    f.close()
    return meta, {k: (t, s, base + o) for k, (t, s, o) in infos.items()}


class Routers:
    """The model's router weights (f32) and the norms in front of them, read from the GGUF."""

    def __init__(self, model: str):
        meta, tensors = read_gguf(model)
        arch = meta["general.architecture"]
        self.eps = float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
        self.n_layer = int(meta[f"{arch}.block_count"])
        self.k = int(meta[f"{arch}.expert_used_count"])

        def f32(name: str) -> np.ndarray | None:
            if name not in tensors:
                return None
            typ, shape, off = tensors[name]
            assert typ == 0, f"{name} is not f32"
            n = int(np.prod(shape))
            a = np.fromfile(model, dtype=np.float32, count=n, offset=off)
            return a.reshape(tuple(reversed(shape))) if len(shape) > 1 else a

        self.W, self.b, self.norm = [], [], []
        for L in range(self.n_layer):
            pre = f"blk.{L}."
            norm = f32(pre + "post_attention_norm.weight")
            self.norm.append(norm if norm is not None else f32(pre + "ffn_norm.weight"))
            self.W.append(f32(pre + "ffn_gate_inp.weight"))
            bias = f32(pre + "ffn_gate_inp.bias")
            self.b.append(bias if bias is not None else np.zeros(self.W[-1].shape[0], np.float32))

    def h(self, L: int, x: np.ndarray) -> np.ndarray:
        """Router input of layer L for hidden states x [n, n_embd]."""
        scale = 1.0 / np.sqrt((x.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + self.eps)
        return (x * scale * self.norm[L]).astype(np.float32)

    def logits(self, L: int, x: np.ndarray) -> np.ndarray:
        return self.h(L, x) @ self.W[L].T + self.b[L]


def recall(pred: np.ndarray, actual: np.ndarray, k: int, m: int) -> float:
    """Share of the actual top-k experts found in the predicted top-m."""
    top_a = np.argpartition(-actual, k - 1, axis=1)[:, :k]
    top_p = np.argpartition(-pred, m - 1, axis=1)[:, :m]
    hits = sum(len(set(a) & set(p)) for a, p in zip(top_a.tolist(), top_p.tolist()))
    return hits / (len(actual) * k)


def fit(a: argparse.Namespace) -> int:
    R = Routers(a.model)
    base = ROOT / "runs" / "pregate" / Path(a.model).stem
    lams = [float(x) for x in a.lambdas.split(",")]
    k = R.k
    rows = {lam: [] for lam in lams}
    base_rows = []
    sols: dict[float, list[tuple[np.ndarray, np.ndarray]]] = {lam: [] for lam in lams}
    for L in range(R.n_layer - 1):
        xtr, ytr = load_pair([base / d for d in a.train.split(",") if (base / d).exists()], L)
        xte, yte = load_pair([base / d for d in a.test.split(",") if (base / d).exists()], L)
        if L == 0:
            print(f"{R.n_layer} layers, top-{k}; tokens per layer: train {len(xtr)}, test {len(xte)}")
        Xtr, Ytr, Xte, Yte = R.h(L + 1, xtr), R.logits(L + 1, ytr), R.h(L + 1, xte), R.logits(L + 1, yte)
        P0tr, P0te = Xtr @ R.W[L + 1].T + R.b[L + 1], Xte @ R.W[L + 1].T + R.b[L + 1]
        base_rows.append(recall(P0te, Yte, k, k))
        # ridge on the residual, with an intercept: [A c] = argmin |[X 1][A c]^T - (Y - P0)|^2 + lam |A|^2
        Xa = np.hstack([Xtr, np.ones((len(Xtr), 1), np.float32)]).astype(np.float64)
        G = Xa.T @ Xa
        rhs = Xa.T @ (Ytr - P0tr).astype(np.float64)
        scale = np.trace(G[:-1, :-1]) / (G.shape[0] - 1)
        for lam in lams:
            reg = np.eye(G.shape[0]) * lam * scale
            reg[-1, -1] = 0
            sol = np.linalg.solve(G + reg, rhs)
            A, c = sol[:-1].T.astype(np.float32), sol[-1].astype(np.float32)
            r = recall(Xte @ (R.W[L + 1] + A).T + R.b[L + 1] + c, Yte, k, k)
            rows[lam].append(r)
            sols[lam].append((A, c))
        print(f"  layer {L:2d} -> {L + 1:2d}: baseline {base_rows[-1] * 100:5.1f}%  " +
              "  ".join(f"lam {lam:g}: {rows[lam][-1] * 100:5.1f}%" for lam in lams), flush=True)
    print(f"\nheld-out recall@{k}, mean over layers: baseline {np.mean(base_rows) * 100:.1f}%  " +
          "  ".join(f"lam {lam:g}: {np.mean(rows[lam]) * 100:.1f}%" for lam in lams))
    lam = max(lams, key=lambda x: np.mean(rows[x]))
    if a.write:
        out = Path(a.model).with_suffix(".pregate")
        n_exp, n_embd = R.W[0].shape
        with open(out, "wb") as f:   # "RGPG", u32 version, n_layer, n_expert, n_embd; then for L+1 = 1..n_layer-1: A f32 [n_expert*n_embd], c f32 [n_expert]
            f.write(b"RGPG" + struct.pack("<IIII", 1, R.n_layer, n_exp, n_embd))
            for A, c in sols[lam]:
                f.write(np.ascontiguousarray(A, dtype=np.float32).tobytes())
                f.write(np.ascontiguousarray(c, dtype=np.float32).tobytes())
        print(f"wrote {out} (lambda {lam:g}, the best mean held-out recall)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--model", required=True)
    r.add_argument("--train-chars", type=int, default=75000)
    rc = sub.add_parser("record-chat")
    rc.add_argument("--model", required=True)
    rc.add_argument("--tokens", type=int, default=400)
    f = sub.add_parser("fit")
    f.add_argument("--model", required=True)
    f.add_argument("--lambdas", default="0.01,0.1,1,10")
    f.add_argument("--train", default="train,train_chat", help="recorded sets to fit on")
    f.add_argument("--test", default="test_chat", help="recorded sets to evaluate on")
    f.add_argument("--write", action="store_true", help="write <model>.pregate next to the model")
    a = ap.parse_args()
    if not BIN.exists():
        raise SystemExit(f"{BIN} not found: build it with make")
    os.chdir(ROOT)
    return {"record": record, "record-chat": record_chat, "fit": fit}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
