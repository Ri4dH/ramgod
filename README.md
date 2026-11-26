# ramgod

**Run Mixture-of-Experts LLMs that are bigger than your RAM on a Mac, 2–4× faster than llama.cpp.**

ramgod streams a MoE model's experts from the SSD as they are needed. On an 8 GB MacBook it runs **gpt-oss-20b (11.6 GB)** and **Qwen3-30B-A3B (18.6 GB)** at 2.3–2.6 tokens/s. The output is the same as llama.cpp's: llama.cpp still does all the math, ramgod only decides *when and how* the weights get from the SSD into RAM.

| 8 GB M1, macOS 26, same prompt, greedy | gpt-oss-20b Q4_K_M (11.6 GB) | Qwen3-30B-A3B-Instruct-2507 Q4_K_M (18.6 GB) |
|---|---:|---:|
| llama.cpp, default settings | fails (out of GPU memory) | fails (out of GPU memory) |
| llama.cpp, best settings found¹ | 0.62–0.82 tok/s | 1.16 tok/s |
| **ramgod** | **2.33–2.49 tok/s (2.8–4.0×)** | **2.57 tok/s (2.2×)** |

¹ `-ngl 99 --n-cpu-moe 99 --repack 0 -lm mmap` (attention on the GPU, experts on the CPU from the memory-mapped file). llama.cpp's own `--moe-cache-mib` was slower and `--lazy on` made no difference. See [the benchmark notes](docs/HANDOFF.md#step-5-fairness-checks--tuning-sweep-2026-11-26-evening).

Each row is the median of alternating back-to-back runs ([`scripts/engine_ab.py`](scripts/engine_ab.py), raw tables in [`docs/reports/`](docs/reports/)). The ranges come from separate A/B sessions: absolute speed moves ±25% with the machine's free RAM, and the ratio stays at 2.8–4×. The best single ramgod runs reached 3.0–3.45 tok/s on gpt-oss.

## Why it's faster

A MoE model only uses a few experts per token (gpt-oss-20b: 4 of 32 per layer), so a model larger than RAM *can* run well, as long as the right experts are in RAM at the right time. llama.cpp leaves that to the operating system: the expert weights are memory-mapped, and every missing 16 KB page is a separate page fault. That reads the SSD at ~0.4 GB/s, while the same SSD does **4.3 GB/s** with large parallel reads.

ramgod hooks llama.cpp's per-layer router output (the `ffn_moe_topk` tensor) and, before each layer's experts run:

1. **Reads the chosen experts in large parallel chunks.** 8 I/O threads, 4 MB reads, zero-copy (`F_RDADVISE`), skipping pages already in RAM (`mincore`). Because macOS has a unified buffer cache, these reads fill the very pages llama.cpp's mapping uses, so llama.cpp then runs with no I/O stalls.
2. **Predicts the next layer's experts and prefetches them** while the current layer computes ("pre-gating"). It applies layer L+1's router to layer L's hidden state, which finds **87–89% of the experts the next layer will pick**. This is on by default for models with large experts (gpt-oss: +10–17%) and off for small ones, where it doesn't pay.
3. **Keeps every cached expert a clean page of the model file.** On an 8 GB machine, an engine-owned cache gets compressed and swapped by macOS (10 GB swapped out in one test). File pages are dropped for free, so ramgod never swaps.

```
token ─► attention (GPU) ─► router L ─► [ramgod: read missing experts of L ║ predict + prefetch L+1] ─► experts L (CPU) ─► …
```

The full engineering log, including everything that *didn't* work and why (LFU steering, `mlock` pinning, an anonymous expert cache, 2-layer lookahead, prefaulting, thread counts), is in [docs/HANDOFF.md](docs/HANDOFF.md).

## Quick start

Requirements: an Apple Silicon Mac (tested on an 8 GB M1 with macOS 26), [Homebrew](https://brew.sh), and a MoE model in GGUF format.

```sh
brew install llama.cpp
git clone https://github.com/Ri4dH/ramgod && cd ramgod
make            # builds build/ramgod against Homebrew's llama.cpp
make test       # optional: unit tests (no model needed)

# a model (11.6 GB); any GGUF MoE model works the same way
curl -L -o ~/models/gpt-oss-20b-Q4_K_M.gguf --create-dirs \
  https://huggingface.co/unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q4_K_M.gguf

./build/ramgod chat -m ~/models/gpt-oss-20b-Q4_K_M.gguf
```

Other commands:

```sh
./build/ramgod run -m MODEL -p "your prompt" -n 128     # one generation + detailed stats
./build/ramgod run -m MODEL --mode none                 # plain llama.cpp, same settings, for comparison
./build/ramgod bench-fetch -m MODEL                     # how fast your SSD reads whole experts
python3 scripts/engine_ab.py --model MODEL --rounds 3   # alternating A/B benchmark → docs/reports/
./build/ramgod --help
```

For the best speed, close memory-hungry apps (browsers, Docker) and keep the Mac plugged in: Low Power Mode halves the speed. Every byte of free RAM becomes expert cache.

## Supported models

ramgod works with any llama.cpp MoE architecture whose graph exposes `ffn_inp-<layer>` and `ffn_moe_topk-<layer>`, which covers most of them. It prints a warning if a model doesn't.

| Model | Status |
|---|---|
| gpt-oss-20b | tested, benchmarked |
| Qwen3-30B-A3B (2507 Instruct) | tested, benchmarked |
| other MoE GGUFs (Qwen3 MoE family, Mixtral, OLMoE, …) | should work, untested. Reports welcome |

## Limitations

- **macOS on Apple Silicon only** for now. It relies on the unified buffer cache, `F_RDADVISE` and Metal.
- Speeds above are single-sequence decoding. Prompt processing is also faster than llama.cpp's (gpt-oss, 13-token prompt: 2.6 s vs 11 s), but long prompts haven't been optimized.
- It's built and tested against **llama.cpp 1.0.0 (Homebrew build 12359)**. ramgod relies on llama.cpp's internal tensor names, so other versions may need small changes.
- Results depend heavily on free RAM. Benchmarks were run with a terminal plus the benchmark itself open.

## Repository layout

| Path | What |
|---|---|
| `src/` | the engine: `ramgod.cpp` (CLI: run, chat, bench-fetch), `engine` (llama.cpp setup), `hook` (router callback), `fetcher` (parallel reads, prefetch queue), `pregate` (next-layer predictor), `expert_map` (GGUF → expert byte ranges), `expert_cache` (experimental engine-owned cache) |
| `tests/` | C++ tests against a synthetic MoE GGUF, Python tests for the simulators |
| `scripts/` | benchmarks (`engine_ab.py`, `offload_bench.py`) and research tools (`expert_trace.cpp`, `expert_analyze.py`, `expert_sim.py`) |
| `data/` | expert-routing traces of gpt-oss-20b (`traces/`); the sample texts they came from are recreated by `scripts/fetch_sample_texts.sh` |
| `docs/` | `HANDOFF.md` (engineering log), `reports/` (benchmark results) |

## License

[PolyForm Noncommercial 1.0.0](LICENSE): free for personal projects, hobby use, research, education and other noncommercial purposes. Commercial use (by companies or individuals, for profit) is not permitted under this license. Contact the author for a commercial license.

ramgod links against [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), which is installed separately.

## Acknowledgements

Built on [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). Ideas from Apple's [LLM in a Flash](https://arxiv.org/abs/2312.11514), [Pre-gated MoE](https://arxiv.org/abs/2308.12066), PowerInfer, MoE-Infinity and AdapMoE.
