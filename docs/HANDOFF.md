# ramgod: engineering log / handoff

## Goal
Run AI models larger than RAM on a Mac by streaming weights from the SSD, faster than what exists today (macOS swap or llama.cpp mmap).

The plan is **not** to make the SSD act like RAM. That's capped by bandwidth: unified RAM is ~68 GB/s, the SSD ~2 GB/s. The plan is to **read fewer bytes per token and read them more efficiently**:
1. Use Mixture-of-Experts (MoE) models. Only a few experts are active per token.
2. Keep the non-expert weights and frequently used ("hot") experts resident in RAM.
3. Predict and prefetch the experts the next layers will need, overlapping SSD reads with compute.
4. Lay the weights out on disk so each fetch is one large read. 8 MB reads are ~50x faster than 4 KB reads.

Prior art to know: Apple's "LLM in a Flash" paper, PowerInfer, FlexGen, AirLLM, llama.cpp `--n-cpu-moe` / `-ot` expert offload.

## Machine (the user's)
- Apple M1, **8 GB RAM**, 494 GB SSD, macOS 26.5.1. Disk free swings between ~2 and 37 GB depending on swap.
- Docker Desktop's VM, Chrome and others are usually running. Swap sits at 8.5–10 GB, which makes benchmarks noisy and can briefly fill the disk. Benchmark only after a reboot with those closed.
- **Benchmark plugged in with Low Power Mode off.** On battery in Low Power Mode, the small model ran at 30 tok/s instead of 60.
- After a reboot on the charger, macOS runs Spotlight (`mds_stores`) and photo analysis (`mediaanalysisd`). They take RAM away from caching the model and change big-model tok/s by 20–50% between runs.

## What exists
| Path | What |
|---|---|
| `scripts/offload_bench.py` | Benchmark. Modes: `ssd` (raw read speed per block size), `llm` (llama-bench configs + bytes read per token), `all` (both + writes report). |
| `docs/reports/offload-baseline.md` | Results of the latest `all` run (overwritten by each run). The clean-run results are copied below. |
| `~/models/gpt-oss-20b-Q4_K_M.gguf` | 11.6 GB MoE test model (unsloth). Outside the project. |
| `~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` | 0.8 GB model that fits in RAM (sets the speed ceiling). |
| `brew install llama.cpp` | Installed (v1.0.0, Metal). Provides `llama-bench`, `llama-cli`, `llama-gguf`, `llama-eval-callback`, etc. Headers and libs are in `$(brew --prefix llama.cpp)` and `$(brew --prefix ggml)`. |
| `scripts/expert_trace.cpp` | Expert routing tracer. Links libllama, reads the `ffn_moe_topk-<layer>` tensors through the eval callback, and writes `<out>.csv` (phase, token, layer, experts) and `<out>.meta.json` (expert byte sizes and file offsets from the GGUF). Build: `make trace` (output in `build/`). |
| `scripts/expert_analyze.py` | Reads traces and reports skew, reuse, and per-layer cache simulations (LRU, LFU, static hot set, Belady + bypass): hit rate, MB per token, RAM, I/O-only tok/s. |
| `data/{prose,code,docs}.txt` | Input texts: 2 Wikipedia articles, Python's `json/decoder.py`, the zsh man page. |
| `data/traces/` | Traces: `prose`, `code`, `docs` (1,024 prefill tokens each), `prose-gen` (256 prefill + 128 greedy-generated tokens). |
| `docs/reports/expert-trace.md` | Full step 2 analysis tables. |
| `scripts/expert_sim.py` | Step 3 simulator: per-layer LFU cache + next-layer prefetch (co-occurrence / previous-token predictors) + timing model → ms/token. |
| `src/` | **The engine (`ramgod`).** `ramgod.cpp` (CLI, llama.cpp hook, stats), `fetcher.{h,cpp}` (parallel pread fetcher into the page cache, LFU set, `mlock` pinning), `expert_cache.{h,cpp}` (engine-owned anonymous expert cache; thrashes on 8 GB, see below), `expert_map.{h,cpp}` (GGUF → per-expert byte ranges), `pregate.{h,cpp}` (next-layer predictor). Build: `make` → `build/ramgod`. |
| `runs/` | JSON results of engine runs (`--json`). |
| `scripts/engine_ab.py` | Alternating A/B benchmark of engine configs (median of rounds), writes `reports/engine-ab.md`. |
| `src/pregate.{h,cpp}` | Next-layer expert predictor (pre-gating). |

Run from the project root (`~/ramgod`):
```
./build/ramgod run -m ~/models/gpt-oss-20b-Q4_K_M.gguf -p "your prompt" -n 64 --mode fetch
./build/ramgod bench-fetch -m ~/models/gpt-oss-20b-Q4_K_M.gguf
python3 scripts/offload_bench.py all --small ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf --big ~/models/gpt-oss-20b-Q4_K_M.gguf
./build/expert_trace -m ~/models/gpt-oss-20b-Q4_K_M.gguf -f data/prose.txt -o data/traces/prose -n 1024 -b 256 2>/dev/null
python3 scripts/expert_analyze.py data/traces/{prose,code,docs,prose-gen} --report docs/reports/expert-trace.md
```
Commands must be on one line, or use `\` continuations. Pasting the multi-line form without backslashes broke once.

## Clean baseline (step 1, done 2026-11-26)
Two runs after a reboot with Docker and Chrome closed. Run 1 was on battery in Low Power Mode. Run 2 was plugged in, with Spotlight and photo analysis running.

SSD reads (page cache bypassed, 1 thread, QD1): 4 KB ≈ 32 MB/s (7.9k IOPS), 16 KB ≈ 115–150 MB/s, 64 KB ≈ 380–450 MB/s, 1 MB ≈ 1.3–1.4 GB/s, **8 MB ≈ 2.3 GB/s**.

| Config | Run 1 tok/s | Run 2 tok/s | Run 1 MB read/token | Run 2 MB read/token |
|---|---:|---:|---:|---:|
| Small model, in RAM (GPU) | 30.2 (Low Power Mode) | **59.5** | n/a | n/a |
| gpt-oss-20b, mmap, CPU only (`-ngl 0 -lm mmap --repack 0`) | 0.73 | 0.39 | 777 | 1,549 |
| gpt-oss-20b, attn on GPU + experts on CPU (`-ngl 99 -ncmoe 99 -lm mmap --repack 0`) | **0.83** | 0.65 | 691 | 853 |

MB read/token counts file pageins and includes model load, so it overstates the steady-state figure.

**Baseline to beat: 0.83 tok/s** (GPU attention + CPU experts, best run).

What this shows:
- **Generation is limited by SSD reads.** In every big-model run the model pulled ~550–600 MB/s from the SSD. tok/s ≈ that rate ÷ MB read per token, so the runs differ only in how much of the model the page cache kept. **Track MB read per token as the main metric.** tok/s depends on what else is using RAM.
- **llama.cpp's page faults produce ~18 KB reads.** iostat during generation (run 1, GPU config) showed ~18 KB per read, ~24k reads/s, ~415 MB/s. The same SSD does 2.3 GB/s with 8 MB reads, so there's roughly 5x headroom from read size alone.
- **The page cache already covers ~75–80% of each token.** The active set is ~2.31 GB per token (below), but steady-state reads were ~500 MB per token (415 MB/s × 1.2 s per token).
- If those ~500 MB were read in 8 MB chunks at ~2 GB/s, a token would take ~0.25 s, about **3–4 tok/s**, before any smarter expert caching.

Model facts (from the GGUF tensor table): expert tensors 10.18 GB, other weights 1.03 GB, token_embd 0.40 GB. 32 experts, top-4. **Active set ≈ 1.03 + 10.18 × 4/32 ≈ 2.31 GB per token.**

The first, noisy baseline (heavy swap, Docker running) gave 0.18 / 0.29 tok/s. Ignore it.

## Expert routing (step 2, done 2026-11-26)
gpt-oss-20b: 24 layers × 32 experts, top-4. **One expert = 13.25 MB**, stored as 3 slices (gate/up/down) of ~4.4 MB, each contiguous in the GGUF, because the expert index is the outermost dimension. Reading an expert is already 3 large reads, so the file may not need re-laying out.

| Trace | Top-4 share | Top-8 share | Reuse from previous token | Reuse from previous 16 |
|---|---:|---:|---:|---:|
| Uniform (no structure) | 12.5% | 25% | 12.5% | n/a |
| prose | 49% | 72% | 48% | 94% |
| code | 46% | 70% | 45% | 93% |
| docs (zsh man page) | 39% | 60% | 42% | 92% |
| generated tokens (128) | 43% | 66% | 46% | 92% |

Expert MB read per token with a per-layer cache of N experts (no cache = 1,272 MB). RAM = cache + 1.03 GB of non-expert weights:

| N per layer | RAM | LFU (prose / code / docs / gen) | Belady + bypass, optimal (prose / code / docs / gen) |
|---:|---:|---|---|
| 8 | 3.6 GB | 333 / 356 / 454 / 407 | 217 / 230 / 295 / 243 |
| 12 | 4.9 GB | 174 / 204 / 286 / 247 | 104 / 116 / 160 / 126 |
| 16 | 6.1 GB (too big) | 92 / 116 / 167 / 141 | 50 / 60 / 84 / 69 |

What this shows:
- **Routing is strongly skewed and local in time.** The top 4 experts per layer take 39–49% of picks (uniform: 12.5%), and nearly half of each token's experts were also used by the token before.
- **The hot set depends on the content.** A fixed hot set ranked on the other texts hit only 28–36% at N=8, against 60–72% when ranked on the same text. **The cache must adapt online (LFU/LRU), not be a precomputed list.** LFU beats LRU by a few points. They tie at N=4.
- **Generated tokens behave like prefill tokens** (46% reuse, similar hit rates). Prefill traces are a fair, ~40x faster substitute for decode traces.
- **The page cache already achieves roughly the N≈8 level.** In step 1, steady-state reads were ~500 MB per token. Caching alone at N=8–10 gains little. **The big gains are (a) read speed** (13 MB expert reads at ~2 GB/s instead of 18 KB page faults at ~0.4 GB/s) **and (b) closing the LFU → Belady gap** (~1.7x fewer bytes) with prediction or prefetch.
- I/O-only bound at N=10–12 with LFU at 2 GB/s: ~0.1–0.15 s per token, so **~6–10 tok/s before compute**. Compute time per token is still unmeasured, and it will likely be the real ceiling.
- The tracer's own decode ran at 0.22 tok/s (CPU only, every-layer callback sync, all-token logits). That's not a benchmark.

This llama.cpp build has `--lazy-mode` (on-demand row reads of marked tensors) and `moe_cache_size` (a device cache for host-resident experts). Check both as prior art before writing an engine.

## Lessons learned (don't repeat these)
- **Use `--repack 0`** on the oversized model. With repacking on, CPU weights are copied into ordinary memory, so the run swaps (SSD writes and wear) instead of streaming from the mmapped file.
- **Never use `--no-mmap` or mlock** on a model larger than RAM.
- **vm_stat Swapins/Swapouts are system-wide.** They mostly show other apps being pushed out of RAM. Count the model's reads from `Pageins` only. The script now does this.
- **SSD test:** use `F_NOCACHE` (48 on Darwin) and a preallocated buffer with `os.preadv`. Allocating a new buffer per `os.pread` gave 10x-too-low numbers under memory pressure.
- The script skips big-model runs when free disk is below 4 GB, because swap growth once took free disk down to 1.7 GB.
- `llama-gguf <file> r n` lists tensor names and sizes but not metadata values. The 32/top-4 expert counts above come from the model's published config.
- The small model's "first run" speed includes Metal shader compilation (~10 s).

## Step 3 + engine (2026-11-26)
**Result: `ramgod --mode fetch` runs gpt-oss-20b at 2.6–3.45 tok/s (typically ~3.0), vs 0.82–0.93 for the same llama.cpp setup without the hook: ~3.3x.** The output text is identical (greedy decoding), there's no swap, and prompt processing is ~4x faster (2.5 s vs 11.4 s for 13 tokens).

How it works (`src/ramgod.cpp`, `src/fetcher.cpp`): llama.cpp runs as usual (attention on GPU, experts on CPU from the mmapped file, `--repack 0` equivalent). The eval callback asks for every `ffn_moe_topk-L` tensor. Once a layer has routed, the fetcher `mincore()`s the chosen experts and reads the non-resident parts with 8 threads × 4 MB `pread`s. macOS's unified buffer cache means those reads fill the same pages llama.cpp's mmap uses, so the expert matmul then runs with no page faults.

Measurements:
- `ramgod bench-fetch`: random whole-expert reads, F_NOCACHE: 1 thread 1.3–2.3 GB/s, **8 threads × 4–8 MB = 4.3–4.4 GB/s**.
- Per token (fetch mode): ~85 ms compute, ~215–270 ms waiting for expert reads, ~400–550 MB read. **The wait is latency-bound, not bandwidth-bound.** Each layer only misses ~1.5–2 experts (~25 MB) and waits ~9 ms for them (~1.8 GB/s). A config that read 18% fewer bytes waited the same time.
- I/O thread count (8/16) and chunk size (1/2/4 MB) make no difference.
- The OS page cache keeps ~2.3–3 GB of experts (~7–9 per layer) resident but chooses badly: only a 35–54% hit rate, vs 64–74% for LFU at N=8 in the simulator.

What didn't work (don't retry as-is):
- **LFU steering with `madvise(MADV_DONTNEED)`** on evicted experts: no improvement (22–34% hits). macOS evicts single 16 KB pages scattered across experts, so many experts end up partly resident.
- **Engine-owned anonymous expert cache** (`--mode cache`, `src/expert_cache.cpp`): tensors are redirected into an anonymous region, filled with F_NOCACHE preads, LFU N per layer. It's correct (identical text) and hits the simulated 67–71%, but on 8 GB **macOS compresses and swaps the dirty pages (up to 10 GB swapped out per run)** and evicts the ~1 GB of non-expert weights, so it runs at 0.9–1.5 tok/s. **Lesson: on this machine, cached experts must stay clean file-backed pages that the OS can drop for free.** It might work on a 16 GB+ Mac.
- **Pinning the LFU set with `mlock` (`--cache N --pin`)**: N=6 reads 15–20% fewer bytes but isn't reliably faster (3-round A/B: 3.27 / 3.14 / 2.64 vs 3.08 / 3.02 / 2.97 tok/s for the OS cache), because the wait is latency-bound. N=8 fails: `mlock` refused 689 times (not enough free RAM to wire; the limit is 6.27 GB).
- **Next-layer prefetch from routing history** (co-occurrence / previous token): only 12–36% of prefetched experts were used (simulator).

**Benchmark noise:** single runs vary ±25% (mostly whatever else is using RAM, including Claude Code itself). Compare configs with alternating repeated runs, as in `runs/ab-*.json`.

## Step 4: overlap with pre-gating (2026-11-26, done)
**Current default (`ramgod run` with no flags) = fetch + zero-copy reads + pre-gated prefetch of 4 experts: 2.49 tok/s vs 0.62 for llama.cpp in the same A/B, i.e. 4.0x.** Absolute numbers were lower all afternoon than in the morning (llama.cpp itself 0.62–0.71 vs 0.82–0.93), so compare ratios.

| A/B (median, alternating rounds) | tok/s | MB/token | wait s/token |
|---|---:|---:|---:|
| User's clean run, Claude closed (`reports/engine-ab-20261126-161133.md`), before the prefetch fix: llama.cpp / fetch / +zero-copy / +pregate 4 / +zero-copy+pregate 4 | 0.71 / 2.05 / **2.20** / 1.80 / 2.03 | – / 674 / 641 / 827 / 796 | – / .334 / .288 / .232 / .188 |
| After the fix (`engine-ab-20261126-164337.md`): llama.cpp / zero-copy / **zero-copy + pregate 4** | 0.62 / 2.26 / **2.49** | – / 785 / 877 | – / .302 / .220 |
| Prefetch width (`engine-ab-20261126-163757.md`): pregate 4 / 5 / 6 | **2.57** / 2.26 / 2.02 | 868 / 1,068 / 1,299 | .210 / .238 / .282 |

- **Pre-gating predictor (`src/pregate.{h,cpp}`):** applies layer L+1's router (`post_attention_norm.weight`, `ffn_gate_inp.weight/bias`, f32 from the GGUF; RMSNorm eps from metadata) to layer L's `ffn_inp-L`. **Recall: 87% of the actual top-4 in the predicted top-4, 95.5% in top-6, 98% in top-8.** The self-check (layer L from itself) is 100%. Cost: ~7 ms/token on the CPU. `--pregate 0` turns it off; `--pregate-dry` measures without prefetching.
- **The fix that made prefetch pay off:** `prefetch()` only queues a "plan" job. An I/O thread does the `mincore()` and queues the reads. Before that, the model thread spent ~46 ms/token in `mincore` under the fetcher lock, which ate the whole gain. Demand `fetch()` also runs `mincore` outside the lock now. If a demand fetch hits an expert that's still queued for prefetch, its jobs are promoted to the front of the queue.
- **Prefetch exactly k (=4) experts.** Wider prefetch reads 20–50% more and is slower; the SSD's spare bandwidth isn't free (page-cache churn, kernel time).
- **Zero-copy reads (`--io advise`, default):** I/O threads call `F_RDADVISE` (on APFS it effectively blocks until the read is done, with no copy to user space), then a 1-byte pread to confirm. That's +7% over pread and cuts kernel CPU. **Prompt-sized requests (> k experts in a layer) use pread**, because `F_RDADVISE` made a 13-token prompt take 8 s instead of 2.9 s.
- Dead ends: issuing `F_RDADVISE` on the model thread (blocks, 242 ms/token); demand reads via `F_RDADVISE` + `mincore` polling (often didn't finish within 50 ms); `--poll 0` (non-spinning threadpool), no change.
- Instrumentation: per-token page faults and user/kernel CPU, hook timing, swap-out and compressor MB, `--dump-nodes`.
- Lesson: `engine_ab.py` used to overwrite `reports/engine-ab.md`. It now writes `reports/engine-ab-<stamp>.md`. The user's clean run was restored from their pasted output.

## Step 5: fairness checks + tuning sweep (2026-11-26 evening)
**Baselines a reviewer will ask about** (same machine, same prompt):
- `llama-bench` with **default settings: fails**, "failed to compute graph" (Metal runs out of memory).
- llama.cpp best config (`-ngl 99 -ncmoe 99 -lm mmap --repack 0`, = `ramgod --mode none`): 0.57–0.93 tok/s depending on the machine's state.
- + llama.cpp's own `--moe-cache-mib 1024/2048` (GPU cache of CPU experts): **slower**, 0.39 / 0.51 tok/s, with 13–20 GB compressed per run.
- + `--lazy on`: 0.67 tok/s, within noise. It targets per-layer embeddings, not experts.

**Sweep around the default** (alternating A/B, `reports/engine-ab-*.md`). Nothing beat the default (zero-copy + pregate 4, one layer ahead, 4 CPU threads):
| Variant | tok/s vs default | Why |
|---|---|---|
| I/O threads pre-touch pages in llama.cpp's mapping (`--prefault`) | 2.71 vs 2.78 | adds time to every awaited read |
| also prefetch L+2 (`--pregate-ahead 2`, 80% recall) | 2.29 vs 2.64 (m2=4); 2.63 vs 2.85 (m2=2) | more bytes → page-cache churn |
| pin LFU 6/8 per layer with prefetch (mlock now async on I/O threads) | 2.67 / 2.69 vs 2.79 | 17–26% fewer bytes but the same wait |
| pin 8 + ahead 2 | 2.26–2.46 vs 2.85 | |
| `-t 3 / 6 / 8` | 2.39 / 2.22 / 1.60 vs 2.65 | 4 = number of P-cores; more threads fight the I/O threads |

**Takeaway:** the wait (~0.19 s/token) no longer tracks bytes read. It's the latency of the ~13% mispredicted experts, plus prefetches that haven't finished within the ~7 ms window. The non-wait ~0.17 s/token is compute plus ~48 graph splits per token. `sample` couldn't attach (no permission), so the split cost is still unmeasured.

Also new: the `chat` command (chat template, gpt-oss reasoning shown dimmed, llama.cpp logs hidden unless `-v`), `--temp/--top-p/--seed`, and the source split into `options`, `engine`, `hook`, `sysstats`.

## Step 6: second model + release prep (2026-11-26 night)
**Qwen3-30B-A3B-Instruct-2507 Q4_K_M (18.6 GB, unsloth; 48 layers × 128 experts, top-8, 3.06 MB per expert):** works unchanged through the same hook (same graph names; router input `ffn_norm`, no router bias).
- A/B (`docs/reports/engine-ab-20261126-175752.md`, `-180117.md`): llama.cpp 1.16 tok/s; **ramgod without prefetch 2.57–2.59 (2.2x)**; with prefetch 8/6/4: 2.45–2.49. The predictor's recall is 89.4% top-8, but small experts load fast, so the extra per-layer sync and predictor cost more than they save. **Pregate is now automatic: on when experts are ≥ 8 MB (gpt-oss), off otherwise (Qwen3)**; `--pregate M` overrides.
- llama.cpp handles Qwen3 better than gpt-oss (1.16 vs ~0.7 tok/s), because 3 MB experts suffer less from 16 KB page faults.
- **The predictor took 86 ms/token on Qwen3.** It ranked three times per layer (next, self-check, 2-ahead) with a scalar loop. Now only the next layer is ranked unless `--pregate-stats`, and it uses Accelerate `cblas_sgemv`: 9 ms/token. Qwen3 2.12 → 2.51 tok/s.

**Release prep:**
- Repo restructured to the root (`src/ scripts/ tests/ docs/ data/`) with a `Makefile` (`make`, `make test`, `make trace`), `.gitignore` (build, runs, *.gguf) and `README.md`.
- `LICENSE` = PolyForm Noncommercial 1.0.0, because the user wants free personal/noncommercial use and no commercial use. Not OSI open source. The Required Notice line needs the user's name and GitHub username.
- Tests: `tests/test_core.cpp` writes a synthetic 2-layer MoE GGUF and checks expert byte ranges, the predictor math (both norm/bias variants), the fetcher (pread and zero-copy, LFU eviction, prefetch → fetch) and option parsing. `tests/test_sim.py` covers the simulators.
- New: `ramgod chat`; a warning when a model's graph has no `ffn_moe_topk` tensors; llama.cpp logs hidden unless `-v`.

## Step 7: published (2026-11-26)
- **The user's clean A/B (Claude closed, `docs/reports/engine-ab-20261126-182324.md`, raw runs in `docs/reports/ab-20261126-182324/`): llama.cpp 1.02 tok/s, ramgod without prefetch 3.27, ramgod default 3.46 (3.4x).** This is the README headline.
- The README figures are generated by `scripts/make_readme_assets.py` from that run plus `docs/images/race-text.json` (the generated text, now recorded by `--json` as `pieces`). The animated race is an SVG with SMIL `<set>` per token at its measured time, in real time with a 32 s loop. Light and dark variants are served through `<picture>`. Colors are dataviz reference slots, validated (blue/orange for ramgod/llama.cpp; violet/aqua for compute/SSD wait).
- To preview the SVGs: headless Chrome with an injected `setCurrentTime(t)` script. qlmanage crops, and `--virtual-time-budget` doesn't advance SMIL.

## Step 8: "make it faster" (2026-11-26 late)
New instrumentation: `SSD busy` (time with a read in flight, plus the GB/s while busy), `compute between layers` (from the hook returning to the next router output = layer L's experts on CPU + layer L+1's attention on GPU), and `--compute-floor N` (decodes one token N times at the same position: everything resident and mapped, no I/O).

Findings (gpt-oss-20b):
- **Compute floor: 0.109 s/token (9.2 tok/s) = 4.0 ms per layer.** That's the ceiling if reading were free.
- In real decoding the same between-layer compute took **7.9–10.8 ms per layer**: 2–2.7x the floor. Not the CPU kernels: it's the **~55k soft page faults per token**. Every freshly read 16 KB page has to be mapped into llama.cpp's address space on first touch, on the compute threads.
- **Fix: `--prefault`, toucher threads.** After a read completes (and after signalling it), the range goes to 2 dedicated toucher threads that touch each page through llama.cpp's mapping (base address learned from the first MUL_MAT_ID's src[0]). Between-layer compute drops to **5.2–6.1 ms/layer**. Paired single runs: +22–24% tok/s. The first attempt (touching on the I/O threads before signalling) delayed reads and gained nothing. Touching on the I/O threads after signalling cut compute too but delayed later reads. **Not yet the default:** it needs a clean A/B (the machine was swapping with Docker running when this was built).
- **One sync point per layer** (default now): `ffn_inp-L` is found among the topk node's ancestors (still live: the residual add consumes it later), so the predictor no longer needs its own graph stop. Self-check 100%, +2% (3.15 vs 3.08).
- SSD busy ~67–73% of the token at 2.6–2.8 GB/s, vs 4.2–5.3 GB/s possible with `F_RDADVISE` and many requests in flight (`bench-fetch` now compares pread vs advise). Balanced equal-size read splitting, chunk 1/2/3 MB and 16 I/O threads: no measurable gain.
- llama.cpp's `--moe-cache-mib 512` combined with ramgod: 1.62 vs 2.3+ tok/s, slower.
- Also new: `make BIN=build/ramgod-exp` builds an experimental binary without touching the one a benchmark uses. Lesson learned: rebuilding `build/ramgod` mid-A/B corrupts the A/B.

## Step 9: prefault twice, cancel wrong guesses, honest SSD ceiling (2026-11-27)
- **The user's clean A/B of one-pass prefault (`reports/engine-ab-20261127-003154.md`):** llama.cpp 0.67, default 2.54, `--prefault` 2.68 tok/s (+5%, won 2 of 3). Not the +22% the paired runs under memory pressure showed.
- **Why only +5%: on Apple Silicon a freshly read page faults twice.** Microbenchmark on a fresh mapping of resident file pages: the first touch is a counted soft fault (~1 µs/page), the second an *uncounted* one (~0.7 µs/page, presumably the arm64 access-flag fault), the third is free (0.007 µs). `mlock`+`munlock` and `madvise(MADV_WILLNEED)` behave the same as one touch. One-pass prefault left the second fault on the compute threads.
- **Fix: the toucher threads touch each page twice (`--touch-passes 2`, now the default together with prefault).** A/B `reports/engine-ab-20261127-010355.md`: no prefault 2.74 tok/s at 6.40 ms/layer compute; one pass 2.78 at 4.89; **two passes 2.91 at 4.42 ms/layer** (floor: 4.0). Two passes beat no prefault in all 3 rounds. Cost: read wait rose 0.200 → 0.223 s/token (touchers contend with the reads).
- Toucher threads 1 / 2 / 4: 2.85 / 2.85 / 2.78 tok/s (`reports/engine-ab-20261127-010913.md`), so 2 stays.
- **Qwen3-30B-A3B (`reports/engine-ab-20261127-011350.md`, Claude open): llama.cpp 0.97, no prefault 2.92, default (two-pass prefault) 3.15 tok/s = 3.2x.** Compute 2.34 → 1.91 ms/layer.
- **The user's clean A/B of the new default (Claude closed; `reports/engine-ab-20261127-012238.md`, `-013006.md`, raw runs copied to `reports/ab-20261127-*/`): gpt-oss llama.cpp 0.65 vs ramgod 2.78 tok/s (4.3x); Qwen3 0.91 vs 3.04 (3.3x).** These are the README numbers now (figures regenerated; the time chart's axis now scales to the data). The machine was slower overall than in the step 7 session (llama.cpp 0.65 vs 1.02), so the absolute gpt-oss number is lower than the old 3.46 while the ratio went up.
- **Cancel mispredicted prefetches** (default; `--no-cancel` for A/B): when a layer's real experts are known, unread jobs of its other prefetched experts are dropped. Only ~3.6 experts / 15 MB per token are caught; most wrong guesses are already read by then. Harmless, small.
- **The page cache, not the SSD, caps the read rate.** `bench-fetch`'s advise column used to count ranges already in RAM; it now skips them. Honest numbers: **F_NOCACHE pread 4.0–4.2 GB/s, reads into the page cache (F_RDADVISE) 3.0–3.2 GB/s** (8 GB machine, memory full, so every new page needs an eviction). ramgod reaches 2.8–2.9 GB/s while busy, with 7.1 reads in flight on average (new stat; 16 I/O threads: 12.7 in flight, same GB/s; `-t 3`: same GB/s). Read tuning is done; the I/O lever left is reading fewer bytes.
- llama.cpp's own allocations are small (Metal compute 147 MB, KV 12 MB), so there's no RAM to win back for cache there.
- `engine_ab.py` accepts ad-hoc configs (`"default --flag ..."`) and reports compute ms/layer.

## Step 10: read order + LFU pinning that doesn't churn (2026-11-27)
- New stats: end-of-run residency (`page cache at the end`: only **1.83 GB** of gpt-oss's 10.2 GB of experts were resident, 366 of 768 experts *partly*), and a **wait split**: time in layers that had to read an unpredicted expert (~0.12 s/token, 37% of layers, ~13 ms each) vs layers that only waited for late prefetches (~0.07 s/token).
- **Read order:** at each layer the hook queued layer L+1's prefetch *before* layer L's demand reads, so idle I/O threads started ~8 prefetch reads that the demand reads then waited behind. Now `fetch_begin(L)` → predict + prefetch L+1 → `fetch_wait(L)`. Paired runs: miss wait 0.124–0.135 → 0.104–0.110 s/token, prefetch starts later, net +3–5%. `--prefetch-first` = old order.
- **Self-eviction works but doesn't raise throughput:** microbenchmark, both `msync(MS_INVALIDATE)` and `madvise(MADV_DONTNEED)` drop the pages at once (0% still resident), but reads into the page cache stay at 3.4 GB/s with or without it. The ceiling is page-cache insertion itself.
- **LFU pinning churned:** the old policy admitted *every* needed expert and evicted the least-used, i.e. ~36 mlock + munlock of 13 MB per token (kernel time 0.36 → 0.6–0.8 s/token), which is why pinning read 20% fewer bytes but wasn't faster. Now a new expert replaces the least-used pinned one only if it has been used *more often* (counts halved every 16 tokens). A/B `reports/engine-ab-20261127-015041.md`: default 3.51, **pin 6: 3.71, pin 7: 3.79 tok/s** (604 / 506 / 487 MB/token), pinned configs won every round, kernel time unchanged. Pin 7 swapped 97 MB in one round.
- **Pinning is now the default, sized to 1/4 of RAM** (`--pin-gb G`, `--no-pin`; `--cache N --pin` still overrides): 8 GB Mac → 2.15 GB → 6 experts/layer on gpt-oss, 14 on Qwen3.
- **The user's clean A/B of this default (Claude closed; `reports/engine-ab-20261127-121259.md`, `-121930.md`, raw runs in `reports/ab-20261127-121*/`): gpt-oss llama.cpp 0.72 vs ramgod 3.66 tok/s (5.1x); Qwen3 1.12 vs 3.54 (3.2x).** README updated. gpt-oss runs swapped out 9–77 MB system-wide (the 1.9 GB pinned set pushes other apps' memory); Qwen3 0.
- Qwen3 A/B (`reports/engine-ab-20261127-015600.md`): no pin 3.34, **auto pin (14/layer) 3.47 tok/s**, 441 → 369 MB/token, won 2 of 3 rounds, no swap.

## Step 11: checked against colibri; nothing new beat the default (2026-11-27)
- **colibri** (github.com/JustVugg/colibri, same idea: stream MoE experts from disk through a cache) on this Mac, same Qwen3-30B-A3B Q4_K_M GGUF (its `link` import), same prompt, 48 tokens, alternated: colibri at its best setting (8 cached experts/layer) 1.66 tok/s decode, 7.1–7.5 s prompt; **ramgod 3.39–3.53 tok/s, 3.2 s prompt (~2x)**. colibri's cache is anonymous memory: caps 16 / 24 / 32 gave 0.91 / 0.78 / 0.39 tok/s with swap growing to 3.2 GB, the same trap as our step-3 anonymous cache. Its Metal graph doesn't cover `qwen3moe`; it has no gpt-oss support. Its other tricks (contiguous expert copy, cache-aware routing, multi-SSD mirrors, speculative drafting) need disk/hardware we don't have or change the output.
- A/B `reports/engine-ab-20261127-124338.md` (gpt-oss, Claude open): **default 3.99**; demand reads split into 1 MB / 512 KB pieces (`--demand-chunk-kb`, new, off) 3.86 / 3.90; `--pregate 5` 3.64 (+12% bytes); `--pregate-ahead 2 --pregate-m2 2` 3.86. With pinning, wider or earlier prefetch still doesn't pay.
- Where a token goes now (gpt-oss, ~0.25 s): compute ~0.10 s (4.2 ms/layer, floor 4.0), wait ~0.145 s. ~490 MB/token at ~2.7 GB/s is ~0.18 s of SSD time, so even perfect overlap tops out near 5 tok/s on this machine. Beyond that: fewer bytes (more RAM for the pinned set) or faster compute (experts on the GPU).

## Step 12: experts on the GPU, investigated, not viable on 8 GB (2026-11-27)
Goal: move the expert matmuls (~0.07 of the ~0.10 s/token compute on 4 CPU cores) to the M1 GPU. Findings:
- **Metal makes a whole no-copy buffer resident.** Microbenchmark: a 400 MB `newBufferWithBytesNoCopy` window over the mmapped model file, a kernel that reads only 13 MB of it: the first dispatch took 224 ms and left **100% of the 400 MB resident**. So the GPU can't read experts in place from llama.cpp's mapping without paging in every expert of the layer (this is also why llama.cpp's defaults fail on these models).
- **llama.cpp's own GPU expert cache** (`moe_cache_size`, `src/llama-moe-cache.cpp` at b1b770d9): a device "bank" of expert slots with a CRF-LRU, misses `memcpy`d from the host mapping in the scheduler's copy callback, `MUL_MAT_ID` on the bank with a slot map. With ramgod in front: 1 GB bank 1.43 tok/s, 2 GB 0.70 (default 3.36); bytes read 1,195 / 1,725 MB/token (vs 543), compute 19 / 46 ms/layer, 10–17 GB compressed system-wide. Causes: (1) the bank is anonymous memory, which on 8 GB pushes the experts out of the page cache and gets compressed; (2) ramgod still fetches experts the bank already holds; (3) `MUL_MAT_ID`'s src[0] is now the bank, so the prefault base isn't learned and every upload page-faults on the model thread. Compute floor with a 1.5 GB bank: 0.44 s/token vs 0.116 s on the CPU (12 GB read during the floor: thrashing).
- What a working version would need: a patched llama.cpp (no longer Homebrew's) whose bank is filled by GPU blits from small per-expert no-copy buffers over pages ramgod already read, plus ramgod mirroring the bank's LRU so it doesn't fetch bank hits. Estimated gain on this machine ~10–20% (GPU expert compute vs ~25 ms/token of blits), at the cost of shipping a llama.cpp fork. Not worth it on 8 GB; could be on 16 GB+ Macs, where the bank doesn't fight the page cache.

## Step 13: a learned correction for the predictor (2026-11-27)
The predictor applies layer L+1's router to layer L's hidden state, which misses the change layer L's own experts make. `scripts/pregate_train.py` fits per layer a linear correction (ridge regression, one lambda for all layers): layer L+1 is ranked by `(W + A)·h + b + c`. Same runtime cost; ramgod loads `<model>.pregate` automatically when it sits next to the model (`--no-pregate-fit` ignores it). Training data: `ramgod run --record FILE` saves every layer's `ffn_inp` (f16); the targets are exact (layer L+1's logits from the recorded `ffn_inp-(L+1)`).
- Data: ~19k tokens of local text read as prompts (Python's sources, man pages, markdown docs) + 8 recorded chat answers (~3,200 decoded tokens); held out: Wikipedia prose, `json/decoder.py`, the zsh man page, 4 other chat answers. ~45 min to record, 4.5 GB in `runs/pregate/` (deleted afterwards), 1 min to fit.
- Held-out recall@4: text 83.8% → 87.0%; decoded tokens 84.4% → 87.3% (trained on text + chat; chat alone 87.0%). Adding layer L's own routing as features: +0.1, dropped. Text-only training gave only +0.8 points in real decoding.
- Engine A/Bs (gpt-oss, 3 rounds each, Claude open): built-in prompt 48 tokens 4.25 → 4.09 (recall 87.0 → 88.0%); held-out "sky blue" prompt 96 tokens **3.92 → 4.23** (86.4 → 87.6%, won 3/3); fresh "adopting a dog" prompt 96 tokens **4.65 → 4.76** (88.3 → 90.1%, won 2/3, 5% fewer bytes). Net: small, +0–8%, recall +1–1.8 points every time. Kept as an optional per-model step; not trained for Qwen3 (pregate is off there).

## Step 14: release hardening for a Show HN (2026-11-27)
- **llama.cpp version:** `make` reads the commit from `$(LLAMA)/lib/cmake/llama/llama-config.cmake` and prints a note unless it's the tested one (b1b770d90, build 12359). Compared by commit prefix: the build number is a git commit count (a shallow clone says 1) and the hash length differs (Homebrew 9 characters, a shallow clone 7). If the hook never fires, ramgod's run-time warning now names the llama.cpp mismatch. README → Troubleshooting builds the tested llama.cpp from source (libraries only, ~1 min, needs cmake) and `make LLAMA=... GGML=...`; verified end to end, ramgod 3.44 tok/s on that build.
- README: an "Is it for you?" note (use plain llama.cpp when the model fits in RAM), a Related work section (colibri, with the same-Mac numbers from step 11), a call for numbers from other Macs. GitHub description updated to 3–5×.

## Next steps
1. ~~**Clean baseline.**~~ Done.
2. ~~**Expert routing trace.**~~ Done.
3. ~~**Simulate + first engine.**~~ Done, see above.
4. ~~**Overlap I/O with compute.**~~ Done (pre-gate 4 is the default).
   Remaining per-token budget at ~2.5 tok/s (~0.4 s): ~0.22 s waiting for reads, the rest compute + overhead. Ideas, in order:
   - Prefetch two layers ahead as well (lower recall, more time to hide the read).
   - Cut the ~45–50k soft page faults per token on llama.cpp's mapping (~800 MB of 16 KB faults). Remapping or touching freshly read experts in bulk from the I/O threads might help.
   - Only ~1.8 of 4.3 GB/s is used during bursts: try more I/O threads/QD for prefetch only, and smaller chunks for demand reads.
   - Re-run the user's clean A/B (`python3 scripts/engine_ab.py --model ~/models/gpt-oss-20b-Q4_K_M.gguf --rounds 3`, Claude closed) to get the headline number for the current default.
5. Measure the compute floor directly. ~85 ms/token is inferred from total − wait.
6. Make the cache-hit accounting partial-aware: the hit rate counts only fully resident experts, while a 16 KB boundary page missing is nearly free.
7. Prior art to compare: this llama.cpp build's `--lazy-mode on` and `moe_cache_size`.
8. Later: a larger-RAM-budget mode (anonymous cache) for 16 GB+ Macs, and a long-prompt path (op_offload is disabled in cache mode).

## Constraints from the user's CLAUDE.md
Keep files under 500 lines. Don't create files in the project root. Don't create docs unless asked (this handoff was requested).
