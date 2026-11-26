# Expert routing trace

Model: `gpt-oss-20b-Q4_K_M.gguf`: 24 layers, 32 experts, top-4. One expert = 13.25 MB. Non-expert weights = 1.03 GB (+ 0.40 GB embeddings, one row per token).
With no expert cache, each token reads 1,272 MB of experts.

## Skew and reuse

Uniform routing would give top-4 = 12%, top-8 = 25%, top-16 = 50%, entropy = 1.00, reuse = 12.5%.

| Trace | Tokens | Top-4 share | Top-8 share | Top-16 share | Entropy | Reuse (prev token) | Reuse (prev 4) | Reuse (prev 16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | 1024 | 49% | 72% | 92% | 0.79 | 47.7% | 74.5% | 93.5% |
| code | 1024 | 46% | 70% | 90% | 0.81 | 45.4% | 73.7% | 92.5% |
| docs | 1024 | 39% | 60% | 85% | 0.86 | 41.9% | 68.0% | 92.2% |
| prose-gen | 384 | 41% | 63% | 88% | 0.84 | 46.4% | 72.5% | 92.6% |

## Cache simulation: prose

Per-layer cache of N experts. RAM = cached experts + non-expert weights. tok/s ignores compute and assumes expert reads run at the given SSD rate. Static sets start preloaded; the other policies start empty.

| N per layer | Policy | Hit rate | Expert MB read / token | RAM (GB) | I/O-only tok/s @ 2 GB/s | I/O-only tok/s @ 0.415 GB/s |
|---:|---|---:|---:|---:|---:|---:|
| 4 | LRU | 47.6% | 666 | 2.3 | 3.0 | 0.6 |
| 4 | LFU | 47.6% | 666 | 2.3 | 3.0 | 0.6 |
| 4 | static, ranked on other texts | 17.2% | 1,054 | 2.3 | 1.9 | 0.4 |
| 4 | static, ranked on this text (optimistic) | 49.5% | 643 | 2.3 | 3.1 | 0.6 |
| 4 | Belady + bypass (optimal bound) | 61.1% | 495 | 2.3 | 4.0 | 0.8 |
| 8 | LRU | 69.5% | 388 | 3.6 | 5.2 | 1.1 |
| 8 | LFU | 73.8% | 333 | 3.6 | 6.0 | 1.2 |
| 8 | static, ranked on other texts | 31.7% | 869 | 3.6 | 2.3 | 0.5 |
| 8 | static, ranked on this text (optimistic) | 72.4% | 351 | 3.6 | 5.7 | 1.2 |
| 8 | Belady + bypass (optimal bound) | 83.0% | 217 | 3.6 | 9.2 | 1.9 |
| 12 | LRU | 83.5% | 210 | 4.9 | 9.5 | 2.0 |
| 12 | LFU | 86.3% | 174 | 4.9 | 11.5 | 2.4 |
| 12 | static, ranked on other texts | 45.7% | 691 | 4.9 | 2.9 | 0.6 |
| 12 | static, ranked on this text (optimistic) | 85.2% | 188 | 4.9 | 10.6 | 2.2 |
| 12 | Belady + bypass (optimal bound) | 91.9% | 104 | 4.9 | 19.3 | 4.0 |
| 16 | LRU | 91.7% | 106 | 6.1 | 18.8 | 3.9 |
| 16 | LFU | 92.8% | 92 | 6.1 | 21.7 | 4.5 |
| 16 | static, ranked on other texts | 59.0% | 521 | 6.1 | 3.8 | 0.8 |
| 16 | static, ranked on this text (optimistic) | 92.4% | 96 | 6.1 | 20.8 | 4.3 |
| 16 | Belady + bypass (optimal bound) | 96.0% | 50 | 6.1 | 39.6 | 8.2 |

## Cache simulation: code

Per-layer cache of N experts. RAM = cached experts + non-expert weights. tok/s ignores compute and assumes expert reads run at the given SSD rate. Static sets start preloaded; the other policies start empty.

| N per layer | Policy | Hit rate | Expert MB read / token | RAM (GB) | I/O-only tok/s @ 2 GB/s | I/O-only tok/s @ 0.415 GB/s |
|---:|---|---:|---:|---:|---:|---:|
| 4 | LRU | 45.3% | 696 | 2.3 | 2.9 | 0.6 |
| 4 | LFU | 45.3% | 696 | 2.3 | 2.9 | 0.6 |
| 4 | static, ranked on other texts | 17.3% | 1,053 | 2.3 | 1.9 | 0.4 |
| 4 | static, ranked on this text (optimistic) | 46.0% | 687 | 2.3 | 2.9 | 0.6 |
| 4 | Belady + bypass (optimal bound) | 59.7% | 512 | 2.3 | 3.9 | 0.8 |
| 8 | LRU | 67.9% | 408 | 3.6 | 4.9 | 1.0 |
| 8 | LFU | 72.0% | 356 | 3.6 | 5.6 | 1.2 |
| 8 | static, ranked on other texts | 27.7% | 919 | 3.6 | 2.2 | 0.5 |
| 8 | static, ranked on this text (optimistic) | 69.6% | 386 | 3.6 | 5.2 | 1.1 |
| 8 | Belady + bypass (optimal bound) | 81.9% | 230 | 3.6 | 8.7 | 1.8 |
| 12 | LRU | 82.1% | 228 | 4.9 | 8.8 | 1.8 |
| 12 | LFU | 84.0% | 204 | 4.9 | 9.8 | 2.0 |
| 12 | static, ranked on other texts | 41.6% | 743 | 4.9 | 2.7 | 0.6 |
| 12 | static, ranked on this text (optimistic) | 82.4% | 224 | 4.9 | 8.9 | 1.9 |
| 12 | Belady + bypass (optimal bound) | 90.9% | 116 | 4.9 | 17.3 | 3.6 |
| 16 | LRU | 90.2% | 125 | 6.1 | 16.1 | 3.3 |
| 16 | LFU | 90.9% | 116 | 6.1 | 17.2 | 3.6 |
| 16 | static, ranked on other texts | 51.5% | 617 | 6.1 | 3.2 | 0.7 |
| 16 | static, ranked on this text (optimistic) | 90.3% | 123 | 6.1 | 16.2 | 3.4 |
| 16 | Belady + bypass (optimal bound) | 95.3% | 60 | 6.1 | 33.1 | 6.9 |

## Cache simulation: docs

Per-layer cache of N experts. RAM = cached experts + non-expert weights. tok/s ignores compute and assumes expert reads run at the given SSD rate. Static sets start preloaded; the other policies start empty.

| N per layer | Policy | Hit rate | Expert MB read / token | RAM (GB) | I/O-only tok/s @ 2 GB/s | I/O-only tok/s @ 0.415 GB/s |
|---:|---|---:|---:|---:|---:|---:|
| 4 | LRU | 41.8% | 740 | 2.3 | 2.7 | 0.6 |
| 4 | LFU | 41.8% | 740 | 2.3 | 2.7 | 0.6 |
| 4 | static, ranked on other texts | 19.7% | 1,022 | 2.3 | 2.0 | 0.4 |
| 4 | static, ranked on this text (optimistic) | 39.0% | 776 | 2.3 | 2.6 | 0.5 |
| 4 | Belady + bypass (optimal bound) | 55.2% | 570 | 2.3 | 3.5 | 0.7 |
| 8 | LRU | 60.7% | 499 | 3.6 | 4.0 | 0.8 |
| 8 | LFU | 64.3% | 454 | 3.6 | 4.4 | 0.9 |
| 8 | static, ranked on other texts | 35.9% | 815 | 3.6 | 2.5 | 0.5 |
| 8 | static, ranked on this text (optimistic) | 60.0% | 509 | 3.6 | 3.9 | 0.8 |
| 8 | Belady + bypass (optimal bound) | 76.8% | 295 | 3.6 | 6.8 | 1.4 |
| 12 | LRU | 75.0% | 318 | 4.9 | 6.3 | 1.3 |
| 12 | LFU | 77.5% | 286 | 4.9 | 7.0 | 1.5 |
| 12 | static, ranked on other texts | 49.7% | 640 | 4.9 | 3.1 | 0.6 |
| 12 | static, ranked on this text (optimistic) | 74.6% | 323 | 4.9 | 6.2 | 1.3 |
| 12 | Belady + bypass (optimal bound) | 87.4% | 160 | 4.9 | 12.5 | 2.6 |
| 16 | LRU | 85.5% | 184 | 6.1 | 10.9 | 2.3 |
| 16 | LFU | 86.9% | 167 | 6.1 | 12.0 | 2.5 |
| 16 | static, ranked on other texts | 62.7% | 475 | 6.1 | 4.2 | 0.9 |
| 16 | static, ranked on this text (optimistic) | 85.5% | 185 | 6.1 | 10.8 | 2.2 |
| 16 | Belady + bypass (optimal bound) | 93.4% | 84 | 6.1 | 23.9 | 5.0 |

## Cache simulation: prose-gen

Per-layer cache of N experts. RAM = cached experts + non-expert weights. tok/s ignores compute and assumes expert reads run at the given SSD rate. Static sets start preloaded; the other policies start empty.

| N per layer | Policy | Hit rate | Expert MB read / token | RAM (GB) | I/O-only tok/s @ 2 GB/s | I/O-only tok/s @ 0.415 GB/s |
|---:|---|---:|---:|---:|---:|---:|
| 4 | LRU | 46.3% | 683 | 2.3 | 2.9 | 0.6 |
| 4 | LFU | 46.3% | 683 | 2.3 | 2.9 | 0.6 |
| 4 | static, ranked on other texts | 31.0% | 877 | 2.3 | 2.3 | 0.5 |
| 4 | static, ranked on this text (optimistic) | 40.9% | 752 | 2.3 | 2.7 | 0.6 |
| 4 | Belady + bypass (optimal bound) | 59.6% | 514 | 2.3 | 3.9 | 0.8 |
| 8 | LRU | 66.8% | 422 | 3.6 | 4.7 | 1.0 |
| 8 | LFU | 68.0% | 407 | 3.6 | 4.9 | 1.0 |
| 8 | static, ranked on other texts | 47.1% | 674 | 3.6 | 3.0 | 0.6 |
| 8 | static, ranked on this text (optimistic) | 62.7% | 474 | 3.6 | 4.2 | 0.9 |
| 8 | Belady + bypass (optimal bound) | 80.9% | 243 | 3.6 | 8.2 | 1.7 |
| 12 | LRU | 80.8% | 244 | 4.9 | 8.2 | 1.7 |
| 12 | LFU | 80.6% | 247 | 4.9 | 8.1 | 1.7 |
| 12 | static, ranked on other texts | 60.6% | 501 | 4.9 | 4.0 | 0.8 |
| 12 | static, ranked on this text (optimistic) | 77.9% | 281 | 4.9 | 7.1 | 1.5 |
| 12 | Belady + bypass (optimal bound) | 90.1% | 126 | 4.9 | 15.9 | 3.3 |
| 16 | LRU | 89.6% | 132 | 6.1 | 15.2 | 3.1 |
| 16 | LFU | 88.9% | 141 | 6.1 | 14.2 | 2.9 |
| 16 | static, ranked on other texts | 71.9% | 357 | 6.1 | 5.6 | 1.2 |
| 16 | static, ranked on this text (optimistic) | 88.4% | 148 | 6.1 | 13.5 | 2.8 |
| 16 | Belady + bypass (optimal bound) | 94.6% | 69 | 6.1 | 29.2 | 6.1 |
