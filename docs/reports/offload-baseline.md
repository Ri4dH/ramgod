# SSD offload baseline (2026-11-26 13:11)

**Machine:** Apple M1, 8 GB RAM, macOS 26.5.1, disk free 36Gi

## SSD read bandwidth (page cache bypassed, file: `gpt-oss-20b-Q4_K_M.gguf`)

| Pattern (1 thread, QD1) | MB/s (median of 3) | Range | IOPS |
|---|---:|---:|---:|
| 4 KB random | 32 | 31-33 | 7,887 |
| 16 KB random | 116 | 115-117 | 7,053 |
| 64 KB random | 378 | 373-390 | 5,767 |
| 1 MB random | 1,389 | 1,385-1,443 | 1,324 |
| 8 MB random | 2,365 | 2,262-2,386 | 282 |
| 8 MB sequential | 1,951 | 1,867-1,961 | 233 |

## llama.cpp generation (32 tokens x 3 reps, no warmup)

| Config | Model | First run t/s | Steady t/s | Model MB read / token | Model SSD MB/s | Swap in / out (system-wide) | Note |
|---|---|---:|---:|---:|---:|---:|---|
| small, fully in RAM (GPU) | `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | 58.30 | 59.47 | 10 | 593 | 0 / 0 MB | in-RAM speed ceiling for this machine |
| big, mmap, CPU only | `gpt-oss-20b-Q4_K_M.gguf` | 0.35 | 0.39 | 1,549 | 600 | 0 / 0 MB | naive 'storage as RAM': OS pages weights in from SSD |
| big, mmap, attn on GPU + experts on CPU | `gpt-oss-20b-Q4_K_M.gguf` | 0.62 | 0.65 | 853 | 557 | 0 / 0 MB | current llama.cpp best practice for MoE offload; the number to beat |

Model MB/token = vm_stat file pageins x page size / tokens generated; it includes model load, so it overstates steady-state reads (heavily for the small model, which is in RAM). It is the metric to drive down. Swap counters are system-wide: they mostly reflect other apps being pushed out of RAM, not llama.cpp. The small model's first-run figure includes Metal shader compilation.
