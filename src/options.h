// options: command-line parsing for ramgod.
#pragma once

#include <string>

enum class Mode { none, observe, fetch, cache };

const char * mode_name(Mode m);

struct Opts {
    std::string cmd;                 // run | chat | bench-fetch
    std::string model, json, record;
    std::string prompt = "Explain how a solid-state drive stores data, in simple terms.";
    bool prompt_given = false;
    Mode mode = Mode::fetch;
    int n_gen = 64, n_ctx = 0, threads = 0;
    bool quiet = false;
    bool raw = false;                // run: feed the prompt as-is instead of applying the chat template

    // fetcher
    int io_threads = 8, chunk_mb = 4;
    bool io_advise = true;           // zero-copy reads (A/B: +7%)
    bool prefault = true;            // toucher threads pre-map read pages in llama.cpp's mapping
    int touch_threads = 2;
    int touch_passes = 2;            // --prefault: touches per page
    bool cancel = true;              // drop unread mispredicted prefetches (--no-cancel for A/B)
    int pregate_ahead = 1;           // also prefetch for layer L+2 when 2
    int pregate_m2 = 2;              // experts prefetched for layer L+2 (most confident first)
    int cache = 0;                   // LFU set of N experts per layer (fetch: steering, cache: owned RAM)
    bool pin = false;                // mlock() the LFU set
    float pin_gb = -1;               // default LFU+pin budget when --cache isn't given (-1 = 1/4 of RAM, 0 = off)

    // next-layer prediction
    bool pregate = true;             // prefetch predicted experts (gpt-oss A/B: +10-17%)
    bool pregate_set = false;        // --pregate given; otherwise auto: on only for large experts
    int pregate_m = -1;              // -1 = the model's top-k (4 for gpt-oss, 8 for qwen3moe)
    bool pregate_dry = false;
    bool pregate_stats = false;      // score the self-check and 2-ahead predictions too
    int demand_chunk_kb = 0;         // read size for demand reads (0 = --chunk-mb)
    bool pregate_fit = true;         // use <model>.pregate if present (--no-pregate-fit)
    bool prefetch_first = false;     // old order of reads at each layer (A/B only)
    bool two_sync = false;           // old behaviour: a separate graph stop for ffn_inp (A/B only)

    // llama.cpp knobs (also used to give the plain-llama.cpp baseline its best settings)
    int poll = -1;                   // CPU threadpool polling level 0..100 (-1 = llama.cpp default)
    int lazy = -1;                   // llama_lazy_mode (-1 = llama.cpp default)
    int moe_cache_mib = 0;           // llama.cpp's GPU cache for CPU-resident experts
    float moe_cpu_share = -1;        // share of moe-cache misses computed on the CPU (-1 = default)

    // sampling
    float temp = 0.0f;               // 0 = greedy
    float top_p = 0.95f;
    int seed = 0;

    // debugging / benchmarks
    bool dump = false;
    bool verbose = false;            // show llama.cpp logs
    double bench_s = 3.0;
    int compute_floor = 0;           // run: decode one token N times at the same position (no I/O)
};

Opts parse_options(int argc, char ** argv);
