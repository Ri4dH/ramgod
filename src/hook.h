// hook: llama.cpp eval callback that drives expert fetching.
//
// The callback asks the scheduler for two tensors per layer:
//   ffn_inp-L       residual stream after layer L's attention: the pre-gating predictor ranks
//                   layer L+1's experts from it and the fetcher starts reading the top M
//   ffn_moe_topk-L  the experts layer L's router picked: the fetcher makes sure they're in RAM
//                   before the expert matmuls of layer L run
#pragma once

#include <cstdio>

#include "options.h"
#include "pregate.h"

#include <chrono>
#include <cstdint>
#include <vector>

struct ggml_tensor;
class Fetcher;
class ExpertCache;

struct Hook {
    Mode mode = Mode::none;
    int n_layer = 0, k = 0;
    Fetcher * fetcher = nullptr;
    const struct ExpertMap * map = nullptr;
    ExpertCache * cache = nullptr;
    uint64_t calls = 0, bad = 0;
    bool dump = false;                              // print layer-0/1 graph nodes once (debug)

    const Pregate * pg = nullptr;                   // next-layer predictor (decode only)
    int pg_m = 4;                                   // predicted experts scored / prefetched per layer
    bool pg_prefetch = false;
    std::vector<std::vector<int>> pred, pred_self, pred2;  // per layer: ranking from L-1 / L / L-2
    PregateStats st, st_self, st2;
    int pg_ahead = 1;                               // 2: also prefetch layer L+2
    int pg_m2 = 2;                                  // experts prefetched for layer L+2
    bool pg_stats = false;                          // also score self-check and 2-ahead predictions
    bool prefetch_first = false;                    // old order: queue L+1's prefetch before L's reads (A/B only)
    bool one_sync = true;                           // read ffn_inp at the topk callback (1 stop per layer)
    bool warned_no_inp = false;

    double t_inp_read = 0, t_inp_rank = 0, t_inp_prefetch = 0, t_topk_read = 0;   // seconds in the hook
    double t_between = 0;                           // layer-to-layer compute (decode), seconds
    std::chrono::steady_clock::time_point last_return;
    bool has_last = false;
    std::vector<int32_t> scratch;
    FILE * rec = nullptr;                           // --record: every layer's ffn_inp, for training the predictor
};

// ggml_backend_sched_eval_callback; user data is a Hook*.
bool hook_eval_cb(ggml_tensor * t, bool ask, void * user_data);
