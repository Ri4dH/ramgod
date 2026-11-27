// engine: a llama.cpp model + context with ramgod's expert streaming attached.
#pragma once

#include "expert_cache.h"
#include "expert_map.h"
#include "fetcher.h"
#include "hook.h"
#include "options.h"
#include "pregate.h"

#include "ggml-cpu.h"
#include "llama.h"

#include <memory>
#include <string>

struct Engine {
    const Opts & o;
    const ExpertMap & map;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    std::unique_ptr<Fetcher> fetcher;
    std::unique_ptr<ExpertCache> cache;
    Pregate pregate;
    Hook hook;
    llama_context_params cparams{};
    double load_s = 0;
    int pinned_per_layer = 0;   // experts per layer kept mlock()ed (0 = none)

    Engine(const Opts & opts, const ExpertMap & m) : o(opts), map(m) {}
    ~Engine();
    // n_ctx: context size. Returns false (with err) on failure.
    bool open(int n_ctx, std::string & err);

    FetchStats fetch_stats();   // fetcher or cache counters, in FetchStats form

private:
    ggml_threadpool_t pool_ = nullptr;
    void (*pool_free_)(ggml_threadpool_t) = nullptr;
};

// Sampler chain from the options (greedy when temp == 0).
llama_sampler * make_sampler(const Opts & o);
