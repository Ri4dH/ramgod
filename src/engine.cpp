#include "engine.h"

#include "ggml-backend.h"

#include <chrono>
#include <sys/sysctl.h>
#include <cstdio>

Engine::~Engine() {
    fetcher.reset();   // stop I/O and toucher threads before llama.cpp unmaps the model they touch
    if (hook.rec) fclose(hook.rec);
    if (ctx) llama_free(ctx);
    if (pool_) pool_free_(pool_);
    if (model) llama_model_free(model);
    llama_backend_free();
}

bool Engine::open(int n_ctx, std::string & err) {
    if (o.mode == Mode::fetch) {
        FetchConfig fc;
        fc.threads = o.io_threads;
        fc.chunk_bytes = (uint64_t) o.chunk_mb << 20;
        fc.demand_chunk_bytes = (uint64_t) o.demand_chunk_kb << 10;
        fc.cache_per_layer = o.cache;
        fc.pin = o.pin;
        if (o.cache <= 0 && o.pin_gb != 0) {   // default: pin an LFU set sized to a share of RAM
            uint64_t ram = 0; size_t len = sizeof ram;
            sysctlbyname("hw.memsize", &ram, &len, nullptr, 0);
            const double budget = o.pin_gb > 0 ? o.pin_gb * 1e9 : ram / 4.0;
            const double per_layer = (double) map.n_layer * map.expert_bytes(0, 0);
            const int n = per_layer > 0 ? (int) (budget / per_layer) : 0;
            if (n >= 1 && n < map.n_expert) { fc.cache_per_layer = n; fc.pin = true; }
        }
        pinned_per_layer = fc.pin ? fc.cache_per_layer : 0;
        fc.zero_copy = o.io_advise;
        fc.prefault = o.prefault;
        fc.cancel = o.cancel;
        fc.touch_passes = o.touch_passes;
        fc.touch_threads = o.touch_threads;
        fetcher = std::make_unique<Fetcher>(map, fc);
        if (!fetcher->open(err)) return false;
    }
    if (o.mode == Mode::cache) {
        CacheConfig cc;
        cc.threads = o.io_threads;
        cc.chunk_bytes = (uint64_t) o.chunk_mb << 20;
        cc.per_layer = o.cache;
        cache = std::make_unique<ExpertCache>(map, cc);
        if (!cache->open(err)) return false;
    }

    llama_backend_init();
    static const llama_model_tensor_buft_override overrides[] = {
        {"\\.ffn_(up|down|gate|gate_up)_exps", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.tensor_buft_overrides = overrides;   // experts stay in the CPU mmap (= llama.cpp -ncmoe 99)
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;             // = --repack 0: never copy experts into anonymous memory
    if (o.lazy >= 0) mp.lazy_mode = (llama_lazy_mode) o.lazy;
    const auto t0 = std::chrono::steady_clock::now();
    model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!model) { err = "failed to load " + o.model; return false; }
    load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    vocab = llama_model_get_vocab(model);

    hook.mode = o.mode;
    hook.n_layer = map.n_layer;
    hook.k = map.n_expert_used;
    hook.fetcher = fetcher.get();
    hook.map = &map;
    hook.cache = cache.get();
    hook.dump = o.dump;
    if (!o.record.empty()) {
        hook.rec = fopen(o.record.c_str(), "wb");
        if (!hook.rec) { err = "cannot write " + o.record; return false; }
    }
    // Prefetching pays off when an expert read takes long (gpt-oss: 13 MB experts, +10-17%). With small
    // experts (qwen3moe: 3 MB) the extra per-layer sync and predictor cost more than they save.
    const bool big_experts = map.expert_bytes(0, 0) >= (8ull << 20);
    const bool use_pregate = o.pregate_set ? o.pregate : (o.pregate && big_experts);
    if ((use_pregate || o.pregate_dry) && o.mode != Mode::none) {
        if (!pregate.load(o.model, map.n_layer, err)) { err = "pregate: " + err; return false; }
        if (o.pregate_fit && !pregate.load_fit(o.model, err)) fprintf(stderr, "ramgod: %s; using the plain predictor\n", err.c_str());
        hook.pg = &pregate;
        hook.pg_m = o.pregate_m > 0 ? o.pregate_m : map.n_expert_used;
        hook.pg_prefetch = !o.pregate_dry && o.mode == Mode::fetch;
        hook.pred.assign(map.n_layer, {});
        hook.pred_self.assign(map.n_layer, {});
        hook.pred2.assign(map.n_layer, {});
        hook.pg_ahead = o.pregate_ahead;
        hook.pg_m2 = o.pregate_m2;
        hook.pg_stats = o.pregate_stats || o.pregate_dry;
        hook.one_sync = !o.two_sync;
        hook.prefetch_first = o.prefetch_first;
    }

    cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = cparams.n_ubatch = std::min<uint32_t>((uint32_t) n_ctx, 512);
    if (o.mode != Mode::none) { cparams.cb_eval = hook_eval_cb; cparams.cb_eval_user_data = &hook; }
    if (o.threads > 0) cparams.n_threads = cparams.n_threads_batch = o.threads;
    if (o.moe_cache_mib > 0) cparams.moe_cache_size = (size_t) o.moe_cache_mib << 20;
    if (o.moe_cpu_share >= 0) cparams.moe_cache_cpu_share = o.moe_cpu_share;
    // in cache mode, expert weights must never be copied to the GPU before ensure() has filled them
    if (o.mode == Mode::cache) cparams.op_offload = false;
    ctx = llama_init_from_model(model, cparams);
    if (!ctx) { err = "failed to create context"; return false; }

    if (o.poll >= 0) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        auto pool_new = (decltype(&ggml_threadpool_new)) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
        pool_free_ = (decltype(&ggml_threadpool_free)) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
        if (!pool_new || !pool_free_) { err = "CPU backend has no threadpool API"; return false; }
        ggml_threadpool_params tp = ggml_threadpool_params_default(cparams.n_threads);
        tp.poll = (uint32_t) o.poll;
        pool_ = pool_new(&tp);
        llama_attach_threadpool(ctx, pool_, pool_);
    }
    return true;
}

FetchStats Engine::fetch_stats() {
    if (fetcher) return fetcher->stats();
    FetchStats f;
    if (cache) {
        const CacheStats c = cache->stats();
        f.experts_requested = c.requested;
        f.experts_resident = c.hits;
        f.experts_evicted = c.evictions;
        f.bytes_read = c.bytes_read;
        f.wait_s = c.wait_s;
    }
    return f;
}

llama_sampler * make_sampler(const Opts & o) {
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (o.temp <= 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(o.top_p, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(o.temp));
        llama_sampler_chain_add(chain, llama_sampler_init_dist((uint32_t) (o.seed ? o.seed : LLAMA_DEFAULT_SEED)));
    }
    return chain;
}
