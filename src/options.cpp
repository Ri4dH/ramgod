#include "options.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

const char * mode_name(Mode m) {
    switch (m) {
        case Mode::none: return "none";
        case Mode::observe: return "observe";
        case Mode::fetch: return "fetch";
        case Mode::cache: return "cache";
    }
    return "?";
}

[[noreturn]] static void usage(int code = 2) {
    fprintf(code ? stderr : stdout,
        "ramgod: run Mixture-of-Experts models larger than RAM by streaming experts from the SSD\n\n"
        "usage:\n"
        "  ramgod chat        -m MODEL [options]           interactive chat\n"
        "  ramgod run         -m MODEL [-p PROMPT | -f FILE] [-n N] [options]\n"
        "  ramgod bench-fetch -m MODEL [-s SECONDS]        raw SSD read speed for whole experts\n\n"
        "options:\n"
        "  -n N                 tokens to generate (run; default 64)\n"
        "  -c N                 context size (default: prompt + n, or 4096 for chat)\n"
        "  --raw                run: send the prompt without the chat template\n"
        "  --temp T             sampling temperature (default 0 = greedy)\n"
        "  --top-p P            nucleus sampling (default 0.95, only with --temp > 0)\n"
        "  --seed N             sampling seed\n"
        "  -t N                 CPU threads for compute\n"
        "  -q                   run: print only the stats\n"
        "  -v, --verbose        show llama.cpp logs\n"
        "  --json FILE          run: write stats as JSON\n"
        "  --record FILE        run: save every layer's hidden state (training data for the predictor)\n\n"
        "engine:\n"
        "  --mode M             fetch (default) | none (plain llama.cpp) | observe | cache (experimental)\n"
        "  --pregate M          prefetch the M experts predicted for the next layer (0 = off; default:\n"
        "                       the model's top-k when experts are >= 8 MB, e.g. gpt-oss; off otherwise, e.g. qwen3moe)\n"
        "  --pregate-dry        measure the predictor without prefetching\n"
        "  --no-pregate-fit     ignore <model>.pregate (the learned correction from scripts/pregate_train.py)\n"
        "  --pregate-stats      also score self-check and 2-layers-ahead predictions\n"
        "  --io pread|advise    how I/O threads read (default advise = zero-copy)\n"
        "  --io-threads N       I/O threads (default 8)\n"
        "  --chunk-mb N         read size (default 4)\n"
        "  --pin-gb G           keep the most-used experts locked in RAM, up to G GB (default: 1/4 of RAM;\n"
        "                       --no-pin = off). --cache N [--pin] sets N experts per layer instead\n"
        "  --no-prefault        don't pre-map freshly read pages into llama.cpp's mapping (default: on,\n"
        "                       --touch-threads N (2), --touch-passes N (2))\n"
        "  --no-cancel          keep reading mispredicted prefetches (A/B only)\n"
        "  --pregate-ahead 1|2  also predict + prefetch layer L+2 from layer L (default 1)\n"
        "  --pregate-m2 M       experts prefetched for layer L+2 (default 2)\n\n"
        "llama.cpp knobs:\n"
        "  --poll 0..100        CPU threadpool polling level\n"
        "  --lazy on|auto|off   llama.cpp lazy tensor loading\n"
        "  --moe-cache-mib N    llama.cpp's GPU cache for CPU-resident experts\n"
        "  --moe-cpu-share F    share of moe-cache misses computed on the CPU\n"
        "  --dump-nodes         print the layer-0/1 graph and exit after one token\n");
    exit(code);
}

Opts parse_options(int argc, char ** argv) {
    if (argc < 2) usage();
    Opts o;
    o.cmd = argv[1];
    if (o.cmd == "-h" || o.cmd == "--help") usage(0);
    if (o.cmd != "run" && o.cmd != "chat" && o.cmd != "bench-fetch") usage();
    for (int i = 2; i < argc; i++) {
        const std::string s = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        auto inext = [&]() { return atoi(next().c_str()); };
        if (s == "-h" || s == "--help") usage(0);
        else if (s == "-m") o.model = next();
        else if (s == "-p") { o.prompt = next(); o.prompt_given = true; }
        else if (s == "-f") {
            std::ifstream in(next());
            if (!in) { fprintf(stderr, "cannot read prompt file\n"); exit(1); }
            std::stringstream ss; ss << in.rdbuf(); o.prompt = ss.str(); o.prompt_given = true;
        }
        else if (s == "-n") o.n_gen = inext();
        else if (s == "-c") o.n_ctx = inext();
        else if (s == "--raw") o.raw = true;
        else if (s == "--temp") o.temp = (float) atof(next().c_str());
        else if (s == "--top-p") o.top_p = (float) atof(next().c_str());
        else if (s == "--seed") o.seed = inext();
        else if (s == "-t") o.threads = inext();
        else if (s == "-q") o.quiet = true;
        else if (s == "--json") o.json = next();
        else if (s == "--record") o.record = next();
        else if (s == "--mode") {
            const std::string m = next();
            if (m == "none") o.mode = Mode::none;
            else if (m == "observe") o.mode = Mode::observe;
            else if (m == "fetch") o.mode = Mode::fetch;
            else if (m == "cache") o.mode = Mode::cache;
            else usage();
        }
        else if (s == "--pregate") { o.pregate_m = inext(); o.pregate = o.pregate_m > 0; o.pregate_set = true; }
        else if (s == "--pregate-dry") o.pregate_dry = true;
        else if (s == "--pregate-stats") o.pregate_stats = true;
        else if (s == "--two-sync") o.two_sync = true;
        else if (s == "--prefetch-first") o.prefetch_first = true;
        else if (s == "--no-pregate-fit") o.pregate_fit = false;
        else if (s == "--demand-chunk-kb") o.demand_chunk_kb = inext();
        else if (s == "--io") {
            const std::string v = next();
            if (v != "advise" && v != "pread") usage();
            o.io_advise = v == "advise";
        }
        else if (s == "--io-threads") o.io_threads = inext();
        else if (s == "--chunk-mb") o.chunk_mb = inext();
        else if (s == "--cache") o.cache = inext();
        else if (s == "--pin") o.pin = true;
        else if (s == "--pin-gb") o.pin_gb = (float) atof(next().c_str());
        else if (s == "--no-pin") o.pin_gb = 0;
        else if (s == "--prefault") o.prefault = true;
        else if (s == "--no-prefault") o.prefault = false;
        else if (s == "--no-cancel") o.cancel = false;
        else if (s == "--touch-passes") o.touch_passes = inext();
        else if (s == "--touch-threads") o.touch_threads = inext();
        else if (s == "--pregate-ahead") o.pregate_ahead = inext();
        else if (s == "--pregate-m2") o.pregate_m2 = inext();
        else if (s == "--poll") o.poll = inext();
        else if (s == "--lazy") {
            const std::string v = next();
            o.lazy = v == "off" ? 0 : v == "auto" ? 1 : v == "on" ? 2 : (usage(), -1);
        }
        else if (s == "--moe-cache-mib") o.moe_cache_mib = inext();
        else if (s == "--moe-cpu-share") o.moe_cpu_share = (float) atof(next().c_str());
        else if (s == "--dump-nodes") o.dump = true;
        else if (s == "-v" || s == "--verbose") o.verbose = true;
        else if (s == "-s") o.bench_s = atof(next().c_str());
        else if (s == "--compute-floor") o.compute_floor = inext();
        else usage();
    }
    if (o.mode == Mode::cache && o.cache <= 0) o.cache = 8;
    if (o.dump) o.n_gen = 1;
    if (o.model.empty()) { fprintf(stderr, "error: -m MODEL is required\n\n"); usage(); }
    if (o.n_gen < 1 || o.io_threads < 1 || o.chunk_mb < 1) usage();
    return o;
}
