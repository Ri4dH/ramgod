// ramgod: run Mixture-of-Experts models larger than RAM by streaming experts from the SSD.
//
// llama.cpp does the math (attention on the GPU, experts on the CPU from the mmapped GGUF). ramgod
// hooks the per-layer router outputs and makes the chosen experts resident before they are used:
//   * the experts layer L picked are read with parallel multi-MB reads instead of 16 KB page faults
//   * layer L+1's experts are predicted from layer L's hidden state (pre-gating) and prefetched
//     while layer L computes
// See README.md for results and HANDOFF.md for the full engineering log.
#include "engine.h"
#include "sysstats.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

static std::string piece(const llama_vocab * v, llama_token t, bool special) {
    char buf[256];
    const int n = llama_token_to_piece(v, t, buf, sizeof buf, 0, special);
    return n > 0 ? std::string(buf, n) : "";
}

static std::vector<llama_token> tokenize(const llama_vocab * v, const std::string & text, bool add_special) {
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(v, text.data(), (int) text.size(), toks.data(), (int) toks.size(), add_special, true);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(v, text.data(), (int) text.size(), toks.data(), (int) toks.size(), add_special, true); }
    toks.resize(n > 0 ? n : 0);
    return toks;
}

// Warns once if the hook never saw a router output (an architecture whose graph names differ).
static void check_hooked(Engine & e) {
    static bool warned = false;
    if (warned || e.o.mode == Mode::none || e.hook.calls > 0) return;
    warned = true;
    fprintf(stderr, "warning: ramgod couldn't hook this model (no 'ffn_moe_topk-<layer>' tensors seen for %s), so expert "
                    "streaming is off and it runs at plain llama.cpp speed.\n", e.map.arch.c_str());
    // commit hashes are recorded at different lengths (Homebrew 9, a shallow clone 7): compare the common prefix
    const size_t n = std::min(strlen(RAMGOD_LLAMA_COMMIT), strlen(RAMGOD_TESTED_LLAMA));
    if (n < 7 || strncmp(RAMGOD_LLAMA_COMMIT, RAMGOD_TESTED_LLAMA, n) != 0)
        fprintf(stderr, "         ramgod was built against llama.cpp commit %s but is tested with commit %s (build 12359); a newer "
                        "llama.cpp may have renamed its graph tensors. See README.md, Troubleshooting.\n", RAMGOD_LLAMA_COMMIT, RAMGOD_TESTED_LLAMA);
    else
        fprintf(stderr, "         Please open an issue with the output of `ramgod run -m MODEL --dump-nodes -v`.\n");
}

// Feeds tokens in n_batch-sized pieces. Returns false on failure.
static bool feed(Engine & e, std::vector<llama_token> & toks) {
    const int nb = (int) e.cparams.n_batch;
    for (size_t i = 0; i < toks.size(); i += nb) {
        const int n = (int) std::min<size_t>(nb, toks.size() - i);
        if (llama_decode(e.ctx, llama_batch_get_one(toks.data() + i, n)) != 0) return false;
    }
    return true;
}

// Formats a conversation with the model's chat template.
static std::string apply_template(const llama_model * model, const std::vector<llama_chat_message> & msgs, bool add_ass) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    std::vector<char> buf(4096);
    int n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), add_ass, buf.data(), (int) buf.size());
    if (n > (int) buf.size()) { buf.resize(n); n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), add_ass, buf.data(), (int) buf.size()); }
    return n > 0 ? std::string(buf.data(), n) : "";
}

// Streams model output; understands gpt-oss "harmony" channels (reasoning shown dimmed).
struct Printer {
    bool show_reasoning = true, quiet = false;
    std::string channel, header, final_text;
    std::vector<std::string> pieces;   // every generated token's text, markers included (for --json)
    enum { body, in_header, in_channel } state = body;

    void put(const std::string & p, bool is_special) {
        pieces.push_back(p);
        if (is_special) {
            if (p == "<|channel|>") { state = in_channel; channel.clear(); return; }
            if (p == "<|message|>") { state = body; if (!quiet && channel == "analysis" && show_reasoning) printf("\033[2m"); return; }
            if (p == "<|end|>" || p == "<|return|>") { if (!quiet && channel == "analysis") printf("\033[0m\n"); channel.clear(); return; }
            if (p == "<|start|>") { state = in_header; return; }
            return;
        }
        if (state == in_channel) { channel += p; return; }
        if (state == in_header) return;
        if (channel != "analysis") final_text += p;
        if (!quiet && (channel != "analysis" || show_reasoning)) { printf("%s", p.c_str()); fflush(stdout); }
    }
};

// Control tokens such as gpt-oss's <|channel|> aren't always tagged CONTROL in the vocab, so markers
// are recognised by their <|...|> form.
static void put_token(Printer & pr, const llama_vocab * v, llama_token id) {
    const std::string p = piece(v, id, true);
    const bool marker = p.size() > 4 && p.compare(0, 2, "<|") == 0 && p.compare(p.size() - 2, 2, "|>") == 0;
    pr.put(marker ? p : piece(v, id, false), marker);
}

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// ---------------------------------------------------------------- bench-fetch
static int cmd_bench_fetch(const Opts & o, const ExpertMap & m) {
    printf("expert = %.2f MB in %zu slices; random experts, %.0f s per config\n"
           "pread: F_NOCACHE, page cache bypassed; advise: F_RDADVISE into the page cache, only ranges not already in RAM\n",
           m.expert_bytes(0, 0) / 1e6, m.slices[0][0].size(), o.bench_s);
    printf("%8s %10s %12s %12s\n", "threads", "chunk", "pread GB/s", "advise GB/s");
    for (uint64_t chunk : {1ull << 20, 2ull << 20, 4ull << 20})
        for (int th : {4, 8, 16, 32}) {
            const double a = bench_expert_reads(m, th, chunk, o.bench_s, false);
            const double b = bench_expert_reads(m, th, chunk, o.bench_s, true);
            printf("%8d %8llu MB %12.2f %12.2f\n", th, (unsigned long long) (chunk >> 20), a, b);
            fflush(stdout);
        }
    return 0;
}

// ---------------------------------------------------------------- run (benchmark)
static std::string json_str(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char) c; }
        else if (c == '\n') o += "\\n";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char) c;
    }
    return o + "\"";
}

static void report(const Opts & o, Engine & e, const std::vector<std::string> & pieces, int n_prompt, double prefill_s, const std::vector<double> & tok_s,
                   const SysSnapshot & s1, const SysSnapshot & s2, const FetchStats & f1, const FetchStats & f2) {
    const size_t skip = tok_s.size() > 4 ? 2 : 0;   // first tokens: cold KV, shader compiles
    double steady = 0;
    for (size_t i = skip; i < tok_s.size(); i++) steady += tok_s[i];
    const double tps = tok_s.size() > skip ? (tok_s.size() - skip) / steady : 0;
    const double nt = tok_s.empty() ? 1 : (double) tok_s.size();
    const double gen_s = [&] { double s = 0; for (double x : tok_s) s += x; return s; }();
    const double pagein_mb = page_mb(s2.vm.pageins - s1.vm.pageins) / nt;
    const double swapout_mb = page_mb(s2.vm.swapouts - s1.vm.swapouts);
    const double compress_mb = page_mb(s2.vm.compressions - s1.vm.compressions);
    const double fetch_mb = (f2.bytes_read - f1.bytes_read) / 1e6 / nt;
    const double wait = (f2.wait_s - f1.wait_s) / nt;
    const uint64_t req = f2.experts_requested - f1.experts_requested;
    const double hit = req ? (double) (f2.experts_resident - f1.experts_resident) / req : 0;
    const double faults = (s2.faults - s1.faults) / nt, user = (s2.user_s - s1.user_s) / nt, sys = (s2.sys_s - s1.sys_s) / nt;
    const Hook & h = e.hook;

    fprintf(stderr, "\n== ramgod %s | %d CPU threads | load %.1f s | prompt %d tok in %.1f s | %zu tokens in %.1f s\n",
            mode_name(o.mode), e.cparams.n_threads, e.load_s, n_prompt, prefill_s, tok_s.size(), gen_s);
    fprintf(stderr, "   steady %.2f tok/s (%.3f s/token), %.0f page faults/token, CPU/token: user %.3f s, kernel %.3f s\n",
            tps, tps ? 1 / tps : 0, faults, user, sys);
    fprintf(stderr, "   pageins %.0f MB/token | during generation: swap out %.0f MB, compressed %.0f MB (system-wide)\n",
            pagein_mb, swapout_mb, compress_mb);
    if (e.fetcher || e.cache)
        fprintf(stderr, "   SSD busy %.3f s/token (%.0f%% of the token, %.2f GB/s while busy, %.1f reads in flight on average)\n", (f2.io_busy_s - f1.io_busy_s) / nt,
                tps ? 100.0 * (f2.io_busy_s - f1.io_busy_s) / nt * tps : 0.0,
                f2.io_busy_s > f1.io_busy_s ? (f2.bytes_read - f1.bytes_read) / 1e9 / (f2.io_busy_s - f1.io_busy_s) : 0.0,
                f2.io_busy_s > f1.io_busy_s ? (f2.io_qd_s - f1.io_qd_s) / (f2.io_busy_s - f1.io_busy_s) : 0.0);
    if (e.fetcher || e.cache)
        fprintf(stderr, "   fetch: %.0f MB/token read, %.3f s/token waiting, expert hit rate %.1f%%, %.1f prefetched + %.1f cancelled/token (%.0f MB/token not read), prefault %s\n",
                fetch_mb, wait, hit * 100, (f2.experts_prefetched - f1.experts_prefetched) / nt, (f2.experts_cancelled - f1.experts_cancelled) / nt,
                (f2.bytes_cancelled - f1.bytes_cancelled) / 1e6 / nt,
                !e.fetcher ? "n/a" : !o.prefault ? "off" : e.fetcher->has_model_base() ? "on" : "on but llama.cpp mapping not found");
    if (e.fetcher) {
        const double calls = std::max<double>(1, f2.fetch_calls - f1.fetch_calls);
        fprintf(stderr, "   wait split: %.3f s/token in %.0f%% of layers reading unpredicted experts, %.3f s/token in %.0f%% of layers waiting for late prefetches\n",
                (f2.wait_miss_s - f1.wait_miss_s) / nt, 100.0 * (f2.calls_miss - f1.calls_miss) / calls,
                (f2.wait_late_s - f1.wait_late_s) / nt, 100.0 * (f2.calls_late - f1.calls_late) / calls);
    }
    if (h.pg) {
        auto pct = [](uint64_t a, uint64_t b) { return b ? 100.0 * a / b : 0.0; };
        fprintf(stderr, "   pregate%s: recall@%d %.1f%%, recall@%d %.1f%% (self-check %.1f%%, needs --pregate-stats)%s\n",
                e.pregate.has_fit() ? " (learned fit)" : "", e.map.n_expert_used,
                pct(h.st.hit_at_k, h.st.actual), h.pg_m, pct(h.st.hit_at_m, h.st.actual),
                pct(h.st_self.hit_at_k, h.st_self.actual), h.pg_prefetch ? "" : " [dry run]");
        if (h.pg_stats || h.pg_ahead >= 2)
        fprintf(stderr, "   pregate 2 layers ahead: recall@%d %.1f%%, recall@%d %.1f%%%s\n", e.map.n_expert_used,
                pct(h.st2.hit_at_k, h.st2.actual), h.pg_m, pct(h.st2.hit_at_m, h.st2.actual),
                h.pg_ahead >= 2 ? " (prefetching)" : "");
        fprintf(stderr, "   hook/token: topk readback %.1f ms, hidden readback %.1f ms, predict %.1f ms, prefetch issue %.1f ms\n",
                h.t_topk_read * 1e3 / nt, h.t_inp_read * 1e3 / nt, h.t_inp_rank * 1e3 / nt, h.t_inp_prefetch * 1e3 / nt);
    }
    if (e.fetcher) {   // how much of the experts the page cache holds at the end of the run
        double res = 0; int full = 0, none = 0;
        for (int l = 0; l < e.map.n_layer; l++)
            for (int x = 0; x < e.map.n_expert; x++) {
                const double r = e.fetcher->resident_fraction(l, x);
                res += r * e.map.expert_bytes(l, x); full += r > 0.999; none += r < 0.001;
            }
        const int all = e.map.n_layer * e.map.n_expert;
        fprintf(stderr, "   page cache at the end: %.2f GB of experts resident; %d of %d experts fully, %d partly, %d not at all; pinned: %d per layer (%.2f GB)\n",
                res / 1e9, full, all, all - full - none, none, e.pinned_per_layer, e.pinned_per_layer * (double) e.map.n_layer * e.map.expert_bytes(0, 0) / 1e9);
    }
    if (e.fetcher)
        fprintf(stderr, "   compute between layers: %.3f s/token (%.2f ms per layer: experts on CPU + next attention on GPU)\n",
                h.t_between / nt, h.t_between / nt / (e.map.n_layer - 1) * 1e3);
    if (e.cache)
        fprintf(stderr, "   own cache: %d experts/layer, %.2f GB resident\n", o.cache, e.cache->resident_bytes() / 1e9);
    if (h.bad) fprintf(stderr, "   warning: %llu unexpected router tensors\n", (unsigned long long) h.bad);

    if (o.json.empty()) return;
    std::ofstream j(o.json);
    j << "{\"mode\": \"" << mode_name(o.mode) << "\", \"io\": \"" << (o.io_advise ? "advise" : "pread") << "\""
      << ", \"pregate\": " << (e.hook.pg ? e.hook.pg_m : 0) << ", \"pregate_ahead\": " << o.pregate_ahead << ", \"io_threads\": " << o.io_threads
      << ", \"chunk_mb\": " << o.chunk_mb << ", \"cache_per_layer\": " << (e.pinned_per_layer ? e.pinned_per_layer : o.cache) << ", \"pin\": " << (o.pin ? "true" : "false")
      << ", \"prefault\": " << (o.prefault ? "true" : "false") << ", \"cancel\": " << (o.cancel ? "true" : "false") << ", \"moe_cache_mib\": " << o.moe_cache_mib << ", \"lazy\": " << o.lazy << ", \"threads\": " << e.cparams.n_threads
      << ", \"load_s\": " << e.load_s << ", \"prompt_tokens\": " << n_prompt << ", \"prefill_s\": " << prefill_s
      << ", \"tokens\": " << tok_s.size() << ", \"steady_tok_s\": " << tps << ", \"pagein_mb_per_token\": " << pagein_mb
      << ", \"fetch_mb_per_token\": " << fetch_mb << ", \"fetch_wait_s_per_token\": " << wait << ", \"io_busy_s_per_token\": " << (f2.io_busy_s - f1.io_busy_s) / nt << ", \"expert_hit_rate\": " << hit
      << ", \"cancelled_per_token\": " << (f2.experts_cancelled - f1.experts_cancelled) / nt << ", \"cancelled_mb_per_token\": " << (f2.bytes_cancelled - f1.bytes_cancelled) / 1e6 / nt
      << ", \"between_ms_per_layer\": " << h.t_between / nt / (e.map.n_layer - 1) * 1e3 << ", \"io_qd\": " << (f2.io_busy_s > f1.io_busy_s ? (f2.io_qd_s - f1.io_qd_s) / (f2.io_busy_s - f1.io_busy_s) : 0.0)
      << ", \"pregate_fit\": " << (e.pregate.has_fit() ? "true" : "false") << ", \"pregate_recall\": " << (h.st.actual ? (double) h.st.hit_at_k / h.st.actual : 0.0)
      << ", \"faults_per_token\": " << faults << ", \"user_s_per_token\": " << user << ", \"sys_s_per_token\": " << sys
      << ", \"swapout_mb\": " << swapout_mb << ", \"compressed_mb\": " << compress_mb << ", \"token_s\": [";
    for (size_t i = 0; i < tok_s.size(); i++) j << (i ? ", " : "") << tok_s[i];
    j << "], \"pieces\": [";
    for (size_t i = 0; i < pieces.size(); i++) j << (i ? ", " : "") << json_str(pieces[i]);
    j << "]}\n";
}

static int cmd_run(const Opts & o, const ExpertMap & m) {
    Engine e(o, m);
    std::string err;
    const int n_ctx = o.n_ctx > 0 ? o.n_ctx : (int) o.prompt.size() + o.n_gen + 64;
    if (!e.open(n_ctx, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<llama_token> toks = tokenize(e.vocab, o.prompt, true);
    if (toks.empty()) { fprintf(stderr, "empty prompt\n"); return 1; }

    const auto t_pre = Clock::now();
    if (!feed(e, toks)) { fprintf(stderr, "prefill failed\n"); return 1; }
    const double prefill_s = since(t_pre);
    check_hooked(e);
    const SysSnapshot s1 = SysSnapshot::take();
    const FetchStats f1 = e.fetch_stats();
    if (!o.quiet) { printf("%s", o.prompt.c_str()); fflush(stdout); }

    if (o.compute_floor > 0) {   // decode one token repeatedly at the same position: experts resident + mapped
        llama_token id = llama_sampler_sample(make_sampler(o), e.ctx, -1);
        const llama_pos pos = (llama_pos) toks.size();
        llama_memory_t mem = llama_get_memory(e.ctx);
        std::vector<double> ts;
        const double between0 = e.hook.t_between;
        const FetchStats fa = e.fetch_stats();
        for (int i = 0; i < o.compute_floor; i++) {
            const auto t0 = Clock::now();
            if (llama_decode(e.ctx, llama_batch_get_one(&id, 1)) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
            ts.push_back(since(t0));
            llama_memory_seq_rm(mem, 0, pos, -1);
        }
        const FetchStats fb = e.fetch_stats();
        std::sort(ts.begin(), ts.end());
        fprintf(stderr, "compute floor: same token decoded %d times: median %.3f s (min %.3f) = %.2f tok/s; "
                        "between-layer %.2f ms/layer; %.0f MB read after the first\n",
                o.compute_floor, ts[ts.size() / 2], ts[0], 1 / ts[ts.size() / 2],
                (e.hook.t_between - between0) / o.compute_floor / (m.n_layer - 1) * 1e3, (fb.bytes_read - fa.bytes_read) / 1e6);
        return 0;
    }
    llama_sampler * smpl = make_sampler(o);
    Printer pr;
    pr.quiet = o.quiet;
    std::vector<double> tok_s;
    for (int i = 0; i < o.n_gen; i++) {
        const auto t0 = Clock::now();
        llama_token id = llama_sampler_sample(smpl, e.ctx, -1);
        if (llama_vocab_is_eog(e.vocab, id)) break;
        put_token(pr, e.vocab, id);
        if (llama_decode(e.ctx, llama_batch_get_one(&id, 1)) != 0) { fprintf(stderr, "\ndecode failed\n"); return 1; }
        tok_s.push_back(since(t0));
    }
    llama_sampler_free(smpl);
    if (!o.quiet) printf("\033[0m\n");
    report(o, e, pr.pieces, (int) toks.size(), prefill_s, tok_s, s1, SysSnapshot::take(), f1, e.fetch_stats());
    return 0;
}

// ---------------------------------------------------------------- chat
static int cmd_chat(const Opts & o, const ExpertMap & m) {
    Engine e(o, m);
    std::string err;
    const int n_ctx = o.n_ctx > 0 ? o.n_ctx : 4096;
    if (!e.open(n_ctx, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (!llama_model_chat_template(e.model, nullptr)) { fprintf(stderr, "model has no chat template\n"); return 1; }

    llama_sampler * smpl = make_sampler(o);
    std::deque<std::string> store;             // owns message strings (deque: pointers stay valid)
    std::vector<llama_chat_message> msgs;
    size_t prev_len = 0;
    fprintf(stderr, "ramgod chat (%s, mode %s). Empty line or Ctrl-D to quit.\n", m.arch.c_str(), mode_name(o.mode));
    for (;;) {
        printf("\n\033[1m> \033[0m");
        fflush(stdout);
        std::string line;
        if (!std::getline(std::cin, line) || line.empty()) break;
        store.push_back(line);
        msgs.push_back({"user", store.back().c_str()});
        const std::string formatted = apply_template(e.model, msgs, true);
        std::vector<llama_token> toks = tokenize(e.vocab, formatted.substr(prev_len), prev_len == 0);
        const int used = llama_memory_seq_pos_max(llama_get_memory(e.ctx), 0) + 1;
        if (used + (int) toks.size() + 256 > n_ctx) { fprintf(stderr, "context full (%d tokens); restart with a larger -c\n", n_ctx); break; }
        if (!feed(e, toks)) { fprintf(stderr, "decode failed\n"); break; }
        check_hooked(e);

        Printer pr;
        int n = 0;
        const auto t0 = Clock::now();
        for (; used + (int) toks.size() + n < n_ctx - 1; n++) {
            llama_token id = llama_sampler_sample(smpl, e.ctx, -1);
            if (llama_vocab_is_eog(e.vocab, id)) break;
            put_token(pr, e.vocab, id);
            if (llama_decode(e.ctx, llama_batch_get_one(&id, 1)) != 0) { fprintf(stderr, "\ndecode failed\n"); break; }
        }
        const double s = since(t0);
        printf("\033[0m\n");
        fprintf(stderr, "\033[2m[%d tokens, %.2f tok/s]\033[0m\n", n, n / (s > 0 ? s : 1));
        store.push_back(pr.final_text);
        msgs.push_back({"assistant", store.back().c_str()});
        prev_len = apply_template(e.model, msgs, false).size();
    }
    llama_sampler_free(smpl);
    return 0;
}

int main(int argc, char ** argv) {
    const Opts o = parse_options(argc, argv);
    if (!o.verbose) llama_log_set(quiet_log, nullptr);
    ExpertMap m;
    std::string err;
    if (!load_expert_map(o.model, m, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (o.cmd == "bench-fetch") return cmd_bench_fetch(o, m);
    if (o.cmd == "chat") return cmd_chat(o, m);
    return cmd_run(o, m);
}
