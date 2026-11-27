// Unit tests for ramgod's core pieces, run against a tiny synthetic MoE GGUF written by the test
// (no real model needed): expert byte ranges, the pre-gating router math, the fetcher, and options.
#include "expert_map.h"
#include "fetcher.h"
#include "options.h"
#include "pregate.h"

#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

static int g_fail = 0, g_pass = 0;
#define CHECK(cond) do { if (cond) g_pass++; else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

constexpr int N_LAYER = 2, N_EXPERT = 4, K = 2, N_EMBD = 8, N_FF = 16;

static float expert_value(int layer, int tensor, int expert) { return layer * 100.0f + tensor * 10.0f + expert; }

// Layer 0: ffn_norm, no router bias. Layer 1: post_attention_norm + router bias (gpt-oss style).
static std::string write_model() {
    const char * tmp = getenv("TMPDIR");
    std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/ramgod-test-XXXXXX";
    std::vector<char> path(tmpl.begin(), tmpl.end());
    path.push_back('\0');
    const int fd = mkstemp(path.data());
    close(fd);

    ggml_init_params ip = {64 << 20, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "testmoe");
    gguf_set_val_u32(g, "testmoe.block_count", N_LAYER);
    gguf_set_val_u32(g, "testmoe.expert_count", N_EXPERT);
    gguf_set_val_u32(g, "testmoe.expert_used_count", K);
    gguf_set_val_u32(g, "testmoe.embedding_length", N_EMBD);
    gguf_set_val_f32(g, "testmoe.attention.layer_norm_rms_epsilon", 1e-5f);

    auto add = [&](ggml_tensor * t, const std::string & name) { ggml_set_name(t, name.c_str()); gguf_add_tensor(g, t); };
    for (int l = 0; l < N_LAYER; l++) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int ti = 0; ti < 3; ti++) {
            ggml_tensor * t = ti < 2 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, N_FF, N_EXPERT)
                                     : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_FF, N_EMBD, N_EXPERT);
            float * d = (float *) t->data;
            const int per = N_EMBD * N_FF;
            for (int e = 0; e < N_EXPERT; e++)
                for (int i = 0; i < per; i++) d[e * per + i] = expert_value(l, ti, e);
            add(t, pre + names[ti]);
        }
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, N_EXPERT);
        ggml_tensor * nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_EMBD);
        for (int i = 0; i < N_EMBD; i++) ((float *) nw->data)[i] = 1.0f;
        for (int e = 0; e < N_EXPERT; e++)
            for (int i = 0; i < N_EMBD; i++)
                ((float *) w->data)[e * N_EMBD + i] = l == 0 ? e / (float) N_EMBD : 0.0f;   // layer 0: logit_e = e
        add(w, pre + "ffn_gate_inp.weight");
        add(nw, pre + (l == 0 ? "ffn_norm.weight" : "post_attention_norm.weight"));
        if (l == 1) {
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_EXPERT);
            const float bias[N_EXPERT] = {0.5f, 2.0f, -1.0f, 1.0f};   // layer 1 ranking: 1, 3, 0, 2
            memcpy(b->data, bias, sizeof bias);
            add(b, pre + "ffn_gate_inp.bias");
        }
    }
    gguf_write_to_file(g, path.data(), false);
    gguf_free(g);
    ggml_free(ctx);
    return path.data();
}

static void test_expert_map(const std::string & path) {
    ExpertMap m;
    std::string err;
    CHECK(load_expert_map(path, m, err));
    CHECK(m.n_layer == N_LAYER && m.n_expert == N_EXPERT && m.n_expert_used == K);
    CHECK(m.slices.size() == (size_t) N_LAYER && m.slices[0][0].size() == 3);
    CHECK(m.expert_bytes(1, 2) == 3ull * N_EMBD * N_FF * sizeof(float));
    CHECK(m.find_tensor("blk.1.ffn_up_exps.weight") != nullptr && m.find_tensor("nope") == nullptr);
    // every slice must hold exactly that expert's values
    FILE * f = fopen(path.c_str(), "rb");
    bool all_ok = true;
    for (int l = 0; l < N_LAYER; l++)
        for (int e = 0; e < N_EXPERT; e++)
            for (const auto & r : m.slices[l][e]) {
                std::vector<float> v(r.bytes / sizeof(float));
                fseek(f, (long) r.offset, SEEK_SET);
                all_ok &= fread(v.data(), 1, r.bytes, f) == r.bytes;
                const float first = v[0];
                for (float x : v) all_ok &= x == first;
                all_ok &= std::fmod(first, 10.0f) == (float) e && (int) first / 100 == l;
            }
    fclose(f);
    CHECK(all_ok);
}

static void test_pregate(const std::string & path) {
    Pregate p;
    std::string err;
    CHECK(p.load(path, N_LAYER, err));
    CHECK(p.n_embd() == N_EMBD && p.n_expert() == N_EXPERT);
    std::vector<float> x(N_EMBD, 3.0f);   // rmsnorm(x) = 1 everywhere
    const std::vector<int> r0 = p.rank(0, x.data()), r1 = p.rank(1, x.data());
    CHECK((r0 == std::vector<int>{3, 2, 1, 0}));   // logits = expert index (ffn_norm, no bias)
    CHECK((r1 == std::vector<int>{1, 3, 0, 2}));   // logits = bias (post_attention_norm + bias)

    // learned correction (<model>.pregate): layer 1's c pushes expert 0 to the top for next-layer
    // predictions only; a file for another shape is refused
    const std::string side = path + ".pregate";
    auto write_side = [&](uint32_t n_embd) {
        FILE * f = fopen(side.c_str(), "wb");
        const uint32_t hdr[4] = {1, (uint32_t) N_LAYER, (uint32_t) N_EXPERT, n_embd};
        fwrite("RGPG", 1, 4, f);
        fwrite(hdr, sizeof hdr, 1, f);
        std::vector<float> a((size_t) N_EXPERT * n_embd, 0.0f), c(N_EXPERT, 0.0f);
        c[0] = 10.0f;
        fwrite(a.data(), sizeof(float), a.size(), f);
        fwrite(c.data(), sizeof(float), c.size(), f);
        fclose(f);
    };
    write_side(N_EMBD);
    CHECK(p.load_fit(path, err) && p.has_fit());
    CHECK(p.rank(1, x.data(), true)[0] == 0);
    CHECK((p.rank(1, x.data(), false) == std::vector<int>{1, 3, 0, 2}));
    Pregate q;
    q.load(path, N_LAYER, err);
    write_side(N_EMBD + 1);
    CHECK(!q.load_fit(path, err) && !q.has_fit());
    unlink(side.c_str());
}

static void test_fetcher(const std::string & path) {
    ExpertMap m;
    std::string err;
    load_expert_map(path, m, err);
    for (bool zero_copy : {false, true}) {
        FetchConfig fc;
        fc.threads = 2;
        fc.chunk_bytes = 1024;   // force several chunks per slice
        fc.cache_per_layer = 2;
        fc.zero_copy = zero_copy;
        Fetcher f(m, fc);
        CHECK(f.open(err));
        const int32_t a[2] = {0, 1}, b[1] = {2}, c[1] = {3};
        f.fetch(0, a, 2);
        f.fetch(0, a, 2);
        f.fetch(0, b, 1);   // layer 0 holds {0,1} (2 uses each); 2 (1 use) isn't admitted
        f.fetch(0, b, 1);   // 2 uses: still not more than the victim's
        CHECK(f.stats().experts_evicted == 0);
        f.fetch(0, b, 1);   // 3 uses -> replaces one of {0,1}
        CHECK(f.resident_fraction(0, 0) == 1.0 && f.resident_fraction(0, 2) == 1.0);
        f.prefetch(1, c, 1);
        f.fetch(1, c, 1);   // waits for (or finds) the prefetched expert
        CHECK(f.resident_fraction(1, 3) == 1.0);
        const FetchStats s = f.stats();
        CHECK(s.experts_requested == 8);
        CHECK(s.experts_evicted == 1);
    }
    // cancellation: prefetches of layer 1 that the layer doesn't pick are dropped, and a cancelled
    // expert can still be fetched later
    FetchConfig fc;
    fc.threads = 1;
    fc.chunk_bytes = 1024;
    fc.check_resident = false;   // always read, so there is queued work to cancel
    Fetcher f(m, fc);
    CHECK(f.open(err));
    const int32_t guess[3] = {0, 1, 2}, pick[1] = {3}, later[1] = {1};
    f.prefetch(1, guess, 3);
    f.fetch(1, pick, 1);
    FetchStats s = f.stats();
    CHECK(s.experts_cancelled + s.experts_prefetched >= 3 && s.experts_cancelled <= 3);
    f.fetch(1, later, 1);
    s = f.stats();
    CHECK(s.experts_requested == 2);
    CHECK(s.bytes_read >= 2 * m.expert_bytes(1, 3));   // both demanded experts were really read
}

static void test_options() {
    const char * argv[] = {"ramgod", "run", "-m", "x.gguf", "--mode", "none", "--pregate", "0", "-n", "7", "--io", "pread"};
    const Opts o = parse_options((int) (sizeof argv / sizeof *argv), (char **) argv);
    CHECK(o.cmd == "run" && o.model == "x.gguf" && o.mode == Mode::none && !o.pregate && o.n_gen == 7 && !o.io_advise);
    const char * argv2[] = {"ramgod", "chat", "-m", "y.gguf"};
    const Opts d = parse_options(4, (char **) argv2);
    CHECK(d.mode == Mode::fetch && d.pregate && d.pregate_m == -1 && d.io_advise && d.prefault && d.cancel);
}

int main() {
    const std::string path = write_model();
    test_expert_map(path);
    test_pregate(path);
    test_fetcher(path);
    test_options();
    unlink(path.c_str());
    printf("test_core: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
