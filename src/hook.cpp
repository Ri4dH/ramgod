#include "hook.h"

#include "expert_cache.h"
#include "fetcher.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

static void read_tensor(const ggml_tensor * t, void * dst, size_t bytes) {
    if (ggml_backend_buffer_is_host(t->buffer)) memcpy(dst, t->data, bytes);
    else ggml_backend_tensor_get(t, dst, 0, bytes);
}

static void score(const std::vector<int> & ranked, const std::vector<int32_t> & actual, int m, PregateStats & st) {
    if (ranked.empty()) return;
    const size_t k = actual.size();
    st.layers++;
    st.actual += k;
    for (int32_t e : actual) {
        const size_t pos = (size_t) (std::find(ranked.begin(), ranked.end(), e) - ranked.begin());
        st.hit_at_k += pos < k;
        st.hit_at_m += pos < (size_t) m;
    }
}

// Layer L's residual stream after attention: predict layer L+1 (and, as a sanity check, layer L).
static void on_ffn_inp(Hook * h, ggml_tensor * t, int layer) {
    if (layer < 0 || layer >= h->n_layer) return;
    if (t->ne[1] != 1 || t->ne[0] != h->pg->n_embd() || t->type != GGML_TYPE_F32) {   // prompt batch: skip
        for (auto & p : h->pred) p.clear();
        for (auto & p : h->pred_self) p.clear();
        for (auto & p : h->pred2) p.clear();
        return;
    }
    const auto t0 = Clock::now();
    std::vector<float> x(h->pg->n_embd());
    read_tensor(t, x.data(), x.size() * sizeof(float));
    const auto t1 = Clock::now();
    if (layer + 1 < h->n_layer) h->pred[layer + 1] = h->pg->rank(layer + 1, x.data(), true);
    if (h->pg_stats) h->pred_self[layer] = h->pg->rank(layer, x.data());   // diagnostics only
    if ((h->pg_stats || h->pg_ahead >= 2) && layer + 2 < h->n_layer) h->pred2[layer + 2] = h->pg->rank(layer + 2, x.data());
    const auto t2 = Clock::now();
    if (layer + 1 < h->n_layer && h->pg_prefetch && h->fetcher) {
        const std::vector<int32_t> top(h->pred[layer + 1].begin(), h->pred[layer + 1].begin() + h->pg_m);
        h->fetcher->prefetch(layer + 1, top.data(), (int) top.size());
        if (h->pg_ahead >= 2 && layer + 2 < h->n_layer) {
            const std::vector<int32_t> top2(h->pred2[layer + 2].begin(), h->pred2[layer + 2].begin() + h->pg_m2);
            h->fetcher->prefetch(layer + 2, top2.data(), (int) top2.size());
        }
    }
    h->t_inp_read += std::chrono::duration<double>(t1 - t0).count();
    h->t_inp_rank += std::chrono::duration<double>(t2 - t1).count();
    h->t_inp_prefetch += since(t2);
}

static void dump_node(Hook * h, const ggml_tensor * t, const char * name) {
    const size_t L = strlen(name);
    if (!((L > 2 && (!strcmp(name + L - 2, "-0") || !strcmp(name + L - 2, "-1"))) || !strcmp(name, "result_output"))) return;
    fprintf(stderr, "node %-28s op %-12s type %-5s ne [%lld %lld %lld]", name, ggml_op_desc(t), ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
    for (int i = 0; i < GGML_MAX_SRC && t->src[i]; i++)
        fprintf(stderr, " | src%d %s (%s)", i, ggml_get_name(t->src[i]), ggml_type_name(t->src[i]->type));
    fprintf(stderr, "\n");
    if (!strcmp(name, "result_output")) h->dump = false;
}

// Finds layer L's residual stream (ffn_inp-L) among the ancestors of its router output
// (topk <- argsort <- probs <- logits <- norm-mul <- rms_norm <- ffn_inp). Its memory is still live
// there because the residual add at the end of the layer consumes it.
static ggml_tensor * find_ffn_inp(ggml_tensor * t, const char * want, int depth = 0) {
    if (!t || depth > 10) return nullptr;
    if (strcmp(ggml_get_name(t), want) == 0) return t;
    for (int i = 0; i < GGML_MAX_SRC; i++)
        if (ggml_tensor * r = find_ffn_inp(t->src[i], want, depth + 1)) return r;
    return nullptr;
}

// --record: appends layer L's residual stream for every token of the batch, as f16:
// int32 layer, int32 n_tokens, int32 n_embd, then n_tokens rows of n_embd halfs.
static void record_ffn_inp(Hook * h, ggml_tensor * topk, int layer) {
    char want[32];
    snprintf(want, sizeof want, "ffn_inp-%d", layer);
    ggml_tensor * x = find_ffn_inp(topk, want);
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) return;
    const int32_t hdr[3] = {layer, (int32_t) x->ne[1], (int32_t) x->ne[0]};
    std::vector<float> f(ggml_nelements(x));
    read_tensor(x, f.data(), f.size() * sizeof(float));
    std::vector<ggml_fp16_t> half(f.size());
    ggml_fp32_to_fp16_row(f.data(), half.data(), (int64_t) f.size());
    fwrite(hdr, sizeof hdr, 1, h->rec);
    fwrite(half.data(), sizeof(ggml_fp16_t), half.size(), h->rec);
}

bool hook_eval_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * h = (Hook *) ud;
    const char * name = ggml_get_name(t);
    // with one_sync the hidden state is read at the topk callback instead of its own stop
    const bool is_inp = h->pg && !h->one_sync && strncmp(name, "ffn_inp-", 8) == 0;
    const bool want = strncmp(name, "ffn_moe_topk-", 13) == 0 || is_inp;
    if (ask) {
        if (h->dump) dump_node(h, t, name);
        // learn where llama.cpp mapped the file, from the first expert tensor it uses
        if (h->fetcher && h->map && !h->fetcher->has_model_base() && t->op == GGML_OP_MUL_MAT_ID && t->src[0]) {
            if (const ByteRange * r = h->map->find_tensor(ggml_get_name(t->src[0])))
                h->fetcher->set_model_base((const uint8_t *) t->src[0]->data - r->offset);
        }
        if (h->cache) h->cache->redirect_sources(t);
        return want;
    }
    if (!want) return true;
    if (is_inp) { on_ffn_inp(h, t, atoi(name + 8)); return true; }

    const int layer = atoi(name + 13);
    const int64_t k = t->ne[0], n = t->ne[1];
    // compute time between hook returns: layer L-1's experts (CPU) + layer L's attention + router (GPU)
    const auto now = Clock::now();
    if (n == 1 && layer > 0 && h->has_last) h->t_between += std::chrono::duration<double>(now - h->last_return).count();
    if (t->type != GGML_TYPE_I32 || layer < 0 || layer >= h->n_layer) { h->bad++; return true; }
    h->calls++;
    if (h->mode != Mode::fetch && h->mode != Mode::cache) return true;

    const auto t0 = Clock::now();
    std::vector<uint8_t> buf(ggml_nbytes(t));
    read_tensor(t, buf.data(), buf.size());
    h->t_topk_read += since(t0);
    auto & ex = h->scratch;
    ex.clear();
    for (int64_t j = 0; j < n; j++)
        for (int64_t i = 0; i < k; i++) {
            int32_t v;
            memcpy(&v, buf.data() + i * t->nb[0] + j * t->nb[1], sizeof v);
            if (std::find(ex.begin(), ex.end(), v) == ex.end()) ex.push_back(v);
        }
    if (h->rec) record_ffn_inp(h, t, layer);
    // Queue this layer's reads first, then predict + prefetch layer L+1 behind them, then wait. The
    // other order let idle I/O threads start ~8 prefetch reads that the urgent reads then queued behind.
    std::shared_ptr<Fetcher::Ticket> ticket;
    if (!h->cache && !h->prefetch_first) ticket = h->fetcher->fetch_begin(layer, ex.data(), (int) ex.size());
    if (h->pg && h->one_sync) {
        char want_name[32];
        snprintf(want_name, sizeof want_name, "ffn_inp-%d", layer);
        ggml_tensor * inp = find_ffn_inp(t, want_name);
        if (inp) on_ffn_inp(h, inp, layer);   // predicts + queues layer L+1
        else if (!h->warned_no_inp) {
            h->warned_no_inp = true;
            fprintf(stderr, "ramgod: %s not reachable from the router output; using a separate sync point\n", want_name);
            h->one_sync = false;
        }
    }
    if (n == 1 && h->pg) {
        score(h->pred[layer], ex, h->pg_m, h->st);
        score(h->pred_self[layer], ex, h->pg_m, h->st_self);
        score(h->pred2[layer], ex, h->pg_m, h->st2);
    }
    if (h->cache) h->cache->ensure(layer, ex.data(), (int) ex.size());
    else if (ticket) h->fetcher->fetch_wait(ticket);
    else h->fetcher->fetch(layer, ex.data(), (int) ex.size());
    h->last_return = Clock::now();
    h->has_last = true;
    return true;
}
