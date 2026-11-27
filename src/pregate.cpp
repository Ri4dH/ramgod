#include "pregate.h"

#include "ggml.h"
#include "gguf.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

static bool read_f32(FILE * f, const gguf_context * g, const std::string & name, size_t expect,
                     std::vector<float> & out, std::string & err) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) { err = "missing tensor " + name; return false; }
    if (gguf_get_tensor_type(g, id) != GGML_TYPE_F32) { err = name + " is not f32"; return false; }
    const size_t bytes = gguf_get_tensor_size(g, id);
    if (expect && bytes != expect * sizeof(float)) { err = name + " has an unexpected size"; return false; }
    out.resize(bytes / sizeof(float));
    const long off = (long) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id));
    if (fseek(f, off, SEEK_SET) != 0 || fread(out.data(), 1, bytes, f) != bytes) { err = "cannot read " + name; return false; }
    return true;
}

bool Pregate::load(const std::string & path, int n_layer, std::string & err) {
    gguf_init_params p = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), p);
    if (!g) { err = "cannot parse " + path; return false; }
    const int64_t arch_id = gguf_find_key(g, "general.architecture");
    const std::string arch = arch_id >= 0 ? gguf_get_val_str(g, arch_id) : "";
    const int64_t eps_id = gguf_find_key(g, (arch + ".attention.layer_norm_rms_epsilon").c_str());
    if (eps_id >= 0 && gguf_get_kv_type(g, eps_id) == GGUF_TYPE_FLOAT32) eps_ = gguf_get_val_f32(g, eps_id);
    const int64_t emb_id = gguf_find_key(g, (arch + ".embedding_length").c_str());
    const int64_t exp_id = gguf_find_key(g, (arch + ".expert_count").c_str());
    if (emb_id < 0 || exp_id < 0) { gguf_free(g); err = "missing embedding_length / expert_count"; return false; }
    n_embd_ = (int) gguf_get_val_u32(g, emb_id);
    n_expert_ = (int) gguf_get_val_u32(g, exp_id);

    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { gguf_free(g); err = "cannot open " + path; return false; }
    w_.resize(n_layer); b_.resize(n_layer); norm_.resize(n_layer);
    bool ok = true;
    for (int l = 0; l < n_layer && ok; l++) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        // router input norm: gpt-oss calls it post_attention_norm, qwen3moe/mixtral/... ffn_norm
        const std::string norm = gguf_find_tensor(g, (pre + "post_attention_norm.weight").c_str()) >= 0
                                     ? pre + "post_attention_norm.weight" : pre + "ffn_norm.weight";
        ok = read_f32(f, g, pre + "ffn_gate_inp.weight", (size_t) n_expert_ * n_embd_, w_[l], err) &&
             read_f32(f, g, norm, n_embd_, norm_[l], err);
        // router bias is optional (gpt-oss has one, most MoE models don't)
        if (ok && gguf_find_tensor(g, (pre + "ffn_gate_inp.bias").c_str()) >= 0)
            ok = read_f32(f, g, pre + "ffn_gate_inp.bias", n_expert_, b_[l], err);
        else if (ok)
            b_[l].assign(n_expert_, 0.0f);
    }
    fclose(f);
    gguf_free(g);
    return ok;
}

bool Pregate::load_fit(const std::string & path, std::string & err) {
    std::string side = path;
    if (side.size() > 5 && side.compare(side.size() - 5, 5, ".gguf") == 0) side.resize(side.size() - 5);
    side += ".pregate";
    FILE * f = fopen(side.c_str(), "rb");
    if (!f) return true;   // no fit: plain pre-gating
    char magic[4];
    uint32_t hdr[4];
    bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "RGPG", 4) == 0 && fread(hdr, sizeof hdr, 1, f) == 1 &&
              hdr[0] == 1 && (int) hdr[1] == (int) w_.size() && (int) hdr[2] == n_expert_ && (int) hdr[3] == n_embd_;
    if (ok) {
        const int n_layer = (int) w_.size();
        wc_.assign(n_layer, {});
        bc_.assign(n_layer, {});
        std::vector<float> a((size_t) n_expert_ * n_embd_), c(n_expert_);
        for (int l = 1; l < n_layer && ok; l++) {
            ok = fread(a.data(), sizeof(float), a.size(), f) == a.size() && fread(c.data(), sizeof(float), c.size(), f) == c.size();
            wc_[l] = w_[l];
            bc_[l] = b_[l];
            for (size_t i = 0; i < a.size(); i++) wc_[l][i] += a[i];
            for (int i = 0; i < n_expert_; i++) bc_[l][i] += c[i];
        }
    }
    fclose(f);
    if (!ok) { wc_.clear(); bc_.clear(); err = side + " doesn't match this model (rerun scripts/pregate_train.py)"; }
    return ok;
}

std::vector<int> Pregate::rank(int layer, const float * x, bool next) const {
    const bool fit = next && !wc_.empty() && !wc_[layer].empty();
    const std::vector<float> & W = fit ? wc_[layer] : w_[layer];
    double ss = 0;
    for (int i = 0; i < n_embd_; i++) ss += (double) x[i] * x[i];
    const float scale = 1.0f / std::sqrt((float) (ss / n_embd_) + eps_);
    std::vector<float> h(n_embd_);
    for (int i = 0; i < n_embd_; i++) h[i] = x[i] * scale * norm_[layer][i];
    std::vector<float> logit(fit ? bc_[layer] : b_[layer]);   // logit = W · h + b
    cblas_sgemv(CblasRowMajor, CblasNoTrans, n_expert_, n_embd_, 1.0f, W.data(), n_embd_, h.data(), 1,
                1.0f, logit.data(), 1);
    std::vector<int> order(n_expert_);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return logit[a] > logit[b]; });
    return order;
}
