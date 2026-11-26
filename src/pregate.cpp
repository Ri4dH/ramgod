#include "pregate.h"

#include "ggml.h"
#include "gguf.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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

std::vector<int> Pregate::rank(int layer, const float * x) const {
    double ss = 0;
    for (int i = 0; i < n_embd_; i++) ss += (double) x[i] * x[i];
    const float scale = 1.0f / std::sqrt((float) (ss / n_embd_) + eps_);
    std::vector<float> h(n_embd_);
    for (int i = 0; i < n_embd_; i++) h[i] = x[i] * scale * norm_[layer][i];
    std::vector<float> logit(b_[layer]);   // logit = W · h + b
    cblas_sgemv(CblasRowMajor, CblasNoTrans, n_expert_, n_embd_, 1.0f, w_[layer].data(), n_embd_, h.data(), 1,
                1.0f, logit.data(), 1);
    std::vector<int> order(n_expert_);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return logit[a] > logit[b]; });
    return order;
}
