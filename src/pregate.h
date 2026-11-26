// pregate: predict the next layer's experts before that layer runs ("pre-gating").
//
// MoE models in llama.cpp (gpt-oss, qwen3moe, mixtral, ...) route layer L with
//   logits_L = W_L · (norm_w_L ⊙ rmsnorm(ffn_inp_L)) [+ b_L],  experts = top-k(logits_L)
// (softmax before top-k doesn't change the ranking).
// where ffn_inp_L is the residual stream after layer L's attention. The residual stream changes
// slowly from layer to layer, so applying layer L+1's router to ffn_inp_L predicts layer L+1's
// experts one layer early, while layer L's experts are still being fetched and computed.
// The router weights are small f32 tensors (~0.4 MB per layer) read straight from the GGUF.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

class Pregate {
public:
    bool load(const std::string & gguf_path, int n_layer, std::string & err);
    int n_embd() const { return n_embd_; }
    int n_expert() const { return n_expert_; }

    // Experts of `layer` ranked best-first, from a hidden state x[n_embd] taken earlier in the network.
    std::vector<int> rank(int layer, const float * x) const;

private:
    int n_embd_ = 0, n_expert_ = 0;
    float eps_ = 1e-5f;
    std::vector<std::vector<float>> w_, b_, norm_;   // per layer: [n_expert * n_embd], [n_expert], [n_embd]
};

// Recall bookkeeping: how many of the actual top-k experts were in the predicted top-m.
struct PregateStats {
    uint64_t layers = 0;      // predictions scored
    uint64_t actual = 0;      // actual experts seen (layers * k)
    uint64_t hit_at_k = 0;    // actual experts within the predicted top-k
    uint64_t hit_at_m = 0;    // actual experts within the predicted top-m
};
