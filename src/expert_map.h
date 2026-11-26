// expert_map: where each MoE expert lives in a GGUF file.
//
// Expert tensors (blk.L.ffn_{gate,up,down}_exps.{weight,bias}) store the expert index as the
// outermost dimension, so expert e of a tensor is one contiguous byte range:
//   [tensor_offset + e * bytes / n_expert, ... + bytes / n_expert)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ByteRange {
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct ExpertMap {
    std::string path;
    std::string arch;
    int n_layer = 0;
    int n_expert = 0;
    int n_expert_used = 0;
    uint64_t file_bytes = 0;
    uint64_t expert_bytes_total = 0;
    // slices[layer][expert] = byte ranges (one per expert tensor of that layer)
    std::vector<std::vector<std::vector<ByteRange>>> slices;
    // every expert tensor: name -> whole-tensor file range
    std::vector<std::pair<std::string, ByteRange>> tensors;

    const ByteRange * find_tensor(const char * name) const;

    uint64_t expert_bytes(int layer, int expert) const;
};

// Reads only the GGUF header. Returns false and fills `err` on failure.
bool load_expert_map(const std::string & path, ExpertMap & out, std::string & err);
