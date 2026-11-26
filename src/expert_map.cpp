#include "expert_map.h"

#include "gguf.h"

#include <cstdio>
#include <sys/stat.h>

uint64_t ExpertMap::expert_bytes(int layer, int expert) const {
    uint64_t n = 0;
    for (const auto & r : slices[layer][expert]) n += r.bytes;
    return n;
}

const ByteRange * ExpertMap::find_tensor(const char * name) const {
    for (const auto & t : tensors)
        if (t.first == name) return &t.second;
    return nullptr;
}

static int get_u32(const gguf_context * g, const std::string & key) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) return -1;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT32: return (int) gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64: return (int) gguf_get_val_u64(g, id);
        default: return -1;
    }
}

bool load_expert_map(const std::string & path, ExpertMap & m, std::string & err) {
    gguf_init_params p = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), p);
    if (!g) { err = "cannot parse GGUF header of " + path; return false; }

    m.path = path;
    const int64_t arch_id = gguf_find_key(g, "general.architecture");
    m.arch = arch_id >= 0 ? gguf_get_val_str(g, arch_id) : "";
    m.n_layer = get_u32(g, m.arch + ".block_count");
    m.n_expert = get_u32(g, m.arch + ".expert_count");
    m.n_expert_used = get_u32(g, m.arch + ".expert_used_count");
    if (m.n_layer <= 0 || m.n_expert <= 0 || m.n_expert_used <= 0) {
        gguf_free(g);
        err = path + " is not a MoE model (missing block/expert counts)";
        return false;
    }
    struct stat st{};
    if (stat(path.c_str(), &st) == 0) m.file_bytes = (uint64_t) st.st_size;

    m.slices.assign(m.n_layer, std::vector<std::vector<ByteRange>>(m.n_expert));
    const uint64_t data_off = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const std::string name = gguf_get_tensor_name(g, i);
        int layer = -1;
        if (name.find("_exps.") == std::string::npos || sscanf(name.c_str(), "blk.%d.", &layer) != 1) continue;
        if (layer < 0 || layer >= m.n_layer) continue;
        const uint64_t bytes = gguf_get_tensor_size(g, i);
        if (bytes % m.n_expert != 0) {
            gguf_free(g);
            err = name + ": size is not a multiple of the expert count";
            return false;
        }
        const uint64_t per = bytes / m.n_expert;
        const uint64_t base = data_off + gguf_get_tensor_offset(g, i);
        for (int e = 0; e < m.n_expert; e++) m.slices[layer][e].push_back({base + e * per, per});
        m.tensors.push_back({name, {base, bytes}});
        m.expert_bytes_total += bytes;
    }
    gguf_free(g);
    if (m.expert_bytes_total == 0) { err = "no *_exps tensors found"; return false; }
    return true;
}
