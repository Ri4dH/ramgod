// expert_cache: RAM cache of MoE experts owned by ramgod (not the OS page cache).
//
// A virtual region the size of the model file is reserved with anonymous memory, mirroring the
// file layout (region + file_offset). llama.cpp's expert tensors are redirected into it, so the
// expert matmuls read our memory instead of the mmapped file. Before a layer runs, the experts its
// router picked are read into the region with parallel F_NOCACHE preads (no second copy in the
// page cache). Each layer keeps at most N experts (LFU, oldest first on ties); evicted experts'
// pages are released with an anonymous MAP_FIXED remap.
//
// Pages never fetched read as zeros. That is safe because every expert is fetched before the
// layer that picked it runs.
#pragma once

#include "expert_map.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

struct ggml_tensor;

struct CacheConfig {
    int threads = 8;
    uint64_t chunk_bytes = 4ull << 20;
    int per_layer = 8;   // experts kept per layer
};

struct CacheStats {
    uint64_t requested = 0, hits = 0, misses = 0, evictions = 0;
    uint64_t bytes_read = 0;
    double wait_s = 0;
    int redirected = 0;   // expert tensors pointed at the region
};

class ExpertCache {
public:
    ExpertCache(const ExpertMap & map, CacheConfig cfg);
    ~ExpertCache();
    bool open(std::string & err);

    // Call for every graph node the scheduler asks about. Redirects expert tensors used as sources.
    void redirect_sources(ggml_tensor * node);
    // Blocks until all listed experts of `layer` are in the region, evicting LFU victims.
    void ensure(int layer, const int32_t * experts, int n);

    CacheStats stats();
    uint64_t resident_bytes() const { return resident_bytes_; }

private:
    struct Job { uint64_t offset, bytes; };
    void worker();
    void evict(int layer, int expert);

    const ExpertMap & map_;
    CacheConfig cfg_;
    int fd_ = -1;
    uint8_t * region_ = nullptr;
    size_t page_ = 16384;

    std::vector<uint8_t> resident_;    // [layer * n_expert + expert]
    std::vector<uint32_t> count_;
    std::vector<uint64_t> last_;
    std::vector<int> n_resident_;      // per layer
    uint64_t tick_ = 0, resident_bytes_ = 0;
    std::set<ggml_tensor *> seen_;

    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> queue_;
    int in_flight_ = 0;
    bool stop_ = false;
    std::vector<std::thread> workers_;
    CacheStats stats_;
};
