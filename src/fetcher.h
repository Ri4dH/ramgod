// fetcher: get MoE experts into the page cache with large, parallel reads.
//
// llama.cpp mmaps the model, so when it touches an expert that isn't in RAM the OS page-faults it
// in ~16-32 KB at a time (~0.4 GB/s measured). The fetcher reads the same file ranges with pread()
// from several threads in multi-MB chunks. macOS has a unified buffer cache, so those reads fill
// the same pages the mmap sees, and llama.cpp then finds them resident.
//
// Residency is checked with mincore() on a private, never-touched mapping of the file, so
// already-cached ranges are skipped.
#pragma once

#include "expert_map.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct FetchStats {
    uint64_t experts_requested = 0;   // by fetch()
    uint64_t experts_resident = 0;    // fully resident when fetch() asked (cache hits)
    uint64_t experts_waited = 0;      // already being prefetched when fetch() asked
    uint64_t experts_prefetched = 0;  // queued by prefetch()
    uint64_t experts_evicted = 0;     // dropped from the LFU set
    uint64_t experts_cancelled = 0;   // prefetched but not picked by the layer: unread work dropped
    uint64_t bytes_cancelled = 0;     // queued reads skipped because of that
    uint64_t pin_failures = 0;        // mlock() calls that failed
    uint64_t bytes_read = 0;          // read from SSD by the workers
    uint64_t chunks = 0;
    double wait_s = 0;                // time fetch() spent blocked
    double io_busy_s = 0;             // time with at least one read in flight
    double wait_miss_s = 0;           // part of wait_s in fetch() calls that had to read an unprefetched expert
    double wait_late_s = 0;           // part of wait_s in calls that only waited for prefetches still in flight
    uint64_t fetch_calls = 0, calls_miss = 0, calls_late = 0;
    double io_qd_s = 0;               // integral of reads in flight over time (/ io_busy_s = mean queue depth)
};

struct FetchConfig {
    int threads = 4;
    uint64_t chunk_bytes = 4ull << 20;   // max bytes per pread
    uint64_t demand_chunk_bytes = 0;     // smaller pieces for reads the model is waiting on (0 = chunk_bytes)
    uint64_t merge_gap = 256ull << 10;   // read through resident gaps smaller than this
    bool check_resident = true;          // mincore() before reading
    int cache_per_layer = 0;             // LFU-steer the page cache to N experts per layer (0 = OS decides)
    bool pin = false;                    // mlock() the admitted experts (clean file pages, never swapped)
    bool zero_copy = false;              // workers read with F_RDADVISE (no copy to user space) instead of pread
    bool prefault = true;                // touch read pages through llama.cpp's mapping (see set_model_base)
    int touch_threads = 2;               // threads doing that touching
    int touch_passes = 2;                // touches per page (see toucher())
    bool cancel = true;                  // drop a layer's unread mispredicted prefetches once its real experts are known
};

class Fetcher {
public:
    Fetcher(const ExpertMap & map, FetchConfig cfg);
    ~Fetcher();
    bool open(std::string & err);

    struct Ticket;
    // Blocks until all listed experts of `layer` are in the page cache (= fetch_begin + fetch_wait).
    void fetch(int layer, const int32_t * experts, int n);
    // Queues the reads for these experts ahead of all prefetch work and returns; fetch_wait() blocks
    // until they're in. Lets the caller issue the next layer's prefetch in between, behind them.
    std::shared_ptr<Ticket> fetch_begin(int layer, const int32_t * experts, int n);
    void fetch_wait(const std::shared_ptr<Ticket> & t);
    // Queues reads for these experts behind any fetch() work and returns immediately.
    void prefetch(int layer, const int32_t * experts, int n);
    // Fraction of the expert's pages that are resident (0..1).
    double resident_fraction(int layer, int expert);
    // Address where llama.cpp mmapped the model file (file offset 0); enables prefaulting.
    void set_model_base(const void * base) { model_base_.store((const uint8_t *) base, std::memory_order_release); }
    bool has_model_base() const { return model_base_.load() != nullptr; }

    FetchStats stats();

private:
    struct Batch {
        std::atomic<int> remaining{0};
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::atomic<bool> urgent{false};   // a fetch() is waiting on it
        bool cancelled = false;            // mispredicted prefetch: workers skip its unread jobs (guarded by mu_)
        int layer = -1, expert = -1;
    };
    struct Job {
        uint64_t offset, bytes;
        std::shared_ptr<Batch> batch;
        enum Kind : uint8_t { read, plan, pin, unpin };
        Kind kind;        // plan: prefetch, check residency then queue the reads; pin/unpin: mlock/munlock
        bool zero_copy;   // read with F_RDADVISE instead of pread
        int layer = -1, expert = -1;   // pin / unpin
    };

public:
    struct Ticket {
        int layer = -1;
        std::chrono::steady_clock::time_point t0;
        std::vector<std::shared_ptr<Batch>> wait;
        std::vector<int> pin_now;
        bool fresh = false;   // some expert had to be read (not prefetched, not resident)
    };
private:
    // Splits the non-resident parts of an expert into jobs. Returns an empty list if all resident.
    std::vector<Job> plan(int layer, int expert, const std::shared_ptr<Batch> & b, uint64_t chunk = 0);
    void enqueue(std::vector<Job> & jobs, bool urgent);
    void worker();
    void finish(const std::shared_ptr<Batch> & b);
    void promote(const std::shared_ptr<Batch> & b);
    void cancel_unpicked(int layer, const int32_t * experts, int n);

    const ExpertMap & map_;
    FetchConfig cfg_;
    int fd_ = -1;
    const uint8_t * mapping_ = nullptr;
    std::atomic<const uint8_t *> model_base_{nullptr};
    std::atomic<uint64_t> touch_sink_{0};
    void toucher();
    std::mutex touch_mu_;
    std::condition_variable touch_cv_;
    std::deque<std::pair<uint64_t, uint64_t>> touch_q_;
    bool touch_stop_ = false;
    std::vector<std::thread> touchers_;
    size_t page_ = 16384;

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
    std::vector<std::shared_ptr<Batch>> pending_;   // [layer * n_expert + expert]
    FetchStats stats_;

    // LFU steering state, [layer * n_expert + expert]
    std::vector<int> steer(int layer, const int32_t * experts, int n);
    std::vector<uint32_t> count_;
    std::vector<uint64_t> last_;
    std::vector<uint8_t> admitted_;
    std::vector<int> n_admitted_;
    uint64_t tick_ = 0;
    int reading_ = 0;
    std::chrono::steady_clock::time_point busy_since_, qd_since_;
};

// Raw SSD read rate for whole experts read at random, page cache bypassed (F_NOCACHE).
// Returns GB/s.
// advise: read with F_RDADVISE into the page cache (the engine's zero-copy path) instead of F_NOCACHE pread.
double bench_expert_reads(const ExpertMap & map, int threads, uint64_t chunk_bytes, double seconds, bool advise = false);
