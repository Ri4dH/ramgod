#include "expert_cache.h"

#include "ggml.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

ExpertCache::ExpertCache(const ExpertMap & map, CacheConfig cfg) : map_(map), cfg_(cfg) {}

ExpertCache::~ExpertCache() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto & t : workers_) t.join();
    // The region is left mapped: llama.cpp's tensors may still point into it until the model is freed.
    if (fd_ >= 0) close(fd_);
}

bool ExpertCache::open(std::string & err) {
    fd_ = ::open(map_.path.c_str(), O_RDONLY);
    if (fd_ < 0) { err = "open " + map_.path + ": " + strerror(errno); return false; }
    fcntl(fd_, F_NOCACHE, 1);
    fcntl(fd_, F_RDAHEAD, 0);
    page_ = (size_t) getpagesize();
    void * p = mmap(nullptr, map_.file_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED) { err = std::string("reserve region: ") + strerror(errno); return false; }
    region_ = (uint8_t *) p;
    const size_t n_all = (size_t) map_.n_layer * map_.n_expert;
    resident_.assign(n_all, 0);
    count_.assign(n_all, 0);
    last_.assign(n_all, 0);
    n_resident_.assign(map_.n_layer, 0);
    for (int i = 0; i < cfg_.threads; i++) workers_.emplace_back([this] { worker(); });
    return true;
}

void ExpertCache::redirect_sources(ggml_tensor * node) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        ggml_tensor * s = node->src[i];
        if (!s || seen_.count(s)) continue;
        seen_.insert(s);
        const ByteRange * r = map_.find_tensor(ggml_get_name(s));
        if (!r) continue;
        if (ggml_nbytes(s) != r->bytes) {
            fprintf(stderr, "expert_cache: size mismatch for %s, not redirected\n", ggml_get_name(s));
            continue;
        }
        s->data = region_ + r->offset;
        std::lock_guard<std::mutex> lk(mu_);
        stats_.redirected++;
    }
}

void ExpertCache::evict(int layer, int expert) {
    for (const auto & r : map_.slices[layer][expert]) {
        // whole pages only: a boundary page may also hold a neighbouring expert's bytes
        const uint64_t a = (r.offset + page_ - 1) / page_ * page_, b = (r.offset + r.bytes) / page_ * page_;
        if (b > a) mmap(region_ + a, b - a, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0);
    }
    resident_[(size_t) layer * map_.n_expert + expert] = 0;
    n_resident_[layer]--;
    resident_bytes_ -= map_.expert_bytes(layer, expert);
    stats_.evictions++;
}

void ExpertCache::ensure(int layer, const int32_t * experts, int n) {
    const auto t0 = Clock::now();
    const size_t base = (size_t) layer * map_.n_expert;
    auto needed = [&](int e) { return std::find(experts, experts + n, e) != experts + n; };
    std::unique_lock<std::mutex> lk(mu_);
    tick_++;
    std::vector<int> miss;
    for (int i = 0; i < n; i++) {
        const int e = experts[i];
        if (e < 0 || e >= map_.n_expert) continue;
        stats_.requested++;
        count_[base + e]++;
        last_[base + e] = tick_;
        if (resident_[base + e]) stats_.hits++;
        else miss.push_back(e);
    }
    // A batch (prompt) can need more than N experts in a layer. Those layers already ran, so trim
    // them back to N now; otherwise a prompt would leave up to n_expert experts per layer resident.
    for (int l = 0; l < map_.n_layer; l++) {
        if (l == layer || n_resident_[l] <= cfg_.per_layer) continue;
        const size_t lb = (size_t) l * map_.n_expert;
        while (n_resident_[l] > cfg_.per_layer) {
            int victim = -1;
            for (int e = 0; e < map_.n_expert; e++) {
                if (!resident_[lb + e]) continue;
                if (victim < 0 || count_[lb + e] < count_[lb + victim] ||
                    (count_[lb + e] == count_[lb + victim] && last_[lb + e] < last_[lb + victim])) victim = e;
            }
            evict(l, victim);
        }
    }
    // make room first, so the region never holds more than N experts per layer (plus this call's)
    while (!miss.empty() && n_resident_[layer] + (int) miss.size() > cfg_.per_layer) {
        int victim = -1;
        for (int e = 0; e < map_.n_expert; e++) {
            if (!resident_[base + e] || needed(e)) continue;
            if (victim < 0 || count_[base + e] < count_[base + victim] ||
                (count_[base + e] == count_[base + victim] && last_[base + e] < last_[base + victim])) victim = e;
        }
        if (victim < 0) break;
        evict(layer, victim);
    }
    for (int e : miss) {
        for (const auto & r : map_.slices[layer][e])
            for (uint64_t o = 0; o < r.bytes; o += cfg_.chunk_bytes)
                queue_.push_back({r.offset + o, std::min(cfg_.chunk_bytes, r.bytes - o)});
        resident_[base + e] = 1;
        n_resident_[layer]++;
        resident_bytes_ += map_.expert_bytes(layer, e);
        stats_.misses++;
    }
    if (!miss.empty()) {
        cv_.notify_all();
        done_cv_.wait(lk, [&] { return queue_.empty() && in_flight_ == 0; });
    }
    stats_.wait_s += std::chrono::duration<double>(Clock::now() - t0).count();
}

void ExpertCache::worker() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            job = queue_.front();
            queue_.pop_front();
            in_flight_++;
        }
        uint8_t * dst = region_ + job.offset;
        uint64_t off = job.offset, left = job.bytes, got = 0;
        while (left > 0) {
            const ssize_t r = pread(fd_, dst, left, (off_t) off);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { fprintf(stderr, "expert_cache: pread failed at %llu: %s\n", (unsigned long long) off, strerror(errno)); break; }
            dst += r; off += (uint64_t) r; left -= (uint64_t) r; got += (uint64_t) r;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.bytes_read += got;
            in_flight_--;
            if (queue_.empty() && in_flight_ == 0) done_cv_.notify_all();
        }
    }
}

CacheStats ExpertCache::stats() {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}
