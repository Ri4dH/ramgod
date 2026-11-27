#include "fetcher.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <sys/mman.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

static bool pread_full(int fd, uint8_t * buf, uint64_t bytes, uint64_t offset) {
    while (bytes > 0) {
        const ssize_t n = pread(fd, buf, bytes, (off_t) offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        buf += n; bytes -= (uint64_t) n; offset += (uint64_t) n;
    }
    return true;
}

Fetcher::Fetcher(const ExpertMap & map, FetchConfig cfg) : map_(map), cfg_(cfg) {}

Fetcher::~Fetcher() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto & t : workers_) t.join();
    {
        std::lock_guard<std::mutex> lk(touch_mu_);
        touch_stop_ = true;
    }
    touch_cv_.notify_all();
    for (auto & t : touchers_) t.join();
    if (mapping_) munmap((void *) mapping_, map_.file_bytes);
    if (fd_ >= 0) close(fd_);
}

bool Fetcher::open(std::string & err) {
    fd_ = ::open(map_.path.c_str(), O_RDONLY);
    if (fd_ < 0) { err = "open " + map_.path + ": " + strerror(errno); return false; }
    fcntl(fd_, F_RDAHEAD, 0);   // we size our own reads
    page_ = (size_t) getpagesize();
    if (cfg_.check_resident) {
        void * p = mmap(nullptr, map_.file_bytes, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) { err = std::string("mmap: ") + strerror(errno); return false; }
        mapping_ = (const uint8_t *) p;
    }
    const size_t n_all = (size_t) map_.n_layer * map_.n_expert;
    pending_.assign(n_all, nullptr);
    count_.assign(n_all, 0);
    last_.assign(n_all, 0);
    admitted_.assign(n_all, 0);
    n_admitted_.assign(map_.n_layer, 0);
    for (int i = 0; i < cfg_.threads; i++) workers_.emplace_back([this] { worker(); });
    if (cfg_.prefault)
        for (int i = 0; i < cfg_.touch_threads; i++) touchers_.emplace_back([this] { toucher(); });
    return true;
}

double Fetcher::resident_fraction(int layer, int expert) {
    if (!mapping_) return 0.0;
    uint64_t pages = 0, resident = 0;
    thread_local std::vector<uint8_t> vec;
    for (const auto & r : map_.slices[layer][expert]) {
        const uint64_t a = r.offset / page_ * page_, b = (r.offset + r.bytes + page_ - 1) / page_ * page_;
        vec.resize((b - a) / page_);
        if (mincore((void *) (mapping_ + a), b - a, (char *) vec.data()) != 0) continue;
        for (uint8_t v : vec) resident += (v & MINCORE_INCORE) != 0;
        pages += vec.size();
    }
    return pages ? (double) resident / pages : 0.0;
}

std::vector<Fetcher::Job> Fetcher::plan(int layer, int expert, const std::shared_ptr<Batch> & b, uint64_t chunk) {
    if (chunk == 0 || chunk > cfg_.chunk_bytes) chunk = cfg_.chunk_bytes;
    std::vector<Job> jobs;
    thread_local std::vector<uint8_t> vec_;   // mincore output; plan() needs no lock
    // Split a range into equal pieces of at most chunk_bytes (page-aligned), so a burst spreads evenly
    // over the I/O threads instead of leaving a small tail piece (4.4 MB -> 3 x 1.5 MB, not 4 + 0.4).
    auto emit = [&](uint64_t a, uint64_t end) {
        const uint64_t len = end - a, n = (len + chunk - 1) / chunk;
        const uint64_t piece = std::max<uint64_t>(page_, (len / n + page_ - 1) / page_ * page_);
        for (uint64_t o = a; o < end; o += piece) jobs.push_back({o, std::min(piece, end - o), b, Job::read, cfg_.zero_copy});
    };
    for (const auto & r : map_.slices[layer][expert]) {
        if (!mapping_) { emit(r.offset, r.offset + r.bytes); continue; }
        const uint64_t a = r.offset / page_ * page_, end = (r.offset + r.bytes + page_ - 1) / page_ * page_;
        vec_.resize((end - a) / page_);
        if (mincore((void *) (mapping_ + a), end - a, (char *) vec_.data()) != 0) { emit(r.offset, r.offset + r.bytes); continue; }
        // collect runs of missing pages, bridging small resident gaps
        int64_t run_start = -1, last_missing = -1;
        for (size_t i = 0; i < vec_.size(); i++) {
            if (vec_[i] & MINCORE_INCORE) continue;
            if (run_start >= 0 && (i - last_missing - 1) * page_ > cfg_.merge_gap) {
                emit(a + run_start * page_, a + (last_missing + 1) * page_);
                run_start = -1;
            }
            if (run_start < 0) run_start = (int64_t) i;
            last_missing = (int64_t) i;
        }
        if (run_start >= 0) emit(a + run_start * page_, a + (last_missing + 1) * page_);
    }
    return jobs;
}

void Fetcher::enqueue(std::vector<Job> & jobs, bool urgent) {
    if (urgent) for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) queue_.push_front(*it);
    else for (auto & j : jobs) queue_.push_back(j);
}

// Applies f(addr, len) to the whole pages inside an expert's ranges. Boundary pages that may also
// hold a neighbouring expert's bytes are left alone.
template <class F> static void for_inner_pages(const std::vector<ByteRange> & ranges, const uint8_t * base, size_t page, F f) {
    for (const auto & r : ranges) {
        const uint64_t a = (r.offset + page - 1) / page * page, b = (r.offset + r.bytes) / page * page;
        if (b > a) f((void *) (base + a), (size_t) (b - a));
    }
}

// LFU over each layer's experts: at most cache_per_layer experts per layer are "admitted". When a
// needed expert isn't admitted and the layer is full, it replaces the least-used admitted expert not
// needed right now (oldest on ties), but only if it has been used more often than that victim, so a
// one-off expert doesn't churn the set (each swap is an mlock + munlock of ~13 MB). Use counts are
// halved every 16 tokens so the set follows the text. Experts not admitted are read and used as usual. Admitted experts are pinned with mlock() once read (if cfg_.pin), so
// the OS can't evict them; evicted ones are unpinned (pin) or deactivated with MADV_DONTNEED.
// Returns the experts admitted by this call.
std::vector<int> Fetcher::steer(int layer, const int32_t * experts, int n) {
    std::vector<int> admitted;
    const int cap = cfg_.cache_per_layer;
    if (cap <= 0 || !mapping_) return admitted;
    tick_++;
    if (tick_ % (16ull * map_.n_layer) == 0)
        for (auto & c : count_) c /= 2;
    const size_t base = (size_t) layer * map_.n_expert;
    auto needed = [&](int e) { return std::find(experts, experts + n, e) != experts + n; };
    for (int i = 0; i < n; i++) {
        const int e = experts[i];
        if (e < 0 || e >= map_.n_expert) continue;
        count_[base + e]++;
        last_[base + e] = tick_;
    }
    for (int i = 0; i < n; i++) {
        const int e = experts[i];
        if (e < 0 || e >= map_.n_expert || admitted_[base + e]) continue;
        if (n_admitted_[layer] >= cap) {
            int victim = -1;
            for (int x = 0; x < map_.n_expert; x++) {
                if (!admitted_[base + x] || needed(x)) continue;
                if (victim < 0 || count_[base + x] < count_[base + victim] ||
                    (count_[base + x] == count_[base + victim] && last_[base + x] < last_[base + victim])) victim = x;
            }
            if (victim < 0 || count_[base + e] <= count_[base + victim]) continue;   // bypass
            admitted_[base + victim] = 0;
            n_admitted_[layer]--;
            stats_.experts_evicted++;
            if (cfg_.pin) {   // unpin on an I/O thread, behind any pending pin of the same expert
                Job j{0, 0, nullptr, Job::unpin, false};
                j.layer = layer; j.expert = victim;
                queue_.push_back(j);
            } else {
                for_inner_pages(map_.slices[layer][victim], mapping_, page_, [&](void * a, size_t len) { madvise(a, len, MADV_DONTNEED); });
            }
        }
        admitted_[base + e] = 1;
        n_admitted_[layer]++;
        admitted.push_back(e);
    }
    return admitted;
}

void Fetcher::fetch(int layer, const int32_t * experts, int n) {
    fetch_wait(fetch_begin(layer, experts, n));
}

std::shared_ptr<Fetcher::Ticket> Fetcher::fetch_begin(int layer, const int32_t * experts, int n) {
    auto tk = std::make_shared<Ticket>();
    tk->layer = layer;
    tk->t0 = Clock::now();
    std::vector<int> todo;
    {
        std::lock_guard<std::mutex> lk(mu_);
        tk->pin_now = steer(layer, experts, n);
        if (cfg_.cancel) cancel_unpicked(layer, experts, n);
        for (int i = 0; i < n; i++) {
            const int e = experts[i];
            if (e < 0 || e >= map_.n_expert) continue;
            stats_.experts_requested++;
            auto & pend = pending_[(size_t) layer * map_.n_expert + e];
            if (pend) {   // being prefetched: wait for it, and move its queued work to the front
                stats_.experts_waited++;
                promote(pend);
                tk->wait.push_back(pend);
            } else {
                todo.push_back(e);
            }
        }
    }
    cv_.notify_all();
    // mincore() outside the lock, so the I/O threads keep going meanwhile
    std::vector<std::pair<std::shared_ptr<Batch>, std::vector<Job>>> planned;
    for (int e : todo) {
        auto b = std::make_shared<Batch>();
        b->layer = layer; b->expert = e;
        b->urgent = true;
        // the model waits on these: smaller pieces spread one expert over all I/O threads. Big batches
        // (a prompt needs most experts of every layer) keep large pieces and read faster with pread.
        const bool prompt = n > map_.n_expert_used;
        planned.emplace_back(b, plan(layer, e, b, prompt ? 0 : cfg_.demand_chunk_bytes));
        if (prompt) for (auto & j : planned.back().second) j.zero_copy = false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto & [b, jobs] : planned) {
            if (jobs.empty()) { stats_.experts_resident++; continue; }
            b->remaining = (int) jobs.size();
            pending_[(size_t) layer * map_.n_expert + b->expert] = b;
            enqueue(jobs, true);
            tk->wait.push_back(b);
            tk->fresh = true;
        }
    }
    cv_.notify_all();
    return tk;
}

void Fetcher::fetch_wait(const std::shared_ptr<Ticket> & tk) {
    for (auto & b : tk->wait) {
        std::unique_lock<std::mutex> lk(b->mu);
        b->cv.wait(lk, [&] { return b->done; });
    }
    std::lock_guard<std::mutex> lk(mu_);
    const double w = seconds_since(tk->t0);
    stats_.wait_s += w;
    stats_.fetch_calls++;
    if (tk->fresh) { stats_.wait_miss_s += w; stats_.calls_miss++; }
    else if (!tk->wait.empty()) { stats_.wait_late_s += w; stats_.calls_late++; }
    // mlock() costs ~ms per expert, so it runs on an I/O thread, off the critical path
    if (cfg_.pin && !tk->pin_now.empty()) {
        for (int e : tk->pin_now) {
            Job j{0, 0, nullptr, Job::pin, false};
            j.layer = tk->layer; j.expert = e;
            queue_.push_back(j);
        }
        cv_.notify_all();
    }
}

// Moves the queued jobs of batch b to the front of the queue (caller holds mu_).
void Fetcher::promote(const std::shared_ptr<Batch> & b) {
    b->urgent = true;
    std::vector<Job> mine;
    for (auto it = queue_.begin(); it != queue_.end();) {
        if (it->batch == b) { mine.push_back(*it); it = queue_.erase(it); }
        else ++it;
    }
    enqueue(mine, true);
}

// The layer's real experts are known: prefetches for any other expert of this layer were wrong
// guesses. Their reads that haven't started are dropped, so the SSD goes straight to useful work
// (the next layer's prefetch). Reads already in flight finish. Caller holds mu_.
void Fetcher::cancel_unpicked(int layer, const int32_t * experts, int n) {
    const size_t base = (size_t) layer * map_.n_expert;
    for (int x = 0; x < map_.n_expert; x++) {
        auto & pend = pending_[base + x];
        if (!pend || pend->urgent || std::find(experts, experts + n, x) != experts + n) continue;
        pend->cancelled = true;
        pend = nullptr;   // a later fetch of this expert starts fresh
        stats_.experts_cancelled++;
    }
}

// Queues a planning job per expert; an I/O thread checks residency and queues the reads, so the
// caller (the model's thread) never blocks on mincore() or I/O.
void Fetcher::prefetch(int layer, const int32_t * experts, int n) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; i++) {
            const int e = experts[i];
            if (e < 0 || e >= map_.n_expert) continue;
            auto & pend = pending_[(size_t) layer * map_.n_expert + e];
            if (pend) continue;
            auto b = std::make_shared<Batch>();
            b->layer = layer; b->expert = e;
            b->remaining = 1;
            pend = b;
            queue_.push_back({0, 0, b, Job::plan, cfg_.zero_copy});
        }
    }
    cv_.notify_all();
}

void Fetcher::finish(const std::shared_ptr<Batch> & b) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto & pend = pending_[(size_t) b->layer * map_.n_expert + b->expert];
        if (pend == b) pend = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(b->mu);
        b->done = true;
    }
    b->cv.notify_all();
}

void Fetcher::worker() {
    std::vector<uint8_t> buf(cfg_.chunk_bytes);
    for (;;) {
        Job job;
        bool skip = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            job = queue_.front();
            queue_.pop_front();
            skip = job.batch && job.batch->cancelled;
            if (skip && job.kind == Job::read) stats_.bytes_cancelled += job.bytes;
        }
        if (skip) {   // a cancelled prefetch: complete the job without reading
            if (--job.batch->remaining == 0) finish(job.batch);
            continue;
        }
        if (job.kind == Job::pin || job.kind == Job::unpin) {
            uint64_t failed = 0;
            for_inner_pages(map_.slices[job.layer][job.expert], mapping_, page_, [&](void * a, size_t len) {
                failed += (job.kind == Job::pin ? mlock(a, len) : munlock(a, len)) != 0;
            });
            if (failed && job.kind == Job::pin) { std::lock_guard<std::mutex> lk(mu_); stats_.pin_failures += failed; }
            continue;
        }
        if (job.kind == Job::plan) {
            auto jobs = plan(job.batch->layer, job.batch->expert, job.batch);
            if (jobs.empty()) { finish(job.batch); continue; }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (job.batch->cancelled) jobs.clear();   // cancelled while planning
                else {
                    stats_.experts_prefetched++;
                    job.batch->remaining = (int) jobs.size();
                    enqueue(jobs, job.batch->urgent);
                }
            }
            if (jobs.empty()) { finish(job.batch); continue; }
            cv_.notify_all();
            continue;
        }
        {   // SSD-busy accounting: time during which at least one read is in flight
            std::lock_guard<std::mutex> lk(mu_);
            const auto now = Clock::now();
            if (reading_ > 0) stats_.io_qd_s += reading_ * std::chrono::duration<double>(now - qd_since_).count();
            qd_since_ = now;
            if (reading_++ == 0) busy_since_ = now;
        }
        bool ok;
        if (job.zero_copy) {
            // F_RDADVISE fills the page cache without copying to user space. On APFS it returns
            // about when the read is done; the 1-byte pread then makes sure the range has arrived.
            radvisory ra{(off_t) job.offset, (int) job.bytes};
            uint8_t byte;
            ok = fcntl(fd_, F_RDADVISE, &ra) == 0 && pread(fd_, &byte, 1, (off_t) (job.offset + job.bytes - 1)) == 1;
            if (!ok) ok = pread_full(fd_, buf.data(), job.bytes, job.offset);
        } else {
            ok = pread_full(fd_, buf.data(), job.bytes, job.offset);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (ok) { stats_.bytes_read += job.bytes; stats_.chunks++; }
            const auto now = Clock::now();
            stats_.io_qd_s += reading_ * std::chrono::duration<double>(now - qd_since_).count();
            qd_since_ = now;
            if (--reading_ == 0) stats_.io_busy_s += std::chrono::duration<double>(now - busy_since_).count();
        }
        if (--job.batch->remaining == 0) finish(job.batch);
        // After signalling completion, hand the freshly read range to the toucher threads: they touch each
        // page through llama.cpp's own mapping, so its compute threads don't take the soft page faults.
        // For prefetched experts that happens well before use; the I/O threads go straight back to reading.
        if (ok && cfg_.prefault && model_base_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(touch_mu_);
            touch_q_.push_back({job.offset, job.bytes});
            touch_cv_.notify_one();
        }
    }
}

void Fetcher::toucher() {
    for (;;) {
        std::pair<uint64_t, uint64_t> r;
        {
            std::unique_lock<std::mutex> lk(touch_mu_);
            touch_cv_.wait(lk, [&] { return touch_stop_ || !touch_q_.empty(); });
            if (touch_stop_) return;
            r = touch_q_.front();
            touch_q_.pop_front();
        }
        // Two passes: on Apple Silicon the first touch of a resident file page takes a (counted) soft
        // fault and the second a cheaper uncounted one (~0.7 us/page, measured); only then is the page
        // fully mapped. One pass left that second cost on the compute threads.
        const uint8_t * base = model_base_.load(std::memory_order_acquire);
        uint64_t sum = 0;
        for (int pass = 0; pass < cfg_.touch_passes; pass++)
            for (uint64_t o = (r.first + page_ - 1) / page_ * page_; o < r.first + r.second; o += page_)
                sum += *(const volatile uint8_t *) (base + o);
        touch_sink_ += sum;
    }
}

FetchStats Fetcher::stats() {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

double bench_expert_reads(const ExpertMap & map, int threads, uint64_t chunk_bytes, double seconds, bool advise) {
    std::atomic<uint64_t> total{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> ts;
    // advise reads land in the page cache, so later picks can hit ranges that are already resident and
    // cost no I/O: count only chunks whose pages were all missing (mincore on a private mapping)
    const size_t page = (size_t) getpagesize();
    const uint8_t * probe = nullptr;
    if (advise) {
        const int pfd = ::open(map.path.c_str(), O_RDONLY);
        if (pfd >= 0) {
            void * p = mmap(nullptr, map.file_bytes, PROT_READ, MAP_SHARED, pfd, 0);
            if (p != MAP_FAILED) probe = (const uint8_t *) p;
            close(pfd);
        }
    }
    auto all_missing = [&](uint64_t off, uint64_t n) {
        if (!probe) return true;
        const uint64_t a = (off + page - 1) / page * page, b = (off + n) / page * page;
        if (b <= a) return false;
        std::vector<char> v((b - a) / page);
        if (mincore((void *) (probe + a), b - a, v.data()) != 0) return true;
        for (char c : v) if (c & MINCORE_INCORE) return false;
        return true;
    };
    for (int t = 0; t < threads; t++) {
        ts.emplace_back([&, t] {
            const int fd = ::open(map.path.c_str(), O_RDONLY);
            if (fd < 0) return;
            if (!advise) fcntl(fd, F_NOCACHE, 1);
            std::vector<uint8_t> buf(chunk_bytes);
            std::mt19937 rng(1234 + t);
            while (!stop) {
                const int l = (int) (rng() % map.n_layer), e = (int) (rng() % map.n_expert);
                for (const auto & r : map.slices[l][e]) {
                    for (uint64_t o = 0; o < r.bytes && !stop; o += chunk_bytes) {
                        const uint64_t n = std::min(chunk_bytes, r.bytes - o);
                        if (advise) {   // same path as the engine's zero-copy reads, into the page cache
                            if (!all_missing(r.offset + o, n)) continue;
                            radvisory ra{(off_t) (r.offset + o), (int) n};
                            uint8_t byte;
                            if (fcntl(fd, F_RDADVISE, &ra) == 0 && pread(fd, &byte, 1, (off_t) (r.offset + o + n - 1)) == 1) total += n;
                        } else if (pread_full(fd, buf.data(), n, r.offset + o)) {
                            total += n;
                        }
                    }
                }
            }
            close(fd);
        });
    }
    const auto t0 = Clock::now();
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop = true;
    for (auto & t : ts) t.join();
    const double gbs = total / seconds_since(t0) / 1e9;
    if (probe) munmap((void *) probe, map.file_bytes);
    return gbs;
}
