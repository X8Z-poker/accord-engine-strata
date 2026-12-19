#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::core {
class RemoteExpertOpt;

/// Abstract interface for remote expert execution tiers (helper GPUs or ACRD LAN workers)
/// dispatched in parallel with primary GPU hits and the local CPU expert pool.
class IRemoteExpertTier {
public:
    virtual ~IRemoteExpertTier() = default;

    /// Whether this tier holds (layer, expert): begin() will claim its rows unless the plan gave them away.
    virtual bool holds(int64_t layer, int32_t expert) const = 0;

    /// Begin asynchronous evaluation for rows owned by this tier (`kind[i] == -1`, excluding primary VRAM hits).
    /// Implementations must synchronously copy any needed rows of `x` before returning (caller reuses `x` across
    /// layers) and must not write to `out` until `finish()`. Zero owned rows must be a fast no-op.
    virtual bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                       int64_t k, const int32_t* kind, const int32_t* primary_res,
                       std::string& err) = 0;

    /// Whether this tier claimed flat entry `index` (`0 .. n_tok * k - 1`) in the last `begin()`.
    virtual bool owns(int64_t index) const = 0;

    /// Wait for the in-flight evaluation and write results into the owned rows of `out`.
    virtual bool finish(float* out, std::string& err) = 0;

    /// True if host CPU activation quantization may skip tokens whose experts are all non-CPU.
    virtual bool optimized_decode() const = 0;

    /// Supply router weights `[n_tok * k]` for the upcoming `begin()` call (used by weighted-reduce
    /// remote Decode). Default no-op.
    virtual void set_eval_weights(const float* weights) { (void) weights; }

    /// True when this tier uses weighted-reduce Decode (always true for active ACRD Expert Fabric tiers).
    virtual bool supports_weighted_reduce() const { return false; }

    /// Optional: true when this tier has weighted-reduce Remote Prefill enabled and supported by the worker.
    virtual bool supports_remote_prefill() const { return false; }

    /// Optional: max active tokens per Remote Prefill RPC sub-chunk (0 if unsupported).
    virtual uint32_t remote_prefill_chunk_max() const { return 0; }

    /// Optional: synchronous chunked weighted-reduce evaluation for Prefill (called on an async worker thread
    /// overlapped with local GPU/PCIe/CPU prefill). `x_active` is `[n_active * n_embd]` F32 normed activations;
    /// `pairs_act_tok[p]` is in `0..n_active-1`; `out_active_sums` is `[n_active * n_embd]` F32 weighted sums.
    virtual bool eval_prefill_weighted(
        int64_t layer,
        const float* x_active,
        uint32_t n_active,
        const uint16_t* pairs_act_tok,
        const uint16_t* pairs_expert,
        const float* pairs_weight,
        size_t n_pairs,
        float* out_active_sums,
        uint64_t* out_rpcs,
        uint64_t* out_compute_us,
        uint64_t* out_wall_us,
        std::string& err) {
        (void) layer; (void) x_active; (void) n_active; (void) pairs_act_tok;
        (void) pairs_expert; (void) pairs_weight; (void) n_pairs;
        (void) out_active_sums; (void) out_rpcs; (void) out_compute_us; (void) out_wall_us;
        err = "IRemoteExpertTier::eval_prefill_weighted: not supported";
        return false;
    }
};

/// Per-tier weighted remote prefill request prepared from routed expert assignments.
struct RemotePrefillTierReq {
    size_t tier_idx = 0;
    std::vector<int32_t> active_tokens;  // global token ids in [0, T)
    std::vector<int32_t> x_row_idx;      // row in rem_x_host (empty => direct 1-to-1)
    std::vector<uint16_t> tok_idx;       // active-local token index [0, A_tier)
    std::vector<uint16_t> exp_id;
    std::vector<float> weight;
};

/// Per-tier remote prefill telemetry populated by `eval_remote_prefill_tiers` when requested.
struct RemotePrefillTierStats {
    size_t tier_idx = 0;
    int64_t active_tokens = 0;
    int64_t pairs = 0;
    uint64_t rpcs = 0;
    uint64_t compute_us = 0;
    uint64_t wall_us = 0;
    bool was_slowest = false;
};

namespace detail {

/// Uninitialized reusable float scratch buffer (avoids per-layer heap churn and redundant zero-fills).
struct RawFloatBuf {
    std::unique_ptr<float[]> data;
    size_t cap = 0;

    float* ensure(size_t n) {
        if (n > cap) {
            data.reset(n > 0 ? new float[n] : nullptr);
            cap = n;
        }
        return data.get();
    }
};

/// Bit-exact FP32 vector accumulation `dst[j] += src[j]` for `j in [0, N)`.
inline void add_f32_row(float* dst, const float* src, int64_t N) {
    int64_t j = 0;
#if defined(__AVX2__)
    for (; j + 8 <= N; j += 8) {
        const __m256 a = _mm256_loadu_ps(dst + j);
        const __m256 b = _mm256_loadu_ps(src + j);
        _mm256_storeu_ps(dst + j, _mm256_add_ps(a, b));
    }
#endif
    for (; j < N; ++j) {
        dst[j] += src[j];
    }
}

/// Persistent lightweight worker pool + reusable per-tier scratch for `eval_remote_prefill_tiers`.
/// Eliminates per-layer OS thread spawn/join overhead and per-layer multi-MiB scratch allocations.
class RemotePrefillPool {
public:
    struct Slot {
        RawFloatBuf x_buf;
        RawFloatBuf out_buf;
        uint64_t rpcs = 0;
        uint64_t compute_us = 0;
        uint64_t wall_us = 0;
        std::string err;
        bool ok = false;

        void reset_meta() {
            rpcs = 0;
            compute_us = 0;
            wall_us = 0;
            err.clear();
            ok = false;
        }
    };

    static RemotePrefillPool& instance() {
        static RemotePrefillPool pool;
        return pool;
    }

    ~RemotePrefillPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    RemotePrefillPool(const RemotePrefillPool&) = delete;
    RemotePrefillPool& operator=(const RemotePrefillPool&) = delete;

    std::mutex& run_mutex() { return run_mu_; }

    std::vector<Slot>& ensure_slots(size_t n_reqs) {
        if (slots_.size() < n_reqs) {
            slots_.resize(n_reqs);
        }
        return slots_;
    }

    std::vector<uint8_t>& touched_buf(size_t T) {
        if (touched_.size() < T) {
            touched_.resize(T);
        }
        if (T > 0) {
            std::memset(touched_.data(), 0, T);
        }
        return touched_;
    }

    /// Execute `fn(0)` inline on the caller thread and `fn(1..n_reqs-1)` in parallel on persistent
    /// worker threads (falling back to inline execution if thread creation fails after cap).
    bool dispatch(size_t n_reqs, const std::function<void(size_t)>& fn, std::string& out_err) {
        if (n_reqs <= 1u) {
            if (n_reqs == 1u) fn(0u);
            return true;
        }
        const size_t need_workers = n_reqs - 1u;
        if (threads_.size() < need_workers) {
            const uint64_t init_gen = gen_;
            try {
                while (threads_.size() < need_workers) {
                    const size_t wi = threads_.size();
                    threads_.emplace_back([this, wi, init_gen]() { worker_loop(wi, init_gen); });
                }
            } catch (const std::exception& e) {
                out_err = std::string("prefill: failed to launch remote prefill thread: ") + e.what();
                return false;
            } catch (...) {
                out_err = "prefill: unknown error launching remote prefill thread";
                return false;
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_fn_ = &fn;
            active_n_ = n_reqs;
            remaining_.store(need_workers, std::memory_order_release);
            ++gen_;
        }
        cv_work_.notify_all();

        // Run tier 0 inline on the calling thread while persistent workers execute tiers 1..n_reqs-1.
        fn(0u);

        if (remaining_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_.load(std::memory_order_acquire) == 0u; });
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_fn_ = nullptr;
            active_n_ = 0u;
        }
        return true;
    }

    size_t worker_count() const { return threads_.size(); }

private:
    RemotePrefillPool() = default;

    void worker_loop(size_t wi, uint64_t init_gen) {
        uint64_t seen = init_gen;
        const size_t ri = wi + 1u;
        for (;;) {
            const std::function<void(size_t)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                if (ri < active_n_) {
                    fn = job_fn_;
                }
            }
            if (fn != nullptr) {
                (*fn)(ri);
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> threads_;
    std::vector<Slot> slots_;
    std::vector<uint8_t> touched_;
    const std::function<void(size_t)>* job_fn_ = nullptr;
    size_t active_n_ = 0u;
    std::atomic<size_t> remaining_{0u};
    uint64_t gen_ = 0u;
    bool stop_ = false;
};

} // namespace detail

/// Evaluate remote prefill requests across one or more `IRemoteExpertTier` instances and reduce
/// their weighted outputs into `rem_sum_host` (`[T * N]`, zeroing only untouched token rows).
///
/// - When `reqs.size() == 1` (or `allow_parallel == false`), runs inline with zero extra threads,
///   reusing scratch buffers (and writing directly into `rem_sum_host` when single-tier covers
///   `[0..T)` in identity order).
/// - When `reqs.size() >= 2` and `allow_parallel == true`, dispatches `ri = 1..n_reqs-1` on the
///   persistent `RemotePrefillPool` worker threads (zero per-layer OS thread spawn/join, zero CUDA
///   calls inside worker threads) and `ri = 0` inline, checks errors in ascending `ri` order, and
///   reduces into `rem_sum_host` in strict ascending `ri` order for 100% bit-exact FP32 parity
///   with the sequential loop.
/// - When `out_tier_stats` is non-null, clears it on entry (and on failure) and populates one
///   `RemotePrefillTierStats` entry per active request in ascending `reqs` order after all tiers
///   complete, marking every tier that achieved the layer's maximum `wall_us` with `was_slowest`.
inline bool eval_remote_prefill_tiers(
    const std::vector<IRemoteExpertTier*>& tiers,
    const std::vector<RemotePrefillTierReq>& reqs,
    int64_t layer,
    int64_t T,
    int64_t N,
    const float* rem_x_host,
    float* rem_sum_host,
    int64_t& io_rpcs,
    double& io_compute_ms,
    std::string& out_err,
    bool allow_parallel = true,
    std::vector<RemotePrefillTierStats>* out_tier_stats = nullptr) {
    if (out_tier_stats != nullptr) {
        out_tier_stats->clear();
    }
    if (T < 0 || N < 0 || (T > 0 && N > 0 && rem_sum_host == nullptr)) {
        out_err = "prefill: invalid remote prefill output buffer";
        return false;
    }
    if (reqs.empty()) {
        if (T > 0 && N > 0) {
            std::memset(rem_sum_host, 0, static_cast<size_t>(T) * static_cast<size_t>(N) * sizeof(float));
        }
        return true;
    }

    // Pre-validate all requests before mutating output or dispatching worker threads.
    for (size_t ri = 0u; ri < reqs.size(); ++ri) {
        const auto& req = reqs[ri];
        if (req.tier_idx >= tiers.size() || tiers[req.tier_idx] == nullptr) {
            out_err = "prefill: invalid remote tier index";
            return false;
        }
        for (size_t prev = 0u; prev < ri; ++prev) {
            if (reqs[prev].tier_idx == req.tier_idx ||
                tiers[reqs[prev].tier_idx] == tiers[req.tier_idx]) {
                out_err = "prefill: duplicate or aliased remote tier in prefill request";
                return false;
            }
        }
        if (req.tok_idx.size() != req.exp_id.size() || req.weight.size() != req.exp_id.size()) {
            out_err = "prefill: remote prefill pair array size mismatch";
            return false;
        }
        if (!req.x_row_idx.empty() && req.x_row_idx.size() != req.active_tokens.size()) {
            out_err = "prefill: remote prefill x_row_idx size mismatch";
            return false;
        }
        if (!req.active_tokens.empty() && N > 0 && rem_x_host == nullptr) {
            out_err = "prefill: null rem_x_host for non-empty remote prefill request";
            return false;
        }
        for (size_t a = 0u; a < req.active_tokens.size(); ++a) {
            const int32_t tok = req.active_tokens[a];
            if (tok < 0 || static_cast<int64_t>(tok) >= T) {
                out_err = "prefill: remote prefill active token index out of range";
                return false;
            }
            if (!req.x_row_idx.empty() && req.x_row_idx[a] < 0) {
                out_err = "prefill: remote prefill x_row_idx negative";
                return false;
            }
        }
    }

    auto mark_slowest = [](std::vector<RemotePrefillTierStats>& stats) {
        if (stats.empty()) return;
        uint64_t max_wall_us = 0u;
        for (const auto& st : stats) {
            if (st.wall_us > max_wall_us) {
                max_wall_us = st.wall_us;
            }
        }
        for (auto& st : stats) {
            st.was_slowest = (st.wall_us == max_wall_us);
        }
    };

    const size_t n_reqs = reqs.size();
    const size_t t_sz = static_cast<size_t>(T);
    const size_t n_sz = static_cast<size_t>(N);

    // Single-tier inline fast path: zero thread wakeups, reusable thread_local scratch, and
    // direct output into `rem_sum_host` when `active_tokens == [0..T)`.
    if (n_reqs == 1u) {
        const auto& req = reqs[0u];
        const int32_t A_tier = static_cast<int32_t>(req.active_tokens.size());
        if (req.exp_id.empty() || A_tier == 0) {
            if (T > 0 && N > 0) {
                std::memset(rem_sum_host, 0, t_sz * n_sz * sizeof(float));
            }
            if (out_tier_stats != nullptr) {
                RemotePrefillTierStats st{};
                st.tier_idx = req.tier_idx;
                st.active_tokens = static_cast<int64_t>(req.active_tokens.size());
                st.pairs = 0;
                st.was_slowest = true;
                out_tier_stats->push_back(st);
            }
            return true;
        }
        thread_local detail::RawFloatBuf tl_x_buf;
        thread_local detail::RawFloatBuf tl_out_buf;
        thread_local std::vector<uint8_t> tl_touched;

        const float* x_ptr = rem_x_host;
        if (!req.x_row_idx.empty() && N > 0) {
            float* xb = tl_x_buf.ensure(static_cast<size_t>(A_tier) * n_sz);
            for (int32_t a = 0; a < A_tier; ++a) {
                std::memcpy(
                    xb + static_cast<size_t>(a) * n_sz,
                    rem_x_host + static_cast<size_t>(req.x_row_idx[static_cast<size_t>(a)]) * n_sz,
                    n_sz * sizeof(float));
            }
            x_ptr = xb;
        }

        bool direct_identity = (N > 0 && static_cast<int64_t>(A_tier) == T);
        if (direct_identity) {
            for (int32_t a = 0; a < A_tier; ++a) {
                if (req.active_tokens[static_cast<size_t>(a)] != a) {
                    direct_identity = false;
                    break;
                }
            }
        }

        float* out_ptr = direct_identity
                             ? rem_sum_host
                             : (N > 0 ? tl_out_buf.ensure(static_cast<size_t>(A_tier) * n_sz) : nullptr);
        uint64_t tier_rpcs = 0;
        uint64_t tier_compute_us = 0;
        uint64_t tier_wall_us = 0;
        std::string tier_err;
        if (!tiers[req.tier_idx]->eval_prefill_weighted(
                layer, x_ptr, static_cast<uint32_t>(A_tier),
                req.tok_idx.data(), req.exp_id.data(), req.weight.data(),
                req.exp_id.size(), out_ptr,
                &tier_rpcs, &tier_compute_us, &tier_wall_us, tier_err)) {
            if (out_tier_stats != nullptr) {
                out_tier_stats->clear();
            }
            out_err = tier_err.empty()
                          ? "prefill: remote eval_prefill_weighted failed"
                          : tier_err;
            return false;
        }
        io_rpcs += static_cast<int64_t>(tier_rpcs);
        io_compute_ms += static_cast<double>(tier_compute_us) / 1000.0;
        if (out_tier_stats != nullptr) {
            RemotePrefillTierStats st{};
            st.tier_idx = req.tier_idx;
            st.active_tokens = static_cast<int64_t>(req.active_tokens.size());
            st.pairs = static_cast<int64_t>(req.exp_id.size());
            st.rpcs = tier_rpcs;
            st.compute_us = tier_compute_us;
            st.wall_us = tier_wall_us;
            st.was_slowest = true;
            out_tier_stats->push_back(st);
        }
        if (N > 0 && !direct_identity) {
            if (tl_touched.size() < t_sz) tl_touched.resize(t_sz);
            if (t_sz > 0) std::memset(tl_touched.data(), 0, t_sz);
            for (int32_t a = 0; a < A_tier; ++a) {
                const int32_t tok = req.active_tokens[static_cast<size_t>(a)];
                float* dst = rem_sum_host + static_cast<size_t>(tok) * n_sz;
                const float* src = out_ptr + static_cast<size_t>(a) * n_sz;
                if (tl_touched[static_cast<size_t>(tok)] == 0u) {
                    std::memcpy(dst, src, n_sz * sizeof(float));
                    tl_touched[static_cast<size_t>(tok)] = 1u;
                } else {
                    detail::add_f32_row(dst, src, N);
                }
            }
            for (size_t tok = 0u; tok < t_sz; ++tok) {
                if (tl_touched[tok] == 0u) {
                    std::memset(rem_sum_host + tok * n_sz, 0, n_sz * sizeof(float));
                }
            }
        }
        return true;
    }

    // Multi-tier path: reuse persistent pool slots + scratch buffers; zero per-layer thread spawn.
    detail::RemotePrefillPool& pool = detail::RemotePrefillPool::instance();
    std::lock_guard<std::mutex> run_lk(pool.run_mutex());
    std::vector<detail::RemotePrefillPool::Slot>& slots = pool.ensure_slots(n_reqs);
    for (size_t ri = 0u; ri < n_reqs; ++ri) {
        slots[ri].reset_meta();
    }

    const std::function<void(size_t)> run_one = [&](size_t ri) {
        detail::RemotePrefillPool::Slot& res = slots[ri];
        try {
            const auto& req = reqs[ri];
            const int32_t A_tier = static_cast<int32_t>(req.active_tokens.size());
            if (req.exp_id.empty() || A_tier == 0) {
                res.ok = true;
                return;
            }
            const float* x_ptr = rem_x_host;
            if (!req.x_row_idx.empty() && N > 0) {
                float* xb = res.x_buf.ensure(static_cast<size_t>(A_tier) * n_sz);
                for (int32_t a = 0; a < A_tier; ++a) {
                    std::memcpy(
                        xb + static_cast<size_t>(a) * n_sz,
                        rem_x_host + static_cast<size_t>(req.x_row_idx[static_cast<size_t>(a)]) * n_sz,
                        n_sz * sizeof(float));
                }
                x_ptr = xb;
            }
            float* out_ptr = N > 0 ? res.out_buf.ensure(static_cast<size_t>(A_tier) * n_sz) : nullptr;
            if (!tiers[req.tier_idx]->eval_prefill_weighted(
                    layer, x_ptr, static_cast<uint32_t>(A_tier),
                    req.tok_idx.data(), req.exp_id.data(), req.weight.data(),
                    req.exp_id.size(), out_ptr,
                    &res.rpcs, &res.compute_us, &res.wall_us, res.err)) {
                if (res.err.empty()) {
                    res.err = "prefill: remote eval_prefill_weighted failed";
                }
                res.ok = false;
                return;
            }
            res.ok = true;
        } catch (const std::exception& e) {
            res.err = e.what();
            res.ok = false;
        } catch (...) {
            res.err = "prefill: unknown exception in remote prefill worker thread";
            res.ok = false;
        }
    };

    if (allow_parallel) {
        if (!pool.dispatch(n_reqs, run_one, out_err)) {
            return false;
        }
    } else {
        for (size_t ri = 0u; ri < n_reqs; ++ri) {
            run_one(ri);
        }
    }

    for (size_t ri = 0u; ri < n_reqs; ++ri) {
        if (!slots[ri].ok) {
            out_err = slots[ri].err.empty()
                          ? "prefill: remote eval_prefill_weighted failed"
                          : slots[ri].err;
            return false;
        }
    }

    if (out_tier_stats != nullptr) {
        out_tier_stats->reserve(n_reqs);
    }
    std::vector<uint8_t>& touched = pool.touched_buf(N > 0 ? t_sz : 0u);
    for (size_t ri = 0u; ri < n_reqs; ++ri) {
        const auto& req = reqs[ri];
        const auto& res = slots[ri];
        io_rpcs += static_cast<int64_t>(res.rpcs);
        io_compute_ms += static_cast<double>(res.compute_us) / 1000.0;
        if (out_tier_stats != nullptr) {
            RemotePrefillTierStats st{};
            st.tier_idx = req.tier_idx;
            st.active_tokens = static_cast<int64_t>(req.active_tokens.size());
            st.pairs = static_cast<int64_t>(req.exp_id.size());
            st.rpcs = res.rpcs;
            st.compute_us = res.compute_us;
            st.wall_us = res.wall_us;
            out_tier_stats->push_back(st);
        }
        if (N > 0 && !req.exp_id.empty()) {
            const int32_t A_tier = static_cast<int32_t>(req.active_tokens.size());
            const float* out_ptr = res.out_buf.data.get();
            for (int32_t a = 0; a < A_tier; ++a) {
                const int32_t tok = req.active_tokens[static_cast<size_t>(a)];
                float* dst = rem_sum_host + static_cast<size_t>(tok) * n_sz;
                const float* src = out_ptr + static_cast<size_t>(a) * n_sz;
                if (touched[static_cast<size_t>(tok)] == 0u) {
                    std::memcpy(dst, src, n_sz * sizeof(float));
                    touched[static_cast<size_t>(tok)] = 1u;
                } else {
                    detail::add_f32_row(dst, src, N);
                }
            }
        }
    }
    if (N > 0) {
        for (size_t tok = 0u; tok < t_sz; ++tok) {
            if (touched[tok] == 0u) {
                std::memset(rem_sum_host + tok * n_sz, 0, n_sz * sizeof(float));
            }
        }
    }
    if (out_tier_stats != nullptr) {
        mark_slowest(*out_tier_stats);
    }
    return true;
}

/// A static, profile-filled expert tier on another CUDA device. CUDA0 keeps all
/// dense weights and state; results return through the existing pinned CPU rows.
class RemoteExperts : public IRemoteExpertTier {
public:
    RemoteExperts() = default;
    ~RemoteExperts() override;
    RemoteExperts(const RemoteExperts&) = delete;
    RemoteExperts& operator=(const RemoteExperts&) = delete;

    /// Initialise the device before the host expert arena registers
    /// tens of GiB of portable mapped memory with CUDA.
    static bool preflight(int device, double& free_gib, std::string& err);
    bool open(int device, int slots, int64_t layers, int64_t experts,
              const std::vector<std::pair<int32_t, int32_t>>& ranked,
              const ExpertCache& primary, ExpertSource& source,
              std::vector<uint8_t>& claimed, std::string& err, bool auto_size = false);
    void close();

    /// `kind` is the primary verifier's classification (-1 = CPU candidate),
    /// or null on the one-token path. Entries already served on CUDA0 are excluded.
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
               int64_t k, const int32_t* kind, const int32_t* primary_res,
               std::string& err) override;
    bool owns(int64_t index) const override { return owned_[(size_t) index] != 0; }
    /// This helper's cache holds (layer, expert): begin() will take its rows unless the plan gave them away.
    bool holds(int64_t layer, int32_t expert) const override { return cache_.slot_of(layer, expert) >= 0; }
    bool optimized_decode() const override { return remote_opt_ != nullptr; }
    bool finish(float* out, std::string& err) override;
    int64_t resident() const { return cache_.resident(); }
    int64_t computed() const { return computed_; }
    int64_t launched_layers() const { return launched_layers_; }
    double gib() const { return cache_.gib(); }
    uint64_t returned_bytes() const { return returned_bytes_; }
    uint64_t full_row_bytes() const { return full_row_bytes_; }
    /// host time spent in begin() (staging + launches) and in finish() (waiting for this GPU), cumulative
    double ms_begin() const { return ms_begin_; }
    double ms_wait() const { return ms_wait_; }

    /// STRATA_PREFILL_HELPER_SOURCE (opt-in): copy up to `n` cached blobs into the host buffers `dst[i]`
    /// on this helper's own stream and wait.  `hit[i]` is set where this helper held (layer, expert); the
    /// bytes are the ones open() filled from the same source, so the prompt path gets identical bytes.
    /// Misses are left to the caller.  False with `err` on a CUDA failure; the hits copied so far are
    /// complete (the stream is drained), so the caller falls back for the rest.  Safe from several threads
    /// (one stream, one lock): the prompt path's stager is threaded.
    bool copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                           uint8_t* hit, std::string& err);

private:
    friend class RemoteExpertOpt;
    RemoteExpertOpt* remote_opt_ = nullptr;
    int device_ = -1;
    int64_t n_expert_ = 0;
    int32_t groups_ = 0;
    int64_t computed_ = 0;
    int64_t launched_layers_ = 0;
    uint64_t returned_bytes_ = 0;
    uint64_t full_row_bytes_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0;
    ExpertCache cache_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t read_stream_ = nullptr;   ///< STRATA_PREFILL_HELPER_SOURCE: cache -> host copies
    std::mutex read_mu_;                   ///< one cache reader at a time (the stager is threaded)
    float* h_x_ = nullptr;
    float* h_out_ = nullptr;
    void* h_meta_ = nullptr;
    float* d_x_ = nullptr;
    float* z_x_ = nullptr;     ///< h_x_ as the helper GPU sees it (zero-copy: no input copy per layer)
    float* z_out_ = nullptr;   ///< h_out_ as the helper GPU sees it (zero-copy: no result copy)
    bool zero_copy_ = false;
    float* d_out_ = nullptr;
    uint8_t* d_q8_ = nullptr;
    float* d_scales_ = nullptr;
    float* d_xr_ = nullptr;                 // APR: the Hadamard-rotated expert input (CAP x H)
    const float* d_sx_ = nullptr;           // APR: device sign vectors (x: H, h: FF); nullptr = identity
    const float* d_sh_ = nullptr;
    void* d_scratch_ = nullptr;
    void* d_meta_ = nullptr;  ///< one contiguous upload of grouped indices, instead of five small copies
    int32_t* d_start_ = nullptr;
    int32_t* d_dst_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_count_ = nullptr;
    unsigned long long* d_ptr_ = nullptr;
    std::vector<uint8_t> owned_;
    std::vector<uint8_t> layers_present_;
    std::vector<int32_t> group_of_, group_id_;
    std::vector<int32_t> start_, dst_, tok_, original_row_;
    std::vector<unsigned long long> ptr_;
};

/// STRATA_PREFILL_HELPER_SOURCE (opt-in): the prompt path's view of the expert tiers, where a blob a helper
/// GPU already holds in its VRAM cache is copied from that cache instead of being read from the files again.
/// Everything else is forwarded to `fallback` unchanged, so its batched unbuffered reads, its pinned RAM copy
/// and the prompt path's own decisions keep their meaning.  Nothing is cached here: every call asks the
/// helpers, so an entry an adaptive tier moves between requests is a miss (a file read), never a wrong blob.
///
/// The serve loop builds this only for a serial request path (no batch slots, no layer split), while the
/// helpers are idle: during a prompt read the helper GPUs compute nothing, so their caches can be read
/// without ordering the copies against their kernel streams.
class RemotePrefillSource final : public ExpertSource {
public:
    RemotePrefillSource(ExpertSource& fallback, const std::vector<RemoteExperts*>& helpers)
        : fallback_(fallback), helpers_(helpers) {}

    /// Whether any helper's VRAM cache holds (layer, expert) right now.
    bool from_helper(int64_t layer, int64_t expert) const {
        for (const RemoteExperts* h : helpers_) if (h->holds(layer, (int32_t) expert)) return true;
        return false;
    }
    /// Blobs / bytes this source has taken from the helpers so far (the per-request evidence line).
    uint64_t helper_blobs() const { return helper_blobs_.load(std::memory_order_relaxed); }
    uint64_t helper_bytes() const { return helper_bytes_.load(std::memory_order_relaxed); }

    const uint8_t* blob(int64_t layer, int64_t expert) override { return fallback_.blob(layer, expert); }
    const uint8_t* blob_stable(int64_t layer, int64_t expert) override {
        return fallback_.blob_stable(layer, expert);
    }
    int blob_parts(int64_t layer, int64_t expert, BlobPart* out) override {
        return from_helper(layer, expert) ? 0 : fallback_.blob_parts(layer, expert, out);
    }
    int64_t reads() const override { return fallback_.reads(); }
    bool pinned(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? false : fallback_.pinned(layer, expert);
    }
    void begin_layer(int64_t layer, const int32_t* ids, int64_t k) override {
        fallback_.begin_layer(layer, ids, k);
    }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? nullptr : fallback_.device_alias(layer, expert);
    }
    void prefetch(int64_t layer, int64_t expert) override { fallback_.prefetch(layer, expert); }
    uint64_t release(int64_t layer, int64_t expert) override {
        return from_helper(layer, expert) ? 0 : fallback_.release(layer, expert);
    }
    bool pcie_layer(int64_t layer) const override { return fallback_.pcie_layer(layer); }
    /// True where a helper holds the blob: the prompt path's stager must then take the copy_blob(s) route,
    /// which is where the cache-to-host copy happens.  Everywhere else the fallback answers as it always did.
    bool transient(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? true : fallback_.transient(layer, expert);
    }
    double cached_share(int64_t samples) const override { return fallback_.cached_share(samples); }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override;
    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.prefetch(layer, experts, n);
    }
    void warm(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.warm(layer, experts, n);
    }
    bool warms() const override { return fallback_.warms(); }
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override {
        return fallback_.advise_pairs(pairs, n);
    }

private:
    void warn(const std::string& err);
    ExpertSource& fallback_;
    std::vector<RemoteExperts*> helpers_;
    std::atomic<uint64_t> helper_blobs_{0}, helper_bytes_{0};
    std::atomic<bool> warned_{false};
};
} // namespace strata::core
