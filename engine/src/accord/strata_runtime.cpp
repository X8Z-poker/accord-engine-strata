// SPDX-License-Identifier: MIT
#include "strata_runtime.hpp"
#include "acrd_remote_experts.hpp"
#include "spec_adapt_helpers.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/dflash2.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/env_flag.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "strata/core/session.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/vmm.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/memory.hpp"
#include "strata/platform/thread_name.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/share_rules.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace strata::accord {
namespace {

constexpr int32_t kShortPrefillMax = 64;
constexpr int32_t kMaxPenaltyHist  = 256;
constexpr int32_t kDf2StitchBatch  = 64;

struct SingleDispatch {
    strata::core::ExpertDispatch* base = nullptr;
    const strata::core::Verifier* ver = nullptr;
    int64_t n_embd = 0;
    int32_t max_window = 0;
};

void attach_remote_weights(strata::core::ExpertDispatch& d,
                           const strata::core::Verifier* ver,
                           const float* x_f,
                           int64_t n_tok,
                           int64_t k,
                           int64_t n_embd,
                           int32_t max_window) {
    if (d.remote_count <= 0 || ver == nullptr || n_embd <= 0 || n_tok <= 0 || k <= 0) return;
    const float* hx = ver->h_x();
    const float* hw = ver->h_w();
    if (hx == nullptr || hw == nullptr) return;
    const ptrdiff_t elem_off = x_f - hx;
    if (elem_off < 0 || (elem_off % n_embd) != 0) return;
    const int64_t tb = static_cast<int64_t>(elem_off / n_embd);
    if (tb < 0 || tb + n_tok > static_cast<int64_t>(max_window)) return;
    const float* w_slice = hw + tb * k;
    for (int r = 0; r < d.remote_count && r < 3; ++r) {
        if (d.remote[r] != nullptr && d.remote[r]->supports_weighted_reduce()) {
            d.remote[r]->set_eval_weights(w_slice);
        }
    }
}

void clear_remote_weights(strata::core::ExpertDispatch& d) {
    for (int r = 0; r < d.remote_count && r < 3; ++r) {
        if (d.remote[r] != nullptr) {
            d.remote[r]->set_eval_weights(nullptr);
        }
    }
}

void verify_pool_cb(void* user, const float* x_f, const int32_t* ids, int64_t n_tok,
                    int64_t k, float* out, int64_t layer) {
    auto* sd = static_cast<SingleDispatch*>(user);
    auto* d = sd->base;
    d->layers = layer;
    attach_remote_weights(*d, sd->ver, x_f, n_tok, k, sd->n_embd, sd->max_window);
    strata::core::expert_pool_dispatch_multi(*d, x_f, ids, n_tok, k, out);
    clear_remote_weights(*d);
}

void verify_pool_invariant_cb(void* user, const float* x_f, const int32_t* ids, int64_t n_tok,
                              int64_t k, float* out, int64_t layer) {
    auto* sd = static_cast<SingleDispatch*>(user);
    auto* d = sd->base;
    d->layers = layer;
    attach_remote_weights(*d, sd->ver, x_f, n_tok, k, sd->n_embd, sd->max_window);
    strata::core::expert_pool_dispatch_multi(
        *d, x_f, ids, n_tok, k, out, strata::kernels::cpu::NativeArithmetic::WindowInvariant);
    clear_remote_weights(*d);
}

struct SplitDispatch {
    strata::core::ExpertDispatch* base = nullptr;
    int n_stages = 0;
    int64_t n_embd = 0;
    int32_t max_window = 0;
    std::vector<int32_t> stage_end;
    std::vector<const strata::core::Verifier*> ver;
    std::vector<strata::core::GpuPlanSink*> plan;
    std::vector<strata::core::ExpertCache*> cache;
    std::vector<const uint8_t*> cache_base;
    std::vector<const uint64_t*> cache_slot_off;
    std::vector<int> pcie_num;
};

void verify_pool_split_cb(void* user, const float* x_f, const int32_t* ids, int64_t n_tok,
                          int64_t k, float* out, int64_t layer) {
    auto* s = static_cast<SplitDispatch*>(user);
    int st = 0;
    while (st + 1 < s->n_stages && layer >= s->stage_end[(size_t) st]) ++st;
    auto* d = s->base;
    d->plan = s->plan[(size_t) st];
    d->cache = s->cache[(size_t) st];
    d->cache_base = s->cache_base[(size_t) st];
    d->cache_slot_off = s->cache_slot_off[(size_t) st];
    d->pcie_num = s->pcie_num[(size_t) st];
    d->layers = layer;
    attach_remote_weights(*d, s->ver[(size_t) st], x_f, n_tok, k, s->n_embd, s->max_window);
    strata::core::expert_pool_dispatch_multi(*d, x_f, ids, n_tok, k, out);
    clear_remote_weights(*d);
}

void verify_pool_split_invariant_cb(void* user, const float* x_f, const int32_t* ids, int64_t n_tok,
                                    int64_t k, float* out, int64_t layer) {
    auto* s = static_cast<SplitDispatch*>(user);
    int st = 0;
    while (st + 1 < s->n_stages && layer >= s->stage_end[(size_t) st]) ++st;
    auto* d = s->base;
    d->plan = s->plan[(size_t) st];
    d->cache = s->cache[(size_t) st];
    d->cache_base = s->cache_base[(size_t) st];
    d->cache_slot_off = s->cache_slot_off[(size_t) st];
    d->pcie_num = s->pcie_num[(size_t) st];
    d->layers = layer;
    attach_remote_weights(*d, s->ver[(size_t) st], x_f, n_tok, k, s->n_embd, s->max_window);
    strata::core::expert_pool_dispatch_multi(
        *d, x_f, ids, n_tok, k, out, strata::kernels::cpu::NativeArithmetic::WindowInvariant);
    clear_remote_weights(*d);
}

bool alloc_mapped_floats(size_t n_floats, float** h_out, float** d_out, std::string& err, const char* label) {
    *h_out = nullptr;
    *d_out = nullptr;
    if (n_floats == 0) return true;
    const size_t bytes = n_floats * sizeof(float);
    void* h = nullptr;
    void* d = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        err = std::string("strata_runtime: cudaHostAlloc failed for ") + label;
        (void) cudaGetLastError();
        return false;
    }
    std::memset(h, 0, bytes);
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        cudaFreeHost(h);
        err = std::string("strata_runtime: cudaHostGetDevicePointer failed for ") + label;
        (void) cudaGetLastError();
        return false;
    }
    *h_out = static_cast<float*>(h);
    *d_out = static_cast<float*>(d);
    return true;
}

int32_t* alloc_res_patch_pairs(size_t cap, const std::vector<int32_t>& devs) {
    if (cap == 0) return nullptr;
    void* p = nullptr;
    if (cudaHostAlloc(&p, cap * 2u * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    for (int32_t dev : devs) {
        const strata::core::OnDevice on_dev(dev);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || d != p) {
            (void) cudaGetLastError();
            cudaFreeHost(p);
            return nullptr;
        }
    }
    return static_cast<int32_t*>(p);
}

bool is_discrete_gpu(int32_t dev) {
    cudaDeviceProp pr{};
    if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return strata::spill_allowed(strata::kSpillMetalBuild, pr.integrated != 0);
}

double probe_pcie_h2d_gbps_for_device(int32_t dev) {
    const strata::core::OnDevice on_dev(dev);
    constexpr size_t kBytes = 64ull << 20;
    constexpr int kBursts = 4;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaMallocHost(&h, kBytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1.0;
    }
    if (cudaMalloc(&d, kBytes) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeHost(h);
        return -1.0;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(d);
        cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);
    // Wake the GPU out of low-power PCIe P8/Gen1 on Windows WDDM before timing H2D bursts:
    // DMA-only cudaMemcpyAsync does not raise WDDM P-states when STRATA_PREFILL_WARM=0 or
    // after a CPU-only idle gap.
    try {
        (void) cudaMemsetAsync(d, 0, kBytes, stream);
        constexpr int kWakeCols = 8;
        constexpr int kWakeN = 262144; // 8 MiB FP32 at d+0; <3 MiB Q8_1 at d+32 MiB (non-overlapping)
        for (int w = 0; w < 2; ++w) {
            strata::kernels::native_quantize_q8_1(
                static_cast<const float*>(d),
                static_cast<uint8_t*>(d) + (32ull << 20),
                kWakeN, kWakeCols, stream);
        }
        (void) cudaStreamSynchronize(stream);
    } catch (...) {
        (void) cudaGetLastError();
    }
    (void) cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice, stream);
    cudaEvent_t ev[kBursts + 1] = {};
    int n_ev = 0;
    while (n_ev <= kBursts && cudaEventCreate(&ev[n_ev]) == cudaSuccess) {
        ++n_ev;
    }
    double best_gbps = -1.0;
    if (n_ev == kBursts + 1) {
        cudaEventRecord(ev[0], stream);
        for (int b = 0; b < kBursts; ++b) {
            cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice, stream);
            cudaEventRecord(ev[b + 1], stream);
        }
        if (cudaEventSynchronize(ev[kBursts]) == cudaSuccess) {
            for (int b = 0; b < kBursts; ++b) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev[b], ev[b + 1]) == cudaSuccess && ms > 0.01f) {
                    const double s = static_cast<double>(kBytes) / (static_cast<double>(ms) * 1e-3) / 1e9;
                    if (s > best_gbps) best_gbps = s;
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    } else {
        (void) cudaGetLastError();
    }
    for (int i = 0; i < n_ev; ++i) {
        cudaEventDestroy(ev[i]);
    }
    cudaStreamDestroy(stream);
    cudaFree(d);
    cudaFreeHost(h);
    return best_gbps;
}

void add_foreign_layer_skips(const std::string& pack_dir, int32_t first_layer, int32_t end_layer,
                             bool has_ple_layer, bool keep_output_hc, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return;
    char line[1024];
    char name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (!keep_output_hc && n.rfind("output_hc_", 0) == 0) {
            skip.insert(n);
            continue;
        }
        if (n.rfind("blk.", 0) != 0) continue;
        if (n.find("ple") != std::string::npos) {
            if (!has_ple_layer) skip.insert(n);
            continue;
        }
        const int64_t l = std::atoll(name + 4);
        if (l < first_layer || l >= end_layer) {
            skip.insert(n);
        }
    }
    std::fclose(f);
}

struct SavedSnapEntry {
    int64_t pos = 0;
    int32_t ple_prev[2] = {-1, -1};
    std::array<uint8_t, 32> prefix_hash{};
    std::vector<int32_t> tokens;
    std::vector<strata::core::SavedConversation> images;
    bool has_mtp_kv = false;
    detail::MtpBoundaryState mtp_boundary{};
    std::vector<float> mtp_pending_R_host;
    uint64_t bytes = 0;
};

struct GpuStage {
    int32_t device = 0;
    int32_t lb = 0;
    int32_t le = 48;
    bool    is_first = true;
    bool    is_last  = true;
    bool    has_ple_layer = false;
    double  margin_mib = 1728.0;

    // Weights
    void* wt_arena = nullptr;
    strata::core::WeightTable wt;
    strata::core::NativeDense native_dense;

    // Session & PLE
    void* sess_arena = nullptr;
    strata::core::SessionState ss;
    strata::core::Doorbell db;
    bool db_ready = false;
    std::vector<float> ple_emb_host;
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;

    // Experts & VRAM cache
    strata::core::ExpertCache xcache;
    int32_t* d_res = nullptr;
    int64_t  resident_experts = 0;
    uint64_t vram_resident_bytes = 0;
    bool     fully_resident = false;
    int      pcie_num = 0;

    // Adaptive VRAM<->RAM swaps & Prefill borrow state
    cudaStream_t adapt_stream = nullptr;
    cudaEvent_t  adapt_ev = nullptr;
    bool adapt_ev_pending = false;
    bool prefill_ready = false;
    bool prefill_uses_borrow = false;
    bool prefill_borrow_inited = false;
    bool prefill_lent = false;
    int32_t borrow_first_slot = -1;
    uint64_t borrow_bytes = 0;
    struct LentSlotEntry { int32_t layer; int32_t expert; int32_t slot; };
    std::vector<LentSlotEntry> lent_entries;

    // Verifier & Prefill
    strata::core::Verifier ver;
    strata::prefill::Prefill prefill;

    // DFlash2 local tap slot info (global slot offset and count owned by [lb, le))
    int32_t tap_slot0 = 0;
    int32_t tap_count = 0;
};

} // namespace

struct StrataStageRuntime::Impl {
    RuntimeConfig cfg_;
    strata::core::ModelGeometry g_;
    strata::core::ModelGeometry g_ver_;
    std::vector<std::string> shards_;
    int32_t first_layer_ = 0;
    int32_t end_layer_   = 48;
    int32_t device_      = 0;        // First device (head of chain)
    int32_t tail_device_ = 0;        // Last device (tail/main GPU; == device_ on 1-GPU)
    std::vector<int32_t> devices_;
    int32_t max_context_ = 16384;
    int32_t max_window_  = 8;
    int32_t pf_chunk_    = 1024;
    bool    is_first_    = true;
    bool    is_last_     = true;
    bool    head_output_ = false;
    bool    has_ple_layer_ = true;
    bool    initialized_ = false;
    bool    prefill_ready_ = false;

    bool owns_output() const { return is_last_ || head_output_; }

    // Per-GPU sub-stages (size == 1 for single-device, size >= 2 for coalesced multi-GPU)
    std::vector<std::unique_ptr<GpuStage>> stages_;
    int32_t ple_stage_idx_ = -1;

    // Shared embeddings, output head (on tail_device_), PLE file table
    strata::core::NativeEmbed native_embed_;
    bool native_embed_installed_ = false;
    strata::core::NativeHead native_head_;
    strata::kernels::PleTable ple_table_;

    // Shared experts & CPU pool
    strata::core::FileExpertSource file_src_;
    std::mutex remote_reload_mu_;
    std::vector<int32_t> host_res_;
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool_;
    std::vector<std::unique_ptr<AcrdRemoteExperts>> acrd_remotes_;
    strata::core::ExpertDispatch dispatch_;
    SingleDispatch single_dispatch_;
    SplitDispatch split_dispatch_;

    // Adaptive VRAM ExpertCache state
    int32_t adapt_swaps_ = 48;
    int32_t adapt_every_ = 4;
    float   adapt_decay_ = 0.85f;
    int32_t adapt_lag_ = 1;
    bool    adapt_nowait_ = false;
    bool    adapt_sync_ = false;
    bool    adapt_mid_applied_ = false;
    int32_t dma_batch_mode_ = 0;
    int64_t adapt_round_ = 0;
    int64_t adapt_total_swaps_ = 0;
    bool    adapt_any_enabled_ = false;
    static constexpr size_t kResPatchCap = 16384;
    int32_t* res_pairs_ = nullptr;
    struct PendingAdaptEntry {
        size_t  stage_idx = 0;
        int32_t in_idx = -1;
        int32_t slot = -1;
        int32_t layer = 0;
        int32_t out_expert = 0;
        int32_t in_expert = 0;
    };
    std::vector<PendingAdaptEntry> pending_adapt_;
    int32_t pending_adapt_age_ = 0;
    bool    pending_adapt_has_exchanges_ = false;
    std::thread adapt_thr_;
    bool    adapt_thr_ok_ = true;
    std::string adapt_thr_err_;
    bool    adapt_sync_pending_ = false;
    std::vector<float> adapt_sync_usnap_;
    int64_t adapt_sync_round_ = 0;
    std::vector<double> adapt_heat_;
    std::vector<std::pair<int32_t, int32_t>> initial_profile_;
    bool profile_dirty_ = false;
    std::string ema_profile_path_;
    std::vector<float> ema_heat_;
    std::vector<float> ema_turn_heat_;
    uint64_t ema_updates_ = 0;
    uint64_t ema_loaded_updates_ = 0;
    bool ema_dirty_ = false;
    RemoteTurnSwapConfig turn_swap_cfg_{};
    bool remote_turn_swap_enabled_ = false;
    int32_t ram_adapt_file_cap_ = 12;

    // Dynamic OOM verify window cap + SuffixDrafter + DraftPolicy state
    int32_t win_cap_ = 8;
    detail::SpecDecodeConfig spec_cfg_{};
    detail::SuffixHistoryTracker sfx_tracker_;
    std::unique_ptr<strata::spec::DraftPolicy> policy_;
    strata::spec::DraftPolicy::ChainState mtp_chain_st_{};
    int32_t mtp_chain_rows_ = 1;
    int32_t mtp_chain_s_cap_ = 1;
    bool    prev_win_valid_ = false;
    int64_t prev_win_pos_ = -1;
    std::vector<uint32_t> prev_win_tokens_;
    bool    prev_win_from_sfx_ = false;
    int32_t prev_win_sfx_match_ = 0;
    int32_t prev_win_T_base_ = 1;
    int32_t prev_win_chain_n_ = 0;
    int32_t prev_win_chain_match_ = 0;
    std::vector<float> prev_win_dprob_;
    int64_t sfx_windows_ = 0;
    int64_t sfx_drafts_ = 0;
    int64_t sfx_ok_ = 0;
    int64_t df2_deferred_hits_ = 0;
    int64_t chain_windows_ = 0;
    int64_t chain_drafts_ = 0;
    int64_t chain_ok_ = 0;
    bool    has_prev_step_exit_ = false;
    std::chrono::steady_clock::time_point prev_step_exit_{};

    // Verifier external & internal hand-off buffers + tail sampling history
    float* hand_in_host_  = nullptr;
    float* hand_in_dev_   = nullptr;
    float* hand_out_host_ = nullptr;
    float* hand_out_dev_  = nullptr;
    std::vector<float*> internal_hand_host_;
    std::vector<float*> internal_hand_dev_;
    int32_t* hist_dev_    = nullptr;
    std::vector<int32_t> hist_host_;

    // Same-process HeadOutput GPU scratch buffers (live on tail_device_; 0 bytes when !head_output_)
    float*    ho_R_dev_            = nullptr; // [max_window_][hc * n_embd]
    float*    ho_mtp_pf_dev_       = nullptr; // lazy batched MTP prefill staging [ho_mtp_pf_cap_rows_][hc * n_embd]
    size_t    ho_mtp_pf_cap_rows_  = 0;
    float*    ho_mtp_pf_host_      = nullptr; // optional pinned host staging for batched MTP prefill H2D
    size_t    ho_mtp_pf_host_rows_ = 0;
    std::vector<int32_t> ho_mtp_nxt_host_;    // reusable next-token buffer for feed_ho_mtp_prefill_rows
    float*    ho_xn_dev_           = nullptr; // [max_window_][hc * n_embd]
    float*    ho_mixed_dev_        = nullptr; // [max_window_][n_embd]
    float*    ho_lo_dev_           = nullptr; // [max_window_][hc_lr]
    float*    ho_rs_dev_           = nullptr; // [max_window_][hc]
    uint8_t*  ho_xq_dev_           = nullptr; // native_q8_1_bytes(n_embd, max_window_)
    uint8_t*  ho_xil_dev_          = nullptr; // native_q8_1_il_bytes(n_embd, max(4, max_window_))
    float*    ho_logits_dev_       = nullptr; // [max_window_][n_vocab]
    void*     ho_arg_scratch_dev_  = nullptr; // argmax_rows_scratch_bytes(max_window_)
    int32_t*  ho_out_host_         = nullptr; // mapped pinned [max_window_]
    int32_t*  ho_out_dev_          = nullptr; // device alias of ho_out_host_
    int32_t*  ho_spec_dev_         = nullptr; // optional [kVerifyMaxT * (1 + kSpecQStride)] for STRATA_SPEC_PROB
    detail::HoPfLocalTapQueue<float*> ho_pf_local_taps_queue_{}; // FIFO + reusable GPU pool for overlapped HeadOutput prefill taps

    // Multi-GPU prefill intermediate host staging buffers (allocated lazily)
    float* pf_mid_buf_[2] = {nullptr, nullptr};
    size_t pf_mid_floats_ = 0;

    // DFlash2 drafter & tap stitching (lives on tail_device_)
#if defined(STRATA_HAVE_DFLASH2)
    strata::core::Dflash2Drafter df2_;
#endif
    bool has_df2_ = false;
    bool df2_block_input_ = false;
    bool df2_ring_valid_ = true;
    bool df2_warned_missing_remote_ = false;
    int32_t df2_ndraft_ = 0;
    detail::TapStitchPlan tap_plan_;
    float* df2_stitch_dev_   = nullptr; // [kDf2StitchBatch][n_all][n_embd] on tail_device_
    float* df2_pf_landing_   = nullptr; // [pf_chunk_][n_all][n_embd] on tail_device_ (multi-GPU prefill)
    float* df2_remote_stage_[2] = {nullptr, nullptr}; // double-buffered pinned [kDf2StitchBatch][n_embd] on host
    cudaEvent_t df2_stage_ev_[2] = {nullptr, nullptr};
    bool   df2_stage_busy_[2] = {false, false};
    int    df2_stage_slot_    = 0;

    // Non-final stage DFlash2 tap export (persistent host buffers for `on_collect_taps`)
    bool has_tap_export_ = false;
    bool export_tap_block_input_ = false;
    std::vector<int> export_tap_layers_;
    std::vector<uint32_t> export_tap_layer_ids_;
    std::vector<std::vector<float>> export_tap_storage_;
    std::vector<float> export_tap_interleaved_;
    uint32_t export_tap_captured_rows_ = 0;

    // Elastic KV (`STRATA_KV_GROW` / `--kv-grow`) state (single-GPU stages only)
    struct ElasticKvState {
        bool on = false;
        bool from_cache = false;
        int64_t top = 0;
        int64_t lo = 0;
        int64_t floor = 128;
        int64_t step = 8192;
        int64_t cells = 0;
        std::vector<strata::core::VmmChunk> spare;
        int64_t grows = 0;
        int64_t fresh = 0;
        int64_t evicted = 0;
    } kvg_;
    detail::KvGrowConfig kv_grow_cfg_{};
    std::vector<std::pair<int32_t, int32_t>> stage_rank_profile_;

    // Upstream MtpDrafter (lives on tail_device_; strictly mutually exclusive with DFlash2)
    std::unique_ptr<strata::core::MtpDrafter> mtp_;
    bool    has_mtp_           = false;
    int32_t mtp_max_t_         = 0;
    int32_t mtp_ndraft_        = 0;
    int64_t mtp_reserve_mib_   = 0;
    detail::MtpBoundaryState mtp_boundary_{};
    float*  mtp_pending_R_dev_ = nullptr; // [hc * n_embd] on tail_device_
    cudaEvent_t mtp_src_ready_ev_ = nullptr;
    cudaEvent_t mtp_pending_ev_   = nullptr;
    bool    mtp_pending_copy_in_flight_ = false;
    bool    mtp_q_valid_       = false;
    int64_t mtp_q_pos_         = -1;
    uint32_t mtp_q_anchor_     = 0;
    std::vector<uint32_t> mtp_q_drafts_;
    std::thread warm_thr_;

    // Sequence & deferred-commit state
    int64_t committed_pos_ = 0;
    int32_t pending_window_ = 0;
    int64_t pending_pos_ = 0;
    std::vector<int32_t> pending_tokens_;
    std::vector<int32_t> committed_tokens_;
    std::vector<int32_t> scratch_toks_i32_;
    std::vector<int64_t> scratch_toks_i64_;

    // Snapshots (ordered by snap_id so begin() evicts oldest snapshot first)
    std::map<uint64_t, SavedSnapEntry> snaps_;
    uint64_t snap_bytes_used_ = 0;

    ~Impl() { shutdown(); }

    void join_adapt_thread_noerr() {
        if (adapt_thr_.joinable()) {
            adapt_thr_.join();
        }
        adapt_thr_ok_ = true;
        adapt_thr_err_.clear();
        adapt_sync_pending_ = false;
        adapt_sync_usnap_.clear();
        adapt_sync_round_ = 0;
    }

    void shutdown() {
        if (warm_thr_.joinable()) {
            warm_thr_.join();
        }
        join_adapt_thread_noerr();
        has_prev_step_exit_ = false;

        const bool was_init = initialized_;
        initialized_ = false;

        if (!stages_.empty()) {
            stages_[0]->ver.set_pre_launch(nullptr);
        }
        if (was_init && !stages_.empty()) {
            std::string ignore_err;
            (void) stages_[0]->ver.wait_commit(ignore_err);
            (void) apply_pending_adapt(/*wait=*/true, ignore_err);
        } else {
            pending_adapt_.clear();
            pending_adapt_age_ = 0;
            pending_adapt_has_exchanges_ = false;
        }
        for (auto& st : stages_) {
            if (!st) continue;
            const strata::core::OnDevice on_dev(st->device);
            if (st->adapt_stream) {
                (void) cudaStreamSynchronize(st->adapt_stream);
            }
            (void) cudaDeviceSynchronize();
        }
        if (was_init) {
            save_learned_profile_if_dirty();
            save_profile_ema_if_dirty("shutdown");
            if (sfx_windows_ > 0 || chain_windows_ > 0 || df2_deferred_hits_ > 0) {
                std::fprintf(stderr,
                             "strata_runtime: suffix stats: windows=%lld accepted=%lld/%lld df2_deferred=%lld "
                             "chain_windows=%lld chain_accepted=%lld/%lld\n",
                             (long long) sfx_windows_, (long long) sfx_ok_, (long long) sfx_drafts_,
                             (long long) df2_deferred_hits_,
                             (long long) chain_windows_, (long long) chain_ok_, (long long) chain_drafts_);
            }
        }

        // Free tail-device buffers and head/drafter resources on tail_device_
        if (!stages_.empty()) {
            const strata::core::OnDevice on_tail(tail_device_);
            if (mtp_) {
                mtp_->set_chain_rule(nullptr);
                std::string ignore_mtp_err;
                (void) mtp_->idle(ignore_mtp_err);
                mtp_.reset();
            }
            has_mtp_ = false;
            mtp_boundary_ = detail::MtpBoundaryState{};
            mtp_q_valid_ = false;
            mtp_q_drafts_.clear();
            mtp_pending_copy_in_flight_ = false;
            if (mtp_src_ready_ev_) { cudaEventDestroy(mtp_src_ready_ev_); mtp_src_ready_ev_ = nullptr; }
            if (mtp_pending_ev_) { cudaEventDestroy(mtp_pending_ev_); mtp_pending_ev_ = nullptr; }
            if (mtp_pending_R_dev_) { cudaFree(mtp_pending_R_dev_); mtp_pending_R_dev_ = nullptr; }
            for (int i = 0; i < 2; ++i) {
                if (df2_stage_ev_[i]) { cudaEventDestroy(df2_stage_ev_[i]); df2_stage_ev_[i] = nullptr; }
                df2_stage_busy_[i] = false;
            }
            df2_stage_slot_ = 0;
            if (df2_pf_landing_) { cudaFree(df2_pf_landing_); df2_pf_landing_ = nullptr; }
            if (df2_stitch_dev_) { cudaFree(df2_stitch_dev_); df2_stitch_dev_ = nullptr; }
            if (hist_dev_) { cudaFree(hist_dev_); hist_dev_ = nullptr; }
            release_all_ho_pf_local_taps();
            if (ho_spec_dev_) { cudaFree(ho_spec_dev_); ho_spec_dev_ = nullptr; }
            if (ho_arg_scratch_dev_) { cudaFree(ho_arg_scratch_dev_); ho_arg_scratch_dev_ = nullptr; }
            if (ho_logits_dev_) { cudaFree(ho_logits_dev_); ho_logits_dev_ = nullptr; }
            if (ho_xil_dev_) { cudaFree(ho_xil_dev_); ho_xil_dev_ = nullptr; }
            if (ho_xq_dev_) { cudaFree(ho_xq_dev_); ho_xq_dev_ = nullptr; }
            if (ho_rs_dev_) { cudaFree(ho_rs_dev_); ho_rs_dev_ = nullptr; }
            if (ho_lo_dev_) { cudaFree(ho_lo_dev_); ho_lo_dev_ = nullptr; }
            if (ho_mixed_dev_) { cudaFree(ho_mixed_dev_); ho_mixed_dev_ = nullptr; }
            if (ho_xn_dev_) { cudaFree(ho_xn_dev_); ho_xn_dev_ = nullptr; }
            if (ho_R_dev_) { cudaFree(ho_R_dev_); ho_R_dev_ = nullptr; }
            if (ho_mtp_pf_dev_) { cudaFree(ho_mtp_pf_dev_); ho_mtp_pf_dev_ = nullptr; }
            ho_mtp_pf_cap_rows_ = 0;
            if (ho_mtp_pf_host_) { cudaFreeHost(ho_mtp_pf_host_); ho_mtp_pf_host_ = nullptr; }
            ho_mtp_pf_host_rows_ = 0;
            ho_mtp_nxt_host_.clear();
            if (ho_out_host_) { cudaFreeHost(ho_out_host_); ho_out_host_ = nullptr; ho_out_dev_ = nullptr; }
            native_head_.unload();
        }

        if (res_pairs_) { cudaFreeHost(res_pairs_); res_pairs_ = nullptr; }
        dispatch_.evict_sync = false;
        dispatch_.res_dirty = false;
        dispatch_.res_dirty_idx.clear();
        for (int i = 0; i < 2; ++i) {
            if (df2_remote_stage_[i]) { cudaFreeHost(df2_remote_stage_[i]); df2_remote_stage_[i] = nullptr; }
        }
        for (int i = 0; i < 2; ++i) {
            if (pf_mid_buf_[i]) { cudaFreeHost(pf_mid_buf_[i]); pf_mid_buf_[i] = nullptr; }
        }
        pf_mid_floats_ = 0;
        if (hand_in_host_) { cudaFreeHost(hand_in_host_); hand_in_host_ = nullptr; hand_in_dev_ = nullptr; }
        if (hand_out_host_) { cudaFreeHost(hand_out_host_); hand_out_host_ = nullptr; hand_out_dev_ = nullptr; }
        for (float* h : internal_hand_host_) {
            if (h) cudaFreeHost(h);
        }
        internal_hand_host_.clear();
        internal_hand_dev_.clear();

        has_tap_export_ = false;
        export_tap_block_input_ = false;
        export_tap_layers_.clear();
        export_tap_layer_ids_.clear();
        export_tap_storage_.clear();
        export_tap_interleaved_.clear();
        export_tap_captured_rows_ = 0;

        if (!kvg_.spare.empty()) {
            const strata::core::OnDevice on_kv(device_);
            for (strata::core::VmmChunk h : kvg_.spare) {
                if (h != 0) strata::core::vmm_chunk_free(h);
            }
            kvg_.spare.clear();
        }
        kvg_ = ElasticKvState{};
        stage_rank_profile_.clear();

        // Free each GPU stage on its owning CUDA device
        for (auto& st : stages_) {
            if (!st) continue;
            const strata::core::OnDevice on_dev(st->device);
            st->prefill.clear_taps();
            st->prefill.reset();
            st->prefill_ready = false;
            st->prefill_lent = false;
            st->lent_entries.clear();
            if (st->adapt_ev) { cudaEventDestroy(st->adapt_ev); st->adapt_ev = nullptr; }
            st->adapt_ev_pending = false;
            if (st->adapt_stream) { cudaStreamDestroy(st->adapt_stream); st->adapt_stream = nullptr; }
            if (st->d_res) { cudaFree(st->d_res); st->d_res = nullptr; }
            if (st->ple_emb_dev) { cudaFree(st->ple_emb_dev); st->ple_emb_dev = nullptr; }
            if (st->ple_scratch) { cudaFree(st->ple_scratch); st->ple_scratch = nullptr; }
            if (st->db_ready) {
                strata::core::doorbell_free(st->db);
                st->db_ready = false;
            }
            if (st->sess_arena) {
                strata::core::session_release(st->ss);
                cudaFree(st->sess_arena);
                st->sess_arena = nullptr;
            }
            st->xcache.close();
            st->native_dense.release();
            if (st->wt_arena) {
                cudaFree(st->wt_arena);
                st->wt_arena = nullptr;
            }
            st.reset();
        }
        stages_.clear();
        prefill_ready_ = false;
        ple_stage_idx_ = -1;

        dispatch_.remote_count = 0;
        for (int r = 0; r < 3; ++r) dispatch_.remote[r] = nullptr;
        for (auto& rem : acrd_remotes_) {
            if (rem) {
                rem->log_stats("shutdown");
                rem->close();
            }
        }
        acrd_remotes_.clear();

        ple_table_.close();
        file_src_.close();
        pool_.reset();
        if (native_embed_installed_) {
            if (strata::core::native_embed() == &native_embed_) {
                strata::core::set_native_embed(nullptr);
            }
            native_embed_installed_ = false;
        }
        snaps_.clear();
        snap_bytes_used_ = 0;
        sfx_tracker_.reset();
        policy_.reset();
        clear_prev_window_meta();
    }

    static bool wire_ple_weights(GpuStage& st, std::string& err) {
        const strata::core::WeightRef* wk  = st.wt.find("blk.1.ple_key.weight");
        const strata::core::WeightRef* wv  = st.wt.find("blk.1.ple_value.weight");
        const strata::core::WeightRef* wnk = st.wt.find("blk.1.ple_norm_key.weight");
        const strata::core::WeightRef* wnq = st.wt.find("blk.1.ple_norm_query.weight");
        const strata::core::WeightRef* wnc = st.wt.find("blk.1.ple_norm_conv.weight");
        const strata::core::WeightRef* wc  = st.wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            err = "strata_runtime: missing blk.1.ple_* tensor(s) in pack";
            return false;
        }
        if (!wk->quantized()) {
            st.ss.ple.w.key_bf16 = static_cast<const uint16_t*>(wk->data);
        } else if (wk->data != nullptr) {
            st.ss.ple.w.key_codes  = static_cast<const uint8_t*>(wk->data);
            st.ss.ple.w.key_scales = reinterpret_cast<const float*>(
                static_cast<const uint8_t*>(wk->data) + wk->codes_bytes);
        }
        if (wk->quantized() && wk->native_data != nullptr && wk->native_q8_1 != nullptr) {
            st.ss.ple.w.key_native_data = wk->native_data;
            st.ss.ple.w.key_native_type = wk->native_type;
            st.ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        st.ss.ple.w.value_bf16 = static_cast<const uint16_t*>(wv->data);
        st.ss.ple.w.norm_key   = static_cast<const float*>(wnk->data);
        st.ss.ple.w.norm_query = static_cast<const float*>(wnq->data);
        st.ss.ple.w.norm_conv  = static_cast<const float*>(wnc->data);
        const bool f16 = wc->kind == strata::core::WeightKind::F16InF32 ||
                         (wc->kind == strata::core::WeightKind::Verbatim && wc->code_bits == 0);
        if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
            err = "strata_runtime: blk.1.ple_conv1d.weight is not F16";
            return false;
        }
        st.ss.ple.w.conv1d_f16 = static_cast<const uint16_t*>(wc->data);
        return true;
    }

    bool init(const RuntimeConfig& cfg, std::string& err) {
        cfg_ = cfg;
        devices_ = cfg.devices.empty() ? std::vector<int32_t>{cfg.device} : cfg.devices;
        if (devices_.empty()) {
            err = "strata_runtime: devices list must not be empty";
            return false;
        }
        for (size_t i = 0; i < devices_.size(); ++i) {
            if (devices_[i] < 0 || devices_[i] > 255) {
                err = "strata_runtime: invalid CUDA device index " + std::to_string(devices_[i]);
                return false;
            }
            for (size_t j = i + 1; j < devices_.size(); ++j) {
                if (devices_[i] == devices_[j]) {
                    err = "strata_runtime: duplicate CUDA device index " + std::to_string(devices_[i]);
                    return false;
                }
            }
        }
        if (!cfg.device_vram_budgets.empty() && cfg.device_vram_budgets.size() != devices_.size()) {
            err = "strata_runtime: device_vram_budgets count (" + std::to_string(cfg.device_vram_budgets.size()) +
                  ") does not match devices count (" + std::to_string(devices_.size()) + ")";
            return false;
        }
        if (devices_.size() == 1 && !cfg.device_splits.empty()) {
            err = "strata_runtime: device_splits requires at least 2 devices";
            return false;
        }
        device_ = devices_.front();
        tail_device_ = devices_.back();

        if (cfg.pack.pack_dir.empty()) {
            err = "strata_runtime: pack_dir is empty";
            return false;
        }
        shards_ = cfg.pack.shards;
        if (shards_.empty() && !cfg.pack.native_shard1.empty()) {
            shards_ = strata::gguf_split_paths(cfg.pack.native_shard1);
        }
        if (shards_.empty()) {
            err = "strata_runtime: no GGUF shards configured";
            return false;
        }

        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
            err = "strata_runtime: no CUDA devices available";
            (void) cudaGetLastError();
            return false;
        }
        std::vector<double> dev_margin_mib(devices_.size(), std::max(0.0, cfg.vram_margin_mib));
        int min_maj = 99, min_min = 99;
        bool kq_fused_all = true;
        cudaDeviceProp tail_prop{};
        bool have_tail_prop = false;
        for (size_t i = 0; i < devices_.size(); ++i) {
            const int32_t dev = devices_[i];
            if (dev >= dev_count) {
                err = "strata_runtime: CUDA device " + std::to_string(dev) +
                      " out of range (available=" + std::to_string(dev_count) + ")";
                return false;
            }
            if (cudaSetDevice(dev) != cudaSuccess) {
                err = "strata_runtime: cudaSetDevice(" + std::to_string(dev) + ") failed";
                (void) cudaGetLastError();
                return false;
            }
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                if (prop.major < min_maj || (prop.major == min_maj && prop.minor < min_min)) {
                    min_maj = prop.major;
                    min_min = prop.minor;
                }
                if (!strata::core::nv_kq_fused_here(prop.major, prop.minor, prop.multiProcessorCount)) {
                    kq_fused_all = false;
                }
                if (i + 1 == devices_.size()) {
                    tail_prop = prop;
                    have_tail_prop = true;
                }
                const bool has_budget = i < cfg.device_vram_budgets.size();
                dev_margin_mib[i] = detail::compute_device_effective_margin_mib(
                    cfg.vram_margin_mib,
                    static_cast<uint64_t>(prop.totalGlobalMem),
                    has_budget,
                    has_budget ? cfg.device_vram_budgets[i] : 0ull);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (have_tail_prop) {
#if defined(CUDART_VERSION)
            (void) strata::core::apply_nv_defaults(tail_prop.major, tail_prop.minor, tail_prop.totalGlobalMem, CUDART_VERSION);
#else
            (void) strata::core::apply_nv_defaults(tail_prop.major, tail_prop.minor, tail_prop.totalGlobalMem);
#endif
            if (min_maj < 99) {
                (void) strata::core::apply_nv_kq_default(min_maj, min_min, kq_fused_all, /*say=*/false);
            }
        }
        (void) cudaSetDevice(device_);

        // Pre-warm cuBLAS/hipBLAS GEMM libraries while dense weights and metadata load
        // (eliminates cold layer-0 library load latency on the first prompt; STRATA_PREFILL_WARM=0 skips).
        // On Windows HIP, run synchronously to avoid concurrent rocBLAS code-object load races.
        struct WarmJoinGuard {
            std::thread& thr;
            ~WarmJoinGuard() {
                if (thr.joinable()) thr.join();
            }
        } warm_join_guard{warm_thr_};
        {
            std::vector<int32_t> warm_devs = devices_;
#if defined(STRATA_USE_HIP) && defined(_WIN32)
            for (int32_t wdev : warm_devs) {
                strata::prefill::warm_gemm_libraries(wdev);
            }
#elif !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            warm_thr_ = std::thread([warm_devs = std::move(warm_devs)]() {
                strata::platform::name_this_thread("strata-warm");
                for (int32_t wdev : warm_devs) {
                    strata::prefill::warm_gemm_libraries(wdev);
                }
            });
#endif
        }

        // 1. Read GGUF geometry, RoPE config, and PLE hash constants
        strata::kernels::PleConsts ple_consts = strata::kernels::ple_artifact_consts();
        strata::kernels::RopeScaling rope_cfg{};
        try {
            strata::GgufFile meta(shards_.front());
            int64_t top_k = 0;
            if (!strata::core::geometry_from_gguf(meta, g_, top_k, err)) {
                return false;
            }
            const std::string mismatch = strata::core::compiled_geometry_mismatch(g_);
            if (!mismatch.empty()) {
                err = "strata_runtime: " + mismatch;
                return false;
            }
            const std::string p = std::string(strata::model_family_arch(g_.family)) + ".";
            if (const strata::MetaValue* v = meta.get(p + "rope.freq_base")) rope_cfg.freq_base = v->num();
            if (const strata::MetaValue* v = meta.get(p + "rope.scaling.type")) {
                if (v->s == "linear") rope_cfg.type = strata::kernels::RopeScalingType::Linear;
                else if (v->s == "yarn") rope_cfg.type = strata::kernels::RopeScalingType::YaRN;
                else rope_cfg.type = strata::kernels::RopeScalingType::None;
            }
            if (const strata::MetaValue* v = meta.get(p + "rope.scaling.factor")) rope_cfg.factor = v->num();
            if (const strata::MetaValue* v = meta.get(p + "rope.scaling.original_context_length")) rope_cfg.orig_ctx = v->num();
            if (rope_cfg.type == strata::kernels::RopeScalingType::YaRN && rope_cfg.ext_factor == 0.0) {
                rope_cfg.ext_factor = 1.0;
            }
            auto read_u64_arr = [&](const char* k, std::vector<uint64_t>& out) {
                const strata::MetaValue* v = meta.get(p + k);
                if (!v || v->type != strata::MetaType::ARRAY) return false;
                for (const strata::MetaValue& e : v->items) out.push_back(e.u);
                return true;
            };
            std::vector<uint64_t> pm, pv, po;
            const bool a1 = read_u64_arr("ple.layer_multipliers", pm);
            const bool a2 = read_u64_arr("ple.head_vocab_sizes", pv);
            const bool a3 = read_u64_arr("ple.head_offsets", po);
            if (a1 && a2 && a3) {
                std::string perr;
                if (!strata::kernels::ple_consts_from_arrays(pm, pv, po, 0, ple_consts, perr)) {
                    err = "strata_runtime: invalid GGUF PLE hash constants: " + perr;
                    return false;
                }
            }
        } catch (const std::exception& e) {
            err = std::string("strata_runtime: GGUF header read failed: ") + e.what();
            return false;
        }

        if (const char* why = strata::kernels::rope_scaling_invalid(rope_cfg)) {
            err = std::string("strata_runtime: invalid rope scaling: ") + why;
            return false;
        }
        strata::kernels::rope_scaling_set(rope_cfg);

        first_layer_ = cfg.first_layer;
        end_layer_   = (cfg.end_layer <= 0 || cfg.end_layer > g_.n_layers)
                           ? (int32_t) g_.n_layers
                           : cfg.end_layer;
        if (first_layer_ < 0 || first_layer_ >= end_layer_ || end_layer_ > g_.n_layers) {
            err = "strata_runtime: invalid layer range [" + std::to_string(first_layer_) + ", " +
                  std::to_string(end_layer_) + ") for n_layers=" + std::to_string(g_.n_layers);
            return false;
        }
        if (devices_.size() > static_cast<size_t>(end_layer_ - first_layer_)) {
            err = "strata_runtime: device count (" + std::to_string(devices_.size()) +
                  ") exceeds stage layer count (" + std::to_string(end_layer_ - first_layer_) + ")";
            return false;
        }
        is_first_      = (first_layer_ == 0);
        if (cfg.head_output && cfg.suppress_output_head) {
            err = "strata_runtime: --head-output cannot be combined with --role stage";
            return false;
        }
        is_last_       = detail::resolve_stage_is_last(end_layer_, (int32_t) g_.n_layers, cfg.suppress_output_head);
        g_ver_         = g_;
        g_ver_.n_layers = detail::verifier_n_layers_for_stage(g_.n_layers, end_layer_, is_last_);
        if (!detail::validate_head_output_layer_range(
                cfg.head_output, first_layer_, end_layer_, (int32_t) g_.n_layers, err)) {
            return false;
        }
        head_output_   = cfg.head_output;
        has_ple_layer_ = (first_layer_ <= 1 && 1 < end_layer_);
        if (has_ple_layer_ && cfg.pack.ple_gguf.empty()) {
            err = "strata_runtime: stage [" + std::to_string(first_layer_) + ".." +
                  std::to_string(end_layer_) + ") owns PLE layer 1, but neither model shards "
                  "nor --ple-gguf provides per_layer_token_embd.weight";
            return false;
        }
        max_context_   = std::max<int32_t>(256, cfg.max_context);
        max_window_    = std::clamp<int32_t>(cfg.max_window, 1, strata::kernels::kVerifyNarrowT);

        // Opt-in STRATA_PCIE_FAST_LINK=1 H2D probe: run early (before VRAM cache allocation and
        // CPU-only pin_cache_complement() idle gap so Windows WDDM stays in full PCIe link speed).
        const std::string env_pcie_frac = detail::get_env_copy("STRATA_PCIE_FRAC");
        const std::string env_pcie_fast = detail::get_env_copy("STRATA_PCIE_FAST_LINK");
        const bool early_single_stage = (devices_.size() == 1u) && is_first_ && is_last_;
        const bool early_discrete_gpu = early_single_stage && is_discrete_gpu(device_);
        const bool early_defaults_026 = strata::qwen_defaults_026();
        const bool early_remote_configured =
            !detail::trim_ascii(detail::get_env_with_fallback("ACCORD_REMOTE_EXPERTS", "STRATA_REMOTE_EXPERTS")).empty();
        double early_pcie_probe_gbps = -1.0;
        if (early_single_stage &&
            !early_remote_configured &&
            detail::trim_spec_env(env_pcie_frac).empty() &&
            strata::pcie_fast_link_on(early_discrete_gpu, early_defaults_026,
                                      detail::trim_spec_env(env_pcie_fast).c_str())) {
            if (warm_thr_.joinable()) {
                warm_thr_.join();
            }
            early_pcie_probe_gbps = probe_pcie_h2d_gbps_for_device(device_);
        }

        // 2. Load expert layout metadata
        if (!strata::kernels::cpu::expert_layout_load(cfg.pack.pack_dir, g_.n_layers, g_.n_expert, err,
                                                      first_layer_, end_layer_)) {
            return false;
        }

        // 3. Configure Strata native decode kernel switches (required by Verifier::init)
        strata::kernels::gr_set_fp32_activations(false);
        strata::kernels::gr_set_native_mmvf(true);
        strata::core::layer_set_fast_attn(true);
        strata::core::layer_set_publish_kernel(true);
        strata::core::layer_set_fused_gdn(true);
        strata::core::layer_set_fast_select(true);
        strata::core::layer_set_fused_gr(true);
        strata::core::layer_set_native_bf16(true);
        strata::core::layer_set_native_flash_attn_short(false);
        strata::kernels::ple_set_native_bf16(true);
        strata::kernels::shared_expert_set_native_bf16(true);
        strata::kernels::native_moe_combine_set_enabled(true);
        strata::kernels::native_gdn_set_enabled(true);
        strata::kernels::native_router_set_enabled(true);
        strata::kernels::native_qsa_set_enabled(true);
        strata::kernels::native_qsa_indexer_set_enabled(true);
        strata::kernels::native_rope_set_enabled(true);
        strata::kernels::ple_set_native_postops(true);

        // 4. Plan sub-stage layer boundaries across `devices_` (1 sub-stage for single-GPU, k for multi-GPU)
        const bool owns_out = owns_output();
        const bool want_mtp = owns_out && cfg.enable_mtp && !cfg.mtp_dir.empty();
        bool want_dflash2 = owns_out && cfg.enable_dflash2 && !want_mtp && !cfg.pack.dflash2_pack.empty();
        detail::MtpQ4Flags mtp_q4_flags{};
        mtp_reserve_mib_ = 0;
        if (want_mtp) {
            if (!detail::parse_mtp_q4(cfg.mtp_q4, mtp_q4_flags)) {
                err = "strata_runtime: invalid mtp_q4 '" + cfg.mtp_q4 + "' (expected none|proj|head|all)";
                return false;
            }
            mtp_reserve_mib_ = strata::core::MtpDrafter::reserve_mib(cfg.mtp_dir);
        }
        std::vector<int32_t> sub_bounds;
        sub_bounds.reserve(devices_.size() + 1);
        sub_bounds.push_back(first_layer_);
        if (devices_.size() >= 2) {
            std::vector<int64_t> usable_vram(devices_.size(), 0);
            for (size_t i = 0; i < devices_.size(); ++i) {
                const strata::core::OnDevice on_dev(devices_[i]);
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    (void) cudaGetLastError();
                    free_b = 0;
                }
                const int64_t margin_b = static_cast<int64_t>(dev_margin_mib[i] * 1048576.0);
                const int64_t fixed_b = detail::compute_tail_fixed_reserve_bytes(
                    i + 1 == devices_.size() && owns_out, want_dflash2, want_mtp, mtp_reserve_mib_);
                usable_vram[i] = std::max<int64_t>(0, static_cast<int64_t>(free_b) - margin_b - fixed_b);
            }
            std::vector<int32_t> cuts;
            if (!detail::plan_multi_device_splits(first_layer_, end_layer_, usable_vram,
                                                  cfg.device_splits, cuts, err)) {
                err = "strata_runtime: " + err;
                return false;
            }
            for (int32_t c : cuts) sub_bounds.push_back(c);
        }
        sub_bounds.push_back(end_layer_);

        stages_.clear();
        stages_.reserve(devices_.size());
        ple_stage_idx_ = -1;
        for (size_t i = 0; i < devices_.size(); ++i) {
            auto st = std::make_unique<GpuStage>();
            st->device        = devices_[i];
            st->lb            = sub_bounds[i];
            st->le            = sub_bounds[i + 1];
            st->is_first      = (st->lb == 0);
            st->is_last       = is_last_ && (st->le == end_layer_);
            st->has_ple_layer = (st->lb <= 1 && 1 < st->le);
            st->margin_mib    = dev_margin_mib[i];
            if (st->has_ple_layer) {
                ple_stage_idx_ = static_cast<int32_t>(i);
            }
            stages_.push_back(std::move(st));
        }

        // 5. NativeEmbed (needed for first stage AND for DFlash2/MTP embedding on last stage!)
        if (is_first_ || want_dflash2 || want_mtp) {
            const strata::core::OnDevice on_emb(is_first_ ? device_ : tail_device_);
            if (!native_embed_.load(shards_, g_.n_embd, g_.n_vocab, err)) {
                return false;
            }
            strata::core::set_native_embed(&native_embed_);
            native_embed_installed_ = true;
            if (stages_.size() > 1 && is_first_ && (want_dflash2 || want_mtp) &&
                native_embed_.in_vram() && device_ != tail_device_) {
                if (want_mtp) {
                    err = "strata_runtime: token_embd resides in dev=" + std::to_string(device_) +
                          " VRAM (not portable mapped host); cannot load MTP drafter on tail dev=" +
                          std::to_string(tail_device_);
                    return false;
                }
                std::fprintf(stderr,
                             "strata_runtime: WARNING: token_embd is in dev=%d VRAM (not portable mapped host); "
                             "disabling DFlash2 on tail dev=%d\n",
                             device_, tail_device_);
                want_dflash2 = false;
            }
        }

        // 6. Per-stage WeightTable + NativeDense + SessionState + Doorbell + PLE + Tail Head/DFlash2
        std::vector<std::string> dense_shards = shards_;
        if (!cfg.pack.dense_split_gguf.empty()) {
            dense_shards.insert(dense_shards.begin(), cfg.pack.dense_split_gguf);
        }
        strata::core::NativeDense::apply_hc_q8_default(dense_shards);
        std::set<std::string> base_skip;
        if (!strata::core::NativeDense::served_names(dense_shards, /*include_ple_key=*/true, base_skip, err)) {
            return false;
        }
        base_skip.insert("output.weight");
        base_skip.insert("token_embd.weight");
        if (!strata::core::NativeDense::keep_unquantized_ple_key(cfg.pack.pack_dir, base_skip, err)) {
            return false;
        }
        if (strata::core::NativeDense::hc_q8_requested()) {
            strata::core::NativeDense::add_hc_skip(cfg.pack.pack_dir, base_skip);
        }

#if defined(STRATA_KV_FP8)
        constexpr bool kFp8Compiled = true;
#else
        constexpr bool kFp8Compiled = false;
#endif
        detail::KvFormatSpec kv_spec{};
        if (!detail::resolve_kv_format_spec(cfg.kv_cache, kFp8Compiled,
                                            detail::get_env_copy("STRATA_KV_ROT"), kv_spec, err)) {
            return false;
        }
#if defined(STRATA_KV_FP8)
        strata::kernels::kv_set_fp8(kv_spec.use_fp8);
#endif
        strata::core::qsa_set_kv_int8(kv_spec.use_int8);
        strata::core::qsa_set_kv_q4(kv_spec.use_q4);
        strata::core::qsa_set_kv_int8_rotate(kv_spec.use_int8_rotate);
        if (kv_spec.use_int8_rotate && kv_spec.canonical_name == "int8") {
            std::fprintf(stderr, "strata_runtime: STRATA_KV_ROT=1: INT8 K/V through Hadamard rotation (opt-in)\n");
        }
        strata::core::qsa_set_kv_hybrid(kv_spec.use_hybrid);
        if (cfg.kv_resident < 0) {
            err = "strata_runtime: --kv-resident must be >= 0";
            return false;
        }
        strata::core::qsa_set_kv_resident(cfg.kv_resident);
        {
            const strata::core::OnDevice on0(device_);
            detail::KvGrowEnvInputs kenv{};
            kenv.env_grow  = detail::get_env_copy("STRATA_KV_GROW");
            kenv.env_init  = detail::get_env_copy("STRATA_KV_GROW_INIT");
            kenv.env_step  = detail::get_env_copy("STRATA_KV_GROW_STEP");
            kenv.env_floor = detail::get_env_copy("STRATA_KV_GROW_FLOOR");
            kv_grow_cfg_ = detail::resolve_kv_grow_config(
                kenv, cfg.kv_resident, cfg.kv_grow, stages_.size(), strata::core::vmm_available());
            if (kv_grow_cfg_.requested && !kv_grow_cfg_.enabled) {
                std::fprintf(stderr, "strata_runtime: STRATA_KV_GROW is off (%s)\n",
                             kv_grow_cfg_.disable_reason.c_str());
            }
            strata::core::qsa_set_kv_elastic(kv_grow_cfg_.enabled, kv_grow_cfg_.init_cells);
            strata::core::ExpertCache::set_vmm(kv_grow_cfg_.enabled);
        }

        for (size_t si = 0; si < stages_.size(); ++si) {
            GpuStage& st = *stages_[si];
            const strata::core::OnDevice on_dev(st.device);

            const bool stage_owns_out = st.is_last || (head_output_ && si + 1 == stages_.size());
            std::set<std::string> st_skip = base_skip;
            if (!st.is_first || !st.is_last) {
                add_foreign_layer_skips(cfg.pack.pack_dir, st.lb, st.le, st.has_ple_layer, stage_owns_out, st_skip);
            }

            uint64_t pool_bytes = 0;
            if (!strata::core::WeightTable::pool_bytes(cfg.pack.pack_dir, pool_bytes, err, &st_skip)) {
                return false;
            }
            if (pool_bytes > 0) {
                if (cudaMalloc(&st.wt_arena, pool_bytes) != cudaSuccess) {
                    err = "strata_runtime: cudaMalloc weight arena failed on dev=" + std::to_string(st.device) +
                          " (" + std::to_string(pool_bytes >> 20) + " MiB)";
                    (void) cudaGetLastError();
                    return false;
                }
            }
            if (!st.wt.load(cfg.pack.pack_dir, st.wt_arena, pool_bytes, err, &st_skip)) {
                return false;
            }
            strata::core::NativeDense::set_layer_range(st.lb, st.le);
            const bool dense_ok = st.native_dense.load(dense_shards, st.wt, err,
                                                       /*include_ple_key=*/st.has_ple_layer,
                                                       st.lb, st.le);
            strata::core::NativeDense::set_layer_range(-1, -1);
            if (!dense_ok) {
                return false;
            }

            const uint64_t sbytes = strata::core::session_bytes(
                g_, max_context_, g_.n_expert_used, st.lb, st.le);
            if (cudaMalloc(&st.sess_arena, sbytes) != cudaSuccess) {
                err = "strata_runtime: cudaMalloc session arena failed on dev=" + std::to_string(st.device) +
                      " (" + std::to_string(sbytes >> 20) + " MiB)";
                (void) cudaGetLastError();
                return false;
            }
            if (strata::core::session_init(g_, max_context_, g_.n_expert_used, st.sess_arena, st.ss, st.lb, st.le) == 0) {
                err = "strata_runtime: session_init failed on dev=" + std::to_string(st.device);
                return false;
            }
            if (st.ss.qsa_states != nullptr && st.ss.qsa_alloc > 0 &&
                st.ss.qsa_states[st.ss.qsa_primary()].kv_mode == 1) {
                std::fprintf(stderr,
                             "strata_runtime: KV streaming on dev=%d: %lld of %d cells per QSA layer in VRAM, "
                             "host copy %.2f GiB pinned RAM\n",
                             st.device,
                             (long long) (st.ss.qsa_states[st.ss.qsa_primary()].n_slots * 4),
                             max_context_,
                             (double) strata::core::qsa_kv_host_bytes() / 1073741824.0);
            }
            strata::core::session_zero(st.ss, g_, nullptr, nullptr);
            if (strata::core::doorbell_init(g_, g_.n_expert_used, st.db) == 0) {
                err = "strata_runtime: doorbell_init failed on dev=" + std::to_string(st.device);
                return false;
            }
            st.db_ready = true;
            st.ss.db = &st.db;

            if (st.has_ple_layer && !cfg.pack.ple_gguf.empty()) {
                strata::kernels::PleIoOptions pio;
                pio.mode = strata::kernels::PleIo::Direct;
                pio.lock = false;
                pio.max_inflight = 256;
                pio.cache_rows = 262144;
                pio.io_thread = true;
                if (const char* env_io = std::getenv("STRATA_PLE_IO")) {
                    if (std::strcmp(env_io, "mmap") == 0) {
                        pio.mode = strata::kernels::PleIo::Mmap;
                    }
                }
                std::string ple_err;
                if (!ple_table_.open(cfg.pack.ple_gguf, ple_err, pio)) {
                    pio.mode = strata::kernels::PleIo::Mmap;
                    if (!ple_table_.open(cfg.pack.ple_gguf, err, pio)) {
                        return false;
                    }
                }
                if (!wire_ple_weights(st, err)) return false;
                for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {
                    if (ple_consts.offset[h] + ple_consts.vocab[h] > ple_table_.rows()) {
                        err = "strata_runtime: PLE head " + std::to_string(h) + " exceeds table rows";
                        return false;
                    }
                }
                st.ple_emb_host.assign((size_t) strata::kernels::NG_N_EMBD, 0.0f);
                if (cudaMalloc((void**) &st.ple_emb_dev, (size_t) strata::kernels::NG_N_EMBD * sizeof(float)) != cudaSuccess ||
                    cudaMalloc((void**) &st.ple_scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess) {
                    err = "strata_runtime: PLE device buffer allocation failed";
                    (void) cudaGetLastError();
                    return false;
                }
                st.ss.ple.consts   = ple_consts;
                st.ss.ple.table    = &ple_table_;
                st.ss.ple.token    = &st.ss.ple_token;
                st.ss.ple.prev     = st.ss.ple_prev;
                st.ss.ple.hist     = st.ss.ple_hist;
                st.ss.ple.emb_host = st.ple_emb_host.data();
                st.ss.ple.emb_dev  = st.ple_emb_dev;
                st.ss.ple.scratch  = st.ple_scratch;
            }

            // Output-owning stage (Tail or HeadOutput Stage 0) holds NativeHead & drafter
            // (allocated BEFORE ExpertCache & host pinning for WDDM safety!).
            if (stage_owns_out) {
                if (!native_head_.load(shards_, g_.n_embd, g_.n_vocab, err)) {
                    return false;
                }
                if (want_mtp) {
                    mtp_max_t_ = detail::resolve_mtp_max_t(
                        cfg.mtp_max_t, max_window_, strata::kernels::kVerifyNarrowT);
                    mtp_ndraft_ = (mtp_max_t_ > 1)
                        ? std::clamp<int32_t>(cfg.max_drafts, 1, mtp_max_t_ - 1)
                        : 0;
                    mtp_ = std::make_unique<strata::core::MtpDrafter>();
                    mtp_->set_q4(mtp_q4_flags.proj, mtp_q4_flags.head);
                    if (!cfg.pack.draft_vocab_file.empty()) {
                        mtp_->set_draft_vocab(cfg.pack.draft_vocab_file);
                    }
                    if (st.ss.qsa_alloc <= 0) {
                        err = "strata_runtime: MTP drafter requires at least one QSA layer on the output-owning stage";
                        mtp_.reset();
                        return false;
                    }
                    if (!mtp_->load(cfg.mtp_dir, g_, st.ss, mtp_max_t_, err, cfg.mtp_window)) {
                        mtp_.reset();
                        return false;
                    }
                    if (ple_stage_idx_ >= 0 && static_cast<size_t>(ple_stage_idx_) < stages_.size()) {
                        mtp_->set_ple_session(&stages_[static_cast<size_t>(ple_stage_idx_)]->ss);
                    }
                    if (mtp_ndraft_ > 0) {
                        mtp_->set_max_drafts(mtp_ndraft_);
                    }
                    // Bind MTP drafter (draft head gather_rows + coupled sampler mapped buffers) BEFORE
                    // ExpertCache sizing and Host RAM pin_cache_complement so Win11 WDDM + CUDA lazy module
                    // loading (verify_kernels.cu) initializes with full commit headroom; Verifier final_R_all()
                    // is attached in Step 12 via set_window_R().
                    if (!mtp_->bind(st.wt, &native_head_, /*window_R=*/nullptr, err)) {
                        mtp_.reset();
                        return false;
                    }
                    const size_t row_bytes = static_cast<size_t>(g_.hc) * static_cast<size_t>(g_.n_embd) * sizeof(float);
                    if (cudaMalloc((void**) &mtp_pending_R_dev_, row_bytes) != cudaSuccess ||
                        cudaEventCreateWithFlags(&mtp_src_ready_ev_, cudaEventDisableTiming) != cudaSuccess ||
                        cudaEventCreateWithFlags(&mtp_pending_ev_, cudaEventDisableTiming) != cudaSuccess) {
                        err = "strata_runtime: MTP boundary residual buffer/event allocation failed";
                        (void) cudaGetLastError();
                        if (mtp_src_ready_ev_) { cudaEventDestroy(mtp_src_ready_ev_); mtp_src_ready_ev_ = nullptr; }
                        if (mtp_pending_ev_) { cudaEventDestroy(mtp_pending_ev_); mtp_pending_ev_ = nullptr; }
                        if (mtp_pending_R_dev_) { cudaFree(mtp_pending_R_dev_); mtp_pending_R_dev_ = nullptr; }
                        mtp_.reset();
                        return false;
                    }
                    cudaMemset(mtp_pending_R_dev_, 0, row_bytes);
                    has_mtp_ = true;
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (want_dflash2 && !has_mtp_) {
                    if (!df2_.load(cfg.pack.dflash2_pack, st.device, err)) {
                        return false;
                    }
                    if (df2_.n_embd() != (int) g_.n_embd) {
                        err = "strata_runtime: DFlash2 pack hidden=" + std::to_string(df2_.n_embd()) +
                              " does not match target n_embd=" + std::to_string(g_.n_embd);
                        return false;
                    }
                    df2_block_input_ = detail::resolve_df2_block_input_from_pack(
                        cfg.draft_tap, df2_.pack_tap(), df2_.pack_source(),
                        static_cast<int>(g_.n_embd), static_cast<int>(g_.n_layers));
                    if (df2_block_input_ &&
                        strata::core::tap_plan::total(df2_.tap_layers(), (int) g_.n_layers) !=
                            (int) df2_.tap_layers().size()) {
                        err = "strata_runtime: DFlash2 block-input tap layer out of range for " +
                              std::to_string(g_.n_layers) + "-layer model";
                        return false;
                    }
                    df2_ndraft_ = std::clamp<int32_t>(cfg.max_drafts, 1,
                                                      std::min<int32_t>(max_window_ - 1, strata::core::Dflash2Drafter::kDrafts));
                    if (max_window_ <= 1) df2_ndraft_ = 1;
                    df2_.set_max_drafts(df2_ndraft_);
                    if (!df2_.bind(st.wt, &native_head_, cfg.pack.draft_vocab_file, err)) {
                        return false;
                    }
                    tap_plan_ = detail::build_tap_stitch_plan(df2_.tap_layers(), first_layer_, end_layer_,
                                                              (int32_t) g_.n_layers, df2_block_input_);
                    has_df2_ = !tap_plan_.all_taps.empty();
                    if (has_df2_) {
                        const auto tap_style = df2_block_input_
                            ? strata::core::tap_plan::Style::BlockInput
                            : strata::core::tap_plan::Style::Output;
                        for (auto& s_ptr : stages_) {
                            s_ptr->tap_slot0 = strata::core::tap_plan::slot0(
                                df2_.tap_layers(), tap_style, s_ptr->lb, (int) g_.n_layers);
                            s_ptr->tap_count = (int32_t) strata::core::tap_plan::stage_layers(
                                df2_.tap_layers(), tap_style, s_ptr->lb, s_ptr->le, (int) g_.n_layers).size();
                        }
                    }
                }
#endif
            }
        }

        // Non-output stage DFlash2 tap export (configured independently of tail drafter presence).
        if (!owns_out && !cfg.tap_layers.empty()) {
            std::vector<int> raw_taps;
            raw_taps.reserve(cfg.tap_layers.size());
            for (uint32_t tl : cfg.tap_layers) {
                raw_taps.push_back(static_cast<int>(tl));
            }
            export_tap_block_input_ = detail::resolve_df2_block_input(
                cfg.draft_tap, strata::core::kGeometryName, raw_taps);
            if (!detail::validate_owned_tap_layers(
                    cfg.tap_layers, first_layer_, end_layer_, (int32_t) g_.n_layers,
                    export_tap_block_input_, err)) {
                return false;
            }
#if !defined(STRATA_HAVE_DFLASH2)
            err = "strata_runtime: non-final tap export requires STRATA_HAVE_DFLASH2";
            return false;
#else
            std::vector<uint32_t> sorted_taps = cfg.tap_layers;
            std::sort(sorted_taps.begin(), sorted_taps.end());
            export_tap_layer_ids_ = sorted_taps;
            export_tap_layers_.clear();
            export_tap_layers_.reserve(sorted_taps.size());
            for (uint32_t tl : sorted_taps) {
                export_tap_layers_.push_back(static_cast<int>(tl));
            }
            tap_plan_.owned_layers = export_tap_layer_ids_;
            const auto tap_style = export_tap_block_input_
                ? strata::core::tap_plan::Style::BlockInput
                : strata::core::tap_plan::Style::Output;
            for (auto& s_ptr : stages_) {
                s_ptr->tap_slot0 = strata::core::tap_plan::slot0(
                    export_tap_layers_, tap_style, s_ptr->lb, (int) g_.n_layers);
                s_ptr->tap_count = (int32_t) strata::core::tap_plan::stage_layers(
                    export_tap_layers_, tap_style, s_ptr->lb, s_ptr->le, (int) g_.n_layers).size();
            }
            has_tap_export_ = !export_tap_layers_.empty();
#endif
        }

        // 7. Open FileExpertSource (zero-copy GGUF or pack experts.bin)
        file_src_.set_gguf(shards_.front());
        if (!file_src_.open(cfg.pack.pack_dir, g_.n_layers, g_.n_expert, err, first_layer_, end_layer_)) {
            return false;
        }

        // 8. Build candidate (layer, expert) ranking strictly within [first_layer_, end_layer_)
        std::vector<std::pair<int32_t, int32_t>> stage_ranked;
        {
            const std::string prof_path = cfg.pack.pack_dir + "/profile.bin";
            std::vector<std::pair<int32_t, int32_t>> full_prof;
            int64_t pslots = 0;
            std::string perr;
            if (std::filesystem::exists(prof_path) &&
                strata::core::read_expert_profile(prof_path, g_.n_layers, g_.n_expert, full_prof, pslots, perr)) {
                initial_profile_ = full_prof;
                stage_ranked.reserve(full_prof.size());
                for (const auto& pr : full_prof) {
                    if (pr.first >= first_layer_ && pr.first < end_layer_) {
                        stage_ranked.push_back(pr);
                    }
                }
                std::fprintf(stderr, "strata_runtime: loaded expert profile %s (%zu pairs for layers [%d..%d))\n",
                             prof_path.c_str(), stage_ranked.size(), first_layer_, end_layer_);
            }
            ema_profile_path_ = detail::get_env_copy("STRATA_PROFILE_EMA_PATH");
            ema_heat_.clear();
            ema_turn_heat_.clear();
            ema_updates_ = 0;
            ema_loaded_updates_ = 0;
            ema_dirty_ = false;
            if (!ema_profile_path_.empty()) {
                const size_t total_cells = (size_t) g_.n_layers * (size_t) g_.n_expert;
                std::vector<float> loaded_ema;
                uint64_t loaded_updates = 0;
                std::string eerr;
                if (std::filesystem::exists(ema_profile_path_)) {
                    if (detail::read_profile_ema(ema_profile_path_, (int32_t) g_.n_layers, (int32_t) g_.n_expert,
                                                 loaded_ema, loaded_updates, eerr)) {
                        ema_heat_ = std::move(loaded_ema);
                        ema_updates_ = loaded_updates;
                        size_t nonzero = 0;
                        for (float v : ema_heat_) {
                            if (v > 0.0f) ++nonzero;
                        }
                        if (nonzero > 0) {
                            ema_loaded_updates_ = loaded_updates;
                            stage_ranked = detail::rank_stage_from_ema(
                                (int32_t) g_.n_layers, (int32_t) g_.n_expert, first_layer_, end_layer_,
                                ema_heat_, initial_profile_);
                        }
                        std::fprintf(stderr,
                                     "strata_runtime: loaded EMA expert profile %s (updates=%llu, nonzero=%zu/%zu, burst_damped=%s)\n",
                                     ema_profile_path_.c_str(), (unsigned long long) ema_updates_,
                                     nonzero, total_cells,
                                     ema_loaded_updates_ >= detail::kRamAdaptBurstWarmEmaUpdates ? "yes" : "no");
                    } else {
                        std::fprintf(stderr, "strata_runtime: note: ignoring EMA expert profile %s (%s)\n",
                                     ema_profile_path_.c_str(), eerr.c_str());
                    }
                }
                if (ema_heat_.size() != total_cells) {
                    ema_heat_.assign(total_cells, 0.0f);
                }
                ema_turn_heat_.assign(total_cells, 0.0f);
            }
            if (stage_ranked.empty()) {
                stage_ranked.reserve((size_t) (end_layer_ - first_layer_) * (size_t) g_.n_expert);
                for (int32_t e = 0; e < (int32_t) g_.n_expert; ++e) {
                    for (int32_t l = first_layer_; l < end_layer_; ++l) {
                        stage_ranked.emplace_back(l, e);
                    }
                }
            }
            stage_rank_profile_ = stage_ranked;
        }

        // Join background GEMM library warm-up before measuring free VRAM for ExpertCache sizing.
        if (warm_thr_.joinable()) {
            warm_thr_.join();
        }

        // 9. Size & fill per-GPU ExpertCache (WDDM post-touch verification loop)
        const auto& elay = strata::kernels::cpu::expert_layout();
        const int64_t slot_guard = (int64_t) strata::prefill::Prefill::slot_guard_bytes();
        host_res_.assign((size_t) g_.n_layers * (size_t) g_.n_expert, strata::core::kNotResident);
        int64_t total_stage_resident_experts = 0;
        uint64_t total_vram_resident_bytes = 0;
        bool all_stages_fully_resident = true;

        for (size_t si = 0; si < stages_.size(); ++si) {
            GpuStage& st = *stages_[si];
            const strata::core::OnDevice on_dev(st.device);
            if (slot_guard > 0) st.xcache.set_slot_guard(slot_guard);

            const size_t sub_total_experts_cap = static_cast<size_t>(st.le - st.lb) * static_cast<size_t>(g_.n_expert);
            std::vector<std::pair<int32_t, int32_t>> sub_ranked;
            sub_ranked.reserve(sub_total_experts_cap);
            std::vector<uint8_t> sub_seen(sub_total_experts_cap, 0u);
            for (const auto& pr : stage_ranked) {
                if (pr.first >= st.lb && pr.first < st.le &&
                    pr.second >= 0 && pr.second < static_cast<int32_t>(g_.n_expert)) {
                    const size_t key = static_cast<size_t>(pr.first - st.lb) * static_cast<size_t>(g_.n_expert) +
                                       static_cast<size_t>(pr.second);
                    if (!sub_seen[key]) {
                        sub_seen[key] = 1u;
                        sub_ranked.push_back(pr);
                    }
                }
            }
            if (sub_ranked.empty()) {
                for (int32_t e = 0; e < (int32_t) g_.n_expert; ++e) {
                    for (int32_t l = st.lb; l < st.le; ++l) {
                        sub_ranked.emplace_back(l, e);
                    }
                }
            }

            const bool stage_owns_out = st.is_last || (head_output_ && si + 1 == stages_.size());
            const int64_t margin_b = (int64_t) (std::max(0.0, st.margin_mib) * 1048576.0);
            const int64_t late_alloc_b = detail::compute_post_bind_late_alloc_bytes(
                stage_owns_out, has_df2_, stages_.size(), head_output_ && si + 1 == stages_.size());
            const size_t free_vram_now = strata::core::device_free_bytes();

            int64_t avail_for_cache = (int64_t) free_vram_now - margin_b - late_alloc_b;
            std::vector<int64_t> sized_slots;
            auto build_slots_for_budget = [&](int64_t byte_cap) {
                sized_slots.clear();
                int64_t used = 0;
                for (const auto& pr : sub_ranked) {
                    const int64_t sb = (int64_t) elay.blob_bytes(pr.first);
                    const int64_t stride = strata::core::ExpertCache::slot_stride(sb, slot_guard);
                    if (used + stride > byte_cap) break;
                    used += stride;
                    sized_slots.push_back(sb);
                }
            };
            if (avail_for_cache > 0) {
                build_slots_for_budget(avail_for_cache);
            }
            // Verifier requires at least 1 slot in ExpertCache
            if (sized_slots.empty() && !sub_ranked.empty()) {
                sized_slots.push_back((int64_t) elay.blob_bytes(sub_ranked[0].first));
            }

            for (int attempt = 0; attempt < 6; ++attempt) {
                std::string cerr;
                const bool opened = st.xcache.open_sized(sized_slots, g_.n_layers, g_.n_expert, cerr);
                if (!opened) {
                    if (sized_slots.size() <= 1) {
                        err = "strata_runtime: ExpertCache open failed on dev=" + std::to_string(st.device) + ": " + cerr;
                        return false;
                    }
                    sized_slots.resize(std::max<size_t>(1, sized_slots.size() * 3 / 4));
                    continue;
                }
                cudaMemset(st.xcache.device_slot(0), 0, (size_t) st.xcache.bytes());
                cudaDeviceSynchronize();
                const int64_t free_after = (int64_t) strata::core::device_free_bytes();
                const int64_t want_free  = margin_b + late_alloc_b;
                if (free_after >= want_free - (32ll << 20) || sized_slots.size() <= 1) {
                    break;
                }
                const int64_t give = (want_free - free_after) + (64ll << 20);
                const int64_t keep_b = std::max<int64_t>(0, st.xcache.bytes() - give);
                st.xcache.close();
                build_slots_for_budget(keep_b);
                if (sized_slots.empty()) {
                    sized_slots.push_back((int64_t) elay.blob_bytes(sub_ranked[0].first));
                }
            }

            const int64_t n_fill = std::min<int64_t>(st.xcache.slots(), (int64_t) sub_ranked.size());
            int64_t fill_ahead = 0;
            if (!file_src_.unbuffered() && n_fill > 0) {
                const std::string fa_env = detail::get_env_copy("STRATA_FILL_AHEAD");
                fill_ahead = fa_env.empty() ? 256 : std::max(0, std::atoi(fa_env.c_str()));
                if (fill_ahead > 0 && !file_src_.advise_pairs(sub_ranked.data(), std::min<int64_t>(fill_ahead, n_fill))) {
                    fill_ahead = 0;
                }
            }
            std::future<void> prefetch_ahead;
            struct PrefetchJoinGuard {
                std::future<void>& f;
                ~PrefetchJoinGuard() {
                    if (f.valid()) f.wait();
                }
            } prefetch_guard{prefetch_ahead};
            auto read_batch = [&](int64_t at) {
                file_src_.prefetch_pairs(sub_ranked.data() + at, std::min<int64_t>(64, n_fill - at));
            };
            for (int64_t s = 0; s < n_fill; ++s) {
                if (file_src_.unbuffered() && (s % 64) == 0) {
                    if (prefetch_ahead.valid()) prefetch_ahead.get();
                    else read_batch(s);
                    if (s + 64 < n_fill) {
                        prefetch_ahead = std::async(std::launch::async, [&read_batch](int64_t b) {
                            strata::aux_cpus::pin_current_thread();
                            read_batch(b);
                        }, s + 64);
                    }
                } else if (fill_ahead > 0 && s > 0 && (s % 64) == 0 && s + fill_ahead - 64 < n_fill) {
                    const int64_t at = s + fill_ahead - 64;
                    (void) file_src_.advise_pairs(sub_ranked.data() + at, std::min<int64_t>(64, n_fill - at));
                }
                const int32_t l = sub_ranked[(size_t) s].first;
                const int32_t e = sub_ranked[(size_t) s].second;
                const int32_t slot = st.xcache.admit(l, e);
                if (slot < 0) break;
                strata::core::BlobPart parts[3];
                const int np = file_src_.blob_parts(l, e, parts);
                bool ok = false;
                if (np > 0) {
                    ok = st.xcache.fill_slot_queued_parts(slot, parts, np, err);
                } else {
                    const uint8_t* bp = file_src_.blob_stable(l, e);
                    if (!bp) {
                        err = "strata_runtime: failed reading expert (" + std::to_string(l) + "," + std::to_string(e) + ")";
                        return false;
                    }
                    ok = st.xcache.fill_slot_queued(slot, bp, err, (int64_t) elay.blob_bytes(l));
                    if (ok) file_src_.note_async_read(bp, nullptr);
                }
                if (!ok) return false;
                const size_t idx = (size_t) l * (size_t) g_.n_expert + (size_t) e;
                if (host_res_[idx] == strata::core::kNotResident) {
                    ++st.resident_experts;
                    st.vram_resident_bytes += (uint64_t) elay.blob_bytes(l);
                }
                host_res_[idx] = slot;
            }
            if (prefetch_ahead.valid()) prefetch_ahead.get();
            if (!st.xcache.sync_queued(err)) return false;

            const int64_t sub_total_experts = (int64_t) (st.le - st.lb) * g_.n_expert;
            st.fully_resident = detail::is_stage_fully_resident(
                sub_total_experts, st.xcache.slots(), st.resident_experts);
            all_stages_fully_resident = all_stages_fully_resident && st.fully_resident;
            total_stage_resident_experts += st.resident_experts;
            total_vram_resident_bytes += st.vram_resident_bytes;
        }

        // Upload complete residency table to every GPU stage
        for (auto& st_ptr : stages_) {
            GpuStage& st = *st_ptr;
            const strata::core::OnDevice on_dev(st.device);
            if (cudaMalloc((void**) &st.d_res, host_res_.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(st.d_res, host_res_.data(), host_res_.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "strata_runtime: residency table upload failed on dev=" + std::to_string(st.device);
                (void) cudaGetLastError();
                return false;
            }
        }

        const int64_t stage_total_experts = (int64_t) (end_layer_ - first_layer_) * g_.n_expert;
        const bool fully_resident = all_stages_fully_resident &&
                                    stage_total_experts > 0 &&
                                    total_stage_resident_experts >= stage_total_experts;
        // Always scope unbuffered/mmap accounting to owned layers minus VRAM-resident bytes
        // (including single-GPU full-layer stages). Step 10b updates this with remote-held bytes too.
        file_src_.set_unbuffered_scope(first_layer_, end_layer_, total_vram_resident_bytes);

        struct ScopedPrefillRingOverride {
            explicit ScopedPrefillRingOverride(int32_t n) : active(n > 0) {
                if (active) strata::prefill::Prefill::set_ring_override(n);
            }
            ~ScopedPrefillRingOverride() {
                if (active) strata::prefill::Prefill::set_ring_override(0);
            }
            bool active = false;
        };

        int64_t total_live_slots = 0;
        for (const auto& st_ptr : stages_) {
            total_live_slots += st_ptr->xcache.slots();
        }
        const bool share_has_work = strata::prefill::share_rules::default_share_has_work(
            total_live_slots, stage_total_experts);
#if defined(STRATA_USE_HIP) || defined(STRATA_USE_SYCL) || defined(__HIPCC__)
        constexpr bool share_cuda_build = false;
#else
        constexpr bool share_cuda_build = true;
#endif
        const std::string split_share_env = detail::get_env_copy("STRATA_SPLIT_CPU_SHARE");
        const bool share_layout = strata::prefill::share_rules::default_share_layout(
            static_cast<int>(stages_.size()) - 1, stages_.size() > 1u,
            strata::prefill::share_rules::split_share_env_of(
                split_share_env.empty() ? nullptr : split_share_env.c_str()),
            share_cuda_build);
        const bool pf_always_borrow = (detail::get_env_copy("STRATA_PREFILL_ALWAYS_BORROW") == "1");
        const bool want_ssd_only = (cfg.resident_budget_gib == 0.0);

        detail::ExpertPoolPolicy pool_policy{};
        auto setup_pool_and_cpu_share = [&](bool any_stage_uses_borrow) {
            const bool no_borrow_resident =
                detail::is_effective_no_borrow_resident(fully_resident, any_stage_uses_borrow);
            pool_policy = detail::select_expert_pool_policy(no_borrow_resident, cfg.cpu_threads);
            pool_ = std::make_unique<strata::kernels::cpu::ExpertPool>(
                pool_policy.workers, pool_policy.pin, pool_policy.host_works);
            if (stages_.size() == 1u) {
                const GpuStage& st0 = *stages_[0];
                const double mean_blob_mb = (st0.xcache.slots() > 0)
                    ? (static_cast<double>(st0.xcache.bytes()) / static_cast<double>(st0.xcache.slots()) / 1e6)
                    : 0.0;
                strata::prefill::Prefill::set_card_expert_share(
                    st0.xcache.slots(), stage_total_experts, mean_blob_mb, /*link_gbps=*/0.0, pool_->workers());
            }
            strata::prefill::Prefill::arm_cpu_share(
                /*applies=*/(pool_ != nullptr),
                /*by_default=*/(pool_ != nullptr && share_layout && share_has_work));
        };

        // 10. Desktop-safe host RAM expert complement + unbuffered/unmapped file tier (+ Step 10b remotes)
        // For `!fully_resident`, this runs before Step 12/13 (Verifier PCIe share & Remote Experts need it).
        // For `fully_resident`, this is deferred until right after Step 13 so that if ANY fully-resident
        // stage falls back from `owned` prefill to `borrow`, we still pin its borrowed tail slots in RAM
        // and keep the multi-thread pinned ExpertPool (avoiding unpinned 1T restore stalls on decode step 0).
        auto setup_ram_complement_and_remotes = [&](bool any_stage_uses_borrow,
                                                    const std::vector<int32_t>& planned_borrow_first) -> bool {
        // Parse ACRD Expert Fabric config & optional dense tail packing BEFORE Host RAM pinning
        // so `STRATA_REMOTE_DENSE_FROM_TIER` can shape `ram_rank` with zero changes to `expert_source.cpp`.
        std::vector<AcrdRemoteConfig> remote_cfgs;
        if (!detail::parse_remote_configs_from_env(remote_cfgs, err)) {
            return false;
        }
        int32_t dense_from_tier = -1;
        if (!detail::parse_dense_from_tier_env(dense_from_tier, err)) {
            return false;
        }
        detail::ParallelLayersConfig parallel_cfg{};
        if (!detail::parse_parallel_layers_env(parallel_cfg, err)) {
            return false;
        }

        bool parallel_ep_active = false;
        std::vector<std::pair<int32_t, int32_t>> parallel_ram_rank;
        std::vector<detail::ParallelTierSpec> parallel_tiers;
        std::vector<uint64_t> parallel_layer_blob_bytes;
        bool dense_tail_active = false;
        detail::DenseTailPlan dense_tail_plan{};
        std::vector<std::unique_ptr<AcrdRemoteExperts>> probed_rems;
        std::vector<AcrdRemoteExperts::ProbedWorker> probed_workers;
        auto close_all_probed = [&]() {
            for (auto& r : probed_rems) {
                if (r) r->close();
            }
            probed_rems.clear();
            probed_workers.clear();
        };
        if (!fully_resident && parallel_cfg.mode != detail::ParallelLayersMode::Off &&
            !remote_cfgs.empty()) {
            probed_rems.reserve(remote_cfgs.size());
            probed_workers.reserve(remote_cfgs.size());
            parallel_tiers.reserve(remote_cfgs.size());
            for (size_t ti = 0; ti < remote_cfgs.size(); ++ti) {
                auto rem = std::make_unique<AcrdRemoteExperts>();
                AcrdRemoteExperts::ProbedWorker probe{};
                if (!rem->connect_probe(remote_cfgs[ti], first_layer_, end_layer_,
                                        (int32_t) g_.n_layers, (int32_t) g_.n_expert,
                                        (int32_t) g_.n_embd, (int32_t) g_.n_ff,
                                        probe, err)) {
                    rem->close();
                    close_all_probed();
                    return false;
                }
                detail::ParallelTierSpec ts{};
                ts.tier_idx = static_cast<int32_t>(ti);
                ts.budget_bytes = probe.budget_bytes;
                ts.layer_padded_bytes = probe.layer_padded_bytes;
                ts.layer_supported = probe.layer_supported;
                parallel_tiers.push_back(std::move(ts));
                probed_rems.push_back(std::move(rem));
                probed_workers.push_back(std::move(probe));
            }
            parallel_layer_blob_bytes.assign(static_cast<size_t>(g_.n_layers), 0ull);
            for (int32_t l = 0; l < (int32_t) g_.n_layers; ++l) {
                parallel_layer_blob_bytes[static_cast<size_t>(l)] = elay.blob_bytes(l);
            }
            if (!detail::build_parallel_ram_rank(
                    (int32_t) g_.n_layers, (int32_t) g_.n_expert, first_layer_, end_layer_,
                    host_res_, parallel_layer_blob_bytes, stage_ranked, parallel_tiers,
                    parallel_ram_rank, err)) {
                close_all_probed();
                return false;
            }
            parallel_ep_active = true;
        } else if (!fully_resident && dense_from_tier >= 0 &&
                   static_cast<int32_t>(remote_cfgs.size()) > dense_from_tier) {
            probed_rems.reserve(remote_cfgs.size());
            probed_workers.reserve(remote_cfgs.size());
            std::vector<detail::DenseTailTierSpec> tail_tiers;
            tail_tiers.reserve(remote_cfgs.size() - static_cast<size_t>(dense_from_tier));
            for (size_t ti = 0; ti < remote_cfgs.size(); ++ti) {
                auto rem = std::make_unique<AcrdRemoteExperts>();
                AcrdRemoteExperts::ProbedWorker probe{};
                if (!rem->connect_probe(remote_cfgs[ti], first_layer_, end_layer_,
                                        (int32_t) g_.n_layers, (int32_t) g_.n_expert,
                                        (int32_t) g_.n_embd, (int32_t) g_.n_ff,
                                        probe, err)) {
                    rem->close();
                    close_all_probed();
                    return false;
                }
                if (static_cast<int32_t>(ti) >= dense_from_tier) {
                    detail::DenseTailTierSpec ts{};
                    ts.tier_idx = static_cast<int32_t>(ti);
                    ts.budget_bytes = probe.budget_bytes;
                    ts.layer_supported = probe.layer_supported;
                    tail_tiers.push_back(std::move(ts));
                }
                probed_rems.push_back(std::move(rem));
                probed_workers.push_back(std::move(probe));
            }
            std::vector<uint64_t> layer_blob_bytes(static_cast<size_t>(g_.n_layers), 0ull);
            for (int32_t l = 0; l < (int32_t) g_.n_layers; ++l) {
                layer_blob_bytes[static_cast<size_t>(l)] = elay.blob_bytes(l);
            }
            if (!detail::build_dense_tail_plan(
                    (int32_t) g_.n_layers, (int32_t) g_.n_expert, first_layer_, end_layer_,
                    host_res_, layer_blob_bytes, stage_ranked, tail_tiers,
                    /*dense_all=*/(dense_from_tier == 0),
                    dense_tail_plan, err)) {
                close_all_probed();
                return false;
            }
            dense_tail_active = true;
            std::string per_tier_str;
            for (size_t idx = 0; idx < tail_tiers.size(); ++idx) {
                const int32_t t_id = tail_tiers[idx].tier_idx;
                size_t cnt = 0;
                for (int32_t l : dense_tail_plan.dense_tail_layers) {
                    if (dense_tail_plan.dense_tail_owner[static_cast<size_t>(l)] == t_id) {
                        ++cnt;
                    }
                }
                if (idx > 0) per_tier_str += ",";
                per_tier_str += "t" + std::to_string(t_id) + ":" + std::to_string(cnt) + "L";
            }
            std::fprintf(stderr,
                         "[accord-remote] dense_tail: from_tier=%d tail_layers=%zu (tail_bytes=%.2f GiB / budget=%.2f GiB) per_tier=[%s]\n",
                         dense_from_tier,
                         dense_tail_plan.dense_tail_layers.size(),
                         static_cast<double>(dense_tail_plan.tail_non_vram_bytes) / 1073741824.0,
                         static_cast<double>(dense_tail_plan.tail_budget_bytes) / 1073741824.0,
                         per_tier_str.c_str());
        }

#if defined(_WIN32)
        (void) SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
#endif
        const bool skip_ram_complement = detail::should_skip_ram_complement(
            want_ssd_only, fully_resident, any_stage_uses_borrow);
        const uint64_t headroom_b = (uint64_t) (std::max(cfg.ram_keep_gib > 0.0 ? cfg.ram_keep_gib : 8.0, 4.0) * 1073741824.0);
        const bool want_pin = [] {
            const char* e = std::getenv("STRATA_NO_PIN_COMPLEMENT");
            return e == nullptr || e[0] != '1';
        }();
        uint64_t clamped = 0;
        if (!skip_ram_complement) {
            uint64_t budget_b = 0;
            if (cfg.resident_budget_gib > 0.0) {
                budget_b = (uint64_t) (cfg.resident_budget_gib * 1073741824.0);
            } else {
                budget_b = strata::core::FileExpertSource::kResidentWhatFits;
            }
            strata::core::detail::HostMemory hm{};
            if (strata::core::detail::host_available_memory(hm)) {
                const uint64_t req = (budget_b == strata::core::FileExpertSource::kResidentWhatFits)
                                         ? hm.available
                                         : budget_b;
                const uint64_t phys_cap = strata::core::detail::clamp_resident_budget(
                    req, hm.available, UINT64_MAX, headroom_b);
                const uint64_t commit_hr = std::min<uint64_t>(headroom_b, 8ull << 30);
                clamped = strata::core::detail::clamp_resident_budget(
                    phys_cap, hm.available, hm.commit, commit_hr);
#if defined(_WIN32)
                if (detail::should_clamp_wddm_shared_segment(want_pin, stages_.size())) {
                    for (const auto& st_ptr : stages_) {
                        cudaDeviceProp prop{};
                        uint64_t seg_budget = 0, seg_usage = 0;
                        std::string seg_why;
                        if (cudaGetDeviceProperties(&prop, st_ptr->device) == cudaSuccess &&
                            strata::platform::gpu_shared_memory_budget(prop.luid, seg_budget, seg_usage, seg_why)) {
                            const uint64_t left = seg_budget > seg_usage ? seg_budget - seg_usage : 0;
                            clamped = strata::core::detail::clamp_budget_to_shared_segment(clamped, left, 2048ull << 20);
                        }
                        (void) cudaGetLastError();
                    }
                }
#endif
            }
        }

        {
            std::string ub_why;
            const bool ub = file_src_.set_unbuffered(skip_ram_complement ? 0 : clamped, ub_why, /*force=*/want_ssd_only);
            std::fprintf(stderr, "strata_runtime: file tier reads %s (%s)\n",
                         ub ? "unbuffered" : "through the file cache", ub_why.c_str());
#if defined(_WIN32)
            if (ub && !strata::core::env_flag_is_1(detail::get_env_copy("STRATA_KEEP_MAPPING").c_str())) {
                std::string dwhy;
                const bool dropped = file_src_.drop_mapping_verified(dwhy);
                std::fprintf(stderr, "strata_runtime: mapped expert view %s before RAM complement (%s)\n",
                             dropped ? "closed" : "kept open", dwhy.c_str());
            } else if (!skip_ram_complement && !ub && clamped >= (256ull << 20)) {
                std::string swhy;
                if (file_src_.begin_startup_unbuffered(swhy)) {
                    std::fprintf(stderr, "strata_runtime: RAM complement load reads unbuffered (%s)\n", swhy.c_str());
                }
            }
#endif
        }

        if (!skip_ram_complement && clamped >= (256ull << 20)) {
            std::vector<std::pair<int32_t, int32_t>> additional_and_foreign_pairs;
            // Secondary GPUs' VRAM-resident pairs (strictly disjoint from stages_[0])
            for (size_t si = 1; si < stages_.size(); ++si) {
                const GpuStage& st = *stages_[si];
                for (int32_t l = st.lb; l < st.le; ++l) {
                    const size_t base = (size_t) l * (size_t) g_.n_expert;
                    for (int32_t e = 0; e < (int32_t) g_.n_expert; ++e) {
                        if (host_res_[base + (size_t) e] >= 0) {
                            additional_and_foreign_pairs.emplace_back(l, e);
                        }
                    }
                }
            }
            // Foreign layers outside [first_layer_, end_layer_)
            if (!is_first_ || !is_last_) {
                for (int32_t l = 0; l < (int32_t) g_.n_layers; ++l) {
                    if (l >= first_layer_ && l < end_layer_) continue;
                    for (int32_t e = 0; e < (int32_t) g_.n_expert; ++e) {
                        additional_and_foreign_pairs.emplace_back(l, e);
                    }
                }
            }
            const strata::core::OnDevice on_dev0(stages_[0]->device);
            std::string pin_err;
            const uint64_t commit_hr = std::min<uint64_t>(headroom_b, 8ull << 30);
            const auto* ram_rank_ptr = parallel_ep_active
                                           ? &parallel_ram_rank
                                           : (dense_tail_active ? &dense_tail_plan.ram_rank : &stage_ranked);
            int64_t lend_from_slot = -1;
            if (additional_and_foreign_pairs.empty()) {
                if (!planned_borrow_first.empty() && planned_borrow_first[0] >= 1) {
                    lend_from_slot = planned_borrow_first[0];
                }
            } else {
                // Multi-GPU or partial PP stage: additional_and_foreign_pairs is non-empty, which
                // disables the single-GPU lend_from_slot path in pin_cache_complement; pass per-stage
                // lend regions (highest slot first) so borrowed tail slots keep RAM backups too.
                std::vector<std::vector<std::pair<int32_t, int32_t>>> stage_lends;
                for (size_t si = 0; si < stages_.size(); ++si) {
                    const int32_t bf = planned_borrow_first[si];
                    if (bf < 1) continue;
                    const GpuStage& st = *stages_[si];
                    std::vector<std::pair<int32_t, int32_t>> region;
                    for (int32_t l = st.lb; l < st.le; ++l) {
                        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(g_.n_expert);
                        for (int32_t e = 0; e < static_cast<int32_t>(g_.n_expert); ++e) {
                            if (host_res_[base + static_cast<size_t>(e)] >= bf) {
                                region.emplace_back(l, e);
                            }
                        }
                    }
                    std::sort(region.begin(), region.end(),
                              [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                                  const int32_t sa = host_res_[static_cast<size_t>(a.first) * static_cast<size_t>(g_.n_expert) + static_cast<size_t>(a.second)];
                                  const int32_t sb = host_res_[static_cast<size_t>(b.first) * static_cast<size_t>(g_.n_expert) + static_cast<size_t>(b.second)];
                                  return sa > sb;
                              });
                    if (!region.empty()) {
                        stage_lends.push_back(std::move(region));
                    }
                }
                if (!stage_lends.empty()) {
                    file_src_.stage_lend_regions(std::move(stage_lends));
                }
            }
            file_src_.budget_is_automatic(cfg.resident_budget_gib < 0.0);
            bool comp_ok = file_src_.pin_cache_complement(stages_[0]->xcache, pin_err, want_pin,
                                                          additional_and_foreign_pairs,
                                                          lend_from_slot, commit_hr, clamped,
                                                          ram_rank_ptr);
            if (!comp_ok && want_pin) {
                std::fprintf(stderr, "strata_runtime: note: page-locked RAM complement unavailable (%s); retrying pageable\n",
                             pin_err.c_str());
                pin_err.clear();
                comp_ok = file_src_.pin_cache_complement(stages_[0]->xcache, pin_err, /*pin=*/false,
                                                         additional_and_foreign_pairs,
                                                         lend_from_slot, commit_hr, clamped,
                                                         ram_rank_ptr);
            }
            if (!comp_ok) {
                std::fprintf(stderr, "strata_runtime: note: host expert complement skipped (%s); using file tier (%s)\n",
                             pin_err.c_str(), file_src_.unbuffered() ? "unbuffered" : "file cache");
            }
        }

        // Post-complement host-memory gate for default Prefill CPU share (matches upstream generate.cpp).
        if (pool_ != nullptr && share_layout && share_has_work) {
            strata::prefill::share_rules::ShareMemory sm{};
            strata::core::detail::HostMemory hm{};
            if (strata::core::detail::host_available_memory(hm)) {
                sm.avail_ram = hm.available;
                sm.avail_commit = (hm.commit == ~uint64_t{0})
                    ? strata::prefill::share_rules::kUnknown
                    : hm.commit;
            }
            sm.buffer_bytes = (uint64_t) (1024 + 8 * g_.n_expert) * (uint64_t) g_.n_embd * 4 + (256ull << 20);
            for (int32_t l = first_layer_; l < end_layer_; ++l) {
                const size_t base = static_cast<size_t>(l) * static_cast<size_t>(g_.n_expert);
                const uint64_t bb = static_cast<uint64_t>(elay.blob_bytes(l));
                for (int32_t e = 0; e < static_cast<int32_t>(g_.n_expert); ++e) {
                    if (host_res_[base + static_cast<size_t>(e)] < 0 &&
                        file_src_.resident_blob(l, e) == nullptr &&
                        !file_src_.transient(l, e)) {
                        sm.inplace_bytes += bb;
                    }
                }
            }
            const auto verdict = strata::prefill::share_rules::default_share_memory_verdict(sm);
            if (!verdict.arm) {
                strata::prefill::Prefill::disarm_default_cpu_share();
                const std::string ev = detail::get_env_copy("STRATA_PREFILL_CPU_SHARE");
                if (ev.empty()) {
                    std::fprintf(stderr,
                                 "strata_runtime: CPU prefill share not armed by default: %s "
                                 "(STRATA_PREFILL_CPU_SHARE=auto forces it)\n",
                                 verdict.why.c_str());
                } else if (ev != "0") {
                    std::fprintf(stderr,
                                 "strata_runtime: WARNING: STRATA_PREFILL_CPU_SHARE=%s is set, but %s\n",
                                 ev.c_str(), verdict.why.c_str());
                }
            }
        }

#if defined(_WIN32) || defined(__linux__)
        bool startup_kept = false;
#if defined(_WIN32)
        if (file_src_.startup_unbuffered()) {
            std::string ewhy;
            if (!file_src_.end_startup_unbuffered(ewhy)) {
                startup_kept = true;
                std::fprintf(stderr, "strata_runtime: startup unbuffered stays active (%s)\n", ewhy.c_str());
            }
        }
#endif
        if (!skip_ram_complement && !startup_kept) {
            std::string rwhy;
            const bool was_ub = file_src_.unbuffered();
            const bool now_ub = file_src_.recheck_unbuffered(rwhy);
            std::fprintf(stderr, "strata_runtime: file tier re-check -> %s%s (%s)\n",
                         now_ub ? "unbuffered" : "through the file cache",
                         now_ub == was_ub ? "" : " (changed)", rwhy.c_str());
        }
#if defined(_WIN32)
        if (remote_cfgs.empty() && file_src_.unbuffered() && !file_src_.is_unmapped() &&
            !strata::core::env_flag_is_1(detail::get_env_copy("STRATA_KEEP_MAPPING").c_str())) {
            std::string dwhy;
            const bool dropped = file_src_.drop_mapping_verified(dwhy);
            std::fprintf(stderr, "strata_runtime: mapped expert view %s (%s)\n",
                         dropped ? "closed" : "kept open", dwhy.c_str());
        }
#endif
#endif

        // 10b. Opt-in ACRD Expert Fabric remote tier(s) (ACCORD_REMOTE_EXPERTS / STRATA_REMOTE_EXPERTS unset -> byte-identical default path)
        {
            if (!fully_resident && !remote_cfgs.empty()) {
                std::vector<uint8_t> remote_claimed((size_t) g_.n_layers * (size_t) g_.n_expert, 0u);
                std::array<uint8_t, 32> shared_model_hash{};
                std::vector<std::unique_ptr<AcrdRemoteExperts>> prepared_rems;
                std::vector<AcrdRemoteExperts::PreparedOpen> prepared_plans;
                prepared_rems.reserve(remote_cfgs.size());
                prepared_plans.reserve(remote_cfgs.size());

                auto close_all_prepared = [&]() {
                    for (auto& r : prepared_rems) {
                        if (r) r->close();
                    }
                    prepared_rems.clear();
                    prepared_plans.clear();
                };

                // Phase A: sequential connect (or reuse HELLO-probed sessions) + deterministic disjoint expert selection.
                if (parallel_ep_active) {
                    const size_t total_cells = static_cast<size_t>(g_.n_layers) * static_cast<size_t>(g_.n_expert);
                    std::vector<uint8_t> actual_local_ram(total_cells, 0u);
                    if (file_src_.complement_ready()) {
                        for (int32_t l = first_layer_; l < end_layer_; ++l) {
                            const size_t base = static_cast<size_t>(l) * static_cast<size_t>(g_.n_expert);
                            for (int32_t e = 0; e < (int32_t) g_.n_expert; ++e) {
                                if (file_src_.has_resident(l, e)) {
                                    actual_local_ram[base + static_cast<size_t>(e)] = 1u;
                                }
                            }
                        }
                    }
                    detail::ParallelLayerPlan parallel_plan{};
                    if (!detail::build_parallel_layer_plan(
                            (int32_t) g_.n_layers, (int32_t) g_.n_expert, first_layer_, end_layer_,
                            host_res_, actual_local_ram, parallel_layer_blob_bytes, stage_ranked,
                            parallel_tiers, parallel_cfg, parallel_plan, err)) {
                        close_all_probed();
                        close_all_prepared();
                        return false;
                    }
                    std::fprintf(stderr, "%s\n", detail::format_parallel_layer_plan_log(parallel_plan).c_str());

                    for (size_t ti = 0; ti < probed_rems.size(); ++ti) {
                        detail::RemoteDensePolicy dpol{};
                        dpol.packing = detail::RemoteTierPacking::ParallelShare;
                        dpol.tier_idx = static_cast<int32_t>(ti);
                        dpol.parallel_plan = &parallel_plan;
                        AcrdRemoteExperts::PreparedOpen plan{};
                        if (!probed_rems[ti]->prepare_open_probed(
                                probed_workers[ti], first_layer_, end_layer_,
                                (int32_t) g_.n_layers, (int32_t) g_.n_expert,
                                (int32_t) g_.n_embd, (int32_t) g_.n_ff,
                                shards_, stage_ranked, host_res_, file_src_,
                                remote_claimed, plan, err, &shared_model_hash, &dpol)) {
                            close_all_probed();
                            close_all_prepared();
                            return false;
                        }
                        if (plan.active) {
                            prepared_rems.push_back(std::move(probed_rems[ti]));
                            prepared_plans.push_back(std::move(plan));
                        }
                    }
                    close_all_probed();
                } else if (dense_tail_active) {
                    for (size_t ti = 0; ti < probed_rems.size(); ++ti) {
                        detail::RemoteDensePolicy dpol{};
                        dpol.packing = (static_cast<int32_t>(ti) < dense_from_tier)
                                           ? detail::RemoteTierPacking::HybridNonTail
                                           : detail::RemoteTierPacking::DenseTail;
                        dpol.plan = &dense_tail_plan;
                        dpol.tier_idx = static_cast<int32_t>(ti);
                        AcrdRemoteExperts::PreparedOpen plan{};
                        if (!probed_rems[ti]->prepare_open_probed(
                                probed_workers[ti], first_layer_, end_layer_,
                                (int32_t) g_.n_layers, (int32_t) g_.n_expert,
                                (int32_t) g_.n_embd, (int32_t) g_.n_ff,
                                shards_, stage_ranked, host_res_, file_src_,
                                remote_claimed, plan, err, &shared_model_hash, &dpol)) {
                            close_all_probed();
                            close_all_prepared();
                            return false;
                        }
                        if (plan.active) {
                            prepared_rems.push_back(std::move(probed_rems[ti]));
                            prepared_plans.push_back(std::move(plan));
                        }
                    }
                    close_all_probed();
                } else {
                    for (const AcrdRemoteConfig& rcfg : remote_cfgs) {
                        auto rem = std::make_unique<AcrdRemoteExperts>();
                        AcrdRemoteExperts::PreparedOpen plan{};
                        if (!rem->prepare_open(rcfg, first_layer_, end_layer_,
                                               (int32_t) g_.n_layers, (int32_t) g_.n_expert,
                                               (int32_t) g_.n_embd, (int32_t) g_.n_ff,
                                               shards_, stage_ranked, host_res_, file_src_,
                                               remote_claimed, plan, err, &shared_model_hash)) {
                            rem->close();
                            close_all_prepared();
                            return false;
                        }
                        if (plan.active) {
                            prepared_rems.push_back(std::move(rem));
                            prepared_plans.push_back(std::move(plan));
                        }
                    }
                }

                // Phase B: assign + weight streaming (inline for <= 1 worker; parallel threads for >= 2).
                if (prepared_rems.size() == 1u) {
                    if (!prepared_rems[0]->finish_open(file_src_, prepared_plans[0], nullptr, err)) {
                        close_all_prepared();
                        return false;
                    }
                } else if (prepared_rems.size() >= 2u) {
                    const size_t n_prep = prepared_rems.size();
                    std::mutex copy_mu;
                    std::vector<uint8_t> worker_ok(n_prep, 0u);
                    std::vector<std::string> worker_errs(n_prep);
                    std::vector<std::thread> load_threads;
                    load_threads.reserve(n_prep);
                    struct LoadJoinGuard {
                        std::vector<std::thread>& ts;
                        ~LoadJoinGuard() {
                            for (auto& th : ts) {
                                if (th.joinable()) th.join();
                            }
                        }
                    } join_guard{load_threads};

                    try {
                        for (size_t i = 0; i < n_prep; ++i) {
                            load_threads.emplace_back([&, i]() {
                                try {
                                    worker_ok[i] = prepared_rems[i]->finish_open(
                                                       file_src_, prepared_plans[i], &copy_mu, worker_errs[i])
                                                       ? 1u
                                                       : 0u;
                                } catch (const std::exception& e) {
                                    worker_errs[i] = e.what();
                                    worker_ok[i] = 0u;
                                } catch (...) {
                                    worker_errs[i] = "AcrdRemoteExperts::finish_open: unknown exception";
                                    worker_ok[i] = 0u;
                                }
                            });
                        }
                    } catch (const std::exception& e) {
                        for (auto& th : load_threads) {
                            if (th.joinable()) th.join();
                        }
                        close_all_prepared();
                        err = std::string("strata_runtime: failed to spawn remote load thread: ") + e.what();
                        return false;
                    } catch (...) {
                        for (auto& th : load_threads) {
                            if (th.joinable()) th.join();
                        }
                        close_all_prepared();
                        err = "strata_runtime: unknown error spawning remote load thread";
                        return false;
                    }
                    for (auto& th : load_threads) {
                        if (th.joinable()) th.join();
                    }
                    for (size_t i = 0; i < n_prep; ++i) {
                        if (worker_ok[i] == 0u) {
                            err = worker_errs[i].empty()
                                      ? "AcrdRemoteExperts::finish_open failed"
                                      : worker_errs[i];
                            close_all_prepared();
                            return false;
                        }
                    }
                }

                for (auto& rem : prepared_rems) {
                    if (rem && rem->active()) {
                        rem->set_reload_mutex(&remote_reload_mu_);
                        acrd_remotes_.push_back(std::move(rem));
                    }
                }
            }
            // Include `vram_bytes + remote_bytes` in unbuffered scope and re-check so
            // small remaining cold disk tails keep OS file cache / mmap.
            if (!acrd_remotes_.empty()) {
                uint64_t total_remote_bytes = 0;
                for (const auto& rem : acrd_remotes_) {
                    if (rem && rem->active()) {
                        total_remote_bytes = detail::sum_off_disk_expert_bytes(
                            total_remote_bytes, rem->stats().assigned_raw_bytes);
                    }
                }
                if (total_remote_bytes > 0) {
                    const uint64_t off_disk_bytes = detail::sum_off_disk_expert_bytes(
                        total_vram_resident_bytes, total_remote_bytes);
                    file_src_.set_unbuffered_scope(first_layer_, end_layer_, off_disk_bytes);
                    if (!want_ssd_only) {
                        std::string rwhy;
                        const bool was_ub = file_src_.unbuffered();
                        const bool now_ub = file_src_.recheck_unbuffered(rwhy);
                        std::fprintf(stderr, "strata_runtime: file tier re-check (post-remote %.2f GiB) -> %s%s (%s)\n",
                                     static_cast<double>(total_remote_bytes) / 1073741824.0,
                                     now_ub ? "unbuffered" : "through the file cache",
                                     now_ub == was_ub ? "" : " (changed)", rwhy.c_str());
                    }
                }
            }
#if defined(_WIN32)
            if (!remote_cfgs.empty() && file_src_.unbuffered() && !file_src_.is_unmapped() &&
                !strata::core::env_flag_is_1(detail::get_env_copy("STRATA_KEEP_MAPPING").c_str())) {
                std::string dwhy;
                const bool dropped = file_src_.drop_mapping_verified(dwhy);
                std::fprintf(stderr, "strata_runtime: mapped expert view %s (%s)\n",
                             dropped ? "closed" : "kept open", dwhy.c_str());
            }
#endif
        }
        {
            if (!detail::parse_remote_turn_swap_config_from_env(turn_swap_cfg_, err)) {
                return false;
            }
            const bool has_active_remote = !acrd_remotes_.empty();
            remote_turn_swap_enabled_ =
                (turn_swap_cfg_.budget > 0 && has_active_remote && file_src_.complement_ready());
            ram_adapt_file_cap_ = detail::resolve_ram_adapt_file_cap(
                detail::get_env_copy("STRATA_RAM_ADAPT"),
                turn_swap_cfg_.budget,
                has_active_remote);
            if (remote_turn_swap_enabled_) {
                const size_t total_cells = (size_t) g_.n_layers * (size_t) g_.n_expert;
                if (ema_heat_.size() != total_cells) {
                    ema_heat_.assign(total_cells, 0.0f);
                }
                if (ema_turn_heat_.size() != total_cells) {
                    ema_turn_heat_.assign(total_cells, 0.0f);
                }
            }
        }
        return true;
        };

        if (!fully_resident) {
            // Create CPU ExpertPool and arm Prefill CPU share BEFORE Prefill::bytes_needed sizes
            // the prefill borrow region and RAM complement lend backup (matches upstream generate.cpp).
            setup_pool_and_cpu_share(/*any_stage_uses_borrow=*/true);

            // Pre-plan prefill chunk and per-stage VRAM borrow slot boundaries so pin_cache_complement
            // can retain RAM backups of borrowed tail slots (avoiding 2x NVMe reads on prefill + return).
            // In mixed multi-GPU splits where one sub-stage is fully_resident, pre-check whether it will
            // fit an owned prefill arena after Step 12 late allocs; if not, include its borrow tail too.
            pf_chunk_ = std::clamp<int32_t>(cfg.max_chunk, 256, 8192);
            if (stages_.size() > 1u && has_df2_) {
                pf_chunk_ = std::min<int32_t>(pf_chunk_, 2048);
            }
            std::vector<uint8_t> preplan_owned(stages_.size(), 0u);
            for (size_t si = 0; si < stages_.size(); ++si) {
                const GpuStage& st = *stages_[si];
                if (!st.xcache.valid()) continue;
                const strata::core::OnDevice on_dev(st.device);
                if (st.fully_resident && !pf_always_borrow && !kv_grow_cfg_.enabled) {
                    size_t free_b = 0, total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                        (void) cudaGetLastError();
                        free_b = 0;
                    }
                    const bool stage_owns_out = st.is_last || (head_output_ && si + 1 == stages_.size());
                    const uint64_t late_b = static_cast<uint64_t>(detail::compute_post_bind_late_alloc_bytes(
                        stage_owns_out, has_df2_, stages_.size(), head_output_ && si + 1 == stages_.size()));
                    const uint64_t reserve_b = late_b + detail::compute_owned_prefill_vram_reserve_bytes(
                        st.margin_mib, has_df2_, has_tap_export_, head_output_, stages_.size(), st.tap_count);
                    ScopedPrefillRingOverride ring_guard(16);
                    const detail::StagePrefillPlan p = detail::plan_stage_prefill_mode(
                        /*fully_resident=*/true, /*always_borrow=*/false, /*kv_grow_enabled=*/false,
                        pf_chunk_, static_cast<uint64_t>(free_b), reserve_b,
                        [&](int32_t c) -> uint64_t {
                            return strata::prefill::Prefill::bytes_needed_owned(g_, st.ss, c, /*src=*/true);
                        });
                    if (p.use_owned) {
                        preplan_owned[si] = 1u;
                        pf_chunk_ = std::min<int32_t>(pf_chunk_, p.chunk);
                        continue;
                    }
                }
                const uint64_t cap_b = static_cast<uint64_t>(st.xcache.bytes() * 3 / 4);
                pf_chunk_ = detail::fit_prefill_chunk_256(pf_chunk_, cap_b, [&](int32_t c) -> uint64_t {
                    return strata::prefill::Prefill::bytes_needed(g_, st.ss, c, /*src=*/true);
                });
            }
            std::vector<int32_t> planned_borrow_first(stages_.size(), -1);
            for (size_t si = 0; si < stages_.size(); ++si) {
                const GpuStage& st = *stages_[si];
                if (!st.xcache.valid() || st.xcache.slots() < 4) continue;
                if (preplan_owned[si]) continue;
                const strata::core::OnDevice on_dev(st.device);
                const uint64_t bb = strata::prefill::Prefill::bytes_needed(g_, st.ss, pf_chunk_, /*src=*/true);
                if (bb > 0 && bb < static_cast<uint64_t>(st.xcache.bytes())) {
                    for (int32_t s = static_cast<int32_t>(st.xcache.slots()) - 1; s >= 1; --s) {
                        const uint64_t span = static_cast<uint64_t>(st.xcache.bytes() - st.xcache.bytes_of(s));
                        if (span >= bb) {
                            planned_borrow_first[si] = s;
                            break;
                        }
                    }
                }
            }
            if (!setup_ram_complement_and_remotes(/*any_stage_uses_borrow=*/true, planned_borrow_first)) {
                return false;
            }
        }

        // 11. ExpertDispatch & Adaptive VRAM ExpertCache streams (CPU ExpertPool created before Step 10 for !fully_resident, or right after Step 13 for fully_resident)
        dispatch_.pool = pool_.get();
        dispatch_.src  = &file_src_;
        dispatch_.n_expert = g_.n_expert;
        dispatch_.host_res = host_res_.data();
        dispatch_.cache = &stages_[0]->xcache;
        dispatch_.cache_base = stages_[0]->xcache.valid() ? stages_[0]->xcache.device_slot(0) : nullptr;
        dispatch_.cache_blob = (int64_t) elay.max_blob;
        dispatch_.cache_slot_off = stages_[0]->xcache.valid() ? stages_[0]->xcache.slot_offsets() : nullptr;
        dispatch_.split_rows = true;
        dispatch_.remote_count = 0;
        for (int r = 0; r < 3; ++r) dispatch_.remote[r] = nullptr;
        for (const auto& rem : acrd_remotes_) {
            if (rem && rem->active() && dispatch_.remote_count < 3) {
                dispatch_.remote[dispatch_.remote_count++] = rem.get();
            }
        }

        {
            int64_t live_slots = 0;
            for (const auto& st_ptr : stages_) {
                live_slots += st_ptr->xcache.slots();
            }
            detail::AdaptEnvInputs aenv{};
            aenv.env_every      = detail::get_env_copy("STRATA_ADAPT_EVERY");
            aenv.env_swaps      = detail::get_env_copy("STRATA_ADAPT_SWAPS");
            aenv.env_decay      = detail::get_env_copy("STRATA_ADAPT_DECAY");
            aenv.env_mid        = detail::get_env_copy("STRATA_ADAPT_MID");
            aenv.env_lag        = detail::get_env_copy("STRATA_ADAPT_LAG");
            aenv.env_nowait     = detail::get_env_copy("STRATA_ADAPT_NOWAIT");
            aenv.env_sync       = detail::get_env_copy("STRATA_ADAPT_SYNC");
            aenv.env_evict_sync = detail::get_env_copy("STRATA_ADAPT_EVICT_SYNC");
            const detail::AdaptScheduleConfig acfg = detail::resolve_adapt_schedule(
                live_slots, stage_total_experts, aenv);
            adapt_every_       = acfg.every;
            adapt_swaps_       = acfg.swaps;
            adapt_decay_       = acfg.decay;
            adapt_lag_         = acfg.lag;
            adapt_nowait_      = acfg.nowait;
            adapt_sync_        = acfg.sync_mode;
            adapt_mid_applied_ = acfg.mid_coverage_applied;
            dma_batch_mode_    = strata::core::dma_batch_mode();
            if (adapt_mid_applied_) {
                std::fprintf(stderr,
                             "strata_runtime: mid-coverage expert cache (%lld of %lld slots, %.1f%%): "
                             "adaptive defaults every=%d swaps=%d decay=%.2f\n",
                             (long long) live_slots, (long long) stage_total_experts,
                             100.0 * acfg.coverage, adapt_every_, adapt_swaps_, adapt_decay_);
            }
            adapt_any_enabled_ = false;
            if (adapt_every_ > 0 && adapt_swaps_ > 0 && file_src_.complement_ready() && !fully_resident) {
                std::string ex_err;
                bool ex_ok = file_src_.reserve_exchanges(adapt_swaps_, ex_err);
                if (!ex_ok && adapt_swaps_ > 48) {
                    const int32_t fallback_swaps = 48;
                    std::fprintf(stderr,
                                 "strata_runtime: note: adapt exchange reserve(%d) failed (%s); retrying %d\n",
                                 adapt_swaps_, ex_err.c_str(), fallback_swaps);
                    ex_err.clear();
                    if (file_src_.reserve_exchanges(fallback_swaps, ex_err)) {
                        adapt_swaps_ = fallback_swaps;
                        ex_ok = true;
                    }
                }
                if (!ex_ok) {
                    std::fprintf(stderr, "strata_runtime: note: adapt exchange buffers unavailable (%s); adaptive swaps disabled\n",
                                 ex_err.c_str());
                } else {
                    for (auto& st_ptr : stages_) {
                        GpuStage& st = *st_ptr;
                        if (st.fully_resident || st.xcache.slots() <= 0) continue;
                        const strata::core::OnDevice on_dev(st.device);
                        if (cudaStreamCreateWithFlags(&st.adapt_stream, cudaStreamNonBlocking) == cudaSuccess) {
                            if (cudaEventCreateWithFlags(&st.adapt_ev, cudaEventDisableTiming) == cudaSuccess) {
                                adapt_any_enabled_ = true;
                            } else {
                                (void) cudaGetLastError();
                                cudaStreamDestroy(st.adapt_stream);
                                st.adapt_stream = nullptr;
                                st.adapt_ev = nullptr;
                            }
                        } else {
                            (void) cudaGetLastError();
                            st.adapt_stream = nullptr;
                        }
                    }
                    if (adapt_any_enabled_) {
                        dispatch_.usage.assign((size_t) g_.n_layers * (size_t) g_.n_expert, 0.0f);
                        adapt_heat_.assign((size_t) g_.n_layers * (size_t) g_.n_expert, 0.0);
                        dispatch_.evict_sync = acfg.evict_sync;
                        if (dispatch_.evict_sync) {
                            res_pairs_ = alloc_res_patch_pairs(kResPatchCap, devices_);
                        }
                    }
                }
            }
        }
        if (remote_turn_swap_enabled_ && dispatch_.usage.empty()) {
            dispatch_.usage.assign((size_t) g_.n_layers * (size_t) g_.n_expert, 0.0f);
        }

        // Dynamic OOM verify window cap + SuffixDrafter + DraftPolicy setup
        win_cap_ = max_window_;
        {
            detail::SpecEnvInputs senv{};
            senv.env_suffix_draft       = detail::get_env_copy("STRATA_SUFFIX_DRAFT");
            senv.env_spec_cost          = detail::get_env_copy("STRATA_SPEC_COST");
            senv.env_spec_cost_table    = detail::get_env_copy("STRATA_SPEC_COST_TABLE");
            senv.env_spec_min_p         = detail::get_env_copy("STRATA_SPEC_MIN_P");
            senv.env_lookup_chain       = detail::get_env_copy("STRATA_LOOKUP_CHAIN");
            senv.env_lookup_chain_min   = detail::get_env_copy("STRATA_LOOKUP_CHAIN_MIN");
            senv.env_lookup_chain_fixed =
                strata::core::env_flag_is_1(detail::get_env_copy("STRATA_LOOKUP_CHAIN_FIXED").c_str());
            senv.env_df2_skip_min       = detail::get_env_copy("STRATA_DF2_LOOKUP_SKIP");
            senv.env_shadow_skip_min    = detail::get_env_copy("STRATA_DF2_SHADOW_SKIP");
            spec_cfg_ = detail::resolve_spec_decode_config(senv, /*mtp_active=*/has_mtp_);
        }
        if (spec_cfg_.suffix_enabled()) {
            sfx_tracker_.init(std::max<int32_t>(1, spec_cfg_.suffix_draft),
                              static_cast<size_t>(max_context_) + 4096u);
        }
        init_draft_policy();
        if (spec_cfg_.spec_cost && has_mtp_ && mtp_) {
            mtp_->set_chain_rule([this](int idx, float pj) -> bool {
                if (!policy_) return true;
                const bool k = policy_->keep_draft(mtp_chain_st_, idx, pj, mtp_chain_s_cap_);
                mtp_chain_rows_ = mtp_chain_st_.best_rows;
                return k;
            });
        }

        // 12. Verifier chain (with external + internal portable hand-offs, PCIe GPU offload share & DFlash2 taps)
        const size_t handoff_elems = detail::verifier_handoff_elems(max_window_, (int32_t) g_.hc, (int32_t) g_.n_embd);
        if (!is_first_) {
            const strata::core::OnDevice on_dev(device_);
            if (!alloc_mapped_floats(handoff_elems, &hand_in_host_, &hand_in_dev_, err, "verifier hand_in")) {
                return false;
            }
        }
        if (!is_last_) {
            const strata::core::OnDevice on_dev(tail_device_);
            if (!alloc_mapped_floats(handoff_elems, &hand_out_host_, &hand_out_dev_, err, "verifier hand_out")) {
                return false;
            }
        }
        if (stages_.size() >= 2) {
            const size_t n_links = stages_.size() - 1;
            internal_hand_host_.assign(n_links, nullptr);
            internal_hand_dev_.assign(n_links, nullptr);
            const strata::core::OnDevice on_dev(device_);
            for (size_t i = 0; i < n_links; ++i) {
                if (!alloc_mapped_floats(handoff_elems, &internal_hand_host_[i], &internal_hand_dev_[i],
                                         err, "verifier internal handoff")) {
                    return false;
                }
            }
        }

        bool any_remote_experts = false;
        for (const auto& rem : acrd_remotes_) {
            if (rem && rem->active()) {
                any_remote_experts = true;
                break;
            }
        }

        int default_pcie_num = 0;
        bool pcie_fast_link_active = false;
        if (file_src_.complement_pinned()) {
            const bool single_stage = (stages_.size() == 1u) && is_first_ && is_last_;
            const double probe_gbps = (single_stage && !stages_[0]->fully_resident)
                ? early_pcie_probe_gbps
                : -1.0;
            const double pcie_frac = detail::resolve_startup_pcie_frac(
                env_pcie_frac, env_pcie_fast, stages_.size(), is_first_, is_last_,
                early_discrete_gpu, early_defaults_026, probe_gbps, &pcie_fast_link_active,
                any_remote_experts);
            const bool fast_link_requested = single_stage &&
                detail::trim_spec_env(env_pcie_frac).empty() &&
                strata::pcie_fast_link_on(early_discrete_gpu, early_defaults_026,
                                          detail::trim_spec_env(env_pcie_fast).c_str());
            if (pcie_fast_link_active) {
                std::fprintf(stderr,
                             "strata_runtime: PCIe probe: %.1f GB/s host->device -> pcie_frac %.2f "
                             "(STRATA_PCIE_FAST_LINK=1, link >= %.0f GB/s)\n",
                             probe_gbps, pcie_frac, strata::kPcieFastLinkMinGbps);
            } else if (any_remote_experts && fast_link_requested) {
                std::fprintf(stderr,
                             "strata_runtime: STRATA_PCIE_FAST_LINK=1 suppressed with active remote experts "
                             "-> keeping pcie_frac %.2f (set STRATA_PCIE_FRAC to override)\n",
                             pcie_frac);
            } else if (probe_gbps > 0.0) {
                std::fprintf(stderr,
                             "strata_runtime: PCIe probe: %.1f GB/s host->device (< %.0f GB/s) -> pcie_frac %.2f\n",
                             probe_gbps, strata::kPcieFastLinkMinGbps, pcie_frac);
            }
            default_pcie_num = std::clamp((int) (pcie_frac * 256.0 + 0.5), 0, 256);
        }

        single_dispatch_.base = &dispatch_;
        single_dispatch_.ver = &stages_[0]->ver;
        single_dispatch_.n_embd = g_.n_embd;
        single_dispatch_.max_window = max_window_;

        split_dispatch_.base = &dispatch_;
        split_dispatch_.n_stages = static_cast<int>(stages_.size());
        split_dispatch_.n_embd = g_.n_embd;
        split_dispatch_.max_window = max_window_;
        split_dispatch_.stage_end.resize(stages_.size());
        split_dispatch_.ver.resize(stages_.size(), nullptr);
        split_dispatch_.plan.resize(stages_.size(), nullptr);
        split_dispatch_.cache.resize(stages_.size(), nullptr);
        split_dispatch_.cache_base.resize(stages_.size(), nullptr);
        split_dispatch_.cache_slot_off.resize(stages_.size(), nullptr);
        split_dispatch_.pcie_num.resize(stages_.size(), 0);

        for (size_t si = 0; si < stages_.size(); ++si) {
            GpuStage& st = *stages_[si];
            const strata::core::OnDevice on_dev(st.device);
            const float* hin = (si == 0)
                ? (is_first_ ? nullptr : hand_in_dev_)
                : internal_hand_dev_[si - 1];
            float* hout = (si + 1 == stages_.size())
                ? (is_last_ ? nullptr : hand_out_dev_)
                : internal_hand_dev_[si];

            st.ver.set_stage(st.lb, st.le, hin, hout);
            if (max_window_ > strata::kernels::kVerifyNarrowT) {
                st.ver.set_handoff_rows(max_window_);
            }
            st.pcie_num = st.fully_resident ? 0 : default_pcie_num;
            st.ver.set_no_pcie_share(st.pcie_num == 0);
            if (!pcie_fast_link_active &&
                detail::should_enable_pcie_balance(
                    stages_.size(), st.pcie_num,
                    detail::get_env_copy("STRATA_PCIE_BALANCE"),
                    env_pcie_frac)) {
                st.ver.set_pcie_balance(&dispatch_.pcie_model);
            }
#if defined(STRATA_HAVE_DFLASH2)
            if (has_df2_) {
                st.ver.set_taps(df2_.tap_layers(), df2_block_input_);
            } else if (has_tap_export_) {
                st.ver.set_taps(export_tap_layers_, export_tap_block_input_);
            }
#endif
            strata::core::VerifyHits vh;
            vh.d_res      = st.d_res;
            vh.h_res      = host_res_.data();
            vh.cache_base = st.xcache.device_slot(0);
            vh.slot_off   = st.xcache.slot_offsets();
            vh.n_slots    = st.xcache.slots();
            vh.blob       = (int64_t) elay.max_blob;
            const strata::core::NativeHead* head_ptr =
                (st.is_last && native_head_.loaded()) ? &native_head_ : nullptr;
            if (any_remote_experts) {
                st.ver.set_publish_weights(true);
            }
            if (!st.ver.init(st.wt, g_ver_, st.ss, vh, head_ptr, max_window_, err)) {
                err = "dev=" + std::to_string(st.device) + " [" + std::to_string(st.lb) + ".." +
                      std::to_string(st.le) + "): " + err;
                return false;
            }
            split_dispatch_.stage_end[si]      = st.le;
            split_dispatch_.ver[si]            = &st.ver;
            split_dispatch_.plan[si]           = st.ver.plan_sink();
            split_dispatch_.cache[si]          = &st.xcache;
            split_dispatch_.cache_base[si]     = st.xcache.valid() ? st.xcache.device_slot(0) : nullptr;
            split_dispatch_.cache_slot_off[si] = st.xcache.valid() ? st.xcache.slot_offsets() : nullptr;
            split_dispatch_.pcie_num[si]       = st.pcie_num;
        }
        for (size_t si = 0; si + 1 < stages_.size(); ++si) {
            stages_[si]->ver.set_next(&stages_[si + 1]->ver, &split_dispatch_);
        }
        strata::core::Verifier::set_commit_async(true);
        dispatch_.plan = stages_[0]->ver.plan_sink();
        dispatch_.pcie_num = stages_[0]->pcie_num;
        if (dispatch_.evict_sync) {
            stages_[0]->ver.set_pre_launch([this](cudaStream_t /*cs*/, std::string& e) -> bool {
                if (!dispatch_.res_dirty) return true;
                const int64_t n = detail::pack_res_patch_pairs(
                    dispatch_.res_dirty_idx, host_res_, res_pairs_, kResPatchCap);
                cudaError_t r = cudaSuccess;
                if (n >= 0) {
                    if (n > 0) {
                        for (auto& st_ptr : stages_) {
                            const strata::core::OnDevice on_dev(st_ptr->device);
                            strata::kernels::res_patch(st_ptr->d_res, res_pairs_, static_cast<int>(n), st_ptr->ver.stream());
                            r = cudaGetLastError();
                            if (r != cudaSuccess) break;
                        }
                    }
                } else {
                    if (!upload_all_d_res(e)) return false;
                }
                if (r != cudaSuccess) {
                    e = std::string("strata_runtime: residency table patch failed: ") + cudaGetErrorString(r);
                    return false;
                }
                dispatch_.res_dirty = false;
                dispatch_.res_dirty_idx.clear();
                return true;
            });
        }

        if (owns_out) {
            const strata::core::OnDevice on_tail(tail_device_);
            const size_t hbytes = (size_t) max_window_ * (size_t) kMaxPenaltyHist * sizeof(int32_t);
            if (cudaMalloc((void**) &hist_dev_, hbytes) != cudaSuccess) {
                err = "strata_runtime: penalty history buffer allocation failed";
                (void) cudaGetLastError();
                return false;
            }
            hist_host_.assign((size_t) max_window_ * (size_t) kMaxPenaltyHist, -1);
            if (head_output_) {
                const size_t ho_r_bytes = (size_t) max_window_ * (size_t) g_.hc * (size_t) g_.n_embd * sizeof(float);
                const size_t ho_m_bytes = (size_t) max_window_ * (size_t) g_.n_embd * sizeof(float);
                const size_t ho_lo_bytes = (size_t) max_window_ * (size_t) g_.hc_lr * sizeof(float);
                const size_t ho_rs_bytes = (size_t) max_window_ * (size_t) g_.hc * sizeof(float);
                const size_t ho_xq_bytes = strata::kernels::native_q8_1_bytes((int) g_.n_embd, max_window_);
                const size_t ho_xil_bytes = strata::kernels::native_q8_1_il_bytes((int) g_.n_embd, std::max(4, max_window_));
                const size_t ho_lg_bytes = (size_t) max_window_ * (size_t) g_.n_vocab * sizeof(float);
                const size_t ho_arg_bytes = static_cast<size_t>(strata::kernels::argmax_rows_scratch_bytes(max_window_));
                void* out_h = nullptr;
                void* out_d = nullptr;
                const bool ok_alloc =
                    cudaMalloc((void**) &ho_R_dev_, ho_r_bytes) == cudaSuccess &&
                    cudaMalloc((void**) &ho_xn_dev_, ho_r_bytes) == cudaSuccess &&
                    cudaMalloc((void**) &ho_mixed_dev_, ho_m_bytes) == cudaSuccess &&
                    cudaMalloc((void**) &ho_lo_dev_, ho_lo_bytes) == cudaSuccess &&
                    cudaMalloc((void**) &ho_rs_dev_, ho_rs_bytes) == cudaSuccess &&
                    cudaMalloc((void**) &ho_xq_dev_, ho_xq_bytes) == cudaSuccess &&
                    cudaMalloc((void**) &ho_xil_dev_, ho_xil_bytes) == cudaSuccess &&
                    cudaMalloc((void**) &ho_logits_dev_, ho_lg_bytes) == cudaSuccess &&
                    (ho_arg_bytes == 0 || (cudaMalloc(&ho_arg_scratch_dev_, ho_arg_bytes) == cudaSuccess &&
                                           cudaMemset(ho_arg_scratch_dev_, 0, ho_arg_bytes) == cudaSuccess)) &&
                    cudaHostAlloc(&out_h, (size_t) max_window_ * sizeof(int32_t),
                                  cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    cudaHostGetDevicePointer(&out_d, out_h, 0) == cudaSuccess;
                if (!ok_alloc) {
                    if (out_h) cudaFreeHost(out_h);
                    err = "strata_runtime: HeadOutput GPU buffer allocation failed";
                    (void) cudaGetLastError();
                    return false;
                }
                std::memset(out_h, 0, (size_t) max_window_ * sizeof(int32_t));
                ho_out_host_ = static_cast<int32_t*>(out_h);
                ho_out_dev_ = static_cast<int32_t*>(out_d);
            }
            if (has_mtp_ && mtp_) {
                mtp_->set_window_R(head_output_ ? ho_R_dev_ : stages_.back()->ver.final_R_all());
            }
        }

        // 13. Prefill (common chunk size across all stages; fully-resident stages prefer non-borrowing
        // owned arenas in free VRAM headroom, while partial-resident stages borrow tail ExpertCache slots!)
        std::vector<strata::core::IRemoteExpertTier*> pf_remotes;
        for (const auto& rem : acrd_remotes_) {
            if (rem && rem->active() && rem->supports_remote_prefill()) {
                pf_remotes.push_back(rem.get());
            }
        }

        pf_chunk_ = std::clamp<int32_t>(cfg.max_chunk, 256, 8192);
        if (stages_.size() > 1 && has_df2_) {
            pf_chunk_ = std::min<int32_t>(pf_chunk_, 2048);
        }
        std::vector<detail::StagePrefillPlan> pf_plans(stages_.size());
        for (size_t si = 0; si < stages_.size(); ++si) {
            const GpuStage& st = *stages_[si];
            const strata::core::OnDevice on_dev(st.device);
            if (st.fully_resident && !pf_always_borrow && !kv_grow_cfg_.enabled) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    (void) cudaGetLastError();
                    free_b = 0;
                }
                const uint64_t reserve_b = detail::compute_owned_prefill_vram_reserve_bytes(
                    st.margin_mib, has_df2_, has_tap_export_, head_output_, stages_.size(), st.tap_count);
                ScopedPrefillRingOverride ring_guard(16);
                uint64_t owned_256_b = 0;
                pf_plans[si] = detail::plan_stage_prefill_mode(
                    /*fully_resident=*/true, /*always_borrow=*/false, /*kv_grow_enabled=*/false,
                    pf_chunk_, static_cast<uint64_t>(free_b), reserve_b,
                    [&](int32_t c) -> uint64_t {
                        const uint64_t need = strata::prefill::Prefill::bytes_needed_owned(g_, st.ss, c, /*src=*/true);
                        if (c == 256) owned_256_b = need;
                        return need;
                    });
                if (pf_plans[si].use_owned) {
                    pf_chunk_ = std::min<int32_t>(pf_chunk_, pf_plans[si].chunk);
                    continue;
                }
                if (owned_256_b == 0) {
                    owned_256_b = strata::prefill::Prefill::bytes_needed_owned(g_, st.ss, 256, /*src=*/true);
                }
                std::fprintf(stderr,
                             "strata_runtime: note: dev=%d fully_resident owned prefill needs %llu MiB (chunk=256) > "
                             "spare %llu MiB (free=%llu MiB, reserve=%llu MiB); falling back to borrow with RAM lend backup\n",
                             st.device,
                             static_cast<unsigned long long>((owned_256_b + 1048575ull) >> 20),
                             static_cast<unsigned long long>((free_b > reserve_b ? (free_b - reserve_b) : 0ull) >> 20),
                             static_cast<unsigned long long>(free_b >> 20),
                             static_cast<unsigned long long>(reserve_b >> 20));
            }
            if (!st.xcache.valid()) continue;
            const uint64_t cap_b = static_cast<uint64_t>(st.xcache.bytes() * 3 / 4);
            pf_chunk_ = detail::fit_prefill_chunk_256(pf_chunk_, cap_b, [&](int32_t c) -> uint64_t {
                return strata::prefill::Prefill::bytes_needed(g_, st.ss, c, /*src=*/true);
            });
        }

        bool all_pf_ready = true;
        for (size_t si = 0; si < stages_.size(); ++si) {
            GpuStage& st = *stages_[si];
            const strata::core::OnDevice on_dev(st.device);
            st.prefill.set_stage(st.lb, st.le, nullptr);
            st.prefill.set_cpu_pool(pool_.get());
            st.prefill.set_remote_tiers(pf_remotes);
            const bool need_ext = (!st.is_first || !st.is_last);

            if (pf_plans[si].use_owned) {
                if (need_ext) st.prefill.set_external_handoff(nullptr, nullptr);
                std::string pf_err;
                bool owned_ok = false;
                {
                    ScopedPrefillRingOverride ring_guard(pf_plans[si].ring_override);
                    owned_ok = st.prefill.init(st.wt, g_, st.ss, &file_src_,
                                               st.xcache.valid() ? &st.xcache : nullptr,
                                               host_res_.data(), pf_chunk_, st.ver.stream(), pf_err);
                }
                if (need_ext) st.prefill.clear_external_handoff();
                if (owned_ok) {
                    st.prefill_uses_borrow = false;
                    st.prefill_ready = true;
                    all_pf_ready = all_pf_ready && st.prefill_ready;
                    continue;
                }
                st.prefill.reset();
                (void) cudaGetLastError();
                std::fprintf(stderr,
                             "strata_runtime: note: non-borrowing owned prefill init failed on dev=%d (%s); "
                             "falling back to borrow\n",
                             st.device, pf_err.c_str());
                if (st.xcache.valid() && stages_.size() == 1u) {
                    const uint64_t cap_b = static_cast<uint64_t>(st.xcache.bytes() * 3 / 4);
                    pf_chunk_ = detail::fit_prefill_chunk_256(pf_chunk_, cap_b, [&](int32_t c) -> uint64_t {
                        return strata::prefill::Prefill::bytes_needed(g_, st.ss, c, /*src=*/true);
                    });
                }
            }

            const uint64_t bb = strata::prefill::Prefill::bytes_needed(g_, st.ss, pf_chunk_, /*src=*/true);
            int32_t first_borrow = -1;
            if (st.xcache.valid() && st.xcache.slots() >= 4 && bb > 0 && bb < (uint64_t) st.xcache.bytes()) {
                for (int32_t s = (int32_t) st.xcache.slots() - 1; s >= 1; --s) {
                    const uint64_t span = (uint64_t) (st.xcache.bytes() - st.xcache.bytes_of(s));
                    if (span >= bb) {
                        first_borrow = s;
                        break;
                    }
                }
            }
            if (first_borrow >= 1) {
                st.prefill_uses_borrow = true;
                st.prefill_borrow_inited = false;
                st.prefill_lent = false;
                st.borrow_first_slot = first_borrow;
                st.borrow_bytes = (uint64_t) (st.xcache.bytes() - st.xcache.bytes_of(first_borrow));
                st.prefill_ready = true;
            } else {
                if (need_ext) st.prefill.set_external_handoff(nullptr, nullptr);
                std::string pf_err;
                if (st.prefill.init(st.wt, g_, st.ss, &file_src_, st.xcache.valid() ? &st.xcache : nullptr,
                                    host_res_.data(), pf_chunk_, st.ver.stream(), pf_err)) {
                    st.prefill_ready = true;
                } else {
                    st.prefill.reset();
                    if (stages_.size() == 1) {
                        pf_chunk_ = 256;
                        if (need_ext) st.prefill.set_external_handoff(nullptr, nullptr);
                        if (st.prefill.init(st.wt, g_, st.ss, &file_src_, st.xcache.valid() ? &st.xcache : nullptr,
                                            host_res_.data(), pf_chunk_, st.ver.stream(), pf_err)) {
                            st.prefill_ready = true;
                        }
                    }
                    if (!st.prefill_ready) {
                        std::fprintf(stderr, "strata_runtime: note: batched Prefill unavailable on dev=%d (%s); using Verifier chunked prefill\n",
                                     st.device, pf_err.c_str());
                    }
                }
                if (need_ext) st.prefill.clear_external_handoff();
            }
            all_pf_ready = all_pf_ready && st.prefill_ready;
        }
        prefill_ready_ = all_pf_ready;
        start_elastic_kv();

        if (fully_resident) {
            // Finalize CPU ExpertPool & host RAM lend-region pinning using the actual Step 13
            // borrow outcome: only when ALL stages are fully_resident AND NONE borrow slots
            // do we shrink ExpertPool to 1+1T(pin=off) and skip pin_cache_complement.
            bool any_stage_uses_borrow = false;
            std::vector<int32_t> actual_borrow_first(stages_.size(), -1);
            for (size_t si = 0; si < stages_.size(); ++si) {
                const GpuStage& st = *stages_[si];
                if (st.prefill_uses_borrow) {
                    any_stage_uses_borrow = true;
                    actual_borrow_first[si] = st.borrow_first_slot;
                }
            }
            setup_pool_and_cpu_share(any_stage_uses_borrow);
            if (!setup_ram_complement_and_remotes(any_stage_uses_borrow, actual_borrow_first)) {
                return false;
            }
            dispatch_.pool = pool_.get();
            for (auto& st_ptr : stages_) {
                st_ptr->prefill.set_cpu_pool(pool_.get());
            }
        }

        // 14. Prepare DFlash2 graphs & tap-stitching buffers
#if defined(STRATA_HAVE_DFLASH2)
        if (has_df2_) {
            const strata::core::OnDevice on_df2(df2_.device());
            const size_t n_all = tap_plan_.all_taps.size();
            if (!tap_plan_.all_local()) {
                const size_t stitch_bytes = (size_t) kDf2StitchBatch * n_all * (size_t) g_.n_embd * sizeof(float);
                const size_t stage_bytes  = (size_t) kDf2StitchBatch * (size_t) g_.n_embd * sizeof(float);
                if (cudaMalloc((void**) &df2_stitch_dev_, stitch_bytes) != cudaSuccess ||
                    cudaHostAlloc((void**) &df2_remote_stage_[0], stage_bytes, cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc((void**) &df2_remote_stage_[1], stage_bytes, cudaHostAllocDefault) != cudaSuccess ||
                    cudaEventCreateWithFlags(&df2_stage_ev_[0], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&df2_stage_ev_[1], cudaEventDisableTiming) != cudaSuccess) {
                    err = "strata_runtime: DFlash2 remote tap stitching buffers failed";
                    (void) cudaGetLastError();
                    return false;
                }
                df2_stage_busy_[0] = false;
                df2_stage_busy_[1] = false;
                df2_stage_slot_ = 0;
            }
            if (stages_.size() > 1 && prefill_ready_) {
                const size_t pf_land_bytes = (size_t) pf_chunk_ * n_all * (size_t) g_.n_embd * sizeof(float);
                if (cudaMalloc((void**) &df2_pf_landing_, pf_land_bytes) != cudaSuccess) {
                    std::fprintf(stderr, "strata_runtime: note: multi-GPU DFlash2 prompt tap landing unavailable; using Verifier chunked prefill\n");
                    (void) cudaGetLastError();
                    df2_pf_landing_ = nullptr;
                    prefill_ready_ = false;
                }
            }
            const float* draft_taps_ptr = (!head_output_ && stages_.size() == 1 && tap_plan_.all_local())
                ? stages_[0]->ver.tap_dev()
                : df2_.landing();
            if (!df2_.prepare(draft_taps_ptr, err)) {
                return false;
            }
            if (prefill_ready_) {
                for (auto& st_ptr : stages_) {
                    GpuStage& st = *st_ptr;
                    if (st.prefill_uses_borrow || st.tap_count <= 0) continue;
                    const strata::core::OnDevice on_dev(st.device);
                    std::string tap_err;
                    if (!st.prefill.reserve_taps(df2_.tap_layers(), std::max<int64_t>(2048, pf_chunk_), g_.n_embd, tap_err, df2_block_input_)) {
                        err = "strata_runtime: " + tap_err;
                        return false;
                    }
                }
            }
        } else if (has_tap_export_ && prefill_ready_) {
            for (auto& st_ptr : stages_) {
                GpuStage& st = *st_ptr;
                if (st.prefill_uses_borrow || st.tap_count <= 0) continue;
                const strata::core::OnDevice on_dev(st.device);
                std::string tap_err;
                if (!st.prefill.reserve_taps(export_tap_layers_, std::max<int64_t>(2048, pf_chunk_), g_.n_embd, tap_err, export_tap_block_input_)) {
                    err = "strata_runtime: " + tap_err;
                    return false;
                }
            }
        }
#endif

        initialized_ = true;
        const size_t ready_local_taps = has_tap_export_ ? export_tap_layers_.size() : tap_plan_.local_slots.size();
        const bool ready_block_input = tap_block_input();
        if (stages_.size() == 1) {
            const GpuStage& st = *stages_[0];
            std::fprintf(stderr,
                         "strata_runtime: ready dev=%d layers=[%d..%d)/%lld kv=%s(res=%lld,grow=%s) cache=%lld slots (%.2f GiB, fully_resident=%s) "
                         "ram_comp=%.2f GiB(%s) pool=%d+1T(pin=%s) pcie=%d/256 pf_chunk=%d (%s) "
                         "adapt=%s(%d/%d d=%.2f lag=%d %s dma=%d) sfx=%d(cost=%d chain=%d) "
                         "df2=%s (tap=%s conf=%.2f local_taps=%zu remote_taps=%zu) mtp=%s(max_t=%d q4=%s reserve=%lldMiB)\n",
                         st.device, first_layer_, end_layer_, (long long) g_.n_layers,
                         kv_spec.canonical_name.c_str(),
                         (long long) cfg.kv_resident,
                         kvg_.on ? "on" : "off",
                         (long long) st.xcache.slots(), st.xcache.gib(),
                         fully_resident ? "yes" : "no",
                         (double) file_src_.resident_bytes() / 1073741824.0,
                         file_src_.complement_pinned() ? "pinned" : (file_src_.complement_ready() ? "pageable" : "none"),
                         pool_ ? pool_->workers() : 0,
                         pool_policy.pin ? "on" : "off",
                         st.pcie_num,
                         prefill_ready_ ? pf_chunk_ : 0,
                         st.prefill_uses_borrow ? "borrow" : "owned",
                         adapt_any_enabled_ ? "on" : "off",
                         adapt_swaps_, adapt_every_, adapt_decay_, adapt_lag_,
                         adapt_sync_ ? "sync" : "async", dma_batch_mode_,
                         spec_cfg_.suffix_draft, spec_cfg_.spec_cost ? 1 : 0, spec_cfg_.lookup_chain,
                         has_df2_ ? "on" : (has_tap_export_ ? "export" : "off"),
                         ready_block_input ? "block-input" : "output",
                         cfg_.draft_conf,
                         ready_local_taps, tap_plan_.remote_slots.size(),
                         has_mtp_ ? "on" : "off",
                         has_mtp_ ? mtp_max_t_ : 0,
                         has_mtp_ ? cfg_.mtp_q4.c_str() : "none",
                         (long long) mtp_reserve_mib_);
        } else {
            std::string split_desc;
            for (size_t i = 0; i < stages_.size(); ++i) {
                const GpuStage& st = *stages_[i];
                if (i > 0) split_desc += ", ";
                split_desc += "dev" + std::to_string(st.device) + "[" + std::to_string(st.lb) + ".." +
                              std::to_string(st.le) + "):" + std::to_string((long long) st.xcache.slots()) + "slots(" +
                              (st.fully_resident ? "full" : "partial") + ")";
            }
            std::fprintf(stderr,
                         "strata_runtime: ready multi-gpu (%zu devs) layers=[%d..%d)/%lld {%s} kv=%s(res=%lld,grow=%s) fully_resident=%s "
                         "ram_comp=%.2f GiB(%s) pool=%d+1T(pin=%s) pf_chunk=%d "
                         "adapt=%s(%d/%d d=%.2f lag=%d %s dma=%d) sfx=%d(cost=%d chain=%d) "
                         "df2=%s(dev=%d tap=%s conf=%.2f local_taps=%zu remote_taps=%zu) mtp=%s(dev=%d max_t=%d q4=%s reserve=%lldMiB)\n",
                         stages_.size(), first_layer_, end_layer_, (long long) g_.n_layers,
                         split_desc.c_str(),
                         kv_spec.canonical_name.c_str(),
                         (long long) cfg.kv_resident,
                         kvg_.on ? "on" : "off",
                         fully_resident ? "yes" : "no",
                         (double) file_src_.resident_bytes() / 1073741824.0,
                         file_src_.complement_pinned() ? "pinned" : (file_src_.complement_ready() ? "pageable" : "none"),
                         pool_ ? pool_->workers() : 0,
                         pool_policy.pin ? "on" : "off",
                         prefill_ready_ ? pf_chunk_ : 0,
                         adapt_any_enabled_ ? "on" : "off",
                         adapt_swaps_, adapt_every_, adapt_decay_, adapt_lag_,
                         adapt_sync_ ? "sync" : "async", dma_batch_mode_,
                         spec_cfg_.suffix_draft, spec_cfg_.spec_cost ? 1 : 0, spec_cfg_.lookup_chain,
                         has_df2_ ? "on" : (has_tap_export_ ? "export" : "off"),
                         tail_device_,
                         ready_block_input ? "block-input" : "output",
                         cfg_.draft_conf,
                         ready_local_taps, tap_plan_.remote_slots.size(),
                         has_mtp_ ? "on" : "off",
                         tail_device_,
                         has_mtp_ ? mtp_max_t_ : 0,
                         has_mtp_ ? cfg_.mtp_q4.c_str() : "none",
                         (long long) mtp_reserve_mib_);
        }
        if (!acrd_remotes_.empty()) {
            uint64_t total_rem_exp = 0;
            uint64_t total_rem_bytes = 0;
            bool any_rpf = false;
            int32_t min_pf_chunk = 0;
            for (const auto& rem : acrd_remotes_) {
                if (rem && rem->active()) {
                    total_rem_exp += rem->stats().assigned_experts;
                    total_rem_bytes += rem->stats().assigned_raw_bytes;
                    if (rem->supports_remote_prefill()) {
                        any_rpf = true;
                        const int32_t ch = rem->remote_prefill_chunk_max();
                        min_pf_chunk = (min_pf_chunk == 0) ? ch : std::min(min_pf_chunk, ch);
                    }
                }
            }
            std::fprintf(stderr,
                         "strata_runtime: expert fabric active (%zu worker(s), %llu experts, %.2f GiB remote, "
                         "weighted_reduce=on, remote_prefill=%s%s)\n",
                         acrd_remotes_.size(),
                         static_cast<unsigned long long>(total_rem_exp),
                         static_cast<double>(total_rem_bytes) / 1073741824.0,
                         any_rpf ? "on" : "off",
                         any_rpf ? (" chunk=" + std::to_string(min_pf_chunk)).c_str() : "");
            if (remote_turn_swap_enabled_) {
                std::fprintf(stderr,
                             "strata_runtime: remote turn_swap=on (budget=%d, ratio=%.2f, ram_adapt_file_cap=%d)\n",
                             turn_swap_cfg_.budget, turn_swap_cfg_.ratio, ram_adapt_file_cap_);
            }
        }
        return true;
    }

    bool commit_pending_window_impl(int32_t kept, std::string& err) {
        if (pending_window_ <= 0) return true;
        const int32_t take = std::min<int32_t>(kept, (int32_t) pending_tokens_.size());
        if (has_mtp_ && mtp_ && !head_output_ && take > 0) {
            const float* r_all = stages_.back()->ver.final_R_all();
            if (take > 1) {
                if (!mtp_->prefill(r_all, pending_tokens_.data() + 1, (int64_t) (take - 1), pending_pos_, err)) {
                    return false;
                }
            }
            const size_t row_w = (size_t) g_.hc * (size_t) g_.n_embd;
            if (!save_mtp_pending_row(r_all + (size_t) (take - 1) * row_w,
                                      pending_pos_ + (int64_t) (take - 1),
                                      /*written_tok=*/-1,
                                      stages_.back()->ver.stream(), err)) {
                return false;
            }
        }
        if (!stages_[0]->ver.commit(kept, err)) return false;
        committed_pos_ += kept;
        committed_tokens_.insert(committed_tokens_.end(), pending_tokens_.begin(), pending_tokens_.begin() + take);
        if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready() && take > 0) {
            sfx_tracker_.on_prefill_committed(pending_tokens_.data(), static_cast<size_t>(take), committed_tokens_);
        }
        pending_window_ = 0;
        pending_pos_ = 0;
        pending_tokens_.clear();
        return true;
    }

    void init_draft_policy() {
        policy_ = std::make_unique<strata::spec::DraftPolicy>(std::max<int32_t>(1, max_window_));
        policy_->set_robust(spec_cfg_.spec_cost);
        if (spec_cfg_.spec_cost && !spec_cfg_.spec_cost_table.empty()) {
            detail::apply_spec_cost_table(spec_cfg_.spec_cost_table, *policy_);
        }
        for (int32_t t = win_cap_ + 1; t <= max_window_; ++t) {
            policy_->disable(t);
        }
    }

    void clear_prev_window_meta() {
        prev_win_valid_ = false;
        prev_win_pos_ = -1;
        prev_win_tokens_.clear();
        prev_win_from_sfx_ = false;
        prev_win_sfx_match_ = 0;
        prev_win_T_base_ = 1;
        prev_win_chain_n_ = 0;
        prev_win_chain_match_ = 0;
        prev_win_dprob_.clear();
    }

    void record_next_window_meta(int64_t next_pos,
                                 const detail::NextWindowSelection& sel,
                                 const float* dprob,
                                 int32_t n_dprob) {
        prev_win_valid_       = !sel.window_tokens.empty();
        prev_win_pos_         = next_pos;
        prev_win_tokens_      = sel.window_tokens;
        prev_win_from_sfx_    = sel.from_sfx;
        prev_win_sfx_match_   = sel.sfx_match;
        prev_win_T_base_      = sel.T_base;
        prev_win_chain_n_     = sel.chain_n;
        prev_win_chain_match_ = sel.chain_match;
        if (!sel.from_sfx && dprob != nullptr && n_dprob > 0) {
            prev_win_dprob_.assign(dprob, dprob + n_dprob);
        } else {
            prev_win_dprob_.clear();
        }
    }

    void prefetch_ple_for_next_window(const std::vector<uint32_t>& next_win) {
        if (next_win.empty() || ple_stage_idx_ < 0 ||
            static_cast<size_t>(ple_stage_idx_) >= stages_.size()) {
            return;
        }
        auto& ple_ss = stages_[static_cast<size_t>(ple_stage_idx_)]->ss;
        if (!ple_ss.ple.ready() || ple_ss.ple.table == nullptr) return;
        int32_t prev[2] = {ple_ss.ple_prev[0], ple_ss.ple_prev[1]};
        for (uint32_t tok_u : next_win) {
            const int32_t tok = static_cast<int32_t>(tok_u);
            uint32_t rows16[strata::kernels::PLE_N_HEADS];
            strata::kernels::ngram_rows(&tok, prev, 1, ple_ss.ple.consts, rows16);
            prev[0] = prev[1];
            prev[1] = tok;
            ple_ss.ple.table->prefetch_rows(rows16);
        }
    }

    bool upload_all_d_res(std::string& err) {
        for (auto& st_ptr : stages_) {
            if (!st_ptr || st_ptr->d_res == nullptr) continue;
            const strata::core::OnDevice on_dev(st_ptr->device);
            if (cudaMemcpyAsync(st_ptr->d_res, host_res_.data(), host_res_.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_ptr->ver.stream()) != cudaSuccess) {
                err = std::string("strata_runtime: residency table upload failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        return true;
    }

    bool apply_pending_adapt(bool wait, std::string& err) {
        if (pending_adapt_.empty()) {
            pending_adapt_age_ = 0;
            return true;
        }
        for (auto& st_ptr : stages_) {
            if (!st_ptr || !st_ptr->adapt_ev_pending || !st_ptr->adapt_ev) continue;
            const strata::core::OnDevice on_dev(st_ptr->device);
            if (wait) {
                const cudaError_t r = cudaEventSynchronize(st_ptr->adapt_ev);
                if (r != cudaSuccess) {
                    err = std::string("strata_runtime: adapt event sync failed: ") + cudaGetErrorString(r);
                    (void) cudaGetLastError();
                    return false;
                }
            } else {
                const cudaError_t q = cudaEventQuery(st_ptr->adapt_ev);
                if (q == cudaErrorNotReady) {
                    return true;
                }
                if (q != cudaSuccess) {
                    err = std::string("strata_runtime: adapt event query failed: ") + cudaGetErrorString(q);
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        for (auto& st_ptr : stages_) {
            if (st_ptr) st_ptr->adapt_ev_pending = false;
        }
        if (pending_adapt_has_exchanges_) {
            (void) file_src_.commit_exchanges();
            pending_adapt_has_exchanges_ = false;
        }
        for (const PendingAdaptEntry& pe : pending_adapt_) {
            if (pe.in_idx >= 0 && static_cast<size_t>(pe.in_idx) < host_res_.size()) {
                host_res_[static_cast<size_t>(pe.in_idx)] = pe.slot;
            }
            if (pe.stage_idx < stages_.size() && stages_[pe.stage_idx]) {
                stages_[pe.stage_idx]->xcache.replace(pe.layer, pe.out_expert, pe.in_expert);
            }
            if (dispatch_.evict_sync) {
                dispatch_.res_dirty_idx.push_back(pe.in_idx);
                dispatch_.res_dirty = true;
            }
        }
        pending_adapt_.clear();
        pending_adapt_age_ = 0;
        if (!detail::can_defer_d_res_patch(
                dispatch_.evict_sync, res_pairs_ != nullptr,
                dispatch_.res_dirty_idx.size(), kResPatchCap)) {
            if (!upload_all_d_res(err)) {
                return false;
            }
            dispatch_.res_dirty = false;
            dispatch_.res_dirty_idx.clear();
        }
        return true;
    }

    bool tick_pending_adapt(std::string& err) {
        const detail::AdaptPendingAction act = detail::step_adapt_pending_state(
            !pending_adapt_.empty(), pending_adapt_age_, adapt_lag_, adapt_nowait_);
        switch (act) {
        case detail::AdaptPendingAction::None:
        case detail::AdaptPendingAction::WaitNextWindow:
            return true;
        case detail::AdaptPendingAction::TryNonBlocking:
            return apply_pending_adapt(/*wait=*/false, err);
        case detail::AdaptPendingAction::WaitAndApply:
            return apply_pending_adapt(/*wait=*/true, err);
        }
        return true;
    }

    bool settle_pending_window(uint32_t rollback_tokens, std::string& err) {
        if (pending_window_ <= 0) return true;
        const int32_t kept = detail::settle_pending_kept(pending_window_, rollback_tokens);
        return commit_pending_window_impl(kept, err);
    }

    // Copy ONLY `tap_plan_.remote_slots` into `dst_dev` ([rows][n_all][n_embd] on tail_device_).
    bool stitch_remote_only_to_device(float* dst_dev, int64_t rows,
                                      const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                                      int64_t remote_row0, cudaStream_t stream,
                                      std::string& err, bool& missing_remote) {
        missing_remote = false;
        if (tap_plan_.remote_slots.empty() || rows <= 0) return true;
        const size_t N = (size_t) g_.n_embd;
        const size_t n_all = tap_plan_.all_taps.size();
        const size_t dst_pitch = n_all * N * sizeof(float);
        const size_t row_bytes = N * sizeof(float);

        std::vector<const RemoteTapSlice*> matched(tap_plan_.remote_slots.size(), nullptr);
        for (size_t k = 0; k < tap_plan_.remote_slots.size(); ++k) {
            const uint32_t lid = (uint32_t) tap_plan_.all_taps[(size_t) tap_plan_.remote_slots[k]];
            matched[k] = detail::find_remote_tap(remote_taps, n_remote_taps, lid, (uint32_t) N,
                                                 (uint32_t) remote_row0, (uint32_t) rows);
            if (matched[k] == nullptr) {
                missing_remote = true;
                return false;
            }
        }

        const strata::core::OnDevice on_tail(tail_device_);
        const bool use_stage = (df2_remote_stage_[0] != nullptr && df2_remote_stage_[1] != nullptr &&
                                df2_stage_ev_[0] != nullptr && df2_stage_ev_[1] != nullptr);
        for (int64_t r0 = 0; r0 < rows; r0 += kDf2StitchBatch) {
            const int64_t m = std::min<int64_t>(kDf2StitchBatch, rows - r0);
            for (size_t k = 0; k < tap_plan_.remote_slots.size(); ++k) {
                const size_t dst_slot = (size_t) tap_plan_.remote_slots[k];
                const float* src_host = matched[k]->data_f32 + (size_t) (remote_row0 + r0) * N;
                float* dst_ptr = dst_dev + ((size_t) r0 * n_all + dst_slot) * N;
                if (use_stage) {
                    const int slot = df2_stage_slot_;
                    df2_stage_slot_ ^= 1;
                    if (df2_stage_busy_[slot]) {
                        if (cudaEventSynchronize(df2_stage_ev_[slot]) != cudaSuccess) {
                            err = std::string("strata_runtime: remote tap stage event sync failed: ") +
                                  cudaGetErrorString(cudaGetLastError());
                            return false;
                        }
                        df2_stage_busy_[slot] = false;
                    }
                    std::memcpy(df2_remote_stage_[slot], src_host, (size_t) m * row_bytes);
                    if (cudaMemcpy2DAsync(dst_ptr, dst_pitch, df2_remote_stage_[slot], row_bytes, row_bytes,
                                          (size_t) m, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        err = std::string("strata_runtime: remote tap H2D copy failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    if (cudaEventRecord(df2_stage_ev_[slot], stream) != cudaSuccess) {
                        err = std::string("strata_runtime: remote tap stage event record failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    df2_stage_busy_[slot] = true;
                } else {
                    if (cudaMemcpy2DAsync(dst_ptr, dst_pitch, src_host, row_bytes, row_bytes,
                                          (size_t) m, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        err = std::string("strata_runtime: remote tap H2D copy failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Single-GPU helper: assemble [rows][n_all][n_embd] on device at `dst_dev` from local_dev + remote_taps.
    bool stitch_taps_to_device(float* dst_dev, const float* local_dev, int64_t local_row0, int64_t rows,
                               const RemoteTapSlice* remote_taps, size_t n_remote_taps, int64_t remote_row0,
                               cudaStream_t stream, std::string& err, bool& missing_remote) {
        missing_remote = false;
        const size_t N = (size_t) g_.n_embd;
        const size_t n_all = tap_plan_.all_taps.size();
        const size_t n_local = tap_plan_.local_slots.size();
        const size_t dst_pitch = n_all * N * sizeof(float);

        // Validate remote taps before launching any GPU copy
        for (size_t k = 0; k < tap_plan_.remote_slots.size(); ++k) {
            const uint32_t lid = (uint32_t) tap_plan_.all_taps[(size_t) tap_plan_.remote_slots[k]];
            if (detail::find_remote_tap(remote_taps, n_remote_taps, lid, (uint32_t) N,
                                        (uint32_t) remote_row0, (uint32_t) rows) == nullptr) {
                missing_remote = true;
                return false;
            }
        }

        const strata::core::OnDevice on_tail(tail_device_);
        if (n_local > 0 && local_dev != nullptr) {
            const size_t src_pitch = n_local * N * sizeof(float);
            size_t j = 0;
            while (j < n_local) {
                size_t run = 1;
                while (j + run < n_local &&
                       tap_plan_.local_slots[j + run] == tap_plan_.local_slots[j] + (int32_t) run) {
                    ++run;
                }
                const size_t dst_slot = (size_t) tap_plan_.local_slots[j];
                const float* src_ptr = local_dev + ((size_t) local_row0 * n_local + j) * N;
                float* dst_ptr = dst_dev + dst_slot * N;
                if (cudaMemcpy2DAsync(dst_ptr, dst_pitch, src_ptr, src_pitch, run * N * sizeof(float),
                                      (size_t) rows, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    err = std::string("strata_runtime: local tap D2D copy failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                j += run;
            }
        }

        return stitch_remote_only_to_device(dst_dev, rows, remote_taps, n_remote_taps, remote_row0,
                                            stream, err, missing_remote);
    }

    bool feed_df2_context_batched(const float* local_taps_dev, int64_t rows, int64_t pos0,
                                  const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                                  int64_t remote_row0, std::string& err) {
#if defined(STRATA_HAVE_DFLASH2)
        if (!has_df2_ || rows <= 0) return true;
        const strata::core::OnDevice on_df2(df2_.device());
        if (tap_plan_.all_local()) {
            return df2_.context(local_taps_dev, rows, pos0, err);
        }
        for (int64_t r0 = 0; r0 < rows; r0 += kDf2StitchBatch) {
            const int64_t m = std::min<int64_t>(kDf2StitchBatch, rows - r0);
            bool missing = false;
            if (!stitch_taps_to_device(df2_stitch_dev_, local_taps_dev, r0, m,
                                       remote_taps, n_remote_taps, remote_row0 + r0,
                                       df2_.stream(), err, missing)) {
                if (missing) {
                    df2_ring_valid_ = false;
                    if (!df2_warned_missing_remote_) {
                        df2_warned_missing_remote_ = true;
                        std::fprintf(stderr, "strata_runtime: WARNING: missing remote tap slice(s) during prefill; "
                                             "DFlash2 drafting disabled for this turn\n");
                    }
                    return true;
                }
                return false;
            }
            if (!df2_.context(df2_stitch_dev_, m, pos0 + r0, err)) {
                return false;
            }
        }
        return true;
#else
        (void) local_taps_dev; (void) rows; (void) pos0; (void) remote_taps;
        (void) n_remote_taps; (void) remote_row0; (void) err;
        return true;
#endif
    }

    // Gather/stitch verify-window taps (rows 0..rows-1) into a contiguous DFlash2 input pointer on df2_.device().
    bool prepare_verify_taps_for_df2(int32_t rows, const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                                     int64_t remote_row0, const float*& tap_ptr_out, bool& tap_ok_out,
                                     const char* ctx_label, std::string& err) {
#if defined(STRATA_HAVE_DFLASH2)
        tap_ptr_out = nullptr;
        tap_ok_out = false;
        if (!has_df2_ || rows <= 0) return true;
        if (!head_output_ && stages_.size() == 1 && tap_plan_.all_local()) {
            tap_ptr_out = stages_[0]->ver.tap_dev();
            tap_ok_out = true;
            return true;
        }
        bool missing = false;
        if (stages_.size() == 1) {
            if (!stitch_taps_to_device(df2_.landing(), stages_[0]->ver.tap_dev(), 0, rows,
                                       remote_taps, n_remote_taps, remote_row0,
                                       df2_.stream(), err, missing)) {
                if (!missing) return false;
                df2_ring_valid_ = false;
                if (!df2_warned_missing_remote_) {
                    df2_warned_missing_remote_ = true;
                    std::fprintf(stderr, "strata_runtime: WARNING: missing remote tap slice(s) on %s; "
                                         "DFlash2 drafting disabled for this turn\n", ctx_label);
                }
                return true;
            }
        } else {
            if (!stages_[0]->ver.gather_taps(df2_.landing(), df2_.device(), 0, rows, 0, df2_.stream(), err)) {
                return false;
            }
            if (!tap_plan_.all_local()) {
                if (!stitch_remote_only_to_device(df2_.landing(), rows, remote_taps, n_remote_taps,
                                                  remote_row0, df2_.stream(), err, missing)) {
                    if (!missing) return false;
                    df2_ring_valid_ = false;
                    if (!df2_warned_missing_remote_) {
                        df2_warned_missing_remote_ = true;
                        std::fprintf(stderr, "strata_runtime: WARNING: missing remote tap slice(s) on %s; "
                                             "DFlash2 drafting disabled for this turn\n", ctx_label);
                    }
                    return true;
                }
            }
        }
        tap_ptr_out = df2_.landing();
        tap_ok_out = true;
        return true;
#else
        (void) rows; (void) remote_taps; (void) n_remote_taps; (void) remote_row0;
        (void) tap_ptr_out; (void) tap_ok_out; (void) ctx_label; (void) err;
        return true;
#endif
    }

    bool tap_block_input() const {
        if (has_df2_) return df2_block_input_;
        if (has_tap_export_) return export_tap_block_input_;
        std::vector<int> raw;
        raw.reserve(cfg_.tap_layers.size());
        for (uint32_t tl : cfg_.tap_layers) raw.push_back(static_cast<int>(tl));
        return detail::resolve_df2_block_input(cfg_.draft_tap, strata::core::kGeometryName, raw);
    }

    bool capture_verifier_export_taps(int32_t rows, uint32_t dst_row0, uint32_t total_rows, std::string& err) {
        if (!has_tap_export_ || rows <= 0) return true;
        const size_t n_exp = export_tap_layers_.size();
        const size_t N = static_cast<size_t>(g_.n_embd);
        export_tap_interleaved_.resize(static_cast<size_t>(rows) * n_exp * N);
        if (!stages_[0]->ver.gather_taps_host(export_tap_interleaved_.data(), 0, rows, err)) {
            return false;
        }
        return detail::deinterleave_taps_to_layers(
            export_tap_interleaved_.data(),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(n_exp),
            static_cast<uint32_t>(N),
            /*dst_slot0=*/0u,
            dst_row0,
            total_rows,
            export_tap_storage_,
            err);
    }

    bool capture_device_export_taps(int32_t dev, cudaStream_t stream, const float* taps_dev, int64_t rows,
                                    int32_t slot0, int32_t nt, int64_t dst_row0, uint32_t total_rows,
                                    std::string& err) {
        if (!has_tap_export_ || rows <= 0 || nt <= 0) return true;
        if (taps_dev == nullptr || slot0 < 0 || dst_row0 < 0 ||
            dst_row0 + rows > static_cast<int64_t>(total_rows)) {
            err = "strata_runtime: non-final prefill export tap bounds invalid";
            return false;
        }
        const size_t N = static_cast<size_t>(g_.n_embd);
        const size_t count = static_cast<size_t>(rows) * static_cast<size_t>(nt) * N;
        export_tap_interleaved_.resize(count);
        const strata::core::OnDevice on_dev(dev);
        cudaError_t ce = cudaMemcpyAsync(export_tap_interleaved_.data(), taps_dev,
                                         count * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            err = std::string("strata_runtime: non-final prefill tap D2H copy failed: ") +
                  cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return false;
        }
        return detail::deinterleave_taps_to_layers(
            export_tap_interleaved_.data(),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(nt),
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(slot0),
            static_cast<uint32_t>(dst_row0),
            total_rows,
            export_tap_storage_,
            err);
    }

    bool collect_exported_taps(uint32_t expected_rows, std::vector<RemoteTapSlice>& out, std::string& err) const {
        out.clear();
        if (!has_tap_export_ || expected_rows == 0) return true;
        if (export_tap_captured_rows_ != expected_rows) {
            err = "strata_runtime: exported tap row count mismatch: captured " +
                  std::to_string(export_tap_captured_rows_) + ", expected " +
                  std::to_string(expected_rows);
            return false;
        }
        const uint32_t width = static_cast<uint32_t>(g_.n_embd);
        const size_t need = static_cast<size_t>(expected_rows) * static_cast<size_t>(width);
        out.reserve(export_tap_layer_ids_.size());
        for (size_t i = 0; i < export_tap_layer_ids_.size(); ++i) {
            if (i >= export_tap_storage_.size() || export_tap_storage_[i].size() < need) {
                err = "strata_runtime: exported tap storage underflow for layer " +
                      std::to_string(export_tap_layer_ids_[i]);
                return false;
            }
            RemoteTapSlice s{};
            s.layer_id  = export_tap_layer_ids_[i];
            s.tap_width = width;
            s.n_rows    = expected_rows;
            s.data_f32  = export_tap_storage_[i].data();
            out.push_back(s);
        }
        return true;
    }

    void start_elastic_kv() {
        kvg_ = ElasticKvState{};
        if (stages_.empty()) return;
        GpuStage& st = *stages_[0];
        const int64_t top = st.prefill_uses_borrow
            ? static_cast<int64_t>(st.borrow_first_slot)
            : st.xcache.slots();
        kvg_.floor = kv_grow_cfg_.floor_slots;
        kvg_.step  = kv_grow_cfg_.step_cells;
#if defined(STRATA_HAVE_Q4S)
        const bool kvg_sk = strata::kernels::cpu::expert_layout().sk;
        if (kvg_sk && st.xcache.slots() > 0 && !kv_grow_cfg_.floor_explicit) {
            kvg_.floor = std::min<int64_t>(top > 0 ? top : st.xcache.slots(),
                                           std::max<int64_t>(128, st.xcache.slots() / 4));
        }
#endif
        const strata::core::KvGrowStart s = strata::core::kv_grow_start(
            strata::core::qsa_kv_elastic(),
            st.xcache.vmm_range() != nullptr,
            st.d_res != nullptr && !host_res_.empty(),
            /*source=*/true,
            top,
            kvg_.floor);
        kvg_.on = s.on;
        kvg_.from_cache = s.from_cache;
        if (!kvg_.on) return;
        kvg_.top = kvg_.lo = top;
        kvg_.cells = strata::core::qsa_kv_elastic_cells();
        if (kvg_.from_cache) {
            std::fprintf(stderr,
                         "strata_runtime: elastic K/V: %lld of %d cells in VRAM (%.2f of %.2f GiB); "
                         "expert cache (%lld slots, floor %lld) gives K/V room below slot %lld (step %lld)\n",
                         (long long) kvg_.cells, max_context_,
                         (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                         (double) strata::core::qsa_kv_elastic_full_bytes() / 1073741824.0,
                         (long long) st.xcache.slots(), (long long) kvg_.floor,
                         (long long) top, (long long) kvg_.step);
        } else {
            std::fprintf(stderr,
                         "strata_runtime: elastic K/V: %lld of %d cells in VRAM (%.2f of %.2f GiB); "
                         "growing from new VRAM only (step %lld)\n",
                         (long long) kvg_.cells, max_context_,
                         (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                         (double) strata::core::qsa_kv_elastic_full_bytes() / 1073741824.0,
                         (long long) kvg_.step);
        }
    }

    bool ensure_elastic_kv(int64_t cells, std::string& err) {
        if (!kvg_.on || cells <= kvg_.cells) return true;
        const int64_t target = strata::core::kv_grow_target(cells, kvg_.step, max_context_);
        const int64_t need = strata::core::qsa_kv_elastic_need(target);
        if (need == 0) {
            kvg_.cells = strata::core::qsa_kv_elastic_cells();
            return true;
        }
        if (!finish_adapt_round(err)) return false;
        if (!stages_[0]->ver.wait_commit(err)) return false;
        if (!apply_pending_adapt(/*wait=*/true, err)) return false;

        GpuStage& st = *stages_[0];
        const strata::core::OnDevice on_dev(st.device);
        if (st.prefill_lent && !st.prefill.idle(err)) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("strata_runtime: elastic K/V quiesce sync failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }

        int64_t gave = 0;
        int64_t moved = 0;
        if (kvg_.from_cache) {
            strata::core::VmmRange& r = *st.xcache.vmm_range();
            const uint64_t G = strata::core::vmm_granularity();
            std::vector<int32_t> owner;
            std::vector<int32_t> rank;
            std::vector<std::pair<float, int32_t>> cold;
            auto heat = [&](int32_t idx) -> float {
                const float u = dispatch_.usage.empty() ? 0.0f : dispatch_.usage[static_cast<size_t>(idx)];
                return u * 1048576.0f - static_cast<float>(rank[static_cast<size_t>(idx)]);
            };
            const auto& lay = strata::kernels::cpu::expert_layout();
#if defined(STRATA_HAVE_Q4S)
            int64_t need_from_cache = need;
            if (lay.sk) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    const uint64_t keep_b =
                        std::max<uint64_t>(static_cast<uint64_t>(std::max(0.0, st.margin_mib)), 960ull) * 1048576ull + G;
                    if (free_b > keep_b) {
                        const int64_t fresh_avail = static_cast<int64_t>((free_b - keep_b) / G);
                        need_from_cache = std::max<int64_t>(0, need - fresh_avail);
                    }
                }
            }
#endif
            auto freeable = [&]() -> int64_t {
                const int64_t c0 = static_cast<int64_t>((st.xcache.slot_offset(kvg_.lo) + G - 1) / G);
                const int64_t c1 = static_cast<int64_t>(st.xcache.slot_offset(kvg_.top) / G);
                int64_t k = 0;
                for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
                return k;
            };
#if defined(STRATA_HAVE_Q4S)
            while (static_cast<int64_t>(kvg_.spare.size()) + freeable() < need_from_cache && kvg_.lo > kvg_.floor) {
#else
            while (static_cast<int64_t>(kvg_.spare.size()) + freeable() < need && kvg_.lo > kvg_.floor) {
#endif
                if (owner.empty()) {
                    owner.assign(static_cast<size_t>(st.xcache.slots()), -1);
                    for (size_t i = 0; i < host_res_.size(); ++i) {
                        if (host_res_[i] >= 0 && host_res_[i] < st.xcache.slots()) {
                            owner[static_cast<size_t>(host_res_[i])] = static_cast<int32_t>(i);
                        }
                    }
                    rank.assign(host_res_.size(), static_cast<int32_t>(stage_rank_profile_.size()));
                    for (size_t ri = 0; ri < stage_rank_profile_.size(); ++ri) {
                        const size_t idx = static_cast<size_t>(stage_rank_profile_[ri].first) * static_cast<size_t>(g_.n_expert) +
                                           static_cast<size_t>(stage_rank_profile_[ri].second);
                        if (idx < rank.size()) rank[idx] = static_cast<int32_t>(ri);
                    }
                    for (size_t i = 0; i < host_res_.size(); ++i) {
                        if (host_res_[i] >= kvg_.top) {
                            cold.emplace_back(heat(static_cast<int32_t>(i)), static_cast<int32_t>(i));
                        }
                    }
                    std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                --kvg_.lo;
                ++gave;
                if (const int32_t oi = owner[static_cast<size_t>(kvg_.lo)]; oi >= 0) {
                    const int64_t layer = oi / g_.n_expert;
#if defined(STRATA_HAVE_Q4S)
                    const int64_t ex = oi % g_.n_expert;
                    const uint64_t ob = lay.blob_bytes(layer, ex);
#else
                    const uint64_t ob = lay.blob_bytes(layer);
#endif
                    int32_t vi = -1;
                    if (!cold.empty() && cold.back().first < heat(oi)) {
                        vi = cold.back().second;
                        const int32_t vs = host_res_[static_cast<size_t>(vi)];
                        if (st.xcache.slot_offset(vs + 1) - st.xcache.slot_offset(vs) < ob ||
                            cudaMemcpy(st.xcache.device_slot(vs), st.xcache.device_slot(static_cast<int32_t>(kvg_.lo)),
                                       static_cast<size_t>(ob), cudaMemcpyDeviceToDevice) != cudaSuccess) {
                            (void) cudaGetLastError();
                            vi = -1;
                        } else {
                            cold.pop_back();
                            host_res_[static_cast<size_t>(oi)] = vs;
                            host_res_[static_cast<size_t>(vi)] = strata::core::kNotResident;
                            ++moved;
                        }
                    }
                    if (vi < 0) host_res_[static_cast<size_t>(oi)] = strata::core::kNotResident;
                    ++kvg_.evicted;
                }
            }
            if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
                err = std::string("strata_runtime: elastic K/V expert move sync failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            {
                const int64_t c0 = static_cast<int64_t>((st.xcache.slot_offset(kvg_.lo) + G - 1) / G);
                const int64_t c1 = static_cast<int64_t>(st.xcache.slot_offset(kvg_.top) / G);
                for (int64_t c = c0; c < c1; ++c) {
                    if (r.mapped(c)) {
                        if (const strata::core::VmmChunk h = r.unmap(c)) {
                            kvg_.spare.push_back(h);
                        }
                    }
                }
            }
            if (gave > 0) {
                if (cudaMemcpy(st.d_res, host_res_.data(), host_res_.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = std::string("strata_runtime: elastic K/V residency upload failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                dispatch_.res_dirty = false;
                dispatch_.res_dirty_idx.clear();
                st.fully_resident = false;
            }
        }

        int64_t fresh = 0;
        auto grow_take = [&]() -> strata::core::VmmChunk {
            if (kvg_.spare.empty()) {
                ++fresh;
                return 0;
            }
            const strata::core::VmmChunk h = kvg_.spare.back();
            kvg_.spare.pop_back();
            return h;
        };
        const bool ok = strata::core::qsa_kv_elastic_grow(target, grow_take);
        kvg_.fresh += fresh;
        kvg_.cells = strata::core::qsa_kv_elastic_cells();
        ++kvg_.grows;
        std::fprintf(stderr,
                     "strata_runtime: elastic K/V grown to %lld cells (%.2f GiB); cache gave %lld slots, "
                     "%lld hotter experts relocated (%lld/%lld slots active)%s\n",
                     (long long) kvg_.cells,
                     (double) strata::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (long long) gave, (long long) moved,
                     (long long) (kvg_.lo + (st.xcache.slots() - kvg_.top)),
                     (long long) st.xcache.slots(),
                     fresh > 0 ? " (+fresh VRAM)" : "");
        if (!ok) {
            err = "strata_runtime: elastic K/V could not grow to " + std::to_string(target) +
                  " cells (" + cudaGetErrorString(cudaGetLastError()) + ")";
            return false;
        }
        return true;
    }

    bool configure_verifier_sampling(const SamplingConfig& sampling, const uint32_t* window_tokens,
                                     int32_t T, bool is_prefill_final, std::string& err,
                                     strata::kernels::SamplerParams* out_sp = nullptr) {
        strata::kernels::SamplerParams sp{};
        const bool has_penalty = (sampling.repeat_penalty != 1.0f && sampling.recent_tokens != nullptr && sampling.n_recent > 0);
        sp.greedy         = (sampling.temperature <= 0.0f);
        sp.temperature    = sp.greedy ? 0.0f : sampling.temperature;
        sp.top_k          = (sampling.top_k > 0) ? (int) sampling.top_k : 0;
        sp.top_p          = (sampling.top_p > 0.0f) ? sampling.top_p : 1.0f;
        sp.min_p          = (sampling.min_p > 0.0f) ? sampling.min_p : 0.0f;
        sp.penalty_repeat = has_penalty ? sampling.repeat_penalty : 1.0f;
        sp.penalty_last_n = has_penalty ? (int) std::min<size_t>(sampling.n_recent + (size_t) T, (size_t) kMaxPenaltyHist) : 0;
        sp.seed           = sampling.seed;

        if (out_sp != nullptr) {
            *out_sp = sp;
        }
        stages_[0]->ver.set_sampling(sp);
        if (has_penalty) {
            const strata::core::OnDevice on_tail(tail_device_);
            const int32_t hlen = (int32_t) sp.penalty_last_n;
            detail::build_window_penalty_rows(sampling.recent_tokens, sampling.n_recent,
                                              window_tokens, T, is_prefill_final, hlen, hist_host_.data());
            if (cudaMemcpyAsync(hist_dev_, hist_host_.data(), (size_t) T * (size_t) hlen * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stages_.back()->ver.stream()) != cudaSuccess) {
                err = "strata_runtime: penalty history upload failed";
                (void) cudaGetLastError();
                return false;
            }
            stages_[0]->ver.set_history(hist_dev_, hlen);
        } else {
            stages_[0]->ver.set_history(nullptr, 0);
        }
        stages_[0]->ver.set_head_sampling(true);
        return true;
    }

    bool flush_mtp_pending(uint32_t next_pos, int32_t next_tok, std::string& err) {
        if (!has_mtp_ || !mtp_) {
            mtp_boundary_ = detail::MtpBoundaryState{};
            return true;
        }
        int64_t cell_pos = -1;
        if (!detail::mtp_boundary_needs_flush(mtp_boundary_, static_cast<int64_t>(next_pos), next_tok, &cell_pos)) {
            return true;
        }
        return mtp_->prefill(mtp_pending_R_dev_, &next_tok, 1, cell_pos, err);
    }

    // Copy the boundary residual row into `mtp_pending_R_dev_` asynchronously on `mtp_->stream()`,
    // avoiding a synchronous `cudaStreamSynchronize(ver.stream())` drain on every decode window.
    // - `src_ready_on_host == true`: caller already synchronized `row_dev` (e.g., `run_verifier()` returned);
    //   copy directly on `mtp_->stream()` so `ver.commit()` on `ver.stream()` overlaps freely, and record
    //   `mtp_pending_ev_` so the next `run_verifier()` waits on the GPU if needed before overwriting `final_R_all()`.
    // - `src_ready_on_host == false`: `row_dev` was produced asynchronously on `stream` (batched prefill `on_chunk`);
    //   order `mtp_->stream()` after `stream` via `mtp_src_ready_ev_` and `stream` after the copy via `mtp_pending_ev_`.
    bool save_mtp_pending_row(const float* row_dev, int64_t pos, int32_t written_tok,
                              cudaStream_t stream, std::string& err, bool src_ready_on_host = true) {
        if (!has_mtp_ || !mtp_ || mtp_pending_R_dev_ == nullptr || row_dev == nullptr) return true;
        const strata::core::OnDevice on_tail(tail_device_);
        const size_t row_bytes = static_cast<size_t>(g_.hc) * static_cast<size_t>(g_.n_embd) * sizeof(float);
        cudaStream_t mtp_s = mtp_->stream();
        if (!src_ready_on_host && stream != mtp_s && mtp_src_ready_ev_ != nullptr) {
            if (cudaEventRecord(mtp_src_ready_ev_, stream) != cudaSuccess ||
                cudaStreamWaitEvent(mtp_s, mtp_src_ready_ev_, 0) != cudaSuccess) {
                err = std::string("strata_runtime: MTP boundary source order failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (cudaMemcpyAsync(mtp_pending_R_dev_, row_dev, row_bytes, cudaMemcpyDeviceToDevice, mtp_s) != cudaSuccess) {
            err = std::string("strata_runtime: MTP boundary residual copy failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (mtp_pending_ev_ != nullptr) {
            if (cudaEventRecord(mtp_pending_ev_, mtp_s) != cudaSuccess) {
                err = std::string("strata_runtime: MTP boundary event record failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (!src_ready_on_host && stream != mtp_s) {
                if (cudaStreamWaitEvent(stream, mtp_pending_ev_, 0) != cudaSuccess) {
                    err = std::string("strata_runtime: MTP boundary stream wait failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else {
                mtp_pending_copy_in_flight_ = true;
            }
        } else if (cudaStreamSynchronize(mtp_s) != cudaSuccess) {
            err = std::string("strata_runtime: MTP boundary residual sync failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        mtp_boundary_.valid       = true;
        mtp_boundary_.pos         = pos;
        mtp_boundary_.written_tok = written_tok;
        return true;
    }

    bool feed_mtp_prefill_chunk(strata::prefill::Prefill* pf_opt, const float* R_rows,
                                const int32_t* next_tokens, int64_t n, int64_t cell0,
                                std::string& err) {
        if (!has_mtp_ || !mtp_ || n <= 0) return true;
        if (pf_opt != nullptr) {
            const char* why = nullptr;
            std::string dkv_err;
            const bool batched = pf_opt->draft_kv(*mtp_, R_rows, next_tokens, n, cell0, dkv_err, &why);
            if (!dkv_err.empty()) {
                err = std::move(dkv_err);
                return false;
            }
            if (batched) return true;
        }
        return mtp_->prefill(R_rows, next_tokens, n, cell0, err);
    }

    void save_learned_profile_if_dirty() {
        if (!profile_dirty_ || adapt_heat_.empty() || cfg_.pack.pack_dir.empty()) return;
        if (!detail::should_save_learned_profile(is_first_, is_last_, ema_profile_path_)) return;
        std::vector<uint8_t> resident(host_res_.size(), 0);
        for (size_t i = 0; i < host_res_.size(); ++i) {
            if (host_res_[i] >= 0) resident[i] = 1;
        }
        const auto ranked = detail::rank_learned_profile_interleaved(
            g_.n_layers, g_.n_expert, resident, adapt_heat_, initial_profile_);
        const std::string prof_path = cfg_.pack.pack_dir + "/profile.bin";
        std::string perr;
        if (strata::core::write_expert_profile(prof_path, g_.n_layers, g_.n_expert, ranked, perr)) {
            profile_dirty_ = false;
            std::fprintf(stderr, "strata_runtime: saved learned expert profile -> %s (%zu pairs)\n",
                         prof_path.c_str(), ranked.size());
        }
    }

    bool merge_profile_ema_if_dirty() {
        if (!ema_dirty_ || ema_heat_.empty() || ema_heat_.size() != ema_turn_heat_.size()) {
            return false;
        }
        detail::merge_profile_ema(ema_heat_, ema_turn_heat_, ema_updates_);
        std::fill(ema_turn_heat_.begin(), ema_turn_heat_.end(), 0.0f);
        ema_dirty_ = false;
        return true;
    }

    void save_profile_ema_if_dirty(const char* tag) {
        if (!merge_profile_ema_if_dirty() || ema_profile_path_.empty()) {
            return;
        }
        std::string eerr;
        if (detail::write_profile_ema_atomic(ema_profile_path_, (int32_t) g_.n_layers, (int32_t) g_.n_expert,
                                             ema_heat_, ema_updates_, eerr)) {
            std::fprintf(stderr, "strata_runtime: saved EMA expert profile [%s] -> %s (updates=%llu)\n",
                         tag ? tag : "save", ema_profile_path_.c_str(), (unsigned long long) ema_updates_);
        } else {
            std::fprintf(stderr, "strata_runtime: WARNING: failed saving EMA expert profile %s (%s)\n",
                         ema_profile_path_.c_str(), eerr.c_str());
        }
    }

    void run_remote_turn_swap() {
        if (!remote_turn_swap_enabled_ || acrd_remotes_.empty() || !file_src_.complement_ready() ||
            any_prefill_lent() || ema_heat_.empty()) {
            return;
        }
        const size_t total_cells = (size_t) g_.n_layers * (size_t) g_.n_expert;
        if (ema_heat_.size() != total_cells || host_res_.size() != total_cells) {
            return;
        }

        // Invariant: all CUDA streams are synchronized, pending adapt copies landed, and 0 ExpertEval RPCs are in flight.
        {
            std::string ignore_err;
            (void) apply_pending_adapt(/*wait=*/true, ignore_err);
        }
        for (auto& st_ptr : stages_) {
            if (!st_ptr) continue;
            const strata::core::OnDevice on_dev(st_ptr->device);
            (void) cudaStreamSynchronize(st_ptr->ver.stream());
            if (st_ptr->adapt_stream) {
                (void) cudaStreamSynchronize(st_ptr->adapt_stream);
            }
        }
        for (auto& rem : acrd_remotes_) {
            if (rem) rem->drain_inflight();
        }

        std::vector<uint8_t> in_host_ram(total_cells, 0u);
        std::vector<uint8_t> swappable_host_ram(total_cells, 0u);
        std::vector<uint8_t> remote_claimed_any(total_cells, 0u);
        for (int32_t l = first_layer_; l < end_layer_; ++l) {
            const size_t base = (size_t) l * (size_t) g_.n_expert;
            for (int32_t e = 0; e < (int32_t) g_.n_expert; ++e) {
                if (file_src_.has_resident(l, e)) {
                    in_host_ram[base + (size_t) e] = 1u;
                    if (file_src_.has_swappable_resident(l, e)) {
                        swappable_host_ram[base + (size_t) e] = 1u;
                    }
                }
            }
        }
        for (const auto& rem : acrd_remotes_) {
            if (!rem || !rem->active()) continue;
            const auto& rres = rem->residency();
            if (rres.size() != total_cells) continue;
            for (size_t i = 0; i < total_cells; ++i) {
                if (rres[i] != detail::kRemoteResNone) {
                    remote_claimed_any[i] = 1u;
                }
            }
        }

        int32_t budget_left = turn_swap_cfg_.budget;
        for (auto& rem : acrd_remotes_) {
            if (!rem || !rem->active()) continue;
            std::vector<TurnSwapPair> pairs;
            std::string sel_err;
            if (!detail::select_remote_turn_swap_pairs(
                    (int32_t) g_.n_layers, (int32_t) g_.n_expert,
                    first_layer_, end_layer_,
                    rem->residency(), remote_claimed_any, host_res_,
                    in_host_ram, swappable_host_ram, ema_heat_,
                    budget_left, turn_swap_cfg_.ratio, pairs, sel_err)) {
                std::fprintf(stderr, "[accord-remote] turn_swap: WARNING: selection failed (%s)\n", sel_err.c_str());
                std::fflush(stderr);
                continue;
            }
            TurnSwapReport rep{};
            std::string swap_err;
            if (!rem->turn_swap(pairs, static_cast<size_t>(turn_swap_cfg_.budget), host_res_, file_src_, rep, swap_err)) {
                std::fprintf(stderr, "[accord-remote] turn_swap: WARNING: aborted (%s)\n", swap_err.c_str());
                std::fflush(stderr);
                continue;
            }
            if (rep.swapped > 0) {
                budget_left = std::max<int32_t>(0, budget_left - static_cast<int32_t>(rep.swapped));
                for (const TurnSwapPair& p : pairs) {
                    const size_t i_in  = (size_t) p.layer * (size_t) g_.n_expert + (size_t) p.e_in;
                    const size_t i_out = (size_t) p.layer * (size_t) g_.n_expert + (size_t) p.e_out;
                    const bool in_res  = file_src_.has_resident(p.layer, p.e_in);
                    const bool out_res = file_src_.has_resident(p.layer, p.e_out);
                    in_host_ram[i_in]        = in_res ? 1u : 0u;
                    swappable_host_ram[i_in] = (in_res && file_src_.has_swappable_resident(p.layer, p.e_in)) ? 1u : 0u;
                    in_host_ram[i_out]        = out_res ? 1u : 0u;
                    swappable_host_ram[i_out] = (out_res && file_src_.has_swappable_resident(p.layer, p.e_out)) ? 1u : 0u;
                    remote_claimed_any[i_in]  = 0u;
                    remote_claimed_any[i_out] = 1u;
                }
            }
        }
    }

    bool ensure_prefill_lent(GpuStage& st, std::string& err) {
        if (!st.prefill_uses_borrow || st.prefill_lent) return true;
        if (!apply_pending_adapt(/*wait=*/true, err)) return false;
        const strata::core::OnDevice on_dev(st.device);
        if (!st.ver.wait_commit(err)) return false;
        if (cudaStreamSynchronize(st.ver.stream()) != cudaSuccess) {
            err = "strata_runtime: prefill lend ver sync failed";
            (void) cudaGetLastError();
            return false;
        }
        if (st.adapt_stream && cudaStreamSynchronize(st.adapt_stream) != cudaSuccess) {
            err = "strata_runtime: prefill lend adapt sync failed";
            (void) cudaGetLastError();
            return false;
        }
        st.lent_entries.clear();
        for (int32_t l = st.lb; l < st.le; ++l) {
            const size_t base = (size_t) l * (size_t) g_.n_expert;
            for (int32_t e = 0; e < (int32_t) g_.n_expert; ++e) {
                const int32_t slot = host_res_[base + (size_t) e];
                if (slot >= st.borrow_first_slot) {
                    st.lent_entries.push_back({l, e, slot});
                    host_res_[base + (size_t) e] = strata::core::kNotResident;
                }
            }
        }
        if (cudaMemcpy(st.d_res, host_res_.data(), host_res_.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "strata_runtime: prefill lend residency upload failed";
            (void) cudaGetLastError();
            return false;
        }
        void* borrow_ptr = st.xcache.device_slot(st.borrow_first_slot);
        if (!st.prefill_borrow_inited) {
            const bool need_ext = (!st.is_first || !st.is_last);
            if (need_ext) st.prefill.set_external_handoff(nullptr, nullptr);
            if (!st.prefill.init(st.wt, g_, st.ss, &file_src_, &st.xcache, host_res_.data(), pf_chunk_,
                                 st.ver.stream(), err, borrow_ptr, st.borrow_bytes)) {
                if (need_ext) st.prefill.clear_external_handoff();
                return false;
            }
            if (need_ext) st.prefill.clear_external_handoff();
#if defined(STRATA_HAVE_DFLASH2)
            if (has_df2_ && st.tap_count > 0) {
                if (!st.prefill.reserve_taps(df2_.tap_layers(), std::max<int64_t>(2048, pf_chunk_), g_.n_embd, err, df2_block_input_)) {
                    return false;
                }
            } else if (has_tap_export_ && st.tap_count > 0) {
                if (!st.prefill.reserve_taps(export_tap_layers_, std::max<int64_t>(2048, pf_chunk_), g_.n_embd, err, export_tap_block_input_)) {
                    return false;
                }
            }
#endif
            st.prefill_borrow_inited = true;
        } else {
            if (!st.prefill.relayout(pf_chunk_, borrow_ptr, st.borrow_bytes, err)) {
                return false;
            }
        }
        st.prefill_lent = true;
        return true;
    }

    bool ensure_prefill_returned(GpuStage& st, std::string& err) {
        if (!st.prefill_uses_borrow || !st.prefill_lent) return true;
        const strata::core::OnDevice on_dev(st.device);
        if (!st.prefill.idle(err)) return false;
        if (!st.xcache.scrub_loan_boundary(st.borrow_first_slot, err)) return false;
        const auto& elay = strata::kernels::cpu::expert_layout();
        std::vector<const GpuStage::LentSlotEntry*> resident_lent;
        std::vector<const GpuStage::LentSlotEntry*> cold_lent;
        std::vector<std::pair<int32_t, int32_t>> cold_pairs;
        resident_lent.reserve(st.lent_entries.size());
        cold_lent.reserve(st.lent_entries.size());
        cold_pairs.reserve(st.lent_entries.size());
        for (const auto& le : st.lent_entries) {
            if (file_src_.has_resident(le.layer, le.expert)) {
                resident_lent.push_back(&le);
            } else {
                cold_lent.push_back(&le);
                cold_pairs.emplace_back(le.layer, le.expert);
            }
        }
        auto refill_one = [&](const GpuStage::LentSlotEntry& le) -> bool {
            strata::core::BlobPart parts[3];
            const int np = file_src_.blob_parts(le.layer, le.expert, parts);
            bool ok = false;
            if (np > 0) {
                ok = st.xcache.fill_slot_queued_parts(le.slot, parts, np, err);
            } else {
                const uint8_t* bp = file_src_.blob_stable(le.layer, le.expert);
                if (!bp) {
                    err = "strata_runtime: prefill return refill read failed";
                    return false;
                }
                ok = st.xcache.fill_slot_queued(le.slot, bp, err, (int64_t) elay.blob_bytes(le.layer));
                if (ok) file_src_.note_async_read(bp, nullptr);
            }
            if (!ok) return false;
            host_res_[(size_t) le.layer * (size_t) g_.n_expert + (size_t) le.expert] = le.slot;
            return true;
        };
        // Refill RAM-backed lent slots first (zero disk I/O), while optionally prefetching the first cold batch.
        const int64_t n_cold = static_cast<int64_t>(cold_pairs.size());
        int64_t cold_advise_ahead = 0;
        if (n_cold > 0 && !file_src_.unbuffered()) {
            const std::string fa_env = detail::get_env_copy("STRATA_FILL_AHEAD");
            cold_advise_ahead = fa_env.empty() ? 256 : std::max(0, std::atoi(fa_env.c_str()));
            if (cold_advise_ahead > 0 &&
                !file_src_.advise_pairs(cold_pairs.data(), std::min<int64_t>(cold_advise_ahead, n_cold))) {
                cold_advise_ahead = 0;
            }
        }
        std::future<void> cold_ahead;
        struct ColdPrefetchGuard {
            std::future<void>& f;
            ~ColdPrefetchGuard() {
                if (f.valid()) f.wait();
            }
        } cold_guard{cold_ahead};
        auto read_cold_batch = [&](int64_t at) {
            file_src_.prefetch_pairs(cold_pairs.data() + at, std::min<int64_t>(64, n_cold - at));
        };
        if (n_cold > 0 && file_src_.unbuffered() && !resident_lent.empty()) {
            cold_ahead = std::async(std::launch::async, [&read_cold_batch]() {
                strata::aux_cpus::pin_current_thread();
                read_cold_batch(0);
            });
        }
        for (const GpuStage::LentSlotEntry* le : resident_lent) {
            if (!refill_one(*le)) return false;
        }
        for (int64_t ci = 0; ci < n_cold; ++ci) {
            if (file_src_.unbuffered() && (ci % 64) == 0) {
                if (cold_ahead.valid()) cold_ahead.get();
                else read_cold_batch(ci);
                if (ci + 64 < n_cold) {
                    cold_ahead = std::async(std::launch::async, [&read_cold_batch](int64_t b) {
                        strata::aux_cpus::pin_current_thread();
                        read_cold_batch(b);
                    }, ci + 64);
                }
            } else if (cold_advise_ahead > 0 && ci > 0 && (ci % 64) == 0 && ci + cold_advise_ahead - 64 < n_cold) {
                const int64_t at = ci + cold_advise_ahead - 64;
                (void) file_src_.advise_pairs(cold_pairs.data() + at, std::min<int64_t>(64, n_cold - at));
            }
            if (!refill_one(*cold_lent[static_cast<size_t>(ci)])) return false;
        }
        if (cold_ahead.valid()) cold_ahead.get();
        if (!st.xcache.sync_queued(err)) return false;
        if (cudaMemcpy(st.d_res, host_res_.data(), host_res_.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "strata_runtime: prefill return residency upload failed";
            (void) cudaGetLastError();
            return false;
        }
        st.lent_entries.clear();
        st.prefill_lent = false;
        return true;
    }

    bool ensure_all_prefill_returned(std::string& err) {
        for (auto& st_ptr : stages_) {
            if (!ensure_prefill_returned(*st_ptr, err)) return false;
        }
        return true;
    }

    bool any_prefill_lent() const {
        for (const auto& st_ptr : stages_) {
            if (st_ptr->prefill_lent) return true;
        }
        return false;
    }

    void accumulate_disabled_adapt_ema() {
        if (remote_turn_swap_enabled_ && !dispatch_.usage.empty() &&
            ema_turn_heat_.size() == dispatch_.usage.size()) {
            for (size_t i = 0; i < dispatch_.usage.size(); ++i) {
                if (dispatch_.usage[i] > 0.0f) {
                    ema_turn_heat_[i] += dispatch_.usage[i];
                    ema_dirty_ = true;
                    dispatch_.usage[i] *= adapt_decay_;
                }
            }
        }
    }

    // Runs adaptive Phase 0 (RAM promotion) + Phase 1 (VRAM swaps with copy_blobs + adapt_ev).
    // Safe to invoke on background `adapt_thr` while `ver.commit()` and `df2_.draft()`/`mtp_->draft_long()`
    // run on the main thread: touches ONLY `usage_snap`, `adapt_heat_`, `ema_turn_heat_`, `file_src_`,
    // `host_res_`, `pending_adapt_`, `dispatch_.res_dirty*`, and `st.adapt_stream`/`st.adapt_ev`.
    bool execute_adapt_work(const std::vector<float>& usage_snap, int64_t round_num,
                            bool sync_mode, std::string& err) {
        if (!pending_adapt_.empty()) {
            return true;
        }
        const size_t n_total = usage_snap.size();
        const bool track_ema =
            (!ema_profile_path_.empty() || remote_turn_swap_enabled_) && ema_turn_heat_.size() == n_total;
        for (size_t i = 0; i < n_total; ++i) {
            if (usage_snap[i] > 0.0f) {
                adapt_heat_[i] += static_cast<double>(usage_snap[i]);
                if (track_ema) {
                    ema_turn_heat_[i] += usage_snap[i];
                    ema_dirty_ = true;
                }
            }
        }

        // Phase 0: 2-tier RAM promotion (cold file -> stage buffer -> pinned RAM complement).
        // Exclude remote-held experts and skip Phase 0 when no swaps can run.
        {
            const int32_t ram_adapt_file_cap = ram_adapt_file_cap_;
            static const int32_t ram_adapt_burst_cap = [] {
                const std::string e = detail::get_env_copy("STRATA_RAM_ADAPT_BURST");
                return !e.empty() ? std::max(0, std::atoi(e.c_str())) : 0;
            }();
            const bool can_stage_blobs = file_src_.stages_blobs();
            auto is_remote_held = [&](int32_t l, int32_t e) -> bool {
                for (const auto& rem : acrd_remotes_) {
                    if (rem && rem->active() && rem->holds(l, e)) return true;
                }
                for (int ri = 0; ri < dispatch_.remote_count; ++ri) {
                    if (dispatch_.remote[ri] != nullptr && dispatch_.remote[ri]->holds(l, e)) return true;
                }
                return false;
            };
            std::vector<detail::RamAdaptSwap> rswaps;
            size_t high_demand = 0;
            detail::select_ram_adapt_swaps(
                first_layer_, end_layer_, static_cast<int32_t>(g_.n_expert),
                usage_snap, host_res_,
                [&](int32_t l, int32_t e) { return file_src_.has_resident(l, e); },
                is_remote_held,
                ram_adapt_file_cap, ram_adapt_burst_cap, ema_loaded_updates_,
                can_stage_blobs, rswaps, high_demand);
            if (!rswaps.empty()) {
                const detail::RamAdaptBudget eff_budget =
                    detail::compute_ram_adapt_budget(ram_adapt_file_cap, ram_adapt_burst_cap, high_demand, ema_loaded_updates_);
                if (eff_budget.file_cap > 0 || can_stage_blobs) {
                    std::sort(rswaps.begin(), rswaps.end(),
                              [](const detail::RamAdaptSwap& a, const detail::RamAdaptSwap& b) { return a.gain > b.gain; });
                    int32_t file_left = eff_budget.file_cap;
                    for (const detail::RamAdaptSwap& x : rswaps) {
                        if (file_src_.replace_resident_staged(x.layer, x.in, x.out)) continue;
                        if (file_left > 0) {
                            if (file_src_.replace_resident(x.layer, x.in, x.out)) {
                                --file_left;
                            }
                        }
                    }
                }
            }
        }

        // Phase 1: VRAM <-> RAM adaptive swaps across stages (upstream generate.cpp:27056-27255).
        struct Swap {
            float   gain = 0.0f;
            size_t  stage_idx = 0;
            int32_t layer = 0;
            int32_t in = 0;
            int32_t out = 0;
            int32_t slot = -1;
            bool    exchange = false;
            int64_t q = -1;
        };
        constexpr float kMinU = 2.0f;
        constexpr float kMinGain = 1.5f;
        const auto& elay = strata::kernels::cpu::expert_layout();
        const int64_t ex_cap = file_src_.exchange_capacity();

        std::vector<Swap> swaps;
        std::vector<std::pair<float, int32_t>> cand, vict;
        for (size_t si = 0; si < stages_.size(); ++si) {
            GpuStage& st = *stages_[si];
            if (!st.adapt_stream || !st.adapt_ev || st.fully_resident) continue;
            for (int32_t l = st.lb; l < st.le; ++l) {
                cand.clear();
                vict.clear();
                const float* u = usage_snap.data() + static_cast<size_t>(l) * static_cast<size_t>(g_.n_expert);
                const int32_t* r = host_res_.data() + static_cast<size_t>(l) * static_cast<size_t>(g_.n_expert);
                for (int32_t e = 0; e < static_cast<int32_t>(g_.n_expert); ++e) {
                    if (r[e] < 0) {
                        if (u[e] >= kMinU && file_src_.has_resident(l, e)) {
                            cand.emplace_back(u[e], e);
                        }
                    } else {
                        vict.emplace_back(u[e], e);
                    }
                }
                if (cand.empty() || vict.empty()) continue;
                std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                const size_t nc = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + static_cast<ptrdiff_t>(nc), vict.end(),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < nc; ++i) {
                    if (cand[i].first < vict[i].first + kMinGain) break;
                    const int32_t slot = r[vict[i].second];
                    if (slot < 0) continue;
                    swaps.push_back(Swap{cand[i].first - vict[i].first, si, l, cand[i].second, vict[i].second, slot, false, -1});
                }
            }
        }

        if (!swaps.empty()) {
            std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
            if (static_cast<int32_t>(swaps.size()) > adapt_swaps_) {
                swaps.resize(static_cast<size_t>(adapt_swaps_));
            }

            // Stage D2H exchanges across all stages sharing the single FileExpertSource exchange pool.
            int64_t next_q = 0;
            std::vector<uint8_t> stage_has_d2h(stages_.size(), 0u);
            std::vector<Swap> kept;
            kept.reserve(swaps.size());
            for (Swap& s : swaps) {
                const bool need_ex = file_src_.has_resident(s.layer, s.in) && !file_src_.has_resident(s.layer, s.out);
                if (need_ex) {
                    if (next_q >= ex_cap) continue;
                    uint8_t* ex_buf = file_src_.exchange_buffer(next_q, s.layer);
                    if (!ex_buf) continue;
                    GpuStage& st = *stages_[s.stage_idx];
                    const strata::core::OnDevice on_dev(st.device);
                    const size_t nb = static_cast<size_t>(elay.blob_bytes(s.layer));
                    if (cudaMemcpyAsync(ex_buf, st.xcache.device_slot(s.slot), nb,
                                        cudaMemcpyDeviceToHost, st.adapt_stream) != cudaSuccess) {
                        err = std::string("strata_runtime: adapt D2H exchange copy failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    stage_has_d2h[s.stage_idx] = 1u;
                    s.exchange = true;
                    s.q = next_q++;
                }
                kept.push_back(s);
            }
            if (next_q > 0) {
                for (size_t si = 0; si < stages_.size(); ++si) {
                    if (!stage_has_d2h[si]) continue;
                    GpuStage& st = *stages_[si];
                    const strata::core::OnDevice on_dev(st.device);
                    if (cudaStreamSynchronize(st.adapt_stream) != cudaSuccess) {
                        err = std::string("strata_runtime: adapt D2H exchange sync failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }
                for (const Swap& s : kept) {
                    if (s.exchange && !file_src_.stage_exchange(s.layer, s.in, s.out, s.q)) {
                        err = "strata_runtime: adapt stage_exchange failed";
                        return false;
                    }
                }
                pending_adapt_has_exchanges_ = true;
            }

            // Submit batched H2D uploads per stage via `strata::core::copy_blobs` and record `adapt_ev`.
            int32_t total_submitted = 0;
            std::vector<void*> cp_dst;
            std::vector<const void*> cp_src;
            std::vector<size_t> cp_bytes;
            for (size_t si = 0; si < stages_.size(); ++si) {
                GpuStage& st = *stages_[si];
                if (!st.adapt_stream || !st.adapt_ev || st.fully_resident) continue;
                cp_dst.clear();
                cp_src.clear();
                cp_bytes.clear();
                std::vector<const Swap*> stage_swaps;
                for (const Swap& s : kept) {
                    if (s.stage_idx != si) continue;
                    const uint8_t* b = file_src_.resident_blob(s.layer, s.in);
                    if (!b) continue;
                    cp_dst.push_back(st.xcache.device_slot(s.slot));
                    cp_src.push_back(b);
                    cp_bytes.push_back(static_cast<size_t>(elay.blob_bytes(s.layer)));
                    stage_swaps.push_back(&s);
                }
                if (stage_swaps.empty()) continue;

                const strata::core::OnDevice on_dev(st.device);
                const cudaError_t ce = strata::core::copy_blobs(
                    cp_dst.data(), cp_src.data(), cp_bytes.data(), cp_dst.size(),
                    st.adapt_stream, dma_batch_mode_);
                if (ce != cudaSuccess) {
                    err = std::string("strata_runtime: adapt H2D copy_blobs failed: ") + cudaGetErrorString(ce);
                    (void) cudaGetLastError();
                    return false;
                }
                if (cudaEventRecord(st.adapt_ev, st.adapt_stream) != cudaSuccess) {
                    err = std::string("strata_runtime: adapt cudaEventRecord failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                st.adapt_ev_pending = true;

                for (const Swap* sp_ptr : stage_swaps) {
                    const Swap& s = *sp_ptr;
                    const size_t out_idx = static_cast<size_t>(s.layer) * static_cast<size_t>(g_.n_expert) + static_cast<size_t>(s.out);
                    const size_t in_idx  = static_cast<size_t>(s.layer) * static_cast<size_t>(g_.n_expert) + static_cast<size_t>(s.in);
                    host_res_[out_idx] = strata::core::kNotResident;
                    if (dispatch_.evict_sync) {
                        dispatch_.res_dirty_idx.push_back(static_cast<int32_t>(out_idx));
                        dispatch_.res_dirty = true;
                    }
                    pending_adapt_.push_back(PendingAdaptEntry{
                        si, static_cast<int32_t>(in_idx), s.slot, s.layer, s.out, s.in});
                    ++total_submitted;
                }
            }
            if (total_submitted > 0) {
                pending_adapt_age_ = 0;
                adapt_total_swaps_ += total_submitted;
                profile_dirty_ = true;
                if (sync_mode) {
                    if (!apply_pending_adapt(/*wait=*/true, err)) return false;
                }
            } else if (pending_adapt_has_exchanges_) {
                (void) file_src_.commit_exchanges();
                pending_adapt_has_exchanges_ = false;
            }
        }

        if ((round_num % 16) == 0) {
            const int64_t hits = dispatch_.cache_hits;
            const int64_t total = dispatch_.cache_hits + dispatch_.cache_refused + dispatch_.offload_entries;
            const double pct = total > 0 ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
            std::fprintf(stderr,
                         "strata_runtime: adapt round=%lld total_swaps=%lld ram_adapt=%lld(%lld staged) "
                         "vram_hit=%lld/%lld (%.1f%%) pcie_exp=%lld ram_rd=%lld file_rd=%lld\n",
                         (long long) round_num, (long long) adapt_total_swaps_,
                         (long long) file_src_.ram_adapts(), (long long) file_src_.ram_staged(),
                         (long long) hits, (long long) total, pct,
                         (long long) dispatch_.pcie_experts,
                         (long long) file_src_.ram_reads(), (long long) file_src_.file_reads());
            if (round_num == 32 && initial_profile_.empty()) {
                save_learned_profile_if_dirty();
            }
        }
        return true;
    }

    // Launch background `adapt_thr_` (or queue `adapt_sync_pending_` when STRATA_ADAPT_SYNC=1)
    // whenever `adapt_round_ % adapt_every_ == 0`. Used by both `stage_output_step()` (overlapping
    // with `ver.commit()` + drafter) and non-final `forward()` (overlapping with Tail + LAN RTT).
    void launch_adapt_round_if_due() {
        if (adapt_thr_.joinable()) {
            adapt_thr_.join();
        }
        adapt_thr_ok_ = true;
        adapt_thr_err_.clear();
        adapt_sync_pending_ = false;
        adapt_sync_usnap_.clear();
        adapt_sync_round_ = 0;

        if (dispatch_.usage.empty()) return;
        const bool adapt_eligible =
            adapt_any_enabled_ && adapt_swaps_ > 0 && adapt_every_ > 0 &&
            !any_prefill_lent() && file_src_.complement_ready();
        if (!adapt_eligible) {
            accumulate_disabled_adapt_ema();
            return;
        }
        ++adapt_round_;
        const int64_t round_snap = adapt_round_;
        if (!pending_adapt_.empty() || (adapt_round_ % adapt_every_) != 0) {
            return;
        }
        std::vector<float> usnap = dispatch_.usage;
        for (float& v : dispatch_.usage) v *= adapt_decay_;
        if (adapt_sync_) {
            adapt_sync_pending_ = true;
            adapt_sync_usnap_ = std::move(usnap);
            adapt_sync_round_ = round_snap;
            return;
        }
        try {
            adapt_thr_ = std::thread([this, u = std::move(usnap), round_snap]() {
                strata::platform::name_this_thread("strata-adapt");
                strata::aux_cpus::pin_current_thread();
                try {
                    adapt_thr_ok_ = execute_adapt_work(u, round_snap, /*sync_mode=*/false, adapt_thr_err_);
                } catch (const std::exception& e) {
                    adapt_thr_err_ = std::string("strata_runtime: adapt thread exception: ") + e.what();
                    adapt_thr_ok_ = false;
                } catch (...) {
                    adapt_thr_err_ = "strata_runtime: unknown exception in adapt thread";
                    adapt_thr_ok_ = false;
                }
            });
        } catch (const std::exception& e) {
            adapt_thr_err_ = std::string("strata_runtime: failed to spawn adapt thread: ") + e.what();
            adapt_thr_ok_ = false;
        } catch (...) {
            adapt_thr_err_ = "strata_runtime: unknown error spawning adapt thread";
            adapt_thr_ok_ = false;
        }
    }

    // Join any in-flight background `adapt_thr_` (or run queued `adapt_sync_pending_`) and
    // surface any failure. Must be called before `tick_pending_adapt()`, `apply_pending_adapt()`,
    // `reset()`, `save_state()`, `restore_state()`, `finalize_turn()`, or `run_prefill_tokens()`.
    bool finish_adapt_round(std::string& err) {
        if (adapt_thr_.joinable()) {
            adapt_thr_.join();
        }
        if (!adapt_thr_ok_) {
            err = adapt_thr_err_.empty() ? "strata_runtime: adaptive refill failed" : adapt_thr_err_;
            adapt_thr_ok_ = true;
            adapt_thr_err_.clear();
            adapt_sync_pending_ = false;
            adapt_sync_usnap_.clear();
            adapt_sync_round_ = 0;
            return false;
        }
        adapt_thr_err_.clear();
        if (adapt_sync_pending_) {
            std::vector<float> usnap = std::move(adapt_sync_usnap_);
            const int64_t round_snap = adapt_sync_round_;
            adapt_sync_pending_ = false;
            adapt_sync_usnap_.clear();
            adapt_sync_round_ = 0;
            if (!execute_adapt_work(usnap, round_snap, /*sync_mode=*/true, err)) {
                return false;
            }
        }
        return true;
    }

    bool run_verifier(int T, const int32_t* tokens, int64_t pos0, int32_t* out, std::string& err,
                      bool window_invariant = false) {
        if (!ensure_all_prefill_returned(err)) return false;
        if (mtp_pending_copy_in_flight_ && has_mtp_ && mtp_pending_ev_ != nullptr && !stages_.empty()) {
            const strata::core::OnDevice on_tail(tail_device_);
            if (cudaStreamWaitEvent(stages_.back()->ver.stream(), mtp_pending_ev_, 0) != cudaSuccess) {
                err = std::string("strata_runtime: MTP pending copy stream order failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            mtp_pending_copy_in_flight_ = false;
        }
        dispatch_.failed = false;
        dispatch_.fail = nullptr;
        const auto single_fn = window_invariant ? verify_pool_invariant_cb : verify_pool_cb;
        const auto split_fn  = window_invariant ? verify_pool_split_invariant_cb : verify_pool_split_cb;
        const bool ok = (stages_.size() == 1)
            ? stages_[0]->ver.run(T, tokens, pos0, single_fn, &single_dispatch_, out, err)
            : stages_[0]->ver.run(T, tokens, pos0, split_fn, &split_dispatch_, out, err);
        if (!ok || dispatch_.failed) {
            for (auto& rem : acrd_remotes_) {
                if (rem) rem->drain_inflight();
            }
            if (!ok) return false;
            err = dispatch_.fail ? dispatch_.fail : "strata_runtime: expert pool dispatch failed";
            return false;
        }
        return true;
    }

    bool ensure_pf_mid_buffers(size_t need_floats, std::string& err) {
        if (pf_mid_buf_[0] != nullptr && pf_mid_buf_[1] != nullptr && pf_mid_floats_ >= need_floats) {
            return true;
        }
        for (int i = 0; i < 2; ++i) {
            if (pf_mid_buf_[i]) { cudaFreeHost(pf_mid_buf_[i]); pf_mid_buf_[i] = nullptr; }
        }
        pf_mid_floats_ = 0;
        const size_t bytes = need_floats * sizeof(float);
        for (int i = 0; i < 2; ++i) {
            if (cudaHostAlloc((void**) &pf_mid_buf_[i], bytes, cudaHostAllocPortable) != cudaSuccess) {
                err = "strata_runtime: multi-GPU prefill staging cudaHostAlloc failed";
                (void) cudaGetLastError();
                for (int j = 0; j < i; ++j) { cudaFreeHost(pf_mid_buf_[j]); pf_mid_buf_[j] = nullptr; }
                return false;
            }
        }
        pf_mid_floats_ = need_floats;
        return true;
    }

    bool alloc_ho_pf_local_taps_buf(uint32_t rows, float*& out_ptr, std::string& err) {
        out_ptr = nullptr;
        const size_t n_local = tap_plan_.local_slots.size();
        if (n_local == 0 || rows == 0) return true;
        const strata::core::OnDevice on_tail(tail_device_);
        const size_t bytes = static_cast<size_t>(rows) * n_local * static_cast<size_t>(g_.n_embd) * sizeof(float);
        if (cudaMalloc((void**) &out_ptr, bytes) != cudaSuccess) {
            out_ptr = nullptr;
            err = "strata_runtime: HeadOutput prefill local tap buffer cudaMalloc failed";
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    void free_ho_pf_local_taps_buf(float* ptr) {
        if (ptr == nullptr) return;
        const strata::core::OnDevice on_tail(tail_device_);
        cudaFree(ptr);
    }

    void clear_ho_pf_local_taps_queue() {
        ho_pf_local_taps_queue_.clear_queue_recycle(
            [this](float* p) { free_ho_pf_local_taps_buf(p); });
    }

    void release_all_ho_pf_local_taps() {
        ho_pf_local_taps_queue_.release_all(
            [this](float* p) { free_ho_pf_local_taps_buf(p); });
    }

    bool capture_ho_prefill_local_taps_device(float* dst_base, uint32_t dst_cap_rows,
                                              int32_t src_dev, cudaStream_t stream,
                                              const float* taps_dev, int64_t rows,
                                              int32_t local_slot0, int32_t nt,
                                              int64_t dst_row0, uint32_t total_rows,
                                              std::string& err) {
        const size_t n_local = tap_plan_.local_slots.size();
        if (n_local == 0 || rows <= 0 || nt <= 0) return true;
        if (dst_base == nullptr || taps_dev == nullptr || local_slot0 < 0 ||
            static_cast<size_t>(local_slot0 + nt) > n_local ||
            dst_row0 < 0 || dst_row0 + rows > static_cast<int64_t>(total_rows) ||
            total_rows > dst_cap_rows) {
            err = "strata_runtime: HeadOutput prefill local tap bounds invalid";
            return false;
        }
        const strata::core::OnDevice on_src(src_dev);
        const size_t N = static_cast<size_t>(g_.n_embd);
        const size_t w_bytes = static_cast<size_t>(nt) * N * sizeof(float);
        const size_t dst_pitch = n_local * N * sizeof(float);
        float* dst = dst_base +
                     (static_cast<size_t>(dst_row0) * n_local + static_cast<size_t>(local_slot0)) * N;
        cudaError_t ce = cudaMemcpy2DAsync(dst, dst_pitch, taps_dev, w_bytes, w_bytes,
                                           static_cast<size_t>(rows), cudaMemcpyDefault, stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            err = std::string("strata_runtime: HeadOutput prefill local tap D2D copy failed: ") +
                  cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool wait_mtp_pending_copy(cudaStream_t dst_stream, std::string& err) {
        if (mtp_pending_copy_in_flight_ && has_mtp_ && mtp_pending_ev_ != nullptr && !stages_.empty()) {
            const strata::core::OnDevice on_tail(tail_device_);
            if (cudaStreamWaitEvent(dst_stream, mtp_pending_ev_, 0) != cudaSuccess) {
                err = std::string("strata_runtime: MTP pending copy stream order failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            mtp_pending_copy_in_flight_ = false;
        }
        return true;
    }

    // Standalone GPU output head on Stage 0 (`HeadOutput`):
    // Uploads `hidden_in_f32` ([T][hc * n_embd]) -> `ho_R_dev_`, folds `output_hc_*`,
    // runs `NativeHead` + sampling/spec_q on `tail_device_`, and writes `out_tokens[0..T-1]`.
    bool eval_head_output_tokens(const float* hidden_in_f32, int32_t T, int64_t pos0,
                                 const uint32_t* window_tokens, bool is_prefill_final,
                                 const SamplingConfig& sampling, int32_t n_spec_q,
                                 int32_t* out_tokens, strata::kernels::SamplerParams& out_sp,
                                 std::string& err) {
        if (!native_head_.loaded()) {
            err = "strata_runtime: HeadOutput NativeHead is not loaded";
            return false;
        }
        if (T <= 0 || T > max_window_ || hidden_in_f32 == nullptr || out_tokens == nullptr) {
            err = "strata_runtime: HeadOutput invalid evaluation arguments";
            return false;
        }
        GpuStage& st = *stages_.back();
        const strata::core::OnDevice on_tail(tail_device_);
        cudaStream_t cs = st.ver.stream();
        if (!wait_mtp_pending_copy(cs, err)) return false;

        const size_t N = static_cast<size_t>(g_.n_embd);
        const size_t HC = static_cast<size_t>(g_.hc);
        const size_t row_w = HC * N;
        if (cudaMemcpyAsync(ho_R_dev_, hidden_in_f32,
                            static_cast<size_t>(T) * row_w * sizeof(float),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = std::string("strata_runtime: HeadOutput hidden H2D copy failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }

        // 1. Final hyper-connection fold (`output_hc_*`: [T][hc * n_embd] -> [T][n_embd]).
        const strata::core::WeightRef* hn = st.wt.find("output_hc_norm.weight");
        const strata::core::WeightRef* hd = st.wt.find("output_hc_down.weight");
        const strata::core::WeightRef* hu = st.wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) {
            err = "strata_runtime: HeadOutput missing output_hc_* weight(s)";
            return false;
        }
        constexpr float kHeadRmsEps = 1e-6f;
        const bool use_fused = strata::kernels::fused_gr_supported(g_.n_embd, g_.hc, g_.hc_lr) &&
                               (hn->kind == strata::core::WeightKind::F32);
        if (use_fused) {
            const bool mix_q8 = (hd->hc_q8 != nullptr && hu->hc_q8 != nullptr);
            const int h_step = strata::kernels::kFusedGrMaxT;
            for (int h0 = 0; h0 < T; h0 += h_step) {
                const int HT = std::min<int>(T - h0, h_step);
                strata::kernels::FusedGrArgs fa[strata::kernels::kFusedGrMaxT];
                for (int t = h0; t < h0 + HT; ++t) {
                    strata::kernels::FusedGrArgs& a = fa[t - h0];
                    a.R        = ho_R_dev_ + static_cast<size_t>(t) * row_w;
                    a.R_out    = ho_R_dev_ + static_cast<size_t>(t) * row_w;
                    a.apply    = false;
                    a.w_norm   = static_cast<const float*>(hn->data);
                    a.w_down   = static_cast<const uint16_t*>(hd->data);
                    a.w_up     = static_cast<const uint16_t*>(hu->data);
                    a.w_inject = nullptr;
                    if (mix_q8) {
                        a.q8_down = static_cast<const uint8_t*>(hd->hc_q8);
                        a.q8_up   = static_cast<const uint8_t*>(hu->hc_q8);
                    }
                    a.eps   = kHeadRmsEps;
                    a.lo    = ho_lo_dev_ + static_cast<size_t>(t) * static_cast<size_t>(g_.hc_lr);
                    a.rs    = ho_rs_dev_ + static_cast<size_t>(t) * HC;
                    a.mixed = ho_mixed_dev_ + static_cast<size_t>(t) * N;
                }
                (void) strata::kernels::fused_gr_read_multi(fa, HT, ho_xn_dev_ + static_cast<size_t>(h0) * row_w, cs);
            }
        } else {
            for (int t = 0; t < T; ++t) {
                strata::core::BlockBuffers bb = st.ss.block;
                bb.R = ho_R_dev_ + static_cast<size_t>(t) * row_w;
                bb.mixed = ho_mixed_dev_ + static_cast<size_t>(t) * N;
                if (!strata::core::lm_head_mix(st.wt, g_, bb, cs, err)) {
                    return false;
                }
            }
        }

        // 2. Build sampler parameters and optional repeat-penalty history rows.
        strata::kernels::SamplerParams sp{};
        const bool has_penalty = (sampling.repeat_penalty != 1.0f && sampling.recent_tokens != nullptr && sampling.n_recent > 0);
        sp.greedy         = (sampling.temperature <= 0.0f);
        sp.temperature    = sp.greedy ? 0.0f : sampling.temperature;
        sp.top_k          = (sampling.top_k > 0) ? static_cast<int>(sampling.top_k) : 0;
        sp.top_p          = (sampling.top_p > 0.0f) ? sampling.top_p : 1.0f;
        sp.min_p          = (sampling.min_p > 0.0f) ? sampling.min_p : 0.0f;
        sp.penalty_repeat = has_penalty ? sampling.repeat_penalty : 1.0f;
        sp.penalty_last_n = has_penalty ? static_cast<int>(std::min<size_t>(sampling.n_recent + static_cast<size_t>(T),
                                                                            static_cast<size_t>(kMaxPenaltyHist)))
                                        : 0;
        sp.seed           = sampling.seed;
        sp.counter        = static_cast<uint64_t>(pos0);
        out_sp = sp;

        const int32_t* hist_ptr = nullptr;
        int hist_len = 0;
        if (has_penalty) {
            hist_len = sp.penalty_last_n;
            detail::build_window_penalty_rows(sampling.recent_tokens, sampling.n_recent,
                                              window_tokens, T, is_prefill_final, hist_len, hist_host_.data());
            if (cudaMemcpyAsync(hist_dev_, hist_host_.data(),
                                static_cast<size_t>(T) * static_cast<size_t>(hist_len) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = "strata_runtime: HeadOutput penalty history H2D copy failed";
                (void) cudaGetLastError();
                return false;
            }
            hist_ptr = hist_dev_;
        }

        // 3. Quantize mixed activations and run NativeHead + argmax / sampling.
        const bool sampled = !sp.greedy && sp.temperature > 0.0f;
        const bool need_full_logits = sampled || has_penalty;
        try {
            strata::kernels::native_quantize_q8_1(ho_mixed_dev_, ho_xq_dev_, static_cast<int>(N), T, cs);
            bool bitplane_done = false;
            if (!need_full_logits && native_head_.bitplane() != nullptr && T <= 16 &&
                (native_head_.type() == 8 || native_head_.type() == 14 || T >= 4)) {
                bitplane_done = strata::kernels::vhead_bitplane_argmax(
                    native_head_.bitplane(), ho_xq_dev_, T, ho_out_dev_, cs);
            }
            if (!bitplane_done) {
                if (T >= 2 && strata::kernels::native_mmvq_il_supported(native_head_.type(), T, static_cast<int>(g_.n_vocab))) {
                    strata::kernels::native_q8_1_interleave(ho_xq_dev_, ho_xil_dev_, static_cast<int>(N), T, cs);
                    strata::kernels::native_mmvq_il(native_head_.type(), native_head_.weights(),
                                                    ho_xq_dev_, ho_xil_dev_, ho_logits_dev_,
                                                    static_cast<int>(N), static_cast<int>(g_.n_vocab), T, cs);
                } else {
                    strata::kernels::native_mmvq(native_head_.type(), native_head_.weights(),
                                                 ho_xq_dev_, ho_logits_dev_,
                                                 static_cast<int>(N), static_cast<int>(g_.n_vocab), T, cs);
                }
                if (!need_full_logits) {
                    if (strata::kernels::argmax_rows_wanted() && ho_arg_scratch_dev_ != nullptr) {
                        strata::kernels::argmax_rows(ho_logits_dev_, T, static_cast<int>(g_.n_vocab),
                                                     ho_arg_scratch_dev_, ho_out_dev_, cs);
                    } else {
                        strata::kernels::SamplerParams gsp{};
                        gsp.greedy = true;
                        gsp.temperature = 0.0f;
                        strata::kernels::sample_tokens(ho_logits_dev_, T, static_cast<int>(g_.n_vocab),
                                                       nullptr, 0, gsp, ho_out_dev_, cs);
                    }
                } else {
                    bool judged = false;
                    if (sampled && n_spec_q > 0 && T > 1 && T <= strata::kernels::kVerifyMaxT &&
                        has_mtp_ && mtp_ && mtp_->spec_q() != nullptr && window_tokens != nullptr) {
                        if (ho_spec_dev_ == nullptr &&
                            cudaMalloc((void**) &ho_spec_dev_,
                                       static_cast<size_t>(strata::kernels::kVerifyMaxT) *
                                           static_cast<size_t>(1 + strata::core::kSpecQStride) * sizeof(int32_t)) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ho_spec_dev_ = nullptr;
                        }
                        if (ho_spec_dev_ != nullptr) {
                            const int nq = std::min<int>(n_spec_q, T - 1);
                            std::vector<int32_t> dtok_host(static_cast<size_t>(T - 1));
                            for (int i = 0; i < T - 1; ++i) {
                                dtok_host[static_cast<size_t>(i)] = static_cast<int32_t>(window_tokens[i + 1]);
                            }
                            int32_t* d_q = ho_spec_dev_ + strata::kernels::kVerifyMaxT;
                            if (cudaMemcpyAsync(ho_spec_dev_, dtok_host.data(),
                                                static_cast<size_t>(T - 1) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, cs) == cudaSuccess &&
                                cudaMemcpyAsync(d_q, mtp_->spec_q(),
                                                static_cast<size_t>(nq) * static_cast<size_t>(strata::core::kSpecQStride) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, cs) == cudaSuccess) {
                                judged = strata::kernels::sample_tokens_spec(
                                    ho_logits_dev_, T, static_cast<int>(g_.n_vocab),
                                    hist_ptr, hist_len, sp, ho_spec_dev_, d_q, nq, ho_out_dev_, cs);
                            }
                        }
                    }
                    if (!judged) {
                        strata::kernels::sample_tokens(ho_logits_dev_, T, static_cast<int>(g_.n_vocab),
                                                       hist_ptr, hist_len, sp, ho_out_dev_, cs);
                    }
                }
            }
        } catch (const std::exception& e) {
            err = std::string("strata_runtime: HeadOutput head projection failed: ") + e.what();
            return false;
        }

        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = std::string("strata_runtime: HeadOutput stream sync failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int t = 0; t < T; ++t) {
            out_tokens[t] = ((volatile int32_t*) ho_out_host_)[t];
        }
        return true;
    }

    // Feed host `hidden_rows_host` ([n_rows][hc * n_embd]) into MTP KV in large batched chunks
    // via a lazy VRAM/pinned staging buffer (falling back to `ho_R_dev_` under tight VRAM), skipping
    // cells strictly below `mtp_->first_needed()` while still notifying `note_prefill_tokens`.
    // When `save_last_as_pending` is true, feeds rows `[0..n_rows-2]` with `next_tok = token_ids[t+1]`
    // and saves row `n_rows - 1` into `mtp_pending_R_dev_`.
    bool feed_ho_mtp_prefill_rows(const float* hidden_rows_host, const uint32_t* token_ids,
                                  uint32_t n_rows, uint32_t position,
                                  bool save_last_as_pending, const int32_t* next_after_chunk,
                                  std::string& err) {
        if (!has_mtp_ || !mtp_ || n_rows == 0) return true;
        if (hidden_rows_host == nullptr) {
            err = "strata_runtime: HeadOutput MTP prefill feed requires hidden_in_f32";
            return false;
        }
        const strata::core::OnDevice on_tail(tail_device_);
        const size_t row_w = static_cast<size_t>(g_.hc) * static_cast<size_t>(g_.n_embd);
        const size_t row_bytes = row_w * sizeof(float);
        cudaStream_t mtp_s = mtp_->stream();
        const int32_t first_tok = token_ids ? static_cast<int32_t>(token_ids[0]) : 0;
        if (!flush_mtp_pending(position, first_tok, err)) return false;
        mtp_->set_prompt_len(std::max<int64_t>(
            committed_pos_,
            static_cast<int64_t>(position) + static_cast<int64_t>(n_rows) +
                (next_after_chunk != nullptr ? 1 : 0)));
        mtp_q_valid_ = false;
        mtp_q_drafts_.clear();

        const uint32_t feed_total = (save_last_as_pending && next_after_chunk == nullptr)
            ? (n_rows - 1u)
            : n_rows;
        constexpr uint32_t kHoMtpPrefillMaxBatch = 512u;
        constexpr size_t kHoMtpPrefillBudgetBytes = 32u * 1024u * 1024u;
        const uint32_t min_batch = static_cast<uint32_t>(std::max<int32_t>(1, max_window_));
        const detail::HoMtpPrefillPlan plan = detail::plan_ho_mtp_prefill(
            feed_total, static_cast<int64_t>(position), mtp_->first_needed(),
            row_bytes, min_batch, kHoMtpPrefillMaxBatch, kHoMtpPrefillBudgetBytes);

        if (feed_total > 0u) {
            ho_mtp_nxt_host_.resize(feed_total);
            for (uint32_t t = 0u; t < feed_total; ++t) {
                const uint32_t next_idx = t + 1u;
                ho_mtp_nxt_host_[t] = (next_idx < n_rows)
                    ? (token_ids ? static_cast<int32_t>(token_ids[next_idx]) : 0)
                    : *next_after_chunk;
            }
            if (plan.skip_rows > 0u) {
                mtp_->note_prefill_tokens(ho_mtp_nxt_host_.data(),
                                          static_cast<int64_t>(plan.skip_rows),
                                          static_cast<int64_t>(position));
            }
        }

        if (plan.feed_rows > 0u) {
            float* stage_dev = ho_R_dev_;
            uint32_t stage_rows = min_batch;
            if (plan.batch_rows > min_batch && row_bytes > 0u) {
                if (ho_mtp_pf_cap_rows_ < static_cast<size_t>(plan.batch_rows)) {
                    const size_t floor_rows = std::max<size_t>(ho_mtp_pf_cap_rows_, min_batch);
                    for (size_t want = plan.batch_rows; want > floor_rows; want /= 2u) {
                        float* new_dev = nullptr;
                        if (cudaMalloc((void**) &new_dev, want * row_bytes) == cudaSuccess) {
                            if (ho_mtp_pf_dev_) cudaFree(ho_mtp_pf_dev_);
                            ho_mtp_pf_dev_ = new_dev;
                            ho_mtp_pf_cap_rows_ = want;
                            break;
                        }
                        (void) cudaGetLastError();
                    }
                }
                if (ho_mtp_pf_dev_ != nullptr && ho_mtp_pf_cap_rows_ > static_cast<size_t>(min_batch)) {
                    stage_dev = ho_mtp_pf_dev_;
                    stage_rows = static_cast<uint32_t>(std::min<size_t>(ho_mtp_pf_cap_rows_, plan.batch_rows));
                    if (ho_mtp_pf_host_rows_ < static_cast<size_t>(stage_rows)) {
                        float* new_host = nullptr;
                        if (cudaHostAlloc((void**) &new_host,
                                          static_cast<size_t>(stage_rows) * row_bytes,
                                          cudaHostAllocDefault) == cudaSuccess) {
                            if (ho_mtp_pf_host_) cudaFreeHost(ho_mtp_pf_host_);
                            ho_mtp_pf_host_ = new_host;
                            ho_mtp_pf_host_rows_ = stage_rows;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                }
            }
            if (!wait_mtp_pending_copy(mtp_s, err)) return false;
            for (uint32_t done = plan.skip_rows; done < feed_total;) {
                const uint32_t batch = std::min<uint32_t>(feed_total - done, stage_rows);
                const size_t copy_bytes = static_cast<size_t>(batch) * row_bytes;
                const float* src_ptr = hidden_rows_host + static_cast<size_t>(done) * row_w;
                if (ho_mtp_pf_host_ != nullptr && ho_mtp_pf_host_rows_ >= static_cast<size_t>(batch)) {
                    std::memcpy(ho_mtp_pf_host_, src_ptr, copy_bytes);
                    src_ptr = ho_mtp_pf_host_;
                }
                if (cudaMemcpyAsync(stage_dev, src_ptr, copy_bytes,
                                    cudaMemcpyHostToDevice, mtp_s) != cudaSuccess) {
                    err = std::string("strata_runtime: HeadOutput MTP prefill H2D failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (!mtp_->prefill(stage_dev, ho_mtp_nxt_host_.data() + done,
                                   static_cast<int64_t>(batch),
                                   static_cast<int64_t>(position) + static_cast<int64_t>(done), err)) {
                    return false;
                }
                done += batch;
            }
        } else if (plan.skip_rows > 0u) {
            if (!mtp_->idle(err)) return false;
        }
        if (save_last_as_pending && next_after_chunk == nullptr) {
            if (cudaMemcpyAsync(mtp_pending_R_dev_,
                                hidden_rows_host + static_cast<size_t>(n_rows - 1u) * row_w,
                                row_w * sizeof(float), cudaMemcpyHostToDevice, mtp_s) != cudaSuccess ||
                cudaStreamSynchronize(mtp_s) != cudaSuccess) {
                err = std::string("strata_runtime: HeadOutput MTP boundary H2D failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            mtp_boundary_.valid = true;
            mtp_boundary_.pos = static_cast<int64_t>(position) + static_cast<int64_t>(n_rows - 1u);
            mtp_boundary_.written_tok = -1;
        }
        return true;
    }

    bool run_prefill_tokens(uint32_t position, uint32_t n_tokens, const uint32_t* token_ids,
                            const float* hidden_in_f32, const RemoteTapSlice* remote_taps,
                            size_t n_remote_taps, int64_t remote_base_row, bool tail_reduce,
                            bool no_hidden_out, float* out_hidden_f32, std::string& err,
                            const int32_t* next_after_chunk = nullptr) {
        if (n_tokens == 0) return true;
#if !defined(STRATA_HAVE_DFLASH2)
        (void) remote_taps; (void) n_remote_taps; (void) remote_base_row;
#endif
        if (!is_first_ && hidden_in_f32 == nullptr) {
            err = "strata_runtime: non-first stage prefill requires hidden_in_f32";
            return false;
        }
        if (!stages_[0]->ver.wait_commit(err)) return false;
        if (!apply_pending_adapt(/*wait=*/true, err)) return false;
        if (!ensure_elastic_kv(static_cast<int64_t>(position) + static_cast<int64_t>(n_tokens) + 64, err)) {
            return false;
        }
        clear_prev_window_meta();
        has_prev_step_exit_ = false;
        if (has_tap_export_) {
            export_tap_captured_rows_ = 0;
            detail::prepare_export_tap_storage(
                export_tap_layers_.size(), n_tokens, static_cast<uint32_t>(g_.n_embd), export_tap_storage_);
        }
#if defined(STRATA_HAVE_DFLASH2)
        const bool retain_ho_pf_taps = (head_output_ && has_df2_ && !tap_plan_.local_slots.empty());
        detail::HoPfLocalTapEntry<float*> ho_entry{};
        struct HoTapAcquireGuard {
            Impl* self = nullptr;
            detail::HoPfLocalTapEntry<float*>* entry = nullptr;
            bool active = false;
            ~HoTapAcquireGuard() {
                if (active && self && entry && entry->dev_ptr != nullptr) {
                    self->ho_pf_local_taps_queue_.recycle(
                        *entry, [s = self](float* p) { s->free_ho_pf_local_taps_buf(p); });
                }
            }
        } ho_acquire_guard{this, &ho_entry, false};
        std::vector<int32_t> ho_local_slot0;
        if (retain_ho_pf_taps) {
            if (!ho_pf_local_taps_queue_.acquire_buffer(
                    n_tokens,
                    [this](uint32_t rows, float*& out_p, std::string& e) {
                        return alloc_ho_pf_local_taps_buf(rows, out_p, e);
                    },
                    [this](float* p) { free_ho_pf_local_taps_buf(p); },
                    ho_entry, err)) {
                return false;
            }
            ho_acquire_guard.active = true;
            ho_local_slot0.resize(stages_.size(), 0);
            int32_t acc = 0;
            for (size_t si = 0; si < stages_.size(); ++si) {
                ho_local_slot0[si] = acc;
                acc += stages_[si]->tap_count;
            }
        }
#endif
        if (has_mtp_ && mtp_ && !head_output_) {
            const int32_t first_tok = token_ids ? static_cast<int32_t>(token_ids[0]) : 0;
            if (!flush_mtp_pending(position, first_tok, err)) return false;
            mtp_->set_prompt_len(static_cast<int64_t>(position) + static_cast<int64_t>(n_tokens) +
                                 (next_after_chunk ? 1 : 0));
            mtp_q_valid_ = false;
            mtp_q_drafts_.clear();
        }

        const size_t row_w = (size_t) g_.hc * (size_t) g_.n_embd;
        const bool use_short_verify = (!prefill_ready_ || (int32_t) n_tokens <= kShortPrefillMax);

        if (use_short_verify) {
            scratch_toks_i32_.resize(n_tokens);
            for (uint32_t i = 0; i < n_tokens; ++i) {
                scratch_toks_i32_[i] = token_ids ? (int32_t) token_ids[i] : 0;
            }
            int32_t dummy_out[strata::kernels::kVerifyNarrowT];
            stages_[0]->ver.set_head_sampling(false);
            for (uint32_t done = 0; done < n_tokens;) {
                const int32_t w = (int32_t) std::min<uint32_t>(n_tokens - done, (uint32_t) std::max<int32_t>(1, win_cap_));
                if (!is_first_) {
                    detail::pack_verifier_handoff_in(hidden_in_f32 + (size_t) done * row_w,
                                                     w, (int32_t) g_.hc, (int32_t) g_.n_embd, hand_in_host_);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                }
                if (!run_verifier(w, scratch_toks_i32_.data() + done, (int64_t) position + done, dummy_out, err)) {
                    return false;
                }
                if (!no_hidden_out && out_hidden_f32 != nullptr) {
                    if (!is_last_) {
                        if (!tail_reduce) {
                            detail::fold_verifier_handoff_out(hand_out_host_, w, (int32_t) g_.hc, (int32_t) g_.n_embd,
                                                              out_hidden_f32 + (size_t) done * row_w);
                        } else if (done + (uint32_t) w == n_tokens) {
                            detail::fold_verifier_handoff_out_row(hand_out_host_, w, w - 1,
                                                                  (int32_t) g_.hc, (int32_t) g_.n_embd, out_hidden_f32);
                        }
                    } else {
                        const strata::core::OnDevice on_tail(tail_device_);
                        const float* src_r = stages_[0]->ver.final_R_all();
                        if (!tail_reduce) {
                            if (cudaMemcpy(out_hidden_f32 + (size_t) done * row_w, src_r,
                                           (size_t) w * row_w * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                                err = "strata_runtime: final_R D2H copy failed";
                                return false;
                            }
                        } else if (done + (uint32_t) w == n_tokens) {
                            if (cudaMemcpy(out_hidden_f32, src_r + (size_t) (w - 1) * row_w,
                                           row_w * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                                err = "strata_runtime: final_R tail D2H copy failed";
                                return false;
                            }
                        }
                    }
                }
                if (has_mtp_ && mtp_ && !head_output_) {
                    const float* r_all = stages_.back()->ver.final_R_all();
                    const bool is_final_sub = (done + (uint32_t) w == n_tokens);
                    const int32_t feed_n = (is_final_sub && next_after_chunk == nullptr) ? (w - 1) : w;
                    if (feed_n > 0) {
                        std::vector<int32_t> nxt((size_t) feed_n);
                        for (int32_t t = 0; t < feed_n; ++t) {
                            const uint32_t next_idx = done + (uint32_t) t + 1u;
                            nxt[(size_t) t] = (next_idx < n_tokens)
                                ? scratch_toks_i32_[next_idx]
                                : *next_after_chunk;
                        }
                        if (!mtp_->prefill(r_all, nxt.data(), (int64_t) feed_n, (int64_t) position + done, err)) {
                            return false;
                        }
                    }
                    if (is_final_sub && next_after_chunk == nullptr) {
                        if (!save_mtp_pending_row(r_all + (size_t) (w - 1) * row_w,
                                                  (int64_t) position + done + (int64_t) (w - 1),
                                                  /*written_tok=*/-1,
                                                  stages_.back()->ver.stream(), err)) {
                            return false;
                        }
                    }
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (has_df2_ && !head_output_) {
                    if (stages_.size() == 1) {
                        if (!feed_df2_context_batched(stages_[0]->ver.tap_dev(), w, (int64_t) position + done,
                                                      remote_taps, n_remote_taps, remote_base_row + done, err)) {
                            return false;
                        }
                    } else {
                        const float* tap_ptr = nullptr;
                        bool tap_ok = false;
                        if (!prepare_verify_taps_for_df2(w, remote_taps, n_remote_taps,
                                                         remote_base_row + done, tap_ptr, tap_ok,
                                                         "short prefill", err)) {
                            return false;
                        }
                        if (tap_ok && !df2_.context(tap_ptr, w, (int64_t) position + done, err)) {
                            return false;
                        }
                    }
                    df2_.note_rows(scratch_toks_i32_.data() + done, w, (int64_t) position + done);
                } else if (retain_ho_pf_taps) {
                    for (size_t si = 0; si < stages_.size(); ++si) {
                        GpuStage& st = *stages_[si];
                        if (st.tap_count <= 0) continue;
                        if (!capture_ho_prefill_local_taps_device(
                                ho_entry.dev_ptr, ho_entry.cap_rows,
                                st.device, st.ver.stream(), st.ver.tap_dev(), w,
                                ho_local_slot0[si], st.tap_count, done, n_tokens, err)) {
                            return false;
                        }
                    }
                } else if (has_tap_export_) {
                    if (!capture_verifier_export_taps(w, done, n_tokens, err)) {
                        return false;
                    }
                }
#endif
                if (!stages_[0]->ver.commit(w, err)) return false;
                committed_pos_ = (int64_t) position + done + w;
                committed_tokens_.insert(committed_tokens_.end(),
                                         scratch_toks_i32_.begin() + done,
                                         scratch_toks_i32_.begin() + done + w);
                if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) {
                    sfx_tracker_.on_prefill_committed(
                        scratch_toks_i32_.data() + done, static_cast<size_t>(w), committed_tokens_);
                }
                done += (uint32_t) w;
            }
            if (has_tap_export_) {
                export_tap_captured_rows_ = n_tokens;
            }
#if defined(STRATA_HAVE_DFLASH2)
            if (retain_ho_pf_taps) {
                ho_entry.pos0 = static_cast<int64_t>(position);
                ho_entry.n_tokens = n_tokens;
                ho_acquire_guard.active = false;
                ho_pf_local_taps_queue_.push(ho_entry);
            }
#endif
            return true;
        }

        // Large prefill chunk: borrow tail ExpertCache slots and run batched Prefill::run
        scratch_toks_i64_.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            scratch_toks_i64_[i] = token_ids ? (int64_t) token_ids[i] : 0;
        }

        float* pf_out = (!no_hidden_out && out_hidden_f32 != nullptr) ? out_hidden_f32 : nullptr;

        if (stages_.size() == 1) {
            GpuStage& st = *stages_[0];
            const strata::core::OnDevice on_dev(st.device);
            if (!ensure_prefill_lent(st, err)) return false;

            const bool want_tail_reduce_copy = (tail_reduce && pf_out != nullptr && n_tokens > 1);
            float* const ext_pf_out = want_tail_reduce_copy ? nullptr : pf_out;
            const bool use_ext = (!is_first_ || !is_last_ || ext_pf_out != nullptr);
            if (use_ext) {
                st.prefill.set_external_handoff(is_first_ ? nullptr : hidden_in_f32, ext_pf_out);
            }
            struct ScopeClear {
                strata::prefill::Prefill& pf;
                bool ext;
                ~ScopeClear() {
                    pf.on_chunk = nullptr;
                    pf.on_taps = nullptr;
                    pf.on_routes = nullptr;
                    if (ext) pf.clear_external_handoff();
                }
            } clear_guard{st.prefill, use_ext};

            if (remote_turn_swap_enabled_ && ema_turn_heat_.size() == (size_t) g_.n_layers * (size_t) g_.n_expert) {
                st.prefill.on_routes = [this](int64_t l, const int32_t* ids, int64_t n) {
                    if (l < 0 || l >= g_.n_layers || ids == nullptr || n <= 0) return;
                    const float per = 0.25f * 20.0f * (float) g_.n_expert_used / (float) n;
                    float* row = ema_turn_heat_.data() + (size_t) l * (size_t) g_.n_expert;
                    for (int64_t i = 0; i < n; ++i) {
                        const int32_t e = ids[i];
                        if (e >= 0 && e < g_.n_expert) row[e] += per;
                    }
                    ema_dirty_ = true;
                };
            }

            const bool want_mtp_chunk = (has_mtp_ && mtp_ && !head_output_);
            bool tail_reduce_copied = false;
            if (want_mtp_chunk || want_tail_reduce_copy) {
                st.prefill.on_chunk = [this, &st, position, n_tokens, row_w, next_after_chunk,
                                       want_mtp_chunk, want_tail_reduce_copy, pf_out,
                                       &tail_reduce_copied](
                                          const float* R_rows, int64_t T, int64_t chunk_p0, std::string& e) -> bool {
                    const int64_t rel = chunk_p0 - (int64_t) position;
                    if (rel < 0 || rel + T > (int64_t) n_tokens) {
                        e = "strata_runtime: prefill chunk range out of bounds";
                        return false;
                    }
                    const bool is_final_chunk = (rel + T == (int64_t) n_tokens);
                    if (want_tail_reduce_copy && is_final_chunk) {
                        const strata::core::OnDevice on_copy_dev(st.device);
                        if (cudaMemcpy(pf_out, R_rows + (size_t) (T - 1) * row_w,
                                       row_w * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                            e = std::string("strata_runtime: prefill tail_reduce D2H copy failed: ") +
                                cudaGetErrorString(cudaGetLastError());
                            return false;
                        }
                        tail_reduce_copied = true;
                    }
                    if (want_mtp_chunk) {
                        const int64_t feed_n = (is_final_chunk && next_after_chunk == nullptr) ? (T - 1) : T;
                        if (feed_n > 0) {
                            std::vector<int32_t> nxt((size_t) feed_n);
                            for (int64_t t = 0; t < feed_n; ++t) {
                                const int64_t next_idx = rel + t + 1;
                                nxt[(size_t) t] = (next_idx < (int64_t) n_tokens)
                                    ? (int32_t) scratch_toks_i64_[(size_t) next_idx]
                                    : *next_after_chunk;
                            }
                            if (!feed_mtp_prefill_chunk(&st.prefill, R_rows, nxt.data(), feed_n, chunk_p0, e)) {
                                return false;
                            }
                        }
                        if (is_final_chunk && next_after_chunk == nullptr) {
                            if (!save_mtp_pending_row(R_rows + (size_t) (T - 1) * row_w,
                                                      chunk_p0 + (T - 1), /*written_tok=*/-1, st.ver.stream(), e,
                                                      /*src_ready_on_host=*/false)) {
                                return false;
                            }
                        }
                    }
                    return true;
                };
            }

#if defined(STRATA_HAVE_DFLASH2)
            if (has_df2_ && !head_output_ && !tap_plan_.local_slots.empty()) {
                st.prefill.set_taps(df2_.tap_layers(), (int64_t) position, std::max<int64_t>(2048, pf_chunk_), df2_block_input_);
                st.prefill.on_taps = [this, position, remote_taps, n_remote_taps, remote_base_row](
                                         const float* taps_dev, int64_t rows, int64_t chunk_pos0, std::string& e) -> bool {
                    const int64_t rel = chunk_pos0 - (int64_t) position;
                    return feed_df2_context_batched(taps_dev, rows, chunk_pos0,
                                                    remote_taps, n_remote_taps, remote_base_row + rel, e);
                };
            } else if (retain_ho_pf_taps && st.tap_count > 0) {
                const int32_t lslot0 = ho_local_slot0[0];
                const int32_t nt = st.tap_count;
                float* ho_dst = ho_entry.dev_ptr;
                const uint32_t ho_cap = ho_entry.cap_rows;
                st.prefill.set_taps(df2_.tap_layers(), (int64_t) position, std::max<int64_t>(2048, pf_chunk_), df2_block_input_);
                st.prefill.on_taps = [this, &st, ho_dst, ho_cap, position, n_tokens, lslot0, nt](
                                         const float* taps_dev, int64_t rows, int64_t chunk_pos0, std::string& e) -> bool {
                    const int64_t rel = chunk_pos0 - (int64_t) position;
                    return capture_ho_prefill_local_taps_device(
                        ho_dst, ho_cap, st.device, st.ver.stream(), taps_dev, rows, lslot0, nt, rel, n_tokens, e);
                };
            } else if (has_tap_export_ && st.tap_count > 0) {
                const int32_t slot0 = st.tap_slot0;
                const int32_t nt = st.tap_count;
                st.prefill.set_taps(export_tap_layers_, (int64_t) position, std::max<int64_t>(2048, pf_chunk_), export_tap_block_input_);
                st.prefill.on_taps = [this, &st, position, n_tokens, slot0, nt](
                                         const float* taps_dev, int64_t rows, int64_t chunk_pos0, std::string& e) -> bool {
                    const int64_t rel = chunk_pos0 - (int64_t) position;
                    return capture_device_export_taps(st.device, st.ver.stream(), taps_dev, rows, slot0, nt, rel, n_tokens, e);
                };
            }
#endif

            if (!st.prefill.run(scratch_toks_i64_.data(), (int64_t) n_tokens, (int64_t) position, err)) {
                return false;
            }
            if (want_tail_reduce_copy && !tail_reduce_copied) {
                err = "strata_runtime: prefill tail_reduce final row was not captured";
                return false;
            }

#if defined(STRATA_HAVE_DFLASH2)
            if (has_df2_ && !head_output_ && tap_plan_.local_slots.empty()) {
                if (!feed_df2_context_batched(nullptr, (int64_t) n_tokens, (int64_t) position,
                                              remote_taps, n_remote_taps, remote_base_row, err)) {
                    return false;
                }
            }
#endif
        } else {
            // Multi-GPU chunked batched Prefill across stages_[0 .. k-1]
            const size_t chunk_floats = (size_t) pf_chunk_ * row_w;
            if (!ensure_pf_mid_buffers(chunk_floats, err)) return false;

            for (uint32_t c0 = 0; c0 < n_tokens; c0 += (uint32_t) pf_chunk_) {
                const uint32_t T = std::min<uint32_t>((uint32_t) pf_chunk_, n_tokens - c0);
                const int64_t p0 = (int64_t) position + (int64_t) c0;

                for (size_t si = 0; si < stages_.size(); ++si) {
                    GpuStage& st = *stages_[si];
                    const strata::core::OnDevice on_dev(st.device);
                    if (!ensure_prefill_lent(st, err)) return false;

                    const float* in_ptr = (si == 0)
                        ? (is_first_ ? nullptr : (hidden_in_f32 + (size_t) c0 * row_w))
                        : pf_mid_buf_[(si - 1) & 1];
                    float* out_ptr = nullptr;
                    if (si + 1 < stages_.size()) {
                        out_ptr = pf_mid_buf_[si & 1];
                    } else if (pf_out != nullptr) {
                        if (!tail_reduce) {
                            out_ptr = pf_out + (size_t) c0 * row_w;
                        } else if (c0 + T == n_tokens) {
                            out_ptr = (T == 1) ? pf_out : pf_mid_buf_[si & 1];
                        }
                    }

                    st.prefill.set_external_handoff(in_ptr, out_ptr);
                    struct ScopeClear {
                        strata::prefill::Prefill& pf;
                        ~ScopeClear() {
                            pf.on_chunk = nullptr;
                            pf.on_taps = nullptr;
                            pf.on_routes = nullptr;
                            pf.clear_external_handoff();
                        }
                    } clear_guard{st.prefill};

                    if (remote_turn_swap_enabled_ && ema_turn_heat_.size() == (size_t) g_.n_layers * (size_t) g_.n_expert) {
                        st.prefill.on_routes = [this](int64_t l, const int32_t* ids, int64_t n) {
                            if (l < 0 || l >= g_.n_layers || ids == nullptr || n <= 0) return;
                            const float per = 0.25f * 20.0f * (float) g_.n_expert_used / (float) n;
                            float* row = ema_turn_heat_.data() + (size_t) l * (size_t) g_.n_expert;
                            for (int64_t i = 0; i < n; ++i) {
                                const int32_t e = ids[i];
                                if (e >= 0 && e < g_.n_expert) row[e] += per;
                            }
                            ema_dirty_ = true;
                        };
                    }

                    if (has_mtp_ && mtp_ && !head_output_ && si + 1 == stages_.size()) {
                        st.prefill.on_chunk = [this, &st, position, n_tokens, row_w, next_after_chunk](
                                                  const float* R_rows, int64_t sub_T, int64_t chunk_p0, std::string& e) -> bool {
                            const int64_t rel = chunk_p0 - (int64_t) position;
                            if (rel < 0 || rel + sub_T > (int64_t) n_tokens) {
                                e = "strata_runtime: multi-GPU MTP prefill chunk range out of bounds";
                                return false;
                            }
                            const bool is_final_chunk = (rel + sub_T == (int64_t) n_tokens);
                            const int64_t feed_n = (is_final_chunk && next_after_chunk == nullptr) ? (sub_T - 1) : sub_T;
                            if (feed_n > 0) {
                                std::vector<int32_t> nxt((size_t) feed_n);
                                for (int64_t t = 0; t < feed_n; ++t) {
                                    const int64_t next_idx = rel + t + 1;
                                    nxt[(size_t) t] = (next_idx < (int64_t) n_tokens)
                                        ? (int32_t) scratch_toks_i64_[(size_t) next_idx]
                                        : *next_after_chunk;
                                }
                                if (!feed_mtp_prefill_chunk(&st.prefill, R_rows, nxt.data(), feed_n, chunk_p0, e)) {
                                    return false;
                                }
                            }
                            if (is_final_chunk && next_after_chunk == nullptr) {
                                if (!save_mtp_pending_row(R_rows + (size_t) (sub_T - 1) * row_w,
                                                          chunk_p0 + (sub_T - 1), /*written_tok=*/-1, st.ver.stream(), e,
                                                          /*src_ready_on_host=*/false)) {
                                    return false;
                                }
                            }
                            return true;
                        };
                    }

#if defined(STRATA_HAVE_DFLASH2)
                    if (has_df2_ && !head_output_ && st.tap_count > 0 && df2_pf_landing_ != nullptr) {
                        const int32_t slot0 = st.tap_slot0;
                        const int32_t nt = st.tap_count;
                        const size_t n_all = tap_plan_.all_taps.size();
                        const size_t N = (size_t) g_.n_embd;
                        st.prefill.set_taps(df2_.tap_layers(), p0, std::max<int64_t>(2048, pf_chunk_), df2_block_input_);
                        st.prefill.on_taps = [this, &st, p0, T, slot0, nt, n_all, N](
                                                 const float* taps_dev, int64_t rows, int64_t chunk_pos0, std::string& e) -> bool {
                            const int64_t row = chunk_pos0 - p0;
                            if (row < 0 || row + rows > (int64_t) T) {
                                e = "strata_runtime: multi-GPU prefill tap rows out of bounds";
                                return false;
                            }
                            const size_t w_bytes = (size_t) nt * N * sizeof(float);
                            const size_t dst_pitch = n_all * N * sizeof(float);
                            float* dst = df2_pf_landing_ + ((size_t) row * n_all + (size_t) slot0) * N;
                            cudaError_t ce = cudaMemcpy2DAsync(dst, dst_pitch, taps_dev, w_bytes, w_bytes,
                                                               (size_t) rows, cudaMemcpyDefault, st.ver.stream());
                            if (ce == cudaSuccess) ce = cudaStreamSynchronize(st.ver.stream());
                            if (ce != cudaSuccess) {
                                e = std::string("strata_runtime: multi-GPU prefill tap copy failed: ") + cudaGetErrorString(ce);
                                return false;
                            }
                            return true;
                        };
                    } else if (retain_ho_pf_taps && st.tap_count > 0) {
                        const int32_t lslot0 = ho_local_slot0[si];
                        const int32_t nt = st.tap_count;
                        float* ho_dst = ho_entry.dev_ptr;
                        const uint32_t ho_cap = ho_entry.cap_rows;
                        st.prefill.set_taps(df2_.tap_layers(), p0, std::max<int64_t>(2048, pf_chunk_), df2_block_input_);
                        st.prefill.on_taps = [this, &st, ho_dst, ho_cap, position, n_tokens, lslot0, nt](
                                                 const float* taps_dev, int64_t rows, int64_t chunk_pos0, std::string& e) -> bool {
                            const int64_t rel = chunk_pos0 - (int64_t) position;
                            return capture_ho_prefill_local_taps_device(
                                ho_dst, ho_cap, st.device, st.ver.stream(), taps_dev, rows, lslot0, nt, rel, n_tokens, e);
                        };
                    } else if (has_tap_export_ && st.tap_count > 0) {
                        const int32_t slot0 = st.tap_slot0;
                        const int32_t nt = st.tap_count;
                        st.prefill.set_taps(export_tap_layers_, p0, std::max<int64_t>(2048, pf_chunk_), export_tap_block_input_);
                        st.prefill.on_taps = [this, &st, position, n_tokens, slot0, nt](
                                                 const float* taps_dev, int64_t rows, int64_t chunk_pos0, std::string& e) -> bool {
                            const int64_t rel = chunk_pos0 - (int64_t) position;
                            return capture_device_export_taps(st.device, st.ver.stream(), taps_dev, rows, slot0, nt, rel, n_tokens, e);
                        };
                    }
#endif

                    if (!st.prefill.run(scratch_toks_i64_.data() + c0, (int64_t) T, p0, err)) {
                        return false;
                    }

                    if (si + 1 == stages_.size() && tail_reduce && pf_out != nullptr && c0 + T == n_tokens && T > 1) {
                        std::memcpy(pf_out, out_ptr + (size_t) (T - 1) * row_w, row_w * sizeof(float));
                    }
                }

#if defined(STRATA_HAVE_DFLASH2)
                if (has_df2_ && !head_output_ && df2_pf_landing_ != nullptr) {
                    const strata::core::OnDevice on_df2(df2_.device());
                    bool tap_ok = true;
                    if (!tap_plan_.all_local()) {
                        bool missing = false;
                        if (!stitch_remote_only_to_device(df2_pf_landing_, (int64_t) T,
                                                          remote_taps, n_remote_taps,
                                                          remote_base_row + (int64_t) c0,
                                                          df2_.stream(), err, missing)) {
                            if (!missing) return false;
                            tap_ok = false;
                            df2_ring_valid_ = false;
                            if (!df2_warned_missing_remote_) {
                                df2_warned_missing_remote_ = true;
                                std::fprintf(stderr, "strata_runtime: WARNING: missing remote tap slice(s) during prefill; "
                                                     "DFlash2 drafting disabled for this turn\n");
                            }
                        }
                    }
                    if (tap_ok && !df2_.context(df2_pf_landing_, (int64_t) T, p0, err)) {
                        return false;
                    }
                }
#endif
            }
        }

        committed_pos_ = (int64_t) position + (int64_t) n_tokens;
        committed_tokens_.reserve(committed_tokens_.size() + n_tokens);
        const size_t prev_sz = committed_tokens_.size();
        for (uint32_t i = 0; i < n_tokens; ++i) {
            committed_tokens_.push_back((int32_t) scratch_toks_i64_[i]);
        }
        if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) {
            sfx_tracker_.on_prefill_committed(
                committed_tokens_.data() + prev_sz, static_cast<size_t>(n_tokens), committed_tokens_);
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (has_df2_ && !head_output_) {
            df2_.note_rows(committed_tokens_.data() + prev_sz, (int64_t) n_tokens, (int64_t) position);
        }
        if (retain_ho_pf_taps) {
            ho_entry.pos0 = static_cast<int64_t>(position);
            ho_entry.n_tokens = n_tokens;
            ho_acquire_guard.active = false;
            ho_pf_local_taps_queue_.push(ho_entry);
        }
#endif
        if (has_tap_export_) {
            export_tap_captured_rows_ = n_tokens;
        }
        return true;
    }

    bool forward(bool is_prefill, uint32_t position, uint32_t rollback_tokens, uint32_t n_tokens,
                 const uint32_t* token_ids, const float* hidden_in_f32,
                 const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                 bool tail_reduce, bool no_hidden_out, float* out_hidden_f32,
                 uint32_t* out_rows, uint32_t* out_new_pos, std::string& err) {
        if (!initialized_) { err = "strata_runtime: not initialized"; return false; }
        const strata::core::OnDevice on_dev(device_);
        if (!finish_adapt_round(err)) return false;
        export_tap_captured_rows_ = 0;

        if (n_tokens == 0) {
            if (out_rows) *out_rows = 0;
            if (out_new_pos) *out_new_pos = (uint32_t) committed_pos_;
            return true;
        }
        if (!settle_pending_window(rollback_tokens, err)) return false;

        if (is_prefill) {
            if (!run_prefill_tokens(position, n_tokens, token_ids, hidden_in_f32,
                                    remote_taps, n_remote_taps, /*remote_base_row=*/0,
                                    tail_reduce, no_hidden_out, out_hidden_f32, err)) {
                return false;
            }
            if (out_rows) *out_rows = no_hidden_out ? 0u : (tail_reduce ? 1u : n_tokens);
            if (out_new_pos) *out_new_pos = (uint32_t) committed_pos_;
            return true;
        }

        // Decode ForwardWindow (non-output stage or debug call)
        if ((int32_t) n_tokens > max_window_) {
            err = "strata_runtime: ForwardWindow n_tokens=" + std::to_string(n_tokens) +
                  " exceeds max_window=" + std::to_string(max_window_);
            return false;
        }
        if (!is_first_ && hidden_in_f32 == nullptr) {
            err = "strata_runtime: non-first stage ForwardWindow requires hidden_in_f32";
            return false;
        }
        scratch_toks_i32_.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            scratch_toks_i32_[i] = token_ids ? (int32_t) token_ids[i] : 0;
        }
        if (has_mtp_ && mtp_ && !head_output_) {
            if (!flush_mtp_pending(position, scratch_toks_i32_[0], err)) {
                return false;
            }
            mtp_q_valid_ = false;
            mtp_q_drafts_.clear();
        }
        if (!is_first_) {
            detail::pack_verifier_handoff_in(hidden_in_f32, (int32_t) n_tokens,
                                             (int32_t) g_.hc, (int32_t) g_.n_embd, hand_in_host_);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        int32_t dummy_out[strata::kernels::kVerifyNarrowT];
        stages_[0]->ver.set_head_sampling(false);
        if (!ensure_elastic_kv(static_cast<int64_t>(position) + static_cast<int64_t>(n_tokens) + 64, err)) {
            return false;
        }
        if (!tick_pending_adapt(err)) return false;
        if (!run_verifier((int) n_tokens, scratch_toks_i32_.data(), (int64_t) position, dummy_out, err)) {
            return false;
        }
        if (has_tap_export_) {
            detail::prepare_export_tap_storage(
                export_tap_layers_.size(), n_tokens, static_cast<uint32_t>(g_.n_embd), export_tap_storage_);
            if (!capture_verifier_export_taps(static_cast<int32_t>(n_tokens), 0u, n_tokens, err)) {
                return false;
            }
            export_tap_captured_rows_ = n_tokens;
        }
        const size_t row_w = (size_t) g_.hc * (size_t) g_.n_embd;
        if (!no_hidden_out && out_hidden_f32 != nullptr) {
            if (!is_last_) {
                if (!tail_reduce) {
                    detail::fold_verifier_handoff_out(hand_out_host_, (int32_t) n_tokens,
                                                      (int32_t) g_.hc, (int32_t) g_.n_embd, out_hidden_f32);
                } else {
                    detail::fold_verifier_handoff_out_row(hand_out_host_, (int32_t) n_tokens,
                                                          (int32_t) n_tokens - 1,
                                                          (int32_t) g_.hc, (int32_t) g_.n_embd, out_hidden_f32);
                }
            } else {
                const strata::core::OnDevice on_tail(tail_device_);
                const float* src_r = stages_[0]->ver.final_R_all();
                if (!tail_reduce) {
                    if (cudaMemcpy(out_hidden_f32, src_r, (size_t) n_tokens * row_w * sizeof(float),
                                   cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "strata_runtime: final_R D2H copy failed";
                        return false;
                    }
                } else {
                    if (cudaMemcpy(out_hidden_f32, src_r + (size_t) (n_tokens - 1) * row_w,
                                   row_w * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "strata_runtime: final_R tail D2H copy failed";
                        return false;
                    }
                }
            }
            if (out_rows) *out_rows = tail_reduce ? 1u : n_tokens;
        } else {
            if (out_rows) *out_rows = 0;
        }
        pending_window_ = (int32_t) n_tokens;
        pending_pos_    = (int64_t) position;
        pending_tokens_.assign(scratch_toks_i32_.begin(), scratch_toks_i32_.end());
        if (out_new_pos) *out_new_pos = (uint32_t) (committed_pos_ + (int64_t) n_tokens);
        // Overlap dynamic VRAM expert adaptation on Head/Middle PP stages with Tail execution + LAN RTT;
        // joined at entry to the next forward() / finalize_turn() / reset() / save_state() / restore_state() / shutdown().
        if (!owns_output()) {
            launch_adapt_round_if_due();
        }
        return true;
    }

    bool head_output_step(bool is_prefill_final, bool tail_reduce, bool no_hidden_out,
                          uint32_t position, uint32_t rollback_tokens, uint32_t n_tokens,
                          const uint32_t* token_ids, const float* hidden_in_f32,
                          const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                          const SamplingConfig& sampling, uint32_t max_draft_tokens,
                          StepOutput& out, std::string& err) {
        out = StepOutput{};
#if !defined(STRATA_HAVE_DFLASH2)
        (void) remote_taps; (void) n_remote_taps; (void) max_draft_tokens;
#endif
        const size_t row_w = static_cast<size_t>(g_.hc) * static_cast<size_t>(g_.n_embd);
        const detail::HeadOutputStepKind kind =
            detail::classify_head_output_step(is_prefill_final, no_hidden_out);
        detail::HeadOutputHiddenSlice hidden_slice{};
        if (!detail::resolve_head_output_hidden_slice(
                kind, tail_reduce, n_tokens, hidden_in_f32, row_w, hidden_slice, err)) {
            return false;
        }

        // Case 1: Intermediate prefill drafter feed OR FinalizeTurn 1-token U-turn flush (`OP_FLAG_NO_HIDDEN_OUT`).
        if (kind == detail::HeadOutputStepKind::DrafterFeed) {
            const bool is_finalize_flush = (pending_window_ > 0);
            if (is_finalize_flush) {
                if (pending_window_ != static_cast<int32_t>(n_tokens) ||
                    pending_pos_ != static_cast<int64_t>(position)) {
                    err = "strata_runtime: HeadOutput flush pending window mismatch (pending_pos=" +
                          std::to_string(pending_pos_) + ", pending_window=" +
                          std::to_string(pending_window_) + ", req_pos=" +
                          std::to_string(position) + ", n_tokens=" + std::to_string(n_tokens) + ")";
                    return false;
                }
                if (!stages_[0]->ver.commit(pending_window_, err)) return false;
                committed_pos_ = pending_pos_ + pending_window_;
                committed_tokens_.insert(committed_tokens_.end(), pending_tokens_.begin(), pending_tokens_.end());
                if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready() && !pending_tokens_.empty()) {
                    sfx_tracker_.on_prefill_committed(
                        pending_tokens_.data(), pending_tokens_.size(), committed_tokens_);
                }
                pending_window_ = 0;
                pending_pos_ = 0;
                pending_tokens_.clear();
            }

            uint32_t drafter_feed_pos = 0;
            if (!detail::resolve_ho_drafter_feed_committed_pos(
                    position, n_tokens, committed_pos_, drafter_feed_pos, err)) {
                return false;
            }

            if (has_mtp_ && mtp_) {
                if (hidden_slice.mtp_rows != nullptr && hidden_slice.n_mtp_rows > 0) {
                    if (!feed_ho_mtp_prefill_rows(hidden_slice.mtp_rows, token_ids,
                                                  hidden_slice.n_mtp_rows, position,
                                                  /*save_last_as_pending=*/true, nullptr, err)) {
                        return false;
                    }
                } else if (!is_finalize_flush) {
                    err = "strata_runtime: HeadOutput MTP prefill feed requires hidden_in_f32";
                    return false;
                }
            }
#if defined(STRATA_HAVE_DFLASH2)
            if (has_df2_) {
                scratch_toks_i32_.resize(n_tokens);
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    scratch_toks_i32_[i] = token_ids ? static_cast<int32_t>(token_ids[i]) : 0;
                }
                if (is_finalize_flush) {
                    const float* tap_ptr = nullptr;
                    bool tap_ok = false;
                    if (!prepare_verify_taps_for_df2(static_cast<int32_t>(n_tokens), remote_taps,
                                                     n_remote_taps, 0, tap_ptr, tap_ok,
                                                     "head_output finalize_flush", err)) {
                        return false;
                    }
                    if (tap_ok) {
                        const strata::core::OnDevice on_df2(df2_.device());
                        if (!df2_.context(tap_ptr, static_cast<int64_t>(n_tokens),
                                          static_cast<int64_t>(position), err)) {
                            return false;
                        }
                    }
                    df2_.note_rows(scratch_toks_i32_.data(), static_cast<int64_t>(n_tokens),
                                   static_cast<int64_t>(position));
                } else {
                    const bool need_local = !tap_plan_.local_slots.empty();
                    detail::HoPfLocalTapEntry<float*> ho_entry{};
                    if (need_local) {
                        if (!ho_pf_local_taps_queue_.pop_matching(
                                static_cast<int64_t>(position), n_tokens, ho_entry, err)) {
                            return false;
                        }
                    }
                    struct HoTapRecycleGuard {
                        Impl* self = nullptr;
                        detail::HoPfLocalTapEntry<float*>* entry = nullptr;
                        bool stream_synced = false;
                        ~HoTapRecycleGuard() {
                            if (self && entry && entry->dev_ptr != nullptr) {
                                if (!stream_synced && self->has_df2_) {
                                    const strata::core::OnDevice on_df2(self->df2_.device());
                                    (void) cudaStreamSynchronize(self->df2_.stream());
                                    (void) cudaGetLastError();
                                }
                                self->ho_pf_local_taps_queue_.recycle(
                                    *entry, [s = self](float* p) { s->free_ho_pf_local_taps_buf(p); });
                            }
                        }
                    } ho_recycle_guard{this, &ho_entry, false};
                    const float* local_pf_ptr = need_local ? ho_entry.dev_ptr : nullptr;
                    if (!feed_df2_context_batched(local_pf_ptr, static_cast<int64_t>(n_tokens),
                                                  static_cast<int64_t>(position),
                                                  remote_taps, n_remote_taps, 0, err)) {
                        return false;
                    }
                    ho_recycle_guard.stream_synced = true;
                    df2_.note_rows(scratch_toks_i32_.data(), static_cast<int64_t>(n_tokens),
                                   static_cast<int64_t>(position));
                }
            }
#endif
            out.new_committed_pos = drafter_feed_pos;
            out.accepted_count = 0;
            out.upstream_rollback_tokens = 0;
            return true;
        }

        // Case 2: Final prefill chunk (`OP_FLAG_PREFILL_FINAL`).
        if (kind == detail::HeadOutputStepKind::PrefillFinal) {
            if (pending_window_ > 0) {
                if (!settle_pending_window(rollback_tokens, err)) return false;
            }
            const uint32_t prefix_n = n_tokens - 1u;
            const uint32_t pos_last = position + prefix_n;
            const int32_t last_tok = token_ids ? static_cast<int32_t>(token_ids[prefix_n]) : 0;
            clear_prev_window_meta();
            has_prev_step_exit_ = false;
            if (!apply_pending_adapt(/*wait=*/true, err)) return false;

            if (has_mtp_ && mtp_) {
                if (!tail_reduce && prefix_n > 0) {
                    if (!feed_ho_mtp_prefill_rows(hidden_slice.mtp_rows, token_ids, prefix_n, position,
                                                  /*save_last_as_pending=*/false, &last_tok, err)) {
                        return false;
                    }
                } else if (tail_reduce && prefix_n > 0) {
                    err = "strata_runtime: HeadOutput MTP PREFILL_FINAL with n_tokens > 1 requires full hidden_in_f32";
                    return false;
                } else if (prefix_n == 0) {
                    if (!flush_mtp_pending(pos_last, last_tok, err)) return false;
                }
            }

            const uint32_t last_u32 = static_cast<uint32_t>(last_tok);
            strata::kernels::SamplerParams sp{};
            int32_t sampled_tok = 0;
            if (!eval_head_output_tokens(hidden_slice.head_rows, 1, static_cast<int64_t>(pos_last),
                                         &last_u32, /*is_prefill_final=*/true, sampling,
                                         /*n_spec_q=*/0, &sampled_tok, sp, err)) {
                return false;
            }
            if (has_mtp_ && mtp_) {
                mtp_->set_draft_sampling(sp);
                mtp_q_valid_ = false;
                mtp_q_drafts_.clear();
            }

            const bool eos = detail::is_eos_token(sampled_tok, cfg_.eos_ids);
            if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) {
                sfx_tracker_.on_prefill_final(last_tok, sampled_tok, eos, committed_tokens_);
            }
            out.new_committed_pos = static_cast<uint32_t>(committed_pos_);
            out.accepted_count = 0;
            out.upstream_rollback_tokens = 0;
            out.emitted_tokens.push_back(static_cast<uint32_t>(sampled_tok));
            out.emitted_flags.push_back(eos ? kEmittedFlagEos : 0u);
            if (!eos) {
                out.next_window_tokens.push_back(static_cast<uint32_t>(sampled_tok));
            }

            const int32_t ctx_room = static_cast<int32_t>(
                std::clamp<int64_t>(max_context_ - committed_pos_, 0, win_cap_));
            const int32_t eff_room = (!eos && max_draft_tokens > 0 && win_cap_ > 1 && ctx_room > 1)
                ? std::min<int32_t>({win_cap_, static_cast<int32_t>(max_draft_tokens) + 1, ctx_room})
                : 1;
            if (policy_) policy_->set_context(committed_pos_);
            bool next_from_sfx = false;

            if (has_mtp_ && mtp_) {
                if (!save_mtp_pending_row(ho_R_dev_, static_cast<int64_t>(pos_last),
                                          /*written_tok=*/-1, stages_.back()->ver.stream(), err)) {
                    return false;
                }
                const int32_t eff_drafts = (eff_room > 1 && mtp_ndraft_ > 0)
                    ? std::min<int32_t>(mtp_ndraft_, eff_room - 1)
                    : 0;
                if (eff_drafts > 0) {
                    if (mtp_->coupled() && sp.penalty_last_n > 0) {
                        const std::vector<int32_t> tail = detail::build_mtp_draft_history_tail(
                            sampling.recent_tokens, sampling.n_recent, nullptr, 0, /*is_prefill_final=*/true);
                        mtp_->set_draft_history(tail.empty() ? nullptr : tail.data(),
                                                static_cast<int64_t>(tail.size()), sampled_tok);
                    }
                    mtp_->set_max_drafts(eff_drafts);
                    mtp_chain_st_ = {};
                    mtp_chain_rows_ = 1;
                    mtp_chain_s_cap_ = eff_drafts + 1;
                    int32_t dd[strata::kernels::kVerifyNarrowT] = {};
                    float   pp[strata::kernels::kVerifyNarrowT] = {};
                    int n_out = 0;
                    if (!mtp_->draft(1, &sampled_tok, static_cast<int64_t>(pos_last), 0, dd, err, pp,
                                     static_cast<float>(spec_cfg_.spec_min_p), &n_out)) {
                        return false;
                    }
                    mtp_boundary_.written_tok = sampled_tok;
                    detail::NextWindowInputs nwi{};
                    nwi.anchor     = static_cast<uint32_t>(sampled_tok);
                    nwi.eff_room   = eff_room;
                    nwi.s_mtp_cap  = eff_drafts + 1;
                    nwi.n_vocab    = static_cast<int32_t>(g_.n_vocab);
                    nwi.use_mtp    = true;
                    nwi.draft_on   = true;
                    nwi.df2_active = false;
                    nwi.mtp_prob   = mtp_->prob();
                    nwi.chain_rows = mtp_chain_rows_;
                    nwi.draft_conf = 0.0;
                    nwi.drafts     = dd;
                    nwi.dprob      = pp;
                    nwi.n_drafts   = n_out;
                    nwi.eos_ids    = &cfg_.eos_ids;
                    const detail::NextWindowSelection sel = detail::select_next_spec_window(
                        nwi, spec_cfg_,
                        (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.drafter() : nullptr,
                        (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.lookup_source() : nullptr,
                        *policy_);
                    out.next_window_tokens = sel.window_tokens;
                    next_from_sfx = sel.from_sfx;
                    record_next_window_meta(committed_pos_, sel, pp, n_out);
                    if (sel.allow_mtp_spec_q && sel.mtp_q_count > 0 &&
                        out.next_window_tokens.size() >= static_cast<size_t>(1 + sel.mtp_q_count)) {
                        mtp_q_valid_  = true;
                        mtp_q_pos_    = committed_pos_;
                        mtp_q_anchor_ = out.next_window_tokens[0];
                        mtp_q_drafts_.assign(out.next_window_tokens.begin() + 1,
                                             out.next_window_tokens.begin() + 1 + sel.mtp_q_count);
                    }
                } else {
                    if (!mtp_->prefill(ho_R_dev_, &sampled_tok, 1, static_cast<int64_t>(pos_last), err)) {
                        return false;
                    }
                    mtp_boundary_.written_tok = sampled_tok;
                }
            }
#if defined(STRATA_HAVE_DFLASH2)
            if (has_df2_) {
                scratch_toks_i32_.resize(n_tokens);
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    scratch_toks_i32_[i] = token_ids ? static_cast<int32_t>(token_ids[i]) : 0;
                }
                const bool need_local = !tap_plan_.local_slots.empty();
                detail::HoPfLocalTapEntry<float*> ho_entry{};
                if (need_local) {
                    if (!ho_pf_local_taps_queue_.pop_matching(
                            static_cast<int64_t>(position), n_tokens, ho_entry, err)) {
                        return false;
                    }
                }
                struct HoTapRecycleGuard {
                    Impl* self = nullptr;
                    detail::HoPfLocalTapEntry<float*>* entry = nullptr;
                    bool stream_synced = false;
                    ~HoTapRecycleGuard() {
                        if (self && entry && entry->dev_ptr != nullptr) {
                            if (!stream_synced && self->has_df2_) {
                                const strata::core::OnDevice on_df2(self->df2_.device());
                                (void) cudaStreamSynchronize(self->df2_.stream());
                                (void) cudaGetLastError();
                            }
                            self->ho_pf_local_taps_queue_.recycle(
                                *entry, [s = self](float* p) { s->free_ho_pf_local_taps_buf(p); });
                        }
                    }
                } ho_recycle_guard{this, &ho_entry, false};
                {
                    const float* local_pf_ptr = need_local ? ho_entry.dev_ptr : nullptr;
                    if (prefix_n > 0) {
                        if (!feed_df2_context_batched(local_pf_ptr, static_cast<int64_t>(prefix_n),
                                                      static_cast<int64_t>(position),
                                                      remote_taps, n_remote_taps, 0, err)) {
                            return false;
                        }
                        df2_.note_rows(scratch_toks_i32_.data(), static_cast<int64_t>(prefix_n),
                                       static_cast<int64_t>(position));
                    }
                    bool missing = false;
                    if (!stitch_taps_to_device(df2_.landing(), local_pf_ptr,
                                               static_cast<int64_t>(prefix_n), 1,
                                               remote_taps, n_remote_taps,
                                               static_cast<int64_t>(prefix_n),
                                               df2_.stream(), err, missing)) {
                        if (!missing) return false;
                        df2_ring_valid_ = false;
                        if (!df2_warned_missing_remote_) {
                            df2_warned_missing_remote_ = true;
                            std::fprintf(stderr,
                                         "strata_runtime: WARNING: missing remote tap slice(s) on head_output prefill_final; "
                                         "DFlash2 drafting disabled for this turn\n");
                        }
                        df2_.note_rows(&last_tok, 1, static_cast<int64_t>(pos_last));
                    } else {
                        const strata::core::OnDevice on_df2(df2_.device());
                        df2_.note_rows(&last_tok, 1, static_cast<int64_t>(pos_last));
                        if (eff_room > 1 && df2_ring_valid_) {
                            const int32_t df2_s_cap = std::min<int32_t>(df2_ndraft_ + 1, eff_room);
                            detail::DeferredDf2Pick dfr{};
                            if (spec_cfg_.suffix_draft > 0 && sfx_tracker_.ready() && policy_) {
                                dfr = detail::try_df2_deferred_lookup(
                                    static_cast<uint32_t>(sampled_tok), eff_room, df2_s_cap,
                                    static_cast<int32_t>(g_.n_vocab), cfg_.eos_ids, spec_cfg_,
                                    sfx_tracker_.drafter(), *policy_);
                            }
                            if (dfr.take_lookup) {
                                if (!df2_.context(df2_.landing(), 1, static_cast<int64_t>(pos_last), err)) {
                                    return false;
                                }
                                ho_recycle_guard.stream_synced = true;
                                ++df2_deferred_hits_;
                                detail::NextWindowSelection sel{};
                                sel.window_tokens = std::move(dfr.window_tokens);
                                sel.from_sfx = true;
                                sel.sfx_match = dfr.sfx_match;
                                sel.T_base = static_cast<int32_t>(sel.window_tokens.size());
                                out.next_window_tokens = sel.window_tokens;
                                next_from_sfx = true;
                                record_next_window_meta(committed_pos_, sel, nullptr, 0);
                            } else {
                                int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                                float pp[strata::core::Dflash2Drafter::kDrafts];
                                if (!df2_.draft(df2_.landing(), 1, static_cast<int64_t>(pos_last),
                                                sampled_tok, dd, pp, err)) {
                                    return false;
                                }
                                ho_recycle_guard.stream_synced = true;
                                detail::NextWindowInputs nwi{};
                                nwi.anchor     = static_cast<uint32_t>(sampled_tok);
                                nwi.eff_room   = eff_room;
                                nwi.s_mtp_cap  = df2_s_cap;
                                nwi.n_vocab    = static_cast<int32_t>(g_.n_vocab);
                                nwi.use_mtp    = false;
                                nwi.draft_on   = true;
                                nwi.df2_active = true;
                                nwi.mtp_prob   = false;
                                nwi.draft_conf = cfg_.draft_conf;
                                nwi.drafts     = dd;
                                nwi.dprob      = pp;
                                nwi.n_drafts   = df2_ndraft_;
                                nwi.eos_ids    = &cfg_.eos_ids;
                                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                                    nwi, spec_cfg_,
                                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.drafter() : nullptr,
                                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.lookup_source() : nullptr,
                                    *policy_);
                                out.next_window_tokens = sel.window_tokens;
                                next_from_sfx = sel.from_sfx;
                                record_next_window_meta(committed_pos_, sel, pp, df2_ndraft_);
                            }
                        } else {
                            if (!df2_.context(df2_.landing(), 1, static_cast<int64_t>(pos_last), err)) {
                                return false;
                            }
                            ho_recycle_guard.stream_synced = true;
                        }
                    }
                }
            }
#endif
            if (!has_mtp_ && !has_df2_ && eff_room > 1 && spec_cfg_.suffix_draft > 0 && sfx_tracker_.ready() && policy_) {
                detail::NextWindowInputs nwi{};
                nwi.anchor   = static_cast<uint32_t>(sampled_tok);
                nwi.eff_room = eff_room;
                nwi.n_vocab  = static_cast<int32_t>(g_.n_vocab);
                nwi.draft_on = false;
                nwi.eos_ids  = &cfg_.eos_ids;
                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                    nwi, spec_cfg_, &sfx_tracker_.drafter(), &sfx_tracker_.lookup_source(), *policy_);
                out.next_window_tokens = sel.window_tokens;
                next_from_sfx = sel.from_sfx;
                record_next_window_meta(committed_pos_, sel, nullptr, 0);
            }
            if (!eos && (!has_mtp_ || next_from_sfx)) {
                prefetch_ple_for_next_window(out.next_window_tokens);
            }
            return true;
        }

        // Case 3: Decode verify window (`HeadOutput` U-turn).
        const auto t_round_start = std::chrono::steady_clock::now();
        if (static_cast<int32_t>(n_tokens) > max_window_) {
            err = "strata_runtime: HeadOutput decode n_tokens=" + std::to_string(n_tokens) +
                  " exceeds max_window=" + std::to_string(max_window_);
            return false;
        }
        if (pending_window_ != static_cast<int32_t>(n_tokens) ||
            pending_pos_ != static_cast<int64_t>(position)) {
            err = "strata_runtime: HeadOutput decode verify window mismatch (pending_pos=" +
                  std::to_string(pending_pos_) + ", pending_window=" +
                  std::to_string(pending_window_) + ", req_pos=" +
                  std::to_string(position) + ", n_tokens=" + std::to_string(n_tokens) + ")";
            return false;
        }
        const int32_t eff_T = static_cast<int32_t>(n_tokens);

        bool cur_from_sfx = false;
        int32_t cur_sfx_match = 0;
        int32_t cur_T_base = eff_T;
        int32_t cur_chain_n = 0;
        int32_t cur_chain_match = 0;
        std::vector<float> cur_dprob;
        if (prev_win_valid_ && prev_win_pos_ == static_cast<int64_t>(position) &&
            token_ids != nullptr && prev_win_tokens_.size() >= static_cast<size_t>(eff_T)) {
            bool match_all = true;
            for (int32_t i = 0; i < eff_T; ++i) {
                if (prev_win_tokens_[static_cast<size_t>(i)] != token_ids[static_cast<size_t>(i)]) {
                    match_all = false;
                    break;
                }
            }
            if (match_all) {
                cur_from_sfx    = prev_win_from_sfx_;
                cur_sfx_match   = prev_win_sfx_match_;
                cur_T_base      = std::min<int32_t>(prev_win_T_base_, eff_T);
                cur_chain_n     = std::max<int32_t>(0, eff_T - cur_T_base);
                cur_chain_match = (cur_chain_n > 0) ? prev_win_chain_match_ : 0;
                cur_dprob       = std::move(prev_win_dprob_);
            }
        }
        clear_prev_window_meta();

        scratch_toks_i32_.resize(static_cast<size_t>(eff_T));
        for (int32_t i = 0; i < eff_T; ++i) {
            scratch_toks_i32_[static_cast<size_t>(i)] = token_ids ? static_cast<int32_t>(token_ids[i]) : 0;
        }
        int32_t n_spec_q = 0;
        if (has_mtp_ && mtp_) {
            if (!flush_mtp_pending(position, scratch_toks_i32_[0], err)) {
                return false;
            }
            const bool sampled = sampling.temperature > 0.0f;
            if (!cur_from_sfx && detail::should_apply_mtp_spec_q(
                    has_mtp_, mtp_->prob(), sampled, /*is_prefill_final=*/false,
                    static_cast<uint32_t>(eff_T), static_cast<int32_t>(mtp_q_drafts_.size()))) {
                n_spec_q = detail::count_matching_mtp_spec_q_drafts(
                    mtp_q_valid_, mtp_q_pos_, mtp_q_anchor_, mtp_q_drafts_,
                    static_cast<int64_t>(position), token_ids, static_cast<uint32_t>(eff_T));
            }
            mtp_q_valid_ = false;
            mtp_q_drafts_.clear();
        }

        int32_t sampled_out[strata::kernels::kVerifyNarrowT];
        strata::kernels::SamplerParams sp{};
        if (!eval_head_output_tokens(hidden_slice.head_rows, eff_T, static_cast<int64_t>(position),
                                     token_ids, /*is_prefill_final=*/false, sampling,
                                     n_spec_q, sampled_out, sp, err)) {
            return false;
        }
        if (has_mtp_ && mtp_) {
            mtp_->set_draft_sampling(sp);
        }

        const detail::VerifyWindowVerdict verdict =
            detail::evaluate_verify_window(token_ids, sampled_out, static_cast<uint32_t>(eff_T), cfg_.eos_ids);

        // Launch async adaptive VRAM swaps overlapped with Stage 0 commit + drafter.
        struct AdaptScopeJoin {
            Impl* self;
            ~AdaptScopeJoin() {
                if (self) self->join_adapt_thread_noerr();
            }
        } adapt_scope_join{this};
        launch_adapt_round_if_due();

        // CRITICAL HeadOutput rollback invariant: immediately commit/rollback Stage 0's OWN KV/GDN
        // (`0..end_layer`) to `verdict.kept` so Stage 0 receives `rb = 0` on the next ForwardWindow.
        if (!stages_[0]->ver.commit(verdict.kept, err)) return false;
        committed_pos_ = static_cast<int64_t>(position) + verdict.kept;
        committed_tokens_.insert(committed_tokens_.end(),
                                 scratch_toks_i32_.begin(), scratch_toks_i32_.begin() + verdict.kept);
        pending_window_ = 0;
        pending_pos_ = 0;
        pending_tokens_.clear();

        if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) {
            sfx_tracker_.on_decode_verdict(
                scratch_toks_i32_[0], verdict.emitted_tokens, verdict.stopped_eos,
                verdict.bonus_token, committed_tokens_);
            if (cur_from_sfx && eff_T > 1) {
                ++sfx_windows_;
                sfx_drafts_ += (eff_T - 1);
                sfx_ok_ += static_cast<int64_t>(verdict.accepted_count);
                sfx_tracker_.drafter().observe(eff_T - 1, static_cast<int>(verdict.accepted_count));
            }
        }
        if (cur_chain_n > 0) {
            ++chain_windows_;
            chain_drafts_ += cur_chain_n;
            chain_ok_ += std::max<int64_t>(0, static_cast<int64_t>(verdict.accepted_count) - (cur_T_base - 1));
        }

        out.new_committed_pos        = static_cast<uint32_t>(committed_pos_);
        out.accepted_count           = verdict.accepted_count;
        out.upstream_rollback_tokens = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>(n_tokens) - verdict.kept));
        out.emitted_tokens           = verdict.emitted_tokens;
        out.emitted_flags            = verdict.emitted_flags;
        if (!verdict.stopped_eos) {
            out.next_window_tokens.push_back(static_cast<uint32_t>(verdict.bonus_token));
        }

        const int32_t ctx_room = static_cast<int32_t>(
            std::clamp<int64_t>(max_context_ - committed_pos_, 0, win_cap_));
        const int32_t eff_room = (!verdict.stopped_eos && max_draft_tokens > 0 && win_cap_ > 1 && ctx_room > 1)
            ? std::min<int32_t>({win_cap_, static_cast<int32_t>(max_draft_tokens) + 1, ctx_room})
            : 1;

        bool have_mtp_drafts = false;
        int32_t mtp_dd[strata::kernels::kVerifyNarrowT] = {};
        float   mtp_pp[strata::kernels::kVerifyNarrowT] = {};
        int32_t mtp_n_out = 0;
        int32_t mtp_s_cap = 1;

        bool have_df2_drafts = false;
        bool df2_took_deferred = false;
        detail::NextWindowSelection df2_deferred_sel{};
#if defined(STRATA_HAVE_DFLASH2)
        int32_t df2_dd[strata::core::Dflash2Drafter::kDrafts] = {};
        float   df2_pp[strata::core::Dflash2Drafter::kDrafts] = {};
        int32_t df2_s_cap = 1;
#endif

        if (has_mtp_ && mtp_) {
            const int a = verdict.kept - 1;
            if (!save_mtp_pending_row(ho_R_dev_ + static_cast<size_t>(a) * row_w,
                                      static_cast<int64_t>(position) + a, /*written_tok=*/-1,
                                      stages_.back()->ver.stream(), err)) {
                return false;
            }
            const int32_t eff_drafts = (eff_room > 1 && mtp_ndraft_ > 0)
                ? std::min<int32_t>(mtp_ndraft_, eff_room - 1)
                : 0;
            if (eff_drafts > 0) {
                if (mtp_->coupled() && sp.penalty_last_n > 0) {
                    const std::vector<int32_t> tail = detail::build_mtp_draft_history_tail(
                        sampling.recent_tokens, sampling.n_recent, token_ids, verdict.kept, /*is_prefill_final=*/false);
                    mtp_->set_draft_history(tail.empty() ? nullptr : tail.data(),
                                            static_cast<int64_t>(tail.size()), verdict.bonus_token);
                }
                mtp_->set_max_drafts(eff_drafts);
                mtp_chain_st_ = {};
                mtp_chain_rows_ = 1;
                mtp_chain_s_cap_ = eff_drafts + 1;
                if (policy_) policy_->set_context(committed_pos_);
                int n_out = 0;
                if (!mtp_->draft_long(static_cast<int>(eff_T), sampled_out, static_cast<int64_t>(position), a,
                                      mtp_dd, err, mtp_pp, static_cast<float>(spec_cfg_.spec_min_p), &n_out)) {
                    return false;
                }
                mtp_boundary_.written_tok = sampled_out[a];
                have_mtp_drafts = true;
                mtp_n_out = n_out;
                mtp_s_cap = eff_drafts + 1;
            } else {
                if (!mtp_->prefill(ho_R_dev_, sampled_out, static_cast<int64_t>(verdict.kept),
                                   static_cast<int64_t>(position), err)) {
                    return false;
                }
                mtp_boundary_.written_tok = sampled_out[a];
            }
        }

#if defined(STRATA_HAVE_DFLASH2)
        if (has_df2_) {
            const float* tap_ptr = nullptr;
            bool tap_ok = false;
            if (!prepare_verify_taps_for_df2(verdict.kept, remote_taps, n_remote_taps, 0,
                                             tap_ptr, tap_ok, "head_output decode window", err)) {
                return false;
            }
            if (tap_ok) {
                const strata::core::OnDevice on_df2(df2_.device());
                df2_.note_rows(scratch_toks_i32_.data(), verdict.kept, static_cast<int64_t>(position));
                if (eff_room > 1 && df2_ring_valid_) {
                    df2_s_cap = std::min<int32_t>(df2_ndraft_ + 1, eff_room);
                    detail::DeferredDf2Pick dfr{};
                    if (spec_cfg_.suffix_draft > 0 && sfx_tracker_.ready() && policy_) {
                        policy_->set_context(committed_pos_);
                        dfr = detail::try_df2_deferred_lookup(
                            static_cast<uint32_t>(verdict.bonus_token), eff_room, df2_s_cap,
                            static_cast<int32_t>(g_.n_vocab), cfg_.eos_ids, spec_cfg_,
                            sfx_tracker_.drafter(), *policy_);
                    }
                    if (dfr.take_lookup) {
                        if (!df2_.context(tap_ptr, verdict.kept, static_cast<int64_t>(position), err)) {
                            return false;
                        }
                        ++df2_deferred_hits_;
                        df2_took_deferred = true;
                        df2_deferred_sel.window_tokens = std::move(dfr.window_tokens);
                        df2_deferred_sel.from_sfx = true;
                        df2_deferred_sel.sfx_match = dfr.sfx_match;
                        df2_deferred_sel.T_base = static_cast<int32_t>(df2_deferred_sel.window_tokens.size());
                    } else {
                        if (!df2_.draft(tap_ptr, verdict.kept, static_cast<int64_t>(position),
                                        verdict.bonus_token, df2_dd, df2_pp, err)) {
                            return false;
                        }
                        have_df2_drafts = true;
                    }
                } else {
                    if (!df2_.context(tap_ptr, verdict.kept, static_cast<int64_t>(position), err)) {
                        return false;
                    }
                }
            }
        }
#endif

        if (!finish_adapt_round(err)) {
            return false;
        }
        adapt_scope_join.self = nullptr;

        const auto t_step_exit = std::chrono::steady_clock::now();
        const double local_ms =
            std::chrono::duration<double, std::milli>(t_step_exit - t_round_start).count();
        const double inter_step_ms = has_prev_step_exit_
            ? std::chrono::duration<double, std::milli>(t_step_exit - prev_step_exit_).count()
            : -1.0;
        const double round_ms = detail::select_policy_round_ms(
            /*is_pp_tail=*/true, has_prev_step_exit_, local_ms, inter_step_ms);
        prev_step_exit_ = t_step_exit;
        has_prev_step_exit_ = true;
        if (policy_) {
            policy_->set_context(static_cast<long long>(position));
            if (spec_cfg_.spec_cost && has_mtp_ && !cur_from_sfx && !cur_dprob.empty() && cur_T_base > 1) {
                const int n_p = std::min<int>(cur_T_base - 1, static_cast<int>(cur_dprob.size()));
                policy_->observe_probs(cur_dprob.data(), n_p, static_cast<int>(verdict.accepted_count));
            }
            if (cur_chain_n == 0) {
                policy_->observe(cur_from_sfx, eff_T, static_cast<int>(verdict.accepted_count), cur_sfx_match, round_ms);
            } else {
                policy_->observe_chain(cur_T_base, cur_chain_n, static_cast<int>(verdict.accepted_count),
                                       cur_chain_match, round_ms);
            }
            policy_->set_context(committed_pos_);
        }

        bool next_from_sfx = false;
        if (!verdict.stopped_eos && eff_room > 1 && policy_) {
            if (df2_took_deferred) {
                out.next_window_tokens = df2_deferred_sel.window_tokens;
                next_from_sfx = true;
                record_next_window_meta(committed_pos_, df2_deferred_sel, nullptr, 0);
            } else if (have_mtp_drafts) {
                detail::NextWindowInputs nwi{};
                nwi.anchor     = static_cast<uint32_t>(verdict.bonus_token);
                nwi.eff_room   = eff_room;
                nwi.s_mtp_cap  = mtp_s_cap;
                nwi.n_vocab    = static_cast<int32_t>(g_.n_vocab);
                nwi.use_mtp    = true;
                nwi.draft_on   = true;
                nwi.df2_active = false;
                nwi.mtp_prob   = mtp_->prob();
                nwi.chain_rows = mtp_chain_rows_;
                nwi.draft_conf = 0.0;
                nwi.drafts     = mtp_dd;
                nwi.dprob      = mtp_pp;
                nwi.n_drafts   = mtp_n_out;
                nwi.eos_ids    = &cfg_.eos_ids;
                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                    nwi, spec_cfg_,
                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.drafter() : nullptr,
                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.lookup_source() : nullptr,
                    *policy_);
                out.next_window_tokens = sel.window_tokens;
                next_from_sfx = sel.from_sfx;
                record_next_window_meta(committed_pos_, sel, mtp_pp, mtp_n_out);
                if (sel.allow_mtp_spec_q && sel.mtp_q_count > 0 &&
                    out.next_window_tokens.size() >= static_cast<size_t>(1 + sel.mtp_q_count)) {
                    mtp_q_valid_  = true;
                    mtp_q_pos_    = committed_pos_;
                    mtp_q_anchor_ = out.next_window_tokens[0];
                    mtp_q_drafts_.assign(out.next_window_tokens.begin() + 1,
                                         out.next_window_tokens.begin() + 1 + sel.mtp_q_count);
                }
            }
#if defined(STRATA_HAVE_DFLASH2)
            else if (have_df2_drafts) {
                detail::NextWindowInputs nwi{};
                nwi.anchor     = static_cast<uint32_t>(verdict.bonus_token);
                nwi.eff_room   = eff_room;
                nwi.s_mtp_cap  = df2_s_cap;
                nwi.n_vocab    = static_cast<int32_t>(g_.n_vocab);
                nwi.use_mtp    = false;
                nwi.draft_on   = true;
                nwi.df2_active = true;
                nwi.mtp_prob   = false;
                nwi.draft_conf = cfg_.draft_conf;
                nwi.drafts     = df2_dd;
                nwi.dprob      = df2_pp;
                nwi.n_drafts   = df2_ndraft_;
                nwi.eos_ids    = &cfg_.eos_ids;
                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                    nwi, spec_cfg_,
                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.drafter() : nullptr,
                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.lookup_source() : nullptr,
                    *policy_);
                out.next_window_tokens = sel.window_tokens;
                next_from_sfx = sel.from_sfx;
                record_next_window_meta(committed_pos_, sel, df2_pp, df2_ndraft_);
            }
#endif
            else if (!has_mtp_ && !has_df2_ && spec_cfg_.suffix_draft > 0 && sfx_tracker_.ready()) {
                detail::NextWindowInputs nwi{};
                nwi.anchor   = static_cast<uint32_t>(verdict.bonus_token);
                nwi.eff_room = eff_room;
                nwi.n_vocab  = static_cast<int32_t>(g_.n_vocab);
                nwi.draft_on = false;
                nwi.eos_ids  = &cfg_.eos_ids;
                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                    nwi, spec_cfg_, &sfx_tracker_.drafter(), &sfx_tracker_.lookup_source(), *policy_);
                out.next_window_tokens = sel.window_tokens;
                next_from_sfx = sel.from_sfx;
                record_next_window_meta(committed_pos_, sel, nullptr, 0);
            }
        }
        if (!verdict.stopped_eos && (!has_mtp_ || next_from_sfx)) {
            prefetch_ple_for_next_window(out.next_window_tokens);
        }
        return true;
    }

    bool stage_output_step(bool is_prefill_final, bool tail_reduce, bool no_hidden_out,
                           uint32_t position, uint32_t rollback_tokens,
                           uint32_t n_tokens, const uint32_t* token_ids, const float* hidden_in_f32,
                           const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                           const SamplingConfig& sampling, uint32_t max_draft_tokens,
                           StepOutput& out, std::string& err) {
        if (!initialized_) { err = "strata_runtime: not initialized"; return false; }
        if (!owns_output()) { err = "strata_runtime: StageOutputStep called on non-output stage"; return false; }
        if (n_tokens == 0) { err = "strata_runtime: StageOutputStep n_tokens == 0"; return false; }
        const strata::core::OnDevice on_dev(device_);
        if (!finish_adapt_round(err)) return false;
        if (head_output_) {
            return head_output_step(is_prefill_final, tail_reduce, no_hidden_out,
                                    position, rollback_tokens, n_tokens, token_ids, hidden_in_f32,
                                    remote_taps, n_remote_taps, sampling, max_draft_tokens, out, err);
        }
        (void) tail_reduce;
        (void) no_hidden_out;
        if (!is_first_ && hidden_in_f32 == nullptr) {
            err = "strata_runtime: StageOutputStep on non-first stage requires hidden_in_f32";
            return false;
        }
        if (!settle_pending_window(rollback_tokens, err)) return false;

        out = StepOutput{};
#if !defined(STRATA_HAVE_DFLASH2)
        (void) remote_taps; (void) n_remote_taps; (void) max_draft_tokens;
#endif
        const size_t row_w = (size_t) g_.hc * (size_t) g_.n_embd;

        if (is_prefill_final) {
            const uint32_t prefix_n = n_tokens - 1;
            const uint32_t pos_last = position + prefix_n;
            const int32_t last_tok = token_ids ? (int32_t) token_ids[prefix_n] : 0;
            clear_prev_window_meta();
            has_prev_step_exit_ = false;
            if (!apply_pending_adapt(/*wait=*/true, err)) return false;
            if (prefix_n > 0) {
                if (!run_prefill_tokens(position, prefix_n, token_ids, hidden_in_f32,
                                        remote_taps, n_remote_taps, /*remote_base_row=*/0,
                                        /*tail_reduce=*/false, /*no_hidden_out=*/true, nullptr, err,
                                        has_mtp_ ? &last_tok : nullptr)) {
                    return false;
                }
            } else if (has_mtp_ && mtp_) {
                if (!flush_mtp_pending(pos_last, last_tok, err)) {
                    return false;
                }
            }
            if (!is_first_) {
                detail::pack_verifier_handoff_in(hidden_in_f32 + (size_t) prefix_n * row_w,
                                                 1, (int32_t) g_.hc, (int32_t) g_.n_embd, hand_in_host_);
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
            const uint32_t last_u32 = (uint32_t) last_tok;
            strata::kernels::SamplerParams sp{};
            if (!configure_verifier_sampling(sampling, &last_u32, 1, /*is_prefill_final=*/true, err, &sp)) {
                return false;
            }
            if (has_mtp_ && mtp_) {
                mtp_->set_draft_sampling(sp);
                mtp_q_valid_ = false;
                mtp_q_drafts_.clear();
            }
            if (!ensure_elastic_kv(static_cast<int64_t>(pos_last) + 1 + 64, err)) {
                return false;
            }
            int32_t sampled_tok = 0;
            if (!run_verifier(1, &last_tok, (int64_t) pos_last, &sampled_tok, err)) {
                return false;
            }
            if (!stages_[0]->ver.commit(1, err)) return false;
            committed_pos_ = (int64_t) pos_last + 1;
            committed_tokens_.push_back(last_tok);

            const bool eos = detail::is_eos_token(sampled_tok, cfg_.eos_ids);
            if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) {
                sfx_tracker_.on_prefill_final(last_tok, sampled_tok, eos, committed_tokens_);
            }
            out.new_committed_pos = (uint32_t) committed_pos_;
            out.accepted_count = 0;
            out.upstream_rollback_tokens = 0;
            out.emitted_tokens.push_back((uint32_t) sampled_tok);
            out.emitted_flags.push_back(eos ? kEmittedFlagEos : 0u);

            if (!eos) {
                out.next_window_tokens.push_back((uint32_t) sampled_tok);
            }
            const int32_t ctx_room = static_cast<int32_t>(
                std::clamp<int64_t>(max_context_ - committed_pos_, 0, win_cap_));
            const int32_t eff_room = (!eos && max_draft_tokens > 0 && win_cap_ > 1 && ctx_room > 1)
                ? std::min<int32_t>({win_cap_, static_cast<int32_t>(max_draft_tokens) + 1, ctx_room})
                : 1;
            if (policy_) policy_->set_context(committed_pos_);
            bool next_from_sfx = false;

            if (has_mtp_ && mtp_) {
                // Save R[pos_last] BEFORE mtp_->draft / prefill so prefix branching after save/restore
                // or stop/EOS can rewrite cell `pos_last` if the next token differs from `sampled_tok`.
                if (!save_mtp_pending_row(stages_.back()->ver.final_R_all(), (int64_t) pos_last,
                                          /*written_tok=*/-1, stages_.back()->ver.stream(), err)) {
                    return false;
                }
                const int32_t eff_drafts = (eff_room > 1 && mtp_ndraft_ > 0)
                    ? std::min<int32_t>(mtp_ndraft_, eff_room - 1)
                    : 0;
                if (eff_drafts > 0) {
                    if (mtp_->coupled() && sp.penalty_last_n > 0) {
                        const std::vector<int32_t> tail = detail::build_mtp_draft_history_tail(
                            sampling.recent_tokens, sampling.n_recent, nullptr, 0, /*is_prefill_final=*/true);
                        mtp_->set_draft_history(tail.empty() ? nullptr : tail.data(),
                                                static_cast<int64_t>(tail.size()), sampled_tok);
                    }
                    mtp_->set_max_drafts(eff_drafts);
                    mtp_chain_st_ = {};
                    mtp_chain_rows_ = 1;
                    mtp_chain_s_cap_ = eff_drafts + 1;
                    int32_t dd[strata::kernels::kVerifyNarrowT] = {};
                    float   pp[strata::kernels::kVerifyNarrowT] = {};
                    int n_out = 0;
                    if (!mtp_->draft(1, &sampled_tok, (int64_t) pos_last, 0, dd, err, pp,
                                     static_cast<float>(spec_cfg_.spec_min_p), &n_out)) {
                        return false;
                    }
                    mtp_boundary_.written_tok = sampled_tok;
                    detail::NextWindowInputs nwi{};
                    nwi.anchor     = static_cast<uint32_t>(sampled_tok);
                    nwi.eff_room   = eff_room;
                    nwi.s_mtp_cap  = eff_drafts + 1;
                    nwi.n_vocab    = static_cast<int32_t>(g_.n_vocab);
                    nwi.use_mtp    = true;
                    nwi.draft_on   = true;
                    nwi.df2_active = false;
                    nwi.mtp_prob   = mtp_->prob();
                    nwi.chain_rows = mtp_chain_rows_;
                    nwi.draft_conf = 0.0;
                    nwi.drafts     = dd;
                    nwi.dprob      = pp;
                    nwi.n_drafts   = n_out;
                    nwi.eos_ids    = &cfg_.eos_ids;
                    const detail::NextWindowSelection sel = detail::select_next_spec_window(
                        nwi, spec_cfg_,
                        (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.drafter() : nullptr,
                        (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.lookup_source() : nullptr,
                        *policy_);
                    out.next_window_tokens = sel.window_tokens;
                    next_from_sfx = sel.from_sfx;
                    record_next_window_meta(committed_pos_, sel, pp, n_out);
                    if (sel.allow_mtp_spec_q && sel.mtp_q_count > 0 &&
                        out.next_window_tokens.size() >= static_cast<size_t>(1 + sel.mtp_q_count)) {
                        mtp_q_valid_  = true;
                        mtp_q_pos_    = committed_pos_;
                        mtp_q_anchor_ = out.next_window_tokens[0];
                        mtp_q_drafts_.assign(out.next_window_tokens.begin() + 1,
                                             out.next_window_tokens.begin() + 1 + sel.mtp_q_count);
                    }
                } else {
                    if (!mtp_->prefill(stages_.back()->ver.final_R_all(), &sampled_tok, 1, (int64_t) pos_last, err)) {
                        return false;
                    }
                    mtp_boundary_.written_tok = sampled_tok;
                }
            }
#if defined(STRATA_HAVE_DFLASH2)
            if (has_df2_) {
                const float* tap_ptr = nullptr;
                bool tap_ok = false;
                if (!prepare_verify_taps_for_df2(1, remote_taps, n_remote_taps, (int64_t) prefix_n,
                                                 tap_ptr, tap_ok, "prefill_final", err)) {
                    return false;
                }
                if (tap_ok) {
                    const strata::core::OnDevice on_df2(df2_.device());
                    df2_.note_rows(&last_tok, 1, (int64_t) pos_last);
                    if (eff_room > 1 && df2_ring_valid_) {
                        const int32_t df2_s_cap = std::min<int32_t>(df2_ndraft_ + 1, eff_room);
                        detail::DeferredDf2Pick dfr{};
                        if (spec_cfg_.suffix_draft > 0 && sfx_tracker_.ready() && policy_) {
                            dfr = detail::try_df2_deferred_lookup(
                                static_cast<uint32_t>(sampled_tok), eff_room, df2_s_cap,
                                static_cast<int32_t>(g_.n_vocab), cfg_.eos_ids, spec_cfg_,
                                sfx_tracker_.drafter(), *policy_);
                        }
                        if (dfr.take_lookup) {
                            if (!df2_.context(tap_ptr, 1, (int64_t) pos_last, err)) {
                                return false;
                            }
                            ++df2_deferred_hits_;
                            detail::NextWindowSelection sel{};
                            sel.window_tokens = std::move(dfr.window_tokens);
                            sel.from_sfx = true;
                            sel.sfx_match = dfr.sfx_match;
                            sel.T_base = static_cast<int32_t>(sel.window_tokens.size());
                            out.next_window_tokens = sel.window_tokens;
                            next_from_sfx = true;
                            record_next_window_meta(committed_pos_, sel, nullptr, 0);
                        } else {
                            int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                            float pp[strata::core::Dflash2Drafter::kDrafts];
                            if (!df2_.draft(tap_ptr, 1, (int64_t) pos_last, sampled_tok, dd, pp, err)) {
                                return false;
                            }
                            detail::NextWindowInputs nwi{};
                            nwi.anchor     = static_cast<uint32_t>(sampled_tok);
                            nwi.eff_room   = eff_room;
                            nwi.s_mtp_cap  = df2_s_cap;
                            nwi.n_vocab    = static_cast<int32_t>(g_.n_vocab);
                            nwi.use_mtp    = false;
                            nwi.draft_on   = true;
                            nwi.df2_active = true;
                            nwi.mtp_prob   = false;
                            nwi.draft_conf = cfg_.draft_conf;
                            nwi.drafts     = dd;
                            nwi.dprob      = pp;
                            nwi.n_drafts   = df2_ndraft_;
                            nwi.eos_ids    = &cfg_.eos_ids;
                            const detail::NextWindowSelection sel = detail::select_next_spec_window(
                                nwi, spec_cfg_,
                                (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.drafter() : nullptr,
                                (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.lookup_source() : nullptr,
                                *policy_);
                            out.next_window_tokens = sel.window_tokens;
                            next_from_sfx = sel.from_sfx;
                            record_next_window_meta(committed_pos_, sel, pp, df2_ndraft_);
                        }
                    } else {
                        if (!df2_.context(tap_ptr, 1, (int64_t) pos_last, err)) {
                            return false;
                        }
                    }
                }
            }
#endif
            if (!has_mtp_ && !has_df2_ && eff_room > 1 && spec_cfg_.suffix_draft > 0 && sfx_tracker_.ready() && policy_) {
                detail::NextWindowInputs nwi{};
                nwi.anchor   = static_cast<uint32_t>(sampled_tok);
                nwi.eff_room = eff_room;
                nwi.n_vocab  = static_cast<int32_t>(g_.n_vocab);
                nwi.draft_on = false;
                nwi.eos_ids  = &cfg_.eos_ids;
                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                    nwi, spec_cfg_, &sfx_tracker_.drafter(), &sfx_tracker_.lookup_source(), *policy_);
                out.next_window_tokens = sel.window_tokens;
                next_from_sfx = sel.from_sfx;
                record_next_window_meta(committed_pos_, sel, nullptr, 0);
            }
            if (!eos && (!has_mtp_ || next_from_sfx)) {
                prefetch_ple_for_next_window(out.next_window_tokens);
            }
            return true;
        }

        // Decode verify window (T = 1..max_window_)
        const auto t_round_start = std::chrono::steady_clock::now();
        if ((int32_t) n_tokens > max_window_) {
            err = "strata_runtime: StageOutputStep decode n_tokens=" + std::to_string(n_tokens) +
                  " exceeds max_window=" + std::to_string(max_window_);
            return false;
        }
        int32_t eff_T = std::min<int32_t>(static_cast<int32_t>(n_tokens), std::max<int32_t>(1, win_cap_));

        bool cur_from_sfx = false;
        int32_t cur_sfx_match = 0;
        int32_t cur_T_base = eff_T;
        int32_t cur_chain_n = 0;
        int32_t cur_chain_match = 0;
        std::vector<float> cur_dprob;
        if (prev_win_valid_ && prev_win_pos_ == static_cast<int64_t>(position) &&
            token_ids != nullptr && prev_win_tokens_.size() >= static_cast<size_t>(eff_T)) {
            bool match_all = true;
            for (int32_t i = 0; i < eff_T; ++i) {
                if (prev_win_tokens_[static_cast<size_t>(i)] != token_ids[static_cast<size_t>(i)]) {
                    match_all = false;
                    break;
                }
            }
            if (match_all) {
                cur_from_sfx    = prev_win_from_sfx_;
                cur_sfx_match   = prev_win_sfx_match_;
                cur_T_base      = std::min<int32_t>(prev_win_T_base_, eff_T);
                cur_chain_n     = std::max<int32_t>(0, eff_T - cur_T_base);
                cur_chain_match = (cur_chain_n > 0) ? prev_win_chain_match_ : 0;
                cur_dprob       = std::move(prev_win_dprob_);
            }
        }
        clear_prev_window_meta();

        scratch_toks_i32_.resize(static_cast<size_t>(eff_T));
        for (int32_t i = 0; i < eff_T; ++i) {
            scratch_toks_i32_[static_cast<size_t>(i)] = token_ids ? static_cast<int32_t>(token_ids[i]) : 0;
        }
        if (has_mtp_ && mtp_) {
            if (!flush_mtp_pending(position, scratch_toks_i32_[0], err)) {
                return false;
            }
        }
        if (!is_first_) {
            detail::pack_verifier_handoff_in(hidden_in_f32, eff_T,
                                             (int32_t) g_.hc, (int32_t) g_.n_embd, hand_in_host_);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        strata::kernels::SamplerParams sp{};
        if (!configure_verifier_sampling(sampling, token_ids, eff_T, /*is_prefill_final=*/false, err, &sp)) {
            return false;
        }
        int32_t n_spec_q = 0;
        if (has_mtp_ && mtp_) {
            mtp_->set_draft_sampling(sp);
            const bool sampled = !sp.greedy && sp.temperature > 0.0f;
            if (!cur_from_sfx && detail::should_apply_mtp_spec_q(
                    has_mtp_, mtp_->prob(), sampled, /*is_prefill_final=*/false,
                    static_cast<uint32_t>(eff_T), static_cast<int32_t>(mtp_q_drafts_.size()))) {
                n_spec_q = detail::count_matching_mtp_spec_q_drafts(
                    mtp_q_valid_, mtp_q_pos_, mtp_q_anchor_, mtp_q_drafts_,
                    static_cast<int64_t>(position), token_ids, static_cast<uint32_t>(eff_T));
            }
            mtp_q_valid_ = false;
            mtp_q_drafts_.clear();
            if (n_spec_q > 0) {
                stages_[0]->ver.set_spec_q(mtp_->spec_q(), n_spec_q);
            }
        }

        // Ensure elastic KV holds the upcoming verify window BEFORE lagged adapt / verify.
        if (!ensure_elastic_kv(static_cast<int64_t>(position) + static_cast<int64_t>(eff_T) + 64, err)) {
            return false;
        }

        // Advance lagged adaptive VRAM swaps ONCE before verify (not repeated on OOM retry).
        if (!tick_pending_adapt(err)) return false;

        int32_t sampled_out[strata::kernels::kVerifyNarrowT];
        const int32_t orig_spec_q = n_spec_q;
        int32_t cur_spec_q = n_spec_q;
        bool run_ok = run_verifier((int) eff_T, scratch_toks_i32_.data(), (int64_t) position, sampled_out, err,
                                   /*window_invariant=*/(cur_spec_q > 0));
        while (!run_ok && detail::should_retry_verify_oom(eff_T, dispatch_.failed, err)) {
            const int32_t failed_T = eff_T;
            eff_T = detail::shrink_verify_oom_cap(failed_T, win_cap_);
            win_cap_ = eff_T;
            if (policy_) policy_->disable(failed_T);
            cur_T_base = std::min<int32_t>(cur_T_base, eff_T);
            cur_chain_n = std::max<int32_t>(0, eff_T - cur_T_base);
            if (cur_chain_n == 0) cur_chain_match = 0;
            std::fprintf(stderr,
                         "strata_runtime: not enough VRAM left for a %d-token verify window: "
                         "windows are %d tokens at most from here\n",
                         failed_T, win_cap_);
            err.clear();
            if (!is_first_) {
                detail::pack_verifier_handoff_in(hidden_in_f32, eff_T,
                                                 (int32_t) g_.hc, (int32_t) g_.n_embd, hand_in_host_);
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
            if (!configure_verifier_sampling(sampling, token_ids, eff_T, /*is_prefill_final=*/false, err, &sp)) {
                return false;
            }
            cur_spec_q = (orig_spec_q > 0) ? std::min<int32_t>(orig_spec_q, eff_T - 1) : 0;
            if (cur_spec_q > 0 && has_mtp_ && mtp_) {
                stages_[0]->ver.set_spec_q(mtp_->spec_q(), cur_spec_q);
            }
            run_ok = run_verifier((int) eff_T, scratch_toks_i32_.data(), (int64_t) position, sampled_out, err,
                                  /*window_invariant=*/(cur_spec_q > 0));
        }
        if (!run_ok) {
            return false;
        }

        const detail::VerifyWindowVerdict verdict =
            detail::evaluate_verify_window(token_ids, sampled_out, static_cast<uint32_t>(eff_T), cfg_.eos_ids);

        // Launch overlapped background `adapt_thr_` right BEFORE `ver.commit()` (generate.cpp:27763-27770).
        // `adapt_scope_join` guarantees join on any early return or exception before leaving `stage_output_step()`.
        struct AdaptScopeJoin {
            Impl* self;
            ~AdaptScopeJoin() {
                if (self) self->join_adapt_thread_noerr();
            }
        } adapt_scope_join{this};
        launch_adapt_round_if_due();

        if (!stages_[0]->ver.commit(verdict.kept, err)) return false;
        committed_pos_ = (int64_t) position + verdict.kept;
        committed_tokens_.insert(committed_tokens_.end(),
                                 scratch_toks_i32_.begin(), scratch_toks_i32_.begin() + verdict.kept);
        if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) {
            sfx_tracker_.on_decode_verdict(
                scratch_toks_i32_[0], verdict.emitted_tokens, verdict.stopped_eos,
                verdict.bonus_token, committed_tokens_);
            if (cur_from_sfx && eff_T > 1) {
                ++sfx_windows_;
                sfx_drafts_ += (eff_T - 1);
                sfx_ok_ += static_cast<int64_t>(verdict.accepted_count);
                sfx_tracker_.drafter().observe(eff_T - 1, static_cast<int>(verdict.accepted_count));
            }
        }
        if (cur_chain_n > 0) {
            ++chain_windows_;
            chain_drafts_ += cur_chain_n;
            chain_ok_ += std::max<int64_t>(0, static_cast<int64_t>(verdict.accepted_count) - (cur_T_base - 1));
        }

        out.new_committed_pos        = (uint32_t) committed_pos_;
        out.accepted_count           = verdict.accepted_count;
        out.upstream_rollback_tokens = static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>(n_tokens) - verdict.kept));
        out.emitted_tokens           = verdict.emitted_tokens;
        out.emitted_flags            = verdict.emitted_flags;
        if (!verdict.stopped_eos) {
            out.next_window_tokens.push_back((uint32_t) verdict.bonus_token);
        }

        const int32_t ctx_room = static_cast<int32_t>(
            std::clamp<int64_t>(max_context_ - committed_pos_, 0, win_cap_));
        const int32_t eff_room = (!verdict.stopped_eos && max_draft_tokens > 0 && win_cap_ > 1 && ctx_room > 1)
            ? std::min<int32_t>({win_cap_, static_cast<int32_t>(max_draft_tokens) + 1, ctx_room})
            : 1;

        // Stage drafter outputs so `adapt_thr` overlaps with both `ver.commit()` and `draft()`.
        bool have_mtp_drafts = false;
        int32_t mtp_dd[strata::kernels::kVerifyNarrowT] = {};
        float   mtp_pp[strata::kernels::kVerifyNarrowT] = {};
        int32_t mtp_n_out = 0;
        int32_t mtp_s_cap = 1;

        bool have_df2_drafts = false;
        bool df2_took_deferred = false;
        detail::NextWindowSelection df2_deferred_sel{};
#if defined(STRATA_HAVE_DFLASH2)
        int32_t df2_dd[strata::core::Dflash2Drafter::kDrafts] = {};
        float   df2_pp[strata::core::Dflash2Drafter::kDrafts] = {};
        int32_t df2_s_cap = 1;
#endif

        if (has_mtp_ && mtp_) {
            const int a = verdict.kept - 1;
            // Save R[position + a] BEFORE mtp_->draft_long / prefill (draft_long can overwrite
            // window_R_[0] when a >= max_t_) so prefix restore/branching can rewrite cell `U - 1`
            // if the next token differs from `sampled_out[a]`.
            if (!save_mtp_pending_row(stages_.back()->ver.final_R_all() + (size_t) a * row_w,
                                      (int64_t) position + a, /*written_tok=*/-1,
                                      stages_.back()->ver.stream(), err)) {
                return false;
            }
            const int32_t eff_drafts = (eff_room > 1 && mtp_ndraft_ > 0)
                ? std::min<int32_t>(mtp_ndraft_, eff_room - 1)
                : 0;
            if (eff_drafts > 0) {
                if (mtp_->coupled() && sp.penalty_last_n > 0) {
                    const std::vector<int32_t> tail = detail::build_mtp_draft_history_tail(
                        sampling.recent_tokens, sampling.n_recent, token_ids, verdict.kept, /*is_prefill_final=*/false);
                    mtp_->set_draft_history(tail.empty() ? nullptr : tail.data(),
                                            static_cast<int64_t>(tail.size()), verdict.bonus_token);
                }
                mtp_->set_max_drafts(eff_drafts);
                mtp_chain_st_ = {};
                mtp_chain_rows_ = 1;
                mtp_chain_s_cap_ = eff_drafts + 1;
                if (policy_) policy_->set_context(committed_pos_);
                int n_out = 0;
                if (!mtp_->draft_long((int) eff_T, sampled_out, (int64_t) position, a, mtp_dd, err, mtp_pp,
                                      static_cast<float>(spec_cfg_.spec_min_p), &n_out)) {
                    return false;
                }
                mtp_boundary_.written_tok = sampled_out[a];
                have_mtp_drafts = true;
                mtp_n_out = n_out;
                mtp_s_cap = eff_drafts + 1;
            } else {
                if (!mtp_->prefill(stages_.back()->ver.final_R_all(), sampled_out, (int64_t) verdict.kept,
                                   (int64_t) position, err)) {
                    return false;
                }
                mtp_boundary_.written_tok = sampled_out[a];
            }
        }

#if defined(STRATA_HAVE_DFLASH2)
        if (has_df2_) {
            const float* tap_ptr = nullptr;
            bool tap_ok = false;
            if (!prepare_verify_taps_for_df2(verdict.kept, remote_taps, n_remote_taps, 0,
                                             tap_ptr, tap_ok, "decode window", err)) {
                return false;
            }
            if (tap_ok) {
                const strata::core::OnDevice on_df2(df2_.device());
                df2_.note_rows(scratch_toks_i32_.data(), verdict.kept, (int64_t) position);
                if (eff_room > 1 && df2_ring_valid_) {
                    df2_s_cap = std::min<int32_t>(df2_ndraft_ + 1, eff_room);
                    detail::DeferredDf2Pick dfr{};
                    if (spec_cfg_.suffix_draft > 0 && sfx_tracker_.ready() && policy_) {
                        policy_->set_context(committed_pos_);
                        dfr = detail::try_df2_deferred_lookup(
                            static_cast<uint32_t>(verdict.bonus_token), eff_room, df2_s_cap,
                            static_cast<int32_t>(g_.n_vocab), cfg_.eos_ids, spec_cfg_,
                            sfx_tracker_.drafter(), *policy_);
                    }
                    if (dfr.take_lookup) {
                        if (!df2_.context(tap_ptr, verdict.kept, (int64_t) position, err)) {
                            return false;
                        }
                        ++df2_deferred_hits_;
                        df2_took_deferred = true;
                        df2_deferred_sel.window_tokens = std::move(dfr.window_tokens);
                        df2_deferred_sel.from_sfx = true;
                        df2_deferred_sel.sfx_match = dfr.sfx_match;
                        df2_deferred_sel.T_base = static_cast<int32_t>(df2_deferred_sel.window_tokens.size());
                    } else {
                        if (!df2_.draft(tap_ptr, verdict.kept, (int64_t) position, verdict.bonus_token, df2_dd, df2_pp, err)) {
                            return false;
                        }
                        have_df2_drafts = true;
                    }
                } else {
                    if (!df2_.context(tap_ptr, verdict.kept, (int64_t) position, err)) {
                        return false;
                    }
                }
            }
        }
#endif

        // Join background `adapt_thr_` right after draft (generate.cpp:27810) before measuring `round_ms`.
        if (!finish_adapt_round(err)) {
            return false;
        }
        adapt_scope_join.self = nullptr;

        const auto t_step_exit = std::chrono::steady_clock::now();
        const double local_ms =
            std::chrono::duration<double, std::milli>(t_step_exit - t_round_start).count();
        const double inter_step_ms = has_prev_step_exit_
            ? std::chrono::duration<double, std::milli>(t_step_exit - prev_step_exit_).count()
            : -1.0;
        const double round_ms = detail::select_policy_round_ms(
            !is_first_, has_prev_step_exit_, local_ms, inter_step_ms);
        prev_step_exit_ = t_step_exit;
        has_prev_step_exit_ = true;
        if (policy_) {
            policy_->set_context(static_cast<long long>(position));
            if (spec_cfg_.spec_cost && has_mtp_ && !cur_from_sfx && !cur_dprob.empty() && cur_T_base > 1) {
                const int n_p = std::min<int>(cur_T_base - 1, static_cast<int>(cur_dprob.size()));
                policy_->observe_probs(cur_dprob.data(), n_p, static_cast<int>(verdict.accepted_count));
            }
            if (cur_chain_n == 0) {
                policy_->observe(cur_from_sfx, eff_T, static_cast<int>(verdict.accepted_count), cur_sfx_match, round_ms);
            } else {
                policy_->observe_chain(cur_T_base, cur_chain_n, static_cast<int>(verdict.accepted_count),
                                       cur_chain_match, round_ms);
            }
            policy_->set_context(committed_pos_);
        }

        // Select the next verify window (SuffixDrafter vs MTP/DFlash2 + optional lookup_chain).
        bool next_from_sfx = false;
        if (!verdict.stopped_eos && eff_room > 1 && policy_) {
            if (df2_took_deferred) {
                out.next_window_tokens = df2_deferred_sel.window_tokens;
                next_from_sfx = true;
                record_next_window_meta(committed_pos_, df2_deferred_sel, nullptr, 0);
            } else if (have_mtp_drafts) {
                detail::NextWindowInputs nwi{};
                nwi.anchor     = static_cast<uint32_t>(verdict.bonus_token);
                nwi.eff_room   = eff_room;
                nwi.s_mtp_cap  = mtp_s_cap;
                nwi.n_vocab    = static_cast<int32_t>(g_.n_vocab);
                nwi.use_mtp    = true;
                nwi.draft_on   = true;
                nwi.df2_active = false;
                nwi.mtp_prob   = mtp_->prob();
                nwi.chain_rows = mtp_chain_rows_;
                nwi.draft_conf = 0.0;
                nwi.drafts     = mtp_dd;
                nwi.dprob      = mtp_pp;
                nwi.n_drafts   = mtp_n_out;
                nwi.eos_ids    = &cfg_.eos_ids;
                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                    nwi, spec_cfg_,
                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.drafter() : nullptr,
                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.lookup_source() : nullptr,
                    *policy_);
                out.next_window_tokens = sel.window_tokens;
                next_from_sfx = sel.from_sfx;
                record_next_window_meta(committed_pos_, sel, mtp_pp, mtp_n_out);
                if (sel.allow_mtp_spec_q && sel.mtp_q_count > 0 &&
                    out.next_window_tokens.size() >= static_cast<size_t>(1 + sel.mtp_q_count)) {
                    mtp_q_valid_  = true;
                    mtp_q_pos_    = committed_pos_;
                    mtp_q_anchor_ = out.next_window_tokens[0];
                    mtp_q_drafts_.assign(out.next_window_tokens.begin() + 1,
                                         out.next_window_tokens.begin() + 1 + sel.mtp_q_count);
                }
            }
#if defined(STRATA_HAVE_DFLASH2)
            else if (have_df2_drafts) {
                detail::NextWindowInputs nwi{};
                nwi.anchor     = static_cast<uint32_t>(verdict.bonus_token);
                nwi.eff_room   = eff_room;
                nwi.s_mtp_cap  = df2_s_cap;
                nwi.n_vocab    = static_cast<int32_t>(g_.n_vocab);
                nwi.use_mtp    = false;
                nwi.draft_on   = true;
                nwi.df2_active = true;
                nwi.mtp_prob   = false;
                nwi.draft_conf = cfg_.draft_conf;
                nwi.drafts     = df2_dd;
                nwi.dprob      = df2_pp;
                nwi.n_drafts   = df2_ndraft_;
                nwi.eos_ids    = &cfg_.eos_ids;
                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                    nwi, spec_cfg_,
                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.drafter() : nullptr,
                    (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) ? &sfx_tracker_.lookup_source() : nullptr,
                    *policy_);
                out.next_window_tokens = sel.window_tokens;
                next_from_sfx = sel.from_sfx;
                record_next_window_meta(committed_pos_, sel, df2_pp, df2_ndraft_);
            }
#endif
            else if (!has_mtp_ && !has_df2_ && spec_cfg_.suffix_draft > 0 && sfx_tracker_.ready()) {
                detail::NextWindowInputs nwi{};
                nwi.anchor   = static_cast<uint32_t>(verdict.bonus_token);
                nwi.eff_room = eff_room;
                nwi.n_vocab  = static_cast<int32_t>(g_.n_vocab);
                nwi.draft_on = false;
                nwi.eos_ids  = &cfg_.eos_ids;
                const detail::NextWindowSelection sel = detail::select_next_spec_window(
                    nwi, spec_cfg_, &sfx_tracker_.drafter(), &sfx_tracker_.lookup_source(), *policy_);
                out.next_window_tokens = sel.window_tokens;
                next_from_sfx = sel.from_sfx;
                record_next_window_meta(committed_pos_, sel, nullptr, 0);
            }
        }
        if (!verdict.stopped_eos && (!has_mtp_ || next_from_sfx)) {
            prefetch_ple_for_next_window(out.next_window_tokens);
        }
        return true;
    }

    bool finalize_turn(uint32_t expected_pos, uint32_t pending_token, const float* pending_hidden_f32,
                       float* out_hidden_f32, uint8_t* out_flushed, uint32_t* out_final_pos, std::string& err) {
        if (!initialized_) { err = "strata_runtime: not initialized"; return false; }
        const strata::core::OnDevice on_dev(device_);
        if (!finish_adapt_round(err)) return false;
        if (pending_window_ > 0) {
            const int64_t diff = (int64_t) expected_pos - committed_pos_;
            const int32_t kept = std::clamp<int32_t>((int32_t) diff, 1, pending_window_);
            if (!commit_pending_window_impl(kept, err)) return false;
        }
        if (!stages_[0]->ver.wait_commit(err)) return false;
        if (!apply_pending_adapt(/*wait=*/true, err)) return false;
        clear_prev_window_meta();
        has_prev_step_exit_ = false;
        clear_ho_pf_local_taps_queue();
        if (has_mtp_ && mtp_) {
            const strata::core::OnDevice on_mtp(mtp_->device());
            if (!mtp_->idle(err)) return false;
            mtp_pending_copy_in_flight_ = false;
            mtp_q_valid_ = false;
            mtp_q_drafts_.clear();
        }

        if (out_flushed) *out_flushed = 0;
        if (pending_token != kNoPendingToken) {
            const int32_t tok = (int32_t) pending_token;
            if (has_mtp_ && mtp_ && !head_output_) {
                if (!flush_mtp_pending(static_cast<uint32_t>(committed_pos_), tok, err)) {
                    return false;
                }
            }
            if (!is_first_) {
                if (!pending_hidden_f32) {
                    err = "strata_runtime: FinalizeTurn flush on non-first stage requires pending_hidden_f32";
                    return false;
                }
                detail::pack_verifier_handoff_in(pending_hidden_f32, 1, (int32_t) g_.hc, (int32_t) g_.n_embd, hand_in_host_);
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
            if (!ensure_elastic_kv(committed_pos_ + 1 + 64, err)) {
                return false;
            }
            int32_t dummy_out = 0;
            stages_[0]->ver.set_head_sampling(false);
            if (!run_verifier(1, &tok, committed_pos_, &dummy_out, err)) {
                return false;
            }
            if (!is_last_ && out_hidden_f32 != nullptr) {
                detail::fold_verifier_handoff_out(hand_out_host_, 1, (int32_t) g_.hc, (int32_t) g_.n_embd, out_hidden_f32);
            }
            if (has_mtp_ && mtp_ && !head_output_) {
                if (!save_mtp_pending_row(stages_.back()->ver.final_R_all(), committed_pos_,
                                          /*written_tok=*/-1, stages_.back()->ver.stream(), err)) {
                    return false;
                }
            }
#if defined(STRATA_HAVE_DFLASH2)
            if (has_df2_ && !head_output_) {
                if (tap_plan_.all_local()) {
                    const float* tap_ptr = nullptr;
                    bool tap_ok = false;
                    if (!prepare_verify_taps_for_df2(1, nullptr, 0, 0, tap_ptr, tap_ok, "finalize_turn", err)) {
                        return false;
                    }
                    if (tap_ok) {
                        if (!df2_.context(tap_ptr, 1, committed_pos_, err)) {
                            return false;
                        }
                        df2_.note_rows(&tok, 1, committed_pos_);
                    } else {
                        df2_ring_valid_ = false;
                    }
                } else {
                    df2_ring_valid_ = false;
                }
            }
#endif
            if (!stages_[0]->ver.commit(1, err)) return false;
            if (!stages_[0]->ver.wait_commit(err)) return false;
            committed_pos_ += 1;
            committed_tokens_.push_back(tok);
            if (out_flushed) *out_flushed = 1;
        }
        if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) {
            sfx_tracker_.sync_from_committed(committed_tokens_, /*mark_prompt_end=*/false);
        }
        if (out_final_pos) *out_final_pos = (uint32_t) committed_pos_;
        for (auto& rem : acrd_remotes_) {
            if (rem) rem->log_stats("turn");
        }
        if (remote_turn_swap_enabled_ && !ema_dirty_ && !dispatch_.usage.empty() &&
            ema_turn_heat_.size() == dispatch_.usage.size()) {
            for (size_t i = 0; i < dispatch_.usage.size(); ++i) {
                if (dispatch_.usage[i] > 0.0f) {
                    ema_turn_heat_[i] += dispatch_.usage[i];
                    ema_dirty_ = true;
                }
            }
        }
        save_profile_ema_if_dirty("turn");
        run_remote_turn_swap();
        return true;
    }

    bool reset(bool clear_snaps, std::string& err) {
        if (!initialized_) { err = "strata_runtime: not initialized"; return false; }
        if (!finish_adapt_round(err)) return false;
        if (!stages_[0]->ver.wait_commit(err)) return false;
        if (!apply_pending_adapt(/*wait=*/true, err)) return false;
        clear_prev_window_meta();
        has_prev_step_exit_ = false;
        for (auto& st_ptr : stages_) {
            GpuStage& st = *st_ptr;
            const strata::core::OnDevice on_dev(st.device);
            if (cudaStreamSynchronize(st.ver.stream()) != cudaSuccess) {
                err = std::string("strata_runtime: reset sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            strata::core::session_zero(st.ss, g_, nullptr, st.ver.stream());
            if (cudaStreamSynchronize(st.ver.stream()) != cudaSuccess) {
                err = std::string("strata_runtime: session_zero sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            st.ss.ple_prev[0] = -1;
            st.ss.ple_prev[1] = -1;
            st.ss.ple_token = -1;
        }
        committed_pos_ = 0;
        pending_window_ = 0;
        pending_pos_ = 0;
        pending_tokens_.clear();
        committed_tokens_.clear();
        export_tap_captured_rows_ = 0;
        clear_ho_pf_local_taps_queue();
        sfx_tracker_.reset();
        if (clear_snaps) {
            init_draft_policy();
        }
        if (has_mtp_ && mtp_) {
            const strata::core::OnDevice on_mtp(mtp_->device());
            if (!mtp_->idle(err)) return false;
            strata::core::qsa_state_zero(mtp_->kv_state(), g_, mtp_->stream());
            if (!mtp_->idle(err)) return false;
            mtp_->set_prompt_len(0);
            mtp_pending_copy_in_flight_ = false;
            mtp_boundary_ = detail::MtpBoundaryState{};
            mtp_q_valid_  = false;
            mtp_q_drafts_.clear();
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (has_df2_) {
            const strata::core::OnDevice on_df2(df2_.device());
            df2_.reset();
            df2_ring_valid_ = true;
            df2_warned_missing_remote_ = false;
        }
#endif
        if (clear_snaps) {
            snaps_.clear();
            snap_bytes_used_ = 0;
        }
        return true;
    }

    bool save_state(uint64_t snap_id, const uint8_t prefix_hash[32], uint64_t ram_budget,
                    uint64_t* out_used_bytes, uint8_t* out_saved, std::string& err) {
        if (!initialized_) { err = "strata_runtime: not initialized"; return false; }
        if (out_used_bytes) *out_used_bytes = snap_bytes_used_;
        if (out_saved) *out_saved = 0;
        if (ram_budget == 0 || pending_window_ > 0 || committed_pos_ <= 0) {
            return true;
        }
        if ((int64_t) committed_tokens_.size() != committed_pos_) {
            return true;
        }
        if (!finish_adapt_round(err)) return false;
        if (!stages_[0]->ver.wait_commit(err)) return false;
        if (!apply_pending_adapt(/*wait=*/true, err)) return false;
        for (auto& st_ptr : stages_) {
            const strata::core::OnDevice on_dev(st_ptr->device);
            if (cudaStreamSynchronize(st_ptr->ver.stream()) != cudaSuccess) {
                err = std::string("strata_runtime: save_state sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (has_mtp_ && mtp_) {
            const strata::core::OnDevice on_mtp(mtp_->device());
            if (!mtp_->idle(err)) return false;
        }
        const std::vector<strata::core::ConversationImageKey> no_images;
        const std::vector<strata::core::ConversationCheckpoint> no_ckpts;
        const strata::core::ConversationView view{committed_tokens_, no_images, no_ckpts, false};
        uint64_t total_need = 0;
        std::string snap_err;
        for (size_t si = 0; si < stages_.size(); ++si) {
            const auto& st_ptr = stages_[si];
            const strata::core::OnDevice on_dev(st_ptr->device);
            const strata::core::QsaState* draft_kv =
                (has_mtp_ && mtp_ && si + 1 == stages_.size()) ? &mtp_->kv_state() : nullptr;
            size_t st_need = 0;
            if (!strata::core::conversation_snapshot_bytes(view, st_ptr->ss, g_, draft_kv, st_need, snap_err)) {
                return true;
            }
            if ((uint64_t) st_need > ram_budget || total_need > ram_budget - (uint64_t) st_need) {
                return true;
            }
            total_need += (uint64_t) st_need;
        }
        const uint64_t pending_r_bytes = (has_mtp_ && mtp_ && mtp_boundary_.valid)
            ? static_cast<uint64_t>(g_.hc) * static_cast<uint64_t>(g_.n_embd) * sizeof(float)
            : 0ull;
        if (pending_r_bytes > ram_budget || total_need > ram_budget - pending_r_bytes) {
            return true;
        }
        total_need += pending_r_bytes;
        if (auto it = snaps_.find(snap_id); it != snaps_.end()) {
            snap_bytes_used_ -= it->second.bytes;
            snaps_.erase(it);
        }
        while (!snaps_.empty() && snap_bytes_used_ + total_need > ram_budget) {
            auto victim = snaps_.begin();
            snap_bytes_used_ -= victim->second.bytes;
            snaps_.erase(victim);
        }
        SavedSnapEntry entry;
        entry.pos = committed_pos_;
        const size_t ple_idx = (ple_stage_idx_ >= 0 && (size_t) ple_stage_idx_ < stages_.size())
            ? (size_t) ple_stage_idx_ : 0u;
        entry.ple_prev[0] = stages_[ple_idx]->ss.ple_prev[0];
        entry.ple_prev[1] = stages_[ple_idx]->ss.ple_prev[1];
        std::memcpy(entry.prefix_hash.data(), prefix_hash, 32);
        entry.tokens = committed_tokens_;
        entry.images.resize(stages_.size());
        entry.has_mtp_kv = (has_mtp_ && mtp_ != nullptr);
        for (size_t si = 0; si < stages_.size(); ++si) {
            const strata::core::OnDevice on_dev(stages_[si]->device);
            const strata::core::QsaState* draft_kv =
                (has_mtp_ && mtp_ && si + 1 == stages_.size()) ? &mtp_->kv_state() : nullptr;
            if (!strata::core::conversation_snapshot_save(entry.images[si], view, stages_[si]->ss, g_, draft_kv, snap_err)) {
                return true;
            }
        }
        if (entry.has_mtp_kv && mtp_boundary_.valid && mtp_pending_R_dev_ != nullptr) {
            const strata::core::OnDevice on_tail(tail_device_);
            entry.mtp_pending_R_host.resize(static_cast<size_t>(g_.hc) * static_cast<size_t>(g_.n_embd));
            cudaStream_t mtp_s = mtp_->stream();
            if (cudaMemcpyAsync(entry.mtp_pending_R_host.data(), mtp_pending_R_dev_,
                                entry.mtp_pending_R_host.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, mtp_s) != cudaSuccess ||
                cudaStreamSynchronize(mtp_s) != cudaSuccess) {
                (void) cudaGetLastError();
                return true;
            }
            entry.mtp_boundary = mtp_boundary_;
        }
        entry.bytes = total_need;
        snap_bytes_used_ += entry.bytes;
        snaps_.emplace(snap_id, std::move(entry));
        if (out_used_bytes) *out_used_bytes = snap_bytes_used_;
        if (out_saved) *out_saved = 1;
        return true;
    }

    bool restore_state(uint64_t snap_id, const uint8_t expected_prefix_hash[32],
                       uint32_t* out_pos, uint8_t* out_restored, std::string& err) {
        if (!initialized_) { err = "strata_runtime: not initialized"; return false; }
        if (out_pos) *out_pos = (uint32_t) committed_pos_;
        if (out_restored) *out_restored = 0;

        auto it = snaps_.find(snap_id);
        if (it == snaps_.end() ||
            it->second.images.size() != stages_.size() ||
            it->second.has_mtp_kv != (has_mtp_ && mtp_ != nullptr) ||
            std::memcmp(it->second.prefix_hash.data(), expected_prefix_hash, 32) != 0) {
            return true;
        }
        if (!finish_adapt_round(err)) return false;
        if (!stages_[0]->ver.wait_commit(err)) return false;
        if (!apply_pending_adapt(/*wait=*/true, err)) return false;
        for (auto& st_ptr : stages_) {
            const strata::core::OnDevice on_dev(st_ptr->device);
            if (cudaStreamSynchronize(st_ptr->ver.stream()) != cudaSuccess) {
                err = std::string("strata_runtime: restore_state sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (has_mtp_ && mtp_) {
            const strata::core::OnDevice on_mtp(mtp_->device());
            if (!mtp_->idle(err)) return false;
        }
        const SavedSnapEntry& entry = it->second;
        if (!ensure_elastic_kv(entry.pos + 64, err)) {
            return false;
        }
        std::string rerr;
        for (size_t si = 0; si < stages_.size(); ++si) {
            const strata::core::QsaState* draft_kv =
                (has_mtp_ && mtp_ && si + 1 == stages_.size()) ? &mtp_->kv_state() : nullptr;
            if (!strata::core::conversation_snapshot_validate(entry.images[si], stages_[si]->ss, g_, draft_kv, rerr)) {
                return true;
            }
        }
        if (has_mtp_ && mtp_) {
            // Zero MTP KV before restoring prefix so cells past entry.pos are never stale.
            const strata::core::OnDevice on_mtp(mtp_->device());
            strata::core::qsa_state_zero(mtp_->kv_state(), g_, mtp_->stream());
            if (!mtp_->idle(err)) return false;
            mtp_pending_copy_in_flight_ = false;
            mtp_q_valid_  = false;
            mtp_q_drafts_.clear();
            mtp_boundary_ = detail::MtpBoundaryState{};
        }
        for (size_t si = 0; si < stages_.size(); ++si) {
            const strata::core::OnDevice on_dev(stages_[si]->device);
            const strata::core::QsaState* draft_kv =
                (has_mtp_ && mtp_ && si + 1 == stages_.size()) ? &mtp_->kv_state() : nullptr;
            const auto res = strata::core::conversation_snapshot_restore(entry.images[si], stages_[si]->ss, g_, draft_kv, rerr);
            if (res == strata::core::ConversationRestore::invalid) {
                return true;
            }
            if (res == strata::core::ConversationRestore::transfer_failed) {
                err = "strata_runtime: restore_state transfer failed: " + rerr;
                return false;
            }
            // `conversation_snapshot_restore` already synchronizes its private copy stream;
            // only sync the legacy stream when streamed/ring KV launched `refresh_residency` there,
            // plus `ver.stream()` instead of a full `cudaDeviceSynchronize()`.
            bool need_default_sync = (draft_kv != nullptr && draft_kv->kv_mode != 0);
            if (!need_default_sync && stages_[si]->ss.qsa_states != nullptr && stages_[si]->ss.qsa_alloc > 0) {
                for (int64_t j = 0; j < stages_[si]->ss.qsa_alloc; ++j) {
                    if (stages_[si]->ss.qsa_states[stages_[si]->ss.qsa_ord0 + j].kv_mode != 0) {
                        need_default_sync = true;
                        break;
                    }
                }
            }
            if (need_default_sync && cudaStreamSynchronize(nullptr) != cudaSuccess) {
                err = std::string("strata_runtime: restore_state residency sync failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (cudaStreamSynchronize(stages_[si]->ver.stream()) != cudaSuccess) {
                err = std::string("strata_runtime: restore_state stream sync failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        for (size_t si = 0; si < stages_.size(); ++si) {
            stages_[si]->ss.ple_prev[0] = entry.ple_prev[0];
            stages_[si]->ss.ple_prev[1] = entry.ple_prev[1];
            stages_[si]->ss.ple_token   = -1;
        }
        committed_pos_  = entry.pos;
        pending_window_ = 0;
        pending_pos_    = 0;
        pending_tokens_.clear();
        committed_tokens_ = entry.tokens;
        clear_ho_pf_local_taps_queue();
        clear_prev_window_meta();
        has_prev_step_exit_ = false;
        if (spec_cfg_.suffix_enabled() && sfx_tracker_.ready()) {
            sfx_tracker_.sync_from_committed(committed_tokens_, /*mark_prompt_end=*/true);
        }
        if (has_mtp_ && mtp_) {
            const strata::core::OnDevice on_mtp(mtp_->device());
            mtp_->kv_restore(entry.pos);
            mtp_->set_prompt_len(entry.pos);
            if (entry.mtp_boundary.valid && mtp_pending_R_dev_ != nullptr &&
                entry.mtp_pending_R_host.size() == static_cast<size_t>(g_.hc) * static_cast<size_t>(g_.n_embd)) {
                cudaStream_t mtp_s = mtp_->stream();
                if (cudaMemcpyAsync(mtp_pending_R_dev_, entry.mtp_pending_R_host.data(),
                                    entry.mtp_pending_R_host.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, mtp_s) != cudaSuccess ||
                    cudaStreamSynchronize(mtp_s) != cudaSuccess) {
                    err = std::string("strata_runtime: restore_state MTP pending residual upload failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                mtp_boundary_ = entry.mtp_boundary;
            }
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (has_df2_) {
            const strata::core::OnDevice on_df2(df2_.device());
            bool cold = false;
            if (!df2_.begin_request(committed_tokens_.data(), (int64_t) committed_tokens_.size(),
                                    (int64_t) committed_tokens_.size(), &cold)) {
                df2_.reset();
            }
            df2_ring_valid_ = true;
            df2_warned_missing_remote_ = false;
        }
#endif
        if (out_pos) *out_pos = (uint32_t) committed_pos_;
        if (out_restored) *out_restored = 1;
        return true;
    }
};

StrataStageRuntime::StrataStageRuntime() : impl_(std::make_unique<Impl>()) {}
StrataStageRuntime::~StrataStageRuntime() = default;

bool StrataStageRuntime::init(const RuntimeConfig& cfg, std::string& err) {
    return impl_->init(cfg, err);
}

int32_t StrataStageRuntime::n_layers() const { return (int32_t) impl_->g_.n_layers; }
int32_t StrataStageRuntime::hidden_dim() const { return (int32_t) impl_->g_.n_embd; }
int32_t StrataStageRuntime::hc_n() const { return (int32_t) impl_->g_.hc; }
int32_t StrataStageRuntime::n_vocab() const { return (int32_t) impl_->g_.n_vocab; }
bool StrataStageRuntime::has_dflash2() const { return impl_->has_df2_; }
bool StrataStageRuntime::has_mtp() const { return impl_->has_mtp_; }
bool StrataStageRuntime::has_native_drafter() const { return impl_->has_df2_ || impl_->has_mtp_; }
bool StrataStageRuntime::is_head_output() const { return impl_->head_output_; }
bool StrataStageRuntime::tap_block_input() const { return impl_->tap_block_input(); }

std::vector<uint32_t> StrataStageRuntime::owned_tap_layers() const {
    return impl_->tap_plan_.owned_layers;
}

bool StrataStageRuntime::collect_exported_taps(uint32_t expected_rows, std::vector<RemoteTapSlice>& out,
                                               std::string& err) const {
    return impl_->collect_exported_taps(expected_rows, out, err);
}

bool StrataStageRuntime::forward(bool is_prefill, uint32_t position, uint32_t rollback_tokens,
                                 uint32_t n_tokens, const uint32_t* token_ids,
                                 const float* hidden_in_f32, const RemoteTapSlice* remote_taps,
                                 size_t n_remote_taps, bool tail_reduce, bool no_hidden_out,
                                 float* out_hidden_f32, uint32_t* out_rows, uint32_t* out_new_pos,
                                 std::string& err) {
    return impl_->forward(is_prefill, position, rollback_tokens, n_tokens, token_ids, hidden_in_f32,
                          remote_taps, n_remote_taps, tail_reduce, no_hidden_out, out_hidden_f32,
                          out_rows, out_new_pos, err);
}

bool StrataStageRuntime::stage_output_step(bool is_prefill_final, bool tail_reduce, bool no_hidden_out,
                                           uint32_t position, uint32_t rollback_tokens, uint32_t n_tokens,
                                           const uint32_t* token_ids, const float* hidden_in_f32,
                                           const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                                           const SamplingConfig& sampling, uint32_t max_draft_tokens,
                                           StepOutput& out, std::string& err) {
    return impl_->stage_output_step(is_prefill_final, tail_reduce, no_hidden_out,
                                    position, rollback_tokens, n_tokens, token_ids,
                                    hidden_in_f32, remote_taps, n_remote_taps, sampling,
                                    max_draft_tokens, out, err);
}

bool StrataStageRuntime::finalize_turn(uint32_t expected_pos, uint32_t pending_token,
                                       const float* pending_hidden_f32, float* out_hidden_f32,
                                       uint8_t* out_flushed, uint32_t* out_final_pos, std::string& err) {
    return impl_->finalize_turn(expected_pos, pending_token, pending_hidden_f32, out_hidden_f32,
                                out_flushed, out_final_pos, err);
}

bool StrataStageRuntime::reset(bool clear_snaps, std::string& err) {
    return impl_->reset(clear_snaps, err);
}

bool StrataStageRuntime::save_state(uint64_t snap_id, const uint8_t prefix_hash[32],
                                    uint64_t ram_budget, uint64_t* out_used_bytes,
                                    uint8_t* out_saved, std::string& err) {
    return impl_->save_state(snap_id, prefix_hash, ram_budget, out_used_bytes, out_saved, err);
}

bool StrataStageRuntime::restore_state(uint64_t snap_id, const uint8_t expected_prefix_hash[32],
                                       uint32_t* out_pos, uint8_t* out_restored, std::string& err) {
    return impl_->restore_state(snap_id, expected_prefix_hash, out_pos, out_restored, err);
}

} // namespace strata::accord
