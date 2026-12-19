// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/pcie_share_rule.hpp"
#include "strata/core/tap_plan.hpp"

#if __has_include("auto_pack.hpp")
#include "auto_pack.hpp"
#elif __has_include("strata/accord/auto_pack.hpp")
#include "strata/accord/auto_pack.hpp"
#else
namespace strata::accord {
struct ResolvedPack {
    std::string pack_dir;
    std::string native_shard1;
    std::vector<std::string> shards;
    std::string ple_gguf;
    std::string dflash2_pack;
    std::string mtp_dir;
    std::string draft_vocab_file;
    bool auto_generated = false;
};
} // namespace strata::accord
#endif

namespace strata::accord {

inline constexpr uint8_t kEmittedFlagEos  = 0x01u;
inline constexpr uint8_t kEmittedFlagStop = 0x02u;
inline constexpr uint32_t kNoPendingToken = 0xFFFF'FFFFu;

struct RuntimeConfig {
    ResolvedPack pack;
    int32_t  first_layer = 0;            // [first_layer, end_layer)
    int32_t  end_layer   = 48;
    bool     head_output = false;        // Same-process HeadOutput on Stage 0 (first_layer == 0 && end_layer < n_layers)
    bool     suppress_output_head = false; // Suppress tail output/drafter when --role stage owns final layers [lb..n_layers)
    int32_t  device      = 0;
    std::vector<int32_t>  devices;              // Empty -> single device `{device}`; else ascending layer order (last = Tail/Main GPU)
    std::vector<uint64_t> device_vram_budgets;  // Optional per-device VRAM caps in bytes (empty or len == devices.size())
    std::vector<int32_t>  device_splits;        // Optional explicit internal boundaries (empty -> auto-split; else len == devices.size() - 1)
    int32_t  max_context = 16384;
    int32_t  max_chunk   = 8192;
    int32_t  max_window  = 8;
    int32_t  cpu_threads = 0;            // 0 -> auto (physical cores / strata default)
    double   ram_keep_gib = 12.0;        // Desktop safety headroom (0 -> strata default)
    double   resident_budget_gib = -1.0; // <0 -> auto via ram_keep_gib; 0 -> --ssd-experts; >0 -> capped resident
    bool     mmap_experts = true;        // Read GGUF shards in place (no experts.bin); RAM complement still pins safely within budget
    double   vram_margin_mib = 1728.0;   // Win11 WDDM headroom
    std::string kv_cache = "int8";       // KV cache format ("int8" default matching upstream, "fp16", "k8v4", "q4"/"q4_0", or "fp8" when STRATA_KV_FP8)
    int64_t  kv_resident = 0;            // KV streaming: VRAM-resident QSA cells per layer (0 = all in VRAM)
    bool     kv_grow = false;            // Elastic KV (--kv-grow / STRATA_KV_GROW=1); mutually exclusive with kv_resident > 0
    bool     enable_dflash2 = true;      // Use DFlash2 when pack.dflash2_pack is non-empty and end_layer == n_layers
    std::string draft_tap = "auto";      // DFlash2 tap mode ("auto" | "output" | "block-input")
    std::vector<uint32_t> tap_layers;    // Explicit owned DFlash2 tap target layer IDs (non-final stage export / validation)
    bool     enable_mtp = false;         // Use upstream MtpDrafter when mtp_dir is non-empty and end_layer == n_layers
    std::string mtp_dir;                 // Converted MTP runtime dir (dense.txt, dense.bin, experts.bin[, draft_vocab.bin])
    std::string mtp_q4 = "none";         // "none" | "proj" | "head" | "all"
    int32_t  mtp_max_t = 0;              // 0 -> auto (min(max_window, 8)); else 2..8
    int64_t  mtp_window = 32768;         // Attention window for MTP KV (matches upstream default 32768)
    double   draft_conf = 0.70;          // DFlash2 cumulative probability threshold (matches upstream 0.7)
    int32_t  max_drafts = 7;             // 1..7
    std::vector<int32_t> eos_ids;
};

struct RemoteTapSlice {
    uint32_t     layer_id = 0;
    uint32_t     tap_width = 0;
    uint32_t     n_rows = 0;
    const float* data_f32 = nullptr;     // [n_rows][tap_width]
};

struct SamplingConfig {
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    uint32_t top_k = 0;
    float    repeat_penalty = 1.0f;
    uint64_t seed = 0;
    const uint32_t* recent_tokens = nullptr;
    size_t   n_recent = 0;
};

struct StepOutput {
    uint32_t new_committed_pos = 0;
    uint32_t accepted_count = 0;
    uint32_t upstream_rollback_tokens = 0;
    std::vector<uint32_t> emitted_tokens;
    std::vector<uint8_t>  emitted_flags; // bit 0 = EOS, bit 1 = STOP
    std::vector<uint32_t> next_window_tokens;
};

// ---------------------------------------------------------------------------
// Pure CPU-testable helpers shared between StrataStageRuntime and unit tests
// ---------------------------------------------------------------------------
namespace detail {

/// Exact planar Verifier hand-off buffer element count for T rows:
///   [0 .. T*hc*n_embd)                     : R    [T][hc][n_embd]
///   [T*hc*n_embd .. T*(hc+1)*n_embd)       : bo   [T][n_embd]
///   [T*(hc+1)*n_embd .. T*((hc+1)*n_embd+hc)) : inj2 [T][hc]
inline size_t verifier_handoff_elems(int32_t T, int32_t hc, int32_t n_embd) {
    return (size_t) T * ((size_t) hc * (size_t) n_embd + (size_t) n_embd + (size_t) hc);
}

/// Pack incoming completed residual [T][hc * n_embd] into Verifier's planar hand_in buffer:
/// R = hidden_in, bo = 0, inj2 = 0 (since gr_write adds bo * 2*sigmoid(inj/hc), zero bo yields
/// bit-exact identity entry into layer lb).
inline void pack_verifier_handoff_in(const float* hidden_in, int32_t T, int32_t hc, int32_t n_embd,
                                     float* hand_in_out) {
    const size_t r_elems    = (size_t) T * (size_t) hc * (size_t) n_embd;
    const size_t bo_elems   = (size_t) T * (size_t) n_embd;
    const size_t inj_elems  = (size_t) T * (size_t) hc;
    if (r_elems > 0) {
        std::memcpy(hand_in_out, hidden_in, r_elems * sizeof(float));
    }
    if (bo_elems + inj_elems > 0) {
        std::memset(hand_in_out + r_elems, 0, (bo_elems + inj_elems) * sizeof(float));
    }
}

/// Fold Verifier's planar hand_out buffer [R, bo, inj2] into completed residual [T][hc * n_embd]:
/// R_out[t, c, d] = R[t, c, d] + bo[t, d] * (2 * sigmoid(inj2[t, c] / hc)).
inline void fold_verifier_handoff_out(const float* hand_out, int32_t T, int32_t hc, int32_t n_embd,
                                      float* hidden_out) {
    const size_t hc_n = (size_t) hc * (size_t) n_embd;
    const float* R    = hand_out;
    const float* bo   = hand_out + (size_t) T * hc_n;
    const float* inj2 = bo + (size_t) T * (size_t) n_embd;
    const float inv_hc = 1.0f / (float) hc;
    for (int32_t t = 0; t < T; ++t) {
        const float* r_t   = R + (size_t) t * hc_n;
        const float* bo_t  = bo + (size_t) t * (size_t) n_embd;
        const float* inj_t = inj2 + (size_t) t * (size_t) hc;
        float* out_t       = hidden_out + (size_t) t * hc_n;
        for (int32_t c = 0; c < hc; ++c) {
            const float w = 2.0f / (1.0f + std::exp(-inj_t[c] * inv_hc));
            const float* r_tc = r_t + (size_t) c * (size_t) n_embd;
            float* out_tc     = out_t + (size_t) c * (size_t) n_embd;
            for (int32_t d = 0; d < n_embd; ++d) {
                out_tc[d] = r_tc[d] + bo_t[d] * w;
            }
        }
    }
}

/// Fold a single row `row` (0 <= row < T) of Verifier's planar hand_out buffer [R, bo, inj2]
/// directly into `hidden_out` ([hc * n_embd]) with zero heap allocation and 1/T work.
inline void fold_verifier_handoff_out_row(const float* hand_out, int32_t T, int32_t row,
                                          int32_t hc, int32_t n_embd, float* hidden_out) {
    if (hand_out == nullptr || hidden_out == nullptr || T <= 0 || row < 0 || row >= T || hc <= 0 || n_embd <= 0) {
        return;
    }
    const size_t hc_n = (size_t) hc * (size_t) n_embd;
    const float* R    = hand_out;
    const float* bo   = hand_out + (size_t) T * hc_n;
    const float* inj2 = bo + (size_t) T * (size_t) n_embd;
    const float inv_hc = 1.0f / (float) hc;
    const float* r_t   = R + (size_t) row * hc_n;
    const float* bo_t  = bo + (size_t) row * (size_t) n_embd;
    const float* inj_t = inj2 + (size_t) row * (size_t) hc;
    for (int32_t c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + std::exp(-inj_t[c] * inv_hc));
        const float* r_tc = r_t + (size_t) c * (size_t) n_embd;
        float* out_tc     = hidden_out + (size_t) c * (size_t) n_embd;
        for (int32_t d = 0; d < n_embd; ++d) {
            out_tc[d] = r_tc[d] + bo_t[d] * w;
        }
    }
}

struct TapStitchPlan {
    std::vector<int32_t>  all_taps;       // Full ordered tap layers expected by DFlash2 (e.g. 5,15,25,35,45)
    std::vector<int32_t>  local_slots;    // Indices in all_taps owned by [first_layer, end_layer)
    std::vector<int32_t>  remote_slots;   // Indices in all_taps expected from upstream stages (< first_layer)
    std::vector<uint32_t> owned_layers;   // Layer IDs corresponding to local_slots

    bool all_local() const { return remote_slots.empty() && !local_slots.empty(); }
};

/// Resolve whether DFlash2 taps capture post-HC-mix block inputs of `target + 1`
/// (`true`, RadixArk Qwen4-35B-A3B DFlash2) vs completed layer outputs (`false`, Flash-Next).
inline bool resolve_df2_block_input(const std::string& draft_tap_opt,
                                    const char* geometry_name,
                                    const std::vector<int>& tap_layers) {
    if (draft_tap_opt == "block-input" || draft_tap_opt == "block_input" || draft_tap_opt == "block") {
        return true;
    }
    if (draft_tap_opt == "output") {
        return false;
    }
    if (geometry_name != nullptr && std::strcmp(geometry_name, "q4_lite") == 0) {
        return true;
    }
    static const std::vector<int> kQwen4Taps = {19, 23, 27, 31, 35};
    return tap_layers == kQwen4Taps;
}

/// Resolve DFlash2 tap style from loaded pack metadata (`pack_tap`, `pack_source`) and trunk
/// geometry (`n_embd`, `n_layers`), delegating `"auto"` to upstream `tap_plan::resolve_default`
/// while preserving explicit `"output"` and `"block-input"` overrides.
inline bool resolve_df2_block_input_from_pack(
    const std::string& draft_tap_opt,
    const std::string& pack_tap,
    const std::string& pack_source,
    int n_embd,
    int n_layers) {
    if (draft_tap_opt == "block-input" || draft_tap_opt == "block_input" || draft_tap_opt == "block") {
        return true;
    }
    if (draft_tap_opt == "output") {
        return false;
    }
    return strata::core::tap_plan::resolve_default(pack_tap, pack_source, n_embd, n_layers) ==
           strata::core::tap_plan::Style::BlockInput;
}

/// Validate `--tap-layers` ownership against stage `[first_layer, end_layer)` for a model with
/// `total_layers` layers. In `block-input` mode a target tap ID `tl` is captured as the block
/// input of layer `cap_l = tl + 1`; in standard output mode it is captured at `cap_l = tl`.
inline bool validate_owned_tap_layers(
    const std::vector<uint32_t>& tap_layers,
    int32_t first_layer,
    int32_t end_layer,
    int32_t total_layers,
    bool block_input,
    std::string& err) {
    for (size_t i = 0; i < tap_layers.size(); ++i) {
        const uint32_t tl = tap_layers[i];
        for (size_t j = 0; j < i; ++j) {
            if (tap_layers[j] == tl) {
                err = "--tap-layers contains duplicate entry " + std::to_string(tl);
                return false;
            }
        }
        if (total_layers > 0 && static_cast<int64_t>(tl) >= static_cast<int64_t>(total_layers - 1)) {
            err = "--tap-layers entry " + std::to_string(tl) + " out of range for " +
                  std::to_string(total_layers) + "-layer model";
            return false;
        }
        const int64_t cap_l = static_cast<int64_t>(tl) + (block_input ? 1 : 0);
        if (cap_l < static_cast<int64_t>(first_layer) || cap_l >= static_cast<int64_t>(end_layer)) {
            err = "--tap-layers entry " + std::to_string(tl) +
                  (block_input ? (" (capture layer " + std::to_string(cap_l) + " in block-input mode)") : "") +
                  " outside stage [" + std::to_string(first_layer) + ".." +
                  std::to_string(end_layer) + ")";
            return false;
        }
    }
    return true;
}

/// Prepare persistent per-layer host tap storage (`n_layers` buffers of `[total_rows][tap_width]`).
inline void prepare_export_tap_storage(
    size_t n_layers,
    uint32_t total_rows,
    uint32_t tap_width,
    std::vector<std::vector<float>>& storage) {
    storage.resize(n_layers);
    const size_t need = static_cast<size_t>(total_rows) * static_cast<size_t>(tap_width);
    for (size_t i = 0; i < n_layers; ++i) {
        storage[i].resize(need);
    }
}

/// Deinterleave row-major `[rows][n_src_taps][tap_width]` into per-layer contiguous buffers
/// `storage[dst_slot0 + j]` at row offset `dst_row0` (`[total_rows][tap_width]`).
inline bool deinterleave_taps_to_layers(
    const float* src_interleaved,
    uint32_t rows,
    uint32_t n_src_taps,
    uint32_t tap_width,
    uint32_t dst_slot0,
    uint32_t dst_row0,
    uint32_t total_rows,
    std::vector<std::vector<float>>& storage,
    std::string& err) {
    if (rows == 0 || n_src_taps == 0) return true;
    if (src_interleaved == nullptr || tap_width == 0) {
        err = "export tap deinterleave: invalid source or tap_width";
        return false;
    }
    if (static_cast<size_t>(dst_slot0) + static_cast<size_t>(n_src_taps) > storage.size()) {
        err = "export tap deinterleave: slot range exceeds storage layers";
        return false;
    }
    if (static_cast<uint64_t>(dst_row0) + static_cast<uint64_t>(rows) > static_cast<uint64_t>(total_rows)) {
        err = "export tap deinterleave: row range exceeds total_rows";
        return false;
    }
    const size_t w = static_cast<size_t>(tap_width);
    const size_t min_elems = static_cast<size_t>(total_rows) * w;
    for (uint32_t j = 0; j < n_src_taps; ++j) {
        if (storage[static_cast<size_t>(dst_slot0 + j)].size() < min_elems) {
            err = "export tap deinterleave: destination buffer underflow";
            return false;
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t dst_row = static_cast<size_t>(dst_row0 + r);
        for (uint32_t j = 0; j < n_src_taps; ++j) {
            const float* src = src_interleaved + (static_cast<size_t>(r) * n_src_taps + j) * w;
            float* dst = storage[static_cast<size_t>(dst_slot0 + j)].data() + dst_row * w;
            std::memcpy(dst, src, w * sizeof(float));
        }
    }
    return true;
}

/// Resolved upstream QSA KV format switches matching `engine/src/program/generate.cpp:5436-5459`.
struct KvFormatSpec {
    std::string canonical_name = "int8";
    bool use_int8        = true;
    bool use_fp8         = false;
    bool use_q4          = false;
    bool use_hybrid      = false;
    bool use_int8_rotate = false;
};

inline bool resolve_kv_format_spec(
    const std::string& kv_cache,
    bool fp8_compiled,
    const std::string& env_kv_rot,
    KvFormatSpec& out,
    std::string& err) {
    std::string lo;
    lo.reserve(kv_cache.size());
    for (char c : kv_cache) {
        lo.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    out = KvFormatSpec{};
    out.use_int8_rotate = (!env_kv_rot.empty() && env_kv_rot[0] == '1');
    if (lo.empty() || lo == "auto" || lo == "int8" || lo == "q8" || lo == "q8_0") {
        out.canonical_name = "int8";
        out.use_int8 = true;
        return true;
    }
    if (lo == "fp16" || lo == "f16") {
        out.canonical_name = "fp16";
        out.use_int8 = false;
        return true;
    }
    if (lo == "k8v4") {
        out.canonical_name = "k8v4";
        out.use_int8 = false;
        out.use_hybrid = true;
        return true;
    }
    if (lo == "q4" || lo == "q4_0") {
        out.canonical_name = "q4_0";
        out.use_int8 = false;
        out.use_q4 = true;
        return true;
    }
    if (lo == "fp8") {
        if (!fp8_compiled) {
            err = "strata_runtime: --kv fp8 is not enabled in this build";
            return false;
        }
        out.canonical_name = "fp8";
        out.use_int8 = true;
        out.use_fp8 = true;
        return true;
    }
    err = "strata_runtime: unsupported kv_cache format '" + kv_cache + "'";
    return false;
}

struct KvGrowEnvInputs {
    std::string env_grow;   // STRATA_KV_GROW
    std::string env_init;   // STRATA_KV_GROW_INIT
    std::string env_step;   // STRATA_KV_GROW_STEP
    std::string env_floor;  // STRATA_KV_GROW_FLOOR
};

struct KvGrowConfig {
    bool    requested      = false;
    bool    enabled        = false;
    int64_t init_cells     = 16384;
    int64_t step_cells     = 8192;
    int64_t floor_slots    = 128;
    bool    floor_explicit = false;
    std::string disable_reason;
};

/// Resolve elastic KV (`STRATA_KV_GROW` / `--kv-grow`) configuration and enforce mutual exclusion
/// with `--kv-resident > 0`, multi-GPU sub-stages, and unavailable CUDA VMM
/// (matching upstream `engine/src/program/generate.cpp:8393-8408`).
inline KvGrowConfig resolve_kv_grow_config(
    const KvGrowEnvInputs& env,
    int64_t kv_resident,
    bool cli_kv_grow,
    size_t n_devices,
    bool vmm_available) {
    KvGrowConfig cfg{};
    cfg.requested = !env.env_grow.empty() ? (env.env_grow[0] != '0') : cli_kv_grow;
    if (!env.env_init.empty()) {
        const int64_t v = std::atoll(env.env_init.c_str());
        if (v > 0) cfg.init_cells = v;
    }
    if (!env.env_step.empty()) {
        const int64_t v = std::atoll(env.env_step.c_str());
        if (v > 0) cfg.step_cells = v;
    }
    if (!env.env_floor.empty()) {
        const int64_t v = std::atoll(env.env_floor.c_str());
        if (v > 0) {
            cfg.floor_slots = v;
            cfg.floor_explicit = true;
        }
    }
    if (!cfg.requested) {
        return cfg;
    }
    if (kv_resident > 0) {
        cfg.disable_reason = "mutually exclusive with --kv-resident > 0";
        return cfg;
    }
    if (n_devices > 1u) {
        cfg.disable_reason = "requires a single GPU per stage";
        return cfg;
    }
    if (!vmm_available) {
        cfg.disable_reason = "CUDA VMM is unavailable on this device";
        return cfg;
    }
    cfg.enabled = true;
    return cfg;
}

inline TapStitchPlan build_tap_stitch_plan(const std::vector<int>& all_taps, int32_t first_layer,
                                           int32_t end_layer, int32_t n_layers,
                                           bool block_input = false) {
    TapStitchPlan p;
    p.all_taps.reserve(all_taps.size());
    for (size_t i = 0; i < all_taps.size(); ++i) {
        const int32_t l = (int32_t) all_taps[i];
        p.all_taps.push_back(l);
        if (l < 0 || l >= n_layers - 1) continue;
        const int32_t cap_l = block_input ? (l + 1) : l;
        if (cap_l >= first_layer && cap_l < end_layer) {
            p.local_slots.push_back((int32_t) i);
            p.owned_layers.push_back((uint32_t) l);
        } else {
            p.remote_slots.push_back((int32_t) i);
        }
    }
    return p;
}

/// Find the RemoteTapSlice matching `layer_id` and validate width & row range [row0, row0 + rows).
inline const RemoteTapSlice* find_remote_tap(const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                                             uint32_t layer_id, uint32_t expected_width,
                                             uint32_t row0, uint32_t rows) {
    if (!remote_taps || n_remote_taps == 0) return nullptr;
    for (size_t i = 0; i < n_remote_taps; ++i) {
        const RemoteTapSlice& s = remote_taps[i];
        if (s.layer_id == layer_id) {
            if (s.tap_width != expected_width || s.data_f32 == nullptr) return nullptr;
            if ((uint64_t) row0 + (uint64_t) rows > (uint64_t) s.n_rows) return nullptr;
            return &s;
        }
    }
    return nullptr;
}

/// CPU reference tap stitcher: merges local_taps [rows][n_local][width] and remote_taps slices
/// into out_stitched [rows][n_all][width] in exact all_taps slot order.
inline bool stitch_taps_host(const TapStitchPlan& plan, uint32_t width, uint32_t rows,
                             const float* local_taps, uint32_t local_row0,
                             const RemoteTapSlice* remote_taps, size_t n_remote_taps,
                             uint32_t remote_row0, float* out_stitched, std::string& err) {
    const size_t n_all   = plan.all_taps.size();
    const size_t n_local = plan.local_slots.size();
    if (n_all == 0 || width == 0) {
        err = "tap stitch: invalid geometry";
        return false;
    }
    if (n_local > 0 && local_taps == nullptr) {
        err = "tap stitch: missing local taps pointer";
        return false;
    }
    std::vector<const RemoteTapSlice*> matched(plan.remote_slots.size(), nullptr);
    for (size_t k = 0; k < plan.remote_slots.size(); ++k) {
        const uint32_t lid = (uint32_t) plan.all_taps[(size_t) plan.remote_slots[k]];
        matched[k] = find_remote_tap(remote_taps, n_remote_taps, lid, width, remote_row0, rows);
        if (matched[k] == nullptr) {
            err = "tap stitch: missing or undersized remote tap for layer " + std::to_string(lid);
            return false;
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        float* dst_row = out_stitched + (size_t) r * n_all * (size_t) width;
        for (size_t j = 0; j < n_local; ++j) {
            const size_t slot = (size_t) plan.local_slots[j];
            const float* src  = local_taps + ((size_t) (local_row0 + r) * n_local + j) * (size_t) width;
            std::memcpy(dst_row + slot * (size_t) width, src, (size_t) width * sizeof(float));
        }
        for (size_t k = 0; k < plan.remote_slots.size(); ++k) {
            const size_t slot = (size_t) plan.remote_slots[k];
            const float* src  = matched[k]->data_f32 + (size_t) (remote_row0 + r) * (size_t) width;
            std::memcpy(dst_row + slot * (size_t) width, src, (size_t) width * sizeof(float));
        }
    }
    return true;
}

inline bool is_eos_token(int32_t tok, const std::vector<int32_t>& eos_ids) {
    for (int32_t id : eos_ids) {
        if (id == tok) return true;
    }
    return false;
}

struct VerifyWindowVerdict {
    int32_t  kept = 1;                    // 1..n_tokens committed to KV/GDN/DFlash2
    uint32_t accepted_count = 0;          // 0..n_tokens-1 accepted drafts
    uint32_t upstream_rollback = 0;       // n_tokens - kept
    int32_t  bonus_token = 0;             // next anchor token when !stopped_eos
    bool     stopped_eos = false;
    std::vector<uint32_t> emitted_tokens;
    std::vector<uint8_t>  emitted_flags;
};

/// Evaluate a T-token speculative verify window:
/// `window_tokens[0]` is anchor, `window_tokens[1..T-1]` are drafts;
/// `sampled_tokens[i]` is the target model's prediction after `window_tokens[i]`.
inline VerifyWindowVerdict evaluate_verify_window(const uint32_t* window_tokens,
                                                  const int32_t* sampled_tokens,
                                                  uint32_t n_tokens,
                                                  const std::vector<int32_t>& eos_ids) {
    VerifyWindowVerdict v;
    v.kept = 1;
    v.emitted_tokens.reserve(n_tokens);
    v.emitted_flags.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const int32_t tok = sampled_tokens[i];
        const bool eos = is_eos_token(tok, eos_ids);
        v.emitted_tokens.push_back((uint32_t) tok);
        v.emitted_flags.push_back(eos ? kEmittedFlagEos : 0u);
        if (eos) {
            v.kept = (int32_t) (i + 1);
            v.stopped_eos = true;
            break;
        }
        if (i + 1 < n_tokens && window_tokens != nullptr && (uint32_t) tok == window_tokens[i + 1]) {
            ++v.accepted_count;
            v.kept = (int32_t) (i + 2);
            continue;
        }
        v.bonus_token = tok;
        v.kept = (int32_t) (i + 1);
        break;
    }
    if (!v.stopped_eos && v.kept > (int32_t) n_tokens) {
        v.kept = (int32_t) n_tokens;
        v.bonus_token = (int32_t) v.emitted_tokens.back();
    }
    v.upstream_rollback = (uint32_t) std::max<int32_t>(0, (int32_t) n_tokens - v.kept);
    return v;
}

/// Build the next speculative window [anchor, d_0, d_1, ...] applying cumulative draft_conf,
/// max_draft_tokens, max_window, max_context, vocab bounds, and EOS termination.
inline std::vector<uint32_t> build_next_window(uint32_t anchor, const int32_t* drafts,
                                               const float* probs, int32_t n_drafts,
                                               uint32_t max_draft_tokens, int32_t max_window,
                                               int64_t next_pos, int64_t max_context,
                                               double draft_conf, int32_t n_vocab,
                                               const std::vector<int32_t>& eos_ids) {
    std::vector<uint32_t> win;
    win.push_back(anchor);
    if (!drafts || n_drafts <= 0 || max_draft_tokens == 0 || max_window <= 1) return win;
    const int32_t cap = std::min<int32_t>({n_drafts, (int32_t) max_draft_tokens, max_window - 1});
    double chain = 1.0;
    for (int32_t i = 0; i < cap; ++i) {
        if (next_pos + i + 1 >= max_context) break;
        const int32_t g = drafts[i];
        if (g < 0 || (n_vocab > 0 && g >= n_vocab)) break;
        if (draft_conf > 0.0 && probs != nullptr) {
            chain *= (double) probs[i];
            if (chain < draft_conf) break;
        }
        win.push_back((uint32_t) g);
        if (is_eos_token(g, eos_ids)) break;
    }
    return win;
}

/// Settle a pending speculative window of `pending_window` rows given `rollback_tokens` rejected rows.
inline int32_t settle_pending_kept(int32_t pending_window, uint32_t rollback_tokens) {
    if (pending_window <= 0) return 0;
    const int32_t rb = std::min<int32_t>((int32_t) rollback_tokens, pending_window - 1);
    return std::max<int32_t>(1, pending_window - rb);
}

/// True when the stage's VRAM ExpertCache holds every expert in `[first_layer, end_layer)`.
inline bool is_stage_fully_resident(int64_t stage_total_experts, int64_t cache_slots,
                                    int64_t stage_resident_experts) {
    return stage_total_experts > 0 &&
           cache_slots >= stage_total_experts &&
           stage_resident_experts >= stage_total_experts;
}

struct ExpertPoolPolicy {
    int32_t workers = 0;      // 0 -> ExpertPool auto (all physical cores - 1)
    bool    pin = true;       // true -> hard-pin workers to physical cores
    bool    host_works = true;
};

/// True only when all stages are 100% VRAM-resident AND no stage borrows ExpertCache
/// tail slots for prefill (so CPU ExpertPool can safely shrink to 1 unpinned worker
/// and host RAM complement pinning can be skipped).
inline bool is_effective_no_borrow_resident(bool fully_resident, bool any_stage_uses_borrow) {
    return fully_resident && !any_stage_uses_borrow;
}

/// True when host RAM expert complement pinning (`pin_cache_complement`) should be skipped.
/// When ANY stage borrows ExpertCache tail slots (`any_stage_uses_borrow == true`), even if
/// `fully_resident == true`, we MUST NOT skip `pin_cache_complement` (unless explicit SSD-only)
/// so the borrowed tail slots keep pinned RAM backups for fast decode step-0 restore.
inline bool should_skip_ram_complement(bool want_ssd_only, bool fully_resident, bool any_stage_uses_borrow) {
    if (want_ssd_only) return true;
    return is_effective_no_borrow_resident(fully_resident, any_stage_uses_borrow);
}

/// Select ExpertPool thread count and pinning policy.
/// Pass `is_effective_no_borrow_resident(fully_resident, any_stage_uses_borrow)`:
/// only when a stage is 100% VRAM-resident AND does not borrow ExpertCache slots for prefill,
/// avoid hard-pinning physical cores so a secondary GPU stage does not contend with a primary
/// engine on the same host (shrinking auto threads to 1 unpinned worker).
/// If `requested_cpu_threads > 0` was explicitly requested, honor that worker count.
inline ExpertPoolPolicy select_expert_pool_policy(bool no_borrow_resident, int32_t requested_cpu_threads) {
    ExpertPoolPolicy p{};
    p.host_works = true;
    if (no_borrow_resident) {
        p.workers = (requested_cpu_threads > 0) ? requested_cpu_threads : 1;
        p.pin = false;
    } else {
        p.workers = requested_cpu_threads;
        p.pin = true;
    }
    return p;
}

/// Compute effective VRAM reserve margin (MiB) for one device from base margin and optional byte budget.
inline double compute_device_effective_margin_mib(
    double base_margin_mib,
    uint64_t total_vram_bytes,
    bool has_budget,
    uint64_t budget_bytes) {
    double margin = std::max(0.0, base_margin_mib);
    if (has_budget && total_vram_bytes > 0) {
        const uint64_t reserve_b =
            (total_vram_bytes > budget_bytes) ? (total_vram_bytes - budget_bytes) : 0ull;
        const double budget_margin_mib = static_cast<double>((reserve_b + 1048575ull) / 1048576ull);
        margin = std::max(margin, budget_margin_mib);
    }
    return margin;
}

/// Validate explicit multi-device internal layer splits for `[first_layer, end_layer)`.
inline bool validate_device_splits(
    const std::vector<int32_t>& splits,
    size_t n_devices,
    int32_t first_layer,
    int32_t end_layer,
    std::string& err) {
    if (n_devices < 2) {
        if (!splits.empty()) {
            err = "device_splits requires at least 2 devices";
            return false;
        }
        return true;
    }
    if (end_layer <= first_layer || static_cast<size_t>(end_layer - first_layer) < n_devices) {
        err = "stage layer count (" + std::to_string(std::max<int32_t>(0, end_layer - first_layer)) +
              ") is smaller than device count (" + std::to_string(n_devices) + ")";
        return false;
    }
    if (splits.size() != n_devices - 1) {
        err = "device_splits count (" + std::to_string(splits.size()) +
              ") must equal devices.size() - 1 (" + std::to_string(n_devices - 1) + ")";
        return false;
    }
    int32_t prev = first_layer;
    for (size_t i = 0; i < splits.size(); ++i) {
        const int32_t cut = splits[i];
        if (cut <= prev || cut >= end_layer) {
            err = "device_splits boundary " + std::to_string(cut) +
                  " must be strictly increasing within (" + std::to_string(first_layer) +
                  ", " + std::to_string(end_layer) + ")";
            return false;
        }
        prev = cut;
    }
    return true;
}

/// Plan internal layer boundaries across `n_devices >= 2` GPUs for `[first_layer, end_layer)`.
/// If `explicit_splits` is non-empty, validates and returns it verbatim; otherwise splits
/// proportionally to `usable_vram_bytes` with a minimum floor of 3 layers/GPU when feasible.
inline bool plan_multi_device_splits(
    int32_t first_layer,
    int32_t end_layer,
    const std::vector<int64_t>& usable_vram_bytes,
    const std::vector<int32_t>& explicit_splits,
    std::vector<int32_t>& out_splits,
    std::string& err) {
    out_splits.clear();
    const size_t n = usable_vram_bytes.size();
    if (n < 2) {
        err = "plan_multi_device_splits requires at least 2 devices";
        return false;
    }
    const int32_t total_layers = end_layer - first_layer;
    if (total_layers < static_cast<int32_t>(n)) {
        err = "stage layer count (" + std::to_string(std::max<int32_t>(0, total_layers)) +
              ") is smaller than device count (" + std::to_string(n) + ")";
        return false;
    }
    if (!explicit_splits.empty()) {
        if (!validate_device_splits(explicit_splits, n, first_layer, end_layer, err)) {
            return false;
        }
        out_splits = explicit_splits;
        return true;
    }

    const int32_t min_per_dev = (total_layers >= static_cast<int32_t>(3u * n)) ? 3 : 1;
    std::vector<double> weights(n, 1.0);
    double sum_w = 0.0;
    bool any_pos = false;
    for (size_t i = 0; i < n; ++i) {
        if (usable_vram_bytes[i] > 0) any_pos = true;
    }
    for (size_t i = 0; i < n; ++i) {
        weights[i] = any_pos ? static_cast<double>(std::max<int64_t>(usable_vram_bytes[i], 1)) : 1.0;
        sum_w += weights[i];
    }

    std::vector<double> quotas(n, 0.0);
    std::vector<int32_t> counts(n, min_per_dev);
    int32_t sum_cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        quotas[i] = static_cast<double>(total_layers) * (weights[i] / sum_w);
        counts[i] = std::max<int32_t>(min_per_dev, static_cast<int32_t>(std::floor(quotas[i])));
        sum_cnt += counts[i];
    }
    while (sum_cnt < total_layers) {
        size_t best = 0;
        double best_rem = -1e30;
        for (size_t i = 0; i < n; ++i) {
            const double rem = quotas[i] - static_cast<double>(counts[i]);
            if (rem > best_rem + 1e-12 ||
                (std::fabs(rem - best_rem) <= 1e-12 &&
                 (weights[i] > weights[best] || (weights[i] == weights[best] && i > best)))) {
                best = i;
                best_rem = rem;
            }
        }
        ++counts[best];
        ++sum_cnt;
    }
    while (sum_cnt > total_layers) {
        size_t best = n;
        double worst_rem = 1e30;
        for (size_t i = 0; i < n; ++i) {
            if (counts[i] <= min_per_dev) continue;
            const double rem = quotas[i] - static_cast<double>(counts[i]);
            if (best == n || rem < worst_rem - 1e-12 ||
                (std::fabs(rem - worst_rem) <= 1e-12 &&
                 (weights[i] < weights[best] || (weights[i] == weights[best] && i < best)))) {
                best = i;
                worst_rem = rem;
            }
        }
        if (best == n) break;
        --counts[best];
        --sum_cnt;
    }

    out_splits.reserve(n - 1);
    int32_t acc = first_layer;
    for (size_t i = 0; i + 1 < n; ++i) {
        acc += counts[i];
        out_splits.push_back(acc);
    }
    return validate_device_splits(out_splits, n, first_layer, end_layer, err);
}

/// Build T penalty-history rows of width `hist_len` (most recent LAST, -1 for unused front slots).
/// For decode windows (`include_win0_if_not_tail == false`), `recent_tokens` from accord-cli
/// already ends with `window_tokens[0]`, so row `t` sees `recent_tokens` + `window_tokens[1..t]`.
/// For prefill_final single-token sampling, row 0 sees `recent_tokens` only.
inline void build_window_penalty_rows(const uint32_t* recent_tokens, size_t n_recent,
                                      const uint32_t* window_tokens, int32_t T,
                                      bool is_prefill_final, int32_t hist_len,
                                      int32_t* out_rows) {
    if (hist_len <= 0 || T <= 0) return;
    const bool already_has_w0 = !is_prefill_final && n_recent > 0 && window_tokens != nullptr &&
                                recent_tokens[n_recent - 1] == window_tokens[0];
    for (int32_t t = 0; t < T; ++t) {
        int32_t* row = out_rows + (size_t) t * (size_t) hist_len;
        const size_t extra = is_prefill_final ? 0u : (already_has_w0 ? (size_t) t : (size_t) (t + 1));
        const size_t avail = n_recent + extra;
        const int32_t take = (int32_t) std::min<size_t>((size_t) hist_len, avail);
        std::fill(row, row + (hist_len - take), -1);
        for (int32_t j = 0; j < take; ++j) {
            const size_t idx = avail - (size_t) take + (size_t) j;
            if (idx < n_recent) {
                row[hist_len - take + j] = (int32_t) recent_tokens[idx];
            } else {
                const size_t wi = (idx - n_recent) + (already_has_w0 ? 1u : 0u);
                row[hist_len - take + j] = (int32_t) window_tokens[wi];
            }
        }
    }
}

struct RamAdaptBudget {
    int32_t file_cap      = 12;
    size_t  per_layer_cap = 6;
};

/// Resolve Host-RAM Phase-0 eviction cap (`ram_adapt_file_cap`):
/// - Explicit `STRATA_RAM_ADAPT` env var always wins.
/// - When `STRATA_RAM_ADAPT` is unset, `STRATA_REMOTE_TURN_SWAP > 0`, and remote experts are active,
///   defaults to `0` so Decode maintains `file_rd = 0`.
/// - Otherwise preserves the upstream default `12`.
inline int32_t resolve_ram_adapt_file_cap(
    const std::string& ram_adapt_env,
    int32_t remote_turn_swap_budget,
    bool remote_active) {
    if (!ram_adapt_env.empty()) {
        return std::max(0, std::atoi(ram_adapt_env.c_str()));
    }
    if (remote_turn_swap_budget > 0 && remote_active) {
        return 0;
    }
    return 12;
}

inline constexpr uint64_t kRamAdaptBurstWarmEmaUpdates    = 2u;
inline constexpr size_t   kRamAdaptBurstWarmedSevereMisses = 24u;

/// Compute per-round Phase-0 RAM promotion budget.
/// When `burst_cap <= 0` (STRATA_RAM_ADAPT_BURST unset), preserves exact default behavior.
/// When `base_file_cap <= 0` (STRATA_RAM_ADAPT=0), keeps file-backed promotions disabled.
/// When `burst_cap > 0`:
/// - On cold start (`ema_loaded_updates < 2`), raises `file_cap` up to `min(burst_cap, 256)`
///   and `per_layer_cap` up to 16 whenever `high_demand_candidates > 0` (language shift / cold
///   start), settling back to `base_file_cap` once misses are absorbed.
/// - When an EMA profile was already warmed at startup (`ema_loaded_updates >= 2`), Burst
///   auto-damps (`per_layer_cap = 6`, stays at `base_file_cap` unless severe misses >= 24 occur,
///   in which case it triggers gently up to `min(burst_cap / 4, 16)`) to avoid SSD thrashing.
inline RamAdaptBudget compute_ram_adapt_budget(
    int32_t base_file_cap,
    int32_t burst_cap,
    size_t high_demand_candidates,
    uint64_t ema_loaded_updates = 0) {
    RamAdaptBudget b{};
    if (base_file_cap <= 0) {
        b.file_cap = 0;
        b.per_layer_cap = 6u;
        return b;
    }
    b.file_cap = base_file_cap;
    b.per_layer_cap = 6u;
    if (burst_cap > 0) {
        const int32_t clamped_burst = std::min<int32_t>(burst_cap, 256);
        if (ema_loaded_updates >= kRamAdaptBurstWarmEmaUpdates) {
            b.per_layer_cap = 6u;
            if (high_demand_candidates >= kRamAdaptBurstWarmedSevereMisses) {
                const int32_t damped = std::min<int32_t>(clamped_burst / 4, 16);
                if (damped > b.file_cap) {
                    b.file_cap = damped;
                }
            }
        } else {
            b.per_layer_cap = std::clamp<size_t>(static_cast<size_t>(clamped_burst) / 4u, 6u, 16u);
            if (high_demand_candidates > 0 && clamped_burst > b.file_cap) {
                b.file_cap = clamped_burst;
            }
        }
    }
    return b;
}

struct RamAdaptSwap {
    float   gain  = 0.0f;
    float   in_u  = 0.0f;
    int32_t layer = 0;
    int32_t in    = -1;
    int32_t out   = -1;
};

/// Phase-0 RAM_ADAPT candidate selection:
/// - Excludes VRAM-resident (`host_res >= 0`) and remote-held (`is_remote_held(l, e)`) experts
///   so remote experts never trigger synchronous `wait_commit()` + `cudaStreamSynchronize()` +
///   NVMe reads or evict useful local RAM experts.
/// - Skips the scan immediately when `ram_adapt_file_cap <= 0 && !can_stage_blobs`.
inline void select_ram_adapt_swaps(
    int32_t first_layer,
    int32_t end_layer,
    int32_t n_expert,
    const std::vector<float>& usage,
    const std::vector<int32_t>& host_res,
    const std::function<bool(int32_t, int32_t)>& has_ram_resident,
    const std::function<bool(int32_t, int32_t)>& is_remote_held,
    int32_t ram_adapt_file_cap,
    int32_t ram_adapt_burst_cap,
    uint64_t ema_loaded_updates,
    bool can_stage_blobs,
    std::vector<RamAdaptSwap>& out_swaps,
    size_t& out_high_demand) {
    out_swaps.clear();
    out_high_demand = 0u;
    if (ram_adapt_file_cap <= 0 && !can_stage_blobs) {
        return;
    }
    if (n_expert <= 0 || first_layer >= end_layer) {
        return;
    }
    const size_t need = static_cast<size_t>(end_layer) * static_cast<size_t>(n_expert);
    if (usage.size() < need || host_res.size() < need) {
        return;
    }
    constexpr float kRamRouted   = 1.5f;
    constexpr float kRamBurstHot = 2.0f;
    constexpr float kRamUnused   = 0.5f;
    const RamAdaptBudget scan_budget =
        compute_ram_adapt_budget(ram_adapt_file_cap, ram_adapt_burst_cap, 1u, ema_loaded_updates);
    std::vector<int32_t> ins, outs;
    for (int32_t l = first_layer; l < end_layer; ++l) {
        const float* u   = usage.data() + static_cast<size_t>(l) * static_cast<size_t>(n_expert);
        const int32_t* r = host_res.data() + static_cast<size_t>(l) * static_cast<size_t>(n_expert);
        ins.clear();
        outs.clear();
        for (int32_t e = 0; e < n_expert; ++e) {
            if (r[e] >= 0) continue;
            if (has_ram_resident && has_ram_resident(l, e)) {
                if (u[e] < kRamUnused) outs.push_back(e);
            } else if (u[e] >= kRamRouted) {
                if (is_remote_held && is_remote_held(l, e)) continue;
                ins.push_back(e);
            }
        }
        if (ins.empty() || outs.empty()) continue;
        const size_t ni = std::min(ins.size(), scan_budget.per_layer_cap);
        const size_t no = std::min(outs.size(), scan_budget.per_layer_cap);
        std::partial_sort(ins.begin(), ins.begin() + static_cast<ptrdiff_t>(ni), ins.end(),
                          [&](int32_t a, int32_t b) { return u[a] > u[b]; });
        std::partial_sort(outs.begin(), outs.begin() + static_cast<ptrdiff_t>(no), outs.end(),
                          [&](int32_t a, int32_t b) { return u[a] < u[b]; });
        for (size_t i = 0; i < ni && i < no; ++i) {
            const float ui = u[ins[i]];
            if (ui >= kRamBurstHot) ++out_high_demand;
            out_swaps.push_back(RamAdaptSwap{ui - u[outs[i]], ui, l, ins[i], outs[i]});
        }
    }
}

/// Restrict Windows WDDM shared-segment Host RAM clamping to multi-GPU (`n_stages >= 2`),
/// matching upstream `expert_source.cpp`.
inline bool should_clamp_wddm_shared_segment(bool want_pin, size_t n_stages) {
    return want_pin && n_stages >= 2u;
}

/// Binary-search the largest prefill chunk in `[256, requested]` (256-token steps) whose VRAM
/// requirement fits inside `cap_bytes` (replaces crude `/2` halving).
inline int32_t fit_prefill_chunk_256(
    int32_t requested,
    uint64_t cap_bytes,
    const std::function<uint64_t(int32_t)>& bytes_for) {
    const int32_t req = std::clamp<int32_t>(requested, 256, 8192);
    if (cap_bytes == 0 || !bytes_for || bytes_for(req) <= cap_bytes) {
        return req;
    }
    int32_t lo = 256;
    int32_t hi = (req / 256) * 256;
    int32_t best = 256;
    while (lo <= hi) {
        const int32_t mid = ((lo + hi) / 2 / 256) * 256;
        if (mid < 256) break;
        if (bytes_for(mid) <= cap_bytes) {
            best = mid;
            lo = mid + 256;
        } else {
            hi = mid - 256;
        }
    }
    return best;
}

/// Saturating sum of `vram_bytes + remote_bytes` for `FileExpertSource::set_unbuffered_scope`.
inline uint64_t sum_off_disk_expert_bytes(uint64_t vram_bytes, uint64_t remote_bytes) {
    return (vram_bytes <= std::numeric_limits<uint64_t>::max() - remote_bytes)
               ? (vram_bytes + remote_bytes)
               : std::numeric_limits<uint64_t>::max();
}

inline constexpr char     kProfileEmaMagic[8] = {'A', 'C', 'R', 'D', 'E', 'M', 'A', '1'};
inline constexpr uint32_t kProfileEmaVersion  = 1u;

struct ProfileEmaHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t flags;
    uint64_t total_updates;
};
static_assert(sizeof(ProfileEmaHeader) == 32, "ProfileEmaHeader must be 32 bytes");

/// Merge newly observed turn routing heat into persistent EMA heat (`ema = decay * ema + turn_heat`).
inline void merge_profile_ema(
    std::vector<float>& ema_heat,
    const std::vector<float>& turn_heat,
    uint64_t& total_updates,
    float decay = 0.80f) {
    if (ema_heat.size() != turn_heat.size() || ema_heat.empty()) return;
    const float d = (total_updates == 0) ? 1.0f : std::clamp(decay, 0.0f, 1.0f);
    for (size_t i = 0; i < ema_heat.size(); ++i) {
        const float prev = (std::isfinite(ema_heat[i]) && ema_heat[i] > 0.0f) ? ema_heat[i] : 0.0f;
        const float add  = (std::isfinite(turn_heat[i]) && turn_heat[i] > 0.0f) ? turn_heat[i] : 0.0f;
        ema_heat[i] = prev * d + add;
    }
    ++total_updates;
}

/// Rank `(layer, expert)` pairs inside `[first_layer, end_layer)` by EMA heat descending,
/// breaking ties by `fallback_ranked` order and then `(layer, expert)` ascending.
inline std::vector<std::pair<int32_t, int32_t>> rank_stage_from_ema(
    int32_t n_layers,
    int32_t n_experts,
    int32_t first_layer,
    int32_t end_layer,
    const std::vector<float>& ema_heat,
    const std::vector<std::pair<int32_t, int32_t>>& fallback_ranked) {
    std::vector<std::pair<int32_t, int32_t>> out;
    if (n_layers <= 0 || n_experts <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        return out;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (ema_heat.size() != total) return out;

    std::vector<uint32_t> tie_rank(total, UINT32_MAX);
    uint32_t r = 0;
    for (const auto& pr : fallback_ranked) {
        if (pr.first >= 0 && pr.first < n_layers && pr.second >= 0 && pr.second < n_experts) {
            const size_t idx = static_cast<size_t>(pr.first) * static_cast<size_t>(n_experts) +
                               static_cast<size_t>(pr.second);
            if (tie_rank[idx] == UINT32_MAX) tie_rank[idx] = r++;
        }
    }

    out.reserve(static_cast<size_t>(end_layer - first_layer) * static_cast<size_t>(n_experts));
    for (int32_t l = first_layer; l < end_layer; ++l) {
        for (int32_t e = 0; e < n_experts; ++e) {
            out.emplace_back(l, e);
        }
    }
    std::sort(out.begin(), out.end(), [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
        const size_t ia = static_cast<size_t>(a.first) * static_cast<size_t>(n_experts) + static_cast<size_t>(a.second);
        const size_t ib = static_cast<size_t>(b.first) * static_cast<size_t>(n_experts) + static_cast<size_t>(b.second);
        const float ha = (std::isfinite(ema_heat[ia]) && ema_heat[ia] > 0.0f) ? ema_heat[ia] : 0.0f;
        const float hb = (std::isfinite(ema_heat[ib]) && ema_heat[ib] > 0.0f) ? ema_heat[ib] : 0.0f;
        if (ha != hb) return ha > hb;
        if (tie_rank[ia] != tie_rank[ib]) return tie_rank[ia] < tie_rank[ib];
        return a < b;
    });
    return out;
}

/// True when `pack_dir/profile.bin` may be written safely from this process.
/// Partial pipeline stages only observe their own layer slice (non-owned layers appear
/// non-resident in `host_res_`), and `STRATA_PROFILE_EMA_PATH` owns persistence when set,
/// so both cases skip overwriting the shared pack-level `profile.bin`.
inline bool should_save_learned_profile(
    bool is_first,
    bool is_last,
    const std::string& ema_profile_path) {
    return is_first && is_last && ema_profile_path.empty();
}

/// Rank all `(layer, expert)` pairs for persisting `pack_dir/profile.bin`.
/// Ordering matches upstream `rank_learned_profile` for resident status, heat, and prior
/// ranking, but breaks final zero-heat ties in expert-major `(expert, layer)` order so
/// cold-start saves match interleaved slot spreading instead of skewing toward early layers.
inline std::vector<std::pair<int32_t, int32_t>> rank_learned_profile_interleaved(
    int64_t n_layers,
    int64_t n_expert,
    const std::vector<uint8_t>& resident,
    const std::vector<double>& heat,
    const std::vector<std::pair<int32_t, int32_t>>& prior) {
    if (n_layers <= 0 || n_expert <= 0) {
        return {};
    }
    const size_t n = static_cast<size_t>(n_layers) * static_cast<size_t>(n_expert);
    std::vector<uint64_t> prior_rank(n, UINT64_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            uint64_t& pr = prior_rank[static_cast<size_t>(l) * static_cast<size_t>(n_expert) +
                                      static_cast<size_t>(e)];
            if (pr == UINT64_MAX) pr = static_cast<uint64_t>(r);
        }
    }
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = static_cast<int64_t>(i);
    auto res = [&](int64_t i) -> bool {
        return static_cast<size_t>(i) < resident.size() && resident[static_cast<size_t>(i)] != 0;
    };
    auto ht = [&](int64_t i) -> double {
        if (static_cast<size_t>(i) >= heat.size()) return 0.0;
        const double v = heat[static_cast<size_t>(i)];
        return (std::isfinite(v) && v > 0.0) ? v : 0.0;
    };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (res(a) != res(b)) return res(a);
        const double ha = ht(a);
        const double hb = ht(b);
        if (ha != hb) return ha > hb;
        if (prior_rank[static_cast<size_t>(a)] != prior_rank[static_cast<size_t>(b)]) {
            return prior_rank[static_cast<size_t>(a)] < prior_rank[static_cast<size_t>(b)];
        }
        const int64_t ea = a % n_expert;
        const int64_t eb = b % n_expert;
        if (ea != eb) return ea < eb;
        return (a / n_expert) < (b / n_expert);
    });
    std::vector<std::pair<int32_t, int32_t>> ranked(n);
    for (size_t r = 0; r < n; ++r) {
        ranked[r] = {static_cast<int32_t>(order[r] / n_expert),
                     static_cast<int32_t>(order[r] % n_expert)};
    }
    return ranked;
}

/// Read an `ACRDEMA1` persistent EMA profile file matching `(n_layers, n_experts)`.
inline bool read_profile_ema(
    const std::string& path,
    int32_t n_layers,
    int32_t n_experts,
    std::vector<float>& out_heat,
    uint64_t& out_updates,
    std::string& err) {
    out_heat.clear();
    out_updates = 0;
    if (path.empty() || n_layers <= 0 || n_experts <= 0) {
        err = "read_profile_ema: invalid path or geometry";
        return false;
    }
    std::ifstream ifs(std::filesystem::path(path), std::ios::binary);
    if (!ifs.is_open()) {
        err = "read_profile_ema: cannot open " + path;
        return false;
    }
    ProfileEmaHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!ifs.good()) {
        err = "read_profile_ema: truncated header in " + path;
        return false;
    }
    if (std::memcmp(hdr.magic, kProfileEmaMagic, sizeof(kProfileEmaMagic)) != 0 ||
        hdr.version != kProfileEmaVersion) {
        err = "read_profile_ema: unsupported magic/version in " + path;
        return false;
    }
    if (hdr.n_layers != static_cast<uint32_t>(n_layers) ||
        hdr.n_experts != static_cast<uint32_t>(n_experts)) {
        err = "read_profile_ema: geometry mismatch in " + path;
        return false;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    std::vector<float> buf(total, 0.0f);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(total * sizeof(float)));
    if (!ifs.good()) {
        err = "read_profile_ema: truncated payload in " + path;
        return false;
    }
    for (float& v : buf) {
        if (!std::isfinite(v) || v < 0.0f) {
            err = "read_profile_ema: non-finite or negative heat entry in " + path;
            return false;
        }
    }
    out_heat = std::move(buf);
    out_updates = hdr.total_updates;
    return true;
}

/// Atomically write an `ACRDEMA1` persistent EMA profile file via sibling temp file + rename.
inline bool write_profile_ema_atomic(
    const std::string& path,
    int32_t n_layers,
    int32_t n_experts,
    const std::vector<float>& heat,
    uint64_t total_updates,
    std::string& err) {
    if (path.empty() || n_layers <= 0 || n_experts <= 0) {
        err = "write_profile_ema_atomic: invalid path or geometry";
        return false;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (heat.size() != total) {
        err = "write_profile_ema_atomic: heat size mismatch";
        return false;
    }
    const std::filesystem::path dst(path);
    const std::filesystem::path parent = dst.parent_path();
    std::error_code ec;
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        ec.clear();
    }
    const std::filesystem::path tmp = std::filesystem::path(path + ".tmp");
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            err = "write_profile_ema_atomic: cannot open temp file " + tmp.string();
            return false;
        }
        ProfileEmaHeader hdr{};
        std::memcpy(hdr.magic, kProfileEmaMagic, sizeof(kProfileEmaMagic));
        hdr.version       = kProfileEmaVersion;
        hdr.n_layers      = static_cast<uint32_t>(n_layers);
        hdr.n_experts     = static_cast<uint32_t>(n_experts);
        hdr.flags         = 0u;
        hdr.total_updates = total_updates;
        ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
        ofs.write(reinterpret_cast<const char*>(heat.data()), static_cast<std::streamsize>(total * sizeof(float)));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp, ec);
            err = "write_profile_ema_atomic: write failed for " + tmp.string();
            return false;
        }
    }
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(dst, rm_ec);
        ec.clear();
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            std::filesystem::remove(tmp, rm_ec);
            err = "write_profile_ema_atomic: atomic rename failed for " + path + " (" + ec.message() + ")";
            return false;
        }
    }
    return true;
}

struct ChatMessage {
    std::string role;
    std::string content;
};

inline std::string format_im_thinking_suffix_default(
    int enable_thinking,
    bool has_think_template,
    bool has_think_tok,
    bool has_end_think_tok) {
    if (!has_think_template) return {};
    if (enable_thinking <= 0 && has_think_tok && has_end_think_tok) {
        return "<think>\n\n</think>\n\n";
    }
    if (enable_thinking == 1 && has_think_tok) {
        return "<think>\n";
    }
    return {};
}

/// Format chat messages across all supported GGUF chat template families.
/// When `add_generation_prompt == false`, omits only the trailing assistant generation
/// prompt (including any `<think>...</think>` or `<|channel>` thinking suffix).
inline std::string format_chat_template(
    const std::vector<ChatMessage>& msgs,
    int enable_thinking,
    bool add_generation_prompt,
    const std::string& chat_template,
    const std::function<bool(const std::string&)>& has_tok,
    const std::function<std::string(int, bool, bool, bool)>& im_thinking_fn = {}) {
    auto im_think = [&](int en, bool has_tpl, bool has_open, bool has_close) -> std::string {
        if (im_thinking_fn) {
            return im_thinking_fn(en, has_tpl, has_open, has_close);
        }
        return format_im_thinking_suffix_default(en, has_tpl, has_open, has_close);
    };

    std::string s;
    if (has_tok("<|im_start|>") && has_tok("<|im_end|>")) {
        for (const auto& m : msgs) {
            s += "<|im_start|>";
            s += m.role;
            s += "\n";
            s += m.content;
            s += "<|im_end|>\n";
        }
        if (add_generation_prompt) {
            s += "<|im_start|>assistant\n";
            const bool has_think_tpl =
                chat_template.find("<think>") != std::string::npos ||
                chat_template.find("enable_thinking") != std::string::npos;
            s += im_think(enable_thinking, has_think_tpl, has_tok("<think>"), has_tok("</think>"));
        }
        return s;
    }
    if (has_tok("<|turn>") && has_tok("<turn|>")) {
        if (has_tok("<bos>")) s += "<bos>";
        for (const auto& m : msgs) {
            const std::string role = (m.role == "assistant") ? "model" : m.role;
            s += "<|turn>";
            s += role;
            s += "\n";
            s += m.content;
            s += "<turn|>\n";
        }
        if (add_generation_prompt) {
            s += "<|turn>model\n";
            if (enable_thinking <= 0 && has_tok("<|channel>") && has_tok("<channel|>")) {
                s += "<|channel>thought\n<channel|>";
            }
        }
        return s;
    }
    if (has_tok("<start_of_turn>") && has_tok("<end_of_turn>")) {
        if (has_tok("<bos>")) s += "<bos>";
        std::string sys_prefix;
        for (const auto& m : msgs) {
            if (m.role == "system") {
                if (!sys_prefix.empty()) sys_prefix += "\n\n";
                sys_prefix += m.content;
                continue;
            }
            const std::string role = (m.role == "assistant") ? "model" : m.role;
            s += "<start_of_turn>";
            s += role;
            s += "\n";
            if (role == "user" && !sys_prefix.empty()) {
                s += sys_prefix;
                s += "\n\n";
                sys_prefix.clear();
            }
            s += m.content;
            s += "<end_of_turn>\n";
        }
        if (!sys_prefix.empty()) {
            s += "<start_of_turn>user\n";
            s += sys_prefix;
            s += "<end_of_turn>\n";
        }
        if (add_generation_prompt) {
            s += "<start_of_turn>model\n";
        }
        return s;
    }
    if (has_tok("[gMASK]") && has_tok("<sop>") && has_tok("<|user|>") && has_tok("<|assistant|>")) {
        s += "[gMASK]<sop>";
        for (const auto& m : msgs) {
            s += "<|";
            s += m.role;
            s += "|>\n";
            s += m.content;
        }
        if (add_generation_prompt) {
            s += "<|assistant|>\n";
        }
        return s;
    }
    const std::string ds_user = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
    const std::string ds_asst = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
    const std::string ds_bos  = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
    if (has_tok(ds_user) && has_tok(ds_asst)) {
        if (has_tok(ds_bos)) s += ds_bos;
        for (const auto& m : msgs) {
            if (m.role == "system") {
                s += m.content;
                s += "\n";
            } else if (m.role == "user") {
                s += ds_user;
                s += m.content;
            } else {
                s += ds_asst;
                s += m.content;
            }
        }
        if (add_generation_prompt) {
            s += ds_asst;
        }
        return s;
    }
    for (const auto& m : msgs) {
        s += m.role;
        s += ": ";
        s += m.content;
        s += "\n";
    }
    if (add_generation_prompt) {
        s += "assistant: ";
    }
    return s;
}

/// Compute `generation_suffix_ids` as `with_gen_ids[lcp..]`, where `lcp` is the longest
/// common token prefix of `no_gen_ids` and `with_gen_ids`. Returns empty if `no_gen_empty`
/// is true, either input is empty, `lcp == 0`, or `lcp >= with_gen_ids.size()`.
inline std::vector<int32_t> compute_generation_suffix_ids(
    const std::vector<int32_t>& no_gen_ids,
    const std::vector<int32_t>& with_gen_ids,
    bool no_gen_empty) {
    if (no_gen_empty || no_gen_ids.empty() || with_gen_ids.empty()) {
        return {};
    }
    const size_t min_n = std::min(no_gen_ids.size(), with_gen_ids.size());
    size_t lcp = 0;
    while (lcp < min_n && no_gen_ids[lcp] == with_gen_ids[lcp]) {
        ++lcp;
    }
    if (lcp == 0 || lcp >= with_gen_ids.size()) {
        return {};
    }
    return std::vector<int32_t>(
        with_gen_ids.begin() + static_cast<std::ptrdiff_t>(lcp),
        with_gen_ids.end());
}

/// Finalize `(prompt_ids, generation_suffix_ids)` from a single-pass tokenization of `prompt` that
/// recorded `split_tok_idx` at `prompt_no_gen.size()`.
/// Returns `true` when the single-pass split is exact; returns `false` if the caller should fall
/// back to encoding `prompt_no_gen` and diffing via `compute_generation_suffix_ids`.
inline bool finalize_split_chat_prompt_and_suffix(
    std::vector<int32_t>& ids_in_out,
    size_t split_tok_idx,
    bool no_gen_empty,
    bool add_bos,
    int32_t bos_id,
    std::vector<int32_t>& out_gen_suffix) {
    out_gen_suffix.clear();
    if (no_gen_empty) {
        if (add_bos && bos_id >= 0 && (ids_in_out.empty() || ids_in_out.front() != bos_id)) {
            ids_in_out.insert(ids_in_out.begin(), bos_id);
        }
        return true;
    }
    if (split_tok_idx == std::string::npos || split_tok_idx > ids_in_out.size()) {
        return false;
    }
    const bool bos_needed = (add_bos && bos_id >= 0);
    const bool ids_has_bos = !ids_in_out.empty() && ids_in_out.front() == bos_id;
    const bool no_gen_has_bos = (split_tok_idx > 0u) && ids_has_bos;
    size_t lcp = split_tok_idx;
    if (bos_needed) {
        if (!ids_has_bos) {
            ids_in_out.insert(ids_in_out.begin(), bos_id);
            lcp += 1u;
        } else if (!no_gen_has_bos) {
            lcp = 1u;
        }
    }
    if (lcp > 0u && lcp < ids_in_out.size()) {
        out_gen_suffix.assign(
            ids_in_out.begin() + static_cast<std::ptrdiff_t>(lcp),
            ids_in_out.end());
    }
    return true;
}

struct MtpQ4Flags {
    bool proj = false;
    bool head = false;
};

/// Parse `--mtp-q4` mode (`none`/`""`, `proj`, `head`, `all`, case-insensitive).
inline bool parse_mtp_q4(const std::string& raw, MtpQ4Flags& out) {
    std::string lo;
    lo.reserve(raw.size());
    for (char c : raw) {
        lo.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (lo.empty() || lo == "none") {
        out = {false, false};
        return true;
    }
    if (lo == "proj") {
        out = {true, false};
        return true;
    }
    if (lo == "head") {
        out = {false, true};
        return true;
    }
    if (lo == "all") {
        out = {true, true};
        return true;
    }
    return false;
}

/// Resolve effective MTP `max_t` in `[1, narrow_cap]` from `--mtp-max-t` (`0` = auto) and `max_window`.
inline int32_t resolve_mtp_max_t(int32_t requested_mtp_max_t, int32_t max_window, int32_t narrow_cap = 8) {
    const int32_t eff_win = std::clamp<int32_t>(max_window, 1, std::max<int32_t>(1, narrow_cap));
    if (eff_win < 2) return 1;
    if (requested_mtp_max_t > 0) {
        return std::clamp<int32_t>(requested_mtp_max_t, 2, eff_win);
    }
    return eff_win;
}

/// Convert `MtpDrafter::reserve_mib(...)` + optional post-load `bind_bytes(...)` into VRAM bytes.
inline int64_t compute_mtp_reserve_bytes(int64_t reserve_mib, uint64_t bind_bytes = 0) {
    const int64_t base_b = std::max<int64_t>(0, reserve_mib) << 20;
    const int64_t extra_b = static_cast<int64_t>(std::min<uint64_t>(bind_bytes, static_cast<uint64_t>(16ull << 30)));
    return base_b + extra_b;
}

/// Fixed tail-GPU VRAM reservation used during multi-GPU split planning (NativeHead + active drafter).
inline int64_t compute_tail_fixed_reserve_bytes(
    bool is_last,
    bool want_dflash2,
    bool want_mtp,
    int64_t mtp_reserve_mib,
    uint64_t mtp_bind_est_bytes = (256ull << 20)) {
    int64_t fixed_b = (320ll << 20);
    if (is_last) {
        fixed_b += (512ll << 20); // NativeHead
        if (want_dflash2 && !want_mtp) {
            fixed_b += (1280ll << 20); // DFlash2 pack + ring + prompt landing
        } else if (want_mtp) {
            fixed_b += compute_mtp_reserve_bytes(mtp_reserve_mib, mtp_bind_est_bytes);
        }
    }
    return fixed_b;
}

/// Post-ExpertCache VRAM reserve (`late_alloc_b`): Verifier scratch + CUDA graphs (256 MiB)
/// plus multi-GPU DFlash2 prompt landing (128 MiB) or HeadOutput prefill local tap retention (64 MiB).
/// NativeHead, DFlash2::bind, and MtpDrafter::bind already allocated before ExpertCache sizing so they
/// are not double-counted.
inline int64_t compute_post_bind_late_alloc_bytes(
    bool owns_output,
    bool has_df2,
    size_t n_stages,
    bool head_output = false) {
    const int64_t base_b = (256ll << 20);
    const int64_t df2_mgpu_b = (owns_output && has_df2 && n_stages > 1u) ? (128ll << 20) : 0ll;
    const int64_t ho_taps_b = (head_output && has_df2) ? (64ll << 20) : 0ll;
    return base_b + df2_mgpu_b + ho_taps_b;
}

/// Resolve whether this stage owns the tail output head (`is_last`).
/// `--role stage` (`suppress_output_head == true`) suppresses tail output ownership even when
/// `end_layer == total_layers` (Stage N-1 in `HeadOutput` mode).
inline bool resolve_stage_is_last(
    int32_t end_layer,
    int32_t total_layers,
    bool suppress_output_head) {
    return (end_layer == total_layers) && !suppress_output_head;
}

/// Compute `n_layers` for the `ModelGeometry` passed to `Verifier::init`.
/// When a non-output `--role stage` worker owns the final transformer layers (`!is_last &&
/// end_layer == real_n_layers`), `Verifier` only routes to `hand_out_` (and skips `output_hc_*` /
/// `lm_head` / `head_logits_`) when `le_ < g.n_layers`. Incrementing `n_layers` by 1 keeps every
/// layer loop strictly in `[lb_, le_) = [lb_, real_n_layers)` while handing off `(R, bo, inj2)`
/// for `fold_verifier_handoff_out` to fold the final layer's `gr_write` identically.
inline int64_t verifier_n_layers_for_stage(
    int64_t real_n_layers,
    int32_t end_layer,
    bool is_last) {
    if (!is_last && static_cast<int64_t>(end_layer) == real_n_layers) {
        return real_n_layers + 1;
    }
    return real_n_layers;
}

/// Validate `--head-output` layer bounds: requires Stage 0 (`first_layer == 0`) with a non-final
/// slice (`end_layer < total_layers`).
inline bool validate_head_output_layer_range(
    bool head_output,
    int32_t first_layer,
    int32_t end_layer,
    int32_t total_layers,
    std::string& err) {
    if (!head_output) return true;
    if (first_layer != 0) {
        err = "strata_runtime: --head-output requires first_layer == 0 (got " +
              std::to_string(first_layer) + ")";
        return false;
    }
    if (total_layers > 0 && end_layer >= total_layers) {
        err = "strata_runtime: --head-output requires end_layer < n_layers (got " +
              std::to_string(end_layer) + " >= " + std::to_string(total_layers) + ")";
        return false;
    }
    return true;
}

enum class HeadOutputStepKind : uint8_t {
    DecodeVerify = 0,
    PrefillFinal = 1,
    DrafterFeed  = 2,
};

/// Classify an incoming `StageOutputStep` (`op = 23`) call on a `HeadOutput` Stage 0 worker.
inline HeadOutputStepKind classify_head_output_step(bool is_prefill_final, bool no_hidden_out) {
    if (is_prefill_final) return HeadOutputStepKind::PrefillFinal;
    if (no_hidden_out) return HeadOutputStepKind::DrafterFeed;
    return HeadOutputStepKind::DecodeVerify;
}

struct HeadOutputHiddenSlice {
    const float* head_rows    = nullptr; // Rows fed to output_hc + NativeHead (1 for PrefillFinal, n_tokens for DecodeVerify)
    uint32_t     n_head_rows  = 0;
    const float* mtp_rows     = nullptr; // Rows available for MTP prefill/decode (full n_tokens when !tail_reduce, else 1)
    uint32_t     n_mtp_rows   = 0;
};

/// Resolve input hidden-state row pointers for `HeadOutput` `StageOutputStep` (`op = 23`),
/// honoring `OP_FLAG_TAIL_REDUCE` (1 final row on `PREFILL_FINAL`) and `OP_FLAG_NO_HIDDEN_OUT`
/// (optional null `hidden_in_f32` for DFlash2-only prefill tap feeds).
inline bool resolve_head_output_hidden_slice(
    HeadOutputStepKind kind,
    bool tail_reduce,
    uint32_t n_tokens,
    const float* hidden_in_f32,
    size_t row_width,
    HeadOutputHiddenSlice& out,
    std::string& err) {
    out = HeadOutputHiddenSlice{};
    if (n_tokens == 0 || row_width == 0) {
        err = "strata_runtime: HeadOutput hidden slice requires n_tokens > 0 and row_width > 0";
        return false;
    }
    switch (kind) {
    case HeadOutputStepKind::DrafterFeed:
        if (hidden_in_f32 != nullptr) {
            out.mtp_rows = hidden_in_f32;
            out.n_mtp_rows = tail_reduce ? 1u : n_tokens;
        }
        return true;
    case HeadOutputStepKind::PrefillFinal:
        if (hidden_in_f32 == nullptr) {
            err = "strata_runtime: HeadOutput PREFILL_FINAL requires hidden_in_f32";
            return false;
        }
        out.n_head_rows = 1u;
        if (tail_reduce) {
            out.head_rows = hidden_in_f32;
            out.mtp_rows = hidden_in_f32;
            out.n_mtp_rows = 1u;
        } else {
            out.head_rows = hidden_in_f32 + static_cast<size_t>(n_tokens - 1u) * row_width;
            out.mtp_rows = hidden_in_f32;
            out.n_mtp_rows = n_tokens;
        }
        return true;
    case HeadOutputStepKind::DecodeVerify:
        if (hidden_in_f32 == nullptr) {
            err = "strata_runtime: HeadOutput decode verify requires hidden_in_f32";
            return false;
        }
        if (tail_reduce) {
            err = "strata_runtime: HeadOutput decode verify does not allow OP_FLAG_TAIL_REDUCE";
            return false;
        }
        out.head_rows = hidden_in_f32;
        out.n_head_rows = n_tokens;
        out.mtp_rows = hidden_in_f32;
        out.n_mtp_rows = n_tokens;
        return true;
    }
    err = "strata_runtime: invalid HeadOutputStepKind";
    return false;
}

/// Match upstream opt-in gating for `Verifier::set_pcie_balance` (`STRATA_PCIE_BALANCE=1`):
/// single-GPU, active PCIe share, and no explicit `STRATA_PCIE_FRAC` override.
/// Keeping it opt-in preserves fused GPU wait/copy kernels on default single-GPU runs.
inline bool should_enable_pcie_balance(
    size_t n_stages,
    int pcie_num,
    const std::string& env_pcie_balance,
    const std::string& env_pcie_frac) {
    return n_stages == 1u && pcie_num > 0 && env_pcie_frac.empty() && env_pcie_balance == "1";
}

/// Resolve startup PCIe expert offload fraction (`0.0..1.0`) for `strata_runtime`.
/// Precedence:
///   1. Explicit `STRATA_PCIE_FRAC` (non-empty after ASCII trim) ALWAYS wins, clamped to `[0.0, 1.0]`.
///   2. Otherwise, on a single-GPU single-stage (`n_stages == 1 && is_first && is_last`) discrete
///      (non-UMA) GPU with no active remote expert tiers (`!has_remote_experts`),
///      `STRATA_PCIE_FAST_LINK=1`, and `!defaults_026` (`strata::pcie_fast_link_on`)
///      whose measured H2D bandwidth meets `strata::kPcieFastLinkMinGbps`, promote via
///      `strata::pcie_start_frac_fast(probe_gbps, 0.35, true)` -> `1.0`.
///   3. Otherwise preserve the legacy Accord default (`0.35`).
inline double resolve_startup_pcie_frac(
    const std::string& env_pcie_frac,
    const std::string& env_pcie_fast_link,
    size_t n_stages,
    bool is_first,
    bool is_last,
    bool discrete_gpu,
    bool defaults_026,
    double probe_gbps,
    bool* out_fast_link_active = nullptr,
    bool has_remote_experts = false) {
    if (out_fast_link_active != nullptr) *out_fast_link_active = false;
    auto trim = [](const std::string& s) -> std::string {
        size_t b = 0;
        while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
        size_t e = s.size();
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
        return s.substr(b, e - b);
    };
    const std::string frac_v = trim(env_pcie_frac);
    if (!frac_v.empty()) {
        return std::clamp(std::atof(frac_v.c_str()), 0.0, 1.0);
    }
    constexpr double kDefaultFrac = 0.35;
    const std::string fast_v = trim(env_pcie_fast_link);
    const bool single_stage = (n_stages == 1u) && is_first && is_last;
    const bool fast_req = single_stage && !has_remote_experts &&
                          strata::pcie_fast_link_on(discrete_gpu, defaults_026, fast_v.c_str());
    if (fast_req && probe_gbps >= strata::kPcieFastLinkMinGbps) {
        if (out_fast_link_active != nullptr) *out_fast_link_active = true;
        return strata::pcie_start_frac_fast(probe_gbps, kDefaultFrac, /*fast_link=*/true);
    }
    return kDefaultFrac;
}

/// True when `Verifier::set_spec_q` should be attached for the upcoming decode verify window.
/// Always false for greedy (`!sampled`), `prefill_final`, 1-token windows, or inactive MTP prob mode.
inline bool should_apply_mtp_spec_q(
    bool has_mtp,
    bool mtp_prob_active,
    bool sampled,
    bool is_prefill_final,
    uint32_t n_tokens,
    int32_t cached_q_rows) {
    return has_mtp && mtp_prob_active && sampled && !is_prefill_final &&
           n_tokens > 1u && cached_q_rows > 0;
}

/// Count how many leading drafts in `window_tokens[1..n_tokens-1]` match the cached MTP `spec_q`
/// proposal `(q_pos, q_anchor, q_drafts)` so `Verifier::set_spec_q` only judges genuine MTP draws.
inline int32_t count_matching_mtp_spec_q_drafts(
    bool q_valid,
    int64_t q_pos,
    uint32_t q_anchor,
    const std::vector<uint32_t>& q_drafts,
    int64_t window_pos,
    const uint32_t* window_tokens,
    uint32_t n_tokens) {
    if (!q_valid || window_tokens == nullptr || n_tokens <= 1u || q_drafts.empty()) return 0;
    if (q_pos != window_pos || window_tokens[0] != q_anchor) return 0;
    const int32_t limit = std::min<int32_t>(static_cast<int32_t>(q_drafts.size()),
                                            static_cast<int32_t>(n_tokens) - 1);
    int32_t matched = 0;
    while (matched < limit && window_tokens[1 + matched] == q_drafts[static_cast<size_t>(matched)]) {
        ++matched;
    }
    return matched;
}

/// Build the penalty-history tail passed to `MtpDrafter::set_draft_history(tail, n_tail, next_anchor)`
/// so coupled MTP draft step `j` sees the exact same penalty window as `build_window_penalty_rows`
/// on the next `StageOutputStep`.
inline std::vector<int32_t> build_mtp_draft_history_tail(
    const uint32_t* recent_tokens,
    size_t n_recent,
    const uint32_t* window_tokens,
    int32_t kept,
    bool is_prefill_final) {
    std::vector<int32_t> tail;
    if (recent_tokens != nullptr && n_recent > 0) {
        tail.reserve(n_recent + static_cast<size_t>(std::max<int32_t>(0, kept)));
        for (size_t i = 0; i < n_recent; ++i) {
            tail.push_back(static_cast<int32_t>(recent_tokens[i]));
        }
    }
    if (!is_prefill_final && window_tokens != nullptr && kept > 0) {
        const bool already_has_w0 = !tail.empty() && tail.back() == static_cast<int32_t>(window_tokens[0]);
        const int32_t start = already_has_w0 ? 1 : 0;
        for (int32_t i = start; i < kept; ++i) {
            tail.push_back(static_cast<int32_t>(window_tokens[i]));
        }
    }
    return tail;
}

/// Tracks the boundary residual row at position `U - 1` (`committed_pos_ - 1`) for MTP KV.
/// `written_tok` records the token already paired with `R[U - 1]` in MTP cell `U - 1`,
/// or `-1` when cell `U - 1` has not yet been written (e.g. after prefill chunk, ForwardWindow
/// settle, or FinalizeTurn pending-token flush).
struct MtpBoundaryState {
    bool    valid       = false;
    int64_t pos         = -1;
    int32_t written_tok = -1;
};

/// Consume `st` when `next_tok` arrives at `next_pos`, returning true (and writing `*out_cell_pos`)
/// iff MTP cell `st.pos` must be written/rewritten with `(R[st.pos], next_tok)`.
/// Skips redundant writes when `st.written_tok == next_tok` (normal decode continuation), while
/// rewriting cell `U - 1` whenever a restored prefix branches to a different token or cell `U - 1`
/// was unwritten (`st.written_tok < 0`).
inline bool mtp_boundary_needs_flush(MtpBoundaryState& st, int64_t next_pos, int32_t next_tok,
                                     int64_t* out_cell_pos = nullptr) {
    const bool was_valid = st.valid;
    const int64_t p      = st.pos;
    const int32_t wtok   = st.written_tok;
    st = MtpBoundaryState{};
    if (!was_valid || p + 1 != next_pos) return false;
    if (wtok >= 0 && wtok == next_tok) return false;
    if (out_cell_pos != nullptr) *out_cell_pos = p;
    return true;
}

/// One queued Stage 0 HeadOutput prefill local-tap chunk waiting for its matching
/// `StageOutputStep(OP_FLAG_NO_HIDDEN_OUT | OP_FLAG_PREFILL_FINAL)` call.
template <typename Ptr = float*>
struct HoPfLocalTapEntry {
    int64_t  pos0     = -1;
    uint32_t n_tokens = 0;
    Ptr      dev_ptr  = Ptr{};
    uint32_t cap_rows = 0;
};

/// Pooled GPU buffer held ready for reuse across overlapped HeadOutput prefill chunks.
template <typename Ptr = float*>
struct HoPfLocalTapPoolBuf {
    Ptr      dev_ptr  = Ptr{};
    uint32_t cap_rows = 0;
};

/// Bounded FIFO queue + reusable GPU buffer pool for overlapped HeadOutput + DFlash2 prefill.
/// Allocation and deallocation callbacks are injected so unit tests verify FIFO ordering,
/// zero-churn buffer reuse, pool-cap trimming, and mismatch fail-closed without a GPU.
template <typename Ptr = float*>
class HoPfLocalTapQueue {
public:
    static constexpr size_t kDefaultPoolCap = 4;
    using AllocFn = std::function<bool(uint32_t rows, Ptr& out_ptr, std::string& err)>;
    using FreeFn  = std::function<void(Ptr ptr)>;

    explicit HoPfLocalTapQueue(size_t pool_cap = kDefaultPoolCap) : pool_cap_(pool_cap) {}

    size_t queued_count() const { return queue_.size(); }
    size_t pooled_count() const { return pool_.size(); }
    bool   empty() const { return queue_.empty(); }

    /// Acquire a pooled buffer with `cap_rows >= rows` (reusing the smallest sufficient buffer,
    /// or replacing the smallest under-sized pooled buffer with a fresh allocation).
    bool acquire_buffer(uint32_t rows, const AllocFn& alloc_fn, const FreeFn& free_fn,
                        HoPfLocalTapEntry<Ptr>& out_entry, std::string& err) {
        out_entry = HoPfLocalTapEntry<Ptr>{};
        if (rows == 0) return true;
        size_t best_idx = pool_.size();
        for (size_t i = 0; i < pool_.size(); ++i) {
            if (pool_[i].dev_ptr != Ptr{} && pool_[i].cap_rows >= rows) {
                if (best_idx == pool_.size() || pool_[i].cap_rows < pool_[best_idx].cap_rows) {
                    best_idx = i;
                }
            }
        }
        if (best_idx < pool_.size()) {
            out_entry.dev_ptr  = pool_[best_idx].dev_ptr;
            out_entry.cap_rows = pool_[best_idx].cap_rows;
            pool_.erase(pool_.begin() + static_cast<std::ptrdiff_t>(best_idx));
            return true;
        }
        if (!pool_.empty()) {
            size_t min_idx = 0;
            for (size_t i = 1; i < pool_.size(); ++i) {
                if (pool_[i].cap_rows < pool_[min_idx].cap_rows) min_idx = i;
            }
            if (pool_[min_idx].dev_ptr != Ptr{} && free_fn) {
                free_fn(pool_[min_idx].dev_ptr);
            }
            pool_.erase(pool_.begin() + static_cast<std::ptrdiff_t>(min_idx));
        }
        Ptr p = Ptr{};
        if (!alloc_fn || !alloc_fn(rows, p, err) || p == Ptr{}) {
            if (err.empty()) err = "strata_runtime: HeadOutput local prefill tap buffer allocation failed";
            return false;
        }
        out_entry.dev_ptr  = p;
        out_entry.cap_rows = rows;
        return true;
    }

    void push(HoPfLocalTapEntry<Ptr> entry) {
        queue_.push_back(std::move(entry));
    }

    /// Pop the front entry iff non-empty AND `(pos0 == expected_pos0 && n_tokens == expected_n_tokens)`.
    /// Fail-closed: returns false with a descriptive error and leaves queue state intact on mismatch.
    bool pop_matching(int64_t expected_pos0, uint32_t expected_n_tokens,
                      HoPfLocalTapEntry<Ptr>& out_entry, std::string& err) {
        if (queue_.empty()) {
            err = "strata_runtime: HeadOutput local prefill tap queue empty "
                  "(expected pos0=" + std::to_string(expected_pos0) +
                  ", n_tokens=" + std::to_string(expected_n_tokens) + ")";
            return false;
        }
        const auto& front = queue_.front();
        if (front.dev_ptr == Ptr{} || front.pos0 != expected_pos0 ||
            front.n_tokens != expected_n_tokens || front.cap_rows < expected_n_tokens) {
            err = "strata_runtime: HeadOutput local prefill tap FIFO mismatch "
                  "(front pos0=" + std::to_string(front.pos0) +
                  ", n_tokens=" + std::to_string(front.n_tokens) +
                  ", cap_rows=" + std::to_string(front.cap_rows) +
                  "; expected pos0=" + std::to_string(expected_pos0) +
                  ", n_tokens=" + std::to_string(expected_n_tokens) + ")";
            return false;
        }
        out_entry = front;
        queue_.pop_front();
        return true;
    }

    /// Return a buffer to the reusable pool (evicting the smallest buffer when pool_cap_ is reached).
    void recycle(HoPfLocalTapEntry<Ptr>& entry, const FreeFn& free_fn) {
        if (entry.dev_ptr == Ptr{}) {
            entry = HoPfLocalTapEntry<Ptr>{};
            return;
        }
        HoPfLocalTapPoolBuf<Ptr> buf{entry.dev_ptr, entry.cap_rows};
        entry = HoPfLocalTapEntry<Ptr>{};
        if (pool_cap_ == 0) {
            if (free_fn) free_fn(buf.dev_ptr);
            return;
        }
        if (pool_.size() >= pool_cap_) {
            size_t min_idx = 0;
            for (size_t i = 1; i < pool_.size(); ++i) {
                if (pool_[i].cap_rows < pool_[min_idx].cap_rows) min_idx = i;
            }
            if (buf.cap_rows <= pool_[min_idx].cap_rows) {
                if (free_fn) free_fn(buf.dev_ptr);
                return;
            }
            if (pool_[min_idx].dev_ptr != Ptr{} && free_fn) {
                free_fn(pool_[min_idx].dev_ptr);
            }
            pool_[min_idx] = buf;
            return;
        }
        pool_.push_back(buf);
    }

    /// Discard all queued chunks and recycle their buffers back into the reusable pool.
    void clear_queue_recycle(const FreeFn& free_fn) {
        while (!queue_.empty()) {
            auto e = queue_.front();
            queue_.pop_front();
            recycle(e, free_fn);
        }
    }

    /// Free every queued and pooled buffer (called on shutdown / destructor).
    void release_all(const FreeFn& free_fn) {
        while (!queue_.empty()) {
            auto e = queue_.front();
            queue_.pop_front();
            if (e.dev_ptr != Ptr{} && free_fn) free_fn(e.dev_ptr);
        }
        for (auto& b : pool_) {
            if (b.dev_ptr != Ptr{} && free_fn) free_fn(b.dev_ptr);
        }
        pool_.clear();
    }

private:
    size_t pool_cap_ = kDefaultPoolCap;
    std::deque<HoPfLocalTapEntry<Ptr>> queue_;
    std::vector<HoPfLocalTapPoolBuf<Ptr>> pool_;
};

/// Compute the response `new_committed_pos` for HeadOutput `DrafterFeed` (`OP_FLAG_NO_HIDDEN_OUT`).
/// Under overlapped prefill, Stage 0 may already have committed chunk `k+1` before chunk `k`
/// returns from downstream stages, so return `position + n_tokens` (matching Accord's expected
/// chunk end) while failing closed if `position + n_tokens > committed_pos`.
inline bool resolve_ho_drafter_feed_committed_pos(uint32_t position, uint32_t n_tokens,
                                                  int64_t committed_pos,
                                                  uint32_t& out_pos, std::string& err) {
    const int64_t chunk_end = static_cast<int64_t>(position) + static_cast<int64_t>(n_tokens);
    if (chunk_end > committed_pos) {
        err = "strata_runtime: HeadOutput DrafterFeed chunk end (" + std::to_string(chunk_end) +
              ") exceeds committed_pos (" + std::to_string(committed_pos) + ")";
        return false;
    }
    out_pos = static_cast<uint32_t>(chunk_end);
    return true;
}

/// Per-stage prefill arena mode plan (`owned` non-borrowing vs ExpertCache tail `borrow`).
struct StagePrefillPlan {
    bool    use_owned     = false;
    int32_t chunk         = 256;
    int32_t ring_override = 0; // 0 = default, 16 = compact resident ring (keeps ring_slots(T)=16 > STAGE=8 and stage_slots(T)=32)
};

/// Conservative VRAM headroom left free on a `fully_resident` stage when sizing a non-borrowing
/// (`owned`) prefill arena (post-Verifier / post-HeadOutput allocation), covering WDDM/user margin,
/// optional multi-GPU tap landing, HeadOutput FIFO local tap buffers, and prefill tap reservation.
/// When `margin_mib` is already >= 1024 MiB (e.g. Win11 WDDM 1728 MiB), it already includes
/// desktop/runtime safety headroom, so do not double-add an extra pad on top of it.
/// On smaller margins (< 768 MiB), keep a 768 MiB floor for runtime/CUDA-graph safety.
inline uint64_t compute_owned_prefill_vram_reserve_bytes(
    double margin_mib, bool has_df2, bool has_tap_export, bool head_output,
    size_t n_stages, int32_t stage_tap_count) {
    const uint64_t margin_b = margin_mib > 0.0
        ? static_cast<uint64_t>(margin_mib * 1048576.0)
        : 0ull;
    uint64_t reserve = std::max<uint64_t>(margin_b, 768ull << 20);
    if (has_df2 && n_stages > 1u) {
        reserve += 128ull << 20;
    }
    if (has_df2 && head_output && stage_tap_count > 0) {
        reserve += 128ull << 20;
    }
    if ((has_df2 || has_tap_export) && stage_tap_count > 0) {
        reserve += 64ull << 20;
    }
    return reserve;
}

/// Decide whether a sub-stage should run non-borrowing (`owned`) prefill instead of borrowing
/// resident ExpertCache slots (which forces a decode step-0 restore stall on every turn).
/// Partial-resident stages (`!fully_resident`), elastic-KV stages (`kv_grow_enabled`), and
/// explicit `always_borrow` keep the existing borrow path 100% unchanged.
template <typename OwnedBytesFn>
inline StagePrefillPlan plan_stage_prefill_mode(
    bool fully_resident,
    bool always_borrow,
    bool kv_grow_enabled,
    int32_t requested_chunk,
    uint64_t free_vram_bytes,
    uint64_t reserve_bytes,
    OwnedBytesFn&& owned_bytes_fn) {
    StagePrefillPlan plan{};
    const int32_t req = std::clamp<int32_t>(requested_chunk, 256, 8192);
    plan.chunk = req;
    if (!fully_resident || always_borrow || kv_grow_enabled) {
        plan.use_owned = false;
        plan.ring_override = 0;
        return plan;
    }
    if (free_vram_bytes <= reserve_bytes) {
        plan.use_owned = false;
        plan.ring_override = 0;
        return plan;
    }
    const uint64_t budget = free_vram_bytes - reserve_bytes;
    const uint64_t min_bytes = owned_bytes_fn(256);
    if (min_bytes == 0 || min_bytes > budget) {
        plan.use_owned = false;
        plan.ring_override = 0;
        return plan;
    }
    plan.use_owned = true;
    plan.ring_override = 16;
    plan.chunk = fit_prefill_chunk_256(req, budget, owned_bytes_fn);
    return plan;
}

/// Chunking and range plan for batched HeadOutput MTP prefill staging.
struct HoMtpPrefillPlan {
    uint32_t skip_rows = 0;   ///< Leading rows strictly below `first_needed` (token-noted only).
    uint32_t feed_rows = 0;   ///< Trailing rows to upload and feed into `MtpDrafter::prefill`.
    uint32_t batch_rows = 0;  ///< Target staging batch width in rows (0 when `feed_rows == 0`).
};

inline HoMtpPrefillPlan plan_ho_mtp_prefill(
    uint32_t feed_total,
    int64_t position,
    int64_t first_needed,
    size_t row_bytes,
    uint32_t min_batch_rows,
    uint32_t max_batch_rows,
    size_t budget_bytes) {
    HoMtpPrefillPlan plan{};
    if (feed_total == 0u) return plan;
    if (first_needed > position) {
        const int64_t delta = first_needed - position;
        plan.skip_rows = (delta >= static_cast<int64_t>(feed_total))
            ? feed_total
            : static_cast<uint32_t>(delta);
    }
    plan.feed_rows = feed_total - plan.skip_rows;
    if (plan.feed_rows == 0u) return plan;
    const uint32_t lo = std::max<uint32_t>(1u, min_batch_rows);
    const uint32_t hi = std::max<uint32_t>(lo, max_batch_rows);
    uint32_t fit = hi;
    if (row_bytes > 0u) {
        const size_t by_budget = budget_bytes / row_bytes;
        fit = static_cast<uint32_t>(std::clamp<size_t>(by_budget, lo, hi));
    }
    plan.batch_rows = std::min<uint32_t>(plan.feed_rows, fit);
    return plan;
}

} // namespace detail

class StrataStageRuntime {
public:
    StrataStageRuntime();
    ~StrataStageRuntime();
    StrataStageRuntime(const StrataStageRuntime&) = delete;
    StrataStageRuntime& operator=(const StrataStageRuntime&) = delete;

    bool init(const RuntimeConfig& cfg, std::string& err);

    int32_t  n_layers() const;
    int32_t  hidden_dim() const;    // e.g. 2560
    int32_t  hc_n() const;          // e.g. 4
    int32_t  n_vocab() const;
    bool     has_dflash2() const;
    bool     has_mtp() const;
    bool     has_native_drafter() const;
    bool     is_head_output() const;
    bool     tap_block_input() const;
    std::vector<uint32_t> owned_tap_layers() const; // taps in [first_layer, end_layer)

    /// Collect the per-layer f32 tap slices captured by the most recent non-final `forward()` call.
    /// Returned `data_f32` pointers remain valid until the next `forward()` / `reset()` / destructor.
    bool collect_exported_taps(uint32_t expected_rows, std::vector<RemoteTapSlice>& out, std::string& err) const;

    /// PrefillChunk / ForwardWindow (non-output or prefill-only stage call).
    /// hidden_in_f32: NULL when first_layer == 0, else [n_tokens * hc_n * hidden_dim].
    /// out_hidden_f32: written only when !no_hidden_out and end_layer < n_layers (or tail_reduce).
    bool forward(
        bool is_prefill,
        uint32_t position,
        uint32_t rollback_tokens,
        uint32_t n_tokens,
        const uint32_t* token_ids,
        const float* hidden_in_f32,
        const RemoteTapSlice* remote_taps,
        size_t n_remote_taps,
        bool tail_reduce,
        bool no_hidden_out,
        float* out_hidden_f32,
        uint32_t* out_rows,
        uint32_t* out_new_pos,
        std::string& err);

    /// StageOutputStep (op = 23): TailOutput or HeadOutput decode, prefill_final, or drafter prefill-feed.
    bool stage_output_step(
        bool is_prefill_final,
        bool tail_reduce,
        bool no_hidden_out,
        uint32_t position,
        uint32_t rollback_tokens,
        uint32_t n_tokens,
        const uint32_t* token_ids,
        const float* hidden_in_f32,
        const RemoteTapSlice* remote_taps,
        size_t n_remote_taps,
        const SamplingConfig& sampling,
        uint32_t max_draft_tokens,
        StepOutput& out,
        std::string& err);

    /// FinalizeTurn (op = 7): flush any deferred commit / pending token.
    bool finalize_turn(
        uint32_t expected_pos,
        uint32_t pending_token,
        const float* pending_hidden_f32,
        float* out_hidden_f32,
        uint8_t* out_flushed,
        uint32_t* out_final_pos,
        std::string& err);

    bool reset(bool clear_snaps, std::string& err);
    bool save_state(uint64_t snap_id, const uint8_t prefix_hash[32], uint64_t ram_budget,
                    uint64_t* out_used_bytes, uint8_t* out_saved, std::string& err);
    bool restore_state(uint64_t snap_id, const uint8_t expected_prefix_hash[32],
                       uint32_t* out_pos, uint8_t* out_restored, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::accord
