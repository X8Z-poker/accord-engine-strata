// SPDX-License-Identifier: MIT
#include "auto_pack.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace strata::accord {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kPackAlign = 64;
constexpr uint64_t kGgufAlign = 32;
constexpr const char* kDenseSplitGgufName = "dense_split.gguf";
constexpr uint64_t kDf2pIndexAlign = 4096;
constexpr uint64_t kDf2pTensorAlign = 256;
constexpr uint32_t kDf2pVersion = 1;
constexpr int kMaxPackIndexVersion = 4;
constexpr int kMaxExpertLayoutVersion = 5;

constexpr uint32_t kGgufF32 = 0;
constexpr uint32_t kGgufF16 = 1;
constexpr uint32_t kGgufQ4_0 = 2;
constexpr uint32_t kGgufQ8_0 = 8;
constexpr uint32_t kGgufIQ3_XXS = 18;
constexpr uint32_t kGgufIQ4_XS = 23;
constexpr uint32_t kGgufBF16 = 30;
constexpr uint32_t kGgufNVFP4 = 40;
constexpr uint32_t kGgufQ2_0 = 42;

uint64_t align_up(uint64_t v, uint64_t align) {
    return (v + align - 1) / align * align;
}

uint64_t current_pid() {
#if defined(_WIN32)
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(getpid());
#endif
}

std::string unique_temp_suffix() {
    static std::atomic<uint64_t> counter{0};
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    return ".tmp." + std::to_string(current_pid()) + "." + std::to_string(ns) + "." +
           std::to_string(seq);
}

std::string read_env_var(const char* name) {
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string();
#endif
}

// 128-bit deterministic fingerprint (two independent FNV-1a lanes).
struct Hasher128 {
    uint64_t h0 = 0xcbf29ce484222325ull;
    uint64_t h1 = 0x84222325cbf29ce4ull;

    void feed_bytes(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h0 ^= p[i];
            h0 *= 0x100000001b3ull;
            h1 ^= static_cast<uint64_t>(p[i]) ^ 0x5au;
            h1 *= 0x00000100000001b3ull;
            h1 = (h1 << 13) | (h1 >> 51);
        }
    }

    void feed_u64(uint64_t v) { feed_bytes(&v, sizeof(v)); }

    void feed_str(const std::string& s) {
        feed_u64(static_cast<uint64_t>(s.size()));
        feed_bytes(s.data(), s.size());
    }

    std::string hex() const {
        std::ostringstream oss;
        oss << std::hex << std::setfill('0') << std::setw(16) << h0 << std::setw(16) << h1;
        return oss.str();
    }
};

void feed_gguf_signature(Hasher128& h, const strata::GgufFile& g, const std::string& path_str) {
    h.feed_str(fs::path(path_str).filename().string());
    h.feed_u64(g.file_size());
    h.feed_u64(g.data_start());
    h.feed_u64(g.alignment());
    h.feed_u64(static_cast<uint64_t>(g.tensors().size()));
    if (const auto* arch = g.get("general.architecture")) h.feed_str(arch->s);
    const auto& ts = g.tensors();
    if (!ts.empty()) {
        const size_t idxs[3] = {0, ts.size() / 2, ts.size() - 1};
        for (size_t idx : idxs) {
            const auto& t = ts[idx];
            h.feed_str(t.name);
            h.feed_u64(t.type);
            h.feed_u64(t.offset);
            h.feed_u64(static_cast<uint64_t>(t.shape.size()));
            for (uint64_t d : t.shape) h.feed_u64(d);
        }
    }
}

std::string fingerprint_model(const strata::GgufModel& model,
                              const std::vector<std::string>& shards) {
    Hasher128 h;
    h.feed_str("strata_accord_native_pack_v5");
    h.feed_u64(static_cast<uint64_t>(shards.size()));
    for (size_t i = 0; i < shards.size(); ++i) {
        feed_gguf_signature(h, model.shard(i), shards[i]);
    }
    return h.hex();
}

std::string fingerprint_gguf_file(const strata::GgufFile& g, const std::string& path_str) {
    Hasher128 h;
    h.feed_str("strata_accord_df2p_v1");
    feed_gguf_signature(h, g, path_str);
    return h.hex();
}

bool atomic_replace_file(const fs::path& tmp_path, const fs::path& dst_path, std::string& err) {
#if defined(_WIN32)
    const std::wstring wtmp = tmp_path.wstring();
    const std::wstring wdst = dst_path.wstring();
    if (!MoveFileExW(wtmp.c_str(), wdst.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD code = GetLastError();
        err = "atomic rename failed (" + tmp_path.string() + " -> " + dst_path.string() +
              ", win32 error " + std::to_string(code) + ")";
        return false;
    }
    return true;
#else
    std::error_code ec;
    fs::rename(tmp_path, dst_path, ec);
    if (ec) {
        err = "atomic rename failed (" + tmp_path.string() + " -> " + dst_path.string() + "): " +
              ec.message();
        return false;
    }
    return true;
#endif
}

bool write_text_file(const fs::path& path, const std::string& content, std::string& err) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "cannot create " + path.string();
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    if (!out.good()) {
        err = "write failed for " + path.string();
        return false;
    }
    return true;
}

bool write_zeros(std::ofstream& out, uint64_t count) {
    static const uint8_t kZeros[4096] = {};
    while (count > 0) {
        const uint64_t n = (std::min)(count, static_cast<uint64_t>(sizeof(kZeros)));
        out.write(reinterpret_cast<const char*>(kZeros), static_cast<std::streamsize>(n));
        if (!out.good()) return false;
        count -= n;
    }
    return true;
}

// IEEE round-to-nearest-even float32 -> BF16 (matches iq_pack.py / ggml).
uint16_t bf16_rne_from_f32(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

float f32_from_bf16(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Exact match to ggml quantize_row_q8_0 / tools/dflash2_pack.py:quant_q8_0.
void quant_q8_0_row(const float* src, int64_t cols, uint8_t* dst) {
    const int64_t nb = cols / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = dst + b * 34;
        const uint16_t dh = strata::kernels::f16_from_f32(d);
        std::memcpy(o, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::nearbyint(x[j] * id));
            if (q < -127) q = -127;
            else if (q > 127) q = 127;
            o[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
}

// Exact match to ggml quantize_row_q4_0_ref / tools/dflash2_pack.py:quant_q4_0.
void quant_q4_0_row(const float* src, int64_t cols, uint8_t* dst) {
    const int64_t nb = cols / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        float max_val = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) {
                amax = av;
                max_val = x[j];
            }
        }
        const float d = max_val / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = dst + b * 18;
        const uint16_t dh = strata::kernels::f16_from_f32(d);
        std::memcpy(o, &dh, 2);
        for (int j = 0; j < 16; ++j) {
            int q0 = static_cast<int>(x[j] * id + 8.5f);
            int q1 = static_cast<int>(x[j + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0;
            else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            else if (q1 > 15) q1 = 15;
            o[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

bool dequant_tensor_row_to_f32(uint32_t ggml_type,
                               const uint8_t* row_src,
                               int64_t row_elems,
                               float* dst,
                               std::string& err) {
    if (ggml_type == kGgufF32) {
        std::memcpy(dst, row_src, static_cast<size_t>(row_elems) * 4);
        return true;
    }
    if (ggml_type == kGgufBF16) {
        const auto* h = reinterpret_cast<const uint16_t*>(row_src);
        for (int64_t i = 0; i < row_elems; ++i) dst[i] = f32_from_bf16(h[i]);
        return true;
    }
    if (ggml_type == kGgufF16) {
        const auto* h = reinterpret_cast<const uint16_t*>(row_src);
        for (int64_t i = 0; i < row_elems; ++i) dst[i] = strata::kernels::f32_from_f16(h[i]);
        return true;
    }
    const auto qtype = static_cast<strata::quant::Type>(ggml_type);
    if (!strata::quant::can_dequant(qtype)) {
        err = "cannot dequantize GGUF type " + std::string(strata::gguf_type_name(ggml_type)) +
              " (" + std::to_string(ggml_type) + ")";
        return false;
    }
    if (!strata::quant::dequant_row(qtype, row_src, dst, row_elems)) {
        err = "dequant_row failed for GGUF type " + std::string(strata::gguf_type_name(ggml_type));
        return false;
    }
    return true;
}

bool dequant_tensor_to_f32(const strata::GgufFile& g,
                           const strata::TensorInfo& t,
                           std::vector<float>& out,
                           std::string& err) {
    if (t.shape.empty()) {
        err = t.name + ": empty shape";
        return false;
    }
    int be = 0, bb = 0;
    if (!strata::block_geometry(t.type, be, bb) || t.shape[0] % static_cast<uint64_t>(be) != 0) {
        err = t.name + ": unsupported block geometry for type " + std::to_string(t.type);
        return false;
    }
    const uint64_t elems = t.elements();
    const uint64_t row_elems = t.shape[0];
    const uint64_t n_rows = elems / row_elems;
    const uint64_t row_bytes = (row_elems / static_cast<uint64_t>(be)) * static_cast<uint64_t>(bb);
    const uint8_t* base = g.tensor_data(t);
    out.resize(static_cast<size_t>(elems));
    for (uint64_t r = 0; r < n_rows; ++r) {
        if (!dequant_tensor_row_to_f32(t.type, base + r * row_bytes,
                                       static_cast<int64_t>(row_elems),
                                       out.data() + r * row_elems, err)) {
            err = t.name + ": " + err;
            return false;
        }
    }
    return true;
}

// ---- Native pack helpers (matching terminal/tools/iq_pack.py, weights.cpp, expert_layout.cpp) ----

bool is_float_gguf_type(uint32_t t) {
    return t == kGgufF32 || t == kGgufF16 || t == kGgufBF16;
}

bool is_native_ple_key_type(uint32_t t) {
    return t == kGgufQ2_0 || t == kGgufQ8_0 || t == kGgufIQ3_XXS || t == kGgufIQ4_XS;
}

bool is_routed_expert_tensor(const std::string& name) {
    return name.rfind("blk.", 0) == 0 && name.ends_with("_exps.weight");
}

bool is_not_in_pack(const std::string& name) {
    return name == "per_layer_token_embd.weight";
}

// Strip leading "blk.<digits>." if present.
std::string strip_blk_prefix(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return name;
    size_t i = 4;
    while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) ++i;
    if (i > 4 && i < name.size() && name[i] == '.') return name.substr(i + 1);
    return name;
}

enum class EngineForm { None, BF16, F16, F32 };

// Exact table from terminal/tools/iq_pack.py:FORM.
EngineForm form_of(const std::string& name) {
    const std::string s = strip_blk_prefix(name);
    if (s == "ffn_gate_inp.weight" || s == "ffn_gate_inp_shexp.weight" ||
        s == "hc_attn_down.weight" || s == "hc_attn_up.weight" || s == "hc_attn_inject.weight" ||
        s == "hc_ffn_down.weight" || s == "hc_ffn_up.weight" || s == "hc_ffn_inject.weight" ||
        s == "output_hc_down.weight" || s == "output_hc_up.weight" ||
        s == "indexer.k_proj.weight" || s == "indexer.q_proj.weight" ||
        s == "ssm_alpha.weight" || s == "ssm_beta.weight" ||
        s == "ple_key.weight" || s == "ple_value.weight") {
        return EngineForm::BF16;
    }
    if (s == "ple_conv1d.weight") {
        return EngineForm::F16;
    }
    if (s == "attn_q_norm.weight" || s == "attn_k_norm.weight" ||
        s == "hc_attn_norm.weight" || s == "hc_ffn_norm.weight" ||
        s == "output_hc_norm.weight" || s == "indexer.q_norm.weight" ||
        s == "indexer.k_norm.weight" || s == "ple_norm_conv.weight" ||
        s == "ple_norm_key.weight" || s == "ple_norm_query.weight" ||
        s == "ssm_a" || s == "ssm_conv1d.weight" || s == "ssm_dt.bias" ||
        s == "ssm_norm.weight") {
        return EngineForm::F32;
    }
    return EngineForm::None;
}

int index_kind_for_float(uint32_t gguf_type) {
    if (gguf_type == kGgufBF16) return 4;
    if (gguf_type == kGgufF16) return 5;
    return 2; // F32
}

bool parse_blk_index(const std::string& name, int64_t& out_blk) {
    if (name.rfind("blk.", 0) != 0) return false;
    size_t i = 4;
    if (i >= name.size() || !std::isdigit(static_cast<unsigned char>(name[i]))) return false;
    int64_t val = 0;
    while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) {
        val = val * 10 + (name[i] - '0');
        ++i;
    }
    if (i >= name.size() || name[i] != '.') return false;
    out_blk = val;
    return true;
}

struct ExpertLayerInfo {
    int64_t ordinal = 0;
    int64_t block = 0;
    uint32_t gu_type = 0;
    uint32_t d_type = 0;
    uint64_t offset = 0;
    uint64_t blob_bytes = 0;
    uint64_t gguf_off[3] = {0, 0, 0};
    std::string shard_name[3]; // empty = shard 0
    int64_t n_embd = 0;
    int64_t n_ff = 0;
};

struct ExpertTablePlan {
    int64_t block_base = 0;
    int64_t n_expert = 0;
    uint64_t total_bytes = 0;
    bool has_split_layer = false;
    std::vector<ExpertLayerInfo> layers;
};

// Return the trunk layer count (excluding trailing in-file MTP blocks such as blk.40
// in Qwen4-35B-A3B GGUFs) when the compiled geometry supports in-file MTP layers, or -1
// if all blk.N tensors belong to the trunk.
int64_t compute_trunk_block_limit(const strata::GgufModel& model) {
    if constexpr (strata::core::kCompiledGeometry.n_mtp_layers <= 0) {
        (void) model;
        return -1;
    }
    const strata::GgufFile& meta = model.meta();
    std::string arch = "qwen4exp";
    if (const auto* av = meta.get("general.architecture"); av && !av->s.empty()) {
        arch = av->s;
    }
    const auto* bc_v = meta.get(arch + ".block_count");
    const auto* mtp_v = meta.get(arch + ".nextn_predict_layers");
    if (bc_v && bc_v->is_num() && mtp_v && mtp_v->is_num()) {
        const int64_t bc = static_cast<int64_t>(bc_v->u);
        const int64_t n_mtp = static_cast<int64_t>(mtp_v->u);
        if (n_mtp > 0 && bc > n_mtp) {
            return bc - n_mtp;
        }
    }
    return -1;
}

bool is_in_file_mtp_tensor(const std::string& name, int64_t trunk_limit) {
    if (trunk_limit <= 0) return false;
    int64_t b = -1;
    return parse_blk_index(name, b) && b >= trunk_limit;
}

// ---- Merged SHARD1 tensor splitting (hc_*_down_inject, ssm_beta_alpha, attn_qkv_gate) ----

enum class MergedSplitKind {
    None,
    ControlBf16,
    NativeQkvGate,
};

struct SplitSliceSpec {
    std::string target_name;
    int64_t row_begin = 0;
    int64_t row_end = 0;
};

struct MergedSplitMeta {
    int64_t hc = 0;
    int64_t lr = 0;
    int64_t ssm_state = 0;
    int64_t ssm_group = 0;
    int64_t ssm_inner = 0;
    int64_t qkv_w = 0;
    int64_t gate_w = 0;
    int64_t beta_w = 0;
};

bool read_merged_split_meta(const strata::GgufModel& model,
                            MergedSplitMeta& out,
                            std::string& err) {
    out = MergedSplitMeta{};
    const strata::GgufFile& meta = model.meta();
    std::string arch = "qwen4exp";
    if (const auto* av = meta.get("general.architecture"); av && !av->s.empty()) {
        arch = av->s;
    }
    const std::string p = arch + ".";
    auto read_opt_int = [&](const char* suffix, int64_t fallback, int64_t& dst) -> bool {
        const auto* v = meta.get(p + suffix);
        if (v == nullptr) {
            dst = fallback;
            return true;
        }
        if (!v->is_num() || v->type == strata::MetaType::F32 ||
            v->type == strata::MetaType::F64 || v->type == strata::MetaType::BOOL) {
            err = p + suffix + " is not an integer";
            return false;
        }
        const int64_t val = static_cast<int64_t>(v->u);
        if (val <= 0) {
            err = p + suffix + " must be positive";
            return false;
        }
        dst = val;
        return true;
    };

    const auto& cg = strata::core::kCompiledGeometry;
    if (!read_opt_int("hyper_connection.count", cg.hc, out.hc)) return false;
    if (!read_opt_int("hyper_connection.low_rank", cg.hc_lr, out.lr)) return false;
    if (!read_opt_int("ssm.state_size", cg.ssm_state_size, out.ssm_state)) return false;
    if (!read_opt_int("ssm.group_count", cg.ssm_k_heads, out.ssm_group)) return false;
    if (!read_opt_int("ssm.inner_size", cg.ssm_value_dim, out.ssm_inner)) return false;

    out.qkv_w = 2 * out.ssm_state * out.ssm_group + out.ssm_inner;
    out.gate_w = out.ssm_inner;
    out.beta_w = (out.ssm_state > 0 && (out.ssm_inner % out.ssm_state) == 0)
                     ? (out.ssm_inner / out.ssm_state)
                     : 0;
    return true;
}

bool resolve_merged_tensor_split(const strata::TensorInfo& t,
                                 const MergedSplitMeta& sm,
                                 MergedSplitKind& kind,
                                 std::vector<SplitSliceSpec>& slices,
                                 std::string& err) {
    kind = MergedSplitKind::None;
    slices.clear();

    int64_t blk = -1;
    if (!parse_blk_index(t.name, blk)) return true;
    const std::string suf = strip_blk_prefix(t.name);
    const std::string prefix = "blk." + std::to_string(blk) + ".";

    if (suf == "hc_attn_down_inject.weight" || suf == "hc_ffn_down_inject.weight") {
        if (t.shape.size() != 2) {
            err = t.name + ": expected 2-D merged hyper-connection tensor";
            return false;
        }
        if (sm.hc <= 0 || sm.lr <= 0) {
            err = t.name + ": invalid hyper_connection.{count,low_rank} metadata";
            return false;
        }
        const int64_t expected_rows = sm.lr + sm.hc;
        if (static_cast<int64_t>(t.shape[1]) != expected_rows) {
            err = t.name + ": merged row count " + std::to_string(t.shape[1]) +
                  " != low_rank + count (" + std::to_string(expected_rows) + ")";
            return false;
        }
        const std::string base = (suf == "hc_attn_down_inject.weight") ? "hc_attn_" : "hc_ffn_";
        kind = MergedSplitKind::ControlBf16;
        slices.push_back({prefix + base + "down.weight", 0, sm.lr});
        slices.push_back({prefix + base + "inject.weight", sm.lr, sm.lr + sm.hc});
        return true;
    }
    if (suf == "ssm_beta_alpha.weight") {
        if (t.shape.size() != 2) {
            err = t.name + ": expected 2-D merged ssm_beta_alpha tensor";
            return false;
        }
        if (sm.ssm_state <= 0 || sm.ssm_inner <= 0 || (sm.ssm_inner % sm.ssm_state) != 0 ||
            sm.beta_w <= 0) {
            err = t.name + ": invalid ssm.{state_size,inner_size} metadata";
            return false;
        }
        const int64_t expected_rows = 2 * sm.beta_w;
        if (static_cast<int64_t>(t.shape[1]) != expected_rows) {
            err = t.name + ": merged row count " + std::to_string(t.shape[1]) +
                  " != 2 * (inner_size / state_size) (" + std::to_string(expected_rows) + ")";
            return false;
        }
        kind = MergedSplitKind::ControlBf16;
        slices.push_back({prefix + "ssm_beta.weight", 0, sm.beta_w});
        slices.push_back({prefix + "ssm_alpha.weight", sm.beta_w, 2 * sm.beta_w});
        return true;
    }
    if (suf == "attn_qkv_gate.weight") {
        if (t.shape.size() != 2) {
            err = t.name + ": expected 2-D merged attn_qkv_gate tensor";
            return false;
        }
        if (sm.ssm_state <= 0 || sm.ssm_group <= 0 || sm.ssm_inner <= 0 ||
            sm.qkv_w <= 0 || sm.gate_w <= 0) {
            err = t.name + ": invalid ssm.{state_size,group_count,inner_size} metadata";
            return false;
        }
        const int64_t expected_rows = sm.qkv_w + sm.gate_w;
        if (static_cast<int64_t>(t.shape[1]) != expected_rows) {
            err = t.name + ": merged row count " + std::to_string(t.shape[1]) +
                  " != qkv_w + gate_w (" + std::to_string(expected_rows) + ")";
            return false;
        }
        kind = MergedSplitKind::NativeQkvGate;
        slices.push_back({prefix + "attn_qkv.weight", 0, sm.qkv_w});
        slices.push_back({prefix + "attn_gate.weight", sm.qkv_w, sm.qkv_w + sm.gate_w});
        return true;
    }
    return true;
}

bool model_has_merged_qkv_gate(const strata::GgufModel& model) {
    const int64_t trunk_limit = compute_trunk_block_limit(model);
    for (size_t s = 0; s < model.size(); ++s) {
        for (const auto& t : model.shard(s).tensors()) {
            if (is_in_file_mtp_tensor(t.name, trunk_limit)) continue;
            int64_t blk = -1;
            if (parse_blk_index(t.name, blk) && strip_blk_prefix(t.name) == "attn_qkv_gate.weight") {
                return true;
            }
        }
    }
    return false;
}

bool compute_tensor_row_bytes(const strata::TensorInfo& t, uint64_t& row_bytes, std::string& err) {
    if (t.shape.size() != 2) {
        err = t.name + ": expected 2-D tensor for row slicing";
        return false;
    }
    int be = 0, bb = 0;
    if (!strata::block_geometry(t.type, be, bb) || t.shape[0] % static_cast<uint64_t>(be) != 0) {
        err = t.name + ": unsupported block geometry for type " + std::to_string(t.type);
        return false;
    }
    row_bytes = (t.shape[0] / static_cast<uint64_t>(be)) * static_cast<uint64_t>(bb);
    const uint64_t total_bytes = strata::tensor_payload_bytes(t);
    if (row_bytes == 0 || total_bytes == 0 || row_bytes * t.shape[1] != total_bytes) {
        err = t.name + ": row byte stride disagrees with tensor payload size";
        return false;
    }
    return true;
}

struct DenseSplitTensorPlan {
    std::string name;
    size_t shard_idx = 0;
    const strata::TensorInfo* src_tensor = nullptr;
    uint64_t ne0 = 0;
    uint64_t ne1 = 0;
    uint32_t type = 0;
    uint64_t src_byte_offset = 0;
    uint64_t byte_size = 0;
};

bool gguf_append_meta_value(std::vector<uint8_t>& buf, const strata::MetaValue& mv) {
    auto put = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    };
    auto put_str = [&](const std::string& s) {
        const uint64_t len = static_cast<uint64_t>(s.size());
        put(&len, 8);
        if (len > 0) put(s.data(), s.size());
    };
    switch (mv.type) {
    case strata::MetaType::U8: {
        const uint8_t v = static_cast<uint8_t>(mv.u);
        put(&v, 1);
        return true;
    }
    case strata::MetaType::I8: {
        const int8_t v = static_cast<int8_t>(mv.u);
        put(&v, 1);
        return true;
    }
    case strata::MetaType::U16: {
        const uint16_t v = static_cast<uint16_t>(mv.u);
        put(&v, 2);
        return true;
    }
    case strata::MetaType::I16: {
        const int16_t v = static_cast<int16_t>(mv.u);
        put(&v, 2);
        return true;
    }
    case strata::MetaType::U32: {
        const uint32_t v = static_cast<uint32_t>(mv.u);
        put(&v, 4);
        return true;
    }
    case strata::MetaType::I32: {
        const int32_t v = static_cast<int32_t>(mv.u);
        put(&v, 4);
        return true;
    }
    case strata::MetaType::F32: {
        const float v = static_cast<float>(mv.f);
        put(&v, 4);
        return true;
    }
    case strata::MetaType::BOOL: {
        const uint8_t v = mv.u ? 1u : 0u;
        put(&v, 1);
        return true;
    }
    case strata::MetaType::STRING:
        put_str(mv.s);
        return true;
    case strata::MetaType::U64: {
        const uint64_t v = mv.u;
        put(&v, 8);
        return true;
    }
    case strata::MetaType::I64: {
        const int64_t v = static_cast<int64_t>(mv.u);
        put(&v, 8);
        return true;
    }
    case strata::MetaType::F64: {
        const double v = mv.f;
        put(&v, 8);
        return true;
    }
    case strata::MetaType::ARRAY: {
        if (mv.elem == strata::MetaType::ARRAY || mv.items.size() != mv.count) return false;
        const uint32_t elem_u32 = static_cast<uint32_t>(mv.elem);
        const uint64_t cnt = static_cast<uint64_t>(mv.items.size());
        put(&elem_u32, 4);
        put(&cnt, 8);
        for (const auto& item : mv.items) {
            if (!gguf_append_meta_value(buf, item)) return false;
        }
        return true;
    }
    default:
        return false;
    }
}

bool write_dense_split_gguf(const fs::path& dst_path,
                            const strata::GgufModel& model,
                            const std::vector<DenseSplitTensorPlan>& plans,
                            std::string& err) {
    const strata::GgufFile& meta = model.meta();
    std::string arch;
    if (const auto* av = meta.get("general.architecture"); av && !av->s.empty()) {
        arch = av->s;
    }
    const std::string arch_prefix = arch.empty() ? std::string() : (arch + ".");

    // Collect architecture metadata keys needed by NativeDense::load / strata::check_architecture,
    // explicitly excluding split.* and tokenizer.* keys so dense_split.gguf acts as a standalone
    // companion shard alongside single- or multi-shard original GGUFs.
    std::vector<std::pair<std::string, const strata::MetaValue*>> kvs;
    for (const auto& [k, v] : meta.metadata()) {
        if (k.rfind("split.", 0) == 0 || k.rfind("tokenizer.", 0) == 0) continue;
        const bool keep = (k == "general.architecture") ||
                          (!arch_prefix.empty() && k.rfind(arch_prefix, 0) == 0);
        if (!keep) continue;
        if (v.type == strata::MetaType::ARRAY &&
            (v.elem == strata::MetaType::ARRAY || v.items.size() != v.count)) {
            continue;
        }
        kvs.emplace_back(k, &v);
    }

    std::vector<uint8_t> hdr;
    hdr.reserve(4096 + plans.size() * 96);
    auto put = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        hdr.insert(hdr.end(), b, b + n);
    };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto put_str = [&](const std::string& s) {
        put64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) put(s.data(), s.size());
    };

    put32(0x46554747u); // "GGUF"
    put32(3u);          // GGUF v3
    put64(static_cast<uint64_t>(plans.size()));
    put64(static_cast<uint64_t>(kvs.size()));

    for (const auto& [k, v] : kvs) {
        put_str(k);
        put32(static_cast<uint32_t>(v->type));
        if (!gguf_append_meta_value(hdr, *v)) {
            err = "dense_split.gguf: failed to serialize metadata key " + k;
            return false;
        }
    }

    uint64_t running_off = 0;
    for (const auto& p : plans) {
        put_str(p.name);
        put32(2u);
        put64(p.ne0);
        put64(p.ne1);
        put32(p.type);
        put64(running_off);
        running_off += align_up(p.byte_size, kGgufAlign);
    }

    const uint64_t hdr_pad = (kGgufAlign - (hdr.size() % kGgufAlign)) % kGgufAlign;
    hdr.insert(hdr.end(), static_cast<size_t>(hdr_pad), 0u);

    std::ofstream out(dst_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "cannot create " + dst_path.string();
        return false;
    }
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    if (!out.good()) {
        err = "write failed on header of " + dst_path.string();
        return false;
    }

    constexpr uint64_t kWriteChunk = 16ull << 20;
    for (const auto& p : plans) {
        const uint8_t* src_ptr =
            model.shard(p.shard_idx).tensor_data(*p.src_tensor) + p.src_byte_offset;
        uint64_t rem = p.byte_size;
        uint64_t pos = 0;
        while (rem > 0) {
            const uint64_t n = (std::min)(rem, kWriteChunk);
            out.write(reinterpret_cast<const char*>(src_ptr + pos),
                      static_cast<std::streamsize>(n));
            if (!out.good()) {
                err = "write failed for " + p.name + " in " + dst_path.string();
                return false;
            }
            pos += n;
            rem -= n;
        }
        const uint64_t pad = (kGgufAlign - (p.byte_size % kGgufAlign)) % kGgufAlign;
        if (!write_zeros(out, pad)) {
            err = "write failed on alignment padding for " + p.name + " in " + dst_path.string();
            return false;
        }
    }
    out.flush();
    if (!out.good()) {
        err = "flush failed for " + dst_path.string();
        return false;
    }
    return true;
}

struct ExpectedIndexTensor {
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int64_t ne2 = 0;
    bool must_be_bf16 = false;
};

bool collect_expected_pack_layout(const strata::GgufModel& model,
                                  std::map<std::string, ExpectedIndexTensor>& expected_index,
                                  std::map<std::string, DenseSplitTensorPlan>& expected_split,
                                  std::string& err) {
    expected_index.clear();
    expected_split.clear();

    MergedSplitMeta sm;
    if (!read_merged_split_meta(model, sm, err)) return false;

    const int64_t trunk_limit = compute_trunk_block_limit(model);
    for (size_t s = 0; s < model.size(); ++s) {
        for (const auto& t : model.shard(s).tensors()) {
            if (is_routed_expert_tensor(t.name) || is_not_in_pack(t.name) ||
                is_in_file_mtp_tensor(t.name, trunk_limit)) continue;

            MergedSplitKind split_kind = MergedSplitKind::None;
            std::vector<SplitSliceSpec> slices;
            if (!resolve_merged_tensor_split(t, sm, split_kind, slices, err)) return false;

            if (split_kind == MergedSplitKind::None) {
                ExpectedIndexTensor ei;
                ei.ne0 = t.shape.size() > 0 ? static_cast<int64_t>(t.shape[0]) : 0;
                ei.ne1 = t.shape.size() > 1 ? static_cast<int64_t>(t.shape[1]) : 0;
                ei.ne2 = t.shape.size() > 2 ? static_cast<int64_t>(t.shape[2]) : 0;
                if (!expected_index.emplace(t.name, ei).second) {
                    err = "duplicate expected pack tensor: " + t.name;
                    return false;
                }
                continue;
            }

            if (split_kind == MergedSplitKind::ControlBf16) {
                for (const auto& sl : slices) {
                    ExpectedIndexTensor ei;
                    ei.ne0 = static_cast<int64_t>(t.shape[0]);
                    ei.ne1 = sl.row_end - sl.row_begin;
                    ei.ne2 = 0;
                    ei.must_be_bf16 = true;
                    if (!expected_index.emplace(sl.target_name, ei).second) {
                        err = "duplicate split tensor target: " + sl.target_name;
                        return false;
                    }
                }
                continue;
            }

            // MergedSplitKind::NativeQkvGate
            uint64_t row_bytes = 0;
            if (!compute_tensor_row_bytes(t, row_bytes, err)) return false;
            for (const auto& sl : slices) {
                const int64_t slice_rows = sl.row_end - sl.row_begin;
                ExpectedIndexTensor ei;
                ei.ne0 = static_cast<int64_t>(t.shape[0]);
                ei.ne1 = slice_rows;
                ei.ne2 = 0;
                if (!expected_index.emplace(sl.target_name, ei).second) {
                    err = "duplicate split tensor target: " + sl.target_name;
                    return false;
                }
                DenseSplitTensorPlan sp;
                sp.name = sl.target_name;
                sp.shard_idx = s;
                sp.src_tensor = &t;
                sp.ne0 = t.shape[0];
                sp.ne1 = static_cast<uint64_t>(slice_rows);
                sp.type = t.type;
                sp.src_byte_offset = static_cast<uint64_t>(sl.row_begin) * row_bytes;
                sp.byte_size = static_cast<uint64_t>(slice_rows) * row_bytes;
                expected_split.emplace(sl.target_name, std::move(sp));
            }
        }
    }
    return true;
}

bool validate_dense_split_gguf(const fs::path& split_path,
                               const strata::GgufModel& model,
                               const std::map<std::string, DenseSplitTensorPlan>& expected_split,
                               std::string& err) {
    if (!fs::is_regular_file(split_path)) {
        err = "pack missing companion " + split_path.string();
        return false;
    }
    try {
        strata::GgufFile sg(split_path.string());
        if (sg.get("split.no") != nullptr || sg.get("split.count") != nullptr ||
            sg.get("split.tensors.count") != nullptr) {
            err = "companion dense_split.gguf must not carry split.* metadata";
            return false;
        }
        if (const auto* march = model.meta().get("general.architecture")) {
            const auto* sarch = sg.get("general.architecture");
            if (!sarch || sarch->s != march->s) {
                err = "companion dense_split.gguf general.architecture mismatch";
                return false;
            }
        }
        if (sg.tensors().size() != expected_split.size()) {
            err = "companion dense_split.gguf tensor count mismatch (" +
                  std::to_string(sg.tensors().size()) + " vs " +
                  std::to_string(expected_split.size()) + ")";
            return false;
        }
        const uint64_t payload = sg.file_size() - sg.data_start();
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(sg.tensors().size());
        for (const auto& t : sg.tensors()) {
            const auto it = expected_split.find(t.name);
            if (it == expected_split.end()) {
                err = "companion dense_split.gguf contains unexpected tensor: " + t.name;
                return false;
            }
            const auto& exp = it->second;
            if (t.shape.size() != 2 || t.shape[0] != exp.ne0 || t.shape[1] != exp.ne1 ||
                t.type != exp.type) {
                err = "companion dense_split.gguf shape/type mismatch for " + t.name;
                return false;
            }
            const uint64_t tb = strata::tensor_payload_bytes(t);
            if (tb != exp.byte_size || t.offset % sg.alignment() != 0 ||
                t.offset > payload || tb > payload - t.offset) {
                err = "companion dense_split.gguf bounds/alignment error for " + t.name;
                return false;
            }
            spans.emplace_back(t.offset, tb);

            // Spot-check head and tail bytes against the source shard slice to detect corruption.
            const uint8_t* got_ptr = sg.tensor_data(t);
            const uint8_t* want_ptr =
                model.shard(exp.shard_idx).tensor_data(*exp.src_tensor) + exp.src_byte_offset;
            const size_t head_n = static_cast<size_t>((std::min<uint64_t>)(tb, 64ull));
            if (std::memcmp(got_ptr, want_ptr, head_n) != 0) {
                err = "companion dense_split.gguf data mismatch at start of " + t.name;
                return false;
            }
            if (tb > head_n) {
                const size_t tail_n = static_cast<size_t>((std::min<uint64_t>)(tb - head_n, 64ull));
                if (std::memcmp(got_ptr + (tb - tail_n), want_ptr + (tb - tail_n), tail_n) != 0) {
                    err = "companion dense_split.gguf data mismatch at end of " + t.name;
                    return false;
                }
            }
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i - 1].first + spans[i - 1].second > spans[i].first) {
                err = "companion dense_split.gguf has overlapping tensor payloads";
                return false;
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("companion dense_split.gguf invalid: ") + e.what();
        return false;
    }
}

bool compute_expert_plan(const strata::GgufModel& model,
                         const std::vector<std::string>& shards,
                         ExpertTablePlan& plan,
                         std::string& err) {
    plan = ExpertTablePlan{};
    const int64_t trunk_limit = compute_trunk_block_limit(model);
    std::set<int64_t> blocks;
    for (size_t s = 0; s < model.size(); ++s) {
        for (const auto& t : model.shard(s).tensors()) {
            if (!is_routed_expert_tensor(t.name)) continue;
            int64_t b = -1;
            if (!parse_blk_index(t.name, b)) {
                err = "malformed expert tensor name: " + t.name;
                return false;
            }
            if (trunk_limit > 0 && b >= trunk_limit) continue;
            blocks.insert(b);
        }
    }
    if (blocks.empty()) {
        err = "model has no routed expert tensors (blk.N.ffn_{gate,up,down}_exps.weight)";
        return false;
    }
    plan.block_base = *blocks.begin();
    int64_t expect = plan.block_base;
    for (int64_t b : blocks) {
        if (b != expect) {
            err = "routed expert blocks are not contiguous (gap before blk." +
                  std::to_string(b) + ")";
            return false;
        }
        ++expect;
    }

    // Determine n_expert from routers if present, else from the first gate_exps tensor.
    int64_t n_expert = 0;
    for (int64_t b : blocks) {
        const std::string rname = "blk." + std::to_string(b) + ".ffn_gate_inp.weight";
        const strata::TensorInfo* rt = model.find(rname);
        if (rt != nullptr && rt->shape.size() >= 2) {
            const int64_t ne = static_cast<int64_t>(rt->shape[1]);
            if (n_expert == 0) n_expert = ne;
            else if (n_expert != ne) {
                err = "routers disagree on expert count at blk." + std::to_string(b);
                return false;
            }
        }
    }

    static const char* kRoles[3] = {"gate", "up", "down"};
    uint64_t running_off = 0;
    plan.layers.reserve(blocks.size());

    for (int64_t b : blocks) {
        ExpertLayerInfo info;
        info.ordinal = b - plan.block_base;
        info.block = b;
        uint64_t per[3] = {0, 0, 0};
        uint32_t types[3] = {0, 0, 0};

        for (int r = 0; r < 3; ++r) {
            const std::string tname = "blk." + std::to_string(b) + ".ffn_" + kRoles[r] + "_exps.weight";
            size_t shard_idx = 0;
            const strata::TensorInfo* t = model.find(tname, &shard_idx);
            if (t == nullptr) {
                err = "missing expert tensor " + tname;
                return false;
            }
            if (!model.in_bounds(*t, shard_idx)) {
                err = "truncated or invalid expert tensor " + tname;
                return false;
            }
            if (t->shape.size() != 3 || t->shape[2] == 0) {
                err = tname + ": expected 3-D expert tensor [cols, rows, n_expert]";
                return false;
            }
            if (n_expert == 0) n_expert = static_cast<int64_t>(t->shape[2]);
            if (static_cast<int64_t>(t->shape[2]) != n_expert) {
                err = tname + ": expert count " + std::to_string(t->shape[2]) +
                      " disagrees with " + std::to_string(n_expert);
                return false;
            }
            if (t->type == kGgufNVFP4) {
                err = tname + ": NVFP4 experts require experts.bin with scale tails (use iq_pack.py --experts-bin)";
                return false;
            }
            const uint64_t total_tbytes = strata::tensor_payload_bytes(*t);
            if (total_tbytes == 0 || total_tbytes % static_cast<uint64_t>(n_expert) != 0) {
                err = tname + ": payload byte count is not divisible by n_expert";
                return false;
            }
            per[r] = total_tbytes / static_cast<uint64_t>(n_expert);
            types[r] = t->type;
            info.gguf_off[r] = model.shard(shard_idx).data_start() + t->offset;
            info.shard_name[r] = (shard_idx == 0)
                                     ? std::string()
                                     : fs::path(shards[shard_idx]).filename().string();
            if (r == 0) {
                info.n_embd = static_cast<int64_t>(t->shape[0]);
                info.n_ff = static_cast<int64_t>(t->shape[1]);
            }
        }
        if (types[0] != types[1] || per[0] != per[1]) {
            err = "blk." + std::to_string(b) + ": gate and up expert tensors differ in type or size";
            return false;
        }
        info.gu_type = types[0];
        info.d_type = types[2];
        info.offset = running_off;
        info.blob_bytes = per[0] + per[1] + per[2];
        if (!(info.shard_name[0] == info.shard_name[1] && info.shard_name[1] == info.shard_name[2])) {
            plan.has_split_layer = true;
        }
        running_off += info.blob_bytes * static_cast<uint64_t>(n_expert);
        plan.layers.push_back(std::move(info));
    }

    plan.n_expert = n_expert;
    plan.total_bytes = running_off;
    return true;
}

// Build prism.hadamard v1 text (matching hadamard.cpp / iq_pack.py), or empty string if absent.
// Returns false on unsupported/malformed prism.hadamard metadata.
bool build_hadamard_text(const strata::GgufFile& meta_shard,
                         const ExpertTablePlan& plan,
                         std::string& out_text,
                         std::string& err) {
    out_text.clear();
    const auto* ver = meta_shard.get("prism.hadamard.version");
    if (ver == nullptr) return true;
    if (!ver->is_num() || ver->u != 1) {
        err = "unsupported prism.hadamard.version";
        return false;
    }
    const auto* blk_v = meta_shard.get("prism.hadamard.block_size");
    const int64_t block = (blk_v && blk_v->is_num()) ? static_cast<int64_t>(blk_v->u) : 0;
    if (block <= 1 || (block & (block - 1)) != 0) {
        err = "invalid prism.hadamard.block_size";
        return false;
    }
    const auto* tr = meta_shard.get("prism.hadamard.transform");
    if (!tr || tr->s != "normalized-sylvester-walsh-hadamard") {
        err = "unsupported prism.hadamard.transform";
        return false;
    }
    const auto* ax = meta_shard.get("prism.hadamard.axis");
    if (!ax || ax->s != "input-last-dimension") {
        err = "unsupported prism.hadamard.axis";
        return false;
    }
    const auto* sm = meta_shard.get("prism.hadamard.sign_mode");
    if (!sm || (sm->s != "identity" && sm->s != "explicit")) {
        err = "unsupported prism.hadamard.sign_mode";
        return false;
    }
    if (const auto* inv = meta_shard.get("prism.hadamard.inverse_weight_names");
        inv != nullptr && inv->count > 0) {
        err = "prism.hadamard.inverse_weight_names is not supported by this engine";
        return false;
    }
    const auto* wn = meta_shard.get("prism.hadamard.weight_names");
    if (!wn || wn->type != strata::MetaType::ARRAY || wn->count == 0) {
        err = "prism.hadamard.weight_names is empty";
        return false;
    }
    // Note: strata::GgufFile truncates string arrays > 64 items when parsing; refuse cleanly if truncated.
    if (wn->items.size() != wn->count) {
        err = "prism.hadamard.weight_names exceeds header preview limit; pack with tools/iq_pack.py";
        return false;
    }
    const size_t n_layers = plan.layers.size();
    std::vector<uint8_t> roles(n_layers, 0);
    for (const auto& item : wn->items) {
        int64_t b = -1;
        if (!parse_blk_index(item.s, b) || b < plan.block_base ||
            static_cast<size_t>(b - plan.block_base) >= n_layers) {
            err = "prism.hadamard folds unsupported tensor: " + item.s;
            return false;
        }
        const size_t l = static_cast<size_t>(b - plan.block_base);
        const std::string suf = strip_blk_prefix(item.s);
        uint8_t bit = 0;
        if (suf == "ffn_gate_exps.weight") bit = 1;
        else if (suf == "ffn_up_exps.weight") bit = 2;
        else if (suf == "ffn_down_exps.weight") bit = 4;
        else {
            err = "prism.hadamard folds non-expert tensor: " + item.s;
            return false;
        }
        if (roles[l] & bit) {
            err = "duplicate prism.hadamard weight: " + item.s;
            return false;
        }
        roles[l] |= bit;
    }
    std::set<int64_t> widths;
    for (size_t l = 0; l < n_layers; ++l) {
        const uint8_t r = roles[l];
        if (((r & 1u) != 0) != ((r & 2u) != 0)) {
            err = "prism.hadamard folds only one of gate/up at layer " + std::to_string(l);
            return false;
        }
        if ((r & 3u) && plan.layers[l].gu_type == kGgufQ2_0) {
            err = "prism.hadamard folds Q2_0 gate/up expert at layer " + std::to_string(l);
            return false;
        }
        if ((r & 4u) && plan.layers[l].d_type == kGgufQ2_0) {
            err = "prism.hadamard folds Q2_0 down expert at layer " + std::to_string(l);
            return false;
        }
        if (r & 3u) widths.insert(plan.layers[l].n_embd);
        if (r & 4u) widths.insert(plan.layers[l].n_ff);
    }
    for (int64_t w : widths) {
        if (w % block != 0) {
            err = "prism.hadamard block does not divide expert width " + std::to_string(w);
            return false;
        }
    }

    std::ostringstream oss;
    oss << "# strata hadamard v1: prism.hadamard (normalized-sylvester-walsh-hadamard, "
           "input-last-dimension, sign_mode " << sm->s << "), written by accord auto_pack\n";
    oss << "block " << block << "\n";
    if (sm->s == "explicit") {
        const auto* sw = meta_shard.get("prism.hadamard.sign_widths");
        const auto* sv = meta_shard.get("prism.hadamard.sign_values");
        if (!sw || !sv || sw->items.size() != sw->count || sv->items.size() != sv->count) {
            err = "prism.hadamard explicit sign arrays exceed header preview or are missing; pack with tools/iq_pack.py";
            return false;
        }
        std::map<int64_t, std::vector<int>> table;
        size_t at = 0;
        for (const auto& wv : sw->items) {
            const int64_t w = static_cast<int64_t>(wv.u);
            if (w <= 0 || w % block != 0 || table.count(w) || at + static_cast<size_t>(w) > sv->items.size()) {
                err = "prism.hadamard sign_widths / sign_values inconsistent";
                return false;
            }
            std::vector<int> vec(static_cast<size_t>(w));
            for (int64_t i = 0; i < w; ++i) {
                const int64_t s = static_cast<int64_t>(sv->items[at + static_cast<size_t>(i)].u);
                if (s != 1 && s != -1) {
                    err = "prism.hadamard sign values must be +1/-1";
                    return false;
                }
                vec[static_cast<size_t>(i)] = static_cast<int>(s);
            }
            table.emplace(w, std::move(vec));
            at += static_cast<size_t>(w);
        }
        if (at != sv->items.size()) {
            err = "prism.hadamard sign_values length mismatch";
            return false;
        }
        for (int64_t w : widths) {
            if (!table.count(w)) {
                err = "prism.hadamard missing sign vector for width " + std::to_string(w);
                return false;
            }
        }
        for (const auto& [w, vec] : table) {
            oss << "signs " << w;
            for (int v : vec) oss << ' ' << v;
            oss << '\n';
        }
    }
    for (size_t l = 0; l < n_layers; ++l) {
        if (roles[l] != 0) {
            oss << "layer " << plan.layers[l].block << ' ' << (roles[l] & 1u) << ' ' << ((roles[l] >> 1) & 1u) << ' '
                << ((roles[l] >> 2) & 1u) << '\n';
        }
    }
    out_text = oss.str();
    return true;
}

std::string format_native_experts_text(const ExpertTablePlan& plan,
                                       const std::string& shard1_name,
                                       bool has_hadamard) {
    const int version = has_hadamard ? 5 : (plan.has_split_layer ? 4 : 3);
    std::ostringstream oss;
    oss << "# strata native experts v" << version
        << ": layer gu_type d_type offset blob_bytes gate_off up_off down_off "
        << (plan.has_split_layer ? "[shard | gate,up,down]" : "[shard]")
        << " (n_expert " << plan.n_expert << ", total " << plan.total_bytes
        << "; absolute offsets in " << shard1_name << ", or in the named shard beside it"
        << (plan.has_split_layer ? " - per role where the column is gate,up,down" : "")
        << ")";
    if (has_hadamard) oss << " - v5: Hadamard-folded experts, see hadamard.txt";
    oss << '\n';

    for (const auto& l : plan.layers) {
        oss << l.block << ' ' << l.gu_type << ' ' << l.d_type << ' ' << l.offset << ' '
            << l.blob_bytes << ' ' << l.gguf_off[0] << ' ' << l.gguf_off[1] << ' ' << l.gguf_off[2];
        const bool same = (l.shard_name[0] == l.shard_name[1] && l.shard_name[1] == l.shard_name[2]);
        if (same) {
            if (!l.shard_name[0].empty()) oss << ' ' << l.shard_name[0];
        } else {
            oss << ' ' << l.shard_name[0] << ',' << l.shard_name[1] << ',' << l.shard_name[2];
        }
        oss << '\n';
    }
    return oss.str();
}

bool validate_pack_matches_loaded_model(const fs::path& pack_dir,
                                        const strata::GgufModel& model,
                                        const std::vector<std::string>& shards,
                                        std::string& err) {
    const fs::path idx_path = pack_dir / "index.txt";
    const fs::path exp_path = pack_dir / "native_experts.txt";
    if (!fs::is_regular_file(idx_path)) {
        err = "pack missing index.txt: " + idx_path.string();
        return false;
    }
    if (!fs::is_regular_file(exp_path)) {
        err = "pack missing native_experts.txt: " + exp_path.string();
        return false;
    }

    std::map<std::string, ExpectedIndexTensor> expected_index;
    std::map<std::string, DenseSplitTensorPlan> expected_split;
    if (!collect_expected_pack_layout(model, expected_index, expected_split, err)) return false;

    // 1. Validate index.txt (accept both v3 and v4).
    {
        std::ifstream in(idx_path);
        if (!in) {
            err = "cannot open " + idx_path.string();
            return false;
        }
        int version = 3;
        uint64_t pool = 0;
        int header_tensors = -1;
        int row_count = 0;
        std::map<int, uint64_t> max_file_end;
        std::set<std::string> indexed_names;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '#') {
                static const char vtag[] = "# strata pack index v";
                if (line.compare(0, sizeof(vtag) - 1, vtag) == 0) {
                    const int v = std::atoi(line.c_str() + sizeof(vtag) - 1);
                    if (v < 3 || v > kMaxPackIndexVersion) {
                        err = "unsupported index.txt version v" + std::to_string(v);
                        return false;
                    }
                    version = v;
                }
                static const char atag[] = "# align ";
                if (line.compare(0, sizeof(atag) - 1, atag) == 0) {
                    std::istringstream hs(line.substr(2));
                    std::string k1, k2, k3;
                    int a = 0, t = 0;
                    uint64_t p = 0;
                    if ((hs >> k1 >> a >> k2 >> p >> k3 >> t) && k1 == "align" && k2 == "pool" &&
                        k3 == "tensors") {
                        pool = p;
                        header_tensors = t;
                    }
                }
                continue;
            }
            std::istringstream ss(line);
            std::string name;
            int file = 0, kind = 0;
            uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
            int64_t ne0 = 0, ne1 = 0, ne2 = 0;
            int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
            uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
            int scales_fp16 = 0, act_kind = 0;
            bool parsed = false;
            if (version >= 4) {
                parsed = static_cast<bool>(
                    ss >> name >> file >> kind >> src_off >> src_bytes >> dst_off >> dst_bytes >>
                    ne0 >> ne1 >> ne2 >> code_bits >> code_bias >> group_elems >> codebook >>
                    has_offset >> codes_bytes >> scales_bytes >> offset_bytes >> scales_fp16 >>
                    act_kind);
            } else {
                parsed = static_cast<bool>(
                    ss >> name >> file >> kind >> src_off >> src_bytes >> dst_off >> dst_bytes >>
                    ne0 >> ne1 >> code_bits >> code_bias >> group_elems >> codebook >>
                    has_offset >> codes_bytes >> scales_bytes >> offset_bytes >> scales_fp16 >>
                    act_kind);
            }
            std::string extra;
            if (!parsed || (ss >> extra)) {
                err = "malformed row in " + idx_path.string();
                return false;
            }
            if (!indexed_names.insert(name).second) {
                err = "duplicate tensor in index.txt: " + name;
                return false;
            }
            const auto exp_it = expected_index.find(name);
            if (exp_it == expected_index.end()) {
                err = "index.txt tensor absent from model: " + name;
                return false;
            }
            const ExpectedIndexTensor& exp = exp_it->second;
            if (ne0 != exp.ne0 || ne1 != exp.ne1 || ne2 != exp.ne2) {
                err = "index.txt shape mismatch for " + name;
                return false;
            }
            if (exp.must_be_bf16) {
                const uint64_t expect_bytes =
                    static_cast<uint64_t>(exp.ne0) * static_cast<uint64_t>(exp.ne1) * 2ull;
                if (kind != 4 || code_bits != 0 || src_bytes != expect_bytes ||
                    dst_bytes != expect_bytes) {
                    err = "index.txt split control tensor must be BF16 (kind 4): " + name;
                    return false;
                }
            }
            if (src_bytes > 0) {
                if (src_off > (std::numeric_limits<uint64_t>::max)() - src_bytes) {
                    err = "index.txt offset overflow for " + name;
                    return false;
                }
                const uint64_t end = src_off + src_bytes;
                auto& cur = max_file_end[file];
                if (end > cur) cur = end;
            }
            ++row_count;
        }
        if (pool == 0 || row_count == 0 || (header_tensors >= 0 && header_tensors != row_count)) {
            err = "index.txt missing header or tensor count mismatch";
            return false;
        }
        // Ensure all expected non-expert, non-PLE, trunk tensors (including split targets) are covered.
        for (const auto& [ename, _] : expected_index) {
            if (!indexed_names.count(ename)) {
                err = "index.txt missing model tensor: " + ename;
                return false;
            }
        }
        static const char* kFiles[4] = {"dense.bin", "embd.bin", "experts.bin", "extra.bin"};
        for (const auto& [fid, req_bytes] : max_file_end) {
            if (fid < 0 || fid > 3) {
                err = "index.txt references unknown file id " + std::to_string(fid);
                return false;
            }
            const fs::path fp = pack_dir / kFiles[fid];
            std::error_code ec;
            const uint64_t fsz = fs::file_size(fp, ec);
            if (ec || fsz < req_bytes) {
                err = std::string(kFiles[fid]) + " missing or truncated in " + pack_dir.string();
                return false;
            }
        }
    }

    if (!expected_split.empty()) {
        if (!validate_dense_split_gguf(pack_dir / kDenseSplitGgufName, model, expected_split, err)) {
            return false;
        }
    }

    // 2. Validate native_experts.txt against the model's exact expert shards & offsets.
    ExpertTablePlan plan;
    if (!compute_expert_plan(model, shards, plan, err)) return false;

    const bool model_has_hadamard = model.meta().get("prism.hadamard.version") != nullptr;
    {
        std::ifstream in(exp_path);
        if (!in) {
            err = "cannot open " + exp_path.string();
            return false;
        }
        int version = 0;
        int64_t hdr_n_expert = plan.n_expert;
        std::vector<bool> seen(plan.layers.size(), false);
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '#') {
                static const char tag[] = "# strata native experts v";
                if (line.compare(0, sizeof(tag) - 1, tag) == 0) {
                    version = std::atoi(line.c_str() + sizeof(tag) - 1);
                    if (version > kMaxExpertLayoutVersion) {
                        err = "unsupported native_experts.txt version v" + std::to_string(version);
                        return false;
                    }
                }
                const size_t at = line.find("(n_expert ");
                if (at != std::string::npos) {
                    hdr_n_expert = std::atoll(line.c_str() + at + 10);
                }
                continue;
            }
            std::istringstream ss(line);
            int64_t l = -1;
            uint32_t gt = 0, dt = 0;
            uint64_t off = 0, blob = 0, go = 0, uo = 0, dox = 0;
            if (!(ss >> l >> gt >> dt >> off >> blob >> go >> uo >> dox)) {
                err = "native_experts.txt missing GGUF offsets or malformed line: " + line;
                return false;
            }
            const int64_t idx = l - plan.block_base;
            if (idx < 0 || static_cast<size_t>(idx) >= plan.layers.size() || seen[static_cast<size_t>(idx)]) {
                err = "native_experts.txt invalid or duplicate layer " + std::to_string(l);
                return false;
            }
            std::string col;
            std::string parsed_shards[3];
            if (ss >> col) {
                std::string extra;
                if (ss >> extra) {
                    err = "native_experts.txt trailing tokens at layer " + std::to_string(l);
                    return false;
                }
                std::vector<std::string> parts;
                for (size_t from = 0;;) {
                    const size_t comma = col.find(',', from);
                    parts.push_back(col.substr(from, comma == std::string::npos ? comma : comma - from));
                    if (comma == std::string::npos) break;
                    from = comma + 1;
                }
                if (parts.size() == 1) {
                    parsed_shards[0] = parsed_shards[1] = parsed_shards[2] = parts[0];
                } else if (parts.size() == 3) {
                    parsed_shards[0] = parts[0];
                    parsed_shards[1] = parts[1];
                    parsed_shards[2] = parts[2];
                } else {
                    err = "native_experts.txt malformed shard column at layer " + std::to_string(l);
                    return false;
                }
            }
            const auto& want = plan.layers[static_cast<size_t>(idx)];
            if (gt != want.gu_type || dt != want.d_type || off != want.offset ||
                blob != want.blob_bytes || go != want.gguf_off[0] || uo != want.gguf_off[1] ||
                dox != want.gguf_off[2] || parsed_shards[0] != want.shard_name[0] ||
                parsed_shards[1] != want.shard_name[1] || parsed_shards[2] != want.shard_name[2]) {
                err = "native_experts.txt layer " + std::to_string(l) +
                      " does not match model GGUF shards/offsets";
                return false;
            }
            seen[static_cast<size_t>(idx)] = true;
        }
        if (hdr_n_expert != plan.n_expert) {
            err = "native_experts.txt n_expert mismatch";
            return false;
        }
        for (size_t i = 0; i < seen.size(); ++i) {
            if (!seen[i]) {
                err = "native_experts.txt missing layer " + std::to_string(plan.block_base + static_cast<int64_t>(i));
                return false;
            }
        }
        const bool has_had_file = fs::is_regular_file(pack_dir / "hadamard.txt");
        if (model_has_hadamard && (version < 5 || !has_had_file)) {
            err = "model has prism.hadamard metadata but pack lacks v5 hadamard.txt";
            return false;
        }
        if (!model_has_hadamard && (version >= 5 || has_had_file)) {
            err = "pack has hadamard.txt/v5 but model has no prism.hadamard metadata";
            return false;
        }
    }

    return true;
}

bool build_native_pack(const strata::GgufModel& model,
                       const std::vector<std::string>& shards,
                       const fs::path& target_dir,
                       std::string& err) {
    ExpertTablePlan plan;
    if (!compute_expert_plan(model, shards, plan, err)) return false;

    std::string hadamard_text;
    if (!build_hadamard_text(model.meta(), plan, hadamard_text, err)) return false;
    const bool has_hadamard = !hadamard_text.empty();

    std::error_code ec;
    fs::create_directories(target_dir.parent_path(), ec);
    if (ec) {
        err = "cannot create cache directory " + target_dir.parent_path().string() + ": " +
              ec.message();
        return false;
    }

    const fs::path tmp_dir = target_dir.parent_path() /
                             (target_dir.filename().string() + unique_temp_suffix());
    fs::create_directories(tmp_dir, ec);
    if (ec) {
        err = "cannot create temp pack directory " + tmp_dir.string() + ": " + ec.message();
        return false;
    }

    struct TempCleanup {
        fs::path dir;
        bool active = true;
        ~TempCleanup() {
            if (active) {
                std::error_code ignored;
                fs::remove_all(dir, ignored);
            }
        }
    } cleanup{tmp_dir, true};

    // Write dense.bin (ONLY small non-native/control tensors; zero routed experts, zero PLE table).
    struct IndexEntry {
        std::string name;
        int kind = 0;
        uint64_t src_off = 0;
        uint64_t src_bytes = 0;
        uint64_t dst_off = 0;
        uint64_t dst_bytes = 0;
        int64_t ne0 = 0;
        int64_t ne1 = 0;
        int64_t ne2 = 0;
        int code_bits = 0;
        int group_elems = 1;
    };

    MergedSplitMeta split_meta;
    if (!read_merged_split_meta(model, split_meta, err)) return false;

    std::vector<IndexEntry> entries;
    std::set<std::string> emitted_names;
    std::vector<DenseSplitTensorPlan> split_gguf_plans;
    uint64_t file_at = 0;
    uint64_t pool_at = 0;

    {
        std::ofstream dense_out(tmp_dir / "dense.bin", std::ios::binary | std::ios::trunc);
        if (!dense_out) {
            err = "cannot create " + (tmp_dir / "dense.bin").string();
            return false;
        }

        auto append_dense_blob = [&](const std::string& name, int kind, const uint8_t* ptr,
                                     uint64_t src_bytes, uint64_t dst_bytes,
                                     int64_t ne0, int64_t ne1, int64_t ne2) -> bool {
            dense_out.write(reinterpret_cast<const char*>(ptr),
                            static_cast<std::streamsize>(src_bytes));
            const uint64_t pad = (kPackAlign - (src_bytes % kPackAlign)) % kPackAlign;
            if (!write_zeros(dense_out, pad)) {
                err = "write failed for dense.bin at tensor " + name;
                return false;
            }
            IndexEntry e;
            e.name = name;
            e.kind = kind;
            e.src_off = file_at;
            e.src_bytes = src_bytes;
            e.dst_off = pool_at;
            e.dst_bytes = dst_bytes;
            e.ne0 = ne0;
            e.ne1 = ne1;
            e.ne2 = ne2;
            e.code_bits = 0;
            e.group_elems = 1;
            entries.push_back(std::move(e));
            file_at += src_bytes + pad;
            pool_at += align_up(dst_bytes, kPackAlign);
            return true;
        };

        auto append_native_shape_only = [&](const std::string& name,
                                            int64_t ne0, int64_t ne1, int64_t ne2) {
            IndexEntry e;
            e.name = name;
            e.kind = 0;
            e.src_off = 0;
            e.src_bytes = 0;
            e.dst_off = pool_at;
            e.dst_bytes = 0;
            e.ne0 = ne0;
            e.ne1 = ne1;
            e.ne2 = ne2;
            e.code_bits = 8;
            e.group_elems = 32;
            entries.push_back(std::move(e));
        };

        const int64_t trunk_limit = compute_trunk_block_limit(model);
        for (size_t s = 0; s < model.size(); ++s) {
            const strata::GgufFile& g = model.shard(s);
            for (const auto& t : g.tensors()) {
                if (is_routed_expert_tensor(t.name) || is_not_in_pack(t.name) ||
                    is_in_file_mtp_tensor(t.name, trunk_limit)) continue;
                if (t.name.find_first_of(" \t\r\n") != std::string::npos) {
                    err = "tensor name contains whitespace: " + t.name;
                    return false;
                }
                if (t.shape.empty() || t.shape.size() > 3) {
                    err = t.name + ": expected 1-D to 3-D tensor for pack index";
                    return false;
                }
                if (!model.in_bounds(t, s)) {
                    err = t.name + ": tensor payload runs past end of shard " + shards[s];
                    return false;
                }

                const int64_t ne0 = static_cast<int64_t>(t.shape[0]);
                const int64_t ne1 = t.shape.size() > 1 ? static_cast<int64_t>(t.shape[1]) : 0;
                const int64_t ne2 = t.shape.size() > 2 ? static_cast<int64_t>(t.shape[2]) : 0;

                // Handle llama.cpp / SHARD1 merged tensors (hc_*_down_inject, ssm_beta_alpha, attn_qkv_gate).
                MergedSplitKind split_kind = MergedSplitKind::None;
                std::vector<SplitSliceSpec> slices;
                if (!resolve_merged_tensor_split(t, split_meta, split_kind, slices, err)) return false;

                if (split_kind == MergedSplitKind::ControlBf16) {
                    std::vector<float> vals;
                    if (!dequant_tensor_to_f32(g, t, vals, err)) return false;
                    for (float v : vals) {
                        if (!std::isfinite(v)) {
                            err = t.name + ": non-finite weight cannot split to BF16";
                            return false;
                        }
                    }
                    std::vector<uint8_t> bf16_buf;
                    for (const auto& sl : slices) {
                        if (!emitted_names.insert(sl.target_name).second) {
                            err = "duplicate emitted tensor name: " + sl.target_name;
                            return false;
                        }
                        const int64_t slice_rows = sl.row_end - sl.row_begin;
                        const uint64_t slice_elems =
                            static_cast<uint64_t>(ne0) * static_cast<uint64_t>(slice_rows);
                        const uint64_t elem_off =
                            static_cast<uint64_t>(sl.row_begin) * static_cast<uint64_t>(ne0);
                        bf16_buf.resize(static_cast<size_t>(slice_elems) * 2u);
                        auto* out16 = reinterpret_cast<uint16_t*>(bf16_buf.data());
                        for (uint64_t i = 0; i < slice_elems; ++i) {
                            out16[i] = bf16_rne_from_f32(vals[static_cast<size_t>(elem_off + i)]);
                        }
                        if (!append_dense_blob(sl.target_name, 4, bf16_buf.data(),
                                               bf16_buf.size(), bf16_buf.size(),
                                               ne0, slice_rows, 0)) {
                            return false;
                        }
                    }
                    continue;
                }

                if (split_kind == MergedSplitKind::NativeQkvGate) {
                    uint64_t row_bytes = 0;
                    if (!compute_tensor_row_bytes(t, row_bytes, err)) return false;
                    const bool is_flt = is_float_gguf_type(t.type);
                    const uint8_t* base_ptr = g.tensor_data(t);
                    for (const auto& sl : slices) {
                        if (!emitted_names.insert(sl.target_name).second) {
                            err = "duplicate emitted tensor name: " + sl.target_name;
                            return false;
                        }
                        const int64_t slice_rows = sl.row_end - sl.row_begin;
                        const uint64_t slice_off = static_cast<uint64_t>(sl.row_begin) * row_bytes;
                        const uint64_t slice_bytes = static_cast<uint64_t>(slice_rows) * row_bytes;

                        DenseSplitTensorPlan sp;
                        sp.name = sl.target_name;
                        sp.shard_idx = s;
                        sp.src_tensor = &t;
                        sp.ne0 = t.shape[0];
                        sp.ne1 = static_cast<uint64_t>(slice_rows);
                        sp.type = t.type;
                        sp.src_byte_offset = slice_off;
                        sp.byte_size = slice_bytes;
                        split_gguf_plans.push_back(std::move(sp));

                        if (!is_flt) {
                            append_native_shape_only(sl.target_name, ne0, slice_rows, 0);
                        } else {
                            const int fkind = index_kind_for_float(t.type);
                            if (!append_dense_blob(sl.target_name, fkind, base_ptr + slice_off,
                                                   slice_bytes, slice_bytes,
                                                   ne0, slice_rows, 0)) {
                                return false;
                            }
                        }
                    }
                    continue;
                }

                if (!emitted_names.insert(t.name).second) {
                    err = "duplicate emitted tensor name: " + t.name;
                    return false;
                }

                const EngineForm form = form_of(t.name);
                const bool is_flt = is_float_gguf_type(t.type);
                const bool is_native = !is_flt &&
                                       (form == EngineForm::None ||
                                        (t.name == "blk.1.ple_key.weight" && is_native_ple_key_type(t.type)));

                if (is_native) {
                    // Shape-only native row: WeightTable::index_shape_only marks code_bits != 0 && dst_bytes == 0.
                    append_native_shape_only(t.name, ne0, ne1, ne2);
                    continue;
                }

                // Materialize small control/float tensor into dense.bin in the exact form the engine reads.
                const uint64_t raw_bytes = strata::tensor_payload_bytes(t);
                const uint8_t* raw_ptr = g.tensor_data(t);
                const uint64_t elems = t.elements();

                int kind = 0;
                uint64_t src_bytes = 0;
                uint64_t dst_bytes = 0;
                std::vector<uint8_t> conv_buf;
                const uint8_t* write_ptr = nullptr;

                const bool passthrough =
                    (form == EngineForm::None && is_flt) ||
                    (form == EngineForm::BF16 && t.type == kGgufBF16) ||
                    (form == EngineForm::F16 && t.type == kGgufF16) ||
                    (form == EngineForm::F32 && t.type == kGgufF32);

                if (passthrough) {
                    kind = index_kind_for_float(t.type);
                    src_bytes = raw_bytes;
                    dst_bytes = raw_bytes;
                    write_ptr = raw_ptr;
                } else if (form == EngineForm::F16 && t.type == kGgufF32) {
                    // Exact match to iq_pack.py:263-267: store F32 bytes as kind 3 (F16InF32),
                    // loader narrows to F16 via f16_from_f32 (4 B/elem in, 2 B/elem out).
                    const auto* fp = reinterpret_cast<const float*>(raw_ptr);
                    for (uint64_t i = 0; i < elems; ++i) {
                        if (!std::isfinite(fp[i])) {
                            err = t.name + ": non-finite F32 weight cannot be narrowed to F16";
                            return false;
                        }
                        const uint16_t h = strata::kernels::f16_from_f32(fp[i]);
                        if ((h & 0x7C00u) == 0x7C00u) {
                            err = t.name + ": F32 weight overflows F16 range";
                            return false;
                        }
                    }
                    kind = 3;
                    src_bytes = raw_bytes;
                    dst_bytes = elems * 2;
                    write_ptr = raw_ptr;
                } else {
                    std::vector<float> vals;
                    if (!dequant_tensor_to_f32(g, t, vals, err)) return false;
                    if (form == EngineForm::BF16) {
                        conv_buf.resize(static_cast<size_t>(elems) * 2);
                        auto* out16 = reinterpret_cast<uint16_t*>(conv_buf.data());
                        for (uint64_t i = 0; i < elems; ++i) {
                            if (!std::isfinite(vals[static_cast<size_t>(i)])) {
                                err = t.name + ": non-finite weight cannot convert to BF16";
                                return false;
                            }
                            out16[i] = bf16_rne_from_f32(vals[static_cast<size_t>(i)]);
                        }
                        kind = 4;
                        src_bytes = conv_buf.size();
                        dst_bytes = conv_buf.size();
                        write_ptr = conv_buf.data();
                    } else if (form == EngineForm::F16) {
                        conv_buf.resize(static_cast<size_t>(elems) * 2);
                        auto* out16 = reinterpret_cast<uint16_t*>(conv_buf.data());
                        for (uint64_t i = 0; i < elems; ++i) {
                            if (!std::isfinite(vals[static_cast<size_t>(i)])) {
                                err = t.name + ": non-finite weight cannot convert to F16";
                                return false;
                            }
                            const uint16_t h = strata::kernels::f16_from_f32(vals[static_cast<size_t>(i)]);
                            if ((h & 0x7C00u) == 0x7C00u) {
                                err = t.name + ": weight overflows F16 range";
                                return false;
                            }
                            out16[i] = h;
                        }
                        kind = 5;
                        src_bytes = conv_buf.size();
                        dst_bytes = conv_buf.size();
                        write_ptr = conv_buf.data();
                    } else {
                        // EngineForm::F32
                        conv_buf.resize(static_cast<size_t>(elems) * 4);
                        std::memcpy(conv_buf.data(), vals.data(), conv_buf.size());
                        kind = 2;
                        src_bytes = conv_buf.size();
                        dst_bytes = conv_buf.size();
                        write_ptr = conv_buf.data();
                    }
                }

                if (!append_dense_blob(t.name, kind, write_ptr, src_bytes, dst_bytes,
                                       ne0, ne1, ne2)) {
                    return false;
                }
            }
        }
        dense_out.flush();
        if (!dense_out.good()) {
            err = "failed to flush dense.bin";
            return false;
        }
    }

    if (pool_at == 0 || entries.empty()) {
        err = "model has no dense/control tensors for pack dense.bin";
        return false;
    }

    // Write index.txt (v4, 20 columns, matching WeightTable::load kPackIndexVersion == 4).
    const std::string shard1_name = fs::path(shards[0]).filename().string();
    {
        std::ostringstream idx;
        idx << "# strata pack index v4 -- generated by accord auto_pack (native experts) from "
            << shard1_name << "\n";
        idx << "# align " << kPackAlign << " pool " << pool_at << " tensors " << entries.size()
            << "\n";
        for (const auto& e : entries) {
            idx << e.name << " 0 " << e.kind << ' ' << e.src_off << ' ' << e.src_bytes << ' '
                << e.dst_off << ' ' << e.dst_bytes << ' ' << e.ne0 << ' ' << e.ne1 << ' ' << e.ne2
                << ' ' << e.code_bits << " 0 " << e.group_elems << " 0 0 0 0 0 0 0\n";
        }
        if (!write_text_file(tmp_dir / "index.txt", idx.str(), err)) return false;
    }

    if (has_hadamard) {
        if (!write_text_file(tmp_dir / "hadamard.txt", hadamard_text, err)) return false;
    }

    if (!split_gguf_plans.empty()) {
        if (!write_dense_split_gguf(tmp_dir / kDenseSplitGgufName, model, split_gguf_plans, err)) {
            return false;
        }
    }

    // Write native_experts.txt LAST (completion marker).
    const std::string exp_text = format_native_experts_text(plan, shard1_name, has_hadamard);
    if (!write_text_file(tmp_dir / "native_experts.txt", exp_text, err)) return false;

    // Atomically publish temp directory to target_dir.
    if (fs::exists(target_dir, ec)) {
        std::string check_err;
        if (validate_pack_matches_loaded_model(target_dir, model, shards, check_err)) {
            return true; // Already built and valid (concurrent race won cleanly).
        }
        fs::remove_all(target_dir, ec);
    }
    fs::rename(tmp_dir, target_dir, ec);
    if (ec) {
        // One more race check: another worker may have published target_dir concurrently.
        std::string check_err;
        if (validate_pack_matches_loaded_model(target_dir, model, shards, check_err)) {
            return true;
        }
        err = "cannot publish pack directory " + target_dir.string() + ": " + ec.message();
        return false;
    }
    cleanup.active = false;
    return true;
}

// ---- DF2P v1 validation and DFlash2 GGUF -> DF2P v1 conversion ----

bool read_file_magic(const std::string& path, char magic[4], uint32_t& version, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }
    char hdr[8] = {};
    in.read(hdr, 8);
    if (in.gcount() < 8) {
        err = "file too small (< 8 bytes): " + path;
        return false;
    }
    std::memcpy(magic, hdr, 4);
    std::memcpy(&version, hdr + 4, 4);
    return true;
}

bool validate_df2p_file(const std::string& path, std::string& err) {
    std::error_code ec;
    const uint64_t fsz = fs::file_size(path, ec);
    if (ec || fsz < 12) {
        err = "dflash2 pack missing or truncated: " + path;
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open dflash2 pack: " + path;
        return false;
    }
    uint32_t hdr[3] = {0, 0, 0};
    in.read(reinterpret_cast<char*>(hdr), 12);
    if (!in || std::memcmp(&hdr[0], "DF2P", 4) != 0 || hdr[1] != kDf2pVersion) {
        err = path + " is not a DF2P v1 pack";
        return false;
    }
    const uint64_t idx_len = hdr[2];
    if (idx_len == 0 || idx_len > (16ull << 20) || 12ull + idx_len > fsz) {
        err = path + ": invalid DF2P index length";
        return false;
    }
    std::string index(static_cast<size_t>(idx_len), '\0');
    in.read(index.data(), static_cast<std::streamsize>(idx_len));
    if (!in) {
        err = path + ": truncated DF2P index";
        return false;
    }
    const uint64_t data_off = 12ull + idx_len;
    int N = 0, L = 0, NH = 0, NKV = 0, HD = 0, window = 0, rank = 0;
    std::map<std::string, std::string> dtypes;
    bool saw_end = false;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        std::istringstream ss(line);
        std::string kind;
        if (!(ss >> kind)) continue;
        if (kind == "end") {
            saw_end = true;
            break;
        }
        if (kind == "cfg") {
            std::string key, val;
            if (ss >> key >> val) {
                if (key == "hidden") N = std::atoi(val.c_str());
                else if (key == "layers") L = std::atoi(val.c_str());
                else if (key == "heads") NH = std::atoi(val.c_str());
                else if (key == "kv_heads") NKV = std::atoi(val.c_str());
                else if (key == "head_dim") HD = std::atoi(val.c_str());
                else if (key == "window") window = std::atoi(val.c_str());
                else if (key == "rank") rank = std::atoi(val.c_str());
            }
        } else if (kind == "t") {
            std::string tname, dtype;
            int64_t rows = 0, cols = 0;
            uint64_t off = 0, bytes = 0;
            if (!(ss >> tname >> dtype >> rows >> cols >> off >> bytes)) {
                err = path + ": malformed DF2P tensor row: " + line;
                return false;
            }
            if (rows <= 0 || cols <= 0) {
                err = path + ": DF2P tensor " + tname + " has non-positive shape";
                return false;
            }
            uint64_t expect_bytes = 0;
            if (dtype == "q4_0") {
                if (cols % 32 != 0) { err = path + ": q4_0 cols not multiple of 32: " + tname; return false; }
                expect_bytes = static_cast<uint64_t>(rows) * (static_cast<uint64_t>(cols) / 32) * 18;
            } else if (dtype == "q8_0") {
                if (cols % 32 != 0) { err = path + ": q8_0 cols not multiple of 32: " + tname; return false; }
                expect_bytes = static_cast<uint64_t>(rows) * (static_cast<uint64_t>(cols) / 32) * 34;
            } else if (dtype == "f32") {
                expect_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 4;
            } else if (dtype == "bf16") {
                expect_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 2;
            } else {
                err = path + ": unsupported DF2P tensor dtype '" + dtype + "' for " + tname;
                return false;
            }
            if (bytes != expect_bytes) {
                err = path + ": DF2P tensor " + tname + " byte count mismatch";
                return false;
            }
            if (off > fsz - data_off || bytes > fsz - data_off - off) {
                err = path + ": DF2P tensor " + tname + " runs past EOF";
                return false;
            }
            dtypes[tname] = dtype;
        }
    }
    if (!saw_end || dtypes.empty()) {
        err = path + ": DF2P index incomplete (missing tensors or 'end')";
        return false;
    }
    // Geometry guard matching Dflash2Drafter::load (dflash2.cpp:256-262) and compiled geometry.
    if (N != static_cast<int>(strata::core::kCompiledGeometry.n_embd) ||
        N < 512 || N > 3072 || (N % 512) != 0 ||
        HD != 128 || NH < 4 || (NH % 4) != 0 ||
        NKV < 1 || ((NH / 4) % NKV) != 0 || (static_cast<int64_t>(NH) + NKV) > 65535 ||
        rank != 256 || L < 1 || L > 8 || window < 1 || window + 16 > 2064) {
        err = path + ": DF2P pack geometry (N=" + std::to_string(N) + " NH=" + std::to_string(NH) +
              " NKV=" + std::to_string(NKV) + " HD=" + std::to_string(HD) +
              " rank=" + std::to_string(rank) + " L=" + std::to_string(L) +
              " window=" + std::to_string(window) + ") does not match " +
              strata::core::kGeometryName + " DFlash2 drafter";
        return false;
    }
    auto has_t = [&](const std::string& n) { return dtypes.count(n) != 0; };
    if (!has_t("fc.weight") || !has_t("hidden_norm.weight") || !has_t("norm.weight") ||
        !has_t("candidate_selector.hidden_projection.weight") ||
        !has_t("candidate_selector.predecessor_codebook") ||
        !has_t("candidate_selector.successor_codebook")) {
        err = path + ": DF2P pack missing required global or selector tensors";
        return false;
    }
    const std::string& pred_dt = dtypes["candidate_selector.predecessor_codebook"];
    const std::string& succ_dt = dtypes["candidate_selector.successor_codebook"];
    if ((pred_dt != "q4_0" && pred_dt != "bf16") || pred_dt != succ_dt) {
        err = path + ": DF2P selector codebooks must both be q4_0 or both bf16";
        return false;
    }
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        static const char* kLayerReq[] = {
            "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
            "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
            "mlp.down_proj.weight", "attention_conv.kernel_projection.weight",
            "mlp_conv.kernel_projection.weight", "input_layernorm.weight",
            "post_attention_layernorm.weight", "self_attn.q_norm.weight",
            "self_attn.k_norm.weight", "attention_conv.base_kernel", "mlp_conv.base_kernel",
        };
        for (const char* suf : kLayerReq) {
            if (!has_t(p + suf)) {
                err = path + ": DF2P pack missing tensor " + p + suf;
                return false;
            }
        }
    }
    return true;
}

bool is_zero_dim_placeholder(const strata::TensorInfo& t) {
    return !t.shape.empty() &&
           std::any_of(t.shape.begin(), t.shape.end(), [](uint64_t d) { return d == 0; });
}

const strata::TensorInfo* find_first_tensor(const strata::GgufFile& g,
                                            std::initializer_list<std::string> candidates) {
    for (const auto& name : candidates) {
        if (const auto* t = g.find(name)) {
            if (t->shape.empty() || is_zero_dim_placeholder(*t)) continue;
            return t;
        }
    }
    return nullptr;
}

const strata::MetaValue* find_meta_any(const strata::GgufFile& g,
                                       const std::string& arch,
                                       const std::string& suffix) {
    if (const auto* v = g.get("dflash." + suffix)) return v;
    if (!arch.empty()) {
        if (const auto* v = g.get(arch + "." + suffix)) return v;
    }
    return nullptr;
}

int64_t meta_int_or(const strata::GgufFile& g,
                    const std::string& arch,
                    const std::string& suffix,
                    int64_t fallback) {
    if (const auto* v = find_meta_any(g, arch, suffix); v != nullptr && v->is_num()) {
        return static_cast<int64_t>(v->u);
    }
    return fallback;
}

double meta_float_or(const strata::GgufFile& g,
                     const std::string& arch,
                     const std::string& suffix,
                     double fallback) {
    if (const auto* v = find_meta_any(g, arch, suffix); v != nullptr && v->is_num()) {
        return v->num();
    }
    return fallback;
}

enum class Df2TensorRole { Matrix, VectorF32, BaseKernelF32, Codebook };

struct Df2TensorPlan {
    std::string df2_name;
    const strata::TensorInfo* src = nullptr;
    Df2TensorRole role = Df2TensorRole::Matrix;
    std::string dst_dtype;
    int64_t rows = 0;
    int64_t cols = 0;
    bool transpose_codebook = false;
    uint64_t out_off = 0;
    uint64_t out_bytes = 0;
};

bool stream_df2_tensor(const strata::GgufFile& g,
                       const Df2TensorPlan& tp,
                       std::ofstream& out,
                       std::string& err) {
    const strata::TensorInfo& t = *tp.src;
    const uint8_t* raw_ptr = g.tensor_data(t);
    const uint64_t raw_bytes = strata::tensor_payload_bytes(t);

    if (tp.role == Df2TensorRole::Matrix) {
        if ((t.type == kGgufQ4_0 && tp.dst_dtype == "q4_0") ||
            (t.type == kGgufQ8_0 && tp.dst_dtype == "q8_0")) {
            out.write(reinterpret_cast<const char*>(raw_ptr),
                      static_cast<std::streamsize>(raw_bytes));
            return out.good();
        }
        // Dequantize row-by-row to F32 and quantize to Q8_0.
        int be = 0, bb = 0;
        if (!strata::block_geometry(t.type, be, bb)) {
            err = tp.df2_name + ": unsupported matrix type " + std::to_string(t.type);
            return false;
        }
        const uint64_t src_row_bytes =
            (static_cast<uint64_t>(tp.cols) / static_cast<uint64_t>(be)) * static_cast<uint64_t>(bb);
        const uint64_t dst_row_bytes = (static_cast<uint64_t>(tp.cols) / 32) * 34;
        std::vector<float> frow(static_cast<size_t>(tp.cols));
        std::vector<uint8_t> qrow(static_cast<size_t>(dst_row_bytes));
        for (int64_t r = 0; r < tp.rows; ++r) {
            if (!dequant_tensor_row_to_f32(t.type, raw_ptr + static_cast<uint64_t>(r) * src_row_bytes,
                                           tp.cols, frow.data(), err)) {
                err = tp.df2_name + ": " + err;
                return false;
            }
            for (float v : frow) {
                if (!std::isfinite(v)) {
                    err = tp.df2_name + ": non-finite weight in DFlash2 matrix";
                    return false;
                }
            }
            quant_q8_0_row(frow.data(), tp.cols, qrow.data());
            out.write(reinterpret_cast<const char*>(qrow.data()),
                      static_cast<std::streamsize>(qrow.size()));
            if (!out.good()) return false;
        }
        return true;
    }

    if (tp.role == Df2TensorRole::VectorF32 || tp.role == Df2TensorRole::BaseKernelF32) {
        if (t.type == kGgufF32) {
            out.write(reinterpret_cast<const char*>(raw_ptr),
                      static_cast<std::streamsize>(raw_bytes));
            return out.good();
        }
        std::vector<float> vals;
        if (!dequant_tensor_to_f32(g, t, vals, err)) return false;
        for (float v : vals) {
            if (!std::isfinite(v)) {
                err = tp.df2_name + ": non-finite value in DFlash2 vector/kernel";
                return false;
            }
        }
        out.write(reinterpret_cast<const char*>(vals.data()),
                  static_cast<std::streamsize>(vals.size() * 4));
        return out.good();
    }

    // Selector codebook: Q4_0 or BF16 [vocab, rank] in block order (NOT tiled).
    if (!tp.transpose_codebook &&
        ((t.type == kGgufQ4_0 && tp.dst_dtype == "q4_0") ||
         (t.type == kGgufBF16 && tp.dst_dtype == "bf16"))) {
        out.write(reinterpret_cast<const char*>(raw_ptr),
                  static_cast<std::streamsize>(raw_bytes));
        return out.good();
    }

    int be = 0, bb = 0;
    if (!strata::block_geometry(t.type, be, bb)) {
        err = tp.df2_name + ": unsupported codebook type " + std::to_string(t.type);
        return false;
    }

    if (tp.transpose_codebook) {
        // Source GGUF is [vocab, rank] in GGUF dim order (shape[0] == vocab, shape[1] == rank);
        // transpose into [rank, vocab] GGUF order (= [vocab, rank] row-major for DF2P).
        std::vector<float> full_src;
        if (!dequant_tensor_to_f32(g, t, full_src, err)) return false;
        const int64_t vocab = tp.rows;
        const int64_t rank = tp.cols;
        std::vector<float> row_f(static_cast<size_t>(rank));
        const uint64_t q4_row_bytes = (static_cast<uint64_t>(rank) / 32) * 18;
        std::vector<uint8_t> row_out(
            tp.dst_dtype == "q4_0" ? static_cast<size_t>(q4_row_bytes)
                                   : static_cast<size_t>(rank) * 2);
        for (int64_t v = 0; v < vocab; ++v) {
            for (int64_t ri = 0; ri < rank; ++ri) {
                row_f[static_cast<size_t>(ri)] =
                    full_src[static_cast<size_t>(ri * vocab + v)];
            }
            if (tp.dst_dtype == "q4_0") {
                quant_q4_0_row(row_f.data(), rank, row_out.data());
            } else {
                auto* b16 = reinterpret_cast<uint16_t*>(row_out.data());
                for (int64_t ri = 0; ri < rank; ++ri) {
                    b16[ri] = bf16_rne_from_f32(row_f[static_cast<size_t>(ri)]);
                }
            }
            out.write(reinterpret_cast<const char*>(row_out.data()),
                      static_cast<std::streamsize>(row_out.size()));
            if (!out.good()) return false;
        }
        return true;
    }

    // Non-transposed codebook needing dtype conversion (e.g. Q8_0 / F16 / F32 / BF16 -> Q4_0).
    // Stream in 4096-row chunks to keep host RAM low.
    const uint64_t src_row_bytes =
        (static_cast<uint64_t>(tp.cols) / static_cast<uint64_t>(be)) * static_cast<uint64_t>(bb);
    const uint64_t dst_row_bytes = tp.dst_dtype == "q4_0"
                                       ? (static_cast<uint64_t>(tp.cols) / 32) * 18
                                       : static_cast<uint64_t>(tp.cols) * 2;
    constexpr int64_t kChunkRows = 4096;
    std::vector<float> frow(static_cast<size_t>(tp.cols));
    std::vector<uint8_t> chunk_out;
    chunk_out.reserve(static_cast<size_t>(kChunkRows) * static_cast<size_t>(dst_row_bytes));

    for (int64_t r0 = 0; r0 < tp.rows; r0 += kChunkRows) {
        const int64_t n = (std::min)(kChunkRows, tp.rows - r0);
        chunk_out.resize(static_cast<size_t>(n) * static_cast<size_t>(dst_row_bytes));
        for (int64_t i = 0; i < n; ++i) {
            const int64_t r = r0 + i;
            if (!dequant_tensor_row_to_f32(t.type, raw_ptr + static_cast<uint64_t>(r) * src_row_bytes,
                                           tp.cols, frow.data(), err)) {
                err = tp.df2_name + ": " + err;
                return false;
            }
            uint8_t* dst_row = chunk_out.data() + static_cast<size_t>(i) * static_cast<size_t>(dst_row_bytes);
            if (tp.dst_dtype == "q4_0") {
                quant_q4_0_row(frow.data(), tp.cols, dst_row);
            } else {
                auto* b16 = reinterpret_cast<uint16_t*>(dst_row);
                for (int64_t c = 0; c < tp.cols; ++c) {
                    b16[c] = bf16_rne_from_f32(frow[static_cast<size_t>(c)]);
                }
            }
        }
        out.write(reinterpret_cast<const char*>(chunk_out.data()),
                  static_cast<std::streamsize>(chunk_out.size()));
        if (!out.good()) return false;
    }
    return true;
}

std::string strip_split_suffix_stem(const std::string& filename) {
    static const char tag[] = "-of-";
    const size_t at = filename.rfind(tag);
    if (at != std::string::npos && at >= 6 && filename[at - 6] == '-' &&
        filename.size() == at + 14 && filename.compare(at + 9, 5, ".gguf") == 0) {
        return filename.substr(0, at - 6);
    }
    if (filename.size() > 5 && filename.ends_with(".gguf")) {
        return filename.substr(0, filename.size() - 5);
    }
    return filename;
}

} // namespace

bool validate_pack_matches_model(const std::string& pack_dir,
                                 const std::vector<std::string>& shards,
                                 std::string& err) {
    try {
        if (shards.empty()) {
            err = "validate_pack_matches_model: empty shard list";
            return false;
        }
        const strata::GgufModel model(shards);
        return validate_pack_matches_loaded_model(fs::path(pack_dir), model, shards, err);
    } catch (const std::exception& e) {
        err = std::string("validate_pack_matches_model: ") + e.what();
        return false;
    }
}

bool convert_dflash2_gguf_to_df2p(const std::string& gguf_path,
                                  const std::string& out_df2p_path,
                                  std::string& err) {
    try {
        strata::GgufFile g(gguf_path);
        const uint64_t payload = g.file_size() - g.data_start();
        for (const auto& t : g.tensors()) {
            // Standalone llama.cpp DFlash/DFlash2 GGUFs may carry 0-dim placeholder tensors
            // (e.g. token_embd.weight / output.weight with shape [N, 0]); skip them safely.
            if (is_zero_dim_placeholder(t)) {
                if (t.offset > payload) {
                    err = "dflash2 gguf: placeholder tensor offset past EOF: " + t.name;
                    return false;
                }
                continue;
            }
            const uint64_t tb = strata::tensor_payload_bytes(t);
            if (tb == 0 || t.offset > payload || tb > payload - t.offset) {
                err = "dflash2 gguf: invalid or truncated tensor " + t.name;
                return false;
            }
        }

        const std::string arch = g.get("general.architecture") ? g.get("general.architecture")->s : "";

        // Discover core global tensors across all naming conventions.
        const auto* t_fc = find_first_tensor(g, {"dflash.fc.weight", "fc.weight"});
        const auto* t_hnorm = find_first_tensor(
            g, {"dflash.hidden_norm.weight", "hidden_norm.weight", "enc.output_norm.weight"});
        const auto* t_norm = find_first_tensor(
            g, {"dflash.norm.weight", "norm.weight", "output_norm.weight"});
        const auto* t_sel_h = find_first_tensor(
            g, {"dflash.selector.hidden_proj.weight", "selector.hidden_proj.weight",
                "markov.hidden_proj.weight", "selector_hidden.weight",
                "candidate_selector.hidden_projection.weight"});
        const auto* t_sel_p = find_first_tensor(
            g, {"dflash.selector.pred_codebook.weight", "selector.pred_codebook.weight",
                "markov.pred_codebook.weight", "selector_predecessor.weight",
                "selector_predecessor", "candidate_selector.predecessor_codebook"});
        const auto* t_sel_s = find_first_tensor(
            g, {"dflash.selector.succ_codebook.weight", "selector.succ_codebook.weight",
                "markov.succ_codebook.weight", "selector_successor.weight",
                "selector_successor", "candidate_selector.successor_codebook"});

        if (!t_fc || !t_hnorm || !t_norm || !t_sel_h || !t_sel_p || !t_sel_s) {
            err = "dflash2 gguf: missing required global or selector tensors in " + gguf_path;
            return false;
        }

        // Infer layer count if not in metadata.
        int64_t L = meta_int_or(g, arch, "block_count", 0);
        if (L <= 0) {
            for (int64_t probe = 0; probe < 16; ++probe) {
                const std::string p = std::to_string(probe);
                if (find_first_tensor(g, {"dflash.blk." + p + ".attn_q.weight",
                                          "blk." + p + ".attn_q.weight",
                                          "layers." + p + ".self_attn.q_proj.weight"}) != nullptr) {
                    L = probe + 1;
                } else {
                    break;
                }
            }
        }
        if (L < 1 || L > 8) {
            err = "dflash2 gguf: unsupported layer count " + std::to_string(L);
            return false;
        }

        // Probe layer 0 tensors for fallback shape inference.
        const auto* t_l0_q = find_first_tensor(
            g, {"dflash.blk.0.attn_q.weight", "blk.0.attn_q.weight", "layers.0.self_attn.q_proj.weight"});
        const auto* t_l0_k = find_first_tensor(
            g, {"dflash.blk.0.attn_k.weight", "blk.0.attn_k.weight", "layers.0.self_attn.k_proj.weight"});
        const auto* t_l0_qn = find_first_tensor(
            g, {"dflash.blk.0.attn_q_norm.weight", "blk.0.attn_q_norm.weight", "layers.0.self_attn.q_norm.weight"});
        const auto* t_l0_gate = find_first_tensor(
            g, {"dflash.blk.0.ffn_gate.weight", "blk.0.ffn_gate.weight", "layers.0.mlp.gate_proj.weight"});
        if (!t_l0_q || !t_l0_k || !t_l0_qn || !t_l0_gate) {
            err = "dflash2 gguf: missing layer 0 attention/MLP tensors in " + gguf_path;
            return false;
        }

        const int64_t N = meta_int_or(g, arch, "embedding_length",
                                      static_cast<int64_t>(t_norm->shape[0]));
        const int64_t HD = meta_int_or(g, arch, "attention.key_length",
                                       static_cast<int64_t>(t_l0_qn->shape[0]));
        const int64_t NH = meta_int_or(
            g, arch, "attention.head_count",
            (t_l0_q->shape.size() >= 2 && HD > 0) ? static_cast<int64_t>(t_l0_q->shape[1]) / HD : 32);
        const int64_t NKV = meta_int_or(
            g, arch, "attention.head_count_kv",
            (t_l0_k->shape.size() >= 2 && HD > 0) ? static_cast<int64_t>(t_l0_k->shape[1]) / HD : 8);
        const int64_t I = meta_int_or(
            g, arch, "feed_forward_length",
            t_l0_gate->shape.size() >= 2 ? static_cast<int64_t>(t_l0_gate->shape[1]) : 9216);
        int64_t window = meta_int_or(g, arch, "attention.sliding_window", 2048);
        if (window <= 0) window = 2048;
        const double rope_theta = meta_float_or(g, arch, "rope.freq_base", 10000000.0);
        const double eps = meta_float_or(g, arch, "attention.layer_norm_rms_epsilon", 1e-6);
        const int64_t block_size = meta_int_or(g, arch, "block_size", 8);
        int64_t conv_group = meta_int_or(g, arch, "conv_group_size", 16);
        if (conv_group <= 0) conv_group = 16;
        int64_t conv_kernel = meta_int_or(g, arch, "conv_kernel_size", 2);
        if (conv_kernel <= 0) conv_kernel = 2;
        const int64_t rank = meta_int_or(
            g, arch, "selector_rank",
            t_sel_h->shape.size() >= 2 ? static_cast<int64_t>(t_sel_h->shape[1]) : 256);
        const int64_t top_k = meta_int_or(g, arch, "selector_top_k", 16);
        int64_t mask_token = meta_int_or(g, arch, "mask_token_id", -1);
        if (mask_token < 0) {
            if (const auto* mv = g.get("tokenizer.ggml.mask_token_id"); mv && mv->is_num()) {
                mask_token = static_cast<int64_t>(mv->u);
            } else {
                mask_token = 248070;
            }
        }

        // Target tap layers.
        std::vector<int64_t> taps;
        const auto* tl_meta = find_meta_any(g, arch, "target_layers");
        if (!tl_meta) tl_meta = find_meta_any(g, arch, "target_layer_ids");
        if (tl_meta && tl_meta->type == strata::MetaType::ARRAY && !tl_meta->items.empty()) {
            for (const auto& item : tl_meta->items) {
                taps.push_back(static_cast<int64_t>(item.u));
            }
        } else if (t_fc->shape.size() >= 2 && N > 0 && t_fc->shape[0] == static_cast<uint64_t>(5 * N)) {
            if (N == 2048 && strata::core::kCompiledGeometry.n_layers == 40) {
                taps = {19, 23, 27, 31, 35};
            } else {
                taps = {5, 15, 25, 35, 45};
            }
        }
        if (taps.empty()) {
            err = "dflash2 gguf: missing dflash.target_layers metadata";
            return false;
        }

        // Geometry guard matching Dflash2Drafter::load (dflash2.cpp:256-262) and compiled geometry.
        if (N != strata::core::kCompiledGeometry.n_embd ||
            N < 512 || N > 3072 || (N % 512) != 0 ||
            HD != 128 || NH < 4 || (NH % 4) != 0 ||
            NKV < 1 || ((NH / 4) % NKV) != 0 || (NH + NKV) > 65535 ||
            I <= 0 || (I % 512) != 0 || rank != 256 ||
            window < 1 || window + 16 > 2064) {
            err = "dflash2 gguf: geometry (N=" + std::to_string(N) + " NH=" + std::to_string(NH) +
                  " NKV=" + std::to_string(NKV) + " HD=" + std::to_string(HD) +
                  " I=" + std::to_string(I) + " rank=" + std::to_string(rank) +
                  " window=" + std::to_string(window) + ") is not compatible with " +
                  strata::core::kGeometryName + " Dflash2Drafter";
            return false;
        }
        if (t_fc->shape.size() != 2 || t_fc->shape[0] != static_cast<uint64_t>(taps.size()) * static_cast<uint64_t>(N) ||
            t_fc->shape[1] != static_cast<uint64_t>(N)) {
            err = "dflash2 gguf: fc.weight shape disagrees with taps * hidden";
            return false;
        }

        // Determine codebook orientation and unified dtype (q4_0 or bf16).
        auto inspect_cb = [&](const strata::TensorInfo* cb, bool& transposed, int64_t& vocab_out) -> bool {
            if (cb->shape.size() != 2) {
                err = "dflash2 gguf: codebook " + cb->name + " is not 2-D";
                return false;
            }
            if (cb->shape[0] == static_cast<uint64_t>(rank)) {
                transposed = false;
                vocab_out = static_cast<int64_t>(cb->shape[1]);
                return true;
            }
            if (cb->shape[1] == static_cast<uint64_t>(rank)) {
                transposed = true;
                vocab_out = static_cast<int64_t>(cb->shape[0]);
                return true;
            }
            err = "dflash2 gguf: codebook " + cb->name + " has neither dim equal to rank=" +
                  std::to_string(rank);
            return false;
        };
        bool pred_t = false, succ_t = false;
        int64_t pred_vocab = 0, succ_vocab = 0;
        if (!inspect_cb(t_sel_p, pred_t, pred_vocab) || !inspect_cb(t_sel_s, succ_t, succ_vocab)) {
            return false;
        }
        if (pred_vocab != succ_vocab || pred_vocab <= 0) {
            err = "dflash2 gguf: predecessor and successor codebooks disagree on vocab size";
            return false;
        }
        const int64_t vocab = meta_int_or(g, arch, "vocab_size", pred_vocab);
        const std::string cb_dtype =
            (!pred_t && !succ_t && t_sel_p->type == kGgufBF16 && t_sel_s->type == kGgufBF16)
                ? "bf16"
                : "q4_0";

        // Build ordered tensor plan matching tools/dflash2_pack.py.
        std::vector<Df2TensorPlan> plans;
        plans.reserve(static_cast<size_t>(6 + 15 * L));

        auto add_mat = [&](const std::string& df2_name, const strata::TensorInfo* t) -> bool {
            if (!t || t->shape.size() != 2) {
                err = "dflash2 gguf: missing or non-2D matrix for " + df2_name;
                return false;
            }
            const int64_t cols = static_cast<int64_t>(t->shape[0]);
            const int64_t rows = static_cast<int64_t>(t->shape[1]);
            if (cols <= 0 || rows <= 0 || cols % 32 != 0) {
                err = "dflash2 gguf: matrix " + df2_name + " has invalid shape";
                return false;
            }
            Df2TensorPlan p;
            p.df2_name = df2_name;
            p.src = t;
            p.role = Df2TensorRole::Matrix;
            p.rows = rows;
            p.cols = cols;
            if (t->type == kGgufQ4_0) {
                p.dst_dtype = "q4_0";
                p.out_bytes = static_cast<uint64_t>(rows) * (static_cast<uint64_t>(cols) / 32) * 18;
            } else {
                p.dst_dtype = "q8_0";
                p.out_bytes = static_cast<uint64_t>(rows) * (static_cast<uint64_t>(cols) / 32) * 34;
            }
            plans.push_back(std::move(p));
            return true;
        };

        auto add_vec = [&](const std::string& df2_name, const strata::TensorInfo* t) -> bool {
            if (!t || t->shape.empty()) {
                err = "dflash2 gguf: missing vector for " + df2_name;
                return false;
            }
            const uint64_t elems = t->elements();
            Df2TensorPlan p;
            p.df2_name = df2_name;
            p.src = t;
            p.role = Df2TensorRole::VectorF32;
            p.dst_dtype = "f32";
            if (t->shape.size() == 1) {
                p.rows = static_cast<int64_t>(t->shape[0]);
                p.cols = 1;
            } else {
                p.cols = static_cast<int64_t>(t->shape[0]);
                p.rows = static_cast<int64_t>(elems / t->shape[0]);
            }
            p.out_bytes = elems * 4;
            plans.push_back(std::move(p));
            return true;
        };

        auto add_base = [&](const std::string& df2_name, const strata::TensorInfo* t) -> bool {
            if (!t || t->shape.empty()) {
                err = "dflash2 gguf: missing conv base kernel for " + df2_name;
                return false;
            }
            const uint64_t elems = t->elements();
            if (elems != static_cast<uint64_t>(2 * conv_kernel * N)) {
                err = "dflash2 gguf: " + df2_name + " element count " + std::to_string(elems) +
                      " != 2 * conv_kernel * hidden";
                return false;
            }
            Df2TensorPlan p;
            p.df2_name = df2_name;
            p.src = t;
            p.role = Df2TensorRole::BaseKernelF32;
            p.dst_dtype = "f32";
            p.rows = 2 * conv_kernel;
            p.cols = N;
            p.out_bytes = elems * 4;
            plans.push_back(std::move(p));
            return true;
        };

        if (!add_mat("fc.weight", t_fc)) return false;
        if (!add_vec("hidden_norm.weight", t_hnorm)) return false;
        if (!add_vec("norm.weight", t_norm)) return false;

        for (int64_t l = 0; l < L; ++l) {
            const std::string ls = std::to_string(l);
            const std::string p = "layers." + ls + ".";
            const std::string db = "dflash.blk." + ls + ".";
            const std::string b = "blk." + ls + ".";

            if (!add_mat(p + "self_attn.q_proj.weight",
                         find_first_tensor(g, {db + "attn_q.weight", b + "attn_q.weight",
                                               p + "self_attn.q_proj.weight"}))) return false;
            if (!add_mat(p + "self_attn.k_proj.weight",
                         find_first_tensor(g, {db + "attn_k.weight", b + "attn_k.weight",
                                               p + "self_attn.k_proj.weight"}))) return false;
            if (!add_mat(p + "self_attn.v_proj.weight",
                         find_first_tensor(g, {db + "attn_v.weight", b + "attn_v.weight",
                                               p + "self_attn.v_proj.weight"}))) return false;
            if (!add_mat(p + "self_attn.o_proj.weight",
                         find_first_tensor(g, {db + "attn_output.weight", b + "attn_output.weight",
                                               p + "self_attn.o_proj.weight"}))) return false;
            if (!add_mat(p + "mlp.gate_proj.weight",
                         find_first_tensor(g, {db + "ffn_gate.weight", b + "ffn_gate.weight",
                                               p + "mlp.gate_proj.weight"}))) return false;
            if (!add_mat(p + "mlp.up_proj.weight",
                         find_first_tensor(g, {db + "ffn_up.weight", b + "ffn_up.weight",
                                               p + "mlp.up_proj.weight"}))) return false;
            if (!add_mat(p + "mlp.down_proj.weight",
                         find_first_tensor(g, {db + "ffn_down.weight", b + "ffn_down.weight",
                                               p + "mlp.down_proj.weight"}))) return false;
            if (!add_mat(p + "attention_conv.kernel_projection.weight",
                         find_first_tensor(g, {db + "attn_conv_proj.weight", b + "attn_conv_proj.weight",
                                               b + "attn_conv_proj",
                                               p + "attention_conv.kernel_projection.weight"}))) return false;
            if (!add_mat(p + "mlp_conv.kernel_projection.weight",
                         find_first_tensor(g, {db + "mlp_conv_proj.weight", b + "mlp_conv_proj.weight",
                                               b + "mlp_conv_proj", db + "ffn_conv_proj.weight",
                                               b + "ffn_conv_proj.weight", b + "ffn_conv_proj",
                                               p + "mlp_conv.kernel_projection.weight"}))) return false;

            if (!add_vec(p + "input_layernorm.weight",
                         find_first_tensor(g, {db + "attn_norm.weight", b + "attn_norm.weight",
                                               p + "input_layernorm.weight"}))) return false;
            if (!add_vec(p + "post_attention_layernorm.weight",
                         find_first_tensor(g, {db + "ffn_norm.weight", b + "ffn_norm.weight",
                                               b + "post_attention_norm.weight",
                                               p + "post_attention_layernorm.weight"}))) return false;
            if (!add_vec(p + "self_attn.q_norm.weight",
                         find_first_tensor(g, {db + "attn_q_norm.weight", b + "attn_q_norm.weight",
                                               p + "self_attn.q_norm.weight"}))) return false;
            if (!add_vec(p + "self_attn.k_norm.weight",
                         find_first_tensor(g, {db + "attn_k_norm.weight", b + "attn_k_norm.weight",
                                               p + "self_attn.k_norm.weight"}))) return false;

            if (!add_base(p + "attention_conv.base_kernel",
                          find_first_tensor(g, {db + "attn_conv_base.weight", db + "attn_conv_base",
                                                b + "attn_conv_base.weight", b + "attn_conv_base",
                                                p + "attention_conv.base_kernel"}))) return false;
            if (!add_base(p + "mlp_conv.base_kernel",
                          find_first_tensor(g, {db + "mlp_conv_base.weight", db + "mlp_conv_base",
                                                b + "mlp_conv_base.weight", b + "mlp_conv_base",
                                                db + "ffn_conv_base.weight", db + "ffn_conv_base",
                                                b + "ffn_conv_base.weight", b + "ffn_conv_base",
                                                p + "mlp_conv.base_kernel"}))) return false;
        }

        if (!add_mat("candidate_selector.hidden_projection.weight", t_sel_h)) return false;

        auto add_cb = [&](const std::string& df2_name, const strata::TensorInfo* cb, bool transposed) {
            Df2TensorPlan p;
            p.df2_name = df2_name;
            p.src = cb;
            p.role = Df2TensorRole::Codebook;
            p.dst_dtype = cb_dtype;
            p.rows = pred_vocab;
            p.cols = rank;
            p.transpose_codebook = transposed;
            p.out_bytes = cb_dtype == "q4_0"
                              ? static_cast<uint64_t>(pred_vocab) * (static_cast<uint64_t>(rank) / 32) * 18
                              : static_cast<uint64_t>(pred_vocab) * static_cast<uint64_t>(rank) * 2;
            plans.push_back(std::move(p));
        };
        add_cb("candidate_selector.predecessor_codebook", t_sel_p, pred_t);
        add_cb("candidate_selector.successor_codebook", t_sel_s, succ_t);

        // Compute 256-byte aligned tensor offsets.
        uint64_t off = 0;
        for (auto& tp : plans) {
            off = align_up(off, kDf2pTensorAlign);
            tp.out_off = off;
            off += tp.out_bytes;
        }

        // Format text index and pad with spaces so (12 + index_len) % 4096 == 0.
        std::ostringstream idx;
        idx << "cfg hidden " << N << '\n';
        idx << "cfg layers " << L << '\n';
        idx << "cfg heads " << NH << '\n';
        idx << "cfg kv_heads " << NKV << '\n';
        idx << "cfg head_dim " << HD << '\n';
        idx << "cfg inter " << I << '\n';
        idx << "cfg window " << window << '\n';
        idx << "cfg rope_theta " << std::setprecision(9) << rope_theta << '\n';
        idx << "cfg eps " << std::setprecision(9) << eps << '\n';
        idx << "cfg block " << block_size << '\n';
        idx << "cfg conv_group " << conv_group << '\n';
        idx << "cfg conv_kernel " << conv_kernel << '\n';
        idx << "cfg mask_token " << mask_token << '\n';
        idx << "cfg rank " << rank << '\n';
        idx << "cfg top_k " << top_k << '\n';
        idx << "cfg taps ";
        for (size_t i = 0; i < taps.size(); ++i) {
            if (i > 0) idx << ',';
            idx << taps[i];
        }
        idx << '\n';
        idx << "cfg vocab " << vocab << '\n';
        idx << "cfg source accord_auto_pack_from_gguf\n";
        for (const auto& tp : plans) {
            idx << "t " << tp.df2_name << ' ' << tp.dst_dtype << ' ' << tp.rows << ' ' << tp.cols
                << ' ' << tp.out_off << ' ' << tp.out_bytes << '\n';
        }
        idx << "end\n";

        std::string index_str = idx.str();
        const uint64_t pad_idx =
            (kDf2pIndexAlign - ((12ull + index_str.size()) % kDf2pIndexAlign)) % kDf2pIndexAlign;
        index_str.append(static_cast<size_t>(pad_idx), ' ');
        if (index_str.size() > (std::numeric_limits<uint32_t>::max)()) {
            err = "dflash2 gguf: DF2P index overflows uint32";
            return false;
        }

        const fs::path dst_path(out_df2p_path);
        std::error_code ec;
        if (!dst_path.parent_path().empty()) {
            fs::create_directories(dst_path.parent_path(), ec);
            if (ec) {
                err = "cannot create DF2P cache dir " + dst_path.parent_path().string() + ": " +
                      ec.message();
                return false;
            }
        }
        const fs::path tmp_path = dst_path.parent_path() /
                                  (dst_path.filename().string() + unique_temp_suffix());
        struct FileCleanup {
            fs::path path;
            bool active = true;
            ~FileCleanup() {
                if (active) {
                    std::error_code ignored;
                    fs::remove(path, ignored);
                }
            }
        } fcleanup{tmp_path, true};

        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                err = "cannot create temp DF2P file " + tmp_path.string();
                return false;
            }
            const uint32_t ver = kDf2pVersion;
            const uint32_t idx_len = static_cast<uint32_t>(index_str.size());
            out.write("DF2P", 4);
            out.write(reinterpret_cast<const char*>(&ver), 4);
            out.write(reinterpret_cast<const char*>(&idx_len), 4);
            out.write(index_str.data(), static_cast<std::streamsize>(index_str.size()));
            if (!out.good()) {
                err = "write failed on DF2P header";
                return false;
            }

            uint64_t cur = 0;
            for (const auto& tp : plans) {
                if (tp.out_off > cur) {
                    if (!write_zeros(out, tp.out_off - cur)) {
                        err = "write failed on DF2P alignment padding before " + tp.df2_name;
                        return false;
                    }
                    cur = tp.out_off;
                }
                if (!stream_df2_tensor(g, tp, out, err)) {
                    if (err.empty()) err = "write failed for DF2P tensor " + tp.df2_name;
                    return false;
                }
                cur += tp.out_bytes;
            }
            out.flush();
            if (!out.good()) {
                err = "flush failed for DF2P temp file " + tmp_path.string();
                return false;
            }
        }

        if (!atomic_replace_file(tmp_path, dst_path, err)) return false;
        fcleanup.active = false;
        return true;
    } catch (const std::exception& e) {
        err = std::string("convert_dflash2_gguf_to_df2p: ") + e.what();
        return false;
    }
}

namespace {

bool find_mtp_block_prefix(const strata::GgufModel& model, std::string& out_prefix) {
    const std::string pfx = "qwen4exp.";
    const strata::MetaValue* v_bc = model.meta().get(pfx + "block_count");
    const strata::MetaValue* v_mtp = model.meta().get(pfx + "nextn_predict_layers");
    if (v_bc != nullptr && v_mtp != nullptr) {
        const uint64_t bc = v_bc->u;
        const uint64_t n_mtp = v_mtp->u;
        if (n_mtp >= 1 && bc > n_mtp) {
            const std::string cand = "blk." + std::to_string(bc - n_mtp) + ".";
            if (model.find(cand + "nextn.eh_proj.weight") != nullptr) {
                out_prefix = cand;
                return true;
            }
        }
    }
    const std::string suffix = ".nextn.eh_proj.weight";
    for (size_t si = 0; si < model.size(); ++si) {
        for (const auto& t : model.shard(si).tensors()) {
            if (t.name.rfind("blk.", 0) == 0 && t.name.size() > 4 + suffix.size() &&
                t.name.compare(t.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                const std::string num = t.name.substr(4, t.name.size() - 4 - suffix.size());
                bool all_digits = !num.empty();
                for (char ch : num) {
                    if (!std::isdigit(static_cast<unsigned char>(ch))) {
                        all_digits = false;
                        break;
                    }
                }
                if (all_digits) {
                    out_prefix = "blk." + num + ".";
                    return true;
                }
            }
        }
    }
    return false;
}

bool convert_tensor_to_q8_0_bytes(const strata::GgufFile& g,
                                  const strata::TensorInfo& t,
                                  uint64_t rows,
                                  uint64_t cols,
                                  std::vector<uint8_t>& out,
                                  std::string& err) {
    if (cols == 0 || (cols % 32) != 0) {
        err = t.name + ": Q8_0 requires cols % 32 == 0, got " + std::to_string(cols);
        return false;
    }
    if (t.elements() != rows * cols) {
        err = t.name + ": element count mismatch (got " + std::to_string(t.elements()) +
              ", expected " + std::to_string(rows * cols) + ")";
        return false;
    }
    const uint64_t row_bytes = (cols / 32) * 34;
    const uint64_t total_bytes = rows * row_bytes;
    if (t.type == kGgufQ8_0) {
        if (strata::tensor_payload_bytes(t) != total_bytes) {
            err = t.name + ": Q8_0 payload size mismatch";
            return false;
        }
        out.resize(static_cast<size_t>(total_bytes));
        std::memcpy(out.data(), g.tensor_data(t), static_cast<size_t>(total_bytes));
        return true;
    }
    std::vector<float> f32;
    if (!dequant_tensor_to_f32(g, t, f32, err)) return false;
    out.resize(static_cast<size_t>(total_bytes));
    for (uint64_t r = 0; r < rows; ++r) {
        quant_q8_0_row(f32.data() + r * cols, static_cast<int64_t>(cols), out.data() + r * row_bytes);
    }
    return true;
}

bool split_eh_proj_to_q8_0(const strata::GgufFile& g,
                           const strata::TensorInfo& t,
                           uint64_t n_embd,
                           std::vector<uint8_t>& out_emb,
                           std::vector<uint8_t>& out_hid,
                           std::string& err) {
    if (n_embd == 0 || (n_embd % 32) != 0) {
        err = t.name + ": n_embd must be a multiple of 32";
        return false;
    }
    if (t.shape.size() != 2 || t.shape[0] != 2 * n_embd || t.shape[1] != n_embd) {
        err = t.name + ": expected shape [2*N, N]";
        return false;
    }
    const uint64_t half_bytes = (n_embd / 32) * 34;
    const uint64_t row_bytes = 2 * half_bytes;
    out_emb.resize(static_cast<size_t>(n_embd * half_bytes));
    out_hid.resize(static_cast<size_t>(n_embd * half_bytes));
    if (t.type == kGgufQ8_0) {
        if (strata::tensor_payload_bytes(t) != n_embd * row_bytes) {
            err = t.name + ": Q8_0 payload size mismatch";
            return false;
        }
        const uint8_t* raw = g.tensor_data(t);
        for (uint64_t r = 0; r < n_embd; ++r) {
            std::memcpy(out_emb.data() + r * half_bytes, raw + r * row_bytes, static_cast<size_t>(half_bytes));
            std::memcpy(out_hid.data() + r * half_bytes, raw + r * row_bytes + half_bytes, static_cast<size_t>(half_bytes));
        }
        return true;
    }
    std::vector<float> f32;
    if (!dequant_tensor_to_f32(g, t, f32, err)) return false;
    for (uint64_t r = 0; r < n_embd; ++r) {
        const float* row = f32.data() + r * (2 * n_embd);
        quant_q8_0_row(row, static_cast<int64_t>(n_embd), out_emb.data() + r * half_bytes);
        quant_q8_0_row(row + n_embd, static_cast<int64_t>(n_embd), out_hid.data() + r * half_bytes);
    }
    return true;
}

std::vector<uint8_t> floats_to_bf16_bytes(const float* src, size_t count) {
    std::vector<uint8_t> out(count * 2);
    for (size_t i = 0; i < count; ++i) {
        const uint16_t h = bf16_rne_from_f32(src[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

bool build_mtp_rt_from_loaded_model(const strata::GgufModel& model,
                                    const fs::path& target_dir,
                                    std::string& err) {
    std::string b;
    if (!find_mtp_block_prefix(model, b)) {
        err = "auto_pack: no in-file MTP block (blk.<idx>.nextn.eh_proj.weight) found in GGUF";
        return false;
    }

    auto req = [&](const std::string& suffix, size_t& out_shard) -> const strata::TensorInfo* {
        const std::string full = b + suffix;
        const strata::TensorInfo* t = model.find(full, &out_shard);
        if (t == nullptr) {
            err = "auto_pack: missing required MTP tensor: " + full;
        }
        return t;
    };

    size_t s_eh = 0, s_hn = 0, s_qn = 0, s_qp = 0, s_kp = 0, s_hd = 0, s_ge = 0, s_sh = 0;
    const auto* t_eh = req("nextn.eh_proj.weight", s_eh);
    const auto* t_hn = req("nextn.hnorm.weight", s_hn);
    const auto* t_qn = req("attn_q_norm.weight", s_qn);
    const auto* t_qp = req("attn_q.weight", s_qp);
    const auto* t_kp = req("attn_k.weight", s_kp);
    const auto* t_hd = req("nextn.hc_head_down.weight", s_hd);
    const auto* t_ge = req("ffn_gate_exps.weight", s_ge);
    const auto* t_sh = req("ffn_gate_shexp.weight", s_sh);
    if (!t_eh || !t_hn || !t_qn || !t_qp || !t_kp || !t_hd || !t_ge || !t_sh) {
        return false;
    }

    if (t_eh->shape.size() != 2 || t_hn->shape.size() != 1 || t_qn->shape.size() != 1 ||
        t_qp->shape.size() != 2 || t_kp->shape.size() != 2 || t_hd->shape.size() != 2 ||
        t_ge->shape.size() != 3 || t_sh->shape.size() != 2) {
        err = "auto_pack: unexpected MTP tensor rank";
        return false;
    }

    const uint64_t N = t_eh->shape[1];
    const uint64_t HC_DIM = t_hn->shape[0];
    const uint64_t HD = t_qn->shape[0];
    const uint64_t LR = t_hd->shape[1];
    const uint64_t FF = t_ge->shape[1];
    const uint64_t NE = t_ge->shape[2];
    const uint64_t FF_SH = t_sh->shape[1];
    if (N == 0 || (N % 32) != 0 || t_eh->shape[0] != 2 * N ||
        HC_DIM == 0 || (HC_DIM % N) != 0 || HD == 0 ||
        t_qp->shape[0] != N || (t_qp->shape[1] % (2 * HD)) != 0 ||
        t_kp->shape[0] != N || (t_kp->shape[1] % HD) != 0 ||
        t_hd->shape[0] != HC_DIM || LR == 0 ||
        t_ge->shape[0] != N || FF == 0 || NE == 0 ||
        t_sh->shape[0] != N || FF_SH == 0) {
        err = "auto_pack: inconsistent MTP tensor dimensions";
        return false;
    }
    const uint64_t HC = HC_DIM / N;
    const uint64_t NH = t_qp->shape[1] / (2 * HD);
    const uint64_t NKV = t_kp->shape[1] / HD;
    if (NH == 0 || NKV == 0) {
        err = "auto_pack: invalid MTP head counts";
        return false;
    }

    std::error_code ec;
    if (!target_dir.parent_path().empty()) {
        fs::create_directories(target_dir.parent_path(), ec);
        if (ec) {
            err = "auto_pack: cannot create MTP cache parent dir: " + ec.message();
            return false;
        }
    }
    const fs::path tmp_dir = target_dir.parent_path() /
                             (target_dir.filename().string() + unique_temp_suffix());
    fs::create_directories(tmp_dir, ec);
    if (ec) {
        err = "auto_pack: cannot create temp MTP dir " + tmp_dir.string() + ": " + ec.message();
        return false;
    }
    struct DirCleanup {
        fs::path path;
        bool active = true;
        ~DirCleanup() {
            if (active) {
                std::error_code ignored;
                fs::remove_all(path, ignored);
            }
        }
    } cleanup{tmp_dir, true};

    // 1. Dense weights (dense.bin + dense.txt, 256-byte aligned; exact match to qwen4_mtp_rt.py)
    {
        std::ofstream dense_out(tmp_dir / "dense.bin", std::ios::binary | std::ios::trunc);
        if (!dense_out) {
            err = "auto_pack: cannot create " + (tmp_dir / "dense.bin").string();
            return false;
        }
        std::ostringstream dense_txt;
        uint64_t off = 0;

        auto emit_raw = [&](const std::string& dst_name, const char* kind,
                            uint64_t rows, uint64_t cols,
                            const uint8_t* data, uint64_t nbytes) -> bool {
            const uint64_t pad = (256ull - (off % 256ull)) % 256ull;
            if (pad > 0) {
                if (!write_zeros(dense_out, pad)) {
                    err = "auto_pack: write failed padding MTP dense.bin";
                    return false;
                }
                off += pad;
            }
            dense_out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
            if (!dense_out.good()) {
                err = "auto_pack: write failed for MTP tensor " + dst_name;
                return false;
            }
            dense_txt << dst_name << ' ' << kind << ' ' << rows << ' ' << cols << ' '
                      << off << ' ' << nbytes << '\n';
            off += nbytes;
            return true;
        };

        auto add_norm = [&](const std::string& dst_name, const std::string& suffix, uint64_t size) -> bool {
            size_t si = 0;
            const auto* t = req(suffix, si);
            if (!t) return false;
            if (t->elements() != size) {
                err = "auto_pack: MTP norm size mismatch on " + t->name;
                return false;
            }
            std::vector<float> f32;
            if (!dequant_tensor_to_f32(model.shard(si), *t, f32, err)) return false;
            return emit_raw(dst_name, "f32", 1, size,
                            reinterpret_cast<const uint8_t*>(f32.data()), size * sizeof(float));
        };

        auto add_q8 = [&](const std::string& dst_name, const std::string& suffix,
                          uint64_t rows, uint64_t cols) -> bool {
            size_t si = 0;
            const auto* t = req(suffix, si);
            if (!t) return false;
            std::vector<uint8_t> raw;
            if (!convert_tensor_to_q8_0_bytes(model.shard(si), *t, rows, cols, raw, err)) return false;
            return emit_raw(dst_name, "q8_0", rows, cols, raw.data(), raw.size());
        };

        auto add_bf16 = [&](const std::string& dst_name, const std::string& suffix,
                            uint64_t rows, uint64_t cols) -> bool {
            size_t si = 0;
            const auto* t = req(suffix, si);
            if (!t) return false;
            if (t->elements() != rows * cols) {
                err = "auto_pack: MTP BF16 tensor size mismatch on " + t->name;
                return false;
            }
            std::vector<float> f32;
            if (!dequant_tensor_to_f32(model.shard(si), *t, f32, err)) return false;
            const std::vector<uint8_t> raw = floats_to_bf16_bytes(f32.data(), f32.size());
            return emit_raw(dst_name, "bf16", rows, cols, raw.data(), raw.size());
        };

        auto add_bf16_hc = [&](const std::string& dst_prefix, const std::string& src_prefix) -> bool {
            size_t si_m = 0;
            const auto* merged = model.find(b + src_prefix + "_down_inject.weight", &si_m);
            std::vector<uint8_t> down_b, inj_b;
            if (merged != nullptr) {
                if (merged->elements() != (LR + HC) * HC_DIM) {
                    err = "auto_pack: MTP merged HC size mismatch on " + merged->name;
                    return false;
                }
                std::vector<float> f32;
                if (!dequant_tensor_to_f32(model.shard(si_m), *merged, f32, err)) return false;
                down_b = floats_to_bf16_bytes(f32.data(), static_cast<size_t>(LR * HC_DIM));
                inj_b = floats_to_bf16_bytes(f32.data() + LR * HC_DIM, static_cast<size_t>(HC * HC_DIM));
            } else {
                size_t si_d = 0, si_i = 0;
                const auto* td = req(src_prefix + "_down.weight", si_d);
                const auto* ti = req(src_prefix + "_inject.weight", si_i);
                if (!td || !ti) return false;
                if (td->elements() != LR * HC_DIM || ti->elements() != HC * HC_DIM) {
                    err = "auto_pack: MTP split HC size mismatch on " + src_prefix;
                    return false;
                }
                std::vector<float> fd, fi;
                if (!dequant_tensor_to_f32(model.shard(si_d), *td, fd, err)) return false;
                if (!dequant_tensor_to_f32(model.shard(si_i), *ti, fi, err)) return false;
                down_b = floats_to_bf16_bytes(fd.data(), fd.size());
                inj_b = floats_to_bf16_bytes(fi.data(), fi.size());
            }
            if (!emit_raw(dst_prefix + ".input_mix_weight_down.weight", "bf16", LR, HC_DIM,
                          down_b.data(), down_b.size())) return false;
            if (!emit_raw(dst_prefix + ".block_inject_weight.weight", "bf16", HC, HC_DIM,
                          inj_b.data(), inj_b.size())) return false;
            return add_bf16(dst_prefix + ".input_mix_weight_up.weight", src_prefix + "_up.weight", HC_DIM, LR);
        };

        if (!add_norm("pre_fc_norm_embedding.weight", "nextn.enorm.weight", N)) return false;
        if (!add_norm("pre_fc_norm_hidden.weight", "nextn.hnorm.weight", HC_DIM)) return false;
        {
            std::vector<uint8_t> fc_emb, fc_hid;
            if (!split_eh_proj_to_q8_0(model.shard(s_eh), *t_eh, N, fc_emb, fc_hid, err)) return false;
            if (!emit_raw("fc_embedding.weight", "q8_0", N, N, fc_emb.data(), fc_emb.size())) return false;
            if (!emit_raw("fc_hidden.weight", "q8_0", N, N, fc_hid.data(), fc_hid.size())) return false;
        }
        if (!add_norm("attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", HC_DIM)) return false;
        if (!add_bf16_hc("attn_hyper_connection", "hc_attn")) return false;
        if (!add_q8("self_attn.q_proj.weight", "attn_q.weight", NH * 2 * HD, N)) return false;
        if (!add_q8("self_attn.k_proj.weight", "attn_k.weight", NKV * HD, N)) return false;
        if (!add_q8("self_attn.v_proj.weight", "attn_v.weight", NKV * HD, N)) return false;
        if (!add_q8("self_attn.o_proj.weight", "attn_output.weight", N, NH * HD)) return false;
        if (!add_norm("self_attn.q_norm.weight", "attn_q_norm.weight", HD)) return false;
        if (!add_norm("self_attn.k_norm.weight", "attn_k_norm.weight", HD)) return false;
        if (!add_norm("mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", HC_DIM)) return false;
        if (!add_bf16_hc("mlp_hyper_connection", "hc_ffn")) return false;
        if (!add_bf16("mlp.gate.weight", "ffn_gate_inp.weight", NE, N)) return false;
        if (!add_bf16("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight", 1, N)) return false;
        if (!add_q8("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", FF_SH, N)) return false;
        if (!add_q8("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", FF_SH, N)) return false;
        if (!add_q8("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", N, FF_SH)) return false;
        if (!add_norm("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", HC_DIM)) return false;
        if (!add_bf16("hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight", LR, HC_DIM)) return false;
        if (!add_bf16("hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight", HC_DIM, LR)) return false;

        dense_out.flush();
        if (!dense_out.good()) {
            err = "auto_pack: flush failed for MTP dense.bin";
            return false;
        }
        if (!write_text_file(tmp_dir / "dense.txt", dense_txt.str(), err)) return false;
    }

    // 2. Routed experts (experts.bin + experts.txt in NativeExpertLayout: [gate | up | down] per expert)
    size_t s_ue = 0, s_de = 0;
    const auto* t_ue = req("ffn_up_exps.weight", s_ue);
    const auto* t_de = req("ffn_down_exps.weight", s_de);
    if (!t_ue || !t_de) return false;
    if (t_ue->shape != std::vector<uint64_t>{N, FF, NE} ||
        t_de->shape != std::vector<uint64_t>{FF, N, NE}) {
        err = "auto_pack: MTP routed expert tensor shape mismatch";
        return false;
    }

    const uint32_t src_g_type = t_ge->type;
    const uint32_t src_u_type = t_ue->type;
    const uint32_t src_d_type = t_de->type;
    int gu_blk = 0, gu_bsz = 0, d_blk = 0, d_bsz = 0;
    const bool direct_native =
        (src_g_type == src_u_type) &&
        is_mtp_native_gu_type(src_g_type) &&
        is_mtp_native_d_type(src_d_type) &&
        (N % 256) == 0 &&
        ((N * FF) % 256) == 0 &&
        strata::block_geometry(src_g_type, gu_blk, gu_bsz) &&
        strata::block_geometry(src_d_type, d_blk, d_bsz) &&
        gu_blk > 0 && d_blk > 0 &&
        (N % static_cast<uint64_t>(gu_blk)) == 0 &&
        (FF % static_cast<uint64_t>(d_blk)) == 0;

    uint32_t out_gu_type = src_g_type;
    uint32_t out_d_type = src_d_type;
    uint64_t blob_bytes = 0;
    {
        std::ofstream exp_out(tmp_dir / "experts.bin", std::ios::binary | std::ios::trunc);
        if (!exp_out) {
            err = "auto_pack: cannot create " + (tmp_dir / "experts.bin").string();
            return false;
        }
        if (direct_native) {
            const uint64_t gu_row = (N / static_cast<uint64_t>(gu_blk)) * static_cast<uint64_t>(gu_bsz);
            const uint64_t d_row = (FF / static_cast<uint64_t>(d_blk)) * static_cast<uint64_t>(d_bsz);
            const uint64_t g_exp_bytes = FF * gu_row;
            const uint64_t d_exp_bytes = N * d_row;
            blob_bytes = 2 * g_exp_bytes + d_exp_bytes;
            if (strata::tensor_payload_bytes(*t_ge) != NE * g_exp_bytes ||
                strata::tensor_payload_bytes(*t_ue) != NE * g_exp_bytes ||
                strata::tensor_payload_bytes(*t_de) != NE * d_exp_bytes) {
                err = "auto_pack: MTP routed expert payload size mismatch";
                return false;
            }
            const uint8_t* g_raw = model.shard(s_ge).tensor_data(*t_ge);
            const uint8_t* u_raw = model.shard(s_ue).tensor_data(*t_ue);
            const uint8_t* d_raw = model.shard(s_de).tensor_data(*t_de);
            for (uint64_t e = 0; e < NE; ++e) {
                exp_out.write(reinterpret_cast<const char*>(g_raw + e * g_exp_bytes),
                              static_cast<std::streamsize>(g_exp_bytes));
                exp_out.write(reinterpret_cast<const char*>(u_raw + e * g_exp_bytes),
                              static_cast<std::streamsize>(g_exp_bytes));
                exp_out.write(reinterpret_cast<const char*>(d_raw + e * d_exp_bytes),
                              static_cast<std::streamsize>(d_exp_bytes));
                if (!exp_out.good()) {
                    err = "auto_pack: write failed for MTP experts.bin";
                    return false;
                }
            }
        } else {
            if ((N % 32) != 0 || (FF % 32) != 0) {
                err = "auto_pack: Q4_0 MTP expert fallback requires N % 32 == 0 and FF % 32 == 0";
                return false;
            }
            out_gu_type = kGgufQ4_0;
            out_d_type = kGgufQ4_0;
            const uint64_t gu_row = (N / 32) * 18;
            const uint64_t d_row = (FF / 32) * 18;
            blob_bytes = 2 * FF * gu_row + N * d_row;

            int gb = 0, gsz = 0, ub = 0, usz = 0, db = 0, dsz = 0;
            if (!strata::block_geometry(src_g_type, gb, gsz) ||
                !strata::block_geometry(src_u_type, ub, usz) ||
                !strata::block_geometry(src_d_type, db, dsz) ||
                gb <= 0 || ub <= 0 || db <= 0 ||
                (N % static_cast<uint64_t>(gb)) != 0 ||
                (N % static_cast<uint64_t>(ub)) != 0 ||
                (FF % static_cast<uint64_t>(db)) != 0) {
                err = "auto_pack: unsupported MTP source expert quant type or block alignment";
                return false;
            }
            const uint64_t src_g_row = (N / static_cast<uint64_t>(gb)) * static_cast<uint64_t>(gsz);
            const uint64_t src_u_row = (N / static_cast<uint64_t>(ub)) * static_cast<uint64_t>(usz);
            const uint64_t src_d_row = (FF / static_cast<uint64_t>(db)) * static_cast<uint64_t>(dsz);
            if (strata::tensor_payload_bytes(*t_ge) != NE * FF * src_g_row ||
                strata::tensor_payload_bytes(*t_ue) != NE * FF * src_u_row ||
                strata::tensor_payload_bytes(*t_de) != NE * N * src_d_row) {
                err = "auto_pack: MTP source routed expert payload size mismatch";
                return false;
            }
            const uint8_t* g_raw = model.shard(s_ge).tensor_data(*t_ge);
            const uint8_t* u_raw = model.shard(s_ue).tensor_data(*t_ue);
            const uint8_t* d_raw = model.shard(s_de).tensor_data(*t_de);

            std::vector<float> row_f32(static_cast<size_t>((std::max)(N, FF)));
            std::vector<uint8_t> row_q4(static_cast<size_t>((std::max)(gu_row, d_row)));
            for (uint64_t e = 0; e < NE; ++e) {
                const uint8_t* ge = g_raw + e * FF * src_g_row;
                const uint8_t* ue = u_raw + e * FF * src_u_row;
                const uint8_t* de = d_raw + e * N * src_d_row;
                for (uint64_t r = 0; r < FF; ++r) {
                    if (!dequant_tensor_row_to_f32(src_g_type, ge + r * src_g_row,
                                                   static_cast<int64_t>(N), row_f32.data(), err)) return false;
                    quant_q4_0_row(row_f32.data(), static_cast<int64_t>(N), row_q4.data());
                    exp_out.write(reinterpret_cast<const char*>(row_q4.data()), static_cast<std::streamsize>(gu_row));
                }
                for (uint64_t r = 0; r < FF; ++r) {
                    if (!dequant_tensor_row_to_f32(src_u_type, ue + r * src_u_row,
                                                   static_cast<int64_t>(N), row_f32.data(), err)) return false;
                    quant_q4_0_row(row_f32.data(), static_cast<int64_t>(N), row_q4.data());
                    exp_out.write(reinterpret_cast<const char*>(row_q4.data()), static_cast<std::streamsize>(gu_row));
                }
                for (uint64_t r = 0; r < N; ++r) {
                    if (!dequant_tensor_row_to_f32(src_d_type, de + r * src_d_row,
                                                   static_cast<int64_t>(FF), row_f32.data(), err)) return false;
                    quant_q4_0_row(row_f32.data(), static_cast<int64_t>(FF), row_q4.data());
                    exp_out.write(reinterpret_cast<const char*>(row_q4.data()), static_cast<std::streamsize>(d_row));
                }
                if (!exp_out.good()) {
                    err = "auto_pack: write failed for Q4_0 MTP experts.bin";
                    return false;
                }
            }
        }
        exp_out.flush();
        if (!exp_out.good()) {
            err = "auto_pack: flush failed for MTP experts.bin";
            return false;
        }
    }

    // Write experts.txt LAST (completion marker).
    {
        std::ostringstream et;
        et << "format native\n"
           << "gu_type " << out_gu_type << "\n"
           << "d_type " << out_d_type << "\n"
           << "n_expert " << NE << "\n"
           << "n_embd " << N << "\n"
           << "n_ff " << FF << "\n"
           << "blob_bytes " << blob_bytes << "\n";
        if (!write_text_file(tmp_dir / "experts.txt", et.str(), err)) return false;
    }

    if (fs::exists(target_dir, ec)) {
        std::string check_err;
        if (validate_mtp_rt_dir(target_dir.string(), check_err)) {
            return true;
        }
        fs::remove_all(target_dir, ec);
    }
    fs::rename(tmp_dir, target_dir, ec);
    if (ec) {
        std::string check_err;
        if (validate_mtp_rt_dir(target_dir.string(), check_err)) {
            return true;
        }
        err = "auto_pack: cannot publish MTP runtime dir " + target_dir.string() + ": " + ec.message();
        return false;
    }
    cleanup.active = false;
    return true;
}

} // namespace

bool is_mtp_native_gu_type(uint32_t ggml_type) {
    // Matches iq_kernels.cu STRATA_GU_FMTS, excluding NVFP4 (40) which requires a per-expert
    // scale tail in NativeExpertLayout that raw [gate | up | down] interleaving does not emit.
    switch (ggml_type) {
    case 2:   // Q4_0
    case 3:   // Q4_1
    case 6:   // Q5_0
    case 8:   // Q8_0
    case 10:  // Q2_K
    case 11:  // Q3_K
    case 12:  // Q4_K
    case 13:  // Q5_K
#if defined(STRATA_Q6K_EXPERTS)
    case 14:  // Q6_K (compiled only when STRATA_Q6K_EXPERTS is enabled)
#endif
    case 16:  // IQ2_XXS
    case 17:  // IQ2_XS
    case 18:  // IQ3_XXS
    case 19:  // IQ1_S
    case 20:  // IQ4_NL
    case 21:  // IQ3_S
    case 22:  // IQ2_S
    case 23:  // IQ4_XS
    case 29:  // IQ1_M
    case 42:  // Q2_0
    case 144: // Q1_5
    case 145: // Q1_5_GU
    case 147:
    case 148:
    case 149:
        return true;
    default:
        return false;
    }
}

bool is_mtp_native_d_type(uint32_t ggml_type) {
    // Matches iq_kernels.cu STRATA_D_FMTS, excluding NVFP4 (40).
    switch (ggml_type) {
    case 2:   // Q4_0
    case 3:   // Q4_1
    case 6:   // Q5_0
    case 7:   // Q5_1
    case 8:   // Q8_0
    case 10:  // Q2_K
    case 11:  // Q3_K
    case 12:  // Q4_K
    case 13:  // Q5_K
#if defined(STRATA_Q6K_EXPERTS)
    case 14:  // Q6_K
#endif
    case 16:  // IQ2_XXS
    case 17:  // IQ2_XS
    case 18:  // IQ3_XXS
    case 19:  // IQ1_S
    case 20:  // IQ4_NL
    case 21:  // IQ3_S
    case 22:  // IQ2_S
    case 23:  // IQ4_XS
    case 29:  // IQ1_M
    case 42:  // Q2_0
    case 144:
    case 146:
    case 147:
    case 148:
    case 149:
        return true;
    default:
        return false;
    }
}

bool validate_mtp_rt_dir(const std::string& rt_dir, std::string& err) {
    err.clear();
    const fs::path dir(rt_dir);
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        err = "MTP runtime dir not found: " + rt_dir;
        return false;
    }
    const fs::path dense_bin = dir / "dense.bin";
    const fs::path dense_txt = dir / "dense.txt";
    const fs::path exp_bin = dir / "experts.bin";
    const fs::path exp_txt = dir / "experts.txt";
    const uint64_t dense_sz = fs::file_size(dense_bin, ec);
    if (ec || dense_sz == 0) {
        err = "MTP dense.bin missing or empty in " + rt_dir;
        return false;
    }
    const uint64_t exp_sz = fs::file_size(exp_bin, ec);
    if (ec || exp_sz == 0) {
        err = "MTP experts.bin missing or empty in " + rt_dir;
        return false;
    }
    {
        std::ifstream in(dense_txt);
        if (!in) {
            err = "MTP dense.txt missing in " + rt_dir;
            return false;
        }
        std::set<std::string> names;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            std::string name, kind;
            int64_t rows = 0, cols = 0;
            uint64_t off = 0, bytes = 0;
            if (!(is >> name >> kind >> rows >> cols >> off >> bytes) ||
                rows <= 0 || cols <= 0 || bytes == 0 || off + bytes > dense_sz) {
                err = "MTP dense.txt invalid entry in " + rt_dir;
                return false;
            }
            names.insert(std::move(name));
        }
        static const char* kRequired[] = {
            "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight",
            "fc_embedding.weight",
            "fc_hidden.weight",
            "self_attn.q_proj.weight",
            "mlp.gate.weight",
            "hyper_connection_mixer.hc_norm.weight",
        };
        for (const char* req_name : kRequired) {
            if (names.count(req_name) == 0) {
                err = std::string("MTP dense.txt missing required tensor ") + req_name;
                return false;
            }
        }
    }
    {
        std::ifstream in(exp_txt);
        if (in) {
            std::string fmt;
            int64_t ne = 0, embd = 0, ff = 0;
            uint64_t blob = 0;
            uint32_t gu_type = 0, d_type = 0;
            bool have_gu = false, have_d = false;
            std::string line;
            while (std::getline(in, line)) {
                std::istringstream is(line);
                std::string k;
                if (!(is >> k)) continue;
                if (k == "format") is >> fmt;
                else if (k == "gu_type") { if (is >> gu_type) have_gu = true; }
                else if (k == "d_type") { if (is >> d_type) have_d = true; }
                else if (k == "n_expert") is >> ne;
                else if (k == "n_embd") is >> embd;
                else if (k == "n_ff") is >> ff;
                else if (k == "blob_bytes") is >> blob;
            }
            if (fmt == "native") {
                if (!have_gu || !have_d ||
                    !is_mtp_native_gu_type(gu_type) ||
                    !is_mtp_native_d_type(d_type)) {
                    err = "MTP experts.txt uses unsupported native expert quant type (gu_type=" +
                          std::to_string(gu_type) + ", d_type=" + std::to_string(d_type) + ") in " + rt_dir;
                    return false;
                }
                if (ne <= 0 || embd <= 0 || ff <= 0 || blob == 0 ||
                    static_cast<uint64_t>(ne) * blob != exp_sz) {
                    err = "MTP experts.bin size does not match experts.txt in " + rt_dir;
                    return false;
                }
            }
        }
    }
    return true;
}

bool build_mtp_rt_from_gguf(const std::vector<std::string>& shards,
                            const std::string& out_dir,
                            std::string& err) {
    err.clear();
    if (shards.empty()) {
        err = "build_mtp_rt_from_gguf: empty shard list";
        return false;
    }
    try {
        strata::GgufModel model(shards);
        return build_mtp_rt_from_loaded_model(model, fs::path(out_dir), err);
    } catch (const std::exception& e) {
        err = std::string("build_mtp_rt_from_gguf: ") + e.what();
        return false;
    }
}

bool resolve_or_build_pack(const PackResolveOptions& opt, ResolvedPack& out, std::string& err) {
    out = ResolvedPack{};
    err.clear();

    if (opt.model_gguf.empty()) {
        err = "auto_pack: model_gguf path is empty";
        return false;
    }
    if (!fs::is_regular_file(opt.model_gguf)) {
        err = "auto_pack: model GGUF not found: " + opt.model_gguf;
        return false;
    }

    try {
        out.shards = strata::gguf_split_paths(opt.model_gguf);
    } catch (const std::exception& e) {
        err = std::string("auto_pack: ") + e.what();
        return false;
    }
    if (out.shards.empty()) {
        err = "auto_pack: failed to resolve GGUF shards for " + opt.model_gguf;
        return false;
    }
    out.native_shard1 = out.shards[0];

    std::unique_ptr<strata::GgufModel> model;
    try {
        model = std::make_unique<strata::GgufModel>(out.shards);
    } catch (const std::exception& e) {
        err = std::string("auto_pack: ") + e.what();
        return false;
    }

    // Auto-resolve PLE GGUF shard (whichever shard carries per_layer_token_embd.weight).
    {
        size_t ple_shard = 0;
        if (model->find("per_layer_token_embd.weight", &ple_shard) != nullptr) {
            out.ple_gguf = out.shards[ple_shard];
        }
    }

    const fs::path model_path(out.native_shard1);
    const fs::path model_dir = model_path.parent_path();
    const std::string model_stem = strip_split_suffix_stem(model_path.filename().string());

    fs::path cache_root;
    if (!opt.cache_root.empty()) {
        cache_root = fs::path(opt.cache_root);
    } else if (const std::string env_cache = read_env_var("STRATA_PACK_CACHE"); !env_cache.empty()) {
        cache_root = fs::path(env_cache);
    } else {
        cache_root = (model_dir.empty() ? fs::current_path() : model_dir) / ".strata_pack_cache";
    }

    const std::string fp = fingerprint_model(*model, out.shards);
    const fs::path cached_pack_dir = cache_root / fp;

    // Priority 1: Explicit --pack directory.
    if (!opt.explicit_pack.empty()) {
        if (!validate_pack_matches_loaded_model(fs::path(opt.explicit_pack), *model, out.shards, err)) {
            err = "auto_pack: explicit pack '" + opt.explicit_pack + "' is invalid: " + err;
            return false;
        }
        out.pack_dir = opt.explicit_pack;
        out.auto_generated = false;
    } else {
        // Priority 2: Probe STRATA_PACK_DIR env, sibling pack/ or ../packs/, and cache_root/<fp>/.
        std::vector<fs::path> candidates;
        if (const std::string env_pack = read_env_var("STRATA_PACK_DIR"); !env_pack.empty()) {
            candidates.emplace_back(env_pack);
        }
        if (!model_dir.empty()) {
            const fs::path sibling_pack = model_dir / "pack";
            candidates.push_back(sibling_pack);
            candidates.push_back(sibling_pack / model_stem);
            {
                std::error_code ec;
                if (fs::is_directory(sibling_pack, ec)) {
                    std::vector<fs::path> subdirs;
                    for (const auto& entry : fs::directory_iterator(sibling_pack, ec)) {
                        if (entry.is_directory(ec)) subdirs.push_back(entry.path());
                    }
                    std::sort(subdirs.begin(), subdirs.end());
                    for (const auto& sd : subdirs) candidates.push_back(sd);
                }
            }
            const fs::path parent_packs = model_dir.parent_path() / "packs";
            candidates.push_back(parent_packs / model_stem);
            candidates.push_back(parent_packs);
            std::error_code ec;
            if (fs::is_directory(parent_packs, ec)) {
                std::vector<fs::path> subdirs;
                for (const auto& entry : fs::directory_iterator(parent_packs, ec)) {
                    if (entry.is_directory(ec)) subdirs.push_back(entry.path());
                }
                std::sort(subdirs.begin(), subdirs.end());
                for (const auto& sd : subdirs) candidates.push_back(sd);
            }
        }
        candidates.push_back(cached_pack_dir);

        bool found = false;
        std::set<std::string> tried;
        for (const auto& cand : candidates) {
            const std::string key = cand.lexically_normal().string();
            if (!tried.insert(key).second) continue;
            std::error_code ec;
            if (!fs::is_directory(cand, ec)) continue;
            std::string probe_err;
            if (validate_pack_matches_loaded_model(cand, *model, out.shards, probe_err)) {
                out.pack_dir = cand.string();
                out.auto_generated = false;
                found = true;
                break;
            }
        }

        // Priority 3: Build lightweight zero-expert-copy native pack atomically in cache_root/<fp>/.
        if (!found) {
            if (!build_native_pack(*model, out.shards, cached_pack_dir, err)) {
                return false;
            }
            out.pack_dir = cached_pack_dir.string();
            out.auto_generated = true;
        }
    }

    if (model_has_merged_qkv_gate(*model)) {
        out.dense_split_gguf = (fs::path(out.pack_dir) / kDenseSplitGgufName).string();
    }

    // Resolve optional draft_vocab.bin.
    if (!opt.explicit_vocab.empty()) {
        std::error_code ec;
        const uint64_t vsz = fs::file_size(opt.explicit_vocab, ec);
        if (ec || vsz < 4 || vsz % 4 != 0) {
            err = "auto_pack: invalid draft vocab file: " + opt.explicit_vocab;
            return false;
        }
        out.draft_vocab_file = opt.explicit_vocab;
    } else {
        std::vector<fs::path> vocab_candidates;
        vocab_candidates.push_back(fs::path(out.pack_dir) / "draft_vocab.bin");
        vocab_candidates.push_back(fs::path(out.pack_dir) / ".." / ".." / "dflash2" / "draft_vocab.bin");
        if (!opt.explicit_dflash2.empty()) {
            const fs::path df_dir = fs::path(opt.explicit_dflash2).parent_path();
            vocab_candidates.push_back(df_dir / "draft_vocab.bin");
            vocab_candidates.push_back(df_dir / ".." / ".." / "dflash2" / "draft_vocab.bin");
        }
        if (!opt.model_gguf.empty()) {
            const fs::path m_dir = fs::path(opt.model_gguf).parent_path();
            vocab_candidates.push_back(m_dir / "draft_vocab.bin");
            vocab_candidates.push_back(m_dir / ".." / ".." / "dflash2" / "draft_vocab.bin");
        }
        for (const auto& cand : vocab_candidates) {
            std::error_code ec;
            const uint64_t vsz = fs::file_size(cand, ec);
            if (!ec && vsz >= 4 && vsz % 4 == 0) {
                out.draft_vocab_file = fs::weakly_canonical(cand, ec).string();
                if (ec) out.draft_vocab_file = cand.string();
                break;
            }
        }
    }

    // Resolve optional DFlash2 pack (accept DF2P directly OR auto-convert DFlash2 GGUF atomically).
    if (!opt.explicit_dflash2.empty()) {
        if (!fs::is_regular_file(opt.explicit_dflash2)) {
            err = "auto_pack: DFlash2 file not found: " + opt.explicit_dflash2;
            return false;
        }
        char magic[4] = {};
        uint32_t ver = 0;
        if (!read_file_magic(opt.explicit_dflash2, magic, ver, err)) return false;

        if (std::memcmp(magic, "DF2P", 4) == 0) {
            if (!validate_df2p_file(opt.explicit_dflash2, err)) return false;
            out.dflash2_pack = opt.explicit_dflash2;
        } else if (std::memcmp(magic, "GGUF", 4) == 0) {
            std::string df_fp;
            try {
                strata::GgufFile df_gguf(opt.explicit_dflash2);
                df_fp = fingerprint_gguf_file(df_gguf, opt.explicit_dflash2);
            } catch (const std::exception& e) {
                err = std::string("auto_pack: cannot read DFlash2 GGUF: ") + e.what();
                return false;
            }
            const fs::path cached_df2p = cache_root / ("dflash2_" + df_fp + ".df2p");
            std::string check_err;
            if (!fs::is_regular_file(cached_df2p) ||
                !validate_df2p_file(cached_df2p.string(), check_err)) {
                if (!convert_dflash2_gguf_to_df2p(opt.explicit_dflash2, cached_df2p.string(), err)) {
                    return false;
                }
            }
            out.dflash2_pack = cached_df2p.string();
        } else {
            err = "auto_pack: explicit_dflash2 is neither DF2P nor GGUF: " + opt.explicit_dflash2;
            return false;
        }
    }

    // Resolve optional MTP runtime dir (explicit --mtp DIR, companion MTP GGUF, or embedded blk.<trunk>).
    if (!opt.explicit_mtp_dir.empty()) {
        if (!validate_mtp_rt_dir(opt.explicit_mtp_dir, err)) {
            err = "auto_pack: invalid explicit --mtp dir '" + opt.explicit_mtp_dir + "': " + err;
            return false;
        }
        out.mtp_dir = opt.explicit_mtp_dir;
    } else if (opt.want_mtp) {
        if (!opt.explicit_mtp_gguf.empty()) {
            if (!fs::is_regular_file(opt.explicit_mtp_gguf)) {
                err = "auto_pack: MTP GGUF not found: " + opt.explicit_mtp_gguf;
                return false;
            }
            std::vector<std::string> mtp_shards;
            try {
                mtp_shards = strata::gguf_split_paths(opt.explicit_mtp_gguf);
            } catch (const std::exception& e) {
                err = std::string("auto_pack: cannot resolve MTP GGUF shards: ") + e.what();
                return false;
            }
            std::unique_ptr<strata::GgufModel> mtp_model;
            try {
                mtp_model = std::make_unique<strata::GgufModel>(mtp_shards);
            } catch (const std::exception& e) {
                err = std::string("auto_pack: cannot open MTP GGUF: ") + e.what();
                return false;
            }
            const std::string mtp_fp = fingerprint_model(*mtp_model, mtp_shards);
            const fs::path cached_mtp_dir = cache_root / ("mtp_rt_" + mtp_fp);
            std::string check_err;
            if (!validate_mtp_rt_dir(cached_mtp_dir.string(), check_err)) {
                if (!build_mtp_rt_from_loaded_model(*mtp_model, cached_mtp_dir, err)) {
                    return false;
                }
            }
            out.mtp_dir = cached_mtp_dir.string();
        } else {
            const fs::path cached_mtp_dir = cache_root / ("mtp_rt_" + fp);
            std::string check_err;
            if (!validate_mtp_rt_dir(cached_mtp_dir.string(), check_err)) {
                if (!build_mtp_rt_from_loaded_model(*model, cached_mtp_dir, err)) {
                    return false;
                }
            }
            out.mtp_dir = cached_mtp_dir.string();
        }
    }

    return true;
}

} // namespace strata::accord
