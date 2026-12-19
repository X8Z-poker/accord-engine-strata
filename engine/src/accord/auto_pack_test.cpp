// SPDX-License-Identifier: MIT
// engine/src/accord/auto_pack_test.cpp - unit tests for strata::accord::resolve_or_build_pack,
// index.txt v4, native_experts.txt v3/v4/v5, and DF2P v1 conversion.
#include "auto_pack.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/f16_bits.hpp"

#if defined(STRATA_TEST_WITH_WEIGHT_TABLE)
#include "strata/core/weights.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-86s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        path = fs::temp_directory_path() /
               (std::string("accord-auto-pack-test-") + tag + "-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// Minimal self-contained GGUF v3 writer for unit tests (zero external deps).
struct Kv {
    std::string key;
    uint32_t type = 8; // 2=u16, 4=u32, 5=i32, 6=f32, 8=str, 9=array
    std::string s;
    uint64_t u = 0;
    float f = 0.0f;
    uint32_t elem = 4;
    std::vector<uint64_t> arr;
    std::vector<std::string> sarr;
};

Kv kv_str(const std::string& k, const std::string& v) {
    Kv r; r.key = k; r.type = 8; r.s = v; return r;
}
Kv kv_u16(const std::string& k, uint64_t v) {
    Kv r; r.key = k; r.type = 2; r.u = v; return r;
}
Kv kv_u32(const std::string& k, uint64_t v) {
    Kv r; r.key = k; r.type = 4; r.u = v; return r;
}
Kv kv_i32(const std::string& k, int32_t v) {
    Kv r; r.key = k; r.type = 5; r.u = static_cast<uint64_t>(static_cast<uint32_t>(v)); return r;
}
Kv kv_f32(const std::string& k, float v) {
    Kv r; r.key = k; r.type = 6; r.f = v; return r;
}
Kv kv_i32s(const std::string& k, std::vector<int32_t> vals) {
    Kv r; r.key = k; r.type = 9; r.elem = 5;
    for (int32_t v : vals) r.arr.push_back(static_cast<uint64_t>(static_cast<uint32_t>(v)));
    return r;
}
Kv kv_strs(const std::string& k, std::vector<std::string> vals) {
    Kv r; r.key = k; r.type = 9; r.elem = 8; r.sarr = std::move(vals); return r;
}

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;
    uint8_t seed = 1;
    std::vector<uint8_t> explicit_bytes;
};

uint8_t pattern_byte(uint8_t seed, uint64_t i) {
    return static_cast<uint8_t>((seed * 131u + i * 7u + i / 4093u) & 0xffu);
}

struct WrittenGguf {
    uint64_t data_start = 0;
    std::vector<uint64_t> offsets;
    uint64_t file_size = 0;
};

WrittenGguf write_gguf(const fs::path& path,
                       const std::vector<Kv>& kvs,
                       const std::vector<TensorSpec>& ts) {
    std::vector<uint8_t> hdr;
    auto put = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        hdr.insert(hdr.end(), b, b + n);
    };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };

    put32(0x46554747u); // "GGUF"
    put32(3u);
    put64(ts.size());
    put64(kvs.size());

    for (const auto& k : kvs) {
        puts(k.key);
        put32(k.type);
        if (k.type == 8) {
            puts(k.s);
        } else if (k.type == 2) {
            const uint16_t v = static_cast<uint16_t>(k.u);
            put(&v, 2);
        } else if (k.type == 4 || k.type == 5) {
            const uint32_t v = static_cast<uint32_t>(k.u);
            put(&v, 4);
        } else if (k.type == 6) {
            put(&k.f, 4);
        } else if (k.type == 9 && (k.elem == 4 || k.elem == 5)) {
            put32(k.elem);
            put64(k.arr.size());
            for (uint64_t v : k.arr) put32(static_cast<uint32_t>(v));
        } else if (k.type == 9 && k.elem == 8) {
            put32(8);
            put64(k.sarr.size());
            for (const auto& s : k.sarr) puts(s);
        } else {
            throw std::runtime_error("unsupported test KV type");
        }
    }

    WrittenGguf w;
    std::vector<uint64_t> sizes;
    uint64_t at = 0;
    for (const auto& t : ts) {
        strata::TensorInfo info;
        info.shape = t.shape;
        info.type = t.type;
        const bool is_placeholder = !t.shape.empty() &&
                                    std::any_of(t.shape.begin(), t.shape.end(),
                                                [](uint64_t d) { return d == 0; });
        const uint64_t nb = is_placeholder ? 0ull : strata::tensor_payload_bytes(info);
        if (!is_placeholder && nb == 0) throw std::runtime_error("bad test tensor geometry: " + t.name);
        if (!t.explicit_bytes.empty() && t.explicit_bytes.size() != nb) {
            throw std::runtime_error("explicit_bytes length mismatch: " + t.name);
        }
        puts(t.name);
        put32(static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) put64(d);
        put32(t.type);
        put64(at);
        w.offsets.push_back(at);
        sizes.push_back(nb);
        at += (nb + 31ull) & ~31ull;
    }

    const uint64_t pad_hdr = (32ull - (hdr.size() % 32ull)) % 32ull;
    hdr.insert(hdr.end(), static_cast<size_t>(pad_hdr), 0);
    w.data_start = hdr.size();

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    std::vector<uint8_t> buf;
    for (size_t i = 0; i < ts.size(); ++i) {
        const uint64_t nb = sizes[i];
        if (!ts[i].explicit_bytes.empty()) {
            out.write(reinterpret_cast<const char*>(ts[i].explicit_bytes.data()),
                      static_cast<std::streamsize>(nb));
        } else {
            buf.resize(static_cast<size_t>(nb));
            for (uint64_t j = 0; j < nb; ++j) buf[static_cast<size_t>(j)] = pattern_byte(ts[i].seed, j);
            out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(nb));
        }
        const uint64_t pad = (32ull - (nb % 32ull)) % 32ull;
        if (pad > 0) {
            const uint8_t z[32] = {};
            out.write(reinterpret_cast<const char*>(z), static_cast<std::streamsize>(pad));
        }
    }
    out.flush();
    w.file_size = fs::file_size(path);
    return w;
}

std::vector<uint8_t> make_f32_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<uint8_t> make_q8_0_const(uint64_t elems, float val) {
    const uint64_t nb = elems / 32;
    std::vector<uint8_t> out(static_cast<size_t>(nb * 34), 0);
    const float d = std::fabs(val) / 127.0f;
    const uint16_t dh = strata::kernels::f16_from_f32(d);
    const int8_t q = val >= 0.0f ? 127 : -127;
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t* p = out.data() + b * 34;
        std::memcpy(p, &dh, 2);
        std::memset(p + 2, static_cast<uint8_t>(q), 32);
    }
    return out;
}

// Replicate WeightTable::load's exact v4 row parsing logic (weights.cpp:255-307) on CPU.
struct ParsedIndex {
    int version = 0;
    int align = 0;
    uint64_t pool = 0;
    int header_tensors = 0;
    struct Row {
        int file = 0, kind = 0;
        uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
        int64_t ne0 = 0, ne1 = 0, ne2 = 0;
        int code_bits = 0, group_elems = 0;
    };
    std::map<std::string, Row> rows;
};

bool parse_weight_table_index(const fs::path& idx_path, ParsedIndex& out) {
    std::ifstream in(idx_path);
    if (!in) return false;
    std::string line;
    out.version = 3;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            int v = 0, a = 0, t = 0;
            unsigned long long p = 0;
            if (std::sscanf(line.c_str(), "# strata pack index v%d", &v) == 1) out.version = v;
            if (std::sscanf(line.c_str(), "# align %d pool %llu tensors %d", &a, &p, &t) == 3) {
                out.align = a;
                out.pool = p;
                out.header_tensors = t;
            }
            continue;
        }
        char name[256] = {};
        ParsedIndex::Row r;
        int cb = 0, cd = 0, ho = 0, sfp = 0, ak = 0;
        uint64_t cdb = 0, scb = 0, ob = 0;
        const int want = out.version >= 4 ? 20 : 19;
        const int got = out.version >= 4
            ? std::sscanf(line.c_str(),
                          "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64
                          " %" SCNd64 " %" SCNd64 " %" SCNd64 " %d %d %d %d %d"
                          " %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                          name, &r.file, &r.kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
                          &r.ne0, &r.ne1, &r.ne2, &r.code_bits, &cb, &r.group_elems, &cd, &ho,
                          &cdb, &scb, &ob, &sfp, &ak)
            : std::sscanf(line.c_str(),
                          "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64
                          " %" SCNd64 " %" SCNd64 " %d %d %d %d %d"
                          " %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                          name, &r.file, &r.kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
                          &r.ne0, &r.ne1, &r.code_bits, &cb, &r.group_elems, &cd, &ho,
                          &cdb, &scb, &ob, &sfp, &ak);
        if (got != want) return false;
        out.rows[name] = r;
    }
    return out.pool > 0 && static_cast<int>(out.rows.size()) == out.header_tensors;
}

// Replicate Dflash2Drafter::load's exact header + index parser (dflash2.cpp:193-235).
struct ParsedDf2p {
    uint32_t version = 0;
    uint32_t index_len = 0;
    int N = 0, L = 0, NH = 0, NKV = 0, HD = 0, I = 0, window = 0, rank = 0, group = 0, mask = 0;
    int64_t vocab = 0;
    float theta = 0, eps = 0;
    std::vector<int> taps;
    struct Tensor {
        std::string dtype;
        int64_t rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
    };
    std::map<std::string, Tensor> tensors;
};

bool parse_df2p_like_drafter(const fs::path& p, ParsedDf2p& out) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    uint32_t hdr[3] = {};
    in.read(reinterpret_cast<char*>(hdr), 12);
    if (!in || std::memcmp(&hdr[0], "DF2P", 4) != 0 || hdr[1] != 1) return false;
    out.version = hdr[1];
    out.index_len = hdr[2];
    std::string index(out.index_len, ' ');
    in.read(index.data(), out.index_len);
    if (!in) return false;

    const uint64_t data_off = 12ull + out.index_len;
    const uint64_t fsz = fs::file_size(p);
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256] = {}, b[64] = {}, c[256] = {};
        long long v1 = 0, v2 = 0, v3 = 0, v4 = 0;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") out.N = std::atoi(c);
            else if (key == "layers") out.L = std::atoi(c);
            else if (key == "heads") out.NH = std::atoi(c);
            else if (key == "kv_heads") out.NKV = std::atoi(c);
            else if (key == "head_dim") out.HD = std::atoi(c);
            else if (key == "inter") out.I = std::atoi(c);
            else if (key == "window") out.window = std::atoi(c);
            else if (key == "rope_theta") out.theta = static_cast<float>(std::atof(c));
            else if (key == "eps") out.eps = static_cast<float>(std::atof(c));
            else if (key == "conv_group") out.group = std::atoi(c);
            else if (key == "rank") out.rank = std::atoi(c);
            else if (key == "mask_token") out.mask = std::atoi(c);
            else if (key == "vocab") out.vocab = std::atoll(c);
            else if (key == "taps") {
                out.taps.clear();
                for (const char* q = c; *q;) {
                    out.taps.push_back(std::atoi(q));
                    while (*q && *q != ',') ++q;
                    if (*q == ',') ++q;
                }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            ParsedDf2p::Tensor t;
            t.dtype = b; t.rows = v1; t.cols = v2;
            t.off = static_cast<uint64_t>(v3); t.bytes = static_cast<uint64_t>(v4);
            if (data_off + t.off + t.bytes > fsz) return false;
            out.tensors[a] = t;
        }
    }
    return !out.tensors.empty() &&
           out.N == static_cast<int>(strata::core::kCompiledGeometry.n_embd) &&
           out.N >= 512 && out.N <= 3072 && (out.N % 512) == 0 &&
           out.HD == 128 && out.NH >= 4 && (out.NH % 4) == 0 &&
           out.NKV >= 1 && ((out.NH / 4) % out.NKV) == 0 &&
           out.rank == 256 && out.L >= 1 && out.L <= 8 && out.window >= 1 && out.window + 16 <= 2064;
}

void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v && v[0]) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

// ---- Test 1 & 2: Multi-shard split model auto-pack + WeightTable & expert_layout compatibility ----
void test_split_model_auto_pack() {
    std::printf("1. Multi-shard split model auto-pack (index.txt v4 + native_experts.txt v4 + PLE)\n");
    TempDir tmp("split");
    const fs::path model_dir = tmp.path / "models";
    const fs::path cache_dir = tmp.path / "cache";
    fs::create_directories(model_dir);

    constexpr uint64_t H = static_cast<uint64_t>(strata::core::kCompiledGeometry.n_embd);
    constexpr uint64_t FF = static_cast<uint64_t>(strata::core::kCompiledGeometry.n_ff);
    constexpr uint64_t NE = 2;
    const uint32_t Q4_K = 12, Q5_1 = 7, Q5_K = 13, Q8_0 = 8, F32 = 0, BF16 = 30;

    const fs::path shard1 = model_dir / "qwen38-00001-of-00002.gguf";
    const fs::path shard2 = model_dir / "qwen38-00002-of-00002.gguf";

    // Build exact test values for conversion verification.
    std::vector<float> router_f32(H * NE, 0.25f); // exact in BF16 (0x3e80)
    std::vector<float> norm_f32(H, 1.5f);
    std::vector<float> ple_conv_f32(64, 0.5f);
    std::vector<uint8_t> hc_q8 = make_q8_0_const(H * 4, 0.5f);

    // Total tensors across both shards = 15 (9 in shard1, 6 in shard2).
    const std::vector<TensorSpec> t1 = {
        {"token_embd.weight", {H, 32}, Q8_0, 1, {}},
        {"blk.0.hc_attn_norm.weight", {H}, F32, 2, make_f32_bytes(norm_f32)},
        {"blk.0.hc_attn_down.weight", {H, 4}, Q8_0, 3, hc_q8},
        {"blk.0.attn_qkv.weight", {H, 64}, Q8_0, 4, {}},
        {"blk.0.ffn_gate_inp.weight", {H, NE}, F32, 5, make_f32_bytes(router_f32)},
        {"blk.0.ffn_gate_exps.weight", {H, FF, NE}, Q4_K, 11, {}},
        {"blk.0.ffn_up_exps.weight", {H, FF, NE}, Q4_K, 12, {}},
        {"blk.0.ffn_down_exps.weight", {FF, H, NE}, Q5_1, 13, {}},
        // Layer 1's down in shard 1, gate & up in shard 2 -> forces native_experts.txt v4!
        {"blk.1.ffn_down_exps.weight", {FF, H, NE}, Q8_0, 23, {}},
    };
    const std::vector<TensorSpec> t2 = {
        {"blk.1.ffn_gate_inp.weight", {H, NE}, BF16, 6, {}},
        {"blk.1.ple_key.weight", {H, 4}, Q8_0, 7, {}},
        {"blk.1.ple_conv1d.weight", {64}, F32, 8, make_f32_bytes(ple_conv_f32)},
        {"blk.1.ffn_gate_exps.weight", {H, FF, NE}, Q5_K, 21, {}},
        {"blk.1.ffn_up_exps.weight", {H, FF, NE}, Q5_K, 22, {}},
        {"per_layer_token_embd.weight", {64, 16}, Q8_0, 9, {}},
    };

    const uint64_t total_tensors = t1.size() + t2.size();
    const auto w1 = write_gguf(shard1, {
        kv_str("general.architecture", "qwen4exp"),
        kv_u16("split.no", 0), kv_u16("split.count", 2), kv_i32("split.tensors.count", static_cast<int32_t>(total_tensors)),
    }, t1);
    const auto w2 = write_gguf(shard2, {
        kv_u16("split.no", 1), kv_u16("split.count", 2), kv_i32("split.tensors.count", static_cast<int32_t>(total_tensors)),
    }, t2);

    strata::accord::PackResolveOptions opt;
    opt.model_gguf = shard2.string(); // Pass shard 2 to verify gguf_split_paths resolves shard 1 first!
    opt.cache_root = cache_dir.string();

    strata::accord::ResolvedPack res;
    std::string err;
    const bool ok = strata::accord::resolve_or_build_pack(opt, res, err);
    check(ok, "resolve_or_build_pack builds split native pack" + (ok ? "" : ": " + err));
    if (!ok) return;

    check(res.auto_generated, "first call marks auto_generated = true");
    check(res.shards.size() == 2 && res.native_shard1 == shard1.string(),
          "resolved shards in order with shard 1 as native_shard1");
    check(res.ple_gguf == shard2.string(),
          "ple_gguf auto-resolved to shard 2 holding per_layer_token_embd.weight");
    check(res.dense_split_gguf.empty() && !fs::exists(fs::path(res.pack_dir) / "dense_split.gguf"),
          "non-merged model leaves dense_split_gguf empty and writes no dense_split.gguf");
    check(!fs::exists(fs::path(res.pack_dir) / "experts.bin"),
          "zero routed experts copied (no experts.bin on disk)");

    // Verify dense.bin is tiny (only small control/float tensors, no experts/PLE/native matrices).
    const uint64_t dense_size = fs::file_size(fs::path(res.pack_dir) / "dense.bin");
    check(dense_size > 0 && dense_size < 256 * 1024,
          "dense.bin contains only small control tensors (" + std::to_string(dense_size) + " B)");

    // Verify index.txt v4 parsing compatibility with WeightTable::load.
    ParsedIndex pi;
    check(parse_weight_table_index(fs::path(res.pack_dir) / "index.txt", pi),
          "index.txt parses cleanly with WeightTable v4 20-column sscanf");
    check(pi.version == 4 && pi.align == 64, "index.txt header is v4, align 64");
    check(pi.rows.count("per_layer_token_embd.weight") == 0 &&
          pi.rows.count("blk.0.ffn_gate_exps.weight") == 0,
          "PLE table and routed experts excluded from index.txt");
    check(pi.rows["blk.0.attn_qkv.weight"].code_bits == 8 &&
          pi.rows["blk.0.attn_qkv.weight"].dst_bytes == 0 &&
          pi.rows["blk.1.ple_key.weight"].code_bits == 8 &&
          pi.rows["blk.1.ple_key.weight"].dst_bytes == 0 &&
          pi.rows["token_embd.weight"].code_bits == 8 &&
          pi.rows["token_embd.weight"].dst_bytes == 0,
          "quantized native projections & Q8_0 PLE key are shape-only (code_bits=8, dst_bytes=0)");
    check(pi.rows["blk.0.hc_attn_norm.weight"].kind == 2 &&
          pi.rows["blk.0.hc_attn_down.weight"].kind == 4 &&
          pi.rows["blk.0.ffn_gate_inp.weight"].kind == 4 &&
          pi.rows["blk.1.ffn_gate_inp.weight"].kind == 4 &&
          pi.rows["blk.1.ple_conv1d.weight"].kind == 3 &&
          pi.rows["blk.1.ple_conv1d.weight"].src_bytes == 64 * 4 &&
          pi.rows["blk.1.ple_conv1d.weight"].dst_bytes == 64 * 2,
          "dense control tensors have exact engine kinds (F32=2, BF16=4, F16InF32=3)");

#if defined(STRATA_TEST_WITH_WEIGHT_TABLE)
    {
        std::set<std::string> shape_only;
        std::string werr;
        check(strata::core::WeightTable::index_shape_only(res.pack_dir, shape_only, werr) &&
              shape_only.count("blk.0.attn_qkv.weight") == 1 &&
              shape_only.count("blk.1.ple_key.weight") == 1 &&
              shape_only.count("token_embd.weight") == 1 &&
              shape_only.count("blk.0.hc_attn_down.weight") == 0,
              "WeightTable::index_shape_only matches native vs dense rows");
        uint64_t pool = 0;
        check(strata::core::WeightTable::pool_bytes(res.pack_dir, pool, werr, &shape_only) &&
              pool == pi.pool,
              "WeightTable::pool_bytes matches index.txt pool");
        int cb = -1;
        check(strata::core::WeightTable::index_code_bits(res.pack_dir, "blk.1.ple_key.weight", cb, werr) && cb == 8,
              "WeightTable::index_code_bits returns 8 for native PLE key");
    }
#endif

    // Verify BF16 conversion bytes in dense.bin for F32 router (0.25f -> 0x3e80).
    {
        const auto& rrow = pi.rows["blk.0.ffn_gate_inp.weight"];
        std::ifstream df(fs::path(res.pack_dir) / "dense.bin", std::ios::binary);
        df.seekg(static_cast<std::streamoff>(rrow.src_off));
        std::vector<uint16_t> got(static_cast<size_t>(rrow.src_bytes / 2));
        df.read(reinterpret_cast<char*>(got.data()), static_cast<std::streamsize>(rrow.src_bytes));
        bool all_ok = got.size() == H * NE;
        for (uint16_t v : got) {
            if (v != 0x3e80u) { all_ok = false; break; }
        }
        check(all_ok, "F32 router converted to exact BF16 (0.25 -> 0x3e80) in dense.bin");
    }

    // Verify native_experts.txt loads cleanly through Strata's own expert_layout_load!
    {
        std::string lerr;
        const bool lok = strata::kernels::cpu::expert_layout_load(res.pack_dir, 2, 512, lerr);
        check(lok, "strata::kernels::cpu::expert_layout_load accepts generated native_experts.txt" +
                       (lok ? "" : ": " + lerr));
        if (lok) {
            const auto& L = strata::kernels::cpu::expert_layout();
            check(L.native && L.version == 4 && L.n_layers == 2 && L.n_expert == NE,
                  "ExpertLayout: native=true, version=4 (split layer), n_layers=2, n_expert=2");
            check(L.fmt[0].gu_type == static_cast<int>(Q4_K) && L.fmt[0].d_type == static_cast<int>(Q5_1) &&
                  L.fmt[1].gu_type == static_cast<int>(Q5_K) && L.fmt[1].d_type == static_cast<int>(Q8_0),
                  "ExpertLayout: per-layer quant types match shards");
            check(L.gguf_off[0] == w1.data_start + w1.offsets[5] &&
                  L.gguf_off[1] == w1.data_start + w1.offsets[6] &&
                  L.gguf_off[2] == w1.data_start + w1.offsets[7] &&
                  L.gguf_off[3] == w2.data_start + w2.offsets[3] &&
                  L.gguf_off[4] == w2.data_start + w2.offsets[4] &&
                  L.gguf_off[5] == w1.data_start + w1.offsets[8],
                  "ExpertLayout: absolute per-role GGUF byte offsets match both shards");
            check(L.gguf_file[0].empty() && L.gguf_file[1].empty() && L.gguf_file[2].empty() &&
                  L.gguf_file[3] == shard2.filename().string() &&
                  L.gguf_file[4] == shard2.filename().string() &&
                  L.gguf_file[5].empty(),
                  "ExpertLayout: v4 per-role shard column maps layer 1 gate/up->shard2, down->shard1");
        }
    }

    // Second call must hit cache (auto_generated == false) and return same pack_dir.
    {
        strata::accord::ResolvedPack res2;
        std::string err2;
        const bool ok2 = strata::accord::resolve_or_build_pack(opt, res2, err2);
        check(ok2 && !res2.auto_generated && res2.pack_dir == res.pack_dir,
              "second resolve_or_build_pack reuses cached pack (auto_generated=false)");
    }

    // Priority 1: explicit_pack valid & invalid rejection.
    {
        strata::accord::PackResolveOptions opt_exp = opt;
        opt_exp.explicit_pack = res.pack_dir;
        strata::accord::ResolvedPack res_exp;
        std::string e3;
        check(strata::accord::resolve_or_build_pack(opt_exp, res_exp, e3) &&
              res_exp.pack_dir == res.pack_dir && !res_exp.auto_generated,
              "Priority 1: valid explicit_pack accepted");

        opt_exp.explicit_pack = (tmp.path / "nonexistent_pack").string();
        check(!strata::accord::resolve_or_build_pack(opt_exp, res_exp, e3),
              "Priority 1: invalid explicit_pack fails loudly");
    }

    // Priority 2: STRATA_PACK_DIR env probe beats cache dir.
    {
        const fs::path env_pack = tmp.path / "env_pack_copy";
        fs::copy(res.pack_dir, env_pack, fs::copy_options::recursive);
        set_env("STRATA_PACK_DIR", env_pack.string().c_str());
        strata::accord::ResolvedPack res_env;
        std::string e4;
        const bool ok4 = strata::accord::resolve_or_build_pack(opt, res_env, e4);
        set_env("STRATA_PACK_DIR", "");
        check(ok4 && !res_env.auto_generated && res_env.pack_dir == env_pack.string(),
              "Priority 2: STRATA_PACK_DIR env pack picked before cache");
    }

    // Corrupt/mismatched cached pack is rejected by validator.
    {
        const fs::path bad_pack = tmp.path / "bad_pack";
        fs::copy(res.pack_dir, bad_pack, fs::copy_options::recursive);
        // Truncate dense.bin so validation catches it.
        std::ofstream(bad_pack / "dense.bin", std::ios::binary | std::ios::trunc) << "x";
        std::string verr;
        check(!strata::accord::validate_pack_matches_model(bad_pack.string(), res.shards, verr),
              "validator rejects truncated dense.bin");
    }
}

// ---- Test 3: DFlash2 GGUF -> DF2P v1 conversion (both dflash.* and community naming) ----
void test_dflash2_gguf_to_df2p() {
    std::printf("2. DFlash2 GGUF -> DF2P v1 conversion & Dflash2Drafter::load layout parity\n");
    TempDir tmp("df2p");
    const fs::path cache_dir = tmp.path / "cache";

    // Match compiled geometry (Flash-Next: N=2560 NH=32 NKV=8; q4_lite: N=2048 NH=16 NKV=2),
    // with L=1 and small vocab=64 so the test runs in milliseconds!
    constexpr uint64_t N = static_cast<uint64_t>(strata::core::kCompiledGeometry.n_embd);
    constexpr uint64_t NH = (N == 2048) ? 16 : 32;
    constexpr uint64_t NKV = (N == 2048) ? 2 : 8;
    constexpr uint64_t HD = 128, I = 512, RANK = 256, VOCAB = 64;
    const std::vector<int32_t> kTaps =
        (strata::core::kCompiledGeometry.n_layers == 40)
            ? std::vector<int32_t>{19, 23, 27, 31, 35}
            : std::vector<int32_t>{5, 15, 25, 35, 45};
    const std::vector<int> kTapsInt(kTaps.begin(), kTaps.end());
    constexpr uint64_t CONV_K = 2, CONV_G = 16;
    constexpr uint64_t DYN_OUT = 2 * CONV_K * (N / CONV_G); // 640
    const uint32_t F32 = 0, Q4_0 = 2, Q8_0 = 8, BF16 = 30;

    auto make_bf16_const = [](uint64_t elems, float v) {
        std::vector<uint8_t> out(static_cast<size_t>(elems * 2));
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        const uint16_t h = static_cast<uint16_t>(u >> 16);
        for (uint64_t i = 0; i < elems; ++i) std::memcpy(out.data() + i * 2, &h, 2);
        return out;
    };

    // Case A: `dflash.*` naming with Q8_0 fc/selector + Q4_0 layers + Q4_0 codebooks.
    const fs::path gguf_a = tmp.path / "dflash2_exp.gguf";
    const std::vector<TensorSpec> ts_a = {
        {"dflash.fc.weight", {5 * N, N}, Q8_0, 10, {}},
        {"dflash.hidden_norm.weight", {N}, F32, 11, {}},
        {"dflash.norm.weight", {N}, BF16, 12, make_bf16_const(N, 1.0f)}, // BF16 norm -> widened to F32
        {"dflash.blk.0.attn_q.weight", {N, NH * HD}, Q4_0, 20, {}},
        {"dflash.blk.0.attn_k.weight", {N, NKV * HD}, Q4_0, 21, {}},
        {"dflash.blk.0.attn_v.weight", {N, NKV * HD}, Q4_0, 22, {}},
        {"dflash.blk.0.attn_output.weight", {NH * HD, N}, Q4_0, 23, {}},
        {"dflash.blk.0.ffn_gate.weight", {N, I}, Q4_0, 24, {}},
        {"dflash.blk.0.ffn_up.weight", {N, I}, Q4_0, 25, {}},
        {"dflash.blk.0.ffn_down.weight", {I, N}, Q4_0, 26, {}},
        {"dflash.blk.0.attn_conv_proj.weight", {N, DYN_OUT}, Q4_0, 27, {}},
        {"dflash.blk.0.mlp_conv_proj.weight", {N, DYN_OUT}, Q4_0, 28, {}},
        {"dflash.blk.0.attn_norm.weight", {N}, F32, 29, {}},
        {"dflash.blk.0.ffn_norm.weight", {N}, F32, 30, {}},
        {"dflash.blk.0.attn_q_norm.weight", {HD}, F32, 31, {}},
        {"dflash.blk.0.attn_k_norm.weight", {HD}, F32, 32, {}},
        {"dflash.blk.0.attn_conv_base.weight", {N, CONV_K, 2}, F32, 33, {}},
        {"dflash.blk.0.mlp_conv_base.weight", {N, CONV_K, 2}, F32, 34, {}},
        {"dflash.selector.hidden_proj.weight", {N, RANK}, Q8_0, 40, {}},
        {"dflash.selector.pred_codebook.weight", {RANK, VOCAB}, Q4_0, 41, {}},
        {"dflash.selector.succ_codebook.weight", {RANK, VOCAB}, Q4_0, 42, {}},
    };
    write_gguf(gguf_a, {
        kv_str("general.architecture", "dflash"),
        kv_u32("dflash.block_count", 1),
        kv_u32("dflash.embedding_length", N),
        kv_u32("dflash.feed_forward_length", I),
        kv_u32("dflash.attention.head_count", NH),
        kv_u32("dflash.attention.head_count_kv", NKV),
        kv_u32("dflash.attention.key_length", HD),
        kv_u32("dflash.attention.sliding_window", 2048),
        kv_f32("dflash.rope.freq_base", 10000000.0f),
        kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f),
        kv_u32("dflash.block_size", 8),
        kv_u32("dflash.conv_group_size", CONV_G),
        kv_u32("dflash.conv_kernel_size", CONV_K),
        kv_u32("dflash.selector_rank", RANK),
        kv_u32("dflash.selector_top_k", 16),
        kv_u32("dflash.mask_token_id", 248070),
        kv_i32s("dflash.target_layers", kTaps),
    }, ts_a);

    const fs::path df2p_a = cache_dir / "out_a.df2p";
    std::string err;
    const bool ok_a = strata::accord::convert_dflash2_gguf_to_df2p(gguf_a.string(), df2p_a.string(), err);
    check(ok_a, "convert_dflash2_gguf_to_df2p (dflash.* Q4_0+selq4)" + (ok_a ? "" : ": " + err));
    if (!ok_a) return;

    ParsedDf2p parsed;
    check(parse_df2p_like_drafter(df2p_a, parsed),
          "DF2P v1 parses cleanly with Dflash2Drafter::load header/index rules");
    check((12u + parsed.index_len) % 4096u == 0,
          "DF2P data section starts on a 4096-byte boundary");
    check(parsed.N == static_cast<int>(N) && parsed.L == 1 && parsed.NH == static_cast<int>(NH) &&
          parsed.NKV == static_cast<int>(NKV) &&
          parsed.HD == 128 && parsed.rank == 256 && parsed.window == 2048 &&
          parsed.mask == 248070 && parsed.vocab == static_cast<int64_t>(VOCAB) &&
          parsed.taps == kTapsInt,
          "DF2P cfg keys match compiled geometry & taps");
    check(parsed.tensors.size() == 21, "DF2P contains all 21 tensors for L=1");
    check(parsed.tensors["fc.weight"].dtype == "q8_0" &&
          parsed.tensors["fc.weight"].rows == static_cast<int64_t>(N) &&
          parsed.tensors["fc.weight"].cols == static_cast<int64_t>(5 * N) &&
          parsed.tensors["layers.0.self_attn.q_proj.weight"].dtype == "q4_0" &&
          parsed.tensors["layers.0.attention_conv.base_kernel"].dtype == "f32" &&
          parsed.tensors["layers.0.attention_conv.base_kernel"].rows == 4 &&
          parsed.tensors["layers.0.attention_conv.base_kernel"].cols == static_cast<int64_t>(N) &&
          parsed.tensors["norm.weight"].dtype == "f32" &&
          parsed.tensors["candidate_selector.predecessor_codebook"].dtype == "q4_0" &&
          parsed.tensors["candidate_selector.successor_codebook"].dtype == "q4_0",
          "DF2P tensor names, dtypes, and shapes match Dflash2Drafter expectations");

    bool all_aligned = true;
    for (const auto& [tname, t] : parsed.tensors) {
        if (t.off % 256 != 0) all_aligned = false;
    }
    check(all_aligned, "every DF2P tensor offset is 256-byte aligned");

    // Verify verbatim Q4_0 codebook bytes match source GGUF byte-for-byte.
    {
        strata::GgufFile gsrc(gguf_a.string());
        const auto* src_t = gsrc.find("dflash.selector.pred_codebook.weight");
        const auto& dst_t = parsed.tensors["candidate_selector.predecessor_codebook"];
        std::ifstream fdf(df2p_a, std::ios::binary);
        fdf.seekg(static_cast<std::streamoff>(12u + parsed.index_len + dst_t.off));
        std::vector<uint8_t> got(static_cast<size_t>(dst_t.bytes));
        fdf.read(reinterpret_cast<char*>(got.data()), static_cast<std::streamsize>(got.size()));
        check(got.size() == strata::tensor_payload_bytes(*src_t) &&
              std::memcmp(got.data(), gsrc.tensor_data(*src_t), got.size()) == 0,
              "Q4_0 selector codebook copied verbatim byte-for-byte into DF2P");
    }

    // Case B: community unprefixed naming (`blk.0.*`, `selector_predecessor.weight`, BF16 codebooks)
    // INCLUDING 0-dim placeholder tensors (`token_embd.weight`, `output.weight`) as exported by llama.cpp.
    const fs::path gguf_b = tmp.path / "dflash2_community.gguf";
    const std::vector<TensorSpec> ts_b = {
        {"token_embd.weight", {N, 0}, BF16, 1, {}},
        {"output.weight", {N, 0}, BF16, 2, {}},
        {"fc.weight", {5 * N, N}, Q4_0, 10, {}},
        {"enc.output_norm.weight", {N}, F32, 11, {}},
        {"output_norm.weight", {N}, F32, 12, {}},
        {"blk.0.attn_q.weight", {N, NH * HD}, Q4_0, 20, {}},
        {"blk.0.attn_k.weight", {N, NKV * HD}, Q4_0, 21, {}},
        {"blk.0.attn_v.weight", {N, NKV * HD}, Q4_0, 22, {}},
        {"blk.0.attn_output.weight", {NH * HD, N}, Q4_0, 23, {}},
        {"blk.0.ffn_gate.weight", {N, I}, Q4_0, 24, {}},
        {"blk.0.ffn_up.weight", {N, I}, Q4_0, 25, {}},
        {"blk.0.ffn_down.weight", {I, N}, Q4_0, 26, {}},
        {"blk.0.attn_conv_proj.weight", {N, DYN_OUT}, Q4_0, 27, {}},
        {"blk.0.ffn_conv_proj.weight", {N, DYN_OUT}, Q4_0, 28, {}},
        {"blk.0.attn_norm.weight", {N}, F32, 29, {}},
        {"blk.0.ffn_norm.weight", {N}, F32, 30, {}},
        {"blk.0.attn_q_norm.weight", {HD}, F32, 31, {}},
        {"blk.0.attn_k_norm.weight", {HD}, F32, 32, {}},
        {"blk.0.attn_conv_base", {N, CONV_K, 2}, F32, 33, {}},
        {"blk.0.ffn_conv_base", {N, CONV_K, 2}, F32, 34, {}},
        {"selector_hidden.weight", {N, RANK}, Q4_0, 40, {}},
        {"selector_predecessor.weight", {RANK, VOCAB}, BF16, 41, {}},
        {"selector_successor.weight", {RANK, VOCAB}, BF16, 42, {}},
    };
    write_gguf(gguf_b, {
        kv_str("general.architecture", "dflash"),
        kv_u32("dflash.mask_token_id", 248070),
    }, ts_b);

    const fs::path df2p_b = cache_dir / "out_b.df2p";
    const bool ok_b = strata::accord::convert_dflash2_gguf_to_df2p(gguf_b.string(), df2p_b.string(), err);
    check(ok_b, "convert_dflash2_gguf_to_df2p (community unprefixed + BF16 codebooks)" +
                    (ok_b ? "" : ": " + err));
    ParsedDf2p parsed_b;
    check(ok_b && parse_df2p_like_drafter(df2p_b, parsed_b) &&
          parsed_b.tensors["candidate_selector.predecessor_codebook"].dtype == "bf16" &&
          parsed_b.tensors["candidate_selector.successor_codebook"].dtype == "bf16",
          "community GGUF with BF16 codebooks preserves bf16 selector codebooks");

    // End-to-end via resolve_or_build_pack: both GGUF auto-conversion AND DF2P passthrough!
    constexpr uint64_t M_FF = static_cast<uint64_t>(strata::core::kCompiledGeometry.n_ff);
    const fs::path tiny_model = tmp.path / "tiny_model.gguf";
    write_gguf(tiny_model, {kv_str("general.architecture", "qwen4exp")}, {
        {"blk.0.hc_attn_norm.weight", {N}, F32, 1, {}},
        {"blk.0.ffn_gate_inp.weight", {N, 2}, BF16, 2, {}},
        {"blk.0.ffn_gate_exps.weight", {N, M_FF, 2}, Q8_0, 3, {}},
        {"blk.0.ffn_up_exps.weight", {N, M_FF, 2}, Q8_0, 4, {}},
        {"blk.0.ffn_down_exps.weight", {M_FF, N, 2}, Q8_0, 5, {}},
    });
    strata::accord::PackResolveOptions opt;
    opt.model_gguf = tiny_model.string();
    opt.cache_root = cache_dir.string();
    opt.explicit_dflash2 = gguf_a.string();

    strata::accord::ResolvedPack res1;
    const bool r1 = strata::accord::resolve_or_build_pack(opt, res1, err);
    check(r1 && !res1.dflash2_pack.empty() && fs::is_regular_file(res1.dflash2_pack),
          "resolve_or_build_pack auto-converts DFlash2 GGUF to cached .df2p");

    opt.explicit_dflash2 = df2p_a.string();
    strata::accord::ResolvedPack res2;
    const bool r2 = strata::accord::resolve_or_build_pack(opt, res2, err);
    check(r2 && res2.dflash2_pack == df2p_a.string(),
          "resolve_or_build_pack passes existing DF2P v1 pack through directly");

    // Case C: BF16 matrix -> Q8_0 conversion + transposed BF16 codebooks -> Q4_0.
    const fs::path gguf_c = tmp.path / "dflash2_bf16_transposed.gguf";
    const std::vector<TensorSpec> ts_c = {
        {"dflash.fc.weight", {5 * N, N}, BF16, 10, make_bf16_const(5 * N * N, 0.125f)},
        {"dflash.hidden_norm.weight", {N}, F32, 11, {}},
        {"dflash.norm.weight", {N}, F32, 12, {}},
        {"dflash.blk.0.attn_q.weight", {N, NH * HD}, Q4_0, 20, {}},
        {"dflash.blk.0.attn_k.weight", {N, NKV * HD}, Q4_0, 21, {}},
        {"dflash.blk.0.attn_v.weight", {N, NKV * HD}, Q4_0, 22, {}},
        {"dflash.blk.0.attn_output.weight", {NH * HD, N}, Q4_0, 23, {}},
        {"dflash.blk.0.ffn_gate.weight", {N, I}, Q4_0, 24, {}},
        {"dflash.blk.0.ffn_up.weight", {N, I}, Q4_0, 25, {}},
        {"dflash.blk.0.ffn_down.weight", {I, N}, Q4_0, 26, {}},
        {"dflash.blk.0.attn_conv_proj.weight", {N, DYN_OUT}, Q4_0, 27, {}},
        {"dflash.blk.0.mlp_conv_proj.weight", {N, DYN_OUT}, Q4_0, 28, {}},
        {"dflash.blk.0.attn_norm.weight", {N}, F32, 29, {}},
        {"dflash.blk.0.ffn_norm.weight", {N}, F32, 30, {}},
        {"dflash.blk.0.attn_q_norm.weight", {HD}, F32, 31, {}},
        {"dflash.blk.0.attn_k_norm.weight", {HD}, F32, 32, {}},
        {"dflash.blk.0.attn_conv_base.weight", {N, CONV_K, 2}, F32, 33, {}},
        {"dflash.blk.0.mlp_conv_base.weight", {N, CONV_K, 2}, F32, 34, {}},
        {"dflash.selector.hidden_proj.weight", {N, RANK}, BF16, 40, make_bf16_const(N * RANK, 0.25f)},
        // Transposed codebook shape [VOCAB, RANK] in GGUF order:
        {"dflash.selector.pred_codebook.weight", {VOCAB, RANK}, BF16, 41, make_bf16_const(VOCAB * RANK, 0.5f)},
        {"dflash.selector.succ_codebook.weight", {VOCAB, RANK}, BF16, 42, make_bf16_const(VOCAB * RANK, -0.5f)},
    };
    write_gguf(gguf_c, {
        kv_str("general.architecture", "dflash"),
        kv_u32("dflash.block_count", 1),
        kv_u32("dflash.mask_token_id", 248070),
        kv_i32s("dflash.target_layers", kTaps),
    }, ts_c);
    const fs::path df2p_c = cache_dir / "out_c.df2p";
    const bool ok_c = strata::accord::convert_dflash2_gguf_to_df2p(gguf_c.string(), df2p_c.string(), err);
    ParsedDf2p parsed_c;
    check(ok_c && parse_df2p_like_drafter(df2p_c, parsed_c) &&
          parsed_c.tensors["fc.weight"].dtype == "q8_0" &&
          parsed_c.tensors["candidate_selector.predecessor_codebook"].dtype == "q4_0" &&
          parsed_c.tensors["candidate_selector.predecessor_codebook"].rows == static_cast<int64_t>(VOCAB) &&
          parsed_c.tensors["candidate_selector.predecessor_codebook"].cols == static_cast<int64_t>(RANK),
          "BF16 matrix -> Q8_0 and transposed [VOCAB, RANK] codebook -> Q4_0 [VOCAB x RANK]");

    // Reject bad magic / truncated DF2P.
    const fs::path bad_df2 = tmp.path / "bad.df2p";
    std::ofstream(bad_df2, std::ios::binary) << "NOT_DF2P_AT_ALL";
    opt.explicit_dflash2 = bad_df2.string();
    check(!strata::accord::resolve_or_build_pack(opt, res2, err),
          "resolve_or_build_pack rejects invalid DFlash2 magic");

    // Reject DF2P GGUF whose hidden width disagrees with compiled geometry.
    {
        constexpr uint64_t BAD_N = (N == 2048) ? 2560 : 2048;
        constexpr uint64_t BAD_NH = (BAD_N == 2048) ? 16 : 32;
        constexpr uint64_t BAD_NKV = (BAD_N == 2048) ? 2 : 8;
        constexpr uint64_t BAD_DYN = 2 * CONV_K * (BAD_N / CONV_G);
        const fs::path bad_geo_gguf = tmp.path / "dflash2_wrong_geo.gguf";
        const std::vector<TensorSpec> ts_bad = {
            {"dflash.fc.weight", {5 * BAD_N, BAD_N}, Q8_0, 10, {}},
            {"dflash.hidden_norm.weight", {BAD_N}, F32, 11, {}},
            {"dflash.norm.weight", {BAD_N}, F32, 12, {}},
            {"dflash.blk.0.attn_q.weight", {BAD_N, BAD_NH * HD}, Q4_0, 20, {}},
            {"dflash.blk.0.attn_k.weight", {BAD_N, BAD_NKV * HD}, Q4_0, 21, {}},
            {"dflash.blk.0.attn_v.weight", {BAD_N, BAD_NKV * HD}, Q4_0, 22, {}},
            {"dflash.blk.0.attn_output.weight", {BAD_NH * HD, BAD_N}, Q4_0, 23, {}},
            {"dflash.blk.0.ffn_gate.weight", {BAD_N, I}, Q4_0, 24, {}},
            {"dflash.blk.0.ffn_up.weight", {BAD_N, I}, Q4_0, 25, {}},
            {"dflash.blk.0.ffn_down.weight", {I, BAD_N}, Q4_0, 26, {}},
            {"dflash.blk.0.attn_conv_proj.weight", {BAD_N, BAD_DYN}, Q4_0, 27, {}},
            {"dflash.blk.0.mlp_conv_proj.weight", {BAD_N, BAD_DYN}, Q4_0, 28, {}},
            {"dflash.blk.0.attn_norm.weight", {BAD_N}, F32, 29, {}},
            {"dflash.blk.0.ffn_norm.weight", {BAD_N}, F32, 30, {}},
            {"dflash.blk.0.attn_q_norm.weight", {HD}, F32, 31, {}},
            {"dflash.blk.0.attn_k_norm.weight", {HD}, F32, 32, {}},
            {"dflash.blk.0.attn_conv_base.weight", {BAD_N, CONV_K, 2}, F32, 33, {}},
            {"dflash.blk.0.mlp_conv_base.weight", {BAD_N, CONV_K, 2}, F32, 34, {}},
            {"dflash.selector.hidden_proj.weight", {BAD_N, RANK}, Q8_0, 40, {}},
            {"dflash.selector.pred_codebook.weight", {RANK, VOCAB}, Q4_0, 41, {}},
            {"dflash.selector.succ_codebook.weight", {RANK, VOCAB}, Q4_0, 42, {}},
        };
        write_gguf(bad_geo_gguf, {
            kv_str("general.architecture", "dflash"),
            kv_u32("dflash.block_count", 1),
            kv_u32("dflash.embedding_length", BAD_N),
            kv_u32("dflash.attention.head_count", BAD_NH),
            kv_u32("dflash.attention.head_count_kv", BAD_NKV),
            kv_u32("dflash.attention.key_length", HD),
            kv_i32s("dflash.target_layers", kTaps),
        }, ts_bad);
        std::string gerr;
        check(!strata::accord::convert_dflash2_gguf_to_df2p(
                  bad_geo_gguf.string(), (cache_dir / "bad_geo.df2p").string(), gerr),
              "convert_dflash2_gguf_to_df2p rejects DFlash2 geometry mismatched with compiled shape");
    }
}

// ---- Test 4: Hadamard v5 pack compatibility with expert_layout_load ----
void test_hadamard_v5_pack() {
    std::printf("3. Hadamard-folded GGUF -> native_experts.txt v5 + hadamard.txt v1\n");
    TempDir tmp("had");
    const fs::path gguf = tmp.path / "had_model.gguf";
    constexpr uint64_t H = static_cast<uint64_t>(strata::core::kCompiledGeometry.n_embd);
    constexpr uint64_t FF = static_cast<uint64_t>(strata::core::kCompiledGeometry.n_ff);
    write_gguf(gguf, {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32("prism.hadamard.version", 1),
        kv_u32("prism.hadamard.block_size", 128),
        kv_str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard"),
        kv_str("prism.hadamard.axis", "input-last-dimension"),
        kv_str("prism.hadamard.sign_mode", "identity"),
        kv_strs("prism.hadamard.weight_names", {
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        }),
    }, {
        {"blk.0.hc_attn_norm.weight", {H}, 0, 1, {}},
        {"blk.0.ffn_gate_inp.weight", {H, 2}, 30, 2, {}},
        {"blk.0.ffn_gate_exps.weight", {H, FF, 2}, 8, 3, {}},
        {"blk.0.ffn_up_exps.weight", {H, FF, 2}, 8, 4, {}},
        {"blk.0.ffn_down_exps.weight", {FF, H, 2}, 8, 5, {}},
    });

    strata::accord::PackResolveOptions opt;
    opt.model_gguf = gguf.string();
    opt.cache_root = (tmp.path / "cache").string();
    strata::accord::ResolvedPack res;
    std::string err;
    const bool ok = strata::accord::resolve_or_build_pack(opt, res, err);
    check(ok, "resolve_or_build_pack builds v5 Hadamard pack" + (ok ? "" : ": " + err));
    if (!ok) return;

    check(fs::is_regular_file(fs::path(res.pack_dir) / "hadamard.txt"),
          "hadamard.txt emitted beside native_experts.txt");
    std::string lerr;
    const bool lok = strata::kernels::cpu::expert_layout_load(res.pack_dir, 1, 512, lerr);
    check(lok && strata::kernels::cpu::expert_layout().version == 5 &&
          strata::kernels::cpu::hadamard_spec().block == 128 &&
          strata::kernels::cpu::hadamard_spec().gu(0) &&
          strata::kernels::cpu::hadamard_spec().down(0),
          "expert_layout_load parses v5 + hadamard.txt cleanly" + (lok ? "" : ": " + lerr));
}

// Helper: verify a BF16 tensor in dense.bin equals `expected_bf16` at every element.
bool verify_dense_bf16_const(const fs::path& dense_bin,
                             const ParsedIndex::Row& row,
                             uint16_t expected_bf16,
                             int64_t expected_ne0,
                             int64_t expected_ne1) {
    if (row.kind != 4 || row.code_bits != 0 || row.ne0 != expected_ne0 || row.ne1 != expected_ne1) {
        return false;
    }
    const uint64_t elems = static_cast<uint64_t>(expected_ne0) * static_cast<uint64_t>(expected_ne1);
    if (row.src_bytes != elems * 2 || row.dst_bytes != elems * 2) return false;
    std::ifstream df(dense_bin, std::ios::binary);
    if (!df) return false;
    df.seekg(static_cast<std::streamoff>(row.src_off));
    std::vector<uint16_t> got(static_cast<size_t>(elems));
    df.read(reinterpret_cast<char*>(got.data()), static_cast<std::streamsize>(row.src_bytes));
    if (!df) return false;
    for (uint16_t v : got) {
        if (v != expected_bf16) return false;
    }
    return true;
}

// Helper: make a 2-D Q4_K tensor where every block in [0..split_row) encodes `val_a` and [split_row..rows) encodes `val_b`.
// Q4_K block (144 bytes, 256 elems): d (fp16, 2B), dmin (fp16, 2B), scales[12], qs[128].
// Setting d=0, dmin=fp16(|v|), m_j=1 (for negative v) or d=fp16(v), dmin=0, sc_j=1, qs=0x11 (all nibbles=1) gives exact constant `v`.
std::vector<uint8_t> make_q4_k_split_rows(uint64_t cols,
                                          uint64_t split_row,
                                          uint64_t total_rows,
                                          float val_a,
                                          float val_b) {
    const uint64_t blocks_per_row = cols / 256;
    const uint64_t row_bytes = blocks_per_row * 144;
    std::vector<uint8_t> out(static_cast<size_t>(total_rows * row_bytes), 0);
    auto fill_block = [](uint8_t* dst, float v) {
        std::memset(dst, 0, 144);
        if (v >= 0.0f) {
            const uint16_t d = strata::kernels::f16_from_f32(v);
            std::memcpy(dst, &d, 2);
            // scales[0..3] lower 6 bits = sc[0..3] = 1; scales[8..11] lower 4 bits = sc[4..7] = 1
            for (int j = 0; j < 4; ++j) dst[4 + j] = 1u;
            for (int j = 8; j < 12; ++j) dst[4 + j] = 1u;
            std::memset(dst + 16, 0x11, 128);
        } else {
            const uint16_t dmin = strata::kernels::f16_from_f32(-v);
            std::memcpy(dst + 2, &dmin, 2);
            // scales[4..7] lower 6 bits = m[0..3] = 1; scales[8..11] upper 4 bits = m[4..7] = 1
            for (int j = 4; j < 8; ++j) dst[4 + j] = 1u;
            for (int j = 8; j < 12; ++j) dst[4 + j] = 0x10u;
        }
    };
    for (uint64_t r = 0; r < total_rows; ++r) {
        const float v = (r < split_row) ? val_a : val_b;
        for (uint64_t b = 0; b < blocks_per_row; ++b) {
            fill_block(out.data() + r * row_bytes + b * 144, v);
        }
    }
    return out;
}

// Replicate NativeDense::load's exact shard/split validation, eligibility, bounds, and canonical-table checks on CPU.
bool simulate_native_dense_load(const std::vector<std::string>& dense_shards,
                                const ParsedIndex& pi,
                                bool require_check_arch,
                                std::set<std::string>& out_served,
                                std::string& err) {
    out_served.clear();
    auto is_eligible = [](const std::string& name) {
        if (name.rfind("blk.", 0) != 0) return false;
        static const char* suffixes[] = {
            ".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
            ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
            ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
        };
        for (const char* suf : suffixes) {
            if (name.ends_with(suf)) return true;
        }
        return false;
    };

    uint64_t split_count = 0, split_tensors = 0;
    std::set<uint64_t> split_numbers;
    bool have_architecture = false;

    for (const auto& path : dense_shards) {
        strata::GgufFile gguf(path);
        const auto* count = gguf.get("split.count");
        const auto* number = gguf.get("split.no");
        const auto* tensors = gguf.get("split.tensors.count");
        if (gguf.get("general.architecture") && (!number || number->u == 0)) {
            if (require_check_arch) {
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
            }
            have_architecture = true;
            if (count && number && tensors && number->u == 0 && count->u > 1) {
                split_count = count->u;
                split_tensors = tensors->u;
            }
        } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                   count->u != split_count || number->u == 0 || number->u >= split_count ||
                   tensors->u != split_tensors) {
            err = "native dense sim: split metadata mismatch on " + path;
            return false;
        }
        if (number && !split_numbers.insert(number->u).second) {
            err = "native dense sim: duplicate split shard number";
            return false;
        }

        const uint64_t payload = gguf.file_size() - gguf.data_start();
        for (const auto& t : gguf.tensors()) {
            const uint64_t tb = strata::tensor_payload_bytes(t);
            if (tb == 0 || t.offset > payload || tb > payload - t.offset) {
                err = "native dense sim: truncated tensor " + t.name;
                return false;
            }
            if (!is_eligible(t.name)) continue;
            if (!out_served.insert(t.name).second) {
                err = "native dense sim: duplicate eligible tensor " + t.name;
                return false;
            }
            const auto it = pi.rows.find(t.name);
            if (it == pi.rows.end()) {
                err = "native dense sim: missing from index.txt: " + t.name;
                return false;
            }
            if (t.shape.size() != 2 ||
                static_cast<int64_t>(t.shape[0]) != it->second.ne0 ||
                static_cast<int64_t>(t.shape[1]) != it->second.ne1) {
                err = "native dense sim: shape mismatch for " + t.name;
                return false;
            }
        }
    }
    return !out_served.empty();
}

// ---- Test 4: Merged SHARD1 tensor splitting (Case A BF16 controls + Case B dense_split.gguf) ----
void test_merged_shard1_auto_pack() {
    std::printf("4. Merged SHARD1 auto-pack (hc_*_down_inject, ssm_beta_alpha, attn_qkv_gate)\n");
    TempDir tmp("merged_shard1");
    const fs::path model_dir = tmp.path / "models";
    const fs::path cache_dir = tmp.path / "cache";
    fs::create_directories(model_dir);

    constexpr uint64_t H = 256; // multiple of 256 for Q4_K + Q8_0
    constexpr uint64_t FF = 256;
    constexpr uint64_t NE = 2;
    constexpr uint64_t HC = 4;
    constexpr uint64_t LR = 16;
    constexpr uint64_t SSM_STATE = 16;
    constexpr uint64_t SSM_GROUP = 2;
    constexpr uint64_t SSM_INNER = 64;
    constexpr uint64_t BETA_W = SSM_INNER / SSM_STATE;               // 4
    constexpr uint64_t QKV_W = 2 * SSM_STATE * SSM_GROUP + SSM_INNER; // 128
    constexpr uint64_t GATE_W = SSM_INNER;                           // 64

    const uint32_t F32 = 0, Q8_0 = 8, Q4_K = 12, BF16 = 30;

    // Build distinct-half tensors for Case A verification:
    // 1) blk.0.hc_attn_down_inject.weight (Q8_0): rows [0..LR) = +0.5f (0x3f00), [LR..LR+HC) = -0.25f (0xbe80)
    std::vector<uint8_t> hc_attn_q8 = make_q8_0_const(HC * H * LR, 0.5f);
    {
        auto tail = make_q8_0_const(HC * H * HC, -0.25f);
        hc_attn_q8.insert(hc_attn_q8.end(), tail.begin(), tail.end());
    }
    // 2) blk.0.hc_ffn_down_inject.weight (F32): rows [0..LR) = -0.5f (0xbf00), [LR..LR+HC) = +1.5f (0x3fc0)
    std::vector<float> hc_ffn_f32(HC * H * (LR + HC), -0.5f);
    std::fill(hc_ffn_f32.begin() + static_cast<ptrdiff_t>(HC * H * LR), hc_ffn_f32.end(), 1.5f);
    // 3) blk.0.ssm_beta_alpha.weight (Q8_0): rows [0..BETA_W) = +0.25f (0x3e80), [BETA_W..2*BETA_W) = -1.0f (0xbf80)
    std::vector<uint8_t> ssm_ba_q8 = make_q8_0_const(H * BETA_W, 0.25f);
    {
        auto tail = make_q8_0_const(H * BETA_W, -1.0f);
        ssm_ba_q8.insert(ssm_ba_q8.end(), tail.begin(), tail.end());
    }
    // 4) blk.1.hc_attn_down_inject.weight (Q4_K): rows [0..LR) = +0.5f (0x3f00), [LR..LR+HC) = -0.5f (0xbf00)
    std::vector<uint8_t> hc_attn_q4k = make_q4_k_split_rows(HC * H, LR, LR + HC, 0.5f, -0.5f);

    const fs::path shard1 = model_dir / "qwen4-00001-of-00002.gguf";
    const fs::path shard2 = model_dir / "qwen4-00002-of-00002.gguf";

    const std::vector<TensorSpec> t1 = {
        {"blk.0.hc_attn_norm.weight", {H}, F32, 1, {}},
        {"blk.0.hc_attn_down_inject.weight", {HC * H, LR + HC}, Q8_0, 2, hc_attn_q8},
        {"blk.0.hc_ffn_down_inject.weight", {HC * H, LR + HC}, F32, 3, make_f32_bytes(hc_ffn_f32)},
        {"blk.0.ssm_beta_alpha.weight", {H, 2 * BETA_W}, Q8_0, 4, ssm_ba_q8},
        {"blk.0.attn_qkv_gate.weight", {H, QKV_W + GATE_W}, Q8_0, 5, {}},
        {"blk.0.ssm_out.weight", {SSM_INNER, H}, Q8_0, 6, {}},
        {"blk.0.ffn_gate_inp.weight", {H, NE}, BF16, 7, {}},
        {"blk.0.ffn_gate_exps.weight", {H, FF, NE}, Q4_K, 10, {}},
        {"blk.0.ffn_up_exps.weight", {H, FF, NE}, Q4_K, 11, {}},
        {"blk.0.ffn_down_exps.weight", {FF, H, NE}, Q8_0, 12, {}},
    };
    const std::vector<TensorSpec> t2 = {
        {"blk.1.hc_attn_down_inject.weight", {HC * H, LR + HC}, Q4_K, 15, hc_attn_q4k},
        {"blk.1.attn_qkv_gate.weight", {H, QKV_W + GATE_W}, Q4_K, 16, {}},
        {"blk.2.attn_qkv_gate.weight", {H, QKV_W + GATE_W}, F32, 17, {}},
        {"blk.1.ffn_gate_inp.weight", {H, NE}, BF16, 18, {}},
        {"blk.1.ffn_gate_exps.weight", {H, FF, NE}, Q8_0, 20, {}},
        {"blk.1.ffn_up_exps.weight", {H, FF, NE}, Q8_0, 21, {}},
        {"blk.1.ffn_down_exps.weight", {FF, H, NE}, Q8_0, 22, {}},
        {"per_layer_token_embd.weight", {64, 16}, Q8_0, 25, {}},
    };

    const int32_t total_tensors = static_cast<int32_t>(t1.size() + t2.size());
    write_gguf(shard1, {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32("qwen4exp.hyper_connection.count", HC),
        kv_u32("qwen4exp.hyper_connection.low_rank", LR),
        kv_u32("qwen4exp.ssm.state_size", SSM_STATE),
        kv_u32("qwen4exp.ssm.group_count", SSM_GROUP),
        kv_u32("qwen4exp.ssm.inner_size", SSM_INNER),
        kv_u16("split.no", 0), kv_u16("split.count", 2), kv_i32("split.tensors.count", total_tensors),
    }, t1);
    write_gguf(shard2, {
        kv_u16("split.no", 1), kv_u16("split.count", 2), kv_i32("split.tensors.count", total_tensors),
    }, t2);

    strata::accord::PackResolveOptions opt;
    opt.model_gguf = shard1.string();
    opt.cache_root = cache_dir.string();

    strata::accord::ResolvedPack res;
    std::string err;
    const bool ok = strata::accord::resolve_or_build_pack(opt, res, err);
    check(ok, "resolve_or_build_pack splits merged SHARD1 tensors" + (ok ? "" : ": " + err));
    if (!ok) return;

    check(res.auto_generated, "first merged SHARD1 build sets auto_generated = true");
    check(!res.dense_split_gguf.empty() && fs::is_regular_file(res.dense_split_gguf),
          "companion dense_split.gguf emitted and recorded in ResolvedPack");

    ParsedIndex pi;
    check(parse_weight_table_index(fs::path(res.pack_dir) / "index.txt", pi),
          "merged-split index.txt parses cleanly as WeightTable v4");

    // Verify merged names are absent and split names are present.
    check(pi.rows.count("blk.0.hc_attn_down_inject.weight") == 0 &&
          pi.rows.count("blk.0.hc_ffn_down_inject.weight") == 0 &&
          pi.rows.count("blk.0.ssm_beta_alpha.weight") == 0 &&
          pi.rows.count("blk.0.attn_qkv_gate.weight") == 0 &&
          pi.rows.count("blk.1.attn_qkv_gate.weight") == 0 &&
          pi.rows.count("blk.2.attn_qkv_gate.weight") == 0,
          "merged source names excluded from index.txt");

    // Verify Case A exact BF16 values in dense.bin.
    const fs::path dense_bin = fs::path(res.pack_dir) / "dense.bin";
    check(verify_dense_bf16_const(dense_bin, pi.rows["blk.0.hc_attn_down.weight"], 0x3f00u, HC * H, LR) &&
          verify_dense_bf16_const(dense_bin, pi.rows["blk.0.hc_attn_inject.weight"], 0xbe80u, HC * H, HC),
          "Q8_0 hc_attn_down_inject split into exact BF16 hc_attn_down (+0.5) & hc_attn_inject (-0.25)");
    check(verify_dense_bf16_const(dense_bin, pi.rows["blk.0.hc_ffn_down.weight"], 0xbf00u, HC * H, LR) &&
          verify_dense_bf16_const(dense_bin, pi.rows["blk.0.hc_ffn_inject.weight"], 0x3fc0u, HC * H, HC),
          "F32 hc_ffn_down_inject split into exact BF16 hc_ffn_down (-0.5) & hc_ffn_inject (+1.5)");
    check(verify_dense_bf16_const(dense_bin, pi.rows["blk.0.ssm_beta.weight"], 0x3e80u, H, BETA_W) &&
          verify_dense_bf16_const(dense_bin, pi.rows["blk.0.ssm_alpha.weight"], 0xbf80u, H, BETA_W),
          "Q8_0 ssm_beta_alpha split into exact BF16 ssm_beta (+0.25) & ssm_alpha (-1.0)");
    check(verify_dense_bf16_const(dense_bin, pi.rows["blk.1.hc_attn_down.weight"], 0x3f00u, HC * H, LR) &&
          verify_dense_bf16_const(dense_bin, pi.rows["blk.1.hc_attn_inject.weight"], 0xbf00u, HC * H, HC),
          "Q4_K hc_attn_down_inject split into exact BF16 hc_attn_down (+0.5) & hc_attn_inject (-0.5)");

    // Verify Case B index.txt rows for Q8_0 / Q4_K (shape-only) and F32 (dense passthrough).
    check(pi.rows["blk.0.attn_qkv.weight"].code_bits == 8 && pi.rows["blk.0.attn_qkv.weight"].dst_bytes == 0 &&
          pi.rows["blk.0.attn_qkv.weight"].ne0 == static_cast<int64_t>(H) &&
          pi.rows["blk.0.attn_qkv.weight"].ne1 == static_cast<int64_t>(QKV_W) &&
          pi.rows["blk.0.attn_gate.weight"].code_bits == 8 && pi.rows["blk.0.attn_gate.weight"].dst_bytes == 0 &&
          pi.rows["blk.0.attn_gate.weight"].ne1 == static_cast<int64_t>(GATE_W) &&
          pi.rows["blk.1.attn_qkv.weight"].code_bits == 8 && pi.rows["blk.1.attn_gate.weight"].code_bits == 8 &&
          pi.rows["blk.2.attn_qkv.weight"].kind == 2 && pi.rows["blk.2.attn_gate.weight"].kind == 2,
          "attn_qkv/attn_gate index.txt entries have exact shapes and native vs float flags");

    // Verify dense_split.gguf loads cleanly via strata::GgufFile and matches source row slices byte-for-byte!
    {
        strata::GgufFile sg(res.dense_split_gguf);
        strata::GgufFile g1(shard1.string());
        strata::GgufFile g2(shard2.string());

        check(sg.version() == 3 && sg.tensors().size() == 6 &&
              sg.get("split.no") == nullptr && sg.get("split.count") == nullptr &&
              sg.get("general.architecture") != nullptr &&
              sg.get("general.architecture")->s == "qwen4exp",
              "dense_split.gguf is valid GGUF v3 with 6 split tensors only (no experts/PLE/split.*)");

        auto verify_slice_exact = [&](const strata::GgufFile& src_g, const std::string& src_name,
                                      const std::string& qkv_name, const std::string& gate_name,
                                      uint32_t expected_type) -> bool {
            const auto* src_t = src_g.find(src_name);
            const auto* qkv_t = sg.find(qkv_name);
            const auto* gate_t = sg.find(gate_name);
            if (!src_t || !qkv_t || !gate_t) return false;
            if (qkv_t->type != expected_type || gate_t->type != expected_type) return false;
            if (qkv_t->offset % 32 != 0 || gate_t->offset % 32 != 0) return false;
            if (qkv_t->shape != std::vector<uint64_t>{H, QKV_W} ||
                gate_t->shape != std::vector<uint64_t>{H, GATE_W}) return false;
            int be = 0, bb = 0;
            if (!strata::block_geometry(expected_type, be, bb)) return false;
            const uint64_t row_bytes = (H / static_cast<uint64_t>(be)) * static_cast<uint64_t>(bb);
            const uint64_t qkv_bytes = QKV_W * row_bytes;
            const uint64_t gate_bytes = GATE_W * row_bytes;
            if (strata::tensor_payload_bytes(*qkv_t) != qkv_bytes ||
                strata::tensor_payload_bytes(*gate_t) != gate_bytes) return false;
            const uint8_t* src_p = src_g.tensor_data(*src_t);
            return std::memcmp(sg.tensor_data(*qkv_t), src_p, static_cast<size_t>(qkv_bytes)) == 0 &&
                   std::memcmp(sg.tensor_data(*gate_t), src_p + qkv_bytes, static_cast<size_t>(gate_bytes)) == 0;
        };

        check(verify_slice_exact(g1, "blk.0.attn_qkv_gate.weight",
                                 "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", Q8_0),
              "dense_split.gguf Q8_0 attn_qkv & attn_gate are byte-exact row slices (32B aligned)");
        check(verify_slice_exact(g2, "blk.1.attn_qkv_gate.weight",
                                 "blk.1.attn_qkv.weight", "blk.1.attn_gate.weight", Q4_K),
              "dense_split.gguf Q4_K attn_qkv & attn_gate are byte-exact row slices (32B aligned)");
        check(verify_slice_exact(g2, "blk.2.attn_qkv_gate.weight",
                                 "blk.2.attn_qkv.weight", "blk.2.attn_gate.weight", F32),
              "dense_split.gguf F32 attn_qkv & attn_gate are byte-exact row slices (32B aligned)");
    }

    // Verify NativeDense shard simulation over [dense_split.gguf, shard1, shard2].
    {
        std::vector<std::string> dense_shards = res.shards;
        dense_shards.insert(dense_shards.begin(), res.dense_split_gguf);
        std::set<std::string> served;
        std::string nerr;
        const bool nok = simulate_native_dense_load(dense_shards, pi, /*require_check_arch=*/false, served, nerr);
        check(nok && served.count("blk.0.attn_qkv.weight") == 1 &&
              served.count("blk.0.attn_gate.weight") == 1 &&
              served.count("blk.1.attn_qkv.weight") == 1 &&
              served.count("blk.1.attn_gate.weight") == 1 &&
              served.count("blk.0.ssm_out.weight") == 1,
              "NativeDense shard walk serves split attn_qkv/attn_gate + original ssm_out cleanly" +
                  (nok ? "" : ": " + nerr));
    }

    // Cache-hit re-validation returns same pack_dir and dense_split_gguf without rebuilding.
    {
        strata::accord::ResolvedPack res2;
        std::string err2;
        const bool ok2 = strata::accord::resolve_or_build_pack(opt, res2, err2);
        check(ok2 && !res2.auto_generated && res2.pack_dir == res.pack_dir &&
              res2.dense_split_gguf == res.dense_split_gguf,
              "second resolve_or_build_pack hits cache and preserves dense_split_gguf");
    }

    // Corrupting a payload byte in dense_split.gguf must fail validation and trigger auto-rebuild.
    {
        const fs::path split_p(res.dense_split_gguf);
        std::vector<uint8_t> bytes;
        {
            std::ifstream in(split_p, std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(in), {});
        }
        // Flip the very last non-padding byte (actually flip a byte right at data_start via GgufFile offset).
        uint64_t flip_off = 0;
        {
            strata::GgufFile sg(split_p.string());
            flip_off = sg.data_start() + sg.tensors()[0].offset;
        }
        bytes[static_cast<size_t>(flip_off)] ^= 0x5Au;
        {
            std::ofstream out(split_p, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        std::string verr;
        check(!strata::accord::validate_pack_matches_model(res.pack_dir, res.shards, verr),
              "validator rejects corrupted dense_split.gguf payload");

        strata::accord::ResolvedPack rebuilt;
        std::string rerr;
        const bool rok = strata::accord::resolve_or_build_pack(opt, rebuilt, rerr);
        check(rok && rebuilt.auto_generated &&
              strata::accord::validate_pack_matches_model(rebuilt.pack_dir, rebuilt.shards, verr),
              "resolve_or_build_pack automatically rebuilds pack after dense_split.gguf corruption");
    }

    // Missing dense_split.gguf must fail validation.
    {
        const fs::path missing_split_pack = tmp.path / "missing_split_pack";
        fs::copy(res.pack_dir, missing_split_pack, fs::copy_options::recursive);
        fs::remove(missing_split_pack / "dense_split.gguf");
        std::string verr;
        check(!strata::accord::validate_pack_matches_model(missing_split_pack.string(), res.shards, verr),
              "validator rejects pack missing companion dense_split.gguf");
    }

    // Old incompatible pack (unsplit merged names in index.txt) must fail validation.
    {
        const fs::path stale_pack = tmp.path / "stale_unsplit_pack";
        fs::copy(res.pack_dir, stale_pack, fs::copy_options::recursive);
        std::string idx_text;
        {
            std::ifstream in(stale_pack / "index.txt");
            idx_text.assign(std::istreambuf_iterator<char>(in), {});
        }
        const size_t pos = idx_text.find("blk.0.hc_attn_down.weight");
        if (pos != std::string::npos) {
            idx_text.replace(pos, std::strlen("blk.0.hc_attn_down.weight"), "blk.0.hc_attn_down_inject.weight");
        }
        {
            std::ofstream out(stale_pack / "index.txt", std::ios::binary | std::ios::trunc);
            out.write(idx_text.data(), static_cast<std::streamsize>(idx_text.size()));
        }
        std::string verr;
        check(!strata::accord::validate_pack_matches_model(stale_pack.string(), res.shards, verr),
              "validator rejects old incompatible unsplit index.txt");
    }
}

// ---- Test 5: Full compiled-geometry NativeDense check_architecture parity on dense_split.gguf ----
void test_merged_shard1_native_dense_arch_guard() {
    std::printf("5. Merged SHARD1 dense_split.gguf passes strata::check_architecture & multi-shard NativeDense\n");
    TempDir tmp("merged_arch");
    const fs::path model_dir = tmp.path / "models";
    const fs::path cache_dir = tmp.path / "cache";
    fs::create_directories(model_dir);

    const auto& cg = strata::core::kCompiledGeometry;
    const uint64_t H = static_cast<uint64_t>(cg.n_embd);
    const uint64_t FF = static_cast<uint64_t>(cg.n_ff);
    const uint64_t QKV_W = static_cast<uint64_t>(2 * cg.ssm_state_size * cg.ssm_k_heads + cg.ssm_value_dim);
    const uint64_t GATE_W = static_cast<uint64_t>(cg.ssm_value_dim);
    const uint64_t TOTAL_BLOCKS = static_cast<uint64_t>(cg.n_layers + cg.n_mtp_layers);
    const uint32_t F32 = 0, Q8_0 = 8, Q4_K = 12, BF16 = 30;

    std::vector<int32_t> compress_ratios(static_cast<size_t>(TOTAL_BLOCKS), 0);
    for (int64_t l = 0; l < cg.n_layers; ++l) {
        if (strata::core::is_qsa_layer(cg, l)) {
            compress_ratios[static_cast<size_t>(l)] = static_cast<int32_t>(cg.idx_block);
        }
    }

    const fs::path shard1 = model_dir / "geo-00001-of-00002.gguf";
    const fs::path shard2 = model_dir / "geo-00002-of-00002.gguf";

    std::vector<TensorSpec> t1 = {
        {"blk.0.hc_attn_norm.weight", {H}, F32, 1, {}},
        {"blk.0.attn_qkv_gate.weight", {H, QKV_W + GATE_W}, Q4_K, 2, {}},
        {"blk.0.ssm_out.weight", {GATE_W, H}, Q4_K, 3, {}},
        {"blk.0.ffn_gate_inp.weight", {H, 2}, BF16, 4, {}},
    };
    if (cg.n_mtp_layers > 0) {
        // Trailing in-file MTP block (e.g. blk.40 on q4_lite) must be ignored by trunk auto-pack & dense_split.gguf!
        const std::string mtp_pfx = "blk." + std::to_string(cg.n_layers) + ".";
        t1.push_back({mtp_pfx + "attn_qkv_gate.weight", {H, QKV_W + GATE_W}, Q4_K, 9, {}});
    }
    const std::vector<TensorSpec> t2 = {
        {"blk.0.ffn_gate_exps.weight", {H, FF, 2}, Q4_K, 10, {}},
        {"blk.0.ffn_up_exps.weight", {H, FF, 2}, Q4_K, 11, {}},
        {"blk.0.ffn_down_exps.weight", {FF, H, 2}, Q8_0, 12, {}},
    };

    std::vector<Kv> kvs1 = {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32("qwen4exp.block_count", TOTAL_BLOCKS),
        kv_u32("qwen4exp.embedding_length", H),
        kv_u32("qwen4exp.expert_count", static_cast<uint64_t>(cg.n_expert)),
        kv_u32("qwen4exp.expert_used_count", static_cast<uint64_t>(cg.n_expert_used)),
        kv_u32("qwen4exp.attention.head_count", static_cast<uint64_t>(cg.n_head)),
        kv_u32("qwen4exp.attention.head_count_kv", static_cast<uint64_t>(cg.n_head_kv)),
        kv_u32("qwen4exp.full_attention_interval", static_cast<uint64_t>(cg.qsa_interval)),
        kv_u32("qwen4exp.ssm.state_size", static_cast<uint64_t>(cg.ssm_state_size)),
        kv_u32("qwen4exp.ssm.group_count", static_cast<uint64_t>(cg.ssm_k_heads)),
        kv_u32("qwen4exp.ssm.time_step_rank", static_cast<uint64_t>(cg.ssm_v_heads)),
        kv_u32("qwen4exp.ssm.conv_kernel", static_cast<uint64_t>(cg.ssm_d_conv)),
        kv_u32("qwen4exp.ssm.inner_size", static_cast<uint64_t>(cg.ssm_value_dim)),
        kv_u32("qwen4exp.attention.key_length", static_cast<uint64_t>(cg.head_dim)),
        kv_u32("qwen4exp.rope.dimension_count", static_cast<uint64_t>(cg.n_rot)),
        kv_u32("qwen4exp.attention.indexer.head_count", static_cast<uint64_t>(cg.idx_q_heads)),
        kv_u32("qwen4exp.attention.indexer.key_length", static_cast<uint64_t>(cg.idx_key_dim)),
        kv_u32("qwen4exp.attention.indexer.top_k", static_cast<uint64_t>(cg.idx_top_k)),
        kv_u32("qwen4exp.hyper_connection.count", static_cast<uint64_t>(cg.hc)),
        kv_u32("qwen4exp.hyper_connection.low_rank", static_cast<uint64_t>(cg.hc_lr)),
        kv_u32("qwen4exp.expert_feed_forward_length", FF),
        kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", static_cast<float>(cg.rms_eps)),
        kv_i32s("qwen4exp.attention.compress_ratios", compress_ratios),
        kv_u16("split.no", 0),
        kv_u16("split.count", 2),
        kv_i32("split.tensors.count", static_cast<int32_t>(t1.size() + t2.size())),
    };
    if (cg.n_mtp_layers > 0) {
        kvs1.push_back(kv_u32("qwen4exp.nextn_predict_layers", static_cast<uint64_t>(cg.n_mtp_layers)));
    }
    write_gguf(shard1, kvs1, t1);
    write_gguf(shard2, {
        kv_u16("split.no", 1),
        kv_u16("split.count", 2),
        kv_i32("split.tensors.count", static_cast<int32_t>(t1.size() + t2.size())),
    }, t2);

    strata::accord::PackResolveOptions opt;
    opt.model_gguf = shard1.string();
    opt.cache_root = cache_dir.string();
    strata::accord::ResolvedPack res;
    std::string err;
    const bool ok = strata::accord::resolve_or_build_pack(opt, res, err);
    check(ok, "compiled-geometry merged SHARD1 auto-pack succeeds" + (ok ? "" : ": " + err));
    if (!ok) return;

    {
        strata::GgufFile sg(res.dense_split_gguf);
        const std::string aerr = strata::check_architecture(sg);
        check(aerr.empty(), "strata::check_architecture(dense_split.gguf) passes" +
                                (aerr.empty() ? "" : ": " + aerr));
        check(sg.tensors().size() == 2,
              "dense_split.gguf has only trunk blk.0.attn_qkv & blk.0.attn_gate (in-file MTP skipped)");
    }

    ParsedIndex pi;
    check(parse_weight_table_index(fs::path(res.pack_dir) / "index.txt", pi),
          "compiled-geometry merged index.txt parses cleanly");

    std::vector<std::string> dense_shards = res.shards;
    dense_shards.insert(dense_shards.begin(), res.dense_split_gguf);
    std::set<std::string> served;
    std::string nerr;
    const bool nok = simulate_native_dense_load(dense_shards, pi, /*require_check_arch=*/true, served, nerr);
    check(nok && served.size() == 3 &&
          served.count("blk.0.attn_qkv.weight") == 1 &&
          served.count("blk.0.attn_gate.weight") == 1 &&
          served.count("blk.0.ssm_out.weight") == 1,
          "full NativeDense::load contract passes over [dense_split.gguf, shard1, shard2]" +
              (nok ? "" : ": " + nerr));
}

// ---- Test 6: Embedded blk.<trunk> & standalone companion MTP GGUF -> mtp_rt/ auto-extraction ----
void test_mtp_rt_auto_extract() {
    std::printf("6. Embedded blk.40 & companion MTP GGUF -> mtp_rt/ auto-extraction\n");
    TempDir tmp("mtp_rt");
    const fs::path cache_dir = tmp.path / "cache";

    // Compact dimensions matching q4_lite ratios (N % 256 == 0, (N * FF) % 256 == 0 for direct_native).
    constexpr uint64_t N = 256, HC = 4, HC_DIM = HC * N, LR = 16, HD = 32, NH = 2, NKV = 1;
    constexpr uint64_t FF = 64, FF_SH = 64, NE = 2;
    const uint32_t F32 = 0, Q4_0 = 2, Q5_1 = 7, Q8_0 = 8, Q4_K = 12, BF16 = 30, MXFP4 = 39, NVFP4 = 40;
    const uint32_t kTrunk = 40;
    const std::string p = "blk.40.";

    // Build eh_proj [2*N, N] in Q8_0 with distinct left (fc_embedding) and right (fc_hidden) halves.
    const uint64_t half_row_b = (N / 32) * 34;
    const uint64_t full_row_b = 2 * half_row_b;
    std::vector<uint8_t> eh_bytes(static_cast<size_t>(N * full_row_b), 0);
    std::vector<uint8_t> expect_fc_emb(static_cast<size_t>(N * half_row_b), 0);
    std::vector<uint8_t> expect_fc_hid(static_cast<size_t>(N * half_row_b), 0);
    for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t j = 0; j < half_row_b; ++j) {
            const uint8_t b_emb = static_cast<uint8_t>((r * 17u + j * 3u + 1u) & 0xffu);
            const uint8_t b_hid = static_cast<uint8_t>((r * 31u + j * 5u + 9u) & 0xffu);
            eh_bytes[static_cast<size_t>(r * full_row_b + j)] = b_emb;
            eh_bytes[static_cast<size_t>(r * full_row_b + half_row_b + j)] = b_hid;
            expect_fc_emb[static_cast<size_t>(r * half_row_b + j)] = b_emb;
            expect_fc_hid[static_cast<size_t>(r * half_row_b + j)] = b_hid;
        }
    }

    const fs::path model_gguf = tmp.path / "qwen4_embedded_mtp.gguf";
    const std::vector<TensorSpec> ts = {
        // Minimal trunk layer 0 so resolve_or_build_pack builds trunk pack too
        {"blk.0.hc_attn_norm.weight", {N}, F32, 1, {}},
        {"blk.0.ffn_gate_inp.weight", {N, NE}, BF16, 2, {}},
        {"blk.0.ffn_gate_exps.weight", {N, FF, NE}, Q8_0, 3, {}},
        {"blk.0.ffn_up_exps.weight", {N, FF, NE}, Q8_0, 4, {}},
        {"blk.0.ffn_down_exps.weight", {FF, N, NE}, Q8_0, 5, {}},
        // Embedded MTP layer blk.40.* (merged hc_attn_down_inject + split hc_ffn_down/inject)
        {p + "nextn.enorm.weight", {N}, F32, 10, {}},
        {p + "nextn.hnorm.weight", {HC_DIM}, F32, 11, {}},
        {p + "nextn.eh_proj.weight", {2 * N, N}, Q8_0, 12, eh_bytes},
        {p + "hc_attn_norm.weight", {HC_DIM}, F32, 13, {}},
        {p + "hc_attn_down_inject.weight", {HC_DIM, LR + HC}, BF16, 14, {}},
        {p + "hc_attn_up.weight", {LR, HC_DIM}, BF16, 15, {}},
        {p + "attn_q.weight", {N, NH * 2 * HD}, Q8_0, 16, {}},
        {p + "attn_k.weight", {N, NKV * HD}, Q8_0, 17, {}},
        {p + "attn_v.weight", {N, NKV * HD}, Q8_0, 18, {}},
        {p + "attn_output.weight", {NH * HD, N}, Q8_0, 19, {}},
        {p + "attn_q_norm.weight", {HD}, F32, 20, {}},
        {p + "attn_k_norm.weight", {HD}, F32, 21, {}},
        {p + "hc_ffn_norm.weight", {HC_DIM}, F32, 22, {}},
        {p + "hc_ffn_down.weight", {HC_DIM, LR}, BF16, 23, {}},
        {p + "hc_ffn_inject.weight", {HC_DIM, HC}, BF16, 24, {}},
        {p + "hc_ffn_up.weight", {LR, HC_DIM}, BF16, 25, {}},
        {p + "ffn_gate_inp.weight", {N, NE}, BF16, 26, {}},
        {p + "ffn_gate_inp_shexp.weight", {N, 1}, BF16, 27, {}},
        {p + "ffn_gate_shexp.weight", {N, FF_SH}, Q8_0, 28, {}},
        {p + "ffn_up_shexp.weight", {N, FF_SH}, Q8_0, 29, {}},
        {p + "ffn_down_shexp.weight", {FF_SH, N}, Q8_0, 30, {}},
        {p + "nextn.hc_head_norm.weight", {HC_DIM}, F32, 31, {}},
        {p + "nextn.hc_head_down.weight", {HC_DIM, LR}, BF16, 32, {}},
        {p + "nextn.hc_head_up.weight", {LR, HC_DIM}, BF16, 33, {}},
        {p + "ffn_gate_exps.weight", {N, FF, NE}, Q8_0, 34, {}},
        {p + "ffn_up_exps.weight", {N, FF, NE}, Q8_0, 35, {}},
        {p + "ffn_down_exps.weight", {FF, N, NE}, Q4_0, 36, {}},
    };
    write_gguf(model_gguf, {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32("qwen4exp.block_count", kTrunk + 1),
        kv_u32("qwen4exp.nextn_predict_layers", 1),
    }, ts);

    const fs::path trunk_only_gguf = tmp.path / "trunk_only.gguf";
    write_gguf(trunk_only_gguf, {kv_str("general.architecture", "qwen4exp")}, {
        {"blk.0.hc_attn_norm.weight", {N}, F32, 1, {}},
        {"blk.0.ffn_gate_inp.weight", {N, NE}, BF16, 2, {}},
        {"blk.0.ffn_gate_exps.weight", {N, FF, NE}, Q8_0, 3, {}},
        {"blk.0.ffn_up_exps.weight", {N, FF, NE}, Q8_0, 4, {}},
        {"blk.0.ffn_down_exps.weight", {FF, N, NE}, Q8_0, 5, {}},
    });

    std::string err;
    std::string mtp_dir;
    if constexpr (strata::core::kCompiledGeometry.n_mtp_layers > 0) {
        // On q4_lite (n_mtp_layers > 0), resolve_or_build_pack builds trunk pack AND extracts embedded blk.40!
        strata::accord::PackResolveOptions opt;
        opt.model_gguf = model_gguf.string();
        opt.cache_root = cache_dir.string();
        opt.want_mtp = true;
        strata::accord::ResolvedPack res;
        const bool ok = strata::accord::resolve_or_build_pack(opt, res, err);
        check(ok && !res.mtp_dir.empty(),
              "resolve_or_build_pack auto-extracts embedded blk.40 MTP runtime dir" + (ok ? "" : ": " + err));
        if (!ok) return;
        mtp_dir = res.mtp_dir;

        // Second call reuses cached mtp_dir cleanly.
        strata::accord::ResolvedPack res2;
        std::string err2;
        const bool ok2 = strata::accord::resolve_or_build_pack(opt, res2, err2);
        check(ok2 && res2.mtp_dir == res.mtp_dir,
              "second resolve_or_build_pack hits cached embedded mtp_rt directory");
    } else {
        // On geometries without in-file MTP (flash_next), verify direct blk.40 extraction via build_mtp_rt_from_gguf.
        const fs::path direct_dir = cache_dir / "direct_mtp_rt";
        const bool ok = strata::accord::build_mtp_rt_from_gguf({model_gguf.string()}, direct_dir.string(), err);
        check(ok, "build_mtp_rt_from_gguf extracts blk.40 MTP runtime dir" + (ok ? "" : ": " + err));
        if (!ok) return;
        mtp_dir = direct_dir.string();
    }

    check(strata::accord::validate_mtp_rt_dir(mtp_dir, err),
          "validate_mtp_rt_dir accepts extracted mtp_rt directory" + (err.empty() ? "" : ": " + err));

    // Verify dense.txt has all 26 tensors, 256B aligned, and byte-exact fc_embedding / fc_hidden split.
    std::map<std::string, std::tuple<std::string, int64_t, int64_t, uint64_t, uint64_t>> dense_map;
    {
        std::ifstream in(fs::path(mtp_dir) / "dense.txt");
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            std::string name, kind;
            int64_t rows = 0, cols = 0;
            uint64_t off = 0, bytes = 0;
            if (is >> name >> kind >> rows >> cols >> off >> bytes) {
                dense_map[name] = {kind, rows, cols, off, bytes};
            }
        }
    }
    bool aligned_256 = true;
    for (const auto& [k, v] : dense_map) {
        if (std::get<3>(v) % 256 != 0) aligned_256 = false;
    }
    check(dense_map.size() == 26u && aligned_256,
          "MTP dense.txt has all 26 tensors with 256-byte aligned dense.bin offsets");
    {
        const auto& emb_meta = dense_map["fc_embedding.weight"];
        const auto& hid_meta = dense_map["fc_hidden.weight"];
        std::ifstream df(fs::path(mtp_dir) / "dense.bin", std::ios::binary);
        std::vector<uint8_t> got_emb(static_cast<size_t>(std::get<4>(emb_meta)));
        std::vector<uint8_t> got_hid(static_cast<size_t>(std::get<4>(hid_meta)));
        df.seekg(static_cast<std::streamoff>(std::get<3>(emb_meta)));
        df.read(reinterpret_cast<char*>(got_emb.data()), static_cast<std::streamsize>(got_emb.size()));
        df.seekg(static_cast<std::streamoff>(std::get<3>(hid_meta)));
        df.read(reinterpret_cast<char*>(got_hid.data()), static_cast<std::streamsize>(got_hid.size()));
        check(got_emb == expect_fc_emb && got_hid == expect_fc_hid,
              "MTP nextn.eh_proj.weight Q8_0 column-split into fc_embedding & fc_hidden is byte-exact");
    }

    // Verify experts.txt & experts.bin exact [gate | up | down] interleave.
    {
        strata::GgufFile gsrc(model_gguf.string());
        const auto* tg = gsrc.find(p + "ffn_gate_exps.weight");
        const auto* tu = gsrc.find(p + "ffn_up_exps.weight");
        const auto* td = gsrc.find(p + "ffn_down_exps.weight");
        const uint64_t g_eb = FF * ((N / 32) * 34);
        const uint64_t d_eb = N * ((FF / 32) * 18);
        const uint64_t blob_b = 2 * g_eb + d_eb;
        std::ifstream ef(fs::path(mtp_dir) / "experts.bin", std::ios::binary);
        std::vector<uint8_t> exp_all(static_cast<size_t>(NE * blob_b));
        ef.read(reinterpret_cast<char*>(exp_all.data()), static_cast<std::streamsize>(exp_all.size()));
        bool match = (fs::file_size(fs::path(mtp_dir) / "experts.bin") == NE * blob_b);
        for (uint64_t e = 0; e < NE && match; ++e) {
            const uint8_t* dst = exp_all.data() + e * blob_b;
            if (std::memcmp(dst, gsrc.tensor_data(*tg) + e * g_eb, static_cast<size_t>(g_eb)) != 0 ||
                std::memcmp(dst + g_eb, gsrc.tensor_data(*tu) + e * g_eb, static_cast<size_t>(g_eb)) != 0 ||
                std::memcmp(dst + 2 * g_eb, gsrc.tensor_data(*td) + e * d_eb, static_cast<size_t>(d_eb)) != 0) {
                match = false;
            }
        }
        check(match, "MTP experts.bin interleaves native [gate | up | down] per expert byte-exact");
    }

    // Standalone companion MTP GGUF with blk.0.* and BF16 experts -> auto-quantized to Q4_0 on BOTH geometries!
    {
        const fs::path comp_gguf = tmp.path / "companion_mtp.gguf";
        std::vector<TensorSpec> cts;
        for (const auto& t : ts) {
            if (t.name.rfind(p, 0) != 0) continue;
            TensorSpec ct = t;
            ct.name = "blk.0." + t.name.substr(p.size());
            if (ct.name.ends_with("_exps.weight")) {
                ct.type = BF16;
                ct.explicit_bytes.clear();
            }
            cts.push_back(std::move(ct));
        }
        write_gguf(comp_gguf, {kv_str("general.architecture", "qwen4exp")}, cts);

        strata::accord::PackResolveOptions copt;
        copt.model_gguf = trunk_only_gguf.string();
        copt.cache_root = cache_dir.string();
        copt.want_mtp = true;
        copt.explicit_mtp_gguf = comp_gguf.string();
        strata::accord::ResolvedPack cres;
        std::string cerr;
        const bool cok = strata::accord::resolve_or_build_pack(copt, cres, cerr);
        check(cok && !cres.mtp_dir.empty() && cres.mtp_dir != mtp_dir &&
              strata::accord::validate_mtp_rt_dir(cres.mtp_dir, cerr),
              "companion MTP GGUF (blk.0.* + BF16 experts) auto-converts to Q4_0 mtp_rt" +
                  (cok ? "" : ": " + cerr));

        // Cache hit on companion MTP GGUF
        strata::accord::ResolvedPack cres2;
        std::string cerr2;
        const bool cok2 = strata::accord::resolve_or_build_pack(copt, cres2, cerr2);
        check(cok2 && cres2.mtp_dir == cres.mtp_dir,
              "second resolve_or_build_pack hits cached companion mtp_rt directory");
        (void) Q4_K;
    }

    // Native MTP expert quant whitelist + validator rejection + clean Q4_0 fallback for MXFP4/NVFP4/Q5_1-gu.
    {
        check(strata::accord::is_mtp_native_gu_type(Q4_0) &&
              strata::accord::is_mtp_native_gu_type(Q8_0) &&
              strata::accord::is_mtp_native_gu_type(Q4_K) &&
              !strata::accord::is_mtp_native_gu_type(Q5_1) &&
              strata::accord::is_mtp_native_d_type(Q5_1) &&
              !strata::accord::is_mtp_native_gu_type(MXFP4) &&
              !strata::accord::is_mtp_native_d_type(MXFP4) &&
              !strata::accord::is_mtp_native_gu_type(NVFP4) &&
              !strata::accord::is_mtp_native_d_type(NVFP4) &&
              !strata::accord::is_mtp_native_gu_type(9) &&
              !strata::accord::is_mtp_native_d_type(9) &&
              !strata::accord::is_mtp_native_gu_type(24) &&
              !strata::accord::is_mtp_native_d_type(24) &&
              !strata::accord::is_mtp_native_gu_type(43) &&
              !strata::accord::is_mtp_native_d_type(43) &&
              !strata::accord::is_mtp_native_gu_type(143) &&
              !strata::accord::is_mtp_native_d_type(143),
              "is_mtp_native_{gu,d}_type enforces STRATA_{GU,D}_FMTS whitelist (excludes MXFP4/NVFP4/Q5_1-gu)");

        auto expect_validate_reject = [&](uint32_t bad_gu, uint32_t bad_d, const std::string& label) {
            const fs::path bad_dir = tmp.path / ("bad_mtp_" + label);
            fs::copy(mtp_dir, bad_dir, fs::copy_options::recursive);
            const uint64_t exp_sz = fs::file_size(bad_dir / "experts.bin");
            std::ostringstream et;
            et << "format native\n"
               << "gu_type " << bad_gu << "\n"
               << "d_type " << bad_d << "\n"
               << "n_expert " << NE << "\n"
               << "n_embd " << N << "\n"
               << "n_ff " << FF << "\n"
               << "blob_bytes " << (exp_sz / NE) << "\n";
            {
                std::ofstream out(bad_dir / "experts.txt", std::ios::binary | std::ios::trunc);
                out << et.str();
            }
            std::string verr;
            check(!strata::accord::validate_mtp_rt_dir(bad_dir.string(), verr),
                  "validate_mtp_rt_dir rejects unsupported native quant (" + label + ")");
        };
        expect_validate_reject(MXFP4, MXFP4, "mxfp4");
        expect_validate_reject(NVFP4, NVFP4, "nvfp4");
        expect_validate_reject(Q5_1, Q5_1, "q5_1_gu");

        auto test_q4_fallback = [&](uint32_t src_gu, uint32_t src_d, const std::string& tag) {
            const fs::path fb_gguf = tmp.path / ("mtp_fallback_" + tag + ".gguf");
            std::vector<TensorSpec> fts;
            for (const auto& t : ts) {
                if (t.name.rfind(p, 0) != 0) continue;
                TensorSpec ft = t;
                ft.name = "blk.0." + t.name.substr(p.size());
                if (ft.name == "blk.0.ffn_gate_exps.weight" || ft.name == "blk.0.ffn_up_exps.weight") {
                    ft.type = src_gu;
                    ft.explicit_bytes.clear();
                } else if (ft.name == "blk.0.ffn_down_exps.weight") {
                    ft.type = src_d;
                    ft.explicit_bytes.clear();
                }
                fts.push_back(std::move(ft));
            }
            write_gguf(fb_gguf, {kv_str("general.architecture", "qwen4exp")}, fts);
            const fs::path fb_out = cache_dir / ("mtp_fb_" + tag);
            std::string ferr;
            const bool fok = strata::accord::build_mtp_rt_from_gguf({fb_gguf.string()}, fb_out.string(), ferr);
            std::string etxt;
            if (fok) {
                std::ifstream in(fb_out / "experts.txt");
                etxt.assign(std::istreambuf_iterator<char>(in), {});
            }
            check(fok &&
                  strata::accord::validate_mtp_rt_dir(fb_out.string(), ferr) &&
                  etxt.find("gu_type 2\n") != std::string::npos &&
                  etxt.find("d_type 2\n") != std::string::npos,
                  "build_mtp_rt_from_gguf falls back cleanly to Q4_0 for " + tag +
                      (fok ? "" : ": " + ferr));
        };
        test_q4_fallback(MXFP4, MXFP4, "mxfp4");
        test_q4_fallback(NVFP4, NVFP4, "nvfp4");
        test_q4_fallback(Q5_1, Q5_1, "q5_1_gu");
    }
}

// ---- Test 7: Non-0-starting physical GGUF slice (blk.20..blk.23 of 40-layer model) ----
void test_physical_slice_auto_pack() {
    std::printf("7. Non-0-starting physical GGUF slice (blk.20..blk.23, physical indices in native_experts.txt)\n");
    TempDir tmp("phys_slice");
    const fs::path model_dir = tmp.path / "models";
    const fs::path cache_dir = tmp.path / "cache";
    fs::create_directories(model_dir);

    constexpr uint64_t H = static_cast<uint64_t>(strata::core::kCompiledGeometry.n_embd);
    constexpr uint64_t FF = static_cast<uint64_t>(strata::core::kCompiledGeometry.n_ff);
    constexpr uint64_t NE = 2;
    constexpr int64_t kTotalLayers = 40;
    constexpr int64_t kLo = 20;
    constexpr int64_t kHi = 24;
    const uint32_t Q4_K = 12, Q8_0 = 8, F32 = 0;

    std::vector<float> router_f32(H * NE, 0.25f);
    std::vector<TensorSpec> ts;
    for (int64_t b = kLo; b < kHi; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        ts.push_back({p + "ffn_gate_inp.weight", {H, NE}, F32, static_cast<uint8_t>(b), make_f32_bytes(router_f32)});
        ts.push_back({p + "ffn_gate_exps.weight", {H, FF, NE}, Q4_K, static_cast<uint8_t>(b + 1), {}});
        ts.push_back({p + "ffn_up_exps.weight", {H, FF, NE}, Q4_K, static_cast<uint8_t>(b + 2), {}});
        ts.push_back({p + "ffn_down_exps.weight", {FF, H, NE}, Q8_0, static_cast<uint8_t>(b + 3), {}});
    }

    const fs::path slice_gguf = model_dir / "qwen4-slice-20-23.gguf";
    write_gguf(slice_gguf, {
        kv_str("general.architecture", "qwen4exp"),
        kv_u32("qwen4exp.block_count", static_cast<uint64_t>(kTotalLayers)),
    }, ts);

    strata::accord::PackResolveOptions opt;
    opt.model_gguf = slice_gguf.string();
    opt.cache_root = cache_dir.string();

    strata::accord::ResolvedPack res;
    std::string err;
    const bool ok = strata::accord::resolve_or_build_pack(opt, res, err);
    check(ok, "resolve_or_build_pack builds non-0-starting physical slice pack" + (ok ? "" : ": " + err));
    if (!ok) return;

    // Verify native_experts.txt records physical layer indices 20..23 (not 0..3).
    std::vector<int64_t> parsed_layers;
    {
        std::ifstream in(fs::path(res.pack_dir) / "native_experts.txt");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int64_t l = -1;
            if (ss >> l) parsed_layers.push_back(l);
        }
    }
    check(parsed_layers.size() == 4u &&
          parsed_layers[0] == 20 && parsed_layers[1] == 21 &&
          parsed_layers[2] == 22 && parsed_layers[3] == 23,
          "native_experts.txt emits physical layer indices 20, 21, 22, 23");

    // Second call must hit cache (exercises validate_pack_matches_loaded_model with non-0 block_base).
    {
        strata::accord::ResolvedPack res2;
        std::string err2;
        const bool ok2 = strata::accord::resolve_or_build_pack(opt, res2, err2);
        check(ok2 && !res2.auto_generated && res2.pack_dir == res.pack_dir,
              "second resolve_or_build_pack validates and reuses physical slice pack" +
                  (ok2 ? "" : ": " + err2));
    }

    // expert_layout_load with [20, 24) succeeds; unowned layers stay ~0ull / 0; default full range fails.
    {
        std::string lerr;
        const bool lok = strata::kernels::cpu::expert_layout_load(res.pack_dir, kTotalLayers, 512, lerr, kLo, kHi);
        check(lok, "expert_layout_load accepts physical slice with [20, 24)" + (lok ? "" : ": " + lerr));
        if (lok) {
            const auto& L = strata::kernels::cpu::expert_layout();
            check(L.native && L.n_layers == kTotalLayers && L.n_expert == NE &&
                  L.offset[0] == ~0ull && L.bytes[0] == 0 &&
                  L.offset[19] == ~0ull && L.bytes[19] == 0 &&
                  L.offset[20] == 0 && L.bytes[20] > 0 &&
                  L.offset[23] > L.offset[20] && L.bytes[23] > 0 &&
                  L.offset[24] == ~0ull && L.bytes[24] == 0,
                  "ExpertLayout leaves unowned layers unset (~0ull / 0) and slice [20..24) contiguous from 0");
        }
        std::string ferr;
        const bool full_ok = strata::kernels::cpu::expert_layout_load(res.pack_dir, kTotalLayers, 512, ferr);
        check(!full_ok, "expert_layout_load default full range [0, 40) rejects physical slice");
    }
}

} // namespace

int main() {
    test_split_model_auto_pack();
    test_dflash2_gguf_to_df2p();
    test_hadamard_v5_pack();
    test_merged_shard1_auto_pack();
    test_merged_shard1_native_dense_arch_guard();
    test_mtp_rt_auto_extract();
    test_physical_slice_auto_pack();
    if (g_fail != 0) {
        std::fprintf(stderr, "auto_pack_test: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("auto_pack_test: ALL PASS\n");
    return 0;
}
