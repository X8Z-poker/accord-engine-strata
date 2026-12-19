// engine/src/accord/acrd_worker.cpp - Accord ACRD 0.6.0 thin stage worker cartridge
// wrapping `strata::accord::StrataStageRuntime` and `strata::accord::resolve_or_build_pack`.
//
// MIT License. Exposes:
//   --accord-capabilities   JSON capability manifest (`protocol: "acrd-0.6"`)
//   --accord-probe          JSON hardware probe (`schema_version: 1`)
//   accord-worker ...       Authenticated ACRD 0.6.0 TCP stage worker via `accord-wire-c`

#include "accord_wire.h"
#include "auto_pack.hpp"
#include "cli_caps.hpp"
#include "strata_runtime.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// Verify mirrored constants in `cli_caps.hpp` stay 100% identical to `accord_wire.h`.
static_assert(strata::accord::kRoleHead  == ACRD_ROLE_HEAD,  "role HEAD mismatch");
static_assert(strata::accord::kRoleStage == ACRD_ROLE_STAGE, "role STAGE mismatch");
static_assert(strata::accord::kRoleTail  == ACRD_ROLE_TAIL,  "role TAIL mismatch");

static_assert(strata::accord::kDTypeF32  == ACRD_DTYPE_F32,  "dtype F32 mismatch");
static_assert(strata::accord::kDTypeBF16 == ACRD_DTYPE_BF16, "dtype BF16 mismatch");
static_assert(strata::accord::kDTypeF16  == ACRD_DTYPE_F16,  "dtype F16 mismatch");
static_assert(strata::accord::kDTypeQ8_0 == ACRD_DTYPE_Q8_0, "dtype Q8_0 mismatch");

static_assert(strata::accord::kCapInPlaceHeadEmbed == ACRD_CAP_IN_PLACE_HEAD_EMBED, "cap IN_PLACE_HEAD_EMBED mismatch");
static_assert(strata::accord::kCapTokenizer        == ACRD_CAP_TOKENIZER,           "cap TOKENIZER mismatch");
static_assert(strata::accord::kCapOutputHead       == ACRD_CAP_OUTPUT_HEAD,         "cap OUTPUT_HEAD mismatch");
static_assert(strata::accord::kCapNativeDraft      == ACRD_CAP_NATIVE_DRAFT,        "cap NATIVE_DRAFT mismatch");
static_assert(strata::accord::kCapStageOutputStep  == ACRD_CAP_STAGE_OUTPUT_STEP,   "cap STAGE_OUTPUT_STEP mismatch");
static_assert(strata::accord::kCapVirtualSlice     == ACRD_CAP_VIRTUAL_SLICE,       "cap VIRTUAL_SLICE mismatch");
static_assert(strata::accord::kCapNoHiddenOut      == ACRD_CAP_NO_HIDDEN_OUT,       "cap NO_HIDDEN_OUT mismatch");

void write_err(char* err_buf, size_t err_cap, const std::string& msg) {
    if (!err_buf || err_cap == 0) return;
    const size_t n = std::min(msg.size(), err_cap - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

std::string get_env_string(const char* name) {
#ifdef _WIN32
    char* raw = nullptr;
    size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || !raw) return {};
    std::string out(raw);
    std::free(raw);
    return out;
#else
    const char* raw = std::getenv(name);
    return raw ? std::string(raw) : std::string();
#endif
}

std::string resolve_default_cache_root(const strata::accord::WorkerCliOptions& cli) {
    if (!cli.cache_root.empty()) return cli.cache_root;
    if (std::string env = get_env_string("STRATA_PACK_CACHE_DIR"); !env.empty()) {
        return env;
    }
    if (std::string env = get_env_string("ACCORD_CACHE_DIR"); !env.empty()) {
        return (std::filesystem::path(env) / "strata_packs").string();
    }
#ifdef _WIN32
    if (std::string local = get_env_string("LOCALAPPDATA"); !local.empty()) {
        return (std::filesystem::path(local) / "Accord" / "strata_packs").string();
    }
#else
    if (std::string xdg = get_env_string("XDG_CACHE_HOME"); !xdg.empty()) {
        return (std::filesystem::path(xdg) / "accord" / "strata_packs").string();
    }
    if (std::string home = get_env_string("HOME"); !home.empty()) {
        return (std::filesystem::path(home) / ".cache" / "accord" / "strata_packs").string();
    }
#endif
    const std::filesystem::path model_dir = std::filesystem::path(cli.model_path).parent_path();
    if (!model_dir.empty()) {
        return (model_dir / ".strata_pack_cache").string();
    }
    return ".strata_pack_cache";
}

// ---------------------------------------------------------------------------
// Direct GGUF vocabulary, BPE/SPM tokenizer & chat template renderer
// ---------------------------------------------------------------------------

#include "../image/te/qwen2_tok_unicode.inc"

template <size_t N>
bool tok_in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
    size_t lo = 0;
    size_t hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}

bool tok_is_L(uint32_t c) { return tok_in_ranges(kUniL, c); }
bool tok_is_N(uint32_t c) { return tok_in_ranges(kUniN, c); }
bool tok_is_S(uint32_t c) { return tok_in_ranges(kUniS, c); }
bool tok_is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }
bool tok_is_other(uint32_t c) { return !tok_is_S(c) && !tok_is_L(c) && !tok_is_N(c); }

bool tok_folds_to(char letter, uint32_t c) {
    switch (letter) {
    case 's': return tok_in_ranges(kFold_s, c);
    case 't': return tok_in_ranges(kFold_t, c);
    case 'r': return tok_in_ranges(kFold_r, c);
    case 'e': return tok_in_ranges(kFold_e, c);
    case 'v': return tok_in_ranges(kFold_v, c);
    case 'm': return tok_in_ranges(kFold_m, c);
    case 'l': return tok_in_ranges(kFold_l, c);
    case 'd': return tok_in_ranges(kFold_d, c);
    default:  return false;
    }
}

std::string utf8_from_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

void decode_utf8_lossy(const std::string& s, std::vector<uint32_t>& cps, std::vector<size_t>& at) {
    cps.clear();
    at.clear();
    size_t p = 0;
    while (p < s.size()) {
        at.push_back(p);
        const unsigned char lead = static_cast<unsigned char>(s[p++]);
        if (lead < 0x80) {
            cps.push_back(lead);
            continue;
        }
        int count = 0;
        if (lead >= 0xC2 && lead <= 0xDF) count = 1;
        else if (lead >= 0xE0 && lead <= 0xEF) count = 2;
        else if (lead >= 0xF0 && lead <= 0xF4) count = 3;
        if (count == 0 || s.size() - p < static_cast<size_t>(count)) {
            cps.push_back(0xFFFD);
            continue;
        }
        uint32_t cp = lead & (0x7Fu >> count);
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            const unsigned char b = static_cast<unsigned char>(s[p + static_cast<size_t>(i)]);
            if ((b & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (b & 0x3Fu);
        }
        if (ok) {
            p += static_cast<size_t>(count);
            cps.push_back(cp);
        } else {
            cps.push_back(0xFFFD);
        }
    }
    at.push_back(s.size());
}

size_t pretok_match_at(const std::vector<uint32_t>& c, size_t i) {
    const size_t n = c.size();
    auto L = [&](size_t k) { return k < n && tok_is_L(c[k]); };
    if (c[i] == '\'' && i + 1 < n) {
        if (tok_folds_to('s', c[i + 1]) || tok_folds_to('t', c[i + 1])) return i + 2;
        if (i + 2 < n && tok_folds_to('r', c[i + 1]) && tok_folds_to('e', c[i + 2])) return i + 3;
        if (i + 2 < n && tok_folds_to('v', c[i + 1]) && tok_folds_to('e', c[i + 2])) return i + 3;
        if (tok_folds_to('m', c[i + 1])) return i + 2;
        if (i + 2 < n && tok_folds_to('l', c[i + 1]) && tok_folds_to('l', c[i + 2])) return i + 3;
        if (tok_folds_to('d', c[i + 1])) return i + 2;
    }
    {
        size_t k = i;
        if (!tok_is_crlf(c[i]) && !tok_is_L(c[i]) && !tok_is_N(c[i]) && L(i + 1)) k = i + 1;
        if (L(k)) {
            while (L(k)) ++k;
            return k;
        }
    }
    if (tok_is_N(c[i])) return i + 1;
    {
        size_t k = i;
        if (c[i] == ' ' && i + 1 < n && tok_is_other(c[i + 1])) k = i + 1;
        if (tok_is_other(c[k])) {
            while (k < n && tok_is_other(c[k])) ++k;
            while (k < n && tok_is_crlf(c[k])) ++k;
            return k;
        }
    }
    size_t w = i;
    while (w < n && tok_is_S(c[w])) ++w;
    for (size_t k = w; k > i; --k) {
        if (tok_is_crlf(c[k - 1])) return k;
    }
    if (w == n) return w;
    if (w - i >= 2) return w - 1;
    return w;
}

using ChatMsg = strata::accord::detail::ChatMessage;

struct Vocab {
    std::vector<std::string> pieces;
    std::vector<float> scores;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, int32_t> piece_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;
    std::vector<std::pair<std::string, int32_t>> specials;
    std::array<bool, 256> special_lead{};
    std::array<std::string, 256> byte_to_tok;
    std::unordered_set<int32_t> eos_ids;
    int32_t bos_id = -1;
    bool add_bos = false;
    size_t max_piece_len = 1;
    std::string model_type;   // "gpt2" / "llama" / "spm"
    std::string chat_template;
    int32_t block_count = 0;  // Optional `<arch>.block_count` discovered from header

    bool can_encode() const { return !pieces.empty() && !piece_to_id.empty(); }
    bool is_eos(int32_t id) const { return eos_ids.count(id) > 0; }
    bool has_tok(const std::string& s) const { return piece_to_id.find(s) != piece_to_id.end(); }

    bool uses_spm_space() const {
        // Explicit GPT-2 byte-level BPE (e.g. Qwen3.8-Flash-Next) must NEVER be misclassified
        // as SPM even if U+2581 appears as a regular character inside its 248K vocabulary.
        if (model_type == "gpt2") return false;
        return model_type == "llama" || model_type == "spm" || has_tok("\xE2\x96\x81");
    }

    void build_indices() {
        piece_to_id.clear();
        piece_to_id.reserve(pieces.size());
        max_piece_len = 1;
        for (size_t i = 0; i < pieces.size(); ++i) {
            piece_to_id[pieces[i]] = static_cast<int32_t>(i);
            if (pieces[i].size() > max_piece_len && pieces[i].size() <= 128) {
                max_piece_len = pieces[i].size();
            }
        }
        // Build GPT-2 bytes_to_unicode() table.
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[static_cast<size_t>(b)]
                ? static_cast<uint32_t>(b)
                : static_cast<uint32_t>(256 + extra++);
            byte_to_tok[static_cast<size_t>(b)] = utf8_from_cp(cp);
        }
        // Collect special / control tokens for exact splitting before BPE / SPM.
        std::unordered_set<std::string> seen_sp;
        specials.clear();
        special_lead.fill(false);
        auto add_special = [&](const std::string& p, int32_t id) {
            if (p.empty() || seen_sp.count(p)) return;
            seen_sp.insert(p);
            specials.emplace_back(p, id);
            special_lead[static_cast<unsigned char>(p[0])] = true;
        };
        for (size_t i = 0; i < pieces.size(); ++i) {
            const int32_t tt = i < token_types.size() ? token_types[i] : 1;
            const std::string& p = pieces[i];
            if (tt == 3 || tt == 4) {
                add_special(p, static_cast<int32_t>(i));
            } else if (p == "<|im_start|>" || p == "<|im_end|>" || p == "<|endoftext|>" ||
                       p == "<|turn>" || p == "<turn|>" || p == "<|channel>" || p == "<channel|>" ||
                       p == "<start_of_turn>" || p == "<end_of_turn>" || p == "<bos>" ||
                       p == "<eos>" || p == "<s>" || p == "</s>" || p == "[gMASK]" || p == "<sop>" ||
                       p == "<|system|>" || p == "<|user|>" || p == "<|assistant|>" ||
                       p == "<|eot_id|>" || p == "<|end|>" || p == "<think>" || p == "</think>" ||
                       p == "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>" ||
                       p == "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>" ||
                       p == "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") {
                add_special(p, static_cast<int32_t>(i));
            }
        }
        std::sort(specials.begin(), specials.end(), [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });
    }

    void emit_byte_fallback(unsigned char b, std::vector<int32_t>& out) const {
        char hex[8];
        std::snprintf(hex, sizeof(hex), "<0x%02X>", static_cast<unsigned>(b));
        if (auto it = piece_to_id.find(hex); it != piece_to_id.end()) {
            out.push_back(it->second);
            return;
        }
        if (auto it = piece_to_id.find(byte_to_tok[b]); it != piece_to_id.end()) {
            out.push_back(it->second);
        }
    }

    void encode_bpe_segment(const std::string& seg, std::vector<int32_t>& out,
                            size_t split_rel = std::string::npos,
                            size_t* out_split_idx = nullptr) const {
        std::vector<uint32_t> cps;
        std::vector<size_t> at;
        decode_utf8_lossy(seg, cps, at);
        std::string key;
        for (size_t i = 0; i < cps.size();) {
            const size_t e = pretok_match_at(cps, i);
            std::vector<std::string> word;
            word.reserve(at[e] - at[i]);
            for (size_t b = at[i]; b < at[e]; ++b) {
                word.push_back(byte_to_tok[static_cast<unsigned char>(seg[b])]);
            }
            while (word.size() >= 2) {
                int32_t best = std::numeric_limits<int32_t>::max();
                size_t best_idx = std::string::npos;
                for (size_t k = 0; k + 1 < word.size(); ++k) {
                    key.clear();
                    key.reserve(word[k].size() + 1u + word[k + 1].size());
                    key.append(word[k]);
                    key.push_back(' ');
                    key.append(word[k + 1]);
                    auto it = merge_rank.find(key);
                    if (it != merge_rank.end() && it->second < best) {
                        best = it->second;
                        best_idx = k;
                    }
                }
                if (best_idx == std::string::npos) break;
                const std::string a = word[best_idx];
                const std::string b = word[best_idx + 1];
                std::vector<std::string> nw;
                nw.reserve(word.size());
                for (size_t k = 0; k < word.size();) {
                    if (k + 1 < word.size() && word[k] == a && word[k + 1] == b) {
                        nw.push_back(a + b);
                        k += 2;
                    } else {
                        nw.push_back(std::move(word[k]));
                        ++k;
                    }
                }
                word.swap(nw);
            }
            for (const std::string& sym : word) {
                if (auto it = piece_to_id.find(sym); it != piece_to_id.end()) {
                    out.push_back(it->second);
                } else {
                    for (unsigned char b : sym) emit_byte_fallback(b, out);
                }
            }
            if (out_split_idx != nullptr && split_rel != std::string::npos &&
                at[e] == split_rel && e > 0u && e < cps.size() &&
                tok_is_crlf(cps[e - 1u]) && tok_is_L(cps[e])) {
                *out_split_idx = out.size();
            }
            i = e;
        }
    }

    void encode_spm_segment(const std::string& seg, bool prepend_space, std::vector<int32_t>& out) const {
        if (seg.empty()) return;
        std::string norm;
        norm.reserve(seg.size() + 16);
        if (prepend_space && seg[0] != ' ' && seg[0] != '\n') norm += "\xE2\x96\x81";
        for (char c : seg) {
            if (c == ' ') norm += "\xE2\x96\x81";
            else norm.push_back(c);
        }
        const size_t n = norm.size();
        const double kNegInf = -1e30;
        std::vector<double> dp(n + 1, kNegInf);
        std::vector<size_t> prev(n + 1, 0);
        std::vector<int32_t> tok_at(n + 1, -1);
        dp[0] = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (dp[i] <= kNegInf * 0.5) continue;
            bool matched = false;
            const size_t lim = std::min(n - i, max_piece_len);
            for (size_t len = 1; len <= lim; ++len) {
                auto it = piece_to_id.find(norm.substr(i, len));
                if (it != piece_to_id.end()) {
                    const int32_t id = it->second;
                    const double sc = static_cast<size_t>(id) < scores.size()
                        ? static_cast<double>(scores[static_cast<size_t>(id)])
                        : -1.0;
                    if (dp[i] + sc > dp[i + len]) {
                        dp[i + len] = dp[i] + sc;
                        prev[i + len] = i;
                        tok_at[i + len] = id;
                    }
                    matched = true;
                }
            }
            if (!matched || dp[i + 1] <= kNegInf * 0.5) {
                const double pen = dp[i] - 100.0;
                if (pen > dp[i + 1]) {
                    dp[i + 1] = pen;
                    prev[i + 1] = i;
                    tok_at[i + 1] = -2 - static_cast<int32_t>(static_cast<unsigned char>(norm[i]));
                }
            }
        }
        std::vector<int32_t> rev;
        for (size_t cur = n; cur > 0; cur = prev[cur]) {
            rev.push_back(tok_at[cur]);
        }
        for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
            if (*it >= 0) out.push_back(*it);
            else emit_byte_fallback(static_cast<unsigned char>(-2 - *it), out);
        }
    }

    void encode_spm_bpe_segment(const std::string& seg, std::vector<int32_t>& out) const {
        if (seg.empty()) return;
        std::string norm;
        norm.reserve(seg.size() + 16);
        for (char c : seg) {
            if (c == ' ') norm += "\xE2\x96\x81";
            else norm.push_back(c);
        }
        std::vector<uint32_t> cps;
        std::vector<size_t> at;
        decode_utf8_lossy(norm, cps, at);
        std::vector<std::string> word;
        word.reserve(cps.size());
        for (size_t i = 0; i < cps.size(); ++i) {
            word.push_back(norm.substr(at[i], at[i + 1] - at[i]));
        }
        while (word.size() >= 2) {
            int32_t best = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t k = 0; k + 1 < word.size(); ++k) {
                auto it = merge_rank.find(word[k] + " " + word[k + 1]);
                if (it != merge_rank.end() && it->second < best) {
                    best = it->second;
                    best_idx = k;
                }
            }
            if (best_idx == std::string::npos) break;
            const std::string a = word[best_idx];
            const std::string b = word[best_idx + 1];
            std::vector<std::string> nw;
            nw.reserve(word.size());
            for (size_t k = 0; k < word.size();) {
                if (k + 1 < word.size() && word[k] == a && word[k + 1] == b) {
                    nw.push_back(a + b);
                    k += 2;
                } else {
                    nw.push_back(std::move(word[k]));
                    ++k;
                }
            }
            word.swap(nw);
        }
        for (const std::string& sym : word) {
            if (auto it = piece_to_id.find(sym); it != piece_to_id.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char b : sym) emit_byte_fallback(b, out);
            }
        }
    }

    std::vector<int32_t> encode(const std::string& text,
                                size_t split_byte_pos = std::string::npos,
                                size_t* out_split_tok_idx = nullptr) const {
        std::vector<int32_t> out;
        if (out_split_tok_idx != nullptr) {
            *out_split_tok_idx = std::string::npos;
        }
        const bool spm_space = uses_spm_space();
        const bool has_merges = !merge_rank.empty();
        size_t pos = 0;
        size_t seg_start = 0;
        bool at_start = true;
        auto flush_seg = [&](size_t end) {
            if (end <= seg_start) return;
            const std::string seg = text.substr(seg_start, end - seg_start);
            const bool want_seg_split =
                (out_split_tok_idx != nullptr && split_byte_pos != std::string::npos &&
                 split_byte_pos > seg_start && split_byte_pos < end);
            if (!spm_space && (model_type == "gpt2" || has_merges)) {
                encode_bpe_segment(seg, out,
                                   want_seg_split ? (split_byte_pos - seg_start) : std::string::npos,
                                   want_seg_split ? out_split_tok_idx : nullptr);
            } else if (spm_space && has_merges) {
                encode_spm_bpe_segment(seg, out);
            } else {
                encode_spm_segment(seg, at_start, out);
            }
            at_start = false;
        };
        while (pos < text.size()) {
            bool found_sp = false;
            if (special_lead[static_cast<unsigned char>(text[pos])]) {
                for (const auto& [sp, id] : specials) {
                    if (text.compare(pos, sp.size(), sp) == 0) {
                        flush_seg(pos);
                        if (out_split_tok_idx != nullptr && split_byte_pos == pos) {
                            *out_split_tok_idx = out.size();
                        }
                        out.push_back(id);
                        pos += sp.size();
                        seg_start = pos;
                        at_start = false;
                        if (out_split_tok_idx != nullptr && split_byte_pos == pos) {
                            *out_split_tok_idx = out.size();
                        }
                        found_sp = true;
                        break;
                    }
                }
            }
            if (!found_sp) ++pos;
        }
        flush_seg(text.size());
        if (out_split_tok_idx != nullptr && split_byte_pos == text.size()) {
            *out_split_tok_idx = out.size();
        }
        return out;
    }

    std::string format_chat(const std::vector<ChatMsg>& msgs,
                            int enable_thinking /* -1=auto, 0=off, 1=on */,
                            bool add_generation_prompt = true) const {
        return strata::accord::detail::format_chat_template(
            msgs,
            enable_thinking,
            add_generation_prompt,
            chat_template,
            [this](const std::string& tok) { return has_tok(tok); },
            strata::accord::format_im_thinking_suffix);
    }

    std::string decode_piece(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= pieces.size()) return {};
        const std::string& raw = pieces[static_cast<size_t>(id)];
        if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
            auto nib = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int hi = nib(raw[3]);
            const int lo = nib(raw[4]);
            if (hi >= 0 && lo >= 0) {
                return std::string(1, static_cast<char>(static_cast<unsigned char>((hi << 4) | lo)));
            }
        }
        if (uses_spm_space()) return decode_spm(raw);
        if (model_type == "gpt2") return decode_gpt2_bpe(raw);
        return raw;
    }

    static std::string decode_spm(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            if (i + 2 < s.size() &&
                static_cast<unsigned char>(s[i]) == 0xE2 &&
                static_cast<unsigned char>(s[i + 1]) == 0x96 &&
                static_cast<unsigned char>(s[i + 2]) == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(s[i++]);
            }
        }
        return out;
    }

    static const std::array<int, 512>& gpt2_unicode_to_byte() {
        static const std::array<int, 512> lut = [] {
            std::array<int, 512> m;
            m.fill(-1);
            std::array<bool, 256> direct{};
            for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
            for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
            for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;
            int n = 0;
            for (int b = 0; b < 256; ++b) {
                if (direct[static_cast<size_t>(b)]) m[static_cast<size_t>(b)] = b;
                else m[static_cast<size_t>(256 + n++)] = b;
            }
            return m;
        }();
        return lut;
    }

    static std::string decode_gpt2_bpe(const std::string& s) {
        const auto& lut = gpt2_unicode_to_byte();
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            uint32_t cp = 0;
            size_t len = 1;
            if ((c & 0x80) == 0) {
                cp = c;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = (static_cast<uint32_t>(c & 0x1F) << 6) |
                     static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1]) & 0x3F);
                len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cp = (static_cast<uint32_t>(c & 0x0F) << 12) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                     static_cast<uint32_t>(static_cast<unsigned char>(s[i + 2]) & 0x3F);
                len = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
                cp = (static_cast<uint32_t>(c & 0x07) << 18) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                     static_cast<uint32_t>(static_cast<unsigned char>(s[i + 3]) & 0x3F);
                len = 4;
            }
            if (cp < 512 && lut[cp] >= 0) {
                out.push_back(static_cast<char>(static_cast<unsigned char>(lut[cp])));
            } else {
                out.append(s, i, len);
            }
            i += len;
        }
        return out;
    }
};

// Streaming buffered GGUF header reader (avoids mapping multi-10 GiB files just for vocab KV).
struct StreamCur {
    std::ifstream& f;

    template <typename T>
    T read() {
        T v{};
        f.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(T)));
        if (!f) throw std::runtime_error("GGUF vocab: unexpected EOF");
        return v;
    }

    std::string str() {
        const uint64_t n = read<uint64_t>();
        if (n > (1ull << 26)) throw std::runtime_error("GGUF vocab: string length exceeds cap");
        std::string s(static_cast<size_t>(n), '\0');
        if (n > 0) {
            f.read(s.data(), static_cast<std::streamsize>(n));
            if (!f) throw std::runtime_error("GGUF vocab: truncated string");
        }
        return s;
    }

    static size_t fixed_elem_size(uint32_t t) {
        switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    }

    void skip_bytes(uint64_t n) {
        while (n > 0) {
            const uint64_t step = std::min<uint64_t>(n, 1ull << 30);
            f.seekg(static_cast<std::streamoff>(step), std::ios::cur);
            if (!f) throw std::runtime_error("GGUF vocab: seek past EOF");
            n -= step;
        }
    }

    void skip_val(uint32_t t, int depth = 0) {
        if (depth > 3) throw std::runtime_error("GGUF vocab: excessive array nesting");
        const size_t fs = fixed_elem_size(t);
        if (fs > 0) {
            skip_bytes(fs);
            return;
        }
        if (t == 8) {
            const uint64_t n = read<uint64_t>();
            if (n > (1ull << 30)) throw std::runtime_error("GGUF vocab: string skip OOB");
            skip_bytes(n);
            return;
        }
        if (t == 9) {
            const uint32_t et = read<uint32_t>();
            const uint64_t cnt = read<uint64_t>();
            const size_t efs = fixed_elem_size(et);
            if (efs > 0) {
                if (cnt > (std::numeric_limits<uint64_t>::max() / efs)) {
                    throw std::runtime_error("GGUF vocab: array byte size overflow");
                }
                skip_bytes(cnt * efs);
            } else {
                for (uint64_t i = 0; i < cnt; ++i) skip_val(et, depth + 1);
            }
            return;
        }
        throw std::runtime_error("GGUF vocab: unknown metadata type");
    }

    bool read_int_scalar(uint32_t vtype, int64_t& out) {
        switch (vtype) {
        case 0: out = static_cast<int64_t>(read<uint8_t>());  return true;
        case 1: out = static_cast<int64_t>(read<int8_t>());   return true;
        case 2: out = static_cast<int64_t>(read<uint16_t>()); return true;
        case 3: out = static_cast<int64_t>(read<int16_t>());  return true;
        case 4: out = static_cast<int64_t>(read<uint32_t>()); return true;
        case 5: out = static_cast<int64_t>(read<int32_t>());  return true;
        case 10: out = static_cast<int64_t>(read<uint64_t>()); return true;
        case 11: out = read<int64_t>(); return true;
        default: return false;
        }
    }
};

Vocab load_gguf_vocab_from_file(const std::string& path) {
    Vocab v;
    if (path.empty()) return v;
    std::ifstream f(path, std::ios::binary);
    if (!f) return v;
    std::vector<char> io_buf(1u << 20);
    f.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

    StreamCur c{f};
    const uint32_t magic = c.read<uint32_t>();
    if (magic != 0x46554747u) return v; // "GGUF"
    const uint32_t ver = c.read<uint32_t>();
    if (ver < 2 || ver > 3) return v;
    (void) c.read<uint64_t>(); // n_tensors
    const uint64_t n_kv = c.read<uint64_t>();

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str();
        const uint32_t vtype = c.read<uint32_t>();

        if (key == "tokenizer.ggml.model" && vtype == 8) {
            v.model_type = c.str();
        } else if (key == "tokenizer.chat_template" && vtype == 8) {
            v.chat_template = c.str();
        } else if (key == "tokenizer.ggml.bos_token_id" && (vtype == 4 || vtype == 5)) {
            v.bos_id = static_cast<int32_t>(c.read<uint32_t>());
        } else if (key == "tokenizer.ggml.add_bos_token" && vtype == 7) {
            v.add_bos = c.read<uint8_t>() != 0;
        } else if (key == "tokenizer.ggml.eos_token_id" ||
                   key == "tokenizer.ggml.eot_token_id" ||
                   key == "tokenizer.ggml.eom_token_id") {
            int64_t scalar = 0;
            if (c.read_int_scalar(vtype, scalar)) {
                if (scalar >= 0 && scalar <= std::numeric_limits<int32_t>::max()) {
                    v.eos_ids.insert(static_cast<int32_t>(scalar));
                }
            } else if (vtype == 9) {
                const uint32_t et = c.read<uint32_t>();
                const uint64_t cnt = c.read<uint64_t>();
                if (cnt <= 4096) {
                    for (uint64_t k = 0; k < cnt; ++k) {
                        int64_t elem = 0;
                        if (c.read_int_scalar(et, elem)) {
                            if (elem >= 0 && elem <= std::numeric_limits<int32_t>::max()) {
                                v.eos_ids.insert(static_cast<int32_t>(elem));
                            }
                        } else {
                            c.skip_val(et, 1);
                        }
                    }
                } else {
                    for (uint64_t k = 0; k < cnt; ++k) c.skip_val(et, 1);
                }
            } else {
                c.skip_val(vtype, 0);
            }
        } else if (key == "qwen4exp.block_count") {
            int64_t bc = 0;
            if (c.read_int_scalar(vtype, bc) && bc > 0 && bc <= 4096) {
                v.block_count = static_cast<int32_t>(bc);
            } else {
                c.skip_val(vtype, 0);
            }
        } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            const uint32_t et = c.read<uint32_t>();
            const uint64_t cnt = c.read<uint64_t>();
            if (et == 8 && cnt <= (1u << 22)) {
                v.pieces.reserve(static_cast<size_t>(cnt));
                for (uint64_t k = 0; k < cnt; ++k) v.pieces.push_back(c.str());
            } else {
                for (uint64_t k = 0; k < cnt; ++k) c.skip_val(et, 1);
            }
        } else if (key == "tokenizer.ggml.merges" && vtype == 9) {
            const uint32_t et = c.read<uint32_t>();
            const uint64_t cnt = c.read<uint64_t>();
            if (et == 8 && cnt <= (1u << 22)) {
                v.merge_rank.reserve(static_cast<size_t>(cnt));
                for (uint64_t k = 0; k < cnt; ++k) {
                    v.merge_rank[c.str()] = static_cast<int32_t>(k);
                }
            } else {
                for (uint64_t k = 0; k < cnt; ++k) c.skip_val(et, 1);
            }
        } else if (key == "tokenizer.ggml.scores" && vtype == 9) {
            const uint32_t et = c.read<uint32_t>();
            const uint64_t cnt = c.read<uint64_t>();
            if (et == 6 && cnt <= (1u << 22)) {
                v.scores.reserve(static_cast<size_t>(cnt));
                for (uint64_t k = 0; k < cnt; ++k) v.scores.push_back(c.read<float>());
            } else {
                for (uint64_t k = 0; k < cnt; ++k) c.skip_val(et, 1);
            }
        } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
            const uint32_t et = c.read<uint32_t>();
            const uint64_t cnt = c.read<uint64_t>();
            if ((et == 4 || et == 5) && cnt <= (1u << 22)) {
                v.token_types.reserve(static_cast<size_t>(cnt));
                for (uint64_t k = 0; k < cnt; ++k) {
                    v.token_types.push_back(static_cast<int32_t>(c.read<uint32_t>()));
                }
            } else {
                for (uint64_t k = 0; k < cnt; ++k) c.skip_val(et, 1);
            }
        } else {
            c.skip_val(vtype, 0);
        }
    }

    for (size_t id = 0; id < v.pieces.size(); ++id) {
        const std::string& p = v.pieces[id];
        if (p == "<|im_end|>" || p == "<|endoftext|>" || p == "<end_of_turn>" || p == "<turn|>" ||
            p == "<|eot_id|>" || p == "<|user|>" || p == "<|end|>" || p == "</s>") {
            v.eos_ids.insert(static_cast<int32_t>(id));
        }
    }
    v.build_indices();
    return v;
}

// ---------------------------------------------------------------------------
// Minimal strict JSON parser for LeaderChatPrepareReq
// ---------------------------------------------------------------------------

struct JsonCur {
    const char* p = nullptr;
    const char* end = nullptr;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool eat(char c) {
        ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }
    static int hex4(const char* s) {
        int v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[i];
            const int d = (c >= '0' && c <= '9') ? (c - '0')
                        : (c >= 'a' && c <= 'f') ? (c - 'a' + 10)
                        : (c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1;
            if (d < 0) return -1;
            v = (v << 4) | d;
        }
        return v;
    }
    std::string str() {
        ws();
        if (p >= end || *p != '"') throw std::runtime_error("JSON: expected string");
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            const char c = *p++;
            if (c == '\\') {
                if (p >= end) throw std::runtime_error("JSON: truncated escape");
                const char e = *p++;
                switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (end - p < 4) throw std::runtime_error("JSON: truncated \\u");
                    int cp = hex4(p);
                    if (cp < 0) throw std::runtime_error("JSON: bad \\u");
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const int lo = hex4(p + 2);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            p += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                    out += utf8_from_cp(static_cast<uint32_t>(cp));
                    break;
                }
                default: throw std::runtime_error("JSON: bad escape");
                }
            } else {
                out.push_back(c);
            }
        }
        if (p >= end || *p != '"') throw std::runtime_error("JSON: unterminated string");
        ++p;
        return out;
    }
    void skip_val(int depth = 0) {
        if (depth > 16) throw std::runtime_error("JSON: too deep");
        ws();
        if (p >= end) throw std::runtime_error("JSON: EOF");
        if (*p == '"') { (void) str(); return; }
        if (*p == '{') {
            ++p;
            if (eat('}')) return;
            for (;;) {
                (void) str();
                if (!eat(':')) throw std::runtime_error("JSON: expected :");
                skip_val(depth + 1);
                if (eat('}')) return;
                if (!eat(',')) throw std::runtime_error("JSON: expected ,");
            }
        }
        if (*p == '[') {
            ++p;
            if (eat(']')) return;
            for (;;) {
                skip_val(depth + 1);
                if (eat(']')) return;
                if (!eat(',')) throw std::runtime_error("JSON: expected ,");
            }
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
            ++p;
        }
    }
};

void parse_chat_prepare_req(const char* buf, size_t len, std::vector<ChatMsg>& msgs, int& enable_thinking) {
    msgs.clear();
    enable_thinking = -1;
    if (!buf || len == 0) throw std::runtime_error("LeaderChatPrepareReq: empty body");
    JsonCur j{buf, buf + len};
    if (!j.eat('{')) throw std::runtime_error("LeaderChatPrepareReq: expected object");
    if (j.eat('}')) return;
    for (;;) {
        const std::string key = j.str();
        if (!j.eat(':')) throw std::runtime_error("LeaderChatPrepareReq: expected :");
        if (key == "messages") {
            if (!j.eat('[')) throw std::runtime_error("LeaderChatPrepareReq: messages not array");
            if (!j.eat(']')) {
                for (;;) {
                    if (!j.eat('{')) throw std::runtime_error("LeaderChatPrepareReq: msg not object");
                    ChatMsg m;
                    if (!j.eat('}')) {
                        for (;;) {
                            const std::string mk = j.str();
                            if (!j.eat(':')) throw std::runtime_error("LeaderChatPrepareReq: expected :");
                            if (mk == "role") m.role = j.str();
                            else if (mk == "content") m.content = j.str();
                            else j.skip_val(2);
                            if (j.eat('}')) break;
                            if (!j.eat(',')) throw std::runtime_error("LeaderChatPrepareReq: expected ,");
                        }
                    }
                    msgs.push_back(std::move(m));
                    if (j.eat(']')) break;
                    if (!j.eat(',')) throw std::runtime_error("LeaderChatPrepareReq: expected ,");
                }
            }
        } else if (key == "enable_thinking") {
            j.ws();
            if (j.end - j.p >= 4 && std::memcmp(j.p, "true", 4) == 0) {
                enable_thinking = 1;
                j.p += 4;
            } else if (j.end - j.p >= 5 && std::memcmp(j.p, "false", 5) == 0) {
                enable_thinking = 0;
                j.p += 5;
            } else {
                j.skip_val(1);
            }
        } else {
            j.skip_val(1);
        }
        if (j.eat('}')) break;
        if (!j.eat(',')) throw std::runtime_error("LeaderChatPrepareReq: expected ,");
    }
}

// ---------------------------------------------------------------------------
// Worker context & ACRD 0.6.0 C-ABI callbacks
// ---------------------------------------------------------------------------

struct WorkerCtx {
    std::unique_ptr<strata::accord::StrataStageRuntime> runtime;
    Vocab vocab;
    bool is_first_stage = true;
    bool is_final_stage = true;
    bool head_output = false;
    bool stop_eos = true;

    bool owns_output() const { return is_final_stage || head_output; }

    // Persistent callback buffers valid until the next callback invocation.
    std::vector<strata::accord::RemoteTapSlice> scratch_taps;
    std::vector<strata::accord::RemoteTapSlice> collected_taps;
    std::vector<acrd_tap_out_t> tap_outs;
    std::vector<std::string> emitted_pieces;
    std::vector<acrd_emitted_token_t> emitted_items;
    std::vector<uint32_t> next_window;

    void marshal_remote_taps(const acrd_forward_view_t* req) {
        scratch_taps.clear();
        if (!req || !req->remote_taps || req->n_remote_taps == 0) return;
        scratch_taps.reserve(req->n_remote_taps);
        for (size_t i = 0; i < req->n_remote_taps; ++i) {
            const acrd_tap_view_t& tv = req->remote_taps[i];
            if ((tv.n_rows > 0 && tv.tap_width > 0) && !tv.data_f32) {
                throw std::runtime_error("remote_taps entry has null data_f32 with non-zero dimensions");
            }
            strata::accord::RemoteTapSlice s;
            s.layer_id = tv.layer_id;
            s.tap_width = tv.tap_width;
            s.n_rows = tv.n_rows;
            s.data_f32 = tv.data_f32;
            scratch_taps.push_back(s);
        }
    }
};

void cb_on_listening(void* /*raw_ctx*/, uint16_t bound_port) {
    std::fprintf(stderr, "accord-engine-strata: listening on port %u\n", static_cast<unsigned>(bound_port));
    std::fflush(stderr);
}

int cb_on_forward(void* raw_ctx, const acrd_forward_view_t* req, float* out_hidden_f32,
                  size_t out_hidden_cap, uint32_t* out_rows, uint32_t* out_new_pos,
                  char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!ctx || !ctx->runtime || !req || !out_rows || !out_new_pos) {
            throw std::runtime_error("on_forward: invalid null argument");
        }
        if (req->n_tokens == 0) {
            *out_rows = 0;
            *out_new_pos = req->position;
            return 0;
        }
        if (ctx->is_first_stage && !req->token_ids) {
            throw std::runtime_error("first stage requires token_ids");
        }
        if (!ctx->is_first_stage && !req->hidden_in_f32) {
            throw std::runtime_error("non-first stage requires hidden_in_f32");
        }
        ctx->marshal_remote_taps(req);

        const bool is_prefill = req->is_prefill != 0;
        const bool tail_reduce = (req->op_flags & ACRD_OP_FLAG_TAIL_REDUCE) != 0;
        const bool no_hidden_out = (req->op_flags & ACRD_OP_FLAG_NO_HIDDEN_OUT) != 0;
        if (!no_hidden_out) {
            const size_t expected_rows = tail_reduce ? 1u : static_cast<size_t>(req->n_tokens);
            const size_t needed = expected_rows * static_cast<size_t>(req->row_width);
            if (!out_hidden_f32 || needed > out_hidden_cap) {
                throw std::runtime_error("out_hidden_f32 buffer missing or capacity exceeded in on_forward");
            }
        }
        const strata::accord::RemoteTapSlice* taps_ptr =
            ctx->scratch_taps.empty() ? nullptr : ctx->scratch_taps.data();

        std::string err;
        if (!ctx->runtime->forward(
                is_prefill,
                req->position,
                req->rollback_tokens,
                req->n_tokens,
                req->token_ids,
                req->hidden_in_f32,
                taps_ptr,
                ctx->scratch_taps.size(),
                tail_reduce,
                no_hidden_out,
                out_hidden_f32,
                out_rows,
                out_new_pos,
                err)) {
            write_err(err_buf, err_cap, err.empty() ? "StrataStageRuntime::forward failed" : err);
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_forward");
        return 1;
    }
}

int cb_on_collect_taps(void* raw_ctx, const acrd_forward_view_t* req,
                       const acrd_tap_out_t** out_taps, size_t* out_n_taps,
                       char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!ctx || !ctx->runtime || !req || !out_taps || !out_n_taps) {
            throw std::runtime_error("on_collect_taps: invalid null argument");
        }
        if (ctx->owns_output() || req->n_tokens == 0) {
            *out_taps = nullptr;
            *out_n_taps = 0;
            return 0;
        }
        std::string err;
        if (!ctx->runtime->collect_exported_taps(req->n_tokens, ctx->collected_taps, err)) {
            write_err(err_buf, err_cap, err.empty() ? "StrataStageRuntime::collect_exported_taps failed" : err);
            return 1;
        }
        if (ctx->collected_taps.empty()) {
            *out_taps = nullptr;
            *out_n_taps = 0;
            return 0;
        }
        ctx->tap_outs.resize(ctx->collected_taps.size());
        for (size_t i = 0; i < ctx->collected_taps.size(); ++i) {
            const strata::accord::RemoteTapSlice& s = ctx->collected_taps[i];
            acrd_tap_out_t desc{};
            desc.layer_id = s.layer_id;
            desc.tap_order = 0u;
            desc._pad0 = 0u;
            desc._pad1 = 0u;
            desc.tap_width = s.tap_width;
            desc.n_rows = s.n_rows;
            desc.data_f32 = s.data_f32;
            ctx->tap_outs[i] = desc;
        }
        *out_taps = ctx->tap_outs.data();
        *out_n_taps = ctx->tap_outs.size();
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_collect_taps");
        return 1;
    }
}

int cb_on_stage_output_step(void* raw_ctx, const acrd_forward_view_t* req,
                            const acrd_sampling_params_t* sampling, uint32_t max_draft_tokens,
                            acrd_output_step_result_t* out_res, char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!ctx || !ctx->runtime || !req || !out_res) {
            throw std::runtime_error("on_stage_output_step: invalid null argument");
        }
        if (!ctx->owns_output()) {
            throw std::runtime_error("StageOutputStep called on non-output stage");
        }
        if (req->n_tokens == 0) {
            throw std::runtime_error("StageOutputStep n_tokens == 0");
        }
        if (!req->token_ids) {
            throw std::runtime_error("StageOutputStep requires token_ids");
        }
        const bool is_prefill_final = (req->op_flags & ACRD_OP_FLAG_PREFILL_FINAL) != 0;
        const bool is_tail_reduce   = (req->op_flags & ACRD_OP_FLAG_TAIL_REDUCE) != 0;
        const bool is_no_hidden_out = (req->op_flags & ACRD_OP_FLAG_NO_HIDDEN_OUT) != 0;
        const bool is_drafter_feed  = is_no_hidden_out && !is_prefill_final;
        if (!ctx->is_first_stage && !req->hidden_in_f32) {
            throw std::runtime_error("StageOutputStep on non-first stage requires hidden_in_f32");
        }
        if (ctx->head_output && !is_drafter_feed && !req->hidden_in_f32) {
            throw std::runtime_error("StageOutputStep in head-output mode requires hidden_in_f32");
        }

        ctx->marshal_remote_taps(req);
        const strata::accord::RemoteTapSlice* taps_ptr =
            ctx->scratch_taps.empty() ? nullptr : ctx->scratch_taps.data();

        strata::accord::SamplingConfig sc;
        if (sampling) {
            sc.temperature = sampling->temperature;
            sc.top_p = sampling->top_p;
            sc.min_p = sampling->min_p;
            sc.top_k = sampling->top_k;
            sc.repeat_penalty = sampling->repeat_penalty;
            sc.seed = sampling->seed;
            sc.recent_tokens = sampling->recent_tokens;
            sc.n_recent = sampling->n_recent;
        }

        const uint32_t eff_max_draft = ctx->runtime->has_native_drafter() ? max_draft_tokens : 0u;

        strata::accord::StepOutput step_out;
        std::string err;
        if (!ctx->runtime->stage_output_step(
                is_prefill_final,
                is_tail_reduce,
                is_no_hidden_out,
                req->position,
                req->rollback_tokens,
                req->n_tokens,
                req->token_ids,
                req->hidden_in_f32,
                taps_ptr,
                ctx->scratch_taps.size(),
                sc,
                eff_max_draft,
                step_out,
                err)) {
            write_err(err_buf, err_cap, err.empty() ? "StrataStageRuntime::stage_output_step failed" : err);
            return 1;
        }

        if (!is_drafter_feed && step_out.emitted_tokens.empty()) {
            throw std::runtime_error("StrataStageRuntime::stage_output_step returned 0 emitted tokens");
        }

        ctx->emitted_pieces.clear();
        ctx->emitted_items.clear();
        ctx->emitted_pieces.reserve(step_out.emitted_tokens.size());
        ctx->emitted_items.reserve(step_out.emitted_tokens.size());

        bool any_terminal = false;
        for (size_t i = 0; i < step_out.emitted_tokens.size(); ++i) {
            const uint32_t tok = step_out.emitted_tokens[i];
            uint8_t flags = (i < step_out.emitted_flags.size()) ? step_out.emitted_flags[i] : 0u;
            if (ctx->stop_eos && ctx->vocab.is_eos(static_cast<int32_t>(tok))) {
                flags |= static_cast<uint8_t>(ACRD_TOKEN_FLAG_EOS);
            }
            const bool is_term = (flags & (ACRD_TOKEN_FLAG_EOS | ACRD_TOKEN_FLAG_STOP)) != 0;
            if (is_term) any_terminal = true;
            ctx->emitted_pieces.push_back(is_term ? std::string() : ctx->vocab.decode_piece(static_cast<int32_t>(tok)));
            ctx->emitted_items.push_back(acrd_emitted_token_t{
                tok,
                flags,
                nullptr,
                0,
            });
        }

        // Populate piece pointers AFTER all push_backs so vector reallocation cannot invalidate them.
        for (size_t i = 0; i < ctx->emitted_items.size(); ++i) {
            ctx->emitted_items[i].piece_utf8 = ctx->emitted_pieces[i].empty()
                ? nullptr
                : reinterpret_cast<const uint8_t*>(ctx->emitted_pieces[i].data());
            ctx->emitted_items[i].piece_len = ctx->emitted_pieces[i].size();
        }

        ctx->next_window.clear();
        if (!any_terminal) {
            ctx->next_window = std::move(step_out.next_window_tokens);
        }

        out_res->new_committed_pos = step_out.new_committed_pos;
        out_res->accepted_count = step_out.accepted_count;
        out_res->upstream_rollback_tokens = step_out.upstream_rollback_tokens;
        out_res->emitted = ctx->emitted_items.empty() ? nullptr : ctx->emitted_items.data();
        out_res->emitted_count = ctx->emitted_items.size();
        out_res->next_window_tokens = ctx->next_window.empty() ? nullptr : ctx->next_window.data();
        out_res->next_window_len = ctx->next_window.size();
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_stage_output_step");
        return 1;
    }
}

int cb_on_finalize_turn(void* raw_ctx, uint16_t /*slot_id*/, uint32_t expected_pos,
                        uint32_t pending_token, const float* pending_hidden_f32,
                        float* out_hidden_f32, size_t out_hidden_cap, uint8_t* out_flushed,
                        uint32_t* out_final_pos, char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!ctx || !ctx->runtime || !out_flushed || !out_final_pos) {
            throw std::runtime_error("on_finalize_turn: invalid null argument");
        }
        if (pending_token != UINT32_MAX && !ctx->is_final_stage) {
            const size_t needed =
                static_cast<size_t>(ctx->runtime->hidden_dim()) * static_cast<size_t>(ctx->runtime->hc_n());
            if (!out_hidden_f32 || needed > out_hidden_cap) {
                throw std::runtime_error("out_hidden_f32 buffer missing or capacity exceeded in on_finalize_turn");
            }
        }
        std::string err;
        if (!ctx->runtime->finalize_turn(
                expected_pos,
                pending_token,
                pending_hidden_f32,
                out_hidden_f32,
                out_flushed,
                out_final_pos,
                err)) {
            write_err(err_buf, err_cap, err.empty() ? "StrataStageRuntime::finalize_turn failed" : err);
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_finalize_turn");
        return 1;
    }
}

int cb_on_reset(void* raw_ctx, uint16_t /*slot_id*/, uint8_t clear_snaps,
                char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!ctx || !ctx->runtime) {
            throw std::runtime_error("on_reset: invalid null argument");
        }
        std::string err;
        if (!ctx->runtime->reset(clear_snaps != 0, err)) {
            write_err(err_buf, err_cap, err.empty() ? "StrataStageRuntime::reset failed" : err);
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_reset");
        return 1;
    }
}

int cb_on_save_state(void* raw_ctx, uint16_t /*slot_id*/, uint64_t snap_id,
                     const uint8_t prefix_hash[32], uint64_t ram_budget_bytes,
                     uint64_t* out_used_bytes, uint8_t* out_saved,
                     char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!ctx || !ctx->runtime || !prefix_hash || !out_used_bytes || !out_saved) {
            throw std::runtime_error("on_save_state: invalid null argument");
        }
        std::string err;
        if (!ctx->runtime->save_state(
                snap_id, prefix_hash, ram_budget_bytes, out_used_bytes, out_saved, err)) {
            write_err(err_buf, err_cap, err.empty() ? "StrataStageRuntime::save_state failed" : err);
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_save_state");
        return 1;
    }
}

int cb_on_restore_state(void* raw_ctx, uint16_t /*slot_id*/, uint64_t snap_id,
                        const uint8_t expected_prefix_hash[32], uint32_t* out_pos,
                        uint8_t* out_restored, char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!ctx || !ctx->runtime || !expected_prefix_hash || !out_pos || !out_restored) {
            throw std::runtime_error("on_restore_state: invalid null argument");
        }
        std::string err;
        if (!ctx->runtime->restore_state(
                snap_id, expected_prefix_hash, out_pos, out_restored, err)) {
            write_err(err_buf, err_cap, err.empty() ? "StrataStageRuntime::restore_state failed" : err);
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_restore_state");
        return 1;
    }
}

bool prompt_ends_with_open_think(const std::string& p) noexcept {
    size_t end = p.size();
    while (end > 0 &&
           (p[end - 1] == ' ' || p[end - 1] == '\t' ||
            p[end - 1] == '\r' || p[end - 1] == '\n')) {
        --end;
    }
    constexpr char kTag[] = "<think>";
    constexpr size_t kTagLen = sizeof(kTag) - 1;
    return end >= kTagLen && p.compare(end - kTagLen, kTagLen, kTag) == 0;
}

int cb_on_chat_prepare_json(void* raw_ctx, const char* req_json, size_t req_len,
                            char* rsp_buf, size_t rsp_cap, size_t* out_rsp_len,
                            char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<WorkerCtx*>(raw_ctx);
    try {
        if (!ctx || !rsp_buf || !out_rsp_len) {
            throw std::runtime_error("on_chat_prepare_json: invalid null argument");
        }
        if (!ctx->vocab.can_encode()) {
            throw std::runtime_error("GGUF vocabulary unavailable for LeaderChatPrepare");
        }
        std::vector<ChatMsg> msgs;
        int enable_thinking = -1;
        parse_chat_prepare_req(req_json, req_len, msgs, enable_thinking);
        const std::string prompt_no_gen =
            ctx->vocab.format_chat(msgs, enable_thinking, /*add_generation_prompt=*/false);
        const std::string prompt =
            ctx->vocab.format_chat(msgs, enable_thinking, /*add_generation_prompt=*/true);
        // Tokenize the full prompt once and capture the exact token split at
        // `prompt_no_gen.size()` instead of running BPE twice over the entire 8K+ prompt.
        const bool exact_prefix =
            !prompt_no_gen.empty() &&
            prompt.size() >= prompt_no_gen.size() &&
            prompt.compare(0, prompt_no_gen.size(), prompt_no_gen) == 0;
        size_t split_tok_idx = std::string::npos;
        std::vector<int32_t> ids = ctx->vocab.encode(
            prompt,
            exact_prefix ? prompt_no_gen.size() : std::string::npos,
            exact_prefix ? &split_tok_idx : nullptr);
        std::vector<int32_t> gen_suffix;
        if (!strata::accord::detail::finalize_split_chat_prompt_and_suffix(
                ids, split_tok_idx, prompt_no_gen.empty(),
                ctx->vocab.add_bos, ctx->vocab.bos_id, gen_suffix)) {
            if (ctx->vocab.add_bos && ctx->vocab.bos_id >= 0 &&
                (ids.empty() || ids.front() != ctx->vocab.bos_id)) {
                ids.insert(ids.begin(), ctx->vocab.bos_id);
            }
            std::vector<int32_t> no_gen_ids;
            if (!prompt_no_gen.empty()) {
                no_gen_ids = ctx->vocab.encode(prompt_no_gen);
                if (ctx->vocab.add_bos && ctx->vocab.bos_id >= 0 &&
                    (no_gen_ids.empty() || no_gen_ids.front() != ctx->vocab.bos_id)) {
                    no_gen_ids.insert(no_gen_ids.begin(), ctx->vocab.bos_id);
                }
            }
            gen_suffix = strata::accord::detail::compute_generation_suffix_ids(
                no_gen_ids, ids, prompt_no_gen.empty());
        }
        if (ids.empty()) {
            throw std::runtime_error("LeaderChatPrepare encoded empty prompt_ids");
        }
        std::vector<int32_t> eos_list(ctx->vocab.eos_ids.begin(), ctx->vocab.eos_ids.end());
        std::sort(eos_list.begin(), eos_list.end());

        const bool open_think = prompt_ends_with_open_think(prompt);
        std::string json;
        json.reserve((ids.size() + gen_suffix.size() + eos_list.size()) * 8 + 112);
        json += "{\"prompt_ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) json.push_back(',');
            json += std::to_string(static_cast<uint32_t>(ids[i]));
        }
        json += "],\"generation_suffix_ids\":[";
        for (size_t i = 0; i < gen_suffix.size(); ++i) {
            if (i > 0) json.push_back(',');
            json += std::to_string(static_cast<uint32_t>(gen_suffix[i]));
        }
        json += "],\"eos_ids\":[";
        for (size_t i = 0; i < eos_list.size(); ++i) {
            if (i > 0) json.push_back(',');
            json += std::to_string(static_cast<uint32_t>(eos_list[i]));
        }
        json.push_back(']');
        if (open_think) {
            json += ",\"open_reasoning_close_tag\":\"</think>\"";
        }
        json.push_back('}');

        if (json.size() > rsp_cap) {
            throw std::runtime_error("LeaderChatPrepareRsp exceeds buffer capacity");
        }
        std::memcpy(rsp_buf, json.data(), json.size());
        *out_rsp_len = json.size();
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_cap, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_cap, "unknown C++ exception in on_chat_prepare_json");
        return 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    strata::accord::WorkerCliOptions cli;
    std::string err;
    if (!strata::accord::parse_worker_cli(argc, argv, cli, err)) {
        std::fprintf(stderr, "accord-engine-strata error: %s\n", err.c_str());
        return 1;
    }

    switch (cli.action) {
    case strata::accord::CliAction::kPrintCapabilities:
        return strata::accord::print_capabilities();
    case strata::accord::CliAction::kPrintProbe:
        return strata::accord::print_probe();
    case strata::accord::CliAction::kPrintHelp:
        strata::accord::print_usage();
        return (argc < 2) ? 1 : 0;
    case strata::accord::CliAction::kRunWorker:
        break;
    }

    for (const auto& ov : cli.overrides) {
        std::fprintf(stderr, "%s\n", ov.format_line().c_str());
    }
    if (!cli.summary_line.empty()) {
        std::fprintf(stderr, "%s\n", cli.summary_line.c_str());
    }
    for (const std::string& unk : cli.unknown_args) {
        std::fprintf(stderr, "accord-engine-strata: ignoring unknown arg '%s'\n", unk.c_str());
    }

    try {
        if (cli.model_path.empty()) {
            throw std::runtime_error("--model / --slice is required");
        }

        uint8_t manifest_id[32] = {};
        uint8_t slice_sha256[32] = {};
        if (!cli.manifest_id_hex.empty() &&
            !strata::accord::parse_hex32(cli.manifest_id_hex, manifest_id)) {
            throw std::runtime_error("invalid --manifest-id (expected 64 hex chars)");
        }
        if (!cli.slice_sha256_hex.empty() &&
            !strata::accord::parse_hex32(cli.slice_sha256_hex, slice_sha256)) {
            throw std::runtime_error("invalid --slice-sha256 (expected 64 hex chars)");
        }

        // 1. Resolve or auto-build zero-expert-copy native pack (+ optional DF2P / MTP conversion).
        const bool suppress_output_head = (cli.role_set && cli.role == ACRD_ROLE_STAGE);
        strata::accord::PackResolveOptions pack_opt;
        pack_opt.model_gguf = cli.model_path;
        pack_opt.explicit_pack = cli.pack_dir;
        pack_opt.explicit_dflash2 = (!suppress_output_head && cli.enable_dflash2 && !cli.enable_mtp)
                                        ? cli.draft_model_path : std::string();
        pack_opt.want_mtp = (!suppress_output_head && cli.enable_mtp);
        pack_opt.explicit_mtp_dir = (!suppress_output_head && cli.enable_mtp) ? cli.mtp_dir : std::string();
        pack_opt.explicit_mtp_gguf = (!suppress_output_head && cli.enable_mtp && cli.mtp_dir.empty())
                                         ? cli.draft_model_path : std::string();
        pack_opt.explicit_vocab = cli.draft_vocab_path;
        pack_opt.cache_root = resolve_default_cache_root(cli);

        strata::accord::ResolvedPack resolved_pack;
        if (!strata::accord::resolve_or_build_pack(pack_opt, resolved_pack, err)) {
            throw std::runtime_error("pack resolution failed: " + err);
        }
        if (!cli.ple_gguf.empty()) {
            resolved_pack.ple_gguf = cli.ple_gguf;
        }

        // 2. Load GGUF vocabulary & chat template from shard 1 (zero full-file mmap).
        WorkerCtx ctx;
        const std::string vocab_shard =
            resolved_pack.native_shard1.empty() ? cli.model_path : resolved_pack.native_shard1;
        ctx.vocab = load_gguf_vocab_from_file(vocab_shard);
        for (int32_t id : cli.eos_ids) {
            ctx.vocab.eos_ids.insert(id);
        }
        ctx.stop_eos = cli.stop_eos;

        // 3. Configure & initialize StrataStageRuntime.
        strata::accord::RuntimeConfig rt_cfg;
        rt_cfg.pack = resolved_pack;
        rt_cfg.first_layer = cli.first_layer;
        const int32_t compiled_layers = static_cast<int32_t>(strata::core::kCompiledGeometry.n_layers);
        if (cli.end_layer_set) {
            rt_cfg.end_layer = cli.end_layer;
        } else if (ctx.vocab.block_count > 0) {
            rt_cfg.end_layer = std::min(ctx.vocab.block_count, compiled_layers);
        } else {
            rt_cfg.end_layer = compiled_layers;
        }
        rt_cfg.head_output = cli.head_output;
        rt_cfg.suppress_output_head = suppress_output_head;
        rt_cfg.device = cli.gpu_device;
        rt_cfg.devices = strata::accord::effective_gpu_devices(cli);
        rt_cfg.device_vram_budgets = cli.device_vram_budgets;
        rt_cfg.device_splits = cli.device_splits;
        rt_cfg.max_context = cli.max_context;
        rt_cfg.max_chunk = static_cast<int32_t>(cli.max_chunk);
        rt_cfg.max_window = static_cast<int32_t>(cli.max_window);
        rt_cfg.cpu_threads = cli.threads;
        rt_cfg.ram_keep_gib = cli.ram_keep_gib;
        rt_cfg.resident_budget_gib = strata::accord::resolve_effective_resident_budget_gib(
            cli.ssd_experts, cli.resident_budget_gib, cli.memory_cap_bytes);
        rt_cfg.mmap_experts = cli.mmap_experts;
        rt_cfg.vram_margin_mib = cli.vram_margin_mib;
        if (rt_cfg.devices.size() <= 1 && (cli.vram_budget_set || cli.device_vram_budgets.size() == 1)) {
            const uint64_t eff_budget =
                cli.device_vram_budgets.size() == 1 ? cli.device_vram_budgets[0] : cli.vram_budget_bytes;
            const uint64_t total_vram = strata::accord::query_gpu_total_vram_bytes(rt_cfg.device);
            rt_cfg.vram_margin_mib = strata::accord::detail::compute_device_effective_margin_mib(
                rt_cfg.vram_margin_mib, total_vram, /*has_budget=*/true, eff_budget);
        }
        if (!cli.kv_cache.empty()) rt_cfg.kv_cache = cli.kv_cache;
        rt_cfg.kv_resident = cli.kv_resident;
        rt_cfg.kv_grow = cli.kv_grow;
        rt_cfg.enable_dflash2 = !rt_cfg.suppress_output_head && cli.enable_dflash2 && !cli.enable_mtp;
        rt_cfg.draft_tap = cli.draft_tap;
        rt_cfg.tap_layers = cli.tap_layers;
        rt_cfg.enable_mtp = !rt_cfg.suppress_output_head && cli.enable_mtp;
        rt_cfg.mtp_dir = !cli.mtp_dir.empty() ? cli.mtp_dir : resolved_pack.mtp_dir;
        if (rt_cfg.enable_mtp && rt_cfg.mtp_dir.empty()) {
            throw std::runtime_error("MTP drafter requested but no MTP runtime directory was resolved");
        }
        rt_cfg.mtp_q4 = cli.mtp_q4;
        rt_cfg.mtp_max_t = cli.mtp_max_t;
        rt_cfg.draft_conf = cli.draft_conf;
        rt_cfg.max_drafts = cli.max_drafts;
        if (cli.stop_eos) {
            rt_cfg.eos_ids.assign(ctx.vocab.eos_ids.begin(), ctx.vocab.eos_ids.end());
            std::sort(rt_cfg.eos_ids.begin(), rt_cfg.eos_ids.end());
        }

        ctx.runtime = std::make_unique<strata::accord::StrataStageRuntime>();
        if (!ctx.runtime->init(rt_cfg, err)) {
            throw std::runtime_error("StrataStageRuntime::init failed: " + err);
        }

        const int32_t total_layers = ctx.runtime->n_layers();
        if (!cli.end_layer_set && rt_cfg.end_layer > total_layers) {
            rt_cfg.end_layer = total_layers;
        }
        if (rt_cfg.first_layer < 0 || rt_cfg.end_layer <= rt_cfg.first_layer ||
            rt_cfg.end_layer > total_layers) {
            throw std::runtime_error(
                "layer range [" + std::to_string(rt_cfg.first_layer) + ".." +
                std::to_string(rt_cfg.end_layer) + ") out of bounds for " +
                std::to_string(total_layers) + "-layer model");
        }

        ctx.is_first_stage = (rt_cfg.first_layer == 0);
        ctx.is_final_stage = strata::accord::detail::resolve_stage_is_last(
            rt_cfg.end_layer, total_layers, rt_cfg.suppress_output_head);
        ctx.head_output = ctx.runtime->is_head_output();

        // Validate explicit --tap-layers (if supplied by manifest) stay within this stage's range,
        // honoring block-input capture semantics (`cap_l = tl + 1`) when active.
        if (!cli.tap_layers.empty()) {
            std::string tap_err;
            if (!strata::accord::detail::validate_owned_tap_layers(
                    cli.tap_layers,
                    rt_cfg.first_layer,
                    rt_cfg.end_layer,
                    total_layers,
                    ctx.runtime->tap_block_input(),
                    tap_err)) {
                throw std::runtime_error(tap_err);
            }
        }

        uint8_t effective_role = cli.role;
        if (!cli.role_set) {
            if (ctx.is_first_stage) effective_role = ACRD_ROLE_HEAD;
            else if (ctx.is_final_stage) effective_role = ACRD_ROLE_TAIL;
            else effective_role = ACRD_ROLE_STAGE;
        }

        const bool allow_tokenizer = (effective_role != ACRD_ROLE_STAGE) && ctx.vocab.can_encode();
        const uint64_t caps = strata::accord::compute_stage_capabilities(
            ctx.is_first_stage,
            ctx.is_final_stage,
            ctx.runtime->has_native_drafter(),
            allow_tokenizer,
            ctx.head_output);

        acrd_server_config_t srv_cfg{};
        acrd_server_config_stamp_abi(&srv_cfg);
        srv_cfg.listen_addr = cli.listen_addr.c_str();
        srv_cfg.peer_id = cli.worker_id.c_str();
        srv_cfg.allowed_initiator_id =
            cli.allowed_initiator_id.empty() ? nullptr : cli.allowed_initiator_id.c_str();
        srv_cfg.secret = nullptr;
        srv_cfg.secret_len = 0u;
        srv_cfg.secret_file_path =
            cli.secret_file_path.empty() ? nullptr : cli.secret_file_path.c_str();
        srv_cfg.io_timeout_secs = cli.io_timeout_secs;
        srv_cfg.reserved0 = 0u;
        srv_cfg.on_listening = cb_on_listening;
        srv_cfg.on_listening_ctx = &ctx;

        acrd_stage_config_t stage_cfg{};
        acrd_stage_config_stamp_abi(&stage_cfg);
        stage_cfg.stage_id = cli.stage_id;
        stage_cfg.role = effective_role;
        stage_cfg.wire_quant = cli.wire_quant;
        stage_cfg.max_slots = 1;
        stage_cfg.reserved0 = 0u;
        stage_cfg.first_layer = static_cast<uint32_t>(rt_cfg.first_layer);
        stage_cfg.end_layer = static_cast<uint32_t>(rt_cfg.end_layer);
        stage_cfg.hidden_dim = static_cast<uint32_t>(ctx.runtime->hidden_dim());
        stage_cfg.hc_n = static_cast<uint32_t>(ctx.runtime->hc_n());
        stage_cfg.max_chunk = cli.max_chunk;
        const uint32_t clamped_max_window = std::clamp<uint32_t>(
            cli.max_window, 1u, static_cast<uint32_t>(strata::kernels::kVerifyNarrowT));
        if (clamped_max_window != cli.max_window) {
            std::fprintf(
                stderr,
                "accord-engine-strata: clamped --max-window %u -> %u (runtime narrow window limit)\n",
                static_cast<unsigned>(cli.max_window),
                static_cast<unsigned>(clamped_max_window));
        }
        stage_cfg.max_window = clamped_max_window;
        stage_cfg.plan_epoch = cli.plan_epoch;
        stage_cfg.capabilities = caps;
        std::memcpy(stage_cfg.manifest_id, manifest_id, 32);
        std::memcpy(stage_cfg.slice_sha256, slice_sha256, 32);
        const bool export_taps_over_wire = (!ctx.owns_output() && !cli.tap_layers.empty());
        stage_cfg.owned_tap_layers = export_taps_over_wire ? cli.tap_layers.data() : nullptr;
        stage_cfg.n_owned_taps = export_taps_over_wire ? cli.tap_layers.size() : 0u;

        acrd_stage_callbacks_t cb{};
        acrd_stage_callbacks_stamp_abi(&cb);
        cb.user_ctx = &ctx;
        cb.on_listening = cb_on_listening;
        cb.on_forward = cb_on_forward;
        cb.on_stage_output_step = ctx.owns_output() ? cb_on_stage_output_step : nullptr;
        cb.on_finalize_turn = cb_on_finalize_turn;
        cb.on_reset = cb_on_reset;
        cb.on_save_state = cb_on_save_state;
        cb.on_restore_state = cb_on_restore_state;
        cb.on_chat_prepare_json = allow_tokenizer ? cb_on_chat_prepare_json : nullptr;
        cb.on_collect_taps = export_taps_over_wire ? cb_on_collect_taps : nullptr;

        std::fprintf(
            stderr,
            "accord-engine-strata: stage %u layers [%u..%u)/%d embd=%u hc=%u head_output=%s dflash2=%s mtp=%s pack=%s caps=0x%llx\n",
            static_cast<unsigned>(stage_cfg.stage_id),
            static_cast<unsigned>(stage_cfg.first_layer),
            static_cast<unsigned>(stage_cfg.end_layer),
            total_layers,
            static_cast<unsigned>(stage_cfg.hidden_dim),
            static_cast<unsigned>(stage_cfg.hc_n),
            ctx.head_output ? "on" : "off",
            ctx.runtime->has_dflash2() ? "on" : "off",
            ctx.runtime->has_mtp() ? "on" : "off",
            resolved_pack.auto_generated ? "auto" : "existing",
            static_cast<unsigned long long>(caps));
        std::fflush(stderr);

        return acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "accord-engine-strata error: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "accord-engine-strata error: unknown exception\n");
        return 1;
    }
}
