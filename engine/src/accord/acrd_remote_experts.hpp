#pragma once
// engine/src/accord/acrd_remote_experts.hpp - Accord ACRD Expert Fabric remote expert tier
// implementing `strata::core::IRemoteExpertTier` over `accord-wire-c` TCP sessions.
//
// MIT License.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(ACCORD_STRATA_REMOTE_TIER_PLAN_ONLY)
#include "strata/core/remote_experts.hpp"
#endif

struct acrd_expert_client_t;
struct acrd_expert_eval_pair_t;
struct acrd_expert_hello_t;

namespace strata::core {
class FileExpertSource;
} // namespace strata::core

namespace strata::accord {

inline constexpr uint8_t kRemoteWireF32  = 1u;
inline constexpr uint8_t kRemoteWireBF16 = 2u;
inline constexpr uint8_t kRemoteWireF16  = 3u;
inline constexpr uint8_t kRemoteWireQ8_0 = 4u;

namespace detail {

inline void secure_zero_bytes(void* ptr, size_t len) noexcept {
    if (ptr == nullptr || len == 0u) return;
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) {
        p[i] = 0u;
    }
}

inline void secure_zero_string(std::string& s) noexcept {
    if (!s.empty()) {
        secure_zero_bytes(&s[0], s.size());
    }
    s.clear();
}

inline constexpr uint32_t kDefaultReconnectMaxAttempts = 3u;
inline constexpr uint32_t kMaxReconnectMaxAttempts     = 10u;

inline uint32_t reconnect_backoff_ms(uint32_t attempt) noexcept {
    if (attempt == 0u) return 100u;
    if (attempt == 1u) return 300u;
    return 1000u;
}

} // namespace detail

/// Fixed-capacity secret key buffer (up to 128 bytes) that securely zeroizes
/// its storage with `volatile` writes on clear, move, overwrite, and destruction.
struct SecureSecretBytes {
    static constexpr size_t kMaxBytes = 128u;

    SecureSecretBytes() = default;
    ~SecureSecretBytes() { clear(); }

    SecureSecretBytes(const SecureSecretBytes& other) noexcept {
        assign(other.data(), other.size());
    }
    SecureSecretBytes& operator=(const SecureSecretBytes& other) noexcept {
        if (this != &other) {
            clear();
            assign(other.data(), other.size());
        }
        return *this;
    }
    SecureSecretBytes(SecureSecretBytes&& other) noexcept {
        assign(other.data(), other.size());
        other.clear();
    }
    SecureSecretBytes& operator=(SecureSecretBytes&& other) noexcept {
        if (this != &other) {
            clear();
            assign(other.data(), other.size());
            other.clear();
        }
        return *this;
    }

    bool empty() const noexcept { return len_ == 0u; }
    size_t size() const noexcept { return len_; }
    const uint8_t* data() const noexcept { return buf_.data(); }
    uint8_t* data() noexcept { return buf_.data(); }
    uint8_t operator[](size_t i) const noexcept { return buf_[i]; }
    uint8_t& operator[](size_t i) noexcept { return buf_[i]; }

    void resize(size_t n) noexcept {
        if (n > kMaxBytes) n = kMaxBytes;
        if (n < len_) {
            detail::secure_zero_bytes(buf_.data() + n, len_ - n);
        }
        len_ = n;
    }

    void assign(const uint8_t* src, size_t n) noexcept {
        clear();
        if (src == nullptr || n == 0u) return;
        const size_t take = std::min(n, kMaxBytes);
        std::memcpy(buf_.data(), src, take);
        len_ = take;
    }

    void clear() noexcept {
        detail::secure_zero_bytes(buf_.data(), buf_.size());
        len_ = 0u;
    }

    bool operator==(const SecureSecretBytes& other) const noexcept {
        if (len_ != other.len_) return false;
        uint8_t diff = 0u;
        for (size_t i = 0; i < len_; ++i) {
            diff |= static_cast<uint8_t>(buf_[i] ^ other.buf_[i]);
        }
        return diff == 0u;
    }
    bool operator!=(const SecureSecretBytes& other) const noexcept {
        return !(*this == other);
    }

private:
    std::array<uint8_t, kMaxBytes> buf_{};
    size_t len_ = 0u;
};

struct AcrdRemoteConfig {
    std::string       addr;                      // "host:port"
    SecureSecretBytes secret_bytes;              // optional raw secret (32..128 bytes); empty -> use secret_file_path / env
    std::string       secret_file_path;          // optional 64-hex secret file (1 key or 1 line/worker); empty -> env fallback
    uint8_t           wire_dtype      = kRemoteWireQ8_0;
    double            max_gib         = -1.0;    // < 0 -> use worker_hello.max_ram_bytes; == 0 -> disable offload
    uint32_t          io_timeout_secs = 0;       // 0 -> accord-wire-c default (300s)
    bool              skip_load       = false;   // STRATA_REMOTE_EXPERTS_SKIP_LOAD=1 (preloaded loopback)
    bool              warm_split      = false;   // false = cold_tail (default), true = warm_split
    bool              remote_prefill  = false;   // STRATA_REMOTE_PREFILL=1 (default 0 = byte-identical)
    uint32_t          prefill_chunk   = 512u;    // STRATA_REMOTE_PREFILL_CHUNK (default 512, clamped 32..1024)
    uint32_t          reconnect_max_attempts = detail::kDefaultReconnectMaxAttempts; // ACCORD_REMOTE_EXPERTS_RECONNECT_MAX (0 = disable, clamped 0..=10)
    std::string       reconnect_secret_file_path; // preserved source file path for positional re-read on reconnect
    size_t            secret_file_line_idx   = 0; // positional worker index inside reconnect_secret_file_path
    size_t            secret_file_n_workers  = 0; // original worker count when resolved (0 = direct single-line/env)
};

struct RemotePrefillKnobs {
    bool     remote_prefill  = false;      // STRATA_REMOTE_PREFILL (default 0)
    uint32_t prefill_chunk   = 512u;       // STRATA_REMOTE_PREFILL_CHUNK (default 512, clamped 32..1024)
};

struct AcrdRemoteStats {
    uint64_t assigned_experts    = 0;
    uint64_t assigned_layers     = 0;
    uint64_t assigned_raw_bytes  = 0;
    uint64_t reused_experts      = 0;
    uint64_t streamed_experts    = 0;
    uint64_t loaded_bytes        = 0;
    double   load_seconds        = 0.0;
    uint64_t layers_dispatched   = 0;
    uint64_t layers_skipped      = 0;
    uint64_t total_pairs         = 0;
    uint64_t total_active_tokens = 0;
    uint64_t yielded_vram        = 0;
    uint64_t yielded_pcie        = 0;
    uint64_t yielded_local_ram   = 0;
    uint64_t remote_compute_us   = 0;
    uint64_t wall_us             = 0;
    uint64_t host_wait_us        = 0;
    uint64_t weighted_dispatches = 0;
    uint64_t reconnects_ok       = 0;
    uint64_t reconnects_failed   = 0;
};

struct RemoteSelectionResult {
    std::vector<std::pair<int32_t, int32_t>> selected;
    uint64_t raw_bytes    = 0;
    uint64_t padded_bytes = 0;
    uint64_t cold_total   = 0;
    uint64_t cold_assigned = 0;
};

struct RemoteTurnSwapConfig {
    int32_t budget = 0;       // STRATA_REMOTE_TURN_SWAP (default 0 = OFF, byte-identical default)
    float   ratio  = 1.25f;   // STRATA_REMOTE_TURN_SWAP_RATIO (default 1.25, clamped >= 1.0)
};

struct TurnSwapPair {
    int32_t layer     = 0;
    int32_t e_in      = 0;    // remote-only -> promote to Host RAM
    int32_t e_out     = 0;    // writable non-VRAM Host RAM -> evict to remote
    float   score_in  = 0.0f;
    float   score_out = 0.0f;
    float   gain      = 0.0f; // score_in - score_out
};

struct TurnSwapReport {
    uint64_t epoch        = 0;
    size_t   swapped      = 0;
    size_t   budget       = 0;
    size_t   reused       = 0;
    size_t   total_remote = 0;
    double   nvme_ms      = 0.0;
    double   assign_ms    = 0.0;
    double   load_ms      = 0.0;
    double   commit_ms    = 0.0;
    double   total_ms     = 0.0;
    bool     rolled_back  = false;
    bool     degraded     = false;
};

struct TurnSwapHostStorage {
    std::function<bool(int32_t layer, int32_t e_in, int32_t e_out)> can_swap;
    std::function<const uint8_t*(int32_t layer, int32_t e_out)> host_slot_ptr;
    std::function<bool(const int32_t* layers, const int32_t* experts, uint8_t* const* dst_ptrs, size_t n)>
        read_nvme_blobs;
    std::function<bool(int32_t layer, int32_t e_in, int32_t e_out, const uint8_t* src)> commit_host_slot;
    // Optional test-only fault injector for atomic rollback verification (nullptr in production).
    std::function<bool(size_t batch_idx)> inject_load_failure;
};

namespace detail {

inline std::string trim_ascii(const std::string& s) {
    size_t lo = 0;
    while (lo < s.size() && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
    size_t hi = s.size();
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
    return s.substr(lo, hi - lo);
}

inline std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline std::string get_env_copy(const char* name) {
#if defined(_WIN32)
    char* raw = nullptr;
    size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) return {};
    std::string out(raw);
    secure_zero_bytes(raw, std::strlen(raw));
    std::free(raw);
    return out;
#else
    const char* raw = std::getenv(name);
    return raw ? std::string(raw) : std::string();
#endif
}

inline std::string get_env_with_fallback(const char* primary, const char* fallback) {
    const std::string v = get_env_copy(primary);
    if (!trim_ascii(v).empty()) {
        return v;
    }
    return get_env_copy(fallback);
}

inline uint64_t round_up_64(uint64_t n) {
    constexpr uint64_t kMask = 63ull;
    if (n > std::numeric_limits<uint64_t>::max() - kMask) return n;
    return (n + kMask) & ~kMask;
}

inline const char* remote_wire_dtype_name(uint8_t dtype) {
    switch (dtype) {
    case kRemoteWireF32:  return "f32";
    case kRemoteWireBF16: return "bf16";
    case kRemoteWireF16:  return "f16";
    case kRemoteWireQ8_0: return "q8_0";
    default:              return "unknown";
    }
}

inline bool parse_remote_wire_dtype(const std::string& raw, uint8_t& out_dtype, std::string& err) {
    const std::string v = to_lower_ascii(trim_ascii(raw));
    if (v.empty() || v == "q8_0" || v == "q8") {
        out_dtype = kRemoteWireQ8_0;
        return true;
    }
    if (v == "bf16") {
        out_dtype = kRemoteWireBF16;
        return true;
    }
    if (v == "f16" || v == "fp16") {
        out_dtype = kRemoteWireF16;
        return true;
    }
    if (v == "f32" || v == "fp32") {
        out_dtype = kRemoteWireF32;
        return true;
    }
    err = "ACCORD_REMOTE_EXPERTS_QUANT invalid value '" + raw + "' (expected q8_0|bf16|f16|f32)";
    return false;
}

inline bool parse_hex_secret_32(
    const std::string& raw,
    SecureSecretBytes& out_bytes,
    std::string& err,
    const char* label = "ACCORD_REMOTE_EXPERTS_SECRET") {
    out_bytes.clear();
    std::string hex = trim_ascii(raw);
    struct HexScrubber {
        std::string& s;
        ~HexScrubber() { secure_zero_string(s); }
    } scrub{hex};
    if (hex.empty()) {
        return true;
    }
    if (hex.size() >= 4u &&
        (hex[0] == 'r' || hex[0] == 'R') &&
        (hex[1] == 'a' || hex[1] == 'A') &&
        (hex[2] == 'w' || hex[2] == 'W') &&
        hex[3] == ':') {
        err = std::string(label) + " rejects legacy 'raw:' prefix (expected 64 hex characters / 32 bytes)";
        return false;
    }
    if (hex.size() != 64u) {
        err = std::string(label) + " must be exactly 64 hex characters (32 bytes)";
        return false;
    }
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out_bytes.resize(32u);
    for (size_t i = 0; i < 32u; ++i) {
        const int hi = nib(hex[2u * i]);
        const int lo = nib(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) {
            out_bytes.clear();
            err = std::string(label) + " contains non-hex character (expected 64 hex chars)";
            return false;
        }
        out_bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

/// Parse a remote expert secret file containing either:
/// - 1 trimmed 64-hex line (broadcast to all `n_workers` workers), or
/// - `n_workers` trimmed 64-hex lines (1 key per worker in strict positional CSV order).
/// Strips trailing empty lines after the final newline; rejects leading/intermediate blank lines,
/// non-regular files, unsafe Unix permissions (mode & 0077 != 0), empty files, mismatched line counts,
/// legacy `"raw:"` values, and non-64-hex lines.
inline bool parse_remote_secret_file(
    const std::string& file_path,
    size_t n_workers,
    std::vector<SecureSecretBytes>& out_keys,
    std::string& err) {
    out_keys.clear();
    if (n_workers == 0u) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: worker count must be >= 1";
        return false;
    }
    const std::string path = trim_ascii(file_path);
    if (path.empty()) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: secret file path is empty";
        return false;
    }

    constexpr size_t kMaxSecretFileBytes = 16384u;
    std::vector<char> raw_buf;
    struct RawBufScrubber {
        std::vector<char>& b;
        ~RawBufScrubber() {
            if (!b.empty()) {
                secure_zero_bytes(b.data(), b.size());
            }
            b.clear();
        }
    } raw_buf_scrub{raw_buf};

#if !defined(_WIN32)
    int open_flags = O_RDONLY;
#if defined(O_CLOEXEC)
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), open_flags);
    if (fd < 0) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: cannot open '" + path + "'";
        return false;
    }
    struct FdGuard {
        int fd = -1;
        ~FdGuard() {
            if (fd >= 0) ::close(fd);
        }
    } fd_guard{fd};

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: cannot stat '" + path + "'";
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: '" + path + "' must be a regular file";
        return false;
    }
    if ((static_cast<unsigned int>(st.st_mode) & 0077u) != 0u) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: '" + path +
              "' has unsafe permissions (expected 0600, no group/other access)";
        return false;
    }
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(kMaxSecretFileBytes)) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: '" + path + "' exceeds 16 KiB limit";
        return false;
    }

    raw_buf.reserve(kMaxSecretFileBytes);
    char chunk[1024];
    struct ChunkScrubber {
        char* p;
        size_t n;
        ~ChunkScrubber() { secure_zero_bytes(p, n); }
    } chunk_scrub{chunk, sizeof(chunk)};

    for (;;) {
        const ssize_t n = ::read(fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: I/O error reading '" + path + "'";
            return false;
        }
        if (n == 0) break;
        if (raw_buf.size() + static_cast<size_t>(n) > kMaxSecretFileBytes) {
            err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: '" + path + "' exceeds 16 KiB limit";
            return false;
        }
        raw_buf.insert(raw_buf.end(), chunk, chunk + n);
    }
#else
    std::error_code ec;
    const std::filesystem::path fpath(path);
    if (!std::filesystem::is_regular_file(fpath, ec) || ec) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: '" + path + "' does not exist or is not a regular file";
        return false;
    }
    const uint64_t fsize = std::filesystem::file_size(fpath, ec);
    if (ec) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: cannot stat '" + path + "'";
        return false;
    }
    if (fsize > static_cast<uint64_t>(kMaxSecretFileBytes)) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: '" + path + "' exceeds 16 KiB limit";
        return false;
    }
    std::ifstream ifs(fpath, std::ios::binary);
    if (!ifs.is_open()) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: cannot open '" + path + "'";
        return false;
    }
    raw_buf.resize(static_cast<size_t>(fsize));
    if (fsize > 0u) {
        ifs.read(raw_buf.data(), static_cast<std::streamsize>(fsize));
        const std::streamsize got = ifs.gcount();
        if (ifs.bad() || got < 0 || static_cast<size_t>(got) > raw_buf.size()) {
            err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: I/O error reading '" + path + "'";
            return false;
        }
        raw_buf.resize(static_cast<size_t>(got));
    }
    char extra = 0;
    if (ifs.read(&extra, 1) && ifs.gcount() > 0) {
        secure_zero_bytes(&extra, 1u);
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: '" + path + "' grew during read";
        return false;
    }
#endif

    // Strict positional line splitting: strip trailing empty lines after final '\n',
    // reject any leading or intermediate blank line so key indices never shift across workers.
    std::vector<std::pair<size_t, size_t>> line_spans;
    size_t pos = 0u;
    while (pos <= raw_buf.size()) {
        size_t nl = pos;
        while (nl < raw_buf.size() && raw_buf[nl] != '\n') {
            ++nl;
        }
        size_t lo = pos;
        size_t hi = nl;
        while (lo < hi && std::isspace(static_cast<unsigned char>(raw_buf[lo]))) ++lo;
        while (hi > lo && std::isspace(static_cast<unsigned char>(raw_buf[hi - 1u]))) --hi;
        line_spans.emplace_back(lo, hi - lo);
        if (nl >= raw_buf.size()) break;
        pos = nl + 1u;
    }
    while (!line_spans.empty() && line_spans.back().second == 0u) {
        line_spans.pop_back();
    }
    if (line_spans.empty()) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: '" + path + "' contains no secret keys";
        return false;
    }
    constexpr size_t kMaxKeyLines = 16u;
    if (line_spans.size() > kMaxKeyLines) {
        err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: too many key lines in '" + path + "'";
        return false;
    }

    std::vector<SecureSecretBytes> parsed;
    parsed.reserve(line_spans.size());
    for (size_t i = 0; i < line_spans.size(); ++i) {
        const size_t lo = line_spans[i].first;
        const size_t len = line_spans[i].second;
        if (len == 0u) {
            parsed.clear();
            err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE line " + std::to_string(i + 1u) +
                  ": empty line not allowed (strict positional indexing)";
            return false;
        }
        std::string line(raw_buf.data() + lo, len);
        SecureSecretBytes key;
        const std::string label =
            "ACCORD_REMOTE_EXPERTS_SECRET_FILE line " + std::to_string(i + 1u);
        const bool ok = parse_hex_secret_32(line, key, err, label.c_str());
        secure_zero_string(line);
        if (!ok || key.size() != 32u) {
            parsed.clear();
            return false;
        }
        parsed.push_back(std::move(key));
    }
    if (parsed.size() == 1u) {
        out_keys.resize(n_workers);
        for (size_t i = 0; i < n_workers; ++i) {
            out_keys[i] = parsed[0];
        }
        parsed.clear();
        return true;
    }
    if (parsed.size() == n_workers) {
        out_keys = std::move(parsed);
        return true;
    }
    const size_t found = parsed.size();
    parsed.clear();
    err = "ACCORD_REMOTE_EXPERTS_SECRET_FILE: line count mismatch (found " +
          std::to_string(found) + " key(s) for " + std::to_string(n_workers) +
          " remote worker(s); expected 1 or " + std::to_string(n_workers) + ")";
    return false;
}

inline bool resolve_remote_secret_file_for_configs(
    std::vector<AcrdRemoteConfig>& cfgs,
    std::string& err) {
    if (cfgs.empty()) {
        return true;
    }
    if (!cfgs[0].secret_bytes.empty() || cfgs[0].secret_file_path.empty()) {
        return true;
    }
    std::vector<SecureSecretBytes> keys;
    if (!parse_remote_secret_file(cfgs[0].secret_file_path, cfgs.size(), keys, err)) {
        cfgs.clear();
        return false;
    }
    const std::string src_path = cfgs[0].secret_file_path;
    const size_t n_total = cfgs.size();
    for (size_t i = 0; i < cfgs.size(); ++i) {
        cfgs[i].secret_bytes = std::move(keys[i]);
        cfgs[i].secret_file_path.clear();
        cfgs[i].reconnect_secret_file_path = src_path;
        cfgs[i].secret_file_line_idx = i;
        cfgs[i].secret_file_n_workers = n_total;
    }
    return true;
}

inline bool parse_remote_configs_from_strings(
    const std::string& addrs_csv,
    const std::string& secret_hex_str,
    const std::string& secret_file_str,
    const std::string& quant_str,
    const std::string& max_gib_str,
    const std::string& mode_str,
    const std::string& skip_load_str,
    const std::string& timeout_str,
    std::vector<AcrdRemoteConfig>& out,
    std::string& err) {
    out.clear();
    const std::string trimmed_addrs = trim_ascii(addrs_csv);
    if (trimmed_addrs.empty()) {
        return true;
    }

    SecureSecretBytes secret_bytes;
    if (!parse_hex_secret_32(secret_hex_str, secret_bytes, err)) {
        return false;
    }
    const std::string secret_file_path = secret_bytes.empty() ? trim_ascii(secret_file_str) : std::string();

    uint8_t dtype = kRemoteWireQ8_0;
    if (!parse_remote_wire_dtype(quant_str, dtype, err)) {
        return false;
    }

    std::vector<double> max_gibs;
    const std::string trimmed_max = trim_ascii(max_gib_str);
    if (!trimmed_max.empty()) {
        size_t mpos = 0;
        while (mpos <= trimmed_max.size()) {
            const size_t comma = trimmed_max.find(',', mpos);
            const std::string tok = trim_ascii(
                comma == std::string::npos ? trimmed_max.substr(mpos) : trimmed_max.substr(mpos, comma - mpos));
            if (tok.empty()) {
                err = "ACCORD_REMOTE_EXPERTS_MAX_GIB invalid empty entry in '" + max_gib_str + "'";
                return false;
            }
            char* end = nullptr;
            const double v = std::strtod(tok.c_str(), &end);
            if (end == tok.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0) {
                err = "ACCORD_REMOTE_EXPERTS_MAX_GIB invalid value '" + max_gib_str + "'";
                return false;
            }
            max_gibs.push_back(v);
            if (comma == std::string::npos) break;
            mpos = comma + 1;
        }
    }

    bool warm_split = false;
    const std::string mode = to_lower_ascii(trim_ascii(mode_str));
    if (mode.empty() || mode == "cold_tail" || mode == "cold-tail") {
        warm_split = false;
    } else if (mode == "warm_split" || mode == "warm-split") {
        warm_split = true;
    } else {
        err = "STRATA_REMOTE_EXPERTS_MODE invalid value '" + mode_str + "' (expected cold_tail|warm_split)";
        return false;
    }

    const std::string skip_v = to_lower_ascii(trim_ascii(skip_load_str));
    const bool skip_load = (skip_v == "1" || skip_v == "true" || skip_v == "yes");

    uint32_t timeout_s = 0;
    const std::string trimmed_to = trim_ascii(timeout_str);
    if (!trimmed_to.empty()) {
        char* end = nullptr;
        const unsigned long v = std::strtoul(trimmed_to.c_str(), &end, 10);
        if (end == trimmed_to.c_str() || *end != '\0' || v > 86400ul) {
            err = "ACCORD_REMOTE_EXPERTS_TIMEOUT_S invalid value '" + timeout_str + "'";
            return false;
        }
        timeout_s = static_cast<uint32_t>(v);
    }

    size_t pos = 0;
    while (pos <= trimmed_addrs.size()) {
        const size_t comma = trimmed_addrs.find(',', pos);
        const std::string tok = trim_ascii(
            comma == std::string::npos ? trimmed_addrs.substr(pos) : trimmed_addrs.substr(pos, comma - pos));
        if (!tok.empty()) {
            const size_t colon = tok.rfind(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= tok.size()) {
                err = "ACCORD_REMOTE_EXPERTS entry '" + tok + "' must be formatted as host:port";
                out.clear();
                return false;
            }
            if (out.size() >= 3) {
                err = "ACCORD_REMOTE_EXPERTS supports at most 3 remote workers";
                out.clear();
                return false;
            }
            AcrdRemoteConfig cfg{};
            cfg.addr             = tok;
            cfg.secret_bytes     = secret_bytes;
            cfg.secret_file_path = secret_file_path;
            cfg.wire_dtype       = dtype;
            cfg.max_gib          = -1.0;
            cfg.io_timeout_secs  = timeout_s;
            cfg.skip_load        = skip_load;
            cfg.warm_split       = warm_split;
            out.push_back(std::move(cfg));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) {
        err = "ACCORD_REMOTE_EXPERTS contains no valid host:port entries";
        return false;
    }
    if (max_gibs.size() == 1u) {
        for (auto& cfg : out) {
            cfg.max_gib = max_gibs[0];
        }
    } else if (max_gibs.size() == out.size()) {
        for (size_t i = 0; i < out.size(); ++i) {
            out[i].max_gib = max_gibs[i];
        }
    } else if (!max_gibs.empty()) {
        err = "ACCORD_REMOTE_EXPERTS_MAX_GIB entry count (" + std::to_string(max_gibs.size()) +
              ") must be 1 or match worker count (" + std::to_string(out.size()) + ")";
        out.clear();
        return false;
    }
    return true;
}

inline constexpr uint32_t kMinRemotePrefillChunk   = 32u;
inline constexpr uint32_t kDefaultRemotePrefillChunk = 512u;
inline constexpr uint32_t kMaxRemotePrefillChunk   = 1024u;
inline constexpr size_t   kMaxRemotePrefillPairs   = 8192u;

inline bool parse_remote_bool_env(const std::string& raw, const char* env_name, bool& out_val, std::string& err) {
    const std::string v = to_lower_ascii(trim_ascii(raw));
    if (v.empty() || v == "0" || v == "false" || v == "no" || v == "off") {
        out_val = false;
        return true;
    }
    if (v == "1" || v == "true" || v == "yes" || v == "on") {
        out_val = true;
        return true;
    }
    err = std::string(env_name) + " invalid value '" + raw + "' (expected 0|1)";
    return false;
}

inline uint32_t clamp_remote_prefill_chunk(uint32_t requested, uint32_t worker_max_batch_tokens) {
    const uint32_t upper = (worker_max_batch_tokens > 0u)
                               ? std::min<uint32_t>(kMaxRemotePrefillChunk, worker_max_batch_tokens)
                               : kMaxRemotePrefillChunk;
    if (upper == 0u) return 0u;
    if (upper < kMinRemotePrefillChunk) return upper;
    return std::clamp<uint32_t>(requested, kMinRemotePrefillChunk, upper);
}

inline bool parse_remote_prefill_knobs_from_strings(
    const std::string& remote_prefill_str,
    const std::string& prefill_chunk_str,
    RemotePrefillKnobs& out,
    std::string& err) {
    out = RemotePrefillKnobs{};
    if (!parse_remote_bool_env(remote_prefill_str, "STRATA_REMOTE_PREFILL", out.remote_prefill, err)) {
        return false;
    }
    const std::string tc = trim_ascii(prefill_chunk_str);
    if (!tc.empty()) {
        char* end = nullptr;
        const long v = std::strtol(tc.c_str(), &end, 10);
        if (end == tc.c_str() || *end != '\0' || v <= 0l || v > 1048576l) {
            err = "STRATA_REMOTE_PREFILL_CHUNK invalid value '" + prefill_chunk_str +
                  "' (expected positive integer)";
            return false;
        }
        out.prefill_chunk = clamp_remote_prefill_chunk(static_cast<uint32_t>(v), kMaxRemotePrefillChunk);
    }
    return true;
}

inline bool parse_remote_prefill_knobs_from_env(RemotePrefillKnobs& out, std::string& err) {
    return parse_remote_prefill_knobs_from_strings(
        get_env_copy("STRATA_REMOTE_PREFILL"),
        get_env_copy("STRATA_REMOTE_PREFILL_CHUNK"),
        out,
        err);
}

inline bool parse_remote_reconnect_max_from_string(
    const std::string& raw,
    uint32_t& out_max,
    std::string& err) {
    out_max = kDefaultReconnectMaxAttempts;
    const std::string t = trim_ascii(raw);
    if (t.empty()) {
        return true;
    }
    for (char ch : t) {
        if (!std::isdigit(static_cast<unsigned char>(ch))) {
            err = "ACCORD_REMOTE_EXPERTS_RECONNECT_MAX invalid value '" + raw +
                  "' (expected non-negative integer, clamped 0..10)";
            return false;
        }
    }
    char* end = nullptr;
    const unsigned long v = std::strtoul(t.c_str(), &end, 10);
    if (end == t.c_str() || *end != '\0') {
        err = "ACCORD_REMOTE_EXPERTS_RECONNECT_MAX invalid value '" + raw +
              "' (expected non-negative integer, clamped 0..10)";
        return false;
    }
    out_max = static_cast<uint32_t>(std::min<unsigned long>(v, static_cast<unsigned long>(kMaxReconnectMaxAttempts)));
    return true;
}

inline bool parse_remote_reconnect_max_from_env(uint32_t& out_max, std::string& err) {
    return parse_remote_reconnect_max_from_string(
        get_env_copy("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX"),
        out_max,
        err);
}

inline bool parse_remote_configs_from_env(std::vector<AcrdRemoteConfig>& out, std::string& err) {
    out.clear();
    const std::string addrs = get_env_with_fallback("ACCORD_REMOTE_EXPERTS", "STRATA_REMOTE_EXPERTS");
    if (trim_ascii(addrs).empty()) {
        return true;
    }

    // Secret precedence: engine-neutral ACCORD_REMOTE_EXPERTS_SECRET / _SECRET_FILE first,
    // then legacy STRATA_REMOTE_EXPERTS_SECRET / _SECRET_FILE fallback.
    // Never reads ACCORD_EDGE_SECRET_FILE (reserved for the host Stage server).
    std::string secret_hex = get_env_copy("ACCORD_REMOTE_EXPERTS_SECRET");
    std::string secret_file;
    if (trim_ascii(secret_hex).empty()) {
        secure_zero_string(secret_hex);
        secret_file = get_env_copy("ACCORD_REMOTE_EXPERTS_SECRET_FILE");
        if (trim_ascii(secret_file).empty()) {
            secret_file.clear();
            secret_hex = get_env_copy("STRATA_REMOTE_EXPERTS_SECRET");
            if (trim_ascii(secret_hex).empty()) {
                secure_zero_string(secret_hex);
                secret_file = get_env_copy("STRATA_REMOTE_EXPERTS_SECRET_FILE");
            }
        }
    }
    struct SecretHexScrubber {
        std::string& s;
        ~SecretHexScrubber() { secure_zero_string(s); }
    } scrub{secret_hex};

    if (!parse_remote_configs_from_strings(
            addrs,
            secret_hex,
            secret_file,
            get_env_with_fallback("ACCORD_REMOTE_EXPERTS_QUANT", "STRATA_REMOTE_EXPERTS_QUANT"),
            get_env_with_fallback("ACCORD_REMOTE_EXPERTS_MAX_GIB", "STRATA_REMOTE_EXPERTS_MAX_GIB"),
            get_env_copy("STRATA_REMOTE_EXPERTS_MODE"),
            get_env_copy("STRATA_REMOTE_EXPERTS_SKIP_LOAD"),
            get_env_with_fallback("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "STRATA_REMOTE_EXPERTS_TIMEOUT_S"),
            out,
            err)) {
        return false;
    }
    if (!resolve_remote_secret_file_for_configs(out, err)) {
        out.clear();
        return false;
    }
    // Filter out workers explicitly disabled with MAX_GIB=0 AFTER positional
    // secret-file resolution so per-worker key line indices never shift.
    out.erase(
        std::remove_if(out.begin(), out.end(),
                       [](const AcrdRemoteConfig& cfg) { return cfg.max_gib == 0.0; }),
        out.end());
    if (out.empty()) {
        return true;
    }
    RemotePrefillKnobs knobs{};
    if (!parse_remote_prefill_knobs_from_env(knobs, err)) {
        out.clear();
        return false;
    }
    uint32_t reconnect_max = kDefaultReconnectMaxAttempts;
    if (!parse_remote_reconnect_max_from_env(reconnect_max, err)) {
        out.clear();
        return false;
    }
    for (AcrdRemoteConfig& cfg : out) {
        cfg.remote_prefill = knobs.remote_prefill;
        cfg.prefill_chunk  = knobs.prefill_chunk;
        cfg.reconnect_max_attempts = reconnect_max;
    }
    return true;
}

/// Parse `STRATA_REMOTE_DENSE_FROM_TIER`:
/// - `""`, `"off"`, `"none"`, `"-1"` -> disabled (`out_tier = -1`), returns `true`.
/// - Non-negative integer `"0"`, `"1"`, `"2"`, ... (`<= 64`) -> `out_tier = v`, returns `true`.
/// - Any other value -> returns `false` with diagnostic `err`.
inline bool parse_dense_from_tier_env(const std::string& raw, int32_t& out_tier, std::string& err) {
    out_tier = -1;
    const std::string v = to_lower_ascii(trim_ascii(raw));
    if (v.empty() || v == "off" || v == "none" || v == "-1") {
        out_tier = -1;
        return true;
    }
    if (v[0] == '+' || v[0] == '-') {
        err = "STRATA_REMOTE_DENSE_FROM_TIER invalid value '" + raw +
              "' (expected off|none|-1 or non-negative integer)";
        return false;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v.c_str(), &end, 10);
    if (end == v.c_str() || *end != '\0' || parsed < 0l || parsed > 64l) {
        err = "STRATA_REMOTE_DENSE_FROM_TIER invalid value '" + raw +
              "' (expected off|none|-1 or integer 0..64)";
        return false;
    }
    out_tier = static_cast<int32_t>(parsed);
    return true;
}

inline bool parse_dense_from_tier_env(int32_t& out_tier, std::string& err) {
    return parse_dense_from_tier_env(get_env_copy("STRATA_REMOTE_DENSE_FROM_TIER"), out_tier, err);
}

struct DenseTailTierSpec {
    int32_t              tier_idx = -1;
    uint64_t             budget_bytes = 0;
    std::vector<uint8_t> layer_supported; // [n_layers] (empty -> all layers supported)
};

struct DenseTailPlan {
    std::vector<uint8_t>  dense_tail_mask;          // [n_layers]: 1 = dense tail layer, 0 = non-tail layer
    std::vector<int32_t>  dense_tail_owner;         // [n_layers]: owning tail tier_idx (>= 0), or -1 if unassigned
    std::vector<int32_t>  non_tail_layers;          // warmest -> coldest non-tail layers in [first_layer, end_layer)
    std::vector<int32_t>  dense_tail_layers;        // lower tail tier_idx first, warmest tail -> coldest tail within tier
    std::vector<std::pair<int32_t, int32_t>> ram_rank; // ordered non-VRAM pairs for FileExpertSource::pin_cache_complement
    uint64_t tail_non_vram_bytes     = 0;
    uint64_t non_tail_non_vram_bytes = 0;
    uint64_t total_non_vram_bytes    = 0;
    uint64_t tail_budget_bytes       = 0;
    bool     dense_all               = false;
};

enum class RemoteTierPacking : uint8_t {
    DefaultColdTail = 0, // existing cold_tail / warm_split (100% behavior-identical)
    HybridNonTail   = 1, // tier < dense_from_tier: Pass 1 non-tail layers only, Pass 2 spill into dense tail layers
    DenseTail       = 2, // tier >= dense_from_tier: Pass 1 owned tail layers, Pass 2 other tail layers, Pass 3 spill remaining
    ParallelShare   = 3, // same-layer multi-worker parallel EP using precomputed per-layer per-tier quotas
};

enum class ParallelLayersMode : uint8_t {
    Off      = 0,
    Explicit = 1,
    Auto     = 2,
};

struct ParallelLayersConfig {
    ParallelLayersMode mode = ParallelLayersMode::Off;
    int32_t            k    = 0; // positive integer (1..64) when mode == Explicit
};

/// Parse `STRATA_REMOTE_PARALLEL_LAYERS`:
/// - `""`, `"0"`, `"off"`, `"none"` -> disabled (`Off`, `k = 0`), returns `true`.
/// - `"auto"` -> deterministic closed-form selection (`Auto`, `k = 0`), returns `true`.
/// - Positive integer `"1"`..`"64"` -> explicit same-layer parallel count (`Explicit`, `k = v`), returns `true`.
/// - Any other value -> returns `false` with diagnostic `err`.
inline bool parse_parallel_layers_env(const std::string& raw, ParallelLayersConfig& out, std::string& err) {
    out = ParallelLayersConfig{};
    const std::string v = to_lower_ascii(trim_ascii(raw));
    if (v.empty() || v == "0" || v == "off" || v == "none") {
        out.mode = ParallelLayersMode::Off;
        out.k = 0;
        return true;
    }
    if (v == "auto") {
        out.mode = ParallelLayersMode::Auto;
        out.k = 0;
        return true;
    }
    if (v[0] == '+' || v[0] == '-') {
        err = "STRATA_REMOTE_PARALLEL_LAYERS invalid value '" + raw +
              "' (expected 0|off|none|auto or integer 1..64)";
        return false;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v.c_str(), &end, 10);
    if (end == v.c_str() || *end != '\0' || parsed < 1l || parsed > 64l) {
        err = "STRATA_REMOTE_PARALLEL_LAYERS invalid value '" + raw +
              "' (expected 0|off|none|auto or integer 1..64)";
        return false;
    }
    out.mode = ParallelLayersMode::Explicit;
    out.k = static_cast<int32_t>(parsed);
    return true;
}

inline bool parse_parallel_layers_env(ParallelLayersConfig& out, std::string& err) {
    return parse_parallel_layers_env(get_env_copy("STRATA_REMOTE_PARALLEL_LAYERS"), out, err);
}

struct ParallelTierSpec {
    int32_t               tier_idx = -1;
    uint64_t              budget_bytes = 0;
    std::vector<uint64_t> layer_padded_bytes; // [n_layers] (empty -> fallback to layer_blob_bytes)
    std::vector<uint8_t>  layer_supported;    // [n_layers] (empty -> all layers supported)
};

struct ParallelLayerPlan {
    ParallelLayersMode mode = ParallelLayersMode::Off;
    int32_t requested_k     = 0;
    int32_t effective_k     = 0;
    int32_t ram_full_layers = 0;
    int32_t rem_layers      = 0;
    int32_t shared_2_layers = 0;
    int32_t shared_3_layers = 0;
    std::vector<int32_t>              rem_layer_order;           // remote layers: mutually-supported first, then coldest first
    std::vector<std::vector<int32_t>> quota;                     // [tier_pos][n_layers]: target cold experts per layer
    std::vector<int32_t>              tier_indices;              // [tier_pos] -> tier_idx
    std::vector<int32_t>              tier_layer_counts;         // [tier_pos] -> distinct layers with quota > 0
    std::vector<uint64_t>             tier_planned_raw_bytes;    // [tier_pos] -> planned raw bytes
    std::vector<uint64_t>             tier_planned_padded_bytes; // [tier_pos] -> planned 64B-padded bytes
    uint64_t total_cold_experts    = 0;
    uint64_t assigned_cold_experts = 0;
};

struct RemoteDensePolicy {
    RemoteTierPacking packing = RemoteTierPacking::DefaultColdTail;
    const DenseTailPlan* plan = nullptr;
    int32_t tier_idx          = -1; // >= 0 enables per-tier ownership matching in DenseTail / ParallelShare
    const ParallelLayerPlan* parallel_plan = nullptr;
};

/// Step 1 of same-layer parallel EP placement (pre-Host-RAM pinning):
/// Build a deterministic, format-mask-generic Host RAM ranking (`out_ram_rank`) that packs
/// complete layers into Host RAM in order of:
///   1. Fewest supporting remote workers ascending (layers unsupported by constrained workers stay 0-RTT local),
///   2. Smallest non-VRAM byte footprint ascending (maximizes complete 0-RTT local layers),
///   3. Highest layer heat descending (keeps hotter layers local),
///   4. Lower layer index ascending (tie-break).
/// Within each layer, non-VRAM experts follow `stage_ranked` heat order so any partial boundary
/// layer keeps its hottest experts in Host RAM and spills its coldest experts to remote workers.
inline bool build_parallel_ram_rank(
    int32_t n_layers,
    int32_t n_experts,
    int32_t first_layer,
    int32_t end_layer,
    const std::vector<int32_t>& vram_resident,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& stage_ranked,
    const std::vector<ParallelTierSpec>& workers,
    std::vector<std::pair<int32_t, int32_t>>& out_ram_rank,
    std::string& err) {
    out_ram_rank.clear();
    if (n_layers <= 0 || n_experts <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        err = "build_parallel_ram_rank: invalid geometry or layer range";
        return false;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (vram_resident.size() != total || layer_blob_bytes.size() != static_cast<size_t>(n_layers)) {
        err = "build_parallel_ram_rank: input table size mismatch";
        return false;
    }
    for (const auto& w : workers) {
        if (!w.layer_supported.empty() && w.layer_supported.size() != static_cast<size_t>(n_layers)) {
            err = "build_parallel_ram_rank: worker layer_supported size mismatch";
            return false;
        }
        if (!w.layer_padded_bytes.empty() && w.layer_padded_bytes.size() != static_cast<size_t>(n_layers)) {
            err = "build_parallel_ram_rank: worker layer_padded_bytes size mismatch";
            return false;
        }
    }

    std::vector<uint8_t> seen(total, 0u);
    std::vector<uint64_t> layer_heat(static_cast<size_t>(n_layers), 0ull);
    std::vector<uint64_t> layer_non_vram_bytes(static_cast<size_t>(n_layers), 0ull);
    std::vector<std::vector<int32_t>> layer_ranked_non_vram(static_cast<size_t>(n_layers));

    const size_t n_ranked = stage_ranked.size();
    for (size_t k = 0; k < n_ranked; ++k) {
        const int32_t l = stage_ranked[k].first;
        const int32_t e = stage_ranked[k].second;
        if (l < first_layer || l >= end_layer || e < 0 || e >= n_experts) continue;
        const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e);
        if (seen[idx] != 0u) continue;
        seen[idx] = 1u;
        if (vram_resident[idx] >= 0) continue;
        layer_heat[static_cast<size_t>(l)] += static_cast<uint64_t>(n_ranked - k);
        layer_ranked_non_vram[static_cast<size_t>(l)].push_back(e);
    }

    size_t non_vram_count = 0u;
    for (int32_t l = first_layer; l < end_layer; ++l) {
        const uint64_t bb = layer_blob_bytes[static_cast<size_t>(l)];
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(n_experts);
        for (int32_t e = 0; e < n_experts; ++e) {
            const size_t idx = base + static_cast<size_t>(e);
            if (vram_resident[idx] >= 0) continue;
            layer_non_vram_bytes[static_cast<size_t>(l)] += bb;
            ++non_vram_count;
            if (seen[idx] == 0u) {
                layer_ranked_non_vram[static_cast<size_t>(l)].push_back(e);
            }
        }
    }

    std::vector<int32_t> sup_count(static_cast<size_t>(n_layers), 0);
    for (int32_t l = first_layer; l < end_layer; ++l) {
        int32_t cnt = 0;
        for (const auto& w : workers) {
            if (w.budget_bytes == 0ull) continue;
            if (w.layer_supported.empty() || w.layer_supported[static_cast<size_t>(l)] != 0u) {
                ++cnt;
            }
        }
        sup_count[static_cast<size_t>(l)] = cnt;
    }

    std::vector<int32_t> layer_order;
    layer_order.reserve(static_cast<size_t>(end_layer - first_layer));
    for (int32_t l = first_layer; l < end_layer; ++l) {
        if (layer_ranked_non_vram[static_cast<size_t>(l)].empty()) continue;
        layer_order.push_back(l);
    }
    std::sort(layer_order.begin(), layer_order.end(), [&](int32_t a, int32_t b) {
        const int32_t sa = sup_count[static_cast<size_t>(a)];
        const int32_t sb = sup_count[static_cast<size_t>(b)];
        if (sa != sb) return sa < sb;
        const uint64_t ba = layer_non_vram_bytes[static_cast<size_t>(a)];
        const uint64_t bb = layer_non_vram_bytes[static_cast<size_t>(b)];
        if (ba != bb) return ba < bb;
        const uint64_t ha = layer_heat[static_cast<size_t>(a)];
        const uint64_t hb = layer_heat[static_cast<size_t>(b)];
        if (ha != hb) return ha > hb;
        return a < b;
    });

    out_ram_rank.reserve(non_vram_count);
    for (int32_t l : layer_order) {
        for (int32_t e : layer_ranked_non_vram[static_cast<size_t>(l)]) {
            out_ram_rank.emplace_back(l, e);
        }
    }
    return true;
}

/// Step 2 of same-layer parallel EP placement (post-Host-RAM pinning):
/// Given exact VRAM (`vram_resident`) and Host RAM (`local_ram`) residency tables, compute
/// deterministic per-layer per-tier cold expert quotas across `workers` (`workers[0]` fastest):
/// - Orders remaining remote layers by `sup_count` descending (mutually-supported layers first),
///   then coldest first (`layer_heat` ascending, higher layer index descending).
/// - Resolves `effective_k` from `cfg` (`Explicit(K)` or deterministic closed-form `Auto`).
/// - Pass 1 (Tail workers `wi >= 1`, most format-constrained / slowest first): distributes each
///   tail worker's budget across its first `min(effective_k, supported_rem)` remote layers via
///   near-full consolidation (`>= 90%`) or proportional water-filling.
/// - Pass 2 (Primary worker `wi == 0`): takes remaining cold experts across supported layers
///   (prioritizing layers unrescueable by tail workers, then warmest layers first).
/// - Pass 3 (Overflow rescue, fastest first): rescues any remaining cold experts using leftover
///   budgets on supported workers to minimize NVMe drops.
/// Guarantees: `sum_w quota[w][l] <= cold_count[l]`, `quota[w][l] == 0` for unsupported layers,
/// and `sum_l quota[w][l] * padded_bytes[w][l] <= budget_bytes[w]` for every worker `w`.
inline bool build_parallel_layer_plan(
    int32_t n_layers,
    int32_t n_experts,
    int32_t first_layer,
    int32_t end_layer,
    const std::vector<int32_t>& vram_resident,
    const std::vector<uint8_t>& local_ram,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& stage_ranked,
    const std::vector<ParallelTierSpec>& workers,
    const ParallelLayersConfig& cfg,
    ParallelLayerPlan& out,
    std::string& err) {
    out = ParallelLayerPlan{};
    if (n_layers <= 0 || n_experts <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        err = "build_parallel_layer_plan: invalid geometry or layer range";
        return false;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (vram_resident.size() != total || local_ram.size() != total ||
        layer_blob_bytes.size() != static_cast<size_t>(n_layers)) {
        err = "build_parallel_layer_plan: input table size mismatch";
        return false;
    }
    if (cfg.mode == ParallelLayersMode::Off) {
        err = "build_parallel_layer_plan: called with ParallelLayersMode::Off";
        return false;
    }
    if (cfg.mode == ParallelLayersMode::Explicit && cfg.k <= 0) {
        err = "build_parallel_layer_plan: explicit k must be >= 1";
        return false;
    }
    for (const auto& w : workers) {
        if (!w.layer_supported.empty() && w.layer_supported.size() != static_cast<size_t>(n_layers)) {
            err = "build_parallel_layer_plan: worker layer_supported size mismatch";
            return false;
        }
        if (!w.layer_padded_bytes.empty() && w.layer_padded_bytes.size() != static_cast<size_t>(n_layers)) {
            err = "build_parallel_layer_plan: worker layer_padded_bytes size mismatch";
            return false;
        }
    }

    const size_t W = workers.size();
    out.mode = cfg.mode;
    out.requested_k = cfg.k;
    out.quota.assign(W, std::vector<int32_t>(static_cast<size_t>(n_layers), 0));
    out.tier_indices.resize(W, -1);
    out.tier_layer_counts.assign(W, 0);
    out.tier_planned_raw_bytes.assign(W, 0ull);
    out.tier_planned_padded_bytes.assign(W, 0ull);
    for (size_t wi = 0; wi < W; ++wi) {
        out.tier_indices[wi] = (workers[wi].tier_idx >= 0) ? workers[wi].tier_idx : static_cast<int32_t>(wi);
    }

    auto worker_supports = [&](size_t wi, int32_t l) -> bool {
        return workers[wi].layer_supported.empty() ||
               workers[wi].layer_supported[static_cast<size_t>(l)] != 0u;
    };
    auto worker_pad_bytes = [&](size_t wi, int32_t l) -> uint64_t {
        if (!workers[wi].layer_padded_bytes.empty()) {
            return workers[wi].layer_padded_bytes[static_cast<size_t>(l)];
        }
        return layer_blob_bytes[static_cast<size_t>(l)];
    };

    // Compute per-layer heat from non-VRAM ranked order.
    std::vector<uint8_t> seen(total, 0u);
    std::vector<uint64_t> layer_heat(static_cast<size_t>(n_layers), 0ull);
    const size_t n_ranked = stage_ranked.size();
    for (size_t k = 0; k < n_ranked; ++k) {
        const int32_t l = stage_ranked[k].first;
        const int32_t e = stage_ranked[k].second;
        if (l < first_layer || l >= end_layer || e < 0 || e >= n_experts) continue;
        const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e);
        if (seen[idx] != 0u) continue;
        seen[idx] = 1u;
        if (vram_resident[idx] >= 0) continue;
        layer_heat[static_cast<size_t>(l)] += static_cast<uint64_t>(n_ranked - k);
    }

    // Count cold experts per layer and classify full-local vs remote layers.
    std::vector<int32_t> cold_count(static_cast<size_t>(n_layers), 0);
    std::vector<int32_t> sup_count(static_cast<size_t>(n_layers), 0);
    for (int32_t l = first_layer; l < end_layer; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(n_experts);
        int32_t cold = 0;
        for (int32_t e = 0; e < n_experts; ++e) {
            const size_t idx = base + static_cast<size_t>(e);
            if (vram_resident[idx] < 0 && local_ram[idx] == 0u) {
                ++cold;
            }
        }
        cold_count[static_cast<size_t>(l)] = cold;
        out.total_cold_experts += static_cast<uint64_t>(cold);
        if (cold == 0) {
            ++out.ram_full_layers;
        } else {
            out.rem_layer_order.push_back(l);
            int32_t sc = 0;
            for (size_t wi = 0; wi < W; ++wi) {
                if (workers[wi].budget_bytes > 0ull &&
                    worker_supports(wi, l) &&
                    worker_pad_bytes(wi, l) > 0ull) {
                    ++sc;
                }
            }
            sup_count[static_cast<size_t>(l)] = sc;
        }
    }
    out.rem_layers = static_cast<int32_t>(out.rem_layer_order.size());
    if (out.rem_layers == 0 || W == 0u) {
        out.effective_k = 0;
        return true;
    }

    // Order remote layers: mutually-supported layers first (sup_count desc), then coldest first.
    std::sort(out.rem_layer_order.begin(), out.rem_layer_order.end(), [&](int32_t a, int32_t b) {
        const int32_t sa = sup_count[static_cast<size_t>(a)];
        const int32_t sb = sup_count[static_cast<size_t>(b)];
        if (sa != sb) return sa > sb;
        const uint64_t ha = layer_heat[static_cast<size_t>(a)];
        const uint64_t hb = layer_heat[static_cast<size_t>(b)];
        if (ha != hb) return ha < hb;
        return a > b;
    });

    // Resolve effective_k (explicit or deterministic closed-form auto).
    if (cfg.mode == ParallelLayersMode::Explicit) {
        out.effective_k = std::min<int32_t>(cfg.k, out.rem_layers);
    } else {
        size_t n_active = 0u;
        uint64_t tail_budget = 0ull;
        uint64_t min_tail_budget = std::numeric_limits<uint64_t>::max();
        for (size_t wi = 0; wi < W; ++wi) {
            if (workers[wi].budget_bytes == 0ull) continue;
            ++n_active;
            if (wi >= 1u) {
                if (tail_budget <= std::numeric_limits<uint64_t>::max() - workers[wi].budget_bytes) {
                    tail_budget += workers[wi].budget_bytes;
                } else {
                    tail_budget = std::numeric_limits<uint64_t>::max();
                }
                if (workers[wi].budget_bytes < min_tail_budget) {
                    min_tail_budget = workers[wi].budget_bytes;
                }
            }
        }
        int32_t max_sup = 0;
        for (int32_t l : out.rem_layer_order) {
            if (sup_count[static_cast<size_t>(l)] > max_sup) {
                max_sup = sup_count[static_cast<size_t>(l)];
            }
        }
        if (n_active <= 1u || max_sup < 2 || tail_budget == 0ull) {
            out.effective_k = out.rem_layers;
        } else {
            int32_t r_mut = 0;
            double sum_mut_bytes = 0.0;
            for (int32_t l : out.rem_layer_order) {
                if (sup_count[static_cast<size_t>(l)] != max_sup) continue;
                uint64_t pb_max = layer_blob_bytes[static_cast<size_t>(l)];
                for (size_t wi = 0; wi < W; ++wi) {
                    if (workers[wi].budget_bytes > 0ull && worker_supports(wi, l)) {
                        pb_max = std::max(pb_max, worker_pad_bytes(wi, l));
                    }
                }
                sum_mut_bytes += static_cast<double>(cold_count[static_cast<size_t>(l)]) *
                                 static_cast<double>(pb_max);
                ++r_mut;
            }
            const double avg_mut_bytes = (r_mut > 0) ? (sum_mut_bytes / static_cast<double>(r_mut)) : 0.0;
            if (r_mut <= 0 || avg_mut_bytes <= 0.0) {
                out.effective_k = out.rem_layers;
            } else {
                // Target combined tail share per shared layer:
                // - 3+ workers: ~52% combined tail share (~26% each on 2 tails, ~48% on tier 0)
                // - 2 workers:  ~40% tail share (~60% on tier 0, preserving GPU batch size / DVFS)
                const double target_tail_share = (n_active >= 3u) ? 0.52 : 0.40;
                const int32_t k_est = static_cast<int32_t>(
                    std::llround(static_cast<double>(tail_budget) / (target_tail_share * avg_mut_bytes)));
                const int32_t min_k_tail = std::max<int32_t>(
                    1, static_cast<int32_t>(std::ceil(static_cast<double>(tail_budget) / avg_mut_bytes)));
                const int32_t min_share_cap = (min_tail_budget < std::numeric_limits<uint64_t>::max())
                    ? static_cast<int32_t>(std::floor(static_cast<double>(min_tail_budget) / (0.15 * avg_mut_bytes)))
                    : r_mut;
                const int32_t k_upper = std::min<int32_t>(r_mut, std::max<int32_t>(min_k_tail, std::max<int32_t>(1, min_share_cap)));
                out.effective_k = std::clamp<int32_t>(k_est, 1, std::max<int32_t>(1, k_upper));
            }
        }
    }

    std::vector<int32_t> rem_cold = cold_count;
    std::vector<uint64_t> rem_budget(W, 0ull);
    for (size_t wi = 0; wi < W; ++wi) {
        rem_budget[wi] = workers[wi].budget_bytes;
    }

    auto assign_quota = [&](size_t wi, int32_t l, int32_t take) {
        if (take <= 0) return;
        const uint64_t pb = worker_pad_bytes(wi, l);
        out.quota[wi][static_cast<size_t>(l)] += take;
        rem_cold[static_cast<size_t>(l)] -= take;
        rem_budget[wi] -= static_cast<uint64_t>(take) * pb;
    };

    // Pass 1: Tail workers (wi >= 1) ordered most format-constrained first, tie-break slowest (highest wi) first.
    std::vector<size_t> tail_order;
    std::vector<size_t> tail_sup_cnt(W, 0u);
    for (size_t wi = 1u; wi < W; ++wi) {
        if (workers[wi].budget_bytes == 0ull) continue;
        size_t sc = 0u;
        for (int32_t l : out.rem_layer_order) {
            if (worker_supports(wi, l) && worker_pad_bytes(wi, l) > 0ull) ++sc;
        }
        tail_sup_cnt[wi] = sc;
        tail_order.push_back(wi);
    }
    std::sort(tail_order.begin(), tail_order.end(), [&](size_t a, size_t b) {
        if (tail_sup_cnt[a] != tail_sup_cnt[b]) return tail_sup_cnt[a] < tail_sup_cnt[b];
        return a > b;
    });

    for (size_t wi : tail_order) {
        if (rem_budget[wi] == 0ull || out.effective_k <= 0) continue;
        std::vector<int32_t> cand;
        cand.reserve(static_cast<size_t>(out.effective_k));
        for (int32_t l : out.rem_layer_order) {
            if (static_cast<int32_t>(cand.size()) >= out.effective_k) break;
            if (!worker_supports(wi, l)) continue;
            const uint64_t pb = worker_pad_bytes(wi, l);
            if (pb == 0ull || rem_cold[static_cast<size_t>(l)] <= 0) continue;
            cand.push_back(l);
        }
        if (cand.empty()) continue;

        uint64_t total_cand_rem_bytes = 0ull;
        for (int32_t l : cand) {
            const uint64_t pb = worker_pad_bytes(wi, l);
            const uint64_t need = static_cast<uint64_t>(rem_cold[static_cast<size_t>(l)]) * pb;
            if (total_cand_rem_bytes <= std::numeric_limits<uint64_t>::max() - need) {
                total_cand_rem_bytes += need;
            } else {
                total_cand_rem_bytes = std::numeric_limits<uint64_t>::max();
            }
        }

        const bool near_full_cover =
            total_cand_rem_bytes > 0ull &&
            (rem_budget[wi] >= total_cand_rem_bytes ||
             (total_cand_rem_bytes != std::numeric_limits<uint64_t>::max() &&
              static_cast<double>(rem_budget[wi]) >= 0.90 * static_cast<double>(total_cand_rem_bytes)));

        if (near_full_cover) {
            // Consolidate full layers from the front of `cand` so faster tiers avoid 1-2 expert RPC slivers.
            for (int32_t l : cand) {
                const uint64_t pb = worker_pad_bytes(wi, l);
                if (pb == 0ull || rem_cold[static_cast<size_t>(l)] <= 0 || rem_budget[wi] < pb) continue;
                const int32_t take = static_cast<int32_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(rem_cold[static_cast<size_t>(l)]), rem_budget[wi] / pb));
                assign_quota(wi, l, take);
            }
        } else {
            // Balanced proportional water-filling across `cand`.
            std::vector<int32_t> active = cand;
            while (!active.empty()) {
                std::vector<int32_t> next_active;
                next_active.reserve(active.size());
                for (int32_t l : active) {
                    const uint64_t pb = worker_pad_bytes(wi, l);
                    if (rem_cold[static_cast<size_t>(l)] > 0 && pb > 0ull && rem_budget[wi] >= pb) {
                        next_active.push_back(l);
                    }
                }
                active.swap(next_active);
                if (active.empty()) break;

                const uint64_t share_bytes = rem_budget[wi] / static_cast<uint64_t>(active.size());
                bool progressed = false;
                if (share_bytes > 0ull) {
                    for (int32_t l : active) {
                        const uint64_t pb = worker_pad_bytes(wi, l);
                        const uint64_t want = share_bytes / pb;
                        if (want == 0ull) continue;
                        const int32_t take = static_cast<int32_t>(
                            std::min<uint64_t>(
                                static_cast<uint64_t>(rem_cold[static_cast<size_t>(l)]),
                                std::min<uint64_t>(want, rem_budget[wi] / pb)));
                        if (take > 0) {
                            assign_quota(wi, l, take);
                            progressed = true;
                        }
                    }
                }
                if (!progressed) {
                    bool any_rem = false;
                    for (int32_t l : active) {
                        const uint64_t pb = worker_pad_bytes(wi, l);
                        if (rem_cold[static_cast<size_t>(l)] > 0 && rem_budget[wi] >= pb) {
                            assign_quota(wi, l, 1);
                            any_rem = true;
                        }
                    }
                    if (!any_rem) break;
                }
            }
        }
    }

    // Pass 2: Primary worker (wi == 0) fills remaining cold experts across supported layers,
    // prioritizing layers no tail worker with spare budget can cover, then warmest layers first.
    if (W > 0u && rem_budget[0] > 0ull) {
        auto tail_can_rescue = [&](int32_t l) -> bool {
            for (size_t wi = 1u; wi < W; ++wi) {
                const uint64_t pb = worker_pad_bytes(wi, l);
                if (worker_supports(wi, l) && pb > 0ull && rem_budget[wi] >= pb) {
                    return true;
                }
            }
            return false;
        };
        std::vector<int32_t> t0_order;
        t0_order.reserve(out.rem_layer_order.size());
        for (int32_t l : out.rem_layer_order) {
            if (rem_cold[static_cast<size_t>(l)] > 0 && worker_supports(0u, l) && worker_pad_bytes(0u, l) > 0ull) {
                t0_order.push_back(l);
            }
        }
        std::sort(t0_order.begin(), t0_order.end(), [&](int32_t a, int32_t b) {
            const bool ra = tail_can_rescue(a);
            const bool rb = tail_can_rescue(b);
            if (ra != rb) return !ra; // unrescueable layers first
            const uint64_t ha = layer_heat[static_cast<size_t>(a)];
            const uint64_t hb = layer_heat[static_cast<size_t>(b)];
            if (ha != hb) return ha > hb; // warmest first
            return a < b;
        });
        for (int32_t l : t0_order) {
            const uint64_t pb = worker_pad_bytes(0u, l);
            if (pb == 0ull || rem_cold[static_cast<size_t>(l)] <= 0 || rem_budget[0] < pb) continue;
            const int32_t take = static_cast<int32_t>(
                std::min<uint64_t>(static_cast<uint64_t>(rem_cold[static_cast<size_t>(l)]), rem_budget[0] / pb));
            assign_quota(0u, l, take);
        }
    }

    // Pass 3: Overflow rescue (fastest worker first) so no cold expert drops while any worker has budget.
    for (size_t wi = 0u; wi < W; ++wi) {
        if (rem_budget[wi] == 0ull) continue;
        for (int32_t l : out.rem_layer_order) {
            if (rem_cold[static_cast<size_t>(l)] <= 0 || !worker_supports(wi, l)) continue;
            const uint64_t pb = worker_pad_bytes(wi, l);
            if (pb == 0ull || rem_budget[wi] < pb) continue;
            const int32_t take = static_cast<int32_t>(
                std::min<uint64_t>(static_cast<uint64_t>(rem_cold[static_cast<size_t>(l)]), rem_budget[wi] / pb));
            assign_quota(wi, l, take);
        }
    }

    // Summarize layer participation and planned bytes per tier.
    for (int32_t l = first_layer; l < end_layer; ++l) {
        int32_t owners = 0;
        for (size_t wi = 0u; wi < W; ++wi) {
            const int32_t q = out.quota[wi][static_cast<size_t>(l)];
            if (q > 0) {
                ++owners;
                ++out.tier_layer_counts[wi];
                out.tier_planned_raw_bytes[wi] +=
                    static_cast<uint64_t>(q) * layer_blob_bytes[static_cast<size_t>(l)];
                out.tier_planned_padded_bytes[wi] +=
                    static_cast<uint64_t>(q) * worker_pad_bytes(wi, l);
                out.assigned_cold_experts += static_cast<uint64_t>(q);
            }
        }
        if (owners == 2) ++out.shared_2_layers;
        else if (owners >= 3) ++out.shared_3_layers;
    }
    return true;
}

/// Format a crisp one-line startup log summary for `ParallelLayerPlan`.
inline std::string format_parallel_layer_plan_log(const ParallelLayerPlan& plan) {
    const char* mode_str = (plan.mode == ParallelLayersMode::Auto) ? "auto" : "explicit";
    std::string per_tier;
    for (size_t wi = 0u; wi < plan.tier_indices.size(); ++wi) {
        if (wi > 0u) per_tier += ",";
        char buf[96];
        const double gib = static_cast<double>(plan.tier_planned_raw_bytes[wi]) / 1073741824.0;
        std::snprintf(buf, sizeof(buf), "t%d:%dL/%.2fGiB",
                      plan.tier_indices[wi], plan.tier_layer_counts[wi], gib);
        per_tier += buf;
    }
    char hdr[256];
    std::snprintf(hdr, sizeof(hdr),
                  "[accord-remote] parallel_ep: mode=%s k=%d ram_full=%dL rem_layers=%dL "
                  "shared_2L=%d shared_3L=%d per_tier=[%s]",
                  mode_str, plan.effective_k, plan.ram_full_layers, plan.rem_layers,
                  plan.shared_2_layers, plan.shared_3_layers, per_tier.c_str());
    return std::string(hdr);
}

/// Build a deterministic, format-aware dense tail layer packing plan and Host RAM ranking:
/// - Sorts candidate layers globally coldest-first: lowest total non-VRAM heat from `stage_ranked`
///   ascending, breaking ties by higher layer index `l` descending (i.e., `L-1, L-2, ...`).
/// - Iterates `tail_tiers` in order of fewest supported eligible layers ascending (most format-constrained
///   tier first; tie-break higher `tier_idx` descending, i.e., slowest tail tier first), greedily reserving
///   unassigned supported layers `l` until each tier's `budget_bytes` is covered and recording
///   `dense_tail_owner[l] = tier.tier_idx` and `dense_tail_mask[l] = 1`.
/// - Orders `dense_tail_layers` by ascending `dense_tail_owner` (faster/more-flexible tail tier first),
///   then warmest-tail-first within each tier (identical to warmest-tail-first on homogeneous tails).
/// - Builds `ram_rank` for `FileExpertSource::pin_cache_complement(..., &ram_rank)`:
///   - Hybrid (`dense_all == false`): all non-VRAM pairs from non-tail layers first (preserving
///     `stage_ranked` global heat order), then dense tail layers last (layer-by-layer).
///   - Dense-all (`dense_all == true`): non-tail layers grouped contiguously layer-by-layer (hottest layer
///     first), then dense tail layers last (layer-by-layer).
inline bool build_dense_tail_plan(
    int32_t n_layers,
    int32_t n_experts,
    int32_t first_layer,
    int32_t end_layer,
    const std::vector<int32_t>& vram_resident,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& stage_ranked,
    const std::vector<DenseTailTierSpec>& tail_tiers,
    bool dense_all,
    DenseTailPlan& out,
    std::string& err) {
    out = DenseTailPlan{};
    if (n_layers <= 0 || n_experts <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        err = "build_dense_tail_plan: invalid geometry or layer range";
        return false;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (vram_resident.size() != total || layer_blob_bytes.size() != static_cast<size_t>(n_layers)) {
        err = "build_dense_tail_plan: input table size mismatch";
        return false;
    }
    for (const auto& t : tail_tiers) {
        if (!t.layer_supported.empty() && t.layer_supported.size() != static_cast<size_t>(n_layers)) {
            err = "build_dense_tail_plan: tail_layer_supported size mismatch";
            return false;
        }
    }

    out.dense_tail_mask.assign(static_cast<size_t>(n_layers), 0u);
    out.dense_tail_owner.assign(static_cast<size_t>(n_layers), -1);
    uint64_t total_tail_budget = 0ull;
    for (const auto& t : tail_tiers) {
        if (total_tail_budget <= std::numeric_limits<uint64_t>::max() - t.budget_bytes) {
            total_tail_budget += t.budget_bytes;
        } else {
            total_tail_budget = std::numeric_limits<uint64_t>::max();
        }
    }
    out.tail_budget_bytes = total_tail_budget;
    out.dense_all = dense_all;

    std::vector<uint8_t> seen(total, 0u);
    std::vector<uint64_t> layer_heat(static_cast<size_t>(n_layers), 0ull);
    std::vector<uint64_t> layer_non_vram_bytes(static_cast<size_t>(n_layers), 0ull);
    std::vector<std::vector<int32_t>> layer_ranked_non_vram(static_cast<size_t>(n_layers));
    std::vector<std::pair<int32_t, int32_t>> global_ranked_non_vram;
    global_ranked_non_vram.reserve(stage_ranked.size());

    const size_t n_ranked = stage_ranked.size();
    for (size_t k = 0; k < n_ranked; ++k) {
        const int32_t l = stage_ranked[k].first;
        const int32_t e = stage_ranked[k].second;
        if (l < first_layer || l >= end_layer || e < 0 || e >= n_experts) continue;
        const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e);
        if (seen[idx] != 0u) continue;
        seen[idx] = 1u;
        if (vram_resident[idx] >= 0) continue;
        layer_heat[static_cast<size_t>(l)] += static_cast<uint64_t>(n_ranked - k);
        layer_ranked_non_vram[static_cast<size_t>(l)].push_back(e);
        global_ranked_non_vram.emplace_back(l, e);
    }

    size_t non_vram_count = 0;
    for (int32_t l = first_layer; l < end_layer; ++l) {
        const uint64_t bb = layer_blob_bytes[static_cast<size_t>(l)];
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(n_experts);
        for (int32_t e = 0; e < n_experts; ++e) {
            const size_t idx = base + static_cast<size_t>(e);
            if (vram_resident[idx] >= 0) continue;
            layer_non_vram_bytes[static_cast<size_t>(l)] += bb;
            out.total_non_vram_bytes += bb;
            ++non_vram_count;
            if (seen[idx] == 0u) {
                layer_ranked_non_vram[static_cast<size_t>(l)].push_back(e);
            }
        }
    }

    // Order eligible layers coldest-first: lowest non-VRAM heat ascending, tie-break by higher layer index descending.
    std::vector<int32_t> eligible_cold_first;
    eligible_cold_first.reserve(static_cast<size_t>(end_layer - first_layer));
    for (int32_t l = first_layer; l < end_layer; ++l) {
        if (layer_non_vram_bytes[static_cast<size_t>(l)] == 0ull) continue;
        eligible_cold_first.push_back(l);
    }
    std::sort(eligible_cold_first.begin(), eligible_cold_first.end(), [&](int32_t a, int32_t b) {
        const uint64_t ha = layer_heat[static_cast<size_t>(a)];
        const uint64_t hb = layer_heat[static_cast<size_t>(b)];
        if (ha != hb) return ha < hb;
        return a > b;
    });

    auto tier_supports = [](const DenseTailTierSpec& t, int32_t l) -> bool {
        return t.layer_supported.empty() || t.layer_supported[static_cast<size_t>(l)] != 0u;
    };

    // Most-constrained-tail-tier-first reservation: fewest supported eligible layers ascending,
    // tie-break higher tier_idx descending (slowest tail tier reserves coldest layers first).
    std::vector<size_t> tier_order(tail_tiers.size());
    std::vector<size_t> tier_sup_count(tail_tiers.size(), 0u);
    for (size_t i = 0; i < tail_tiers.size(); ++i) {
        tier_order[i] = i;
        size_t sup_cnt = 0u;
        for (int32_t l : eligible_cold_first) {
            if (tier_supports(tail_tiers[i], l)) ++sup_cnt;
        }
        tier_sup_count[i] = sup_cnt;
    }
    std::sort(tier_order.begin(), tier_order.end(), [&](size_t ia, size_t ib) {
        if (tier_sup_count[ia] != tier_sup_count[ib]) {
            return tier_sup_count[ia] < tier_sup_count[ib];
        }
        if (tail_tiers[ia].tier_idx != tail_tiers[ib].tier_idx) {
            return tail_tiers[ia].tier_idx > tail_tiers[ib].tier_idx;
        }
        return ia > ib;
    });

    uint64_t acc_tail = 0ull;
    for (size_t idx_t : tier_order) {
        const DenseTailTierSpec& tier = tail_tiers[idx_t];
        if (tier.budget_bytes == 0ull) continue;
        uint64_t acc_tier = 0ull;
        for (int32_t l : eligible_cold_first) {
            if (acc_tier >= tier.budget_bytes) break;
            if (out.dense_tail_mask[static_cast<size_t>(l)] != 0u) continue;
            if (!tier_supports(tier, l)) continue;
            out.dense_tail_mask[static_cast<size_t>(l)] = 1u;
            out.dense_tail_owner[static_cast<size_t>(l)] = tier.tier_idx;
            out.dense_tail_layers.push_back(l);
            acc_tier += layer_non_vram_bytes[static_cast<size_t>(l)];
            acc_tail += layer_non_vram_bytes[static_cast<size_t>(l)];
        }
    }
    out.tail_non_vram_bytes = acc_tail;
    out.non_tail_non_vram_bytes =
        (out.total_non_vram_bytes >= acc_tail) ? (out.total_non_vram_bytes - acc_tail) : 0ull;

    // Order dense_tail_layers by ascending owner tier_idx (faster/more-flexible tail tier first),
    // then warmest-tail-first within each tier (identical to warmest-tail-first on homogeneous tails).
    std::sort(out.dense_tail_layers.begin(), out.dense_tail_layers.end(), [&](int32_t a, int32_t b) {
        const int32_t oa = out.dense_tail_owner[static_cast<size_t>(a)];
        const int32_t ob = out.dense_tail_owner[static_cast<size_t>(b)];
        if (oa != ob) return oa < ob;
        const uint64_t ha = layer_heat[static_cast<size_t>(a)];
        const uint64_t hb = layer_heat[static_cast<size_t>(b)];
        if (ha != hb) return ha > hb;
        return a < b;
    });

    // Non-tail layers ordered warmest-first (highest non-VRAM heat descending, tie-break lower layer index ascending).
    for (int32_t l = first_layer; l < end_layer; ++l) {
        if (out.dense_tail_mask[static_cast<size_t>(l)] != 0u) continue;
        if (layer_non_vram_bytes[static_cast<size_t>(l)] == 0ull) continue;
        out.non_tail_layers.push_back(l);
    }
    std::sort(out.non_tail_layers.begin(), out.non_tail_layers.end(), [&](int32_t a, int32_t b) {
        const uint64_t ha = layer_heat[static_cast<size_t>(a)];
        const uint64_t hb = layer_heat[static_cast<size_t>(b)];
        if (ha != hb) return ha > hb;
        return a < b;
    });

    // Construct ram_rank passed to FileExpertSource::pin_cache_complement(..., &ram_rank).
    out.ram_rank.reserve(non_vram_count);
    if (!dense_all) {
        // Hybrid (dense_from_tier > 0): preserve original stage_ranked global heat order across non-tail layers.
        for (const auto& pr : global_ranked_non_vram) {
            if (out.dense_tail_mask[static_cast<size_t>(pr.first)] == 0u) {
                out.ram_rank.push_back(pr);
            }
        }
        // Unranked non-tail fallback pairs in layer-balanced order.
        for (int32_t e = 0; e < n_experts; ++e) {
            for (int32_t l = first_layer; l < end_layer; ++l) {
                if (out.dense_tail_mask[static_cast<size_t>(l)] != 0u) continue;
                const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e);
                if (vram_resident[idx] >= 0 || seen[idx] != 0u) continue;
                out.ram_rank.emplace_back(l, e);
            }
        }
    } else {
        // Dense-all (dense_from_tier == 0): pack complete non-tail layers contiguously (hottest layer first).
        for (int32_t l : out.non_tail_layers) {
            for (int32_t e : layer_ranked_non_vram[static_cast<size_t>(l)]) {
                out.ram_rank.emplace_back(l, e);
            }
        }
    }

    // Graceful fallback: append dense tail layers last (layer-by-layer) if Host RAM exceeds non-tail bytes.
    for (int32_t l : out.dense_tail_layers) {
        for (int32_t e : layer_ranked_non_vram[static_cast<size_t>(l)]) {
            out.ram_rank.emplace_back(l, e);
        }
    }
    return true;
}

/// Convenience single-budget overload of `build_dense_tail_plan` (homogeneous tail).
inline bool build_dense_tail_plan(
    int32_t n_layers,
    int32_t n_experts,
    int32_t first_layer,
    int32_t end_layer,
    const std::vector<int32_t>& vram_resident,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& stage_ranked,
    uint64_t tail_budget_bytes,
    bool dense_all,
    DenseTailPlan& out,
    std::string& err,
    const std::vector<uint8_t>* tail_layer_supported = nullptr) {
    DenseTailTierSpec spec{};
    spec.tier_idx = -1;
    spec.budget_bytes = tail_budget_bytes;
    if (tail_layer_supported != nullptr) {
        spec.layer_supported = *tail_layer_supported;
    }
    const std::vector<DenseTailTierSpec> tiers{std::move(spec)};
    return build_dense_tail_plan(
        n_layers, n_experts, first_layer, end_layer,
        vram_resident, layer_blob_bytes, stage_ranked,
        tiers, dense_all, out, err);
}

/// Deterministic expert selector for a remote worker tier:
/// - `cold_tail` (default): selects experts in `[first_layer, end_layer)` absent from both
///   VRAM (`host_res >= 0`) and local polite RAM (`local_ram_resident != 0`), taking the hottest
///   ranked cold experts first up to `max_bytes` (budgeted against 64B-aligned slot bytes).
/// - `warm_split`: takes all cold-tail experts first, then fills any remaining remote RAM budget
///   with the coldest local-RAM experts (reverse rank order) so local and remote CPUs split work.
/// - Optional `dense_policy`:
///   - `HybridNonTail` (`tier < dense_from_tier`): Pass 1 picks cold experts strictly from non-tail
///     layers; Pass 2 spills remaining budget layer-by-layer into `dense_tail_layers`.
///   - `DenseTail` (`tier >= dense_from_tier`): Pass 1 picks cold experts strictly layer-by-layer
///     over layers owned by this tier (`dense_tail_owner[l] == tier_idx`); Pass 2 picks from any
///     other supported `dense_tail_layers` (boundary leftovers); Pass 3 spills remaining budget
///     layer-by-layer over coldest non-tail layers.
///   - `ParallelShare`: picks up to `parallel_plan->quota[tier_pos][l]` cold experts per layer `l`
///     (hottest unclaimed first so faster tiers called earlier claim hotter experts within shared layers).
inline bool select_remote_experts(
    int32_t n_layers,
    int32_t n_experts,
    int32_t first_layer,
    int32_t end_layer,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<uint64_t>& layer_padded_bytes,
    const std::vector<uint8_t>& layer_supported,
    const std::vector<std::pair<int32_t, int32_t>>& ranked,
    const std::vector<int32_t>& host_res,
    const std::vector<uint8_t>& local_ram_resident,
    const std::vector<uint8_t>& already_claimed,
    uint64_t max_bytes,
    bool warm_split,
    RemoteSelectionResult& out,
    std::string& err,
    const RemoteDensePolicy* dense_policy = nullptr) {
    out = RemoteSelectionResult{};
    if (n_layers <= 0 || n_experts <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        err = "select_remote_experts: invalid geometry or layer range";
        return false;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (layer_blob_bytes.size() != static_cast<size_t>(n_layers) ||
        layer_padded_bytes.size() != static_cast<size_t>(n_layers) ||
        layer_supported.size() != static_cast<size_t>(n_layers) ||
        host_res.size() != total ||
        local_ram_resident.size() != total ||
        already_claimed.size() != total) {
        err = "select_remote_experts: input table size mismatch";
        return false;
    }

    const bool use_parallel =
        (dense_policy != nullptr &&
         dense_policy->packing == RemoteTierPacking::ParallelShare);
    if (use_parallel) {
        if (dense_policy->parallel_plan == nullptr) {
            err = "select_remote_experts: ParallelShare requires non-null parallel_plan";
            return false;
        }
    }
    const bool use_dense =
        (!use_parallel &&
         dense_policy != nullptr &&
         dense_policy->packing != RemoteTierPacking::DefaultColdTail &&
         dense_policy->plan != nullptr);
    if (use_dense &&
        (dense_policy->plan->dense_tail_mask.size() != static_cast<size_t>(n_layers) ||
         (!dense_policy->plan->dense_tail_owner.empty() &&
          dense_policy->plan->dense_tail_owner.size() != static_cast<size_t>(n_layers)))) {
        err = "select_remote_experts: dense_tail_mask/owner size mismatch";
        return false;
    }

    size_t parallel_tier_pos = std::numeric_limits<size_t>::max();
    if (use_parallel) {
        const ParallelLayerPlan& pplan = *dense_policy->parallel_plan;
        if (!pplan.tier_indices.empty()) {
            for (size_t wi = 0u; wi < pplan.tier_indices.size(); ++wi) {
                if (pplan.tier_indices[wi] == dense_policy->tier_idx) {
                    parallel_tier_pos = wi;
                    break;
                }
            }
        } else if (dense_policy->tier_idx >= 0 &&
                   static_cast<size_t>(dense_policy->tier_idx) < pplan.quota.size()) {
            parallel_tier_pos = static_cast<size_t>(dense_policy->tier_idx);
        }
        if (parallel_tier_pos >= pplan.quota.size() ||
            pplan.quota[parallel_tier_pos].size() != static_cast<size_t>(n_layers)) {
            err = "select_remote_experts: ParallelShare tier_idx not found or quota size mismatch";
            return false;
        }
    }

    for (int32_t l = first_layer; l < end_layer; ++l) {
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(n_experts);
        for (int32_t e = 0; e < n_experts; ++e) {
            const size_t idx = base + static_cast<size_t>(e);
            if (host_res[idx] < 0 && local_ram_resident[idx] == 0 && already_claimed[idx] == 0) {
                ++out.cold_total;
            }
        }
    }

    std::vector<uint8_t> picked(total, 0);
    auto try_pick = [&](int32_t l, int32_t e, bool allow_local_ram, bool* out_budget_full = nullptr) -> bool {
        if (l < first_layer || l >= end_layer || e < 0 || e >= n_experts) return false;
        if (layer_supported[static_cast<size_t>(l)] == 0) return false;
        const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e);
        if (host_res[idx] >= 0 || already_claimed[idx] != 0 || picked[idx] != 0) return false;
        const bool is_cold = (local_ram_resident[idx] == 0);
        if (!is_cold && !allow_local_ram) return false;
        const uint64_t raw_b = layer_blob_bytes[static_cast<size_t>(l)];
        const uint64_t pad_b = layer_padded_bytes[static_cast<size_t>(l)];
        if (raw_b == 0 || pad_b == 0) return false;
        if (pad_b > max_bytes || out.padded_bytes > max_bytes - pad_b) {
            if (out_budget_full != nullptr) *out_budget_full = true;
            return false;
        }
        picked[idx] = 1;
        out.selected.emplace_back(l, e);
        out.raw_bytes += raw_b;
        out.padded_bytes += pad_b;
        if (is_cold) ++out.cold_assigned;
        return true;
    };

    if (use_parallel) {
        const ParallelLayerPlan& pplan = *dense_policy->parallel_plan;
        const std::vector<int32_t>& my_quota = pplan.quota[parallel_tier_pos];
        std::vector<std::vector<int32_t>> layer_ranked(static_cast<size_t>(n_layers));
        for (const auto& pr : ranked) {
            if (pr.first >= first_layer && pr.first < end_layer && pr.second >= 0 && pr.second < n_experts) {
                layer_ranked[static_cast<size_t>(pr.first)].push_back(pr.second);
            }
        }
        for (int32_t l = first_layer; l < end_layer; ++l) {
            const int32_t want = my_quota[static_cast<size_t>(l)];
            if (want <= 0 || layer_supported[static_cast<size_t>(l)] == 0u) continue;
            int32_t got = 0;
            for (int32_t e : layer_ranked[static_cast<size_t>(l)]) {
                if (got >= want) break;
                if (try_pick(l, e, /*allow_local_ram=*/false)) ++got;
            }
            for (int32_t e = 0; e < n_experts && got < want; ++e) {
                if (try_pick(l, e, /*allow_local_ram=*/false)) ++got;
            }
        }
    } else if (!use_dense) {
        // Pass 1: Cold-tail experts in descending frequency order (hottest SSD spills first).
        for (const auto& pr : ranked) {
            (void) try_pick(pr.first, pr.second, /*allow_local_ram=*/false);
        }

        // Pass 2: Any unranked cold-tail experts in layer-balanced order.
        for (int32_t e = 0; e < n_experts; ++e) {
            for (int32_t l = first_layer; l < end_layer; ++l) {
                (void) try_pick(l, e, /*allow_local_ram=*/false);
            }
        }
    } else {
        const DenseTailPlan& plan = *dense_policy->plan;
        // Build per-layer ranked expert order once for deterministic layer-by-layer packing.
        std::vector<std::vector<int32_t>> layer_ranked(static_cast<size_t>(n_layers));
        for (const auto& pr : ranked) {
            if (pr.first >= first_layer && pr.first < end_layer && pr.second >= 0 && pr.second < n_experts) {
                layer_ranked[static_cast<size_t>(pr.first)].push_back(pr.second);
            }
        }
        auto fill_layer_cold = [&](int32_t l) -> bool {
            bool budget_full = false;
            for (int32_t e : layer_ranked[static_cast<size_t>(l)]) {
                (void) try_pick(l, e, /*allow_local_ram=*/false, &budget_full);
            }
            for (int32_t e = 0; e < n_experts; ++e) {
                (void) try_pick(l, e, /*allow_local_ram=*/false, &budget_full);
            }
            return budget_full;
        };

        if (dense_policy->packing == RemoteTierPacking::HybridNonTail) {
            // Pass 1: Pick ONLY from non-tail layers (preserving ranked heat order).
            for (const auto& pr : ranked) {
                if (pr.first < first_layer || pr.first >= end_layer) continue;
                if (plan.dense_tail_mask[static_cast<size_t>(pr.first)] != 0u) continue;
                (void) try_pick(pr.first, pr.second, /*allow_local_ram=*/false);
            }
            for (int32_t e = 0; e < n_experts; ++e) {
                for (int32_t l = first_layer; l < end_layer; ++l) {
                    if (plan.dense_tail_mask[static_cast<size_t>(l)] != 0u) continue;
                    (void) try_pick(l, e, /*allow_local_ram=*/false);
                }
            }
            // Pass 2: If budget remains after exhausting non-tail layers, spill cleanly layer-by-layer
            // into dense_tail_layers (warmest tail boundary first).
            for (int32_t l : plan.dense_tail_layers) {
                if (fill_layer_cold(l)) break;
            }
        } else {
            // RemoteTierPacking::DenseTail:
            bool hit_cap = false;
            const int32_t my_tier = dense_policy->tier_idx;
            const bool have_owner =
                (my_tier >= 0 && plan.dense_tail_owner.size() == static_cast<size_t>(n_layers));
            // Pass 1: Pack strictly layer-by-layer from layers owned by THIS tier.
            if (have_owner) {
                for (int32_t l : plan.dense_tail_layers) {
                    if (plan.dense_tail_owner[static_cast<size_t>(l)] != my_tier) continue;
                    if (fill_layer_cold(l)) {
                        hit_cap = true;
                        break;
                    }
                }
            }
            // Pass 2: Pack from any other dense_tail_layers supported by this tier (boundary leftovers).
            if (!hit_cap) {
                for (int32_t l : plan.dense_tail_layers) {
                    if (have_owner && plan.dense_tail_owner[static_cast<size_t>(l)] == my_tier) continue;
                    if (fill_layer_cold(l)) {
                        hit_cap = true;
                        break;
                    }
                }
            }
            // Pass 3: If budget still remains after exhausting all dense_tail_layers, spill
            // layer-by-layer into remaining unplaced cold experts (coldest non-tail layer first).
            if (!hit_cap) {
                for (auto it = plan.non_tail_layers.rbegin(); it != plan.non_tail_layers.rend(); ++it) {
                    if (fill_layer_cold(*it)) break;
                }
            }
        }
    }

    // Pass 3 (optional warm_split): coldest local-RAM experts next if remote RAM budget remains.
    if (warm_split) {
        for (auto it = ranked.rbegin(); it != ranked.rend(); ++it) {
            (void) try_pick(it->first, it->second, /*allow_local_ram=*/true);
        }
        for (int32_t e = n_experts - 1; e >= 0; --e) {
            for (int32_t l = first_layer; l < end_layer; ++l) {
                (void) try_pick(l, e, /*allow_local_ram=*/true);
            }
        }
    }

    return true;
}

inline constexpr uint8_t kRemoteResNone      = 0u;
inline constexpr uint8_t kRemoteResColdTail  = 1u; // yields dynamically to primary VRAM and local host RAM
inline constexpr uint8_t kRemoteResWarmSplit = 2u; // explicit warm_split from local RAM; yields to VRAM only

/// True when this remote tier actively claims `(layer, expert)` given current local host RAM residency.
/// Cold-tail remote experts automatically yield (0 RTT) once adaptive promotion loads them into local RAM,
/// and automatically resume serving from the remote read-only copy if later evicted from local RAM.
inline bool remote_tier_holds_expert(uint8_t state, bool local_ram_resident) {
    if (state == kRemoteResNone) return false;
    if (state == kRemoteResColdTail && local_ram_resident) return false;
    return true;
}

struct RemoteYieldCounts {
    uint64_t vram = 0;
    uint64_t pcie = 0;
    uint64_t ram  = 0;
};

/// Filters a layer's routed entries into remote evaluation pairs, deduplicating active tokens.
/// Returns the number of remote pairs claimed (0 => 0-RTT skip, network untouched).
template <typename LocalRamPred, typename EmitPairFn>
inline size_t plan_remote_eval_batch(
    int64_t layer,
    int32_t n_experts,
    const int32_t* ids,
    int64_t n_tok,
    int64_t k,
    const int32_t* kind,
    const int32_t* primary_res,
    const std::vector<uint8_t>& residency,
    LocalRamPred&& is_local_ram,
    std::vector<uint8_t>& owns_mask,
    std::vector<int16_t>& tok_to_active,
    std::vector<uint16_t>& active_tok_orig,
    std::vector<uint32_t>& pair_out_slots,
    EmitPairFn&& emit_pair,
    RemoteYieldCounts& yields_out) {
    const int64_t n = n_tok * k;
    std::fill(owns_mask.begin(), owns_mask.begin() + static_cast<ptrdiff_t>(n), static_cast<uint8_t>(0u));
    std::fill(tok_to_active.begin(), tok_to_active.begin() + static_cast<ptrdiff_t>(n_tok), static_cast<int16_t>(-1));
    active_tok_orig.clear();
    pair_out_slots.clear();
    yields_out = RemoteYieldCounts{};

    size_t n_pairs = 0;
    const size_t layer_base = static_cast<size_t>(layer) * static_cast<size_t>(n_experts);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_experts) {
            continue;
        }
        const uint8_t state = residency[layer_base + static_cast<size_t>(e)];
        if (state == kRemoteResNone) {
            continue;
        }
        // Strata's kind classification: -1 = CPU candidate, 0 = VRAM hit, 1 = PCIe, 2 = peer/remote, -2 = tail-skip.
        if ((kind != nullptr && kind[i] == 0) ||
            (primary_res != nullptr && primary_res[layer_base + static_cast<size_t>(e)] >= 0)) {
            ++yields_out.vram;
            continue;
        }
        if (kind != nullptr && kind[i] != -1) {
            if (kind[i] == 1 && state == kRemoteResColdTail) {
                ++yields_out.pcie;
            }
            continue;
        }
        if (state == kRemoteResColdTail && is_local_ram(layer, e)) {
            ++yields_out.ram;
            continue;
        }
        const int64_t t = i / k;
        int16_t act_idx = tok_to_active[static_cast<size_t>(t)];
        if (act_idx < 0) {
            act_idx = static_cast<int16_t>(active_tok_orig.size());
            tok_to_active[static_cast<size_t>(t)] = act_idx;
            active_tok_orig.push_back(static_cast<uint16_t>(t));
        }
        owns_mask[static_cast<size_t>(i)] = 1u;
        emit_pair(static_cast<uint16_t>(act_idx), static_cast<uint16_t>(e));
        pair_out_slots.push_back(static_cast<uint32_t>(i));
        ++n_pairs;
    }
    return n_pairs;
}

/// Build per-active-token anchor output slots and bounded normalized weights (`|rel_w| <= 1.0f`)
/// for Decode/Speculative weighted reduce so the worker returns 1 reduced row per active token
/// instead of `n_pairs` rows and the host writes directly into `out[anchor_slot]` without per-pair
/// host multiply (the GPU combine multiplies by `w[anchor_slot]`, recovering exact `sum_r w_r * y_r`).
/// If an active token has all-zero remote weights, sets `anchor_slots_out[a] = UINT32_MAX` and
/// `rel_weights_out[p] = 0.0f` so its contribution stays exact 0.0f without division by zero.
/// Returns false on null pointers, out-of-range indices, or non-finite (NaN/Inf) weights.
inline bool build_weighted_decode_anchors(
    size_t n_active,
    const uint16_t* pair_act_tok,
    const uint32_t* pair_out_slots,
    size_t n_pairs,
    const float* weights,
    size_t weights_len,
    std::vector<uint32_t>& anchor_slots_out,
    std::vector<float>& rel_weights_out) {
    anchor_slots_out.clear();
    rel_weights_out.clear();
    if (n_active == 0u || n_pairs == 0u || pair_act_tok == nullptr ||
        pair_out_slots == nullptr || weights == nullptr) {
        return false;
    }
    anchor_slots_out.assign(n_active, UINT32_MAX);
    std::vector<float> anchor_w(n_active, 0.0f);
    std::vector<float> anchor_abs(n_active, -1.0f);

    for (size_t p = 0; p < n_pairs; ++p) {
        const size_t a = static_cast<size_t>(pair_act_tok[p]);
        const uint32_t slot = pair_out_slots[p];
        if (a >= n_active || static_cast<size_t>(slot) >= weights_len) {
            return false;
        }
        const float w = weights[slot];
        if (!std::isfinite(w)) {
            return false;
        }
        const float aw = std::fabs(w);
        if (aw > anchor_abs[a]) {
            anchor_abs[a] = aw;
            anchor_w[a] = w;
            anchor_slots_out[a] = slot;
        }
    }
    for (size_t a = 0; a < n_active; ++a) {
        if (anchor_slots_out[a] == UINT32_MAX || !std::isfinite(anchor_w[a])) {
            return false;
        }
        if (anchor_abs[a] <= 0.0f) {
            anchor_slots_out[a] = UINT32_MAX;
        }
    }
    rel_weights_out.resize(n_pairs);
    for (size_t p = 0; p < n_pairs; ++p) {
        const size_t a = static_cast<size_t>(pair_act_tok[p]);
        if (anchor_slots_out[a] == UINT32_MAX) {
            rel_weights_out[p] = 0.0f;
            continue;
        }
        const float rw = weights[pair_out_slots[p]] / anchor_w[a];
        if (!std::isfinite(rw)) {
            return false;
        }
        rel_weights_out[p] = rw;
    }
    return true;
}

struct PrefillWeightedChunk {
    uint32_t tok_begin  = 0;     // inclusive active token index
    uint32_t tok_end    = 0;     // exclusive active token index (1 <= tok_end - tok_begin <= max_chunk_tokens)
    size_t   pair_begin = 0;     // range inside `ordered_pair_indices`
    size_t   pair_end   = 0;     // (1 <= pair_end - pair_begin <= max_chunk_pairs)
    bool     accumulate = false; // true only if a single token's pairs had to be split across multiple RPCs
};

/// Partition `(pairs_act_tok, pairs_expert, pairs_weight)` over `n_active` active tokens into
/// protocol-safe sub-chunks (`<= max_chunk_tokens` tokens and `<= max_chunk_pairs` pairs per RPC).
/// Outputs `ordered_pair_indices` grouped by `active_tok_idx` and `chunks_out`.
inline bool plan_prefill_weighted_chunks(
    uint32_t n_active,
    const uint16_t* pairs_act_tok,
    const float* pairs_weight,
    size_t n_pairs,
    uint32_t max_chunk_tokens,
    size_t max_chunk_pairs,
    std::vector<uint32_t>& ordered_pair_indices,
    std::vector<PrefillWeightedChunk>& chunks_out,
    std::string& err) {
    ordered_pair_indices.clear();
    chunks_out.clear();
    if (n_active == 0u || n_pairs == 0u) {
        return true;
    }
    if (pairs_act_tok == nullptr || pairs_weight == nullptr || max_chunk_tokens == 0u || max_chunk_pairs == 0u) {
        err = "plan_prefill_weighted_chunks: invalid input or zero chunk bounds";
        return false;
    }
    std::vector<size_t> tok_counts(static_cast<size_t>(n_active), 0u);
    for (size_t p = 0; p < n_pairs; ++p) {
        const uint32_t a = static_cast<uint32_t>(pairs_act_tok[p]);
        if (a >= n_active) {
            err = "plan_prefill_weighted_chunks: active token index out of range";
            return false;
        }
        if (!std::isfinite(pairs_weight[p])) {
            err = "plan_prefill_weighted_chunks: non-finite router weight";
            return false;
        }
        ++tok_counts[static_cast<size_t>(a)];
    }

    std::vector<size_t> tok_off(static_cast<size_t>(n_active) + 1u, 0u);
    for (uint32_t a = 0; a < n_active; ++a) {
        tok_off[static_cast<size_t>(a) + 1u] = tok_off[static_cast<size_t>(a)] + tok_counts[static_cast<size_t>(a)];
    }
    std::vector<size_t> fill = tok_off;
    ordered_pair_indices.resize(n_pairs);
    for (size_t p = 0; p < n_pairs; ++p) {
        const size_t a = static_cast<size_t>(pairs_act_tok[p]);
        ordered_pair_indices[fill[a]++] = static_cast<uint32_t>(p);
    }

    uint32_t tok = 0u;
    while (tok < n_active) {
        while (tok < n_active && tok_counts[static_cast<size_t>(tok)] == 0u) {
            ++tok;
        }
        if (tok >= n_active) break;

        if (tok_counts[static_cast<size_t>(tok)] > max_chunk_pairs) {
            const size_t p0 = tok_off[static_cast<size_t>(tok)];
            const size_t p1 = tok_off[static_cast<size_t>(tok) + 1u];
            for (size_t pb = p0; pb < p1; pb += max_chunk_pairs) {
                const size_t pe = std::min<size_t>(p1, pb + max_chunk_pairs);
                chunks_out.push_back(PrefillWeightedChunk{tok, tok + 1u, pb, pe, pb > p0});
            }
            ++tok;
            continue;
        }

        const uint32_t tok_begin = tok;
        size_t chunk_pairs = 0u;
        uint32_t tok_end = tok;
        while (tok_end < n_active && (tok_end - tok_begin) < max_chunk_tokens) {
            const size_t c = tok_counts[static_cast<size_t>(tok_end)];
            if (chunk_pairs + c > max_chunk_pairs) {
                break;
            }
            chunk_pairs += c;
            ++tok_end;
        }
        // Trim trailing empty active tokens from the sub-chunk to minimize wire rows.
        uint32_t trimmed_end = tok_end;
        while (trimmed_end > tok_begin && tok_counts[static_cast<size_t>(trimmed_end - 1u)] == 0u) {
            --trimmed_end;
        }
        const size_t pb = tok_off[static_cast<size_t>(tok_begin)];
        const size_t pe = tok_off[static_cast<size_t>(trimmed_end)];
        if (pe > pb && trimmed_end > tok_begin) {
            chunks_out.push_back(PrefillWeightedChunk{tok_begin, trimmed_end, pb, pe, false});
        }
        tok = tok_end;
    }
    return true;
}

/// Minimal FIPS 180-4 SHA-256 for deterministic model identity hashing (MIT, zero external deps).
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bytes_ += static_cast<uint64_t>(len);
        if (buf_len_ > 0) {
            const size_t take = std::min<size_t>(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64u) {
            compress(p);
            p += 64u;
            len -= 64u;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void update_u32_le(uint32_t v) {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu),
        };
        update(b, sizeof(b));
    }

    void update_u64_le(uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) {
            b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
        }
        update(b, sizeof(b));
    }

    std::array<uint8_t, 32> finish() {
        const uint64_t total_bits = total_bytes_ * 8ull;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
            compress(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xFFu);
        }
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8] = {};
    uint8_t  buf_[64] = {};
    uint64_t total_bytes_ = 0;
    size_t   buf_len_ = 0;
};

inline bool is_all_zero_hash(const uint8_t* hash_32) {
    if (!hash_32) return true;
    uint8_t acc = 0;
    for (size_t i = 0; i < 32; ++i) acc |= hash_32[i];
    return acc == 0u;
}

struct LayerHashSpec {
    uint32_t gate_type = 0;
    uint32_t up_type = 0;
    uint32_t down_type = 0;
    uint64_t blob_bytes = 0;
};

/// Compute a deterministic, non-zero 32-byte SHA-256 model identity hash from model geometry,
/// per-layer quant layout, and GGUF shard file sizes + header/mid/tail byte samples (< 1 ms).
inline bool compute_model_hash_from_shards(
    uint32_t n_layers,
    uint32_t n_experts,
    uint32_t n_embd,
    uint32_t ff_dim,
    const std::vector<LayerHashSpec>& layer_specs,
    const std::vector<std::string>& shard_paths,
    std::array<uint8_t, 32>& out_hash,
    std::string& err) {
    out_hash.fill(0u);
    if (shard_paths.empty()) {
        err = "compute_model_hash_from_shards: empty shard list";
        return false;
    }
    if (layer_specs.size() != static_cast<size_t>(n_layers)) {
        err = "compute_model_hash_from_shards: layer_specs count mismatch";
        return false;
    }

    Sha256 sha;
    static constexpr char kTag[] = "ACRD-EF-MODEL-HASH-V1";
    sha.update(kTag, sizeof(kTag));
    sha.update_u32_le(n_layers);
    sha.update_u32_le(n_experts);
    sha.update_u32_le(n_embd);
    sha.update_u32_le(ff_dim);
    for (const auto& sp : layer_specs) {
        sha.update_u32_le(sp.gate_type);
        sha.update_u32_le(sp.up_type);
        sha.update_u32_le(sp.down_type);
        sha.update_u64_le(sp.blob_bytes);
    }

    constexpr size_t kHeadSampleBytes = 65536u;
    constexpr size_t kSpanSampleBytes = 4096u;
    std::vector<uint8_t> sample(kHeadSampleBytes);

    sha.update_u32_le(static_cast<uint32_t>(shard_paths.size()));
    for (const std::string& spath : shard_paths) {
        std::error_code ec;
        const std::filesystem::path fpath(spath);
        const uint64_t fsize = std::filesystem::file_size(fpath, ec);
        if (ec || fsize == 0) {
            err = "compute_model_hash_from_shards: cannot stat shard " + spath;
            return false;
        }
        std::ifstream ifs(fpath, std::ios::binary);
        if (!ifs.is_open()) {
            err = "compute_model_hash_from_shards: cannot open shard " + spath;
            return false;
        }
        sha.update_u64_le(fsize);

        auto hash_window = [&](uint64_t off, size_t len) -> bool {
            if (len == 0) return true;
            ifs.seekg(static_cast<std::streamoff>(off), std::ios::beg);
            if (!ifs.good()) return false;
            ifs.read(reinterpret_cast<char*>(sample.data()), static_cast<std::streamsize>(len));
            if (static_cast<size_t>(ifs.gcount()) != len) return false;
            sha.update_u64_le(off);
            sha.update_u64_le(static_cast<uint64_t>(len));
            sha.update(sample.data(), len);
            return true;
        };

        const size_t head_len = static_cast<size_t>(std::min<uint64_t>(fsize, kHeadSampleBytes));
        if (!hash_window(0ull, head_len)) {
            err = "compute_model_hash_from_shards: head read failed for " + spath;
            return false;
        }
        if (fsize > kHeadSampleBytes) {
            const uint64_t mid_len = std::min<uint64_t>(kSpanSampleBytes, fsize - kHeadSampleBytes);
            const uint64_t mid_off = fsize / 2ull;
            const uint64_t clamped_mid = std::min<uint64_t>(mid_off, fsize - mid_len);
            if (!hash_window(clamped_mid, static_cast<size_t>(mid_len))) {
                err = "compute_model_hash_from_shards: mid read failed for " + spath;
                return false;
            }
            const uint64_t tail_len = std::min<uint64_t>(kSpanSampleBytes, fsize);
            if (!hash_window(fsize - tail_len, static_cast<size_t>(tail_len))) {
                err = "compute_model_hash_from_shards: tail read failed for " + spath;
                return false;
            }
        }
    }

    out_hash = sha.finish();
    if (is_all_zero_hash(out_hash.data())) {
        out_hash[0] = 1u;
    }
    return true;
}

/// Filter `assigned` using LSB-first `missing_bitmap` (`1` = missing, `0` = already loaded).
/// Validates bitmap size, zero trailing unused bits, and consistency with `already_loaded`.
inline bool filter_missing_assignments(
    const std::vector<std::pair<int32_t, int32_t>>& assigned,
    const uint8_t* missing_bitmap,
    size_t missing_bitmap_len,
    uint32_t already_loaded,
    std::vector<std::pair<int32_t, int32_t>>& out_missing,
    uint32_t& out_reused,
    std::string& err) {
    out_missing.clear();
    out_reused = 0u;
    const size_t n = assigned.size();
    const size_t need_bytes = (n + 7u) / 8u;
    if (missing_bitmap_len != need_bytes || (need_bytes > 0 && missing_bitmap == nullptr)) {
        err = "filter_missing_assignments: invalid bitmap length";
        return false;
    }
    const size_t rem_bits = n & 7u;
    if (rem_bits != 0u) {
        const uint8_t unused_mask = static_cast<uint8_t>(0xFFu << rem_bits);
        if ((missing_bitmap[need_bytes - 1u] & unused_mask) != 0u) {
            err = "filter_missing_assignments: non-zero trailing bits in missing_bitmap";
            return false;
        }
    }
    out_missing.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const bool is_missing = ((missing_bitmap[i >> 3] >> (i & 7u)) & 1u) != 0u;
        if (is_missing) {
            out_missing.push_back(assigned[i]);
        } else {
            ++out_reused;
        }
    }
    if (already_loaded != out_reused) {
        err = "filter_missing_assignments: already_loaded (" + std::to_string(already_loaded) +
              ") != bitmap zero-bit count (" + std::to_string(out_reused) + ")";
        out_missing.clear();
        return false;
    }
    return true;
}

/// Parse turn-boundary exclusive victim swap knobs.
/// Default: budget = 0 (OFF, byte-identical to static remote placement), ratio = 1.25 (clamped >= 1.0).
inline bool parse_remote_turn_swap_config_from_strings(
    const std::string& budget_str,
    const std::string& ratio_str,
    RemoteTurnSwapConfig& out,
    std::string& err) {
    out = RemoteTurnSwapConfig{};
    const std::string tb = trim_ascii(budget_str);
    if (!tb.empty()) {
        char* end = nullptr;
        const long v = std::strtol(tb.c_str(), &end, 10);
        if (end == tb.c_str() || *end != '\0' || v < 0 || v > 65536l) {
            err = "STRATA_REMOTE_TURN_SWAP invalid value '" + budget_str + "' (expected integer 0..65536)";
            return false;
        }
        out.budget = static_cast<int32_t>(v);
    }

    const std::string tr = trim_ascii(ratio_str);
    if (!tr.empty()) {
        char* end = nullptr;
        const double v = std::strtod(tr.c_str(), &end);
        if (end == tr.c_str() || *end != '\0' || !std::isfinite(v) || v <= 0.0) {
            err = "STRATA_REMOTE_TURN_SWAP_RATIO invalid value '" + ratio_str + "' (expected finite float > 0)";
            return false;
        }
        out.ratio = static_cast<float>(std::max(1.0, v));
    }
    return true;
}

inline bool parse_remote_turn_swap_config_from_env(RemoteTurnSwapConfig& out, std::string& err) {
    return parse_remote_turn_swap_config_from_strings(
        get_env_copy("STRATA_REMOTE_TURN_SWAP"),
        get_env_copy("STRATA_REMOTE_TURN_SWAP_RATIO"),
        out,
        err);
}

/// Select up to `budget` same-layer exclusive swap pairs `(E_in, E_out)`:
/// - `E_in`: remote-only on this worker (`remote_residency != None`, `in_host_ram == 0`, `host_res < 0`)
/// - `E_out`: writable Host RAM slot (`in_host_ram != 0`, `swappable_host_ram != 0`),
///            strictly NOT in VRAM (`host_res < 0`), and NOT already on any remote worker.
/// - Per layer, pairs `E_in` (score descending) with `E_out` (score ascending) greedily while
///   `score(E_in) > max(1.0, ratio) * score(E_out)` and `score(E_in) > 0`.
/// - Pools all layer pairs globally, ranks descending by `gain = score(E_in) - score(E_out)`,
///   and caps to `budget`.
inline bool select_remote_turn_swap_pairs(
    int32_t n_layers,
    int32_t n_experts,
    int32_t first_layer,
    int32_t end_layer,
    const std::vector<uint8_t>& remote_residency,
    const std::vector<uint8_t>& remote_claimed_any,
    const std::vector<int32_t>& host_res,
    const std::vector<uint8_t>& in_host_ram,
    const std::vector<uint8_t>& swappable_host_ram,
    const std::vector<float>& scores,
    int32_t budget,
    float ratio,
    std::vector<TurnSwapPair>& out_pairs,
    std::string& err) {
    out_pairs.clear();
    if (n_layers <= 0 || n_experts <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        err = "select_remote_turn_swap_pairs: invalid geometry or layer range";
        return false;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (remote_residency.size() != total ||
        remote_claimed_any.size() != total ||
        host_res.size() != total ||
        in_host_ram.size() != total ||
        swappable_host_ram.size() != total ||
        scores.size() != total) {
        err = "select_remote_turn_swap_pairs: input table size mismatch";
        return false;
    }
    if (budget <= 0) {
        return true;
    }

    const float eff_ratio = (std::isfinite(ratio) && ratio > 1.0f) ? ratio : 1.0f;
    auto sanitize_score = [](float v) -> float {
        return (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
    };

    std::vector<TurnSwapPair> candidates;
    std::vector<std::pair<float, int32_t>> ins;
    std::vector<std::pair<float, int32_t>> outs;

    for (int32_t l = first_layer; l < end_layer; ++l) {
        ins.clear();
        outs.clear();
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(n_experts);
        for (int32_t e = 0; e < n_experts; ++e) {
            const size_t idx = base + static_cast<size_t>(e);
            // Strictly exclude VRAM-resident experts from both E_in and E_out.
            if (host_res[idx] >= 0) {
                continue;
            }
            const float sc = sanitize_score(scores[idx]);
            if (remote_residency[idx] != kRemoteResNone && in_host_ram[idx] == 0u) {
                if (sc > 0.0f) {
                    ins.emplace_back(sc, e);
                }
            } else if (in_host_ram[idx] != 0u &&
                       swappable_host_ram[idx] != 0u &&
                       remote_residency[idx] == kRemoteResNone &&
                       remote_claimed_any[idx] == 0u) {
                outs.emplace_back(sc, e);
            }
        }
        if (ins.empty() || outs.empty()) {
            continue;
        }
        std::sort(ins.begin(), ins.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::sort(outs.begin(), outs.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        const size_t n_pair = std::min(ins.size(), outs.size());
        for (size_t k = 0; k < n_pair; ++k) {
            const float s_in = ins[k].first;
            const float s_out = outs[k].first;
            if (!(s_in > 0.0f && s_in > eff_ratio * s_out)) {
                break;
            }
            TurnSwapPair p{};
            p.layer     = l;
            p.e_in      = ins[k].second;
            p.e_out     = outs[k].second;
            p.score_in  = s_in;
            p.score_out = s_out;
            p.gain      = s_in - s_out;
            candidates.push_back(p);
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const TurnSwapPair& a, const TurnSwapPair& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.score_in != b.score_in) return a.score_in > b.score_in;
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.e_in != b.e_in) return a.e_in < b.e_in;
        return a.e_out < b.e_out;
    });
    if (candidates.size() > static_cast<size_t>(budget)) {
        candidates.resize(static_cast<size_t>(budget));
    }
    out_pairs = std::move(candidates);
    return true;
}

} // namespace detail

#if !defined(ACCORD_STRATA_REMOTE_TIER_PLAN_ONLY)

class AcrdRemoteExperts final : public strata::core::IRemoteExpertTier {
public:
    AcrdRemoteExperts();
    ~AcrdRemoteExperts() override;
    AcrdRemoteExperts(const AcrdRemoteExperts&) = delete;
    AcrdRemoteExperts& operator=(const AcrdRemoteExperts&) = delete;

    /// Phase A output of two-phase startup (`prepare_open` -> `finish_open`).
    /// Holds per-worker selection, layout offsets, and model identity so Phase B
    /// can stream weights in parallel across multiple workers without touching
    /// shared `claimed` tables or global layout state.
    struct PreparedOpen {
        struct LayerSpec {
            uint32_t gate_format_id = 0;
            uint32_t up_format_id   = 0;
            uint32_t down_format_id = 0;
            uint32_t flags          = 0;
        };
        bool active = false;
        int32_t first_layer = 0;
        int32_t end_layer   = 0;
        int32_t n_layers    = 0;
        int32_t n_experts   = 0;
        int32_t n_embd      = 0;
        int32_t ff_dim      = 0;
        uint64_t budget_bytes = 0;
        std::array<uint8_t, 32> model_hash{};
        std::vector<LayerSpec> layer_specs;
        std::vector<uint64_t> layer_blob_bytes;
        std::vector<uint64_t> layer_up_off;
        std::vector<uint64_t> layer_down_off;
        std::vector<uint8_t> local_ram;
        RemoteSelectionResult selection{};
    };

    /// Lightweight HELLO-only probe output (used before Host RAM pinning when dense tail packing is enabled).
    struct ProbedWorker {
        uint64_t budget_bytes = 0;
        std::vector<PreparedOpen::LayerSpec> layer_specs;
        std::vector<uint64_t> layer_blob_bytes;
        std::vector<uint64_t> layer_padded_bytes;
        std::vector<uint64_t> layer_up_off;
        std::vector<uint64_t> layer_down_off;
        std::vector<uint8_t>  layer_supported;
    };

    /// Lightweight connect + `ExpertHello` negotiation + per-layer format support probe (no Assign/Load).
    /// Keeps the authenticated session open for `prepare_open_probed(...)`.
    bool connect_probe(
        const AcrdRemoteConfig& cfg,
        int32_t first_layer,
        int32_t end_layer,
        int32_t n_layers,
        int32_t n_experts,
        int32_t n_embd,
        int32_t ff_dim,
        ProbedWorker& out_probe,
        std::string& err);

    /// Complete Phase A on an already-probed worker connection (after Host RAM complement pinning).
    bool prepare_open_probed(
        const ProbedWorker& probe,
        int32_t first_layer,
        int32_t end_layer,
        int32_t n_layers,
        int32_t n_experts,
        int32_t n_embd,
        int32_t ff_dim,
        const std::vector<std::string>& model_shards,
        const std::vector<std::pair<int32_t, int32_t>>& ranked,
        const std::vector<int32_t>& host_res,
        strata::core::FileExpertSource& file_src,
        std::vector<uint8_t>& claimed,
        PreparedOpen& out_plan,
        std::string& err,
        std::array<uint8_t, 32>* shared_model_hash = nullptr,
        const detail::RemoteDensePolicy* dense_policy = nullptr);

    /// Phase A: connect, negotiate `ExpertHello`, check per-layer format support,
    /// deterministically select disjoint remote experts (marking `claimed[idx] = 1`
    /// immediately), and compute or reuse `model_hash`. If 0 experts are selected,
    /// closes the client, leaves `out_plan.active = false`, and returns `true`.
    bool prepare_open(
        const AcrdRemoteConfig& cfg,
        int32_t first_layer,
        int32_t end_layer,
        int32_t n_layers,
        int32_t n_experts,
        int32_t n_embd,
        int32_t ff_dim,
        const std::vector<std::string>& model_shards,
        const std::vector<std::pair<int32_t, int32_t>>& ranked,
        const std::vector<int32_t>& host_res,
        strata::core::FileExpertSource& file_src,
        std::vector<uint8_t>& claimed,
        PreparedOpen& out_plan,
        std::string& err,
        std::array<uint8_t, 32>* shared_model_hash = nullptr,
        const detail::RemoteDensePolicy* dense_policy = nullptr);

    /// Phase B: send `ExpertAssign`, stream missing expert blobs (optionally
    /// serializing `file_src.copy_blobs(...)` under `copy_mu`), commit residency,
    /// scratch buffers, and stats, and emit the ready log line.
    bool finish_open(
        strata::core::FileExpertSource& file_src,
        const PreparedOpen& plan,
        std::mutex* copy_mu,
        std::string& err);

    bool open(
        const AcrdRemoteConfig& cfg,
        int32_t first_layer,
        int32_t end_layer,
        int32_t n_layers,
        int32_t n_experts,
        int32_t n_embd,
        int32_t ff_dim,
        const std::vector<std::string>& model_shards,
        const std::vector<std::pair<int32_t, int32_t>>& ranked,
        const std::vector<int32_t>& host_res,
        strata::core::FileExpertSource& file_src,
        std::vector<uint8_t>& claimed,
        std::string& err);

    void close();
    void drain_inflight();
    /// Optional non-owning mutex serializing `reload_blobs_` across multiple workers on reconnect.
    /// Caller must guarantee the mutex outlives this `AcrdRemoteExperts` instance (or call `close()` first).
    void set_reload_mutex(std::mutex* mu) noexcept { reload_mu_ = mu; }

    bool active() const { return client_ != nullptr && !degraded_ && stats_.assigned_experts > 0; }
    bool degraded() const { return degraded_; }
    uint64_t plan_epoch() const { return plan_epoch_; }
    uint64_t worker_capabilities() const { return worker_capabilities_; }
    uint32_t worker_max_batch_tokens() const { return worker_max_batch_tokens_; }
    size_t assigned_count() const { return assigned_list_.size(); }
    const std::vector<uint8_t>& residency() const { return residency_; }
    const AcrdRemoteConfig& config() const { return cfg_; }
    const AcrdRemoteStats& stats() const { return stats_; }
    void log_stats(const char* tag);

    /// Turn-boundary atomic exclusive victim swap with `FileExpertSource`.
    bool turn_swap(
        const std::vector<TurnSwapPair>& pairs,
        size_t budget,
        const std::vector<int32_t>& host_res,
        strata::core::FileExpertSource& file_src,
        TurnSwapReport& out_report,
        std::string& err);

    /// Storage-abstracted transaction core (shared between production and live loopback tests).
    bool turn_swap_with_storage(
        const std::vector<TurnSwapPair>& pairs,
        size_t budget,
        const std::vector<int32_t>& host_res,
        const TurnSwapHostStorage& storage,
        TurnSwapReport& out_report,
        std::string& err);

    /// Synthetic loopback opener (for automated live tests without a full GGUF pack on disk).
    struct SyntheticLayerSpec {
        uint32_t gate_ggml_type = 0;
        uint32_t up_ggml_type   = 0;
        uint32_t down_ggml_type = 0;
        uint64_t up_off         = 0;
        uint64_t down_off       = 0;
        uint64_t blob_bytes     = 0;
    };
    bool open_synthetic(
        const AcrdRemoteConfig& cfg,
        int32_t n_layers,
        int32_t n_experts,
        int32_t n_embd,
        int32_t ff_dim,
        const std::array<uint8_t, 32>& model_hash,
        const std::vector<SyntheticLayerSpec>& layer_specs,
        const std::vector<std::pair<int32_t, int32_t>>& initial_assign,
        const std::function<bool(int32_t layer, int32_t expert, uint8_t* dst)>& read_blob,
        std::string& err);

    acrd_expert_client_t* raw_client_for_test() const { return client_; }

    bool holds(int64_t layer, int32_t expert) const override;
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
               int64_t k, const int32_t* kind, const int32_t* primary_res,
               std::string& err) override;
    bool owns(int64_t index) const override;
    bool finish(float* out, std::string& err) override;
    bool optimized_decode() const override { return true; }
    void set_eval_weights(const float* weights) override { eval_weights_ = weights; }
    bool supports_weighted_reduce() const override;
    bool supports_remote_prefill() const override;
    uint32_t remote_prefill_chunk_max() const override;
    bool eval_prefill_weighted(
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
        std::string& err) override;

private:
    AcrdRemoteConfig cfg_{};
    acrd_expert_client_t* client_ = nullptr;
    uint64_t plan_epoch_ = 1;
    int32_t first_layer_ = 0;
    int32_t end_layer_ = 0;
    int32_t n_layers_ = 0;
    int32_t n_experts_ = 0;
    int32_t n_embd_ = 0;
    int32_t ff_dim_ = 0;
    uint32_t worker_threads_ = 0;
    uint64_t worker_max_ram_bytes_ = 0;
    uint64_t worker_capabilities_ = 0;
    uint32_t worker_max_batch_tokens_ = 0;
    bool degraded_ = false;
    const float* eval_weights_ = nullptr;

    std::array<uint8_t, 32> model_hash_{};
    std::vector<uint64_t> layer_blob_bytes_;
    std::vector<uint64_t> layer_up_off_;
    std::vector<uint64_t> layer_down_off_;
    std::vector<std::pair<int32_t, int32_t>> assigned_list_;

    std::vector<uint8_t> residency_;       // [n_layers * n_experts] -> kRemoteRes*
    std::vector<uint8_t> layers_present_;  // [n_layers] -> 0/1
    const strata::core::FileExpertSource* local_ram_src_ = nullptr; // non-owning; closed after AcrdRemoteExperts

    // Preallocated hot-path scratch (zero per-layer heap allocations)
    struct EvalScratch;
    std::unique_ptr<EvalScratch> scratch_;
    std::vector<uint8_t> owns_mask_;
    std::vector<int16_t> tok_to_active_;
    std::vector<uint16_t> active_tok_orig_;
    std::vector<uint32_t> pair_out_slots_;
    std::vector<uint16_t> pair_act_toks_;
    std::vector<uint32_t> weighted_anchor_slots_;
    std::vector<uint32_t> non_anchor_zero_slots_;
    std::vector<float> weighted_rel_weights_;

    size_t active_out_rows_ = 0;
    uint16_t in_flight_active_tokens_ = 0;
    int64_t in_flight_layer_ = 0;
    uint32_t in_flight_reconnects_used_ = 0;
    bool in_flight_ = false;
    uint64_t inflight_start_ns_ = 0;

    std::function<bool(const int32_t*, const int32_t*, uint8_t* const*, size_t)> reload_blobs_;
    std::mutex* reload_mu_ = nullptr; // non-owning; must outlive AcrdRemoteExperts

    AcrdRemoteStats stats_{};
    uint64_t last_logged_dispatched_ = 0;

    acrd_expert_client_t* connect_and_validate_hello(
        uint32_t min_batch_tokens,
        acrd_expert_hello_t& out_hello,
        bool& out_fatal,
        std::string& err) const;
    bool reconnect_and_resync(
        uint32_t min_batch_tokens,
        bool allow_missing_reload,
        uint32_t& attempts_used,
        std::string& err);
};

#endif // !defined(ACCORD_STRATA_REMOTE_TIER_PLAN_ONLY)

} // namespace strata::accord
