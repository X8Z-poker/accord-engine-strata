// engine/src/accord/acrd_remote_experts.cpp - Accord ACRD Expert Fabric remote tier implementation.
//
// MIT License.

#include "acrd_remote_experts.hpp"

#include "accord_wire.h"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::accord {

namespace {

static_assert(kRemoteWireF32  == ACRD_DTYPE_F32,  "kRemoteWireF32 mismatch with accord_wire.h");
static_assert(kRemoteWireBF16 == ACRD_DTYPE_BF16, "kRemoteWireBF16 mismatch with accord_wire.h");
static_assert(kRemoteWireF16  == ACRD_DTYPE_F16,  "kRemoteWireF16 mismatch with accord_wire.h");
static_assert(kRemoteWireQ8_0 == ACRD_DTYPE_Q8_0, "kRemoteWireQ8_0 mismatch with accord_wire.h");

constexpr uint64_t kMaxAssignPerFrame = 65536ull;
constexpr uint64_t kMaxLoadBatchBytes = 14ull << 20;  // <= 16 MiB frame budget with item headers
constexpr size_t   kMaxLoadBatchItems = 64u;
constexpr int64_t  kMaxEvalTokens     = 64;
constexpr int64_t  kMaxEvalPairs      = 512;

#ifdef ACRD_ERR_TRANSPORT
constexpr int32_t kErrTransport = ACRD_ERR_TRANSPORT;
#else
constexpr int32_t kErrTransport = -3;
#endif

} // namespace

struct AcrdRemoteExperts::EvalScratch {
    std::vector<acrd_expert_eval_pair_t> pairs;
    std::vector<acrd_expert_layer_spec_t> layer_specs;
    std::vector<float> x_compact;
    std::vector<float> out_compact;
    // Prefill sub-chunk scratch (never overlaps with Decode)
    std::vector<uint32_t> pf_order;
    std::vector<detail::PrefillWeightedChunk> pf_chunks;
    std::vector<acrd_expert_eval_pair_t> pf_pairs;
    std::vector<float> pf_weights;
    std::vector<float> pf_accum_row;
};

namespace {
inline uint64_t steady_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

bool hello_supports_format(const acrd_expert_hello_t& hello, uint32_t fmt_id) {
    const uint32_t n = std::min<uint32_t>(hello.n_formats, ACRD_EXPERT_MAX_FORMATS);
    for (uint32_t i = 0; i < n; ++i) {
        if (hello.format_ids[i] == fmt_id) return true;
    }
    return false;
}

acrd_expert_client_t* connect_v4_client(
    const AcrdRemoteConfig& cfg,
    acrd_expert_hello_t& out_hello,
    char* err_buf,
    size_t err_cap) {
    acrd_expert_client_config_t ccfg{};
    acrd_expert_client_config_stamp_abi(&ccfg);
    ccfg.addr = cfg.addr.c_str();
    ccfg.peer_id = nullptr;
    ccfg.expected_responder_id = nullptr;
    if (!cfg.secret_bytes.empty()) {
        ccfg.secret = cfg.secret_bytes.data();
        ccfg.secret_len = cfg.secret_bytes.size();
        ccfg.secret_file_path = nullptr;
    } else {
        ccfg.secret = nullptr;
        ccfg.secret_len = 0u;
        ccfg.secret_file_path = cfg.secret_file_path.empty() ? nullptr : cfg.secret_file_path.c_str();
    }
    ccfg.wire_dtype = cfg.wire_dtype;
    ccfg.initiator_role = ACRD_ROLE_HOST;
    ccfg.reserved0 = 0u;
    ccfg.io_timeout_secs = cfg.io_timeout_secs;

    out_hello = acrd_expert_hello_t{};
    acrd_expert_hello_stamp_abi(&out_hello);
    return acrd_expert_client_connect(&ccfg, &out_hello, err_buf, err_cap);
}

AcrdRemoteConfig retain_config_for_reconnect(const AcrdRemoteConfig& cfg) {
    AcrdRemoteConfig out = cfg;
    const uint32_t max_att = std::min(cfg.reconnect_max_attempts, detail::kMaxReconnectMaxAttempts);
    out.reconnect_max_attempts = max_att;
    if (!out.reconnect_secret_file_path.empty() || !out.secret_file_path.empty() || max_att == 0u) {
        // File-backed (re-read on reconnect) or reconnect disabled: do not retain raw secret bytes.
        out.secret_bytes.clear();
    }
    return out;
}

acrd_expert_client_t* connect_for_reconnect(
    const AcrdRemoteConfig& cfg,
    acrd_expert_hello_t& out_hello,
    char* err_buf,
    size_t err_cap,
    bool& out_fatal_secret_err) {
    out_fatal_secret_err = false;
    if (!cfg.reconnect_secret_file_path.empty()) {
        std::vector<SecureSecretBytes> keys;
        std::string serr;
        const size_t n_workers = (cfg.secret_file_n_workers > 0u) ? cfg.secret_file_n_workers : 1u;
        if (!detail::parse_remote_secret_file(cfg.reconnect_secret_file_path, n_workers, keys, serr)) {
            if (err_buf != nullptr && err_cap > 0u) {
                std::snprintf(err_buf, err_cap, "%s", serr.c_str());
            }
            out_fatal_secret_err = true;
            return nullptr;
        }
        const size_t idx = (keys.size() == 1u) ? 0u : cfg.secret_file_line_idx;
        if (idx >= keys.size()) {
            if (err_buf != nullptr && err_cap > 0u) {
                std::snprintf(err_buf, err_cap, "secret file worker index %zu out of range (%zu)", idx, keys.size());
            }
            out_fatal_secret_err = true;
            return nullptr;
        }
        AcrdRemoteConfig tmp = cfg;
        tmp.secret_bytes = std::move(keys[idx]);
        tmp.secret_file_path.clear();
        keys.clear();
        acrd_expert_client_t* c = connect_v4_client(tmp, out_hello, err_buf, err_cap);
        tmp.secret_bytes.clear();
        return c;
    }
    return connect_v4_client(cfg, out_hello, err_buf, err_cap);
}

struct ClientGuard {
    acrd_expert_client_t* ptr = nullptr;
    ClientGuard() = default;
    explicit ClientGuard(acrd_expert_client_t* p) noexcept : ptr(p) {}
    ClientGuard(const ClientGuard&) = delete;
    ClientGuard& operator=(const ClientGuard&) = delete;
    ~ClientGuard() { reset(); }
    void reset(acrd_expert_client_t* p = nullptr) noexcept {
        if (ptr != nullptr) {
            acrd_expert_client_destroy(ptr);
        }
        ptr = p;
    }
    acrd_expert_client_t* release() noexcept {
        acrd_expert_client_t* p = ptr;
        ptr = nullptr;
        return p;
    }
};

int32_t assign_v4(
    acrd_expert_client_t* client,
    uint64_t plan_epoch,
    uint32_t n_layers,
    uint32_t n_experts,
    uint32_t n_embd,
    uint32_t ff_dim,
    uint32_t flags,
    const uint8_t* model_hash_32,
    const acrd_expert_layer_spec_t* layer_specs,
    size_t n_layer_specs,
    const acrd_expert_id_pair_t* assignments,
    size_t n_assignments,
    uint32_t* out_reused_count,
    uint8_t* out_missing_bitmap,
    size_t missing_bitmap_cap,
    char* err_buf,
    size_t err_cap,
    size_t* out_missing_bitmap_len = nullptr) {
    acrd_expert_assign_req_t req{};
    acrd_expert_assign_req_stamp_abi(&req);
    req.plan_epoch = plan_epoch;
    req.n_layers = n_layers;
    req.n_experts = n_experts;
    req.n_embd = n_embd;
    req.ff_dim = ff_dim;
    req.flags = flags;
    if ((flags & ACRD_ASSIGN_FLAG_HAS_MODEL_HASH) != 0u && model_hash_32 != nullptr) {
        req.has_model_hash = 1u;
        std::memcpy(req.model_hash, model_hash_32, 32u);
    } else {
        req.has_model_hash = 0u;
    }
    req.layer_specs = layer_specs;
    req.n_layer_specs = n_layer_specs;
    req.assignments = assignments;
    req.n_assignments = n_assignments;

    acrd_expert_assign_rsp_t rsp{};
    acrd_expert_assign_rsp_stamp_abi(&rsp);
    rsp.out_missing_bitmap = out_missing_bitmap;
    rsp.missing_bitmap_cap = missing_bitmap_cap;

    const int32_t rc = acrd_expert_client_assign(client, &req, &rsp, err_buf, err_cap);
    if (rc == 0) {
        if (out_reused_count != nullptr) {
            *out_reused_count = rsp.reused_count;
        }
        if (out_missing_bitmap_len != nullptr) {
            *out_missing_bitmap_len = rsp.out_missing_bitmap_len;
        }
    }
    return rc;
}

int32_t load_v4(
    acrd_expert_client_t* client,
    uint64_t plan_epoch,
    uint32_t flags,
    const acrd_expert_load_item_t* items,
    size_t n_items,
    char* err_buf,
    size_t err_cap) {
    acrd_expert_load_req_t req{};
    acrd_expert_load_req_stamp_abi(&req);
    req.plan_epoch = plan_epoch;
    req.items = items;
    req.n_items = n_items;
    req.flags = flags;
    req.reserved0 = 0u;

    acrd_expert_load_rsp_t rsp{};
    acrd_expert_load_rsp_stamp_abi(&rsp);
    return acrd_expert_client_load(client, &req, &rsp, err_buf, err_cap);
}

int32_t stream_expert_batches_v4(
    acrd_expert_client_t* client,
    uint64_t plan_epoch,
    const std::vector<std::pair<int32_t, int32_t>>& missing,
    const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<uint64_t>& layer_up_off,
    const std::vector<uint64_t>& layer_down_off,
    const std::function<bool(const int32_t*, const int32_t*, uint8_t* const*, size_t)>& read_blobs,
    std::mutex* read_mu,
    uint64_t& out_streamed_bytes,
    uint64_t& out_streamed_count,
    char* err_buf,
    size_t err_cap,
    bool& out_local_read_failed) {
    out_streamed_bytes = 0u;
    out_streamed_count = 0u;
    out_local_read_failed = false;
    if (missing.empty()) {
        return 0;
    }
    if (!read_blobs) {
        out_local_read_failed = true;
        if (err_buf != nullptr && err_cap > 0u) {
            std::snprintf(err_buf, err_cap, "no blob reload source available");
        }
        return -1;
    }

    std::vector<std::pair<int32_t, int32_t>> load_order = missing;
    std::sort(load_order.begin(), load_order.end());

    std::vector<uint8_t> staging;
    std::vector<int32_t> batch_layers;
    std::vector<int32_t> batch_experts;
    std::vector<uint8_t*> batch_ptrs;
    std::vector<acrd_expert_load_item_t> items;
    batch_layers.reserve(kMaxLoadBatchItems);
    batch_experts.reserve(kMaxLoadBatchItems);
    batch_ptrs.reserve(kMaxLoadBatchItems);
    items.reserve(kMaxLoadBatchItems);

    for (size_t idx = 0; idx < load_order.size();) {
        batch_layers.clear();
        batch_experts.clear();
        uint64_t batch_bytes = 0u;
        size_t count = 0u;
        while (idx + count < load_order.size() && count < kMaxLoadBatchItems) {
            const int32_t l = load_order[idx + count].first;
            const uint64_t bb = layer_blob_bytes[static_cast<size_t>(l)];
            if (count > 0 && batch_bytes + bb > kMaxLoadBatchBytes) break;
            batch_layers.push_back(l);
            batch_experts.push_back(load_order[idx + count].second);
            batch_bytes += bb;
            ++count;
        }
        if (staging.size() < static_cast<size_t>(batch_bytes)) {
            staging.resize(static_cast<size_t>(batch_bytes));
        }
        batch_ptrs.resize(count);
        size_t cursor = 0u;
        for (size_t m = 0; m < count; ++m) {
            batch_ptrs[m] = staging.data() + cursor;
            cursor += static_cast<size_t>(layer_blob_bytes[static_cast<size_t>(batch_layers[m])]);
        }

        bool read_ok = false;
        if (read_mu != nullptr) {
            std::lock_guard<std::mutex> lock(*read_mu);
            read_ok = read_blobs(batch_layers.data(), batch_experts.data(), batch_ptrs.data(), count);
        } else {
            read_ok = read_blobs(batch_layers.data(), batch_experts.data(), batch_ptrs.data(), count);
        }
        if (!read_ok) {
            out_local_read_failed = true;
            if (err_buf != nullptr && err_cap > 0u) {
                std::snprintf(err_buf, err_cap, "failed reading local expert bytes for reload");
            }
            return -1;
        }

        items.resize(count);
        for (size_t m = 0; m < count; ++m) {
            const int32_t l = batch_layers[m];
            const uint64_t uo = layer_up_off[static_cast<size_t>(l)];
            const uint64_t doff = layer_down_off[static_cast<size_t>(l)];
            const uint64_t bb = layer_blob_bytes[static_cast<size_t>(l)];
            const uint8_t* base = batch_ptrs[m];
            items[m] = acrd_expert_load_item_t{
                static_cast<uint16_t>(l),
                static_cast<uint16_t>(batch_experts[m]),
                base,
                static_cast<uint32_t>(uo),
                base + uo,
                static_cast<uint32_t>(doff - uo),
                base + doff,
                static_cast<uint32_t>(bb - doff),
                nullptr,
                0u,
            };
        }

        const bool is_final = (idx + count == load_order.size());
        if (err_buf != nullptr && err_cap > 0u) {
            std::memset(err_buf, 0, err_cap);
        }
        const int32_t rc = load_v4(
            client,
            plan_epoch,
            is_final ? ACRD_EXPERT_LOAD_FLAG_FINAL : 0u,
            items.data(),
            items.size(),
            err_buf,
            err_cap);
        if (rc != 0) {
            return rc;
        }
        out_streamed_bytes += batch_bytes;
        out_streamed_count += count;
        idx += count;
    }
    return 0;
}
} // namespace

AcrdRemoteExperts::AcrdRemoteExperts() = default;

AcrdRemoteExperts::~AcrdRemoteExperts() {
    close();
}

void AcrdRemoteExperts::drain_inflight() {
    if (!in_flight_ || client_ == nullptr) {
        in_flight_ = false;
        in_flight_active_tokens_ = 0;
        in_flight_layer_ = 0;
        in_flight_reconnects_used_ = 0u;
        return;
    }
    const uint16_t act_toks = in_flight_active_tokens_;
    in_flight_ = false;
    in_flight_active_tokens_ = 0;
    in_flight_layer_ = 0;
    in_flight_reconnects_used_ = 0u;
    if (n_embd_ <= 0 || act_toks == 0) return;
    std::vector<float> discard(static_cast<size_t>(act_toks) * static_cast<size_t>(n_embd_), 0.0f);
    char err_buf[256] = {};
    (void) acrd_expert_client_eval_finish(
        client_, discard.data(), act_toks, nullptr, nullptr, err_buf, sizeof(err_buf));
}

void AcrdRemoteExperts::close() {
    drain_inflight();
    if (client_ != nullptr) {
        acrd_expert_client_destroy(client_);
        client_ = nullptr;
    }
    cfg_.secret_bytes.clear();
    cfg_.secret_file_path.clear();
    cfg_.reconnect_secret_file_path.clear();
    cfg_.secret_file_line_idx = 0u;
    cfg_.secret_file_n_workers = 0u;
    reload_blobs_ = nullptr;
    reload_mu_ = nullptr;
    residency_.clear();
    layers_present_.clear();
    local_ram_src_ = nullptr;
    model_hash_.fill(0u);
    layer_blob_bytes_.clear();
    layer_up_off_.clear();
    layer_down_off_.clear();
    assigned_list_.clear();
    owns_mask_.clear();
    tok_to_active_.clear();
    active_tok_orig_.clear();
    pair_out_slots_.clear();
    pair_act_toks_.clear();
    weighted_anchor_slots_.clear();
    weighted_rel_weights_.clear();
    scratch_.reset();
    active_out_rows_ = 0;
    in_flight_active_tokens_ = 0;
    in_flight_layer_ = 0;
    in_flight_reconnects_used_ = 0u;
    inflight_start_ns_ = 0;
    eval_weights_ = nullptr;
    worker_threads_ = 0;
    worker_max_ram_bytes_ = 0;
    worker_capabilities_ = 0;
    worker_max_batch_tokens_ = 0;
    first_layer_ = 0;
    end_layer_ = 0;
    n_layers_ = 0;
    n_experts_ = 0;
    n_embd_ = 0;
    ff_dim_ = 0;
    degraded_ = false;
}

acrd_expert_client_t* AcrdRemoteExperts::connect_and_validate_hello(
    uint32_t min_batch_tokens,
    acrd_expert_hello_t& out_hello,
    bool& out_fatal,
    std::string& err) const {
    out_fatal = false;
    char err_buf[512] = {};
    bool fatal_secret = false;
    ClientGuard guard(connect_for_reconnect(cfg_, out_hello, err_buf, sizeof(err_buf), fatal_secret));
    if (guard.ptr == nullptr) {
        out_fatal = fatal_secret;
        err = (fatal_secret ? "secret reload failed: " : "connect failed: ") +
              (err_buf[0] != '\0' ? std::string(err_buf) : std::string("unknown error"));
        return nullptr;
    }
    if ((out_hello.capabilities & ACRD_CAP_EXPERT_FABRIC) == 0u) {
        out_fatal = true;
        err = "worker does not advertise ACRD_CAP_EXPERT_FABRIC";
        return nullptr;
    }
    if (out_hello.n_formats > ACRD_EXPERT_MAX_FORMATS) {
        out_fatal = true;
        err = "worker reported invalid n_formats=" + std::to_string(out_hello.n_formats);
        return nullptr;
    }
    if ((out_hello.max_batch_tokens > 0u && out_hello.max_batch_tokens < min_batch_tokens) ||
        (out_hello.max_batch_tokens == 0u && min_batch_tokens > detail::kMaxRemotePrefillChunk)) {
        out_fatal = true;
        err = "worker max_batch_tokens=" + std::to_string(out_hello.max_batch_tokens) +
              " below required " + std::to_string(min_batch_tokens);
        return nullptr;
    }
    if (scratch_ != nullptr && scratch_->layer_specs.size() == static_cast<size_t>(n_layers_)) {
        for (int32_t l = 0; l < n_layers_; ++l) {
            if (layers_present_.size() == static_cast<size_t>(n_layers_) &&
                layers_present_[static_cast<size_t>(l)] == 0u) {
                continue;
            }
            const auto& sp = scratch_->layer_specs[static_cast<size_t>(l)];
            if (!hello_supports_format(out_hello, sp.gate_format_id) ||
                !hello_supports_format(out_hello, sp.up_format_id) ||
                !hello_supports_format(out_hello, sp.down_format_id)) {
                out_fatal = true;
                err = "worker no longer supports required format IDs for layer " + std::to_string(l);
                return nullptr;
            }
        }
    }
    return guard.release();
}

bool AcrdRemoteExperts::reconnect_and_resync(
    uint32_t min_batch_tokens,
    bool allow_missing_reload,
    uint32_t& attempts_used,
    std::string& err) {
    in_flight_ = false;
    in_flight_active_tokens_ = 0;
    in_flight_layer_ = 0;
    in_flight_reconnects_used_ = 0u;
    if (client_ != nullptr) {
        acrd_expert_client_destroy(client_);
        client_ = nullptr;
    }

    const uint32_t max_attempts = std::min(cfg_.reconnect_max_attempts, detail::kMaxReconnectMaxAttempts);
    if (max_attempts == 0u) {
        err = "reconnect disabled";
        return false;
    }
    if (attempts_used >= max_attempts) {
        err = "reconnect attempt budget exhausted (" + std::to_string(max_attempts) + ")";
        ++stats_.reconnects_failed;
        return false;
    }
    if (scratch_ == nullptr || scratch_->layer_specs.size() != static_cast<size_t>(n_layers_) ||
        assigned_list_.empty() || cfg_.addr.empty()) {
        err = "reconnect unavailable: missing cached remote tier metadata";
        ++stats_.reconnects_failed;
        return false;
    }

    std::vector<acrd_expert_id_pair_t> wire_assign;
    wire_assign.reserve(assigned_list_.size());
    for (const auto& pr : assigned_list_) {
        wire_assign.push_back(acrd_expert_id_pair_t{
            static_cast<uint16_t>(pr.first),
            static_cast<uint16_t>(pr.second),
        });
    }

    std::string last_err;
    while (attempts_used < max_attempts) {
        const uint32_t attempt_idx = attempts_used;
        ++attempts_used;
        std::this_thread::sleep_for(std::chrono::milliseconds(detail::reconnect_backoff_ms(attempt_idx)));

        acrd_expert_hello_t hello{};
        bool fatal = false;
        std::string cerr;
        ClientGuard guard(connect_and_validate_hello(min_batch_tokens, hello, fatal, cerr));
        if (guard.ptr == nullptr) {
            last_err = cerr;
            if (fatal) {
                err = "reconnect failed closed: " + cerr;
                ++stats_.reconnects_failed;
                return false;
            }
            std::fprintf(stderr, "acrd_remote(%s): reconnect attempt %u/%u failed: %s\n",
                         cfg_.addr.c_str(), attempt_idx + 1u, max_attempts, cerr.c_str());
            continue;
        }

        const uint64_t next_epoch = plan_epoch_ + 1ull;
        std::vector<std::pair<int32_t, int32_t>> missing_list;
        uint32_t reused_experts = 0u;
        char err_buf[512] = {};
        bool transport_retry = false;

        if (wire_assign.size() <= static_cast<size_t>(kMaxAssignPerFrame)) {
            const size_t bitmap_bytes = (wire_assign.size() + 7u) / 8u;
            std::vector<uint8_t> missing_bitmap(bitmap_bytes, 0xFFu);
            uint32_t already_loaded = 0u;
            size_t actual_bm_len = bitmap_bytes;
            const uint32_t assign_flags =
                ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
            const int32_t rc = assign_v4(
                guard.ptr,
                next_epoch,
                static_cast<uint32_t>(n_layers_),
                static_cast<uint32_t>(n_experts_),
                static_cast<uint32_t>(n_embd_),
                static_cast<uint32_t>(ff_dim_),
                assign_flags,
                model_hash_.data(),
                scratch_->layer_specs.data(),
                scratch_->layer_specs.size(),
                wire_assign.data(),
                wire_assign.size(),
                &already_loaded,
                missing_bitmap.data(),
                missing_bitmap.size(),
                err_buf,
                sizeof(err_buf),
                &actual_bm_len);
            if (rc == kErrTransport) {
                last_err = err_buf[0] != '\0' ? std::string(err_buf) : ("assign rc=" + std::to_string(rc));
                std::fprintf(stderr, "acrd_remote(%s): reconnect attempt %u/%u assign dropped: %s\n",
                             cfg_.addr.c_str(), attempt_idx + 1u, max_attempts, last_err.c_str());
                continue;
            }
            if (rc != 0) {
                err = "reconnect ExpertAssign(KEEP_EXISTING) failed: " +
                      (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc)));
                ++stats_.reconnects_failed;
                return false;
            }
            std::string ferr;
            if (!detail::filter_missing_assignments(
                    assigned_list_,
                    missing_bitmap.data(),
                    actual_bm_len,
                    already_loaded,
                    missing_list,
                    reused_experts,
                    ferr)) {
                err = "reconnect " + ferr;
                ++stats_.reconnects_failed;
                return false;
            }
        } else {
            for (size_t off = 0; off < wire_assign.size(); off += static_cast<size_t>(kMaxAssignPerFrame)) {
                const size_t cnt = std::min<size_t>(static_cast<size_t>(kMaxAssignPerFrame), wire_assign.size() - off);
                const bool is_first = (off == 0u);
                std::memset(err_buf, 0, sizeof(err_buf));
                const int32_t rc = assign_v4(
                    guard.ptr,
                    next_epoch,
                    static_cast<uint32_t>(n_layers_),
                    static_cast<uint32_t>(n_experts_),
                    static_cast<uint32_t>(n_embd_),
                    static_cast<uint32_t>(ff_dim_),
                    is_first ? (ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH) : 0u,
                    is_first ? model_hash_.data() : nullptr,
                    is_first ? scratch_->layer_specs.data() : nullptr,
                    is_first ? scratch_->layer_specs.size() : 0u,
                    wire_assign.data() + off,
                    cnt,
                    nullptr,
                    nullptr,
                    0u,
                    err_buf,
                    sizeof(err_buf));
                if (rc == kErrTransport) {
                    last_err = err_buf[0] != '\0' ? std::string(err_buf) : ("assign rc=" + std::to_string(rc));
                    transport_retry = true;
                    break;
                }
                if (rc != 0) {
                    err = "reconnect ExpertAssign failed: " +
                          (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc)));
                    ++stats_.reconnects_failed;
                    return false;
                }
            }
            if (transport_retry) {
                std::fprintf(stderr, "acrd_remote(%s): reconnect attempt %u/%u assign dropped: %s\n",
                             cfg_.addr.c_str(), attempt_idx + 1u, max_attempts, last_err.c_str());
                continue;
            }
            missing_list = assigned_list_;
            reused_experts = 0u;
        }

        uint64_t streamed_bytes = 0u;
        uint64_t streamed_count = 0u;
        if (!missing_list.empty()) {
            if (!allow_missing_reload || cfg_.skip_load || !reload_blobs_) {
                err = "reconnect requires reloading " + std::to_string(missing_list.size()) +
                      " missing expert(s), but missing-expert reload is disabled on this path";
                ++stats_.reconnects_failed;
                return false;
            }
            bool local_read_failed = false;
            const int32_t lrc = stream_expert_batches_v4(
                guard.ptr,
                next_epoch,
                missing_list,
                layer_blob_bytes_,
                layer_up_off_,
                layer_down_off_,
                reload_blobs_,
                reload_mu_,
                streamed_bytes,
                streamed_count,
                err_buf,
                sizeof(err_buf),
                local_read_failed);
            if (lrc == kErrTransport && !local_read_failed) {
                last_err = err_buf[0] != '\0' ? std::string(err_buf) : ("load rc=" + std::to_string(lrc));
                std::fprintf(stderr, "acrd_remote(%s): reconnect attempt %u/%u load dropped: %s\n",
                             cfg_.addr.c_str(), attempt_idx + 1u, max_attempts, last_err.c_str());
                continue;
            }
            if (lrc != 0 || local_read_failed) {
                err = "reconnect ExpertLoad failed: " +
                      (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(lrc)));
                ++stats_.reconnects_failed;
                return false;
            }
        }

        client_ = guard.release();
        plan_epoch_ = next_epoch;
        worker_threads_ = hello.cpu_threads;
        worker_max_ram_bytes_ = hello.max_ram_bytes;
        worker_capabilities_ = hello.capabilities;
        worker_max_batch_tokens_ = hello.max_batch_tokens;
        ++stats_.reconnects_ok;
        std::fprintf(stderr,
                     "acrd_remote(%s): reconnected epoch=%llu reused=%u/%zu streamed=%llu attempt=%u/%u\n",
                     cfg_.addr.c_str(),
                     static_cast<unsigned long long>(plan_epoch_),
                     reused_experts,
                     assigned_list_.size(),
                     static_cast<unsigned long long>(streamed_count),
                     attempt_idx + 1u,
                     max_attempts);
        return true;
    }

    err = "reconnect exhausted after " + std::to_string(max_attempts) + " attempt(s): " + last_err;
    ++stats_.reconnects_failed;
    return false;
}

bool AcrdRemoteExperts::supports_weighted_reduce() const {
    return active();
}

bool AcrdRemoteExperts::supports_remote_prefill() const {
    return active() && cfg_.remote_prefill;
}

uint32_t AcrdRemoteExperts::remote_prefill_chunk_max() const {
    if (!supports_remote_prefill()) return 0u;
    return detail::clamp_remote_prefill_chunk(cfg_.prefill_chunk, worker_max_batch_tokens_);
}

bool AcrdRemoteExperts::connect_probe(
    const AcrdRemoteConfig& cfg,
    int32_t first_layer,
    int32_t end_layer,
    int32_t n_layers,
    int32_t n_experts,
    int32_t n_embd,
    int32_t ff_dim,
    ProbedWorker& out_probe,
    std::string& err) {
    close();
    out_probe = ProbedWorker{};
    stats_ = AcrdRemoteStats{};
    last_logged_dispatched_ = 0;

    if (cfg.addr.empty()) {
        err = "AcrdRemoteExperts::connect_probe: remote address is empty";
        return false;
    }
    if (n_layers <= 0 || n_layers > 65535 || n_experts <= 0 || n_experts > 65535 ||
        n_embd <= 0 || ff_dim <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        err = "AcrdRemoteExperts::connect_probe: invalid model geometry or layer range";
        return false;
    }

    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.size() != static_cast<size_t>(n_layers)) {
        err = "AcrdRemoteExperts::connect_probe: requires a native GGUF expert layout";
        return false;
    }

    // 1. Connect and negotiate ExpertHello over authenticated ACRD TCP session.
    acrd_expert_hello_t hello{};
    char err_buf[512] = {};
    client_ = connect_v4_client(cfg, hello, err_buf, sizeof(err_buf));
    if (client_ == nullptr) {
        err = "AcrdRemoteExperts: connect to " + cfg.addr + " failed: " +
              (err_buf[0] != '\0' ? std::string(err_buf) : std::string("unknown error"));
        return false;
    }
    if ((hello.capabilities & ACRD_CAP_EXPERT_FABRIC) == 0) {
        err = "AcrdRemoteExperts: worker " + cfg.addr + " does not advertise ACRD_CAP_EXPERT_FABRIC";
        close();
        return false;
    }
    if (hello.max_ram_bytes == 0) {
        err = "AcrdRemoteExperts: worker " + cfg.addr + " reported max_ram_bytes=0";
        close();
        return false;
    }
    cfg_ = retain_config_for_reconnect(cfg);
    worker_threads_ = hello.cpu_threads;
    worker_max_ram_bytes_ = hello.max_ram_bytes;
    worker_capabilities_ = hello.capabilities;
    worker_max_batch_tokens_ = hello.max_batch_tokens;

    uint64_t budget_bytes = hello.max_ram_bytes;
    if (cfg.max_gib == 0.0) {
        budget_bytes = 0;
    } else if (cfg.max_gib > 0.0) {
        const double cap_d = cfg.max_gib * 1073741824.0;
        if (cap_d < static_cast<double>(budget_bytes)) {
            budget_bytes = static_cast<uint64_t>(cap_d);
        }
    }

    // 2. Build per-layer specs and verify worker format ID support.
    out_probe.budget_bytes = budget_bytes;
    out_probe.layer_specs.resize(static_cast<size_t>(n_layers));
    out_probe.layer_blob_bytes.assign(static_cast<size_t>(n_layers), 0);
    out_probe.layer_padded_bytes.assign(static_cast<size_t>(n_layers), 0);
    out_probe.layer_up_off.assign(static_cast<size_t>(n_layers), 0);
    out_probe.layer_down_off.assign(static_cast<size_t>(n_layers), 0);
    out_probe.layer_supported.assign(static_cast<size_t>(n_layers), 0);
    int32_t unsupported_in_stage = 0;

    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& fm = lay.fmt[static_cast<size_t>(l)];
        const uint64_t blob_b = lay.blob_bytes(l);
        PreparedOpen::LayerSpec sp{};
        sp.gate_format_id = static_cast<uint32_t>(std::max(0, fm.gu_type));
        sp.up_format_id   = static_cast<uint32_t>(std::max(0, fm.gu_type));
        sp.down_format_id = static_cast<uint32_t>(std::max(0, fm.d_type));
        sp.flags          = ACRD_EXPERT_ACT_SWIGLU;
        out_probe.layer_specs[static_cast<size_t>(l)]    = sp;
        out_probe.layer_up_off[static_cast<size_t>(l)]   = static_cast<uint64_t>(fm.up_off);
        out_probe.layer_down_off[static_cast<size_t>(l)] = static_cast<uint64_t>(fm.down_off);

        const bool types_ok =
            fm.gu_type >= 0 && fm.d_type >= 0 &&
            hello_supports_format(hello, static_cast<uint32_t>(fm.gu_type)) &&
            hello_supports_format(hello, static_cast<uint32_t>(fm.d_type));
        const bool layout_ok =
            fm.tail_off == 0 && fm.had_block == 0 &&
            fm.n_embd == n_embd && fm.n_ff == ff_dim &&
            fm.up_off > 0 && fm.down_off > fm.up_off && blob_b > fm.down_off;

        if (types_ok && layout_ok) {
            const uint64_t gate_len = static_cast<uint64_t>(fm.up_off);
            const uint64_t up_len   = static_cast<uint64_t>(fm.down_off - fm.up_off);
            const uint64_t down_len = blob_b - static_cast<uint64_t>(fm.down_off);
            if (gate_len <= std::numeric_limits<uint32_t>::max() &&
                up_len   <= std::numeric_limits<uint32_t>::max() &&
                down_len <= std::numeric_limits<uint32_t>::max()) {
                out_probe.layer_blob_bytes[static_cast<size_t>(l)]   = blob_b;
                out_probe.layer_padded_bytes[static_cast<size_t>(l)] =
                    detail::round_up_64(gate_len) + detail::round_up_64(up_len) + detail::round_up_64(down_len);
                out_probe.layer_supported[static_cast<size_t>(l)]    = 1u;
            }
        }
        if (l >= first_layer && l < end_layer && out_probe.layer_supported[static_cast<size_t>(l)] == 0) {
            ++unsupported_in_stage;
        }
    }
    if (unsupported_in_stage > 0) {
        std::fprintf(stderr,
                     "acrd_remote(%s): note: %d stage layer(s) use quant types not supported by worker "
                     "(n_formats=%u); those layers stay local\n",
                     cfg.addr.c_str(), unsupported_in_stage,
                     static_cast<unsigned>(hello.n_formats));
    }
    return true;
}

bool AcrdRemoteExperts::prepare_open_probed(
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
    std::array<uint8_t, 32>* shared_model_hash,
    const detail::RemoteDensePolicy* dense_policy) {
    out_plan = PreparedOpen{};
    if (client_ == nullptr) {
        err = "AcrdRemoteExperts::prepare_open_probed: client is not connected";
        return false;
    }
    if (n_layers <= 0 || n_layers > 65535 || n_experts <= 0 || n_experts > 65535 ||
        n_embd <= 0 || ff_dim <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        err = "AcrdRemoteExperts::prepare_open_probed: invalid model geometry or layer range";
        close();
        return false;
    }
    const size_t total_cells = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (host_res.size() != total_cells || claimed.size() != total_cells) {
        err = "AcrdRemoteExperts::prepare_open_probed: residency/claimed table size mismatch";
        close();
        return false;
    }
    if (probe.layer_specs.size() != static_cast<size_t>(n_layers) ||
        probe.layer_blob_bytes.size() != static_cast<size_t>(n_layers) ||
        probe.layer_padded_bytes.size() != static_cast<size_t>(n_layers) ||
        probe.layer_up_off.size() != static_cast<size_t>(n_layers) ||
        probe.layer_down_off.size() != static_cast<size_t>(n_layers) ||
        probe.layer_supported.size() != static_cast<size_t>(n_layers)) {
        err = "AcrdRemoteExperts::prepare_open_probed: invalid ProbedWorker tables";
        close();
        return false;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.size() != static_cast<size_t>(n_layers)) {
        err = "AcrdRemoteExperts::prepare_open_probed: requires a native GGUF expert layout";
        close();
        return false;
    }

    // 3. Snapshot local polite RAM residency and pick remote experts up to budget_bytes.
    std::vector<uint8_t> local_ram(total_cells, 0);
    if (file_src.complement_ready()) {
        for (int32_t l = first_layer; l < end_layer; ++l) {
            const size_t base = static_cast<size_t>(l) * static_cast<size_t>(n_experts);
            for (int32_t e = 0; e < n_experts; ++e) {
                if (file_src.has_resident(l, e)) {
                    local_ram[base + static_cast<size_t>(e)] = 1u;
                }
            }
        }
    }

    RemoteSelectionResult sel{};
    if (!detail::select_remote_experts(
            n_layers, n_experts, first_layer, end_layer,
            probe.layer_blob_bytes, probe.layer_padded_bytes, probe.layer_supported,
            ranked, host_res, local_ram, claimed,
            probe.budget_bytes, cfg_.warm_split, sel, err, dense_policy)) {
        close();
        return false;
    }

    if (sel.selected.empty()) {
        std::fprintf(stderr,
                     "acrd_remote(%s): 0 experts selected (cold_tail=%llu, worker_max=%.2f GiB, mode=%s); "
                     "remote tier inactive (0 RTT)\n",
                     cfg_.addr.c_str(),
                     static_cast<unsigned long long>(sel.cold_total),
                     static_cast<double>(probe.budget_bytes) / 1073741824.0,
                     cfg_.warm_split ? "warm_split" : "cold_tail");
        close();
        return true;
    }

    // 4. Compute (or reuse) deterministic 32-byte model identity hash before claiming experts.
    std::array<uint8_t, 32> model_hash{};
    if (shared_model_hash != nullptr && !detail::is_all_zero_hash(shared_model_hash->data())) {
        model_hash = *shared_model_hash;
    } else {
        std::vector<detail::LayerHashSpec> hash_specs(static_cast<size_t>(n_layers));
        for (int32_t l = 0; l < n_layers; ++l) {
            const auto& sp = probe.layer_specs[static_cast<size_t>(l)];
            hash_specs[static_cast<size_t>(l)] = detail::LayerHashSpec{
                sp.gate_format_id,
                sp.up_format_id,
                sp.down_format_id,
                lay.blob_bytes(l),
            };
        }
        if (!detail::compute_model_hash_from_shards(
                static_cast<uint32_t>(n_layers),
                static_cast<uint32_t>(n_experts),
                static_cast<uint32_t>(n_embd),
                static_cast<uint32_t>(ff_dim),
                hash_specs,
                model_shards,
                model_hash,
                err)) {
            close();
            return false;
        }
        if (shared_model_hash != nullptr) {
            *shared_model_hash = model_hash;
        }
    }

    // Immediately mark selected experts as claimed so subsequent Phase A workers stay strictly disjoint.
    for (const auto& pr : sel.selected) {
        const size_t idx = static_cast<size_t>(pr.first) * static_cast<size_t>(n_experts) +
                           static_cast<size_t>(pr.second);
        claimed[idx] = 1u;
    }

    out_plan.active           = true;
    out_plan.first_layer      = first_layer;
    out_plan.end_layer        = end_layer;
    out_plan.n_layers         = n_layers;
    out_plan.n_experts        = n_experts;
    out_plan.n_embd           = n_embd;
    out_plan.ff_dim           = ff_dim;
    out_plan.budget_bytes     = probe.budget_bytes;
    out_plan.model_hash       = model_hash;
    out_plan.layer_specs      = probe.layer_specs;
    out_plan.layer_blob_bytes = probe.layer_blob_bytes;
    out_plan.layer_up_off     = probe.layer_up_off;
    out_plan.layer_down_off   = probe.layer_down_off;
    out_plan.local_ram        = std::move(local_ram);
    out_plan.selection        = std::move(sel);
    return true;
}

bool AcrdRemoteExperts::prepare_open(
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
    std::array<uint8_t, 32>* shared_model_hash,
    const detail::RemoteDensePolicy* dense_policy) {
    close();
    out_plan = PreparedOpen{};
    if (cfg.addr.empty()) {
        err = "AcrdRemoteExperts::prepare_open: remote address is empty";
        return false;
    }
    if (n_layers <= 0 || n_layers > 65535 || n_experts <= 0 || n_experts > 65535 ||
        n_embd <= 0 || ff_dim <= 0 || first_layer < 0 || first_layer >= end_layer || end_layer > n_layers) {
        err = "AcrdRemoteExperts::prepare_open: invalid model geometry or layer range";
        return false;
    }
    const size_t total_cells = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (host_res.size() != total_cells || claimed.size() != total_cells) {
        err = "AcrdRemoteExperts::prepare_open: residency/claimed table size mismatch";
        return false;
    }
    ProbedWorker probe{};
    if (!connect_probe(cfg, first_layer, end_layer, n_layers, n_experts, n_embd, ff_dim, probe, err)) {
        return false;
    }
    return prepare_open_probed(
        probe, first_layer, end_layer, n_layers, n_experts, n_embd, ff_dim,
        model_shards, ranked, host_res, file_src, claimed, out_plan, err,
        shared_model_hash, dense_policy);
}

bool AcrdRemoteExperts::finish_open(
    strata::core::FileExpertSource& file_src,
    const PreparedOpen& plan,
    std::mutex* copy_mu,
    std::string& err) {
    if (!plan.active) {
        close();
        return true;
    }
    if (client_ == nullptr) {
        err = "AcrdRemoteExperts::finish_open: client is not connected";
        return false;
    }
    const int32_t first_layer = plan.first_layer;
    const int32_t end_layer   = plan.end_layer;
    const int32_t n_layers    = plan.n_layers;
    const int32_t n_experts   = plan.n_experts;
    const int32_t n_embd      = plan.n_embd;
    const int32_t ff_dim      = plan.ff_dim;
    const size_t total_cells  = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    if (n_layers <= 0 || n_experts <= 0 || n_embd <= 0 || ff_dim <= 0 ||
        first_layer < 0 || first_layer >= end_layer || end_layer > n_layers ||
        plan.selection.selected.empty() ||
        plan.layer_specs.size() != static_cast<size_t>(n_layers) ||
        plan.layer_blob_bytes.size() != static_cast<size_t>(n_layers) ||
        plan.layer_up_off.size() != static_cast<size_t>(n_layers) ||
        plan.layer_down_off.size() != static_cast<size_t>(n_layers) ||
        plan.local_ram.size() != total_cells) {
        err = "AcrdRemoteExperts::finish_open: invalid PreparedOpen plan";
        close();
        return false;
    }

    std::vector<acrd_expert_layer_spec_t> layer_specs(static_cast<size_t>(n_layers));
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& sp = plan.layer_specs[static_cast<size_t>(l)];
        layer_specs[static_cast<size_t>(l)] = acrd_expert_layer_spec_t{
            sp.gate_format_id,
            sp.up_format_id,
            sp.down_format_id,
            sp.flags,
        };
    }

    const RemoteSelectionResult& sel = plan.selection;
    char err_buf[512] = {};

    plan_epoch_ = 1ull;
    std::vector<acrd_expert_id_pair_t> wire_assign;
    wire_assign.reserve(sel.selected.size());
    for (const auto& pr : sel.selected) {
        wire_assign.push_back(acrd_expert_id_pair_t{
            static_cast<uint16_t>(pr.first),
            static_cast<uint16_t>(pr.second),
        });
    }

    const auto load_t0 = std::chrono::steady_clock::now();
    std::vector<std::pair<int32_t, int32_t>> load_order;
    uint32_t reused_experts = 0u;

    if (wire_assign.size() <= static_cast<size_t>(kMaxAssignPerFrame)) {
        const size_t bitmap_bytes = (wire_assign.size() + 7u) / 8u;
        std::vector<uint8_t> missing_bitmap(bitmap_bytes, 0xFFu);
        uint32_t already_loaded = 0u;
        const uint32_t assign_flags =
            ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
        std::memset(err_buf, 0, sizeof(err_buf));
        const int32_t rc = assign_v4(
            client_,
            plan_epoch_,
            static_cast<uint32_t>(n_layers),
            static_cast<uint32_t>(n_experts),
            static_cast<uint32_t>(n_embd),
            static_cast<uint32_t>(ff_dim),
            assign_flags,
            plan.model_hash.data(),
            layer_specs.data(),
            layer_specs.size(),
            wire_assign.data(),
            wire_assign.size(),
            &already_loaded,
            missing_bitmap.empty() ? nullptr : missing_bitmap.data(),
            missing_bitmap.size(),
            err_buf,
            sizeof(err_buf));
        if (rc != 0) {
            err = "AcrdRemoteExperts: ExpertAssign(KEEP_EXISTING) failed on " + cfg_.addr + ": " +
                  (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc)));
            close();
            return false;
        }
        if (!detail::filter_missing_assignments(
                sel.selected,
                missing_bitmap.empty() ? nullptr : missing_bitmap.data(),
                missing_bitmap.size(),
                already_loaded,
                load_order,
                reused_experts,
                err)) {
            err = "AcrdRemoteExperts: " + err;
            close();
            return false;
        }
    } else {
        for (size_t off = 0; off < wire_assign.size(); off += static_cast<size_t>(kMaxAssignPerFrame)) {
            const size_t cnt = std::min<size_t>(static_cast<size_t>(kMaxAssignPerFrame), wire_assign.size() - off);
            const bool is_first = (off == 0);
            std::memset(err_buf, 0, sizeof(err_buf));
            const int32_t rc = assign_v4(
                client_,
                plan_epoch_,
                static_cast<uint32_t>(n_layers),
                static_cast<uint32_t>(n_experts),
                static_cast<uint32_t>(n_embd),
                static_cast<uint32_t>(ff_dim),
                is_first ? (ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH) : 0u,
                is_first ? plan.model_hash.data() : nullptr,
                is_first ? layer_specs.data() : nullptr,
                is_first ? layer_specs.size() : 0u,
                wire_assign.data() + off,
                cnt,
                nullptr,
                nullptr,
                0u,
                err_buf,
                sizeof(err_buf));
            if (rc != 0) {
                err = "AcrdRemoteExperts: ExpertAssign failed on " + cfg_.addr + ": " +
                      (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc)));
                close();
                return false;
            }
        }
        load_order = sel.selected;
    }

    // 5. Stream ONLY missing raw GGUF expert weights in sequential (layer, expert) order, <= 16 MiB batches.
    uint64_t streamed_bytes = 0;
    uint64_t streamed_count = 0;
    uint64_t missing_total_bytes = 0;
    for (const auto& pr : load_order) {
        missing_total_bytes += plan.layer_blob_bytes[static_cast<size_t>(pr.first)];
    }

    if (cfg_.skip_load) {
        std::fprintf(stderr,
                     "acrd_remote(%s): assigned %zu experts (%.2f GiB, cold %llu/%llu, reused=%u/%zu); skipping weight stream "
                     "(STRATA_REMOTE_EXPERTS_SKIP_LOAD=1)\n",
                     cfg_.addr.c_str(), sel.selected.size(),
                     static_cast<double>(sel.raw_bytes) / 1073741824.0,
                     static_cast<unsigned long long>(sel.cold_assigned),
                     static_cast<unsigned long long>(sel.cold_total),
                     reused_experts, sel.selected.size());
    } else if (!load_order.empty()) {
        std::sort(load_order.begin(), load_order.end());

        std::vector<uint8_t> staging;
        std::vector<int32_t> batch_layers;
        std::vector<int32_t> batch_experts;
        std::vector<uint8_t*> batch_ptrs;
        std::vector<acrd_expert_load_item_t> items;
        batch_layers.reserve(kMaxLoadBatchItems);
        batch_experts.reserve(kMaxLoadBatchItems);
        batch_ptrs.reserve(kMaxLoadBatchItems);
        items.reserve(kMaxLoadBatchItems);

        uint64_t next_log_bytes = 2ull << 30;
        for (size_t idx = 0; idx < load_order.size();) {
            batch_layers.clear();
            batch_experts.clear();
            uint64_t batch_bytes = 0;
            size_t count = 0;
            while (idx + count < load_order.size() && count < kMaxLoadBatchItems) {
                const int32_t l = load_order[idx + count].first;
                const uint64_t bb = plan.layer_blob_bytes[static_cast<size_t>(l)];
                if (count > 0 && batch_bytes + bb > kMaxLoadBatchBytes) break;
                batch_layers.push_back(l);
                batch_experts.push_back(load_order[idx + count].second);
                batch_bytes += bb;
                ++count;
            }

            if (staging.size() < static_cast<size_t>(batch_bytes)) {
                staging.resize(static_cast<size_t>(batch_bytes));
            }
            batch_ptrs.resize(count);
            size_t cursor = 0;
            for (size_t m = 0; m < count; ++m) {
                batch_ptrs[m] = staging.data() + cursor;
                cursor += static_cast<size_t>(plan.layer_blob_bytes[static_cast<size_t>(batch_layers[m])]);
            }

            bool copy_ok = false;
            if (copy_mu != nullptr) {
                std::lock_guard<std::mutex> lock(*copy_mu);
                copy_ok = file_src.copy_blobs(batch_layers.data(), batch_experts.data(), batch_ptrs.data(), count);
            } else {
                copy_ok = file_src.copy_blobs(batch_layers.data(), batch_experts.data(), batch_ptrs.data(), count);
            }
            if (!copy_ok) {
                err = "AcrdRemoteExperts: failed reading local expert bytes for streaming to " + cfg_.addr;
                close();
                return false;
            }

            items.resize(count);
            for (size_t m = 0; m < count; ++m) {
                const int32_t l = batch_layers[m];
                const uint64_t uo = plan.layer_up_off[static_cast<size_t>(l)];
                const uint64_t doff = plan.layer_down_off[static_cast<size_t>(l)];
                const uint64_t bb = plan.layer_blob_bytes[static_cast<size_t>(l)];
                const uint8_t* base = batch_ptrs[m];
                acrd_expert_load_item_t it{};
                it.layer_id  = static_cast<uint16_t>(l);
                it.expert_id = static_cast<uint16_t>(batch_experts[m]);
                it.gate_ptr  = base;
                it.gate_len  = static_cast<uint32_t>(uo);
                it.up_ptr    = base + uo;
                it.up_len    = static_cast<uint32_t>(doff - uo);
                it.down_ptr  = base + doff;
                it.down_len  = static_cast<uint32_t>(bb - doff);
                it.extra_ptr = nullptr;
                it.extra_len = 0u;
                items[m] = it;
            }

            const bool is_final = (idx + count == load_order.size());
            std::memset(err_buf, 0, sizeof(err_buf));
            const int32_t rc = load_v4(
                client_,
                plan_epoch_,
                is_final ? ACRD_EXPERT_LOAD_FLAG_FINAL : 0u,
                items.data(),
                items.size(),
                err_buf,
                sizeof(err_buf));
            if (rc != 0) {
                err = "AcrdRemoteExperts: ExpertLoad failed on " + cfg_.addr + ": " +
                      (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc)));
                close();
                return false;
            }

            streamed_bytes += batch_bytes;
            streamed_count += count;
            idx += count;
            if (streamed_bytes >= next_log_bytes && idx < load_order.size()) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
                const double mbps = sec > 1e-6 ? (static_cast<double>(streamed_bytes) / (1048576.0 * sec)) : 0.0;
                std::fprintf(stderr, "acrd_remote(%s): streamed %zu/%zu delta experts (%.2f/%.2f GiB, %.1f MiB/s)\n",
                             cfg_.addr.c_str(), idx, load_order.size(),
                             static_cast<double>(streamed_bytes) / 1073741824.0,
                             static_cast<double>(missing_total_bytes) / 1073741824.0,
                             mbps);
                next_log_bytes += 2ull << 30;
            }
        }
    }
    const double load_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();

    // 6. Commit O(1) lock-free residency bitmap and preallocate hot-path buffers.
    first_layer_ = first_layer;
    end_layer_   = end_layer;
    n_layers_    = n_layers;
    n_experts_   = n_experts;
    n_embd_      = n_embd;
    ff_dim_      = ff_dim;
    degraded_    = false;
    model_hash_  = plan.model_hash;
    layer_blob_bytes_ = plan.layer_blob_bytes;
    layer_up_off_     = plan.layer_up_off;
    layer_down_off_   = plan.layer_down_off;
    assigned_list_    = sel.selected;

    residency_.assign(total_cells, detail::kRemoteResNone);
    layers_present_.assign(static_cast<size_t>(n_layers), 0u);
    local_ram_src_ = &file_src;
    reload_blobs_ = [&file_src](
                        const int32_t* layers, const int32_t* experts, uint8_t* const* dst_ptrs,
                        size_t n) -> bool {
        return file_src.copy_blobs(layers, experts, dst_ptrs, n);
    };
    for (const auto& pr : sel.selected) {
        const size_t idx = static_cast<size_t>(pr.first) * static_cast<size_t>(n_experts) +
                           static_cast<size_t>(pr.second);
        residency_[idx] = (plan.local_ram[idx] != 0u) ? detail::kRemoteResWarmSplit : detail::kRemoteResColdTail;
        layers_present_[static_cast<size_t>(pr.first)] = 1u;
    }

    owns_mask_.assign(static_cast<size_t>(kMaxEvalPairs), 0u);
    tok_to_active_.assign(static_cast<size_t>(kMaxEvalTokens), -1);
    active_tok_orig_.reserve(static_cast<size_t>(kMaxEvalTokens));
    pair_out_slots_.reserve(static_cast<size_t>(kMaxEvalPairs));
    pair_act_toks_.reserve(static_cast<size_t>(kMaxEvalPairs));
    weighted_anchor_slots_.reserve(static_cast<size_t>(kMaxEvalTokens));
    weighted_rel_weights_.reserve(static_cast<size_t>(kMaxEvalPairs));
    scratch_ = std::make_unique<EvalScratch>();
    scratch_->pairs.reserve(static_cast<size_t>(kMaxEvalPairs));
    scratch_->x_compact.reserve(static_cast<size_t>(kMaxEvalTokens) * static_cast<size_t>(n_embd));
    scratch_->out_compact.reserve(static_cast<size_t>(kMaxEvalTokens) * static_cast<size_t>(n_embd));
    scratch_->layer_specs = std::move(layer_specs);

    uint64_t assigned_layers = 0;
    for (uint8_t present : layers_present_) {
        if (present != 0u) ++assigned_layers;
    }

    stats_.assigned_experts   = sel.selected.size();
    stats_.assigned_layers    = assigned_layers;
    stats_.assigned_raw_bytes = sel.raw_bytes;
    stats_.reused_experts     = reused_experts;
    stats_.streamed_experts   = streamed_count;
    stats_.loaded_bytes       = streamed_bytes;
    stats_.load_seconds       = load_secs;

    const double mbps = (!cfg_.skip_load && streamed_bytes > 0 && load_secs > 1e-6)
                            ? (static_cast<double>(streamed_bytes) / (1048576.0 * load_secs))
                            : 0.0;
    std::fprintf(stderr,
                 "acrd_remote(%s): ready mode=%s quant=%s threads=%u assigned=%llu experts layers=%llu (%.2f GiB / cap %.2f GiB, "
                 "cold_tail=%llu/%llu) reused=%llu/%llu streamed=%llu (%.2f GiB in %.2fs, %.1f MiB/s)\n",
                 cfg_.addr.c_str(),
                 cfg_.warm_split ? "warm_split" : "cold_tail",
                 detail::remote_wire_dtype_name(cfg_.wire_dtype),
                 worker_threads_,
                 static_cast<unsigned long long>(stats_.assigned_experts),
                 static_cast<unsigned long long>(stats_.assigned_layers),
                 static_cast<double>(stats_.assigned_raw_bytes) / 1073741824.0,
                 static_cast<double>(plan.budget_bytes) / 1073741824.0,
                 static_cast<unsigned long long>(sel.cold_assigned),
                 static_cast<unsigned long long>(sel.cold_total),
                 static_cast<unsigned long long>(stats_.reused_experts),
                 static_cast<unsigned long long>(stats_.assigned_experts),
                 static_cast<unsigned long long>(stats_.streamed_experts),
                 static_cast<double>(streamed_bytes) / 1073741824.0,
                 load_secs,
                 mbps);
    return true;
}

bool AcrdRemoteExperts::open(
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
    std::string& err) {
    PreparedOpen plan{};
    if (!prepare_open(cfg, first_layer, end_layer, n_layers, n_experts, n_embd, ff_dim,
                      model_shards, ranked, host_res, file_src, claimed, plan, err)) {
        return false;
    }
    if (!plan.active) {
        return true;
    }
    if (!finish_open(file_src, plan, nullptr, err)) {
        for (const auto& pr : plan.selection.selected) {
            const size_t idx = static_cast<size_t>(pr.first) * static_cast<size_t>(n_experts) +
                               static_cast<size_t>(pr.second);
            claimed[idx] = 0u;
        }
        return false;
    }
    return true;
}

bool AcrdRemoteExperts::holds(int64_t layer, int32_t expert) const {
    if (degraded_ || layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_experts_) return false;
    const uint8_t state = residency_[static_cast<size_t>(layer) * static_cast<size_t>(n_experts_) +
                                     static_cast<size_t>(expert)];
    const bool in_local_ram = (state == detail::kRemoteResColdTail && local_ram_src_ != nullptr)
                                  ? local_ram_src_->has_resident(layer, expert)
                                  : false;
    return detail::remote_tier_holds_expert(state, in_local_ram);
}

bool AcrdRemoteExperts::owns(int64_t index) const {
    if (index < 0 || static_cast<size_t>(index) >= owns_mask_.size()) return false;
    return owns_mask_[static_cast<size_t>(index)] != 0u;
}

bool AcrdRemoteExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                              int64_t k, const int32_t* kind, const int32_t* primary_res,
                              std::string& err) {
    if (in_flight_) {
        std::fprintf(stderr, "acrd_remote(%s): WARNING: draining unfinished previous remote eval before layer %lld\n",
                     cfg_.addr.c_str(), static_cast<long long>(layer));
        drain_inflight();
    }
    if (client_ == nullptr || scratch_ == nullptr || x == nullptr || ids == nullptr) {
        err = "AcrdRemoteExperts::begin: uninitialized client or null input";
        return false;
    }
    if (layer < 0 || layer >= n_layers_ || n_tok < 1 || n_tok > kMaxEvalTokens ||
        k < 1 || n_tok * k > kMaxEvalPairs) {
        err = "AcrdRemoteExperts::begin: invalid layer, token count, or routing width";
        return false;
    }

    const int64_t n = n_tok * k;
    active_out_rows_ = static_cast<size_t>(n);
    scratch_->pairs.clear();
    pair_act_toks_.clear();

    if (degraded_ || layers_present_[static_cast<size_t>(layer)] == 0u) {
        std::memset(owns_mask_.data(), 0, static_cast<size_t>(n));
        active_tok_orig_.clear();
        pair_out_slots_.clear();
        ++stats_.layers_skipped;
        return true;
    }

    detail::RemoteYieldCounts yields{};
    const size_t n_pairs = detail::plan_remote_eval_batch(
        layer,
        n_experts_,
        ids,
        n_tok,
        k,
        kind,
        primary_res,
        residency_,
        [this](int64_t l, int32_t e) -> bool {
            return local_ram_src_ != nullptr && local_ram_src_->has_resident(l, e);
        },
        owns_mask_,
        tok_to_active_,
        active_tok_orig_,
        pair_out_slots_,
        [this](uint16_t act_idx, uint16_t expert_id) {
            scratch_->pairs.push_back(acrd_expert_eval_pair_t{act_idx, expert_id});
            pair_act_toks_.push_back(act_idx);
        },
        yields);
    stats_.yielded_vram      += yields.vram;
    stats_.yielded_pcie      += yields.pcie;
    stats_.yielded_local_ram += yields.ram;

    // 0 misses owned by this remote tier -> 0 RTT (never touches network).
    if (n_pairs == 0) {
        ++stats_.layers_skipped;
        return true;
    }

    // Unified weighted-reduce Decode/Speculative path (ACRD C-ABI v4).
    const size_t n_act = active_tok_orig_.size();
    if (eval_weights_ != nullptr) {
        if (!detail::build_weighted_decode_anchors(
                n_act,
                pair_act_toks_.data(),
                pair_out_slots_.data(),
                scratch_->pairs.size(),
                eval_weights_,
                static_cast<size_t>(n),
                weighted_anchor_slots_,
                weighted_rel_weights_)) {
            err = "AcrdRemoteExperts::begin: invalid or non-finite router weights on layer " +
                  std::to_string(layer);
            return false;
        }
    } else if (scratch_->pairs.size() == n_act) {
        // Single-expert-per-token uncombined call (e.g. unit/loopback test): exact weight = 1.0f.
        weighted_anchor_slots_.assign(n_act, UINT32_MAX);
        weighted_rel_weights_.assign(n_act, 1.0f);
        for (size_t p = 0; p < n_act; ++p) {
            const size_t a = static_cast<size_t>(pair_act_toks_[p]);
            if (a >= n_act || weighted_anchor_slots_[a] != UINT32_MAX) {
                err = "AcrdRemoteExperts::begin: router weights required for multi-expert weighted-reduce eval";
                return false;
            }
            weighted_anchor_slots_[a] = pair_out_slots_[p];
        }
    } else {
        err = "AcrdRemoteExperts::begin: router weights required for multi-expert weighted-reduce eval";
        return false;
    }

    // Record only non-anchor owned slots that need zeroing in finish() (anchor slots are
    // completely overwritten by memcpy, so zeroing them first is redundant).
    non_anchor_zero_slots_.clear();
    for (size_t p = 0; p < pair_out_slots_.size(); ++p) {
        const uint32_t slot = pair_out_slots_[p];
        const size_t a = static_cast<size_t>(pair_act_toks_[p]);
        if (a >= n_act || weighted_anchor_slots_[a] != slot) {
            non_anchor_zero_slots_.push_back(slot);
        }
    }

    const size_t row_floats = static_cast<size_t>(n_embd_);
    scratch_->x_compact.resize(n_act * row_floats);
    for (size_t a = 0; a < n_act; ++a) {
        const float* src_row = x + static_cast<size_t>(active_tok_orig_[a]) * row_floats;
        std::memcpy(scratch_->x_compact.data() + a * row_floats, src_row, row_floats * sizeof(float));
    }

    acrd_expert_eval_req_t req{};
    acrd_expert_eval_req_stamp_abi(&req);
    req.plan_epoch = plan_epoch_;
    req.layer_id = static_cast<uint32_t>(layer);
    req.n_embd = static_cast<uint32_t>(n_embd_);
    req.n_active_tokens = static_cast<uint16_t>(n_act);
    req.n_pairs = static_cast<uint16_t>(scratch_->pairs.size());
    req.wire_dtype = cfg_.wire_dtype;
    req.eval_flags = 0u;
    req.reserved0 = 0u;
    req.pairs = scratch_->pairs.data();
    req.weights_f32 = weighted_rel_weights_.data();
    req.x_f32 = scratch_->x_compact.data();

    uint32_t attempts_used = 0u;
    const bool allow_reload = !cfg_.skip_load && static_cast<bool>(reload_blobs_);
    char err_buf[512] = {};
    for (;;) {
        req.plan_epoch = plan_epoch_;
        std::memset(err_buf, 0, sizeof(err_buf));
        inflight_start_ns_ = steady_now_ns();
        const int32_t rc = acrd_expert_client_eval_begin(client_, &req, err_buf, sizeof(err_buf));
        if (rc == 0) {
            break;
        }
        if (rc != kErrTransport) {
            err = "AcrdRemoteExperts::begin failed on " + cfg_.addr + " (layer " + std::to_string(layer) + "): " +
                  (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc)));
            return false;
        }
        const std::string prev_err = err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc));
        std::string rerr;
        if (!reconnect_and_resync(static_cast<uint32_t>(n_act), allow_reload, attempts_used, rerr)) {
            err = "AcrdRemoteExperts::begin failed on " + cfg_.addr + " (layer " + std::to_string(layer) + "): " +
                  prev_err + "; " + rerr;
            return false;
        }
    }

    in_flight_ = true;
    in_flight_active_tokens_ = static_cast<uint16_t>(n_act);
    in_flight_layer_ = layer;
    in_flight_reconnects_used_ = attempts_used;
    ++stats_.layers_dispatched;
    ++stats_.weighted_dispatches;
    stats_.total_pairs += scratch_->pairs.size();
    stats_.total_active_tokens += n_act;
    return true;
}

bool AcrdRemoteExperts::finish(float* out, std::string& err) {
    if (!in_flight_) return true;
    const uint16_t act_toks = in_flight_active_tokens_;
    const int64_t layer = in_flight_layer_;
    uint32_t attempts_used = in_flight_reconnects_used_;
    in_flight_ = false;
    in_flight_active_tokens_ = 0;
    in_flight_layer_ = 0;
    in_flight_reconnects_used_ = 0u;
    if (client_ == nullptr || scratch_ == nullptr || out == nullptr) {
        err = "AcrdRemoteExperts::finish: null client or output buffer";
        return false;
    }
    const size_t row_floats = static_cast<size_t>(n_embd_);
    scratch_->out_compact.resize(static_cast<size_t>(act_toks) * row_floats);
    uint32_t remote_compute_us = 0;
    uint32_t client_wall_us = 0;
    char err_buf[512] = {};
    const auto w0 = std::chrono::steady_clock::now();
    int32_t rc = acrd_expert_client_eval_finish(
        client_,
        scratch_->out_compact.data(),
        act_toks,
        &remote_compute_us,
        &client_wall_us,
        err_buf,
        sizeof(err_buf));
    const bool allow_reload = !cfg_.skip_load && static_cast<bool>(reload_blobs_);
    while (rc == kErrTransport) {
        const std::string prev_err = err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc));
        std::string rerr;
        if (!reconnect_and_resync(static_cast<uint32_t>(act_toks), allow_reload, attempts_used, rerr)) {
            err = "AcrdRemoteExperts::finish failed on " + cfg_.addr + ": " + prev_err + "; " + rerr;
            return false;
        }
        acrd_expert_eval_req_t req{};
        acrd_expert_eval_req_stamp_abi(&req);
        req.plan_epoch = plan_epoch_;
        req.layer_id = static_cast<uint32_t>(layer);
        req.n_embd = static_cast<uint32_t>(n_embd_);
        req.n_active_tokens = act_toks;
        req.n_pairs = static_cast<uint16_t>(scratch_->pairs.size());
        req.wire_dtype = cfg_.wire_dtype;
        req.eval_flags = 0u;
        req.reserved0 = 0u;
        req.pairs = scratch_->pairs.data();
        req.weights_f32 = weighted_rel_weights_.data();
        req.x_f32 = scratch_->x_compact.data();

        std::memset(err_buf, 0, sizeof(err_buf));
        rc = acrd_expert_client_eval_begin(client_, &req, err_buf, sizeof(err_buf));
        if (rc == 0) {
            remote_compute_us = 0u;
            client_wall_us = 0u;
            std::memset(err_buf, 0, sizeof(err_buf));
            rc = acrd_expert_client_eval_finish(
                client_,
                scratch_->out_compact.data(),
                act_toks,
                &remote_compute_us,
                &client_wall_us,
                err_buf,
                sizeof(err_buf));
        }
    }
    const auto w1 = std::chrono::steady_clock::now();
    const uint64_t wait_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(w1 - w0).count());
    const uint64_t now_ns = steady_now_ns();
    const uint64_t wall_us = (client_wall_us > 0u)
        ? static_cast<uint64_t>(client_wall_us)
        : ((now_ns >= inflight_start_ns_) ? ((now_ns - inflight_start_ns_) / 1000ull) : wait_us);
    if (rc != 0) {
        err = "AcrdRemoteExperts::finish failed on " + cfg_.addr + ": " +
              (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc)));
        return false;
    }
    // Zero only non-anchor owned slots (and zero-weight token slots); every active anchor slot
    // below is overwritten in full by memcpy, avoiding redundant memset on the decode hot path.
    for (uint32_t slot : non_anchor_zero_slots_) {
        if (static_cast<size_t>(slot) < active_out_rows_) {
            std::memset(out + static_cast<size_t>(slot) * row_floats, 0, row_floats * sizeof(float));
        }
    }
    for (size_t a = 0; a < static_cast<size_t>(act_toks); ++a) {
        const uint32_t slot = weighted_anchor_slots_[a];
        if (slot == UINT32_MAX) {
            continue;
        }
        if (static_cast<size_t>(slot) >= active_out_rows_) {
            err = "AcrdRemoteExperts::finish: anchor slot out of bounds";
            return false;
        }
        std::memcpy(
            out + static_cast<size_t>(slot) * row_floats,
            scratch_->out_compact.data() + a * row_floats,
            row_floats * sizeof(float));
    }
    stats_.remote_compute_us += remote_compute_us;
    stats_.wall_us           += wall_us;
    stats_.host_wait_us      += wait_us;
    return true;
}

bool AcrdRemoteExperts::eval_prefill_weighted(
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
    if (n_active == 0u || n_pairs == 0u) {
        if (n_active > 0u && out_active_sums != nullptr && n_embd_ > 0) {
            std::memset(out_active_sums, 0, static_cast<size_t>(n_active) * static_cast<size_t>(n_embd_) * sizeof(float));
        }
        return true;
    }
    if (!supports_remote_prefill() || client_ == nullptr || scratch_ == nullptr) {
        err = "AcrdRemoteExperts::eval_prefill_weighted: remote prefill not active or unsupported by worker";
        return false;
    }
    if (in_flight_) {
        err = "AcrdRemoteExperts::eval_prefill_weighted: refusing prefill eval while decode RPC is in flight";
        return false;
    }
    if (layer < 0 || layer >= n_layers_ || n_embd_ <= 0 ||
        x_active == nullptr || pairs_act_tok == nullptr || pairs_expert == nullptr ||
        pairs_weight == nullptr || out_active_sums == nullptr) {
        err = "AcrdRemoteExperts::eval_prefill_weighted: invalid layer or null buffer";
        return false;
    }

    const uint32_t max_tok = remote_prefill_chunk_max();
    if (max_tok == 0u) {
        err = "AcrdRemoteExperts::eval_prefill_weighted: worker max_batch_tokens is 0";
        return false;
    }

    if (!detail::plan_prefill_weighted_chunks(
            n_active,
            pairs_act_tok,
            pairs_weight,
            n_pairs,
            max_tok,
            detail::kMaxRemotePrefillPairs,
            scratch_->pf_order,
            scratch_->pf_chunks,
            err)) {
        return false;
    }

    const size_t row_floats = static_cast<size_t>(n_embd_);
    uint32_t covered_end = 0u;

    uint64_t total_rpcs = 0u;
    uint64_t total_compute_us = 0u;
    uint64_t total_wall_us = 0u;
    uint32_t attempts_used = 0u;
    const size_t n_chunks = scratch_->pf_chunks.size();

    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const detail::PrefillWeightedChunk& ch = scratch_->pf_chunks[ci];
        // Zero only uncovered gap rows before this chunk; `!ch.accumulate` chunks overwrite every
        // float in `[ch.tok_begin, ch.tok_end)` directly via `eval_finish`, skipping full-buffer memset.
        if (ch.tok_begin > covered_end) {
            std::memset(
                out_active_sums + static_cast<size_t>(covered_end) * row_floats,
                0,
                static_cast<size_t>(ch.tok_begin - covered_end) * row_floats * sizeof(float));
        }
        if (ch.tok_end > covered_end) {
            covered_end = ch.tok_end;
        }
        const uint32_t sub_n_act = ch.tok_end - ch.tok_begin;
        const size_t sub_n_pairs = ch.pair_end - ch.pair_begin;
        scratch_->pf_pairs.resize(sub_n_pairs);
        scratch_->pf_weights.resize(sub_n_pairs);
        for (size_t q = 0; q < sub_n_pairs; ++q) {
            const uint32_t orig_p = scratch_->pf_order[ch.pair_begin + q];
            scratch_->pf_pairs[q] = acrd_expert_eval_pair_t{
                static_cast<uint16_t>(static_cast<uint32_t>(pairs_act_tok[orig_p]) - ch.tok_begin),
                pairs_expert[orig_p],
            };
            scratch_->pf_weights[q] = pairs_weight[orig_p];
        }

        const float* x_slice = x_active + static_cast<size_t>(ch.tok_begin) * row_floats;
        float* dst_slice = nullptr;
        if (ch.accumulate) {
            scratch_->pf_accum_row.resize(static_cast<size_t>(sub_n_act) * row_floats);
            dst_slice = scratch_->pf_accum_row.data();
        } else {
            dst_slice = out_active_sums + static_cast<size_t>(ch.tok_begin) * row_floats;
        }

        acrd_expert_eval_req_t req{};
        acrd_expert_eval_req_stamp_abi(&req);
        req.plan_epoch = plan_epoch_;
        req.layer_id = static_cast<uint32_t>(layer);
        req.n_embd = static_cast<uint32_t>(n_embd_);
        req.n_active_tokens = static_cast<uint16_t>(sub_n_act);
        req.n_pairs = static_cast<uint16_t>(sub_n_pairs);
        req.wire_dtype = cfg_.wire_dtype;
        req.eval_flags = 0u;
        req.reserved0 = 0u;
        req.pairs = scratch_->pf_pairs.data();
        req.weights_f32 = scratch_->pf_weights.data();
        req.x_f32 = x_slice;

        uint32_t max_rem_tok = sub_n_act;
        for (size_t cj = ci + 1u; cj < n_chunks; ++cj) {
            max_rem_tok = std::max(max_rem_tok, scratch_->pf_chunks[cj].tok_end - scratch_->pf_chunks[cj].tok_begin);
        }

        char err_buf[512] = {};
        uint32_t comp_us = 0u;
        uint32_t c_wall_us = 0u;
        uint64_t wall_us = 0u;
        for (;;) {
            req.plan_epoch = plan_epoch_;
            std::memset(err_buf, 0, sizeof(err_buf));
            const auto t0 = std::chrono::steady_clock::now();
            const int32_t brc = acrd_expert_client_eval_begin(client_, &req, err_buf, sizeof(err_buf));
            int32_t frc = brc;
            const char* stage = "eval_begin";
            if (brc == 0) {
                stage = "eval_finish";
                comp_us = 0u;
                c_wall_us = 0u;
                std::memset(err_buf, 0, sizeof(err_buf));
                frc = acrd_expert_client_eval_finish(
                    client_,
                    dst_slice,
                    static_cast<uint16_t>(sub_n_act),
                    &comp_us,
                    &c_wall_us,
                    err_buf,
                    sizeof(err_buf));
            }
            wall_us = (c_wall_us > 0u)
                ? static_cast<uint64_t>(c_wall_us)
                : static_cast<uint64_t>(
                      std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now() - t0).count());
            if (frc == 0) {
                break;
            }
            const std::string prev_err = err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(frc));
            if (frc != kErrTransport) {
                err = std::string("AcrdRemoteExperts::eval_prefill_weighted: ") + stage + " failed on " + cfg_.addr +
                      " (layer " + std::to_string(layer) + "): " + prev_err;
                return false;
            }
            // Prefill may run concurrently with the main thread reading non-thread-safe FileExpertSource;
            // pass allow_missing_reload = false so 0-missing transient drops recover while worker restarts fail closed.
            std::string rerr;
            if (!reconnect_and_resync(max_rem_tok, /*allow_missing_reload=*/false, attempts_used, rerr)) {
                err = std::string("AcrdRemoteExperts::eval_prefill_weighted: ") + stage + " failed on " + cfg_.addr +
                      " (layer " + std::to_string(layer) + "): " + prev_err + "; " + rerr;
                return false;
            }
        }
        if (ch.accumulate) {
            float* acc_dst = out_active_sums + static_cast<size_t>(ch.tok_begin) * row_floats;
            const size_t n_f = static_cast<size_t>(sub_n_act) * row_floats;
            for (size_t i = 0; i < n_f; ++i) {
                acc_dst[i] += dst_slice[i];
            }
        }
        ++total_rpcs;
        total_compute_us += comp_us;
        total_wall_us += wall_us;
    }
    if (covered_end < n_active) {
        std::memset(
            out_active_sums + static_cast<size_t>(covered_end) * row_floats,
            0,
            static_cast<size_t>(n_active - covered_end) * row_floats * sizeof(float));
    }

    if (out_rpcs) *out_rpcs += total_rpcs;
    if (out_compute_us) *out_compute_us += total_compute_us;
    if (out_wall_us) *out_wall_us += total_wall_us;
    return true;
}

void AcrdRemoteExperts::log_stats(const char* tag) {
    if (stats_.layers_dispatched == 0 || stats_.layers_dispatched == last_logged_dispatched_) {
        return;
    }
    last_logged_dispatched_ = stats_.layers_dispatched;
    const double avg_pairs = static_cast<double>(stats_.total_pairs) / static_cast<double>(stats_.layers_dispatched);
    const double avg_comp_ms = (static_cast<double>(stats_.remote_compute_us) / 1000.0) /
                               static_cast<double>(stats_.layers_dispatched);
    const double avg_wall_ms = (static_cast<double>(stats_.wall_us) / 1000.0) /
                               static_cast<double>(stats_.layers_dispatched);
    const double avg_wait_ms = (static_cast<double>(stats_.host_wait_us) / 1000.0) /
                               static_cast<double>(stats_.layers_dispatched);
    std::fprintf(stderr,
                 "acrd_remote(%s) [%s]: dispatched=%llu skipped=%llu pairs=%llu (%.2f/layer) "
                 "yielded(vram=%llu pcie=%llu ram=%llu) "
                 "remote_compute=%.1fms (%.3fms/l) wall=%.1fms (%.3fms/l) exposed_wait=%.1fms (%.3fms/l)\n",
                 cfg_.addr.c_str(),
                 tag ? tag : "stats",
                 static_cast<unsigned long long>(stats_.layers_dispatched),
                 static_cast<unsigned long long>(stats_.layers_skipped),
                 static_cast<unsigned long long>(stats_.total_pairs),
                 avg_pairs,
                 static_cast<unsigned long long>(stats_.yielded_vram),
                 static_cast<unsigned long long>(stats_.yielded_pcie),
                 static_cast<unsigned long long>(stats_.yielded_local_ram),
                 static_cast<double>(stats_.remote_compute_us) / 1000.0, avg_comp_ms,
                 static_cast<double>(stats_.wall_us) / 1000.0, avg_wall_ms,
                 static_cast<double>(stats_.host_wait_us) / 1000.0, avg_wait_ms);
}

bool AcrdRemoteExperts::open_synthetic(
    const AcrdRemoteConfig& cfg,
    int32_t n_layers,
    int32_t n_experts,
    int32_t n_embd,
    int32_t ff_dim,
    const std::array<uint8_t, 32>& model_hash,
    const std::vector<SyntheticLayerSpec>& layer_specs_in,
    const std::vector<std::pair<int32_t, int32_t>>& initial_assign,
    const std::function<bool(int32_t layer, int32_t expert, uint8_t* dst)>& read_blob,
    std::string& err) {
    close();
    stats_ = AcrdRemoteStats{};
    last_logged_dispatched_ = 0;

    if (cfg.addr.empty() || n_layers <= 0 || n_experts <= 0 || n_embd <= 0 || ff_dim <= 0 ||
        layer_specs_in.size() != static_cast<size_t>(n_layers) || initial_assign.empty() ||
        initial_assign.size() > static_cast<size_t>(kMaxAssignPerFrame) || !read_blob) {
        err = "AcrdRemoteExperts::open_synthetic: invalid arguments";
        return false;
    }

    acrd_expert_hello_t hello{};
    char err_buf[512] = {};
    client_ = connect_v4_client(cfg, hello, err_buf, sizeof(err_buf));
    if (client_ == nullptr) {
        err = "AcrdRemoteExperts::open_synthetic: connect failed: " +
              (err_buf[0] != '\0' ? std::string(err_buf) : std::string("unknown error"));
        return false;
    }
    cfg_ = retain_config_for_reconnect(cfg);
    worker_threads_ = hello.cpu_threads;
    worker_max_ram_bytes_ = hello.max_ram_bytes;
    worker_capabilities_ = hello.capabilities;
    worker_max_batch_tokens_ = hello.max_batch_tokens;

    std::vector<acrd_expert_layer_spec_t> wire_specs(static_cast<size_t>(n_layers));
    std::vector<uint64_t> blob_b(static_cast<size_t>(n_layers), 0ull);
    std::vector<uint64_t> up_o(static_cast<size_t>(n_layers), 0ull);
    std::vector<uint64_t> down_o(static_cast<size_t>(n_layers), 0ull);
    for (int32_t l = 0; l < n_layers; ++l) {
        const auto& s = layer_specs_in[static_cast<size_t>(l)];
        wire_specs[static_cast<size_t>(l)] = acrd_expert_layer_spec_t{
            s.gate_ggml_type, s.up_ggml_type, s.down_ggml_type, ACRD_EXPERT_ACT_SWIGLU};
        blob_b[static_cast<size_t>(l)] = s.blob_bytes;
        up_o[static_cast<size_t>(l)]   = s.up_off;
        down_o[static_cast<size_t>(l)] = s.down_off;
    }

    std::vector<acrd_expert_id_pair_t> wire_assign;
    wire_assign.reserve(initial_assign.size());
    uint64_t raw_bytes = 0;
    for (const auto& pr : initial_assign) {
        if (pr.first < 0 || pr.first >= n_layers || pr.second < 0 || pr.second >= n_experts) {
            err = "AcrdRemoteExperts::open_synthetic: assignment out of range";
            close();
            return false;
        }
        wire_assign.push_back(acrd_expert_id_pair_t{
            static_cast<uint16_t>(pr.first), static_cast<uint16_t>(pr.second)});
        raw_bytes += blob_b[static_cast<size_t>(pr.first)];
    }

    plan_epoch_ = 1ull;
    const size_t bitmap_bytes = (wire_assign.size() + 7u) / 8u;
    std::vector<uint8_t> missing_bitmap(bitmap_bytes, 0xFFu);
    uint32_t already_loaded = 0u;
    const uint32_t assign_flags =
        ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
    std::memset(err_buf, 0, sizeof(err_buf));
    const int32_t rc = assign_v4(
        client_,
        plan_epoch_,
        static_cast<uint32_t>(n_layers),
        static_cast<uint32_t>(n_experts),
        static_cast<uint32_t>(n_embd),
        static_cast<uint32_t>(ff_dim),
        assign_flags,
        model_hash.data(),
        wire_specs.data(),
        wire_specs.size(),
        wire_assign.data(),
        wire_assign.size(),
        &already_loaded,
        missing_bitmap.empty() ? nullptr : missing_bitmap.data(),
        missing_bitmap.size(),
        err_buf,
        sizeof(err_buf));
    if (rc != 0) {
        err = "AcrdRemoteExperts::open_synthetic: assign failed: " +
              (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(rc)));
        close();
        return false;
    }

    std::vector<std::pair<int32_t, int32_t>> missing;
    uint32_t reused = 0u;
    if (!detail::filter_missing_assignments(
            initial_assign,
            missing_bitmap.empty() ? nullptr : missing_bitmap.data(),
            missing_bitmap.size(),
            already_loaded,
            missing,
            reused,
            err)) {
        close();
        return false;
    }

    uint64_t streamed_bytes = 0;
    if (!cfg.skip_load && !missing.empty()) {
        std::vector<uint8_t> staging;
        std::vector<acrd_expert_load_item_t> items;
        for (size_t idx = 0; idx < missing.size();) {
            uint64_t batch_bytes = 0;
            size_t count = 0;
            while (idx + count < missing.size() && count < kMaxLoadBatchItems) {
                const uint64_t bb = blob_b[static_cast<size_t>(missing[idx + count].first)];
                if (count > 0 && batch_bytes + bb > kMaxLoadBatchBytes) break;
                batch_bytes += bb;
                ++count;
            }
            if (staging.size() < static_cast<size_t>(batch_bytes)) {
                staging.resize(static_cast<size_t>(batch_bytes));
            }
            items.resize(count);
            size_t cursor = 0;
            for (size_t m = 0; m < count; ++m) {
                const int32_t l = missing[idx + m].first;
                const int32_t e = missing[idx + m].second;
                const uint64_t bb = blob_b[static_cast<size_t>(l)];
                uint8_t* dst = staging.data() + cursor;
                cursor += static_cast<size_t>(bb);
                if (!read_blob(l, e, dst)) {
                    err = "AcrdRemoteExperts::open_synthetic: read_blob failed";
                    close();
                    return false;
                }
                const uint64_t uo = up_o[static_cast<size_t>(l)];
                const uint64_t doff = down_o[static_cast<size_t>(l)];
                items[m] = acrd_expert_load_item_t{
                    static_cast<uint16_t>(l),
                    static_cast<uint16_t>(e),
                    dst,
                    static_cast<uint32_t>(uo),
                    dst + uo,
                    static_cast<uint32_t>(doff - uo),
                    dst + doff,
                    static_cast<uint32_t>(bb - doff),
                    nullptr,
                    0u,
                };
            }
            const bool is_final = (idx + count == missing.size());
            std::memset(err_buf, 0, sizeof(err_buf));
            const int32_t lrc = load_v4(
                client_, plan_epoch_, is_final ? ACRD_EXPERT_LOAD_FLAG_FINAL : 0u,
                items.data(), items.size(), err_buf, sizeof(err_buf));
            if (lrc != 0) {
                err = "AcrdRemoteExperts::open_synthetic: load failed: " +
                      (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(lrc)));
                close();
                return false;
            }
            streamed_bytes += batch_bytes;
            idx += count;
        }
    }

    first_layer_ = 0;
    end_layer_   = n_layers;
    n_layers_    = n_layers;
    n_experts_   = n_experts;
    n_embd_      = n_embd;
    ff_dim_      = ff_dim;
    degraded_    = false;
    model_hash_  = model_hash;
    layer_blob_bytes_ = std::move(blob_b);
    layer_up_off_     = std::move(up_o);
    layer_down_off_   = std::move(down_o);
    assigned_list_    = initial_assign;

    const size_t total_cells = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    residency_.assign(total_cells, detail::kRemoteResNone);
    layers_present_.assign(static_cast<size_t>(n_layers), 0u);
    local_ram_src_ = nullptr;
    reload_blobs_ = [read_blob](
                        const int32_t* layers, const int32_t* experts, uint8_t* const* dst_ptrs,
                        size_t n) -> bool {
        for (size_t i = 0; i < n; ++i) {
            if (!read_blob(layers[i], experts[i], dst_ptrs[i])) return false;
        }
        return true;
    };
    for (const auto& pr : assigned_list_) {
        const size_t idx = static_cast<size_t>(pr.first) * static_cast<size_t>(n_experts) +
                           static_cast<size_t>(pr.second);
        residency_[idx] = detail::kRemoteResColdTail;
        layers_present_[static_cast<size_t>(pr.first)] = 1u;
    }

    owns_mask_.assign(static_cast<size_t>(kMaxEvalPairs), 0u);
    tok_to_active_.assign(static_cast<size_t>(kMaxEvalTokens), -1);
    active_tok_orig_.reserve(static_cast<size_t>(kMaxEvalTokens));
    pair_out_slots_.reserve(static_cast<size_t>(kMaxEvalPairs));
    pair_act_toks_.reserve(static_cast<size_t>(kMaxEvalPairs));
    weighted_anchor_slots_.reserve(static_cast<size_t>(kMaxEvalTokens));
    weighted_rel_weights_.reserve(static_cast<size_t>(kMaxEvalPairs));
    scratch_ = std::make_unique<EvalScratch>();
    scratch_->pairs.reserve(static_cast<size_t>(kMaxEvalPairs));
    scratch_->x_compact.reserve(static_cast<size_t>(kMaxEvalTokens) * static_cast<size_t>(n_embd));
    scratch_->out_compact.reserve(static_cast<size_t>(kMaxEvalTokens) * static_cast<size_t>(n_embd));
    scratch_->layer_specs = std::move(wire_specs);

    uint64_t synth_layers = 0;
    for (uint8_t present : layers_present_) {
        if (present != 0u) ++synth_layers;
    }
    stats_.assigned_experts   = assigned_list_.size();
    stats_.assigned_layers    = synth_layers;
    stats_.assigned_raw_bytes = raw_bytes;
    stats_.reused_experts     = reused;
    stats_.streamed_experts   = missing.size();
    stats_.loaded_bytes       = streamed_bytes;
    return true;
}

bool AcrdRemoteExperts::turn_swap(
    const std::vector<TurnSwapPair>& pairs,
    size_t budget,
    const std::vector<int32_t>& host_res,
    strata::core::FileExpertSource& file_src,
    TurnSwapReport& out_report,
    std::string& err) {
    TurnSwapHostStorage storage{};
    storage.can_swap = [&file_src](int32_t layer, int32_t e_in, int32_t e_out) -> bool {
        return file_src.can_swap_resident(layer, e_in, e_out);
    };
    storage.host_slot_ptr = [&file_src](int32_t layer, int32_t e_out) -> const uint8_t* {
        return file_src.resident_blob(layer, e_out);
    };
    storage.read_nvme_blobs = [&file_src](
                                  const int32_t* layers, const int32_t* experts, uint8_t* const* dst_ptrs,
                                  size_t n) -> bool {
        return file_src.copy_blobs(layers, experts, dst_ptrs, n);
    };
    storage.commit_host_slot = [&file_src](int32_t layer, int32_t e_in, int32_t e_out, const uint8_t* src) -> bool {
        return file_src.install_resident_slot(layer, e_in, e_out, src);
    };
    return turn_swap_with_storage(pairs, budget, host_res, storage, out_report, err);
}

bool AcrdRemoteExperts::turn_swap_with_storage(
    const std::vector<TurnSwapPair>& pairs,
    size_t budget,
    const std::vector<int32_t>& host_res,
    const TurnSwapHostStorage& storage,
    TurnSwapReport& out_report,
    std::string& err) {
    const auto t_total0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [](std::chrono::steady_clock::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    out_report = TurnSwapReport{};
    out_report.epoch        = plan_epoch_;
    out_report.swapped      = 0u;
    out_report.budget       = budget;
    out_report.reused       = assigned_list_.size();
    out_report.total_remote = assigned_list_.size();

    auto emit_log = [&]() {
        std::fprintf(stderr,
                     "[accord-remote] turn_swap: epoch=%llu swapped=%zu/%zu reused=%zu/%zu "
                     "nvme_ms=%.1f assign_ms=%.1f load_ms=%.1f commit_ms=%.1f total_ms=%.1f\n",
                     static_cast<unsigned long long>(out_report.epoch),
                     out_report.swapped,
                     out_report.budget,
                     out_report.reused,
                     out_report.total_remote,
                     out_report.nvme_ms,
                     out_report.assign_ms,
                     out_report.load_ms,
                     out_report.commit_ms,
                     out_report.total_ms);
        std::fflush(stderr);
    };

    if (pairs.empty()) {
        emit_log();
        return true;
    }

    if (client_ == nullptr || degraded_ || scratch_ == nullptr || cfg_.skip_load) {
        err = "AcrdRemoteExperts::turn_swap: remote tier inactive, degraded, or skip_load enabled";
        return false;
    }
    if (in_flight_) {
        err = "AcrdRemoteExperts::turn_swap: refusing swap while ExpertEval RPC is in flight";
        return false;
    }
    if (assigned_list_.empty() || assigned_list_.size() > static_cast<size_t>(kMaxAssignPerFrame)) {
        err = "AcrdRemoteExperts::turn_swap: assignment list empty or exceeds single-frame KEEP_EXISTING limit";
        return false;
    }
    const size_t total_cells = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
    if (host_res.size() != total_cells || residency_.size() != total_cells ||
        scratch_->layer_specs.size() != static_cast<size_t>(n_layers_)) {
        err = "AcrdRemoteExperts::turn_swap: internal geometry mismatch";
        return false;
    }
    if (!storage.can_swap || !storage.host_slot_ptr || !storage.read_nvme_blobs || !storage.commit_host_slot) {
        err = "AcrdRemoteExperts::turn_swap: incomplete host storage callbacks";
        return false;
    }

    // Pre-validate every candidate pair BEFORE any NVMe I/O or network RPC.
    const size_t K = pairs.size();
    std::unordered_map<size_t, size_t> in_key_to_pair;
    std::unordered_map<size_t, size_t> out_key_to_pair;
    in_key_to_pair.reserve(K * 2u);
    out_key_to_pair.reserve(K * 2u);

    std::vector<uint64_t> nvme_in_off(K, 0ull);
    std::vector<const uint8_t*> intact_out_ptrs(K, nullptr);
    uint64_t total_in_bytes = 0ull;

    for (size_t i = 0; i < K; ++i) {
        const TurnSwapPair& p = pairs[i];
        if (p.layer < first_layer_ || p.layer >= end_layer_ ||
            p.e_in < 0 || p.e_in >= n_experts_ ||
            p.e_out < 0 || p.e_out >= n_experts_ ||
            p.e_in == p.e_out) {
            err = "AcrdRemoteExperts::turn_swap: invalid pair coordinates";
            return false;
        }
        const size_t i_in  = static_cast<size_t>(p.layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(p.e_in);
        const size_t i_out = static_cast<size_t>(p.layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(p.e_out);
        if (host_res[i_in] >= 0 || host_res[i_out] >= 0) {
            err = "AcrdRemoteExperts::turn_swap: VRAM-resident expert is forbidden in victim swap";
            return false;
        }
        if (residency_[i_in] == detail::kRemoteResNone || residency_[i_out] != detail::kRemoteResNone) {
            err = "AcrdRemoteExperts::turn_swap: pair violates exclusive remote/host membership";
            return false;
        }
        if (in_key_to_pair.count(i_in) > 0 || out_key_to_pair.count(i_out) > 0 ||
            in_key_to_pair.count(i_out) > 0 || out_key_to_pair.count(i_in) > 0) {
            err = "AcrdRemoteExperts::turn_swap: duplicate expert in swap batch";
            return false;
        }
        if (!storage.can_swap(p.layer, p.e_in, p.e_out)) {
            err = "AcrdRemoteExperts::turn_swap: Host RAM slot is not swappable";
            return false;
        }
        const uint8_t* out_ptr = storage.host_slot_ptr(p.layer, p.e_out);
        if (out_ptr == nullptr) {
            err = "AcrdRemoteExperts::turn_swap: missing intact Host RAM pointer for E_out";
            return false;
        }
        const uint64_t bb = layer_blob_bytes_[static_cast<size_t>(p.layer)];
        if (bb == 0 || total_in_bytes > std::numeric_limits<uint64_t>::max() - bb) {
            err = "AcrdRemoteExperts::turn_swap: invalid layer blob byte size";
            return false;
        }
        in_key_to_pair.emplace(i_in, i);
        out_key_to_pair.emplace(i_out, i);
        nvme_in_off[i] = total_in_bytes;
        total_in_bytes += bb;
        intact_out_ptrs[i] = out_ptr;
    }

    // Build new_assigned_list = (current_remote_set \ {E_in_i}) U {E_out_i} preserving exact cardinality & byte size.
    std::vector<std::pair<int32_t, int32_t>> new_assigned_list = assigned_list_;
    size_t replaced_count = 0u;
    for (auto& pr : new_assigned_list) {
        const size_t key = static_cast<size_t>(pr.first) * static_cast<size_t>(n_experts_) +
                           static_cast<size_t>(pr.second);
        const auto it = in_key_to_pair.find(key);
        if (it != in_key_to_pair.end()) {
            const TurnSwapPair& p = pairs[it->second];
            pr.second = p.e_out;
            ++replaced_count;
        }
    }
    if (replaced_count != K) {
        err = "AcrdRemoteExperts::turn_swap: internal mismatch between assigned_list and residency map";
        return false;
    }

    // Step 1: Read ALL K E_in blobs from local GGUF/NVMe into transient staging buffer FIRST.
    //         If ANY read fails, abort cleanly with zero Host RAM or remote mutation.
    const auto t_nvme0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> nvme_in_buf;
    try {
        nvme_in_buf.resize(static_cast<size_t>(total_in_bytes));
    } catch (const std::bad_alloc&) {
        err = "AcrdRemoteExperts::turn_swap: failed allocating transient nvme_in_buf";
        return false;
    }

    // Sort NVMe read order by (layer, e_in) so unbuffered read_direct can merge neighbouring spans.
    std::vector<size_t> read_order(K);
    std::iota(read_order.begin(), read_order.end(), size_t{0});
    std::sort(read_order.begin(), read_order.end(), [&](size_t a, size_t b) {
        if (pairs[a].layer != pairs[b].layer) return pairs[a].layer < pairs[b].layer;
        return pairs[a].e_in < pairs[b].e_in;
    });
    std::vector<int32_t> read_layers(K);
    std::vector<int32_t> read_experts(K);
    std::vector<uint8_t*> read_ptrs(K);
    for (size_t i = 0; i < K; ++i) {
        const size_t pi = read_order[i];
        read_layers[i]  = pairs[pi].layer;
        read_experts[i] = pairs[pi].e_in;
        read_ptrs[i]    = nvme_in_buf.data() + static_cast<size_t>(nvme_in_off[pi]);
    }
    if (!storage.read_nvme_blobs(read_layers.data(), read_experts.data(), read_ptrs.data(), K)) {
        out_report.nvme_ms  = elapsed_ms(t_nvme0);
        out_report.total_ms = elapsed_ms(t_total0);
        err = "AcrdRemoteExperts::turn_swap: failed reading E_in bytes from local GGUF/NVMe (Host RAM untouched)";
        return false;
    }
    out_report.nvme_ms = elapsed_ms(t_nvme0);

    // Step 2: Do NOT overwrite Host RAM yet; all E_out remain intact at intact_out_ptrs[i].
    // Step 3 & 4: Call acrd_expert_client_assign(plan_epoch + 1, RESET | KEEP_EXISTING | HAS_MODEL_HASH).
    uint64_t next_epoch = plan_epoch_ + 1ull;
    uint32_t attempts_used = 0u;
    std::vector<acrd_expert_id_pair_t> wire_assign;
    wire_assign.reserve(new_assigned_list.size());
    for (const auto& pr : new_assigned_list) {
        wire_assign.push_back(acrd_expert_id_pair_t{
            static_cast<uint16_t>(pr.first), static_cast<uint16_t>(pr.second)});
    }

    const size_t bitmap_bytes = (wire_assign.size() + 7u) / 8u;
    std::vector<uint8_t> missing_bitmap(bitmap_bytes, 0xFFu);
    uint32_t already_loaded = 0u;
    size_t actual_bm_len = missing_bitmap.size();
    const uint32_t assign_flags =
        ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING | ACRD_ASSIGN_FLAG_HAS_MODEL_HASH;
    char err_buf[512] = {};

    const auto t_assign0 = std::chrono::steady_clock::now();
    int32_t assign_rc = -1;
    for (;;) {
        next_epoch = plan_epoch_ + 1ull;
        std::fill(missing_bitmap.begin(), missing_bitmap.end(), 0xFFu);
        already_loaded = 0u;
        actual_bm_len = missing_bitmap.size();
        std::memset(err_buf, 0, sizeof(err_buf));
        assign_rc = assign_v4(
            client_,
            next_epoch,
            static_cast<uint32_t>(n_layers_),
            static_cast<uint32_t>(n_experts_),
            static_cast<uint32_t>(n_embd_),
            static_cast<uint32_t>(ff_dim_),
            assign_flags,
            model_hash_.data(),
            scratch_->layer_specs.data(),
            scratch_->layer_specs.size(),
            wire_assign.data(),
            wire_assign.size(),
            &already_loaded,
            missing_bitmap.empty() ? nullptr : missing_bitmap.data(),
            missing_bitmap.size(),
            err_buf,
            sizeof(err_buf),
            &actual_bm_len);
        if (assign_rc != kErrTransport) {
            break;
        }
        const std::string prev_err = err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(assign_rc));
        std::string rerr;
        if (!reconnect_and_resync(1u, static_cast<bool>(reload_blobs_), attempts_used, rerr)) {
            out_report.assign_ms = elapsed_ms(t_assign0);
            out_report.total_ms = elapsed_ms(t_total0);
            err = "AcrdRemoteExperts::turn_swap: ExpertAssign(KEEP_EXISTING) failed (Host RAM untouched): " +
                  prev_err + "; " + rerr;
            return false;
        }
    }
    out_report.assign_ms = elapsed_ms(t_assign0);

    if (assign_rc != 0) {
        out_report.total_ms = elapsed_ms(t_total0);
        err = "AcrdRemoteExperts::turn_swap: ExpertAssign(KEEP_EXISTING) failed (Host RAM untouched): " +
              (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(assign_rc)));
        return false;
    }

    std::vector<std::pair<int32_t, int32_t>> missing_list;
    uint32_t reused_experts = 0u;
    if (!detail::filter_missing_assignments(
            new_assigned_list,
            missing_bitmap.empty() ? nullptr : missing_bitmap.data(),
            actual_bm_len,
            already_loaded,
            missing_list,
            reused_experts,
            err)) {
        out_report.total_ms = elapsed_ms(t_total0);
        err = "AcrdRemoteExperts::turn_swap: " + err + " (Host RAM untouched)";
        return false;
    }

    // Best-effort remote rollback helper if load fails or unexpected missing experts appear AFTER assign_ex.
    // Restores original `assigned_list_` using `nvme_in_buf` already resident in memory (reconnecting first on
    // transport drops, with `reload_blobs_` fallback only if a worker restarted after a drop); if that fails,
    // marks remote degraded cleanly with zero Host RAM corruption.
    auto rollback_or_degrade = [&](const std::string& reason, bool trigger_was_transport = false) {
        err = reason;
        const uint32_t max_attempts = std::min(cfg_.reconnect_max_attempts, detail::kMaxReconnectMaxAttempts);
        std::vector<acrd_expert_id_pair_t> orig_wire;
        orig_wire.reserve(assigned_list_.size());
        for (const auto& pr : assigned_list_) {
            orig_wire.push_back(acrd_expert_id_pair_t{
                static_cast<uint16_t>(pr.first), static_cast<uint16_t>(pr.second)});
        }
        const size_t rb_bm_bytes = (orig_wire.size() + 7u) / 8u;
        std::vector<uint8_t> rb_bm(rb_bm_bytes, 0xFFu);

        auto rb_reader = [&](const int32_t* layers, const int32_t* experts, uint8_t* const* dsts, size_t n) -> bool {
            std::vector<int32_t> ext_l;
            std::vector<int32_t> ext_e;
            std::vector<uint8_t*> ext_d;
            for (size_t i = 0; i < n; ++i) {
                const size_t mk = static_cast<size_t>(layers[i]) * static_cast<size_t>(n_experts_) +
                                  static_cast<size_t>(experts[i]);
                const auto it = in_key_to_pair.find(mk);
                if (it != in_key_to_pair.end()) {
                    const uint8_t* src = nvme_in_buf.data() + static_cast<size_t>(nvme_in_off[it->second]);
                    std::memcpy(dsts[i], src, static_cast<size_t>(layer_blob_bytes_[static_cast<size_t>(layers[i])]));
                } else {
                    ext_l.push_back(layers[i]);
                    ext_e.push_back(experts[i]);
                    ext_d.push_back(dsts[i]);
                }
            }
            if (ext_l.empty()) return true;
            if (!reload_blobs_) return false;
            return reload_blobs_(ext_l.data(), ext_e.data(), ext_d.data(), ext_l.size());
        };

        bool need_reconnect = trigger_was_transport || (client_ == nullptr);
        bool did_reconnect = false;
        bool rb_ok = false;
        uint64_t rb_epoch = next_epoch;
        acrd_expert_hello_t last_hello{};
        bool have_hello = false;

        for (;;) {
            if (need_reconnect) {
                if (client_ != nullptr) {
                    acrd_expert_client_destroy(client_);
                    client_ = nullptr;
                }
                if (max_attempts == 0u || attempts_used >= max_attempts) {
                    if (max_attempts > 0u) {
                        ++stats_.reconnects_failed;
                    }
                    break;
                }
                const uint32_t attempt_idx = attempts_used;
                ++attempts_used;
                std::this_thread::sleep_for(std::chrono::milliseconds(detail::reconnect_backoff_ms(attempt_idx)));
                bool fatal = false;
                std::string cerr;
                acrd_expert_hello_t hello{};
                acrd_expert_client_t* fresh = connect_and_validate_hello(1u, hello, fatal, cerr);
                if (fresh == nullptr) {
                    if (fatal) {
                        ++stats_.reconnects_failed;
                        break;
                    }
                    continue;
                }
                client_ = fresh;
                last_hello = hello;
                have_hello = true;
                did_reconnect = true;
                need_reconnect = false;
            }

            ++rb_epoch;
            std::fill(rb_bm.begin(), rb_bm.end(), 0xFFu);
            uint32_t rb_already = 0u;
            size_t rb_bm_len = rb_bm.size();
            char rb_err[256] = {};
            const int32_t rb_arc = assign_v4(
                client_,
                rb_epoch,
                static_cast<uint32_t>(n_layers_),
                static_cast<uint32_t>(n_experts_),
                static_cast<uint32_t>(n_embd_),
                static_cast<uint32_t>(ff_dim_),
                assign_flags,
                model_hash_.data(),
                scratch_->layer_specs.data(),
                scratch_->layer_specs.size(),
                orig_wire.data(),
                orig_wire.size(),
                &rb_already,
                rb_bm.empty() ? nullptr : rb_bm.data(),
                rb_bm.size(),
                rb_err,
                sizeof(rb_err),
                &rb_bm_len);
            if (rb_arc == kErrTransport) {
                need_reconnect = true;
                continue;
            }
            if (rb_arc != 0) {
                if (did_reconnect) ++stats_.reconnects_failed;
                break;
            }
            std::vector<std::pair<int32_t, int32_t>> rb_missing;
            uint32_t rb_reused = 0u;
            std::string rb_ferr;
            if (!detail::filter_missing_assignments(
                    assigned_list_,
                    rb_bm.empty() ? nullptr : rb_bm.data(),
                    rb_bm_len,
                    rb_already,
                    rb_missing,
                    rb_reused,
                    rb_ferr)) {
                if (did_reconnect) ++stats_.reconnects_failed;
                break;
            }
            if (!did_reconnect && !trigger_was_transport) {
                bool unexpected_missing = false;
                for (const auto& mpr : rb_missing) {
                    const size_t mk = static_cast<size_t>(mpr.first) * static_cast<size_t>(n_experts_) +
                                      static_cast<size_t>(mpr.second);
                    if (in_key_to_pair.find(mk) == in_key_to_pair.end()) {
                        unexpected_missing = true;
                        break;
                    }
                }
                if (unexpected_missing) {
                    break;
                }
            }
            if (!rb_missing.empty()) {
                uint64_t sbytes = 0u;
                uint64_t scount = 0u;
                bool local_read_failed = false;
                const int32_t lrc = stream_expert_batches_v4(
                    client_,
                    rb_epoch,
                    rb_missing,
                    layer_blob_bytes_,
                    layer_up_off_,
                    layer_down_off_,
                    rb_reader,
                    reload_mu_,
                    sbytes,
                    scount,
                    rb_err,
                    sizeof(rb_err),
                    local_read_failed);
                if (lrc == kErrTransport && !local_read_failed) {
                    need_reconnect = true;
                    continue;
                }
                if (lrc != 0 || local_read_failed) {
                    if (did_reconnect) ++stats_.reconnects_failed;
                    break;
                }
            }
            rb_ok = true;
            break;
        }
        if (rb_ok) {
            plan_epoch_ = rb_epoch;
            if (have_hello) {
                worker_threads_ = last_hello.cpu_threads;
                worker_max_ram_bytes_ = last_hello.max_ram_bytes;
                worker_capabilities_ = last_hello.capabilities;
                worker_max_batch_tokens_ = last_hello.max_batch_tokens;
            }
            if (did_reconnect) {
                ++stats_.reconnects_ok;
            }
            out_report.epoch = plan_epoch_;
            out_report.rolled_back = true;
            std::fprintf(stderr,
                         "[accord-remote] turn_swap: WARNING: %s; rolled back cleanly to epoch=%llu (Host RAM untouched)\n",
                         reason.c_str(), static_cast<unsigned long long>(plan_epoch_));
        } else {
            degraded_ = true;
            std::fill(residency_.begin(), residency_.end(), detail::kRemoteResNone);
            std::fill(layers_present_.begin(), layers_present_.end(), 0u);
            out_report.degraded = true;
            std::fprintf(stderr,
                         "[accord-remote] turn_swap: WARNING: %s; rollback failed, remote tier marked degraded (Host RAM untouched)\n",
                         reason.c_str());
        }
        std::fflush(stderr);
    };

    // Verify missing_bitmap contains ONLY newly evicted {E_out_i} (no unexpected missing experts).
    for (const auto& mpr : missing_list) {
        const size_t key = static_cast<size_t>(mpr.first) * static_cast<size_t>(n_experts_) +
                           static_cast<size_t>(mpr.second);
        if (out_key_to_pair.find(key) == out_key_to_pair.end()) {
            rollback_or_degrade("AcrdRemoteExperts::turn_swap: worker reported unexpected missing expert outside {E_out}");
            out_report.total_ms = elapsed_ms(t_total0);
            return false;
        }
    }

    // Step 5: Stream {E_out_i} ZERO-COPY directly from intact Host RAM via acrd_expert_client_load(<= 14 MiB chunks).
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!missing_list.empty()) {
        std::sort(missing_list.begin(), missing_list.end());
        std::vector<acrd_expert_load_item_t> items;
        items.reserve(kMaxLoadBatchItems);

        size_t batch_idx = 0u;
        for (size_t idx = 0; idx < missing_list.size(); ++batch_idx) {
            items.clear();
            uint64_t batch_bytes = 0ull;
            size_t count = 0u;
            while (idx + count < missing_list.size() && count < kMaxLoadBatchItems) {
                const int32_t l = missing_list[idx + count].first;
                const int32_t e = missing_list[idx + count].second;
                const uint64_t bb = layer_blob_bytes_[static_cast<size_t>(l)];
                if (count > 0 && batch_bytes + bb > kMaxLoadBatchBytes) break;

                const size_t key = static_cast<size_t>(l) * static_cast<size_t>(n_experts_) +
                                   static_cast<size_t>(e);
                const size_t pi = out_key_to_pair[key];
                const uint8_t* base = intact_out_ptrs[pi];
                const uint64_t uo   = layer_up_off_[static_cast<size_t>(l)];
                const uint64_t doff = layer_down_off_[static_cast<size_t>(l)];

                items.push_back(acrd_expert_load_item_t{
                    static_cast<uint16_t>(l),
                    static_cast<uint16_t>(e),
                    base,
                    static_cast<uint32_t>(uo),
                    base + uo,
                    static_cast<uint32_t>(doff - uo),
                    base + doff,
                    static_cast<uint32_t>(bb - doff),
                    nullptr,
                    0u,
                });
                batch_bytes += bb;
                ++count;
            }

            const bool injected_fail = (storage.inject_load_failure && storage.inject_load_failure(batch_idx));
            int32_t load_rc = -1;
            if (!injected_fail) {
                const bool is_final = (idx + count == missing_list.size());
                std::memset(err_buf, 0, sizeof(err_buf));
                load_rc = load_v4(
                    client_,
                    next_epoch,
                    is_final ? ACRD_EXPERT_LOAD_FLAG_FINAL : 0u,
                    items.data(),
                    items.size(),
                    err_buf,
                    sizeof(err_buf));
            }
            if (injected_fail || load_rc != 0) {
                out_report.load_ms = elapsed_ms(t_load0);
                const std::string reason = injected_fail
                    ? std::string("AcrdRemoteExperts::turn_swap: simulated ExpertLoad failure")
                    : ("AcrdRemoteExperts::turn_swap: ExpertLoad failed: " +
                       (err_buf[0] != '\0' ? std::string(err_buf) : ("rc=" + std::to_string(load_rc))));
                rollback_or_degrade(reason, /*trigger_was_transport=*/(!injected_fail && load_rc == kErrTransport));
                out_report.total_ms = elapsed_ms(t_total0);
                return false;
            }
            idx += count;
        }
    }
    out_report.load_ms = elapsed_ms(t_load0);

    // Step 6: Commit locally ONLY after ALL ExpertLoad frames returned ACRD_OK!
    //         Overwrite each E_out's Host RAM slot in-place with nvme_in_buf[i] (E_in), preserving
    //         pinned memory registration, and flip ExpertSource + AcrdRemoteExperts residency atomically.
    const auto t_commit0 = std::chrono::steady_clock::now();
    size_t committed = 0u;
    for (size_t i = 0; i < K; ++i) {
        const TurnSwapPair& p = pairs[i];
        const uint8_t* src_in = nvme_in_buf.data() + static_cast<size_t>(nvme_in_off[i]);
        if (!storage.commit_host_slot(p.layer, p.e_in, p.e_out, src_in)) {
            std::fprintf(stderr,
                         "[accord-remote] turn_swap: WARNING: commit_host_slot failed for L%d (%d <- %d)\n",
                         p.layer, p.e_out, p.e_in);
            continue;
        }
        const size_t i_in  = static_cast<size_t>(p.layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(p.e_in);
        const size_t i_out = static_cast<size_t>(p.layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(p.e_out);
        residency_[i_in]  = detail::kRemoteResNone;
        residency_[i_out] = detail::kRemoteResColdTail;
        layers_present_[static_cast<size_t>(p.layer)] = 1u;
        ++committed;
    }
    assigned_list_ = std::move(new_assigned_list);
    plan_epoch_    = next_epoch;

    out_report.commit_ms    = elapsed_ms(t_commit0);
    out_report.total_ms     = elapsed_ms(t_total0);
    out_report.epoch        = plan_epoch_;
    out_report.swapped      = committed;
    out_report.reused       = reused_experts;
    out_report.total_remote = assigned_list_.size();
    emit_log();
    return true;
}

} // namespace strata::accord
