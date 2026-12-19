// SPDX-License-Identifier: MIT
// engine/src/accord/remote_reconnect_loopback_test.cpp - In-process fault-injecting
// TCP loopback tests for bounded Expert Fabric reconnect, resync, prefill safety,
// secret-file re-read/zeroization, and turn_swap drop recovery/rollback.
//
// Uses `acrd_serve_expert_tcp` directly on `127.0.0.1:0` behind a local fault-injecting
// TCP proxy (no external worker executable required).
//
// MIT License.

#include "acrd_remote_experts.hpp"
#include "accord_wire.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
using SocketFd = SOCKET;
constexpr SocketFd kInvalidSocket = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
using SocketFd = int;
constexpr SocketFd kInvalidSocket = -1;
#endif

namespace {

using namespace strata::accord;
using namespace strata::accord::detail;

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                 \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

struct WsaGuard {
#if defined(_WIN32)
    bool ok = false;
    WsaGuard() {
        WSADATA wsa{};
        ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaGuard() {
        if (ok) WSACleanup();
    }
#else
    bool ok = true;
#endif
};

enum class DropMode {
    Fin,
    Rst,
};

void close_socket(SocketFd s) {
    if (s == kInvalidSocket) return;
#if defined(_WIN32)
    closesocket(s);
#else
    ::close(s);
#endif
}

void close_socket_mode(SocketFd s, DropMode mode) {
    if (s == kInvalidSocket) return;
    if (mode == DropMode::Rst) {
        linger lg{};
        lg.l_onoff = 1;
        lg.l_linger = 0;
        (void) setsockopt(s, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lg), sizeof(lg));
    } else {
#if defined(_WIN32)
        (void) shutdown(s, SD_BOTH);
#else
        (void) ::shutdown(s, SHUT_RDWR);
#endif
    }
    close_socket(s);
}

SocketFd connect_loopback(uint16_t port) {
    SocketFd s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kInvalidSocket) return kInvalidSocket;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_socket(s);
        return kInvalidSocket;
    }
    return s;
}

class FaultProxy {
public:
    explicit FaultProxy(uint16_t upstream_port) : upstream_port_(upstream_port) {}
    ~FaultProxy() { stop(); }

    bool start() {
        listen_fd_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listen_fd_ == kInvalidSocket) return false;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
            return false;
        }
#if defined(_WIN32)
        int len = sizeof(addr);
#else
        socklen_t len = sizeof(addr);
#endif
        if (getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
            return false;
        }
        if (listen(listen_fd_, 8) != 0) {
            close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
            return false;
        }
        port_ = ntohs(addr.sin_port);
        stop_.store(false, std::memory_order_release);
        thr_ = std::thread([this]() { run(); });
        return true;
    }

    void stop() {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            drop_requested_ = true;
            drop_mode_ = DropMode::Rst;
        }
        cv_.notify_all();
        if (thr_.joinable()) {
            thr_.join();
        }
        close_socket(listen_fd_);
        listen_fd_ = kInvalidSocket;
    }

    uint16_t port() const { return port_; }
    std::string addr() const { return "127.0.0.1:" + std::to_string(port_); }

    void set_drop_every_connection(bool v) { drop_every_.store(v, std::memory_order_release); }
    void set_reject_next_accepts(int n) { reject_next_.store(n, std::memory_order_release); }

    // Requests the proxy thread to tear down its active relayed connection and waits
    // briefly until the sockets are closed (no cross-thread close race).
    bool drop_active_connection(DropMode mode, int timeout_ms = 2000) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!has_active_) return false;
        drop_mode_ = mode;
        drop_requested_ = true;
        return cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [this]() { return !has_active_; });
    }

private:
    void run() {
        char buf[65536];
        while (!stop_.load(std::memory_order_acquire)) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(listen_fd_, &rfds);
            timeval tv{};
            tv.tv_sec = 0;
            tv.tv_usec = 5000;
#if defined(_WIN32)
            const int sr = select(0, &rfds, nullptr, nullptr, &tv);
#else
            const int sr = select(listen_fd_ + 1, &rfds, nullptr, nullptr, &tv);
#endif
            if (sr <= 0 || !FD_ISSET(listen_fd_, &rfds)) {
                continue;
            }
            SocketFd cli = accept(listen_fd_, nullptr, nullptr);
            if (cli == kInvalidSocket) {
                continue;
            }
            if (drop_every_.load(std::memory_order_acquire)) {
                close_socket_mode(cli, DropMode::Rst);
                continue;
            }
            int rem = reject_next_.load(std::memory_order_acquire);
            if (rem > 0 && reject_next_.compare_exchange_strong(rem, rem - 1)) {
                close_socket_mode(cli, DropMode::Rst);
                continue;
            }
            SocketFd up = connect_loopback(upstream_port_);
            if (up == kInvalidSocket) {
                close_socket_mode(cli, DropMode::Rst);
                continue;
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                has_active_ = true;
                drop_requested_ = false;
            }
            cv_.notify_all();

            DropMode close_mode = DropMode::Fin;
            auto send_all = [](SocketFd dst, const char* data, int len) -> bool {
                int off = 0;
                while (off < len) {
#if defined(_WIN32)
                    const int n = send(dst, data + off, len - off, 0);
#elif defined(MSG_NOSIGNAL)
                    const int n = static_cast<int>(::send(dst, data + off, static_cast<size_t>(len - off), MSG_NOSIGNAL));
#else
                    const int n = static_cast<int>(::send(dst, data + off, static_cast<size_t>(len - off), 0));
#endif
                    if (n <= 0) return false;
                    off += n;
                }
                return true;
            };

            while (!stop_.load(std::memory_order_acquire)) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (drop_requested_) {
                        close_mode = drop_mode_;
                        break;
                    }
                }
                fd_set fds;
                FD_ZERO(&fds);
                FD_SET(cli, &fds);
                FD_SET(up, &fds);
                timeval rtv{};
                rtv.tv_sec = 0;
                rtv.tv_usec = 5000;
#if defined(_WIN32)
                const int r = select(0, &fds, nullptr, nullptr, &rtv);
#else
                const int nfds = std::max(cli, up) + 1;
                const int r = select(nfds, &fds, nullptr, nullptr, &rtv);
#endif
                if (r < 0) break;
                if (r == 0) continue;
                bool dead = false;
                if (FD_ISSET(cli, &fds)) {
                    const int n = static_cast<int>(recv(cli, buf, static_cast<int>(sizeof(buf)), 0));
                    if (n <= 0 || !send_all(up, buf, n)) dead = true;
                }
                if (!dead && FD_ISSET(up, &fds)) {
                    const int n = static_cast<int>(recv(up, buf, static_cast<int>(sizeof(buf)), 0));
                    if (n <= 0 || !send_all(cli, buf, n)) dead = true;
                }
                if (dead) break;
            }

            close_socket_mode(cli, close_mode);
            close_socket_mode(up, close_mode);
            {
                std::lock_guard<std::mutex> lk(mu_);
                has_active_ = false;
                drop_requested_ = false;
            }
            cv_.notify_all();
        }
    }

    uint16_t upstream_port_ = 0;
    SocketFd listen_fd_ = kInvalidSocket;
    uint16_t port_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<bool> drop_every_{false};
    std::atomic<int> reject_next_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    bool has_active_ = false;
    bool drop_requested_ = false;
    DropMode drop_mode_ = DropMode::Rst;
    std::thread thr_;
};

class MockExpertServer {
public:
    std::atomic<uint32_t> assign_calls{0};
    std::atomic<uint32_t> load_calls{0};
    std::atomic<uint32_t> loaded_items_total{0};
    std::atomic<uint32_t> eval_calls{0};
    std::atomic<uint32_t> last_reused{0};
    std::atomic<uint32_t> hello_calls{0};
    std::atomic<uint32_t> max_batch_tokens{64};
    std::atomic<bool> fail_next_eval{false};
    std::atomic<bool> drop_format_in_hello{false};

    std::mutex hook_mu;
    std::function<void(uint32_t eval_idx)> on_eval_hook;
    std::function<void(uint32_t load_idx)> on_load_hook;

    explicit MockExpertServer(const std::array<uint8_t, 32>& secret) : secret_(secret) {}
    ~MockExpertServer() { stop(); }

    bool start() {
        stop_flag_ = 0u;
        thr_ = std::thread([this]() {
            acrd_server_config_t scfg{};
            acrd_server_config_stamp_abi(&scfg);
            scfg.listen_addr = "127.0.0.1:0";
            scfg.peer_id = nullptr;
            scfg.allowed_initiator_id = nullptr;
            scfg.secret = secret_.data();
            scfg.secret_len = secret_.size();
            scfg.secret_file_path = nullptr;
            scfg.io_timeout_secs = 5u;
            scfg.on_listening = &MockExpertServer::cb_listening;
            scfg.on_listening_ctx = this;

            acrd_expert_server_callbacks_t cbs{};
            acrd_expert_server_callbacks_stamp_abi(&cbs);
            cbs.user_data = this;
            cbs.on_hello = &MockExpertServer::cb_hello;
            cbs.on_assign = &MockExpertServer::cb_assign;
            cbs.on_load = &MockExpertServer::cb_load;
            cbs.on_eval = &MockExpertServer::cb_eval;

            (void) acrd_serve_expert_tcp(&scfg, &cbs, &stop_flag_);
        });
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, std::chrono::seconds(5), [this]() { return port_ != 0; });
    }

    void stop() {
        stop_flag_ = 1u;
        if (port_ != 0) {
            SocketFd wake = connect_loopback(port_);
            close_socket(wake);
        }
        if (thr_.joinable()) {
            thr_.join();
        }
    }

    uint16_t port() const { return port_; }

    void wipe_expert(uint16_t layer, uint16_t expert) {
        std::lock_guard<std::mutex> lk(mu_);
        loaded_.erase(std::make_pair(layer, expert));
    }

    void wipe_all() {
        std::lock_guard<std::mutex> lk(mu_);
        loaded_.clear();
    }

    void set_eval_hook(std::function<void(uint32_t)> fn) {
        std::lock_guard<std::mutex> lk(hook_mu);
        on_eval_hook = std::move(fn);
    }

    void set_load_hook(std::function<void(uint32_t)> fn) {
        std::lock_guard<std::mutex> lk(hook_mu);
        on_load_hook = std::move(fn);
    }

private:
    static void cb_listening(void* ctx, uint16_t bound_port) {
        auto* self = static_cast<MockExpertServer*>(ctx);
        {
            std::lock_guard<std::mutex> lk(self->mu_);
            self->port_ = bound_port;
        }
        self->cv_.notify_all();
    }

    static int32_t cb_hello(void* ud, acrd_expert_hello_t* out_hello) {
        auto* self = static_cast<MockExpertServer*>(ud);
        self->hello_calls.fetch_add(1u, std::memory_order_relaxed);
        out_hello->server_version = 1u;
        out_hello->cpu_threads = 2u;
        out_hello->max_ram_bytes = 64ull << 20;
        out_hello->capabilities = ACRD_CAP_EXPERT_FABRIC;
        out_hello->max_batch_tokens = self->max_batch_tokens.load(std::memory_order_acquire);
        if (self->drop_format_in_hello.load(std::memory_order_acquire)) {
            out_hello->n_formats = 0u;
        } else {
            out_hello->n_formats = 1u;
            out_hello->format_ids[0] = 0u; // F32 format ID
        }
        return 0;
    }

    static int32_t cb_assign(
        void* ud,
        uint64_t plan_epoch,
        uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t flags,
        const uint8_t* model_hash_32,
        const acrd_expert_layer_spec_t*, size_t,
        const acrd_expert_id_pair_t* assignments,
        size_t n_assignments,
        uint32_t* out_total_assigned,
        uint64_t* out_allocated_bytes,
        uint32_t* out_reused_count,
        uint8_t* out_missing_bitmap,
        size_t missing_bitmap_len) {
        auto* self = static_cast<MockExpertServer*>(ud);
        self->assign_calls.fetch_add(1u, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(self->mu_);

        const bool keep = (flags & ACRD_ASSIGN_FLAG_KEEP_EXISTING) != 0u;
        bool hash_match = false;
        if (keep && (flags & ACRD_ASSIGN_FLAG_HAS_MODEL_HASH) != 0u && model_hash_32 != nullptr && self->has_hash_) {
            hash_match = (std::memcmp(self->model_hash_.data(), model_hash_32, 32u) == 0);
        }
        if ((flags & ACRD_ASSIGN_FLAG_HAS_MODEL_HASH) != 0u && model_hash_32 != nullptr) {
            std::memcpy(self->model_hash_.data(), model_hash_32, 32u);
            self->has_hash_ = true;
        }
        if (!keep || !hash_match) {
            self->loaded_.clear();
        }
        std::set<std::pair<uint16_t, uint16_t>> keep_set;
        uint32_t reused = 0u;
        for (size_t i = 0; i < n_assignments; ++i) {
            const auto key = std::make_pair(assignments[i].layer_id, assignments[i].expert_id);
            keep_set.insert(key);
            if (self->loaded_.count(key) > 0u) {
                ++reused;
            } else if (out_missing_bitmap != nullptr && (i >> 3) < missing_bitmap_len) {
                out_missing_bitmap[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
            }
        }
        for (auto it = self->loaded_.begin(); it != self->loaded_.end();) {
            if (keep_set.count(it->first) == 0u) it = self->loaded_.erase(it);
            else ++it;
        }
        self->plan_epoch_ = plan_epoch;
        self->last_reused.store(reused, std::memory_order_release);
        if (out_total_assigned) *out_total_assigned = static_cast<uint32_t>(n_assignments);
        if (out_allocated_bytes) *out_allocated_bytes = static_cast<uint64_t>(n_assignments) * 192ull;
        if (out_reused_count) *out_reused_count = reused;
        return 0;
    }

    static int32_t cb_load(
        void* ud,
        uint64_t plan_epoch,
        uint32_t,
        const acrd_expert_load_item_t* items,
        size_t n_items,
        uint32_t* out_total_loaded,
        uint64_t* out_loaded_bytes) {
        auto* self = static_cast<MockExpertServer*>(ud);
        const uint32_t idx = self->load_calls.fetch_add(1u, std::memory_order_relaxed) + 1u;
        std::function<void(uint32_t)> hook;
        {
            std::lock_guard<std::mutex> hlk(self->hook_mu);
            hook = self->on_load_hook;
        }
        if (hook) hook(idx);

        std::lock_guard<std::mutex> lk(self->mu_);
        if (plan_epoch != self->plan_epoch_) return -1;
        uint64_t bytes = 0u;
        for (size_t i = 0; i < n_items; ++i) {
            const auto& it = items[i];
            std::vector<uint8_t> blob;
            blob.reserve(it.gate_len + it.up_len + it.down_len);
            if (it.gate_len > 0u) blob.insert(blob.end(), it.gate_ptr, it.gate_ptr + it.gate_len);
            if (it.up_len > 0u) blob.insert(blob.end(), it.up_ptr, it.up_ptr + it.up_len);
            if (it.down_len > 0u) blob.insert(blob.end(), it.down_ptr, it.down_ptr + it.down_len);
            bytes += blob.size();
            self->loaded_[std::make_pair(it.layer_id, it.expert_id)] = std::move(blob);
        }
        self->loaded_items_total.fetch_add(static_cast<uint32_t>(n_items), std::memory_order_relaxed);
        if (out_total_loaded) *out_total_loaded = static_cast<uint32_t>(self->loaded_.size());
        if (out_loaded_bytes) *out_loaded_bytes = bytes;
        return 0;
    }

    static int32_t cb_eval(
        void* ud,
        uint64_t plan_epoch,
        uint32_t layer_id,
        uint32_t n_embd,
        uint16_t n_active_tokens,
        uint16_t n_pairs,
        const acrd_expert_eval_pair_t* pairs,
        const float* weights_f32,
        const float* x_f32,
        float* out_f32,
        uint32_t* out_compute_us) {
        auto* self = static_cast<MockExpertServer*>(ud);
        const uint32_t idx = self->eval_calls.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (self->fail_next_eval.exchange(false, std::memory_order_acq_rel)) {
            return -1;
        }
        std::function<void(uint32_t)> hook;
        {
            std::lock_guard<std::mutex> hlk(self->hook_mu);
            hook = self->on_eval_hook;
        }
        if (hook) hook(idx);

        std::lock_guard<std::mutex> lk(self->mu_);
        if (plan_epoch != self->plan_epoch_) return -1;
        for (uint16_t p = 0; p < n_pairs; ++p) {
            const uint16_t a = pairs[p].active_tok_idx;
            const uint16_t e = pairs[p].expert_id;
            if (a >= n_active_tokens) return -1;
            const auto it = self->loaded_.find(std::make_pair(static_cast<uint16_t>(layer_id), e));
            if (it == self->loaded_.end() || it->second.size() < sizeof(float)) return -1;
            float scale = 0.0f;
            std::memcpy(&scale, it->second.data(), sizeof(float));
            const float w = weights_f32[p];
            const float bias = static_cast<float>(e + 1u);
            for (uint32_t d = 0; d < n_embd; ++d) {
                out_f32[static_cast<size_t>(a) * n_embd + d] +=
                    w * (x_f32[static_cast<size_t>(a) * n_embd + d] * scale + bias);
            }
        }
        if (out_compute_us) *out_compute_us = 10u;
        return 0;
    }

    std::array<uint8_t, 32> secret_{};
    volatile uint8_t stop_flag_ = 0u;
    std::mutex mu_;
    std::condition_variable cv_;
    uint16_t port_ = 0;
    std::thread thr_;
    uint64_t plan_epoch_ = 0;
    bool has_hash_ = false;
    std::array<uint8_t, 32> model_hash_{};
    std::map<std::pair<uint16_t, uint16_t>, std::vector<uint8_t>> loaded_;
};

std::array<uint8_t, 32> make_secret(uint8_t seed) {
    std::array<uint8_t, 32> s{};
    for (size_t i = 0; i < 32u; ++i) s[i] = static_cast<uint8_t>(seed + i);
    return s;
}

std::string to_hex_64(const std::array<uint8_t, 32>& s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0; i < 32u; ++i) {
        out[2u * i] = kHex[(s[i] >> 4) & 0xFu];
        out[2u * i + 1u] = kHex[s[i] & 0xFu];
    }
    return out;
}

constexpr size_t kBlobBytes = 192u;
std::vector<uint8_t> make_blob(float scale) {
    std::vector<uint8_t> b(kBlobBytes, 0u);
    std::memcpy(b.data(), &scale, sizeof(float));
    return b;
}

std::vector<AcrdRemoteExperts::SyntheticLayerSpec> make_specs(int32_t n_layers) {
    return std::vector<AcrdRemoteExperts::SyntheticLayerSpec>(
        static_cast<size_t>(n_layers),
        AcrdRemoteExperts::SyntheticLayerSpec{0u, 0u, 0u, 64ull, 128ull, kBlobBytes});
}

void test_strata_decode_reconnect_0_missing_and_reload() {
    const auto secret = make_secret(0x10u);
    MockExpertServer srv(secret);
    CHECK(srv.start());
    FaultProxy proxy(srv.port());
    CHECK(proxy.start());

    constexpr int32_t L = 1, E = 4, H = 4, FF = 4;
    std::vector<std::vector<uint8_t>> blobs(E);
    for (int32_t e = 0; e < E; ++e) blobs[static_cast<size_t>(e)] = make_blob(1.5f + 0.5f * static_cast<float>(e));

    std::atomic<uint32_t> read_calls{0};
    std::mutex read_mu;
    std::vector<std::pair<int32_t, int32_t>> read_log;

    AcrdRemoteConfig cfg{};
    cfg.addr = proxy.addr();
    cfg.secret_bytes.assign(secret.data(), secret.size());
    cfg.wire_dtype = kRemoteWireF32;
    cfg.io_timeout_secs = 5u;
    cfg.reconnect_max_attempts = 3u;

    const std::vector<std::pair<int32_t, int32_t>> assign = {{0, 0}, {0, 1}, {0, 2}, {0, 3}};
    AcrdRemoteExperts rem;
    std::string err;
    CHECK(rem.open_synthetic(
        cfg, L, E, H, FF, make_secret(0xA1u), make_specs(L), assign,
        [&](int32_t l, int32_t e, uint8_t* dst) -> bool {
            read_calls.fetch_add(1u, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(read_mu);
                read_log.emplace_back(l, e);
            }
            std::memcpy(dst, blobs[static_cast<size_t>(e)].data(), kBlobBytes);
            return true;
        },
        err));
    CHECK(rem.plan_epoch() == 1ull);

    const float x[H] = {1.0f, -2.0f, 3.0f, 0.5f};
    const int32_t ids[2] = {0, 1};
    const int32_t kind[2] = {-1, -1};
    const float w[2] = {0.25f, 0.75f};
    std::vector<float> ref(2u * H, 0.0f);
    rem.set_eval_weights(w);
    CHECK(rem.begin(0, x, ids, 1, 2, kind, nullptr, err));
    CHECK(rem.finish(ref.data(), err));

    // 1. RST mid-finish with worker RAM intact + 1 rejected accept (exercises backoff + 0-missing fast path).
    const uint32_t loads_before = srv.load_calls.load();
    read_calls.store(0u);
    proxy.set_reject_next_accepts(1);
    std::atomic<bool> armed1{true};
    srv.set_eval_hook([&](uint32_t) {
        if (armed1.exchange(false)) {
            proxy.drop_active_connection(DropMode::Rst);
        }
    });
    std::vector<float> out1(2u * H, -99.0f);
    CHECK(rem.begin(0, x, ids, 1, 2, kind, nullptr, err));
    CHECK(rem.finish(out1.data(), err));
    CHECK(out1 == ref);
    CHECK(rem.plan_epoch() == 2ull);
    CHECK(srv.load_calls.load() == loads_before);
    CHECK(srv.last_reused.load() == 4u);
    CHECK(read_calls.load() == 0u);
    CHECK(rem.stats().reconnects_ok == 1u);

    // 2. Clean FIN mid-finish + wipe 1 expert (0, 1) -> reloads ONLY (0, 1).
    {
        std::lock_guard<std::mutex> lk(read_mu);
        read_log.clear();
    }
    read_calls.store(0u);
    std::atomic<bool> armed2{true};
    srv.set_eval_hook([&](uint32_t) {
        if (armed2.exchange(false)) {
            srv.wipe_expert(0u, 1u);
            proxy.drop_active_connection(DropMode::Fin);
        }
    });
    std::vector<float> out2(2u * H, -99.0f);
    CHECK(rem.begin(0, x, ids, 1, 2, kind, nullptr, err));
    CHECK(rem.finish(out2.data(), err));
    CHECK(out2 == ref);
    CHECK(rem.plan_epoch() == 3ull);
    CHECK(srv.last_reused.load() == 3u);
    CHECK(read_calls.load() == 1u);
    {
        std::lock_guard<std::mutex> lk(read_mu);
        CHECK(read_log.size() == 1u && read_log[0] == std::make_pair(0, 1));
    }
    CHECK(rem.stats().reconnects_ok == 2u);

    srv.set_eval_hook(nullptr);
    rem.close();
    proxy.stop();
    srv.stop();
}

void test_strata_decode_non_retriable_and_exhausted() {
    const auto secret = make_secret(0x30u);
    MockExpertServer srv(secret);
    CHECK(srv.start());
    FaultProxy proxy(srv.port());
    CHECK(proxy.start());

    constexpr int32_t L = 1, E = 2, H = 4, FF = 4;
    const auto b0 = make_blob(2.0f);
    AcrdRemoteConfig cfg{};
    cfg.addr = proxy.addr();
    cfg.secret_bytes.assign(secret.data(), secret.size());
    cfg.wire_dtype = kRemoteWireF32;
    cfg.io_timeout_secs = 5u;
    cfg.reconnect_max_attempts = 3u;

    AcrdRemoteExperts rem;
    std::string err;
    CHECK(rem.open_synthetic(
        cfg, L, E, H, FF, make_secret(0xB2u), make_specs(L), {{0, 0}},
        [&](int32_t, int32_t, uint8_t* dst) -> bool {
            std::memcpy(dst, b0.data(), kBlobBytes);
            return true;
        },
        err));

    const float x[H] = {1.0f, 1.0f, 1.0f, 1.0f};
    const int32_t ids[1] = {0};
    const int32_t kind[1] = {-1};
    std::vector<float> out(H, -77.0f);

    // 1. Remote returns -1 -> fail closed immediately with 0 reconnects; channel stays usable.
    srv.fail_next_eval.store(true);
    CHECK(rem.begin(0, x, ids, 1, 1, kind, nullptr, err));
    CHECK(!rem.finish(out.data(), err));
    CHECK(rem.stats().reconnects_ok == 0u && rem.stats().reconnects_failed == 0u);
    CHECK(out[0] == -77.0f); // output untouched on failure
    CHECK(rem.begin(0, x, ids, 1, 1, kind, nullptr, err));
    CHECK(rem.finish(out.data(), err));

    // 2. Worker drops format support on reconnect -> fail closed immediately on 1st hello.
    const uint32_t hellos_before = srv.hello_calls.load();
    std::atomic<bool> armed_fmt{true};
    srv.set_eval_hook([&](uint32_t) {
        if (armed_fmt.exchange(false)) {
            srv.drop_format_in_hello.store(true);
            proxy.drop_active_connection(DropMode::Rst);
        }
    });
    CHECK(rem.begin(0, x, ids, 1, 1, kind, nullptr, err));
    CHECK(!rem.finish(out.data(), err));
    CHECK(srv.hello_calls.load() == hellos_before + 1u);
    CHECK(rem.stats().reconnects_failed == 1u);
    CHECK(!rem.begin(0, x, ids, 1, 1, kind, nullptr, err)); // client torn down, stays fail-closed

    // 3. Exhausted retries when proxy rejects every connection.
    srv.drop_format_in_hello.store(false);
    srv.set_eval_hook(nullptr);
    cfg.reconnect_max_attempts = 2u; // backoff 100 + 300 = 400 ms
    CHECK(rem.open_synthetic(
        cfg, L, E, H, FF, make_secret(0xB2u), make_specs(L), {{0, 0}},
        [&](int32_t, int32_t, uint8_t* dst) -> bool {
            std::memcpy(dst, b0.data(), kBlobBytes);
            return true;
        },
        err));
    std::atomic<bool> armed_ex{true};
    srv.set_eval_hook([&](uint32_t) {
        if (armed_ex.exchange(false)) {
            proxy.set_drop_every_connection(true);
            proxy.drop_active_connection(DropMode::Rst);
        }
    });
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(rem.begin(0, x, ids, 1, 1, kind, nullptr, err));
    CHECK(!rem.finish(out.data(), err));
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(elapsed_ms >= 300 && elapsed_ms < 5000);
    CHECK(rem.stats().reconnects_failed == 1u);
    CHECK(!rem.begin(0, x, ids, 1, 1, kind, nullptr, err));

    srv.set_eval_hook(nullptr);
    rem.close();
    proxy.stop();
    srv.stop();
}

void test_strata_prefill_reconnect_0_missing_and_fail_closed_on_missing() {
    const auto secret = make_secret(0x50u);
    MockExpertServer srv(secret);
    srv.max_batch_tokens.store(32u);
    CHECK(srv.start());
    FaultProxy proxy(srv.port());
    CHECK(proxy.start());

    constexpr int32_t L = 1, E = 4, H = 4, FF = 4;
    std::vector<std::vector<uint8_t>> blobs(E);
    for (int32_t e = 0; e < E; ++e) blobs[static_cast<size_t>(e)] = make_blob(1.0f + static_cast<float>(e));

    std::atomic<uint32_t> read_calls{0};
    AcrdRemoteConfig cfg{};
    cfg.addr = proxy.addr();
    cfg.secret_bytes.assign(secret.data(), secret.size());
    cfg.wire_dtype = kRemoteWireF32;
    cfg.io_timeout_secs = 5u;
    cfg.remote_prefill = true;
    cfg.prefill_chunk = 32u;
    cfg.reconnect_max_attempts = 3u;

    AcrdRemoteExperts rem;
    std::string err;
    CHECK(rem.open_synthetic(
        cfg, L, E, H, FF, make_secret(0xC3u), make_specs(L), {{0, 0}, {0, 1}, {0, 2}, {0, 3}},
        [&](int32_t, int32_t e, uint8_t* dst) -> bool {
            read_calls.fetch_add(1u, std::memory_order_relaxed);
            std::memcpy(dst, blobs[static_cast<size_t>(e)].data(), kBlobBytes);
            return true;
        },
        err));

    // Single token with 8194 pairs -> 2 chunks (8192 + 2), chunk 1 has accumulate = true.
    constexpr size_t kNPairs = detail::kMaxRemotePrefillPairs + 2u;
    const float x[H] = {0.25f, -0.5f, 1.25f, 2.0f};
    std::vector<uint16_t> p_tok(kNPairs, 0u);
    std::vector<uint16_t> p_exp(kNPairs);
    std::vector<float> p_w(kNPairs, 0.001f);
    for (size_t i = 0; i < kNPairs; ++i) p_exp[i] = static_cast<uint16_t>(i % E);

    std::vector<float> ref(H, 0.0f);
    uint64_t rpcs = 0u;
    CHECK(rem.eval_prefill_weighted(
        0, x, 1u, p_tok.data(), p_exp.data(), p_w.data(), kNPairs, ref.data(), &rpcs, nullptr, nullptr, err));
    CHECK(rpcs == 2u);

    // 1. Drop RST on chunk 1 (accumulate = true) with worker RAM intact -> recovers, exact parity, 0 reload_blobs_.
    read_calls.store(0u);
    const uint32_t base1 = srv.eval_calls.load();
    std::atomic<bool> armed1{true};
    srv.set_eval_hook([&](uint32_t idx) {
        if (idx == base1 + 2u && armed1.exchange(false)) {
            proxy.drop_active_connection(DropMode::Rst);
        }
    });
    std::vector<float> out1(H, -55.0f);
    uint64_t rpcs1 = 0u;
    CHECK(rem.eval_prefill_weighted(
        0, x, 1u, p_tok.data(), p_exp.data(), p_w.data(), kNPairs, out1.data(), &rpcs1, nullptr, nullptr, err));
    CHECK(out1 == ref);
    CHECK(rpcs1 == 2u);
    CHECK(read_calls.load() == 0u);
    CHECK(rem.plan_epoch() == 2ull);

    // 2. Drop RST on chunk 1 AND wipe worker RAM -> fail closed WITHOUT calling reload_blobs_!
    read_calls.store(0u);
    const uint32_t base2 = srv.eval_calls.load();
    std::atomic<bool> armed2{true};
    srv.set_eval_hook([&](uint32_t idx) {
        if (idx == base2 + 2u && armed2.exchange(false)) {
            srv.wipe_all();
            proxy.drop_active_connection(DropMode::Rst);
        }
    });
    std::vector<float> out2(H, 0.0f);
    CHECK(!rem.eval_prefill_weighted(
        0, x, 1u, p_tok.data(), p_exp.data(), p_w.data(), kNPairs, out2.data(), nullptr, nullptr, nullptr, err));
    CHECK(read_calls.load() == 0u);
    CHECK(rem.plan_epoch() == 2ull);

    srv.set_eval_hook(nullptr);
    rem.close();
    proxy.stop();
    srv.stop();
}

void test_strata_secret_file_re_read_and_close_zeroize() {
    const auto s0 = make_secret(0x70u);
    const auto s1 = make_secret(0x90u);
    MockExpertServer srv(s1);
    CHECK(srv.start());
    FaultProxy proxy(srv.port());
    CHECK(proxy.start());

    const std::filesystem::path sec_path =
        std::filesystem::temp_directory_path() /
        ("accord_strata_reconnect_sec_" + std::to_string(srv.port()) + ".hex");
    {
        std::ofstream ofs(sec_path, std::ios::binary | std::ios::trunc);
        ofs << to_hex_64(s0) << "\n" << to_hex_64(s1) << "\n";
        CHECK(ofs.good());
    }
#if !defined(_WIN32)
    (void) ::chmod(sec_path.c_str(), 0600);
#endif
    struct FileGuard {
        std::filesystem::path p;
        ~FileGuard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } fguard{sec_path};

    // Part A: resolve_remote_secret_file_for_configs with 2 workers, open worker #1 (line index 1).
    std::vector<AcrdRemoteConfig> cfgs(2);
    cfgs[0].addr = "192.0.2.1:30552";
    cfgs[0].secret_file_path = sec_path.string();
    cfgs[1].addr = proxy.addr();
    cfgs[1].secret_file_path = sec_path.string();
    cfgs[1].wire_dtype = kRemoteWireF32;
    cfgs[1].io_timeout_secs = 5u;
    cfgs[1].reconnect_max_attempts = 2u;
    std::string err;
    CHECK(resolve_remote_secret_file_for_configs(cfgs, err));
    CHECK(cfgs[1].secret_file_path.empty());
    CHECK(cfgs[1].reconnect_secret_file_path == sec_path.string());
    CHECK(cfgs[1].secret_file_line_idx == 1u && cfgs[1].secret_file_n_workers == 2u);

    const auto blob = make_blob(3.0f);
    AcrdRemoteExperts rem;
    CHECK(rem.open_synthetic(
        cfgs[1], 1, 1, 4, 4, make_secret(0xD4u), make_specs(1), {{0, 0}},
        [&](int32_t, int32_t, uint8_t* dst) -> bool {
            std::memcpy(dst, blob.data(), kBlobBytes);
            return true;
        },
        err));
    // File-backed: raw secret bytes must NOT remain in heap after initial connect.
    CHECK(rem.config().secret_bytes.empty());

    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const int32_t ids[1] = {0};
    const int32_t kind[1] = {-1};
    std::vector<float> out(4, 0.0f);
    std::atomic<bool> armed{true};
    srv.set_eval_hook([&](uint32_t) {
        if (armed.exchange(false)) proxy.drop_active_connection(DropMode::Rst);
    });
    CHECK(rem.begin(0, x, ids, 1, 1, kind, nullptr, err));
    CHECK(rem.finish(out.data(), err));
    CHECK(rem.stats().reconnects_ok == 1u);
    rem.close();
    CHECK(rem.config().secret_bytes.empty());
    CHECK(rem.config().secret_file_path.empty());
    CHECK(rem.config().reconnect_secret_file_path.empty());

    // Part B: raw secret_bytes retained for reconnect and wiped on close().
    AcrdRemoteConfig raw_cfg{};
    raw_cfg.addr = proxy.addr();
    raw_cfg.secret_bytes.assign(s1.data(), s1.size());
    raw_cfg.wire_dtype = kRemoteWireF32;
    raw_cfg.io_timeout_secs = 5u;
    raw_cfg.reconnect_max_attempts = 2u;
    srv.set_eval_hook(nullptr);
    CHECK(rem.open_synthetic(
        raw_cfg, 1, 1, 4, 4, make_secret(0xD4u), make_specs(1), {{0, 0}},
        [&](int32_t, int32_t, uint8_t* dst) -> bool {
            std::memcpy(dst, blob.data(), kBlobBytes);
            return true;
        },
        err));
    CHECK(rem.config().secret_bytes.size() == 32u);
    rem.close();
    CHECK(rem.config().secret_bytes.empty());

    proxy.stop();
    srv.stop();
}

void test_strata_turn_swap_drop_recovers_or_rolls_back() {
    const auto secret = make_secret(0xB0u);
    MockExpertServer srv(secret);
    CHECK(srv.start());
    FaultProxy proxy(srv.port());
    CHECK(proxy.start());

    constexpr int32_t L = 1, E = 4, H = 4, FF = 4;
    std::vector<std::vector<uint8_t>> nvme(E);
    for (int32_t e = 0; e < E; ++e) nvme[static_cast<size_t>(e)] = make_blob(2.0f + static_cast<float>(e));

    // e=0 in Host RAM; e=1,2,3 remote.
    std::vector<uint8_t> host_slot = nvme[0];
    int32_t host_expert = 0;
    std::vector<int32_t> host_res(E, -1);

    AcrdRemoteConfig cfg{};
    cfg.addr = proxy.addr();
    cfg.secret_bytes.assign(secret.data(), secret.size());
    cfg.wire_dtype = kRemoteWireF32;
    cfg.io_timeout_secs = 5u;
    cfg.reconnect_max_attempts = 3u;

    AcrdRemoteExperts rem;
    std::string err;
    CHECK(rem.open_synthetic(
        cfg, L, E, H, FF, make_secret(0xE5u), make_specs(L), {{0, 1}, {0, 2}, {0, 3}},
        [&](int32_t, int32_t e, uint8_t* dst) -> bool {
            std::memcpy(dst, nvme[static_cast<size_t>(e)].data(), kBlobBytes);
            return true;
        },
        err));

    auto make_storage = [&]() -> TurnSwapHostStorage {
        TurnSwapHostStorage st{};
        st.can_swap = [&](int32_t, int32_t e_in, int32_t e_out) {
            return e_out == host_expert && e_in != host_expert;
        };
        st.host_slot_ptr = [&](int32_t, int32_t e_out) -> const uint8_t* {
            return (e_out == host_expert) ? host_slot.data() : nullptr;
        };
        st.read_nvme_blobs = [&](const int32_t*, const int32_t* es, uint8_t* const* dsts, size_t n) -> bool {
            for (size_t i = 0; i < n; ++i) std::memcpy(dsts[i], nvme[static_cast<size_t>(es[i])].data(), kBlobBytes);
            return true;
        };
        st.commit_host_slot = [&](int32_t, int32_t e_in, int32_t e_out, const uint8_t* src) -> bool {
            if (e_out != host_expert) return false;
            std::memcpy(host_slot.data(), src, kBlobBytes);
            host_expert = e_in;
            return true;
        };
        return st;
    };

    const float x[H] = {1.0f, 0.5f, -1.0f, 2.0f};
    const int32_t ids[1] = {1};
    const int32_t kind[1] = {-1};
    std::vector<float> ref(H, 0.0f);
    CHECK(rem.begin(0, x, ids, 1, 1, kind, nullptr, err));
    CHECK(rem.finish(ref.data(), err));

    // 1. Transient RST during turn_swap ExpertLoad -> reconnect + clean rollback, Host RAM untouched.
    const auto host_snap = host_slot;
    const auto res_snap = rem.residency();
    std::atomic<bool> armed_rb{true};
    srv.set_load_hook([&](uint32_t) {
        if (armed_rb.exchange(false)) proxy.drop_active_connection(DropMode::Rst);
    });
    TurnSwapReport rep1{};
    const std::vector<TurnSwapPair> pairs = {{0, 1, 0, 10.0f, 1.0f, 9.0f}};
    CHECK(!rem.turn_swap_with_storage(pairs, 1u, host_res, make_storage(), rep1, err));
    CHECK(rep1.rolled_back);
    CHECK(!rep1.degraded && !rem.degraded());
    CHECK(host_slot == host_snap && host_expert == 0);
    CHECK(rem.residency() == res_snap);
    CHECK(rem.holds(0, 1) && !rem.holds(0, 0));

    std::vector<float> out(H, 0.0f);
    CHECK(rem.begin(0, x, ids, 1, 1, kind, nullptr, err));
    CHECK(rem.finish(out.data(), err));
    CHECK(out == ref);

    // 2. Permanent outage during turn_swap ExpertLoad -> degraded = true, Host RAM untouched.
    std::atomic<bool> armed_deg{true};
    srv.set_load_hook([&](uint32_t) {
        if (armed_deg.exchange(false)) {
            proxy.set_drop_every_connection(true);
            proxy.drop_active_connection(DropMode::Rst);
        }
    });
    TurnSwapReport rep2{};
    CHECK(!rem.turn_swap_with_storage(pairs, 1u, host_res, make_storage(), rep2, err));
    CHECK(!rep2.rolled_back);
    CHECK(rep2.degraded && rem.degraded());
    CHECK(host_slot == host_snap && host_expert == 0);

    srv.set_load_hook(nullptr);
    rem.close();
    proxy.stop();
    srv.stop();
}

} // namespace

int main() {
    WsaGuard wsa;
    if (!wsa.ok) {
        std::fprintf(stderr, "remote_reconnect_loopback_test: WSAStartup failed\n");
        return 1;
    }
    test_strata_decode_reconnect_0_missing_and_reload();
    test_strata_decode_non_retriable_and_exhausted();
    test_strata_prefill_reconnect_0_missing_and_fail_closed_on_missing();
    test_strata_secret_file_re_read_and_close_zeroize();
    test_strata_turn_swap_drop_recovers_or_rolls_back();

    if (g_failures == 0) {
        std::printf("accord_remote_reconnect_loopback_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "accord_remote_reconnect_loopback_test: %d FAILURE(S)\n", g_failures);
    return 1;
}
