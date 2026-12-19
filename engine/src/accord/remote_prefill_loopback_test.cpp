// engine/src/accord/remote_prefill_loopback_test.cpp - Live loopback verification for
// Expert Fabric decode weighted reduce and chunked remote prefill against
// a real `accord-expert-worker` process over authenticated 127.0.0.1 TCP.
//
// MIT License.

#include "acrd_remote_experts.hpp"
#include "accord_wire.h"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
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
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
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

uint16_t pick_free_loopback_port() {
#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 0;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) {
        WSACleanup();
        return 0;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    uint16_t port = 0;
    if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
        int len = sizeof(addr);
        if (getsockname(s, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
            port = ntohs(addr.sin_port);
        }
    }
    closesocket(s);
    WSACleanup();
    return port;
#else
    int s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 0;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    uint16_t port = 0;
    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
        socklen_t len = sizeof(addr);
        if (::getsockname(s, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
            port = ntohs(addr.sin_port);
        }
    }
    ::close(s);
    return port;
#endif
}

struct WorkerProcess {
#if defined(_WIN32)
    PROCESS_INFORMATION pi{};
    bool running = false;

    static bool needs_expert_worker_flag(const std::string& exe_path) {
        const std::string base = std::filesystem::path(exe_path).filename().string();
        return base.rfind("accord-engine-", 0) == 0;
    }

    bool start(const std::string& exe_path, const std::string& listen_addr, const std::string& secret_file) {
        std::string cmd = "\"" + exe_path + "\"" +
                          (needs_expert_worker_flag(exe_path) ? " --accord-expert-worker" : "") +
                          " --listen " + listen_addr +
                          " --threads 4 --max-ram-gib 0.5 --secret-file \"" + secret_file + "\"" +
                          " --io-timeout-secs 30";
        std::vector<char> mutable_cmd(cmd.begin(), cmd.end());
        mutable_cmd.push_back('\0');
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        if (!CreateProcessA(
                exe_path.c_str(),
                mutable_cmd.data(),
                nullptr, nullptr, FALSE,
                CREATE_NO_WINDOW,
                nullptr, nullptr,
                &si, &pi)) {
            std::fprintf(stderr, "remote_prefill_loopback_test: CreateProcessA failed (%lu) for %s\n",
                         static_cast<unsigned long>(GetLastError()), exe_path.c_str());
            return false;
        }
        running = true;
        return true;
    }

    void stop() {
        if (!running) return;
        TerminateProcess(pi.hProcess, 0);
        WaitForSingleObject(pi.hProcess, 5000);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        running = false;
    }
#else
    pid_t pid = -1;

    static bool needs_expert_worker_flag(const std::string& exe_path) {
        const std::string base = std::filesystem::path(exe_path).filename().string();
        return base.rfind("accord-engine-", 0) == 0;
    }

    bool start(const std::string& exe_path, const std::string& listen_addr, const std::string& secret_file) {
        pid = ::fork();
        if (pid < 0) return false;
        if (pid == 0) {
            if (needs_expert_worker_flag(exe_path)) {
                ::execl(exe_path.c_str(), exe_path.c_str(),
                        "--accord-expert-worker",
                        "--listen", listen_addr.c_str(),
                        "--threads", "4",
                        "--max-ram-gib", "0.5",
                        "--secret-file", secret_file.c_str(),
                        "--io-timeout-secs", "30",
                        static_cast<char*>(nullptr));
            } else {
                ::execl(exe_path.c_str(), exe_path.c_str(),
                        "--listen", listen_addr.c_str(),
                        "--threads", "4",
                        "--max-ram-gib", "0.5",
                        "--secret-file", secret_file.c_str(),
                        "--io-timeout-secs", "30",
                        static_cast<char*>(nullptr));
            }
            ::_exit(127);
        }
        return true;
    }

    void stop() {
        if (pid <= 0) return;
        ::kill(pid, SIGTERM);
        int status = 0;
        ::waitpid(pid, &status, 0);
        pid = -1;
    }
#endif
    ~WorkerProcess() { stop(); }
};

void fill_synthetic_q8_matrix(std::vector<uint8_t>& buf, int64_t cols, int64_t rows, uint32_t seed) {
    constexpr int kQ8_0 = 8;
    const auto* ti = strata::quant::type_info(kQ8_0);
    const size_t rb = strata::quant::row_bytes(kQ8_0, cols);
    const size_t nb = static_cast<size_t>(cols / ti->blck);
    const size_t bb = ti->bytes;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (uint8_t& b : buf) {
        seed = seed * 1664525u + 1013904223u;
        b = static_cast<uint8_t>(seed >> 24);
    }
    constexpr uint8_t d_lo = 0x00u;
    constexpr uint8_t d_hi = 0x24u;
    for (int64_t r = 0; r < rows; ++r) {
        for (size_t k = 0; k < nb; ++k) {
            uint8_t* blk = buf.data() + static_cast<size_t>(r) * rb + k * bb;
            blk[0] = d_lo;
            blk[1] = d_hi;
        }
    }
}

std::vector<uint8_t> make_expert_blob(const strata::kernels::cpu::NativeFmt& fmt, int32_t layer, int32_t expert) {
    std::vector<uint8_t> blob(fmt.bytes, 0u);
    std::vector<uint8_t> g, u, d;
    const uint32_t base_seed = static_cast<uint32_t>(layer * 1009 + expert * 97 + 29);
    fill_synthetic_q8_matrix(g, fmt.n_embd, fmt.n_ff, base_seed + 1u);
    fill_synthetic_q8_matrix(u, fmt.n_embd, fmt.n_ff, base_seed + 2u);
    fill_synthetic_q8_matrix(d, fmt.n_ff, fmt.n_embd, base_seed + 3u);
    std::memcpy(blob.data(), g.data(), g.size());
    std::memcpy(blob.data() + fmt.up_off, u.data(), u.size());
    std::memcpy(blob.data() + fmt.down_off, d.data(), d.size());
    return blob;
}

double rel_l2_error(const std::vector<float>& actual, const std::vector<float>& ref) {
    if (actual.size() != ref.size()) return 1e9;
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(actual[i]) - static_cast<double>(ref[i]);
        err2 += d * d;
        ref2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(err2) / std::max(1e-12, std::sqrt(ref2));
}

} // namespace

int main(int argc, char** argv) {
    std::string worker_exe;
    if (argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0') {
        worker_exe = argv[1];
    } else {
        worker_exe = get_env_copy("ACCORD_EXPERT_WORKER_EXE");
    }
    if (worker_exe.empty()) {
        std::fprintf(stderr, "Usage: %s <path-to-accord-expert-worker>\n", argv[0]);
        return 2;
    }

    const uint16_t port = pick_free_loopback_port();
    CHECK(port != 0);
    if (port == 0) return 1;

    const std::string addr = "127.0.0.1:" + std::to_string(port);
    const std::string secret_hex = "0123456789abcdef0123456789abcdef1032547698badcfe1032547698badcfe";
    const std::filesystem::path secret_path =
        std::filesystem::temp_directory_path() / ("accord_remote_prefill_secret_" + std::to_string(port) + ".hex");
    {
        std::ofstream ofs(secret_path, std::ios::binary | std::ios::trunc);
        ofs << secret_hex << "\n";
        if (!ofs.good()) {
            std::fprintf(stderr, "remote_prefill_loopback_test: failed to write temp secret file\n");
            return 1;
        }
    }
#if !defined(_WIN32)
    (void) ::chmod(secret_path.c_str(), 0600);
#endif
    struct TempFileGuard {
        std::filesystem::path p;
        ~TempFileGuard() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } secret_guard{secret_path};

    WorkerProcess worker;
    if (!worker.start(worker_exe, addr, secret_path.string())) {
        return 1;
    }

    // Synthetic 2-layer x 16-expert Q8_0/Q8_0 model (256x64):
    //   e=0..3: local VRAM/RAM
    //   e=4..15: remote-held on worker (12 experts/layer -> exercises multi-expert grouped micro-GEMM!)
    constexpr int32_t L = 2;
    constexpr int32_t E = 16;
    constexpr int32_t H = 256;
    constexpr int32_t FF = 64;
    constexpr int kQ8_0 = 8;

    strata::kernels::cpu::NativeFmt fmt{};
    std::string ferr;
    CHECK(strata::kernels::cpu::native_fmt(kQ8_0, kQ8_0, H, FF, fmt, ferr));
    if (g_failures > 0) return 1;

    std::vector<std::vector<uint8_t>> blobs(static_cast<size_t>(L * E));
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t e = 0; e < E; ++e) {
            blobs[static_cast<size_t>(l * E + e)] = make_expert_blob(fmt, l, e);
        }
    }

    std::vector<int32_t> host_res(static_cast<size_t>(L * E), -1);
    std::vector<std::pair<int32_t, int32_t>> remote_list;
    for (int32_t l = 0; l < L; ++l) {
        host_res[static_cast<size_t>(l * E + 0)] = l * 2;
        host_res[static_cast<size_t>(l * E + 1)] = l * 2 + 1;
        for (int32_t e = 4; e < E; ++e) {
            remote_list.emplace_back(l, e);
        }
    }

    std::array<uint8_t, 32> model_hash{};
    for (size_t i = 0; i < 32; ++i) model_hash[i] = static_cast<uint8_t>(0x5Au ^ static_cast<uint8_t>(i));

    std::vector<AcrdRemoteExperts::SyntheticLayerSpec> specs(static_cast<size_t>(L));
    for (int32_t l = 0; l < L; ++l) {
        specs[static_cast<size_t>(l)] = AcrdRemoteExperts::SyntheticLayerSpec{
            static_cast<uint32_t>(kQ8_0),
            static_cast<uint32_t>(kQ8_0),
            static_cast<uint32_t>(kQ8_0),
            static_cast<uint64_t>(fmt.up_off),
            static_cast<uint64_t>(fmt.down_off),
            static_cast<uint64_t>(fmt.bytes),
        };
    }

    // Local CPU reference evaluator (exact 1-expert Strata pool kernel).
    strata::kernels::cpu::ExpertPool ref_pool(1, /*pin=*/false, /*host_works=*/true);
    auto eval_local_ref_one = [&](int32_t l, int32_t e, const float* x_row, std::vector<float>& out) {
        out.assign(static_cast<size_t>(H), 0.0f);
        std::vector<uint8_t> nact(strata::kernels::cpu::kNativeActBytes + 64, 0u);
        uint8_t* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(nact.data()) + 63u) & ~uintptr_t{63});
        strata::kernels::cpu::native_quant_act(fmt, x_row, aligned);
        strata::kernels::cpu::ExpertJobMulti job{};
        job.blob = blobs[static_cast<size_t>(l * E + e)].data();
        job.nt = 1;
        job.nact[0] = aligned;
        job.out[0] = out.data();
        ref_pool.run_split_multi_native(fmt, &job, 1);
    };

    auto open_client = [&](AcrdRemoteExperts& rem, uint8_t wire_dtype,
                           bool remote_prefill, uint32_t prefill_chunk) -> bool {
        AcrdRemoteConfig cfg{};
        cfg.addr = addr;
        cfg.secret_file_path = secret_path.string();
        cfg.wire_dtype = wire_dtype;
        cfg.io_timeout_secs = 15;
        cfg.remote_prefill = remote_prefill;
        cfg.prefill_chunk = prefill_chunk;
        std::string err;
        for (int attempt = 0; attempt < 40; ++attempt) {
            if (rem.open_synthetic(
                    cfg, L, E, H, FF, model_hash, specs, remote_list,
                    [&](int32_t l, int32_t e, uint8_t* dst) -> bool {
                        std::memcpy(dst, blobs[static_cast<size_t>(l * E + e)].data(), fmt.bytes);
                        return true;
                    },
                    err)) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        std::fprintf(stderr, "remote_prefill_loopback_test: open_synthetic failed: %s\n", err.c_str());
        return false;
    };

    // -----------------------------------------------------------------------
    // Test 1: Default (remote_prefill=0) -> unified weighted-reduce Decode active
    // -----------------------------------------------------------------------
    {
        AcrdRemoteExperts rem;
        CHECK(open_client(rem, kRemoteWireF32, /*remote_prefill=*/false, 512u));
        if (g_failures > 0) return 1;
        CHECK(rem.supports_weighted_reduce());
        CHECK(!rem.supports_remote_prefill());

        constexpr int64_t T = 4;
        constexpr int64_t K = 4;
        std::vector<float> X(static_cast<size_t>(T * H));
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i + 1) * 0.07f);
        const int32_t ids[T * K] = {
            0, 4, 7, 11,
            1, 4, 8, 12,
            2, 5, 8, 13,
            3, 6, 9, 14,
        };
        const int32_t kind[T * K] = {
            0, -1, -1, -1,
            0, -1, -1, -1,
            -1, -1, -1, -1,
            -1, -1, -1, -1,
        };
        const float w[T * K] = {
            0.25f, 0.25f, 0.30f, 0.20f,
            0.10f, 0.40f, 0.35f, 0.15f,
            0.20f, 0.30f, 0.25f, 0.25f,
            0.15f, 0.20f, 0.45f, 0.20f,
        };
        std::vector<float> out(static_cast<size_t>(T * K * H), -123.0f);
        std::string err;
        rem.set_eval_weights(w);
        CHECK(rem.begin(0, X.data(), ids, T, K, kind, host_res.data(), err));
        CHECK(rem.finish(out.data(), err));
        rem.set_eval_weights(nullptr);
        CHECK(rem.stats().weighted_dispatches == 1u);

        std::vector<float> combined_got(static_cast<size_t>(T * H), 0.0f);
        std::vector<float> combined_ref(static_cast<size_t>(T * H), 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < K; ++k) {
                const int64_t slot = t * K + k;
                if (!rem.owns(slot)) continue;
                std::vector<float> ref_row;
                eval_local_ref_one(0, ids[slot], X.data() + static_cast<size_t>(t * H), ref_row);
                for (int32_t d = 0; d < H; ++d) {
                    combined_got[static_cast<size_t>(t * H + d)] +=
                        w[slot] * out[static_cast<size_t>(slot * H + d)];
                    combined_ref[static_cast<size_t>(t * H + d)] +=
                        w[slot] * ref_row[static_cast<size_t>(d)];
                }
            }
        }
        const double rel = rel_l2_error(combined_got, combined_ref);
        std::printf("  [default unified weighted F32] rel_l2=%.3e\n", rel);
        CHECK(rel < 1e-4);
        rem.close();
    }

    // -----------------------------------------------------------------------
    // Test 2: Weighted Reduce Decode parity (F32 < 1e-4, Q8_0 < 1e-2)
    // -----------------------------------------------------------------------
    for (int mode = 0; mode < 2; ++mode) {
        const uint8_t wire = (mode == 0) ? kRemoteWireF32 : kRemoteWireQ8_0;
        const double tol = (mode == 0) ? 1e-4 : 1e-2;
        const char* label = (mode == 0) ? "F32" : "Q8_0";

        AcrdRemoteExperts rem;
        CHECK(open_client(rem, wire, /*remote_prefill=*/false, 512u));
        if (g_failures > 0) return 1;
        CHECK(rem.supports_weighted_reduce());
        CHECK(!rem.supports_remote_prefill());

        // 5-token verify window with overlapping remote experts + mixed local VRAM/RAM slots
        constexpr int64_t T = 5;
        constexpr int64_t K = 4;
        std::vector<float> X(static_cast<size_t>(T * H));
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::cos(static_cast<float>(i + 3) * 0.05f);
        const int32_t ids[T * K] = {
            0, 4, 7, 11,  // 3 remote experts
            1, 4, 8, 4,   // overlapping remote experts + local VRAM
            0, 1, 2, 3,   // 0 remote experts (token skipped!)
            5, 9, 12, 15, // 4 remote experts
            6, 2, 10, 14, // 3 remote experts
        };
        const int32_t kind[T * K] = {
            0, -1, -1, -1,
            0, -1, -1, -1,
            0,  0, -1, -1,
            -1, -1, -1, -1,
            -1, -1, -1, -1,
        };
        const float w[T * K] = {
            0.30f, 0.15f, 0.45f, 0.10f,
            0.25f, 0.35f, 0.25f, 0.15f,
            0.25f, 0.25f, 0.25f, 0.25f,
            0.05f, 0.60f, 0.20f, 0.15f,
            0.12f, 0.40f, 0.38f, 0.10f,
        };

        // Zeroed buffer as expert_pool_dispatch_multi does for kind==2 slots
        std::vector<float> out(static_cast<size_t>(T * K * H), 0.0f);
        std::string err;
        rem.set_eval_weights(w);
        CHECK(rem.begin(1, X.data(), ids, T, K, kind, host_res.data(), err));
        CHECK(rem.finish(out.data(), err));
        rem.set_eval_weights(nullptr);
        CHECK(rem.stats().weighted_dispatches == 1u);

        // Simulate native_moe_combine_multi: sum_k w[t,k] * out[t*K + k] over remote-owned slots
        std::vector<float> combined_got(static_cast<size_t>(T * H), 0.0f);
        std::vector<float> combined_ref(static_cast<size_t>(T * H), 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < K; ++k) {
                const int64_t slot = t * K + k;
                if (!rem.owns(slot)) continue;
                std::vector<float> ref_row;
                eval_local_ref_one(1, ids[slot], X.data() + static_cast<size_t>(t * H), ref_row);
                for (int32_t d = 0; d < H; ++d) {
                    combined_got[static_cast<size_t>(t * H + d)] +=
                        w[slot] * out[static_cast<size_t>(slot * H + d)];
                    combined_ref[static_cast<size_t>(t * H + d)] +=
                        w[slot] * ref_row[static_cast<size_t>(d)];
                }
            }
        }
        const double rel = rel_l2_error(combined_got, combined_ref);
        std::printf("  [decode weighted_reduce %s] rel_l2=%.3e (tol=%.1e)\n", label, rel, tol);
        CHECK(rel < tol);
        rem.close();
    }

    // -----------------------------------------------------------------------
    // Test 3: Remote Prefill chunked eval_prefill_weighted parity (F32 & Q8_0)
    //   Multi-token chunk T=160 with prefill_chunk=64 -> 3 RPC sub-chunks,
    //   mixed local + remote experts, sparse inactive tokens, plus A=0 0-RTT skip!
    // -----------------------------------------------------------------------
    for (int mode = 0; mode < 2; ++mode) {
        const uint8_t wire = (mode == 0) ? kRemoteWireF32 : kRemoteWireQ8_0;
        const double tol = (mode == 0) ? 1e-4 : 1e-2;
        const char* label = (mode == 0) ? "F32" : "Q8_0";

        AcrdRemoteExperts rem;
        CHECK(open_client(rem, wire, /*remote_prefill=*/true, /*prefill_chunk=*/64u));
        if (g_failures > 0) return 1;
        CHECK(rem.supports_weighted_reduce());
        CHECK(rem.supports_remote_prefill());
        CHECK(rem.remote_prefill_chunk_max() == 64);

        constexpr int32_t T = 160;
        constexpr int32_t K = 6;
        std::vector<float> X_all(static_cast<size_t>(T * H));
        for (size_t i = 0; i < X_all.size(); ++i) {
            X_all[i] = std::sin(static_cast<float>(i + 7) * 0.031f);
        }

        // Route T tokens across local (0..3) and remote (4..15); every 5th token hits ONLY local experts!
        std::vector<int32_t> active_tokens;
        std::vector<int32_t> tok_to_act(static_cast<size_t>(T), -1);
        std::vector<uint16_t> pair_act;
        std::vector<uint16_t> pair_exp;
        std::vector<float> pair_w;

        std::vector<float> ref_full(static_cast<size_t>(T * H), 0.0f);
        std::vector<float> local_full(static_cast<size_t>(T * H), 0.0f);
        std::vector<float> ref_row;

        for (int32_t t = 0; t < T; ++t) {
            for (int32_t k = 0; k < K; ++k) {
                int32_t e = (t % 5 == 0) ? (k % 4) : ((t * 3 + k * 5) % E);
                const float wt = 0.08f + 0.04f * static_cast<float>((t + k) % 7);
                eval_local_ref_one(0, e, X_all.data() + static_cast<size_t>(t * H), ref_row);
                for (int32_t d = 0; d < H; ++d) {
                    ref_full[static_cast<size_t>(t * H + d)] += wt * ref_row[static_cast<size_t>(d)];
                }
                if (rem.holds(0, e)) {
                    int32_t a = tok_to_act[static_cast<size_t>(t)];
                    if (a < 0) {
                        a = static_cast<int32_t>(active_tokens.size());
                        tok_to_act[static_cast<size_t>(t)] = a;
                        active_tokens.push_back(t);
                    }
                    pair_act.push_back(static_cast<uint16_t>(a));
                    pair_exp.push_back(static_cast<uint16_t>(e));
                    pair_w.push_back(wt);
                } else {
                    for (int32_t d = 0; d < H; ++d) {
                        local_full[static_cast<size_t>(t * H + d)] += wt * ref_row[static_cast<size_t>(d)];
                    }
                }
            }
        }

        const int32_t A = static_cast<int32_t>(active_tokens.size());
        CHECK(A == 128); // 160 - 32 local-only tokens -> 128 active tokens = 2 exact 64-token chunks!
        std::vector<float> X_act(static_cast<size_t>(A * H));
        for (int32_t a = 0; a < A; ++a) {
            std::memcpy(X_act.data() + static_cast<size_t>(a * H),
                        X_all.data() + static_cast<size_t>(active_tokens[static_cast<size_t>(a)] * H),
                        static_cast<size_t>(H) * sizeof(float));
        }

        std::vector<float> out_act(static_cast<size_t>(A * H), 0.0f);
        uint64_t rpcs = 0, compute_us = 0, wall_us = 0;
        std::string err;
        CHECK(rem.eval_prefill_weighted(
            /*layer=*/0, X_act.data(), static_cast<uint32_t>(A),
            pair_act.data(), pair_exp.data(), pair_w.data(), pair_exp.size(),
            out_act.data(), &rpcs, &compute_us, &wall_us, err));
        CHECK(rpcs == 2u); // 128 / 64 = 2 sub-chunk RPCs

        // Scatter-add remote sums into local_full (same math as moe_combine_peer)
        std::vector<float> combined_full = local_full;
        for (int32_t a = 0; a < A; ++a) {
            const int32_t tok = active_tokens[static_cast<size_t>(a)];
            for (int32_t d = 0; d < H; ++d) {
                combined_full[static_cast<size_t>(tok * H + d)] += out_act[static_cast<size_t>(a * H + d)];
            }
        }
        const double rel = rel_l2_error(combined_full, ref_full);
        std::printf("  [prefill chunked %s] T=%d A=%d pairs=%zu rpcs=%llu rel_l2=%.3e (tol=%.1e)\n",
                    label, T, A, pair_exp.size(), static_cast<unsigned long long>(rpcs), rel, tol);
        CHECK(rel < tol);

        // Verify A=0 / pairs=0 is a 0-RTT no-op
        uint64_t z_rpcs = 0u;
        CHECK(rem.eval_prefill_weighted(0, nullptr, 0u, nullptr, nullptr, nullptr, 0u,
                                        nullptr, &z_rpcs, nullptr, nullptr, err));
        CHECK(z_rpcs == 0u);

        // Verify out-of-range layer returns clean error (no silent NaN/zero)
        CHECK(!rem.eval_prefill_weighted(
            /*layer=*/99, X_act.data(), static_cast<uint32_t>(A),
            pair_act.data(), pair_exp.data(), pair_w.data(), pair_exp.size(),
            out_act.data(), &z_rpcs, nullptr, nullptr, err));
        CHECK(!err.empty());

        rem.close();
    }

    worker.stop();

    // -----------------------------------------------------------------------
    // Test 3b: `eval_remote_prefill_tiers` pre-validation guards (zero dispatch on error)
    // -----------------------------------------------------------------------
    {
        struct CountingStubTier final : public strata::core::IRemoteExpertTier {
            std::atomic<int> calls{0};
            bool holds(int64_t, int32_t) const override { return true; }
            bool begin(int64_t, const float*, const int32_t*, int64_t, int64_t,
                       const int32_t*, const int32_t*, std::string&) override { return true; }
            bool owns(int64_t) const override { return false; }
            bool finish(float*, std::string&) override { return true; }
            bool optimized_decode() const override { return false; }
            bool eval_prefill_weighted(
                int64_t, const float*, uint32_t n_active,
                const uint16_t*, const uint16_t*, const float*, size_t,
                float* out_active_sums, uint64_t* out_rpcs, uint64_t* out_compute_us,
                uint64_t* out_wall_us, std::string&) override {
                calls.fetch_add(1, std::memory_order_relaxed);
                (void) n_active;
                (void) out_active_sums;
                if (out_rpcs) *out_rpcs = 1u;
                if (out_compute_us) *out_compute_us = 0u;
                if (out_wall_us) *out_wall_us = 0u;
                return true;
            }
        };

        CountingStubTier t0, t1;
        std::vector<strata::core::IRemoteExpertTier*> tiers = {&t0, &t1};
        std::vector<float> x_buf(8, 1.0f);
        std::vector<float> sum_buf(8, 0.0f);

        auto make_valid_req = [](size_t tid) {
            strata::core::RemotePrefillTierReq r;
            r.tier_idx = tid;
            r.active_tokens = {0};
            r.x_row_idx = {0};
            r.tok_idx = {0};
            r.exp_id = {0};
            r.weight = {1.0f};
            return r;
        };

        auto expect_reject = [&](const std::vector<strata::core::IRemoteExpertTier*>& ts,
                                 const std::vector<strata::core::RemotePrefillTierReq>& rs,
                                 const float* xp, float* sp, int64_t T_arg, int64_t N_arg) {
            t0.calls.store(0);
            t1.calls.store(0);
            int64_t rpcs = 0;
            double cmp = 0.0;
            std::string err;
            CHECK(!strata::core::eval_remote_prefill_tiers(
                ts, rs, 0, T_arg, N_arg, xp, sp, rpcs, cmp, err, /*allow_parallel=*/true));
            CHECK(!err.empty());
            CHECK(t0.calls.load() == 0 && t1.calls.load() == 0);
        };

        // Duplicate tier_idx
        expect_reject(tiers, {make_valid_req(0), make_valid_req(0)}, x_buf.data(), sum_buf.data(), 2, 4);

        // Aliased tier pointer at different indices
        std::vector<strata::core::IRemoteExpertTier*> aliased_tiers = {&t0, &t0};
        expect_reject(aliased_tiers, {make_valid_req(0), make_valid_req(1)}, x_buf.data(), sum_buf.data(), 2, 4);

        // Null rem_x_host with non-empty active_tokens and N > 0
        expect_reject(tiers, {make_valid_req(0)}, nullptr, sum_buf.data(), 2, 4);

        // Negative x_row_idx
        {
            auto r = make_valid_req(0);
            r.x_row_idx = {-1};
            expect_reject(tiers, {r}, x_buf.data(), sum_buf.data(), 2, 4);
        }

        // Out-of-range active_tokens (< 0 and >= T)
        {
            auto r_neg = make_valid_req(0);
            r_neg.active_tokens = {-1};
            expect_reject(tiers, {r_neg}, x_buf.data(), sum_buf.data(), 2, 4);

            auto r_oob = make_valid_req(0);
            r_oob.active_tokens = {2};
            expect_reject(tiers, {r_oob}, x_buf.data(), sum_buf.data(), 2, 4);
        }

        // Mismatched pair lengths and x_row_idx size
        {
            auto r_tok = make_valid_req(0);
            r_tok.tok_idx.push_back(0);
            expect_reject(tiers, {r_tok}, x_buf.data(), sum_buf.data(), 2, 4);

            auto r_wt = make_valid_req(0);
            r_wt.weight.clear();
            expect_reject(tiers, {r_wt}, x_buf.data(), sum_buf.data(), 2, 4);

            auto r_xrow = make_valid_req(0);
            r_xrow.x_row_idx = {0, 1};
            expect_reject(tiers, {r_xrow}, x_buf.data(), sum_buf.data(), 2, 4);
        }

        // N == 0 with null pointers must not call memcpy(..., nullptr, 0)
        {
            t0.calls.store(0);
            int64_t rpcs = 0;
            double cmp = 0.0;
            std::string err;
            auto r0 = make_valid_req(0);
            r0.x_row_idx.clear();
            CHECK(strata::core::eval_remote_prefill_tiers(
                tiers, {r0}, 0, /*T=*/2, /*N=*/0, nullptr, nullptr, rpcs, cmp, err, /*allow_parallel=*/true));
            CHECK(t0.calls.load() == 1);
        }
    }

    // -----------------------------------------------------------------------
    // Test 3c: `eval_remote_prefill_tiers` per-tier telemetry (`RemotePrefillTierStats`)
    //   Verifies exact rpcs/pairs/active_tokens/compute_us/wall_us, slowest marking
    //   (strict max, tie, single-tier), and clean clearing on empty reqs or error.
    // -----------------------------------------------------------------------
    {
        struct TimedStubTier final : public strata::core::IRemoteExpertTier {
            uint64_t stub_rpcs = 1;
            uint64_t stub_compute_us = 0;
            uint64_t stub_wall_us = 0;
            float stub_fill = 0.0f;
            bool should_fail = false;
            TimedStubTier(uint64_t rpcs, uint64_t comp_us, uint64_t wall_us, float fill, bool fail = false)
                : stub_rpcs(rpcs), stub_compute_us(comp_us), stub_wall_us(wall_us),
                  stub_fill(fill), should_fail(fail) {}
            bool holds(int64_t, int32_t) const override { return true; }
            bool begin(int64_t, const float*, const int32_t*, int64_t, int64_t,
                       const int32_t*, const int32_t*, std::string&) override { return true; }
            bool owns(int64_t) const override { return false; }
            bool finish(float*, std::string&) override { return true; }
            bool optimized_decode() const override { return false; }
            bool eval_prefill_weighted(
                int64_t, const float*, uint32_t n_active,
                const uint16_t*, const uint16_t*, const float*, size_t,
                float* out_active_sums, uint64_t* out_rpcs, uint64_t* out_compute_us,
                uint64_t* out_wall_us, std::string& err) override {
                if (should_fail) {
                    err = "stub tier failure";
                    return false;
                }
                if (out_active_sums != nullptr) {
                    for (uint32_t i = 0; i < n_active * 4u; ++i) {
                        out_active_sums[i] = stub_fill;
                    }
                }
                if (out_rpcs) *out_rpcs = stub_rpcs;
                if (out_compute_us) *out_compute_us = stub_compute_us;
                if (out_wall_us) *out_wall_us = stub_wall_us;
                return true;
            }
        };

        TimedStubTier s0{1u, 800u, 1200u, 1.0f, false};
        TimedStubTier s1{2u, 3900u, 4500u, 2.0f, false};
        TimedStubTier s2{1u, 1500u, 2100u, 4.0f, false};
        std::vector<strata::core::IRemoteExpertTier*> stub_tiers = {&s0, &s1, &s2};

        std::vector<strata::core::RemotePrefillTierReq> stub_reqs(3);
        stub_reqs[0].tier_idx = 0;
        stub_reqs[0].active_tokens = {0, 2};
        stub_reqs[0].x_row_idx = {0, 1};
        stub_reqs[0].tok_idx = {0, 0, 1};
        stub_reqs[0].exp_id = {4, 5, 6};
        stub_reqs[0].weight = {0.5f, 0.25f, 0.25f};

        stub_reqs[1].tier_idx = 1;
        stub_reqs[1].active_tokens = {0, 1, 2};
        stub_reqs[1].x_row_idx = {0, 1, 2};
        stub_reqs[1].tok_idx = {0, 1, 1, 2, 2};
        stub_reqs[1].exp_id = {8, 8, 9, 10, 11};
        stub_reqs[1].weight = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f};

        stub_reqs[2].tier_idx = 2;
        stub_reqs[2].active_tokens = {1};
        stub_reqs[2].x_row_idx = {1};
        stub_reqs[2].tok_idx = {0};
        stub_reqs[2].exp_id = {12};
        stub_reqs[2].weight = {1.0f};

        std::vector<float> sx(12, 1.0f);
        std::vector<float> ssum(12, 0.0f);

        for (int par = 0; par < 2; ++par) {
            const bool allow_par = (par == 1);
            int64_t rpcs = 0;
            double cmp_ms = 0.0;
            std::string err;
            std::vector<strata::core::RemotePrefillTierStats> st;
            // Pre-seed stale entry to ensure eval_remote_prefill_tiers clears on entry.
            st.push_back(strata::core::RemotePrefillTierStats{99u, 99, 99, 99u, 99u, 99u, true});
            CHECK(strata::core::eval_remote_prefill_tiers(
                stub_tiers, stub_reqs, /*layer=*/0, /*T=*/3, /*N=*/4,
                sx.data(), ssum.data(), rpcs, cmp_ms, err, allow_par, &st));
            CHECK(rpcs == 4);
            CHECK(std::fabs(cmp_ms - 6.2) < 1e-9);
            CHECK(st.size() == 3u);
            if (st.size() == 3u) {
                CHECK(st[0].tier_idx == 0u && st[0].active_tokens == 2 && st[0].pairs == 3 &&
                      st[0].rpcs == 1u && st[0].compute_us == 800u && st[0].wall_us == 1200u && !st[0].was_slowest);
                CHECK(st[1].tier_idx == 1u && st[1].active_tokens == 3 && st[1].pairs == 5 &&
                      st[1].rpcs == 2u && st[1].compute_us == 3900u && st[1].wall_us == 4500u && st[1].was_slowest);
                CHECK(st[2].tier_idx == 2u && st[2].active_tokens == 1 && st[2].pairs == 1 &&
                      st[2].rpcs == 1u && st[2].compute_us == 1500u && st[2].wall_us == 2100u && !st[2].was_slowest);
            }
        }

        // Tie for slowest (tier 0 and tier 2 both at 3000 us > tier 1 at 1000 us)
        s0.stub_wall_us = 3000u;
        s1.stub_wall_us = 1000u;
        s2.stub_wall_us = 3000u;
        {
            int64_t rpcs = 0;
            double cmp_ms = 0.0;
            std::string err;
            std::vector<strata::core::RemotePrefillTierStats> st;
            CHECK(strata::core::eval_remote_prefill_tiers(
                stub_tiers, stub_reqs, 0, 3, 4, sx.data(), ssum.data(),
                rpcs, cmp_ms, err, /*allow_parallel=*/true, &st));
            CHECK(st.size() == 3u);
            if (st.size() == 3u) {
                CHECK(st[0].was_slowest && !st[1].was_slowest && st[2].was_slowest);
            }
        }

        // Single active tier -> marked slowest
        {
            int64_t rpcs = 0;
            double cmp_ms = 0.0;
            std::string err;
            std::vector<strata::core::RemotePrefillTierStats> st;
            CHECK(strata::core::eval_remote_prefill_tiers(
                stub_tiers, {stub_reqs[2]}, 0, 3, 4, sx.data(), ssum.data(),
                rpcs, cmp_ms, err, /*allow_parallel=*/true, &st));
            CHECK(st.size() == 1u && st[0].tier_idx == 2u && st[0].was_slowest);

            // Empty reqs -> clears out_tier_stats
            std::vector<strata::core::RemotePrefillTierReq> empty_reqs;
            CHECK(strata::core::eval_remote_prefill_tiers(
                stub_tiers, empty_reqs, 0, 3, 4, sx.data(), ssum.data(),
                rpcs, cmp_ms, err, /*allow_parallel=*/true, &st));
            CHECK(st.empty());
        }

        // Failure in sequential or parallel mode -> clears out_tier_stats (never partial)
        s1.should_fail = true;
        for (int par = 0; par < 2; ++par) {
            int64_t rpcs = 0;
            double cmp_ms = 0.0;
            std::string err;
            std::vector<strata::core::RemotePrefillTierStats> st(1);
            CHECK(!strata::core::eval_remote_prefill_tiers(
                stub_tiers, stub_reqs, 0, 3, 4, sx.data(), ssum.data(),
                rpcs, cmp_ms, err, /*allow_parallel=*/(par == 1), &st));
            CHECK(!err.empty());
            CHECK(st.empty());
        }
        std::printf("  [eval_remote_prefill_tiers tier stats unit tests] PASS\n");
    }

    // -----------------------------------------------------------------------
    // Test 4: 3-worker parallel remote prefill (F32 & Q8_0) + 1-of-3 failure
    //   Verifies bit-exact equality (std::memcmp == 0) vs sequential loop,
    //   rel_l2 against local CPU reference, and deadlock-free error propagation.
    // -----------------------------------------------------------------------
    {
        std::array<uint16_t, 3> ports{};
        std::array<std::string, 3> addrs{};
        std::array<WorkerProcess, 3> workers{};
        for (size_t wi = 0; wi < 3; ++wi) {
            ports[wi] = pick_free_loopback_port();
            CHECK(ports[wi] != 0);
            if (ports[wi] == 0) return 1;
            addrs[wi] = "127.0.0.1:" + std::to_string(ports[wi]);
            if (!workers[wi].start(worker_exe, addrs[wi], secret_path.string())) {
                return 1;
            }
        }

        // Partition remote experts across 3 workers: w0={4..7}, w1={8..11}, w2={12..15}
        std::array<std::vector<std::pair<int32_t, int32_t>>, 3> worker_assign;
        for (int32_t l = 0; l < L; ++l) {
            for (int32_t e = 4; e < E; ++e) {
                const size_t wi = static_cast<size_t>((e - 4) / 4);
                worker_assign[wi].emplace_back(l, e);
            }
        }

        auto open_worker_i = [&](size_t wi, AcrdRemoteExperts& rem, uint8_t wire_dtype) -> bool {
            AcrdRemoteConfig cfg{};
            cfg.addr = addrs[wi];
            cfg.secret_file_path = secret_path.string();
            cfg.wire_dtype = wire_dtype;
            cfg.io_timeout_secs = 15;
            cfg.remote_prefill = true;
            cfg.prefill_chunk = 64u;
            std::string err;
            for (int attempt = 0; attempt < 40; ++attempt) {
                if (rem.open_synthetic(
                        cfg, L, E, H, FF, model_hash, specs, worker_assign[wi],
                        [&](int32_t l, int32_t e, uint8_t* dst) -> bool {
                            std::memcpy(dst, blobs[static_cast<size_t>(l * E + e)].data(), fmt.bytes);
                            return true;
                        },
                        err)) {
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            std::fprintf(stderr, "remote_prefill_loopback_test: open_worker[%zu] failed: %s\n",
                         wi, err.c_str());
            return false;
        };

        for (int mode = 0; mode < 2; ++mode) {
            const uint8_t wire = (mode == 0) ? kRemoteWireF32 : kRemoteWireQ8_0;
            const double tol = (mode == 0) ? 1e-4 : 1e-2;
            const char* label = (mode == 0) ? "F32" : "Q8_0";

            std::array<AcrdRemoteExperts, 3> rems;
            std::vector<strata::core::IRemoteExpertTier*> tier_ptrs;
            for (size_t wi = 0; wi < 3; ++wi) {
                CHECK(open_worker_i(wi, rems[wi], wire));
                if (g_failures > 0) return 1;
                tier_ptrs.push_back(&rems[wi]);
            }

            constexpr int32_t T = 160;
            constexpr int32_t K = 6;
            std::vector<float> X_all(static_cast<size_t>(T * H));
            for (size_t i = 0; i < X_all.size(); ++i) {
                X_all[i] = std::sin(static_cast<float>(i + 13) * 0.029f);
            }

            // Build TierReqs matching prefill.cpp's exact multi-tier routing + deduplication.
            std::vector<int32_t> global_tok_to_row(static_cast<size_t>(T), -1);
            std::vector<int32_t> global_active_toks;
            std::vector<strata::core::RemotePrefillTierReq> by_tier(3);
            std::vector<std::vector<int32_t>> tier_tok_to_act(3, std::vector<int32_t>(static_cast<size_t>(T), -1));
            for (size_t wi = 0; wi < 3; ++wi) by_tier[wi].tier_idx = wi;

            std::vector<float> ref_full(static_cast<size_t>(T * H), 0.0f);
            std::vector<float> local_full(static_cast<size_t>(T * H), 0.0f);
            std::vector<float> ref_row;

            for (int32_t t = 0; t < T; ++t) {
                for (int32_t k = 0; k < K; ++k) {
                    const int32_t e = (t % 5 == 0) ? (k % 4) : ((t * 3 + k * 5) % E);
                    const float wt = 0.07f + 0.035f * static_cast<float>((t + k) % 9);
                    eval_local_ref_one(0, e, X_all.data() + static_cast<size_t>(t * H), ref_row);
                    for (int32_t d = 0; d < H; ++d) {
                        ref_full[static_cast<size_t>(t * H + d)] += wt * ref_row[static_cast<size_t>(d)];
                    }
                    int owner = -1;
                    for (size_t wi = 0; wi < 3; ++wi) {
                        if (rems[wi].holds(0, e)) {
                            owner = static_cast<int>(wi);
                            break;
                        }
                    }
                    if (owner >= 0) {
                        int32_t grow = global_tok_to_row[static_cast<size_t>(t)];
                        if (grow < 0) {
                            grow = static_cast<int32_t>(global_active_toks.size());
                            global_tok_to_row[static_cast<size_t>(t)] = grow;
                            global_active_toks.push_back(t);
                        }
                        auto& tr = by_tier[static_cast<size_t>(owner)];
                        int32_t aidx = tier_tok_to_act[static_cast<size_t>(owner)][static_cast<size_t>(t)];
                        if (aidx < 0) {
                            aidx = static_cast<int32_t>(tr.active_tokens.size());
                            tier_tok_to_act[static_cast<size_t>(owner)][static_cast<size_t>(t)] = aidx;
                            tr.active_tokens.push_back(t);
                            tr.x_row_idx.push_back(grow);
                        }
                        tr.tok_idx.push_back(static_cast<uint16_t>(aidx));
                        tr.exp_id.push_back(static_cast<uint16_t>(e));
                        tr.weight.push_back(wt);
                    } else {
                        for (int32_t d = 0; d < H; ++d) {
                            local_full[static_cast<size_t>(t * H + d)] += wt * ref_row[static_cast<size_t>(d)];
                        }
                    }
                }
            }

            std::vector<strata::core::RemotePrefillTierReq> reqs;
            for (auto& tr : by_tier) {
                if (!tr.exp_id.empty()) reqs.push_back(std::move(tr));
            }
            CHECK(reqs.size() == 3u);

            std::vector<float> rem_x_host(global_active_toks.size() * static_cast<size_t>(H));
            for (size_t ai = 0; ai < global_active_toks.size(); ++ai) {
                std::memcpy(
                    rem_x_host.data() + ai * static_cast<size_t>(H),
                    X_all.data() + static_cast<size_t>(global_active_toks[ai]) * static_cast<size_t>(H),
                    static_cast<size_t>(H) * sizeof(float));
            }

            std::vector<float> sum_seq(static_cast<size_t>(T * H), -1.0f);
            std::vector<float> sum_par(static_cast<size_t>(T * H), -2.0f);
            int64_t rpcs_seq = 0, rpcs_par = 0;
            double cmp_seq = 0.0, cmp_par = 0.0;
            std::string err_seq, err_par;
            std::vector<strata::core::RemotePrefillTierStats> stats_seq, stats_par;

            CHECK(strata::core::eval_remote_prefill_tiers(
                tier_ptrs, reqs, /*layer=*/0, T, H, rem_x_host.data(), sum_seq.data(),
                rpcs_seq, cmp_seq, err_seq, /*allow_parallel=*/false, &stats_seq));
            CHECK(strata::core::eval_remote_prefill_tiers(
                tier_ptrs, reqs, /*layer=*/0, T, H, rem_x_host.data(), sum_par.data(),
                rpcs_par, cmp_par, err_par, /*allow_parallel=*/true, &stats_par));

            CHECK(rpcs_par == rpcs_seq && rpcs_par > 0);
            CHECK(std::memcmp(sum_par.data(), sum_seq.data(), sum_par.size() * sizeof(float)) == 0);

            auto verify_tier_stats = [&](const std::vector<strata::core::RemotePrefillTierStats>& st,
                                         int64_t total_rpcs, double total_cmp_ms) {
                CHECK(st.size() == reqs.size());
                uint64_t sum_rpcs = 0u;
                int64_t sum_pairs = 0;
                int64_t sum_act = 0;
                double sum_cmp_ms = 0.0;
                uint64_t max_wall_us = 0u;
                for (size_t ri = 0; ri < st.size() && ri < reqs.size(); ++ri) {
                    CHECK(st[ri].tier_idx == reqs[ri].tier_idx);
                    CHECK(st[ri].active_tokens == static_cast<int64_t>(reqs[ri].active_tokens.size()));
                    CHECK(st[ri].pairs == static_cast<int64_t>(reqs[ri].exp_id.size()));
                    CHECK(st[ri].rpcs > 0u);
                    sum_rpcs += st[ri].rpcs;
                    sum_pairs += st[ri].pairs;
                    sum_act += st[ri].active_tokens;
                    sum_cmp_ms += static_cast<double>(st[ri].compute_us) / 1000.0;
                    if (st[ri].wall_us > max_wall_us) max_wall_us = st[ri].wall_us;
                }
                int64_t exp_pairs = 0;
                int64_t exp_act = 0;
                for (const auto& r : reqs) {
                    exp_pairs += static_cast<int64_t>(r.exp_id.size());
                    exp_act += static_cast<int64_t>(r.active_tokens.size());
                }
                CHECK(static_cast<int64_t>(sum_rpcs) == total_rpcs);
                CHECK(sum_pairs == exp_pairs);
                CHECK(sum_act == exp_act);
                CHECK(std::fabs(sum_cmp_ms - total_cmp_ms) < 1e-6);
                int slowest_cnt = 0;
                for (const auto& s : st) {
                    CHECK(s.was_slowest == (s.wall_us == max_wall_us));
                    if (s.was_slowest) ++slowest_cnt;
                }
                CHECK(slowest_cnt >= 1);
            };
            verify_tier_stats(stats_seq, rpcs_seq, cmp_seq);
            verify_tier_stats(stats_par, rpcs_par, cmp_par);
            if (stats_seq.size() == 3u && stats_par.size() == 3u) {
                for (size_t ri = 0; ri < 3u; ++ri) {
                    CHECK(stats_par[ri].rpcs == stats_seq[ri].rpcs);
                }
            }

            std::vector<float> combined_par = local_full;
            for (size_t i = 0; i < combined_par.size(); ++i) {
                combined_par[i] += sum_par[i];
            }
            const double rel = rel_l2_error(combined_par, ref_full);
            std::printf("  [3-worker parallel prefill %s] rpcs=%lld bit_exact=%d rel_l2=%.3e (tol=%.1e)\n",
                        label, static_cast<long long>(rpcs_par),
                        std::memcmp(sum_par.data(), sum_seq.data(), sum_par.size() * sizeof(float)) == 0 ? 1 : 0,
                        rel, tol);
            CHECK(rel < tol);

            // Repeat parallel eval across multiple rounds on the persistent RemotePrefillPool
            // with dirty sentinel output buffers to verify scratch reuse, gap-zeroing, and bit-exactness.
            {
                const size_t pool_workers_before = strata::core::detail::RemotePrefillPool::instance().worker_count();
                CHECK(pool_workers_before >= 2u);
                for (int rep = 0; rep < 3; ++rep) {
                    std::vector<float> sum_rep(static_cast<size_t>(T * H), -7.25f - static_cast<float>(rep));
                    int64_t rpcs_rep = 0;
                    double cmp_rep = 0.0;
                    std::string err_rep;
                    CHECK(strata::core::eval_remote_prefill_tiers(
                        tier_ptrs, reqs, /*layer=*/0, T, H, rem_x_host.data(), sum_rep.data(),
                        rpcs_rep, cmp_rep, err_rep, /*allow_parallel=*/true));
                    CHECK(rpcs_rep == rpcs_seq);
                    CHECK(std::memcmp(sum_rep.data(), sum_seq.data(), sum_rep.size() * sizeof(float)) == 0);
                }
                CHECK(strata::core::detail::RemotePrefillPool::instance().worker_count() == pool_workers_before);
            }

            // ---------------------------------------------------------------
            // Test 4b: Same-layer 3-worker parallel DECODE (Weighted Reduce, nt=1,2,4,8)
            //   Verifies bit-exact equality (std::memcmp == 0) between overlapping
            //   all-3-in-flight begin()/finish() vs sequential per-worker execution,
            //   strictly disjoint slot ownership, and rel_l2 parity vs local CPU ref.
            // ---------------------------------------------------------------
            for (int64_t DT : {1, 2, 4, 8}) {
                constexpr int64_t DK = 6;
                std::vector<float> DX(static_cast<size_t>(DT * H));
                for (size_t i = 0; i < DX.size(); ++i) {
                    DX[i] = std::cos(static_cast<float>(i + static_cast<size_t>(DT * 17)) * 0.043f);
                }
                std::vector<int32_t> dids(static_cast<size_t>(DT * DK));
                std::vector<int32_t> dkind(static_cast<size_t>(DT * DK), -1);
                std::vector<float> dw(static_cast<size_t>(DT * DK), 0.0f);
                for (int64_t t = 0; t < DT; ++t) {
                    // Route each token across local (0..3) and all 3 disjoint remote workers (4..7, 8..11, 12..15)
                    const int32_t row_e[DK] = {
                        static_cast<int32_t>(t % 2),           // VRAM local (kind=0)
                        static_cast<int32_t>(4 + (t % 4)),     // worker 0
                        static_cast<int32_t>(5 + (t % 3)),     // worker 0 (2nd expert -> tests multi-pair weighted reduce!)
                        static_cast<int32_t>(8 + (t % 4)),     // worker 1
                        static_cast<int32_t>(12 + (t % 4)),    // worker 2
                        static_cast<int32_t>(13 + (t % 3)),    // worker 2
                    };
                    for (int64_t k = 0; k < DK; ++k) {
                        const size_t slot = static_cast<size_t>(t * DK + k);
                        dids[slot] = row_e[k];
                        dkind[slot] = (row_e[k] < 2) ? 0 : -1;
                        dw[slot] = 0.08f + 0.05f * static_cast<float>((t + k) % 5);
                    }
                }

                // Parallel in-flight execution (mirrors expert_source.cpp: all begin() then all finish())
                std::vector<float> out_par(static_cast<size_t>(DT * DK * H), 0.0f);
                {
                    std::string derr;
                    for (size_t wi = 0; wi < 3; ++wi) {
                        rems[wi].set_eval_weights(dw.data());
                        CHECK(rems[wi].begin(/*layer=*/0, DX.data(), dids.data(), DT, DK,
                                             dkind.data(), host_res.data(), derr));
                    }
                    // Verify strictly disjoint slot ownership across all 3 workers in the same layer
                    for (int64_t slot = 0; slot < DT * DK; ++slot) {
                        int owners = 0;
                        for (size_t wi = 0; wi < 3; ++wi) {
                            if (rems[wi].owns(slot)) ++owners;
                        }
                        const int exp_owners = (dids[static_cast<size_t>(slot)] >= 4) ? 1 : 0;
                        CHECK(owners == exp_owners);
                    }
                    for (size_t wi = 0; wi < 3; ++wi) {
                        CHECK(rems[wi].finish(out_par.data(), derr));
                        rems[wi].set_eval_weights(nullptr);
                    }
                }

                // Sequential execution (one worker begin+finish at a time)
                std::vector<float> out_seq(static_cast<size_t>(DT * DK * H), 0.0f);
                {
                    std::string derr;
                    for (size_t wi = 0; wi < 3; ++wi) {
                        rems[wi].set_eval_weights(dw.data());
                        CHECK(rems[wi].begin(/*layer=*/0, DX.data(), dids.data(), DT, DK,
                                             dkind.data(), host_res.data(), derr));
                        CHECK(rems[wi].finish(out_seq.data(), derr));
                        rems[wi].set_eval_weights(nullptr);
                    }
                }

                CHECK(std::memcmp(out_par.data(), out_seq.data(), out_par.size() * sizeof(float)) == 0);

                // Verify combined weighted output against exact local CPU single-expert reference
                std::vector<float> dec_got(static_cast<size_t>(DT * H), 0.0f);
                std::vector<float> dec_ref(static_cast<size_t>(DT * H), 0.0f);
                for (int64_t t = 0; t < DT; ++t) {
                    for (int64_t k = 0; k < DK; ++k) {
                        const size_t slot = static_cast<size_t>(t * DK + k);
                        if (dids[slot] < 4) continue;
                        std::vector<float> ref_row;
                        eval_local_ref_one(0, dids[slot], DX.data() + static_cast<size_t>(t * H), ref_row);
                        for (int32_t d = 0; d < H; ++d) {
                            dec_got[static_cast<size_t>(t * H + d)] += dw[slot] * out_par[slot * static_cast<size_t>(H) + static_cast<size_t>(d)];
                            dec_ref[static_cast<size_t>(t * H + d)] += dw[slot] * ref_row[static_cast<size_t>(d)];
                        }
                    }
                }
                const double dec_rel = rel_l2_error(dec_got, dec_ref);
                CHECK(dec_rel < tol);
                if (DT == 8) {
                    std::printf("  [3-worker same-layer parallel decode %s nt=1,2,4,8] bit_exact=%d rel_l2(nt=8)=%.3e (tol=%.1e)\n",
                                label,
                                std::memcmp(out_par.data(), out_seq.data(), out_par.size() * sizeof(float)) == 0 ? 1 : 0,
                                dec_rel, tol);
                }
            }

            // Error propagation & deadlock-free join when 1 of 3 workers fails while 2 succeed.
            if (mode == 0) {
                struct BadLayerTier final : public strata::core::IRemoteExpertTier {
                    strata::core::IRemoteExpertTier* inner = nullptr;
                    bool holds(int64_t l, int32_t e) const override { return inner->holds(l, e); }
                    bool begin(int64_t l, const float* x, const int32_t* ids, int64_t nt,
                               int64_t k, const int32_t* kind, const int32_t* pr, std::string& e) override {
                        return inner->begin(l, x, ids, nt, k, kind, pr, e);
                    }
                    bool owns(int64_t idx) const override { return inner->owns(idx); }
                    bool finish(float* out, std::string& e) override { return inner->finish(out, e); }
                    bool optimized_decode() const override { return inner->optimized_decode(); }
                    bool eval_prefill_weighted(
                        int64_t /*layer*/, const float* x_active, uint32_t n_active,
                        const uint16_t* pairs_act_tok, const uint16_t* pairs_expert,
                        const float* pairs_weight, size_t n_pairs, float* out_active_sums,
                        uint64_t* out_rpcs, uint64_t* out_compute_us, uint64_t* out_wall_us,
                        std::string& e) override {
                        return inner->eval_prefill_weighted(
                            /*invalid layer=*/99, x_active, n_active, pairs_act_tok, pairs_expert,
                            pairs_weight, n_pairs, out_active_sums, out_rpcs, out_compute_us, out_wall_us, e);
                    }
                };
                BadLayerTier bad_mid;
                bad_mid.inner = tier_ptrs[1];
                std::vector<strata::core::IRemoteExpertTier*> mixed_tiers = {tier_ptrs[0], &bad_mid, tier_ptrs[2]};
                int64_t fail_rpcs = 0;
                double fail_cmp = 0.0;
                std::string fail_err;
                std::vector<float> fail_sum(static_cast<size_t>(T * H), 0.0f);
                std::vector<strata::core::RemotePrefillTierStats> fail_stats(1);
                CHECK(!strata::core::eval_remote_prefill_tiers(
                    mixed_tiers, reqs, /*layer=*/0, T, H, rem_x_host.data(), fail_sum.data(),
                    fail_rpcs, fail_cmp, fail_err, /*allow_parallel=*/true, &fail_stats));
                CHECK(!fail_err.empty());
                CHECK(fail_stats.empty());
                std::printf("  [3-worker 1-of-3 failure] cleanly joined, err=%s\n", fail_err.c_str());
            }

            for (auto& r : rems) r.close();
        }

        // -------------------------------------------------------------------
        // Test 5: 3-worker 2-phase parallel startup load (`prepare_open` + `finish_open`)
        //   Uses a real temporary native pack (`native_experts.txt` + `experts.bin`)
        //   with `FileExpertSource` to test disjoint `claimed`, shared `model_hash`,
        //   parallel `finish_open` with `copy_mu`, live eval, and 1-of-3 failure.
        // -------------------------------------------------------------------
        {
            constexpr int32_t PL = 2;
            constexpr int32_t PE = 4;
            constexpr int32_t PH = static_cast<int32_t>(strata::kernels::cpu::H);
            constexpr int32_t PFF = static_cast<int32_t>(strata::kernels::cpu::FF);
            strata::kernels::cpu::NativeFmt pfmt{};
            std::string pferr;
            CHECK(strata::kernels::cpu::native_fmt(kQ8_0, kQ8_0, PH, PFF, pfmt, pferr));
            if (g_failures > 0) return 1;

            const std::filesystem::path pack_dir =
                std::filesystem::temp_directory_path() / ("accord_parallel_load_pack_" + std::to_string(ports[0]));
            std::error_code mk_ec;
            std::filesystem::remove_all(pack_dir, mk_ec);
            std::filesystem::create_directories(pack_dir, mk_ec);
            struct TempDirGuard {
                std::filesystem::path p;
                ~TempDirGuard() {
                    std::error_code ec;
                    std::filesystem::remove_all(p, ec);
                }
            } pack_guard{pack_dir};

            // Write native_experts.txt (v3 with explicit n_expert)
            {
                std::ofstream nf(pack_dir / "native_experts.txt", std::ios::binary | std::ios::trunc);
                nf << "# strata native experts v3 (n_expert " << PE << ")\n";
                for (int32_t l = 0; l < PL; ++l) {
                    const uint64_t off = static_cast<uint64_t>(l) * static_cast<uint64_t>(PE) * static_cast<uint64_t>(pfmt.bytes);
                    nf << l << " " << kQ8_0 << " " << kQ8_0 << " " << off << " " << pfmt.bytes << "\n";
                }
                CHECK(nf.good());
            }
            // Write dummy shard file for compute_model_hash_from_shards
            const std::filesystem::path shard_path = pack_dir / "model-00001-of-00001.gguf";
            {
                std::ofstream sf(shard_path, std::ios::binary | std::ios::trunc);
                const std::string hdr = "GGUF_SYNTHETIC_PARALLEL_LOAD_TEST_SHARD_HEADER";
                sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
                CHECK(sf.good());
            }
            // Write experts.bin (PL * PE blobs) and keep in memory for local CPU reference
            std::vector<std::vector<uint8_t>> pblobs(static_cast<size_t>(PL * PE));
            {
                std::ofstream ef(pack_dir / "experts.bin", std::ios::binary | std::ios::trunc);
                for (int32_t l = 0; l < PL; ++l) {
                    for (int32_t e = 0; e < PE; ++e) {
                        pblobs[static_cast<size_t>(l * PE + e)] = make_expert_blob(pfmt, l, e);
                        ef.write(reinterpret_cast<const char*>(pblobs[static_cast<size_t>(l * PE + e)].data()),
                                 static_cast<std::streamsize>(pfmt.bytes));
                    }
                }
                CHECK(ef.good());
            }

            std::string lerr;
            CHECK(strata::kernels::cpu::expert_layout_load(pack_dir.string(), PL, PE, lerr));
            strata::core::FileExpertSource file_src;
            CHECK(file_src.open(pack_dir.string(), PL, PE, lerr));
            if (g_failures > 0) return 1;

            // Mark e=0 as VRAM resident in each layer -> 6 cold experts total (2 per worker).
            std::vector<int32_t> p_host_res(static_cast<size_t>(PL * PE), -1);
            p_host_res[0 * PE + 0] = 0;
            p_host_res[1 * PE + 0] = 1;
            const std::vector<std::pair<int32_t, int32_t>> p_ranked = {
                {0, 1}, {1, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3},
            };
            const std::vector<std::string> p_shards = {shard_path.string()};

            const uint64_t gate_len = static_cast<uint64_t>(pfmt.up_off);
            const uint64_t up_len   = static_cast<uint64_t>(pfmt.down_off - pfmt.up_off);
            const uint64_t down_len = static_cast<uint64_t>(pfmt.bytes) - static_cast<uint64_t>(pfmt.down_off);
            const uint64_t one_padded =
                round_up_64(gate_len) + round_up_64(up_len) + round_up_64(down_len);
            const double cap_two_gib = static_cast<double>(one_padded * 2ull + 4096ull) / 1073741824.0;

            std::array<AcrdRemoteConfig, 3> p_cfgs;
            for (size_t wi = 0; wi < 3; ++wi) {
                p_cfgs[wi].addr = addrs[wi];
                p_cfgs[wi].secret_file_path = secret_path.string();
                p_cfgs[wi].wire_dtype = kRemoteWireF32;
                p_cfgs[wi].max_gib = cap_two_gib;
                p_cfgs[wi].io_timeout_secs = 15;
                p_cfgs[wi].remote_prefill = true;
                p_cfgs[wi].prefill_chunk = 64u;
            }

            // Phase A: sequential prepare_open across 3 workers
            std::vector<uint8_t> claimed(static_cast<size_t>(PL * PE), 0u);
            std::array<uint8_t, 32> shared_hash{};
            std::array<std::unique_ptr<AcrdRemoteExperts>, 3> prems;
            std::array<AcrdRemoteExperts::PreparedOpen, 3> plans;
            for (size_t wi = 0; wi < 3; ++wi) {
                prems[wi] = std::make_unique<AcrdRemoteExperts>();
                std::string perr;
                CHECK(prems[wi]->prepare_open(
                    p_cfgs[wi], 0, PL, PL, PE, PH, PFF, p_shards, p_ranked, p_host_res,
                    file_src, claimed, plans[wi], perr, &shared_hash));
                CHECK(plans[wi].active);
                CHECK(plans[wi].selection.selected.size() == 2u);
            }
            // Verify claimed marked immediately in Phase A & strictly disjoint across all 3 workers
            CHECK(claimed[0 * PE + 0] == 0u && claimed[1 * PE + 0] == 0u);
            for (const auto& pr : p_ranked) {
                CHECK(claimed[static_cast<size_t>(pr.first * PE + pr.second)] == 1u);
            }
            CHECK(plans[0].model_hash == shared_hash);
            CHECK(plans[1].model_hash == shared_hash);
            CHECK(plans[2].model_hash == shared_hash);
            for (size_t a = 0; a < 3; ++a) {
                for (size_t b = a + 1; b < 3; ++b) {
                    for (const auto& pa : plans[a].selection.selected) {
                        for (const auto& pb : plans[b].selection.selected) {
                            CHECK(pa != pb);
                        }
                    }
                }
            }

            // Phase B: parallel finish_open across 3 threads sharing copy_mu
            {
                std::mutex copy_mu;
                std::array<uint8_t, 3> ok{};
                std::array<std::string, 3> ferrs;
                std::vector<std::thread> ths;
                for (size_t wi = 0; wi < 3; ++wi) {
                    ths.emplace_back([&, wi]() {
                        ok[wi] = prems[wi]->finish_open(file_src, plans[wi], &copy_mu, ferrs[wi]) ? 1u : 0u;
                    });
                }
                for (auto& th : ths) th.join();
                for (size_t wi = 0; wi < 3; ++wi) {
                    if (!ok[wi]) {
                        std::fprintf(stderr, "parallel finish_open[%zu] failed: %s\n", wi, ferrs[wi].c_str());
                    }
                    CHECK(ok[wi] == 1u);
                    CHECK(prems[wi]->active());
                }
            }

            // Verify live parallel eval works after 2-phase parallel load
            {
                constexpr int32_t PT = 4;
                std::vector<float> px(static_cast<size_t>(PT * PH));
                for (size_t i = 0; i < px.size(); ++i) px[i] = std::sin(static_cast<float>(i + 5) * 0.017f);
                std::vector<strata::core::IRemoteExpertTier*> pt = {prems[0].get(), prems[1].get(), prems[2].get()};
                std::vector<strata::core::RemotePrefillTierReq> preqs(3);
                std::vector<float> pref_sum(static_cast<size_t>(PT * PH), 0.0f);
                for (size_t wi = 0; wi < 3; ++wi) {
                    preqs[wi].tier_idx = wi;
                    for (int32_t t = 0; t < PT; ++t) {
                        preqs[wi].active_tokens.push_back(t);
                        preqs[wi].x_row_idx.push_back(t);
                    }
                }
                for (int32_t t = 0; t < PT; ++t) {
                    for (int32_t e = 1; e < PE; ++e) {
                        const float wt = 0.2f + 0.1f * static_cast<float>(e);
                        for (size_t wi = 0; wi < 3; ++wi) {
                            if (prems[wi]->holds(0, e)) {
                                preqs[wi].tok_idx.push_back(static_cast<uint16_t>(t));
                                preqs[wi].exp_id.push_back(static_cast<uint16_t>(e));
                                preqs[wi].weight.push_back(wt);
                                break;
                            }
                        }
                        // Local CPU reference for (layer=0, e)
                        std::vector<float> r_out(static_cast<size_t>(PH), 0.0f);
                        std::vector<uint8_t> nact(strata::kernels::cpu::kNativeActBytes + 64, 0u);
                        uint8_t* aligned = reinterpret_cast<uint8_t*>(
                            (reinterpret_cast<uintptr_t>(nact.data()) + 63u) & ~uintptr_t{63});
                        strata::kernels::cpu::native_quant_act(pfmt, px.data() + static_cast<size_t>(t * PH), aligned);
                        strata::kernels::cpu::ExpertJobMulti job{};
                        job.blob = pblobs[static_cast<size_t>(0 * PE + e)].data();
                        job.nt = 1;
                        job.nact[0] = aligned;
                        job.out[0] = r_out.data();
                        ref_pool.run_split_multi_native(pfmt, &job, 1);
                        for (int32_t d = 0; d < PH; ++d) {
                            pref_sum[static_cast<size_t>(t * PH + d)] += wt * r_out[static_cast<size_t>(d)];
                        }
                    }
                }
                std::vector<float> pgot(static_cast<size_t>(PT * PH), 0.0f);
                int64_t prpcs = 0;
                double pcmp = 0.0;
                std::string perr;
                CHECK(strata::core::eval_remote_prefill_tiers(
                    pt, preqs, /*layer=*/0, PT, PH, px.data(), pgot.data(),
                    prpcs, pcmp, perr, /*allow_parallel=*/true));
                const double rel = rel_l2_error(pgot, pref_sum);
                std::printf("  [3-worker 2-phase parallel load + eval F32] rpcs=%lld rel_l2=%.3e\n",
                            static_cast<long long>(prpcs), rel);
                CHECK(rel < 1e-4);
            }
            for (auto& r : prems) r->close();

            // Clean failure handling if 1 of 3 workers drops before/during parallel finish_open
            {
                std::vector<uint8_t> claimed2(static_cast<size_t>(PL * PE), 0u);
                std::array<uint8_t, 32> hash2{};
                std::array<std::unique_ptr<AcrdRemoteExperts>, 3> prems2;
                std::array<AcrdRemoteExperts::PreparedOpen, 3> plans2;
                for (size_t wi = 0; wi < 3; ++wi) {
                    prems2[wi] = std::make_unique<AcrdRemoteExperts>();
                    std::string perr;
                    CHECK(prems2[wi]->prepare_open(
                        p_cfgs[wi], 0, PL, PL, PE, PH, PFF, p_shards, p_ranked, p_host_res,
                        file_src, claimed2, plans2[wi], perr, &hash2));
                    CHECK(plans2[wi].active);
                }
                // Stop worker 2 before parallel Phase B -> worker 2 fails while workers 0 & 1 succeed
                workers[2].stop();

                std::mutex copy_mu;
                std::array<uint8_t, 3> ok{};
                std::array<std::string, 3> ferrs;
                std::vector<std::thread> ths;
                for (size_t wi = 0; wi < 3; ++wi) {
                    ths.emplace_back([&, wi]() {
                        ok[wi] = prems2[wi]->finish_open(file_src, plans2[wi], &copy_mu, ferrs[wi]) ? 1u : 0u;
                    });
                }
                for (auto& th : ths) th.join();
                CHECK(ok[0] == 1u);
                CHECK(ok[1] == 1u);
                CHECK(ok[2] == 0u);
                CHECK(!ferrs[2].empty());
                for (auto& r : prems2) r->close();
                std::printf("  [3-worker 2-phase finish_open 1-of-3 failure] cleanly joined, err=%s\n",
                            ferrs[2].c_str());
            }

            // Verify open() rolls back `claimed` on `finish_open()` failure, `prepare_open`
            // error prefix, and `finish_open` invalid plan validation.
            {
                // Verify prepare_open includes its method prefix on an empty address.
                AcrdRemoteExperts bad_rem;
                AcrdRemoteConfig empty_cfg{};
                std::vector<uint8_t> cl_chk(static_cast<size_t>(PL * PE), 0u);
                AcrdRemoteExperts::PreparedOpen bad_plan{};
                std::string perr;
                CHECK(!bad_rem.prepare_open(
                    empty_cfg, 0, PL, PL, PE, PH, PFF, p_shards, p_ranked, p_host_res,
                    file_src, cl_chk, bad_plan, perr));
                CHECK(perr.find("AcrdRemoteExperts::prepare_open:") != std::string::npos);

                // Verify finish_open rejects invalid layer ranges and empty selections.
                {
                    AcrdRemoteExperts rem_inv;
                    AcrdRemoteExperts::PreparedOpen plan_inv{};
                    std::vector<uint8_t> cl_inv(static_cast<size_t>(PL * PE), 0u);
                    std::string ierr;
                    CHECK(rem_inv.prepare_open(
                        p_cfgs[0], 0, PL, PL, PE, PH, PFF, p_shards, p_ranked, p_host_res,
                        file_src, cl_inv, plan_inv, ierr));
                    AcrdRemoteExperts::PreparedOpen bad_layers = plan_inv;
                    bad_layers.first_layer = bad_layers.end_layer;
                    ierr.clear();
                    CHECK(!rem_inv.finish_open(file_src, bad_layers, nullptr, ierr));
                    CHECK(!ierr.empty());

                    AcrdRemoteExperts rem_empty_sel;
                    AcrdRemoteExperts::PreparedOpen plan_es{};
                    cl_inv.assign(static_cast<size_t>(PL * PE), 0u);
                    CHECK(rem_empty_sel.prepare_open(
                        p_cfgs[0], 0, PL, PL, PE, PH, PFF, p_shards, p_ranked, p_host_res,
                        file_src, cl_inv, plan_es, ierr));
                    plan_es.selection.selected.clear();
                    ierr.clear();
                    CHECK(!rem_empty_sel.finish_open(file_src, plan_es, nullptr, ierr));
                    CHECK(!ierr.empty());
                }

                // Verify open() rolls back `claimed` when `finish_open()` fails.
                //   Use a fresh unopened FileExpertSource + unique model hash shard so worker 0
                //   has 0 cached hits (forces copy_blobs in finish_open -> fails cleanly!).
                {
                    const std::filesystem::path shard2_path = pack_dir / "model-rollback-shard.gguf";
                    {
                        std::ofstream sf2(shard2_path, std::ios::binary | std::ios::trunc);
                        const std::string hdr2 = "GGUF_ROLLBACK_TEST_DISTINCT_SHARD_HEADER_V2";
                        sf2.write(hdr2.data(), static_cast<std::streamsize>(hdr2.size()));
                        CHECK(sf2.good());
                    }
                    strata::core::FileExpertSource unopened_src;
                    AcrdRemoteExperts rem_rb;
                    std::vector<uint8_t> cl_rb(static_cast<size_t>(PL * PE), 0u);
                    std::string rberr;
                    CHECK(!rem_rb.open(
                        p_cfgs[0], 0, PL, PL, PE, PH, PFF, {shard2_path.string()}, p_ranked, p_host_res,
                        unopened_src, cl_rb, rberr));
                    CHECK(!rberr.empty());
                    CHECK(!rem_rb.active());
                    for (uint8_t c : cl_rb) {
                        CHECK(c == 0u);
                    }
                }
            }
        }

        for (auto& w : workers) w.stop();
    }

    if (g_failures == 0) {
        std::printf("remote_prefill_loopback_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "remote_prefill_loopback_test: %d FAILURE(S)\n", g_failures);
    return 1;
}
