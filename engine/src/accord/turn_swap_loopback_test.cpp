// engine/src/accord/turn_swap_loopback_test.cpp - Live loopback verification for
// Expert Fabric turn-boundary exclusive victim swap against a real
// `accord-expert-worker` process over authenticated 127.0.0.1 TCP.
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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
                          " --threads 2 --max-ram-gib 0.5 --secret-file \"" + secret_file + "\"" +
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
            std::fprintf(stderr, "turn_swap_loopback_test: CreateProcessA failed (%lu) for %s\n",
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
                        "--threads", "2",
                        "--max-ram-gib", "0.5",
                        "--secret-file", secret_file.c_str(),
                        "--io-timeout-secs", "30",
                        static_cast<char*>(nullptr));
            } else {
                ::execl(exe_path.c_str(), exe_path.c_str(),
                        "--listen", listen_addr.c_str(),
                        "--threads", "2",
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
    // Realistic small FP16 block scale (~1.56e-2) so SwiGLU outputs stay well-conditioned and non-zero.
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
    const uint32_t base_seed = static_cast<uint32_t>(layer * 1009 + expert * 97 + 13);
    fill_synthetic_q8_matrix(g, fmt.n_embd, fmt.n_ff, base_seed + 1u);
    fill_synthetic_q8_matrix(u, fmt.n_embd, fmt.n_ff, base_seed + 2u);
    fill_synthetic_q8_matrix(d, fmt.n_ff, fmt.n_embd, base_seed + 3u);
    std::memcpy(blob.data(), g.data(), g.size());
    std::memcpy(blob.data() + fmt.up_off, u.data(), u.size());
    std::memcpy(blob.data() + fmt.down_off, d.data(), d.size());
    return blob;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

float l2_norm(const std::vector<float>& a) {
    double s = 0.0;
    for (float v : a) s += static_cast<double>(v) * static_cast<double>(v);
    return static_cast<float>(std::sqrt(s));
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
    const std::string secret_hex = "a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff00";
    const std::filesystem::path secret_path =
        std::filesystem::temp_directory_path() / ("accord_turn_swap_secret_" + std::to_string(port) + ".hex");
    {
        std::ofstream ofs(secret_path, std::ios::binary | std::ios::trunc);
        ofs << secret_hex << "\n";
        if (!ofs.good()) {
            std::fprintf(stderr, "turn_swap_loopback_test: failed to write temp secret file\n");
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

    // Synthetic 2-layer x 6-expert Q8_0/Q8_0 model (256x64 fits fast in RAM and exercises real worker kernels).
    constexpr int32_t L = 2;
    constexpr int32_t E = 6;
    constexpr int32_t H = 256;
    constexpr int32_t FF = 64;
    constexpr int kQ8_0 = 8;

    strata::kernels::cpu::NativeFmt fmt{};
    std::string ferr;
    CHECK(strata::kernels::cpu::native_fmt(kQ8_0, kQ8_0, H, FF, fmt, ferr));
    if (g_failures > 0) return 1;
    const size_t blob_bytes = fmt.bytes;

    // Ground-truth "NVMe/GGUF" store: distinct deterministic bytes per (layer, expert).
    std::vector<std::vector<uint8_t>> nvme_blobs(static_cast<size_t>(L * E));
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t e = 0; e < E; ++e) {
            nvme_blobs[static_cast<size_t>(l * E + e)] = make_expert_blob(fmt, l, e);
        }
    }

    // Placement per layer:
    //   e=0: VRAM-resident (host_res >= 0) -> MUST NEVER BE EVICTED!
    //   e=1, 2: Writable Host RAM complement slots (4 total slots in one fixed pinned-like buffer)
    //   e=3, 4, 5: Remote-only on worker (N = 6 total remote experts)
    std::vector<int32_t> host_res(static_cast<size_t>(L * E), -1);
    host_res[0 * E + 0] = 0;
    host_res[1 * E + 0] = 1;

    constexpr size_t kHostSlots = 4;
    std::vector<uint8_t> host_arena(kHostSlots * blob_bytes, 0u);
    std::vector<uint64_t> comp_offsets(static_cast<size_t>(L * E), strata::core::detail::kNoCacheComplement);
    const std::vector<std::pair<int32_t, int32_t>> initial_host = {{0, 1}, {0, 2}, {1, 1}, {1, 2}};
    for (size_t s = 0; s < initial_host.size(); ++s) {
        const size_t idx = static_cast<size_t>(initial_host[s].first * E + initial_host[s].second);
        const uint64_t off = static_cast<uint64_t>(s) * static_cast<uint64_t>(blob_bytes);
        comp_offsets[idx] = off;
        std::memcpy(host_arena.data() + off, nvme_blobs[idx].data(), blob_bytes);
    }

    const std::vector<std::pair<int32_t, int32_t>> initial_remote = {
        {0, 3}, {0, 4}, {0, 5},
        {1, 3}, {1, 4}, {1, 5},
    };

    std::array<uint8_t, 32> model_hash{};
    for (size_t i = 0; i < 32; ++i) model_hash[i] = static_cast<uint8_t>(0xA5u ^ static_cast<uint8_t>(i));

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

    AcrdRemoteConfig rcfg{};
    rcfg.addr = addr;
    rcfg.secret_file_path = secret_path.string();
    rcfg.wire_dtype = kRemoteWireF32; // F32 wire for exact numerical verification
    rcfg.io_timeout_secs = 15;

    AcrdRemoteExperts remote;
    std::string err;
    bool opened = false;
    for (int attempt = 0; attempt < 40; ++attempt) {
        if (remote.open_synthetic(
                rcfg, L, E, H, FF, model_hash, specs, initial_remote,
                [&](int32_t l, int32_t e, uint8_t* dst) -> bool {
                    std::memcpy(dst, nvme_blobs[static_cast<size_t>(l * E + e)].data(), blob_bytes);
                    return true;
                },
                err)) {
            opened = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    CHECK(opened);
    if (!opened) {
        std::fprintf(stderr, "turn_swap_loopback_test: open_synthetic failed: %s\n", err.c_str());
        return 1;
    }
    CHECK(remote.plan_epoch() == 1ull);
    CHECK(remote.assigned_count() == 6u);
    CHECK(remote.holds(0, 3) && remote.holds(1, 4));
    CHECK(!remote.holds(0, 1) && !remote.holds(1, 2));

    // Helper: run single-token ExpertEval through AcrdRemoteExperts on (layer, expert).
    std::vector<float> x_tok(static_cast<size_t>(H), 0.0f);
    for (int32_t d = 0; d < H; ++d) {
        x_tok[static_cast<size_t>(d)] = std::sin(static_cast<float>(d + 1) * 0.13f);
    }
    auto eval_remote_one = [&](int32_t layer, int32_t expert, std::vector<float>& out_f32) -> bool {
        out_f32.assign(static_cast<size_t>(H), 0.0f);
        const int32_t ids[1] = {expert};
        const int32_t kind[1] = {-1};
        std::string e2;
        if (!remote.begin(layer, x_tok.data(), ids, 1, 1, kind, host_res.data(), e2)) return false;
        if (!remote.owns(0)) return false;
        return remote.finish(out_f32.data(), e2);
    };

    // Helper: local CPU reference eval for one expert blob.
    auto eval_local_ref = [&](const uint8_t* blob, std::vector<float>& out_f32) {
        out_f32.assign(static_cast<size_t>(H), 0.0f);
        strata::kernels::cpu::ExpertPool pool(1, /*pin=*/false, /*host_works=*/true);
        std::vector<uint8_t> nact(strata::kernels::cpu::kNativeActBytes + 64, 0u);
        uint8_t* nact_aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(nact.data()) + 63u) & ~uintptr_t{63});
        strata::kernels::cpu::native_quant_act(fmt, x_tok.data(), nact_aligned);
        strata::kernels::cpu::ExpertJobMulti job{};
        job.blob = blob;
        job.nt = 1;
        job.nact[0] = nact_aligned;
        job.out[0] = out_f32.data();
        pool.run_split_multi_native(fmt, &job, 1);
    };

    // Helper: build TurnSwapHostStorage backed by host_arena + comp_offsets + nvme_blobs.
    bool fail_nvme_read = false;
    bool fail_load_batch = false;
    auto make_storage = [&]() -> TurnSwapHostStorage {
        TurnSwapHostStorage st{};
        st.can_swap = [&](int32_t l, int32_t in_e, int32_t out_e) -> bool {
            const size_t i_in  = static_cast<size_t>(l * E + in_e);
            const size_t i_out = static_cast<size_t>(l * E + out_e);
            return comp_offsets[i_out] != strata::core::detail::kNoCacheComplement &&
                   comp_offsets[i_in]  == strata::core::detail::kNoCacheComplement;
        };
        st.host_slot_ptr = [&](int32_t l, int32_t out_e) -> const uint8_t* {
            const uint64_t off = comp_offsets[static_cast<size_t>(l * E + out_e)];
            return (off != strata::core::detail::kNoCacheComplement) ? (host_arena.data() + off) : nullptr;
        };
        st.read_nvme_blobs = [&](const int32_t* layers, const int32_t* experts, uint8_t* const* dsts, size_t n) -> bool {
            if (fail_nvme_read) return false;
            for (size_t i = 0; i < n; ++i) {
                const size_t idx = static_cast<size_t>(layers[i] * E + experts[i]);
                std::memcpy(dsts[i], nvme_blobs[idx].data(), blob_bytes);
            }
            return true;
        };
        st.commit_host_slot = [&](int32_t l, int32_t in_e, int32_t out_e, const uint8_t* src) -> bool {
            const size_t i_in  = static_cast<size_t>(l * E + in_e);
            const size_t i_out = static_cast<size_t>(l * E + out_e);
            const uint64_t off = comp_offsets[i_out];
            if (off == strata::core::detail::kNoCacheComplement ||
                comp_offsets[i_in] != strata::core::detail::kNoCacheComplement) {
                return false;
            }
            std::memcpy(host_arena.data() + off, src, blob_bytes);
            return strata::core::detail::exchange_cache_complement(comp_offsets, i_out, i_in);
        };
        st.inject_load_failure = [&](size_t batch_idx) -> bool {
            return fail_load_batch && batch_idx == 0u;
        };
        return st;
    };

    // 1. Pre-swap ExpertEval sanity check on (0, 3)
    {
        std::vector<float> rem_out, ref_out;
        CHECK(eval_remote_one(0, 3, rem_out));
        eval_local_ref(nvme_blobs[0 * E + 3].data(), ref_out);
        CHECK(l2_norm(ref_out) > 1e-4f);
        CHECK(max_abs_diff(rem_out, ref_out) < 1e-5f);
    }

    // 2. Select pairs with VRAM exclusion, ratio filter, and budget cap = 2:
    //    - L0: e0 is VRAM (score 0.0 -> excluded!), e1=1.0, e2=8.0; remote e3=15.0 (beats e1), e4=9.0 (9 <= 1.25*8=10, rejected!)
    //    - L1: e0 is VRAM (score 0.0 -> excluded!), e1=5.0, e2=0.5; remote e4=20.0 (beats e2), e5=7.0 (beats e1, gain=2.0 -> cut by budget=2!)
    std::vector<float> scores(static_cast<size_t>(L * E), 0.0f);
    scores[0 * E + 0] = 0.0f;  // VRAM
    scores[0 * E + 1] = 1.0f;  // Host RAM victim
    scores[0 * E + 2] = 8.0f;  // Host RAM warm
    scores[0 * E + 3] = 15.0f; // Remote hot -> swap with (0,1), gain=14.0
    scores[0 * E + 4] = 9.0f;  // Remote below ratio vs e2 (9 <= 10)
    scores[1 * E + 0] = 0.0f;  // VRAM
    scores[1 * E + 1] = 5.0f;  // Host RAM
    scores[1 * E + 2] = 0.5f;  // Host RAM coldest victim
    scores[1 * E + 4] = 20.0f; // Remote hottest -> swap with (1,2), gain=19.5
    scores[1 * E + 5] = 7.0f;  // Remote -> gain=2.0 (rank #3, excluded by budget=2)

    std::vector<uint8_t> in_ram(static_cast<size_t>(L * E), 0u);
    std::vector<uint8_t> swappable(static_cast<size_t>(L * E), 0u);
    std::vector<uint8_t> claimed_any(static_cast<size_t>(L * E), 0u);
    for (size_t i = 0; i < static_cast<size_t>(L * E); ++i) {
        if (comp_offsets[i] != strata::core::detail::kNoCacheComplement) {
            in_ram[i] = 1u;
            swappable[i] = 1u;
        }
        if (remote.residency()[i] != kRemoteResNone) claimed_any[i] = 1u;
    }

    std::vector<TurnSwapPair> pairs;
    CHECK(select_remote_turn_swap_pairs(
        L, E, 0, L, remote.residency(), claimed_any, host_res, in_ram, swappable, scores,
        /*budget=*/2, /*ratio=*/1.25f, pairs, err));
    CHECK(pairs.size() == 2u);
    if (pairs.size() == 2u) {
        CHECK(pairs[0].layer == 1 && pairs[0].e_in == 4 && pairs[0].e_out == 2);
        CHECK(pairs[1].layer == 0 && pairs[1].e_in == 3 && pairs[1].e_out == 1);
    }

    // Record exact pinned Host RAM slot addresses BEFORE swap to prove in-place overwrite (zero realloc/repin).
    const uint8_t* slot_ptr_l0_e1_before = host_arena.data() + comp_offsets[0 * E + 1];
    const uint8_t* slot_ptr_l1_e2_before = host_arena.data() + comp_offsets[1 * E + 2];

    // 3. Execute live KEEP_EXISTING swap!
    TurnSwapReport rep{};
    CHECK(remote.turn_swap_with_storage(pairs, /*budget=*/2, host_res, make_storage(), rep, err));
    CHECK(rep.epoch == 2ull);
    CHECK(rep.swapped == 2u);
    CHECK(rep.reused == 4u); // N - K = 6 - 2 = 4!
    CHECK(rep.total_remote == 6u);
    CHECK(remote.plan_epoch() == 2ull);

    // Verify Host RAM slot addresses preserved in-place AND now hold exact E_in bytes!
    CHECK(comp_offsets[0 * E + 1] == strata::core::detail::kNoCacheComplement);
    CHECK(comp_offsets[1 * E + 2] == strata::core::detail::kNoCacheComplement);
    CHECK(comp_offsets[0 * E + 3] != strata::core::detail::kNoCacheComplement);
    CHECK(comp_offsets[1 * E + 4] != strata::core::detail::kNoCacheComplement);
    const uint8_t* slot_ptr_l0_e3_after = host_arena.data() + comp_offsets[0 * E + 3];
    const uint8_t* slot_ptr_l1_e4_after = host_arena.data() + comp_offsets[1 * E + 4];
    CHECK(slot_ptr_l0_e3_after == slot_ptr_l0_e1_before);
    CHECK(slot_ptr_l1_e4_after == slot_ptr_l1_e2_before);
    CHECK(std::memcmp(slot_ptr_l0_e3_after, nvme_blobs[0 * E + 3].data(), blob_bytes) == 0);
    CHECK(std::memcmp(slot_ptr_l1_e4_after, nvme_blobs[1 * E + 4].data(), blob_bytes) == 0);

    // Verify remote membership flipped cleanly
    CHECK(!remote.holds(0, 3) && !remote.holds(1, 4));
    CHECK(remote.holds(0, 1) && remote.holds(1, 2));
    CHECK(remote.holds(0, 4) && remote.holds(0, 5) && remote.holds(1, 3) && remote.holds(1, 5));

    // Verify ExpertEval SUCCEEDS on newly remote E_out = (0, 1) and (1, 2) with exact numerical match!
    {
        std::vector<float> rem_out, ref_out;
        CHECK(eval_remote_one(0, 1, rem_out));
        eval_local_ref(nvme_blobs[0 * E + 1].data(), ref_out);
        CHECK(max_abs_diff(rem_out, ref_out) < 1e-5f);

        CHECK(eval_remote_one(1, 2, rem_out));
        eval_local_ref(nvme_blobs[1 * E + 2].data(), ref_out);
        CHECK(max_abs_diff(rem_out, ref_out) < 1e-5f);

        // Verify reused remote expert (0, 5) STILL computes identically!
        CHECK(eval_remote_one(0, 5, rem_out));
        eval_local_ref(nvme_blobs[0 * E + 5].data(), ref_out);
        CHECK(max_abs_diff(rem_out, ref_out) < 1e-5f);
    }

    // Verify worker REJECTS ExpertEval on newly promoted E_in = (0, 3) at epoch=2!
    {
        acrd_expert_client_t* raw = remote.raw_client_for_test();
        CHECK(raw != nullptr);
        const acrd_expert_eval_pair_t ep[1] = {{0u, 3u}};
        const float w1[1] = {1.0f};
        std::vector<float> bad_out(static_cast<size_t>(H), 0.0f);
        char ebuf[256] = {};
        acrd_expert_eval_req_t req{};
        acrd_expert_eval_req_stamp_abi(&req);
        req.plan_epoch = remote.plan_epoch();
        req.layer_id = 0u;
        req.n_embd = static_cast<uint32_t>(H);
        req.n_active_tokens = 1u;
        req.n_pairs = 1u;
        req.wire_dtype = ACRD_DTYPE_F32;
        req.eval_flags = 0u;
        req.pairs = ep;
        req.weights_f32 = w1;
        req.x_f32 = x_tok.data();
        const int32_t brc = acrd_expert_client_eval_begin(raw, &req, ebuf, sizeof(ebuf));
        int32_t frc = -1;
        if (brc == 0) {
            frc = acrd_expert_client_eval_finish(raw, bad_out.data(), 1u, nullptr, nullptr, ebuf, sizeof(ebuf));
        }
        CHECK(brc != 0 || frc != 0);
    }

    // 4. Verify K == 0 is a 0-RPC no-op
    {
        TurnSwapReport rep0{};
        std::vector<TurnSwapPair> empty_pairs;
        CHECK(remote.turn_swap_with_storage(empty_pairs, /*budget=*/2, host_res, make_storage(), rep0, err));
        CHECK(rep0.swapped == 0u && rep0.reused == 6u && rep0.total_remote == 6u && rep0.epoch == 2ull);
        CHECK(remote.plan_epoch() == 2ull);
    }

    // 5. Simulated NVMe read failure -> atomic abort (Host RAM, offsets, residency, epoch 100% untouched!)
    {
        const std::vector<uint8_t> host_snap = host_arena;
        const std::vector<uint64_t> off_snap = comp_offsets;
        const std::vector<uint8_t> res_snap  = remote.residency();
        const std::vector<TurnSwapPair> cand = {{0, 4, 2, 10.0f, 1.0f, 9.0f}};
        fail_nvme_read = true;
        TurnSwapReport rep_io{};
        std::string io_err;
        CHECK(!remote.turn_swap_with_storage(cand, /*budget=*/2, host_res, make_storage(), rep_io, io_err));
        fail_nvme_read = false;

        CHECK(host_arena == host_snap);
        CHECK(comp_offsets == off_snap);
        CHECK(remote.residency() == res_snap);
        CHECK(remote.plan_epoch() == 2ull);
    }

    // 6. Simulated ExpertLoad failure -> atomic rollback (Host RAM & residency maps 100% unchanged,
    //    and worker restored to serve pre-swap remote experts cleanly!)
    {
        const std::vector<uint8_t> host_snap = host_arena;
        const std::vector<uint64_t> off_snap = comp_offsets;
        const std::vector<uint8_t> res_snap  = remote.residency();
        const std::vector<TurnSwapPair> cand = {{0, 4, 2, 10.0f, 1.0f, 9.0f}};
        fail_load_batch = true;
        TurnSwapReport rep_rb{};
        std::string rb_err;
        CHECK(!remote.turn_swap_with_storage(cand, /*budget=*/2, host_res, make_storage(), rep_rb, rb_err));
        fail_load_batch = false;

        CHECK(rep_rb.rolled_back);
        CHECK(!remote.degraded());
        CHECK(host_arena == host_snap);
        CHECK(comp_offsets == off_snap);
        CHECK(remote.residency() == res_snap);
        CHECK(remote.holds(0, 4) && !remote.holds(0, 2));

        // Prove worker rolled back (0, 4) cleanly and still computes exact numerical output!
        std::vector<float> rem_out, ref_out;
        CHECK(eval_remote_one(0, 4, rem_out));
        eval_local_ref(nvme_blobs[0 * E + 4].data(), ref_out);
        CHECK(max_abs_diff(rem_out, ref_out) < 1e-5f);
    }

    remote.close();
    worker.stop();

    if (g_failures == 0) {
        std::printf("accord_turn_swap_loopback_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "accord_turn_swap_loopback_test: %d FAILURE(S)\n", g_failures);
    return 1;
}
