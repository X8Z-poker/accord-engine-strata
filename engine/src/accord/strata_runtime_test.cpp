// SPDX-License-Identifier: MIT
#include "strata_runtime.hpp"
#include "cli_caps.cpp"
#include "spec_adapt_helpers.hpp"
#include "../spec/suffix_drafter.cpp"
#include "../spec/draft_policy.cpp"
#include "../spec/draft_source.cpp"

#define ACCORD_STRATA_REMOTE_TIER_PLAN_ONLY 1
#include "acrd_remote_experts.hpp"

#include "strata/core/expert_source.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/platform/memory.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <new>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

#define CHECK_NEAR(a, b, eps)                                                                      \
    do {                                                                                           \
        const double _va = (double) (a);                                                           \
        const double _vb = (double) (b);                                                           \
        if (std::fabs(_va - _vb) > (eps)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (%.7g) != %s (%.7g)\n", __FILE__, __LINE__, #a, \
                         _va, #b, _vb);                                                            \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

void test_handoff_pack_and_fold() {
    constexpr int32_t HC = 4;
    constexpr int32_t N  = 8;
    for (int32_t T : {1, 4, 8}) {
        const size_t r_elems = (size_t) T * HC * N;
        std::vector<float> hidden_in(r_elems);
        for (size_t i = 0; i < r_elems; ++i) {
            hidden_in[i] = (float) ((int) i - 17) * 0.25f;
        }
        const size_t total = verifier_handoff_elems(T, HC, N);
        CHECK(total == (size_t) T * (HC * N + N + HC));

        // Pre-fill with sentinel NaN/nonzero to ensure packing overwrites/zeroes every slot
        std::vector<float> hand(total, 123.456f);
        pack_verifier_handoff_in(hidden_in.data(), T, HC, N, hand.data());

        // Check R plane exactness
        for (size_t i = 0; i < r_elems; ++i) {
            CHECK(hand[i] == hidden_in[i]);
        }
        // Check bo and inj2 planes strictly zeroed
        for (size_t i = r_elems; i < total; ++i) {
            CHECK(hand[i] == 0.0f);
        }

        // Folding a zero-bo handoff must be exact identity
        std::vector<float> roundtrip(r_elems, -1.0f);
        fold_verifier_handoff_out(hand.data(), T, HC, N, roundtrip.data());
        for (size_t i = 0; i < r_elems; ++i) {
            CHECK(roundtrip[i] == hidden_in[i]);
        }
    }

    // Verify non-zero bo + inj2 fold matches gr_write: R + bo * 2*sigmoid(inj / hc)
    constexpr int32_t T = 3;
    std::vector<float> hand(verifier_handoff_elems(T, HC, N), 0.0f);
    float* R    = hand.data();
    float* bo   = R + T * HC * N;
    float* inj2 = bo + T * N;
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t c = 0; c < HC; ++c) {
            inj2[t * HC + c] = (float) (t * HC + c) - 4.0f;
            for (int32_t d = 0; d < N; ++d) {
                R[(t * HC + c) * N + d] = (float) (t * 100 + c * 10 + d) * 0.1f;
            }
        }
        for (int32_t d = 0; d < N; ++d) {
            bo[t * N + d] = (float) (t + 1) * (float) (d - 3) * 0.5f;
        }
    }
    std::vector<float> folded((size_t) T * HC * N, 0.0f);
    fold_verifier_handoff_out(hand.data(), T, HC, N, folded.data());
    for (int32_t t = 0; t < T; ++t) {
        std::vector<float> single_row((size_t) HC * N, -777.0f);
        fold_verifier_handoff_out_row(hand.data(), T, t, HC, N, single_row.data());
        for (int32_t c = 0; c < HC; ++c) {
            const float w = 2.0f / (1.0f + std::exp(-inj2[t * HC + c] / (float) HC));
            for (int32_t d = 0; d < N; ++d) {
                const float exp_v = R[(t * HC + c) * N + d] + bo[t * N + d] * w;
                CHECK_NEAR(folded[(t * HC + c) * N + d], exp_v, 1e-6);
                CHECK(single_row[(size_t) c * N + d] == folded[(t * HC + c) * N + d]);
            }
        }
    }
    // Out-of-bounds row is a safe no-op
    std::vector<float> sentinel((size_t) HC * N, 42.0f);
    fold_verifier_handoff_out_row(hand.data(), T, -1, HC, N, sentinel.data());
    fold_verifier_handoff_out_row(hand.data(), T, T, HC, N, sentinel.data());
    CHECK(sentinel[0] == 42.0f && sentinel.back() == 42.0f);
}

void test_tap_stitch_plan_and_ordering() {
    const std::vector<int> all_taps = {5, 15, 25, 35, 45};

    // Single-host [0..48)
    {
        const auto p = build_tap_stitch_plan(all_taps, 0, 48, 48);
        CHECK(p.all_local());
        CHECK(p.local_slots.size() == 5);
        CHECK(p.remote_slots.empty());
        CHECK((p.owned_layers == std::vector<uint32_t>{5, 15, 25, 35, 45}));
    }

    // Split [5..48): layer 5 still local
    {
        const auto p = build_tap_stitch_plan(all_taps, 5, 48, 48);
        CHECK(p.all_local());
        CHECK(p.local_slots.size() == 5);
        CHECK(p.remote_slots.empty());
    }

    // Split [8..48): layer 5 remote, {15,25,35,45} local
    {
        const auto p = build_tap_stitch_plan(all_taps, 8, 48, 48);
        CHECK(!p.all_local());
        CHECK((p.remote_slots == std::vector<int32_t>{0}));
        CHECK((p.local_slots == std::vector<int32_t>{1, 2, 3, 4}));
        CHECK((p.owned_layers == std::vector<uint32_t>{15, 25, 35, 45}));

        // Stitch 3 rows starting at local_row0 = 1 and remote_row0 = 2
        constexpr uint32_t W = 4;
        constexpr uint32_t ROWS = 3;
        std::vector<float> local_buf(5 * 4 * W, 0.0f); // 5 total rows, 4 local taps
        for (uint32_t r = 0; r < 5; ++r) {
            for (uint32_t j = 0; j < 4; ++j) {
                for (uint32_t d = 0; d < W; ++d) {
                    const uint32_t lid = p.owned_layers[j];
                    local_buf[(r * 4 + j) * W + d] = (float) (r * 1000 + lid * 10 + d);
                }
            }
        }
        std::vector<float> remote_l5(6 * W, 0.0f);
        for (uint32_t r = 0; r < 6; ++r) {
            for (uint32_t d = 0; d < W; ++d) {
                remote_l5[r * W + d] = (float) (r * 1000 + 5 * 10 + d);
            }
        }
        RemoteTapSlice rem{};
        rem.layer_id  = 5;
        rem.tap_width = W;
        rem.n_rows    = 6;
        rem.data_f32  = remote_l5.data();

        std::vector<float> out(ROWS * 5 * W, -999.0f);
        std::string err;
        CHECK(stitch_taps_host(p, W, ROWS, local_buf.data(), /*local_row0=*/1,
                               &rem, 1, /*remote_row0=*/2, out.data(), err));
        for (uint32_t r = 0; r < ROWS; ++r) {
            // Slot 0 = remote layer 5 at remote_row0 + r
            for (uint32_t d = 0; d < W; ++d) {
                const float exp_v = (float) ((2 + r) * 1000 + 5 * 10 + d);
                CHECK(out[(r * 5 + 0) * W + d] == exp_v);
            }
            // Slots 1..4 = local layers 15,25,35,45 at local_row0 + r
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t lid = p.owned_layers[j];
                for (uint32_t d = 0; d < W; ++d) {
                    const float exp_v = (float) ((1 + r) * 1000 + lid * 10 + d);
                    CHECK(out[(r * 5 + (j + 1)) * W + d] == exp_v);
                }
            }
        }

        // Missing remote tap must fail cleanly
        std::string miss_err;
        CHECK(!stitch_taps_host(p, W, ROWS, local_buf.data(), 0, nullptr, 0, 0, out.data(), miss_err));
        CHECK(!miss_err.empty());

        // Undersized remote tap must fail cleanly
        RemoteTapSlice short_rem = rem;
        short_rem.n_rows = 4; // remote_row0(2) + rows(3) = 5 > 4
        miss_err.clear();
        CHECK(!stitch_taps_host(p, W, ROWS, local_buf.data(), 0, &short_rem, 1, 2, out.data(), miss_err));
        CHECK(!miss_err.empty());
    }

    // Split [20..48): layers 5 & 15 remote, {25,35,45} local
    {
        const auto p = build_tap_stitch_plan(all_taps, 20, 48, 48);
        CHECK((p.remote_slots == std::vector<int32_t>{0, 1}));
        CHECK((p.local_slots == std::vector<int32_t>{2, 3, 4}));
        CHECK((p.owned_layers == std::vector<uint32_t>{25, 35, 45}));
    }

    // Split [46..48): all 5 remote, 0 local
    {
        const auto p = build_tap_stitch_plan(all_taps, 46, 48, 48);
        CHECK(!p.all_local());
        CHECK(p.local_slots.empty());
        CHECK(p.remote_slots.size() == 5);
    }

    // Qwen4-35B-A3B (q4_lite) block-input tap mode: taps [19,23,27,31,35] capture layer+1 [20,24,28,32,36]
    {
        const std::vector<int> q4_taps = {19, 23, 27, 31, 35};
        CHECK(resolve_df2_block_input("auto", "q4_lite", q4_taps));
        CHECK(resolve_df2_block_input("auto", "flash_next", q4_taps));
        CHECK(!resolve_df2_block_input("auto", "flash_next", all_taps));
        CHECK(resolve_df2_block_input("block-input", "flash_next", all_taps));
        CHECK(!resolve_df2_block_input("output", "q4_lite", q4_taps));

        // Full [0..40): all 5 local
        const auto p_full = build_tap_stitch_plan(q4_taps, 0, 40, 40, /*block_input=*/true);
        CHECK(p_full.all_local());
        CHECK(p_full.local_slots.size() == 5);
        CHECK((p_full.owned_layers == std::vector<uint32_t>{19, 23, 27, 31, 35}));

        // Split [20..40): tap 19 captures layer 20, so still local!
        const auto p_20 = build_tap_stitch_plan(q4_taps, 20, 40, 40, /*block_input=*/true);
        CHECK(p_20.all_local());
        CHECK(p_20.local_slots.size() == 5);

        // Split [21..40): tap 19 (cap 20) is remote, [23,27,31,35] (caps 24,28,32,36) are local
        const auto p_21 = build_tap_stitch_plan(q4_taps, 21, 40, 40, /*block_input=*/true);
        CHECK(!p_21.all_local());
        CHECK((p_21.remote_slots == std::vector<int32_t>{0}));
        CHECK((p_21.local_slots == std::vector<int32_t>{1, 2, 3, 4}));
        CHECK((p_21.owned_layers == std::vector<uint32_t>{23, 27, 31, 35}));
    }
}

void test_verify_window_verdicts() {
    const std::vector<int32_t> eos_ids = {151643, 151645};

    // 1. All drafts rejected (T = 5)
    {
        const uint32_t win[5] = {10, 20, 30, 40, 50};
        const int32_t  smp[5] = {99, 30, 40, 50, 60};
        const auto v = evaluate_verify_window(win, smp, 5, eos_ids);
        CHECK(v.kept == 1);
        CHECK(v.accepted_count == 0);
        CHECK(v.upstream_rollback == 4);
        CHECK(!v.stopped_eos);
        CHECK(v.bonus_token == 99);
        CHECK((v.emitted_tokens == std::vector<uint32_t>{99}));
        CHECK((v.emitted_flags == std::vector<uint8_t>{0}));
    }

    // 2. Partial accept: 2 drafts matched, mismatch at slot 2
    {
        const uint32_t win[5] = {10, 20, 30, 40, 50};
        const int32_t  smp[5] = {20, 30, 77, 50, 60};
        const auto v = evaluate_verify_window(win, smp, 5, eos_ids);
        CHECK(v.kept == 3);
        CHECK(v.accepted_count == 2);
        CHECK(v.upstream_rollback == 2);
        CHECK(!v.stopped_eos);
        CHECK(v.bonus_token == 77);
        CHECK((v.emitted_tokens == std::vector<uint32_t>{20, 30, 77}));
        CHECK((v.emitted_flags == std::vector<uint8_t>{0, 0, 0}));
    }

    // 3. Full accept: all 4 drafts matched + bonus at slot 4
    {
        const uint32_t win[5] = {10, 20, 30, 40, 50};
        const int32_t  smp[5] = {20, 30, 40, 50, 60};
        const auto v = evaluate_verify_window(win, smp, 5, eos_ids);
        CHECK(v.kept == 5);
        CHECK(v.accepted_count == 4);
        CHECK(v.upstream_rollback == 0);
        CHECK(!v.stopped_eos);
        CHECK(v.bonus_token == 60);
        CHECK((v.emitted_tokens == std::vector<uint32_t>{20, 30, 40, 50, 60}));
    }

    // 4. EOS at slot 0
    {
        const uint32_t win[4] = {10, 20, 30, 40};
        const int32_t  smp[4] = {151645, 30, 40, 50};
        const auto v = evaluate_verify_window(win, smp, 4, eos_ids);
        CHECK(v.kept == 1);
        CHECK(v.accepted_count == 0);
        CHECK(v.upstream_rollback == 3);
        CHECK(v.stopped_eos);
        CHECK((v.emitted_tokens == std::vector<uint32_t>{151645}));
        CHECK((v.emitted_flags == std::vector<uint8_t>{kEmittedFlagEos}));
    }

    // 5. EOS mid-window (after 2 drafts accepted)
    {
        const uint32_t win[5] = {10, 20, 30, 40, 50};
        const int32_t  smp[5] = {20, 30, 151643, 50, 60};
        const auto v = evaluate_verify_window(win, smp, 5, eos_ids);
        CHECK(v.kept == 3);
        CHECK(v.accepted_count == 2);
        CHECK(v.upstream_rollback == 2);
        CHECK(v.stopped_eos);
        CHECK((v.emitted_tokens == std::vector<uint32_t>{20, 30, 151643}));
        CHECK((v.emitted_flags == std::vector<uint8_t>{0, 0, kEmittedFlagEos}));
    }

    // 6. EOS at bonus slot (full window kept)
    {
        const uint32_t win[3] = {10, 20, 30};
        const int32_t  smp[3] = {20, 30, 151645};
        const auto v = evaluate_verify_window(win, smp, 3, eos_ids);
        CHECK(v.kept == 3);
        CHECK(v.accepted_count == 2);
        CHECK(v.upstream_rollback == 0);
        CHECK(v.stopped_eos);
        CHECK((v.emitted_flags == std::vector<uint8_t>{0, 0, kEmittedFlagEos}));
    }

    // 7. Single-token window (T = 1)
    {
        const uint32_t win[1] = {42};
        const int32_t  smp[1] = {88};
        const auto v = evaluate_verify_window(win, smp, 1, eos_ids);
        CHECK(v.kept == 1);
        CHECK(v.accepted_count == 0);
        CHECK(v.upstream_rollback == 0);
        CHECK(!v.stopped_eos);
        CHECK(v.bonus_token == 88);
    }
}

void test_next_window_and_draft_conf() {
    const std::vector<int32_t> eos_ids = {151645};
    const int32_t drafts[7] = {101, 102, 103, 104, 105, 106, 107};
    const float   probs[7]  = {0.9f, 0.8f, 0.4f, 0.9f, 0.9f, 0.9f, 0.9f};

    // 0.9 >= 0.35 (keep 101), 0.72 >= 0.35 (keep 102), 0.288 < 0.35 (stop)
    {
        const auto w = build_next_window(100, drafts, probs, 7, 7, 8, 50, 16384, 0.35, 248320, eos_ids);
        CHECK((w == std::vector<uint32_t>{100, 101, 102}));
    }

    // draft_conf == 0.0 keeps all up to min(max_draft_tokens, max_window - 1)
    {
        const auto w = build_next_window(100, drafts, probs, 7, 4, 8, 50, 16384, 0.0, 248320, eos_ids);
        CHECK((w == std::vector<uint32_t>{100, 101, 102, 103, 104}));
    }

    // max_context boundary stops adding drafts
    {
        const auto w = build_next_window(100, drafts, probs, 7, 7, 8, 16381, 16384, 0.0, 248320, eos_ids);
        // next_pos=16381 -> i=0 (16382 < 16384), i=1 (16383 < 16384), i=2 (16384 >= 16384 stop)
        CHECK((w == std::vector<uint32_t>{100, 101, 102}));
    }

    // EOS draft is included as final candidate, then stops
    {
        const int32_t d_eos[4] = {101, 151645, 103, 104};
        const float   p_hi[4]  = {0.95f, 0.95f, 0.95f, 0.95f};
        const auto w = build_next_window(100, d_eos, p_hi, 4, 4, 8, 10, 16384, 0.35, 248320, eos_ids);
        CHECK((w == std::vector<uint32_t>{100, 101, 151645}));
    }
}

void test_rollback_and_penalty_rows() {
    CHECK(settle_pending_kept(0, 0) == 0);
    CHECK(settle_pending_kept(5, 0) == 5);
    CHECK(settle_pending_kept(5, 2) == 3);
    CHECK(settle_pending_kept(5, 4) == 1);
    CHECK(settle_pending_kept(5, 99) == 1);

    // Decode window where recent_tokens already ends with window[0] == 30
    {
        const uint32_t recent[3] = {10, 20, 30};
        const uint32_t win[3]    = {30, 40, 50};
        int32_t out[3 * 4];
        build_window_penalty_rows(recent, 3, win, 3, /*is_prefill_final=*/false, 4, out);
        // row 0: [-1, 10, 20, 30]
        CHECK(out[0] == -1 && out[1] == 10 && out[2] == 20 && out[3] == 30);
        // row 1: [10, 20, 30, 40]
        CHECK(out[4] == 10 && out[5] == 20 && out[6] == 30 && out[7] == 40);
        // row 2: [20, 30, 40, 50]
        CHECK(out[8] == 20 && out[9] == 30 && out[10] == 40 && out[11] == 50);
    }

    // prefill_final single token: recent_tokens only (does not append prompt token)
    {
        const uint32_t recent[2] = {10, 20};
        const uint32_t win[1]    = {999};
        int32_t out[4];
        build_window_penalty_rows(recent, 2, win, 1, /*is_prefill_final=*/true, 4, out);
        CHECK(out[0] == -1 && out[1] == -1 && out[2] == 10 && out[3] == 20);
    }
}

void test_fully_resident_and_pool_policy() {
    // Residency checks
    CHECK(!is_stage_fully_resident(0, 0, 0));
    CHECK(!is_stage_fully_resident(4096, 4095, 4095));
    CHECK(!is_stage_fully_resident(4096, 4096, 4095)); // duplicate/short fill guard
    CHECK(is_stage_fully_resident(4096, 4096, 4096));
    CHECK(is_stage_fully_resident(4096, 5000, 4096));

    // Fully resident + auto cpu_threads (<= 0): 1 unpinned worker, no core pinning conflict
    {
        const auto p0 = select_expert_pool_policy(/*fully_resident=*/true, 0);
        CHECK(p0.workers == 1);
        CHECK(!p0.pin);
        CHECK(p0.host_works);

        const auto pneg = select_expert_pool_policy(/*fully_resident=*/true, -4);
        CHECK(pneg.workers == 1);
        CHECK(!pneg.pin);
        CHECK(pneg.host_works);
    }

    // Fully resident + explicit cpu_threads > 0: honors requested count, stays unpinned
    {
        const auto p = select_expert_pool_policy(/*fully_resident=*/true, 4);
        CHECK(p.workers == 4);
        CHECK(!p.pin);
        CHECK(p.host_works);
    }

    // Non-fully-resident: preserves default pinned ExpertPool behavior (0 -> auto, >0 -> explicit)
    {
        const auto pa = select_expert_pool_policy(/*fully_resident=*/false, 0);
        CHECK(pa.workers == 0);
        CHECK(pa.pin);
        CHECK(pa.host_works);

        const auto pe = select_expert_pool_policy(/*fully_resident=*/false, 18);
        CHECK(pe.workers == 18);
        CHECK(pe.pin);
        CHECK(pe.host_works);
    }
}

void test_stage_scoped_unbuffered_sizing() {
    constexpr uint64_t GiB = 1ull << 30;
    constexpr int64_t n_layers = 48;
    constexpr int64_t n_expert = 512;
    // 48 layers x 512 experts x 2.5 MiB = 60 GiB total (1.25 GiB / layer)
    const uint64_t blob_b = (5ull << 19); // 2.5 MiB
    const std::vector<uint64_t> layer_blobs((size_t) n_layers, blob_b);
    const uint64_t full_total = (uint64_t) n_layers * (uint64_t) n_expert * blob_b;
    CHECK(full_total == 60ull * GiB);

    // 1. Full model [0..48) with 0 GPU subtraction matches total expert bytes
    {
        const auto s = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 0, n_layers, /*gpu_resident_bytes=*/0, /*ram_bytes=*/24ull * GiB);
        CHECK(s.stage_bytes == 60ull * GiB);
        CHECK(s.cold_pool_bytes == 60ull * GiB);
        CHECK(s.arena_bytes == 24ull * GiB);
        CHECK(s.read_bytes == 36ull * GiB);
    }

    // 2. Partial stage [8..48) (40 layers = 50 GiB), 10 GiB VRAM resident, 24 GiB RAM complement on 46 GiB avail host:
    //    Stage-scoped cold bytes = 50 - 10 - 24 = 16 GiB; OS file cache room = 46 - 24 - 4 = 18 GiB >= 16 GiB -> FITS.
    //    Whereas unscoped full-48-layer sizing saw 60 - 24 = 36 GiB > 18 GiB -> falsely forced unbuffered!
    {
        const uint64_t avail = 46ull * GiB;
        const uint64_t ram_budget = 24ull * GiB;
        const uint64_t gpu_res = 10ull * GiB;

        const auto full = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 0, n_layers, 0, ram_budget);
        CHECK(!strata::platform::file_cache_keeps(avail, full.arena_bytes, full.read_bytes));

        const auto partial = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 8, 48, gpu_res, ram_budget);
        CHECK(partial.stage_bytes == 50ull * GiB);
        CHECK(partial.cold_pool_bytes == 40ull * GiB);
        CHECK(partial.arena_bytes == 24ull * GiB);
        CHECK(partial.read_bytes == 16ull * GiB);
        CHECK(strata::platform::file_cache_keeps(avail, partial.arena_bytes, partial.read_bytes));

        // recheck_unbuffered consistency after RAM complement (avail shrinks by 24 GiB, arena=0)
        const auto recheck = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 8, 48, gpu_res, /*complement_bytes=*/ram_budget);
        CHECK(recheck.read_bytes == 16ull * GiB);
        CHECK(strata::platform::file_cache_keeps(avail - ram_budget, 0, recheck.read_bytes));
    }

    // 3. Secondary VRAM-only stage [0..8) (8 layers = 10 GiB), 100% VRAM-resident -> 0 cold bytes
    {
        const auto sec = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 0, 8, /*gpu_resident_bytes=*/10ull * GiB, /*ram_bytes=*/0);
        CHECK(sec.stage_bytes == 10ull * GiB);
        CHECK(sec.cold_pool_bytes == 0);
        CHECK(sec.arena_bytes == 0);
        CHECK(sec.read_bytes == 0);
        CHECK(strata::platform::file_cache_keeps(/*avail=*/0, sec.arena_bytes, sec.read_bytes));
    }

    // 4. Saturation & edge-case guards (no underflow on over-counted gpu/ram, invalid ranges)
    {
        const auto sat = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 0, 8, /*gpu_resident_bytes=*/99ull * GiB, /*ram_bytes=*/50ull * GiB);
        CHECK(sat.stage_bytes == 10ull * GiB);
        CHECK(sat.cold_pool_bytes == 0);
        CHECK(sat.arena_bytes == 0);
        CHECK(sat.read_bytes == 0);

        const auto ram_cap = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 0, 8, /*gpu_resident_bytes=*/4ull * GiB, /*ram_bytes=*/20ull * GiB);
        CHECK(ram_cap.cold_pool_bytes == 6ull * GiB);
        CHECK(ram_cap.arena_bytes == 6ull * GiB);
        CHECK(ram_cap.read_bytes == 0);

        const auto empty = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 12, 12, 0, 0);
        CHECK(empty.stage_bytes == 0 && empty.read_bytes == 0);

        const auto rev = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, 20, 10, 0, 0);
        CHECK(rev.stage_bytes == 0 && rev.read_bytes == 0);

        const auto clamp_hi = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_blobs, n_expert, -5, 100, 0, 0);
        CHECK(clamp_hi.stage_bytes == full_total);
    }
}

void test_multi_device_margin_and_split_planning() {
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t MiB = 1ull << 20;

    // Effective VRAM margin calculation
    CHECK_NEAR(compute_device_effective_margin_mib(1728.0, 16ull * GiB, false, 0), 1728.0, 1e-6);
    CHECK_NEAR(compute_device_effective_margin_mib(1728.0, 16ull * GiB, true, 16ull * GiB), 1728.0, 1e-6);
    CHECK_NEAR(compute_device_effective_margin_mib(1728.0, 16ull * GiB, true, 12ull * GiB), 4096.0, 1e-6);
    CHECK_NEAR(compute_device_effective_margin_mib(1728.0, 16ull * GiB, true, 15ull * GiB), 1728.0, 1e-6);
    CHECK_NEAR(compute_device_effective_margin_mib(1728.0, 16ull * GiB, true, 12ull * GiB - 1), 4097.0, 1e-6);
    CHECK_NEAR(compute_device_effective_margin_mib(1728.0, 0, true, 12ull * GiB), 1728.0, 1e-6);
    CHECK_NEAR(compute_device_effective_margin_mib(-50.0, 0, false, 0), 0.0, 1e-6);

    // Explicit split validation
    {
        std::string err;
        CHECK(validate_device_splits({}, 1, 0, 48, err));
        CHECK(!validate_device_splits({24}, 1, 0, 48, err));
        CHECK(validate_device_splits({18}, 2, 0, 48, err));
        CHECK(validate_device_splits({20, 34}, 3, 8, 48, err));
        CHECK(!validate_device_splits({8}, 2, 8, 48, err));
        CHECK(!validate_device_splits({48}, 2, 8, 48, err));
        CHECK(!validate_device_splits({24, 24}, 3, 0, 48, err));
        CHECK(!validate_device_splits({30, 20}, 3, 0, 48, err));
        CHECK(!validate_device_splits({18}, 3, 0, 48, err));
    }

    // Explicit split passthrough
    {
        std::vector<int32_t> splits;
        std::string err;
        CHECK(plan_multi_device_splits(0, 48, {12ll * (int64_t) GiB, 14ll * (int64_t) GiB}, {18}, splits, err));
        CHECK((splits == std::vector<int32_t>{18}));
    }

    // Auto-split equal GPUs: [0..48) -> {24}
    {
        std::vector<int32_t> splits;
        std::string err;
        CHECK(plan_multi_device_splits(0, 48, {12ll * (int64_t) GiB, 12ll * (int64_t) GiB}, {}, splits, err));
        CHECK((splits == std::vector<int32_t>{24}));
    }

    // Auto-split asymmetric GPUs (5 GiB + 20 GiB = 1:4 ratio on 48 layers -> 10 + 38 -> split at 10)
    {
        std::vector<int32_t> splits;
        std::string err;
        CHECK(plan_multi_device_splits(0, 48, {5ll * (int64_t) GiB, 20ll * (int64_t) GiB}, {}, splits, err));
        CHECK((splits == std::vector<int32_t>{10}));
    }

    // Auto-split extreme asymmetry respects 3-layer minimum floor when total >= 3*N
    {
        std::vector<int32_t> splits;
        std::string err;
        CHECK(plan_multi_device_splits(0, 48, {1ll * (int64_t) MiB, 64ll * (int64_t) GiB}, {}, splits, err));
        CHECK((splits == std::vector<int32_t>{3}));
    }

    // Auto-split 3 equal GPUs on partial stage [8..48) (40 layers -> 13, 13, 14 -> cuts 21, 34)
    {
        std::vector<int32_t> splits;
        std::string err;
        CHECK(plan_multi_device_splits(8, 48, {10ll * (int64_t) GiB, 10ll * (int64_t) GiB, 10ll * (int64_t) GiB}, {}, splits, err));
        CHECK(splits.size() == 2);
        CHECK(splits[0] > 8 && splits[1] > splits[0] && splits[1] < 48);
        CHECK(splits[0] - 8 >= 13 && splits[1] - splits[0] >= 13 && 48 - splits[1] >= 13);
    }

    // Auto-split tiny layer count [10..12) across 2 GPUs -> {11}
    {
        std::vector<int32_t> splits;
        std::string err;
        CHECK(plan_multi_device_splits(10, 12, {8ll * (int64_t) GiB, 16ll * (int64_t) GiB}, {}, splits, err));
        CHECK((splits == std::vector<int32_t>{11}));
    }

    // Auto-split zero usable VRAM fallback -> even split {24}
    {
        std::vector<int32_t> splits;
        std::string err;
        CHECK(plan_multi_device_splits(0, 48, {0, 0}, {}, splits, err));
        CHECK((splits == std::vector<int32_t>{24}));
    }

    // Reject more devices than layers
    {
        std::vector<int32_t> splits;
        std::string err;
        CHECK(!plan_multi_device_splits(0, 2, {8ll * (int64_t) GiB, 8ll * (int64_t) GiB, 8ll * (int64_t) GiB}, {}, splits, err));
        CHECK(!err.empty());
    }
}

void test_remote_expert_config_and_selection() {
    // 1. Wire quant parser
    {
        uint8_t dt = 0;
        std::string err;
        CHECK(parse_remote_wire_dtype("", dt, err) && dt == kRemoteWireQ8_0);
        CHECK(parse_remote_wire_dtype("Q8_0", dt, err) && dt == kRemoteWireQ8_0);
        CHECK(parse_remote_wire_dtype("bf16", dt, err) && dt == kRemoteWireBF16);
        CHECK(parse_remote_wire_dtype("fp16", dt, err) && dt == kRemoteWireF16);
        CHECK(parse_remote_wire_dtype("f32", dt, err) && dt == kRemoteWireF32);
        CHECK(!parse_remote_wire_dtype("int4", dt, err) && !err.empty());
    }

    // 2. Config parsing (unset = empty; valid multi-entry; invalid & raw: secret rejected)
    {
        std::vector<AcrdRemoteConfig> cfgs;
        std::string err;
        CHECK(parse_remote_configs_from_strings("", "", "", "", "", "", "", "", cfgs, err));
        CHECK(cfgs.empty());

        const std::string hex64 =
            "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
        CHECK(parse_remote_configs_from_strings(
            "127.0.0.1:30550, 192.0.2.10:30551", hex64, "", "bf16", "12.5", "warm_split", "1", "60", cfgs, err));
        CHECK(cfgs.size() == 2);
        CHECK(cfgs[0].addr == "127.0.0.1:30550");
        CHECK(cfgs[1].addr == "192.0.2.10:30551");
        CHECK(cfgs[0].secret_bytes.size() == 32u && cfgs[0].secret_bytes[0] == 0x00u && cfgs[0].secret_bytes[31] == 0x1fu);
        CHECK(cfgs[0].wire_dtype == kRemoteWireBF16);
        CHECK_NEAR(cfgs[0].max_gib, 12.5, 1e-9);
        CHECK(cfgs[0].warm_split);
        CHECK(cfgs[0].skip_load);
        CHECK(cfgs[0].io_timeout_secs == 60);

        // Secret file path passthrough and unset MAX_GIB sentinel (< 0 -> worker hello budget)
        CHECK(parse_remote_configs_from_strings(
            "127.0.0.1:30550", "", "cluster.secret", "", "", "", "", "", cfgs, err));
        CHECK(cfgs.size() == 1 && cfgs[0].secret_bytes.empty() && cfgs[0].secret_file_path == "cluster.secret");
        CHECK(cfgs[0].max_gib < 0.0);

        // Per-worker comma-separated MAX_GIB (with 0 = disabled), negative rejection, and count mismatch rejection
        CHECK(parse_remote_configs_from_strings(
            "192.0.2.1:30552, 127.0.0.1:30552, 192.0.2.2:30550",
            "", "cluster.secret", "q8_0", "4.71, 0, 20.0", "cold_tail", "", "900", cfgs, err));
        CHECK(cfgs.size() == 3);
        CHECK_NEAR(cfgs[0].max_gib, 4.71, 1e-9);
        CHECK_NEAR(cfgs[1].max_gib, 0.0, 1e-9);
        CHECK_NEAR(cfgs[2].max_gib, 20.0, 1e-9);
        CHECK(!parse_remote_configs_from_strings(
            "127.0.0.1:30550", "", "cluster.secret", "q8_0", "-1", "", "", "", cfgs, err));
        CHECK(!parse_remote_configs_from_strings(
            "192.0.2.1:30552,127.0.0.1:30552,192.0.2.2:30550",
            "", "cluster.secret", "q8_0", "4.71,5.24", "", "", "", cfgs, err));
        CHECK(!parse_remote_configs_from_strings(
            "192.0.2.1:30552,127.0.0.1:30552",
            "", "cluster.secret", "q8_0", "4.71,", "", "", "", cfgs, err));

        // Reject legacy raw: secret, non-64-hex secret, missing port, >3 workers, invalid mode
        CHECK(!parse_remote_configs_from_strings("127.0.0.1:30550", "raw:legacy-secret", "", "", "", "", "", "", cfgs, err));
        CHECK(!parse_remote_configs_from_strings("127.0.0.1:30550", "deadbeef", "", "", "", "", "", "", cfgs, err));
        CHECK(!parse_remote_configs_from_strings("127.0.0.1", "", "", "", "", "", "", "", cfgs, err));
        CHECK(!parse_remote_configs_from_strings(
            "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4", "", "", "", "", "", "", "", cfgs, err));
        CHECK(!parse_remote_configs_from_strings("127.0.0.1:30550", "", "", "", "", "bogus", "", "", cfgs, err));
    }

    // 3. Cold-tail selection (strictly disjoint from VRAM, local RAM, claimed, and unsupported layers)
    {
        constexpr int32_t L = 4, E = 4;
        const std::vector<uint64_t> raw_b = {1000, 1000, 1000, 1000};
        const std::vector<uint64_t> pad_b = {1088, 1088, 1088, 1088};
        const std::vector<uint8_t>  sup   = {1, 1, 0, 1}; // layer 2 unsupported
        std::vector<int32_t> host_res(L * E, -1);
        std::vector<uint8_t> local_ram(L * E, 0);
        std::vector<uint8_t> claimed(L * E, 0);

        // Layer 0: e0 VRAM, e1 RAM, e2 cold, e3 cold
        host_res[0 * E + 0] = 0;
        local_ram[0 * E + 1] = 1;
        // Layer 1: e0 VRAM, e1 claimed, e2 RAM, e3 cold
        host_res[1 * E + 0] = 1;
        claimed[1 * E + 1] = 1;
        local_ram[1 * E + 2] = 1;
        // Layer 2: unsupported -> must never be selected
        // Layer 3: outside stage [0..3) -> must never be selected

        // Ranked order: (0,0)[VRAM], (0,1)[RAM], (1,3)[cold#1], (0,3)[cold#2], (2,0)[unsupported]
        // Note (0,2) is unranked cold -> picked by sweep pass after ranked cold experts.
        const std::vector<std::pair<int32_t, int32_t>> ranked = {
            {0, 0}, {0, 1}, {1, 3}, {0, 3}, {2, 0}, {3, 0}
        };

        // Budget allows 2 padded experts (2 * 1088 = 2176 < 2500 < 3 * 1088)
        RemoteSelectionResult res{};
        std::string err;
        CHECK(select_remote_experts(L, E, 0, 3, raw_b, pad_b, sup, ranked, host_res, local_ram, claimed,
                                    /*max_bytes=*/2500, /*warm_split=*/false, res, err));
        CHECK(res.selected.size() == 2);
        CHECK((res.selected[0] == std::pair<int32_t, int32_t>{1, 3}));
        CHECK((res.selected[1] == std::pair<int32_t, int32_t>{0, 3}));
        CHECK(res.raw_bytes == 2000);
        CHECK(res.padded_bytes == 2176);
        CHECK(res.cold_assigned == 2);

        // Larger budget picks all 3 supported cold experts: (1,3), (0,3), then unranked (0,2)
        CHECK(select_remote_experts(L, E, 0, 3, raw_b, pad_b, sup, ranked, host_res, local_ram, claimed,
                                    /*max_bytes=*/10000, /*warm_split=*/false, res, err));
        CHECK(res.selected.size() == 3);
        CHECK((res.selected[2] == std::pair<int32_t, int32_t>{0, 2}));
        CHECK(res.cold_assigned == 3);

        // warm_split takes all 3 cold experts first, then coldest local-RAM experts ((0,1) and (1,2))
        CHECK(select_remote_experts(L, E, 0, 3, raw_b, pad_b, sup, ranked, host_res, local_ram, claimed,
                                    /*max_bytes=*/10000, /*warm_split=*/true, res, err));
        CHECK(res.selected.size() == 5);
        CHECK(res.cold_assigned == 3);
    }
}

void test_remote_expert_dynamic_local_ram_yield() {
    constexpr int32_t L = 2;
    constexpr int32_t E = 8;
    std::vector<uint8_t> residency(L * E, kRemoteResNone);
    std::vector<int32_t> primary_res(L * E, -1);
    std::vector<uint8_t> local_ram(L * E, 0);

    // Layer 0: e1 = VRAM, e3 & e5 = cold_tail on remote, e6 = explicit warm_split on remote
    primary_res[0 * E + 1] = 0;
    residency[0 * E + 3] = kRemoteResColdTail;
    residency[0 * E + 5] = kRemoteResColdTail;
    residency[0 * E + 6] = kRemoteResWarmSplit;
    local_ram[0 * E + 6] = 1;

    std::vector<uint8_t> owns_mask(16, 0);
    std::vector<int16_t> tok_to_active(8, -1);
    std::vector<uint16_t> active_tok_orig;
    std::vector<uint32_t> pair_out_slots;
    std::vector<std::pair<uint16_t, uint16_t>> pairs;

    auto is_local_ram = [&](int64_t l, int32_t e) -> bool {
        return local_ram[static_cast<size_t>(l) * E + static_cast<size_t>(e)] != 0u;
    };
    auto run_plan = [&](const std::vector<int32_t>& ids, int64_t n_tok, int64_t k,
                        const std::vector<int32_t>& kind, RemoteYieldCounts& yields) -> size_t {
        pairs.clear();
        return plan_remote_eval_batch(
            /*layer=*/0, E, ids.data(), n_tok, k, kind.data(), primary_res.data(),
            residency, is_local_ram, owns_mask, tok_to_active, active_tok_orig, pair_out_slots,
            [&](uint16_t a, uint16_t e) { pairs.emplace_back(a, e); }, yields);
    };

    // 1. Before adaptive promotion: cold_tail expert (0, 3) is held and claimed by remote.
    CHECK(remote_tier_holds_expert(residency[0 * E + 3], is_local_ram(0, 3)));
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({3, 1}, /*n_tok=*/1, /*k=*/2, {-1, 0}, y);
        CHECK(n == 1 && y.vram == 0 && y.pcie == 0 && y.ram == 0);
        CHECK(owns_mask[0] == 1 && owns_mask[1] == 0);
        CHECK(active_tok_orig.size() == 1 && active_tok_orig[0] == 0);
        CHECK(pairs.size() == 1 && pairs[0].first == 0 && pairs[0].second == 3);
        CHECK(pair_out_slots.size() == 1 && pair_out_slots[0] == 0);
    }

    // 2. Phase 0 promotes (0, 3) into local host RAM -> remote automatically yields (0-RTT skip).
    local_ram[0 * E + 3] = 1;
    CHECK(!remote_tier_holds_expert(residency[0 * E + 3], is_local_ram(0, 3)));
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({3, 1, 3, 1}, /*n_tok=*/2, /*k=*/2, {-1, 0, -1, 0}, y);
        CHECK(n == 0);
        CHECK(y.ram == 2 && y.vram == 0 && y.pcie == 0);
        CHECK(owns_mask[0] == 0 && owns_mask[1] == 0 && owns_mask[2] == 0 && owns_mask[3] == 0);
        CHECK(active_tok_orig.empty());
        CHECK(pairs.empty());
    }

    // 2b. Promoted (0, 3) served via GPU PCIe DMA (`kind == 1`) counts under `yields.pcie` (0-RTT skip).
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({3, 1}, /*n_tok=*/1, /*k=*/2, {1, 0}, y);
        CHECK(n == 0 && y.pcie == 1 && y.ram == 0 && y.vram == 0);
    }

    // 3. Mixed window: promoted (0, 3) yields to local RAM while unpromoted (0, 5) still dispatches remotely.
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({3, 1, 5, 3}, /*n_tok=*/2, /*k=*/2, {-1, 0, -1, -1}, y);
        CHECK(n == 1);
        CHECK(y.ram == 2 && y.pcie == 0 && y.vram == 0);
        CHECK(owns_mask[0] == 0 && owns_mask[1] == 0 && owns_mask[2] == 1 && owns_mask[3] == 0);
        CHECK(active_tok_orig.size() == 1 && active_tok_orig[0] == 1);
        CHECK(pairs.size() == 1 && pairs[0].first == 0 && pairs[0].second == 5);
        CHECK(pair_out_slots.size() == 1 && pair_out_slots[0] == 2);
    }

    // 4. Phase 1 promotes (0, 3) -> VRAM, then evicts -> local RAM, then Phase 0 evicts -> cold remote reclaims.
    primary_res[0 * E + 3] = 4;
    local_ram[0 * E + 3] = 0;
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({3}, /*n_tok=*/1, /*k=*/1, {-1}, y);
        CHECK(n == 0 && y.vram == 1 && y.ram == 0 && owns_mask[0] == 0);
    }
    primary_res[0 * E + 3] = -1;
    local_ram[0 * E + 3] = 1;
    CHECK(!remote_tier_holds_expert(residency[0 * E + 3], is_local_ram(0, 3)));
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({3}, /*n_tok=*/1, /*k=*/1, {-1}, y);
        CHECK(n == 0 && y.ram == 1 && y.vram == 0 && owns_mask[0] == 0);
    }
    local_ram[0 * E + 3] = 0;
    CHECK(remote_tier_holds_expert(residency[0 * E + 3], is_local_ram(0, 3)));
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({3}, /*n_tok=*/1, /*k=*/1, {-1}, y);
        CHECK(n == 1 && y.ram == 0 && y.vram == 0 && owns_mask[0] == 1);
    }

    // 5. Explicit warm_split expert (0, 6) stays remote while in local RAM, but still yields to VRAM.
    CHECK(remote_tier_holds_expert(residency[0 * E + 6], is_local_ram(0, 6)));
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({6}, /*n_tok=*/1, /*k=*/1, {-1}, y);
        CHECK(n == 1 && y.ram == 0 && y.vram == 0 && owns_mask[0] == 1);
    }
    primary_res[0 * E + 6] = 2;
    {
        RemoteYieldCounts y{};
        const size_t n = run_plan({6}, /*n_tok=*/1, /*k=*/1, {-1}, y);
        CHECK(n == 0 && y.vram == 1 && y.ram == 0 && owns_mask[0] == 0);
    }
}

void test_ram_adapt_burst_and_profile_ema() {
    // 1. RAM adapt burst budget policy (unset = default unchanged; STRATA_RAM_ADAPT=0 stays 0;
    //    warmed EMA startup profile auto-damps Burst to prevent SSD thrash)
    {
        const auto def_b = compute_ram_adapt_budget(12, 0, 50);
        CHECK(def_b.file_cap == 12 && def_b.per_layer_cap == 6u);

        const auto def_warm = compute_ram_adapt_budget(12, 0, 50, /*ema_loaded_updates=*/5);
        CHECK(def_warm.file_cap == 12 && def_warm.per_layer_cap == 6u);

        const auto off_b = compute_ram_adapt_budget(0, 48, 50);
        CHECK(off_b.file_cap == 0 && off_b.per_layer_cap == 6u);

        const auto off_warm = compute_ram_adapt_budget(0, 64, 50, /*ema_loaded_updates=*/3);
        CHECK(off_warm.file_cap == 0 && off_warm.per_layer_cap == 6u);

        // Cold start (ema_loaded_updates == 0 or 1): full Burst speed
        const auto burst_active = compute_ram_adapt_budget(1, 48, 12, /*ema_loaded_updates=*/0);
        CHECK(burst_active.file_cap == 48 && burst_active.per_layer_cap == 12u);

        const auto burst_early = compute_ram_adapt_budget(1, 64, 12, /*ema_loaded_updates=*/1);
        CHECK(burst_early.file_cap == 64 && burst_early.per_layer_cap == 16u);

        const auto burst_settled = compute_ram_adapt_budget(1, 48, 0, /*ema_loaded_updates=*/0);
        CHECK(burst_settled.file_cap == 1 && burst_settled.per_layer_cap == 12u);

        const auto burst_clamped = compute_ram_adapt_budget(12, 999, 5, /*ema_loaded_updates=*/0);
        CHECK(burst_clamped.file_cap == 256 && burst_clamped.per_layer_cap == 16u);

        // Warmed EMA (ema_loaded_updates >= 2): auto-damped during normal misses, gentle cap on severe misses
        const auto warm_normal_1 = compute_ram_adapt_budget(1, 64, 12, /*ema_loaded_updates=*/2);
        CHECK(warm_normal_1.file_cap == 1 && warm_normal_1.per_layer_cap == 6u);

        const auto warm_normal_12 = compute_ram_adapt_budget(12, 64, 23, /*ema_loaded_updates=*/4);
        CHECK(warm_normal_12.file_cap == 12 && warm_normal_12.per_layer_cap == 6u);

        const auto warm_severe = compute_ram_adapt_budget(1, 64, 24, /*ema_loaded_updates=*/2);
        CHECK(warm_severe.file_cap == 16 && warm_severe.per_layer_cap == 6u);

        const auto warm_severe_small = compute_ram_adapt_budget(1, 32, 30, /*ema_loaded_updates=*/3);
        CHECK(warm_severe_small.file_cap == 8 && warm_severe_small.per_layer_cap == 6u);

        const auto warm_severe_high_base = compute_ram_adapt_budget(20, 64, 30, /*ema_loaded_updates=*/3);
        CHECK(warm_severe_high_base.file_cap == 20 && warm_severe_high_base.per_layer_cap == 6u);

        const auto warm_severe_huge_burst = compute_ram_adapt_budget(1, 999, 40, /*ema_loaded_updates=*/5);
        CHECK(warm_severe_huge_burst.file_cap == 16 && warm_severe_huge_burst.per_layer_cap == 6u);
    }

    // 2. Persistent EMA expert profile merge, atomic save/overwrite, load, and ranking
    {
        constexpr int32_t L = 2;
        constexpr int32_t E = 4;
        std::vector<float> ema(L * E, 0.0f);
        uint64_t updates = 0;

        // Turn 1: Japanese hot experts (0, 3) and (1, 2)
        std::vector<float> t1(L * E, 0.0f);
        t1[0 * E + 3] = 10.0f;
        t1[1 * E + 2] = 25.0f;
        merge_profile_ema(ema, t1, updates);
        CHECK(updates == 1);
        CHECK_NEAR(ema[0 * E + 3], 10.0, 1e-6);
        CHECK_NEAR(ema[1 * E + 2], 25.0, 1e-6);

        const auto tmp_dir = std::filesystem::temp_directory_path();
        const std::string ema_path = (tmp_dir / "accord_strata_ema_unit_test.bin").string();
        std::error_code ec;
        std::filesystem::remove(ema_path, ec);

        std::string err;
        CHECK(write_profile_ema_atomic(ema_path, L, E, ema, updates, err));

        // Turn 2: decay + new heat, then atomic overwrite of existing file
        std::vector<float> t2(L * E, 0.0f);
        t2[0 * E + 3] = 20.0f;
        merge_profile_ema(ema, t2, updates, /*decay=*/0.80f);
        CHECK(updates == 2);
        CHECK_NEAR(ema[0 * E + 3], 28.0, 1e-5); // 10*0.8 + 20
        CHECK_NEAR(ema[1 * E + 2], 20.0, 1e-5); // 25*0.8 + 0
        CHECK(write_profile_ema_atomic(ema_path, L, E, ema, updates, err));

        // Reload and verify geometry check + ranking order
        std::vector<float> loaded;
        uint64_t loaded_updates = 0;
        CHECK(read_profile_ema(ema_path, L, E, loaded, loaded_updates, err));
        CHECK(loaded_updates == 2);
        CHECK_NEAR(loaded[0 * E + 3], 28.0, 1e-5);
        CHECK_NEAR(loaded[1 * E + 2], 20.0, 1e-5);

        std::vector<float> bad;
        uint64_t bad_u = 0;
        CHECK(!read_profile_ema(ema_path, L + 1, E, bad, bad_u, err));

        const std::vector<std::pair<int32_t, int32_t>> fallback = {{0, 1}, {1, 0}};
        const auto ranked = rank_stage_from_ema(L, E, 0, L, loaded, fallback);
        CHECK(ranked.size() == static_cast<size_t>(L * E));
        CHECK((ranked[0] == std::pair<int32_t, int32_t>{0, 3})); // heat 28
        CHECK((ranked[1] == std::pair<int32_t, int32_t>{1, 2})); // heat 20
        CHECK((ranked[2] == std::pair<int32_t, int32_t>{0, 1})); // tie-break via fallback_ranked
        CHECK((ranked[3] == std::pair<int32_t, int32_t>{1, 0})); // tie-break via fallback_ranked

        std::filesystem::remove(ema_path, ec);
    }
}

void test_model_hash_and_delta_bitmap() {
    // 1. Verify FIPS 180-4 SHA-256 against NIST standard test vectors
    auto to_hex = [](const std::array<uint8_t, 32>& h) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s;
        s.reserve(64);
        for (uint8_t b : h) {
            s.push_back(kHex[b >> 4]);
            s.push_back(kHex[b & 0x0Fu]);
        }
        return s;
    };
    {
        Sha256 s0;
        CHECK(to_hex(s0.finish()) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

        Sha256 s1;
        s1.update("abc", 3);
        CHECK(to_hex(s1.finish()) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

        Sha256 s2;
        const char* v2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        s2.update(v2, std::strlen(v2));
        CHECK(to_hex(s2.finish()) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    }

    // 2. Deterministic non-zero model_hash sensitive to shard header/mid/tail/size and layer quant types
    {
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const std::string p1 = (tmp_dir / "accord_strata_hash_test_a.gguf").string();
        const std::string p2 = (tmp_dir / "accord_strata_hash_test_b.gguf").string();
        std::vector<uint8_t> data(100000u, 0x3Cu);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
        }
        auto write_blob = [](const std::string& path, const std::vector<uint8_t>& buf) {
            std::ofstream ofs(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            return ofs.good();
        };
        CHECK(write_blob(p1, data));
        CHECK(write_blob(p2, data));

        std::vector<LayerHashSpec> specs = {
            {23u, 23u, 6u, 1024ull},
            {12u, 12u, 8u, 2048ull},
        };
        std::array<uint8_t, 32> h_a{}, h_a2{}, h_mid{}, h_quant{};
        std::string err;
        CHECK(compute_model_hash_from_shards(2u, 4u, 2560u, 640u, specs, {p1}, h_a, err));
        CHECK(!is_all_zero_hash(h_a.data()));
        // Identical content in another path yields identical hash (path-independent!)
        CHECK(compute_model_hash_from_shards(2u, 4u, 2560u, 640u, specs, {p2}, h_a2, err));
        CHECK(h_a == h_a2);

        // Mutate a single byte near the middle of the shard -> hash changes!
        data[data.size() / 2u] ^= 0x01u;
        CHECK(write_blob(p2, data));
        CHECK(compute_model_hash_from_shards(2u, 4u, 2560u, 640u, specs, {p2}, h_mid, err));
        CHECK(h_mid != h_a);

        // Mutate layer quant type -> hash changes even for identical shard bytes!
        specs[1].down_type = 6u;
        CHECK(compute_model_hash_from_shards(2u, 4u, 2560u, 640u, specs, {p1}, h_quant, err));
        CHECK(h_quant != h_a);

        std::error_code ec;
        std::filesystem::remove(p1, ec);
        std::filesystem::remove(p2, ec);
    }

    // 3. Delta missing_bitmap filtering + trailing-bit & count validation
    {
        const std::vector<std::pair<int32_t, int32_t>> assigned = {
            {0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}, {2, 0}, {2, 1}, {2, 2}, {3, 0}
        }; // 10 items -> 2 bitmap bytes (top 6 bits of byte 1 unused)
        std::vector<std::pair<int32_t, int32_t>> missing;
        uint32_t reused = 0;
        std::string err;

        // All reused (0 bytes to stream)
        const uint8_t bm_none[2] = {0x00u, 0x00u};
        CHECK(filter_missing_assignments(assigned, bm_none, 2, 10u, missing, reused, err));
        CHECK(reused == 10u && missing.empty());

        // Partial delta: indices 1, 4, 9 missing (byte 0 = 0b00010010 = 0x12, byte 1 = 0b00000010 = 0x02)
        const uint8_t bm_part[2] = {0x12u, 0x02u};
        CHECK(filter_missing_assignments(assigned, bm_part, 2, 7u, missing, reused, err));
        CHECK(reused == 7u && missing.size() == 3u);
        CHECK((missing[0] == std::pair<int32_t, int32_t>{0, 1}));
        CHECK((missing[1] == std::pair<int32_t, int32_t>{1, 1}));
        CHECK((missing[2] == std::pair<int32_t, int32_t>{3, 0}));

        // Reject non-zero trailing unused bit (bit 10 -> 0x04 in byte 1)
        const uint8_t bm_bad_trail[2] = {0x12u, 0x06u};
        CHECK(!filter_missing_assignments(assigned, bm_bad_trail, 2, 7u, missing, reused, err));

        // Reject mismatched already_loaded count
        CHECK(!filter_missing_assignments(assigned, bm_part, 2, 6u, missing, reused, err));

        // Reject wrong bitmap byte length
        CHECK(!filter_missing_assignments(assigned, bm_part, 1, 7u, missing, reused, err));
    }
}

void test_remote_turn_swap_policy_and_selection() {
    // 1. Config parsing & defaults (byte-identical default = 0 OFF, ratio = 1.25 clamped >= 1.0)
    {
        RemoteTurnSwapConfig cfg{};
        std::string err;
        CHECK(parse_remote_turn_swap_config_from_strings("", "", cfg, err));
        CHECK(cfg.budget == 0);
        CHECK_NEAR(cfg.ratio, 1.25, 1e-6);

        CHECK(parse_remote_turn_swap_config_from_strings("128", "1.5", cfg, err));
        CHECK(cfg.budget == 128);
        CHECK_NEAR(cfg.ratio, 1.5, 1e-6);

        // Ratio below 1.0 is clamped to 1.0
        CHECK(parse_remote_turn_swap_config_from_strings("64", "0.5", cfg, err));
        CHECK(cfg.budget == 64);
        CHECK_NEAR(cfg.ratio, 1.0, 1e-6);

        // Reject negative / non-numeric / non-positive ratio
        CHECK(!parse_remote_turn_swap_config_from_strings("-1", "", cfg, err));
        CHECK(!parse_remote_turn_swap_config_from_strings("abc", "", cfg, err));
        CHECK(!parse_remote_turn_swap_config_from_strings("16", "0.0", cfg, err));
        CHECK(!parse_remote_turn_swap_config_from_strings("16", "nan", cfg, err));
    }

    // 2. STRATA_RAM_ADAPT default cap interaction:
    //    - unset + turn_swap > 0 + remote active -> 0 (Decode file_rd = 0)
    //    - unset + turn_swap == 0 or remote inactive -> 12 (byte-identical default)
    //    - explicit STRATA_RAM_ADAPT always honored
    {
        CHECK(resolve_ram_adapt_file_cap("", 128, /*remote_active=*/true) == 0);
        CHECK(resolve_ram_adapt_file_cap("", 0,   /*remote_active=*/true) == 12);
        CHECK(resolve_ram_adapt_file_cap("", 128, /*remote_active=*/false) == 12);
        CHECK(resolve_ram_adapt_file_cap("8", 128, /*remote_active=*/true) == 8);
        CHECK(resolve_ram_adapt_file_cap("0", 0,   /*remote_active=*/false) == 0);
    }

    // 3. Same-layer 1-to-1 selection: VRAM exclusion, non-writable Host RAM exclusion,
    //    strict ratio filter (> ratio * score_out and > 0), multi-worker exclusion, and global gain cap.
    {
        constexpr int32_t L = 3;
        constexpr int32_t E = 6;
        const size_t total = static_cast<size_t>(L * E);
        std::vector<uint8_t> remote_res(total, kRemoteResNone);
        std::vector<uint8_t> remote_any(total, 0u);
        std::vector<int32_t> host_res(total, -1);
        std::vector<uint8_t> in_ram(total, 0u);
        std::vector<uint8_t> swappable(total, 0u);
        std::vector<float>   scores(total, 0.0f);

        auto idx = [&](int32_t l, int32_t e) { return static_cast<size_t>(l * E + e); };

        // Layer 0:
        //   e0: VRAM-resident with score 0.0 -> MUST NEVER be evicted even though score is lowest!
        //   e1: Host RAM (swappable), score 2.0
        //   e2: Host RAM (NOT swappable, e.g. override/rotated), score 0.0 -> MUST be excluded!
        //   e3: Host RAM (swappable), score 10.0
        //   e4: Remote-only, score 12.0 -> beats e1 (12 > 1.25*2 = 2.5, gain=10.0), does NOT beat e3 (12 <= 1.25*10 = 12.5)
        //   e5: Remote-only, score 12.5 -> exact boundary against e3 (12.5 <= 1.25*10) -> NOT swapped!
        host_res[idx(0, 0)] = 0;
        in_ram[idx(0, 0)] = 1; swappable[idx(0, 0)] = 1; scores[idx(0, 0)] = 0.0f; // VRAM beats RAM
        in_ram[idx(0, 1)] = 1; swappable[idx(0, 1)] = 1; scores[idx(0, 1)] = 2.0f;
        in_ram[idx(0, 2)] = 1; swappable[idx(0, 2)] = 0; scores[idx(0, 2)] = 0.0f;
        in_ram[idx(0, 3)] = 1; swappable[idx(0, 3)] = 1; scores[idx(0, 3)] = 10.0f;
        remote_res[idx(0, 4)] = kRemoteResColdTail; remote_any[idx(0, 4)] = 1; scores[idx(0, 4)] = 12.0f;
        remote_res[idx(0, 5)] = kRemoteResColdTail; remote_any[idx(0, 5)] = 1; scores[idx(0, 5)] = 12.5f;

        // Layer 1:
        //   e0: Host RAM (swappable), score 0.0
        //   e1: Host RAM (swappable), score 1.0
        //   e2: Host RAM (swappable) BUT claimed by another remote worker -> excluded from E_out!
        //   e3: Remote-only, score 20.0 -> pairs with e0 (gain=20.0)
        //   e4: Remote-only, score 5.0  -> pairs with e1 (5.0 > 1.25*1.0, gain=4.0)
        //   e5: Remote-only, score 0.0  -> score==0 never promoted
        in_ram[idx(1, 0)] = 1; swappable[idx(1, 0)] = 1; scores[idx(1, 0)] = 0.0f;
        in_ram[idx(1, 1)] = 1; swappable[idx(1, 1)] = 1; scores[idx(1, 1)] = 1.0f;
        in_ram[idx(1, 2)] = 1; swappable[idx(1, 2)] = 1; remote_any[idx(1, 2)] = 1; scores[idx(1, 2)] = 0.0f;
        remote_res[idx(1, 3)] = kRemoteResColdTail; remote_any[idx(1, 3)] = 1; scores[idx(1, 3)] = 20.0f;
        remote_res[idx(1, 4)] = kRemoteResColdTail; remote_any[idx(1, 4)] = 1; scores[idx(1, 4)] = 5.0f;
        remote_res[idx(1, 5)] = kRemoteResColdTail; remote_any[idx(1, 5)] = 1; scores[idx(1, 5)] = 0.0f;

        // Layer 2: outside stage [0..2) -> must never be selected
        in_ram[idx(2, 0)] = 1; swappable[idx(2, 0)] = 1; scores[idx(2, 0)] = 0.0f;
        remote_res[idx(2, 1)] = kRemoteResColdTail; remote_any[idx(2, 1)] = 1; scores[idx(2, 1)] = 999.0f;

        // Full budget (10): expects 3 pairs ordered globally descending by gain:
        //   #0: L1 (e3 -> e0), gain = 20.0
        //   #1: L0 (e5 -> e1), gain = 10.5  (Note: L0 e5=12.5 paired with coldest swappable e1=2.0; then e4=12.0 vs e3=10.0 fails 12.0 > 12.5!)
        //   #2: L1 (e4 -> e1), gain = 4.0
        std::vector<TurnSwapPair> pairs;
        std::string err;
        CHECK(select_remote_turn_swap_pairs(
            L, E, /*first_layer=*/0, /*end_layer=*/2,
            remote_res, remote_any, host_res, in_ram, swappable, scores,
            /*budget=*/10, /*ratio=*/1.25f, pairs, err));
        CHECK(pairs.size() == 3u);
        if (pairs.size() == 3u) {
            CHECK(pairs[0].layer == 1 && pairs[0].e_in == 3 && pairs[0].e_out == 0);
            CHECK_NEAR(pairs[0].gain, 20.0, 1e-6);
            CHECK(pairs[1].layer == 0 && pairs[1].e_in == 5 && pairs[1].e_out == 1);
            CHECK_NEAR(pairs[1].gain, 10.5, 1e-6);
            CHECK(pairs[2].layer == 1 && pairs[2].e_in == 4 && pairs[2].e_out == 1);
            CHECK_NEAR(pairs[2].gain, 4.0, 1e-6);
        }

        // Verify VRAM expert (0,0) and non-swappable (0,2) and other-worker (1,2) never appear
        for (const auto& p : pairs) {
            CHECK(!(p.layer == 0 && (p.e_out == 0 || p.e_out == 2)));
            CHECK(!(p.layer == 1 && p.e_out == 2));
            CHECK(p.layer < 2);
        }

        // Budget cap = 2 keeps only top-2 by global gain
        CHECK(select_remote_turn_swap_pairs(
            L, E, 0, 2, remote_res, remote_any, host_res, in_ram, swappable, scores,
            /*budget=*/2, /*ratio=*/1.25f, pairs, err));
        CHECK(pairs.size() == 2u);
        if (pairs.size() == 2u) {
            CHECK(pairs[0].layer == 1 && pairs[0].e_in == 3 && pairs[0].e_out == 0);
            CHECK(pairs[1].layer == 0 && pairs[1].e_in == 5 && pairs[1].e_out == 1);
        }

        // Budget = 0 returns empty
        CHECK(select_remote_turn_swap_pairs(
            L, E, 0, 2, remote_res, remote_any, host_res, in_ram, swappable, scores,
            /*budget=*/0, /*ratio=*/1.25f, pairs, err));
        CHECK(pairs.empty());
    }
}

void test_remote_weighted_reduce_and_prefill_planning() {
    // 1. Env knob parsing & defaults (remote_prefill default 0 OFF, chunk = 512 clamped [32..1024])
    {
        RemotePrefillKnobs k{};
        std::string err;
        CHECK(parse_remote_prefill_knobs_from_strings("", "", k, err));
        CHECK(!k.remote_prefill);
        CHECK(k.prefill_chunk == 512);

        CHECK(parse_remote_prefill_knobs_from_strings("true", "256", k, err));
        CHECK(k.remote_prefill);
        CHECK(k.prefill_chunk == 256);

        CHECK(parse_remote_prefill_knobs_from_strings("false", "16", k, err));
        CHECK(!k.remote_prefill);
        CHECK(k.prefill_chunk == 32); // clamped lower bound

        CHECK(parse_remote_prefill_knobs_from_strings("yes", "4096", k, err));
        CHECK(k.remote_prefill);
        CHECK(k.prefill_chunk == 1024); // clamped upper bound

        CHECK(clamp_remote_prefill_chunk(512, 256) == 256);
        CHECK(clamp_remote_prefill_chunk(512, 2048) == 512);
        CHECK(clamp_remote_prefill_chunk(16, 512) == 32);
        CHECK(clamp_remote_prefill_chunk(512, 16) == 16);

        CHECK(!parse_remote_prefill_knobs_from_strings("2", "", k, err));
        CHECK(!parse_remote_prefill_knobs_from_strings("", "0", k, err));
        CHECK(!parse_remote_prefill_knobs_from_strings("", "abc", k, err));
    }

    // 2. Anchor-normalized weighted Decode planning:
    //    For each active token, anchor = pair with largest |w|, rel_w = w / w_anchor (all |rel_w| <= 1.0),
    //    so w_anchor * sum(rel_w * y_r) == sum(w_r * y_r) exactly!
    {
        const std::vector<uint16_t> pair_act = {0, 0, 1, 1, 1};
        const std::vector<uint32_t> pair_slots = {1, 4, 10, 12, 15};
        std::vector<float> weights(20, 0.0f);
        weights[1]  =  0.20f;
        weights[4]  = -0.80f; // anchor for active token 0 (|-0.80| > 0.20)
        weights[10] =  0.10f;
        weights[12] =  0.50f; // anchor for active token 1
        weights[15] =  0.25f;

        std::vector<uint32_t> anchor_slots;
        std::vector<float> rel_weights;
        CHECK(build_weighted_decode_anchors(2u, pair_act.data(), pair_slots.data(), pair_act.size(),
                                            weights.data(), weights.size(),
                                            anchor_slots, rel_weights));
        CHECK(anchor_slots.size() == 2u);
        CHECK(anchor_slots[0] == 4u);
        CHECK(anchor_slots[1] == 12u);
        CHECK(rel_weights.size() == 5u);
        CHECK_NEAR(rel_weights[0], 0.20 / -0.80, 1e-6);
        CHECK_NEAR(rel_weights[1], 1.0, 1e-6);
        CHECK_NEAR(rel_weights[2], 0.10 / 0.50, 1e-6);
        CHECK_NEAR(rel_weights[3], 1.0, 1e-6);
        CHECK_NEAR(rel_weights[4], 0.25 / 0.50, 1e-6);
        for (float rw : rel_weights) CHECK(std::fabs(rw) <= 1.00001f);

        // Verify exact mathematical reconstruction: w[anchor] * sum(rel_w * y) == sum(w * y)
        const double y_vals[5] = {1.5, -2.25, 0.75, 3.0, -1.25};
        double exact0 = weights[1] * y_vals[0] + weights[4] * y_vals[1];
        double recon0 = weights[anchor_slots[0]] * (rel_weights[0] * y_vals[0] + rel_weights[1] * y_vals[1]);
        double exact1 = weights[10] * y_vals[2] + weights[12] * y_vals[3] + weights[15] * y_vals[4];
        double recon1 = weights[anchor_slots[1]] * (rel_weights[2] * y_vals[2] + rel_weights[3] * y_vals[3] + rel_weights[4] * y_vals[4]);
        CHECK_NEAR(recon0, exact0, 1e-6);
        CHECK_NEAR(recon1, exact1, 1e-6);

        // Zero-weight active token yields anchor_slots[0] == UINT32_MAX and zero rel_weights (exact 0 contribution)
        weights[1] = 0.0f;
        weights[4] = 0.0f;
        CHECK(build_weighted_decode_anchors(2u, pair_act.data(), pair_slots.data(), pair_act.size(),
                                            weights.data(), weights.size(),
                                            anchor_slots, rel_weights));
        CHECK(anchor_slots[0] == UINT32_MAX && anchor_slots[1] == 12u);
        CHECK(rel_weights[0] == 0.0f && rel_weights[1] == 0.0f);

        // Reject NaN weight
        weights[1] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!build_weighted_decode_anchors(2u, pair_act.data(), pair_slots.data(), pair_act.size(),
                                             weights.data(), weights.size(),
                                             anchor_slots, rel_weights));
    }

    // 3. Remote Prefill chunk planner: enforces both <= chunk_tokens and <= max_pairs_per_rpc
    {
        constexpr uint32_t A = 100u;
        std::vector<uint16_t> tok_idx;
        std::vector<float> w;
        // 10 pairs per token (1000 total pairs), intentionally interleaved out of token order
        for (uint32_t k = 0; k < 10u; ++k) {
            for (uint32_t t = 0; t < A; ++t) {
                tok_idx.push_back(static_cast<uint16_t>(t));
                w.push_back(0.05f * static_cast<float>(k + 1u));
            }
        }
        std::vector<uint32_t> ordered;
        std::vector<PrefillWeightedChunk> chunks;
        std::string err;
        // Token-limited split: chunk_tokens=32, max_pairs=8192 -> 4 chunks (32, 32, 32, 4)
        CHECK(plan_prefill_weighted_chunks(A, tok_idx.data(), w.data(), tok_idx.size(),
                                           /*max_chunk_tokens=*/32u, /*max_chunk_pairs=*/8192u,
                                           ordered, chunks, err));
        CHECK(ordered.size() == tok_idx.size());
        CHECK(chunks.size() == 4u);
        if (chunks.size() == 4u) {
            CHECK(chunks[0].tok_begin == 0u && chunks[0].tok_end == 32u && (chunks[0].pair_end - chunks[0].pair_begin) == 320u);
            CHECK(chunks[1].tok_begin == 32u && chunks[1].tok_end == 64u && (chunks[1].pair_end - chunks[1].pair_begin) == 320u);
            CHECK(chunks[2].tok_begin == 64u && chunks[2].tok_end == 96u && (chunks[2].pair_end - chunks[2].pair_begin) == 320u);
            CHECK(chunks[3].tok_begin == 96u && chunks[3].tok_end == 100u && (chunks[3].pair_end - chunks[3].pair_begin) == 40u);
            for (size_t p = chunks[3].pair_begin; p < chunks[3].pair_end; ++p) {
                const uint32_t t = tok_idx[ordered[p]];
                CHECK(t >= 96u && t < 100u);
            }
        }

        // Pair-limited split: chunk_tokens=512, max_pairs=250 -> each chunk <= 25 tokens (250 pairs) -> 4 chunks
        CHECK(plan_prefill_weighted_chunks(A, tok_idx.data(), w.data(), tok_idx.size(),
                                           /*max_chunk_tokens=*/512u, /*max_chunk_pairs=*/250u,
                                           ordered, chunks, err));
        CHECK(chunks.size() == 4u);
        for (const auto& c : chunks) {
            CHECK((c.tok_end - c.tok_begin) <= 512u);
            CHECK((c.pair_end - c.pair_begin) <= 250u);
        }

        // Reject out-of-range token index & non-finite weight
        tok_idx[5] = static_cast<uint16_t>(A);
        CHECK(!plan_prefill_weighted_chunks(A, tok_idx.data(), w.data(), tok_idx.size(),
                                            512u, 8192u, ordered, chunks, err));
        tok_idx[5] = 0u;
        w[5] = std::numeric_limits<float>::infinity();
        CHECK(!plan_prefill_weighted_chunks(A, tok_idx.data(), w.data(), tok_idx.size(),
                                            512u, 8192u, ordered, chunks, err));
    }
}

void test_remote_expert_env_alignment_and_secret_files() {
    auto set_env_var = [](const char* name, const char* value) {
#if defined(_WIN32)
        (void) _putenv_s(name, value ? value : "");
#else
        if (value == nullptr || value[0] == '\0') {
            (void) unsetenv(name);
        } else {
            (void) setenv(name, value, 1);
        }
#endif
    };

    struct ScopedEnvReset {
        std::vector<std::pair<std::string, std::string>> saved;
        std::function<void(const char*, const char*)> setter;

        explicit ScopedEnvReset(
            std::initializer_list<const char*> names,
            std::function<void(const char*, const char*)> fn)
            : setter(std::move(fn)) {
            for (const char* n : names) {
                saved.emplace_back(n, get_env_copy(n));
                setter(n, nullptr);
            }
        }
        ~ScopedEnvReset() {
            for (const auto& kv : saved) {
                setter(kv.first.c_str(), kv.second.empty() ? nullptr : kv.second.c_str());
            }
        }
        void clear_all() {
            for (const auto& kv : saved) {
                setter(kv.first.c_str(), nullptr);
            }
        }
    };

    ScopedEnvReset env_guard(
        {
            "ACCORD_REMOTE_EXPERTS",
            "ACCORD_REMOTE_EXPERTS_SECRET",
            "ACCORD_REMOTE_EXPERTS_SECRET_FILE",
            "ACCORD_REMOTE_EXPERTS_QUANT",
            "ACCORD_REMOTE_EXPERTS_MAX_GIB",
            "ACCORD_REMOTE_EXPERTS_TIMEOUT_S",
            "ACCORD_REMOTE_EXPERTS_RECONNECT_MAX",
            "STRATA_REMOTE_EXPERTS",
            "STRATA_REMOTE_EXPERTS_SECRET",
            "STRATA_REMOTE_EXPERTS_SECRET_FILE",
            "STRATA_REMOTE_EXPERTS_QUANT",
            "STRATA_REMOTE_EXPERTS_MAX_GIB",
            "STRATA_REMOTE_EXPERTS_TIMEOUT_S",
            "STRATA_REMOTE_EXPERTS_MODE",
            "STRATA_REMOTE_EXPERTS_SKIP_LOAD",
            "STRATA_REMOTE_PREFILL",
            "STRATA_REMOTE_PREFILL_CHUNK",
            "ACCORD_EDGE_SECRET_FILE",
        },
        set_env_var);

    struct TempSecretFile {
        std::filesystem::path path;
        TempSecretFile(const char* suffix, const std::string& content, unsigned int posix_mode = 0600u) {
            std::error_code ec;
            const auto base = std::filesystem::temp_directory_path(ec);
            path = (ec ? std::filesystem::path(".") : base) /
                   ("accord_strata_ep_test_" + std::string(suffix) + ".secret");
            std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            ofs.close();
#if !defined(_WIN32)
            (void) ::chmod(path.c_str(), static_cast<mode_t>(posix_mode));
#else
            (void) posix_mode;
#endif
        }
        ~TempSecretFile() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
        std::string str() const { return path.string(); }
    };

    const std::string key_a =
        "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20";
    const std::string key_b =
        "2122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f40";
    const std::string key_c =
        "A1A2A3A4A5A6A7A8A9AAABACADAEAFB0B1B2B3B4B5B6B7B8B9BABBBCBDBEBFCC";
    const std::string key_edge =
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";

    // 1. Byte-identical disabled path when neither ACCORD_REMOTE_EXPERTS nor STRATA_REMOTE_EXPERTS is set.
    {
        env_guard.clear_all();
        set_env_var("ACCORD_EDGE_SECRET_FILE", "nonexistent_stage_edge.secret");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", "nonexistent_ep.secret");
        std::vector<AcrdRemoteConfig> cfgs;
        std::string err;
        CHECK(parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty());
        CHECK(err.empty());
    }

    // 2. ACCORD_REMOTE_EXPERTS* takes strict priority over legacy STRATA_REMOTE_EXPERTS* (all 6 aligned vars),
    //    while Strata-specific tuning knobs (MODE, SKIP_LOAD) remain active.
    {
        env_guard.clear_all();
        set_env_var("STRATA_REMOTE_EXPERTS", "192.0.2.99:30550");
        set_env_var("STRATA_REMOTE_EXPERTS_SECRET", key_b.c_str());
        set_env_var("STRATA_REMOTE_EXPERTS_QUANT", "f32");
        set_env_var("STRATA_REMOTE_EXPERTS_MAX_GIB", "4.0");
        set_env_var("STRATA_REMOTE_EXPERTS_TIMEOUT_S", "15");
        set_env_var("STRATA_REMOTE_EXPERTS_MODE", "warm_split");
        set_env_var("STRATA_REMOTE_EXPERTS_SKIP_LOAD", "1");

        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552, 198.51.100.10:30553");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET", key_a.c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS_QUANT", "bf16");
        set_env_var("ACCORD_REMOTE_EXPERTS_MAX_GIB", "18.5");
        set_env_var("ACCORD_REMOTE_EXPERTS_TIMEOUT_S", "90");

        std::vector<AcrdRemoteConfig> cfgs;
        std::string err;
        CHECK(parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.size() == 2u);
        if (cfgs.size() == 2u) {
            CHECK(cfgs[0].addr == "127.0.0.1:30552");
            CHECK(cfgs[1].addr == "198.51.100.10:30553");
            CHECK(cfgs[0].secret_bytes.size() == 32u && cfgs[0].secret_bytes[0] == 0x01u && cfgs[0].secret_bytes[31] == 0x20u);
            CHECK(cfgs[1].secret_bytes.size() == 32u && cfgs[1].secret_bytes[0] == 0x01u && cfgs[1].secret_bytes[31] == 0x20u);
            CHECK(cfgs[0].secret_file_path.empty() && cfgs[1].secret_file_path.empty());
            CHECK(cfgs[0].wire_dtype == kRemoteWireBF16);
            CHECK_NEAR(cfgs[0].max_gib, 18.5, 1e-9);
            CHECK(cfgs[0].io_timeout_secs == 90u);
            CHECK(cfgs[0].warm_split);
            CHECK(cfgs[0].skip_load);
        }
    }

    // 3. Legacy STRATA_REMOTE_EXPERTS* fallback works 100% when ACCORD_REMOTE_EXPERTS* is unset.
    {
        env_guard.clear_all();
        set_env_var("STRATA_REMOTE_EXPERTS", "203.0.113.5:30552");
        set_env_var("STRATA_REMOTE_EXPERTS_SECRET", key_b.c_str());
        set_env_var("STRATA_REMOTE_EXPERTS_QUANT", "f16");
        set_env_var("STRATA_REMOTE_EXPERTS_MAX_GIB", "10.25");
        set_env_var("STRATA_REMOTE_EXPERTS_TIMEOUT_S", "45");

        std::vector<AcrdRemoteConfig> cfgs;
        std::string err;
        CHECK(parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.size() == 1u);
        if (cfgs.size() == 1u) {
            CHECK(cfgs[0].addr == "203.0.113.5:30552");
            CHECK(cfgs[0].secret_bytes.size() == 32u && cfgs[0].secret_bytes[0] == 0x21u && cfgs[0].secret_bytes[31] == 0x40u);
            CHECK(cfgs[0].secret_file_path.empty());
            CHECK(cfgs[0].wire_dtype == kRemoteWireF16);
            CHECK_NEAR(cfgs[0].max_gib, 10.25, 1e-9);
            CHECK(cfgs[0].io_timeout_secs == 45u);
            CHECK(!cfgs[0].warm_split);
            CHECK(!cfgs[0].skip_load);
        }
    }

    // 4. 1-line broadcast secret file via ACCORD_REMOTE_EXPERTS_SECRET_FILE (and legacy STRATA_ fallback),
    //    without colliding with ACCORD_EDGE_SECRET_FILE or stale STRATA_REMOTE_EXPERTS_SECRET.
    {
        TempSecretFile one_line("one_line", "  " + key_a + "  \r\n\n");
        TempSecretFile edge_file("edge_stage", key_edge + "\n");

        env_guard.clear_all();
        set_env_var("ACCORD_EDGE_SECRET_FILE", edge_file.str().c_str());
        set_env_var("STRATA_REMOTE_EXPERTS_SECRET", key_b.c_str()); // must NOT override ACCORD_REMOTE_EXPERTS_SECRET_FILE
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552,192.0.2.11:30553,198.51.100.12:30554");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", one_line.str().c_str());

        std::vector<AcrdRemoteConfig> cfgs;
        std::string err;
        CHECK(parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.size() == 3u);
        for (size_t i = 0; i < cfgs.size(); ++i) {
            CHECK(cfgs[i].secret_bytes.size() == 32u);
            CHECK(cfgs[i].secret_bytes[0] == 0x01u && cfgs[i].secret_bytes[31] == 0x20u);
            CHECK(cfgs[i].secret_file_path.empty());
        }

        // Legacy STRATA_REMOTE_EXPERTS_SECRET_FILE fallback with 1-line file
        env_guard.clear_all();
        set_env_var("STRATA_REMOTE_EXPERTS", "127.0.0.1:30552,192.0.2.11:30553");
        set_env_var("STRATA_REMOTE_EXPERTS_SECRET_FILE", one_line.str().c_str());
        CHECK(parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.size() == 2u);
        for (size_t i = 0; i < cfgs.size(); ++i) {
            CHECK(cfgs[i].secret_bytes.size() == 32u);
            CHECK(cfgs[i].secret_bytes[0] == 0x01u && cfgs[i].secret_bytes[31] == 0x20u);
            CHECK(cfgs[i].secret_file_path.empty());
        }
    }

    // 5. N-line per-worker independent key file matching CSV order (CRLF, surrounding spaces, trailing newlines, uppercase hex).
    {
        TempSecretFile three_lines(
            "three_lines",
            key_a + "\r\n  " + key_b + " \n" + key_c + "\r\n\n");
        TempSecretFile edge_file("edge_stage2", key_edge + "\n");

        env_guard.clear_all();
        set_env_var("ACCORD_EDGE_SECRET_FILE", edge_file.str().c_str());
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552, 192.0.2.21:30553, 203.0.113.22:30554");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", three_lines.str().c_str());

        std::vector<AcrdRemoteConfig> cfgs;
        std::string err;
        CHECK(parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.size() == 3u);
        if (cfgs.size() == 3u) {
            CHECK(cfgs[0].secret_bytes.size() == 32u && cfgs[0].secret_bytes[0] == 0x01u && cfgs[0].secret_bytes[31] == 0x20u);
            CHECK(cfgs[1].secret_bytes.size() == 32u && cfgs[1].secret_bytes[0] == 0x21u && cfgs[1].secret_bytes[31] == 0x40u);
            CHECK(cfgs[2].secret_bytes.size() == 32u && cfgs[2].secret_bytes[0] == 0xa1u && cfgs[2].secret_bytes[31] == 0xccu);
            CHECK(cfgs[0].secret_file_path.empty());
            CHECK(cfgs[1].secret_file_path.empty());
            CHECK(cfgs[2].secret_file_path.empty());
        }

        // 5b. MAX_GIB=0 disables offload; negative rejects; CSV "4.71, 0, 20.0" preserves positional secret keys.
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552");
        set_env_var("ACCORD_REMOTE_EXPERTS_MAX_GIB", "0");
        CHECK(parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty());

        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552");
        set_env_var("ACCORD_REMOTE_EXPERTS_MAX_GIB", "-1");
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty());

        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552, 192.0.2.21:30553, 203.0.113.22:30554");
        set_env_var("ACCORD_REMOTE_EXPERTS_MAX_GIB", "4.71, 0, 20.0");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", three_lines.str().c_str());
        CHECK(parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.size() == 2u);
        if (cfgs.size() == 2u) {
            CHECK(cfgs[0].addr == "127.0.0.1:30552");
            CHECK_NEAR(cfgs[0].max_gib, 4.71, 1e-9);
            CHECK(cfgs[0].secret_bytes.size() == 32u && cfgs[0].secret_bytes[0] == 0x01u && cfgs[0].secret_bytes[31] == 0x20u);
            CHECK(cfgs[0].secret_file_path.empty());
            CHECK(cfgs[0].reconnect_secret_file_path == three_lines.str());
            CHECK(cfgs[0].secret_file_line_idx == 0u && cfgs[0].secret_file_n_workers == 3u);
            CHECK(cfgs[1].addr == "203.0.113.22:30554");
            CHECK_NEAR(cfgs[1].max_gib, 20.0, 1e-9);
            CHECK(cfgs[1].secret_bytes.size() == 32u && cfgs[1].secret_bytes[0] == 0xa1u && cfgs[1].secret_bytes[31] == 0xccu);
            CHECK(cfgs[1].secret_file_path.empty());
            CHECK(cfgs[1].reconnect_secret_file_path == three_lines.str());
            CHECK(cfgs[1].secret_file_line_idx == 2u && cfgs[1].secret_file_n_workers == 3u);
        }
    }

    // 6. Reject mismatched line counts, leading/intermediate blank lines, empty/missing/non-regular files,
    //    unsafe Unix permissions, invalid hex, and legacy "raw:" entries.
    {
        TempSecretFile two_lines("two_lines", key_a + "\n" + key_b + "\n");
        TempSecretFile blank_mid("blank_mid", key_a + "\n\n" + key_b + "\n");
        TempSecretFile blank_lead("blank_lead", "\n" + key_a + "\n" + key_b + "\n");
        TempSecretFile empty_file("empty", "   \r\n\t\n");
        TempSecretFile raw_file("raw_prefix", key_a + "\nraw:not-allowed-secret\n");
        TempSecretFile bad_hex("bad_hex", key_a + "\n" + std::string(63, 'a') + "z\n");

        std::vector<AcrdRemoteConfig> cfgs;
        std::string err;

        // 2 lines for 3 workers -> mismatch error
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552,192.0.2.1:30553,198.51.100.1:30554");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", two_lines.str().c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

        // 2 lines for 1 worker -> mismatch error
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", two_lines.str().c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

        // Intermediate blank line -> rejected (strict positional indexing)
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552,192.0.2.1:30553");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", blank_mid.str().c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

        // Leading blank line -> rejected (strict positional indexing)
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552,192.0.2.1:30553");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", blank_lead.str().c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

        // Empty file -> error
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", empty_file.str().c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

        // Legacy "raw:" entry -> rejected
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552,192.0.2.1:30553");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", raw_file.str().c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

        // Non-hex character -> rejected
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552,192.0.2.1:30553");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", bad_hex.str().c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

        // Directory (non-regular file) -> rejected
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552");
        std::error_code tec;
        const auto tmp_dir = std::filesystem::temp_directory_path(tec);
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", (tec ? std::string(".") : tmp_dir.string()).c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

        // Non-existent file -> rejected cleanly (no silent fallback to ACCORD_EDGE_SECRET_FILE)
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", "definitely_missing_accord_ep_secret_file.secret");
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());

#if !defined(_WIN32)
        // Unsafe 0644 permissions -> rejected on POSIX
        TempSecretFile perm_0644("perm_0644", key_a + "\n", 0644u);
        env_guard.clear_all();
        set_env_var("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552");
        set_env_var("ACCORD_REMOTE_EXPERTS_SECRET_FILE", perm_0644.str().c_str());
        CHECK(!parse_remote_configs_from_env(cfgs, err));
        CHECK(cfgs.empty() && !err.empty());
#endif
    }

    // 7. Verify SecureSecretBytes performs volatile zeroization on destruction and move.
    {
        alignas(SecureSecretBytes) uint8_t raw_storage[sizeof(SecureSecretBytes)];
        std::memset(raw_storage, 0xCC, sizeof(raw_storage));
        auto* sec = new (raw_storage) SecureSecretBytes();
        std::string err;
        CHECK(parse_hex_secret_32(key_a, *sec, err));
        CHECK(sec->size() == 32u && (*sec)[0] == 0x01u && (*sec)[31] == 0x20u);

        // Move constructor must zeroize source storage
        SecureSecretBytes moved(std::move(*sec));
        CHECK(sec->empty());
        CHECK(moved.size() == 32u && moved[0] == 0x01u && moved[31] == 0x20u);
        const volatile uint8_t* raw_ptr = reinterpret_cast<const volatile uint8_t*>(raw_storage);
        bool any_nonzero = false;
        for (size_t i = 0; i < 32u; ++i) {
            if (raw_ptr[i] != 0u) any_nonzero = true;
        }
        CHECK(!any_nonzero);

        // Repopulate and invoke destructor explicitly -> all key bytes must be zeroed
        CHECK(parse_hex_secret_32(key_b, *sec, err));
        CHECK(sec->size() == 32u && (*sec)[0] == 0x21u);
        sec->~SecureSecretBytes();
        any_nonzero = false;
        for (size_t i = 0; i < 32u; ++i) {
            if (raw_ptr[i] != 0u) any_nonzero = true;
        }
        CHECK(!any_nonzero);
    }
}

void test_chat_template_generation_suffix_ids() {
    // Minimal special-token-aware tokenizer matching `Vocab::encode` + `add_bos`
    // (special tokens matched longest-first before byte-level tokenization).
    struct MiniTokenizer {
        std::unordered_map<std::string, int32_t> tok_to_id;
        std::vector<std::pair<std::string, int32_t>> specials;
        int32_t bos_id = -1;
        bool add_bos = false;
        std::string chat_template;

        void add_special(const std::string& tok, int32_t id) {
            tok_to_id[tok] = id;
            specials.emplace_back(tok, id);
            std::sort(specials.begin(), specials.end(), [](const auto& a, const auto& b) {
                return a.first.size() > b.first.size();
            });
        }

        bool has_tok(const std::string& tok) const {
            return tok_to_id.find(tok) != tok_to_id.end();
        }

        std::vector<int32_t> encode_with_bos(const std::string& text) const {
            std::vector<int32_t> out;
            size_t pos = 0;
            while (pos < text.size()) {
                bool matched = false;
                for (const auto& [sp, id] : specials) {
                    if (text.compare(pos, sp.size(), sp) == 0) {
                        out.push_back(id);
                        pos += sp.size();
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    out.push_back(static_cast<int32_t>(static_cast<unsigned char>(text[pos])));
                    ++pos;
                }
            }
            if (add_bos && bos_id >= 0 && (out.empty() || out.front() != bos_id)) {
                out.insert(out.begin(), bos_id);
            }
            return out;
        }

        void prepare(const std::vector<ChatMessage>& msgs,
                     int enable_thinking,
                     std::vector<int32_t>& out_prompt_ids,
                     std::vector<int32_t>& out_suffix_ids) const {
            auto has_fn = [this](const std::string& t) { return has_tok(t); };
            const std::string no_gen =
                format_chat_template(msgs, enable_thinking, /*add_generation_prompt=*/false, chat_template, has_fn);
            const std::string with_gen =
                format_chat_template(msgs, enable_thinking, /*add_generation_prompt=*/true, chat_template, has_fn);
            out_prompt_ids = encode_with_bos(with_gen);
            std::vector<int32_t> no_gen_ids;
            if (!no_gen.empty()) {
                no_gen_ids = encode_with_bos(no_gen);
            }
            out_suffix_ids = compute_generation_suffix_ids(no_gen_ids, out_prompt_ids, no_gen.empty());
        }
    };

    auto check_ends_with = [](const std::vector<int32_t>& full, const std::vector<int32_t>& suffix) -> bool {
        if (suffix.size() > full.size()) return false;
        const size_t off = full.size() - suffix.size();
        for (size_t i = 0; i < suffix.size(); ++i) {
            if (full[off + i] != suffix[i]) return false;
        }
        return true;
    };

    auto check_prefix = [](const std::vector<int32_t>& prefix, const std::vector<int32_t>& full) -> bool {
        if (prefix.size() > full.size()) return false;
        for (size_t i = 0; i < prefix.size(); ++i) {
            if (prefix[i] != full[i]) return false;
        }
        return true;
    };

    // 1. Multi-turn Qwen3.8 `<|im_start|>` chat across enable_thinking = -1, 0, 1
    //    (historical assistant turns omit `<think>\n\n</think>\n\n` while generation prompt includes it).
    {
        MiniTokenizer tok;
        tok.add_special("<|im_start|>", 151644);
        tok.add_special("<|im_end|>", 151645);
        tok.add_special("<think>", 151667);
        tok.add_special("</think>", 151668);
        tok.chat_template = "{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}";

        const std::vector<ChatMessage> turn1 = {
            {"system", "You are concise."},
            {"user", "Hello"},
        };
        const std::vector<ChatMessage> turn2 = {
            {"system", "You are concise."},
            {"user", "Hello"},
            {"assistant", "Hi there!"},
            {"user", "What is 2+2?"},
        };
        const std::vector<ChatMessage> turn3 = {
            {"system", "You are concise."},
            {"user", "Hello"},
            {"assistant", "Hi there!"},
            {"user", "What is 2+2?"},
            {"assistant", "4"},
            {"user", "Thanks"},
        };

        for (int thinking : {-1, 0, 1}) {
            std::vector<int32_t> p1, s1, p2, s2, p3, s3;
            tok.prepare(turn1, thinking, p1, s1);
            tok.prepare(turn2, thinking, p2, s2);
            tok.prepare(turn3, thinking, p3, s3);

            CHECK(!p1.empty() && !s1.empty());
            CHECK(!p2.empty() && !s2.empty());
            CHECK(!p3.empty() && !s3.empty());
            CHECK(check_ends_with(p1, s1));
            CHECK(check_ends_with(p2, s2));
            CHECK(check_ends_with(p3, s3));

            // Turn k prefix (prompt_ids[..len - suffix.size()]) must be an exact prefix of Turn k+1 prompt_ids!
            const std::vector<int32_t> pref1(p1.begin(), p1.end() - static_cast<std::ptrdiff_t>(s1.size()));
            const std::vector<int32_t> pref2(p2.begin(), p2.end() - static_cast<std::ptrdiff_t>(s2.size()));
            CHECK(!pref1.empty());
            CHECK(!pref2.empty());
            CHECK(check_prefix(pref1, p2));
            CHECK(check_prefix(pref2, p3));

            // Verify suffix contains `<|im_start|>` and `<think>` (and `</think>` when thinking <= 0).
            CHECK(s1.front() == 151644);
            CHECK(std::find(s1.begin(), s1.end(), 151667) != s1.end());
            if (thinking <= 0) {
                CHECK(std::find(s1.begin(), s1.end(), 151668) != s1.end());
            } else {
                CHECK(std::find(s1.begin(), s1.end(), 151668) == s1.end());
            }
        }

        // Empty message list -> no_gen is empty -> generation_suffix_ids must be empty [].
        {
            std::vector<int32_t> pe, se;
            tok.prepare({}, -1, pe, se);
            CHECK(!pe.empty());
            CHECK(se.empty());
        }
    }

    // 2. `<|turn>` / `<turn|>` branch (with `<bos>` and `<|channel>` thinking suffix).
    {
        MiniTokenizer tok;
        tok.add_special("<bos>", 2);
        tok.add_special("<|turn>", 105);
        tok.add_special("<turn|>", 106);
        tok.add_special("<|channel>", 107);
        tok.add_special("<channel|>", 108);
        tok.bos_id = 2;
        tok.add_bos = true;

        const std::vector<ChatMessage> t1 = {{"user", "hi"}};
        const std::vector<ChatMessage> t2 = {{"user", "hi"}, {"assistant", "ok"}, {"user", "more"}};
        for (int thinking : {-1, 0, 1}) {
            std::vector<int32_t> p1, s1, p2, s2;
            tok.prepare(t1, thinking, p1, s1);
            tok.prepare(t2, thinking, p2, s2);
            CHECK(!s1.empty() && check_ends_with(p1, s1));
            CHECK(!s2.empty() && check_ends_with(p2, s2));
            const std::vector<int32_t> pref1(p1.begin(), p1.end() - static_cast<std::ptrdiff_t>(s1.size()));
            CHECK(check_prefix(pref1, p2));
        }
    }

    // 3. `<start_of_turn>` / `<end_of_turn>` branch (Gemma-style with system folding).
    {
        MiniTokenizer tok;
        tok.add_special("<bos>", 2);
        tok.add_special("<start_of_turn>", 106);
        tok.add_special("<end_of_turn>", 107);
        tok.bos_id = 2;
        tok.add_bos = true;

        const std::vector<ChatMessage> t1 = {{"system", "rules"}, {"user", "ping"}};
        const std::vector<ChatMessage> t2 = {{"system", "rules"}, {"user", "ping"}, {"assistant", "pong"}, {"user", "again"}};
        std::vector<int32_t> p1, s1, p2, s2;
        tok.prepare(t1, -1, p1, s1);
        tok.prepare(t2, -1, p2, s2);
        CHECK(!s1.empty() && check_ends_with(p1, s1));
        CHECK(!s2.empty() && check_ends_with(p2, s2));
        const std::vector<int32_t> pref1(p1.begin(), p1.end() - static_cast<std::ptrdiff_t>(s1.size()));
        CHECK(check_prefix(pref1, p2));
    }

    // 4. `[gMASK]` / `<sop>` (GLM) and DeepSeek branches.
    {
        MiniTokenizer glm;
        glm.add_special("[gMASK]", 151331);
        glm.add_special("<sop>", 151333);
        glm.add_special("<|user|>", 151336);
        glm.add_special("<|assistant|>", 151337);
        std::vector<int32_t> p1, s1, p2, s2;
        glm.prepare({{"user", "q1"}}, -1, p1, s1);
        glm.prepare({{"user", "q1"}, {"assistant", "a1"}, {"user", "q2"}}, -1, p2, s2);
        CHECK(!s1.empty() && check_ends_with(p1, s1));
        const std::vector<int32_t> pref1(p1.begin(), p1.end() - static_cast<std::ptrdiff_t>(s1.size()));
        CHECK(check_prefix(pref1, p2));

        MiniTokenizer ds;
        const std::string ds_user = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
        const std::string ds_asst = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
        const std::string ds_bos  = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
        ds.add_special(ds_bos, 100000);
        ds.add_special(ds_user, 100001);
        ds.add_special(ds_asst, 100002);
        ds.prepare({{"user", "q1"}}, -1, p1, s1);
        ds.prepare({{"user", "q1"}, {"assistant", "a1"}, {"user", "q2"}}, -1, p2, s2);
        CHECK(!s1.empty() && check_ends_with(p1, s1));
        const std::vector<int32_t> ds_pref1(p1.begin(), p1.end() - static_cast<std::ptrdiff_t>(s1.size()));
        CHECK(check_prefix(ds_pref1, p2));
    }

    // 5. Fallback plain-text branch (`role: content\n` + `assistant: `).
    {
        MiniTokenizer fb;
        fb.bos_id = 1;
        fb.add_bos = true;
        std::vector<int32_t> p1, s1, p2, s2;
        fb.prepare({{"user", "hello"}}, -1, p1, s1);
        fb.prepare({{"user", "hello"}, {"assistant", "world"}, {"user", "next"}}, -1, p2, s2);
        CHECK(!s1.empty() && check_ends_with(p1, s1));
        CHECK(!s2.empty() && check_ends_with(p2, s2));
        const std::vector<int32_t> pref1(p1.begin(), p1.end() - static_cast<std::ptrdiff_t>(s1.size()));
        CHECK(check_prefix(pref1, p2));
    }

    // 6. Direct `compute_generation_suffix_ids` edge cases aligned with `accord-engine-llamacpp`:
    //    - empty `no_gen_ids` (even if `no_gen_empty == false`) -> empty suffix
    //    - `lcp == 0` (completely diverging prefix) -> empty suffix
    //    - BPE boundary merge (`0 < lcp < no_gen_ids.size()`) -> returns `with_gen_ids[lcp..]`
    //    - identical token sequences (`lcp == with_gen_ids.size()`) -> empty suffix
    {
        CHECK(compute_generation_suffix_ids({}, {10, 20, 30}, /*no_gen_empty=*/false).empty());
        CHECK(compute_generation_suffix_ids({10, 20}, {}, /*no_gen_empty=*/false).empty());
        CHECK(compute_generation_suffix_ids({10, 20}, {99, 20, 30}, /*no_gen_empty=*/false).empty());
        CHECK(compute_generation_suffix_ids({1, 2, 3}, {1, 2, 3}, /*no_gen_empty=*/false).empty());
        const std::vector<int32_t> bpe_merge =
            compute_generation_suffix_ids({1, 2, 3}, {1, 2, 4, 5}, /*no_gen_empty=*/false);
        CHECK((bpe_merge == std::vector<int32_t>{4, 5}));
    }
}

void test_mtp_cli_and_capabilities() {
    // 1. Capabilities JSON advertises dflash2, mtp, and none
    {
        const std::string caps_json = capabilities_json();
        CHECK(caps_json.find("\"drafters\": [\"dflash2\", \"mtp\", \"none\"]") != std::string::npos);
        // Final stage with MTP (native drafter) advertises kCapNativeDraft; non-final stage never does
        CHECK((compute_stage_capabilities(true, true, true, true) & kCapNativeDraft) != 0);
        CHECK((compute_stage_capabilities(false, true, true, true) & kCapNativeDraft) != 0);
        CHECK((compute_stage_capabilities(true, false, true, true) & kCapNativeDraft) == 0);
        CHECK((compute_stage_capabilities(false, true, false, true) & kCapNativeDraft) == 0);
    }

    // 2. Valid `--drafter mtp` with `--mtp`, `--mtp-q4`, `--mtp-max-t`, `--mtp-draft-vocab`
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--model", "models/qwen38.gguf",
            "--drafter", "mtp",
            "--mtp", "packs/qwen38_mtp",
            "--mtp-q4", "all",
            "--mtp-max-t", "4",
            "--mtp-draft-vocab", "packs/qwen38_mtp/draft_vocab.bin",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.empty());
        CHECK(opt.drafter == "mtp");
        CHECK(opt.enable_mtp);
        CHECK(!opt.enable_dflash2);
        CHECK(opt.mtp_dir == "packs/qwen38_mtp");
        CHECK(opt.mtp_q4 == "all");
        CHECK(opt.mtp_max_t == 4);
        CHECK(opt.draft_vocab_path == "packs/qwen38_mtp/draft_vocab.bin");
        CHECK(opt.summary_line.find("dflash2=off, mtp=on(q4=all,max_t=4)") != std::string::npos);
    }

    // 3. Valid `--mtp-q4` values (`none`, `proj`, `head`, `all`, case-insensitive) and default `--mtp-max-t` (0 = auto)
    for (const char* q4_val : {"none", "proj", "HEAD", "All"}) {
        const char* argv[] = {
            "accord-engine-strata", "--model", "m.gguf",
            "--drafter", "mtp", "--mtp", "rt/mtp", "--mtp-q4", q4_val,
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.enable_mtp);
        CHECK(!opt.enable_dflash2);
        CHECK(opt.mtp_max_t == 0);
        CHECK(opt.summary_line.find("max_t=auto") != std::string::npos);
    }

    // 4. Raw `engine_args` (`-- ...`) overriding `--drafter dflash2 --draft-model ...` to `--drafter mtp --mtp ...`
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--model", "m.gguf",
            "--drafter", "dflash2",
            "--draft-model", "models/df2.gguf",
            "--",
            "--drafter", "mtp",
            "--mtp", "rt/mtp_dir",
            "--mtp-q4", "proj",
            "--mtp-max-t", "6",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.enable_mtp);
        CHECK(!opt.enable_dflash2);
        CHECK(opt.mtp_dir == "rt/mtp_dir");
        CHECK(opt.mtp_q4 == "proj");
        CHECK(opt.mtp_max_t == 6);
        CHECK(opt.overrides.size() == 1);
        CHECK(opt.overrides[0].field == "drafter");
    }

    // 5. `--mtp <dir>` under default `--drafter auto` activates MTP and disables DFlash2
    {
        const char* argv[] = {
            "accord-engine-strata", "--model", "m.gguf", "--mtp", "rt/mtp_auto",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.enable_mtp);
        CHECK(!opt.enable_dflash2);
        CHECK(opt.mtp_dir == "rt/mtp_auto");
    }

    // 6. `--drafter dflash2` and `--drafter none` remain unchanged
    {
        const char* argv_df2[] = {
            "accord-engine-strata", "--model", "m.gguf",
            "--drafter", "dflash2", "--dflash2", "models/df2.gguf", "--draft-conf", "0.55",
        };
        WorkerCliOptions opt_df2;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv_df2)), argv_df2, opt_df2, err));
        CHECK(opt_df2.enable_dflash2);
        CHECK(!opt_df2.enable_mtp);
        CHECK(opt_df2.draft_conf_set);
        CHECK_NEAR(opt_df2.draft_conf, 0.55, 1e-6);

        const char* argv_none[] = {
            "accord-engine-strata", "--model", "m.gguf", "--drafter", "none",
        };
        WorkerCliOptions opt_none;
        err.clear();
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv_none)), argv_none, opt_none, err));
        CHECK(!opt_none.enable_dflash2);
        CHECK(!opt_none.enable_mtp);
    }

    // 7. Invalid-combo and invalid-value rejections
    {
        auto expect_reject = [](std::initializer_list<const char*> args) {
            std::vector<const char*> v(args);
            WorkerCliOptions opt;
            std::string err;
            const bool ok = parse_worker_cli(static_cast<int>(v.size()), v.data(), opt, err);
            CHECK(!ok);
            CHECK(!err.empty());
        };
        // Missing --mtp for --drafter mtp: rejected on geometries without embedded MTP (e.g. flash_next),
        // accepted on geometries with embedded MTP (e.g. q4_lite) or when --draft-model supplies an MTP GGUF.
        if (strata::core::kCompiledGeometry.n_mtp_layers <= 0) {
            expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "mtp"});
        } else {
            const char* argv_emb_mtp[] = {
                "accord-engine-strata", "--model", "m.gguf", "--head-output", "--drafter", "mtp",
            };
            WorkerCliOptions opt_emb;
            std::string err_emb;
            CHECK(parse_worker_cli(static_cast<int>(std::size(argv_emb_mtp)), argv_emb_mtp, opt_emb, err_emb));
            CHECK(opt_emb.head_output);
            CHECK(opt_emb.enable_mtp);
            CHECK(!opt_emb.enable_dflash2);
            CHECK(opt_emb.mtp_dir.empty());
        }
        {
            const char* argv_mtp_gguf[] = {
                "accord-engine-strata", "--model", "m.gguf",
                "--head-output", "--drafter", "mtp", "--draft-model", "mtp.gguf",
            };
            WorkerCliOptions opt_mg;
            std::string err_mg;
            CHECK(parse_worker_cli(static_cast<int>(std::size(argv_mtp_gguf)), argv_mtp_gguf, opt_mg, err_mg));
            CHECK(opt_mg.head_output);
            CHECK(opt_mg.enable_mtp);
            CHECK(!opt_mg.enable_dflash2);
            CHECK(opt_mg.draft_model_path == "mtp.gguf");
        }
        // Empty --mtp
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "mtp", "--mtp", ""});
        // --dflash2 combined with --drafter mtp
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "mtp", "--mtp", "rt/mtp", "--dflash2", "df2.gguf"});
        // --mtp combined with --drafter dflash2
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "dflash2", "--mtp", "rt/mtp"});
        // Both --mtp and --dflash2 under --drafter auto
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--mtp", "rt/mtp", "--dflash2", "df2.gguf"});
        // Unknown --drafter
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "eagle99"});
        // Invalid --mtp-q4
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "mtp", "--mtp", "rt/mtp", "--mtp-q4", "q8"});
        // Invalid --mtp-max-t (1, 9, -1)
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "mtp", "--mtp", "rt/mtp", "--mtp-max-t", "1"});
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "mtp", "--mtp", "rt/mtp", "--mtp-max-t", "9"});
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "mtp", "--mtp", "rt/mtp", "--mtp-max-t", "-1"});
        // MTP-specific flags with --drafter dflash2
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "dflash2", "--mtp-q4", "all"});
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--drafter", "dflash2", "--mtp-max-t", "4"});
        // MTP-specific flags without --mtp under --drafter auto
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--mtp-q4", "proj"});
        expect_reject({"accord-engine-strata", "--model", "m.gguf", "--mtp-max-t", "4"});
    }

    // 8. `STRATA_DRAFT_CONF` env fallback vs explicit CLI `--draft-conf`
    {
        double v = 0.0;
        std::string err;
        // Default when neither CLI nor env is set
        CHECK(resolve_draft_conf(/*cli_set=*/false, 0.70, nullptr, v, err));
        CHECK_NEAR(v, 0.70, 1e-6);
        // Env fallback applies when CLI not set
        CHECK(resolve_draft_conf(/*cli_set=*/false, 0.70, "0.42", v, err));
        CHECK_NEAR(v, 0.42, 1e-6);
        // Explicit CLI wins over env
        CHECK(resolve_draft_conf(/*cli_set=*/true, 0.65, "0.42", v, err));
        CHECK_NEAR(v, 0.65, 1e-6);
        // Invalid env rejected
        err.clear();
        CHECK(!resolve_draft_conf(/*cli_set=*/false, 0.70, "1.5", v, err));
        CHECK(!err.empty());
        err.clear();
        CHECK(!resolve_draft_conf(/*cli_set=*/false, 0.70, "-0.1", v, err));
        CHECK(!err.empty());
        err.clear();
        CHECK(!resolve_draft_conf(/*cli_set=*/false, 0.70, "not_a_float", v, err));
        CHECK(!err.empty());
    }
}

void test_mtp_runtime_config_vram_and_spec_q() {
    // 1. RuntimeConfig defaults preserve DFlash2 and leave MTP off until enabled
    {
        RuntimeConfig cfg;
        CHECK(cfg.enable_dflash2);
        CHECK(!cfg.enable_mtp);
        CHECK(cfg.mtp_dir.empty());
        CHECK(cfg.mtp_q4 == "none");
        CHECK(cfg.mtp_max_t == 0);
        CHECK(cfg.mtp_window == 32768);
        CHECK_NEAR(cfg.draft_conf, 0.70, 1e-6);
    }

    // 2. `parse_mtp_q4` mapping
    {
        MtpQ4Flags f{};
        CHECK(parse_mtp_q4("", f) && !f.proj && !f.head);
        CHECK(parse_mtp_q4("none", f) && !f.proj && !f.head);
        CHECK(parse_mtp_q4("proj", f) && f.proj && !f.head);
        CHECK(parse_mtp_q4("HEAD", f) && !f.proj && f.head);
        CHECK(parse_mtp_q4("All", f) && f.proj && f.head);
        CHECK(!parse_mtp_q4("q4_0", f));
    }

    // 3. `resolve_mtp_max_t` clamping
    {
        CHECK(resolve_mtp_max_t(0, 8, 8) == 8);
        CHECK(resolve_mtp_max_t(0, 5, 8) == 5);
        CHECK(resolve_mtp_max_t(4, 8, 8) == 4);
        CHECK(resolve_mtp_max_t(6, 4, 8) == 4);
        CHECK(resolve_mtp_max_t(1, 8, 8) == 2);
        CHECK(resolve_mtp_max_t(0, 1, 8) == 1);
        CHECK(resolve_mtp_max_t(4, 1, 8) == 1);
    }

    // 4. VRAM reservation math (`MtpDrafter::reserve_mib` propagation & mutual exclusion with DFlash2)
    {
        const int64_t r_base = compute_mtp_reserve_bytes(1000, 0);
        CHECK(r_base == (1000ll << 20));
        const int64_t r_with_bind = compute_mtp_reserve_bytes(1600, 256ull << 20);
        CHECK(r_with_bind == ((1600ll + 256ll) << 20));

        // Non-last stage: only base 320 MiB regardless of drafter flags
        CHECK(compute_tail_fixed_reserve_bytes(false, true, false, 1000) == (320ll << 20));
        CHECK(compute_tail_fixed_reserve_bytes(false, false, true, 1600) == (320ll << 20));

        // Tail stage with no drafter: 320 + 512 MiB
        CHECK(compute_tail_fixed_reserve_bytes(true, false, false, 0) == (832ll << 20));

        // Tail stage with DFlash2: 320 + 512 + 1280 MiB (unchanged)
        CHECK(compute_tail_fixed_reserve_bytes(true, true, false, 0) == ((320ll + 512ll + 1280ll) << 20));

        // Tail stage with MTP (reserve_mib=1000 + 256 MiB bind est): does NOT add DFlash2 even if both flags true
        CHECK(compute_tail_fixed_reserve_bytes(true, false, true, 1000, 256ull << 20) ==
              ((320ll + 512ll + 1000ll + 256ll) << 20));
        CHECK(compute_tail_fixed_reserve_bytes(true, true, true, 1600, 256ull << 20) ==
              ((320ll + 512ll + 1600ll + 256ll) << 20));
    }

    // 5. Probabilistic `Verifier::set_spec_q` gating & proposal matching
    {
        // Greedy (`sampled == false`) NEVER attaches spec_q
        CHECK(!should_apply_mtp_spec_q(true, true, /*sampled=*/false, false, 4, 3));
        // Prefill final NEVER attaches spec_q
        CHECK(!should_apply_mtp_spec_q(true, true, /*sampled=*/true, /*is_prefill_final=*/true, 4, 3));
        // 1-token window NEVER attaches spec_q
        CHECK(!should_apply_mtp_spec_q(true, true, /*sampled=*/true, false, 1, 3));
        // Inactive prob mode NEVER attaches spec_q
        CHECK(!should_apply_mtp_spec_q(true, /*mtp_prob_active=*/false, true, false, 4, 3));
        // Sampled decode with cached q rows DOES attach spec_q
        CHECK(should_apply_mtp_spec_q(true, true, true, false, 4, 3));

        const std::vector<uint32_t> cached = {200, 300, 400};
        const uint32_t win_exact[4]   = {100, 200, 300, 400};
        const uint32_t win_partial[4] = {100, 200, 999, 400};
        const uint32_t win_anchor[4]  = {101, 200, 300, 400};
        CHECK(count_matching_mtp_spec_q_drafts(true, 50, 100, cached, 50, win_exact, 4) == 3);
        CHECK(count_matching_mtp_spec_q_drafts(true, 50, 100, cached, 50, win_exact, 3) == 2);
        CHECK(count_matching_mtp_spec_q_drafts(true, 50, 100, cached, 50, win_partial, 4) == 1);
        CHECK(count_matching_mtp_spec_q_drafts(true, 50, 100, cached, 50, win_anchor, 4) == 0);
        CHECK(count_matching_mtp_spec_q_drafts(true, 50, 100, cached, 51, win_exact, 4) == 0);
        CHECK(count_matching_mtp_spec_q_drafts(false, 50, 100, cached, 50, win_exact, 4) == 0);
    }

    // 6. Coupled penalty-history tail alignment with `build_window_penalty_rows`
    {
        // Decode: recent_tokens already ends with window[0] (10); kept=3 -> appends window[1..2] (20, 30)
        const uint32_t recent[3] = {1, 2, 10};
        const uint32_t win[4]    = {10, 20, 30, 40};
        const std::vector<int32_t> tail = build_mtp_draft_history_tail(recent, 3, win, 3, /*is_prefill_final=*/false);
        CHECK((tail == std::vector<int32_t>{1, 2, 10, 20, 30}));

        // Prefill final: returns recent_tokens unchanged (bonus token passed separately as `next`)
        const std::vector<int32_t> pf_tail = build_mtp_draft_history_tail(recent, 3, win, 1, /*is_prefill_final=*/true);
        CHECK((pf_tail == std::vector<int32_t>{1, 2, 10}));

        // Decode where recent_tokens does NOT yet include window[0]: appends window[0..kept-1]
        const uint32_t recent_no_w0[2] = {1, 2};
        const std::vector<int32_t> tail2 = build_mtp_draft_history_tail(recent_no_w0, 2, win, 2, /*is_prefill_final=*/false);
        CHECK((tail2 == std::vector<int32_t>{1, 2, 10, 20}));
    }

    // 7. MTP boundary cell flush (`mtp_boundary_needs_flush`): zero-overhead decode vs branch/unwritten rewrite
    {
        // Normal decode continuation: cell U-1 already written with `sampled_tok == next_tok` -> skip flush!
        MtpBoundaryState st{true, 99, 42};
        int64_t cell_pos = -1;
        CHECK(!mtp_boundary_needs_flush(st, 100, 42, &cell_pos));
        CHECK(!st.valid);
        CHECK(cell_pos == -1);

        // Prefix branching after restore_state or stop/EOS: `next_tok != written_tok` -> MUST rewrite cell U-1!
        st = MtpBoundaryState{true, 99, 42};
        cell_pos = -1;
        CHECK(mtp_boundary_needs_flush(st, 100, 777, &cell_pos));
        CHECK(!st.valid);
        CHECK(cell_pos == 99);

        // Unwritten boundary (prefill chunk end, ForwardWindow settle, FinalizeTurn pending flush): `written_tok == -1`
        st = MtpBoundaryState{true, 99, -1};
        cell_pos = -1;
        CHECK(mtp_boundary_needs_flush(st, 100, 42, &cell_pos));
        CHECK(!st.valid);
        CHECK(cell_pos == 99);

        // Non-contiguous position: discard without writing stale cell
        st = MtpBoundaryState{true, 99, -1};
        cell_pos = -1;
        CHECK(!mtp_boundary_needs_flush(st, 105, 42, &cell_pos));
        CHECK(!st.valid);
        CHECK(cell_pos == -1);

        // Invalid state: no-op
        st = MtpBoundaryState{};
        CHECK(!mtp_boundary_needs_flush(st, 100, 42, &cell_pos));
    }
}

void test_remote_dense_tail_packing() {
    // 1. parse_dense_from_tier_env: off/none/-1/empty, 0/1/2, invalid inputs
    {
        int32_t tier = 99;
        std::string err;
        CHECK(parse_dense_from_tier_env("", tier, err) && tier == -1);
        CHECK(parse_dense_from_tier_env("off", tier, err) && tier == -1);
        CHECK(parse_dense_from_tier_env("  OFF  ", tier, err) && tier == -1);
        CHECK(parse_dense_from_tier_env("none", tier, err) && tier == -1);
        CHECK(parse_dense_from_tier_env("-1", tier, err) && tier == -1);
        CHECK(parse_dense_from_tier_env("0", tier, err) && tier == 0);
        CHECK(parse_dense_from_tier_env("1", tier, err) && tier == 1);
        CHECK(parse_dense_from_tier_env(" 2 ", tier, err) && tier == 2);

        CHECK(!parse_dense_from_tier_env("-2", tier, err) && !err.empty());
        CHECK(!parse_dense_from_tier_env("abc", tier, err) && !err.empty());
        CHECK(!parse_dense_from_tier_env("1.5", tier, err) && !err.empty());
        CHECK(!parse_dense_from_tier_env("on", tier, err) && !err.empty());
        CHECK(!parse_dense_from_tier_env("+1", tier, err) && !err.empty());
        CHECK(!parse_dense_from_tier_env("999", tier, err) && !err.empty());
    }

    // Helper mirroring FileExpertSource::pin_cache_complement's ranked budget fill loop
    auto simulate_ram_complement = [](
        int32_t n_layers,
        int32_t n_experts,
        const std::vector<int32_t>& vram_res,
        const std::vector<uint64_t>& layer_blob_bytes,
        const std::vector<std::pair<int32_t, int32_t>>& ram_rank,
        uint64_t ram_budget_bytes) -> std::vector<uint8_t> {
        const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
        std::vector<uint8_t> local_ram(total, 0u);
        uint64_t used = 0ull;
        for (const auto& pr : ram_rank) {
            if (pr.first < 0 || pr.first >= n_layers || pr.second < 0 || pr.second >= n_experts) continue;
            const size_t idx = static_cast<size_t>(pr.first) * static_cast<size_t>(n_experts) +
                               static_cast<size_t>(pr.second);
            if (vram_res[idx] >= 0 || local_ram[idx] != 0u) continue;
            const uint64_t b = layer_blob_bytes[static_cast<size_t>(pr.first)];
            if (b > ram_budget_bytes || used > ram_budget_bytes - b) continue;
            local_ram[idx] = 1u;
            used += b;
        }
        return local_ram;
    };

    auto count_distinct_layers = [](const std::vector<std::pair<int32_t, int32_t>>& sel, int32_t n_layers) -> int32_t {
        std::vector<uint8_t> seen(static_cast<size_t>(n_layers), 0u);
        int32_t cnt = 0;
        for (const auto& pr : sel) {
            if (pr.first >= 0 && pr.first < n_layers && seen[static_cast<size_t>(pr.first)] == 0u) {
                seen[static_cast<size_t>(pr.first)] = 1u;
                ++cnt;
            }
        }
        return cnt;
    };

    // Synthetic 4-OS 125B cluster: 48L x 512E, 42 VRAM experts/layer -> 470 non-VRAM experts/layer
    // 2.25 MiB/expert -> 1057.5 MiB (~1.0327 GiB) non-VRAM per layer, 49.57 GiB total non-VRAM
    constexpr int32_t L = 48;
    constexpr int32_t E = 512;
    constexpr int32_t kVramPerLayer = 42;
    constexpr uint64_t kBlobBytes = 2359296ull; // 2.25 MiB (already 64B aligned)
    constexpr uint64_t kGiB = 1073741824ull;
    const uint64_t kHostRamBudget = static_cast<uint64_t>(28.00 * static_cast<double>(kGiB));
    const uint64_t kTier0Budget   = static_cast<uint64_t>(13.70 * static_cast<double>(kGiB));
    const uint64_t kTier1Budget   = static_cast<uint64_t>(4.71 * static_cast<double>(kGiB));
    const uint64_t kTier2Budget   = static_cast<uint64_t>(3.94 * static_cast<double>(kGiB));

    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(E);
    std::vector<int32_t> host_res(total, -1);
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t e = 0; e < kVramPerLayer; ++e) {
            host_res[static_cast<size_t>(l) * E + e] = l * kVramPerLayer + e;
        }
    }
    std::vector<uint64_t> blob_b(L, kBlobBytes);
    std::vector<uint64_t> pad_b(L, kBlobBytes);
    std::vector<uint8_t> sup(L, 1u);
    std::vector<std::pair<int32_t, int32_t>> stage_ranked;
    stage_ranked.reserve(total);
    for (int32_t e = 0; e < E; ++e) {
        for (int32_t l = 0; l < L; ++l) {
            stage_ranked.emplace_back(l, e);
        }
    }

    // 2. dense_from_tier = 1 (Hybrid: Host RAM + Tier 0 overlap on ~39 non-tail layers; Tier 1 & Tier 2 pack ~9 tail layers)
    {
        DenseTailPlan plan{};
        std::string err;
        const uint64_t tail_budget = kTier1Budget + kTier2Budget;
        CHECK(build_dense_tail_plan(L, E, 0, L, host_res, blob_b, stage_ranked, tail_budget, /*dense_all=*/false, plan, err));
        CHECK(plan.dense_tail_layers.size() >= 8u && plan.dense_tail_layers.size() <= 9u);
        CHECK(plan.dense_tail_layers.size() == 9u);
        CHECK(plan.non_tail_layers.size() == 39u);
        CHECK(plan.dense_tail_layers.front() == 39 && plan.dense_tail_layers.back() == 47);
        CHECK(plan.tail_non_vram_bytes >= tail_budget);

        const std::vector<uint8_t> local_ram =
            simulate_ram_complement(L, E, host_res, blob_b, plan.ram_rank, kHostRamBudget);

        // Verify Host RAM excludes all 9 tail layers (0 Host RAM experts in dense_tail_layers)
        size_t ram_in_tail = 0;
        for (int32_t l : plan.dense_tail_layers) {
            for (int32_t e = 0; e < E; ++e) {
                if (local_ram[static_cast<size_t>(l) * E + e] != 0u) ++ram_in_tail;
            }
        }
        CHECK(ram_in_tail == 0u);

        // 2a. Tight Tier 0 budget (12.0 GiB < 12.28 GiB non-tail cold): Tier 0 stays strictly on non-tail layers (0 tail experts)
        {
            std::vector<uint8_t> claimed(total, 0u);
            RemoteSelectionResult s0{}, s1{}, s2{};
            const RemoteDensePolicy p_hybrid{RemoteTierPacking::HybridNonTail, &plan};
            const RemoteDensePolicy p_dense{RemoteTierPacking::DenseTail, &plan};
            const uint64_t tight_t0 = static_cast<uint64_t>(12.00 * static_cast<double>(kGiB));
            CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                        tight_t0, false, s0, err, &p_hybrid));
            size_t t0_in_tail = 0;
            for (const auto& pr : s0.selected) {
                if (plan.dense_tail_mask[static_cast<size_t>(pr.first)] != 0u) ++t0_in_tail;
                claimed[static_cast<size_t>(pr.first) * E + pr.second] = 1u;
            }
            CHECK(t0_in_tail == 0u);
            CHECK(count_distinct_layers(s0.selected, L) == 39);

            CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                        kTier1Budget, false, s1, err, &p_dense));
            for (const auto& pr : s1.selected) {
                claimed[static_cast<size_t>(pr.first) * E + pr.second] = 1u;
            }
            CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                        kTier2Budget, false, s2, err, &p_dense));

            const int32_t t1_layers = count_distinct_layers(s1.selected, L);
            const int32_t t2_layers = count_distinct_layers(s2.selected, L);
            CHECK(t1_layers >= 4 && t1_layers <= 5);
            CHECK(t2_layers >= 4 && t2_layers <= 5);
            // Every Tier 1 and Tier 2 assignment stays strictly inside dense_tail_layers
            for (const auto& pr : s1.selected) CHECK(plan.dense_tail_mask[static_cast<size_t>(pr.first)] == 1u);
            for (const auto& pr : s2.selected) CHECK(plan.dense_tail_mask[static_cast<size_t>(pr.first)] == 1u);
        }

        // 2b. Full 4-OS budgets (28 + 13.70 + 4.71 + 3.94 = 50.35 GiB > 49.57 GiB): 0 duplicates, 100% coverage
        {
            std::vector<uint8_t> claimed(total, 0u);
            RemoteSelectionResult s0{}, s1{}, s2{};
            const RemoteDensePolicy p_hybrid{RemoteTierPacking::HybridNonTail, &plan};
            const RemoteDensePolicy p_dense{RemoteTierPacking::DenseTail, &plan};

            CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                        kTier0Budget, false, s0, err, &p_hybrid));
            for (const auto& pr : s0.selected) {
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }
            CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                        kTier1Budget, false, s1, err, &p_dense));
            for (const auto& pr : s1.selected) {
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }
            CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                        kTier2Budget, false, s2, err, &p_dense));
            for (const auto& pr : s2.selected) {
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }

            const int32_t t1_layers = count_distinct_layers(s1.selected, L);
            const int32_t t2_layers = count_distinct_layers(s2.selected, L);
            CHECK(t1_layers >= 4 && t1_layers <= 5);
            CHECK(t2_layers >= 3 && t2_layers <= 4);

            // Verify 0 duplicates and 100% coverage across VRAM + Host RAM + Tier 0/1/2
            size_t covered = 0;
            size_t dupes = 0;
            for (size_t idx = 0; idx < total; ++idx) {
                const int owners = (host_res[idx] >= 0 ? 1 : 0) +
                                   (local_ram[idx] != 0u ? 1 : 0) +
                                   (claimed[idx] != 0u ? 1 : 0);
                if (owners == 1) ++covered;
                else if (owners > 1) ++dupes;
            }
            CHECK(dupes == 0u);
            CHECK(covered == total);
        }
    }

    // 3. dense_from_tier = 0 (dense_all): ~26-27 complete 100%-local layers + ~21 dense remote layers
    {
        DenseTailPlan plan{};
        std::string err;
        const uint64_t tail_budget = kTier0Budget + kTier1Budget + kTier2Budget;
        CHECK(build_dense_tail_plan(L, E, 0, L, host_res, blob_b, stage_ranked, tail_budget, /*dense_all=*/true, plan, err));
        CHECK(plan.dense_tail_layers.size() == 22u);
        CHECK(plan.non_tail_layers.size() == 26u);

        const std::vector<uint8_t> local_ram =
            simulate_ram_complement(L, E, host_res, blob_b, plan.ram_rank, kHostRamBudget);

        std::vector<uint8_t> claimed(total, 0u);
        RemoteSelectionResult s0{}, s1{}, s2{};
        const RemoteDensePolicy p_dense{RemoteTierPacking::DenseTail, &plan};
        CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                    kTier0Budget, false, s0, err, &p_dense));
        for (const auto& pr : s0.selected) claimed[static_cast<size_t>(pr.first) * E + pr.second] = 1u;
        CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                    kTier1Budget, false, s1, err, &p_dense));
        for (const auto& pr : s1.selected) claimed[static_cast<size_t>(pr.first) * E + pr.second] = 1u;
        CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, local_ram, claimed,
                                    kTier2Budget, false, s2, err, &p_dense));
        for (const auto& pr : s2.selected) claimed[static_cast<size_t>(pr.first) * E + pr.second] = 1u;

        int32_t fully_local_layers = 0;
        int32_t remote_layers = 0;
        for (int32_t l = 0; l < L; ++l) {
            bool any_remote = false;
            for (int32_t e = 0; e < E; ++e) {
                if (claimed[static_cast<size_t>(l) * E + e] != 0u) {
                    any_remote = true;
                    break;
                }
            }
            if (any_remote) ++remote_layers;
            else ++fully_local_layers;
        }
        CHECK(fully_local_layers >= 26 && fully_local_layers <= 27);
        CHECK(remote_layers >= 21 && remote_layers <= 22);
        CHECK(fully_local_layers + remote_layers == L);

        const int32_t t0_layers = count_distinct_layers(s0.selected, L);
        const int32_t t1_layers = count_distinct_layers(s1.selected, L);
        const int32_t t2_layers = count_distinct_layers(s2.selected, L);
        CHECK(t0_layers >= 13 && t0_layers <= 15);
        CHECK(t1_layers >= 4 && t1_layers <= 6);
        CHECK(t2_layers >= 3 && t2_layers <= 5);

        // Verify 0 duplicates and 100% coverage
        size_t covered = 0;
        size_t dupes = 0;
        for (size_t idx = 0; idx < total; ++idx) {
            const int owners = (host_res[idx] >= 0 ? 1 : 0) +
                               (local_ram[idx] != 0u ? 1 : 0) +
                               (claimed[idx] != 0u ? 1 : 0);
            if (owners == 1) ++covered;
            else if (owners > 1) ++dupes;
        }
        CHECK(dupes == 0u);
        CHECK(covered == total);
    }

    // 4. Heat-aware tail selection, empty-rank tie-breaker (L-1 descending), and mixed-quant cap stop
    {
        constexpr int32_t SL = 6;
        constexpr int32_t SE = 4;
        std::vector<int32_t> s_res(SL * SE, -1);
        std::vector<uint64_t> s_blob(SL, 1024ull);
        std::vector<uint64_t> s_pad(SL, 1024ull);
        std::vector<uint8_t> s_sup(SL, 1u);
        std::string err;

        // 4a. Empty stage_ranked -> exact heat tie -> picks L5, L4 (ordered warmest-tail-first: [4, 5])
        DenseTailPlan empty_plan{};
        CHECK(build_dense_tail_plan(SL, SE, 0, SL, s_res, s_blob, {}, 2u * SE * 1024ull, false, empty_plan, err));
        CHECK((empty_plan.dense_tail_layers == std::vector<int32_t>{4, 5}));

        // 4b. Profiled heat: layers 1 and 3 are coldest -> picks {1, 3} as tail layers ahead of layers 4, 5
        std::vector<std::pair<int32_t, int32_t>> prof_rank;
        for (int32_t l : {0, 2, 4, 5, 1, 3}) {
            for (int32_t e = 0; e < SE; ++e) {
                prof_rank.emplace_back(l, e);
            }
        }
        DenseTailPlan heat_plan{};
        CHECK(build_dense_tail_plan(SL, SE, 0, SL, s_res, s_blob, prof_rank, 2u * SE * 1024ull, false, heat_plan, err));
        CHECK((heat_plan.dense_tail_layers == std::vector<int32_t>{1, 3}));

        // 4c. Mixed-quant boundary stop: L4 has 2560B blobs, L5 has 1024B blobs; budget = 2560*2 + 1500
        //     DenseTail must stop at L4 (2 experts) and NOT leak a stray expert from L5!
        std::vector<uint64_t> mq_blob = {2560, 2560, 2560, 2560, 2560, 1024};
        DenseTailPlan mq_plan{};
        CHECK(build_dense_tail_plan(SL, SE, 0, SL, s_res, mq_blob, {}, 4u * 2560ull + 4u * 1024ull, false, mq_plan, err));
        CHECK((mq_plan.dense_tail_layers == std::vector<int32_t>{4, 5}));
        std::vector<uint8_t> no_ram(SL * SE, 0u), no_claim(SL * SE, 0u);
        RemoteSelectionResult mq_sel{};
        const RemoteDensePolicy mq_pol{RemoteTierPacking::DenseTail, &mq_plan};
        CHECK(select_remote_experts(SL, SE, 0, SL, mq_blob, mq_blob, s_sup, {}, s_res, no_ram, no_claim,
                                    2560ull * 2ull + 1500ull, false, mq_sel, err, &mq_pol));
        CHECK(mq_sel.selected.size() == 2u);
        for (const auto& pr : mq_sel.selected) {
            CHECK(pr.first == 4);
        }
    }

    // 5. Default off parity: dense_policy == nullptr vs DefaultColdTail is 100% identical
    {
        const std::vector<uint8_t> default_ram =
            simulate_ram_complement(L, E, host_res, blob_b, stage_ranked, kHostRamBudget);
        std::vector<uint8_t> claimed(total, 0u);
        RemoteSelectionResult base_sel{}, off_sel{};
        RemoteDensePolicy off_pol{};
        off_pol.packing = RemoteTierPacking::DefaultColdTail;
        off_pol.plan = nullptr;
        std::string err;
        CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, default_ram, claimed,
                                    kTier0Budget, false, base_sel, err));
        CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup, stage_ranked, host_res, default_ram, claimed,
                                    kTier0Budget, false, off_sel, err, &off_pol));
        CHECK(base_sel.selected == off_sel.selected);
        CHECK(base_sel.raw_bytes == off_sel.raw_bytes);
        CHECK(base_sel.padded_bytes == off_sel.padded_bytes);
        CHECK(base_sel.cold_assigned == off_sel.cold_assigned);
        CHECK(base_sel.cold_total == off_sel.cold_total);
    }

    // 6. Format-aware heterogeneous tail packing (48L x 512E UD-IQ4_XS mix: 17 IQ4_XS + 28 IQ3_XXS + 3 IQ2_S)
    //    plus homogeneous multi-tier parity check against single-budget overload.
    {
        // 6a. Homogeneous multi-tier parity: 2 uniform tail tiers (4.71 GiB + 3.94 GiB, both 48/48 layers)
        //     must reserve the exact same 9 coldest layers (L39..L47) and ram_rank as single-budget mode.
        {
            DenseTailPlan single_plan{}, multi_plan{};
            std::string err;
            const uint64_t tail_budget = kTier1Budget + kTier2Budget;
            CHECK(build_dense_tail_plan(L, E, 0, L, host_res, blob_b, stage_ranked, tail_budget, false, single_plan, err));

            const std::vector<DenseTailTierSpec> homog_tiers = {
                DenseTailTierSpec{1, kTier1Budget, sup},
                DenseTailTierSpec{2, kTier2Budget, sup},
            };
            CHECK(build_dense_tail_plan(L, E, 0, L, host_res, blob_b, stage_ranked, homog_tiers, false, multi_plan, err));
            CHECK(multi_plan.dense_tail_layers == single_plan.dense_tail_layers);
            CHECK(multi_plan.non_tail_layers == single_plan.non_tail_layers);
            CHECK(multi_plan.ram_rank == single_plan.ram_rank);
            for (int32_t l = 39; l <= 43; ++l) CHECK(multi_plan.dense_tail_owner[static_cast<size_t>(l)] == 1);
            for (int32_t l = 44; l <= 47; ++l) CHECK(multi_plan.dense_tail_owner[static_cast<size_t>(l)] == 2);
        }

        // 6b. Exact heterogeneous 48L x 512E UD-IQ4_XS quant mix:
        //     - 3 IQ2_S layers:   L0..L2
        //     - 28 IQ3_XXS layers: L10..L27 (18), L36 (1), L38..L46 (9)
        //     - 17 IQ4_XS layers: L3..L9 (7), L28..L35 (8), L37 (1), L47 (1)
        //     Tier 0: 48/48 layers, 13.70 GiB (HybridNonTail)
        //     Tier 1: 48/48 layers,  4.71 GiB (DenseTail)
        //     Tier 2: 17/48 IQ4_XS layers only, 3.94 GiB (DenseTail)
        constexpr uint64_t kIq4XsBlob  = 2392064ull; // ~2.281 MiB -> ~1.047 GiB non-VRAM/layer (17L ~ 17.80 GiB)
        constexpr uint64_t kIq3XxsBlob = 1939456ull; // ~1.850 MiB -> ~0.849 GiB non-VRAM/layer (28L ~ 23.77 GiB)
        constexpr uint64_t kIq2SBlob   = 1520640ull; // ~1.450 MiB -> ~0.666 GiB non-VRAM/layer ( 3L ~  2.00 GiB)

        std::vector<uint64_t> het_blob(L, 0ull);
        std::vector<uint8_t> sup_all(L, 1u);
        std::vector<uint8_t> sup_t2(L, 0u);
        int32_t cnt_iq4 = 0, cnt_iq3 = 0, cnt_iq2 = 0;
        for (int32_t l = 0; l < L; ++l) {
            if (l <= 2) {
                het_blob[static_cast<size_t>(l)] = kIq2SBlob;
                ++cnt_iq2;
            } else if ((l >= 10 && l <= 27) || l == 36 || (l >= 38 && l <= 46)) {
                het_blob[static_cast<size_t>(l)] = kIq3XxsBlob;
                ++cnt_iq3;
            } else {
                het_blob[static_cast<size_t>(l)] = kIq4XsBlob;
                sup_t2[static_cast<size_t>(l)] = 1u;
                ++cnt_iq4;
            }
        }
        CHECK(cnt_iq4 == 17 && cnt_iq3 == 28 && cnt_iq2 == 3);
        CHECK(sup_t2[36] == 0u);
        for (int32_t l = 38; l <= 46; ++l) CHECK(sup_t2[static_cast<size_t>(l)] == 0u);

        const std::vector<DenseTailTierSpec> het_tiers = {
            DenseTailTierSpec{1, kTier1Budget, sup_all},
            DenseTailTierSpec{2, kTier2Budget, sup_t2},
        };
        DenseTailPlan het_plan{};
        std::string err;
        CHECK(build_dense_tail_plan(L, E, 0, L, host_res, het_blob, stage_ranked, het_tiers, false, het_plan, err));

        int32_t owned_t1 = 0, owned_t2 = 0;
        for (int32_t l : het_plan.dense_tail_layers) {
            const int32_t owner = het_plan.dense_tail_owner[static_cast<size_t>(l)];
            if (owner == 1) {
                ++owned_t1;
            } else if (owner == 2) {
                ++owned_t2;
                CHECK(sup_t2[static_cast<size_t>(l)] == 1u);
            } else {
                CHECK(false);
            }
        }
        CHECK(owned_t2 == 4);
        CHECK(owned_t1 >= 5 && owned_t1 <= 6);
        CHECK(het_plan.dense_tail_layers.size() == static_cast<size_t>(owned_t1 + owned_t2));

        // 6b-i. Tight non-tail budget (Host RAM 20.50 GiB): Tier 0 stays 100% on non-tail layers,
        //       Tier 1 fills ~4.71 GiB on 5-6 tail layers, Tier 2 fills ~3.94 GiB on 4 IQ4_XS layers.
        {
            const uint64_t tight_host_ram = static_cast<uint64_t>(20.50 * static_cast<double>(kGiB));
            const std::vector<uint8_t> local_ram =
                simulate_ram_complement(L, E, host_res, het_blob, het_plan.ram_rank, tight_host_ram);

            size_t ram_in_tail = 0;
            for (int32_t l : het_plan.dense_tail_layers) {
                for (int32_t e = 0; e < E; ++e) {
                    if (local_ram[static_cast<size_t>(l) * E + e] != 0u) ++ram_in_tail;
                }
            }
            CHECK(ram_in_tail == 0u);

            std::vector<uint8_t> claimed(total, 0u);
            RemoteSelectionResult s0{}, s1{}, s2{};
            const RemoteDensePolicy p0{RemoteTierPacking::HybridNonTail, &het_plan, 0};
            const RemoteDensePolicy p1{RemoteTierPacking::DenseTail, &het_plan, 1};
            const RemoteDensePolicy p2{RemoteTierPacking::DenseTail, &het_plan, 2};

            CHECK(select_remote_experts(L, E, 0, L, het_blob, het_blob, sup_all, stage_ranked, host_res, local_ram, claimed,
                                        kTier0Budget, false, s0, err, &p0));
            for (const auto& pr : s0.selected) {
                CHECK(het_plan.dense_tail_mask[static_cast<size_t>(pr.first)] == 0u);
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }
            CHECK(select_remote_experts(L, E, 0, L, het_blob, het_blob, sup_all, stage_ranked, host_res, local_ram, claimed,
                                        kTier1Budget, false, s1, err, &p1));
            for (const auto& pr : s1.selected) {
                CHECK(het_plan.dense_tail_owner[static_cast<size_t>(pr.first)] == 1);
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }
            CHECK(select_remote_experts(L, E, 0, L, het_blob, het_blob, sup_t2, stage_ranked, host_res, local_ram, claimed,
                                        kTier2Budget, false, s2, err, &p2));
            for (const auto& pr : s2.selected) {
                CHECK(sup_t2[static_cast<size_t>(pr.first)] == 1u);
                CHECK(het_plan.dense_tail_owner[static_cast<size_t>(pr.first)] == 2);
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }

            const double t0_gib = static_cast<double>(s0.raw_bytes) / static_cast<double>(kGiB);
            const double t1_gib = static_cast<double>(s1.raw_bytes) / static_cast<double>(kGiB);
            const double t2_gib = static_cast<double>(s2.raw_bytes) / static_cast<double>(kGiB);
            CHECK(t0_gib >= 13.65 && t0_gib <= 13.71);
            CHECK(t1_gib >= 4.69 && t1_gib <= 4.72);
            CHECK(t2_gib >= 3.92 && t2_gib <= 3.95);
            CHECK(count_distinct_layers(s1.selected, L) >= 5 && count_distinct_layers(s1.selected, L) <= 6);
            CHECK(count_distinct_layers(s2.selected, L) == 4);
        }

        // 6b-ii. Full-coverage budget (Host RAM 21.30 GiB -> total 43.65 GiB >= 43.57 GiB non-VRAM):
        //        0 duplicates, 100% coverage, Tier 2 still gets ~3.86-3.94 GiB on 4 IQ4_XS layers.
        {
            const uint64_t full_host_ram = static_cast<uint64_t>(21.30 * static_cast<double>(kGiB));
            const std::vector<uint8_t> local_ram =
                simulate_ram_complement(L, E, host_res, het_blob, het_plan.ram_rank, full_host_ram);

            std::vector<uint8_t> claimed(total, 0u);
            RemoteSelectionResult s0{}, s1{}, s2{};
            const RemoteDensePolicy p0{RemoteTierPacking::HybridNonTail, &het_plan, 0};
            const RemoteDensePolicy p1{RemoteTierPacking::DenseTail, &het_plan, 1};
            const RemoteDensePolicy p2{RemoteTierPacking::DenseTail, &het_plan, 2};

            CHECK(select_remote_experts(L, E, 0, L, het_blob, het_blob, sup_all, stage_ranked, host_res, local_ram, claimed,
                                        kTier0Budget, false, s0, err, &p0));
            for (const auto& pr : s0.selected) {
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }
            CHECK(select_remote_experts(L, E, 0, L, het_blob, het_blob, sup_all, stage_ranked, host_res, local_ram, claimed,
                                        kTier1Budget, false, s1, err, &p1));
            for (const auto& pr : s1.selected) {
                CHECK(het_plan.dense_tail_mask[static_cast<size_t>(pr.first)] == 1u);
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }
            CHECK(select_remote_experts(L, E, 0, L, het_blob, het_blob, sup_t2, stage_ranked, host_res, local_ram, claimed,
                                        kTier2Budget, false, s2, err, &p2));
            for (const auto& pr : s2.selected) {
                CHECK(sup_t2[static_cast<size_t>(pr.first)] == 1u);
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }

            const double t0_gib = static_cast<double>(s0.raw_bytes) / static_cast<double>(kGiB);
            const double t1_gib = static_cast<double>(s1.raw_bytes) / static_cast<double>(kGiB);
            const double t2_gib = static_cast<double>(s2.raw_bytes) / static_cast<double>(kGiB);
            CHECK(t0_gib >= 13.65 && t0_gib <= 13.71);
            CHECK(t1_gib >= 4.69 && t1_gib <= 4.72);
            CHECK(t2_gib >= 3.80 && t2_gib <= 3.95);
            CHECK(count_distinct_layers(s2.selected, L) == 4);

            size_t covered = 0;
            size_t dupes = 0;
            for (size_t idx = 0; idx < total; ++idx) {
                const int owners = (host_res[idx] >= 0 ? 1 : 0) +
                                   (local_ram[idx] != 0u ? 1 : 0) +
                                   (claimed[idx] != 0u ? 1 : 0);
                if (owners == 1) ++covered;
                else if (owners > 1) ++dupes;
            }
            CHECK(dupes == 0u);
            CHECK(covered == total);
        }
    }
}

void test_remote_parallel_ep_placement() {
    // 1. Env parser tests for STRATA_REMOTE_PARALLEL_LAYERS
    {
        ParallelLayersConfig cfg{};
        std::string err;
        CHECK(parse_parallel_layers_env("", cfg, err) && cfg.mode == ParallelLayersMode::Off && cfg.k == 0);
        CHECK(parse_parallel_layers_env("0", cfg, err) && cfg.mode == ParallelLayersMode::Off && cfg.k == 0);
        CHECK(parse_parallel_layers_env("off", cfg, err) && cfg.mode == ParallelLayersMode::Off && cfg.k == 0);
        CHECK(parse_parallel_layers_env("NONE", cfg, err) && cfg.mode == ParallelLayersMode::Off && cfg.k == 0);
        CHECK(parse_parallel_layers_env("auto", cfg, err) && cfg.mode == ParallelLayersMode::Auto && cfg.k == 0);
        CHECK(parse_parallel_layers_env(" AUTO ", cfg, err) && cfg.mode == ParallelLayersMode::Auto && cfg.k == 0);
        CHECK(parse_parallel_layers_env("7", cfg, err) && cfg.mode == ParallelLayersMode::Explicit && cfg.k == 7);
        CHECK(parse_parallel_layers_env("14", cfg, err) && cfg.mode == ParallelLayersMode::Explicit && cfg.k == 14);
        CHECK(parse_parallel_layers_env("64", cfg, err) && cfg.mode == ParallelLayersMode::Explicit && cfg.k == 64);

        CHECK(!parse_parallel_layers_env("-1", cfg, err) && !err.empty());
        CHECK(!parse_parallel_layers_env("+7", cfg, err) && !err.empty());
        CHECK(!parse_parallel_layers_env("65", cfg, err) && !err.empty());
        CHECK(!parse_parallel_layers_env("abc", cfg, err) && !err.empty());
        CHECK(!parse_parallel_layers_env("7.5", cfg, err) && !err.empty());
    }

    auto simulate_ram_complement = [](
        int32_t n_layers,
        int32_t n_experts,
        const std::vector<int32_t>& vram_res,
        const std::vector<uint64_t>& layer_blob_bytes,
        const std::vector<std::pair<int32_t, int32_t>>& ram_rank,
        uint64_t ram_budget_bytes) -> std::vector<uint8_t> {
        const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
        std::vector<uint8_t> local_ram(total, 0u);
        uint64_t used = 0ull;
        for (const auto& pr : ram_rank) {
            if (pr.first < 0 || pr.first >= n_layers || pr.second < 0 || pr.second >= n_experts) continue;
            const size_t idx = static_cast<size_t>(pr.first) * static_cast<size_t>(n_experts) +
                               static_cast<size_t>(pr.second);
            if (vram_res[idx] >= 0 || local_ram[idx] != 0u) continue;
            const uint64_t b = layer_blob_bytes[static_cast<size_t>(pr.first)];
            if (b > ram_budget_bytes || used > ram_budget_bytes - b) continue;
            local_ram[idx] = 1u;
            used += b;
        }
        return local_ram;
    };

    auto count_distinct_layers = [](const std::vector<std::pair<int32_t, int32_t>>& sel, int32_t n_layers) -> int32_t {
        std::vector<uint8_t> seen(static_cast<size_t>(n_layers), 0u);
        int32_t cnt = 0;
        for (const auto& pr : sel) {
            if (pr.first >= 0 && pr.first < n_layers && seen[static_cast<size_t>(pr.first)] == 0u) {
                seen[static_cast<size_t>(pr.first)] = 1u;
                ++cnt;
            }
        }
        return cnt;
    };

    // 48L x 512E mixed-quant 125B-calibrated model (matches 4-OS & 3-OS 0-NVMe budgets):
    //   - 63 VRAM slots/layer (3,024 total -> 449 non-VRAM experts/layer)
    //   - 3 small layers (L0..L2): ~1.52 MiB/exp -> ~0.666 GiB/layer non-VRAM (3L = 2.00 GiB)
    //   - 28 medium layers (L10..L27, L36, L38..L46): ~2.24 MiB/exp -> ~0.984 GiB/layer non-VRAM
    //     (26L = 25.58 GiB -> 3 small + 26 med = 27.58 GiB packed into 27.60 GiB Host RAM -> 29 full local layers!)
    //   - 17 large mutually-supported layers (L3..L9, L28..L35, L37, L47): ~2.64 MiB/exp -> ~1.158 GiB/layer non-VRAM
    //     (17L = 19.69 GiB + 2 remaining med = 1.97 GiB -> 21.66 GiB total remote <= 21.81 GiB 3-OS & <= 22.35 GiB 4-OS!)
    //   - 64B-aligned padded size adds +128B per expert to test strict padded-budget enforcement.
    constexpr int32_t L = 48;
    constexpr int32_t E = 512;
    constexpr int32_t kVramPerLayer = 63;
    constexpr uint64_t kGiB = 1073741824ull;
    constexpr uint64_t kSmallBlob = 1593856ull;  // ~1.520 MiB
    constexpr uint64_t kMedBlob   = 2351104ull;  // ~2.242 MiB
    constexpr uint64_t kLargeBlob = 2768896ull;  // ~2.641 MiB

    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(E);
    std::vector<int32_t> host_res(total, -1);
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t e = 0; e < kVramPerLayer; ++e) {
            host_res[static_cast<size_t>(l) * E + e] = l * kVramPerLayer + e;
        }
    }

    std::vector<uint64_t> blob_b(L, 0ull);
    std::vector<uint64_t> pad_b(L, 0ull);
    std::vector<uint8_t> sup_all(L, 1u);
    std::vector<uint8_t> sup_constrained(L, 0u);
    int32_t cnt_mut = 0, cnt_unsup = 0;
    for (int32_t l = 0; l < L; ++l) {
        if (l <= 2) {
            blob_b[static_cast<size_t>(l)] = kSmallBlob;
            ++cnt_unsup;
        } else if ((l >= 10 && l <= 27) || l == 36 || (l >= 38 && l <= 46)) {
            blob_b[static_cast<size_t>(l)] = kMedBlob;
            ++cnt_unsup;
        } else {
            blob_b[static_cast<size_t>(l)] = kLargeBlob;
            sup_constrained[static_cast<size_t>(l)] = 1u;
            ++cnt_mut;
        }
        pad_b[static_cast<size_t>(l)] = blob_b[static_cast<size_t>(l)] + 128ull;
    }
    CHECK(cnt_mut == 17 && cnt_unsup == 31);

    // Deterministic ranked order: hotter experts have smaller e, hotter layers have smaller l.
    std::vector<std::pair<int32_t, int32_t>> stage_ranked;
    stage_ranked.reserve(total);
    std::vector<int32_t> rank_pos(total, static_cast<int32_t>(total));
    for (int32_t e = 0; e < E; ++e) {
        for (int32_t l = 0; l < L; ++l) {
            rank_pos[static_cast<size_t>(l) * E + e] = static_cast<int32_t>(stage_ranked.size());
            stage_ranked.emplace_back(l, e);
        }
    }

    const uint64_t kHostRamBudget = static_cast<uint64_t>(27.60 * static_cast<double>(kGiB));
    const uint64_t kT0Budget4OS   = static_cast<uint64_t>(13.70 * static_cast<double>(kGiB));
    const uint64_t kT1Budget      = static_cast<uint64_t>(4.71 * static_cast<double>(kGiB));
    const uint64_t kT2Budget      = static_cast<uint64_t>(3.94 * static_cast<double>(kGiB));
    const uint64_t kT0Budget3OS   = static_cast<uint64_t>(17.10 * static_cast<double>(kGiB));

    // Helper: run full 2-step parallel placement + select_remote_experts and enforce all strict invariants.
    auto run_and_verify = [&](
        const char* label,
        const std::vector<ParallelTierSpec>& workers,
        uint64_t host_ram_budget,
        const ParallelLayersConfig& cfg,
        ParallelLayerPlan& out_plan,
        std::vector<RemoteSelectionResult>& out_sels,
        bool expect_full_coverage) {
        std::vector<std::pair<int32_t, int32_t>> ram_rank;
        std::string err;
        CHECK(build_parallel_ram_rank(L, E, 0, L, host_res, blob_b, stage_ranked, workers, ram_rank, err));
        const std::vector<uint8_t> local_ram =
            simulate_ram_complement(L, E, host_res, blob_b, ram_rank, host_ram_budget);

        CHECK(build_parallel_layer_plan(
            L, E, 0, L, host_res, local_ram, blob_b, stage_ranked, workers, cfg, out_plan, err));
        const std::string log_line = format_parallel_layer_plan_log(out_plan);
        std::printf("  [%s] %s\n", label, log_line.c_str());
        CHECK(log_line.find("[accord-remote] parallel_ep:") == 0u);

        std::vector<uint8_t> claimed(total, 0u);
        out_sels.assign(workers.size(), RemoteSelectionResult{});
        for (size_t wi = 0u; wi < workers.size(); ++wi) {
            RemoteDensePolicy pol{};
            pol.packing = RemoteTierPacking::ParallelShare;
            pol.tier_idx = workers[wi].tier_idx;
            pol.parallel_plan = &out_plan;
            CHECK(select_remote_experts(
                L, E, 0, L, blob_b, workers[wi].layer_padded_bytes, workers[wi].layer_supported,
                stage_ranked, host_res, local_ram, claimed,
                workers[wi].budget_bytes, /*warm_split=*/false, out_sels[wi], err, &pol));

            // Strict budget compliance (64B padded) & format compatibility & disjointness.
            CHECK(out_sels[wi].padded_bytes <= workers[wi].budget_bytes);
            CHECK(out_sels[wi].padded_bytes == out_plan.tier_planned_padded_bytes[wi]);
            CHECK(out_sels[wi].raw_bytes == out_plan.tier_planned_raw_bytes[wi]);
            CHECK(count_distinct_layers(out_sels[wi].selected, L) == out_plan.tier_layer_counts[wi]);
            for (const auto& pr : out_sels[wi].selected) {
                CHECK(workers[wi].layer_supported[static_cast<size_t>(pr.first)] != 0u);
                const size_t idx = static_cast<size_t>(pr.first) * E + pr.second;
                CHECK(host_res[idx] < 0);
                CHECK(local_ram[idx] == 0u);
                CHECK(claimed[idx] == 0u);
                claimed[idx] = 1u;
            }
        }

        // Strict global zero-duplicate & zero-drop check across VRAM + Host RAM + all remote workers.
        size_t covered = 0u;
        size_t dupes = 0u;
        for (size_t idx = 0; idx < total; ++idx) {
            const int owners = (host_res[idx] >= 0 ? 1 : 0) +
                               (local_ram[idx] != 0u ? 1 : 0) +
                               (claimed[idx] != 0u ? 1 : 0);
            if (owners == 1) ++covered;
            else if (owners > 1) ++dupes;
        }
        CHECK(dupes == 0u);
        if (expect_full_coverage) {
            CHECK(covered == total);
        }

        // Check that full-RAM layers prioritized constrained-unsupported layers when any worker is constrained.
        int32_t max_sup_w = 0;
        int32_t cnt_less_sup = 0;
        std::vector<int32_t> w_sup_cnt(L, 0);
        for (int32_t l = 0; l < L; ++l) {
            int32_t sc = 0;
            for (const auto& w : workers) {
                if (w.budget_bytes > 0ull && (w.layer_supported.empty() || w.layer_supported[static_cast<size_t>(l)] != 0u)) {
                    ++sc;
                }
            }
            w_sup_cnt[static_cast<size_t>(l)] = sc;
            max_sup_w = std::max(max_sup_w, sc);
        }
        for (int32_t l = 0; l < L; ++l) {
            if (w_sup_cnt[static_cast<size_t>(l)] < max_sup_w) ++cnt_less_sup;
        }
        if (cnt_less_sup > 0 && out_plan.ram_full_layers <= cnt_less_sup) {
            for (int32_t l = 0; l < L; ++l) {
                bool full_local = true;
                for (int32_t e = 0; e < E; ++e) {
                    const size_t idx = static_cast<size_t>(l) * E + e;
                    if (host_res[idx] < 0 && local_ram[idx] == 0u) {
                        full_local = false;
                        break;
                    }
                }
                if (full_local) {
                    // Mutually-supported layers must NOT be packed into Host RAM while unsupported layers remain!
                    CHECK(w_sup_cnt[static_cast<size_t>(l)] < max_sup_w);
                }
            }
        }
    };

    // 2. 4-OS mixed-quant scenario: K=7 (Policy C1), K=14 (Policy C3), and auto
    const std::vector<ParallelTierSpec> workers_4os = {
        ParallelTierSpec{0, kT0Budget4OS, pad_b, sup_all},
        ParallelTierSpec{1, kT1Budget,    pad_b, sup_all},
        ParallelTierSpec{2, kT2Budget,    pad_b, sup_constrained},
    };
    {
        // 2a. K=7 (Policy C1: 29L full-RAM + 7L 2-Way iPad+Hex + 12L Mini-PC)
        ParallelLayerPlan plan_k7{};
        std::vector<RemoteSelectionResult> sels_k7;
        run_and_verify("4-OS K=7 (C1)", workers_4os, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Explicit, 7},
                       plan_k7, sels_k7, /*expect_full_coverage=*/true);
        CHECK(plan_k7.effective_k == 7);
        CHECK(plan_k7.ram_full_layers == 29);
        CHECK(plan_k7.rem_layers == 19);
        CHECK(plan_k7.tier_layer_counts[1] == 7);
        CHECK(plan_k7.tier_layer_counts[2] == 7);
        CHECK(plan_k7.tier_layer_counts[0] == 12);
        CHECK(plan_k7.shared_2_layers == 7);
        CHECK(plan_k7.shared_3_layers == 0);

        // 2b. K=14 (Policy C3: 29L full-RAM + 14L 3-Way + 5L Mini-PC)
        ParallelLayerPlan plan_k14{};
        std::vector<RemoteSelectionResult> sels_k14;
        run_and_verify("4-OS K=14 (C3)", workers_4os, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Explicit, 14},
                       plan_k14, sels_k14, /*expect_full_coverage=*/true);
        CHECK(plan_k14.effective_k == 14);
        CHECK(plan_k14.ram_full_layers == 29);
        CHECK(plan_k14.rem_layers == 19);
        CHECK(plan_k14.tier_layer_counts[0] == 19);
        CHECK(plan_k14.tier_layer_counts[1] == 14);
        CHECK(plan_k14.tier_layer_counts[2] == 14);
        CHECK(plan_k14.shared_2_layers == 0);
        CHECK(plan_k14.shared_3_layers == 14);

        // Verify per-layer heat ordering in 3-Way shared layers: t0 gets hottest, t1 mid, t2 coldest!
        for (int32_t l = 0; l < L; ++l) {
            if (plan_k14.quota[0][l] > 0 && plan_k14.quota[1][l] > 0 && plan_k14.quota[2][l] > 0) {
                int32_t max_r0 = -1, min_r1 = static_cast<int32_t>(total), max_r1 = -1, min_r2 = static_cast<int32_t>(total);
                for (const auto& pr : sels_k14[0].selected) {
                    if (pr.first == l) max_r0 = std::max(max_r0, rank_pos[static_cast<size_t>(l) * E + pr.second]);
                }
                for (const auto& pr : sels_k14[1].selected) {
                    if (pr.first == l) {
                        const int32_t rp = rank_pos[static_cast<size_t>(l) * E + pr.second];
                        min_r1 = std::min(min_r1, rp);
                        max_r1 = std::max(max_r1, rp);
                    }
                }
                for (const auto& pr : sels_k14[2].selected) {
                    if (pr.first == l) min_r2 = std::min(min_r2, rank_pos[static_cast<size_t>(l) * E + pr.second]);
                }
                CHECK(max_r0 < min_r1);
                CHECK(max_r1 < min_r2);
            }
        }

        // 2c. 4-OS auto: deterministic closed-form selection picks Policy C3 (K == 14)
        ParallelLayerPlan plan_auto{};
        std::vector<RemoteSelectionResult> sels_auto;
        run_and_verify("4-OS auto", workers_4os, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Auto, 0},
                       plan_auto, sels_auto, /*expect_full_coverage=*/true);
        CHECK(plan_auto.effective_k == 14);
        CHECK(plan_auto.shared_3_layers == 14);
        CHECK(plan_auto.tier_layer_counts[0] == 19);
        CHECK(plan_auto.tier_layer_counts[1] == 14);
        CHECK(plan_auto.tier_layer_counts[2] == 14);

        // 2d. Tight t0 budget with small K=7 triggers Pass 3 overflow rescue -> still 0 drops!
        std::vector<ParallelTierSpec> tight_t0_workers = workers_4os;
        tight_t0_workers[0].budget_bytes = static_cast<uint64_t>(13.30 * static_cast<double>(kGiB));
        tight_t0_workers[1].budget_bytes = static_cast<uint64_t>(5.20 * static_cast<double>(kGiB));
        ParallelLayerPlan plan_rescue{};
        std::vector<RemoteSelectionResult> sels_rescue;
        run_and_verify("4-OS K=7 overflow-rescue", tight_t0_workers, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Explicit, 7},
                       plan_rescue, sels_rescue, /*expect_full_coverage=*/true);

        // 2e. Under-provisioned cluster (total RAM < model): graceful partial coverage, 0 dupes, 0 unsupported, strict budgets!
        std::vector<ParallelTierSpec> small_cluster = workers_4os;
        small_cluster[0].budget_bytes = static_cast<uint64_t>(8.00 * static_cast<double>(kGiB));
        ParallelLayerPlan plan_under{};
        std::vector<RemoteSelectionResult> sels_under;
        run_and_verify("4-OS K=10 under-budget", small_cluster, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Explicit, 10},
                       plan_under, sels_under, /*expect_full_coverage=*/false);
        CHECK(plan_under.assigned_cold_experts < plan_under.total_cold_experts);

        // 2f. Format-mask-generic symmetry: constrained t0 (supports only 30/48L) + unconstrained t1 -> 0 unsupported!
        std::vector<uint8_t> sup_t0_part(L, 1u);
        for (int32_t l = 30; l < 48; ++l) sup_t0_part[static_cast<size_t>(l)] = 0u;
        const std::vector<ParallelTierSpec> workers_gen = {
            ParallelTierSpec{0, kT0Budget3OS, pad_b, sup_t0_part},
            ParallelTierSpec{1, static_cast<uint64_t>(10.00 * static_cast<double>(kGiB)), pad_b, sup_all},
        };
        ParallelLayerPlan plan_gen{};
        std::vector<RemoteSelectionResult> sels_gen;
        run_and_verify("generic constrained-t0 auto", workers_gen, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Auto, 0},
                       plan_gen, sels_gen, /*expect_full_coverage=*/true);
    }

    // 3. 3-OS scenario (2 remote workers, no constrained worker): K=10, K=19, and auto
    const std::vector<ParallelTierSpec> workers_3os = {
        ParallelTierSpec{0, kT0Budget3OS, pad_b, sup_all},
        ParallelTierSpec{1, kT1Budget,    pad_b, sup_all},
    };
    {
        ParallelLayerPlan plan_3os_k10{};
        std::vector<RemoteSelectionResult> sels_3os_k10;
        run_and_verify("3-OS K=10", workers_3os, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Explicit, 10},
                       plan_3os_k10, sels_3os_k10, /*expect_full_coverage=*/true);
        CHECK(plan_3os_k10.effective_k == 10);
        CHECK(plan_3os_k10.ram_full_layers == 29);
        CHECK(plan_3os_k10.rem_layers == 19);
        CHECK(plan_3os_k10.tier_layer_counts[0] == 19);
        CHECK(plan_3os_k10.tier_layer_counts[1] == 10);
        CHECK(plan_3os_k10.shared_2_layers == 10);
        CHECK(plan_3os_k10.shared_3_layers == 0);

        ParallelLayerPlan plan_3os_k19{};
        std::vector<RemoteSelectionResult> sels_3os_k19;
        run_and_verify("3-OS K=19", workers_3os, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Explicit, 19},
                       plan_3os_k19, sels_3os_k19, /*expect_full_coverage=*/true);
        CHECK(plan_3os_k19.effective_k == 19);
        CHECK(plan_3os_k19.tier_layer_counts[0] == 19);
        CHECK(plan_3os_k19.tier_layer_counts[1] == 19);
        CHECK(plan_3os_k19.shared_2_layers == 19);

        ParallelLayerPlan plan_3os_auto{};
        std::vector<RemoteSelectionResult> sels_3os_auto;
        run_and_verify("3-OS auto", workers_3os, kHostRamBudget,
                       ParallelLayersConfig{ParallelLayersMode::Auto, 0},
                       plan_3os_auto, sels_3os_auto, /*expect_full_coverage=*/true);
        CHECK(plan_3os_auto.effective_k >= 9 && plan_3os_auto.effective_k <= 12);
        CHECK(plan_3os_auto.tier_layer_counts[0] == 19);
        CHECK(plan_3os_auto.tier_layer_counts[1] == plan_3os_auto.effective_k);
        CHECK(plan_3os_auto.shared_2_layers == plan_3os_auto.effective_k);
    }

    // 4. Regression check: STRATA_REMOTE_PARALLEL_LAYERS=off/0 leaves default cold_tail byte-identical
    {
        ParallelLayersConfig off_cfg{};
        std::string err;
        CHECK(parse_parallel_layers_env("off", off_cfg, err) && off_cfg.mode == ParallelLayersMode::Off);
        ParallelLayerPlan bad_plan{};
        CHECK(!build_parallel_layer_plan(
            L, E, 0, L, host_res, std::vector<uint8_t>(total, 0u), blob_b, stage_ranked,
            workers_3os, off_cfg, bad_plan, err));
        // Passing DefaultColdTail matches nullptr byte-identically
        const std::vector<uint8_t> def_ram =
            simulate_ram_complement(L, E, host_res, blob_b, stage_ranked, kHostRamBudget);
        std::vector<uint8_t> claimed(total, 0u);
        RemoteSelectionResult s_null{}, s_def{};
        RemoteDensePolicy p_def{};
        CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup_all, stage_ranked, host_res, def_ram, claimed,
                                    kT0Budget3OS, false, s_null, err));
        CHECK(select_remote_experts(L, E, 0, L, blob_b, pad_b, sup_all, stage_ranked, host_res, def_ram, claimed,
                                    kT0Budget3OS, false, s_def, err, &p_def));
        CHECK(s_null.selected == s_def.selected);
        CHECK(s_null.raw_bytes == s_def.raw_bytes);
        CHECK(s_null.padded_bytes == s_def.padded_bytes);
    }
}

void test_wavea_hotpath_perf_fixes() {
    // 1. run_adapt_swaps() Phase 0 excludes remote-held experts and skips when
    //    `ram_adapt_file_cap == 0 && !can_stage_blobs`.
    {
        constexpr int32_t L = 2;
        constexpr int32_t E = 8;
        std::vector<int32_t> host_res(L * E, -1);
        std::vector<float> usage(L * E, 0.0f);
        // Layer 0: e=0 VRAM, e=1,2 local RAM (unused victims u=0.0), e=3,4 remote-held (HOT u=4.0, 3.0),
        // e=5 cold file miss (HOT u=2.5).
        host_res[0] = 0;
        auto is_ram = [](int32_t l, int32_t e) { return l == 0 && (e == 1 || e == 2); };
        auto is_rem = [](int32_t l, int32_t e) { return l == 0 && (e == 3 || e == 4); };
        usage[3] = 4.0f;
        usage[4] = 3.0f;
        usage[5] = 2.5f;

        std::vector<RamAdaptSwap> swaps;
        size_t high_demand = 0;
        select_ram_adapt_swaps(0, L, E, usage, host_res, is_ram, is_rem,
                               /*file_cap=*/12, /*burst_cap=*/0, /*ema=*/0,
                               /*can_stage_blobs=*/false, swaps, high_demand);
        // Only the genuine cold file miss e=5 may be promoted; remote-held e=3,4 MUST be excluded!
        CHECK(swaps.size() == 1u);
        if (!swaps.empty()) {
            CHECK(swaps[0].layer == 0);
            CHECK(swaps[0].in == 5);
            CHECK(swaps[0].out == 1 || swaps[0].out == 2);
        }
        CHECK(high_demand == 1u);

        // When ALL hot misses are remote-held (e=5 cold), Phase 0 MUST produce 0 swaps (zero sync!).
        usage[5] = 0.0f;
        select_ram_adapt_swaps(0, L, E, usage, host_res, is_ram, is_rem,
                               /*file_cap=*/12, /*burst_cap=*/0, /*ema=*/0,
                               /*can_stage_blobs=*/false, swaps, high_demand);
        CHECK(swaps.empty());
        CHECK(high_demand == 0u);

        // When file_cap == 0 and !can_stage_blobs (e.g. TURN_SWAP > 0), Phase 0 skips immediately.
        usage[5] = 5.0f;
        select_ram_adapt_swaps(0, L, E, usage, host_res, is_ram, is_rem,
                               /*file_cap=*/0, /*burst_cap=*/0, /*ema=*/0,
                               /*can_stage_blobs=*/false, swaps, high_demand);
        CHECK(swaps.empty());
    }

    // 2. Single-GPU Win11 must NOT apply WDDM shared-segment Host RAM clamp; multi-GPU does.
    {
        CHECK(!should_clamp_wddm_shared_segment(/*want_pin=*/true, /*n_stages=*/1u));
        CHECK(should_clamp_wddm_shared_segment(/*want_pin=*/true, /*n_stages=*/2u));
        CHECK(!should_clamp_wddm_shared_segment(/*want_pin=*/false, /*n_stages=*/2u));
    }

    // 3. Default max_chunk == 8192 and 256-token-step binary search avoids crude `/2` halving.
    {
        WorkerCliOptions cli_def{};
        RuntimeConfig rt_def{};
        CHECK(cli_def.max_chunk == 8192u);
        CHECK(rt_def.max_chunk == 8192);

        // Linear VRAM model where 6656 tokens fits in cap, 6912 does not (old `/2` dropped 8192 -> 4096!).
        const uint64_t cap = 6656ull * 1024ull;
        const int32_t fitted = fit_prefill_chunk_256(8192, cap, [](int32_t c) -> uint64_t {
            return static_cast<uint64_t>(c) * 1024ull;
        });
        CHECK(fitted == 6656);
        // Full request fits -> preserved exactly (including non-256 explicit requests).
        CHECK(fit_prefill_chunk_256(8192, 10000ull * 1024ull, [](int32_t c) -> uint64_t {
            return static_cast<uint64_t>(c) * 1024ull;
        }) == 8192);
        CHECK(fit_prefill_chunk_256(1000, 10000ull * 1024ull, [](int32_t c) -> uint64_t {
            return static_cast<uint64_t>(c) * 1024ull;
        }) == 1000);
        // Even 256 exceeds cap -> floor at 256.
        CHECK(fit_prefill_chunk_256(8192, 100ull, [](int32_t c) -> uint64_t {
            return static_cast<uint64_t>(c) * 1024ull;
        }) == 256);
    }

    // 4. Unbuffered scope accounting includes `vram_bytes + remote_bytes`.
    {
        const std::vector<uint64_t> layer_b(48, 2ull << 20); // 48 * 512 * 2 MiB = 48 GiB
        const uint64_t vram_b   = 12ull << 30;
        const uint64_t ram_b    = 20ull << 30;
        const uint64_t remote_b = 14ull << 30;
        const auto before_rem = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_b, 512, 0, 48, vram_b, ram_b);
        const auto after_rem = strata::core::detail::compute_unbuffered_scope_bytes(
            layer_b, 512, 0, 48, sum_off_disk_expert_bytes(vram_b, remote_b), ram_b);
        CHECK(before_rem.read_bytes == (16ull << 30));
        CHECK(after_rem.read_bytes == (2ull << 30)); // < 4 GiB -> keeps OS file cache / mmap!
        CHECK(sum_off_disk_expert_bytes(UINT64_MAX - 10ull, 100ull) == UINT64_MAX);
    }

    // 5. Single-pass chat prompt/suffix split produces bit-identical `prompt_ids` and
    //    `generation_suffix_ids` across ALL 6 chat templates (with thinking ON/OFF & BOS ON/OFF).
    {
        const std::vector<ChatMessage> msgs = {
            {"system", "You are helpful."},
            {"user", "Explain speculative decoding concisely."},
            {"assistant", "It drafts tokens and verifies them in parallel."},
            {"user", "Give a short example."},
        };
        struct TplCase {
            const char* name;
            std::vector<std::string> toks;
            std::string chat_tpl;
            int enable_thinking;
            bool add_bos;
            int32_t bos_id;
        };
        const std::string ds_user = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
        const std::string ds_asst = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
        const std::string ds_bos  = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
        const std::vector<TplCase> cases = {
            {"chatml_nothink", {"<|im_start|>", "<|im_end|>", "<think>", "</think>"}, "<think>", 0, false, -1},
            {"chatml_think",   {"<|im_start|>", "<|im_end|>", "<think>", "</think>"}, "<think>", 1, true, 1},
            {"gemma4_nothink", {"<|turn>", "<turn|>", "<bos>", "<|channel>", "<channel|>"}, "", 0, true, 2},
            {"gemma4_think",   {"<|turn>", "<turn|>", "<bos>", "<|channel>", "<channel|>"}, "", 1, true, 2},
            {"gemma23",        {"<start_of_turn>", "<end_of_turn>", "<bos>"}, "", -1, true, 2},
            {"glm",            {"[gMASK]", "<sop>", "<|user|>", "<|assistant|>"}, "", -1, false, -1},
            {"deepseek",       {ds_user, ds_asst, ds_bos}, "", -1, true, 3},
            {"fallback",       {}, "", -1, false, -1},
            {"fallback_bos",   {}, "", -1, true, 1},
        };
        for (const auto& tc : cases) {
            auto has_tok = [&](const std::string& t) {
                return std::find(tc.toks.begin(), tc.toks.end(), t) != tc.toks.end();
            };
            const std::string p_no_gen = format_chat_template(msgs, tc.enable_thinking, false, tc.chat_tpl, has_tok);
            const std::string p_full   = format_chat_template(msgs, tc.enable_thinking, true, tc.chat_tpl, has_tok);
            CHECK(!p_no_gen.empty());
            CHECK(p_full.size() > p_no_gen.size());
            CHECK(p_full.compare(0, p_no_gen.size(), p_no_gen) == 0);

            // Deterministic toy tokenizer honoring special-token boundaries + newline boundary
            auto toy_encode = [&](const std::string& s, size_t split_at, size_t* out_split) {
                if (out_split) *out_split = std::string::npos;
                std::vector<int32_t> out;
                size_t pos = 0;
                while (pos < s.size()) {
                    bool matched = false;
                    for (size_t si = 0; si < tc.toks.size(); ++si) {
                        const auto& sp = tc.toks[si];
                        if (!sp.empty() && s.compare(pos, sp.size(), sp) == 0) {
                            if (out_split && split_at == pos) *out_split = out.size();
                            const int32_t sp_id = (sp == "<bos>" || sp == ds_bos) ? tc.bos_id : static_cast<int32_t>(1000 + si);
                            out.push_back(sp_id);
                            pos += sp.size();
                            if (out_split && split_at == pos) *out_split = out.size();
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        out.push_back(static_cast<int32_t>(static_cast<unsigned char>(s[pos])) + 10);
                        ++pos;
                        if (out_split && split_at == pos && pos < s.size() && s[pos - 1] == '\n') {
                            *out_split = out.size();
                        }
                    }
                }
                return out;
            };

            // Reference: double tokenization + compute_generation_suffix_ids
            auto ref_ids = toy_encode(p_full, std::string::npos, nullptr);
            if (tc.add_bos && tc.bos_id >= 0 && (ref_ids.empty() || ref_ids.front() != tc.bos_id)) {
                ref_ids.insert(ref_ids.begin(), tc.bos_id);
            }
            auto ref_no_gen = toy_encode(p_no_gen, std::string::npos, nullptr);
            if (tc.add_bos && tc.bos_id >= 0 && (ref_no_gen.empty() || ref_no_gen.front() != tc.bos_id)) {
                ref_no_gen.insert(ref_no_gen.begin(), tc.bos_id);
            }
            const auto ref_suffix = compute_generation_suffix_ids(ref_no_gen, ref_ids, p_no_gen.empty());

            // Fast path: single-pass split + finalize_split_chat_prompt_and_suffix
            size_t split_idx = std::string::npos;
            auto fast_ids = toy_encode(p_full, p_no_gen.size(), &split_idx);
            std::vector<int32_t> fast_suffix;
            CHECK(split_idx != std::string::npos);
            CHECK(finalize_split_chat_prompt_and_suffix(
                fast_ids, split_idx, p_no_gen.empty(), tc.add_bos, tc.bos_id, fast_suffix));
            CHECK(fast_ids == ref_ids);
            CHECK(fast_suffix == ref_suffix);
            CHECK(!fast_suffix.empty());
        }
        // Invalid split cleanly returns false to trigger safe fallback.
        std::vector<int32_t> fb_ids = {10, 20, 30};
        std::vector<int32_t> fb_suf;
        CHECK(!finalize_split_chat_prompt_and_suffix(fb_ids, std::string::npos, false, true, 1, fb_suf));
    }
}

void test_async_adapt_lag_and_mid_coverage() {
    // 1. Mid-coverage [0.15, 0.65] on CUDA (mid_default_on=true) selects every=2, swaps=192, decay=0.92.
    {
        AdaptEnvInputs env{};
        const auto cfg = resolve_adapt_schedule(/*live_slots=*/7372, /*total_pairs=*/24576, env, /*mid_default_on=*/true);
        CHECK(cfg.mid_coverage_applied);
        CHECK(cfg.every == 2);
        CHECK(cfg.swaps == 192);
        CHECK_NEAR(cfg.decay, 0.92f, 1e-5);
        CHECK(cfg.lag == 1);
        CHECK(!cfg.evict_sync);
    }

    // 2. Explicit env overrides ALWAYS beat mid-coverage defaults.
    {
        AdaptEnvInputs env{};
        env.env_every = "5";
        env.env_swaps = "64";
        env.env_decay = "0.80";
        env.env_lag   = "2";
        const auto cfg = resolve_adapt_schedule(7372, 24576, env, /*mid_default_on=*/true);
        CHECK(cfg.mid_coverage_applied);
        CHECK(cfg.every == 5);
        CHECK(cfg.swaps == 64);
        CHECK_NEAR(cfg.decay, 0.80f, 1e-5);
        CHECK(cfg.lag == 2);
        CHECK(cfg.evict_sync);
    }

    // 3. STRATA_ADAPT_MID=0 suppresses mid-coverage; STRATA_ADAPT_MID=1 forces it when default_on=false.
    {
        AdaptEnvInputs env_off{};
        env_off.env_mid = "0";
        const auto c_off = resolve_adapt_schedule(7372, 24576, env_off, /*mid_default_on=*/true);
        CHECK(!c_off.mid_coverage_applied);
        CHECK(c_off.every == 4 && c_off.swaps == 48);
        CHECK_NEAR(c_off.decay, 0.85f, 1e-5);

        AdaptEnvInputs env_on{};
        env_on.env_mid = "1";
        const auto c_on = resolve_adapt_schedule(7372, 24576, env_on, /*mid_default_on=*/false);
        CHECK(c_on.mid_coverage_applied);
        CHECK(c_on.every == 2 && c_on.swaps == 192);
        CHECK_NEAR(c_on.decay, 0.92f, 1e-5);
    }

    // 4. Out-of-band coverage (<15%, >65%, 100% full) keeps base schedule.
    {
        AdaptEnvInputs env{};
        CHECK(!resolve_adapt_schedule(2000, 24576, env, true).mid_coverage_applied);   // 8.1%
        CHECK(!resolve_adapt_schedule(18000, 24576, env, true).mid_coverage_applied);  // 73.2%
        CHECK(!resolve_adapt_schedule(24576, 24576, env, true).mid_coverage_applied);  // 100%
    }

    // 5. STRATA_ADAPT_SYNC=1 clean A/B opt-out disables lag/nowait/evict_sync.
    {
        AdaptEnvInputs env{};
        env.env_lag = "2";
        env.env_nowait = "1";
        env.env_sync = "1";
        const auto cfg = resolve_adapt_schedule(7372, 24576, env, true);
        CHECK(cfg.sync_mode);
        CHECK(cfg.lag == 1);
        CHECK(!cfg.nowait);
        CHECK(!cfg.evict_sync);
    }

    // 6. STRATA_ADAPT_EVICT_SYNC=0 disables evict_sync even with lag=2.
    {
        AdaptEnvInputs env{};
        env.env_lag = "2";
        env.env_evict_sync = "0";
        const auto cfg = resolve_adapt_schedule(7372, 24576, env, true);
        CHECK(cfg.lag == 2);
        CHECK(!cfg.evict_sync);
    }

    // 7. Pending adapt lag state machine (lag=2, lag=1, nowait=1).
    {
        int32_t age = 0;
        CHECK(step_adapt_pending_state(/*has_pending=*/false, age, 2, false) == AdaptPendingAction::None);
        CHECK(age == 0);
        // lag=2: first window waits until next window; second window syncs & applies!
        CHECK(step_adapt_pending_state(true, age, 2, false) == AdaptPendingAction::WaitNextWindow);
        CHECK(age == 1);
        CHECK(step_adapt_pending_state(true, age, 2, false) == AdaptPendingAction::WaitAndApply);
        CHECK(age == 2);

        // lag=1: immediate WaitAndApply on the very next window.
        age = 0;
        CHECK(step_adapt_pending_state(true, age, 1, false) == AdaptPendingAction::WaitAndApply);
        CHECK(age == 1);

        // nowait=1: TryNonBlocking regardless of lag.
        age = 0;
        CHECK(step_adapt_pending_state(true, age, 2, true) == AdaptPendingAction::TryNonBlocking);
        CHECK(age == 0);
    }

    // 8. Residency patch packing (`pack_res_patch_pairs`).
    {
        const std::vector<int32_t> host_res = {-1, 42, -1, 7, -1};
        const std::vector<int32_t> dirty = {1, 3, 99, -2};
        int32_t pairs[8] = {};
        const int64_t n = pack_res_patch_pairs(dirty, host_res, pairs, 4);
        CHECK(n == 2);
        CHECK(pairs[0] == 1 && pairs[1] == 42);
        CHECK(pairs[2] == 3 && pairs[3] == 7);
        CHECK(pack_res_patch_pairs(dirty, host_res, nullptr, 4) == -1);
        CHECK(pack_res_patch_pairs(dirty, host_res, pairs, 2) == -1);
    }
}

void test_suffix_drafter_policy_and_snapshot_reset() {
    // 1. SuffixHistoryTracker incremental sync, turn/branch recovery, and reset.
    {
        SuffixHistoryTracker tr;
        tr.init(3, 4096);
        std::vector<int32_t> committed = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
        tr.on_prefill_committed(committed.data(), committed.size(), committed);
        CHECK(tr.drafter().history() == committed);
        CHECK(!tr.has_emitted_tail());

        // prefill_final commits last_tok=10 and emits sampled_tok=20
        committed.push_back(10);
        tr.on_prefill_final(/*last_tok=*/10, /*sampled_tok=*/20, /*eos=*/false, committed);
        CHECK(tr.has_emitted_tail() && tr.emitted_tail() == 20);
        CHECK(tr.drafter().size() == committed.size() + 1u);
        CHECK(tr.drafter().history().back() == 20);

        // Decode round commits window[0..1]={20, 30} and emits {30, 40} (bonus=40)
        committed.push_back(20);
        committed.push_back(30);
        tr.on_decode_verdict(/*window_tok0=*/20, std::vector<uint32_t>{30u, 40u}, false, 40, committed);
        CHECK(tr.has_emitted_tail() && tr.emitted_tail() == 40);
        CHECK(tr.drafter().size() == committed.size() + 1u);
        CHECK(tr.drafter().history().back() == 40);

        // Now history ends with [10, 20, 30, 40] which appeared in prompt -> proposes 50, 60, 70...
        int32_t sbuf[6] = {};
        const int k = tr.drafter().propose(6, sbuf);
        CHECK(k == 6);
        CHECK(sbuf[0] == 50 && sbuf[1] == 60 && sbuf[2] == 70 && sbuf[3] == 80 && sbuf[4] == 90 && sbuf[5] == 100);

        // Snapshot restore / prefix branch: sync_from_committed drops later tokens cleanly!
        std::vector<int32_t> snap = {10, 20, 30, 40, 50};
        tr.sync_from_committed(snap, /*mark_prompt_end=*/true);
        CHECK(!tr.has_emitted_tail());
        CHECK(tr.drafter().history() == snap);

        // Branch decode where caller sends a different token at window[0]=999 -> auto-rebuilds cleanly.
        snap.push_back(999);
        tr.on_decode_verdict(999, std::vector<uint32_t>{888u}, false, 888, snap);
        CHECK(tr.drafter().size() == snap.size() + 1u);
        CHECK(tr.drafter().history().back() == 888);

        tr.reset();
        CHECK(tr.drafter().size() == 0u);
        CHECK(!tr.has_emitted_tail());
    }

    // 2. DFlash2 vs SuffixDrafter: sbuf[0]==dd[0] guard + try_df2_deferred_lookup.
    {
        strata::spec::SuffixDrafter sfx(3, 64, 4096);
        const std::vector<int32_t> seq = {
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
            500, 501, 502,
            100, 101, 102, 103, 104
        };
        sfx.append(seq.data(), seq.size());
        strata::spec::PromptLookupSource lsrc(sfx);
        strata::spec::DraftPolicy policy(8);
        // Teach policy that T=2 costs 10ms, T=8 costs 14ms and suffix matches accept well.
        const double costs[8] = {8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 13.5, 14.0};
        policy.seed_costs(costs, 8, 10.0, 0);
        for (int i = 0; i < 6; ++i) {
            policy.observe(/*lookup=*/false, 3, 1, 0, 10.0);
            policy.observe(/*lookup=*/true, 8, 7, 5, 14.0);
        }

        SpecEnvInputs senv{};
        senv.env_suffix_draft = "3";
        senv.env_df2_skip_min = "4";
        const auto scfg = resolve_spec_decode_config(senv);
        const std::vector<int32_t> eos_ids = {9999};

        // 2a. Deferred DF2 fast path triggers when match (5) >= df2_skip_min (4) and policy picks lookup!
        const auto dfr = try_df2_deferred_lookup(
            /*anchor=*/104u, /*eff_room=*/8, /*df2_s_cap=*/8, /*n_vocab=*/10000, eos_ids, scfg, sfx, policy);
        CHECK(dfr.take_lookup);
        CHECK(dfr.sfx_match >= 4);
        CHECK(dfr.window_tokens.size() >= 4u);
        CHECK(dfr.window_tokens[0] == 104u && dfr.window_tokens[1] == 105u && dfr.window_tokens[2] == 106u);

        // 2b. When DFlash2 disagrees on token 0 (dd[0]=777 != sbuf[0]=105), DFlash2 vetoes suffix!
        const int32_t df2_disagree[7] = {777, 778, 779, 780, 781, 782, 783};
        const float   df2_probs[7]    = {0.95f, 0.90f, 0.50f, 0.50f, 0.50f, 0.50f, 0.50f};
        NextWindowInputs nwi{};
        nwi.anchor     = 104u;
        nwi.eff_room   = 8;
        nwi.s_mtp_cap  = 8;
        nwi.n_vocab    = 10000;
        nwi.use_mtp    = false;
        nwi.draft_on   = true;
        nwi.df2_active = true;
        nwi.draft_conf = 0.70;
        nwi.drafts     = df2_disagree;
        nwi.dprob      = df2_probs;
        nwi.n_drafts   = 7;
        nwi.eos_ids    = &eos_ids;
        const auto sel_veto = select_next_spec_window(nwi, scfg, &sfx, &lsrc, policy);
        CHECK(!sel_veto.from_sfx);
        CHECK((sel_veto.window_tokens == std::vector<uint32_t>{104u, 777u, 778u}));

        // 2c. When DFlash2 agrees on token 0 (dd[0]=105 == sbuf[0]=105), suffix wins with wider window!
        const int32_t df2_agree[7] = {105, 778, 779, 780, 781, 782, 783};
        nwi.drafts = df2_agree;
        const auto sel_sfx = select_next_spec_window(nwi, scfg, &sfx, &lsrc, policy);
        CHECK(sel_sfx.from_sfx);
        CHECK(sel_sfx.window_tokens.size() > 3u);
        CHECK(sel_sfx.window_tokens[1] == 105u && sel_sfx.window_tokens[2] == 106u && sel_sfx.window_tokens[3] == 107u);
    }

    // 3. MTP t=0.7 (mtp_prob=true) + STRATA_SPEC_COST=1 + lookup_chain + spec_q gating.
    {
        strata::spec::SuffixDrafter sfx(3, 64, 4096);
        // Pattern: [10, 11, 12, 13, 14, 15, 16, 17, 18] earlier; current tail ends with [10, 11]
        // and MTP drafts [12, 13] -> lookup_chain continues [14, 15, 16]!
        const std::vector<int32_t> seq = {10, 11, 12, 13, 14, 15, 16, 17, 18, 900, 901, 10, 11};
        sfx.append(seq.data(), seq.size());
        strata::spec::PromptLookupSource lsrc(sfx);
        strata::spec::DraftPolicy policy(8);
        policy.set_robust(true);
        apply_spec_cost_table("10.0,11.0,12.0,13.0,14.0,15.0,16.0,17.0", policy);
        CHECK_NEAR(policy.cost_ms(1), 10.0, 1e-3);
        CHECK_NEAR(policy.cost_ms(4), 13.0, 1e-3);

        SpecEnvInputs senv{};
        senv.env_suffix_draft = "3";
        senv.env_spec_cost = "1";
        senv.env_lookup_chain = "4";
        senv.env_lookup_chain_min = "3";
        senv.env_lookup_chain_fixed = true;
        const auto scfg = resolve_spec_decode_config(senv);

        const int32_t mtp_dd[4] = {12, 13, 99, 98};
        const float   mtp_pp[4] = {0.95f, 0.90f, 0.10f, 0.05f};
        const std::vector<int32_t> eos_ids = {9999};
        NextWindowInputs nwi{};
        nwi.anchor     = 11u;
        nwi.eff_room   = 8;
        nwi.s_mtp_cap  = 5;
        nwi.n_vocab    = 10000;
        nwi.use_mtp    = true;
        nwi.draft_on   = true;
        nwi.df2_active = false;
        nwi.mtp_prob   = true;
        nwi.chain_rows = 3; // cost rule kept 2 MTP drafts -> T_base = 3 ([11, 12, 13])
        nwi.drafts     = mtp_dd;
        nwi.dprob      = mtp_pp;
        nwi.n_drafts   = 4;
        nwi.eos_ids    = &eos_ids;

        // Tail [10, 11] has length 2 < suffix_draft(3), so suffix does not fire; MTP takes [11, 12, 13]
        // and lookup_chain sees [10, 11] + pending [12, 13] -> match 4 >= 3 -> appends [14, 15, 16, 17]!
        const auto sel_chain = select_next_spec_window(nwi, scfg, &sfx, &lsrc, policy);
        CHECK(!sel_chain.from_sfx);
        CHECK(sel_chain.T_base == 3);
        CHECK(sel_chain.chain_n == 4);
        CHECK((sel_chain.window_tokens == std::vector<uint32_t>{11u, 12u, 13u, 14u, 15u, 16u, 17u}));
        // spec_q MUST cover ONLY the 2 genuine MTP drafts, NEVER the 4 lookup_chain tail tokens!
        CHECK(sel_chain.allow_mtp_spec_q);
        CHECK(sel_chain.mtp_q_count == 2);

        // Now feed [12] so suffix has a 3-token match [10, 11, 12] -> probabilistic suffix wins without
        // requiring sbuf[0]==dd[0], and MUST disable spec_q (`allow_mtp_spec_q == false`)!
        sfx.append(12);
        for (int i = 0; i < 6; ++i) {
            policy.observe(false, 5, 1, 0, 14.0);
            policy.observe(true, 6, 5, 3, 15.0);
        }
        const int32_t mtp_other[4] = {888, 889, 890, 891};
        nwi.anchor = 12u;
        nwi.drafts = mtp_other;
        const auto sel_prob_sfx = select_next_spec_window(nwi, scfg, &sfx, &lsrc, policy);
        CHECK(sel_prob_sfx.from_sfx);
        CHECK(!sel_prob_sfx.allow_mtp_spec_q);
        CHECK(sel_prob_sfx.mtp_q_count == 0);
        CHECK(sel_prob_sfx.window_tokens.size() >= 3u && sel_prob_sfx.window_tokens[1] == 13u);
    }
}

void test_verify_oom_win_cap_fallback() {
    CHECK(is_verify_oom_error("Verifier: graph capture failed: out of memory"));
    CHECK(is_verify_oom_error("cudaErrorMemoryAllocation during capture"));
    CHECK(!is_verify_oom_error("invalid argument"));

    CHECK(should_retry_verify_oom(8, /*dispatch_failed=*/false, "out of memory"));
    CHECK(should_retry_verify_oom(2, /*dispatch_failed=*/false, "out of memory"));
    CHECK(!should_retry_verify_oom(1, /*dispatch_failed=*/false, "out of memory"));
    CHECK(!should_retry_verify_oom(8, /*dispatch_failed=*/true, "out of memory"));
    CHECK(!should_retry_verify_oom(8, /*dispatch_failed=*/false, "device error"));

    int32_t win_cap = 8;
    win_cap = shrink_verify_oom_cap(8, win_cap);
    CHECK(win_cap == 7);
    win_cap = shrink_verify_oom_cap(7, win_cap);
    CHECK(win_cap == 6);
    // Repeated failure on a narrower width further shrinks; never widens.
    CHECK(shrink_verify_oom_cap(8, win_cap) == 6);
    CHECK(shrink_verify_oom_cap(1, 1) == 1);

    // Disabling failed widths in DraftPolicy keeps policy.choose <= win_cap.
    strata::spec::DraftPolicy policy(8);
    policy.disable(8);
    policy.disable(7);
    CHECK(!policy.allowed(8) && !policy.allowed(7) && policy.allowed(6));
    CHECK(policy.fit(8) == 6);
    const auto pk = policy.choose(/*t_mtp=*/2, /*lookup_k=*/7, /*match=*/12);
    CHECK(pk.t <= 6);
}

void test_pp_runtime_perf_helpers() {
    // 1. Post-bind late_alloc_b avoids double-counting already-bound MTP/DFlash2 VRAM.
    CHECK(compute_post_bind_late_alloc_bytes(/*is_last=*/false, /*has_df2=*/false, 1u) == (256ll << 20));
    CHECK(compute_post_bind_late_alloc_bytes(/*is_last=*/true,  /*has_df2=*/false, 1u) == (256ll << 20));
    CHECK(compute_post_bind_late_alloc_bytes(/*is_last=*/true,  /*has_df2=*/true,  1u) == (256ll << 20));
    CHECK(compute_post_bind_late_alloc_bytes(/*is_last=*/true,  /*has_df2=*/true,  2u) == ((256ll + 128ll) << 20));
    CHECK(compute_post_bind_late_alloc_bytes(/*is_last=*/false, /*has_df2=*/true,  2u) == (256ll << 20));

    // 2. Verifier::set_pcie_balance is opt-in (STRATA_PCIE_BALANCE=1), single-GPU, no explicit STRATA_PCIE_FRAC.
    CHECK(!should_enable_pcie_balance(1u, 90, "", ""));
    CHECK(!should_enable_pcie_balance(1u, 90, "0", ""));
    CHECK( should_enable_pcie_balance(1u, 90, "1", ""));
    CHECK(!should_enable_pcie_balance(1u, 90, "1", "0.35"));
    CHECK(!should_enable_pcie_balance(1u,  0, "1", ""));
    CHECK(!should_enable_pcie_balance(2u, 90, "1", ""));

    // 3. Deferred d_res patch skips full upload when evict_sync + mapped pairs + within cap.
    CHECK( can_defer_d_res_patch(/*evict_sync=*/true,  /*has_res_pairs=*/true,  128u, 16384u));
    CHECK( can_defer_d_res_patch(/*evict_sync=*/true,  /*has_res_pairs=*/true, 16384u, 16384u));
    CHECK(!can_defer_d_res_patch(/*evict_sync=*/true,  /*has_res_pairs=*/true, 16385u, 16384u));
    CHECK(!can_defer_d_res_patch(/*evict_sync=*/true,  /*has_res_pairs=*/false,   8u, 16384u));
    CHECK(!can_defer_d_res_patch(/*evict_sync=*/false, /*has_res_pairs=*/true,    8u, 16384u));

    // 4. End-to-end PP Tail round_ms selection for DraftPolicy.
    CHECK_NEAR(select_policy_round_ms(/*is_pp_tail=*/false, false, 14.5, 40.0), 14.5, 1e-9);
    CHECK_NEAR(select_policy_round_ms(/*is_pp_tail=*/false, true,  14.5, 40.0), 14.5, 1e-9);
    CHECK_NEAR(select_policy_round_ms(/*is_pp_tail=*/true,  false, 12.0, -1.0),  0.0, 1e-9);
    CHECK_NEAR(select_policy_round_ms(/*is_pp_tail=*/true,  true,  12.0, 38.5), 38.5, 1e-9);
    CHECK_NEAR(select_policy_round_ms(/*is_pp_tail=*/true,  true,  12.0, 5000.0), 5000.0, 1e-9);
    CHECK_NEAR(select_policy_round_ms(/*is_pp_tail=*/true,  true,  12.0, 5000.1), 0.0, 1e-9);
    CHECK_NEAR(select_policy_round_ms(/*is_pp_tail=*/true,  true,  12.0, 0.0), 0.0, 1e-9);

    // Verify DraftPolicy ignores 0.0 round_ms for cost while recording genuine PP inter-step ms.
    strata::spec::DraftPolicy policy(8);
    policy.set_robust(true);
    policy.observe(/*lookup=*/false, /*t=*/4, /*accepted=*/2, /*match=*/0, 0.0);
    policy.observe(/*lookup=*/false, /*t=*/4, /*accepted=*/2, /*match=*/0, 42.0);
    CHECK_NEAR(policy.cost_ms(4), 42.0, 1e-3);
}

void test_non_final_tap_bounds_and_export_buffers() {
    std::string err;

    // 1. Standard output mode bounds: cap_l == tl in [first_layer, end_layer) and tl < total_layers - 1.
    CHECK( validate_owned_tap_layers({5u, 15u}, 0, 24, 48, /*block_input=*/false, err));
    CHECK( validate_owned_tap_layers({0u, 23u}, 0, 24, 48, /*block_input=*/false, err));
    CHECK(!validate_owned_tap_layers({24u},     0, 24, 48, /*block_input=*/false, err));
    CHECK( validate_owned_tap_layers({24u, 35u, 45u}, 24, 48, 48, /*block_input=*/false, err));
    CHECK(!validate_owned_tap_layers({23u},     24, 48, 48, /*block_input=*/false, err));
    CHECK(!validate_owned_tap_layers({47u},     24, 48, 48, /*block_input=*/false, err));
    CHECK(!validate_owned_tap_layers({5u, 5u},  0, 24, 48, /*block_input=*/false, err));

    // 2. Block-input mode bounds (e.g. q4_lite): cap_l == tl + 1 in [first_layer, end_layer).
    // Stage [0..24) owns tl=19 (cap_l=20) and tl=22 (cap_l=23), NOT tl=23 (cap_l=24).
    CHECK( validate_owned_tap_layers({19u},      0, 24, 40, /*block_input=*/true, err));
    CHECK( validate_owned_tap_layers({19u, 22u}, 0, 24, 40, /*block_input=*/true, err));
    CHECK(!validate_owned_tap_layers({19u, 23u}, 0, 24, 40, /*block_input=*/true, err));
    // Stage [24..40) owns tl=23 (cap_l=24) through tl=38 (cap_l=39), NOT tl=22 (cap_l=23) or tl=39.
    CHECK( validate_owned_tap_layers({23u, 27u, 31u, 35u}, 24, 40, 40, /*block_input=*/true, err));
    CHECK(!validate_owned_tap_layers({22u, 27u}, 24, 40, 40, /*block_input=*/true, err));
    CHECK(!validate_owned_tap_layers({39u},      24, 40, 40, /*block_input=*/true, err));
    // Boundary split at layer 20 for q4_lite tap 19: cap_l=20 belongs to [20..40), not [0..20).
    CHECK(!validate_owned_tap_layers({19u}, 0, 20, 40, /*block_input=*/true, err));
    CHECK( validate_owned_tap_layers({19u}, 20, 40, 40, /*block_input=*/true, err));

    // 3. Tap capture style resolution for non-final subsets.
    CHECK( resolve_df2_block_input("auto", "q4_lite", {19, 23}));
    CHECK(!resolve_df2_block_input("auto", "flash_next", {5, 15}));
    CHECK( resolve_df2_block_input("block-input", "flash_next", {5, 15}));
    CHECK(!resolve_df2_block_input("output", "q4_lite", {19, 23, 27, 31, 35}));

    // 4. Non-final tap storage preparation and multi-chunk / multi-stage deinterleaving.
    constexpr uint32_t kTaps = 3;
    constexpr uint32_t kTotalRows = 5;
    constexpr uint32_t kWidth = 4;
    std::vector<std::vector<float>> storage;
    prepare_export_tap_storage(kTaps, kTotalRows, kWidth, storage);
    CHECK(storage.size() == kTaps);
    for (uint32_t k = 0; k < kTaps; ++k) {
        CHECK(storage[k].size() == static_cast<size_t>(kTotalRows) * kWidth);
    }

    auto make_val = [](uint32_t row, uint32_t tap, uint32_t dim) {
        return static_cast<float>(row * 100u + tap * 10u + dim);
    };

    // Sub-stage 0 produces slot 0 (nt=1) across 2 chunks: rows [0..3) and [3..5).
    std::vector<float> s0_c0(3u * 1u * kWidth);
    for (uint32_t r = 0; r < 3u; ++r) {
        for (uint32_t d = 0; d < kWidth; ++d) s0_c0[r * kWidth + d] = make_val(r, 0u, d);
    }
    std::vector<float> s0_c1(2u * 1u * kWidth);
    for (uint32_t r = 0; r < 2u; ++r) {
        for (uint32_t d = 0; d < kWidth; ++d) s0_c1[r * kWidth + d] = make_val(3u + r, 0u, d);
    }
    CHECK(deinterleave_taps_to_layers(s0_c0.data(), 3u, 1u, kWidth, 0u, 0u, kTotalRows, storage, err));
    CHECK(deinterleave_taps_to_layers(s0_c1.data(), 2u, 1u, kWidth, 0u, 3u, kTotalRows, storage, err));

    // Sub-stage 1 produces slots [1..3) (nt=2) in one 5-row batch.
    std::vector<float> s1_all(kTotalRows * 2u * kWidth);
    for (uint32_t r = 0; r < kTotalRows; ++r) {
        for (uint32_t j = 0; j < 2u; ++j) {
            for (uint32_t d = 0; d < kWidth; ++d) {
                s1_all[(r * 2u + j) * kWidth + d] = make_val(r, 1u + j, d);
            }
        }
    }
    CHECK(deinterleave_taps_to_layers(s1_all.data(), kTotalRows, 2u, kWidth, 1u, 0u, kTotalRows, storage, err));

    // Verify every (tap, row, dim) in contiguous per-layer layout.
    for (uint32_t t = 0; t < kTaps; ++t) {
        for (uint32_t r = 0; r < kTotalRows; ++r) {
            for (uint32_t d = 0; d < kWidth; ++d) {
                CHECK_NEAR(storage[t][r * kWidth + d], make_val(r, t, d), 1e-6);
            }
        }
    }

    // Verify persistent buffer reuse preserves capacity when shrinking to decode window (1 row).
    const size_t cap0 = storage[0].capacity();
    prepare_export_tap_storage(kTaps, 1u, kWidth, storage);
    CHECK(storage[0].size() == kWidth);
    CHECK(storage[0].capacity() >= cap0);

    // Reject out-of-bounds slot, row overflow, null src, and underflow.
    CHECK(!deinterleave_taps_to_layers(s1_all.data(), 1u, 2u, kWidth, 2u, 0u, 1u, storage, err));
    CHECK(!deinterleave_taps_to_layers(s0_c0.data(), 2u, 1u, kWidth, 0u, 0u, 1u, storage, err));
    CHECK(!deinterleave_taps_to_layers(nullptr, 1u, 1u, kWidth, 0u, 0u, 1u, storage, err));
    CHECK(!deinterleave_taps_to_layers(s0_c0.data(), 1u, 1u, kWidth, 0u, 0u, 4u, storage, err));
}

void test_kv_format_resident_and_elastic_grow() {
    std::string err;

    // 1. KV format resolution (int8 / fp16 / fp8 / k8v4 / q4 / q4_0 + STRATA_KV_ROT).
    {
        KvFormatSpec s{};
        CHECK(resolve_kv_format_spec("", /*fp8=*/false, "", s, err));
        CHECK(s.canonical_name == "int8" && s.use_int8 && !s.use_fp8 && !s.use_q4 && !s.use_hybrid && !s.use_int8_rotate);

        CHECK(resolve_kv_format_spec("q8_0", /*fp8=*/false, "1", s, err));
        CHECK(s.canonical_name == "int8" && s.use_int8 && s.use_int8_rotate);

        CHECK(resolve_kv_format_spec("fp16", /*fp8=*/false, "0", s, err));
        CHECK(s.canonical_name == "fp16" && !s.use_int8 && !s.use_q4 && !s.use_hybrid && !s.use_int8_rotate);

        CHECK(resolve_kv_format_spec("k8v4", /*fp8=*/false, "", s, err));
        CHECK(s.canonical_name == "k8v4" && !s.use_int8 && !s.use_q4 && s.use_hybrid);

        CHECK(resolve_kv_format_spec("q4", /*fp8=*/false, "", s, err));
        CHECK(s.canonical_name == "q4_0" && !s.use_int8 && s.use_q4 && !s.use_hybrid);

        CHECK(resolve_kv_format_spec("Q4_0", /*fp8=*/false, "", s, err));
        CHECK(s.canonical_name == "q4_0" && !s.use_int8 && s.use_q4 && !s.use_hybrid);

        CHECK(resolve_kv_format_spec("fp8", /*fp8=*/true, "", s, err));
        CHECK(s.canonical_name == "fp8" && s.use_int8 && s.use_fp8 && !s.use_q4 && !s.use_hybrid);

        CHECK(!resolve_kv_format_spec("fp8", /*fp8=*/false, "", s, err));
        CHECK(!resolve_kv_format_spec("invalid_kv", /*fp8=*/true, "", s, err));
    }

    // 2. CLI parsing for --kv k8v4 / q4 / q4_0 and --kv-resident.
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--kv", "k8v4", "--kv-resident", "20480",
        };
        WorkerCliOptions opt;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.kv_cache == "k8v4");
        CHECK(opt.kv_resident == 20480);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--kv", "q4", "--", "--kv-resident", "32768",
        };
        WorkerCliOptions opt;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.kv_cache == "q4");
        CHECK(opt.kv_resident == 32768);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--kv-resident", "-10",
        };
        WorkerCliOptions opt;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }

    // 3. Elastic KV (`STRATA_KV_GROW`) resolution & mutual exclusion with `--kv-resident`.
    {
        KvGrowEnvInputs env{};
        const KvGrowConfig off = resolve_kv_grow_config(env, /*kv_resident=*/0, /*cli=*/false, 1u, /*vmm=*/true);
        CHECK(!off.requested && !off.enabled && off.init_cells == 16384 && off.step_cells == 8192 && off.floor_slots == 128);

        env.env_grow  = "1";
        env.env_init  = "24576";
        env.env_step  = "4096";
        env.env_floor = "256";
        const KvGrowConfig on = resolve_kv_grow_config(env, /*kv_resident=*/0, /*cli=*/false, 1u, /*vmm=*/true);
        CHECK(on.requested && on.enabled);
        CHECK(on.init_cells == 24576 && on.step_cells == 4096 && on.floor_slots == 256 && on.floor_explicit);

        // Mutual exclusion with --kv-resident > 0 (matching upstream generate.cpp:8397).
        const KvGrowConfig excl = resolve_kv_grow_config(env, /*kv_resident=*/20480, /*cli=*/true, 1u, /*vmm=*/true);
        CHECK(excl.requested && !excl.enabled);
        CHECK(excl.disable_reason.find("kv-resident") != std::string::npos);

        // Multi-GPU and missing VMM both disable elastic KV cleanly.
        const KvGrowConfig mgpu = resolve_kv_grow_config(env, /*kv_resident=*/0, /*cli=*/false, 2u, /*vmm=*/true);
        CHECK(mgpu.requested && !mgpu.enabled);
        const KvGrowConfig novmm = resolve_kv_grow_config(env, /*kv_resident=*/0, /*cli=*/false, 1u, /*vmm=*/false);
        CHECK(novmm.requested && !novmm.enabled);

        // STRATA_KV_GROW=0 explicitly overrides CLI --kv-grow (matching generate.cpp:8396).
        env.env_grow = "0";
        const KvGrowConfig env_off = resolve_kv_grow_config(env, /*kv_resident=*/0, /*cli=*/true, 1u, /*vmm=*/true);
        CHECK(!env_off.requested && !env_off.enabled);
    }

    // 4. Upstream kv_grow_rules helpers used by StrataStageRuntime.
    {
        const auto s_cache = strata::core::kv_grow_start(true, true, true, true, 512, 128);
        CHECK(s_cache.on && s_cache.from_cache);
        const auto s_fresh = strata::core::kv_grow_start(true, true, true, true, 128, 128);
        CHECK(s_fresh.on && !s_fresh.from_cache);
        CHECK(strata::core::kv_grow_target(16385, 8192, 65536) == 24576);
        CHECK(strata::core::kv_grow_target(65000, 8192, 65536) == 65536);
    }
}

void test_head_output_helpers() {
    std::string err;

    // 1. Layer range validation for --head-output & --role stage final-layer suppression.
    CHECK( validate_head_output_layer_range(false, 8, 48, 48, err));
    CHECK( validate_head_output_layer_range(true,  0, 16, 48, err));
    CHECK(!validate_head_output_layer_range(true,  8, 48, 48, err));
    CHECK(err.find("first_layer") != std::string::npos);
    err.clear();
    CHECK(!validate_head_output_layer_range(true,  0, 48, 48, err));
    CHECK(err.find("end_layer") != std::string::npos);

    // Stage N-1 running with --role stage (`suppress_output_head=true`) on [20..48)/48:
    // must NOT be `is_last`, must NOT advertise output/step/draft caps, must adjust Verifier
    // geometry `n_layers = real + 1` so Verifier writes `hand_out_` instead of running `lm_head`,
    // and must validate exported remote taps [25, 35, 45] (and block-input [23, 27, 31, 35] on 40L).
    {
        CHECK( resolve_stage_is_last(48, 48, /*suppress_output_head=*/false));
        CHECK(!resolve_stage_is_last(48, 48, /*suppress_output_head=*/true));
        CHECK(!resolve_stage_is_last(20, 48, /*suppress_output_head=*/false));
        CHECK(!resolve_stage_is_last(20, 48, /*suppress_output_head=*/true));

        const uint64_t stage_end_caps = compute_stage_capabilities(
            /*is_first=*/false, /*is_final=*/resolve_stage_is_last(48, 48, true),
            /*has_native_drafter=*/false, /*has_tokenizer=*/true, /*head_output=*/false);
        CHECK((stage_end_caps & kCapStageOutputStep) == 0);
        CHECK((stage_end_caps & kCapOutputHead) == 0);
        CHECK((stage_end_caps & kCapNativeDraft) == 0);
        CHECK((stage_end_caps & kCapNoHiddenOut) != 0);
        CHECK((stage_end_caps & kCapVirtualSlice) != 0);

        CHECK(verifier_n_layers_for_stage(48, 48, /*is_last=*/false) == 49);
        CHECK(verifier_n_layers_for_stage(48, 48, /*is_last=*/true) == 48);
        CHECK(verifier_n_layers_for_stage(48, 20, /*is_last=*/false) == 48);
        CHECK(verifier_n_layers_for_stage(40, 40, /*is_last=*/false) == 41);

        std::string tap_err;
        CHECK(validate_owned_tap_layers({25, 35, 45}, 20, 48, 48, /*block_input=*/false, tap_err));
        CHECK(validate_owned_tap_layers({23, 27, 31, 35}, 22, 40, 40, /*block_input=*/true, tap_err));
    }

    // 2. Step classification (Case 1 DrafterFeed, Case 2 PrefillFinal, Case 3 DecodeVerify).
    CHECK(classify_head_output_step(false, true)  == HeadOutputStepKind::DrafterFeed);
    CHECK(classify_head_output_step(true,  false) == HeadOutputStepKind::PrefillFinal);
    CHECK(classify_head_output_step(true,  true)  == HeadOutputStepKind::PrefillFinal);
    CHECK(classify_head_output_step(false, false) == HeadOutputStepKind::DecodeVerify);

    // 3. Hidden-state slicing for TAIL_REDUCE / NO_HIDDEN_OUT / full rows.
    constexpr size_t kRowW = 16; // hc=4 * n_embd=4
    std::vector<float> h_buf(5 * kRowW, 0.0f);
    for (size_t i = 0; i < h_buf.size(); ++i) h_buf[i] = static_cast<float>(i);

    {
        // PrefillFinal with TAIL_REDUCE: 1-row final hidden only.
        HeadOutputHiddenSlice s{};
        CHECK(resolve_head_output_hidden_slice(
            HeadOutputStepKind::PrefillFinal, /*tail_reduce=*/true, /*n_tokens=*/5,
            h_buf.data(), kRowW, s, err));
        CHECK(s.head_rows == h_buf.data());
        CHECK(s.n_head_rows == 1u);
        CHECK(s.mtp_rows == h_buf.data());
        CHECK(s.n_mtp_rows == 1u);
    }
    {
        // PrefillFinal without TAIL_REDUCE: full n_tokens rows, head consumes last row, MTP gets all rows.
        HeadOutputHiddenSlice s{};
        CHECK(resolve_head_output_hidden_slice(
            HeadOutputStepKind::PrefillFinal, /*tail_reduce=*/false, /*n_tokens=*/5,
            h_buf.data(), kRowW, s, err));
        CHECK(s.head_rows == h_buf.data() + 4 * kRowW);
        CHECK(s.n_head_rows == 1u);
        CHECK(s.mtp_rows == h_buf.data());
        CHECK(s.n_mtp_rows == 5u);
    }
    {
        // DrafterFeed with nullptr hidden_in (DFlash2-only prefill feed via remote_taps).
        HeadOutputHiddenSlice s{};
        CHECK(resolve_head_output_hidden_slice(
            HeadOutputStepKind::DrafterFeed, /*tail_reduce=*/false, /*n_tokens=*/4,
            nullptr, kRowW, s, err));
        CHECK(s.head_rows == nullptr && s.n_head_rows == 0u);
        CHECK(s.mtp_rows == nullptr && s.n_mtp_rows == 0u);
    }
    {
        // DrafterFeed with non-null hidden_in (MTP prefill feed).
        HeadOutputHiddenSlice s{};
        CHECK(resolve_head_output_hidden_slice(
            HeadOutputStepKind::DrafterFeed, /*tail_reduce=*/false, /*n_tokens=*/4,
            h_buf.data(), kRowW, s, err));
        CHECK(s.head_rows == nullptr && s.n_head_rows == 0u);
        CHECK(s.mtp_rows == h_buf.data() && s.n_mtp_rows == 4u);
    }
    {
        // DecodeVerify: full n_tokens rows, rejects tail_reduce and null hidden_in.
        HeadOutputHiddenSlice s{};
        CHECK(resolve_head_output_hidden_slice(
            HeadOutputStepKind::DecodeVerify, /*tail_reduce=*/false, /*n_tokens=*/5,
            h_buf.data(), kRowW, s, err));
        CHECK(s.head_rows == h_buf.data() && s.n_head_rows == 5u);
        CHECK(s.mtp_rows == h_buf.data() && s.n_mtp_rows == 5u);

        CHECK(!resolve_head_output_hidden_slice(
            HeadOutputStepKind::DecodeVerify, /*tail_reduce=*/true, /*n_tokens=*/5,
            h_buf.data(), kRowW, s, err));
        CHECK(!resolve_head_output_hidden_slice(
            HeadOutputStepKind::DecodeVerify, /*tail_reduce=*/false, /*n_tokens=*/5,
            nullptr, kRowW, s, err));
        CHECK(!resolve_head_output_hidden_slice(
            HeadOutputStepKind::PrefillFinal, /*tail_reduce=*/false, /*n_tokens=*/5,
            nullptr, kRowW, s, err));
    }

    // 4. TapStitchPlan for HeadOutput Stage 0 [0..16) / 48: local low layers + remote upper layers.
    {
        const std::vector<int> all_taps = {5, 15, 25, 35, 45};
        const auto p = build_tap_stitch_plan(all_taps, /*first_layer=*/0, /*end_layer=*/16, /*n_layers=*/48);
        CHECK(!p.all_local());
        CHECK((p.local_slots == std::vector<int32_t>{0, 1}));
        CHECK((p.remote_slots == std::vector<int32_t>{2, 3, 4}));
        CHECK((p.owned_layers == std::vector<uint32_t>{5, 15}));

        // Stitch 2 rows combining local slots {5,15} + remote slots {25,35,45}.
        constexpr uint32_t W = 4;
        constexpr uint32_t ROWS = 2;
        std::vector<float> local_buf(ROWS * 2 * W, 0.0f);
        for (uint32_t r = 0; r < ROWS; ++r) {
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t lid = p.owned_layers[j];
                for (uint32_t d = 0; d < W; ++d) {
                    local_buf[(r * 2 + j) * W + d] = static_cast<float>(r * 1000 + lid * 10 + d);
                }
            }
        }
        std::vector<float> r25(ROWS * W), r35(ROWS * W), r45(ROWS * W);
        for (uint32_t r = 0; r < ROWS; ++r) {
            for (uint32_t d = 0; d < W; ++d) {
                r25[r * W + d] = static_cast<float>(r * 1000 + 25 * 10 + d);
                r35[r * W + d] = static_cast<float>(r * 1000 + 35 * 10 + d);
                r45[r * W + d] = static_cast<float>(r * 1000 + 45 * 10 + d);
            }
        }
        RemoteTapSlice rems[3] = {
            {25, W, ROWS, r25.data()},
            {35, W, ROWS, r35.data()},
            {45, W, ROWS, r45.data()},
        };
        std::vector<float> out(ROWS * 5 * W, -1.0f);
        CHECK(stitch_taps_host(p, W, ROWS, local_buf.data(), 0, rems, 3, 0, out.data(), err));
        for (uint32_t r = 0; r < ROWS; ++r) {
            for (uint32_t s = 0; s < 5; ++s) {
                const uint32_t lid = static_cast<uint32_t>(all_taps[s]);
                for (uint32_t d = 0; d < W; ++d) {
                    CHECK_NEAR(out[(r * 5 + s) * W + d], static_cast<float>(r * 1000 + lid * 10 + d), 1e-6);
                }
            }
        }

        // Block-input taps [19,23,27,31,35] on Stage 0 [0..16): all 5 remote, 0 local.
        const auto p_q4 = build_tap_stitch_plan({19, 23, 27, 31, 35}, 0, 16, 40, /*block_input=*/true);
        CHECK(!p_q4.all_local());
        CHECK(p_q4.local_slots.empty());
        CHECK(p_q4.remote_slots.size() == 5u);
    }

    // 5. HeadOutput late-allocation headroom.
    {
        const int64_t tail_res = compute_post_bind_late_alloc_bytes(
            /*owns_output=*/true, /*has_df2=*/true, /*n_stages=*/1u, /*head_output=*/false);
        const int64_t ho_res = compute_post_bind_late_alloc_bytes(
            /*owns_output=*/true, /*has_df2=*/true, /*n_stages=*/1u, /*head_output=*/true);
        CHECK(ho_res == tail_res + (64ll << 20));
    }

    // 6. SuffixHistoryTracker::on_prefill_final fast path when HeadOutput already committed prompt tokens.
    {
        SuffixHistoryTracker tr;
        tr.init(/*min_match=*/4, /*capacity_tokens=*/4096);
        std::vector<int32_t> committed = {10, 20, 30};
        tr.on_prefill_committed(committed.data(), committed.size(), committed);
        CHECK(tr.drafter().size() == 3u);
        tr.on_prefill_final(/*last_prompt_tok=*/30, /*sampled_tok=*/40, /*eos=*/false, committed);
        CHECK(tr.drafter().size() == 4u);
        CHECK(tr.has_emitted_tail());
        CHECK(tr.emitted_tail() == 40);
    }
}

void test_ho_pf_local_tap_fifo_queue() {
    // 1. Overlapped prefill FIFO ordering (c0 pushed, c1 pushed, c0 popped, c2 pushed, c1 popped, c2 popped)
    //    and zero-churn buffer pool reuse after the first 2 chunks.
    {
        HoPfLocalTapQueue<uintptr_t> q(/*pool_cap=*/4);
        uintptr_t next_handle = 0x1000u;
        int alloc_calls = 0;
        int free_calls = 0;
        std::vector<uintptr_t> freed;
        auto alloc_fn = [&](uint32_t /*rows*/, uintptr_t& out_ptr, std::string& /*err*/) -> bool {
            ++alloc_calls;
            out_ptr = next_handle;
            next_handle += 0x100u;
            return true;
        };
        auto free_fn = [&](uintptr_t p) {
            ++free_calls;
            freed.push_back(p);
        };

        std::string err;
        HoPfLocalTapEntry<uintptr_t> c0{}, c1{}, c2{}, popped{};

        // Push c0 (pos=0, n=2048) -> alloc #1
        CHECK(q.acquire_buffer(2048, alloc_fn, free_fn, c0, err));
        c0.pos0 = 0;
        c0.n_tokens = 2048;
        const uintptr_t h0 = c0.dev_ptr;
        q.push(c0);
        CHECK(alloc_calls == 1 && free_calls == 0);
        CHECK(q.queued_count() == 1u && q.pooled_count() == 0u);

        // Push c1 (pos=2048, n=2048) while c0 is still in flight -> alloc #2
        CHECK(q.acquire_buffer(2048, alloc_fn, free_fn, c1, err));
        c1.pos0 = 2048;
        c1.n_tokens = 2048;
        const uintptr_t h1 = c1.dev_ptr;
        CHECK(h1 != h0);
        q.push(c1);
        CHECK(alloc_calls == 2 && free_calls == 0);
        CHECK(q.queued_count() == 2u && q.pooled_count() == 0u);

        // Pop c0 -> matches front, recycle back to pool
        CHECK(q.pop_matching(0, 2048, popped, err));
        CHECK(popped.dev_ptr == h0 && popped.pos0 == 0 && popped.n_tokens == 2048);
        q.recycle(popped, free_fn);
        CHECK(popped.dev_ptr == 0);
        CHECK(q.queued_count() == 1u && q.pooled_count() == 1u);

        // Push c2 (pos=4096, n=1024) -> reuses h0 from pool (0 extra alloc/free!)
        CHECK(q.acquire_buffer(1024, alloc_fn, free_fn, c2, err));
        CHECK(c2.dev_ptr == h0 && c2.cap_rows == 2048);
        c2.pos0 = 4096;
        c2.n_tokens = 1024;
        q.push(c2);
        CHECK(alloc_calls == 2 && free_calls == 0);
        CHECK(q.queued_count() == 2u && q.pooled_count() == 0u);

        // Pop c1 -> matches front, recycle
        CHECK(q.pop_matching(2048, 2048, popped, err));
        CHECK(popped.dev_ptr == h1 && popped.pos0 == 2048 && popped.n_tokens == 2048);
        q.recycle(popped, free_fn);

        // Pop c2 -> matches front, recycle
        CHECK(q.pop_matching(4096, 1024, popped, err));
        CHECK(popped.dev_ptr == h0 && popped.pos0 == 4096 && popped.n_tokens == 1024);
        q.recycle(popped, free_fn);

        CHECK(q.empty() && q.pooled_count() == 2u);
        CHECK(alloc_calls == 2 && free_calls == 0);

        // Fail-closed on empty queue
        err.clear();
        CHECK(!q.pop_matching(0, 1, popped, err));
        CHECK(!err.empty());

        // Fail-closed on pos0 or n_tokens mismatch (front preserved intact!)
        HoPfLocalTapEntry<uintptr_t> c3{};
        CHECK(q.acquire_buffer(512, alloc_fn, free_fn, c3, err));
        c3.pos0 = 5120;
        c3.n_tokens = 512;
        q.push(c3);

        err.clear();
        CHECK(!q.pop_matching(9999, 512, popped, err));
        CHECK(!err.empty() && q.queued_count() == 1u);
        err.clear();
        CHECK(!q.pop_matching(5120, 256, popped, err));
        CHECK(!err.empty() && q.queued_count() == 1u);

        // clear_queue_recycle moves queued entry into pool without freeing
        q.clear_queue_recycle(free_fn);
        CHECK(q.empty() && q.pooled_count() == 2u && free_calls == 0);

        // Pool cap = 4 trims smallest buffer when a 5th buffer is recycled
        for (uint32_t i = 0; i < 3; ++i) {
            HoPfLocalTapEntry<uintptr_t> extra{};
            extra.dev_ptr = next_handle;
            next_handle += 0x100u;
            extra.cap_rows = 256u * (i + 1u); // 256, 512, 768
            ++alloc_calls;
            q.recycle(extra, free_fn);
        }
        CHECK(q.pooled_count() == 4u && free_calls == 1);

        // release_all frees every remaining buffer (zero leaks)
        q.release_all(free_fn);
        CHECK(q.empty() && q.pooled_count() == 0u);
        CHECK(free_calls == alloc_calls);
    }

    // 2. Overlapped HeadOutput DrafterFeed committed_pos response helper
    {
        uint32_t out_pos = 0;
        std::string err;
        // Stage 0 already committed chunk 0 (0..2048) and chunk 1 (2048..4096) -> committed_pos=4096;
        // DrafterFeed for chunk 0 (pos=0, n=2048) MUST report 2048 (matching Accord's expected_end).
        CHECK(resolve_ho_drafter_feed_committed_pos(0, 2048, 4096, out_pos, err));
        CHECK(out_pos == 2048u);
        CHECK(resolve_ho_drafter_feed_committed_pos(2048, 2048, 4096, out_pos, err));
        CHECK(out_pos == 4096u);
        // Fail-closed if chunk_end > committed_pos
        err.clear();
        CHECK(!resolve_ho_drafter_feed_committed_pos(2048, 2048, 3000, out_pos, err));
        CHECK(!err.empty());
    }
}

void test_resident_prefill_borrow_skip() {
    // Model owned prefill VRAM footprint as: 40 MiB compact ring + 200 KiB per token
    // (256 -> ~91 MiB, 2048 -> ~450 MiB, 8192 -> ~1.64 GiB).
    auto owned_bytes = [](int32_t chunk) -> uint64_t {
        return (40ull << 20) + static_cast<uint64_t>(chunk) * (200ull << 10);
    };

    // 0. Reserve sizing: large Win11 WDDM margin (>= 1024 MiB) does NOT double-add +192 MiB;
    //    small margins (< 768 MiB) keep the 768 MiB floor; actual late buffers still add cleanly.
    const uint64_t reserve = compute_owned_prefill_vram_reserve_bytes(
        /*margin_mib=*/1728.0, /*has_df2=*/true, /*has_tap_export=*/false,
        /*head_output=*/true, /*n_stages=*/1u, /*stage_tap_count=*/2);
    // 1728 MiB + 128 MiB (HO DF2 FIFO) + 64 MiB (reserve_taps) = 1920 MiB
    CHECK(reserve == (1920ull << 20));
    CHECK(compute_owned_prefill_vram_reserve_bytes(
              /*margin_mib=*/1728.0, /*has_df2=*/false, /*has_tap_export=*/false,
              /*head_output=*/true, /*n_stages=*/1u, /*stage_tap_count=*/0) == (1728ull << 20));
    CHECK(compute_owned_prefill_vram_reserve_bytes(
              /*margin_mib=*/512.0, /*has_df2=*/false, /*has_tap_export=*/false,
              /*head_output=*/false, /*n_stages=*/1u, /*stage_tap_count=*/0) == (768ull << 20));
    CHECK(compute_owned_prefill_vram_reserve_bytes(
              /*margin_mib=*/0.0, /*has_df2=*/true, /*has_tap_export=*/false,
              /*head_output=*/false, /*n_stages=*/2u, /*stage_tap_count=*/2) == ((768ull + 128ull + 64ull) << 20));

    // 1. fully_resident=true with ample free VRAM (e.g. 5 GiB free) -> owned full 8192, ring=16
    {
        const StagePrefillPlan p = plan_stage_prefill_mode(
            /*fully_resident=*/true, /*always_borrow=*/false, /*kv_grow_enabled=*/false,
            /*requested_chunk=*/8192, /*free_vram_bytes=*/5ull << 30, reserve, owned_bytes);
        CHECK(p.use_owned);
        CHECK(p.ring_override == 16);
        CHECK(p.chunk == 8192);
    }

    // 2. Real-hardware q4_lite 0..22 regression check (ctx=16384, Win11 WDDM margin=1728 MiB,
    //    free=2094 MiB -> 366 MiB spare; q4_lite bytes_needed_owned(256)=340..366 MiB with
    //    STRATA_DEQUANT_SIDE=1 & ring_override=16): MUST select `owned` instead of falling back!
    {
        auto q4_lite_owned_bytes = [](int32_t chunk) -> uint64_t {
            // Matches q4_lite (Q4_K/IQ4_XS/Q4S, dequant_side=1, ring_override=16):
            // 256 -> 362 MiB, 512 -> 442 MiB, 1024 -> 596 MiB.
            if (chunk <= 256) return 362ull << 20;
            if (chunk <= 512) return 442ull << 20;
            if (chunk <= 1024) return 596ull << 20;
            return (596ull << 20) + static_cast<uint64_t>(chunk - 1024) * (300ull << 10);
        };
        const uint64_t q4_reserve = compute_owned_prefill_vram_reserve_bytes(
            /*margin_mib=*/1728.0, /*has_df2=*/false, /*has_tap_export=*/false,
            /*head_output=*/true, /*n_stages=*/1u, /*stage_tap_count=*/0);
        CHECK(q4_reserve == (1728ull << 20));
        const StagePrefillPlan p = plan_stage_prefill_mode(
            /*fully_resident=*/true, /*always_borrow=*/false, /*kv_grow_enabled=*/false,
            /*requested_chunk=*/8192, /*free_vram_bytes=*/2094ull << 20, q4_reserve, q4_lite_owned_bytes);
        CHECK(p.use_owned);
        CHECK(p.ring_override == 16);
        CHECK(p.chunk == 256);

        // When all stages are fully_resident AND use owned prefill (no borrow),
        // skipping RAM complement and shrinking pool to 1+1T(pin=off) is safe.
        const bool any_borrow = !p.use_owned;
        const bool eff_no_borrow = is_effective_no_borrow_resident(/*fully_resident=*/true, any_borrow);
        CHECK(eff_no_borrow);
        CHECK(should_skip_ram_complement(/*want_ssd_only=*/false, /*fully_resident=*/true, any_borrow));
        const auto pol = select_expert_pool_policy(eff_no_borrow, /*requested_cpu_threads=*/0);
        CHECK(pol.workers == 1 && !pol.pin);
    }

    // 3. fully_resident=true with tighter free VRAM (e.g. ctx=65536 leaving 2.6 GiB free -> ~550 MiB budget)
    //    -> still owned (0 ms restore stall!), shrunk to largest 256-multiple fitting in budget (~2560)
    {
        const uint64_t free_tight = reserve + (550ull << 20);
        const StagePrefillPlan p = plan_stage_prefill_mode(
            /*fully_resident=*/true, /*always_borrow=*/false, /*kv_grow_enabled=*/false,
            /*requested_chunk=*/8192, free_tight, reserve, owned_bytes);
        CHECK(p.use_owned);
        CHECK(p.ring_override == 16);
        CHECK(p.chunk >= 256 && p.chunk < 8192 && (p.chunk % 256) == 0);
        CHECK(owned_bytes(p.chunk) <= (550ull << 20));
        CHECK(owned_bytes(p.chunk + 256) > (550ull << 20));
    }

    // 4. fully_resident=true with VRAM too tight even for 256 owned tokens -> genuine borrow fallback:
    //    MUST NOT skip RAM complement pinning, and MUST keep multi-thread pinned ExpertPool restore!
    {
        const StagePrefillPlan p = plan_stage_prefill_mode(
            /*fully_resident=*/true, /*always_borrow=*/false, /*kv_grow_enabled=*/false,
            /*requested_chunk=*/8192, reserve + (32ull << 20), reserve, owned_bytes);
        CHECK(!p.use_owned);
        CHECK(p.ring_override == 0);

        const bool any_borrow = !p.use_owned;
        CHECK(any_borrow);
        const bool eff_no_borrow = is_effective_no_borrow_resident(/*fully_resident=*/true, any_borrow);
        CHECK(!eff_no_borrow);
        CHECK(!should_skip_ram_complement(/*want_ssd_only=*/false, /*fully_resident=*/true, any_borrow));
        CHECK(should_skip_ram_complement(/*want_ssd_only=*/true, /*fully_resident=*/true, any_borrow));
        const auto pol_auto = select_expert_pool_policy(eff_no_borrow, /*requested_cpu_threads=*/0);
        CHECK(pol_auto.workers == 0 && pol_auto.pin && pol_auto.host_works);
        const auto pol_exp = select_expert_pool_policy(eff_no_borrow, /*requested_cpu_threads=*/18);
        CHECK(pol_exp.workers == 18 && pol_exp.pin && pol_exp.host_works);
    }

    // 5. Partial-resident (fully_resident=false, e.g. 125B) -> borrow behavior 100% unchanged!
    {
        const StagePrefillPlan p = plan_stage_prefill_mode(
            /*fully_resident=*/false, /*always_borrow=*/false, /*kv_grow_enabled=*/false,
            /*requested_chunk=*/8192, 10ull << 30, reserve, owned_bytes);
        CHECK(!p.use_owned);
        CHECK(p.ring_override == 0);
        CHECK(p.chunk == 8192);
        CHECK(!is_effective_no_borrow_resident(/*fully_resident=*/false, /*any_stage_uses_borrow=*/false));
        CHECK(!should_skip_ram_complement(/*want_ssd_only=*/false, /*fully_resident=*/false, /*any_stage_uses_borrow=*/false));
    }

    // 6. Explicit always_borrow or kv_grow keeps borrow unchanged even when fully_resident=true
    {
        const StagePrefillPlan p_ab = plan_stage_prefill_mode(
            true, /*always_borrow=*/true, false, 8192, 10ull << 30, reserve, owned_bytes);
        CHECK(!p_ab.use_owned && p_ab.ring_override == 0);
        const StagePrefillPlan p_kv = plan_stage_prefill_mode(
            true, false, /*kv_grow_enabled=*/true, 8192, 10ull << 30, reserve, owned_bytes);
        CHECK(!p_kv.use_owned && p_kv.ring_override == 0);
    }
}

void test_head_output_mtp_overlapped_wiring() {
    // 1. Stage 0 HeadOutput + MTP advertises OutputHead | StageOutputStep | NativeDraft
    const uint64_t caps = compute_stage_capabilities(
        /*is_first_stage=*/true, /*is_final_stage=*/false,
        /*has_native_drafter=*/true, /*has_tokenizer=*/true, /*head_output=*/true);
    CHECK((caps & kCapOutputHead) != 0);
    CHECK((caps & kCapStageOutputStep) != 0);
    CHECK((caps & kCapNativeDraft) != 0);

    // 2. Full hidden_N slicing across intermediate DrafterFeed (n=2048), PrefillFinal (n=1024, tail_reduce=false),
    //    and DecodeVerify (n=5) for HeadOutput + MTP.
    constexpr size_t kRowW = 4u * 2048u; // q4_lite hc=4, n_embd=2048
    const float* dummy = reinterpret_cast<const float*>(uintptr_t{0x20000});
    HeadOutputHiddenSlice sl{};
    std::string err;

    CHECK(classify_head_output_step(/*is_prefill_final=*/false, /*no_hidden_out=*/true) ==
          HeadOutputStepKind::DrafterFeed);
    CHECK(resolve_head_output_hidden_slice(HeadOutputStepKind::DrafterFeed, false, 2048, dummy, kRowW, sl, err));
    CHECK(sl.mtp_rows == dummy && sl.n_mtp_rows == 2048u);

    CHECK(classify_head_output_step(/*is_prefill_final=*/true, /*no_hidden_out=*/false) ==
          HeadOutputStepKind::PrefillFinal);
    CHECK(resolve_head_output_hidden_slice(HeadOutputStepKind::PrefillFinal, false, 1024, dummy, kRowW, sl, err));
    CHECK(sl.mtp_rows == dummy && sl.n_mtp_rows == 1024u);
    CHECK(sl.head_rows == dummy + 1023u * kRowW && sl.n_head_rows == 1u);

    CHECK(classify_head_output_step(/*is_prefill_final=*/false, /*no_hidden_out=*/false) ==
          HeadOutputStepKind::DecodeVerify);
    CHECK(resolve_head_output_hidden_slice(HeadOutputStepKind::DecodeVerify, false, 5, dummy, kRowW, sl, err));
    CHECK(sl.head_rows == dummy && sl.n_head_rows == 5u);

    // 3. Overlapped prefill sequence: Stage 0 commits c0(0..2048) & c1(2048..4096) before DrafterFeed(c0) arrives
    uint32_t pos_rsp = 0;
    CHECK(resolve_ho_drafter_feed_committed_pos(0, 2048, 4096, pos_rsp, err) && pos_rsp == 2048u);
    CHECK(resolve_ho_drafter_feed_committed_pos(2048, 2048, 5120, pos_rsp, err) && pos_rsp == 4096u);
}

void test_mtp_default_spec_cost_and_lookup_chain() {
    // 1. Direct helper checks (MTP active vs DFlash2/inactive, unset/whitespace/"0"/"1"/explicit).
    CHECK( resolve_spec_cost_enabled("",    /*mtp_active=*/true));
    CHECK( resolve_spec_cost_enabled("   ", /*mtp_active=*/true));
    CHECK(!resolve_spec_cost_enabled("0",   /*mtp_active=*/true));
    CHECK(!resolve_spec_cost_enabled(" 0 ", /*mtp_active=*/true));
    CHECK( resolve_spec_cost_enabled("1",   /*mtp_active=*/true));
    CHECK( resolve_spec_cost_enabled(" 1 ", /*mtp_active=*/true));
    CHECK(!resolve_spec_cost_enabled("",    /*mtp_active=*/false));
    CHECK(!resolve_spec_cost_enabled("   ", /*mtp_active=*/false));
    CHECK(!resolve_spec_cost_enabled("0",   /*mtp_active=*/false));
    CHECK( resolve_spec_cost_enabled("1",   /*mtp_active=*/false));
    CHECK( resolve_spec_cost_enabled(" 1 ", /*mtp_active=*/false));

    CHECK(resolve_lookup_chain_count("",    /*mtp_active=*/true)  == 1);
    CHECK(resolve_lookup_chain_count("   ", /*mtp_active=*/true)  == 1);
    CHECK(resolve_lookup_chain_count("0",   /*mtp_active=*/true)  == 0);
    CHECK(resolve_lookup_chain_count(" 0 ", /*mtp_active=*/true)  == 0);
    CHECK(resolve_lookup_chain_count("1",   /*mtp_active=*/true)  == 1);
    CHECK(resolve_lookup_chain_count("4",   /*mtp_active=*/true)  == 4);
    CHECK(resolve_lookup_chain_count("9",   /*mtp_active=*/true)  == 7);
    CHECK(resolve_lookup_chain_count("",    /*mtp_active=*/false) == 0);
    CHECK(resolve_lookup_chain_count("   ", /*mtp_active=*/false) == 0);
    CHECK(resolve_lookup_chain_count("0",   /*mtp_active=*/false) == 0);
    CHECK(resolve_lookup_chain_count("1",   /*mtp_active=*/false) == 1);
    CHECK(resolve_lookup_chain_count(" 3 ", /*mtp_active=*/false) == 3);

    // 2. Full SpecDecodeConfig resolution:
    // MTP + unset -> cost=true, chain=1
    {
        SpecEnvInputs env{};
        const auto cfg = resolve_spec_decode_config(env, /*mtp_active=*/true);
        CHECK(cfg.spec_cost);
        CHECK(cfg.lookup_chain == 1);
        CHECK(cfg.suffix_enabled());
    }
    // MTP + explicit "0" -> cost=false, chain=0 (NOT overridden by default)
    {
        SpecEnvInputs env{};
        env.env_spec_cost = "0";
        env.env_lookup_chain = "0";
        const auto cfg = resolve_spec_decode_config(env, /*mtp_active=*/true);
        CHECK(!cfg.spec_cost);
        CHECK(cfg.lookup_chain == 0);
    }
    // MTP + explicit "1" -> cost=true, chain=1
    {
        SpecEnvInputs env{};
        env.env_spec_cost = "1";
        env.env_lookup_chain = "1";
        const auto cfg = resolve_spec_decode_config(env, /*mtp_active=*/true);
        CHECK(cfg.spec_cost);
        CHECK(cfg.lookup_chain == 1);
    }
    // DFlash2 (not MTP) + unset -> cost=false, chain=0
    {
        SpecEnvInputs env{};
        const auto cfg = resolve_spec_decode_config(env, /*mtp_active=*/false);
        CHECK(!cfg.spec_cost);
        CHECK(cfg.lookup_chain == 0);
    }
    // DFlash2 (not MTP) + explicit "1" -> cost=true, chain=1
    {
        SpecEnvInputs env{};
        env.env_spec_cost = "1";
        env.env_lookup_chain = "1";
        const auto cfg = resolve_spec_decode_config(env, /*mtp_active=*/false);
        CHECK(cfg.spec_cost);
        CHECK(cfg.lookup_chain == 1);
    }
}

void test_df2_pack_auto_tap_and_pcie_fast_link() {
    // 1. DFlash2 auto-tap delegation to tap_plan::resolve_default + explicit overrides.
    // Pack metadata `cfg tap` wins under "auto".
    CHECK( resolve_df2_block_input_from_pack("auto", "block-input", "", 2560, 48));
    CHECK(!resolve_df2_block_input_from_pack("auto", "output", "RadixArk/Qwen4-35B-A3B-DFlash2", 2048, 40));
    // Pack `cfg source` Qwen4/RadixArk wins when `cfg tap` is empty.
    CHECK( resolve_df2_block_input_from_pack("auto", "", "RadixArk/Qwen4-35B-A3B-DFlash2", 2560, 48));
    CHECK( resolve_df2_block_input_from_pack("auto", "", "local/qwen4-draft", 2560, 48));
    // Trunk geometry (2048, 40) defaults to block-input; (2560, 48) defaults to output.
    CHECK( resolve_df2_block_input_from_pack("auto", "", "", 2048, 40));
    CHECK(!resolve_df2_block_input_from_pack("auto", "", "", 2560, 48));
    // Explicit CLI overrides always win over pack metadata and geometry.
    CHECK(!resolve_df2_block_input_from_pack("output",      "block-input", "RadixArk/Qwen4", 2048, 40));
    CHECK( resolve_df2_block_input_from_pack("block-input", "output",      "incoai/Flash-Next", 2560, 48));
    CHECK( resolve_df2_block_input_from_pack("block_input", "output",      "", 2560, 48));
    CHECK( resolve_df2_block_input_from_pack("block",       "output",      "", 2560, 48));

    // 2. STRATA_PCIE_FAST_LINK startup share resolution.
    bool fast = false;
    // Unset / disabled keeps exact legacy 0.35.
    CHECK_NEAR(resolve_startup_pcie_frac("", "",  1u, true, true, true, false, 26.0, &fast), 0.35, 1e-6);
    CHECK(!fast);
    CHECK_NEAR(resolve_startup_pcie_frac("", "0", 1u, true, true, true, false, 26.0, &fast), 0.35, 1e-6);
    CHECK(!fast);
    // Discrete single-stage GPU + STRATA_PCIE_FAST_LINK=1 + link >= 20 GB/s -> 1.0.
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true, true, true, false, 25.0, &fast), 1.00, 1e-6);
    CHECK(fast);
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true, true, true, false, 20.0, &fast), 1.00, 1e-6);
    CHECK(fast);
    CHECK_NEAR(resolve_startup_pcie_frac("  ", " 1 ", 1u, true, true, true, false, 24.0, &fast), 1.00, 1e-6);
    CHECK(fast);
    // Slow link (< 20 GB/s) or failed probe (-1.0) stays at legacy 0.35.
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true, true, true, false, 19.9, &fast), 0.35, 1e-6);
    CHECK(!fast);
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true, true, true, false, -1.0, &fast), 0.35, 1e-6);
    CHECK(!fast);
    // UMA / integrated GPU (`discrete_gpu == false`) MUST NOT promote.
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true, true, false, false, 40.0, &fast), 0.35, 1e-6);
    CHECK(!fast);
    // STRATA_DEFAULTS=026 MUST NOT promote.
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true, true, true, true, 26.0, &fast), 0.35, 1e-6);
    CHECK(!fast);
    // Multi-GPU layer split (`n_stages > 1`) and multi-stage PP (`!is_first || !is_last`) MUST NOT promote.
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 2u, true,  true,  true, false, 26.0, &fast), 0.35, 1e-6);
    CHECK(!fast);
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true,  false, true, false, 26.0, &fast), 0.35, 1e-6);
    CHECK(!fast);
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, false, true,  true, false, 26.0, &fast), 0.35, 1e-6);
    CHECK(!fast);
    // Explicit STRATA_PCIE_FRAC ALWAYS takes precedence over STRATA_PCIE_FAST_LINK=1.
    CHECK_NEAR(resolve_startup_pcie_frac("0.50", "1", 1u, true, true, true, false, 26.0, &fast), 0.50, 1e-6);
    CHECK(!fast);
    CHECK_NEAR(resolve_startup_pcie_frac("0",    "1", 1u, true, true, true, false, 26.0, &fast), 0.00, 1e-6);
    CHECK(!fast);
    // Active remote expert tiers suppress STRATA_PCIE_FAST_LINK=1 promotion so CPU/remote overlap stays intact,
    // while explicit STRATA_PCIE_FRAC override still wins.
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true, true, true, false, 26.0, &fast, /*has_remote_experts=*/true),
               0.35, 1e-6);
    CHECK(!fast);
    CHECK_NEAR(resolve_startup_pcie_frac("0.80", "1", 1u, true, true, true, false, 26.0, &fast, /*has_remote_experts=*/true),
               0.80, 1e-6);
    CHECK(!fast);
    CHECK_NEAR(resolve_startup_pcie_frac("1.0", "1", 1u, true, true, true, false, 26.0, &fast, /*has_remote_experts=*/true),
               1.00, 1e-6);
    CHECK(!fast);
    CHECK_NEAR(resolve_startup_pcie_frac("", "1", 1u, true, true, true, false, 26.0, &fast, /*has_remote_experts=*/false),
               1.00, 1e-6);
    CHECK(fast);
}

void test_learned_profile_ranking_and_save_guard() {
    using strata::accord::detail::rank_learned_profile_interleaved;
    using strata::accord::detail::should_save_learned_profile;

    // 1. Save guard: only full-model single/multi-GPU stages without an active EMA path write pack profile.bin.
    CHECK( should_save_learned_profile(true,  true,  ""));
    CHECK(!should_save_learned_profile(true,  false, ""));
    CHECK(!should_save_learned_profile(false, true,  ""));
    CHECK(!should_save_learned_profile(false, false, ""));
    CHECK(!should_save_learned_profile(true,  true,  "profile.ema"));

    // 2. Cold-start zero-heat tie-break uses expert-major (e, l) order, avoiding early-layer skew.
    {
        const int64_t L = 4, E = 3;
        const std::vector<uint8_t> res(L * E, 0u);
        const std::vector<double> heat(L * E, 0.0);
        const auto ranked = rank_learned_profile_interleaved(L, E, res, heat, {});
        CHECK(ranked.size() == static_cast<size_t>(L * E));
        size_t idx = 0;
        for (int32_t e = 0; e < E; ++e) {
            for (int32_t l = 0; l < L; ++l) {
                CHECK(ranked[idx].first == l);
                CHECK(ranked[idx].second == e);
                ++idx;
            }
        }
    }

    // 3. Precedence: resident > positive heat > prior rank (first occurrence) > interleaved (e, l).
    {
        const int64_t L = 4, E = 3;
        auto cell = [&](int64_t l, int64_t e) { return static_cast<size_t>(l * E + e); };
        std::vector<uint8_t> res(L * E, 0u);
        std::vector<double> heat(L * E, 0.0);
        res[cell(2, 1)] = 1u;  heat[cell(2, 1)] = 1.0;
        res[cell(0, 2)] = 1u;  heat[cell(0, 2)] = 5.0;
        heat[cell(3, 2)] = 10.0;
        heat[cell(1, 1)] = 2.0;
        const std::vector<std::pair<int32_t, int32_t>> prior = {
            {3, 0}, {3, 0}, {2, 2}, {99, 0},
        };
        const auto ranked = rank_learned_profile_interleaved(L, E, res, heat, prior);
        const std::vector<std::pair<int32_t, int32_t>> expected = {
            {0, 2}, {2, 1},          // resident (heat desc)
            {3, 2}, {1, 1},          // non-resident positive heat (heat desc)
            {3, 0}, {2, 2},          // zero-heat prior rank
            {0, 0}, {1, 0}, {2, 0},  // remaining zero-heat, expert 0 across layers
            {0, 1}, {3, 1},          // remaining zero-heat, expert 1 across layers
            {1, 2},                  // remaining zero-heat, expert 2
        };
        CHECK(ranked.size() == expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            CHECK(ranked[i].first == expected[i].first);
            CHECK(ranked[i].second == expected[i].second);
        }
    }

    // 4. Invalid geometry yields empty output.
    CHECK(rank_learned_profile_interleaved(0, 4, {}, {}, {}).empty());
    CHECK(rank_learned_profile_interleaved(4, 0, {}, {}, {}).empty());
}

void test_ho_mtp_prefill_plan() {
    using strata::accord::detail::HoMtpPrefillPlan;
    using strata::accord::detail::plan_ho_mtp_prefill;
    constexpr size_t kRow40K = 4u * 2560u * sizeof(float);
    constexpr size_t kBudget32M = 32u * 1024u * 1024u;

    // 1. Empty chunk.
    {
        const HoMtpPrefillPlan p = plan_ho_mtp_prefill(0, 0, 0, kRow40K, 8, 512, kBudget32M);
        CHECK(p.skip_rows == 0u);
        CHECK(p.feed_rows == 0u);
        CHECK(p.batch_rows == 0u);
    }

    // 2. Full 8192-row chunk with no skip fits 512-row batches inside 32 MiB.
    {
        const HoMtpPrefillPlan p = plan_ho_mtp_prefill(8192, 0, 0, kRow40K, 8, 512, kBudget32M);
        CHECK(p.skip_rows == 0u);
        CHECK(p.feed_rows == 8192u);
        CHECK(p.batch_rows == 512u);
    }

    // 3. Partial skip when first_needed falls inside [position, position + feed_total).
    {
        const HoMtpPrefillPlan p = plan_ho_mtp_prefill(1000, 500, 1200, kRow40K, 8, 512, kBudget32M);
        CHECK(p.skip_rows == 700u);
        CHECK(p.feed_rows == 300u);
        CHECK(p.batch_rows == 300u);
    }

    // 4. Entire chunk strictly below first_needed skips all rows with batch_rows == 0.
    {
        const HoMtpPrefillPlan p = plan_ho_mtp_prefill(512, 100, 612, kRow40K, 8, 512, kBudget32M);
        CHECK(p.skip_rows == 512u);
        CHECK(p.feed_rows == 0u);
        CHECK(p.batch_rows == 0u);
    }

    // 5. Large row width clamps batch_rows to budget (and never below min_batch_rows).
    {
        const size_t row_128k = 128u * 1024u;
        const HoMtpPrefillPlan p = plan_ho_mtp_prefill(4096, 0, 0, row_128k, 8, 512, kBudget32M);
        CHECK(p.skip_rows == 0u);
        CHECK(p.feed_rows == 4096u);
        CHECK(p.batch_rows == 256u);

        const size_t row_16m = 16u * 1024u * 1024u;
        const HoMtpPrefillPlan p_min = plan_ho_mtp_prefill(64, 0, 0, row_16m, 8, 512, kBudget32M);
        CHECK(p_min.batch_rows == 8u);
    }

    // 6. Tiny trailing chunk caps batch_rows at feed_rows.
    {
        const HoMtpPrefillPlan p = plan_ho_mtp_prefill(3, 100, 0, kRow40K, 8, 512, kBudget32M);
        CHECK(p.skip_rows == 0u);
        CHECK(p.feed_rows == 3u);
        CHECK(p.batch_rows == 3u);
    }
}

void test_remote_reconnect_config_and_backoff() {
    CHECK(kDefaultReconnectMaxAttempts == 3u);
    CHECK(kMaxReconnectMaxAttempts == 10u);
    CHECK(reconnect_backoff_ms(0u) == 100u);
    CHECK(reconnect_backoff_ms(1u) == 300u);
    CHECK(reconnect_backoff_ms(2u) == 1000u);
    CHECK(reconnect_backoff_ms(5u) == 1000u);

    uint32_t v = 99u;
    std::string err;
    CHECK(parse_remote_reconnect_max_from_string("", v, err) && v == 3u);
    CHECK(parse_remote_reconnect_max_from_string("  ", v, err) && v == 3u);
    CHECK(parse_remote_reconnect_max_from_string("0", v, err) && v == 0u);
    CHECK(parse_remote_reconnect_max_from_string("4", v, err) && v == 4u);
    CHECK(parse_remote_reconnect_max_from_string("10", v, err) && v == 10u);
    CHECK(parse_remote_reconnect_max_from_string("99", v, err) && v == 10u);
    CHECK(!parse_remote_reconnect_max_from_string("-1", v, err) && !err.empty());
    CHECK(!parse_remote_reconnect_max_from_string("+2", v, err) && !err.empty());
    CHECK(!parse_remote_reconnect_max_from_string("abc", v, err) && !err.empty());
    CHECK(!parse_remote_reconnect_max_from_string("3.5", v, err) && !err.empty());

    AcrdRemoteConfig def{};
    CHECK(def.max_gib < 0.0);
    CHECK(def.reconnect_max_attempts == 3u);
    CHECK(def.reconnect_secret_file_path.empty());
    CHECK(def.secret_file_line_idx == 0u);
    CHECK(def.secret_file_n_workers == 0u);

    // Env wiring for ACCORD_REMOTE_EXPERTS_RECONNECT_MAX (default, 0, clamped, invalid)
    auto set_env = [](const char* name, const char* val) {
#if defined(_WIN32)
        _putenv_s(name, val ? val : "");
#else
        if (val == nullptr || val[0] == '\0') unsetenv(name);
        else setenv(name, val, 1);
#endif
    };
    const std::string prev_addrs = get_env_copy("ACCORD_REMOTE_EXPERTS");
    const std::string prev_rmax  = get_env_copy("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX");
    const std::string prev_sec   = get_env_copy("ACCORD_REMOTE_EXPERTS_SECRET");
    const std::string prev_sf    = get_env_copy("ACCORD_REMOTE_EXPERTS_SECRET_FILE");
    struct RestoreEnv {
        decltype(set_env)& fn;
        std::string a, r, s, f;
        ~RestoreEnv() {
            fn("ACCORD_REMOTE_EXPERTS", a.c_str());
            fn("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", r.c_str());
            fn("ACCORD_REMOTE_EXPERTS_SECRET", s.c_str());
            fn("ACCORD_REMOTE_EXPERTS_SECRET_FILE", f.c_str());
            secure_zero_string(s);
        }
    } guard{set_env, prev_addrs, prev_rmax, prev_sec, prev_sf};

    set_env("ACCORD_REMOTE_EXPERTS", "127.0.0.1:30552");
    set_env("ACCORD_REMOTE_EXPERTS_SECRET", nullptr);
    set_env("ACCORD_REMOTE_EXPERTS_SECRET_FILE", nullptr);
    set_env("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", nullptr);
    std::vector<AcrdRemoteConfig> cfgs;
    CHECK(parse_remote_configs_from_env(cfgs, err) && cfgs.size() == 1u && cfgs[0].reconnect_max_attempts == 3u);
    set_env("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", "0");
    CHECK(parse_remote_configs_from_env(cfgs, err) && cfgs.size() == 1u && cfgs[0].reconnect_max_attempts == 0u);
    set_env("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", "25");
    CHECK(parse_remote_configs_from_env(cfgs, err) && cfgs.size() == 1u && cfgs[0].reconnect_max_attempts == 10u);
    set_env("ACCORD_REMOTE_EXPERTS_RECONNECT_MAX", "-2");
    CHECK(!parse_remote_configs_from_env(cfgs, err) && cfgs.empty());
}

} // namespace

int main() {
    test_handoff_pack_and_fold();
    test_tap_stitch_plan_and_ordering();
    test_verify_window_verdicts();
    test_next_window_and_draft_conf();
    test_rollback_and_penalty_rows();
    test_fully_resident_and_pool_policy();
    test_stage_scoped_unbuffered_sizing();
    test_multi_device_margin_and_split_planning();
    test_remote_expert_config_and_selection();
    test_remote_expert_env_alignment_and_secret_files();
    test_remote_expert_dynamic_local_ram_yield();
    test_ram_adapt_burst_and_profile_ema();
    test_model_hash_and_delta_bitmap();
    test_remote_turn_swap_policy_and_selection();
    test_remote_weighted_reduce_and_prefill_planning();
    test_remote_dense_tail_packing();
    test_remote_parallel_ep_placement();
    test_chat_template_generation_suffix_ids();
    test_mtp_cli_and_capabilities();
    test_mtp_runtime_config_vram_and_spec_q();
    test_wavea_hotpath_perf_fixes();
    test_async_adapt_lag_and_mid_coverage();
    test_suffix_drafter_policy_and_snapshot_reset();
    test_verify_oom_win_cap_fallback();
    test_pp_runtime_perf_helpers();
    test_non_final_tap_bounds_and_export_buffers();
    test_kv_format_resident_and_elastic_grow();
    test_head_output_helpers();
    test_ho_pf_local_tap_fifo_queue();
    test_resident_prefill_borrow_skip();
    test_head_output_mtp_overlapped_wiring();
    test_mtp_default_spec_cost_and_lookup_chain();
    test_df2_pack_auto_tap_and_pcie_fast_link();
    test_learned_profile_ranking_and_save_guard();
    test_ho_mtp_prefill_plan();
    test_remote_reconnect_config_and_backoff();

    if (g_failures == 0) {
        std::printf("strata_runtime_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "strata_runtime_test: %d FAILURE(S)\n", g_failures);
    return 1;
}
