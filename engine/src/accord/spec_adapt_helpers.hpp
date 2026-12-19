// SPDX-License-Identifier: MIT
#pragma once

#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/env_flag.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::accord::detail {

// ---------------------------------------------------------------------------
// 1. Adaptive VRAM cache schedule, lag state machine, and residency patch
// ---------------------------------------------------------------------------

struct AdaptScheduleConfig {
    int32_t every = 4;
    int32_t swaps = 48;
    float   decay = 0.85f;
    int32_t lag = 1;
    bool    nowait = false;
    bool    sync_mode = false;
    bool    evict_sync = false;
    bool    mid_coverage_applied = false;
    double  coverage = 0.0;
};

struct AdaptEnvInputs {
    std::string env_every;
    std::string env_swaps;
    std::string env_decay;
    std::string env_mid;
    std::string env_lag;
    std::string env_nowait;
    std::string env_sync;
    std::string env_evict_sync;
};

inline AdaptScheduleConfig resolve_adapt_schedule(
    int64_t live_slots,
    int64_t total_pairs,
    const AdaptEnvInputs& env,
    bool mid_default_on = strata::core::adapt_mid_default_on()) {
    AdaptScheduleConfig cfg{};
    const bool every_given = !env.env_every.empty();
    const bool swaps_given = !env.env_swaps.empty();
    const bool decay_given = !env.env_decay.empty();

    if (every_given) {
        cfg.every = std::max(0, std::atoi(env.env_every.c_str()));
    }
    if (swaps_given) {
        cfg.swaps = std::max(0, std::atoi(env.env_swaps.c_str()));
    }
    if (decay_given) {
        const float d = static_cast<float>(std::atof(env.env_decay.c_str()));
        if (d > 0.0f && d < 1.0f) {
            cfg.decay = d;
        }
    }

    cfg.coverage = (total_pairs > 0)
        ? (static_cast<double>(live_slots) / static_cast<double>(total_pairs))
        : 0.0;

    const char* mid_cstr = env.env_mid.empty() ? nullptr : env.env_mid.c_str();
    if (cfg.every > 0 && cfg.swaps > 0 && live_slots > 0 && live_slots < total_pairs &&
        strata::core::adapt_mid_coverage_applies(cfg.coverage, mid_cstr, mid_default_on)) {
        if (!every_given) cfg.every = 2;
        if (!swaps_given) cfg.swaps = 192;
        if (!decay_given) cfg.decay = 0.92f;
        cfg.mid_coverage_applied = true;
    }

    cfg.sync_mode = (!env.env_sync.empty() && env.env_sync[0] == '1');
    if (cfg.sync_mode) {
        cfg.lag = 1;
        cfg.nowait = false;
        cfg.evict_sync = false;
    } else {
        cfg.nowait = (!env.env_nowait.empty() && env.env_nowait[0] == '1');
        cfg.lag = !env.env_lag.empty() ? std::max(1, std::atoi(env.env_lag.c_str())) : 1;
        const bool evict_sync_allowed =
            env.env_evict_sync.empty() || std::atoi(env.env_evict_sync.c_str()) != 0;
        cfg.evict_sync = (cfg.nowait || cfg.lag > 1) && evict_sync_allowed;
    }
    return cfg;
}

enum class AdaptPendingAction : uint8_t {
    None = 0,
    TryNonBlocking = 1,
    WaitNextWindow = 2,
    WaitAndApply = 3,
};

/// Advance the lagged-adapt pending state before launching a decode verify window.
/// Matches upstream `generate.cpp:27657-27658`:
/// - When `nowait` is set: attempt a non-blocking event query each window.
/// - Otherwise: increment `pending_age` and wait+apply once `pending_age >= lag`.
inline AdaptPendingAction step_adapt_pending_state(
    bool has_pending,
    int32_t& pending_age,
    int32_t adapt_lag,
    bool adapt_nowait) {
    if (!has_pending) {
        pending_age = 0;
        return AdaptPendingAction::None;
    }
    if (adapt_nowait) {
        return AdaptPendingAction::TryNonBlocking;
    }
    const int32_t eff_lag = std::max<int32_t>(1, adapt_lag);
    if (++pending_age >= eff_lag) {
        return AdaptPendingAction::WaitAndApply;
    }
    return AdaptPendingAction::WaitNextWindow;
}

/// Pack changed residency indices into `(index, host_res[index])` pairs for `res_patch`.
/// Returns pair count, or `-1` when `pairs == nullptr` or `idx.size() > cap` (caller falls back to full upload).
inline int64_t pack_res_patch_pairs(
    const std::vector<int32_t>& idx,
    const std::vector<int32_t>& host_res,
    int32_t* pairs,
    size_t cap) {
    if (pairs == nullptr || idx.size() > cap) return -1;
    size_t out_n = 0;
    for (int32_t i : idx) {
        if (i < 0 || static_cast<size_t>(i) >= host_res.size()) continue;
        pairs[2u * out_n]      = i;
        pairs[2u * out_n + 1u] = host_res[static_cast<size_t>(i)];
        ++out_n;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return static_cast<int64_t>(out_n);
}

/// True when `apply_pending_adapt` can skip a full `upload_all_d_res()` and let the
/// verifier's `pre_launch` hook patch `d_res` asynchronously via `res_patch`.
inline bool can_defer_d_res_patch(
    bool evict_sync,
    bool has_res_pairs,
    size_t dirty_count,
    size_t patch_cap) {
    return evict_sync && has_res_pairs && dirty_count <= patch_cap;
}

inline constexpr double kMaxInterStepRoundMs = 5000.0;

/// Select `round_ms` fed into `DraftPolicy::observe` / `observe_chain`:
/// - On single-stage (`!is_pp_tail`): local decode step time `local_ms`.
/// - On PP Tail stage (`is_pp_tail`): end-to-end inter-step time (`prev_step_exit -> cur_step_exit`,
///   capturing Head + LAN RTT + Tail). Returns `0.0` on the first decode step after prefill/reset
///   (`!has_prev_exit`) or idle gaps > 5s so `DraftPolicy` still observes acceptance stats without
///   polluting its `round_ms(T)` cost curve.
inline double select_policy_round_ms(
    bool is_pp_tail,
    bool has_prev_exit,
    double local_ms,
    double inter_step_ms) {
    if (!is_pp_tail) {
        return local_ms;
    }
    if (has_prev_exit && inter_step_ms > 0.0 && inter_step_ms <= kMaxInterStepRoundMs) {
        return inter_step_ms;
    }
    return 0.0;
}

// ---------------------------------------------------------------------------
// 2. Dynamic verify window OOM cap fallback (`win_cap`)
// ---------------------------------------------------------------------------

inline bool is_verify_oom_error(const std::string& err) {
    return err.find("out of memory") != std::string::npos ||
           err.find("out-of-memory") != std::string::npos ||
           err.find("cudaErrorMemoryAllocation") != std::string::npos;
}

inline bool should_retry_verify_oom(int32_t T, bool dispatch_failed, const std::string& err) {
    return !dispatch_failed && T > 1 && is_verify_oom_error(err);
}

inline int32_t shrink_verify_oom_cap(int32_t failed_T, int32_t cur_win_cap) {
    const int32_t next_T = std::max<int32_t>(1, failed_T - 1);
    return (cur_win_cap > 0) ? std::min<int32_t>(cur_win_cap, next_T) : next_T;
}

// ---------------------------------------------------------------------------
// 3. Speculative decode config (`SuffixDrafter` + `DraftPolicy` + `lookup_chain`)
// ---------------------------------------------------------------------------

struct SpecDecodeConfig {
    int32_t suffix_draft = 3;          // STRATA_SUFFIX_DRAFT (0 = off; default 3 matching upstream)
    bool    spec_cost = false;         // STRATA_SPEC_COST=1
    std::string spec_cost_table;       // STRATA_SPEC_COST_TABLE
    double  spec_min_p = 0.0;          // STRATA_SPEC_MIN_P
    int32_t lookup_chain = 0;          // STRATA_LOOKUP_CHAIN (0..7; default 0 matching upstream)
    int32_t lookup_chain_min = 3;      // STRATA_LOOKUP_CHAIN_MIN (>= 3; default 3)
    bool    lookup_chain_fixed = false; // STRATA_LOOKUP_CHAIN_FIXED
    int32_t df2_skip_min = 0;          // STRATA_DF2_LOOKUP_SKIP (default 0 on CUDA)
    int32_t shadow_skip_min = 8;       // STRATA_DF2_SHADOW_SKIP (default 8)

    bool suffix_enabled() const { return suffix_draft > 0 || lookup_chain > 0; }
};

struct SpecEnvInputs {
    std::string env_suffix_draft;
    std::string env_spec_cost;
    std::string env_spec_cost_table;
    std::string env_spec_min_p;
    std::string env_lookup_chain;
    std::string env_lookup_chain_min;
    bool        env_lookup_chain_fixed = false;
    std::string env_df2_skip_min;
    std::string env_shadow_skip_min;
};

inline std::string trim_spec_env(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

/// Resolve `STRATA_SPEC_COST`:
/// - Explicit env value wins (matching upstream `env_flag_is_1`, so `"0"` disables and `"1"` enables).
/// - When unset/empty: defaults to `true` when MTP is active, `false` otherwise (e.g. DFlash2).
inline bool resolve_spec_cost_enabled(const std::string& env_spec_cost, bool mtp_active) {
    const std::string v = trim_spec_env(env_spec_cost);
    if (v.empty()) {
        return mtp_active;
    }
    return strata::core::env_flag_is_1(v.c_str());
}

/// Resolve `STRATA_LOOKUP_CHAIN`:
/// - Explicit env value wins (clamped to `[0, 7]`, so `"0"` disables).
/// - When unset/empty: defaults to `1` when MTP is active, `0` otherwise (e.g. DFlash2).
inline int32_t resolve_lookup_chain_count(const std::string& env_lookup_chain, bool mtp_active) {
    const std::string v = trim_spec_env(env_lookup_chain);
    if (v.empty()) {
        return mtp_active ? 1 : 0;
    }
    return std::clamp(std::atoi(v.c_str()), 0, 7);
}

inline SpecDecodeConfig resolve_spec_decode_config(const SpecEnvInputs& env, bool mtp_active = false) {
    SpecDecodeConfig c{};
    if (!env.env_suffix_draft.empty()) {
        c.suffix_draft = std::max(0, std::atoi(env.env_suffix_draft.c_str()));
    }
    c.spec_cost = resolve_spec_cost_enabled(env.env_spec_cost, mtp_active);
    c.spec_cost_table = env.env_spec_cost_table;
    if (!env.env_spec_min_p.empty()) {
        c.spec_min_p = std::clamp(std::atof(env.env_spec_min_p.c_str()), 0.0, 1.0);
    }
    c.lookup_chain = resolve_lookup_chain_count(env.env_lookup_chain, mtp_active);
    if (!env.env_lookup_chain_min.empty()) {
        c.lookup_chain_min = std::max(3, std::atoi(env.env_lookup_chain_min.c_str()));
    }
    c.lookup_chain_fixed = env.env_lookup_chain_fixed;
    if (!env.env_df2_skip_min.empty()) {
        c.df2_skip_min = std::max(0, std::atoi(env.env_df2_skip_min.c_str()));
    }
    if (!env.env_shadow_skip_min.empty()) {
        c.shadow_skip_min = std::atoi(env.env_shadow_skip_min.c_str());
    }
    return c;
}

/// Seed `DraftPolicy` row-cost tables from `STRATA_SPEC_COST_TABLE` ("T1,T2,..;T1,T2,..;T1,..").
inline void apply_spec_cost_table(const std::string& tab, strata::spec::DraftPolicy& policy) {
    if (tab.empty()) return;
    double ms[strata::spec::DraftPolicy::kMaxT] = {};
    int n = 0;
    int bucket = 0;
    for (const char* q = tab.c_str(); *q != '\0' && bucket < strata::spec::DraftPolicy::kCtxBuckets;) {
        if (n < strata::spec::DraftPolicy::kMaxT) {
            ms[n++] = std::atof(q);
        }
        while (*q != '\0' && *q != ',' && *q != ';') ++q;
        const bool end_list = (*q == ';' || *q == '\0');
        if (*q != '\0') ++q;
        if (end_list) {
            if (n > 0) {
                policy.seed_costs(ms, n, 6.0, bucket);
            }
            ++bucket;
            n = 0;
        }
    }
}

/// Build tail context of up to 64 tokens (`sfx.history()` tail + `pending[0..n_pending)`) for `--lookup-chain`.
inline int build_lookup_chain_tail(
    const strata::spec::SuffixDrafter& sfx,
    const int32_t* pending,
    int n_pending,
    std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min<int>(static_cast<int>(h.size()), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    if (pending != nullptr && n_pending > 0) {
        tail.insert(tail.end(), pending, pending + n_pending);
    }
    return static_cast<int>(tail.size());
}

// ---------------------------------------------------------------------------
// 4. SuffixHistoryTracker: keeps SuffixDrafter synchronized with RPC turns & snapshots
// ---------------------------------------------------------------------------

class SuffixHistoryTracker {
public:
    void init(int min_match, size_t capacity_tokens) {
        min_match_ = std::max(1, min_match);
        cap_tokens_ = std::max<size_t>(4096, capacity_tokens);
        sfx_ = std::make_unique<strata::spec::SuffixDrafter>(min_match_, 64, cap_tokens_);
        sfx_->configure_from_env();
        lookup_src_ = std::make_unique<strata::spec::PromptLookupSource>(*sfx_);
        has_tail_ = false;
        tail_tok_ = -1;
    }

    bool ready() const { return sfx_ != nullptr; }
    strata::spec::SuffixDrafter& drafter() { return *sfx_; }
    const strata::spec::SuffixDrafter& drafter() const { return *sfx_; }
    strata::spec::PromptLookupSource& lookup_source() { return *lookup_src_; }
    bool has_emitted_tail() const { return has_tail_; }
    int32_t emitted_tail() const { return tail_tok_; }

    void reset() {
        if (sfx_) sfx_->reset();
        has_tail_ = false;
        tail_tok_ = -1;
    }

    /// Rebuild history cleanly from `committed_tokens` (used on restore_state, finalize_turn, or branch).
    void sync_from_committed(const std::vector<int32_t>& committed_tokens, bool mark_prompt_end) {
        if (!sfx_) return;
        sfx_->reset();
        if (!committed_tokens.empty()) {
            sfx_->append(committed_tokens.data(), committed_tokens.size());
        }
        if (mark_prompt_end) {
            sfx_->set_prompt_len(committed_tokens.size());
        }
        has_tail_ = false;
        tail_tok_ = -1;
    }

    /// Incremental append after `run_prefill_tokens` committed `new_tokens[0..n)`.
    void on_prefill_committed(const int32_t* new_tokens, size_t n,
                              const std::vector<int32_t>& committed_after) {
        if (!sfx_ || n == 0 || new_tokens == nullptr) return;
        const size_t prev_committed = committed_after.size() - n;
        if (!has_tail_ && sfx_->size() == prev_committed) {
            sfx_->append(new_tokens, n);
            return;
        }
        if (has_tail_ && sfx_->size() == prev_committed + 1u && new_tokens[0] == tail_tok_) {
            if (n > 1u) {
                sfx_->append(new_tokens + 1u, n - 1u);
            }
            has_tail_ = false;
            tail_tok_ = -1;
            return;
        }
        sync_from_committed(committed_after, /*mark_prompt_end=*/false);
    }

    /// Incremental update after `prefill_final` committed `last_tok` and emitted `sampled_tok`.
    void on_prefill_final(int32_t last_tok, int32_t sampled_tok, bool eos,
                          const std::vector<int32_t>& committed_after) {
        if (!sfx_) return;
        const size_t prev_committed = committed_after.size() - 1u;
        if (!has_tail_ && sfx_->size() == prev_committed) {
            sfx_->append(last_tok);
        } else if (!has_tail_ && sfx_->size() == committed_after.size()) {
            // HeadOutput already committed all prompt tokens in forward(is_prefill=true).
        } else if (has_tail_ && sfx_->size() == prev_committed + 1u && last_tok == tail_tok_) {
            has_tail_ = false;
            tail_tok_ = -1;
        } else {
            sync_from_committed(committed_after, /*mark_prompt_end=*/false);
        }
        sfx_->set_prompt_len(committed_after.size());
        if (!eos) {
            sfx_->append(sampled_tok);
            has_tail_ = true;
            tail_tok_ = sampled_tok;
        } else {
            has_tail_ = false;
            tail_tok_ = -1;
        }
    }

    /// Incremental update after a decode verify window committed `window_tok0..` and emitted `emitted[0..a]`.
    void on_decode_verdict(int32_t window_tok0,
                           const std::vector<uint32_t>& emitted,
                           bool stopped_eos,
                           int32_t bonus_token,
                           const std::vector<int32_t>& committed_after) {
        if (!sfx_) return;
        const size_t kept = emitted.size();
        const size_t prev_committed = (committed_after.size() >= kept) ? (committed_after.size() - kept) : 0u;
        if (has_tail_ && tail_tok_ == window_tok0 && sfx_->size() == prev_committed + 1u) {
            for (uint32_t tok : emitted) {
                sfx_->append(static_cast<int32_t>(tok));
            }
            if (!stopped_eos) {
                has_tail_ = true;
                tail_tok_ = bonus_token;
            } else {
                has_tail_ = false;
                tail_tok_ = -1;
            }
            return;
        }
        // Fallback: rebuild cleanly from committed_after + bonus_token (if !stopped_eos).
        sync_from_committed(committed_after, /*mark_prompt_end=*/false);
        if (!stopped_eos) {
            sfx_->append(bonus_token);
            has_tail_ = true;
            tail_tok_ = bonus_token;
        }
    }

private:
    int min_match_ = 3;
    size_t cap_tokens_ = 16384 + 4096;
    std::unique_ptr<strata::spec::SuffixDrafter> sfx_;
    std::unique_ptr<strata::spec::PromptLookupSource> lookup_src_;
    bool has_tail_ = false;
    int32_t tail_tok_ = -1;
};

// ---------------------------------------------------------------------------
// 5. Window selection helpers (DFlash2 deferred lookup, Suffix vs Drafter, lookup_chain)
// ---------------------------------------------------------------------------

inline bool is_eos_token_in(int32_t tok, const std::vector<int32_t>& eos_ids) {
    for (int32_t id : eos_ids) {
        if (id == tok) return true;
    }
    return false;
}

inline std::vector<uint32_t> sanitize_spec_window(
    uint32_t anchor,
    const int32_t* drafts,
    int32_t n_drafts,
    int32_t eff_room,
    int32_t n_vocab,
    const std::vector<int32_t>& eos_ids) {
    std::vector<uint32_t> win;
    win.push_back(anchor);
    if (drafts == nullptr || n_drafts <= 0 || eff_room <= 1) return win;
    const int32_t cap = std::min<int32_t>(n_drafts, eff_room - 1);
    for (int32_t i = 0; i < cap; ++i) {
        const int32_t g = drafts[i];
        if (g < 0 || (n_vocab > 0 && g >= n_vocab)) break;
        win.push_back(static_cast<uint32_t>(g));
        if (is_eos_token_in(g, eos_ids)) break;
    }
    return win;
}

struct DeferredDf2Pick {
    bool take_lookup = false;
    int32_t sfx_match = 0;
    std::vector<uint32_t> window_tokens;
};

/// Check upstream `df2_deferred` fast path (`generate.cpp:27433-27438`, `27502-27510`):
/// when SuffixDrafter has a strong match that qualifies under `skip_draft_for_shadow_lookup`,
/// ask `DraftPolicy::choose`; if `pk.lookup` wins, skip `df2.draft()` completely and only run `df2.context()`.
inline DeferredDf2Pick try_df2_deferred_lookup(
    uint32_t anchor,
    int32_t eff_room,
    int32_t df2_s_cap,
    int32_t n_vocab,
    const std::vector<int32_t>& eos_ids,
    const SpecDecodeConfig& scfg,
    strata::spec::SuffixDrafter& sfx,
    const strata::spec::DraftPolicy& policy) {
    DeferredDf2Pick out{};
    if (scfg.suffix_draft <= 0 || eff_room <= 1) return out;
    if (scfg.df2_skip_min <= 0 && scfg.shadow_skip_min == 0) return out;

    const int max_k = eff_room - 1;
    std::vector<int32_t> sbuf(static_cast<size_t>(max_k), 0);
    const int ks = sfx.propose(max_k, sbuf.data());
    if (ks <= 0) return out;
    const int ms = sfx.last_match();
    const int src = sfx.last_source();
    if (!strata::spec::skip_draft_for_shadow_lookup(
            /*df2_active=*/true, scfg.df2_skip_min, scfg.shadow_skip_min, ks, ms, src)) {
        return out;
    }
    const int32_t s_cmp = std::min<int32_t>(std::max<int32_t>(1, df2_s_cap), eff_room);
    const strata::spec::DraftPolicy::Pick pk = policy.choose(s_cmp, ks, ms);
    if (!pk.lookup || pk.t <= 1) return out;

    const int32_t take_k = std::min<int32_t>(ks, std::min<int32_t>(pk.t - 1, max_k));
    out.window_tokens = sanitize_spec_window(anchor, sbuf.data(), take_k, eff_room, n_vocab, eos_ids);
    if (out.window_tokens.size() > 1u) {
        out.take_lookup = true;
        out.sfx_match = ms;
    }
    return out;
}

struct NextWindowSelection {
    std::vector<uint32_t> window_tokens;
    bool    from_sfx = false;
    int32_t sfx_match = 0;
    int32_t T_base = 1;
    int32_t chain_n = 0;
    int32_t chain_match = 0;
    bool    allow_mtp_spec_q = false;
    int32_t mtp_q_count = 0;
};

struct NextWindowInputs {
    uint32_t anchor = 0;
    int32_t  eff_room = 1;       // min(win_cap, max_draft_tokens + 1, max_context - next_pos)
    int32_t  s_mtp_cap = 1;      // configured max window for the active drafter (<= eff_room)
    int32_t  n_vocab = 0;
    bool     use_mtp = false;
    bool     draft_on = false;
    bool     df2_active = false;
    bool     mtp_prob = false;
    int32_t  chain_rows = 1;     // STRATA_SPEC_COST: chain_st.best_rows
    double   draft_conf = 0.0;
    const int32_t* drafts = nullptr;
    const float*   dprob = nullptr;
    int32_t  n_drafts = 0;
    const std::vector<int32_t>* eos_ids = nullptr;
};

/// Unified next-window selector matching upstream `generate.cpp:27539-27589`:
/// 1. Base drafter width via `strata::spec::choose_window(wr)` (supports DFlash2 `draft_conf`,
///    MTP `STRATA_SPEC_COST=1` `chain_rows`, and MTP `spec_min_p`).
/// 2. `SuffixDrafter` vs base drafter via `DraftPolicy::choose(...)`, preserving the upstream
///    `probabilistic || !draft_on || sbuf[0] == drafts[0]` guard.
/// 3. Optional `--lookup-chain` extension via `propose_from_sources` + `DraftPolicy::chain(...)`.
/// 4. Strict `mtp_q_applies` gating: suffix windows NEVER arm `Verifier::set_spec_q`, and chained
///    windows only arm `spec_q` for the `T_base - 1` genuine MTP prefix drafts.
inline NextWindowSelection select_next_spec_window(
    const NextWindowInputs& in,
    const SpecDecodeConfig& scfg,
    strata::spec::SuffixDrafter* sfx,
    strata::spec::PromptLookupSource* lookup_src,
    const strata::spec::DraftPolicy& policy) {
    NextWindowSelection sel{};
    static const std::vector<int32_t> kEmptyEos;
    const std::vector<int32_t>& eos_ids = in.eos_ids ? *in.eos_ids : kEmptyEos;

    if (in.eff_room <= 1) {
        sel.window_tokens.push_back(in.anchor);
        sel.T_base = 1;
        return sel;
    }

    const int32_t avail_cap = in.draft_on
        ? std::min<int32_t>({in.eff_room, std::max<int32_t>(1, in.s_mtp_cap), in.n_drafts + 1})
        : 1;

    int32_t T = avail_cap;
    if (in.draft_on) {
        strata::spec::WindowRuleIn wr{};
        wr.use_mtp      = in.use_mtp;
        wr.draft_on     = in.draft_on;
        wr.df2_active   = in.df2_active;
        wr.spec_cost    = scfg.spec_cost;
        wr.first_window = false;
        wr.chain_rows   = in.chain_rows;
        wr.cap          = avail_cap;
        wr.start        = avail_cap;
        wr.spec_min_p   = scfg.spec_min_p;
        wr.draft_conf   = in.draft_conf;
        wr.dprob        = in.dprob;
        T = strata::spec::choose_window(wr);
    } else {
        T = 1;
    }
    T = std::clamp<int32_t>(T, 1, in.eff_room);

    std::vector<int32_t> sbuf;
    int32_t sfx_k = 0;
    if (scfg.suffix_draft > 0 && sfx != nullptr) {
        const int max_k = in.eff_room - 1;
        sbuf.assign(static_cast<size_t>(max_k), 0);
        sfx_k = sfx->propose(max_k, sbuf.data());
        const int sfx_match = sfx->last_match();
        const bool probabilistic = in.use_mtp && !in.df2_active && in.mtp_prob;
        const bool first_agrees = (!in.draft_on) || (in.drafts != nullptr && in.n_drafts > 0 && sbuf[0] == in.drafts[0]);
        if (sfx_k > 0 && (probabilistic || first_agrees)) {
            const int32_t cmp_t = probabilistic ? std::min<int32_t>(in.s_mtp_cap, in.eff_room) : T;
            const strata::spec::DraftPolicy::Pick pk = policy.choose(cmp_t, sfx_k, sfx_match);
            if (pk.lookup && pk.t > 1) {
                T = std::min<int32_t>(pk.t, std::min<int32_t>(sfx_k + 1, in.eff_room));
                sel.from_sfx = true;
                sel.sfx_match = sfx_match;
            }
        }
    }

    if (sel.from_sfx) {
        sel.window_tokens = sanitize_spec_window(
            in.anchor, sbuf.data(), T - 1, in.eff_room, in.n_vocab, eos_ids);
        sel.T_base = static_cast<int32_t>(sel.window_tokens.size());
        if (sel.T_base <= 1) {
            sel.from_sfx = false;
            sel.sfx_match = 0;
        }
        sel.allow_mtp_spec_q = false;
        sel.mtp_q_count = 0;
        return sel;
    }

    sel.window_tokens = sanitize_spec_window(
        in.anchor, in.drafts, T - 1, in.eff_room, in.n_vocab, eos_ids);
    sel.T_base = static_cast<int32_t>(sel.window_tokens.size());

    // Optional --lookup-chain extension past the base drafter's proposals.
    const bool ended_on_eos =
        sel.window_tokens.size() > 1u &&
        is_eos_token_in(static_cast<int32_t>(sel.window_tokens.back()), eos_ids);
    if (scfg.lookup_chain > 0 && in.draft_on && !ended_on_eos &&
        sfx != nullptr && lookup_src != nullptr && sel.T_base < in.eff_room) {
        const int32_t n_pending = sel.T_base - 1;
        std::vector<int32_t> pending_i32(static_cast<size_t>(n_pending));
        for (int32_t i = 0; i < n_pending; ++i) {
            pending_i32[static_cast<size_t>(i)] = static_cast<int32_t>(sel.window_tokens[static_cast<size_t>(i + 1)]);
        }
        std::vector<int32_t> ctail;
        const int nt = build_lookup_chain_tail(*sfx, pending_i32.data(), n_pending, ctail);
        const int max_chain = std::min<int32_t>(scfg.lookup_chain, in.eff_room - sel.T_base);
        std::vector<int32_t> cbuf(static_cast<size_t>(max_chain), 0);
        int cm = 0;
        int csrc = -1;
        int chain_n = strata::spec::propose_from_sources(
            *lookup_src, ctail.data(), nt, n_pending, max_chain, scfg.lookup_chain_min,
            cbuf.data(), &cm, &csrc);
        if (chain_n > 0 && !scfg.lookup_chain_fixed) {
            double p_base = 1.0;
            if (in.dprob != nullptr) {
                for (int32_t i = 0; i < n_pending; ++i) {
                    p_base *= static_cast<double>(in.dprob[i]);
                }
            }
            chain_n = policy.chain(sel.T_base, p_base, chain_n, cm);
        }
        int32_t added = 0;
        for (int i = 0; i < chain_n && static_cast<int32_t>(sel.window_tokens.size()) < in.eff_room; ++i) {
            const int32_t g = cbuf[static_cast<size_t>(i)];
            if (g < 0 || (in.n_vocab > 0 && g >= in.n_vocab)) break;
            sel.window_tokens.push_back(static_cast<uint32_t>(g));
            ++added;
            if (is_eos_token_in(g, eos_ids)) break;
        }
        sel.chain_n = added;
        sel.chain_match = (added > 0) ? cm : 0;
    }

    if (strata::spec::mtp_q_applies(
            in.use_mtp, in.df2_active, in.mtp_prob, sel.from_sfx,
            /*first_window=*/false, sel.T_base)) {
        sel.allow_mtp_spec_q = true;
        sel.mtp_q_count = sel.T_base - 1;
    }
    return sel;
}

} // namespace strata::accord::detail
