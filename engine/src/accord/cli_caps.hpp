// SPDX-License-Identifier: MIT
// engine/src/accord/cli_caps.hpp - Accord ACRD 0.6.0 capabilities JSON, hardware probe,
// CLI argument parser, and stage capability bitmask helpers for `accord-engine-strata`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::accord {

// Wire protocol constants mirrored from `accord_wire.h` (verified via static_assert in
// `acrd_worker.cpp` so `cli_caps` stays header-independent for CPU-only unit tests).
inline constexpr uint8_t kRoleHead  = 1u;
inline constexpr uint8_t kRoleStage = 2u;
inline constexpr uint8_t kRoleTail  = 3u;

inline constexpr uint8_t kDTypeF32  = 1u;
inline constexpr uint8_t kDTypeBF16 = 2u;
inline constexpr uint8_t kDTypeF16  = 3u;
inline constexpr uint8_t kDTypeQ8_0 = 4u;

inline constexpr uint64_t kCapInPlaceHeadEmbed = (1ull << 1);
inline constexpr uint64_t kCapTokenizer        = (1ull << 3);
inline constexpr uint64_t kCapOutputHead       = (1ull << 4);
inline constexpr uint64_t kCapNativeDraft      = (1ull << 5);
inline constexpr uint64_t kCapStageOutputStep  = (1ull << 6);
inline constexpr uint64_t kCapVirtualSlice     = (1ull << 7);
inline constexpr uint64_t kCapNoHiddenOut      = (1ull << 8);

enum class CliAction {
    kRunWorker = 0,
    kPrintCapabilities,
    kPrintProbe,
    kPrintHelp,
};

struct OverrideNotice {
    std::string field;
    std::string accord_value;
    std::string engine_arg_value;
    std::string note;

    std::string format_line() const {
        if (!note.empty()) {
            return "[accord-wrapper:strata] override: " + field + " (accord=" +
                   accord_value + " -> engine_args=" + engine_arg_value + "; " + note + ")";
        }
        return "[accord-wrapper:strata] override: " + field + " (accord=" +
               accord_value + " -> engine_args=" + engine_arg_value + ")";
    }
};

struct WorkerCliOptions {
    CliAction action = CliAction::kRunWorker;

    // Network & Accord identity
    std::string listen_addr = "127.0.0.1:30552";
    std::string worker_id   = "strata.stage_0";
    std::string allowed_initiator_id;
    std::string secret_file_path;
    uint16_t    stage_id    = 0;
    uint8_t     role        = kRoleTail;
    bool        role_set    = false;

    // Model / stage slice geometry
    std::string model_path;
    int32_t     first_layer   = 0;
    int32_t     end_layer     = -1;
    bool        end_layer_set = false;
    bool        head_output   = false;

    // Context / window / wire transport
    int32_t     max_context     = 16384;
    uint32_t    max_chunk       = 8192;
    uint32_t    max_window      = 8;
    uint8_t     wire_quant      = kDTypeQ8_0;
    uint64_t    plan_epoch      = 1;
    std::string manifest_id_hex;
    std::string slice_sha256_hex;
    bool        virtual_slice   = false;
    uint32_t    io_timeout_secs = 600;

    // Hardware & desktop memory safety (ResourceBox)
    int32_t     threads             = 0;
    std::string cpu_cores_spec;
    double      vram_margin_mib     = 1728.0;
    uint64_t    vram_budget_bytes   = 0;
    bool        vram_budget_set     = false;
    int32_t     gpu_device          = 0;
    std::vector<int32_t>  gpu_devices;          // Empty -> single device `gpu_device`; else ascending layer order
    std::vector<uint64_t> device_vram_budgets;  // Optional per-device VRAM caps in bytes aligned with effective devices
    std::vector<int32_t>  device_splits;        // Optional strictly increasing layer boundaries (len == devices.size() - 1)
    double      ram_keep_gib        = 12.0;
    double      resident_budget_gib = -1.0;
    bool        mmap_experts        = true;
    bool        ssd_experts         = false;
    uint64_t    memory_cap_bytes    = 0;
    bool        ram_budget_set      = false;
    uint64_t    spill_budget_bytes  = 0;
    bool        spill_budget_set    = false;

    // Native pack, DFlash2 & MTP drafters
    std::string pack_dir;
    std::string ple_gguf;
    std::string cache_root;
    std::string draft_model_path;
    std::string draft_vocab_path;
    std::string draft_sha256_hex;
    std::string drafter       = "auto";
    std::string draft_tap     = "auto";
    bool        enable_dflash2 = true;
    bool        enable_mtp    = false;
    std::string mtp_dir;
    std::string mtp_q4        = "none";
    int32_t     mtp_max_t     = 0;
    double      draft_conf    = 0.70;
    bool        draft_conf_set = false;
    int32_t     max_drafts    = 7;
    bool        max_drafts_set = false;

    // Stopping & taps
    bool                 stop_eos = true;
    std::vector<int32_t> eos_ids;
    std::vector<uint32_t> tap_layers;

    // Additional `accord up` passthrough flags accepted for compatibility
    std::string backend;
    std::string kv_cache;
    int64_t     kv_resident = 0;
    bool        kv_grow = false;
    std::string tuning_profile;
    bool        trace_stage = false;
    std::string trace_stage_log;

    // Wrapper override notices & startup summary
    std::vector<OverrideNotice> overrides;
    std::string summary_line;

    // Unknown flags encountered before `--` (ignored with warning by main)
    std::vector<std::string> unknown_args;
};

/// Escape a UTF-8 string for JSON string literal embedding.
std::string json_escape(const std::string& s);

/// Decode a 64-character hex string into 32 raw bytes.
bool parse_hex32(const std::string& hex, uint8_t out[32]);

/// Parse `head` / `stage` / `tail` (case-insensitive).
bool parse_role(const std::string& s, uint8_t& out_role);

/// Parse `f32`/`fp32`, `bf16`, `f16`/`fp16`, `q8_0`/`q8` (case-insensitive).
bool parse_wire_quant(const std::string& s, uint8_t& out_quant);

/// Build the `--accord-capabilities` JSON document matching `accord-cli`'s `PluginCapabilities`.
std::string capabilities_json();

/// Build the `--accord-probe` JSON document (`schema_version: 1`).
std::string probe_json();

/// Print `--accord-capabilities` JSON to stdout and return 0.
int print_capabilities();

/// Print `--accord-probe` JSON to stdout and return 0.
int print_probe();

/// Print CLI usage to stderr.
void print_usage();

/// Compute exact ACRD 0.6.0 `ReadyAck::capabilities` bitmask for a stage.
/// Never advertises `kCapNativeDraft` unless `(is_final_stage || (head_output && is_first_stage)) && has_native_drafter`.
uint64_t compute_stage_capabilities(
    bool is_first_stage,
    bool is_final_stage,
    bool has_native_drafter,
    bool has_tokenizer,
    bool head_output = false);

/// Resolve effective `draft_conf` honoring explicit CLI `--draft-conf` over `STRATA_DRAFT_CONF`
/// env fallback (defaulting to `cli_val` when neither is set). Rejects out-of-range `[0.0, 1.0]` values.
bool resolve_draft_conf(
    bool cli_set,
    double cli_val,
    const char* env_val,
    double& out_val,
    std::string& err);

/// Return the assistant-turn thinking suffix for `<|im_start|>`/`<|im_end|>` templates
/// (`enable_thinking`: `-1` unset/`null` or `0` off -> closed empty `<think>\n\n</think>\n\n`,
/// `1` on -> `<think>\n`).
std::string format_im_thinking_suffix(
    int enable_thinking,
    bool has_think_template,
    bool has_think_tok,
    bool has_end_think_tok);

/// Resolve effective host resident expert budget (GiB) honoring `--ssd-experts`,
/// explicit `--resident-budget-gib`, and `accord up`'s `--memory-cap-bytes`.
double resolve_effective_resident_budget_gib(
    bool ssd_experts,
    double resident_budget_gib,
    uint64_t memory_cap_bytes);

/// Query total VRAM bytes on CUDA device `device` (returns 0 if unavailable).
uint64_t query_gpu_total_vram_bytes(int32_t device);

/// Return the effective GPU device list (`gpu_devices` if explicitly provided, else `{gpu_device}`).
std::vector<int32_t> effective_gpu_devices(const WorkerCliOptions& opt);

/// Parse `accord-engine-strata` CLI arguments into `out`.
/// Returns true on success; on failure populates `err` and returns false.
bool parse_worker_cli(
    int argc,
    const char* const* argv,
    WorkerCliOptions& out,
    std::string& err);

} // namespace strata::accord
