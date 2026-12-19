// SPDX-License-Identifier: MIT
#pragma once
#include <string>
#include <vector>

namespace strata::accord {

struct ResolvedPack {
    std::string pack_dir;          // Directory containing index.txt, dense.bin, native_experts.txt
    std::string native_shard1;     // First GGUF shard path
    std::vector<std::string> shards; // All GGUF shards in order
    std::string dense_split_gguf;  // Optional companion GGUF holding split attn_qkv/attn_gate (empty if none)
    std::string ple_gguf;          // GGUF shard holding PLE table (if present)
    std::string dflash2_pack;      // Resolved DF2P v1 pack path (empty if none)
    std::string mtp_dir;           // Resolved MTP runtime dir (dense.{bin,txt}, experts.{bin,txt})
    std::string draft_vocab_file;  // Optional draft_vocab.bin path (empty -> full head / native)
    bool auto_generated = false;
};

struct PackResolveOptions {
    std::string model_gguf;        // --model / --slice path (may be shard 1 or single GGUF)
    std::string explicit_pack;     // --pack DIR (optional)
    std::string explicit_dflash2;  // --draft-model PATH (may be DF2P pack OR DFlash2 GGUF!)
    bool want_mtp = false;         // True when MTP drafter is requested (extracts blk.<trunk> if no --mtp)
    std::string explicit_mtp_dir;  // --mtp DIR (optional pre-converted runtime dir)
    std::string explicit_mtp_gguf; // Optional companion MTP GGUF path (e.g. --drafter mtp --draft-model)
    std::string explicit_vocab;    // --draft-vocab PATH (optional)
    std::string cache_root;        // Cache dir for auto-generated native packs / DF2P / MTP packs
};

/// Resolve pack_dir & dflash2_pack.
/// 1. If explicit_pack is non-empty and valid (index.txt + native_experts.txt), use it.
/// 2. Else probe sibling/cache dirs (and STRATA_PACK_DIR env) for a matching pack.
/// 3. Else generate a zero-expert-copy lightweight native pack (index.txt + dense.bin +
///    native_experts.txt referencing model GGUF spans directly — 0 bytes of routed experts copied!)
///    atomically into cache_root/<model-fingerprint>/.
/// 4. If explicit_dflash2 is a GGUF (magic "GGUF") rather than "DF2P", convert it once into
///    cache_root/<dflash2-fingerprint>.df2p (DF2P v1 format matching Dflash2Drafter::load!).
bool resolve_or_build_pack(const PackResolveOptions& opt, ResolvedPack& out, std::string& err);

/// Validate that an existing pack directory contains valid index.txt, dense.bin, and
/// native_experts.txt whose tensor shapes and expert GGUF spans match `shards`.
bool validate_pack_matches_model(const std::string& pack_dir,
                                 const std::vector<std::string>& shards,
                                 std::string& err);

/// Convert a DFlash2 GGUF (Q4_0 / Q8_0 / BF16 / F16 / F32) atomically into a DF2P v1 pack
/// compatible with strata::core::Dflash2Drafter::load.
bool convert_dflash2_gguf_to_df2p(const std::string& gguf_path,
                                  const std::string& out_df2p_path,
                                  std::string& err);

/// True iff `ggml_type` is accepted by Strata's native MTP gate/up expert kernels (excluding NVFP4).
bool is_mtp_native_gu_type(uint32_t ggml_type);

/// True iff `ggml_type` is accepted by Strata's native MTP down expert kernels (excluding NVFP4).
bool is_mtp_native_d_type(uint32_t ggml_type);

/// Validate an MTP runtime directory (`dense.bin`, `dense.txt`, `experts.bin`, `experts.txt`).
bool validate_mtp_rt_dir(const std::string& rt_dir, std::string& err);

/// Extract an embedded or standalone MTP block (`blk.<trunk>.*`, e.g. `blk.40.*` on Qwen4-35B-A3B)
/// from GGUF shard(s) atomically into an MTP runtime directory compatible with `MtpDrafter::load`.
bool build_mtp_rt_from_gguf(const std::vector<std::string>& shards,
                            const std::string& out_dir,
                            std::string& err);

} // namespace strata::accord
