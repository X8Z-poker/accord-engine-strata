# Upstream `Strata` Synchronization Guide (`accord-engine-strata`)

This repository tracks verified stable releases of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License) with a thin, isolated `Accord` `ACRD 0.6.0` (C-ABI v4) integration layer.

- **Current upstream base**: `v0.2.32` / engine `0.1.81`.
- **Sync cadence**: Do not chase daily upstream commits. Stay pinned on a verified release and merge selectively when a desired new model architecture, bug fix, or performance improvement lands.

---

## Patch Footprint

1. **Self-contained Accord adapter (`engine/src/accord/`)**:
   - `acrd_worker.cpp`: `accord-wire-c` server loop, Stage PP (`TailOutput` and same-process `HeadOutput`), and CLI entry point.
   - `acrd_remote_experts.{hpp,cpp}`: Expert Fabric host client (`op = 24..=27`), `KEEP_EXISTING` reuse, turn-boundary swaps, and remote prefill.
   - `strata_runtime.{hpp,cpp}`: Runtime glue bridging Strata engine sessions, `vram_reserve`, pinned host RAM, and `STRATA_PCIE_FAST_LINK` auto-suppression with remote experts.
   - `auto_pack.{hpp,cpp}`: Automatic GGUF-to-Strata-native pack preparation.
   - `cli_caps.{hpp,cpp}`: `--accord-capabilities` and `--accord-probe` JSON reporting.
   - `spec_adapt_helpers.hpp`: Speculative decoding and adaptation helpers.
   - Unit & loopback tests: `auto_pack_test.cpp`, `strata_runtime_test.cpp`, `turn_swap_loopback_test.cpp`, `remote_prefill_loopback_test.cpp`, `remote_reconnect_loopback_test.cpp`.
2. **Build hook**:
   - `engine/cmake/accord_strata.cmake` (included via a 2-line hook in `engine/cmake/strata_gpu_engine.cmake`).
3. **Minimal upstream engine hooks**:
   - Stage boundary hooks (incoming/outgoing hidden states and feature taps) and remote expert routing dispatch inside `engine/include/strata/` and `engine/src/`.
   - Keep default single-machine `Strata` behavior and upstream compute kernels intact.
4. **Repository docs and metadata**:
   - `ACCORD_PLUGIN_README.md`, `ACCORD_PLUGIN_README.ja.md`, `UPSTREAM_SYNC.md`, `README.md` (prepended fork banner), `AGENTS.md` (prepended fork notice), `.github/CONTRIBUTING.md` (prepended fork notice), `.github/SECURITY.md`, `.github/FUNDING.yml`. Keep these on rebase/merge.

---

## Merge / Rebase Checklist

1. Fetch upstream `Niko1221/Strata` tags and create a staging branch.
2. Merge the target upstream release tag, preserving `engine/src/accord/`, `engine/cmake/accord_strata.cmake`, and fork documentation headers.
3. Verify the 2-line `accord_strata.cmake` include in `engine/cmake/strata_gpu_engine.cmake` and any thin stage/remote-expert hooks still align with upstream signatures.
4. Check for any new upstream flags that interact with remote EP (for example, verify `STRATA_PCIE_FAST_LINK=1` remains suppressed when remote experts are active).
5. Build and test outside the repository tree:
   - `cmake --build <build> --target accord-engine-strata accord_strata_unit_tests accord_strata_auto_pack_test accord_strata_runtime_test`
   - `ctest --test-dir <build> -R "accord_strata_" --output-on-failure`
   - Run `accord_turn_swap_loopback_test <path-to-accord-expert-worker>` and `accord_remote_prefill_loopback_test <path-to-accord-expert-worker>` (or set `ACCORD_EXPERT_WORKER_EXE`; both exit `2` if omitted).
   - Verify `accord-engine-strata --accord-capabilities` and `--accord-probe`.
   - Run live 2-host sanity checks (PP `HeadOutput` and EP against `accord-engine-llamacpp --accord-expert-worker`).
   - Verify MIT license compliance and zero private IP or personal path leaks.
