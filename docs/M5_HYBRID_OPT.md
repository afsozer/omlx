# Apple Silicon M5 (32 GB) Hybrid Optimizations (`m5-hybrid-opt`)

Merged with upstream **`jundot/omlx` `v0.8.10.dev1`** (`3c6dee19`) on **`MLX 0.33.0`**, this single branch targets fast, long-context, panic-safe serving of **Qwen4-35B-A3B (`Looped T=3`, `affine4` QSA KV + Lightning MTP / DFlash2 + SSD PLE)** and **Inkling 2 (`Zero-Cool-Mini`)** on 32 GB Apple Silicon Macs (benchmarked on MacBook Pro M5, 10-core GPU `applegpu_g17g`, `153.6 GB/s`, `26.5 GB` default memory guard + `2 GB` hot cache, `iogpu.wired_limit_mb=28672`).

## Summary of Components

1. **Packed 80B `F_NOCACHE` PLE Reader (`omlx/custom_kernels/ple_staging/`):**
   - Standalone C++ / nanobind / MLX extension using `O_RDONLY + F_NOCACHE + F_RDAHEAD=0`, 64-stripe `96 MiB` 4-way clock LRU, 8-thread `::pread`, ARM NEON bit-exact BF16 unpacking, fork-safe `shared_mutex` close, and prefill-only (`S > 8`) L0 async prefetch.
   - Falls back transparently to standard mmap PLE when `ple_packed_80b.bin` is absent.
2. **Lazy `F_NOCACHE` Vision Tower (`qwen4_exp.py`):**
   - Drops 333 `vision_tower` tensors at load (`0 MB` idle wired RAM), streams weights on demand with `F_NOCACHE`, and evicts after a `60s` idle TTL without calling `mx.clear_cache()` from a background timer thread.
3. **Native C++ Blumer Suffix Automaton (`omlx/custom_kernels/suffix_sam/libomlx_sam.dylib`):**
   - Replaces stock 3-gram numpy lookup with `SamContextCopy` (`OMLX_SUFFIX_SAM=1`), adding cross-turn `SessionRingBank` and post-draft anchor extension (`anchor=4/4` on live copy tests).
4. **Hybrid GDN Prefill (`omlx/patches/qwen35_gdn_chunked.py`):**
   - `impl="auto"` routes `T < 2048` to FP32-exact `gated_delta_blocks` (`3e-5` rel err) and `T >= 2048` to MLX `0.33.0` native `mx.fast.gated_delta_update` (NAX, `6.31 ms` vs `13.03 ms` for `(16,32)` at `T=8192`).
5. **In-Register `affine4` Metal NAX QSA + `256K` `ulong` Top-K (`qsa_nax.py`, `qsa_fast.py`):**
   - In-register 4-bit KV dequantization (`group_size=32/64`, `min_rows=3`).
   - Singleton `_DECODE_SELECT_MAX_PER_THREAD = 64` (256K single-launch top-k) while capping `B >= 2` batches at `32 * 1024` blocks so `128K+` batches use `_IndependentKV` and `long_batch_attention`.
6. **Compacted QSA Indexer & Native `affine4` `7/9-Tuple` SSD APC (`language.py`, `type_handlers.py`, `paged_ssd_cache.py`):**
   - 32-token rollback window with atomic aligned trim protection and `_BatchPooledBank.compacted` per-row raw-prefix tracking for continuous batching (`test_mlx_lm_mtp_patch.py` `471/471`, `test_qwen4_qsa_decode_gather.py` `182/182`).
   - Native `7/9-tuple` packed 4-bit SSD APC (`qsa-native-q4-1`) and `OMLX_GDN_CHECKPOINT_STRIDE_BLOCKS=4`.
7. **32 GB Memory-Safety Fixes (`language.py`, `process_memory_enforcer.py`):**
   - `LanguageModel._omlx_mtp_wide_copy_rows` is now a property returning `16` (`MAX_COPY=15`) when `_PLE_RUNTIME_MODE == "mmap"` or `self.model.loop is not None` (and `512` for resident non-looped targets, overridable via `OMLX_QWEN4_WIDE_COPY_ROWS`). This prevents upstream `0.8.10`'s `S=256` wide-copy verify window from spiking wired Metal memory above `27.7 GB` on 32 GB Macs during sampled context copy.
   - `ProcessMemoryEnforcer._get_abort_limit_bytes()` now includes `self._memory_guard_custom_ceiling_bytes` when `memory_guard_tier == "custom"`, so the abort/emergency cap matches the user-pinned ceiling (`26.5 GB`) instead of `min(static, metal_cap + cpu)`.

## Verification (`28 Dec 2026`, `MLX 0.33.0`, MacBook Pro M5 32 GB)

- **Native extensions built (7):** `attention`, `lowbit`, `oqh`, `quant_matmul` (incl. `omlx_quant_matmul_kernels_nax.metallib`, `4.31 MiB`), `sparse_index`, `ple_staging`, `suffix_sam/libomlx_sam.dylib`.
- **Unit & invariant checks:** `test_hybrid_invariants.py` (`6/6`), `test_process_memory_enforcer.py` (`8/8` targeted abort/custom tests), `test_scheduler_prefill_memory_guard.py` (`52/52`), `test_mlx_lm_mtp_patch.py` (`471/471` with `OMLX_SUFFIX_SAM=0`; `24/24` wide/copy after safety patch), `test_qwen4_qsa_decode_gather.py` (`182/182`), `test_qwen4_verify_attention_rows.py` (`29/29`), `test_qwen35_gdn_prefill.py` (`29/29`).
- **Live server (`26.5 GB` custom guard, `2 GB` hot cache, `0` hard-pressure events):**

| Benchmark / Model | `0.8.6rc2` (`mlx 0.32.5`) | `0.8.10.dev1` + `m5-hybrid-opt` (`mlx 0.33.0`) |
|---|---:|---:|
| `Cyber-Frost-35B-oQ4e-mtp` (`math` / `python` / `tr_law`) | `40.96 / 40.30 / 31.13 tok/s` (`21.94 GiB`) | `41.54 / 42.42 / 29.69 tok/s` (`21.94 GiB`) |
| `Swift-Qwen4-35B-A3B-oQ4e-mtp` (`math` / `python` / `tr_law`) | `62.12 / 59.24 / 51.17 tok/s` (`21.92 GiB`) | `53.35 / 51.30 / 50.43 tok/s` (`21.92 GiB`) |
| `Zero-Cool-Mini` (`math` / `python` / `tr_law`) | `36.41 / 28.07 / 25.43 tok/s` (`20.40 GiB`) | `32.50 / 24.24 / 19.61 tok/s` (`20.40 GiB`) |
| `context_copy` `greedy_t0` (`p=7003, c=1200`) | `66.95 tok/s` | `64.29 tok/s` (`copy=1107/1117`, `anchor=4/4`) |
| `context_copy` `sampled_t06` (`p=7003, c=1200`) | `66.54 tok/s` | `67.14 tok/s` (`16-row` cap, peak `24.5 GB`) |
| `~72K` cold prefill (`Cyber-Frost`) | `45.74s` (`1529.7 tok/s`, `69.9K`) | `47.80s` (`1504.2 tok/s`, `71.9K`, needle `OK`) |
| `~72K` warm SSD APC (`Cyber-Frost`) | `0.79s` (`69632` cached) | `0.88s` (`71680` cached, `10.27 GB/s`, needle `OK`) |
| Anthropic `/v1/messages` tool-calling | - | `2/2 PASS` (empty `tool_result` + `})]` arg) |

## Building Custom Kernels

```bash
OMLX_WITH_CUSTOM_KERNEL=1 pip install -e . --no-build-isolation
```

Note on macOS 27 Python venvs: when updating `mlx` / `mlx-metal`, use `pip install --no-deps mlx==0.33.0 mlx-metal==0.33.0` after removing only the old `mlx` package directories so source-built Rust extensions (`tokenizers`, `tiktoken`, `pydantic-core`, `rpds-py`) are not overwritten.

## Runtime Feature Flags

- `OMLX_PLE_PACKED=1` / `OMLX_PLE_L0_PREFETCH=1`
- `OMLX_LAZY_VISION=1` / `OMLX_LAZY_VISION_TTL=60`
- `OMLX_SUFFIX_SAM=1` / `OMLX_SAM_SESSION_RING=1` / `OMLX_SAM_ANCHOR_EXTEND=1`
- `OMLX_QSA_NAX_Q4=1` / `OMLX_QSA_COMPACT_INDEXER=1` / `OMLX_QSA_NATIVE_APC=1`
- `OMLX_QWEN4_WIDE_COPY_ROWS` (unset = `16` for SSD-PLE/looped Qwen4, `512` for resident non-looped)
- `OMLX_GDN_CHECKPOINT_STRIDE_BLOCKS=4`
- `OMLX_DFLASH_LM_HEAD_BITS=0`
