# oMLX (`m5-hybrid-opt`)

Apple Silicon 32 GB hybrid optimization fork of [jundot/omlx](https://github.com/jundot/omlx), merged with upstream **`v0.8.10.dev1`** (`jundot/omlx@3c6dee19`) on **`MLX 0.33.0`** and retaining all `m5-hybrid-opt` optimizations (including Qwen4 Looped `T=3` support originally from [stereosurfer/omlx](https://github.com/stereosurfer/omlx)).

This single branch focuses on fast, long-context, panic-safe serving of **Qwen4-35B-A3B (`Looped T=3`, `affine4` QSA KV + Lightning MTP / DFlash2 + SSD PLE)** and **Inkling 2 (`Zero-Cool-Mini`)** on 32 GB unified memory Macs without custom model weight forks and without relaxing the default `26.5 GB` memory guard or `2 GB` hot cache.

Detailed implementation notes: [docs/M5_HYBRID_OPT.md](docs/M5_HYBRID_OPT.md).

---

## Measured Results (MacBook Pro M5, 32 GB, `28 Dec 2026`)

Hardware: Apple M5 (`Mac17,2`, 10-core GPU `applegpu_g17g`, `153.6 GB/s`, 32 GB unified memory, `iogpu.wired_limit_mb=28672`, **MLX `0.33.0`**).
Server profile: default `--memory-guard-gb 26.5 --hot-cache-max-size 2GB`, `affine4` 4-bit KV, `OMLX_PLE_PACKED=1`, `OMLX_LAZY_VISION=1`, `OMLX_SUFFIX_SAM=1`.

| Benchmark / Model | `0.8.6rc2` (`mlx 0.32.5`) | `0.8.10.dev1` + `m5-hybrid-opt` (`mlx 0.33.0`) | Notes |
|---|---:|---:|---|
| `Cyber-Frost-35B-oQ4e-mtp` (`math` / `python` / `tr_law`) | `40.96 / 40.30 / 31.13 tok/s` | **`41.54 / 42.42 / 29.69 tok/s`** | `21.94 GiB`, `T=3` looped |
| `Swift-Qwen4-35B-A3B-oQ4e-mtp` (`math` / `python` / `tr_law`) | `62.12 / 59.24 / 51.17 tok/s` | **`53.35 / 51.30 / 50.43 tok/s`** | `21.92 GiB`, Lightning MTP |
| `Zero-Cool-Mini` (`math` / `python` / `tr_law`) | `36.41 / 28.07 / 25.43 tok/s` | **`32.50 / 24.24 / 19.61 tok/s`** | `20.40 GiB`, bundled DSpark |
| `context_copy` `greedy_t0` (`p=7003, c=1200`) | `66.95 tok/s` | **`64.29 tok/s`** | `copy=1107/1117`, `anchor=4/4` |
| `context_copy` `sampled_t06` (`p=7003, c=1200`) | `66.54 tok/s` | **`67.14 tok/s`** | 16-row cap (`0` hard pressure) |
| `~72K` cold prefill (`Cyber-Frost`) | `45.74s` (`1529.7 tok/s`, `69.9K`) | **`47.80s` (`1504.2 tok/s`, `71.9K`)** | Peak `23.6 GB`, needle `OK` |
| `~72K` warm SSD APC (`Cyber-Frost`) | `0.79s` (`69632` cached) | **`0.88s` (`71680` cached)** | `10.27 GB/s` SSD read, needle `OK` |
| Anthropic `/v1/messages` tool-calling | - | **`2/2 PASS`** | Empty `tool_result` + `})]` arg |

`ple_staging` (`ple_packed_80b.bin`) achieved a **`94.8%` LRU hit rate** across `1,246,208` row lookups (`1.69 MB` logical reads, `0 mmap`) during the `Cyber-Frost` copy + `71.9K` APC + tool-calling run.

---

## Key Optimizations & Safety Fixes

- **Packed 80B `F_NOCACHE` PLE Reader (`omlx/custom_kernels/ple_staging/`):** C++20 / nanobind / MLX extension using `O_RDONLY + F_NOCACHE + F_RDAHEAD=0`, 64-stripe `96 MiB` 4-way clock LRU, 8-thread `::pread`, ARM NEON bit-exact BF16 unpacking, fork-safe `shared_mutex` close, and prefill-only (`S > 8`) L0 async prefetch.
- **Lazy `F_NOCACHE` Vision Tower (`qwen4_exp.py`):** Drops 333 `vision_tower` weights at load (`0 MB` idle wired RAM), loads on demand via `F_NOCACHE`, and releases after a `60s` idle TTL.
- **C++ Blumer Suffix Automaton Context Copy (`omlx/custom_kernels/suffix_sam/libomlx_sam.dylib`):** `SamContextCopy` (`OMLX_SUFFIX_SAM=1`) with cross-turn `SessionRingBank` and post-draft anchor extension (`anchor=4/4` on live copy benchmark).
- **Hybrid GDN Prefill (`qwen35_gdn_chunked.py`):** Uses FP32-exact `gated_delta_blocks` for `T < 2048` and switches to MLX `0.33.0` native `mx.fast.gated_delta_update` (NAX, ~2x faster at `T=8192`) for `T >= 2048` (`impl="auto"`).
- **In-Register `affine4` Metal NAX QSA + `256K` `ulong` Top-K (`qsa_nax.py`, `qsa_fast.py`):** In-register 4-bit KV dequantization, `256K` singleton single-launch top-k (`_DECODE_SELECT_MAX_PER_THREAD=64`), and `128K+` batch `_IndependentKV` fallback.
- **Compacted QSA Indexer & Native `affine4` `7/9-Tuple` SSD APC (`language.py`, `type_handlers.py`, `paged_ssd_cache.py`):** 32-token rollback window with `_BatchPooledBank.compacted` per-row raw-prefix tracking, native packed `7/9-tuple` SSD APC (`qsa-native-q4-1`), and `OMLX_GDN_CHECKPOINT_STRIDE_BLOCKS=4`.
- **32 GB Panic-Safety Fixes (`language.py`, `process_memory_enforcer.py`):**
  - Caps Qwen4 `_omlx_mtp_wide_copy_rows` to `16` (`MAX_COPY=15`) when running in SSD-PLE (`"mmap"`) or looped (`loop is not None`) mode, preventing `S=256` wide-copy Metal buffers from spiking wired RAM on 32 GB Macs (override via `OMLX_QWEN4_WIDE_COPY_ROWS`).
  - Clamps `ProcessMemoryEnforcer._get_abort_limit_bytes()` to `memory_guard_custom_ceiling_bytes` on the `custom` tier so emergency abort/unload enforces the user-pinned ceiling (`26.5 GB`) instead of waiting for `metal_cap + cpu` (`29.5 GB`).

---

## Install & Build

Requires macOS on Apple Silicon, Python `3.11-3.13`, `mlx==0.33.0`, and Xcode Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`):

```bash
git clone -b m5-hybrid-opt https://github.com/afsozer/omlx.git
cd omlx
OMLX_WITH_CUSTOM_KERNEL=1 pip install -e . --no-build-isolation
```

To run the server with the default 32 GB Mac profile:

```bash
omlx serve --host 127.0.0.1 --port 8000 --hot-cache-max-size 2GB --memory-guard-gb 26.5
```

## Runtime Feature Flags

| Flag | Default | Purpose |
|---|---:|---|
| `OMLX_PLE_PACKED` | `1` | Packed 80B `F_NOCACHE` PLE reader when `ple_packed_80b.bin` exists |
| `OMLX_PLE_L0_PREFETCH` | `1` | Async L0 PLE prefetch during prefill (`S > 8`) |
| `OMLX_LAZY_VISION` | `1` | Lazy `F_NOCACHE` `vision_tower` (`OMLX_LAZY_VISION_TTL=60`) |
| `OMLX_SUFFIX_SAM` | `1` | Native C++ Blumer Suffix Automaton context-copy drafter |
| `OMLX_QSA_NAX_Q4` | `1` | In-register `affine4` Metal NAX QSA kernel (`min_rows=3`) |
| `OMLX_QSA_COMPACT_INDEXER` | `1` | Compacted 4:1 pooled QSA indexer with 32-token rollback window |
| `OMLX_QSA_NATIVE_APC` | `1` | Native `affine4`/`affine8` `7/9-tuple` SSD prefix cache |
| `OMLX_QWEN4_WIDE_COPY_ROWS` | auto (`16` SSD-PLE/looped, `512` resident) | Verify window cap for wide context-copy escalation |
| `OMLX_GDN_CHECKPOINT_STRIDE_BLOCKS` | `4` | Split-GDN sidecar stride (`1` writes every 2048-token block) |
| `OMLX_DFLASH_LM_HEAD_BITS` | `0` | `0` shares target 6-bit `lm_head`, `4` creates optional draft-only 4-bit head |

---

## Credits & License

Fork of **[jundot/omlx](https://github.com/jundot/omlx)** (Apache 2.0), with Qwen4 Looped `T=3` and bit-exact DFlash2 foundations from **[stereosurfer/omlx](https://github.com/stereosurfer/omlx)**.
