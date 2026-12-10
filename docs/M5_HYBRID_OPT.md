# Apple Silicon M5 (32 GB) Hybrid Optimizations (`m5-hybrid-opt`)

Built on top of `stereosurfer-qwen4-loop-mtp` (`2cc5118`), this branch targets high-throughput, long-context serving of **Qwen4-35B-A3B (`Looped T=3`, 72 effective layers + `affine4` QSA KV + `DFlash2 b=4` + SSD PLE)** on 32 GB Apple Silicon Macs (benchmarked on MacBook Pro M5, 10-core GPU `applegpu_g17g`, `153.6 GB/s`, `26.5 GB` default memory guard + `2 GB` hot cache).

All optimizations preserve **4/4 greedy SHA-256 bit-exact parity** with zero custom model weight forks.

## Summary of Changes (`M0` through `M2.6`)

1. **Packed 80B `F_NOCACHE` PLE Reader (`omlx/custom_kernels/ple_staging/`):**
   - Standalone C++17 / nanobind / MLX extension (`0` Metal shaders) using `O_RDONLY + F_NOCACHE + F_RDAHEAD=0`, 64-stripe `96 MiB` 4-way clock LRU, 8-thread `::pread`, ARM NEON bit-exact BF16 unpacking, fork-safe `shared_mutex` close, and prefill-only (`S > 8`) L0 async prefetch.
   - Eliminates `12.8 GB` `mmap` page-cache (UBC) thrashing when `ple_packed_80b.bin` is present in the model directory; falls back transparently to standard mmap PLE if absent.
2. **Lazy `F_NOCACHE` Vision Tower (`qwen4_exp.py`):**
   - Drops 333 `vision_tower` tensors at load (`-840 MB` idle wired RAM), streams weights on demand with `F_NOCACHE` (`~330 ms` first image, `0 ms` cached follow-up), and evicts after a `60s` idle TTL without calling `mx.clear_cache()` from the background timer thread.
3. **In-Register `affine4` Metal NAX QSA + `256K` `ulong` Top-K (`qsa_nax.py`, `qsa_fast.py`):**
   - Dequantizes packed 4-bit KV (`group_size=32/64`) in registers inside the M5 NAX kernel (`12/12` `bit_exact=True, max_diff=0` vs BF16 NAX, `0 MB` temp BF16 KV, `min_rows=3`).
   - Lifts `_DECODE_SELECT_MAX_PER_THREAD` to `64` with 64-bit `ulong` `hits`/`ties` bitmasks so single-launch block selection stays bit-exact up to `256K` tokens (removing the `128K+1` fallback cliff).
4. **Compacted QSA Indexer & Native `affine4` `7/9-Tuple` SSD APC (`language.py`, `type_handlers.py`, `paged_ssd_cache.py`):**
   - Prunes raw `_index_keys` beyond a 32-token rollback window (`-1.28 GB` at `256K`), with atomic aligned trim protection and full `B >= 2` continuous-batching (`to_batch` / `extend` / `merge` / `extract` / `_BatchPooledBank.join`) support.
   - Persists quantized QSA APC blocks natively as `7/9-tuple` packed 4-bit blocks (`~25 MB` per 2048-token block, `~3x` smaller than BF16 APC, zero re-quantization on restore) under cache revision `qsa-native-q4-1` (backward-compatible with legacy `3/4/5-tuple` BF16 blocks).
5. **Memory Guard Calibration, Adaptive `hot_cache` Release & GDN Checkpoint Stride (`memory_monitor.py`, `scheduler.py`, `engine_pool.py`, `process_memory_enforcer.py`, `prefix_cache.py`):**
   - Calibrates compacted QSA KV (`12.69 KB/tok`) and in-register NAX Q4 transient estimates.
   - Releases unprotected `hot_cache` blocks under `adaptive_prefill_throttle` when single-model or `current >= target`, supports partial eviction, and drops the `512 MiB` reservation slack to `0` when `used == 0`.
   - Adds `OMLX_GDN_CHECKPOINT_STRIDE_BLOCKS=4` (under `_gdn_split_active()` only) with mandatory `2K`, system-prefix, and terminal full-block checkpoints (`0` walkback on full-prompt reuse, `~3x` fewer GDN sidecars on SSD).
6. **Looped Trunk & DFlash2 Hygiene (`loop.py`, `dflash/__init__.py`):**
   - Shapeless `@mx.compile` for `LoopAdapter`, global `_EAGER_DISPATCH` counter, and `OMLX_DFLASH_LM_HEAD_BITS` defaulting to `0` (shared target 6-bit `lm_head`, `-273 MB` wired RAM with higher Turkish acceptance than 4-bit draft head).

## Measured Results (MacBook Pro M5, 32 GB, Default `26.5 GB` Guard + `2 GB hot_cache`)

| Metric (`Qwen4-35B-A3B-OBLITERATED`, `T=3` 72L + `affine4` + `DFlash2 b=4`) | Base (`2cc5118`) | `m5-hybrid-opt` (`34bd4b8`) | Delta |
|---|---:|---:|---|
| 4-prompt avg decode (`256 tok`, greedy) | `28.95 tok/s` | **`32.89 tok/s`** | **`+13.6%`** (`4/4` SHA-256, `116-121 GB/s` DRAM) |
| 4-prompt NVMe reads | `2,886.6 MB` | **`473.4 MB`** | **`-83.6%`** (`0 mmap`) |
| Resident wired GPU RAM (idle) | `~22.14 GB` | **`20.93 GB`** (stock `20.78 GB`) | **`-1.21 GB`** |
| KV / SSD APC block footprint | `40.92 KB/tok` (`~73 MB`/2048) | **`12.69 KB/tok`** (**`25 MB`** / 2048) | **`-69.0%`** KV / `~3x` smaller APC |
| `46.3K` cold prefill | `171.8s` (`271.5 tok/s`, M1) | **`56.1s` (`826.6 tok/s`)** | **`3.04x`** faster |
| `76.7K` cold / warm SSD (`26.5 GB / 2 GB`) | HTTP 400 | **`97.95s` (`782.6 tok/s`) / `2.45s` (`75.8K` cached)** | `248.6 ms` reconstruct, `0` walkback |
| `100.0K` cold / warm SSD (`26.5 GB / 2 GB`) | HTTP 400 | **`153.68s` (`650.9 tok/s`) / `4.73s` (`98.3K` cached)** | Peak `24.3 / 24.7 GB`, `762.7 ms` reconstruct |
| `148.9K` (`>128K`) cold right after `76.7K` | HTTP 400 | **`215.95s` (`689.6 tok/s`, peak `24.6 GB`)** | `1.43 GB` auto `hot_cache` eviction, `13.3 tok/s` decode |

## Building Custom Kernels

```bash
OMLX_WITH_CUSTOM_KERNEL=1 pip install -e . --no-build-isolation
```

## Runtime Feature Flags (all default-enabled unless noted)

- `OMLX_PLE_PACKED=1` / `OMLX_PLE_L0_PREFETCH=1` (`0` to disable)
- `OMLX_LAZY_VISION=1` / `OMLX_LAZY_VISION_TTL=60`
- `OMLX_QSA_NAX_Q4=1` / `OMLX_QSA_COMPACT_INDEXER=1` / `OMLX_QSA_NATIVE_APC=1`
- `OMLX_GDN_CHECKPOINT_STRIDE_BLOCKS=4` (`1` for every-block GDN sidecars)
- `OMLX_DFLASH_LM_HEAD_BITS=0` (`4` for optional draft-only 4-bit `lm_head`)
