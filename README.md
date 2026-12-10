# oMLX (`m5-hybrid-opt`)

Apple Silicon 32 GB hybrid optimization fork of [jundot/omlx](https://github.com/jundot/omlx), built on top of [stereosurfer/omlx](https://github.com/stereosurfer/omlx) (`stereosurfer-qwen4-loop-mtp`, commit `2cc5118`).

This branch focuses on fast, bit-exact, long-context serving of **Qwen4-35B-A3B (`Looped T=3`, 72 effective layers + `affine4` QSA KV + `DFlash2 b=4` + SSD PLE)** on 32 GB unified memory Macs without custom model weight forks and without relaxing the default `26.5 GB` memory guard or `2 GB` hot cache.

Full change history against the base branch: [compare/stereosurfer-qwen4-loop-mtp...m5-hybrid-opt](https://github.com/afsozer/omlx/compare/stereosurfer-qwen4-loop-mtp...m5-hybrid-opt). Detailed implementation notes: [docs/M5_HYBRID_OPT.md](docs/M5_HYBRID_OPT.md).

---

## Measured Results (MacBook Pro M5, 32 GB)

Hardware: Apple M5 (`Mac17,2`, 10-core GPU `applegpu_g17g`, `153.6 GB/s`, 32 GB unified memory, `iogpu.wired_limit_mb=28672`, MLX `0.32.5`).
Model: `Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp` (`Looped T=3`, `affine4` KV, `DFlash2 b=4`, greedy `temperature=0`, default `--memory-guard-gb 26.5 --hot-cache-max-size 2GB`).

| Benchmark / Metric | Base (`2cc5118`) | `m5-hybrid-opt` | Improvement |
|---|---:|---:|---|
| 4-prompt avg decode (`256 tok`, greedy) | `28.95 tok/s` | **`32.89 tok/s`** | **`+13.6%`** (`4/4` SHA-256 exact, `116-121 GB/s` DRAM) |
| 4-prompt NVMe disk reads | `2,886.6 MB` | **`473.4 MB`** | **`-83.6%`** (`0 mmap`, no UBC thrashing) |
| Idle wired GPU RAM | `~22.14 GB` | **`20.93 GB`** (stock `20.78 GB`) | **`-1.21 GB`** |
| KV / SSD APC block size | `40.92 KB/tok` (`~73 MB` / 2048 tok) | **`12.69 KB/tok`** (**`25 MB`** / 2048 tok) | **`-69.0%`** KV / `~3x` smaller APC blocks |
| `46.3K` cold prefill | `171.8s` (`271.5 tok/s`, M1) | **`56.1s` (`826.6 tok/s`)** | **`3.04x`** faster |
| `76.7K` cold / warm SSD (`26.5 GB / 2 GB`) | HTTP 400 | **`97.95s` (`782.6 tok/s`) / `2.45s` (`75.8K` cached)** | `248.6 ms` reconstruct, `0` walkback, `31.3K tok/s` eff. |
| `100.0K` cold / warm SSD (`26.5 GB / 2 GB`) | HTTP 400 | **`153.68s` (`650.9 tok/s`) / `4.73s` (`98.3K` cached)** | Peak `24.3 / 24.7 GB`, `762.7 ms` reconstruct, `15.9 tok/s` decode |
| `148.9K` (`>128K`) cold right after `76.7K` | HTTP 400 | **`215.95s` (`689.6 tok/s`, peak `24.6 GB`)** | `1.43 GB` auto `hot_cache` eviction, `13.3 tok/s` decode |

Across the combined `76.7K + B=2 + 148.9K` run (`225.6K` total cached tokens), total persistent SSD cache footprint stayed at **`6.8 GB`** (`37` GDN sidecars) and the packed PLE cache achieved a **`99.2%` LRU hit rate** across `6.78M` row lookups (`1.64 MB` logical reads).

---

## Key Optimizations

- **Packed 80B `F_NOCACHE` PLE Reader (`omlx/custom_kernels/ple_staging/`):** Standalone C++20 / nanobind / MLX extension using `O_RDONLY + F_NOCACHE + F_RDAHEAD=0`, a 64-stripe `96 MiB` 4-way clock LRU, 8-thread `::pread`, ARM NEON bit-exact BF16 unpacking, fork-safe `shared_mutex` close, and prefill-only (`S > 8`) L0 async prefetch. Activates automatically when `ple_packed_80b.bin` is present in the model directory and falls back transparently to standard mmap PLE otherwise.
- **Lazy `F_NOCACHE` Vision Tower (`qwen4_exp.py`):** Drops 333 `vision_tower` weights at load (`-840 MB` idle wired RAM), loads them on demand via `F_NOCACHE` (`~330 ms` cold image, `0 ms` warm hit), and releases them after a `60s` idle TTL without flushing the active text Metal buffer pool from a background thread.
- **In-Register `affine4` Metal NAX QSA + `256K` `ulong` Top-K (`qsa_nax.py`, `qsa_fast.py`):** Dequantizes packed 4-bit KV (`group_size=32/64`) inside registers on Apple Silicon NAX (`12/12` `bit_exact=True, max_diff=0` vs BF16 NAX, `0 MB` temporary BF16 KV, `min_rows=3`). Raises `_DECODE_SELECT_MAX_PER_THREAD` to `64` using 64-bit `ulong` bitmasks so single-launch top-k selection remains bit-exact up to `256K` tokens.
- **Compacted QSA Indexer & Native `affine4` `7/9-Tuple` SSD APC (`language.py`, `type_handlers.py`, `paged_ssd_cache.py`):** Prunes raw `_index_keys` beyond a 32-token rollback window (`-1.28 GB` at `256K`) with atomic aligned trim guards and full `B >= 2` continuous-batching (`to_batch` / `extend` / `merge` / `extract` / `_BatchPooledBank.join`) support. Stores quantized QSA blocks natively as packed `7/9-tuple` 4-bit blocks (`~25 MB` per 2048-token block, zero re-quantization on restore) under cache revision `qsa-native-q4-1`, while staying backward-compatible with legacy `3/4/5-tuple` BF16 blocks.
- **Memory Guard Calibration, Adaptive `hot_cache` Release & GDN Stride (`memory_monitor.py`, `scheduler.py`, `engine_pool.py`, `process_memory_enforcer.py`, `prefix_cache.py`):** Aligns compacted KV (`12.69 KB/tok`) and NAX Q4 transient estimates, evicts unprotected `hot_cache` blocks under `adaptive_prefill_throttle` when single-model or `current >= target` (with partial eviction and `0` slack when `used == 0`), and writes split-GDN checkpoints every `4` blocks plus mandatory `2K`, system-prefix, and terminal full-block boundaries (`0` walkback on full-prompt reuse, `~3x` smaller GDN sidecar footprint).
- **Looped Trunk & DFlash2 Tuning (`loop.py`, `dflash/__init__.py`):** Shapeless `@mx.compile` for `LoopAdapter`, global `_EAGER_DISPATCH` counter, and `OMLX_DFLASH_LM_HEAD_BITS=0` default (sharing the target 6-bit `lm_head` saves `273 MB` wired RAM and avoids draft acceptance drops on non-English text).

---

## Install & Build

Requires macOS on Apple Silicon, Python `3.11-3.13`, `mlx==0.32.5`, and full Xcode for native Metal/NAX kernels:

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

Every optimization can be toggled individually via environment variables:

| Flag | Default | Purpose |
|---|---:|---|
| `OMLX_PLE_PACKED` | `1` | Packed 80B `F_NOCACHE` PLE reader when `ple_packed_80b.bin` exists |
| `OMLX_PLE_L0_PREFETCH` | `1` | Async L0 PLE prefetch during prefill (`S > 8`) |
| `OMLX_LAZY_VISION` | `1` | Lazy `F_NOCACHE` `vision_tower` (`OMLX_LAZY_VISION_TTL=60`) |
| `OMLX_QSA_NAX_Q4` | `1` | In-register `affine4` Metal NAX QSA kernel (`min_rows=3`) |
| `OMLX_QSA_COMPACT_INDEXER` | `1` | Compacted 4:1 pooled QSA indexer with 32-token rollback window |
| `OMLX_QSA_NATIVE_APC` | `1` | Native `affine4`/`affine8` `7/9-tuple` SSD prefix cache |
| `OMLX_GDN_CHECKPOINT_STRIDE_BLOCKS` | `4` | Split-GDN sidecar stride (`1` writes every 2048-token block) |
| `OMLX_DFLASH_LM_HEAD_BITS` | `0` | `0` shares target 6-bit `lm_head`, `4` creates optional draft-only 4-bit head |

---

## Credits & License

This repository is a fork of **[jundot/omlx](https://github.com/jundot/omlx)** (Apache 2.0) and builds directly on **[stereosurfer/omlx](https://github.com/stereosurfer/omlx)** (`stereosurfer-qwen4-loop-mtp`) for Qwen4 Looped `T=3` and bit-exact DFlash2 support. For general oMLX installation, macOS menu bar app, admin dashboard, and upstream documentation, see [jundot/omlx](https://github.com/jundot/omlx).
