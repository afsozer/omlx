# SPDX-License-Identifier: Apache-2.0
"""NoPE Virtual Memory Controller for Muse Glimmer 1.5 (13 full-attention layers).

Because Muse Glimmer's 13 ``full_attention`` layers use zero RoPE
(``layer_rope_theta = 0``), their Key vectors carry no positional phase lock.
This module provides three independent primitives while leaving the 39
``sliding_attention`` (``window=2048``) layers untouched:

1. ``excise_nope_span``: O(1)-prefill mid-context surgical garbage collection
   of dead tool outputs / old screenshots strictly older than ``offset - min_tail``.
2. ``save_nope_cartridge`` / ``mount_nope_cartridge``: persistent, position-
   independent binary/repo KV cartridges on NVMe SSD (zero re-prefill).
3. ``NoPECentroidIndex``: per-64-token-block Key centroid index (mean-K + norm)
   with GQA-aware top-K block selection for lookahead SSD KV paging.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

CARTRIDGE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
ALLOWED_NOPE_KV_SCHEMES = frozenset(
    {"affine4_hybrid", "affine4", "affine4_v2", "affine8", "bf16"}
)
MAX_NOPE_CARTRIDGES_PER_QUERY = 16
MAX_NOPE_BF16_TOKENS = 16384
DEFAULT_MAX_NOPE_CONTEXT_TOKENS = 1048576


def _is_nope_layer(layer_type: str) -> bool:
    return layer_type == "full_attention"


def _unwrap_state(obj: Any) -> Any:
    return getattr(obj, "_state", obj)


def _clear_cache_views(cache: Any) -> None:
    if hasattr(cache, "_cached_state"):
        cache._cached_state = None
    if hasattr(cache, "_cached_state_offset"):
        cache._cached_state_offset = -1
    if hasattr(cache, "_shadow_keys"):
        cache._shadow_keys = None
    if hasattr(cache, "_shadow_values"):
        cache._shadow_values = None


def _state_token_len(obj: Any) -> int:
    raw = _unwrap_state(obj)
    if raw is None:
        return 0
    if isinstance(raw, mx.array):
        return int(raw.shape[2])
    if isinstance(raw, tuple):
        return _state_token_len(raw[0])
    raise TypeError(f"Unsupported KV state type: {type(raw)!r}")


def _slice_axis2(obj: Any, start: int, end: int) -> Any:
    raw = _unwrap_state(obj)
    if isinstance(raw, mx.array):
        return raw[:, :, start:end]
    if hasattr(raw, "_fields"):
        return type(raw)(*(_slice_axis2(f, start, end) for f in raw))
    if isinstance(raw, tuple):
        return tuple(_slice_axis2(f, start, end) for f in raw)
    raise TypeError(f"Unsupported KV state type: {type(raw)!r}")


def _concat_axis2(a: Any, b: Any) -> Any:
    ra, rb = _unwrap_state(a), _unwrap_state(b)
    if isinstance(ra, mx.array) and isinstance(rb, mx.array):
        return mx.concatenate([ra, rb], axis=2)
    if hasattr(ra, "_fields") and type(ra) is type(rb):
        return type(ra)(*(_concat_axis2(fa, fb) for fa, fb in zip(ra, rb)))
    if isinstance(ra, tuple) and isinstance(rb, tuple) and len(ra) == len(rb):
        return tuple(_concat_axis2(fa, fb) for fa, fb in zip(ra, rb))
    raise TypeError(f"Incompatible KV state types: {type(ra)!r} vs {type(rb)!r}")


def _contiguous_state(obj: Any) -> Any:
    raw = _unwrap_state(obj)
    if isinstance(raw, mx.array):
        return mx.contiguous(raw)
    if hasattr(raw, "_fields"):
        return type(raw)(*(_contiguous_state(f) for f in raw))
    if isinstance(raw, tuple):
        return tuple(_contiguous_state(f) for f in raw)
    raise TypeError(f"Unsupported KV state type: {type(raw)!r}")


def _excise_state(obj: Any, start: int, end: int, live_len: int) -> Any:
    if start == 0:
        return _contiguous_state(_slice_axis2(obj, end, live_len))
    if end == live_len:
        return _contiguous_state(_slice_axis2(obj, 0, start))
    left = _slice_axis2(obj, 0, start)
    right = _slice_axis2(obj, end, live_len)
    return _concat_axis2(left, right)


def excise_nope_span(
    caches: Sequence[Any],
    layer_types: Sequence[str],
    start_tok: int,
    end_tok: int,
    *,
    min_tail: int = 2048,
) -> dict[str, int]:
    """Surgically excise ``[start_tok, end_tok)`` from all NoPE full-attention layers.

    Enforces ``end_tok <= cache.offset - min_tail`` so the sliding-window tail
    (39 ``sliding_attention`` layers @ 2048) is never disturbed. Supports both
    plain BF16/FP16 ``KVCache`` arrays and quantized tuple/NamedTuple states
    (``Affine4`` / ``Affine8`` / ``Affine4V2``).
    """
    if len(caches) != len(layer_types):
        raise ValueError(
            f"caches/layer_types length mismatch: {len(caches)} vs {len(layer_types)}"
        )
    s = int(start_tok)
    e = int(end_tok)
    tail = max(0, int(min_tail))
    if s < 0 or e <= s:
        raise ValueError(f"Invalid excision span [{s}, {e})")

    nope_indices = [i for i, lt in enumerate(layer_types) if _is_nope_layer(lt)]
    if not nope_indices:
        raise ValueError("No full_attention (NoPE) layers found in layer_types")

    # Validate every NoPE layer before mutating any layer.
    for idx in nope_indices:
        cache = caches[idx]
        cur_offset = int(cache.offset)
        if e > cur_offset - tail:
            raise ValueError(
                f"Layer {idx}: end_tok={e} violates tail guard "
                f"(offset={cur_offset}, min_tail={tail})"
            )
        if cache.keys is None or cache.values is None:
            raise ValueError(f"Layer {idx}: empty KV cache cannot be excised")

    removed = e - s
    for idx in nope_indices:
        cache = caches[idx]
        cur_offset = int(cache.offset)
        cache.keys = _excise_state(cache.keys, s, e, cur_offset)
        cache.values = _excise_state(cache.values, s, e, cur_offset)
        new_offset = cur_offset - removed
        if hasattr(cache, "left_padding") and hasattr(cache, "_phys_end"):
            cache._phys_end = int(cache._phys_end) - removed
            cache._row_ends = None
            cache.offset = cache._phys_end - cache.left_padding
        else:
            cache.offset = new_offset
        _clear_cache_views(cache)

    return {"removed_tokens": removed, "layers_excised": len(nope_indices)}


def _flatten_state(obj: Any, prefix: str, out: dict[str, mx.array]) -> dict[str, Any]:
    raw = _unwrap_state(obj)
    if isinstance(raw, mx.array):
        out[prefix] = raw
        return {"kind": "array", "key": prefix}
    if hasattr(raw, "_fields"):
        cls = type(raw)
        fields = {}
        for name, val in zip(raw._fields, raw):
            fields[name] = _flatten_state(val, f"{prefix}.{name}", out)
        return {
            "kind": "namedtuple",
            "module": cls.__module__,
            "qualname": cls.__name__,
            "fields": list(raw._fields),
            "items": fields,
        }
    if isinstance(raw, tuple):
        items = [
            _flatten_state(val, f"{prefix}.{i}", out) for i, val in enumerate(raw)
        ]
        return {"kind": "tuple", "items": items}
    raise TypeError(f"Unsupported KV state for cartridge save: {type(raw)!r}")


def _allowed_state_namedtuples() -> dict[tuple[str, str], Any]:
    from mlx_vlm import turboquant as tq

    allowed: dict[tuple[str, str], Any] = {}
    for name in (
        "TurboQuantMSEState",
        "TurboQuantProdState",
        "TurboQuantPolarState",
        "TurboQuantPolarProdState",
        "TurboQuantSplitState",
    ):
        cls = getattr(tq, name, None)
        if cls is not None and hasattr(cls, "_fields"):
            allowed[(cls.__module__, cls.__name__)] = cls
            allowed[("mlx_vlm.turboquant", name)] = cls
    return allowed


def _unflatten_state(desc: dict[str, Any], tensors: dict[str, mx.array]) -> Any:
    kind = desc["kind"]
    if kind == "array":
        return tensors[desc["key"]]
    if kind == "tuple":
        return tuple(_unflatten_state(item, tensors) for item in desc["items"])
    if kind == "namedtuple":
        mod_name = str(desc.get("module", ""))
        qual_name = str(desc.get("qualname", ""))
        fields = desc.get("fields")
        if not isinstance(fields, list):
            raise ValueError("Malformed namedtuple fields in cartridge descriptor")
        cls = _allowed_state_namedtuples().get((mod_name, qual_name))
        if cls is None or list(cls._fields) != fields:
            raise ValueError(
                f"Disallowed or mismatched cartridge state class: {mod_name}.{qual_name}"
            )
        vals = [_unflatten_state(desc["items"][name], tensors) for name in fields]
        return cls(*vals)
    raise ValueError(f"Unknown cartridge state descriptor kind: {kind!r}")


def _infer_kv_scheme(cache: Any) -> str:
    return str(getattr(cache, "quantization_scheme", None) or "bf16")


def save_nope_cartridge(
    path: str | Path,
    caches: Sequence[Any],
    layer_types: Sequence[str],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist only the NoPE ``full_attention`` KV layers to a safetensors cartridge."""
    if len(caches) != len(layer_types):
        raise ValueError(
            f"caches/layer_types length mismatch: {len(caches)} vs {len(layer_types)}"
        )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    nope_indices = [i for i, lt in enumerate(layer_types) if _is_nope_layer(lt)]
    if not nope_indices:
        raise ValueError("No full_attention (NoPE) layers found in layer_types")

    tensors: dict[str, mx.array] = {}
    layer_descs: dict[str, dict[str, Any]] = {}
    offsets = []
    schemes = set()
    for idx in nope_indices:
        cache = caches[idx]
        cur_offset = int(getattr(cache, "_phys_end", cache.offset))
        offsets.append(cur_offset)
        layer_scheme = _infer_kv_scheme(cache)
        schemes.add(layer_scheme)
        k_live = _slice_axis2(cache.keys, 0, cur_offset)
        v_live = _slice_axis2(cache.values, 0, cur_offset)
        meta_state = getattr(cache, "meta_state", None)
        layer_descs[str(idx)] = {
            "scheme": layer_scheme,
            "meta_state": list(meta_state) if meta_state is not None else None,
            "k": _flatten_state(k_live, f"L{idx}.k", tensors),
            "v": _flatten_state(v_live, f"L{idx}.v", tensors),
        }

    if len(set(offsets)) != 1:
        raise ValueError(f"NoPE layer offsets disagree: {offsets}")

    mx.eval(*tensors.values())
    mx.save_safetensors(str(target), tensors)

    meta_in = dict(metadata or {})
    kv_scheme_summary = next(iter(schemes)) if len(schemes) == 1 else "hybrid"
    sidecar = {
        "format": "omlx-nope-cartridge-v1",
        "num_tokens": offsets[0],
        "kv_scheme": kv_scheme_summary,
        "kv_schemes": sorted(schemes),
        "nope_layer_indices": nope_indices,
        "model_id": meta_in.get("model_id", ""),
        "content_desc": meta_in.get("content_desc", ""),
        "metadata": meta_in,
        "layers": layer_descs,
    }
    meta_path = target.with_suffix(target.suffix + ".json")
    meta_path.write_text(json.dumps(sidecar, indent=2))
    return sidecar


def mount_nope_cartridge(
    path: str | Path,
    target_caches: Sequence[Any],
    layer_types: Sequence[str],
    *,
    mode: str = "append",
) -> dict[str, Any]:
    """Mount a persisted NoPE KV cartridge into ``target_caches`` (zero re-prefill)."""
    if mode not in ("append", "replace"):
        raise ValueError(f"mode must be 'append' or 'replace', got {mode!r}")
    if len(target_caches) != len(layer_types):
        raise ValueError(
            f"caches/layer_types length mismatch: {len(target_caches)} vs {len(layer_types)}"
        )
    target = Path(path)
    meta_path = target.with_suffix(target.suffix + ".json")
    if not target.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Cartridge or sidecar JSON missing at {target}")

    sidecar = json.loads(meta_path.read_text())
    nope_indices = [i for i, lt in enumerate(layer_types) if _is_nope_layer(lt)]
    if sidecar.get("nope_layer_indices") != nope_indices:
        raise ValueError(
            f"Cartridge layer layout mismatch: {sidecar.get('nope_layer_indices')} != {nope_indices}"
        )
    cart_tokens = int(sidecar["num_tokens"])
    tensors = mx.load(str(target))

    for idx in nope_indices:
        cache = target_caches[idx]
        cur_scheme = _infer_kv_scheme(cache)
        desc = sidecar["layers"][str(idx)]
        expected_scheme = desc.get("scheme", sidecar.get("kv_scheme"))
        if cur_scheme != expected_scheme:
            raise ValueError(
                f"Layer {idx} scheme mismatch: cache={cur_scheme!r} vs cartridge={expected_scheme!r}"
            )
        k_cart = _unflatten_state(desc["k"], tensors)
        v_cart = _unflatten_state(desc["v"], tensors)
        meta_state = desc.get("meta_state")
        if mode == "replace" or cache.keys is None or int(getattr(cache, "_phys_end", cache.offset)) == 0:
            cache.keys = k_cart
            cache.values = v_cart
            if meta_state is not None and hasattr(cache, "meta_state"):
                restored_meta = list(meta_state)
                restored_meta[0] = str(cart_tokens)
                cache.meta_state = tuple(restored_meta)
            else:
                cache.offset = cart_tokens
            if callable(getattr(cache, "rebuild_codecs", None)):
                cache.rebuild_codecs(cache.keys, cache.values)
        else:
            cur_offset = int(getattr(cache, "_phys_end", cache.offset))
            k_cur = _slice_axis2(cache.keys, 0, cur_offset)
            v_cur = _slice_axis2(cache.values, 0, cur_offset)
            cache.keys = _concat_axis2(k_cur, k_cart)
            cache.values = _concat_axis2(v_cur, v_cart)
            new_total = cur_offset + cart_tokens
            if hasattr(cache, "left_padding") and hasattr(cache, "_phys_end"):
                cache._phys_end = new_total
                cache._row_ends = None
                cache.offset = new_total - cache.left_padding
            else:
                cache.offset = new_total
            if callable(getattr(cache, "rebuild_codecs", None)) and getattr(cache, "key_codec", None) is None:
                if meta_state is not None and hasattr(cache, "meta_state"):
                    restored_meta = list(meta_state)
                    restored_meta[0] = str(new_total)
                    cache.meta_state = tuple(restored_meta)
                cache.rebuild_codecs(cache.keys, cache.values)
        _clear_cache_views(cache)

    return {
        "mounted_tokens": cart_tokens,
        "layers_mounted": len(nope_indices),
        "mode": mode,
        "metadata": sidecar.get("metadata", {}),
    }


@dataclass
class _LayerCentroid:
    mean_k: np.ndarray  # (num_blocks, kv_heads, head_dim) float16 or int8
    mean_scale: np.ndarray | None  # (num_blocks, kv_heads, 1) float16 when int8
    norms: np.ndarray  # (num_blocks, kv_heads) float32
    num_tokens: int


class NoPECentroidIndex:
    """Compact per-block Key centroid index for lookahead SSD KV paging.

    Stores one mean-Key vector + L2 norm per ``block_size``-token block (default
    64). At 1M tokens across 13 NoPE layers (2 KV heads, head_dim=128), ``int8``
    centroids use ~52 MiB total RAM (~104 MiB in ``float16``).
    """

    def __init__(self, block_size: int = 64, *, quantize_int8: bool = False):
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = int(block_size)
        self.quantize_int8 = bool(quantize_int8)
        self._layers: dict[int, _LayerCentroid] = {}

    def add_layer(self, layer_idx: int, keys: mx.array | np.ndarray) -> None:
        """Index Key tensor of shape ``(B, kv_heads, T, head_dim)`` (uses batch 0)."""
        arr = (
            np.asarray(keys.astype(mx.float32), dtype=np.float32)
            if isinstance(keys, mx.array)
            else np.asarray(keys, dtype=np.float32)
        )
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f"Expected keys (kv_heads, T, head_dim), got {arr.shape}")
        kvh, total_t, dim = arr.shape
        bs = self.block_size
        n_blocks = (total_t + bs - 1) // bs
        means = np.empty((n_blocks, kvh, dim), dtype=np.float32)
        norms = np.empty((n_blocks, kvh), dtype=np.float32)

        full_blocks = total_t // bs
        if full_blocks > 0:
            reshaped = arr[:, : full_blocks * bs, :].reshape(kvh, full_blocks, bs, dim)
            blk_mean = reshaped.mean(axis=2).transpose(1, 0, 2)  # (fb, kvh, dim)
            means[:full_blocks] = blk_mean
            norms[:full_blocks] = np.linalg.norm(blk_mean, axis=-1)
        if full_blocks < n_blocks:
            tail_mean = arr[:, full_blocks * bs :, :].mean(axis=1)  # (kvh, dim)
            means[full_blocks] = tail_mean
            norms[full_blocks] = np.linalg.norm(tail_mean, axis=-1)

        if self.quantize_int8:
            max_abs = np.max(np.abs(means), axis=-1, keepdims=True)
            scale = np.maximum(max_abs / 127.0, 1e-8)
            q = np.clip(np.rint(means / scale), -127, 127).astype(np.int8)
            self._layers[int(layer_idx)] = _LayerCentroid(
                mean_k=q,
                mean_scale=scale.astype(np.float16),
                norms=norms,
                num_tokens=total_t,
            )
        else:
            self._layers[int(layer_idx)] = _LayerCentroid(
                mean_k=means.astype(np.float16),
                mean_scale=None,
                norms=norms,
                num_tokens=total_t,
            )

    def block_token_range(self, layer_idx: int, block_idx: int) -> tuple[int, int]:
        entry = self._layers[int(layer_idx)]
        start = int(block_idx) * self.block_size
        return (start, min(entry.num_tokens, start + self.block_size))

    def query(
        self,
        layer_idx: int,
        q: mx.array | np.ndarray,
        top_k: int = 8,
    ) -> tuple[list[int], list[float]]:
        """Return ``(top_block_indices, top_scores)`` using GQA-aware max-head scoring."""
        entry = self._layers[int(layer_idx)]
        q_arr = (
            np.asarray(q.astype(mx.float32), dtype=np.float32)
            if isinstance(q, mx.array)
            else np.asarray(q, dtype=np.float32)
        )
        if q_arr.ndim == 4:
            q_arr = q_arr[0, :, -1, :]  # (q_heads, dim)
        elif q_arr.ndim == 3:
            q_arr = q_arr[:, -1, :]
        if q_arr.ndim != 2:
            raise ValueError(f"Expected query (q_heads, dim), got {q_arr.shape}")

        kvh = entry.mean_k.shape[1]
        q_heads, dim = q_arr.shape
        if q_heads % kvh != 0 or dim != entry.mean_k.shape[2]:
            raise ValueError(
                f"Query shape {q_arr.shape} incompatible with centroids {entry.mean_k.shape}"
            )
        g = q_heads // kvh
        centroids = entry.mean_k.astype(np.float32)
        if entry.mean_scale is not None:
            centroids = centroids * entry.mean_scale.astype(np.float32)

        # Dot score per (block, kv_head) = max over the g query heads sharing that kv_head.
        # Sum across kv_heads for final block score.
        q_grouped = q_arr.reshape(kvh, g, dim)
        # (n_blocks, kvh, dim) x (kvh, g, dim) -> (n_blocks, kvh, g)
        raw_dots = np.einsum("bkd,kgd->bkg", centroids, q_grouped)
        # Cosine-weighted dot stabilizes high-norm filler blocks vs sharp needle blocks.
        q_norm = np.maximum(np.linalg.norm(q_grouped, axis=-1), 1e-8)  # (kvh, g)
        k_norm = np.maximum(entry.norms, 1e-8)[..., None]  # (n_blocks, kvh, 1)
        scores_bkg = raw_dots / (k_norm * q_norm[None, :, :])
        block_scores = scores_bkg.max(axis=-1).sum(axis=-1)  # (n_blocks,)

        k = max(1, min(int(top_k), block_scores.shape[0]))
        if k == block_scores.shape[0]:
            idx = np.argsort(-block_scores)
        else:
            part = np.argpartition(-block_scores, k - 1)[:k]
            idx = part[np.argsort(-block_scores[part])]
        return idx.tolist(), [float(block_scores[i]) for i in idx]

    def memory_bytes(self) -> int:
        total = 0
        for e in self._layers.values():
            total += e.mean_k.nbytes + e.norms.nbytes
            if e.mean_scale is not None:
                total += e.mean_scale.nbytes
        return total


# ---------------------------------------------------------------------------
# HTTP / Runtime helpers for NoPE KV Cartridges & Surgical GC
# ---------------------------------------------------------------------------


def get_nope_cartridge_dir(base_dir: str | Path | None = None) -> Path:
    """Return resolved directory storing ``*.safetensors`` NoPE KV cartridges."""
    raw = base_dir or os.environ.get(
        "OMLX_NOPE_CARTRIDGE_DIR", "~/.omlx/nope_cartridges"
    )
    return Path(raw).expanduser().resolve()


def resolve_nope_cartridge_path(
    name: str, base_dir: str | Path | None = None
) -> Path:
    """Validate ``name`` against strict ``^[a-zA-Z0-9_-]{1,64}$`` and prevent traversal."""
    if not isinstance(name, str) or not CARTRIDGE_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid cartridge name {name!r}: must match ^[a-zA-Z0-9_-]{{1,64}}$"
        )
    root = get_nope_cartridge_dir(base_dir)
    st_path = (root / f"{name}.safetensors").resolve()
    if st_path.parent != root:
        raise ValueError(f"Cartridge path escaped cartridge directory: {name!r}")
    return st_path


def list_nope_cartridges(
    base_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List persisted NoPE KV cartridges sorted newest-first."""
    root = get_nope_cartridge_dir(base_dir)
    if not root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for st_path in sorted(root.glob("*.safetensors")):
        stem = st_path.stem
        if not CARTRIDGE_NAME_RE.fullmatch(stem):
            continue
        meta_path = st_path.with_suffix(st_path.suffix + ".json")
        if not meta_path.is_file():
            continue
        try:
            sidecar = json.loads(meta_path.read_text())
            stat = st_path.stat()
        except Exception:
            continue
        meta_block = sidecar.get("metadata") or {}
        created_at = meta_block.get("created_at")
        if not isinstance(created_at, (int, float)):
            created_at = stat.st_mtime
        kv_schemes = sidecar.get("kv_schemes")
        if not isinstance(kv_schemes, list):
            kv_scheme = sidecar.get("kv_scheme")
            kv_schemes = [str(kv_scheme)] if kv_scheme else []
        items.append(
            {
                "name": stem,
                "num_tokens": int(sidecar.get("num_tokens", 0)),
                "size_mb": round(stat.st_size / (1024**2), 4),
                "description": str(
                    sidecar.get("content_desc")
                    or meta_block.get("content_desc")
                    or ""
                ),
                "kv_schemes": kv_schemes,
                "model_id": str(sidecar.get("model_id") or ""),
                "created_at": float(created_at),
            }
        )
    items.sort(key=lambda entry: (-float(entry["created_at"]), entry["name"]))
    return items


def delete_nope_cartridge(
    name: str, base_dir: str | Path | None = None
) -> dict[str, Any]:
    """Delete ``<name>.safetensors`` and its sidecar ``.json``."""
    st_path = resolve_nope_cartridge_path(name, base_dir)
    meta_path = st_path.with_suffix(st_path.suffix + ".json")
    if not st_path.is_file() and not meta_path.is_file():
        raise FileNotFoundError(f"NoPE cartridge not found: {name}")
    st_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)
    return {"status": "deleted", "name": name}


def validate_nope_kv_scheme(scheme: str) -> str:
    if not isinstance(scheme, str) or scheme not in ALLOWED_NOPE_KV_SCHEMES:
        allowed = ", ".join(sorted(ALLOWED_NOPE_KV_SCHEMES))
        raise ValueError(
            f"Unsupported kv_scheme {scheme!r}: must be one of {allowed}"
        )
    return scheme


def is_nope_engine_busy(engine: Any) -> bool:
    """Return True when the engine's scheduler currently has unfinished requests."""
    async_core = getattr(engine, "_engine", None) or getattr(engine, "engine", None)
    core = getattr(async_core, "engine", async_core)
    scheduler = getattr(core, "scheduler", None) or getattr(
        engine, "scheduler", None
    )
    checker = getattr(scheduler, "has_unfinished_requests", None)
    return bool(callable(checker) and checker())


def resolve_nope_max_context_tokens(engine: Any, lm: Any) -> int:
    """Resolve the active context-window token limit for NoPE API admission."""
    for holder in (
        getattr(getattr(getattr(engine, "_engine", None), "engine", None), "scheduler", None),
        getattr(engine, "_scheduler_config", None),
        engine,
        getattr(lm, "args", None),
        getattr(lm, "config", None),
    ):
        if holder is None:
            continue
        for attr in ("max_model_len", "max_context_window", "max_position_embeddings"):
            val = getattr(holder, attr, None)
            if isinstance(val, int) and val > 0:
                return int(val)
    return DEFAULT_MAX_NOPE_CONTEXT_TOKENS


def make_nope_hybrid_cache(
    layer_types: Sequence[str],
    sliding_window: int = 2048,
    scheme: str = "affine4_hybrid",
) -> list[Any]:
    """Construct a hybrid sliding + quantized NoPE KV cache list."""
    from mlx_vlm.models.cache import KVCache, RotatingKVCache

    from .turboquant_kv import quantized_cache_class

    validate_nope_kv_scheme(scheme)

    nope_indices = [i for i, lt in enumerate(layer_types) if _is_nope_layer(lt)]
    if not nope_indices:
        raise ValueError("Model has no full_attention (NoPE) layers")
    total_kv = len(nope_indices)
    ord_map = {idx: ord_i for ord_i, idx in enumerate(nope_indices)}
    caches: list[Any] = []
    for i, lt in enumerate(layer_types):
        if lt == "sliding_attention":
            caches.append(RotatingKVCache(max_size=int(sliding_window)))
        elif scheme == "bf16":
            caches.append(KVCache())
        else:
            cls = quantized_cache_class(
                scheme, kv_ordinal=ord_map[i], total_kv_layers=total_kv
            )
            caches.append(cls(bits=cls.bits))
    return caches


def extract_nope_engine_context(engine: Any) -> tuple[Any, Any, list[str], int, Any, Any]:
    """Extract ``(lm, tokenizer, layer_types, sliding_window, executor, stream)`` from a loaded engine."""
    from .engine_core import get_mlx_executor

    vlm = getattr(engine, "_vlm_model", None)
    if vlm is None:
        vlm = getattr(engine, "model", engine)
    lm = getattr(vlm, "language_model", None) or getattr(vlm, "_language_model", None) or vlm
    inner = getattr(lm, "model", lm)
    args = getattr(lm, "args", None) or getattr(lm, "config", None)
    layer_types_raw = getattr(inner, "layer_types", None) or getattr(
        args, "layer_types", None
    )
    if not layer_types_raw:
        raise ValueError("Loaded model does not expose layer_types for NoPE cartridges")
    layer_types = list(layer_types_raw)
    if not any(_is_nope_layer(lt) for lt in layer_types):
        raise ValueError("Loaded model has no full_attention (NoPE) layers")
    sliding_window = int(
        getattr(args, "sliding_window", None)
        or getattr(inner, "sliding_window", None)
        or 2048
    )
    tok_holder = getattr(engine, "_tokenizer", None) or getattr(
        engine, "tokenizer", None
    )
    tokenizer = getattr(tok_holder, "tokenizer", tok_holder)
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        raise ValueError("Loaded engine does not expose a usable tokenizer")

    async_core = getattr(engine, "_engine", None) or getattr(engine, "engine", None)
    core = getattr(async_core, "engine", async_core)
    executor = getattr(core, "_mlx_executor", None) or get_mlx_executor()
    stream = getattr(core, "_mlx_stream", None)
    return lm, tokenizer, layer_types, sliding_window, executor, stream


def _encode_tokens(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(t) for t in ids]


def _resolve_eos_ids(tokenizer: Any, lm: Any) -> set[int]:
    eos: set[int] = set()
    for obj in (tokenizer, getattr(lm, "args", None), getattr(lm, "config", None)):
        if obj is None:
            continue
        for attr in ("eos_token_id", "eos_token_ids"):
            val = getattr(obj, attr, None)
            if isinstance(val, int):
                eos.add(val)
            elif isinstance(val, (list, tuple, set)):
                eos.update(int(x) for x in val if isinstance(x, int))
    # Muse Glimmer chat/message terminators (<|end|>=200001, <|eot|>=200008)
    model_type = getattr(getattr(lm, "args", None), "model_type", None)
    if model_type == "muse_glimmer":
        eos.update((200001, 200008))
    return eos


def build_nope_cartridge_sync(
    *,
    lm: Any,
    tokenizer: Any,
    layer_types: Sequence[str],
    sliding_window: int,
    name: str,
    model_id: str,
    text: str | None = None,
    messages: Sequence[dict[str, Any]] | None = None,
    description: str = "",
    excise: Sequence[int] | None = None,
    min_tail: int | None = None,
    kv_scheme: str = "affine4_hybrid",
    max_context_tokens: int = DEFAULT_MAX_NOPE_CONTEXT_TOKENS,
    chunk_size: int = 1024,
    stream: Any = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Prefill text/messages, optionally excise a mid-context span, and save NoPE cartridge."""
    validate_nope_kv_scheme(kv_scheme)
    st_path = resolve_nope_cartridge_path(name, base_dir)
    if text is None or not str(text):
        if not messages:
            raise ValueError("Either non-empty 'text' or 'messages' must be provided")
        if hasattr(tokenizer, "apply_chat_template"):
            text = str(
                tokenizer.apply_chat_template(
                    list(messages), tokenize=False, add_generation_prompt=False
                )
            )
        else:
            text = "\n".join(str(m.get("content", "")) for m in messages)

    token_ids = _encode_tokens(tokenizer, str(text))
    if not token_ids:
        raise ValueError("Input text produced 0 tokens")
    token_cap = (
        min(int(max_context_tokens), MAX_NOPE_BF16_TOKENS)
        if kv_scheme == "bf16"
        else int(max_context_tokens)
    )
    if len(token_ids) > token_cap:
        raise ValueError(
            f"Input token count ({len(token_ids)}) exceeds allowed limit ({token_cap}) for kv_scheme={kv_scheme!r}"
        )
    if excise is not None and len(excise) != 2:
        raise ValueError("excise must be a 2-element [start_tok, end_tok] list")

    ctx = mx.stream(stream) if stream is not None else contextlib.nullcontext()
    cache: list[Any] | None = None
    try:
        with ctx:
            cache = make_nope_hybrid_cache(
                layer_types, sliding_window=sliding_window, scheme=kv_scheme
            )
            t_pf = time.perf_counter()
            step = max(1, int(chunk_size))
            for start in range(0, len(token_ids), step):
                chunk = mx.array(
                    [token_ids[start : start + step]], dtype=mx.int32
                )
                lm(chunk, cache=cache, skip_lm_head=True)
                mx.eval([c.state for c in cache])
            prefill_s = round(time.perf_counter() - t_pf, 4)

            excised_tokens = 0
            excise_ms = 0.0
            if excise is not None:
                eff_tail = sliding_window if min_tail is None else int(min_tail)
                t_ex = time.perf_counter()
                ex_res = excise_nope_span(
                    cache,
                    layer_types,
                    int(excise[0]),
                    int(excise[1]),
                    min_tail=eff_tail,
                )
                nope0 = next(
                    i for i, lt in enumerate(layer_types) if _is_nope_layer(lt)
                )
                mx.eval(cache[nope0].keys, cache[nope0].values)
                excise_ms = round((time.perf_counter() - t_ex) * 1000.0, 3)
                excised_tokens = int(ex_res["removed_tokens"])

            created_at = time.time()
            t_sv = time.perf_counter()
            saved = save_nope_cartridge(
                st_path,
                cache,
                layer_types,
                metadata={
                    "model_id": str(model_id),
                    "content_desc": str(description or ""),
                    "created_at": created_at,
                },
            )
            save_ms = round((time.perf_counter() - t_sv) * 1000.0, 3)
            size_mb = round(st_path.stat().st_size / (1024**2), 4)
            return {
                "name": name,
                "model": str(model_id),
                "num_tokens": int(saved["num_tokens"]),
                "excised_tokens": excised_tokens,
                "excise_ms": excise_ms,
                "save_ms": save_ms,
                "prefill_s": prefill_s,
                "size_mb": size_mb,
                "kv_schemes": list(saved.get("kv_schemes") or []),
                "created_at": created_at,
            }
    finally:
        cache = None
        mx.synchronize()
        mx.clear_cache()


def query_nope_cartridges_sync(
    *,
    lm: Any,
    tokenizer: Any,
    layer_types: Sequence[str],
    sliding_window: int,
    cartridges: Sequence[str],
    model_id: str,
    prompt: str | None = None,
    messages: Sequence[dict[str, Any]] | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    excise: Sequence[int] | None = None,
    min_tail: int | None = None,
    raw_prompt: bool = False,
    kv_scheme: str = "affine4_hybrid",
    max_context_tokens: int = DEFAULT_MAX_NOPE_CONTEXT_TOKENS,
    chunk_size: int = 1024,
    stream: Any = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Mount 1+ NoPE cartridges (zero re-prefill), optionally excise, and answer prompt."""
    validate_nope_kv_scheme(kv_scheme)
    if not cartridges:
        raise ValueError("cartridges list must contain at least one cartridge name")
    if len(cartridges) > MAX_NOPE_CARTRIDGES_PER_QUERY:
        raise ValueError(
            f"Too many cartridges ({len(cartridges)} > {MAX_NOPE_CARTRIDGES_PER_QUERY})"
        )
    cart_paths = [resolve_nope_cartridge_path(c, base_dir) for c in cartridges]
    planned_mounted = 0
    uses_bf16 = kv_scheme == "bf16"
    for c_name, st_path in zip(cartridges, cart_paths):
        meta_path = st_path.with_suffix(st_path.suffix + ".json")
        if not st_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"NoPE cartridge not found: {c_name}")
        try:
            sidecar = json.loads(meta_path.read_text())
        except Exception as exc:
            raise ValueError(f"Invalid sidecar metadata for cartridge {c_name!r}") from exc
        planned_mounted += max(0, int(sidecar.get("num_tokens", 0)))
        if "bf16" in (sidecar.get("kv_schemes") or [sidecar.get("kv_scheme")]):
            uses_bf16 = True

    if excise is not None and len(excise) != 2:
        raise ValueError("excise must be a 2-element [start_tok, end_tok] list")

    if messages:
        if hasattr(tokenizer, "apply_chat_template"):
            formatted_prompt = str(
                tokenizer.apply_chat_template(
                    list(messages), tokenize=False, add_generation_prompt=True
                )
            )
        else:
            formatted_prompt = "\n".join(str(m.get("content", "")) for m in messages)
    elif prompt is not None and str(prompt):
        raw_str = str(prompt)
        if (
            raw_prompt
            or "<|start|>" in raw_str
            or not hasattr(tokenizer, "apply_chat_template")
        ):
            formatted_prompt = raw_str
        else:
            try:
                formatted_prompt = str(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": raw_str}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                formatted_prompt = raw_str
    else:
        raise ValueError("Either non-empty 'prompt' or 'messages' must be provided")

    prompt_ids = _encode_tokens(tokenizer, formatted_prompt)
    if not prompt_ids:
        raise ValueError("Query prompt produced 0 tokens")
    token_cap = (
        min(int(max_context_tokens), MAX_NOPE_BF16_TOKENS)
        if uses_bf16
        else int(max_context_tokens)
    )
    if planned_mounted + len(prompt_ids) > token_cap:
        raise ValueError(
            f"Total mounted + prompt tokens ({planned_mounted + len(prompt_ids)}) "
            f"exceeds context budget ({token_cap})"
        )

    max_new = max(1, min(int(max_tokens), 4096))
    temp = float(temperature)
    eos_ids = _resolve_eos_ids(tokenizer, lm)

    ctx = mx.stream(stream) if stream is not None else contextlib.nullcontext()
    cache: list[Any] | None = None
    try:
        with ctx:
            cache = make_nope_hybrid_cache(
                layer_types, sliding_window=sliding_window, scheme=kv_scheme
            )
            t_mt = time.perf_counter()
            mounted_tokens = 0
            for idx, st_path in enumerate(cart_paths):
                res = mount_nope_cartridge(
                    st_path,
                    cache,
                    layer_types,
                    mode="replace" if idx == 0 else "append",
                )
                mounted_tokens += int(res["mounted_tokens"])
            nope0 = next(
                i for i, lt in enumerate(layer_types) if _is_nope_layer(lt)
            )
            mx.eval(cache[nope0].keys, cache[nope0].values)
            mount_ms = round((time.perf_counter() - t_mt) * 1000.0, 3)

            excised_tokens = 0
            excise_ms = 0.0
            if excise is not None:
                eff_tail = sliding_window if min_tail is None else int(min_tail)
                t_ex = time.perf_counter()
                ex_res = excise_nope_span(
                    cache,
                    layer_types,
                    int(excise[0]),
                    int(excise[1]),
                    min_tail=eff_tail,
                )
                mx.eval(cache[nope0].keys, cache[nope0].values)
                excise_ms = round((time.perf_counter() - t_ex) * 1000.0, 3)
                excised_tokens = int(ex_res["removed_tokens"])
                mounted_tokens -= excised_tokens

            t_gen = time.perf_counter()
            step = max(1, int(chunk_size))
            if len(prompt_ids) > step:
                for start in range(0, len(prompt_ids) - step, step):
                    chunk = mx.array(
                        [prompt_ids[start : start + step]], dtype=mx.int32
                    )
                    lm(chunk, cache=cache, skip_lm_head=True)
                    mx.eval([c.state for c in cache])
                tail_start = ((len(prompt_ids) - 1) // step) * step
                x = mx.array([prompt_ids[tail_start:]], dtype=mx.int32)
            else:
                x = mx.array([prompt_ids], dtype=mx.int32)

            out_ids: list[int] = []
            for _ in range(max_new):
                res = lm(x, cache=cache, logits_to_keep=1)
                logits = res.logits if hasattr(res, "logits") else res
                last_logits = logits[0, -1].astype(mx.float32)
                if temp <= 0.0:
                    tok = int(mx.argmax(last_logits, axis=-1).item())
                else:
                    tok = int(
                        mx.random.categorical(last_logits * (1.0 / temp)).item()
                    )
                if tok in eos_ids:
                    break
                out_ids.append(tok)
                x = mx.array([[tok]], dtype=mx.int32)
            gen_s = round(time.perf_counter() - t_gen, 4)

            try:
                text_out = str(tokenizer.decode(out_ids, skip_special_tokens=False))
            except TypeError:
                text_out = str(tokenizer.decode(out_ids))

            return {
                "text": text_out,
                "model": str(model_id),
                "cartridges": list(cartridges),
                "mounted_tokens": mounted_tokens,
                "excised_tokens": excised_tokens,
                "mount_ms": mount_ms,
                "excise_ms": excise_ms,
                "gen_s": gen_s,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(out_ids),
            }
    finally:
        cache = None
        mx.synchronize()
        mx.clear_cache()
