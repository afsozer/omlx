from __future__ import annotations

import ctypes
import functools
import json
import logging
import math
import mmap
import os
import re
import struct
import time
import weakref
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from threading import Lock, RLock
from types import SimpleNamespace
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.custom_kernels import matrix_rows_qmm
from omlx.custom_kernels.nax import is_nax_available
from omlx.lora_adapters import lora_add, lora_base
from omlx.memory_monitor import qwen4_gathered_prefill_route
from omlx.utils.hardware import get_apple_gpu_generation

from omlx.oqh.trellis import TrellisLinear
from omlx.patches.mlx_vlm_qwen4_exp_compat.ple_load_resources import register_ple_resource
from omlx.patches.kv_roll import _roll_logical_prefix
from omlx.patches import half_products, moe_verify_gather
from omlx.patches import qwen35_deferred_realign as _deferred
from omlx.patches.vlm_batch_kv_capacity import _ladder_capacity
from omlx.patches import live_rows, qwen4_gdn_packed_step, row_exact_gemv, row_exact_qmv
from omlx.patches.mlx_lm_mtp import packed_rows
from omlx.patches.mlx_vlm_mtp.qwen35_verify_attention import verify_attention_fits
from omlx.patches.mlx_vlm_muse_glimmer_compat import span_attention
from omlx.patches.module_cache import stacked_weights
from omlx.patches.qwen35_gdn_prework import _decode_quantized_linears_fused
from omlx.patches.qwen35_verify_qmm import _is_armed as is_verify_armed
from omlx.patches.qwen35_verify_qmm import is_row_exact_armed

from omlx.patches.m5_gather_qmm_a8 import _TAG as INT8_ROUTE_TAG
from omlx.patches.qwen35_moe_routed_decode import routed_grouped_rows
from omlx.patches.qwen35_moe_weighted_sum import _MIN_TOKENS as WEIGHTED_SUM_MIN_TOKENS
from omlx.patches.qwen35_moe_weighted_sum import routed_nax_moe
from omlx.patches.vlm_batch_kv_capacity import install_capacity_methods

from .cache import (
    BatchKVCache,
    BatchQuantizedKVCache,
    KVCache,
    QuantizedKVCache,
    dynamic_roll,
    own_row,
)
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.speculative.cache_state import start_speculative_cache
from mlx_vlm.speculative.ops.linear import _target_verify_linear, _target_verify_linears
from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
from ..qwen3_5.language import LanguageModel as Qwen3_5LanguageModel
from ..qwen3_5.language import (
    Qwen3_5Attention,
    Qwen3_5GatedDeltaNet,
    _create_qwen3_5_attention_mask,
)
from ..qwen3_5 import language as q35_language
from ..qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock
from .config import ModelConfig, TextConfig
from .qsa_batch_rows import batched_rows_attention
from .qsa_fast import (
    _gather_dequant_affine_kv_rows,
    _portable_indexer_head_scores,
    _select_per_thread,
    batched_causal_block_selection,
    batched_indexer_scores_exact,
    contiguous_causal_gathered_qsa,
    contiguous_causal_gathered_qsa_decode,
    decode_block_selection_mask,
    decode_block_selection_masks_rows,
    decode_block_selection_scores_masks,
    indexer_products,
    masked_decode_sdpa,
    masked_decode_sdpa_rows,
    pool_completed_index_keys,
)
from . import attn_fused, hc_fused, qsa_nax, qsa_rows, qsa_verify
from .loop import LoopAdapter

_ORIGINAL_DECODE_SELECT_MASK = decode_block_selection_mask

logger = logging.getLogger(__name__)

# This package carries its own BatchKVCache class, which the stock-class
# capacity patch (#4312) does not reach.
install_capacity_methods(BatchKVCache)

_PLE_RUNTIME_MODEL_PATH: Path | None = None
_PLE_RUNTIME_MODE = "resident"
_HYPER_SPLIT_INDICES: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}


def _rank_two_text_position_ids(
    position_ids: Optional[mx.array],
    length: int,
) -> bool:
    """True for missing or ``(1, length)`` text ids only; no plane comparison."""
    if position_ids is None:
        return True
    return (
        isinstance(position_ids, mx.array)
        and position_ids.ndim == 2
        and tuple(position_ids.shape) == (1, length)
    )


def _row_exact_verify_armed() -> bool:
    """Inside an armed MTP verify whose rows must equal serial decode steps."""
    return is_row_exact_armed()


def _split_text_mrope_positions(
    position_ids: Optional[mx.array],
    batch: int,
    length: int,
    past_len: int,
    keep_planes: bool = False,
) -> tuple[mx.array, mx.array]:
    """Indexer text ids vs rotary ids for the gathered QSA arms."""
    if position_ids is None:
        text_position_ids = mx.arange(
            past_len, past_len + length, dtype=mx.int32
        )[None]
        rotary_position_ids = mx.broadcast_to(
            text_position_ids,
            (3, batch, length),
        )
        return text_position_ids, rotary_position_ids
    if position_ids.ndim == 3:
        return (position_ids if keep_planes else position_ids[0]), position_ids
    return position_ids, position_ids


@dataclass(frozen=True)
class Qwen4ExpMTPRuntime:
    """Lightning MTP construction decision for the next model load."""

    enabled: bool = False
    checkpoint_prefix: str | None = None


_MTP_RUNTIME = Qwen4ExpMTPRuntime()


@dataclass(frozen=True)
class _PLESpeculativeState:
    """PLE inputs needed to restore a partially accepted verify window."""

    history: mx.array
    input_ids: mx.array
    conv_state: mx.array
    conv_inputs: mx.array


def configure_mtp_runtime(
    model_path: str | Path,
    *,
    enabled: bool,
) -> Qwen4ExpMTPRuntime:
    """Detect and bind an embedded Qwen4 Lightning MTP checkpoint head."""
    global _MTP_RUNTIME

    checkpoint_prefix = None
    if enabled:
        from omlx.utils.model_loading import _checkpoint_qwen4_mtp_weight_prefix

        checkpoint_prefix = _checkpoint_qwen4_mtp_weight_prefix(model_path)

    _MTP_RUNTIME = Qwen4ExpMTPRuntime(
        enabled=bool(enabled and checkpoint_prefix),
        checkpoint_prefix=checkpoint_prefix,
    )
    return _MTP_RUNTIME


def get_mtp_runtime() -> Qwen4ExpMTPRuntime:
    return _MTP_RUNTIME


def resolve_ple_runtime_mode(
    requested: str, *, checkpoint_bytes: int, physical_memory: int
) -> str:
    requested = requested.strip().lower()
    if requested == "ssd_mmap":
        requested = "mmap"
    if requested not in {"auto", "resident", "mmap"}:
        raise ValueError("Qwen4 PLE mode must be auto, resident, or mmap")
    if requested != "auto":
        return requested
    return "mmap" if checkpoint_bytes > physical_memory * 0.70 else "resident"


def configure_ple_runtime(model_path: str | Path, mode: str | None = None) -> str:
    """Bind same-directory PLE storage before Qwen4 model construction."""
    global _PLE_RUNTIME_MODEL_PATH, _PLE_RUNTIME_MODE

    compute_path = Path(model_path).expanduser().resolve()
    requested = mode or "auto"
    checkpoint_bytes = sum(
        path.stat().st_size
        for path in compute_path.glob("*.safetensors")
    )
    physical_memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    _PLE_RUNTIME_MODE = resolve_ple_runtime_mode(
        requested,
        checkpoint_bytes=checkpoint_bytes,
        physical_memory=physical_memory,
    )
    _PLE_RUNTIME_MODEL_PATH = compute_path
    return _PLE_RUNTIME_MODE


def get_ple_runtime_mode() -> str:
    return _PLE_RUNTIME_MODE


def get_ple_runtime_model_path() -> Path | None:
    return _PLE_RUNTIME_MODEL_PATH


_LOOP_ADAPTER_PATH: Path | None = None
_LOOP_CD_OMEGA_OVERRIDE: float | None = None
_LOOP_CD_REF_OVERRIDE: str | None = None


def configure_loop_runtime(
    model_path: str | Path,
    *,
    loop_cd_omega: float | None = None,
    loop_cd_ref: str | None = None,
) -> Path | None:
    """Detect a ``loop_adapter_mlx`` sidecar beside the checkpoint.

    A sidecar is the pair ``loop_adapter_mlx.safetensors`` +
    ``loop_adapter_mlx.json`` in the model directory. Returns the model
    directory when both exist, else ``None``.
    """
    global _LOOP_ADAPTER_PATH, _LOOP_CD_OMEGA_OVERRIDE, _LOOP_CD_REF_OVERRIDE
    _LOOP_ADAPTER_PATH = None
    _LOOP_CD_OMEGA_OVERRIDE = None
    _LOOP_CD_REF_OVERRIDE = None
    override = os.environ.get("OMLX_LOOP_ADAPTER_PATH", "").strip()
    if override:
        if override.lower() in ("none", "off", "0", "false"):
            return None
        model_dir = Path(override).expanduser().resolve()
    else:
        model_dir = Path(model_path).expanduser().resolve()
    if (
        (model_dir / "loop_adapter_mlx.safetensors").is_file()
        and (model_dir / "loop_adapter_mlx.json").is_file()
    ):
        _LOOP_ADAPTER_PATH = model_dir
        _LOOP_CD_OMEGA_OVERRIDE = (
            None if loop_cd_omega is None else float(loop_cd_omega)
        )
        _LOOP_CD_REF_OVERRIDE = None if loop_cd_ref is None else str(loop_cd_ref)
    return _LOOP_ADAPTER_PATH


def get_loop_adapter_path() -> Path | None:
    return _LOOP_ADAPTER_PATH


def get_loop_cd_overrides() -> tuple[float | None, str | None]:
    return _LOOP_CD_OMEGA_OVERRIDE, _LOOP_CD_REF_OVERRIDE


def _append_indexer_positions(
    cached: Optional[mx.array], position_ids: mx.array
) -> mx.array:
    if cached is None:
        return position_ids
    cached, position_ids = _promote_indexer_positions(cached, position_ids)
    return mx.concatenate([cached, position_ids], axis=-1)


def _promote_indexer_positions(
    cached: mx.array, position_ids: mx.array
) -> tuple[mx.array, mx.array]:
    """Broadcast 2-D text positions up to the other side's 3-D MRoPE rank."""
    if cached.ndim == 3 and position_ids.ndim == 2:
        position_ids = mx.broadcast_to(
            position_ids[None],
            (cached.shape[0], *position_ids.shape),
        )
    elif cached.ndim == 2 and position_ids.ndim == 3:
        cached = mx.broadcast_to(cached[None], (position_ids.shape[0], *cached.shape))
    elif cached.ndim != position_ids.ndim:
        raise ValueError(
            "QSA position IDs must be 2-D text positions or 3-D MRoPE positions, "
            f"got cached={cached.shape} and current={position_ids.shape}."
        )
    return cached, position_ids


class _QSAIndexerCache:
    """Capacity-backed raw and completed-block state shared by QSA caches.

    Raw keys and positions remain part of the public/persisted cache state.
    The normalized, RoPE-rotated block bank is deliberately ephemeral: state
    restore, row extraction/filtering, and rollback can rebuild it exactly from
    those raw tensors without changing the serialized cache schema.
    """

    index_step = 8192
    _raw_compact_keep = 32
    _raw_compact_cap = 256

    def _init_indexer_cache(self):
        self._index_keys = None
        self._index_position_ids = None
        self._index_base_offset = 0
        self._index_offset = 0
        self._index_capacity_managed = True
        self._index_reserved_tokens = 0
        self._invalidate_pooled_indexer()

    def reserve_index_capacity(self, tokens: int) -> None:
        """Reserve a stepped prefill horizon; later growth uses plain steps."""

        self._index_reserved_tokens = max(0, int(tokens))

    @property
    def index_keys(self):
        if self._index_keys is None:
            return None
        local_len = self._index_offset - self._index_base_offset
        if local_len <= 0:
            return self._index_keys[:, :0]
        return self._index_keys[:, :local_len]

    @index_keys.setter
    def index_keys(self, value):
        self._index_keys = value
        self._index_base_offset = 0
        self._index_offset = 0 if value is None else int(value.shape[1])
        self._index_capacity_managed = False
        self._invalidate_pooled_indexer()

    @property
    def index_position_ids(self):
        if self._index_position_ids is None:
            return None
        local_len = self._index_offset - self._index_base_offset
        if local_len <= 0:
            return self._index_position_ids[..., :0]
        return self._index_position_ids[..., :local_len]

    @index_position_ids.setter
    def index_position_ids(self, value):
        self._index_position_ids = value
        self._invalidate_pooled_indexer()

    def has_aligned_indexer(self, expected_offset: int) -> bool:
        """True when raw and/or compacted pooled indexer state covers ``expected_offset``."""
        if self._index_offset != expected_offset:
            return False
        if expected_offset == 0:
            return True
        if self._index_base_offset > 0:
            if self._pooled_index_keys is None or not self._pooled_index_ratio:
                return False
            if self._pooled_index_offset * self._pooled_index_ratio < self._index_base_offset:
                return False
            local_len = self._index_offset - self._index_base_offset
            if local_len > 0:
                if self._index_keys is None or self._index_position_ids is None:
                    return False
                if (
                    self._index_keys.shape[1] < local_len
                    or self._index_position_ids.shape[-1] < local_len
                ):
                    return False
            return True
        if self._index_keys is None or self._index_position_ids is None:
            return False
        return (
            self._index_keys.shape[1] >= expected_offset
            and self._index_position_ids.shape[-1] >= expected_offset
        )

    @property
    def _indexer_state(self):
        keys = self.index_keys
        if keys is not None and self._pooled_index_keys is not None:
            keys = mx.depends(keys, self._pooled_index_keys)
        return keys, self.index_position_ids

    def _restore_indexer_state(self, keys, position_ids):
        if (keys is None) != (position_ids is None):
            raise ValueError("QSA raw keys and positions must be restored together")
        if keys is not None and (
            keys.ndim != 3
            or position_ids.ndim not in {2, 3}
            or keys.shape[1] != position_ids.shape[-1]
        ):
            raise ValueError("Restored QSA raw keys and positions are misaligned")
        self._index_keys = keys
        self._index_position_ids = position_ids
        self._index_base_offset = 0
        self._index_offset = 0 if keys is None else int(keys.shape[1])
        self._index_capacity_managed = False
        self._invalidate_pooled_indexer()

    def _restore_pooled_indexer_state(
        self,
        pooled_keys: mx.array,
        offset: int,
        ratio: int = 4,
        tail_keys: Optional[mx.array] = None,
        tail_positions: Optional[mx.array] = None,
    ) -> None:
        """Restore compacted pooled QSA indexer state (and optional 1..3-token raw tail)."""
        blocks = int(pooled_keys.shape[1])
        base = blocks * ratio
        tail_len = 0 if tail_keys is None else int(tail_keys.shape[1])
        if base + tail_len != int(offset):
            raise ValueError(
                f"Restored pooled QSA state length mismatch: blocks={blocks}*{ratio} + tail={tail_len} != offset={offset}"
            )
        self._pooled_index_keys = pooled_keys
        self._pooled_index_offset = blocks
        self._pooled_index_ratio = int(ratio)
        self._pooled_index_tag = None
        self._index_base_offset = base
        self._index_offset = int(offset)
        self._index_keys = tail_keys
        self._index_position_ids = tail_positions
        self._index_capacity_managed = False

    def _copy_indexer_state_to(self, target: "_QSAIndexerCache", batch_idx: Optional[int] = None) -> None:
        """Copy both compacted pooled bank and raw tail to ``target`` (optionally slicing one batch row)."""
        if self._index_offset == 0 and self._index_keys is None and self._pooled_index_keys is None:
            return
        local_len = self._index_offset - self._index_base_offset
        if self._index_keys is not None and local_len > 0:
            rk = self._index_keys[:, :local_len]
            rp = self._index_position_ids[..., :local_len]
            if batch_idx is not None:
                rk = mx.contiguous(rk[batch_idx : batch_idx + 1])
                rp = mx.contiguous(
                    rp[:, batch_idx : batch_idx + 1] if rp.ndim == 3 else rp[batch_idx : batch_idx + 1]
                )
        else:
            rk, rp = None, None

        if self._pooled_index_keys is not None and self._pooled_index_offset > 0 and self._pooled_index_ratio:
            pk = self._pooled_index_keys[:, : self._pooled_index_offset]
            if batch_idx is not None:
                pk = mx.contiguous(pk[batch_idx : batch_idx + 1])
            target._pooled_index_keys = pk
            target._pooled_index_offset = self._pooled_index_offset
            target._pooled_index_ratio = self._pooled_index_ratio
            target._pooled_index_tag = self._pooled_index_tag
            target._index_base_offset = self._index_base_offset
            target._index_offset = self._index_offset
            target._index_keys = rk
            target._index_position_ids = rp
            target._index_capacity_managed = False
        elif rk is not None:
            target._restore_indexer_state(rk, rp)

    @staticmethod
    def _growth_capacity(current: int, needed: int, step: int) -> int:
        stepped = ((needed + step - 1) // step) * step
        # Cap geometric doubling at 16K tokens so 128K+1 does not trigger a
        # 2.35 GB 2x allocation spike across 18 QSA indexer caches on 32 GB hosts.
        if current >= 16384:
            return stepped
        return max(stepped, 2 * current if current else step)

    def _next_capacity(
        self, current: int, needed: int, step: int, reserve: Optional[int] = None
    ) -> int:
        """Use reserved capacity when known, otherwise amortize growth."""
        if reserve is None:
            reserve = getattr(self, "_index_reserved_tokens", 0)
        if not reserve:
            return self._growth_capacity(current, needed, step)
        target = needed if current >= reserve else max(needed, reserve)
        return ((target + step - 1) // step) * step

    def _ensure_indexer_capacity(
        self,
        sample_keys: mx.array,
        sample_positions: mx.array,
        needed_local: int,
    ) -> None:
        local_len = self._index_offset - self._index_base_offset
        if self._index_keys is None:
            current = 0
        else:
            current = min(
                int(self._index_keys.shape[1]),
                int(self._index_position_ids.shape[-1]),
            )
        if needed_local <= current:
            return
        compact_on = os.environ.get("OMLX_QSA_COMPACT_INDEXER", "1") != "0"
        if compact_on:
            # Raw indexer keys are compacted to a 32-token rollback window once
            # pooled, so size the local staging buffer tightly (no 8K..256K raw allocation).
            step = self._raw_compact_cap
            capacity = ((needed_local + step - 1) // step) * step
        elif self._index_capacity_managed or self._index_reserved_tokens:
            capacity = self._next_capacity(current, needed_local, self.index_step)
        else:
            # The backing buffers belong to a restore/reconstruction caller, so
            # only round up to the step; never second-guess its sizing.
            capacity = (
                (needed_local + self.index_step - 1) // self.index_step
            ) * self.index_step
        new_keys = mx.zeros(
            (sample_keys.shape[0], capacity, sample_keys.shape[-1]),
            dtype=sample_keys.dtype,
        )
        if sample_positions.ndim == 3:
            position_shape = (
                sample_positions.shape[0],
                sample_positions.shape[1],
                capacity,
            )
        else:
            position_shape = (sample_positions.shape[0], capacity)
        new_positions = mx.zeros(position_shape, dtype=sample_positions.dtype)
        if self._index_keys is not None and local_len > 0:
            new_keys[:, :local_len] = self._index_keys[:, :local_len]
            new_positions[..., :local_len] = self._index_position_ids[..., :local_len]
        self._index_keys = new_keys
        self._index_position_ids = new_positions
        self._index_capacity_managed = True

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        if keys.ndim != 3 or position_ids.ndim not in {2, 3}:
            raise ValueError("QSA index updates require [B,S,D] keys and positions")
        length = int(keys.shape[1])
        if position_ids.shape[-1] != length:
            raise ValueError("QSA index update keys and positions are misaligned")

        local_len = self._index_offset - self._index_base_offset
        if self._index_position_ids is not None:
            if self._index_position_ids.ndim == 3 and position_ids.ndim == 2:
                position_ids = mx.broadcast_to(
                    position_ids[None],
                    (self._index_position_ids.shape[0], *position_ids.shape),
                )
            elif self._index_position_ids.ndim == 2 and position_ids.ndim == 3:
                # MRoPE promotion is rare. Collapse the old position backing to
                # its logical prefix so the capacity grow below creates a
                # writable three-coordinate allocation.
                old_positions = self._index_position_ids[..., :local_len]
                self._index_position_ids = mx.broadcast_to(
                    old_positions[None],
                    (position_ids.shape[0], *old_positions.shape),
                )
                self._index_capacity_managed = False
            elif self._index_position_ids.ndim != position_ids.ndim:
                raise ValueError("QSA position rank changed incompatibly")

        local_end = local_len + length
        self._ensure_indexer_capacity(keys, position_ids, local_end)
        self._index_keys[:, local_len:local_end] = keys
        self._index_position_ids[..., local_len:local_end] = position_ids
        self._index_offset += length
        return self.index_keys, self.index_position_ids

    def _invalidate_pooled_indexer(self):
        self._pooled_index_keys = None
        self._pooled_index_offset = 0
        self._pooled_index_ratio = None
        self._pooled_index_tag = None

    def _compact_raw_indexer(self, compress_ratio: int, complete_blocks: int) -> None:
        """Drop raw indexer keys already pooled beyond the 32-token rollback margin."""
        if (
            getattr(self, "_commit_p1_hold_compact", False)
            or self._index_keys is None
            or self._index_position_ids is None
            or os.environ.get("OMLX_QSA_COMPACT_INDEXER", "1") == "0"
        ):
            return
        local_len = self._index_offset - self._index_base_offset
        if local_len <= self._raw_compact_cap:
            return
        keep_blocks = max(1, self._raw_compact_keep // compress_ratio)
        base_blocks = self._index_base_offset // compress_ratio
        new_base_blocks = max(base_blocks, complete_blocks - keep_blocks)
        new_base = new_base_blocks * compress_ratio
        if new_base <= self._index_base_offset:
            return
        shift = new_base - self._index_base_offset
        rem = self._index_offset - new_base
        cap = max(self._raw_compact_cap, ((rem + self._raw_compact_cap - 1) // self._raw_compact_cap) * self._raw_compact_cap)
        new_keys = mx.zeros(
            (self._index_keys.shape[0], cap, self._index_keys.shape[-1]),
            dtype=self._index_keys.dtype,
        )
        if self._index_position_ids.ndim == 3:
            pos_shape = (self._index_position_ids.shape[0], self._index_position_ids.shape[1], cap)
        else:
            pos_shape = (self._index_position_ids.shape[0], cap)
        new_pos = mx.zeros(pos_shape, dtype=self._index_position_ids.dtype)
        if rem > 0:
            new_keys[:, :rem] = self._index_keys[:, shift : shift + rem]
            new_pos[..., :rem] = self._index_position_ids[..., shift : shift + rem]
        self._index_keys = new_keys
        self._index_position_ids = new_pos
        self._index_base_offset = new_base
        self._index_capacity_managed = True

    def pooled_indexer_keys(
        self,
        compress_ratio: int,
        index_key_norm,
        apply_index_rope,
        *,
        cache_tag=None,
    ) -> mx.array:
        """Return the completed block bank, computing only its new suffix."""

        complete_blocks = self._index_offset // compress_ratio
        # Adopt cache_tag lazily when restored from pooled SSD prefix cache.
        if (
            self._pooled_index_keys is not None
            and self._pooled_index_tag is None
            and self._pooled_index_ratio == compress_ratio
            and self._pooled_index_offset <= complete_blocks
        ):
            self._pooled_index_tag = (
                None if cache_tag is None else weakref.ref(cache_tag)
            )
        tag = self._pooled_index_tag
        if cache_tag is None:
            same_tag = tag is None
        else:
            same_tag = tag is not None and tag() is cache_tag
        if (
            self._pooled_index_ratio != compress_ratio
            or not same_tag
            or self._pooled_index_offset > complete_blocks
        ):
            if self._index_base_offset > 0:
                raise ValueError(
                    "Cannot rebuild compacted QSA pooled keys after raw prefix was dropped"
                )
            self._invalidate_pooled_indexer()
            self._pooled_index_ratio = compress_ratio
            self._pooled_index_tag = (
                None if cache_tag is None else weakref.ref(cache_tag)
            )

        start_block = self._pooled_index_offset
        if start_block < complete_blocks:
            if self._index_keys is None or self._index_position_ids is None:
                raise ValueError("QSA pooled keys require raw indexer state for new blocks")
            base_blocks = self._index_base_offset // compress_ratio
            if start_block < base_blocks:
                raise ValueError(
                    f"QSA raw indexer base ({base_blocks} blocks) moved past start_block ({start_block})"
                )
            new_pooled = pool_completed_index_keys(
                self.index_keys,
                self.index_position_ids,
                compress_ratio=compress_ratio,
                index_key_norm=index_key_norm,
                apply_index_rope=apply_index_rope,
                start_block=start_block - base_blocks,
                stop_block=complete_blocks - base_blocks,
            )
            current_capacity = (
                0
                if self._pooled_index_keys is None
                else int(self._pooled_index_keys.shape[1])
            )
            if complete_blocks > current_capacity:
                block_step = max(1, self.index_step // compress_ratio)
                reserved = getattr(self, "_index_reserved_tokens", 0)
                capacity = self._next_capacity(
                    current_capacity,
                    complete_blocks,
                    block_step,
                    reserve=(reserved // compress_ratio if reserved else 0),
                )
                new_buffer = mx.zeros(
                    (new_pooled.shape[0], capacity, new_pooled.shape[-1]),
                    dtype=new_pooled.dtype,
                )
                if self._pooled_index_keys is not None and start_block:
                    new_buffer[:, :start_block] = self._pooled_index_keys[
                        :, :start_block
                    ]
                self._pooled_index_keys = new_buffer
            self._pooled_index_keys[:, start_block:complete_blocks] = new_pooled
            self._pooled_index_offset = complete_blocks

        self._compact_raw_indexer(compress_ratio, complete_blocks)

        if self._pooled_index_keys is None:
            if self._index_keys is None:
                raise ValueError("QSA pooled keys require raw or restored indexer state")
            return mx.zeros(
                (self._index_keys.shape[0], 0, self._index_keys.shape[-1]),
                dtype=self._index_keys.dtype,
            )
        return self._pooled_index_keys[:, : self._pooled_index_offset]

    def _trim_indexer(self, length: int):
        new_offset = min(self._index_offset, max(0, int(length)))
        if self._pooled_index_keys is not None and self._pooled_index_ratio:
            ratio = self._pooled_index_ratio
            if new_offset < self._index_base_offset:
                if new_offset % ratio != 0:
                    raise ValueError(
                        f"Cannot trim compacted QSA indexer past base={self._index_base_offset} "
                        f"to unaligned offset={new_offset} (compress_ratio={ratio})"
                    )
                self._index_offset = new_offset
                self._pooled_index_offset = new_offset // ratio
                self._index_keys = None
                self._index_position_ids = None
                self._index_base_offset = new_offset
                self._index_capacity_managed = False
                return
            self._index_offset = new_offset
            self._pooled_index_offset = min(
                self._pooled_index_offset,
                new_offset // ratio,
            )
        else:
            self._index_offset = new_offset
            self._invalidate_pooled_indexer()

    def _seed_batch_indexer(self, batch: "BatchQSAKVCache", pad: int) -> None:
        """Populate ``batch`` indexer buffers and ``_BatchPooledBank`` from singleton state."""
        total = int(self._index_offset)
        if total <= 0:
            return
        base = int(self._index_base_offset)
        local_len = total - base
        left_pad = pad + base
        if self._index_keys is not None and local_len > 0:
            ik = self._index_keys[:, :local_len]
            pos = self._index_position_ids[..., :local_len]
        elif self._pooled_index_keys is not None:
            ik = mx.zeros(
                (1, 0, self._pooled_index_keys.shape[-1]),
                dtype=self._pooled_index_keys.dtype,
            )
            pos = mx.zeros((1, 0), dtype=mx.int32)
        else:
            return
        if left_pad:
            ik = mx.pad(ik, [(0, 0), (left_pad, 0), (0, 0)])
            pos = mx.pad(
                pos,
                [(0, 0), (0, 0), (left_pad, 0)] if pos.ndim == 3 else [(0, 0), (left_pad, 0)],
            )
        batch.index_keys = ik
        batch.index_position_ids = pos
        batch.index_offset = int(ik.shape[1])
        if (
            self._pooled_index_keys is not None
            and self._pooled_index_offset > 0
            and self._pooled_index_ratio
        ):
            bank = _BatchPooledBank(1, self._pooled_index_ratio, self._pooled_index_tag)
            bank.keys = mx.contiguous(
                self._pooled_index_keys[:, : self._pooled_index_offset]
            )
            bank.blocks = [int(self._pooled_index_offset)]
            bank.tokens = [total]
            bank.compacted = [base > 0]
            batch._pooled_bank = bank

    @property
    def indexer_nbytes(self):
        size = 0
        for array in (
            self._index_keys,
            self._index_position_ids,
            self._pooled_index_keys,
        ):
            if array is not None:
                size += array.nbytes
        return size


class QSAKVCache(_QSAIndexerCache, KVCache):
    """KV cache with the raw indexer keys and multimodal positions used by QSA."""

    _omlx_mtp_verify_attention_cache = True
    _omlx_mtp_batched_head_cache = True

    # Hybrid/TurboQuant caches do not currently expose a way to carry the
    # indexer's unprojected keys. Uniform quantization uses the specialized
    # QSAQuantizedKVCache below; other schemes leave this cache in float.
    preserve_auxiliary_kv_state = True
    step = 8192
    geometric_growth = True
    _loop_cd_thinking: bool | None = None

    def __init__(self):
        super().__init__()
        self._init_indexer_cache()
        self._loop_cd_thinking = None

    @property
    def state(self):
        if self.keys is None:
            return None, None, *self._indexer_state
        return (
            self.keys[..., : self.offset, :],
            self.values[..., : self.offset, :],
            *self._indexer_state,
        )

    @state.setter
    def state(self, value):
        self.keys, self.values, index_keys, index_position_ids = value
        self.offset = 0 if self.keys is None else self.keys.shape[2]
        self._geometric_capacity_managed = False
        self._restore_indexer_state(index_keys, index_position_ids)

    def trim(self, n):
        n = min(self.offset, n)
        self._trim_indexer(self.offset - n)
        super().trim(n)
        return n

    def _omlx_clone_prefix(self, length):
        keys, values, index_keys, positions = self.state
        clone = type(self)()
        clone.state = (
            keys[..., :length, :] + 0,
            values[..., :length, :] + 0,
            index_keys[:, :length] + 0 if index_keys is not None else None,
            positions[..., :length] + 0 if positions is not None else None,
        )
        if self._pooled_index_keys is not None:
            pooled = min(
                self._pooled_index_offset, length // self._pooled_index_ratio
            )
            clone._pooled_index_keys = self._pooled_index_keys[:, :pooled] + 0
            clone._pooled_index_offset = pooled
            clone._pooled_index_tag = self._pooled_index_tag
            clone._pooled_index_ratio = self._pooled_index_ratio
        return clone

    def extract(self, idx):
        cache = QSAKVCache()
        cache._loop_cd_thinking = self._loop_cd_thinking
        if self.keys is not None:
            rows = self.keys.shape[0]
            cache.keys = own_row(self.keys[idx : idx + 1, :, : self.offset, :], rows)
            cache.values = own_row(
                self.values[idx : idx + 1, :, : self.offset, :], rows
            )
            cache.offset = self.offset
            cache._geometric_capacity_managed = False
        self._copy_indexer_state_to(cache, batch_idx=idx)
        return cache

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        if self._index_keys is not None:
            self._index_keys = self._index_keys[batch_indices]
            if self._index_position_ids.ndim == 3:
                self._index_position_ids = self._index_position_ids[:, batch_indices]
            else:
                self._index_position_ids = self._index_position_ids[batch_indices]
        if self._pooled_index_keys is not None:
            self._pooled_index_keys = self._pooled_index_keys[batch_indices]

    def to_batch(self, left_padding):
        """Convert a singleton QSA cache without dropping indexer state."""

        batch = BatchQSAKVCache(left_padding)
        padding = mx.array(left_padding)
        batch._loop_cd_thinking = [self._loop_cd_thinking] * int(padding.size)
        if self.empty() and self._index_offset == 0 and self.index_keys is None:
            return batch
        if padding.size != 1:
            raise ValueError(
                "A warm QSA cache can only seed one batch row, got "
                f"left_padding={padding.tolist()}"
            )
        pad = int(padding.item())
        if not self.empty():
            keys, values = self.state[:2]
            if pad:
                keys = mx.pad(keys, [(0, 0), (0, 0), (pad, 0), (0, 0)])
                values = mx.pad(values, [(0, 0), (0, 0), (pad, 0), (0, 0)])
            elif _separate_kv_width(self.offset):
                keys, values = self.keys[:], self.values[:]
            batch.kv_cache.state = (
                keys,
                values,
                mx.array([self.offset], dtype=mx.int32),
                padding.astype(mx.int32),
            )
            if not pad and keys.shape[2] > self.offset:
                batch.kv_cache._idx = batch.kv_cache._width = self.offset
        self._seed_batch_indexer(batch, pad)
        return batch

    @classmethod
    def merge(cls, caches):
        return BatchQSAKVCache.merge(caches)

    def _kv_bytes_per_token(self) -> int:
        return (self.keys.nbytes + self.values.nbytes) // max(1, self.keys.shape[2])

    def prefill_decode_headroom(self, extra: int, max_tokens: int | None) -> int:
        """Bound spare K/V by the reply plus its last verification window."""
        spare = self.step + extra
        if max_tokens is None:
            return spare
        return min(spare, max_tokens + _GATHERED_BATCH_MAX_QUERY)

    def _reserved_capacity(self, tokens: int) -> int:
        return -(-int(tokens) // self.step) * self.step

    def _restored_index_growth(self) -> int:
        if self._index_capacity_managed or self._index_keys is None:
            return 0
        current = int(self._index_keys.shape[1])
        target = self._index_reserved_tokens
        if not current or target <= current:
            return 0
        return self._next_capacity(current, target, self.index_step) - current

    def prefill_capacity_bytes(self, tokens: int) -> int:
        """Bytes ``reserve_prefill_capacity(tokens)`` would add."""
        if self.keys is None:
            return 0
        added = self._reserved_capacity(tokens) - self.keys.shape[2]
        if added <= 0:
            return 0
        size = added * self._kv_bytes_per_token()
        growth = self._restored_index_growth()
        if growth:
            raw = self._index_keys.nbytes + self._index_position_ids.nbytes
            size += growth * (raw // self._index_keys.shape[1])
        return size

    def prefill_spare_bytes(self) -> int:
        """Bytes of K/V capacity beyond the tokens written so far."""
        if self.keys is None:
            return 0
        return (self.keys.shape[2] - self.offset) * self._kv_bytes_per_token()

    def reserve_prefill_capacity(self, tokens: int) -> list:
        """Size K/V for a known prompt length in one allocation.

        Geometric regrowth leaves up to half the buffer unused and the old
        copy in the MLX pool. After a reservation the cache grows in plain
        steps, like the indexer. Returns the arrays to evaluate.
        """
        if not self.prefill_capacity_bytes(tokens):
            return []
        capacity = self._reserved_capacity(tokens)
        for name in ("keys", "values"):
            old = getattr(self, name)
            new = mx.zeros((*old.shape[:2], capacity, old.shape[3]), dtype=old.dtype)
            new[..., : self.offset, :] = old[..., : self.offset, :]
            setattr(self, name, new)
        self.geometric_growth = False
        arrays = [self.keys, self.values]
        if self._restored_index_growth():
            self._ensure_indexer_capacity(
                self._index_keys, self._index_position_ids, self._index_reserved_tokens
            )
            arrays.extend([self._index_keys, self._index_position_ids])
        return arrays

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        cache = QSAQuantizedKVCache(group_size=group_size, bits=bits)
        cache._loop_cd_thinking = self._loop_cd_thinking
        if self.keys is None and self._index_offset == 0 and self.index_keys is None:
            return cache
        base = super().to_quantized(group_size=group_size, bits=bits)
        cache.keys = None if base.keys is None else tuple(base.keys)
        cache.values = None if base.values is None else tuple(base.values)
        cache.offset = base.offset
        cache._geometric_capacity_managed = self.keys is not None and (
            self.keys.shape[2] >= self.step
        )
        self._copy_indexer_state_to(cache)
        return cache

    @property
    def nbytes(self):
        return super().nbytes + self.indexer_nbytes


class _BatchPooledBank:
    """Completed QSA blocks of every row of a batch, each row anchored at its
    first real token: ``keys[i, j]`` pools row ``i``'s tokens ``ratio * j`` to
    ``ratio * j + ratio - 1`` counted from that token, exactly what a fresh
    singleton cache over the row pools.

    ``blocks[i]`` is row ``i``'s pooled watermark and ``tokens[i]`` a lower
    bound on its length, kept so a rollback can clamp the watermark on the
    host, as ``_QSAIndexerCache._trim_indexer`` does for a singleton. The
    owning indexer is held weakly (it also keeps deepcopy of the cache cheap).
    """

    __slots__ = ("keys", "blocks", "tokens", "ratio", "tag", "compacted")

    def __init__(self, rows: int, ratio: int, tag: Any):
        self.keys = None
        self.blocks = [0] * rows
        self.tokens = [0] * rows
        self.compacted = [False] * rows
        self.ratio = ratio
        self.tag = (
            None
            if tag is None
            else (tag if isinstance(tag, weakref.ReferenceType) else weakref.ref(tag))
        )

    def owned_by(self, rows: int, ratio: int, tag: Any) -> bool:
        if len(self.blocks) != rows or self.ratio != ratio:
            return False
        if self.tag is None:
            if tag is not None and self.keys is not None:
                self.tag = weakref.ref(tag)
                return True
            return tag is None
        return tag is not None and self.tag() is tag

    def drop_tail(self, row: int, tokens: int) -> None:
        """Row ``row`` lost its last ``tokens`` tokens; keep only intact blocks."""
        self.tokens[row] = max(0, self.tokens[row] - int(tokens))
        self.blocks[row] = min(self.blocks[row], self.tokens[row] // self.ratio)

    def select(self, rows: list[int]) -> "_BatchPooledBank":
        kept = _BatchPooledBank(len(rows), self.ratio, None)
        kept.tag = self.tag
        kept.blocks = [self.blocks[row] for row in rows]
        kept.tokens = [self.tokens[row] for row in rows]
        kept.compacted = [self.compacted[row] for row in rows]
        if self.keys is not None and rows:
            kept.keys = self.keys[mx.array(rows, dtype=mx.int32)]
        return kept

    def join(self, other: Optional["_BatchPooledBank"], other_rows: int) -> "_BatchPooledBank":
        """This bank's rows followed by ``other``'s (or ``other_rows`` empty rows)."""
        joined_tag = self.tag
        if other is not None:
            if other.ratio != self.ratio:
                other = None
            elif self.tag is not None and other.tag is not None:
                if other.tag() is not self.tag():
                    other = None
            elif joined_tag is None and other.tag is not None:
                joined_tag = other.tag
        joined = _BatchPooledBank(len(self.blocks) + other_rows, self.ratio, None)
        joined.tag = joined_tag
        joined.blocks = self.blocks + (other.blocks if other else [0] * other_rows)
        joined.tokens = self.tokens + (other.tokens if other else [0] * other_rows)
        joined.compacted = self.compacted + (
            other.compacted if other else [False] * other_rows
        )
        parts = [self.keys, None if other is None else other.keys]
        if any(part is not None for part in parts):
            width = max(int(part.shape[1]) for part in parts if part is not None)
            sample = next(part for part in parts if part is not None)
            padded = []
            for part, rows in zip(parts, (len(self.blocks), other_rows)):
                if part is None:
                    part = mx.zeros((rows, width, sample.shape[-1]), dtype=sample.dtype)
                elif part.shape[1] < width:
                    part = mx.pad(part, [(0, 0), (0, width - part.shape[1]), (0, 0)])
                padded.append(part)
            joined.keys = mx.concatenate(padded, axis=0)
        return joined


def _separate_kv_width(width: int) -> bool:
    blocks = width // qsa_nax.COMPRESS
    return blocks > 32 * 1024 or _select_per_thread(blocks) is None


class _IndependentKV:
    def __init__(self, sources, lengths, width):
        self.rows = []
        for source, length in zip(sources, lengths):
            row = KVCache()
            row.keys, row.values = source.keys[:], source.values[:]
            row.offset = length
            row.step = QSAKVCache.step
            self.rows.append(row)
        self.padding = [width - length for length in lengths]
        self.bank = BatchKVCache(self.padding)
        self.bank._idx = width
        self.bank.offset = self.bank.offset + width

    @property
    def offset(self):
        return self.bank.offset

    @property
    def _idx(self):
        return self.bank._idx

    @property
    def left_padding(self):
        return self.bank.left_padding

    def update_and_fetch(self, keys, values):
        tails = _deferred.tails(self.bank) or [0] * len(self.rows)
        for i, row in enumerate(self.rows):
            row.offset = self.bank._idx - self.padding[i] - tails[i]
            row.update_and_fetch(keys[i : i + 1], values[i : i + 1])
        self.bank._idx += keys.shape[2]
        self.bank.offset = self.bank.offset + keys.shape[2]
        return tuple(r.keys for r in self.rows), tuple(r.values for r in self.rows)

    def aligned(self, name):
        for row, pad in zip(self.rows, self.padding):
            x = getattr(row, name)[:, :, : self.bank._idx - pad]
            yield mx.pad(x, [(0, 0), (0, 0), (pad, 0), (0, 0)]) if pad else x

    def materialize(self):
        self.bank.keys = mx.concatenate(list(self.aligned("keys")))
        self.bank.values = mx.concatenate(list(self.aligned("values")))

    def extract(self, i):
        length = self.bank._idx - self.padding[i]
        row = self.rows[i]
        out = KVCache()
        out.state = row.keys[:, :, :length], row.values[:, :, :length]
        return out


_MAX_ROW_TAIL = 64


class BatchQSAKVCache:
    """Batch KV cache that keeps QSA raw keys and text/MRoPE positions aligned."""

    _omlx_mtp_batch_rollback_cache = True
    _omlx_mtp_verify_attention_cache = True

    # Completed-block bank of every row (_BatchPooledBank). The batched indexer
    # pools each row anchored at its first real token; the bank keeps those
    # blocks across steps so a step pools only the blocks it completes. It is
    # derived state, never serialized: every path that reassigns the raw bank
    # through the public setters drops it, and the paths that keep row content
    # in place (append, rollback, filter, extend, trim) carry or clamp it.
    _pooled_bank = None

    # The bank grows by this many blocks at a time.
    pooled_bank_step = 256

    # Raw keys and positions live in a buffer that grows on the batch KV
    # capacity ladder with this minimum grain, so an append writes in place.
    index_step = 1024

    # True while the backing buffers are wider than ``index_offset``.
    _index_capacity_managed = False

    def __init__(self, left_padding):
        self._kv = BatchKVCache(left_padding)
        self._independent = None
        self.index_keys = None
        self.index_position_ids = None
        self.index_offset = 0
        self._loop_cd_thinking: list[bool | None] | None = None

    @property
    def kv_cache(self):
        """Materialize aligned storage for callers requiring a dense bank."""
        if self._independent is not None:
            self.realign_tails()
            self._materialize_kv()
        return self._kv

    def _materialize_kv(self):
        self._independent.materialize()
        self._independent = None

    def _keep_independent(self, sources, lengths, width):
        if (
            not 2 <= len(sources) <= qsa_verify._MAX_SEPARATE_ROWS
            or min(lengths) <= 0
            or not _separate_kv_width(max(lengths))
        ):
            return False
        if not all(
            c.keys.shape[:2] == (1, 2)
            and c.keys.shape[-1] == qsa_nax.HEAD_DIM
            and c.keys.shape == c.values.shape
            and c.keys.dtype == c.values.dtype == mx.bfloat16
            for c in sources
        ):
            return False
        self._independent = _IndependentKV(sources, lengths, width)
        self._kv = self._independent.bank
        return True

    def _extend_independent(self, other, width):
        if type(self) is not BatchQSAKVCache or not _separate_kv_width(width):
            return False
        sources, lengths = [], []
        for cache in (self, other):
            rows = cache._independent
            if rows is not None:
                sources.extend(rows.rows)
                lengths.extend(cache._idx - pad for pad in rows.padding)
            elif cache.empty():
                return False
            elif cache._kv._keys.shape[0] == 1 and cache.left_padding.tolist() == [0]:
                sources.append(cache._kv)
                lengths.append(cache._idx)
            else:
                # mlx: a view of one row keeps the whole donor bank alive.
                for i in range(len(cache.offset)):
                    row = cache._kv.extract(i)
                    sources.append(row)
                    lengths.append(row.offset)
        return self._keep_independent(sources, lengths, width)

    @property
    def _omlx_row_local_kv(self):
        return self._independent is not None

    def live_arrays(self):
        if self._independent is None:
            return self.state
        return (
            [r.state for r in self._independent.rows],
            self.offset,
            self.left_padding,
            self.index_keys,
            self.index_position_ids,
        )

    # Invariant: after a deferred ragged rollback row ``r`` holds its tokens in
    # ``[left_padding[r], _idx - tail[r])`` of the raw indexer bank and the K/V
    # bank, or in ``[0, _idx - left_padding[r] - tail[r])`` of its own K/V row.
    # - The gathered batch arm and a dense verify read tails.
    # - Every other reader realigns first.

    def ragged_tails(self) -> Optional[list[int]]:
        """Per-row tails of a deferred ragged rollback, or None."""
        return _deferred.tails(self._kv)

    def trim_right(self, right_padding) -> None:
        """Drop each row's last ``right_padding[i]`` tokens without a roll."""
        rows = [int(value) for value in right_padding]
        if not any(rows):
            return
        kv = self._kv
        if (
            (self._independent is None and kv.keys is None)
            or self.index_keys is None
            or self.index_offset != kv._idx
            or len(rows) != int(kv.offset.shape[0])
        ):
            self.prepare(right_padding=rows)
            self.finalize()
            return
        if self._pooled_bank is not None:
            for row, tokens in enumerate(rows):
                if tokens:
                    self._pooled_bank.drop_tail(row, tokens)
        kv.offset = kv.offset - mx.array(rows, dtype=kv.offset.dtype)
        prior = kv.__dict__.get(_deferred.TAIL) or [0] * len(rows)
        tails = [a + b for a, b in zip(prior, rows)]
        common = min(tails)
        if common:
            kv._idx -= common
            self._cut_index_width(common)
            tails = [tail - common for tail in tails]
        if any(tails):
            kv.__dict__[_deferred.TAIL] = tails
        else:
            kv.__dict__.pop(_deferred.TAIL, None)
        if max(tails) > _MAX_ROW_TAIL:
            self.realign_tails()

    def realign_tails(self) -> None:
        """Roll every row right by its tail, as the stock finalize would have."""
        tails = self.ragged_tails()
        if tails is None:
            self._kv.__dict__.pop(_deferred.TAIL, None)
            return
        padding = [pad + tail for pad, tail in zip(self.left_padding.tolist(), tails)]
        if self._independent is None:
            _deferred.realign(self._kv)
        else:
            self._kv.__dict__.pop(_deferred.TAIL)
            self._independent.padding = padding
        self._kv.left_padding = mx.array(padding, dtype=self.left_padding.dtype)
        if self.index_keys is not None:
            self._roll_index_bank(mx.array(tails, dtype=mx.int32), max(tails))

    def _roll_index_bank(self, shifts: mx.array, max_shift: int) -> None:
        # Only the logical prefix rolls; a capacity buffer keeps its width.
        length = int(self.index_keys.shape[1])
        self._index_keys = _roll_logical_prefix(
            self._index_keys, shifts, length, axis=1, max_shift=max_shift
        )
        if self._index_position_ids.ndim == 3:
            self._index_position_ids = _roll_logical_prefix(
                self._index_position_ids,
                shifts[None],
                length,
                axis=2,
                max_shift=max_shift,
            )
        else:
            self._index_position_ids = _roll_logical_prefix(
                self._index_position_ids,
                shifts,
                length,
                axis=1,
                max_shift=max_shift,
            )

    # ``index_keys`` / ``index_position_ids`` behave as plain exact-width
    # attributes. Assigning either from outside (merge, state, cache restore,
    # tests) adopts the array as is and drops the bank; the methods below that
    # keep each row's content in place relative to its first real token write
    # the backing fields instead.
    @property
    def index_keys(self):
        keys = self._index_keys
        if keys is None or not self._index_capacity_managed:
            return keys
        return keys[:, : self.index_offset]

    @index_keys.setter
    def index_keys(self, value):
        self._release_index_capacity()
        self._index_keys = value
        self._pooled_bank = None

    @property
    def index_position_ids(self):
        positions = self._index_position_ids
        if positions is None or not self._index_capacity_managed:
            return positions
        return positions[..., : self.index_offset]

    @index_position_ids.setter
    def index_position_ids(self, value):
        self._release_index_capacity()
        self._index_position_ids = value
        self._pooled_bank = None

    def _release_index_capacity(self):
        """Cut a capacity buffer to its logical prefix before a plain set.

        Keys and positions are assigned one at a time, so the partner that is
        not assigned yet must already be exact-width.
        """
        if not self._index_capacity_managed:
            return
        self._index_capacity_managed = False
        self._index_keys = self._index_keys[:, : self.index_offset]
        self._index_position_ids = self._index_position_ids[..., : self.index_offset]

    def _adopt_index_capacity(self, keys, positions, length: int) -> None:
        """Take capacity buffers whose first ``length`` columns are the bank."""
        self._index_keys = keys
        self._index_position_ids = positions
        self._index_capacity_managed = True
        self.index_offset = length

    @property
    def keys(self):
        # Parent vector rollback uses this to select prepare/finalize, which
        # restore both the KV rows and their raw QSA indexer positions.
        self.realign_tails()
        return self.kv_cache.keys

    @property
    def values(self):
        self.realign_tails()
        return self.kv_cache.values

    @property
    def offset(self):
        return self._kv.offset

    @property
    def _idx(self):
        # Parent attention/position code needs the physical padded cache width.
        return self._kv._idx

    @property
    def left_padding(self):
        return self._kv.left_padding

    def update_and_fetch(self, keys, values):
        kv = self.kv_cache
        tails = self.ragged_tails()
        if tails is not None:
            if len(tails) == int(keys.shape[0]):
                return _deferred.append_with_tails(kv, keys, values, tails)
            self.realign_tails()
        return kv.update_and_fetch(keys, values)

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        tails = self.ragged_tails()
        if tails is None:
            return self._append_indexer(keys, position_ids)
        cached = self.index_keys
        if (
            cached is None
            or cached.dtype != keys.dtype
            or len(tails) != int(keys.shape[0])
        ):
            self.realign_tails()
            return self._append_indexer(keys, position_ids)
        start = self.index_offset
        length = int(keys.shape[1])
        out = self._append_indexer(keys, position_ids)
        positions = _promote_indexer_positions(self._index_position_ids, position_ids)[1]
        for row, tail in enumerate(tails):
            if not tail:
                continue
            begin = start - tail
            self._index_keys[row : row + 1, begin : begin + length] = keys[row : row + 1]
            self._index_position_ids[..., row : row + 1, begin : begin + length] = (
                positions[..., row : row + 1, :]
            )
        return out

    def _append_indexer(self, keys: mx.array, position_ids: mx.array):
        cached_keys = self.index_keys
        cached_positions = self.index_position_ids
        if cached_keys is None:
            self.index_keys = keys
            self.index_position_ids = position_ids
            self.index_offset = self.index_keys.shape[1]
            return self.index_keys, self.index_position_ids
        cached_positions, position_ids = _promote_indexer_positions(
            cached_positions, position_ids
        )
        if (
            cached_keys.dtype != keys.dtype
            or cached_positions.dtype != position_ids.dtype
        ):
            # concatenate promotes; blocks pooled at the old key dtype differ.
            bank = self._pooled_bank if cached_keys.dtype == keys.dtype else None
            self.index_keys = mx.concatenate([cached_keys, keys], axis=1)
            self.index_position_ids = mx.concatenate(
                [cached_positions, position_ids], axis=-1
            )
            self._pooled_bank = bank
            self.index_offset = self.index_keys.shape[1]
            return self.index_keys, self.index_position_ids

        # An append keeps every row's content in place: the bank stays.
        start = int(cached_keys.shape[1])
        end = start + int(keys.shape[1])
        self._reserve_index(end, cached_keys, cached_positions)
        if cached_positions.ndim != self._index_position_ids.ndim:
            self._index_position_ids, _ = _promote_indexer_positions(
                self._index_position_ids, position_ids
            )
        self._index_keys[:, start:end] = keys
        self._index_position_ids[..., start:end] = position_ids
        self.index_offset = end
        return self.index_keys, self.index_position_ids

    def _reserve_index(self, end: int, keys: mx.array, positions: mx.array) -> None:
        if self._index_capacity_managed and end <= int(self._index_keys.shape[1]):
            return
        start = int(keys.shape[1])
        capacity = _ladder_capacity(end, self.index_step)
        new_keys = mx.zeros((keys.shape[0], capacity, keys.shape[-1]), dtype=keys.dtype)
        new_positions = mx.zeros(
            (*positions.shape[:-1], capacity), dtype=positions.dtype
        )
        if start:
            new_keys[:, :start] = keys
            new_positions[..., :start] = positions
        self._adopt_index_capacity(new_keys, new_positions, start)

    def takes_rows(self, index_keys_dtype, positions: mx.array) -> bool:
        """Whether ``append_rows`` can write a packed step in place."""
        held = self.index_position_ids
        return (
            self._independent is None
            and held is not None
            and self.index_offset == self._idx
            and self._index_keys.dtype == index_keys_dtype
            and held.ndim == positions.ndim + 1
            and held.dtype == positions.dtype
        )

    def append_rows(self, keys, values, index_keys, positions, layout):
        """Write a packed step's rows, each behind its request's last token.

        Every request advances by ``layout.cap`` columns, as in a rectangular block.
        """
        kv, end = self._kv, self.index_offset + layout.cap
        self._reserve_index(end, self.index_keys, self.index_position_ids)
        starts, ends = _deferred.open_rows(kv, layout.cap)
        columns = layout.columns(ends)
        self._index_keys[layout.request, columns] = index_keys
        self._index_position_ids[..., layout.request, columns] = positions
        self.index_offset = end
        bank = _deferred.append_rows(kv, keys, values, layout)
        kv.offset += layout.cap
        kv._idx += layout.cap
        return *bank, layout.spans(starts, ends, None)

    def prepare(self, **kwargs):
        self.realign_tails()
        right_padding = kwargs.get("right_padding")
        if right_padding is not None:
            # Rows whose last right_padding[i] columns finalize() will roll into
            # their left padding: speculative tokens a vector rollback rejects,
            # or the padding of a right-padded prompt that is appended in
            # between. Kept on the host for the bank.
            self._pending_right_padding = [int(value) for value in right_padding]
        self.kv_cache.prepare(**kwargs)

    def pooled_indexer_rows(
        self,
        paddings: list[int],
        compress_ratio: int,
        index_key_norm,
        apply_index_rope,
        *,
        cache_tag=None,
        rows: Optional[list[int]] = None,
    ) -> mx.array:
        """Completed-block bank ``[B, blocks, D]`` of every row (or ``rows``),
        row ``i``'s real tokens starting at column ``paddings[i]``: the blocks
        a fresh singleton cache over ``index_keys[i, paddings[i]:]`` would
        pool, left-aligned per row and zero past each row's own count. Only
        blocks completed since the previous call are pooled."""

        batch = int(self._index_keys.shape[0])
        bank = self._pooled_bank
        if bank is None or not bank.owned_by(batch, compress_ratio, cache_tag):
            bank = self._pooled_bank = _BatchPooledBank(batch, compress_ratio, cache_tag)
        positions = self.index_position_ids
        tails = self.ragged_tails() or [0] * batch
        needed = 0
        for row in range(batch) if rows is None else rows:
            padding = paddings[row]
            tokens = self.index_offset - padding - tails[row]
            complete = tokens // compress_ratio
            needed = max(needed, complete)
            # The row only grew since the watermark was set, or a rollback
            # already clamped it; either way blocks below it are intact.
            start = min(bank.blocks[row], complete)
            bank.tokens[row] = tokens
            bank.blocks[row] = complete
            if start == complete:
                continue
            begin = padding + start * compress_ratio
            end = padding + complete * compress_ratio
            pooled = pool_completed_index_keys(
                self.index_keys[row : row + 1, begin:end],
                (
                    positions[:, row : row + 1, begin:end]
                    if positions.ndim == 3
                    else positions[row : row + 1, begin:end]
                ),
                compress_ratio=compress_ratio,
                index_key_norm=index_key_norm,
                apply_index_rope=apply_index_rope,
            )
            capacity = 0 if bank.keys is None else int(bank.keys.shape[1])
            if complete > capacity:
                step = self.pooled_bank_step
                grown = mx.zeros(
                    (batch, -(-complete // step) * step, pooled.shape[-1]),
                    dtype=pooled.dtype,
                )
                if capacity:
                    grown[:, :capacity] = bank.keys
                bank.keys = grown
            bank.keys[row : row + 1, start:complete] = pooled
        if bank.keys is None:
            return mx.zeros(
                (batch, 0, self._index_keys.shape[-1]), dtype=self._index_keys.dtype
            )
        return bank.keys[:, :needed]

    def row_pooled_indexer_keys(
        self,
        row: int,
        paddings: list[int],
        compress_ratio: int,
        index_key_norm,
        apply_index_rope,
        *,
        cache_tag=None,
    ) -> mx.array:
        """Row ``row``'s completed-block bank ``[1, blocks, D]`` (see
        :meth:`pooled_indexer_rows`)."""

        self.pooled_indexer_rows(
            paddings,
            compress_ratio,
            index_key_norm,
            apply_index_rope,
            cache_tag=cache_tag,
            rows=[row],
        )
        return self._pooled_bank.keys[row : row + 1, : self._pooled_bank.blocks[row]]

    def finalize(self):
        dropped = getattr(self, "_pending_right_padding", None)
        self._pending_right_padding = None
        if dropped is not None and self._pooled_bank is not None:
            # Each row's last dropped[i] columns leave it. Content before them
            # keeps its place relative to the row's first real token, so only
            # blocks reaching into them are pooled again.
            for row, tokens in enumerate(dropped):
                if tokens:
                    self._pooled_bank.drop_tail(row, tokens)
        right_padding = getattr(self.kv_cache, "_right_padding", None)
        self.kv_cache.finalize()
        if right_padding is None or self.index_keys is None:
            return
        # Rolling the right padding into the left keeps each row's content in
        # place relative to its first real token, so the bank stays.
        self._roll_index_bank(right_padding, max(right_padding.tolist()))

    def make_mask(self, *args, **kwargs):
        return self._kv.make_mask(*args, **kwargs)

    def filter(self, batch_indices):
        self.realign_tails()
        width_before = self._idx
        kept = (
            batch_indices.tolist()
            if isinstance(batch_indices, mx.array)
            else list(batch_indices)
        )
        flags = getattr(self, "_loop_cd_thinking", None)
        if flags is not None:
            self._loop_cd_thinking = [flags[row] for row in kept]
        rows = self._independent
        if rows is None:
            self._kv.filter(batch_indices)
        elif len(kept) > 1:
            sources = [rows.rows[i] for i in kept]
            lengths = [width_before - rows.padding[i] for i in kept]
            self._independent = _IndependentKV(sources, lengths, max(lengths))
            self._kv = self._independent.bank
            if not _separate_kv_width(self._idx):
                self._materialize_kv()
        else:
            self._kv.filter(batch_indices)
            if kept:
                row = rows.rows[kept[0]]
                self._kv.keys, self._kv.values = row.keys, row.values
                self._kv._width = self._idx
            else:
                sample = rows.rows[0].keys
                shape = (0, sample.shape[1], width_before, sample.shape[3])
                self._kv.keys = mx.zeros(shape, sample.dtype)
                self._kv.values = mx.zeros(shape, sample.dtype)
            self._independent = None
        min_left = width_before - self._idx
        if self.index_keys is None:
            return
        keys, positions = self.index_keys, self.index_position_ids
        width = self.index_offset
        length = width - min_left
        # Survivors are copied once, straight onto the ladder the next append
        # would regrow to.
        capacity = _ladder_capacity(length + 1, self.index_step)
        new_keys = mx.zeros((len(kept), capacity, keys.shape[-1]), keys.dtype)
        shape = list(positions.shape)
        shape[-2], shape[-1] = len(kept), capacity
        new_positions = mx.zeros(shape, dtype=positions.dtype)
        for row, old in enumerate(kept):
            new_keys[row : row + 1, :length] = keys[old : old + 1, min_left:width]
            new_positions[..., row : row + 1, :length] = positions[
                ..., old : old + 1, min_left:width
            ]
        self._adopt_index_capacity(new_keys, new_positions, length)
        # Banks are anchored at each row's first real token, so the min_left
        # shift leaves them valid; they follow their rows.
        if self._pooled_bank is not None:
            self._pooled_bank = self._pooled_bank.select(kept)

    @staticmethod
    def _pad_index(cache, target, sample_keys, sample_positions):
        base = int(getattr(cache, "_index_base_offset", 0) or 0)
        if hasattr(cache, "_index_offset") and not isinstance(cache, BatchQSAKVCache):
            length = int(cache._index_offset)
        else:
            length = (
                0
                if cache.index_keys is None
                else getattr(cache, "index_offset", cache.index_keys.shape[1])
            )
        if isinstance(length, mx.array):
            if length.size != 1:
                raise ValueError(
                    "QSA index length must be scalar after row normalization"
                )
            length = int(length.item())
        else:
            length = int(length)
        local_len = max(0, length - base)
        left = (target - length) + base
        if cache.index_keys is None or local_len == 0:
            offset = cache.offset
            batch_size = offset.shape[0] if isinstance(offset, mx.array) else 1
            keys = mx.zeros(
                (batch_size, 0, sample_keys.shape[-1]),
                dtype=sample_keys.dtype,
            )
            if sample_positions.ndim == 3:
                positions = mx.zeros(
                    (sample_positions.shape[0], batch_size, 0),
                    dtype=sample_positions.dtype,
                )
            else:
                positions = mx.zeros(
                    (batch_size, 0), dtype=sample_positions.dtype
                )
        else:
            keys = cache.index_keys[:, :local_len]
            positions = cache.index_position_ids[..., :local_len]
            # Widen 2-D text positions to the join's widest rank before
            # padding (#3294 item 2): the runtime update path already
            # broadcasts text up to MRoPE in _append_indexer_positions; joins
            # must apply the same rule or the concatenate below sees ranks 2
            # and 3. Replicating across MRoPE channels matches runtime.
            if sample_positions.ndim == 3 and positions.ndim == 2:
                positions = mx.broadcast_to(
                    positions[None],
                    (sample_positions.shape[0], *positions.shape),
                )
        if left:
            keys = mx.pad(keys, [(0, 0), (left, 0), (0, 0)])
            positions = mx.pad(
                positions,
                (
                    [(0, 0), (0, 0), (left, 0)]
                    if positions.ndim == 3
                    else [(0, 0), (left, 0)]
                ),
            )
        return keys, positions

    def extend(self, other):
        if not isinstance(other, BatchQSAKVCache):
            raise TypeError(f"Cannot extend BatchQSAKVCache with {type(other)}")
        self.realign_tails()
        other.realign_tails()

        for cache in (self, other):
            if (cache.index_keys is None) != (cache.index_position_ids is None):
                raise ValueError("QSA raw keys and positions must be extended together")
            if cache.index_keys is None:
                if cache.size():
                    raise ValueError("Cannot extend QSA KV state without indexer state")
            elif cache.index_offset != cache.size():
                raise ValueError(
                    "QSA extend requires aligned KV and indexer widths, got "
                    f"kv={cache.size()} and indexer={cache.index_offset}"
                )

        sample_keys = (
            self.index_keys if self.index_keys is not None else other.index_keys
        )
        # Prefer the WIDEST position rank over "first non-None" (#3294 item
        # 2): promotion only widens, so a 2-D sample would strand a 3-D row
        # with nothing to promote to, and position_axis would be picked from
        # the wrong rank. Order-sensitive defect, so pick from both sides.
        self_positions = self.index_position_ids
        other_positions = other.index_position_ids
        if (
            self_positions is not None
            and other_positions is not None
            and self_positions.ndim != other_positions.ndim
        ):
            sample_positions = (
                other_positions if self_positions.ndim == 2 else self_positions
            )
        elif self_positions is not None:
            sample_positions = self_positions
        else:
            sample_positions = other_positions
        self_bs = int(self.left_padding.shape[0])
        other_bs = int(other.left_padding.shape[0])
        self_flags = getattr(self, "_loop_cd_thinking", None)
        other_flags = getattr(other, "_loop_cd_thinking", None)
        if self_flags is not None or other_flags is not None:
            self._loop_cd_thinking = (
                list(self_flags) if self_flags is not None else [None] * self_bs
            ) + (
                list(other_flags) if other_flags is not None else [None] * other_bs
            )

        if sample_keys is None or sample_positions is None:
            self.kv_cache.extend(other.kv_cache)
            return
        target = max(self.index_offset, other.index_offset)
        left = self._pad_index(self, target, sample_keys, sample_positions)
        right = self._pad_index(other, target, sample_keys, sample_positions)
        position_axis = 1 if sample_positions.ndim == 3 else 0
        if not self._extend_independent(other, target):
            self.kv_cache.extend(other.kv_cache)
        if left[0].dtype == right[0].dtype and left[1].dtype == right[1].dtype:
            # Join straight onto the capacity ladder the next append would
            # regrow to, instead of an exact-width bank it copies again.
            rows = int(left[0].shape[0])
            capacity = _ladder_capacity(target + 1, self.index_step)
            index_keys = mx.zeros(
                (rows + int(right[0].shape[0]), capacity, left[0].shape[-1]),
                dtype=left[0].dtype,
            )
            shape = list(left[1].shape)
            shape[position_axis] += int(right[1].shape[position_axis])
            shape[-1] = capacity
            index_position_ids = mx.zeros(shape, dtype=left[1].dtype)
            index_keys[:rows, :target] = left[0]
            index_keys[rows:, :target] = right[0]
            index_position_ids[..., :rows, :target] = left[1]
            index_position_ids[..., rows:, :target] = right[1]
            self._adopt_index_capacity(index_keys, index_position_ids, target)
        else:
            # concatenate promotes; pooled blocks keep their own dtype.
            self._index_capacity_managed = False
            self._index_keys = mx.concatenate([left[0], right[0]], axis=0)
            self._index_position_ids = mx.concatenate(
                [left[1], right[1]], axis=position_axis
            )
            self.index_offset = target
        # Left-padding to the join width keeps every row's content in place
        # relative to its first real token, so both sides' banks stay valid.
        if self._pooled_bank is not None or other._pooled_bank is not None:
            base_bank = self._pooled_bank
            if base_bank is None:
                base_bank = _BatchPooledBank(
                    int(left[0].shape[0]), other._pooled_bank.ratio, None
                )
                base_bank.tag = other._pooled_bank.tag
            self._pooled_bank = base_bank.join(
                other._pooled_bank, int(right[0].shape[0])
            )

    def has_aligned_indexer(self, expected_offset: int) -> bool:
        """True when batch raw and/or pooled indexer state aligns with ``expected_offset``."""
        if self.index_offset != expected_offset:
            return False
        if expected_offset == 0:
            return True
        bank = getattr(self, "_pooled_bank", None)
        if bank is not None and bank.keys is not None:
            return True
        if self.index_keys is None or self.index_position_ids is None:
            return False
        return (
            self.index_keys.shape[1] >= expected_offset
            and self.index_position_ids.shape[-1] >= expected_offset
        )

    def _new_row_cache(self):
        return QSAKVCache()

    def extract(self, idx):
        self.realign_tails()
        cache = self._new_row_cache()
        flags = getattr(self, "_loop_cd_thinking", None)
        if flags is not None:
            batch_size = len(flags)
            norm_idx = idx + batch_size if idx < 0 else idx
            if 0 <= norm_idx < batch_size:
                cache._loop_cd_thinking = flags[norm_idx]
        if self._independent is not None:
            cache._omlx_row_local_kv = True
            base = self._independent.extract(idx)
        else:
            base = self.kv_cache.extract(idx)
            if (
                type(self) is BatchQSAKVCache
                and _separate_kv_width(self.index_offset)
                and self._kv._keys.shape[0] == 1
            ):
                cache._omlx_row_local_kv = True
        cache.keys, cache.values, cache.offset = base.keys, base.values, base.offset
        # Caller-sized copy, as in QSAKVCache.extract: its first append rounds
        # to one step instead of doubling the row.
        cache._geometric_capacity_managed = False
        if self.index_keys is not None:
            padding = int(self.left_padding[idx].item())
            if padding >= self.index_offset and cache.keys is None:
                return cache
            total = self.index_offset - padding
            bank = self._pooled_bank
            row_compacted = (
                bank is not None
                and idx < len(bank.compacted)
                and bank.compacted[idx]
            )
            if (
                bank is not None
                and bank.keys is not None
                and bank.blocks[idx] > 0
                and row_compacted
            ):
                b = int(bank.blocks[idx])
                ratio = int(bank.ratio)
                # Preserve pooled prefix and only copy the raw tail after pooled blocks
                # (plus up to 32 tokens when not compacted) so compacted rows never copy
                # zero-padded prefixes back into singleton caches.
                base = b * ratio
                tail_start = padding + base
                if tail_start < self.index_offset:
                    tk = mx.contiguous(
                        self.index_keys[idx : idx + 1, tail_start : self.index_offset]
                    )
                    if self.index_position_ids.ndim == 3:
                        tp = mx.contiguous(
                            self.index_position_ids[
                                :, idx : idx + 1, tail_start : self.index_offset
                            ]
                        )
                    else:
                        tp = mx.contiguous(
                            self.index_position_ids[
                                idx : idx + 1, tail_start : self.index_offset
                            ]
                        )
                else:
                    tk, tp = None, None
                cache._restore_pooled_indexer_state(
                    mx.contiguous(bank.keys[idx : idx + 1, :b]),
                    offset=total,
                    ratio=ratio,
                    tail_keys=tk,
                    tail_positions=tp,
                )
                cache._pooled_index_tag = bank.tag
            else:
                rows = self._index_keys.shape[0]
                cache.index_keys = own_row(
                    self.index_keys[idx : idx + 1, padding : self.index_offset], rows
                )
                if self.index_position_ids.ndim == 3:
                    cache.index_position_ids = own_row(
                        self.index_position_ids[
                            :, idx : idx + 1, padding : self.index_offset
                        ],
                        rows,
                    )
                else:
                    cache.index_position_ids = own_row(
                        self.index_position_ids[idx : idx + 1, padding : self.index_offset],
                        rows,
                    )
                cache._index_offset = total
                if bank is not None and bank.keys is not None and bank.blocks[idx] > 0:
                    b = int(bank.blocks[idx])
                    ratio = int(bank.ratio)
                    if b * ratio <= total:
                        cache._pooled_index_keys = mx.contiguous(
                            bank.keys[idx : idx + 1, :b]
                        )
                        cache._pooled_index_offset = b
                        cache._pooled_index_ratio = ratio
                        cache._pooled_index_tag = bank.tag
        return cache

    def to_singleton(self):
        kv = self._kv
        cache = self._new_row_cache()
        cache.keys, cache.values, cache.offset = kv.keys, kv.values, self._idx
        if type(self) is BatchQSAKVCache and kv._rows is not None:
            cache.keys, cache.values = cache.state[:2]
            cache.reserve_prefill_capacity(self._idx + 1)
        cache.geometric_growth = False
        cache._index_keys = self._index_keys
        cache._index_position_ids = self._index_position_ids
        cache._index_offset = self.index_offset
        cache._index_capacity_managed = False
        bank = self._pooled_bank
        if bank is not None:
            cache._pooled_index_keys = bank.keys
            cache._pooled_index_offset = bank.blocks[0]
            cache._pooled_index_ratio = bank.ratio
            cache._pooled_index_tag = bank.tag
        return cache

    @classmethod
    def _row_cache_type(cls):
        return QSAKVCache

    @classmethod
    def _empty_row_for(cls, cache):
        return QSAKVCache()

    @classmethod
    def _build_merged_batch(cls, rows, lengths):
        out = cls([0] * len(rows))
        if not out._keep_independent(rows, lengths, max(lengths)):
            out._kv = BatchKVCache.merge(rows)
        return out

    @classmethod
    def merge(cls, caches):
        row_type = cls._row_cache_type()
        rows = []
        for cache in caches:
            if isinstance(cache, cls):
                batch_size = int(cache.offset.shape[0])
                if cache.empty():
                    if cache.index_keys is not None:
                        raise ValueError(
                            "Cannot merge a QSA batch with indexer state but no KV state"
                        )
                    empty_rows = [cls._empty_row_for(cache) for _ in range(batch_size)]
                    flags = getattr(cache, "_loop_cd_thinking", None)
                    if flags is not None:
                        for row_idx, empty_row in enumerate(empty_rows):
                            if row_idx < len(flags):
                                empty_row._loop_cd_thinking = flags[row_idx]
                    rows.extend(empty_rows)
                else:
                    rows.extend(cache.extract(idx) for idx in range(batch_size))
            elif isinstance(cache, row_type):
                rows.append(cache)
            else:
                raise TypeError(f"Cannot merge QSA cache with {type(cache)}")

        if not rows:
            return cls([])

        lengths = []
        for row in rows:
            kv_length = int(row.offset)
            kv_cap = (
                None
                if row.keys is None
                else (
                    row.keys[0].shape[2]
                    if isinstance(row.keys, (tuple, list))
                    else row.keys.shape[2]
                )
            )
            if kv_cap is None:
                if kv_length:
                    raise ValueError("QSA cache has a non-zero offset without KV state")
            elif kv_length > kv_cap:
                raise ValueError("QSA cache offset exceeds its KV storage")

            if not row.has_aligned_indexer(kv_length):
                index_length = int(getattr(row, "_index_offset", 0))
                raise ValueError(
                    "QSA merge requires aligned KV and indexer lengths, got "
                    f"kv={kv_length} and indexer={index_length}"
                )
            lengths.append(kv_length)

        out = cls._build_merged_batch(rows, lengths)
        row_flags = [getattr(row, "_loop_cd_thinking", None) for row in rows]
        if any(flag is not None for flag in row_flags):
            out._loop_cd_thinking = row_flags
        has_any_indexer = any(
            row.index_keys is not None
            or (row._pooled_index_keys is not None and row._pooled_index_offset > 0)
            for row in rows
        )
        if not has_any_indexer:
            return out
        raw_sample = next((row for row in rows if row.index_keys is not None), None)
        pooled_sample = next(
            (
                row
                for row in rows
                if row._pooled_index_keys is not None and row._pooled_index_offset > 0
            ),
            None,
        )
        if raw_sample is not None:
            sample_keys = raw_sample.index_keys
            widest_positions = raw_sample.index_position_ids
            for row in rows:
                pos = row.index_position_ids
                if pos is not None and pos.ndim > widest_positions.ndim:
                    widest_positions = pos
        else:
            assert pooled_sample is not None
            sample_keys = mx.zeros(
                (1, 0, pooled_sample._pooled_index_keys.shape[-1]),
                dtype=pooled_sample._pooled_index_keys.dtype,
            )
            widest_positions = mx.zeros((1, 0), dtype=mx.int32)
        target = out.size()
        if target != max(lengths):
            raise ValueError(
                "QSA merge produced different KV and indexer widths, got "
                f"kv={target} and indexer={max(lengths)}"
            )
        padded_rows = [
            cls._pad_index(
                row,
                target,
                sample_keys,
                widest_positions,
            )
            for row in rows
        ]
        out.index_keys = mx.concatenate([row[0] for row in padded_rows], axis=0)
        position_axis = 1 if widest_positions.ndim == 3 else 0
        out.index_position_ids = mx.concatenate(
            [row[1] for row in padded_rows], axis=position_axis
        )
        out.index_offset = target
        if pooled_sample is not None:
            ratio = int(pooled_sample._pooled_index_ratio or 4)
            tags = {}
            for row in rows:
                t = row._pooled_index_tag
                if t is not None:
                    obj = t() if isinstance(t, weakref.ReferenceType) else t
                    if obj is not None:
                        tags[id(obj)] = obj
            shared_tag = next(iter(tags.values())) if len(tags) == 1 else None
            max_blocks = max(
                int(row._pooled_index_offset)
                if row._pooled_index_keys is not None
                and row._pooled_index_ratio == ratio
                else 0
                for row in rows
            )
            if max_blocks > 0:
                bank = _BatchPooledBank(len(rows), ratio, shared_tag)
                bank_rows = []
                for idx_r, row in enumerate(rows):
                    b = (
                        int(row._pooled_index_offset)
                        if row._pooled_index_keys is not None
                        and row._pooled_index_ratio == ratio
                        else 0
                    )
                    bank.blocks[idx_r] = b
                    bank.tokens[idx_r] = int(row._index_offset)
                    bank.compacted[idx_r] = int(row._index_base_offset) > 0
                    if b > 0:
                        pk = row._pooled_index_keys[:, :b]
                        if b < max_blocks:
                            pk = mx.pad(pk, [(0, 0), (0, max_blocks - b), (0, 0)])
                    else:
                        pk = mx.zeros(
                            (1, max_blocks, pooled_sample._pooled_index_keys.shape[-1]),
                            dtype=pooled_sample._pooled_index_keys.dtype,
                        )
                    bank_rows.append(pk)
                bank.keys = mx.concatenate(bank_rows, axis=0)
                out._pooled_bank = bank
        return out

    def size(self):
        return self._kv.size()

    def empty(self):
        return self._independent is None and self._kv.empty()

    def is_trimmable(self):
        return self._kv.is_trimmable()

    def trim(self, n):
        trimmed = self._kv.trim(n)
        if trimmed and self._pooled_bank is not None:
            for row in range(len(self._pooled_bank.blocks)):
                self._pooled_bank.drop_tail(row, trimmed)
        self._cut_index_width(trimmed)
        return trimmed

    def _cut_index_width(self, n: int) -> None:
        self.index_offset = max(0, self.index_offset - n)
        # Cut an exact-width bank like the singleton trim, or stale draft columns
        # desync the indexer from the KV. A capacity buffer is read via index_offset.
        if n and self._index_keys is not None and not self._index_capacity_managed:
            self._index_keys = self._index_keys[:, : self.index_offset]
            self._index_position_ids = self._index_position_ids[
                ..., : self.index_offset
            ]

    @property
    def state(self):
        self.realign_tails()
        return (
            self.kv_cache.state,
            (
                None
                if self.index_keys is None
                else self.index_keys[:, : self.index_offset]
            ),
            (
                None
                if self.index_position_ids is None
                else self.index_position_ids[..., : self.index_offset]
            ),
        )

    @state.setter
    def state(self, value):
        kv_state, self.index_keys, self.index_position_ids = value
        self._kv.__dict__.pop(_deferred.TAIL, None)
        self._independent = None
        self._kv.state = kv_state
        self.index_offset = 0 if self.index_keys is None else self.index_keys.shape[1]

    @property
    def nbytes(self):
        extra = 0
        if self._index_keys is not None:
            extra = self._index_keys.nbytes + self._index_position_ids.nbytes
        if self._pooled_bank is not None and self._pooled_bank.keys is not None:
            extra += self._pooled_bank.keys.nbytes
        if self._independent is not None:
            return sum(row.nbytes for row in self._independent.rows) + extra
        return self.kv_cache.nbytes + extra


class QSAQuantizedKVCache(_QSAIndexerCache, QuantizedKVCache):
    """Uniformly quantized QSA cache that retains float indexer state."""

    preserve_auxiliary_kv_state = True
    step = 8192
    geometric_growth = True
    _loop_cd_thinking: bool | None = None

    def __init__(self, group_size: int = 64, bits: int = 8):
        super().__init__(group_size=group_size, bits=bits)
        self._init_indexer_cache()
        self._loop_cd_thinking = None

    def to_batch(self, left_padding):
        """Convert a singleton quantized QSA cache without dropping indexer state."""

        batch = BatchQSAQuantizedKVCache(
            left_padding, group_size=self.group_size, bits=self.bits
        )
        padding = mx.array(left_padding)
        batch._loop_cd_thinking = [self._loop_cd_thinking] * int(padding.size)
        if self.empty() and self._index_offset == 0 and self.index_keys is None:
            return batch
        if padding.size != 1:
            raise ValueError(
                "A warm QSA cache can only seed one batch row, got "
                f"left_padding={padding.tolist()}"
            )
        pad = int(padding.item())
        if not self.empty():
            keys, values = self.state[:2]
            if pad:
                spec = [(0, 0), (0, 0), (pad, 0), (0, 0)]
                keys = tuple(mx.pad(p, spec) for p in keys)
                values = tuple(mx.pad(p, spec) for p in values)
            batch.kv_cache.state = (
                keys,
                values,
                mx.array([self.offset], dtype=mx.int32),
                padding.astype(mx.int32),
            )
        self._seed_batch_indexer(batch, pad)
        return batch

    @classmethod
    def merge(cls, caches):
        return BatchQSAQuantizedKVCache.merge(caches)

    def _kv_bytes_per_token(self) -> int:
        total = sum(p.nbytes for p in self.keys) + sum(p.nbytes for p in self.values)
        return total // max(1, self.keys[0].shape[2])

    def _reserved_capacity(self, tokens: int) -> int:
        return (-(-int(tokens) // self.step) + 1) * self.step

    def prefill_capacity_bytes(self, tokens: int) -> int:
        """Bytes ``reserve_prefill_capacity(tokens)`` would add."""
        if self.keys is None:
            return 0
        added = self._reserved_capacity(tokens) - self.keys[0].shape[2]
        return added * self._kv_bytes_per_token() if added > 0 else 0

    def prefill_spare_bytes(self) -> int:
        """Bytes of K/V capacity beyond the tokens written so far."""
        if self.keys is None:
            return 0
        return (self.keys[0].shape[2] - self.offset) * self._kv_bytes_per_token()

    def reserve_prefill_capacity(self, tokens: int) -> list:
        """Size quantized K/V buffers for a known prompt length in one allocation."""
        if not self.prefill_capacity_bytes(tokens):
            return []
        capacity = self._reserved_capacity(tokens)
        arrays = []
        for name in ("keys", "values"):
            old_parts = getattr(self, name)
            new_parts = []
            for old in old_parts:
                shape = (*old.shape[:2], capacity, old.shape[3])
                new = mx.zeros(shape, dtype=old.dtype)
                new[..., : self.offset, :] = old[..., : self.offset, :]
                new_parts.append(new)
            setattr(self, name, tuple(new_parts))
            arrays.extend(new_parts)
        self.geometric_growth = False
        return arrays

    def to_batch(self, left_padding):
        """Convert a singleton quantized QSA cache without dropping indexer state."""

        batch = BatchQSAQuantizedKVCache(
            left_padding, group_size=self.group_size, bits=self.bits
        )
        padding = mx.array(left_padding)
        if self.empty() and self.index_keys is None:
            return batch
        if padding.size != 1:
            raise ValueError(
                "A warm QSA cache can only seed one batch row, got "
                f"left_padding={padding.tolist()}"
            )
        pad = int(padding.item())
        if not self.empty():
            keys, values = self.state[:2]
            if pad:
                spec = [(0, 0), (0, 0), (pad, 0), (0, 0)]
                keys = tuple(mx.pad(p, spec) for p in keys)
                values = tuple(mx.pad(p, spec) for p in values)
            batch.kv_cache.state = (
                keys,
                values,
                mx.array([self.offset], dtype=mx.int32),
                padding.astype(mx.int32),
            )
        if self.index_keys is not None:
            ik = self.index_keys[:, : self.offset]
            pos = self.index_position_ids[..., : self.offset]
            if pad:
                ik = mx.pad(ik, [(0, 0), (pad, 0), (0, 0)])
                pos = mx.pad(
                    pos,
                    [(0, 0), (0, 0), (pad, 0)] if pos.ndim == 3 else [(0, 0), (pad, 0)],
                )
            batch.index_keys, batch.index_position_ids, batch.index_offset = (
                ik,
                pos,
                ik.shape[1],
            )
        return batch

    @classmethod
    def merge(cls, caches):
        return BatchQSAQuantizedKVCache.merge(caches)

    def _kv_bytes_per_token(self) -> int:
        total = sum(p.nbytes for p in self.keys) + sum(p.nbytes for p in self.values)
        return total // max(1, self.keys[0].shape[2])

    def _reserved_capacity(self, tokens: int) -> int:
        return (-(-int(tokens) // self.step) + 1) * self.step

    def prefill_capacity_bytes(self, tokens: int) -> int:
        """Bytes ``reserve_prefill_capacity(tokens)`` would add."""
        if self.keys is None:
            return 0
        added = self._reserved_capacity(tokens) - self.keys[0].shape[2]
        return added * self._kv_bytes_per_token() if added > 0 else 0

    def prefill_spare_bytes(self) -> int:
        """Bytes of K/V capacity beyond the tokens written so far."""
        if self.keys is None:
            return 0
        return (self.keys[0].shape[2] - self.offset) * self._kv_bytes_per_token()

    def reserve_prefill_capacity(self, tokens: int) -> list:
        """Size quantized K/V buffers for a known prompt length in one allocation."""
        if not self.prefill_capacity_bytes(tokens):
            return []
        capacity = self._reserved_capacity(tokens)
        arrays = []
        for name in ("keys", "values"):
            old_parts = getattr(self, name)
            new_parts = []
            for old in old_parts:
                shape = (*old.shape[:2], capacity, old.shape[3])
                new = mx.zeros(shape, dtype=old.dtype)
                new[..., : self.offset, :] = old[..., : self.offset, :]
                new_parts.append(new)
            setattr(self, name, tuple(new_parts))
            arrays.extend(new_parts)
        self.geometric_growth = False
        return arrays

    @property
    def state(self):
        if self.keys is None:
            keys, values = None, None
        else:
            keys, values = super().state
        return keys, values, *self._indexer_state

    @state.setter
    def state(self, value):
        self.keys, self.values, index_keys, index_position_ids = value
        self.offset = 0 if self.keys is None else self.keys[0].shape[2]
        self._geometric_capacity_managed = False
        self._restore_indexer_state(index_keys, index_position_ids)

    def trim(self, n):
        n = min(self.offset, n)
        self._trim_indexer(self.offset - n)
        super().trim(n)
        return n

    def _omlx_clone_prefix(self, length):
        keys, values, index_keys, positions = self.state
        clone = type(self)(group_size=self.group_size, bits=self.bits)
        clone.state = (
            None if keys is None else tuple(p[..., :length, :] + 0 for p in keys),
            None if values is None else tuple(p[..., :length, :] + 0 for p in values),
            index_keys[:, :length] + 0 if index_keys is not None else None,
            positions[..., :length] + 0 if positions is not None else None,
        )
        if self._pooled_index_keys is not None:
            pooled = min(
                self._pooled_index_offset, length // self._pooled_index_ratio
            )
            clone._pooled_index_keys = self._pooled_index_keys[:, :pooled] + 0
            clone._pooled_index_offset = pooled
            clone._pooled_index_tag = self._pooled_index_tag
            clone._pooled_index_ratio = self._pooled_index_ratio
        return clone

    def extract(self, idx):
        cache = QSAQuantizedKVCache(self.group_size, self.bits)
        cache._loop_cd_thinking = self._loop_cd_thinking
        if self.keys is not None:
            rows = self.keys[0].shape[0]
            cache.keys = tuple(
                own_row(x[idx : idx + 1, :, : self.offset, :], rows) for x in self.keys
            )
            cache.values = tuple(
                own_row(x[idx : idx + 1, :, : self.offset, :], rows)
                for x in self.values
            )
            cache.offset = self.offset
            cache._geometric_capacity_managed = False
        self._copy_indexer_state_to(cache, batch_idx=idx)
        return cache

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = tuple(x[batch_indices] for x in self.keys)
            self.values = tuple(x[batch_indices] for x in self.values)
        if self._index_keys is not None:
            self._index_keys = self._index_keys[batch_indices]
            if self._index_position_ids.ndim == 3:
                self._index_position_ids = self._index_position_ids[:, batch_indices]
            else:
                self._index_position_ids = self._index_position_ids[batch_indices]
        if self._pooled_index_keys is not None:
            self._pooled_index_keys = self._pooled_index_keys[batch_indices]

    @property
    def nbytes(self):
        size = 0 if self.keys is None else super().nbytes
        return size + self.indexer_nbytes


class BatchQSAQuantizedKVCache(BatchQSAKVCache):
    """Batch quantized QSA cache keeping float indexer state aligned."""

    _omlx_mtp_verify_attention_cache = False
    preserve_auxiliary_kv_state = True

    def __init__(self, left_padding, group_size: int = 64, bits: int = 8):
        self._independent = None
        self._kv = BatchQuantizedKVCache(
            left_padding, group_size=group_size, bits=bits
        )
        self.index_keys = None
        self.index_position_ids = None
        self.index_offset = 0
        self._loop_cd_thinking: list[bool | None] | None = None

    def is_compact_singleton(self) -> bool:
        """Return True when a single row's logical positions match stored positions."""
        return (
            self.left_padding.shape == (1,)
            and self.kv_cache._right_padding is None
            and self.left_padding.item() == 0
        )

    def make_mask(self, length: int, return_array: bool = False, **kwargs):
        if (
            not return_array
            and all(value is None for value in kwargs.values())
            and self.is_compact_singleton()
        ):
            return None if length == 1 else "causal"
        return super().make_mask(length, return_array=return_array, **kwargs)

    @property
    def group_size(self) -> int:
        return self.kv_cache.group_size

    @property
    def bits(self) -> int:
        return self.kv_cache.bits

    def dequantize_for_apc(self):
        return self.kv_cache.dequantize_for_apc()

    def extend(self, other):
        if not isinstance(other, BatchQSAQuantizedKVCache):
            raise TypeError(
                f"Cannot extend BatchQSAQuantizedKVCache with {type(other)}"
            )
        if self.group_size != other.group_size or self.bits != other.bits:
            raise ValueError(
                "Cannot extend BatchQSAQuantizedKVCache with mixed quantization: "
                f"({self.group_size}, {self.bits}) vs "
                f"({other.group_size}, {other.bits})"
            )
        super().extend(other)

    def has_aligned_indexer(self, expected_offset: int) -> bool:
        """True when batch raw and/or pooled indexer state aligns with ``expected_offset``."""
        if self.index_offset != expected_offset:
            return False
        if expected_offset == 0:
            return True
        bank = getattr(self, "_pooled_bank", None)
        if bank is not None and bank.keys is not None:
            return True
        if self.index_keys is None or self.index_position_ids is None:
            return False
        return (
            self.index_keys.shape[1] >= expected_offset
            and self.index_position_ids.shape[-1] >= expected_offset
        )

    def _new_row_cache(self):
        return QSAQuantizedKVCache(group_size=self.group_size, bits=self.bits)

    def trim_right(self, right_padding) -> None:
        rows = [int(value) for value in right_padding]
        if any(rows):
            self.prepare(right_padding=rows)
            self.finalize()

    @classmethod
    def _row_cache_type(cls):
        return QSAQuantizedKVCache

    @classmethod
    def _empty_row_for(cls, cache):
        return QSAQuantizedKVCache(group_size=cache.group_size, bits=cache.bits)

    @classmethod
    def _build_merged_batch(cls, rows, lengths):
        group_size, bits = rows[0].group_size, rows[0].bits
        for row in rows[1:]:
            if row.group_size != group_size or row.bits != bits:
                raise ValueError(
                    "Cannot merge quantized QSA caches with mixed quantization: "
                    f"({group_size}, {bits}) vs ({row.group_size}, {row.bits})"
                )
        out = cls([0] * len(rows), group_size=group_size, bits=bits)
        out._kv = BatchQuantizedKVCache.merge(rows)
        return out


# Dispatch decoder layers' graphs to the GPU as they are built (decode, verify
# and short prefills) so the GPU executes earlier layers while the host builds
# later ones.
# The first _EAGER_DISPATCH_WARMUP layers commit one by one (the GPU starts as
# early as before and its queue fills), then every _EAGER_DISPATCH_EVERY-th
# layer: each commit costs ~20 us of host CPU, and the queued GPU work covers
# the host's build of the next group.
# Scheduling only: outputs are bit-identical.
_EAGER_DISPATCH = True
_EAGER_DISPATCH_MAX_ROWS = 1024
_EAGER_DISPATCH_EVERY = 3
_EAGER_DISPATCH_WARMUP = 6
# The batched indexer keeps each row's completed-block bank across steps and
# pools only new blocks. Tests clear this to compare with fresh per-row caches.
_BATCH_ROW_BANKS_ENABLED = True
# Batched decode steps and Lightning MTP verify windows attend only each row's
# QSA-selected K/V with one gather and one SDPA. Tests set this to compare with
# the dense masked path.
_GATHERED_BATCH_DISABLED = False
# Decode is one query row and a verify window depth + 1; wider batched windows
# are prefill and keep the dense masked path.
_GATHERED_BATCH_MAX_QUERY = 16
# Set while a Lightning MTP one-row window runs the serial decode step: a verify
# forward never feeds prompt priming.
_MTP_ONE_ROW_STEP: ContextVar[bool] = ContextVar(
    "omlx_qwen4_mtp_one_row_step", default=False
)


def _fused_tile(rows: int) -> tuple[int, int, bool]:
    """(rows per threadgroup, columns per simdgroup, unrolled tile) of the
    grouped projection and ``o_proj`` launches; every tile gives each row its
    one-row bits. One row keeps stock ``qmv_fast``'s rolled loop with half its
    columns per simdgroup (more threadgroups stream the weights); verify rows
    take the unrolled tile inside ``unrolled_tile_ok``."""
    if rows == 1:
        return 1, 2, False
    return (2, 4, True) if rows % 2 == 0 else (1, 4, True)


class Qwen4ExpRMSNorm(nn.Module):
    """Qwen4 RMSNorm, whose checkpoint weights are centered at zero.

    ``cache_scale`` keeps the FP32 ``1 + weight`` built from the current weight
    array instead of two launches per call. Only for norms that ``mx.compile``
    never traces: a scale cached inside a trace would outlive it.
    """

    def __init__(
        self,
        dim: int,
        group_size: int | None = None,
        eps: float = 1e-6,
        cache_scale: bool = False,
    ):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        if group_size is not None and dim % group_size:
            raise ValueError(f"{dim=} must be divisible by {group_size=}")
        self.weight = mx.zeros(dim)
        # Plain attributes, not parameters: (weight the scale was built from, scale).
        self._cache_scale = cache_scale
        self._cached_scale = None

    def _scale(self) -> mx.array:
        weight = self.weight
        if not self._cache_scale:
            return 1.0 + weight.astype(mx.float32)
        cached = self._cached_scale
        if cached is None or cached[0] is not weight:
            # A reloaded weight is a new array; the old scale is dropped.
            cached = (weight, 1.0 + weight.astype(mx.float32))
            object.__setattr__(self, "_cached_scale", cached)
        return cached[1]

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        scale = self._scale()
        if self.group_size is None:
            return mx.fast.rms_norm(x, scale, self.eps).astype(dtype)
        # rms_norm takes a 1-D weight, so a grouped norm cannot hand it the
        # per-group scale; normalise over the group axis and scale afterwards.
        # The scale stays fp32 -- rounding (1 + w) to bf16 costs half a ULP.
        y = x.astype(mx.float32).reshape(*x.shape[:-1], -1, self.group_size)
        y = mx.fast.rms_norm(y, None, self.eps) * scale.reshape(-1, self.group_size)
        return y.reshape(x.shape).astype(dtype)


class Qwen4ExpRMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float, activation: str):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = mx.ones(dim)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        dtype = x.dtype
        y = mx.fast.rms_norm(x, self.weight, self.eps).astype(mx.float32)
        gate = gate.astype(mx.float32)
        if self.activation == "sigmoid":
            gate = mx.sigmoid(gate)
        else:
            gate = nn.silu(gate)
        return (y * gate).astype(dtype)


class _Qwen4Verifier(Qwen3_5BatchInvariantForward):
    greedy_is_row_exact = True

    @staticmethod
    def _normalize_gated_delta_qk(layer, q, k):
        return layer._normalize_qk(q, k)

    def _linears(self, linears, x):
        project = partial(super()._linears, linears)
        return packed_rows.project(project, x)


_VERIFIER = _Qwen4Verifier()


class Qwen4ExpGatedDeltaNet(Qwen3_5GatedDeltaNet):
    def __init__(self, config: TextConfig):
        super().__init__(config)
        self.norm = Qwen4ExpRMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            activation=config.output_gate_type or config.hidden_act,
        )

    def _normalize_qk(self, q: mx.array, k: mx.array):
        # Transformers/FLA uses L2 normalization (epsilon after the sum),
        # followed by the usual 1/sqrt(head_dim) query scaling.
        scale = q.shape[-1] ** -0.5
        q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
        return q * scale, k


class Qwen4ExpQSAIndexer(nn.Module):
    """Select compressed key blocks using Qwen Sparse Attention scores."""

    def __init__(self, config: TextConfig, rotary_emb):
        super().__init__()
        self.n_heads = config.indexer_n_heads
        self.kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_emb = rotary_emb
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4ExpRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cache_scale=True
        )
        self.k_layernorm = Qwen4ExpRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cache_scale=True
        )

    @staticmethod
    def _default_position_ids(batch: int, start: int, length: int):
        if isinstance(start, mx.array) and start.ndim == 1:
            return mx.maximum(start[:batch], 0)[:, None] + mx.arange(
                length, dtype=mx.int32
            )[None, :]
        positions = mx.arange(start, start + length, dtype=mx.int32)
        return mx.broadcast_to(positions[None], (batch, length))

    def _apply_rope(self, x: mx.array, position_ids: mx.array) -> mx.array:
        # MRoPE's helper applies the same partial rotary transform to both
        # operands, so use a throwaway second operand for indexer-only states.
        rotated, _ = self.rotary_emb.apply_rotary(x, x, position_ids, unsqueeze_dim=1)
        return rotated

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
        target_verify: bool = False,
    ) -> Optional[mx.array]:
        projected = (
            _target_verify_linear(self.index_qk_proj, hidden_states)
            if target_verify
            else self.index_qk_proj(hidden_states)
        )
        return self.from_projected(projected, cache, position_ids)

    def from_projected(
        self,
        qk: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[mx.array]:
        batch, seq_len, _ = qk.shape
        past_len = cache.offset if cache is not None else 0
        if position_ids is None:
            position_ids = self._default_position_ids(batch, past_len, seq_len)

        if (
            isinstance(cache, BatchQSAKVCache)
            and (cache.index_offset + seq_len) // self.compress_ratio > self.block_topk
        ):
            # Block pooling is anchored at each request's first real token,
            # not at column zero of the left-padded batch.
            paddings = cache.left_padding.tolist()
            if (
                _BATCH_ROW_BANKS_ENABLED
                and cache.index_keys is not None
                and cache.index_keys.dtype == qk.dtype
                and cache.index_offset == cache._idx
                and max(paddings) <= cache.index_offset
            ):
                # Every row already has its first real token in the bank.
                return self._batch_row_masks(qk, cache, position_ids, paddings)
            row_masks = []
            key_length = cache.index_offset + seq_len
            for i, padding in enumerate(paddings):
                input_padding = min(seq_len, max(0, padding - cache.index_offset))
                width = max(0, key_length - padding)
                if input_padding == seq_len:
                    row_masks.append(
                        mx.zeros((1, 1, seq_len, key_length), dtype=mx.bool_)
                    )
                    continue
                row_cache = QSAKVCache()
                row_cache.offset = max(0, cache.index_offset - padding)
                if cache.index_keys is not None:
                    row_cache.index_keys = cache.index_keys[
                        i : i + 1, padding : cache.index_offset
                    ]
                    positions = cache.index_position_ids
                    row_cache.index_position_ids = (
                        positions[:, i : i + 1, padding : cache.index_offset]
                        if positions.ndim == 3
                        else positions[i : i + 1, padding : cache.index_offset]
                    )
                row_positions = (
                    position_ids[:, i : i + 1, input_padding:]
                    if position_ids.ndim == 3
                    else position_ids[i : i + 1, input_padding:]
                )
                row_mask = self.from_projected(
                    qk[i : i + 1, input_padding:], row_cache, row_positions
                )
                if row_mask is None:
                    ends = (
                        width
                        - (seq_len - input_padding)
                        + mx.arange(seq_len - input_padding)
                        + 1
                    )
                    row_mask = (mx.arange(width)[None, :] < ends[:, None])[None, None]
                row_masks.append(
                    mx.pad(row_mask, [(0, 0), (0, 0), (input_padding, 0), (padding, 0)])
                )
            raw_keys = qk.reshape(
                batch, seq_len, self.n_heads + self.kv_heads, self.head_dim
            )
            cache.update_indexer(
                raw_keys[:, :, self.n_heads :].squeeze(2), position_ids
            )
            return mx.concatenate(row_masks, axis=0)

        qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
        query = qk[:, :, : self.n_heads]
        raw_keys = qk[:, :, self.n_heads :].squeeze(2)
        query = self.q_layernorm(query).transpose(0, 2, 1, 3)

        if cache is not None:
            raw_keys, full_position_ids = cache.update_indexer(raw_keys, position_ids)
        else:
            full_position_ids = position_ids

        key_len = (
            cache._index_offset
            if cache is not None and hasattr(cache, "_index_offset")
            else raw_keys.shape[1]
        )
        if isinstance(past_len, mx.array):
            # Batched rows carry per-row KV offsets, but the indexer cache is
            # left-padded to one width; the masks below need aligned-column
            # scalars or the (batch,) offsets broadcast into the seq axis.
            past_len = key_len - seq_len
        max_complete_blocks = key_len // self.compress_ratio
        if max_complete_blocks <= self.block_topk:
            return None

        query = self._apply_rope(query, position_ids)
        if cache is not None and hasattr(cache, "pooled_indexer_keys"):
            pooled_keys = cache.pooled_indexer_keys(
                self.compress_ratio,
                self.k_layernorm,
                self._apply_rope,
                cache_tag=self,
            )
        else:
            pooled_keys = pool_completed_index_keys(
                raw_keys,
                full_position_ids,
                compress_ratio=self.compress_ratio,
                index_key_norm=self.k_layernorm,
                apply_index_rope=self._apply_rope,
            )
        return self._pooled_selection_mask(query, pooled_keys, past_len, key_len)

    def _pooled_selection_mask(
        self,
        query: mx.array,
        pooled_keys: mx.array,
        past_len: int,
        key_len: int,
    ) -> mx.array:
        """Selection mask of normalized, rotated ``query`` ``[B, heads, L, D]``
        against the completed-block bank ``[B, blocks, D]`` of ``key_len`` keys."""

        batch, _, seq_len, _ = query.shape
        if (
            batch == 1
            and seq_len == 1
            and past_len == key_len - 1
            and _indexer_fast_select_allowed(self)
        ):
            fused_mask = decode_block_selection_scores_masks(
                query,
                pooled_keys,
                head_dim=self.head_dim,
                past_len=past_len,
                compress_ratio=self.compress_ratio,
                block_topk=self.block_topk,
            )
            if fused_mask is not None:
                return fused_mask.reshape(1, 1, 1, key_len)
        if batch == 1 and seq_len == 1 and past_len == key_len - 1:
            scores = indexer_products(query[:, :, 0], pooled_keys)[:, :, None]
            return self.aligned_row_mask(scores, key_len)
        pooled_keys = mx.expand_dims(pooled_keys, axis=1)
        # Score in float32, as the reference does: which blocks win is a discrete
        # choice, and rounding the products flips the ones near the cut-off.
        scores = query.astype(mx.float32) @ pooled_keys.astype(mx.float32).transpose(
            0, 1, 3, 2
        )
        return self._selection_mask(
            scores, past_len, key_len, key_len // self.compress_ratio
        )

    def _batch_row_masks(
        self,
        qk: mx.array,
        cache: "BatchQSAKVCache",
        position_ids: mx.array,
        paddings: list[int],
    ) -> mx.array:
        """The per-row masks of the batched branch below, from each row's
        persistent completed-block bank instead of a fresh singleton cache.

        Appending first and then reading row ``i`` at ``padding:`` sees exactly
        the keys and positions the fresh row cache held after its own append,
        and the bank pools the same blocks, so each mask is the same.
        """

        batch, seq_len, _ = qk.shape
        qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
        cache.update_indexer(qk[:, :, self.n_heads :].squeeze(2), position_ids)
        key_length = cache.index_offset
        row_masks = []
        for i, padding in enumerate(paddings):
            width = key_length - padding
            if width // self.compress_ratio <= self.block_topk:
                ends = width - seq_len + mx.arange(seq_len) + 1
                row_mask = (mx.arange(width)[None, :] < ends[:, None])[None, None]
            else:
                query = self.q_layernorm(qk[i : i + 1, :, : self.n_heads]).transpose(
                    0, 2, 1, 3
                )
                query = self._apply_rope(
                    query,
                    (
                        position_ids[:, i : i + 1]
                        if position_ids.ndim == 3
                        else position_ids[i : i + 1]
                    ),
                )
                pooled_keys = cache.row_pooled_indexer_keys(
                    i,
                    paddings,
                    self.compress_ratio,
                    self.k_layernorm,
                    self._apply_rope,
                    cache_tag=self,
                )
                row_mask = self._pooled_selection_mask(
                    query, pooled_keys, width - seq_len, width
                )
            row_masks.append(mx.pad(row_mask, [(0, 0), (0, 0), (0, 0), (padding, 0)]))
        return mx.concatenate(row_masks, axis=0)

    def aligned_row_mask(self, scores: mx.array, key_len: int) -> mx.array:
        """Token mask of one batch-one row whose query is the last of its
        ``key_len`` keys, from its FP32 head scores ``[1, heads, 1, blocks]``."""
        # Every complete block is causal and the sparse arm is active, so the
        # mask is the winning blocks plus the incomplete tail -- one launch
        # for the ops of _selection_mask.
        decode_mask = decode_block_selection_mask(
            scores,
            head_dim=self.head_dim,
            key_tokens=key_len,
            compress_ratio=self.compress_ratio,
            block_topk=self.block_topk,
        )
        if decode_mask is not None:
            return decode_mask
        return self._selection_mask(
            scores, key_len - 1, key_len, key_len // self.compress_ratio
        )

    def _selection_mask(
        self,
        scores: mx.array,
        past_len: int,
        key_len: int,
        max_complete_blocks: int,
    ) -> mx.array:
        batch, _, seq_len, _ = scores.shape
        complete_key_len = max_complete_blocks * self.compress_ratio
        scores = mx.sum(mx.maximum(scores, 0), axis=1)
        scores = scores / math.sqrt(self.head_dim)

        query_ends = past_len + mx.arange(seq_len) + 1
        complete_counts = query_ends // self.compress_ratio
        valid_blocks = (
            mx.arange(max_complete_blocks)[None, None, :]
            < complete_counts[None, :, None]
        )
        scores = mx.where(valid_blocks, scores, -mx.inf)
        selected_blocks = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
            ..., -self.block_topk :
        ]

        # Mark the winners on the block axis and widen that to tokens. Comparing
        # every token against every pick costs seq_len * key_len * block_topk
        # bytes per prefill step -- 12 GB per sparse layer at a 12k prompt --
        # against seq_len * key_len here.
        block_hits = mx.put_along_axis(
            mx.zeros((batch, seq_len, max_complete_blocks), dtype=mx.bool_),
            selected_blocks,
            mx.array(True),
            axis=-1,
        )
        selected_tokens = mx.repeat(block_hits, self.compress_ratio, axis=-1)
        if complete_key_len < key_len:
            selected_tokens = mx.concatenate(
                [
                    selected_tokens,
                    mx.zeros(
                        (batch, seq_len, key_len - complete_key_len), dtype=mx.bool_
                    ),
                ],
                axis=-1,
            )

        token_indices = mx.arange(key_len)
        tail_starts = complete_counts * self.compress_ratio
        tail = (token_indices[None, None, :] >= tail_starts[None, :, None]) & (
            token_indices[None, None, :] < query_ends[None, :, None]
        )
        causal = token_indices[None, None, :] < query_ends[None, :, None]
        use_sparse = complete_counts > self.block_topk
        selected_tokens = mx.where(
            use_sparse[None, :, None], selected_tokens | tail, causal
        )
        return selected_tokens[:, None]


_ORIGINAL_ALIGNED_ROW_MASK = Qwen4ExpQSAIndexer.aligned_row_mask


def _indexer_fast_select_allowed(indexer: Qwen4ExpQSAIndexer) -> bool:
    return (
        type(indexer).aligned_row_mask is _ORIGINAL_ALIGNED_ROW_MASK
        and "aligned_row_mask" not in indexer.__dict__
        and decode_block_selection_mask is _ORIGINAL_DECODE_SELECT_MASK
    )


def _realigned_mask(x: mx.array, cache: "BatchQSAKVCache", mask):
    batch, length = x.shape[:2]
    if (
        mask is None
        or isinstance(mask, str)
        or (
            isinstance(mask, mx.array)
            and mask.dtype == mx.bool_
            and tuple(mask.shape) == (batch, 1, length, cache._idx + length)
        )
    ):
        return _create_qwen3_5_attention_mask(x, cache)
    return mask


class Qwen4ExpAttention(Qwen3_5Attention):
    def __init__(self, config: TextConfig):
        super().__init__(config)
        self.q_norm = Qwen4ExpRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cache_scale=True
        )
        self.k_norm = Qwen4ExpRMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cache_scale=True
        )
        self.indexer = Qwen4ExpQSAIndexer(config, self.rotary_emb)

    def _gathered_text_prefill_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Fail closed outside the proven contiguous batch-one text shape."""

        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if type(cache) is QSAQuantizedKVCache:
            if not (
                x.ndim == 3
                and x.shape[0] == 1
                and x.shape[1] >= 2
                and causal_mask
                and isinstance(cache.offset, int)
                and position_embeddings is None
                and not target_verify
                and cache.offset + x.shape[1] > self.indexer.token_budget
            ):
                return False
            if cache.offset and not cache.has_aligned_indexer(cache.offset):
                return False
        elif not (
            x.ndim == 3
            and x.shape[0] == 1
            and causal_mask
            and type(cache) in (QSAKVCache, QSAQuantizedKVCache)
            and isinstance(cache.offset, int)
            and position_embeddings is None
            and not target_verify
            and (
                qwen4_gathered_prefill_route(
                    x.shape[1], cache.offset, self.indexer.token_budget
                )
                or (
                    os.environ.get("OMLX_QSA_SMALL_GATHERED", "1") != "0"
                    and x.shape[1] >= 2
                    and cache.offset > max(4096, self.indexer.token_budget)
                )
            )
        ):
            return False
        return position_ids is None or (
            isinstance(position_ids, mx.array)
            and (
                (
                    position_ids.ndim == 2
                    and tuple(position_ids.shape) == (1, x.shape[1])
                )
                or (
                    position_ids.ndim == 3
                    and tuple(position_ids.shape) == (3, 1, x.shape[1])
                )
            )
        )

    def _singleton_text_cache_width(self, cache: object) -> int | None:
        if type(cache) in (QSAKVCache, QSAQuantizedKVCache) and isinstance(
            cache.offset, int
        ):
            return cache.offset
        if type(cache) is BatchQSAQuantizedKVCache and cache.is_compact_singleton():
            return cache._idx
        return None

    def _singleton_pooled_keys(self, cache, ratio: int) -> mx.array:
        indexer = self.indexer
        if isinstance(cache, BatchQSAQuantizedKVCache):
            return cache.row_pooled_indexer_keys(
                0,
                [0],
                ratio,
                indexer.k_layernorm,
                indexer._apply_rope,
                cache_tag=indexer,
            )
        return cache.pooled_indexer_keys(
            ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
        )

    def _gathered_text_decode_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        causal_mask = mask is None or (
            isinstance(mask, str)
            and (
                mask == "causal"
                or (
                    mask == "left_padded_decode"
                    and type(cache) is BatchQSAQuantizedKVCache
                )
            )
        )
        if not (
            x.ndim == 3
            and x.shape[:2] == (1, 1)
            and causal_mask
            and position_embeddings is None
            and not target_verify
        ):
            return False
        width = self._singleton_text_cache_width(cache)
        if width is None:
            return False
        if not (
            position_ids is None
            or (position_ids.ndim == 2 and tuple(position_ids.shape) == (1, 1))
            or (
                type(cache) in (QSAQuantizedKVCache, BatchQSAQuantizedKVCache)
                and position_ids.ndim == 3
                and tuple(position_ids.shape) == (3, 1, 1)
            )
        ):
            return False

        # A restored/foreign cache without aligned auxiliary indexer state must
        # stay on the official path.  The gathered arm cannot safely discover
        # that mismatch after it has appended the new main K/V row.
        if cache.offset and not cache.has_aligned_indexer(cache.offset):
            return False

        prospective_blocks = (width + 1) // self.indexer.compress_ratio
        return prospective_blocks > self.indexer.block_topk

    def _gathered_text_verify_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Lightning MTP verify rows (batch-one text, rank-two positions, aligned
        indexer) attend only the selected blocks; rollback is unaffected."""

        if not target_verify:
            return False
        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and x.shape[1] > 1
            and causal_mask
            and type(cache) in (QSAKVCache, QSAQuantizedKVCache)
            and isinstance(cache.offset, int)
            and position_embeddings is None
            and (
                _rank_two_text_position_ids(position_ids, x.shape[1])
                or (
                    (
                        type(cache) is QSAQuantizedKVCache
                        or x.shape[1] > attn_fused.MAX_ROWS
                    )
                    and position_ids is not None
                    and position_ids.ndim == 3
                    and tuple(position_ids.shape) == (3, 1, x.shape[1])
                )
            )
        ):
            return False
        if cache.offset and not cache.has_aligned_indexer(cache.offset):
            return False
        return cache.offset + x.shape[1] > self.indexer.token_budget

    def _gathered_text_prefill(
        self,
        x: mx.array,
        cache: QSAKVCache | QSAQuantizedKVCache,
        position_ids: Optional[mx.array] = None,
        target_verify: bool = False,
    ) -> mx.array:
        """Project once, append both caches, and attend only to selected K/V."""

        batch, length, _ = x.shape
        q_proj_output, keys, values = (
            _target_verify_linears((self.q_proj, self.k_proj, self.v_proj), x)
            if target_verify
            else tuple(
                projection(x) for projection in (self.q_proj, self.k_proj, self.v_proj)
            )
        )
        past_len = cache.offset
        quantized_cache = isinstance(cache, QSAQuantizedKVCache)
        text_position_ids, rotary_position_ids = _split_text_mrope_positions(
            position_ids, batch, length, past_len, keep_planes=True
        )
        queries, keys, values, gate, _ = self._prepare_projected_qkv(
            q_proj_output, keys, values, cache, rotary_position_ids, None, None
        )

        projected = (
            _target_verify_linear(self.indexer.index_qk_proj, x)
            if target_verify
            else self.indexer.index_qk_proj(x)
        ).reshape(
            batch,
            length,
            self.indexer.n_heads + self.indexer.kv_heads,
            self.indexer.head_dim,
        )
        index_queries = self.indexer.q_layernorm(
            projected[:, :, : self.indexer.n_heads]
        ).transpose(0, 2, 1, 3)
        raw_index_keys = projected[:, :, self.indexer.n_heads :].squeeze(2)
        raw_index_keys, full_position_ids = cache.update_indexer(
            raw_index_keys,
            text_position_ids,
        )
        pooled_index_keys = cache.pooled_indexer_keys(
            self.indexer.compress_ratio,
            self.indexer.k_layernorm,
            self.indexer._apply_rope,
            cache_tag=self.indexer,
        )
        index_queries = self.indexer._apply_rope(
            index_queries,
            text_position_ids,
        ).transpose(0, 2, 1, 3)

        # Rows that see at most the QSA block budget select every visible
        # block, so they are plain causal attention over the cached prefix.
        dense_rows = self.indexer.token_budget + self.indexer.compress_ratio - 1
        dense_rows = min(length, max(0, dense_rows - past_len))
        if length - dense_rows == 1:
            dense_rows -= 1  # Gathered QSA needs at least two query rows.
        kv_group_size = cache.group_size if quantized_cache else None
        kv_bits = cache.bits if quantized_cache else None

        outputs = []
        if dense_rows:
            dense_stop = past_len + dense_rows
            if quantized_cache:
                dense_k = mx.dequantize(
                    *(p[:, :, :dense_stop] for p in keys),
                    group_size=kv_group_size,
                    bits=kv_bits,
                    dtype=queries.dtype,
                )
                dense_v = mx.dequantize(
                    *(p[:, :, :dense_stop] for p in values),
                    group_size=kv_group_size,
                    bits=kv_bits,
                    dtype=queries.dtype,
                )
            else:
                dense_k = keys[:, :, :dense_stop]
                dense_v = values[:, :, :dense_stop]
            outputs.append(
                mx.fast.scaled_dot_product_attention(
                    queries[:, :, :dense_rows],
                    dense_k,
                    dense_v,
                    scale=self.scale,
                    mask="causal",
                ).transpose(0, 2, 1, 3)
            )
        if dense_rows < length:
            outputs.append(
                contiguous_causal_gathered_qsa(
                    queries[:, :, dense_rows:],
                    keys,
                    values,
                    index_queries[:, dense_rows:],
                    raw_index_keys,
                    full_position_ids,
                    num_query_heads=self.num_attention_heads,
                    num_key_value_heads=self.num_key_value_heads,
                    head_dim=self.head_dim,
                    indexer_head_dim=self.indexer.head_dim,
                    compress_ratio=self.indexer.compress_ratio,
                    token_budget=self.indexer.token_budget,
                    index_key_norm=self.indexer.k_layernorm,
                    apply_index_rope=self.indexer._apply_rope,
                    pooled_index_keys=pooled_index_keys,
                    kv_group_size=kv_group_size,
                    kv_bits=kv_bits,
                )
            )
        output = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=1)
        output = output.reshape(batch, length, -1)
        return (
            _target_verify_linear(self.o_proj, output * mx.sigmoid(gate))
            if target_verify
            else self.o_proj(output * mx.sigmoid(gate))
        )

    def _reads_blocks_in_place(self, cache) -> bool:
        return (
            type(cache) is QSAKVCache
            and cache._index_keys is not None
            and qsa_rows.takes(
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.indexer.compress_ratio,
                cache._index_keys.dtype,
            )
        )

    def _sparse_rows_ready(
        self, x, mask, cache, position_ids, position_embeddings, target_verify
    ) -> bool:
        """A decode step or a verify window of one text request that ends past
        the block budget."""
        rows, indexer = x.shape[-2], self.indexer
        return (
            self._reads_blocks_in_place(cache)
            and x.ndim == 3
            and x.shape[0] == 1
            and (rows == 1 or (target_verify and rows <= attn_fused.MAX_ROWS))
            and (mask is None or (isinstance(mask, str) and mask == "causal"))
            and position_embeddings is None
            and (
                position_ids is None
                or tuple(position_ids.shape) in ((1, rows), (3, 1, rows))
            )
            and isinstance(cache.offset, int)
            and cache._index_offset == cache.offset
            and (cache.offset + rows) // indexer.compress_ratio > indexer.block_topk
        )

    def _sparse_rows(self, x, cache, position_ids, target_verify: bool) -> mx.array:
        """Each row attends its own blocks in place, with the bits of one row alone."""
        rows, indexer = x.shape[1], self.indexer
        ratio, past = indexer.compress_ratio, cache.offset
        fused = (
            not target_verify or _row_exact_verify_armed()
        ) and self._fused_projections_ready(x, position_ids)
        if fused:
            q_out, projected, v_out, queries, keys, positions = self._fused_prologue(
                x, past, position_ids
            )
            values = v_out.reshape(1, rows, self.num_key_value_heads, -1)
            keys, values = cache.update_and_fetch(keys, values.transpose(0, 2, 1, 3))
            gate = q_out.reshape(rows, self.num_attention_heads, 2, -1)[:, :, 1]
        else:
            linears = (self.q_proj, self.k_proj, self.v_proj, indexer.index_qk_proj)
            q_out, keys, values, projected = (
                _target_verify_linears(linears, x)
                if target_verify
                else tuple(linear(x) for linear in linears)
            )
            positions = (
                indexer._default_position_ids(1, past, rows)
                if position_ids is None
                else position_ids
            )
            queries, keys, values, gate, _ = self._prepare_projected_qkv(
                q_out, keys, values, cache, position_ids, None, None
            )
        projected = projected.reshape(1, rows, -1, indexer.head_dim)
        cache.update_indexer(projected[:, :, indexer.n_heads :].squeeze(2), positions)
        index_queries = indexer.q_layernorm(projected[:, :, : indexer.n_heads])
        index_queries = indexer._apply_rope(index_queries.transpose(0, 2, 1, 3), positions)
        pooled = cache.pooled_indexer_keys(
            ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
        )
        dense = min(rows, max(0, (indexer.block_topk + 1) * ratio - 1 - past))
        outputs = [
            q35_language.scaled_dot_product_attention(
                mx.contiguous(queries[:, :, row : row + 1]),
                keys[:, :, : past + row + 1],
                values[:, :, : past + row + 1],
                cache=cache,
                scale=self.scale,
                mask=None,
            ).transpose(0, 2, 1, 3)
            for row in range(dense)
        ]
        selected = qsa_rows.select_blocks(
            index_queries[:, :, dense:], pooled, past + dense, indexer.block_topk
        )
        outputs.append(
            qsa_rows.attend_blocks(
                queries[:, :, dense:], keys, values, selected, past + dense, self.scale
            )
        )
        output = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=1)
        output = output.reshape(1, rows, -1) * mx.sigmoid(gate).reshape(1, rows, -1)
        if fused:
            return self._fused_output(output, rows)
        if target_verify:
            return _target_verify_linear(self.o_proj, output)
        return self.o_proj(output)

    def _gathered_text_decode(
        self,
        x: mx.array,
        cache: QSAKVCache | QSAQuantizedKVCache | BatchQSAQuantizedKVCache,
        position_ids: Optional[mx.array] = None,
    ) -> mx.array:
        """Append one token and attend only to QSA-selected cached K/V rows."""

        batch, length, _ = x.shape
        q_proj_output, new_keys, new_values = (
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
        )
        past_len = (
            cache._idx if isinstance(cache, BatchQSAQuantizedKVCache) else cache.offset
        )
        text_position_ids, rotary_position_ids = _split_text_mrope_positions(
            position_ids, batch, length, past_len
        )
        queries, keys, values, gate, _ = self._prepare_projected_qkv(
            q_proj_output, new_keys, new_values, cache, rotary_position_ids, None, None
        )

        projected = self.indexer.index_qk_proj(x).reshape(
            batch,
            length,
            self.indexer.n_heads + self.indexer.kv_heads,
            self.indexer.head_dim,
        )
        index_queries = self.indexer.q_layernorm(
            projected[:, :, : self.indexer.n_heads]
        ).transpose(0, 2, 1, 3)
        raw_index_keys = projected[:, :, self.indexer.n_heads :].squeeze(2)
        cache.update_indexer(raw_index_keys, text_position_ids)
        pooled_index_keys = self._singleton_pooled_keys(
            cache, self.indexer.compress_ratio
        )
        index_queries = self.indexer._apply_rope(
            index_queries,
            text_position_ids,
        ).transpose(0, 2, 1, 3)

        quantized_cache = isinstance(
            cache, (QSAQuantizedKVCache, BatchQSAQuantizedKVCache)
        )
        output = contiguous_causal_gathered_qsa_decode(
            queries,
            keys,
            values,
            index_queries,
            pooled_index_keys,
            num_query_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            indexer_head_dim=self.indexer.head_dim,
            compress_ratio=self.indexer.compress_ratio,
            token_budget=self.indexer.token_budget,
            kv_group_size=cache.group_size if quantized_cache else None,
            kv_bits=cache.bits if quantized_cache else None,
        )
        output = output.reshape(batch, length, -1)
        return self.o_proj(output * mx.sigmoid(gate))

    def _row_exact_gathered_verify_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Row-exact Lightning MTP verify windows reaching past the QSA budget
        with text positions: the arms whose rows a serial decode step would
        attend through gathered QSA, or densely just below the crossover."""

        if not (target_verify and _row_exact_verify_armed()):
            return False
        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and causal_mask
            and position_embeddings is None
        ):
            return False
        width = self._singleton_text_cache_width(cache)
        if width is None:
            return False
        length = x.shape[1]
        if not (
            _rank_two_text_position_ids(position_ids, length)
            or (
                type(cache) in (QSAQuantizedKVCache, BatchQSAQuantizedKVCache)
                and position_ids is not None
                and position_ids.ndim == 3
                and tuple(position_ids.shape) == (3, 1, length)
            )
        ):
            return False
        if cache.offset and not cache.has_aligned_indexer(cache.offset):
            return False
        if type(cache) is BatchQSAQuantizedKVCache:
            return (width + 1) // self.indexer.compress_ratio > self.indexer.block_topk
        return width + length > self.indexer.token_budget

    def _row_exact_gathered_verify(
        self,
        x: mx.array,
        cache: QSAKVCache | QSAQuantizedKVCache | BatchQSAQuantizedKVCache,
        position_ids: Optional[mx.array] = None,
    ) -> mx.array:
        """Attend every verify row exactly as its serial decode step would.

        A row may select only blocks completed at its position. The remaining
        causal tail is handled by the singleton decode path.
        """

        batch, length, _ = x.shape
        q_proj_output, new_keys, new_values = _target_verify_linears(
            (self.q_proj, self.k_proj, self.v_proj), x
        )
        past_len = (
            cache._idx if isinstance(cache, BatchQSAQuantizedKVCache) else cache.offset
        )
        text_position_ids, rotary_position_ids = _split_text_mrope_positions(
            position_ids, batch, length, past_len
        )
        queries, keys, values, gate, _ = self._prepare_projected_qkv(
            q_proj_output, new_keys, new_values, cache, rotary_position_ids, None, None
        )

        projected = _target_verify_linear(self.indexer.index_qk_proj, x).reshape(
            batch,
            length,
            self.indexer.n_heads + self.indexer.kv_heads,
            self.indexer.head_dim,
        )
        index_queries = self.indexer.q_layernorm(
            projected[:, :, : self.indexer.n_heads]
        ).transpose(0, 2, 1, 3)
        raw_index_keys = projected[:, :, self.indexer.n_heads :].squeeze(2)
        index_queries = self.indexer._apply_rope(
            index_queries,
            text_position_ids,
        ).transpose(0, 2, 1, 3)

        ratio = self.indexer.compress_ratio
        quantized_cache = isinstance(
            cache, (QSAQuantizedKVCache, BatchQSAQuantizedKVCache)
        )
        kv_group_size = cache.group_size if quantized_cache else None
        kv_bits = cache.bits if quantized_cache else None
        grouped_scores = None
        if 2 <= length <= 4 and (past_len + 1) // ratio > self.indexer.block_topk:
            cache.update_indexer(raw_index_keys, text_position_ids)
            bank = self._singleton_pooled_keys(cache, ratio)
            grouped_scores = _portable_indexer_head_scores(
                index_queries, bank, self.indexer.head_dim
            )

        outputs = []
        for row in range(length):
            key_tokens = past_len + row + 1
            # A decode step's query is a contiguous [1, H, 1, D] array; the
            # native decode SDPA accepts only that layout.
            row_queries = mx.contiguous(queries[:, :, row : row + 1])
            if grouped_scores is None:
                cache.update_indexer(
                    raw_index_keys[:, row : row + 1],
                    text_position_ids[..., row : row + 1],
                )
            if quantized_cache:
                row_keys = tuple(p[..., :key_tokens, :] for p in keys)
                row_values = tuple(p[..., :key_tokens, :] for p in values)
            else:
                row_keys = keys[..., :key_tokens, :]
                row_values = values[..., :key_tokens, :]
            if key_tokens // self.indexer.compress_ratio > self.indexer.block_topk:
                row_scores = None
                if grouped_scores is None:
                    pooled_index_keys = self._singleton_pooled_keys(cache, ratio)
                else:
                    complete = key_tokens // ratio
                    pooled_index_keys = bank[:, :complete]
                    row_scores = grouped_scores[:, row : row + 1, :, :complete]
                output = contiguous_causal_gathered_qsa_decode(
                    row_queries,
                    row_keys,
                    row_values,
                    mx.contiguous(index_queries[:, row : row + 1]),
                    pooled_index_keys,
                    num_query_heads=self.num_attention_heads,
                    num_key_value_heads=self.num_key_value_heads,
                    head_dim=self.head_dim,
                    indexer_head_dim=self.indexer.head_dim,
                    compress_ratio=self.indexer.compress_ratio,
                    token_budget=self.indexer.token_budget,
                    head_scores=row_scores,
                    kv_group_size=kv_group_size,
                    kv_bits=kv_bits,
                )
            else:
                output = q35_language.scaled_dot_product_attention(
                    row_queries,
                    row_keys,
                    row_values,
                    cache=cache,
                    scale=self.scale,
                    mask=None,
                ).transpose(0, 2, 1, 3)
            outputs.append(output)
        output = outputs[0] if length == 1 else mx.concatenate(outputs, axis=1)
        output = output.reshape(batch, length, -1)
        return _target_verify_linear(self.o_proj, output * mx.sigmoid(gate))

    def _row_exact_masked_verify_eligible(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> bool:
        """Multi-row row-exact verify windows whose serial decode steps all take
        the masked QSA arm (``_masked_decode``): past the block budget from the
        first row on, positions the gathered arms above do not take. One-row
        windows keep the path below, which already selects with the decode
        kernel and runs MLX's SDPA (same bits, faster below ~16K keys)."""

        if not (target_verify and _row_exact_verify_armed()):
            return False
        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            x.ndim == 3
            and x.shape[0] == 1
            and x.shape[1] > 1
            and causal_mask
            and type(cache) is QSAKVCache
            and isinstance(cache.offset, int)
            and position_embeddings is None
        ):
            return False
        if not cache.has_aligned_indexer(cache.offset):
            return False
        indexer = self.indexer
        return (cache.offset + 1) // indexer.compress_ratio > indexer.block_topk

    def _row_exact_masked_verify(
        self,
        x: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array],
    ) -> mx.array:
        """Attend every verify row exactly as its serial ``_masked_decode`` step.

        Projections, norms, RoPE and the cache appends cover all rows at once
        (per-row arithmetic already). Each row then scores its own completed
        blocks as a one-row product -- the multi-row product is a GEMM whose
        FP32 sums round differently -- selects them with the decode kernel and
        runs the selected-keys decode SDPA over its causal prefix.
        """

        batch, length, _ = x.shape
        indexer = self.indexer
        past_len = cache.offset
        # One launch for the four projections and one for the q/k norms and
        # MRoPE when attn_fused serves the layout (same bits).
        fused = length <= attn_fused.MAX_ROWS and self._fused_projections_ready(
            x, position_ids
        )
        if fused:
            q_out, projected, v_out, queries, new_keys, index_positions = (
                self._fused_prologue(x, past_len, position_ids)
            )
        else:
            projected = _target_verify_linear(indexer.index_qk_proj, x)
            index_positions = (
                position_ids
                if position_ids is not None
                else indexer._default_position_ids(batch, past_len, length)
            )
        # The indexer half of ``indexer.from_projected`` for all rows.
        projected = projected.reshape(
            batch, length, indexer.n_heads + indexer.kv_heads, indexer.head_dim
        )
        index_queries = indexer.q_layernorm(projected[:, :, : indexer.n_heads]).transpose(
            0, 2, 1, 3
        )
        cache.update_indexer(projected[:, :, indexer.n_heads :].squeeze(2), index_positions)
        index_queries = indexer._apply_rope(index_queries, index_positions)
        raw_pooled_keys = cache.pooled_indexer_keys(
            indexer.compress_ratio,
            indexer.k_layernorm,
            indexer._apply_rope,
            cache_tag=indexer,
        )

        if fused:
            values = v_out.reshape(batch, length, self.num_key_value_heads, -1).transpose(
                0, 2, 1, 3
            )
            keys, values = cache.update_and_fetch(new_keys, values)
            gate = mx.sigmoid(
                q_out.reshape(length, self.num_attention_heads, 2, -1)[:, :, 1]
            ).reshape(batch, length, -1)
        else:
            q_proj_output, keys, values = _VERIFIER._linears(
                (self.q_proj, self.k_proj, self.v_proj), x
            )
            queries, keys, values, gate, _ = self._prepare_projected_qkv(
                q_proj_output, keys, values, cache, position_ids, None, None
            )
            gate = mx.sigmoid(gate)

        n_last = past_len + length
        fast_select = _indexer_fast_select_allowed(indexer)
        masks_2d = None
        row_masks = None
        if fast_select:
            masks_2d = decode_block_selection_scores_masks(
                index_queries,
                raw_pooled_keys,
                head_dim=indexer.head_dim,
                past_len=past_len,
                compress_ratio=indexer.compress_ratio,
                block_topk=indexer.block_topk,
            )
            if masks_2d is None and batched_indexer_scores_exact(
                index_queries.dtype, indexer.n_heads, indexer.head_dim, length
            ):
                max_blocks = n_last // indexer.compress_ratio
                all_scores = mx.unflatten(
                    indexer_products(
                        index_queries.flatten(1, 2), raw_pooled_keys[:, :max_blocks]
                    ),
                    1,
                    index_queries.shape[1:3],
                )
                masks_2d = decode_block_selection_masks_rows(
                    all_scores,
                    head_dim=indexer.head_dim,
                    past_len=past_len,
                    compress_ratio=indexer.compress_ratio,
                    block_topk=indexer.block_topk,
                )
        if masks_2d is None:
            row_masks = []
            for row in range(length):
                key_tokens = past_len + row + 1
                blocks = key_tokens // indexer.compress_ratio
                scores = indexer_products(
                    index_queries[:, :, row], raw_pooled_keys[:, :blocks]
                )[:, :, None]
                row_masks.append(indexer.aligned_row_mask(scores, key_tokens))
            if all(m.dtype == mx.bool_ and m.shape == (1, 1, 1, past_len + r + 1) for r, m in enumerate(row_masks)):
                padded = [
                    mx.pad(m.reshape(-1), [(0, n_last - (past_len + r + 1))])
                    if past_len + r + 1 < n_last
                    else m.reshape(-1)
                    for r, m in enumerate(row_masks)
                ]
                masks_2d = mx.stack(padded, axis=0)

        output = (
            masked_decode_sdpa_rows(
                queries,
                keys[..., :n_last, :],
                values[..., :n_last, :],
                masks_2d,
                gate,
                self.scale,
                past_len,
            )
            if masks_2d is not None
            else None
        )
        if output is None:
            outputs = []
            for row in range(length):
                key_tokens = past_len + row + 1
                row_mask = (
                    row_masks[row]
                    if row_masks is not None
                    else masks_2d[row : row + 1, :key_tokens].reshape(
                        1, 1, 1, key_tokens
                    )
                )
                row_queries = queries[:, :, row : row + 1]
                row_keys = keys[..., :key_tokens, :]
                row_values = values[..., :key_tokens, :]
                row_out = masked_decode_sdpa(
                    row_queries, row_keys, row_values, row_mask, self.scale
                )
                if row_out is None:
                    row_out = q35_language.scaled_dot_product_attention(
                        row_queries,
                        row_keys,
                        row_values,
                        cache=cache,
                        scale=self.scale,
                        mask=row_mask,
                    )
                outputs.append(row_out)
            output = mx.concatenate(outputs, axis=2).transpose(0, 2, 1, 3)
            output = output.reshape(batch, length, -1) * gate
        if fused:
            return self._fused_output(output, length)
        return _VERIFIER._linear(self.o_proj, output)

    def _gathered_batch_paddings(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> Optional[list[int]]:
        """Per-row left padding of a batched text decode step or Lightning MTP
        verify window that can attend each row's QSA-selected K/V, else None.

        Only the masks the batch builds for itself qualify (the decode marker,
        or the left-padded causal mask of the verify window), since this arm
        applies padding and causality itself. Row-exact verify stays on its
        own arms. Fails closed unless the indexer bank is aligned with the K/V
        bank and every row's first real token is already cached.
        """

        if _GATHERED_BATCH_DISABLED or not _BATCH_ROW_BANKS_ENABLED:
            return None
        if not (
            x.ndim == 3
            and type(cache) in (BatchQSAKVCache, BatchQSAQuantizedKVCache)
            and position_embeddings is None
        ):
            return None
        batch, length = x.shape[:2]
        if batch < 2 and type(cache) is BatchQSAKVCache:
            return None
        if not 1 <= length <= _GATHERED_BATCH_MAX_QUERY:
            return None
        if target_verify and length > 1:
            if _row_exact_verify_armed():
                return None
            if not (
                mask is None
                or (isinstance(mask, str) and mask == "causal")
                or (
                    isinstance(mask, mx.array)
                    and mask.dtype == mx.bool_
                    and tuple(mask.shape) == (batch, 1, length, cache._idx + length)
                )
            ):
                return None
        elif (
            length != 1
            or (
                target_verify
                and (
                    not isinstance(cache, BatchQSAQuantizedKVCache)
                    or _row_exact_verify_armed()
                )
            )
            or not (
                mask is None or (isinstance(mask, str) and mask == "left_padded_decode")
            )
        ):
            return None
        if position_ids is not None and not (
            position_ids.ndim in (2, 3)
            and tuple(position_ids.shape[-2:]) == (batch, length)
        ):
            return None
        index_keys = cache.index_keys
        index_positions = cache.index_position_ids
        width = cache.index_offset
        if (
            index_keys is None
            or index_positions is None
            or width != cache._idx
            or index_keys.shape[0] != batch
            or index_positions.shape[-1] != width
        ):
            return None
        paddings = cache.left_padding.tolist()
        tails = cache.ragged_tails() or [0] * batch
        if len(paddings) != batch or len(tails) != batch:
            return None
        if not all(0 <= pad <= width - tail for pad, tail in zip(paddings, tails)):
            return None
        # Below the crossover every row is plain causal attention, which the
        # dense path already runs without a sparse mask.
        ratio, topk = self.indexer.compress_ratio, self.indexer.block_topk
        if not any(
            (width - pad - tail + length) // ratio > topk
            for pad, tail in zip(paddings, tails)
        ):
            return None
        return paddings

    def _dense_tails_ready(self, x, cache, position_embeddings, target_verify) -> bool:
        width = cache._idx + x.shape[1]
        return (
            target_verify
            and x.shape[1] > 1
            and getattr(q35_language, "_omlx_verify_attention", False)
            and position_embeddings is None
            and cache._independent is None
            and cache.index_offset == cache._idx
            and width // self.indexer.compress_ratio <= self.indexer.block_topk
            and verify_attention_fits(x.shape[0], width, self.head_dim, x.dtype)
        )

    def _gathered_batch(
        self,
        x: mx.array,
        cache: BatchQSAKVCache,
        position_ids: Optional[mx.array],
        target_verify: bool,
        paddings: list[int],
    ) -> mx.array:
        """Attend every query row of a left-padded batch to its selected K/V.

        Projections, norms, RoPE and both cache appends run batched exactly as
        on the dense path. The indexer then scores every row's persistent
        completed-block bank at once (FP32, as the batched indexer does),
        keeps each query's top ``block_topk`` causal blocks -- all of them
        below the crossover -- plus its incomplete tail, and one gather pulls
        those at most ``token_budget + ratio - 1`` K/V rows per query out of
        the padded bank for one masked SDPA. The keys a query attends are the
        keys the dense path's sparse mask leaves visible, so the work per step
        no longer grows with the rows' contexts.
        """

        batch, length, _ = x.shape
        indexer = self.indexer
        ratio = indexer.compress_ratio
        projected = (
            _target_verify_linear(indexer.index_qk_proj, x)
            if target_verify
            else indexer.index_qk_proj(x)
        ).reshape(batch, length, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
        index_positions = (
            position_ids
            if position_ids is not None
            else indexer._default_position_ids(batch, cache.offset, length)
        )
        cache.update_indexer(projected[:, :, indexer.n_heads :].squeeze(2), index_positions)
        index_queries = indexer._apply_rope(
            indexer.q_layernorm(projected[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3),
            index_positions,
        )
        pooled = cache.pooled_indexer_rows(
            paddings,
            ratio,
            indexer.k_layernorm,
            indexer._apply_rope,
            cache_tag=indexer,
        )

        q_proj_output, keys, values = (
            _target_verify_linears((self.q_proj, self.k_proj, self.v_proj), x)
            if target_verify
            else (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        )
        queries, keys, values, gate, _ = self._prepare_projected_qkv(
            q_proj_output,
            keys,
            values,
            cache._independent or cache,
            position_ids,
            None,
            None,
        )

        tails = cache.ragged_tails() or [0] * batch
        output = (
            None
            if isinstance(cache, BatchQSAQuantizedKVCache)
            else batched_rows_attention(
                index_queries,
                pooled,
                queries,
                keys,
                values,
                paddings,
                cache.index_offset,
                compress_ratio=ratio,
                block_topk=indexer.block_topk,
                scale=self.scale,
                tails=tails,
            )
        )
        if output is not None:
            output = output.reshape(batch, length, -1) * mx.sigmoid(gate)
            return (
                _target_verify_linear(self.o_proj, output)
                if target_verify
                else self.o_proj(output)
            )

        # Each query sees its row's tokens up to itself.
        width = cache.index_offset
        visible = mx.array(
            [width - pad - tail - length + 1 for pad, tail in zip(paddings, tails)],
            dtype=mx.int32,
        )[:, None] + mx.arange(length, dtype=mx.int32)[None]
        tokens, valid = batched_causal_block_selection(
            index_queries,
            pooled,
            visible,
            compress_ratio=ratio,
            block_topk=indexer.block_topk,
            indexer_head_dim=indexer.head_dim,
        )
        selected = tokens.shape[-1]
        if cache._independent is None:
            tokens = tokens + mx.array(paddings, dtype=mx.int32)[:, None, None]
            gather = tokens.reshape(batch, 1, length * selected, 1)
            if isinstance(cache, BatchQSAQuantizedKVCache) and (
                cache.bits in (4, 8)
                and cache.group_size == 64
                and keys[0].shape[-1] == 8 * cache.bits
                and queries.dtype in (mx.bfloat16, mx.float16)
            ):
                flat_tokens = tokens.reshape(batch, length * selected)
                selected_keys = _gather_dequant_affine_kv_rows(
                    keys, flat_tokens, out_dtype=queries.dtype
                )
                selected_values = _gather_dequant_affine_kv_rows(
                    values, flat_tokens, out_dtype=queries.dtype
                )
            elif isinstance(cache, BatchQSAQuantizedKVCache):
                selected_keys = mx.dequantize(
                    *(mx.take_along_axis(p, gather, axis=2) for p in keys),
                    group_size=cache.group_size,
                    bits=cache.bits,
                    dtype=queries.dtype,
                )
                selected_values = mx.dequantize(
                    *(mx.take_along_axis(p, gather, axis=2) for p in values),
                    group_size=cache.group_size,
                    bits=cache.bits,
                    dtype=queries.dtype,
                )
            else:
                selected_keys = mx.take_along_axis(keys, gather, axis=2)
                selected_values = mx.take_along_axis(values, gather, axis=2)
        else:

            def gather_rows(rows):
                return mx.concatenate(
                    [
                        mx.take(row, tokens[i].reshape(-1), axis=2)
                        for i, row in enumerate(rows)
                    ]
                )

            selected_keys = gather_rows(keys)
            selected_values = gather_rows(values)
        kv_heads, head_dim = selected_keys.shape[1], selected_keys.shape[-1]
        if length == 1:
            output = mx.fast.scaled_dot_product_attention(
                queries,
                selected_keys,
                selected_values,
                scale=self.scale,
                mask=valid[:, None],
            ).transpose(0, 2, 1, 3)
        else:
            # One query per SDPA batch entry, each over its own selected rows.
            def per_query(rows):
                return (
                    rows.reshape(batch, kv_heads, length, selected, head_dim)
                    .transpose(0, 2, 1, 3, 4)
                    .reshape(batch * length, kv_heads, selected, head_dim)
                )

            output = mx.fast.scaled_dot_product_attention(
                queries.transpose(0, 2, 1, 3).reshape(batch * length, -1, 1, head_dim),
                per_query(selected_keys),
                per_query(selected_values),
                scale=self.scale,
                mask=valid.reshape(batch * length, 1, 1, selected),
            ).reshape(batch, length, -1, head_dim)
        output = output.reshape(batch, length, -1)
        return (
            _target_verify_linear(self.o_proj, output * mx.sigmoid(gate))
            if target_verify
            else self.o_proj(output * mx.sigmoid(gate))
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[mx.array] = None,
        position_embeddings: Optional[tuple[mx.array, mx.array]] = None,
        target_verify: bool = False,
    ) -> mx.array:
        if type(cache) is BatchQSAKVCache and cache.ragged_tails() is not None:
            paddings = self._gathered_batch_paddings(
                x, mask, cache, position_ids, position_embeddings, target_verify
            )
            if paddings is not None:
                if x.shape[1] > 1:
                    cache._omlx_last_prefill_gathered = True
                return self._gathered_batch(
                    x, cache, position_ids, target_verify, paddings
                )
            if self._dense_tails_ready(x, cache, position_embeddings, target_verify):
                self.indexer(x, cache, position_ids, target_verify=True)
                return _VERIFIER._attention(self, x, None, cache, position_ids, None)
            cache.realign_tails()
            mask = _realigned_mask(x, cache, mask)
        if self._sparse_rows_ready(
            x, mask, cache, position_ids, position_embeddings, target_verify
        ):
            if x.shape[1] > 1:
                cache._omlx_last_prefill_gathered = True
            return self._sparse_rows(x, cache, position_ids, target_verify)

        if self._gathered_text_decode_eligible(
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
            target_verify,
        ):
            return self._gathered_text_decode(x, cache, position_ids)

        if self._gathered_text_prefill_eligible(
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
            target_verify,
        ):
            cache._omlx_last_prefill_gathered = True
            return self._gathered_text_prefill(x, cache, position_ids)

        if self._row_exact_gathered_verify_eligible(
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
            target_verify,
        ):
            if x.shape[1] > 1:
                cache._omlx_last_prefill_gathered = True
            return self._row_exact_gathered_verify(x, cache, position_ids)

        if self._gathered_text_verify_eligible(
            x,
            mask,
            cache,
            position_ids,
            position_embeddings,
            target_verify,
        ):
            cache._omlx_last_prefill_gathered = True
            return self._gathered_text_prefill(
                x, cache, position_ids, target_verify=True
            )

        if self._row_exact_masked_verify_eligible(
            x, mask, cache, position_embeddings, target_verify
        ):
            cache._omlx_last_prefill_gathered = False
            return self._row_exact_masked_verify(x, cache, position_ids)

        paddings = self._gathered_batch_paddings(
            x, mask, cache, position_ids, position_embeddings, target_verify
        )
        if paddings is not None:
            if x.shape[1] > 1:
                cache._omlx_last_prefill_gathered = True
            return self._gathered_batch(x, cache, position_ids, target_verify, paddings)

        if rows := self._fused_rows(
            x, mask, cache, position_ids, position_embeddings, target_verify
        ):
            if rows > 1:
                cache._omlx_last_prefill_gathered = False
            return self._fused_forward(x, cache, position_ids)

        if cache is not None and x.ndim == 3 and x.shape[1] > 1:
            cache._omlx_last_prefill_gathered = False
        qsa_mask = self.indexer(
            x,
            cache,
            position_ids,
            target_verify=target_verify,
        )
        if qsa_mask is not None:
            if mask is None or (isinstance(mask, str) and mask == "causal"):
                mask = qsa_mask
            elif isinstance(mask, mx.array):
                if mask.dtype == mx.bool_:
                    mask = mask & qsa_mask
                else:
                    sparse_bias = mx.where(qsa_mask, 0.0, -mx.inf).astype(mask.dtype)
                    mask = mask + sparse_bias
            elif isinstance(mask, str) and mask == "left_padded_decode":
                # The indexer mask already includes each row's left padding.
                mask = qsa_mask
        elif (
            isinstance(cache, BatchQSAQuantizedKVCache)
            and isinstance(mask, str)
            and mask == "left_padded_decode"
        ):
            mask = cache.make_mask(x.shape[1])
        if (
            target_verify
            and type(cache) is BatchQSAKVCache
            and cache._independent is not None
            and x.shape[1] == 1
            and isinstance(mask, mx.array)
            and mask.ndim == 4
            and mask.shape[0] == x.shape[0]
        ):
            return self._verify_single_position(
                x, mask, cache._independent, position_ids, position_embeddings
            )
        if target_verify:
            return _VERIFIER._attention(
                self, x, mask, cache, position_ids, position_embeddings
            )
        if (
            qsa_mask is not None
            and mask is qsa_mask
            and x.shape[:2] == (1, 1)
            and type(cache) is QSAKVCache
            and position_embeddings is None
        ):
            return self._masked_decode(x, mask, cache, position_ids)
        if isinstance(cache, QSAQuantizedKVCache) and (
            qsa_mask is not None or isinstance(mask, mx.array)
        ):
            return self._quantized_fused_masked_attention(
                x,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
        return super().__call__(
            x,
            mask=mask,
            cache=cache,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )

    def can_shadow_commit_p1_dense(self, cache: Optional[Any], end_off: int) -> bool:
        """True when Pass-1/2 can attend directly to Pass-0 KV without mutating ``cache``."""
        return (
            type(cache).__name__ in ("QSAKVCache", "QSAQuantizedKVCache")
            and isinstance(cache.offset, int)
            and cache.offset == end_off
            and cache.keys is not None
            and (cache._index_offset // self.indexer.compress_ratio)
            <= self.indexer.block_topk
        )

    def shadow_commit_p1_dense_forward(
        self,
        x: mx.array,
        cache: QSAKVCache | QSAQuantizedKVCache,
        pre_off: int,
        total_len: int,
        active_rows: list[int],
        position_ids: Optional[mx.array],
        target_verify: bool,
    ) -> mx.array:
        """Zero-mutation batched Pass-1/2 attention over Pass-0 anchor KV.

        Projects ``q/k/v/o`` ONCE for all ``k_act`` active rows and evaluates
        every row's exact L=1 Pass-0 causal prefix + its own ephemeral K/V in
        a single ``scaled_dot_product_attention`` launch.
        """
        k_act = len(active_rows)
        end_off = pre_off + total_len
        use_tv = target_verify and k_act > 1
        q_proj_out, keys_new, values_new = (
            _target_verify_linears((self.q_proj, self.k_proj, self.v_proj), x)
            if use_tv
            else (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        )
        if position_ids is None:
            pos_1d = mx.array([pre_off + r for r in active_rows], dtype=mx.int32)
            rope_pos = mx.broadcast_to(pos_1d[None, None, :], (3, 1, k_act))
        else:
            idx_arr = mx.array(active_rows, dtype=mx.int32)
            rope_pos = mx.take(position_ids, idx_arr, axis=-1)

        if self._prep_ready(q_proj_out, rope_pos.ndim):
            _, gate = mx.split(
                q_proj_out.reshape(1, k_act, self.num_attention_heads, -1),
                2,
                axis=-1,
            )
            gate = gate.reshape(1, k_act, -1)
            values_new = values_new.reshape(
                1, k_act, self.num_key_value_heads, -1
            ).transpose(0, 2, 1, 3)
            queries, keys_new = self._prep_qk(
                q_proj_out.reshape(k_act, -1),
                keys_new.reshape(k_act, -1),
                rope_pos,
            )
        else:
            queries, keys_new, values_new, gate, _ = super()._prepare_projected_qkv(
                q_proj_out, keys_new, values_new, None, rope_pos, None, None
            )
        if isinstance(cache.keys, tuple):
            k_q, k_s, k_b = (p[..., :end_off, :] for p in cache.keys)
            v_q, v_s, v_b = (p[..., :end_off, :] for p in cache.values)
            k_hist = mx.dequantize(
                k_q,
                k_s,
                k_b,
                group_size=cache.group_size,
                bits=cache.bits,
                dtype=queries.dtype,
            )
            v_hist = mx.dequantize(
                v_q,
                v_s,
                v_b,
                group_size=cache.group_size,
                bits=cache.bits,
                dtype=queries.dtype,
            )
        else:
            k_hist = cache.keys[..., :end_off, :]
            v_hist = cache.values[..., :end_off, :]

        k_ext = mx.concatenate([k_hist, keys_new], axis=2)
        v_ext = mx.concatenate([v_hist, values_new], axis=2)

        cols = mx.arange(end_off + k_act, dtype=mx.int32)[None, :]
        row_cut = mx.array(
            [pre_off + r for r in active_rows], dtype=mx.int32
        )[:, None]
        self_col = (end_off + mx.arange(k_act, dtype=mx.int32))[:, None]
        attn_mask = mx.logical_or(cols < row_cut, cols == self_col)[None, None, :, :]

        output = mx.fast.scaled_dot_product_attention(
            queries, k_ext, v_ext, scale=self.scale, mask=attn_mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(1, k_act, -1)
        gated = output * mx.sigmoid(gate)
        return (
            _target_verify_linear(self.o_proj, gated)
            if use_tv
            else self.o_proj(gated)
        )

    def can_shadow_commit_p1_gathered(self, cache: Optional[Any], end_off: int) -> bool:
        """True when Pass-1/2 beyond dense budget can use batched projections + gathered QSA."""
        return (
            type(cache).__name__ in ("QSAKVCache", "QSAQuantizedKVCache")
            and isinstance(cache.offset, int)
            and cache.offset == end_off
            and cache.keys is not None
            and cache.has_aligned_indexer(end_off)
            and ((cache._index_offset) // self.indexer.compress_ratio)
            > self.indexer.block_topk
        )

    def shadow_commit_p1_gathered_forward(
        self,
        x: mx.array,
        cache: QSAKVCache | QSAQuantizedKVCache,
        snap: Any,
        pre_off: int,
        total_len: int,
        active_rows: list[int],
        position_ids: Optional[mx.array],
        target_verify: bool,
    ) -> mx.array:
        """Batched-projection Pass-1/2 gathered QSA over Pass-0 anchor KV (>2048 ctx).

        Projects ``q/k/v/index_qk/o`` ONCE for all ``k_act`` active rows, scores
        all active rows against Pass-0's already-pooled indexer bank in one call,
        and runs ``contiguous_causal_gathered_qsa_decode`` per active row while
        restoring each single KV slot from ``snap`` (indexer untouched).
        """
        k_act = len(active_rows)
        use_tv = target_verify and k_act > 1
        q_proj_out, keys_new, values_new = (
            _target_verify_linears((self.q_proj, self.k_proj, self.v_proj), x)
            if use_tv
            else (self.q_proj(x), self.k_proj(x), self.v_proj(x))
        )
        if position_ids is None:
            pos_1d = mx.array([pre_off + r for r in active_rows], dtype=mx.int32)
            text_pos = pos_1d[None, :]
            rope_pos = mx.broadcast_to(pos_1d[None, None, :], (3, 1, k_act))
        else:
            idx_arr = mx.array(active_rows, dtype=mx.int32)
            rope_pos = mx.take(position_ids, idx_arr, axis=-1)
            text_pos = rope_pos[0] if rope_pos.ndim == 3 else rope_pos

        if self._prep_ready(q_proj_out, rope_pos.ndim):
            _, gate = mx.split(
                q_proj_out.reshape(1, k_act, self.num_attention_heads, -1),
                2,
                axis=-1,
            )
            gate = gate.reshape(1, k_act, -1)
            values_new = values_new.reshape(
                1, k_act, self.num_key_value_heads, -1
            ).transpose(0, 2, 1, 3)
            queries, keys_new = self._prep_qk(
                q_proj_out.reshape(k_act, -1),
                keys_new.reshape(k_act, -1),
                rope_pos,
            )
        else:
            queries, keys_new, values_new, gate, _ = super()._prepare_projected_qkv(
                q_proj_out, keys_new, values_new, None, rope_pos, None, None
            )

        indexer = self.indexer
        projected = (
            _target_verify_linear(indexer.index_qk_proj, x)
            if use_tv
            else indexer.index_qk_proj(x)
        ).reshape(1, k_act, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
        index_queries = indexer.q_layernorm(
            projected[:, :, : indexer.n_heads]
        ).transpose(0, 2, 1, 3)
        index_queries = indexer._apply_rope(index_queries, text_pos).transpose(
            0, 2, 1, 3
        )

        ratio = indexer.compress_ratio
        bank = cache.pooled_indexer_keys(
            ratio,
            indexer.k_layernorm,
            indexer._apply_rope,
            cache_tag=indexer,
        )
        grouped_scores = _portable_indexer_head_scores(
            index_queries, bank, indexer.head_dim
        )

        quantized_cache = isinstance(cache.keys, tuple)
        kv_group_size = cache.group_size if quantized_cache else None
        kv_bits = cache.bits if quantized_cache else None
        if quantized_cache:
            q_k_new = mx.quantize(keys_new, group_size=kv_group_size, bits=kv_bits)
            q_v_new = mx.quantize(values_new, group_size=kv_group_size, bits=kv_bits)
        else:
            q_k_new = keys_new
            q_v_new = values_new

        outputs = []
        for pos_i, r in enumerate(active_rows):
            slot = pre_off + r
            key_tokens = slot + 1
            if quantized_cache:
                for p_buf, p_new in zip(cache.keys, q_k_new):
                    p_buf[..., slot : slot + 1, :] = p_new[..., pos_i : pos_i + 1, :]
                for p_buf, p_new in zip(cache.values, q_v_new):
                    p_buf[..., slot : slot + 1, :] = p_new[..., pos_i : pos_i + 1, :]
                row_keys = tuple(p[..., :key_tokens, :] for p in cache.keys)
                row_values = tuple(p[..., :key_tokens, :] for p in cache.values)
            else:
                cache.keys[..., slot : slot + 1, :] = q_k_new[..., pos_i : pos_i + 1, :]
                cache.values[..., slot : slot + 1, :] = q_v_new[..., pos_i : pos_i + 1, :]
                row_keys = cache.keys[..., :key_tokens, :]
                row_values = cache.values[..., :key_tokens, :]

            row_q = mx.contiguous(queries[:, :, pos_i : pos_i + 1])
            complete = min(int(bank.shape[1]), key_tokens // ratio)
            if complete > indexer.block_topk:
                out_i = contiguous_causal_gathered_qsa_decode(
                    row_q,
                    row_keys,
                    row_values,
                    index_queries[:, pos_i : pos_i + 1],
                    bank[:, :complete],
                    num_query_heads=self.num_attention_heads,
                    num_key_value_heads=self.num_key_value_heads,
                    head_dim=self.head_dim,
                    indexer_head_dim=indexer.head_dim,
                    compress_ratio=ratio,
                    token_budget=indexer.token_budget,
                    head_scores=grouped_scores[:, pos_i : pos_i + 1, :, :complete],
                    kv_group_size=kv_group_size,
                    kv_bits=kv_bits,
                )
            else:
                out_i = q35_language.scaled_dot_product_attention(
                    row_q,
                    row_keys,
                    row_values,
                    cache=cache,
                    scale=self.scale,
                    mask=None,
                ).transpose(0, 2, 1, 3)
            snap.restore_kv_row_only(r)
            outputs.append(out_i)

        output = outputs[0] if k_act == 1 else mx.concatenate(outputs, axis=1)
        output = output.reshape(1, k_act, -1)
        gated = output * mx.sigmoid(gate)
        return (
            _target_verify_linear(self.o_proj, gated)
            if use_tv
            else self.o_proj(gated)
        )

    def verify_rows(self, x, cache, position_ids) -> Optional[mx.array]:
        """The output for the rows ``[1, total, width]`` of a packed verify whose
        requests all fit the sparse budget, or None."""
        layout = packed_rows.current()
        indexer = self.indexer
        if (
            layout is None
            or type(cache) is not BatchQSAKVCache
            or _row_exact_verify_armed()
            or not (span_attention.available() or matrix_rows_qmm.runs_here())
            or not span_attention.takes(
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                x.dtype,
            )
            or (cache._idx + layout.cap) // indexer.compress_ratio > indexer.block_topk
        ):
            return None
        if layout.positions is None:
            layout.positions = (
                cache.offset[layout.request] + layout.depth
                if position_ids is None
                else position_ids[..., layout.request, layout.depth]
            )
        positions = layout.positions
        if not cache.takes_rows(x.dtype, positions) or not self._prep_ready(
            x, positions.ndim + 1
        ):
            return None
        rows, kv_heads = layout.total, self.num_key_value_heads
        projections = (self.q_proj, self.k_proj, self.v_proj, indexer.index_qk_proj)
        projected = _decode_quantized_linears_fused(
            projections, x.reshape(rows, 1, -1), matrix_rows_qmm.quantized_matmul
        )
        if projected is None:
            projected = [_target_verify_linear(linear, x) for linear in projections]
        q_out, k_out, v_out, index_out = (part.reshape(rows, -1) for part in projected)
        queries, keys = self._prep_qk(q_out, k_out, positions[..., None, :])
        keys, values, spans = cache.append_rows(
            keys[0].swapaxes(0, 1),
            v_out.reshape(rows, kv_heads, -1),
            index_out[:, indexer.n_heads * indexer.head_dim :],
            positions,
            layout,
        )
        output = span_attention.span_attention(
            queries, keys, values, self.scale, spans, layout.leads
        )
        gate = q_out.reshape(1, rows, self.num_attention_heads, 2, -1)[..., 1, :]
        output = output.swapaxes(1, 2) * mx.sigmoid(gate)
        return _target_verify_linear(self.o_proj, output.reshape(1, rows, -1))

    def _verify_single_position(self, x, mask, rows, position_ids, position_embeddings):
        # mlx: SDPA reduction order follows the key width; keep padded columns.
        projections = _target_verify_linears((self.q_proj, self.k_proj, self.v_proj), x)
        queries, _, _, gate, mask = self._prepare_projected_qkv(
            *projections, rows, position_ids, position_embeddings, mask
        )
        outputs = [
            mx.fast.scaled_dot_product_attention(
                queries[i : i + 1], k, v, scale=self.scale, mask=mask[i : i + 1]
            )
            for i, (k, v) in enumerate(zip(rows.aligned("keys"), rows.aligned("values")))
        ]
        output = mx.concatenate(outputs).transpose(0, 2, 1, 3).reshape(x.shape[0], 1, -1)
        return _target_verify_linear(self.o_proj, output * mx.sigmoid(gate))

    def _fused_rows(
        self,
        x: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
        target_verify: bool,
    ) -> int:
        """Rows of a call the generic path below runs as ``_fused_forward``
        reproduces it -- one decode row (dense or ``_masked_decode``), or a
        row-exact verify window whose indexer selects every block; 0 otherwise."""

        causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        if not (
            causal_mask
            and x.ndim == 3
            and x.shape[0] == 1
            and x.dtype in (mx.bfloat16, mx.float16)
            and type(cache) is QSAKVCache
            and isinstance(cache.offset, int)
            and position_embeddings is None
        ):
            return 0
        rows = x.shape[1]
        if target_verify:
            if not (2 <= rows <= attn_fused.MAX_ROWS and _row_exact_verify_armed()):
                return 0
        elif rows != 1:
            return 0
        if position_ids is not None and tuple(position_ids.shape) not in (
            (1, rows),
            (3, 1, rows),
        ):
            return 0
        indexer = self.indexer
        past = cache.offset
        # The indexer returns no mask while its blocks fit the budget; past it
        # only a decode row gets here (_masked_decode).
        dense = (cache._index_offset + rows) // indexer.compress_ratio <= indexer.block_topk
        if not (dense or rows == 1):
            return 0
        if (
            not self._dense_sdpa_gate_ready(x, position_ids)
            or dense
            and attn_fused.row_plan(past + 1, past + rows) is None
            or not self._fused_projections_ready(x, position_ids)
        ):
            return 0
        return rows

    def _prep_ready(self, x: mx.array, pos_ndim: int) -> bool:
        """Whether ``attn_fused.prep_qk`` computes these q/k norms and MRoPE."""
        rotary = self.rotary_emb
        return (
            rotary.position_selector is not None
            and rotary.pairing == "half_split"
            and self.q_norm.group_size is None
            and self.k_norm.group_size is None
            and self.q_norm.eps == self.k_norm.eps
            and attn_fused.prep_ready(
                x.dtype,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                rotary.dim,
                pos_ndim,
            )
        )

    def _prepare_projected_qkv(
        self,
        q_proj_output,
        keys,
        values,
        cache,
        position_ids,
        position_embeddings,
        mask,
    ):
        """``Qwen3_5Attention._prepare_projected_qkv`` with the q/k norms and
        MRoPE of a batch-one call in one ``attn_fused.prep_qk`` launch (same
        bits); other calls take the base."""
        batch, length, _ = q_proj_output.shape
        offset = getattr(cache, "offset", None)
        rope_positions = position_ids
        if rope_positions is None and isinstance(offset, int):
            # The base's positions for an integer cache offset.
            rope_positions = mx.tile(
                mx.expand_dims(mx.arange(offset, offset + length), axis=0), (3, 1, 1)
            )
        if not (
            batch == 1
            and position_embeddings is None
            and isinstance(offset, int)
            and rope_positions is not None
            and self._prep_ready(q_proj_output, rope_positions.ndim)
        ):
            return super()._prepare_projected_qkv(
                q_proj_output,
                keys,
                values,
                cache,
                position_ids,
                position_embeddings,
                mask,
            )
        _, gate = mx.split(
            q_proj_output.reshape(batch, length, self.num_attention_heads, -1),
            2,
            axis=-1,
        )
        gate = gate.reshape(batch, length, -1)
        values = values.reshape(batch, length, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )
        queries, keys = self._prep_qk(
            q_proj_output.reshape(length, -1), keys.reshape(length, -1), rope_positions
        )
        if isinstance(mask, mx.array):
            # The base trims an array mask to the keys this call sees.
            if hasattr(cache, "_idx") and hasattr(cache, "left_padding"):
                kv_seq_len = int(cache._idx) + length
            else:
                kv_seq_len = length + offset + 1
            mask = mask[..., :kv_seq_len]
        keys, values = cache.update_and_fetch(keys, values)
        return queries, keys, values, gate, mask

    def _prep_qk(self, q_out: mx.array, k_out: mx.array, rope_positions: mx.array):
        """``attn_fused.prep_qk`` of projected rows [R, ...]: (queries, keys)."""
        rotary = self.rotary_emb
        return attn_fused.prep_qk(
            q_out,
            k_out,
            self.q_norm._scale(),
            self.k_norm._scale(),
            self.q_norm.eps,
            rope_positions,
            rotary.inv_freq,
            rotary.position_selector,
            heads=self.num_attention_heads,
            kv_heads=self.num_key_value_heads,
            rotary_dim=rotary.dim,
            rope_scale=rotary.attention_scaling,
        )

    def _dense_sdpa_gate_ready(self, x: mx.array, position_ids: Optional[mx.array]) -> bool:
        rotary = self.rotary_emb
        return attn_fused.ready(
            x.dtype,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            rotary.dim,
            3 if position_ids is None else position_ids.ndim,
        )

    def _fused_projections_ready(self, x: mx.array, position_ids: Optional[mx.array]) -> bool:
        """Whether ``_fused_prologue`` runs these rows: the grouped projection
        launch takes the four projections and ``prep_qk`` this layout."""
        projs = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        if not (
            position_ids is None
            or tuple(position_ids.shape) in ((1, x.shape[1]), (3, 1, x.shape[1]))
        ):
            return False
        if not self._prep_ready(x, 3 if position_ids is None else position_ids.ndim):
            return False
        if all(isinstance(proj, TrellisLinear) for proj in projs):
            return True
        if all(isinstance(proj, nn.QuantizedLinear) for proj in projs):
            return (
                row_exact_qmv._group_plan(
                    projs,
                    x,
                    x.shape[0] * x.shape[1],
                    _fused_tile(x.shape[0] * x.shape[1]),
                )
                is not None
            )
        k = int(x.shape[-1])
        return (
            x.dtype in (mx.bfloat16, mx.float16)
            and k >= 128
            and k % 128 == 0
            and mx.default_device() == mx.gpu
            and all(
                type(proj) is nn.Linear
                and proj.weight.dtype == x.dtype
                and "bias" not in proj
                and 4 <= int(proj.weight.shape[0])
                and k < 16 * int(proj.weight.shape[0])
                for proj in projs
            )
        )

    def _fused_prologue(self, x: mx.array, past: int, position_ids: Optional[mx.array]):
        """The four projections in one launch, then the q/k norms and MRoPE in
        one: ``(q_out [R, heads * 2 * D], index_out, v_out, queries, keys,
        index_positions)``, each value as the MLX ops compute it."""
        rows = x.shape[1]
        indexer = self.indexer
        projs = (self.q_proj, self.k_proj, self.v_proj, indexer.index_qk_proj)
        if isinstance(self.q_proj, TrellisLinear):
            q_out, k_out, v_out, index_out = (proj(x) for proj in projs)
        elif isinstance(self.q_proj, nn.QuantizedLinear):
            q_out, k_out, v_out, index_out = row_exact_qmv.quantized_linears_tiled(
                projs,
                x,
                *_fused_tile(rows),
            )
        else:
            weights, splits = stacked_weights(projs, "_omlx_fused_dense_qkv_index")
            projected = row_exact_gemv.linear(weights, x) if rows > 1 else None
            if projected is None:
                projected = mx.matmul(x, weights.swapaxes(-1, -2))
            q_out, k_out, v_out, index_out = mx.split(projected, splits, axis=-1)
        if position_ids is None:
            # What the indexer and _prepare_projected_qkv build.
            index_positions = indexer._default_position_ids(1, past, rows)
            rope_positions = mx.tile(
                mx.expand_dims(mx.arange(past, past + rows), axis=0), (3, 1, 1)
            )
        else:
            index_positions = rope_positions = position_ids
        q_out = q_out.reshape(rows, -1)
        queries, keys = self._prep_qk(q_out, k_out.reshape(rows, -1), rope_positions)
        return q_out, index_out, v_out, queries, keys, index_positions

    def _fused_output(self, output: mx.array, rows: int) -> mx.array:
        """``o_proj`` of the gated rows in one launch (each row's one-row bits)."""
        base = lora_base(self.o_proj)
        if isinstance(base, nn.QuantizedLinear):
            projected = row_exact_qmv.quantized_linears_tiled(
                (base,), output, *_fused_tile(rows)
            )
            if projected is not None:
                return lora_add(self.o_proj, output, projected[0])
        return self.o_proj(output) if rows == 1 else _VERIFIER._linear(self.o_proj, output)

    def _fused_forward(
        self,
        x: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array],
    ) -> mx.array:
        """The generic path's result for ``_fused_rows``' calls in five
        launches (the four projections; q/k norms and MRoPE; SDPA with the
        gate in two; o_proj) plus the four cache appends and the gate's
        sigmoid; a masked decode row keeps the indexer's selection and the
        selected-keys SDPA. Every value takes the float operations of the MLX
        ops it replaces, in their order."""

        rows = x.shape[1]
        indexer = self.indexer
        past = cache.offset
        dense = (cache._index_offset + rows) // indexer.compress_ratio <= indexer.block_topk
        q_out, index_out, v_out, queries, keys, index_positions = self._fused_prologue(
            x, past, position_ids
        )
        if dense:
            # indexer.from_projected's append; it then selects every block.
            index_out = index_out.reshape(
                1, rows, indexer.n_heads + indexer.kv_heads, indexer.head_dim
            )
            cache.update_indexer(index_out[:, :, indexer.n_heads :].squeeze(2), index_positions)
            qsa_mask = None
        else:
            qsa_mask = indexer.from_projected(index_out, cache, index_positions)
        values = v_out.reshape(1, rows, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        keys, values = cache.update_and_fetch(keys, values)
        # MLX's own sigmoid of each head's gate half.
        gate = mx.sigmoid(q_out.reshape(rows, self.num_attention_heads, 2, -1)[:, :, 1])
        if qsa_mask is None:
            output = attn_fused.dense_sdpa_gate(
                queries,
                keys,
                values,
                gate,
                self.scale,
                attn_fused.row_plan(past + 1, past + rows),
            )
        else:
            output = masked_decode_sdpa(queries, keys, values, qsa_mask, self.scale)
            if output is None:
                output = q35_language.scaled_dot_product_attention(
                    queries, keys, values, cache=cache, scale=self.scale, mask=qsa_mask
                )
            output = output.transpose(0, 2, 1, 3).reshape(1, rows, -1) * gate.reshape(
                1, rows, -1
            )
        return self._fused_output(output.reshape(1, rows, -1), rows)

    def _masked_decode(
        self,
        x: mx.array,
        mask: mx.array,
        cache: QSAKVCache,
        position_ids: Optional[mx.array],
    ) -> mx.array:
        """``Qwen3_5Attention.__call__`` for one QSA-masked decode row, with an
        SDPA that visits only the selected keys (same bits as MLX's)."""

        batch, length, _ = x.shape
        queries, keys, values, gate, mask = self._prepare_projected_qkv(
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
            cache,
            position_ids,
            None,
            mask,
        )
        output = masked_decode_sdpa(queries, keys, values, mask, self.scale)
        if output is None:
            output = q35_language.scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=self.scale, mask=mask
            )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output * mx.sigmoid(gate))

    def _quantized_fused_masked_attention(
        self,
        x: mx.array,
        *,
        mask: mx.array | None,
        cache: QSAQuantizedKVCache,
        position_ids: mx.array | None,
        position_embeddings: tuple[mx.array, mx.array] | None,
    ) -> mx.array:
        batch, length, _ = x.shape
        q_proj_output, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries, keys, values, gate, mask = self._prepare_projected_qkv(
            q_proj_output,
            keys,
            values,
            cache,
            position_ids,
            position_embeddings,
            mask,
        )
        dense_keys = mx.dequantize(
            *(mx.contiguous(p) for p in keys),
            group_size=cache.group_size,
            bits=cache.bits,
            dtype=queries.dtype,
        )
        dense_values = mx.dequantize(
            *(mx.contiguous(p) for p in values),
            group_size=cache.group_size,
            bits=cache.bits,
            dtype=queries.dtype,
        )
        output = mx.fast.scaled_dot_product_attention(
            queries, dense_keys, dense_values, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output * mx.sigmoid(gate))


class Qwen4ExpGatedResidual(nn.Module):
    def __init__(self, config: TextConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hc_lowrank = config.hc_lowrank
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.input_mix_weight_down = nn.Linear(
            hc_hidden_size, config.hc_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            config.hc_lowrank, hc_hidden_size, bias=False
        )
        if use_combine:
            self.block_inject_weight = nn.Linear(
                hc_hidden_size, self.hc_count, bias=False
            )

    def __call__(
        self, hyper_input: mx.array, target_verify: bool = False, write=None
    ):
        # ``write`` is a pending (branch, gate) residual write onto hyper_input.
        # The written residual comes back as the passthrough; the mixer (no
        # block_inject_weight) then returns (mixed, written).
        if write is not None:
            fused = None
            if hc_fused.write_enabled() and hc_fused.compatible(self, hyper_input):
                fused = hc_fused.fused_forward(self, hyper_input, write)
            elif not target_verify and hc_fused.prefill_compatible(self, hyper_input):
                fused = hc_fused.prefill_forward(self, hyper_input, write)
            elif (
                target_verify
                and is_verify_armed()
                and hc_fused.write_enabled()
                and hc_fused.prefill_compatible(self, hyper_input)
            ):
                fused = hc_fused.verify_forward(self, hyper_input, write)
            elif hc_fused.write_enabled() and hc_fused.dense_compatible(
                self, hyper_input
            ):
                fused = hc_fused.dense_forward(
                    self, hyper_input, write, target_verify=target_verify
                )
            if fused is not None:
                return fused
            hyper_input = _hc_write(hyper_input, *write)
            out = self(hyper_input, target_verify=target_verify)
            return out if "block_inject_weight" in self else (out, hyper_input)
        if hc_fused.compatible(self, hyper_input):
            fused = hc_fused.fused_forward(self, hyper_input)
            if fused is not None:
                return fused
        if not target_verify and hc_fused.prefill_compatible(self, hyper_input):
            fused = hc_fused.prefill_forward(self, hyper_input)
            if fused is not None:
                return fused
        if (
            target_verify
            and is_verify_armed()
            and hc_fused.prefill_compatible(self, hyper_input)
        ):
            fused = hc_fused.verify_forward(self, hyper_input)
            if fused is not None:
                return fused
        if hc_fused.dense_compatible(self, hyper_input):
            fused = hc_fused.dense_forward(
                self, hyper_input, target_verify=target_verify
            )
            if fused is not None:
                return fused
        compiled_forward = getattr(self, "_compiled_forward", None)
        if (
            compiled_forward is not None
            and not target_verify
            and hyper_input.ndim == 3
            and hyper_input.shape[:2] == (1, 1)
            and hyper_input.dtype == self.hc_norm.weight.dtype
            and not get_mtp_runtime().enabled
        ):
            return compiled_forward(hyper_input)
        return self._forward(hyper_input, target_verify=target_verify)

    def _forward(self, hyper_input: mx.array, target_verify: bool = False):
        normed = self.hc_norm(hyper_input)
        hybrid = None
        if (
            getattr(self, "_omlx_exact_hybrid_projection", False)
            and not target_verify
            and hyper_input.shape == (1, 1, self.hc_count * self.hidden_size)
            and hyper_input.dtype == self.hc_norm.weight.dtype
            and not get_mtp_runtime().enabled
        ):
            from .hc_projection import hybrid_projection

            hybrid = hybrid_projection(
                normed,
                self.input_mix_weight_down,
                self.block_inject_weight,
            )
        input_inject_weight = getattr(self, "input_inject_weight", None)
        if hybrid is not None:
            mix = hybrid[..., : self.hc_lowrank]
            block_injection = hybrid[
                ..., self.hc_lowrank : self.hc_lowrank + self.hc_count
            ]
        elif input_inject_weight is None:
            mix = (
                _target_verify_linear(self.input_mix_weight_down, normed)
                if target_verify
                else self.input_mix_weight_down(normed)
            )
            block_injection = (
                (
                    _target_verify_linear(self.block_inject_weight, normed)
                    if target_verify
                    else self.block_inject_weight(normed)
                )
                if "block_inject_weight" in self
                else None
            )
        else:
            combined = (
                _target_verify_linear(input_inject_weight, normed)
                if target_verify
                else input_inject_weight(normed)
            )
            indices = _HYPER_SPLIT_INDICES.get((self.hc_lowrank, self.hc_count))
            if indices is None:
                indices = (
                    mx.arange(self.hc_lowrank, dtype=mx.int32),
                    mx.arange(
                        self.hc_lowrank,
                        self.hc_lowrank + self.hc_count,
                        dtype=mx.int32,
                    ),
                )
                _HYPER_SPLIT_INDICES[(self.hc_lowrank, self.hc_count)] = indices
            mix = mx.take(combined, indices[0], axis=-1)
            block_injection = mx.take(combined, indices[1], axis=-1)

        mix = nn.silu(mix / self.hc_count)
        mix = mx.sigmoid(
            (
                _target_verify_linear(self.input_mix_weight_up, mix)
                if target_verify
                else self.input_mix_weight_up(mix)
            )
        )
        mix = mix.reshape(*mix.shape[:-1], self.hc_count, self.hidden_size)
        streams = normed.reshape(*normed.shape[:-1], self.hc_count, self.hidden_size)
        mixed_input = mx.mean(mix * streams, axis=-2)
        if block_injection is None:
            return mixed_input
        injection_weights = 2 * mx.sigmoid(
            block_injection / self.hc_count
        )
        return mixed_input, hyper_input, injection_weights


def _matching_projection_tensor(left: nn.Module, right: nn.Module, name: str) -> bool:
    left_has = hasattr(left, name)
    right_has = hasattr(right, name)
    if left_has != right_has:
        return False
    if not left_has:
        return True

    left_value = getattr(left, name)
    right_value = getattr(right, name)
    if left_value is None or right_value is None:
        return left_value is None and right_value is None
    return (
        isinstance(left_value, mx.array)
        and isinstance(right_value, mx.array)
        and left_value.ndim > 0
        and left_value.ndim == right_value.ndim
        and left_value.shape[1:] == right_value.shape[1:]
        and left_value.dtype == right_value.dtype
    )


def _can_fuse_hyper_connection(module: Qwen4ExpGatedResidual) -> bool:
    """Fail closed unless both projections have identical MLX semantics."""
    if type(module) is not Qwen4ExpGatedResidual:
        return False
    if (
        hasattr(module, "input_inject_weight")
        or hasattr(module, "_compiled_forward")
        or getattr(module, "_omlx_exact_hybrid_projection", False)
    ):
        return False

    down = getattr(module, "input_mix_weight_down", None)
    injection = getattr(module, "block_inject_weight", None)
    if down is None or injection is None or type(down) is not type(injection):
        return False
    if type(down) not in (nn.Linear, nn.QuantizedLinear):
        return False
    if not _matching_projection_tensor(down, injection, "weight"):
        return False
    if (
        down.weight.shape[0] != module.hc_lowrank
        or injection.weight.shape[0] != module.hc_count
    ):
        return False
    for attribute in ("group_size", "bits", "mode"):
        if getattr(down, attribute, None) != getattr(injection, attribute, None):
            return False
    return all(
        _matching_projection_tensor(down, injection, name)
        for name in ("scales", "biases", "bias")
    )


def _can_prepare_exact_hybrid(module: Qwen4ExpGatedResidual) -> bool:
    if module.hc_count != 4:
        return False
    from .hc_projection import compatible_projections

    return compatible_projections(
        module.input_mix_weight_down,
        module.block_inject_weight,
    )


def _unique_hyper_connections(model: nn.Module):
    modules = [model]
    modules.extend(module for _, module in model.named_modules() if module is not model)
    seen = set()
    for module in modules:
        if id(module) in seen:
            continue
        seen.add(id(module))
        if type(module) is Qwen4ExpGatedResidual:
            yield module


def fuse_hyper_connection_projections(model: nn.Module) -> int:
    """Prepare the lossless one-dispatch Qwen4 decode projection.

    The tempting 324-row concatenation was rejected because MLX changes its
    QMV traversal at that width and can change raw BF16 outputs.  The raw
    320-row low-rank and four-row injection banks deliberately remain separate
    so every fallback retains the checkpoint's canonical two projections.
    """
    targets = [
        module
        for module in _unique_hyper_connections(model)
        if _can_fuse_hyper_connection(module)
        and _can_prepare_exact_hybrid(module)
    ]
    for module in targets:
        module._omlx_exact_hybrid_projection = True
    return len(targets)


def compile_hyper_connections(model: nn.Module) -> int:
    """Compile each hyper-connection's strict single-token decode path once."""
    compiled = 0
    for module in _unique_hyper_connections(model):
        if hasattr(module, "_compiled_forward"):
            continue
        module._compiled_forward = mx.compile(module._forward)
        compiled += 1
    return compiled


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
):
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return mx.array(multipliers, dtype=mx.int64)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


# Prefetch unseen pages concurrently to overlap SSD reads; keep mmap as the
# data path. Remembering pages avoids repeating thread-pool work on warm reads.
# os.pread releases the GIL and does not change the shared file position.
_PLE_OWNER_PID = os.getpid()
# Serialize descriptor publication/cleanup across fork, not row reads. These
# module callbacks retain no readers; child cleanup never takes inherited locks.
_PLE_RESOURCE_LOCK = RLock()


def _ple_before_fork():
    _PLE_RESOURCE_LOCK.acquire()


def _ple_after_fork_parent():
    _PLE_RESOURCE_LOCK.release()


def _ple_after_fork_child():
    global _PLE_RESOURCE_LOCK
    _PLE_RESOURCE_LOCK = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_ple_before_fork,
        after_in_parent=_ple_after_fork_parent,
        after_in_child=_ple_after_fork_child,
    )


def _ple_require_owner(owner_pid=None):
    if os.getpid() != _PLE_OWNER_PID or (
        owner_pid is not None and os.getpid() != owner_pid
    ):
        raise RuntimeError(
            "SSD-backed Qwen4 PLE cannot be used after fork; "
            "start a fresh process (spawn) and load the model there"
        )


_PLE_IO_WORKERS = 48
_PLE_IO_POOL = ThreadPoolExecutor(
    max_workers=_PLE_IO_WORKERS, thread_name_prefix="ple-io"
)
_PLE_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
# Gathers of more rows read their missing pages on the I/O pool first; smaller
# ones (a decode token's rows in each shard) are advised to the kernel instead.
_PLE_POOL_PREFETCH_ROWS = 8
# Gathers of at most this many rows (decode and verify steps) copy each
# tensor family's rows in one vectorized read.
_PLE_SMALL_GATHER_ROWS = 256
# Slow gathers may indicate page eviction. Allow normal gather overhead and
# rate-limit retries; elapsed time is a heuristic, not a residency check.
_PLE_REARM_FLOOR_SECONDS = 0.0005
_PLE_REARM_PER_ROW_SECONDS = 2e-6
_PLE_REARM_MIN_INTERVAL_SECONDS = 60.0
_PLE_ROW_BATCH_ROWS = 256
_PLE_ROW_BATCH_MAX_GAP = 65536
_PLE_ROW_READ_RETRY_SECONDS = 60.0
_PLE_MINCORE = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
)(("mincore", ctypes.CDLL(None)))


def _ple_plan_row_runs(fd, rows, base_offset, row_bytes):
    unique, inverse = np.unique(rows, return_inverse=True)
    index = np.arange(unique.size)
    first = np.ones(unique.size, dtype=bool)
    if unique.size > 1:
        first[1:] = (np.diff(unique) - 1) * row_bytes > _PLE_ROW_BATCH_MAX_GAP
    run = np.maximum.accumulate(np.where(first, index, 0))
    first |= (index - run) % _PLE_ROW_BATCH_ROWS == 0
    run = np.maximum.accumulate(np.where(first, index, 0))
    inner = ((unique - unique[run]) * row_bytes).tolist()
    starts = np.flatnonzero(first)
    stops = np.append(starts[1:], unique.size)
    packed = np.empty((unique.size, row_bytes), dtype=np.uint8)
    target = memoryview(packed).cast("B")
    runs = [
        (fd, low, high, offset, length, row_bytes, inner, target)
        for low, high, offset, length in zip(
            starts.tolist(),
            stops.tolist(),
            (base_offset + unique[starts].astype(np.int64) * row_bytes).tolist(),
            ((unique[stops - 1] - unique[starts] + 1) * row_bytes).tolist(),
        )
    ]
    return runs, packed, inverse


def _ple_run_row_reads(group) -> None:
    for fd, low, high, offset, length, row_bytes, inner, target in group:
        data = os.pread(fd, length, offset)
        if len(data) < length:
            parts = [data]
            got = len(data)
            while got < length:
                more = os.pread(fd, length - got, offset + got)
                if not more:
                    raise ValueError("Truncated Qwen4 PLE rows")
                parts.append(more)
                got += len(more)
            data = b"".join(parts)
        if length == (high - low) * row_bytes:
            target[low * row_bytes : high * row_bytes] = data
            continue
        view = memoryview(data)
        for row in range(low, high):
            start = inner[row]
            target[row * row_bytes : (row + 1) * row_bytes] = view[
                start : start + row_bytes
            ]


class _SafeTensorMMap:
    """Read selected dense or affine-packed rows without resident weights."""

    def __init__(self, path: Path):
        _ple_require_owner()
        self._owner_pid = os.getpid()
        self._resource_lock = Lock()
        self.path = path
        self._file = None
        self._mapping = None
        self._row_reads_until: dict[str, float] = {}
        with _PLE_RESOURCE_LOCK:
            try:
                # FileIO has no buffered-reader mutex inherited from another thread.
                self._file = path.open("rb", buffering=0)
                header_size = struct.unpack("<Q", self._file.read(8))[0]
                self._header = json.loads(self._file.read(header_size))
                self._data_start = 8 + header_size
                self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
                self._seen_pages = bytearray(
                    1 + (max(path.stat().st_size, 1) - 1) // _PLE_PAGE_SIZE
                )
                self._last_rearm = 0.0
                self._rearm_count = 0
                try:
                    self._mapping.madvise(mmap.MADV_RANDOM)
                except (AttributeError, OSError):
                    pass
            except BaseException:
                self._close_resources()
                raise
        register_ple_resource(self)

    def _require_owner(self):
        _ple_require_owner(self._owner_pid)

    def tensor_shape(self, key: str) -> tuple[int, ...]:
        self._require_owner()
        return tuple(self._header[key]["shape"])

    def tensor_dtype(self, key: str) -> str:
        self._require_owner()
        return str(self._header[key]["dtype"])

    def rows_np(self, key: str, rows) -> tuple[np.ndarray, str]:
        """Copy the requested rows out of the mapping; returns the raw array and the safetensors dtype."""
        self._require_owner()
        with self._resource_lock:
            if self._mapping is None or self._file is None:
                raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
            return self._rows_np_owned(key, rows)

    def _tensor_layout(self, key: str):
        entry = self._header[key]
        shape = tuple(entry["shape"])
        start, end = entry["data_offsets"]
        dtype = entry["dtype"]
        dtype_info = {
            "BF16": (np.dtype("<u2"), 2),
            "F16": (np.dtype("<f2"), 2),
            "F32": (np.dtype("<f4"), 4),
            "U32": (np.dtype("<u4"), 4),
            "U8": (np.dtype("u1"), 1),
            "F8_E4M3": (np.dtype("u1"), 1),
        }.get(dtype)
        if dtype_info is None:
            raise TypeError(f"SSD-backed Qwen4 PLE does not support {dtype}")
        np_dtype, item_size = dtype_info
        if len(shape) != 2 or end - start != math.prod(shape) * item_size:
            raise ValueError(f"Invalid sparse PLE tensor layout for {key}")
        return shape, dtype, np_dtype, self._data_start + start, shape[1] * item_size

    def _unseen_rows(self, row_indices, base_offset: int, row_bytes: int):
        seen = np.frombuffer(self._seen_pages, dtype=np.uint8)
        offsets = base_offset + row_indices.astype(np.int64, copy=False) * row_bytes
        first = offsets // _PLE_PAGE_SIZE
        last = (offsets + row_bytes - 1) // _PLE_PAGE_SIZE
        cold = (seen[first] == 0) | (seen[last] == 0)
        if not cold.any():
            return np.empty(0, dtype=np.int64), cold
        pages = np.unique(np.concatenate((first[cold], last[cold])))
        return pages[seen[pages] == 0], cold

    def _warm_evicted(
        self, key: str, rows, base_offset: int, row_bytes: int, address: int
    ) -> bool:
        now = time.monotonic()
        if now < self._row_reads_until.get(key, 0.0):
            return True
        state = ctypes.c_ubyte()
        for row in (int(rows[0]), int(rows[-1])):
            first = base_offset + row * row_bytes
            last = first + row_bytes - 1
            for page in {first // _PLE_PAGE_SIZE, last // _PLE_PAGE_SIZE}:
                page_address = address + page * _PLE_PAGE_SIZE
                status = _PLE_MINCORE(page_address, _PLE_PAGE_SIZE, ctypes.byref(state))
                if status or not state.value & 1:
                    self._row_reads_until[key] = now + _PLE_ROW_READ_RETRY_SECONDS
                    return True
        return False

    def _rows_np_owned(self, key, rows):
        shape, dtype, np_dtype, base_offset, row_bytes = self._tensor_layout(key)
        row_indices = np.asarray(rows, dtype=np.intp)
        if row_indices.size == 0:
            return np.empty((0, shape[1]), dtype=np_dtype), dtype
        gather_start = None
        if row_indices.size > _PLE_POOL_PREFETCH_ROWS:
            fully_seen = self._prefetch_missing_pages(
                row_indices,
                base_offset,
                row_bytes,
            )
            gather_start = time.perf_counter() if fully_seen else None
        view = np.ndarray(
            shape,
            dtype=np_dtype,
            buffer=self._mapping,
            offset=base_offset,
        )
        # Integer-array indexing already copies the selected rows out of mmap.
        copied = view[row_indices]
        if gather_start is not None:
            self._rearm_if_slow(time.perf_counter() - gather_start, row_indices.size)
        return copied, dtype

    @staticmethod
    def to_mx(copied: np.ndarray, dtype: str) -> mx.array:
        if dtype == "BF16":
            values = (copied.astype(np.uint32) << np.uint32(16)).view(np.float32)
            return mx.array(values).astype(mx.bfloat16)
        if dtype == "F8_E4M3":
            return mx.from_fp8(mx.array(copied), dtype=mx.bfloat16)
        return mx.array(copied)

    def rows(self, key: str, rows: list[int]) -> mx.array:
        return self.to_mx(*self.rows_np(key, rows))

    def advise_rows(self, key: str, rows: np.ndarray) -> None:
        """Ask the kernel to start reading these rows' pages now.

        Copying the rows faults their missing pages in one at a time. Advised
        first, the kernel reads all of them concurrently; resident pages cost
        one system call.
        """
        self._require_owner()
        with self._resource_lock:
            if self._mapping is None or self._file is None:
                raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
            entry = self._header[key]
            start, end = entry["data_offsets"]
            row_bytes = (end - start) // entry["shape"][0]
            offsets = self._data_start + start + np.asarray(rows, np.int64) * row_bytes
            pages = offsets // _PLE_PAGE_SIZE * _PLE_PAGE_SIZE
            for page, row_end in zip(pages.tolist(), (offsets + row_bytes).tolist()):
                self._mapping.madvise(mmap.MADV_WILLNEED, page, row_end - page)

    def _prefetch_missing_pages(self, row_indices, base_offset, row_bytes) -> bool:
        """Prefetch unmarked pages; return whether all were already marked."""
        self._require_owner()
        offsets = base_offset + row_indices * row_bytes
        needed_pages = np.unique(
            np.concatenate(
                (offsets // _PLE_PAGE_SIZE, (offsets + row_bytes - 1) // _PLE_PAGE_SIZE)
            )
        )
        seen = np.frombuffer(self._seen_pages, dtype=np.uint8)
        fresh = needed_pages[seen[needed_pages] == 0]
        if fresh.size == 0:
            return True
        fd = self._file.fileno()

        def touch(pages) -> None:
            for page in pages:
                offset = int(page) * _PLE_PAGE_SIZE
                remaining = _PLE_PAGE_SIZE
                while remaining > 0:
                    chunk = os.pread(
                        fd, remaining, offset + (_PLE_PAGE_SIZE - remaining)
                    )
                    if not chunk:
                        break
                    remaining -= len(chunk)

        # #3602 (Matt Barnson) uses submit/wait to drain failed page batches.
        # Also drain partial submission here before releasing the reader mutex;
        # otherwise close could recycle an FD still used by another page read.
        futures = []
        try:
            # Preserve page-read parallelism without one Future per page.
            task_count = min(fresh.size, _PLE_IO_WORKERS)
            for index in range(task_count):
                futures.append(_PLE_IO_POOL.submit(touch, fresh[index::task_count]))
            for future in futures:
                future.result()
        finally:
            wait(futures)
        seen[fresh] = 1
        return False

    def _rearm_if_slow(self, elapsed: float, row_count: int) -> None:
        """Allow another prefetch after a slow gather, at most once per interval."""
        budget = _PLE_REARM_FLOOR_SECONDS + row_count * _PLE_REARM_PER_ROW_SECONDS
        if elapsed < budget:
            return
        now = time.monotonic()
        if now - self._last_rearm < _PLE_REARM_MIN_INTERVAL_SECONDS:
            return
        self._last_rearm = now
        self._seen_pages = bytearray(len(self._seen_pages))
        self._rearm_count += 1
        logger.info(
            "PLE: warm gather of %d rows took %.1f ms (memcpy budget %.1f ms); "
            "eviction suspected, re-armed seen-page bitmap for %s (#%d)",
            row_count,
            elapsed * 1e3,
            budget * 1e3,
            self.path.name,
            self._rearm_count,
        )

    def _close_resources(self):
        # Caller owns the module resource lock. On exported views leave the mmap
        # attached for a later retry, but release the file descriptor exactly once.
        try:
            if self._mapping is not None:
                self._mapping.close()
                self._mapping = None
        finally:
            if self._file is not None:
                self._file.close()
                self._file = None

    def close(self):
        if os.getpid() != self._owner_pid:
            with _PLE_RESOURCE_LOCK:
                self._close_resources()
            return
        with self._resource_lock:
            with _PLE_RESOURCE_LOCK:
                self._close_resources()


class DiskBackedShardedEmbedding(nn.Module):
    """The 128-way dense or oQ-affine PLE table, gathered from SSD mmap."""

    def __init__(
        self,
        model_path: str | Path,
        prefix: str,
        shard_sizes: tuple[int, ...],
        dims: int,
    ):
        _ple_require_owner()
        super().__init__()
        self._owner_pid = os.getpid()
        self.shard_sizes = shard_sizes
        offsets = [0]
        for size in self.shard_sizes:
            offsets.append(offsets[-1] + size)
        self.shard_offsets = tuple(offsets)
        self.dims = dims
        self.weight_scale = mx.ones((1,), dtype=mx.bfloat16)
        self._prefix = prefix
        self.rows_read = 0
        self.last_uploads = 0
        self.last_prefetch_hit = False
        self._pending: dict[bytes, tuple] = {}
        self._prefetch_lock = Lock()
        self._prefetch_closed = False
        self._prefetch_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ple-prefetch"
        )
        self.last_touched_shards: tuple[int, ...] = ()
        self._readers: dict[str, _SafeTensorMMap] = {}
        self._tensor_readers: dict[str, _SafeTensorMMap] = {}
        self._shard_specs: dict[
            int,
            tuple[str, str | None, str | None, int | None, int | None, str | None],
        ] = {}
        self._packed_reader = None
        self._packed_pending: dict[bytes, Any] = {}

        register_ple_resource(self, priority=1)
        model_path = Path(model_path)
        weight_map = _ple_weight_map(model_path)

        if self._try_init_packed_reader(model_path, prefix, weight_map):
            return

        def register_reader(key: str) -> _SafeTensorMMap:
            filename = weight_map[key]
            reader = self._readers.get(filename)
            if reader is None:
                reader = _SafeTensorMMap(model_path / filename)
                self._readers[filename] = reader
            self._tensor_readers[key] = reader
            return reader

        runtime_prefix = prefix
        if runtime_prefix.startswith("model.language_model."):
            runtime_prefix = (
                "language_model.model." + runtime_prefix[len("model.language_model.") :]
            )
        mlx_lm_prefix = prefix.replace("model.language_model.", "model.", 1)
        for shard_index, shard_size in enumerate(self.shard_sizes):
            bases = (
                f"{prefix}.shard_{shard_index}",
                f"{prefix}.shards.{shard_index}",
                f"{runtime_prefix}.shard_{shard_index}",
                f"{runtime_prefix}.shards.{shard_index}",
                f"{mlx_lm_prefix}.{shard_index}",
            )
            base = next(
                (
                    candidate
                    for candidate in bases
                    if f"{candidate}.weight" in weight_map
                ),
                None,
            )
            if base is None:
                raise KeyError(
                    f"SSD-backed PLE shard {shard_index} is absent; "
                    f"checked {', '.join(bases)}"
                )

            weight_key = f"{base}.weight"
            scales_key = f"{base}.scales"
            biases_key = f"{base}.biases"
            weight_reader = register_reader(weight_key)
            weight_shape = weight_reader.tensor_shape(weight_key)
            weight_dtype = weight_reader.tensor_dtype(weight_key)
            if len(weight_shape) != 2 or weight_shape[0] != shard_size:
                raise ValueError(f"Unexpected shape for {weight_key}: {weight_shape}")

            if scales_key not in weight_map and biases_key not in weight_map:
                if weight_shape[1] != dims:
                    raise ValueError(
                        f"Unexpected dense PLE width for {weight_key}: "
                        f"expected {dims}, got {weight_shape[1]}"
                    )
                if weight_dtype not in {"BF16", "F16", "F32", "F8_E4M3"}:
                    raise TypeError(
                        f"SSD-backed dense Qwen4 PLE does not support {weight_dtype}"
                    )
                self._shard_specs[shard_index] = (
                    weight_key,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                continue

            if scales_key in weight_map and biases_key not in weight_map:
                # nvfp4: E2M1 values packed in U32, E4M3 group-16 scales as U8.
                scales_reader = register_reader(scales_key)
                scales_shape = scales_reader.tensor_shape(scales_key)
                scales_dtype = scales_reader.tensor_dtype(scales_key)
                if (
                    weight_dtype != "U32"
                    or scales_dtype != "U8"
                    or weight_shape[1] * 8 != dims
                    or tuple(scales_shape) != (shard_size, dims // 16)
                ):
                    raise ValueError(
                        f"Unsupported nvfp4 PLE layout for {base}: weight "
                        f"{weight_dtype}{tuple(weight_shape)}, scales "
                        f"{scales_dtype}{tuple(scales_shape)}, dims={dims}"
                    )
                self._shard_specs[shard_index] = (
                    weight_key,
                    scales_key,
                    None,
                    4,
                    16,
                    "nvfp4",
                )
                continue

            if scales_key not in weight_map or biases_key not in weight_map:
                raise ValueError(
                    f"Incomplete affine PLE tensors for {base}: both scales and "
                    "biases are required"
                )
            if weight_dtype != "U32":
                raise TypeError(
                    f"Affine Qwen4 PLE weight must be U32, got {weight_dtype} "
                    f"for {weight_key}"
                )

            scales_reader = register_reader(scales_key)
            biases_reader = register_reader(biases_key)
            scales_shape = scales_reader.tensor_shape(scales_key)
            biases_shape = biases_reader.tensor_shape(biases_key)
            if scales_shape != biases_shape or len(scales_shape) != 2:
                raise ValueError(
                    f"Invalid affine PLE parameter shapes for {base}: "
                    f"scales={scales_shape}, biases={biases_shape}"
                )
            if scales_shape[0] != shard_size or scales_shape[1] <= 0:
                raise ValueError(
                    f"Unexpected affine PLE scale shape for {base}: {scales_shape}"
                )
            if dims % scales_shape[1] != 0:
                raise ValueError(
                    f"Cannot infer affine PLE group size for {base}: "
                    f"dims={dims}, scales={scales_shape}"
                )
            group_size = dims // scales_shape[1]
            packed_bits = weight_shape[1] * 32
            if packed_bits % dims != 0:
                raise ValueError(
                    f"Cannot infer affine PLE bits for {base}: "
                    f"dims={dims}, packed_shape={weight_shape}"
                )
            bits = packed_bits // dims
            if bits not in {2, 3, 4, 5, 6, 8} or group_size not in {32, 64, 128}:
                raise ValueError(
                    f"Unsupported affine PLE layout for {base}: "
                    f"bits={bits}, group_size={group_size}"
                )
            if dims % group_size or weight_shape[1] != dims * bits // 32:
                raise ValueError(
                    f"Inconsistent affine PLE layout for {base}: "
                    f"weight={weight_shape}, scales={scales_shape}, dims={dims}"
                )
            self._shard_specs[shard_index] = (
                weight_key,
                scales_key,
                biases_key,
                bits,
                group_size,
                "affine",
            )

    def _plan(self, host: np.ndarray):
        """Shards, local rows and tensor families for a chunk; None when the touched shards differ."""
        offsets = np.asarray(self.shard_offsets, dtype=np.int64)
        shard = np.searchsorted(offsets, host, side="right") - 1
        local = host - offsets[shard]
        touched = [int(index) for index in np.unique(shard)]
        specs = [self._shard_specs[index] for index in touched]
        bits, group_size, mode = specs[0][3:]
        if bits is None:
            families = [0]
        elif specs[0][2] is None:
            families = [0, 1]
        else:
            families = [0, 1, 2]
        dtypes = {
            family: self._tensor_readers[specs[0][family]].tensor_dtype(specs[0][family])
            for family in families
        }
        if any(spec[3:] != specs[0][3:] for spec in specs) or any(
            self._tensor_readers[spec[family]].tensor_dtype(spec[family]) != dtypes[family]
            for spec in specs
            for family in families
        ):
            return None
        return shard, local, touched, specs, families, dtypes, bits, group_size, mode

    def _row_table(self, family: int):
        """Per shard: reader, absolute byte offset of row 0, and row width, for one tensor family."""
        tables = self.__dict__.setdefault("_row_tables", {})
        table = tables.get(family)
        if table is None:
            readers, reader_ids, bases, widths = [], [], [], []
            for shard_index in range(len(self.shard_sizes)):
                key = self._shard_specs[shard_index][family]
                reader = self._tensor_readers[key]
                if reader not in readers:
                    readers.append(reader)
                entry = reader._header[key]
                start, end = entry["data_offsets"]
                reader_ids.append(readers.index(reader))
                bases.append(reader._data_start + start)
                widths.append((end - start) // entry["shape"][0])
            table = (
                readers,
                np.asarray(reader_ids, dtype=np.int64),
                np.asarray(bases, dtype=np.int64),
                np.asarray(widths, dtype=np.int64),
            )
            tables[family] = table
        return table

    def _assemble_small(self, host: np.ndarray, plan) -> dict[int, np.ndarray] | None:
        """``_assemble`` for a few rows: one byte gather per tensor family and
        file instead of one call per row. Every page the rows touch is advised
        before the copy, as ``_assemble`` advises a decode token's rows, so
        evicted pages are read together rather than faulted one by one."""
        shard, local, _, _, families, dtypes, _, _, _ = plan
        np_types = {
            "BF16": "<u2",
            "F16": "<f2",
            "F32": "<f4",
            "U32": "<u4",
            "U8": "u1",
            "F8_E4M3": "u1",
        }
        reads = []
        for family in families:
            readers, reader_ids, bases, widths = self._row_table(family)
            row_widths = widths[shard]
            width = int(row_widths[0])
            np_type = np_types.get(dtypes[family])
            if np_type is None or (row_widths != width).any() or width % np.dtype(np_type).itemsize:
                return None
            offsets = bases[shard] + local * width
            row_readers = reader_ids[shard]
            for reader_id in np.unique(row_readers):
                mask = row_readers == reader_id
                reads.append((family, readers[int(reader_id)], mask, offsets[mask], width))
        for _, reader, _, row_offsets, width in reads:
            with reader._resource_lock:
                if reader._mapping is None:
                    raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
                pages = np.unique(
                    np.concatenate(
                        (
                            row_offsets // _PLE_PAGE_SIZE,
                            (row_offsets + width - 1) // _PLE_PAGE_SIZE,
                        )
                    )
                )
                for page in pages.tolist():
                    reader._mapping.madvise(
                        mmap.MADV_WILLNEED, page * _PLE_PAGE_SIZE, _PLE_PAGE_SIZE
                    )
        buffers: dict[int, np.ndarray] = {}
        for family, reader, mask, row_offsets, width in reads:
            out = buffers.setdefault(family, np.empty((host.size, width), dtype=np.uint8))
            with reader._resource_lock:
                if reader._mapping is None:
                    raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
                mapped = np.frombuffer(reader._mapping, dtype=np.uint8)
                try:
                    out[mask] = mapped[
                        row_offsets[:, None] + np.arange(width, dtype=np.int64)
                    ]
                finally:
                    del mapped
        return {family: out.view(np_types[dtypes[family]]) for family, out in buffers.items()}

    def _assemble(self, host: np.ndarray, plan) -> dict[int, np.ndarray]:
        """Copy every family's rows into one host buffer in index order (runs off the main thread on prefetch)."""
        shard, local, touched, specs, families, _, _, _, _ = plan
        slices = []
        large_shards = 0
        for shard_index, spec in zip(touched, specs):
            positions = np.flatnonzero(shard == shard_index)
            rows = local[positions]
            if rows.size > _PLE_POOL_PREFETCH_ROWS:
                large_shards += 1
            slices.append((positions, rows, spec))
        # Advise every small slice before copying any: a decode token's missing
        # pages are then read together, and the copies wait for one drive
        # latency instead of one per row.
        for _, rows, spec in slices:
            if rows.size <= _PLE_POOL_PREFETCH_ROWS:
                for family in families:
                    key = spec[family]
                    self._tensor_readers[key].advise_rows(key, rows)
        if large_shards > 1:
            return self._assemble_batched(host, slices, families)
        buffers: dict[int, np.ndarray] = {}
        for positions, rows, spec in slices:
            for family in families:
                key = spec[family]
                copied, _ = self._tensor_readers[key].rows_np(key, rows)
                buffer = buffers.get(family)
                if buffer is None:
                    buffer = np.empty((host.size, copied.shape[1]), dtype=copied.dtype)
                    buffers[family] = buffer
                buffer[positions] = copied
        return buffers

    def _assemble_batched(
        self, host: np.ndarray, slices, families
    ) -> dict[int, np.ndarray]:
        readers = sorted(
            {
                self._tensor_readers[spec[family]]
                for _, _, spec in slices
                for family in families
            },
            key=id,
        )
        acquired = []
        try:
            for reader in readers:
                reader._resource_lock.acquire()
                acquired.append(reader)
            for reader in acquired:
                if reader._mapping is None or reader._file is None:
                    raise RuntimeError("SSD-backed Qwen4 PLE reader is closed")
            addresses = {
                reader: np.frombuffer(reader._mapping, np.uint8, count=1).ctypes.data
                for reader in acquired
            }
            buffers: dict[int, np.ndarray] = {}
            run_jobs = []
            pending_scatter = []
            pending_seen = []
            for positions, rows, spec in slices:
                for family in families:
                    key = spec[family]
                    reader = self._tensor_readers[key]
                    shape, _, np_dtype, base_offset, row_bytes = (
                        reader._tensor_layout(key)
                    )
                    buffer = buffers.get(family)
                    if buffer is None:
                        buffer = np.empty((host.size, shape[1]), dtype=np_dtype)
                        buffers[family] = buffer
                    if (
                        rows.size <= _PLE_POOL_PREFETCH_ROWS
                        or row_bytes > _PLE_PAGE_SIZE
                    ):
                        buffer[positions] = reader._rows_np_owned(key, rows)[0]
                        continue
                    fresh, cold = reader._unseen_rows(rows, base_offset, row_bytes)
                    if not cold.all() and reader._warm_evicted(
                        key, rows[~cold], base_offset, row_bytes, addresses[reader]
                    ):
                        cold[:] = True
                    view = np.ndarray(
                        shape,
                        dtype=np_dtype,
                        buffer=reader._mapping,
                        offset=base_offset,
                    )
                    if not cold.any():
                        gather_start = time.perf_counter()
                        buffer[positions] = view[rows]
                        elapsed = time.perf_counter() - gather_start
                        reader._rearm_if_slow(elapsed, rows.size)
                        continue
                    buffer[positions[~cold]] = view[rows[~cold]]
                    runs, packed, inverse = _ple_plan_row_runs(
                        reader._file.fileno(), rows[cold], base_offset, row_bytes
                    )
                    run_jobs.extend(runs)
                    pending_scatter.append(
                        (family, positions[cold], packed, inverse, np_dtype, shape[1])
                    )
                    pending_seen.append((reader, fresh))
            futures = []
            try:
                task_count = min(len(run_jobs), _PLE_IO_WORKERS)
                for index in range(task_count):
                    futures.append(
                        _PLE_IO_POOL.submit(
                            _ple_run_row_reads, run_jobs[index::task_count]
                        )
                    )
                for future in futures:
                    future.result()
            finally:
                wait(futures)
            for (
                family,
                dst_positions,
                packed,
                inverse,
                np_dtype,
                cols,
            ) in pending_scatter:
                buffers[family][dst_positions] = (
                    packed[inverse].view(np_dtype).reshape((-1, cols))
                )
            for reader, fresh in pending_seen:
                np.frombuffer(reader._seen_pages, dtype=np.uint8)[fresh] = 1
            return buffers
        finally:
            for reader in reversed(acquired):
                reader._resource_lock.release()

    def _require_owner(self):
        _ple_require_owner(self._owner_pid)

    def _host_indices(self, indices: mx.array) -> np.ndarray:
        self._require_owner()
        flat = indices.reshape(-1)
        mx.eval(flat)
        host = np.asarray(flat.astype(mx.int64)).reshape(-1)
        if host.size and (int(host.min()) < 0 or int(host.max()) >= self.shard_offsets[-1]):
            raise IndexError("embedding index is outside the sharded vocabulary")
        return host

    def _try_init_packed_reader(
        self,
        model_path: Path,
        prefix: str,
        weight_map: dict[str, str],
    ) -> bool:
        """Use F_NOCACHE 80B packed PLE reader when present and canary-verified."""
        if os.environ.get("OMLX_PLE_PACKED", "1") == "0":
            return False
        if self.dims != 128 or not self.shard_sizes:
            return False
        packed_path = model_path / "ple_packed_80b.bin"
        if not packed_path.is_file():
            return False
        total_rows = int(self.shard_offsets[-1])
        try:
            if packed_path.stat().st_size != total_rows * 80:
                return False
        except OSError:
            return False
        try:
            from omlx.custom_kernels import ple_staging
        except Exception:
            return False
        if not getattr(ple_staging, "AVAILABLE", False):
            return False

        # Verify 4 boundary rows directly via pread (no mmap!) before skipping safetensors mmaps.
        runtime_prefix = prefix
        if runtime_prefix.startswith("model.language_model."):
            runtime_prefix = (
                "language_model.model." + runtime_prefix[len("model.language_model.") :]
            )
        mlx_lm_prefix = prefix.replace("model.language_model.", "model.", 1)

        def shard_base(shard_index: int) -> str | None:
            for candidate in (
                f"{prefix}.shard_{shard_index}",
                f"{prefix}.shards.{shard_index}",
                f"{runtime_prefix}.shard_{shard_index}",
                f"{runtime_prefix}.shards.{shard_index}",
                f"{mlx_lm_prefix}.{shard_index}",
            ):
                if f"{candidate}.weight" in weight_map:
                    return candidate
            return None

        n_shards = len(self.shard_sizes)
        probes = [
            (0, 0),
            (0, self.shard_sizes[0] - 1),
            (n_shards // 2, self.shard_sizes[n_shards // 2] // 2),
            (n_shards - 1, self.shard_sizes[-1] - 1),
        ]
        sf_headers: dict[str, tuple[int, dict[str, Any]]] = {}
        sf_fds: dict[str, int] = {}
        fd_packed = -1
        try:
            fd_packed = os.open(str(packed_path), os.O_RDONLY)
            for sh_idx, local_row in probes:
                base = shard_base(sh_idx)
                if base is None:
                    return False
                parts = []
                for suffix, expected_rb, expected_dt in (
                    ("weight", 64, "U32"),
                    ("scales", 8, "BF16"),
                    ("biases", 8, "BF16"),
                ):
                    key = f"{base}.{suffix}"
                    sf_name = weight_map.get(key)
                    if sf_name is None:
                        return False
                    if sf_name not in sf_headers:
                        fd_sf = os.open(str(model_path / sf_name), os.O_RDONLY)
                        sf_fds[sf_name] = fd_sf
                        hlen = int.from_bytes(os.pread(fd_sf, 8, 0), "little")
                        hdr = json.loads(os.pread(fd_sf, hlen, 8))
                        sf_headers[sf_name] = (8 + hlen, hdr)
                    dstart, hdr = sf_headers[sf_name]
                    ent = hdr[key]
                    if ent.get("dtype") != expected_dt:
                        return False
                    s_off, e_off = ent["data_offsets"]
                    rb = (e_off - s_off) // ent["shape"][0]
                    if rb != expected_rb:
                        return False
                    parts.append(os.pread(sf_fds[sf_name], rb, dstart + s_off + local_row * rb))
                gid = self.shard_offsets[sh_idx] + local_row
                if os.pread(fd_packed, 80, gid * 80) != b"".join(parts):
                    logger.warning(
                        "Packed PLE canary mismatch at shard=%d row=%d; falling back to mmap",
                        sh_idx,
                        local_row,
                    )
                    return False
        except Exception as exc:  # noqa: BLE001
            logger.warning("Packed PLE canary failed (%s); falling back to mmap", exc)
            return False
        finally:
            if fd_packed >= 0:
                os.close(fd_packed)
            for fd_sf in sf_fds.values():
                os.close(fd_sf)

        cache_mb = int(os.environ.get("OMLX_PLE_CACHE_MB", "128"))
        threads = int(os.environ.get("OMLX_PLE_THREADS", "8"))
        self._packed_reader = ple_staging.Reader(
            str(packed_path), total_rows, cache_mb=cache_mb, num_threads=threads
        )
        st = self._packed_reader.stats()
        logger.info(
            "Qwen4 packed 80B F_NOCACHE PLE active: %s (%d rows, cache=%.1f MiB, threads=%d, 0 mmap)",
            packed_path.name,
            total_rows,
            st["cache_bytes"] / (1024 * 1024),
            threads,
        )
        return True

    def prefetch(self, indices: mx.array) -> None:
        """Assemble a chunk's rows on the prefetch worker; a later call with the same indices consumes them."""
        host = self._host_indices(indices)
        if host.size == 0:
            return
        with self._prefetch_lock:
            if self._prefetch_closed:
                return
            if self._packed_reader is not None:
                self._prefetch_packed_host_locked(host)
                return
            plan = self._plan(host)
            if plan is None:
                return
            key = host.tobytes()
            if key in self._pending:
                return
            # Keep two upcoming chunks; obsolete queued reads need not run.
            while len(self._pending) >= 2:
                _, future = self._pending.pop(next(iter(self._pending)))
                future.cancel()
            self._pending[key] = (
                plan,
                self._prefetch_executor.submit(self._assemble, host, plan),
            )

    def _prefetch_packed_host_locked(self, host: np.ndarray) -> None:
        host_c = np.ascontiguousarray(host, dtype=np.int64)
        key = host_c.tobytes()
        if key in self._packed_pending:
            return
        while len(self._packed_pending) >= 4:
            evicted = self._packed_pending.pop(next(iter(self._packed_pending)))
            evicted.cancel()
        self._packed_pending[key] = self._packed_reader.prefetch_async(host_c)

    def prefetch_host(self, host: np.ndarray) -> None:
        """Start an async packed F_NOCACHE gather from already-materialized host row ids."""
        if host.size == 0 or self._packed_reader is None:
            return
        with self._prefetch_lock:
            if self._prefetch_closed or self._packed_reader is None:
                return
            self._prefetch_packed_host_locked(host)

    def __call__(self, indices: mx.array) -> mx.array:
        self._require_owner()
        with self._prefetch_lock:
            if self._prefetch_closed:
                raise RuntimeError("SSD-backed Qwen4 PLE embedding is closed")
            return self._call_owned(indices)

    def gather_host(self, host: np.ndarray, shape: tuple[int, ...]) -> mx.array:
        """Rows for indices already on the host, in ``shape`` order.

        Unlike ``__call__`` this does not evaluate an index array on the
        device, so the forward does not wait here for the layers queued
        before the gather."""
        self._require_owner()
        if host.size and (host.min() < 0 or host.max() >= self.shard_offsets[-1]):
            raise IndexError("embedding index is outside the sharded vocabulary")
        with self._prefetch_lock:
            if self._prefetch_closed:
                raise RuntimeError("SSD-backed Qwen4 PLE embedding is closed")
            return self._gather_owned(host, tuple(shape), small=True)

    def _call_owned(self, indices):
        return self._gather_owned(self._host_indices(indices), indices.shape)

    def _gather_owned(self, host, shape, small=False):
        if host.size == 0:
            return mx.zeros((*shape, self.dims), dtype=self.weight_scale.dtype)
        if self._packed_reader is not None:
            host_c = np.ascontiguousarray(host, dtype=np.int64)
            out_shape = [*shape, self.dims]
            job = self._packed_pending.pop(host_c.tobytes(), None)
            if job is not None:
                values = self._packed_reader.consume(job, out_shape)
                self.last_prefetch_hit = True
            else:
                values = self._packed_reader.gather(host_c, out_shape)
                self.last_prefetch_hit = False
            self.rows_read = int(host_c.size)
            self.last_uploads = 1
            return values.astype(self.weight_scale.dtype) * self.weight_scale
        pending = self._pending.pop(host.tobytes(), None)
        if pending is not None:
            plan, buffers = pending[0], pending[1].result()
            self.last_prefetch_hit = True
        else:
            self.last_prefetch_hit = False
            plan = self._plan(host)
            if plan is None:
                return self._gather_per_shard([int(index) for index in host], shape)
            buffers = None
            if small and host.size <= _PLE_SMALL_GATHER_ROWS:
                buffers = self._assemble_small(host, plan)
            if buffers is None:
                buffers = self._assemble(host, plan)
        _, _, touched, _, families, dtypes, bits, group_size, mode = plan
        self.last_touched_shards = tuple(touched)
        self.rows_read = int(host.size)
        arrays = [_SafeTensorMMap.to_mx(buffers[family], dtypes[family]) for family in families]
        self.last_uploads = len(arrays)
        values = arrays[0]
        if bits is not None:
            values = mx.dequantize(
                values,
                arrays[1],
                arrays[2] if len(arrays) > 2 else None,
                group_size=group_size,
                bits=bits,
                mode=mode,
            )
        # Decode in the checkpoint's scale dtype. bf16 rows times an fp16
        # scale promote to fp32.
        values = values.astype(self.weight_scale.dtype) * self.weight_scale
        return values.reshape(*shape, self.dims)

    def _gather_per_shard(self, host_indices: list[int], shape) -> mx.array:
        """Fallback for tables whose touched shards differ in dtype or quantization."""
        self._require_owner()
        shard_indices = [
            bisect_right(self.shard_offsets, index) - 1 for index in host_indices
        ]
        touched = tuple(sorted(set(shard_indices)))
        self.last_touched_shards = touched
        self.rows_read = 0
        result = mx.zeros((len(host_indices), self.dims), dtype=self.weight_scale.dtype)
        for shard_index in touched:
            positions = [
                i
                for i, current_shard in enumerate(shard_indices)
                if current_shard == shard_index
            ]
            local = [
                host_indices[i] - self.shard_offsets[shard_index] for i in positions
            ]
            weight_key, scales_key, biases_key, bits, group_size, mode = (
                self._shard_specs[shard_index]
            )
            values = self._tensor_readers[weight_key].rows(weight_key, local)
            if bits is not None:
                assert scales_key is not None
                assert group_size is not None
                scales = self._tensor_readers[scales_key].rows(scales_key, local)
                biases = (
                    self._tensor_readers[biases_key].rows(biases_key, local)
                    if biases_key is not None
                    else None
                )
                values = mx.dequantize(
                    values,
                    scales,
                    biases,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                )
            values = values.astype(self.weight_scale.dtype) * self.weight_scale
            self.rows_read += len(local)
            result = result.at[mx.array(positions, dtype=mx.int32)].add(values)
        return result.reshape(*shape, self.dims)

    def close(self):
        if os.getpid() != self._owner_pid:
            # No inherited Future.cancel/result, executor shutdown, or instance
            # lock. The module lock was replaced in the child at fork.
            with _PLE_RESOURCE_LOCK:
                self._prefetch_closed = True
                self._pending.clear()
                self._packed_pending.clear()
                if self._packed_reader is not None:
                    self._packed_reader.close()
                    self._packed_reader = None
                for reader in self._readers.values():
                    reader._close_resources()
                self._readers.clear()
                self._tensor_readers.clear()
                self._shard_specs.clear()
            return
        with self._prefetch_lock:
            if not self._prefetch_closed:
                self._prefetch_closed = True
                # Drain workers before closing their mmap views. Never hold the
                # module resource lock while waiting for a worker or row read.
                self._prefetch_executor.shutdown(wait=True, cancel_futures=True)
                self._pending.clear()
                for job in self._packed_pending.values():
                    job.cancel()
                self._packed_pending.clear()
            if self._packed_reader is not None:
                try:
                    st = self._packed_reader.stats()
                    hits = st.get("cache_hits", 0)
                    tot = st.get("rows_total", 0)
                    rate = (100.0 * hits / tot) if tot else 0.0
                    logger.info(
                        "Qwen4 packed 80B F_NOCACHE PLE stats: calls=%d rows=%d hit=%.1f%% preads=%d (%.2f MB) async=%d ready=%d",
                        st.get("calls", 0),
                        tot,
                        rate,
                        st.get("pread_calls", 0),
                        st.get("pread_bytes", 0) / (1024 * 1024),
                        st.get("async_prefetches", 0),
                        st.get("async_ready_hits", 0),
                    )
                except Exception:
                    pass
                self._packed_reader.close()
                self._packed_reader = None
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()
            self._tensor_readers.clear()
            self._shard_specs.clear()

    @property
    def _prefix(self):
        return self.__prefix

    @_prefix.setter
    def _prefix(self, value):
        self.__prefix = value


# Shards one windowed-gather launch may read: 3 buffers each (packed weight,
# scales, biases) plus the indices, the window's row offsets and 2 outputs
# stay within Metal's 31 buffer arguments.
_SHARD_WINDOW_MAX = 9

_SHARD_GATHER_KERNELS: dict[int, Any] = {}


def _shard_gather_kernel(window: int):
    """Copy each index's packed row, scales and biases from the one of
    ``window`` consecutive shards that holds it (row offsets in ``offsets``)."""

    kernel = _SHARD_GATHER_KERNELS.get(window)
    if kernel is None:
        select = "\n".join(
            f"        {'if' if k == 0 else 'else if'} "
            f"({f'row < offsets[{k + 1}]' if k < window - 1 else 'true'}) "
            f"{{ w = w{k}; sc = s{k}; bi = b{k}; local = row - offsets[{k}]; }}"
            for k in range(window)
        )
        source = f"""
        uint n = thread_position_in_grid.x;
        uint rows = threads_per_grid.x;
        int64_t row = idx[n];
        const device uint32_t* w;
        const device T* sc;
        const device T* bi;
        int64_t local;
{select}
        for (int j = 0; j < WORDS; ++j) {{
            packed[n * WORDS + j] = w[local * WORDS + j];
        }}
        for (int g = 0; g < GROUPS; ++g) {{
            sb[n * GROUPS + g] = sc[local * GROUPS + g];
            sb[(rows + n) * GROUPS + g] = bi[local * GROUPS + g];
        }}
"""
        names = [f"{kind}{k}" for kind in ("w", "s", "b") for k in range(window)]
        kernel = mx.fast.metal_kernel(
            name=f"omlx_qwen4_ple_shard_gather_{window}",
            input_names=["idx", "offsets", *names],
            output_names=["packed", "sb"],
            source=source,
        )
        _SHARD_GATHER_KERNELS[window] = kernel
    return kernel


_DENSE_SHARD_GATHER_KERNELS: dict[int, Any] = {}


def _dense_shard_gather_kernel(window: int):
    kernel = _DENSE_SHARD_GATHER_KERNELS.get(window)
    if kernel is None:
        select = "\n".join(
            f"        {'if' if k == 0 else 'else if'} "
            f"({f'row < offsets[{k + 1}]' if k < window - 1 else 'true'}) "
            f"{{ w = w{k}; local = row - offsets[{k}]; }}"
            for k in range(window)
        )
        source = f"""
        uint n = thread_position_in_grid.x;
        int64_t row = idx[n];
        const device T* w;
        int64_t local;
{select}
        for (int j = 0; j < DIMS; ++j) {{
            out[n * DIMS + j] = w[local * DIMS + j];
        }}
"""
        names = [f"w{k}" for k in range(window)]
        kernel = mx.fast.metal_kernel(
            name=f"omlx_qwen4_ple_dense_shard_gather_{window}",
            input_names=["idx", "offsets", *names],
            output_names=["out"],
            source=source,
        )
        _DENSE_SHARD_GATHER_KERNELS[window] = kernel
    return kernel


def _buffer_address(a: mx.array) -> int:
    return np.frombuffer(memoryview(a), dtype=np.uint8).ctypes.data


def _bound_rows(a: mx.array) -> mx.array:
    """The leading rows of ``a`` for a launch that indexes all of ``a`` from
    the bound pointer, or ``a`` itself when that view would not alias it.

    MLX adds each newly bound array's whole data size to a per-command-buffer
    count and commits the buffer past its cap (50 Mi elements on Max and Ultra
    GPUs), so a gather over whole PLE shards (50M elements each) ends a command
    buffer. A view of the first rows at the same address reads the same bytes
    and counts only itself; eight or more elements keep it a device buffer
    (MLX passes smaller inputs by value).
    """
    view = a[: max(1, -(-8 // a.shape[-1]))]
    mx.eval(view)
    if memoryview(view).c_contiguous and _buffer_address(view) == _buffer_address(a):
        return view
    return a


def even_shard_sizes(num_embeddings: int, num_shards: int) -> tuple[int, ...]:
    if num_shards <= 0 or num_shards > num_embeddings:
        raise ValueError("num_shards must be in [1, num_embeddings]")
    base, remainder = divmod(num_embeddings, num_shards)
    return tuple(base + (1 if index < remainder else 0) for index in range(num_shards))


def _ple_weight_map(model_path: Path) -> dict[str, str]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text()).get("weight_map", {})
    weight_map = {}
    for path in sorted(model_path.glob("*.safetensors")):
        with path.open("rb") as handle:
            header_size = struct.unpack("<Q", handle.read(8))[0]
            weight_map.update(dict.fromkeys(json.loads(handle.read(header_size)), path.name))
    return weight_map


def _ngram_tables_per_head(layer_idx: int) -> bool:
    """Whether the bound checkpoint stores one n-gram table per head, as
    mlx-lm's Qwen4 conversion does, instead of the padded 128-way split."""
    if _PLE_RUNTIME_MODEL_PATH is None:
        return False
    key = f"model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.0.weight"
    return key in _ple_weight_map(_PLE_RUNTIME_MODEL_PATH)


class ShardedEmbedding(nn.Module):
    """Embedding kept in checkpoint-sized row shards to avoid a 100 GB join."""

    def __init__(self, shard_sizes: tuple[int, ...], dims: int):
        super().__init__()
        self.shard_sizes = shard_sizes
        self.shards = [nn.Embedding(size, dims) for size in self.shard_sizes]
        # Official FP8 checkpoints keep one shared scale for every PLE shard.
        # Decode only the selected rows so the 100 GB table stays compact.
        self.weight_scale = mx.ones((1,), dtype=mx.bfloat16)
        offsets = [0]
        for size in self.shard_sizes:
            offsets.append(offsets[-1] + size)
        self.shard_offsets = tuple(offsets)
        self.dims = dims

    def __call__(
        self, indices: mx.array, column_ranges: tuple | None = None
    ) -> mx.array:
        fused = getattr(self, "fused", None)
        if fused is not None:
            return fused(indices) * self.weight_scale
        if column_ranges is not None:
            values = self._windowed_lookup(indices, column_ranges)
            if values is not None:
                return values * self.weight_scale

        flat = indices.reshape(-1)
        # One tiny host sync avoids scheduling gathers against all 128 giant
        # PLE shards for every token.
        mx.eval(flat)
        host = np.array(flat).astype(np.int64, copy=False)
        if not host.size:
            return self.shards[0](flat).reshape(*indices.shape, self.dims)
        offsets = np.asarray(self.shard_offsets, dtype=np.int64)
        if int(host.min()) < 0 or int(host.max()) >= int(offsets[-1]):
            raise IndexError("embedding index is outside the sharded vocabulary")

        # Group rows by shard on the host, gather each touched shard once, and
        # restore token order with one inverse permutation.
        shard = np.searchsorted(offsets, host, side="right") - 1
        order = np.argsort(shard, kind="stable")
        touched, starts = np.unique(shard[order], return_index=True)
        ends = np.append(starts[1:], order.size)
        parts = []
        for shard_index, start, end in zip(touched, starts, ends):
            local = host[order[start:end]] - offsets[shard_index]
            values = self.shards[int(shard_index)](mx.array(local.astype(np.int32)))
            if values.dtype == mx.uint8:
                values = mx.from_fp8(values, dtype=mx.bfloat16)
            parts.append(values)
        values = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(order.size)
        values = mx.take(values, mx.array(inverse.astype(np.int32)), axis=0)
        return (values * self.weight_scale).reshape(*indices.shape, self.dims)

    def _windowed_lookup(
        self, indices: mx.array, column_ranges: tuple
    ) -> mx.array | None:
        """The rows of ``indices`` without a host sync, or None.

        Column ``c`` of ``indices`` holds rows in ``column_ranges[c]``, which
        spans a few consecutive shards, so one launch per column picks each
        row's shard on the device and copies its packed row, scales and
        biases. One ``mx.dequantize`` of the gathered rows then gives the
        values each shard's lookup gives.
        """

        layout = getattr(self, "_window_layout", None)
        if layout is None:
            layout = self._uniform_affine_layout()
            if not layout:
                layout = self._uniform_dense_layout()
            self._window_layout = layout
            self._window_offsets = {}
            self._bound_shards = {}
        if (
            not layout
            or not indices.size
            or indices.shape[-1] != len(column_ranges)
            or mx.default_device() != mx.gpu
        ):
            return None
        windows = []
        for low, high in column_ranges:
            start = bisect_right(self.shard_offsets, low) - 1
            stop = bisect_right(self.shard_offsets, high - 1)
            if stop - start > _SHARD_WINDOW_MAX:
                return None
            windows.append((start, stop))

        rows = indices.size // len(column_ranges)
        columns = mx.contiguous(
            indices.reshape(rows, len(column_ranges)).astype(mx.int64).T
        )
        if layout[0] == "dense":
            weight_dtype = layout[1]
            gathered_cols = []
            for column, (start, stop) in enumerate(windows):
                views, offsets = self._window_operands(start, stop, ("weight",))
                gathered = _dense_shard_gather_kernel(stop - start)(
                    inputs=[columns[column], offsets, *(view[0] for view in views)],
                    template=[("T", weight_dtype), ("DIMS", self.dims)],
                    grid=(rows, 1, 1),
                    threadgroup=(min(rows, 64), 1, 1),
                    output_shapes=[(rows, self.dims)],
                    output_dtypes=[weight_dtype],
                )[0]
                gathered_cols.append(gathered)
            values = mx.stack(gathered_cols, axis=1)
            if weight_dtype == mx.uint8:
                values = mx.from_fp8(values, dtype=mx.bfloat16)
            return values.reshape(*indices.shape, self.dims)

        words, groups = layout
        first = self.shards[0]
        packed, scales, biases = [], [], []
        for column, (start, stop) in enumerate(windows):
            views, offsets = self._window_operands(
                start, stop, ("weight", "scales", "biases")
            )
            gathered = _shard_gather_kernel(stop - start)(
                inputs=[
                    columns[column],
                    offsets,
                    *(view[0] for view in views),
                    *(view[1] for view in views),
                    *(view[2] for view in views),
                ],
                template=[
                    ("T", first.scales.dtype),
                    ("WORDS", words),
                    ("GROUPS", groups),
                ],
                grid=(rows, 1, 1),
                threadgroup=(min(rows, 64), 1, 1),
                output_shapes=[(rows, words), (2, rows, groups)],
                output_dtypes=[first.weight.dtype, first.scales.dtype],
            )
            packed.append(gathered[0])
            scales.append(gathered[1][0])
            biases.append(gathered[1][1])
        values = mx.dequantize(
            mx.stack(packed, axis=1).reshape(-1, words),
            scales=mx.stack(scales, axis=1).reshape(-1, groups),
            biases=mx.stack(biases, axis=1).reshape(-1, groups),
            group_size=first.group_size,
            bits=first.bits,
            mode=first.mode,
        )
        return values.reshape(*indices.shape, self.dims)

    def _window_operands(self, start: int, stop: int, names: tuple[str, ...]):
        bound = self._bound_shards
        views = []
        for index in range(start, stop):
            shard = self.shards[index]
            entry = bound.get(index)
            if entry is None or entry[0] is not shard.weight:
                entry = bound[index] = (
                    shard.weight,
                    *(_bound_rows(getattr(shard, name)) for name in names),
                )
            views.append(entry[1:])
        offsets = self._window_offsets.get((start, stop))
        if offsets is None:
            offsets = self._window_offsets[start, stop] = mx.array(
                self.shard_offsets[start : stop + 1], dtype=mx.int64
            )
        return views, offsets

    def _uniform_affine_layout(self) -> tuple[int, int] | bool:
        """(packed words, groups) per row when every shard is an affine
        QuantizedEmbedding of one layout, else False."""

        shards = self.shards
        if not shards or not all(
            type(shard) is nn.QuantizedEmbedding for shard in shards
        ):
            return False
        first = shards[0]
        if first.mode != "affine" or getattr(first, "biases", None) is None:
            return False
        words, groups = first.weight.shape[1], first.scales.shape[1]
        for shard in shards:
            if (
                shard.weight.ndim != 2
                or shard.weight.shape[1] != words
                or shard.scales.shape[1:] != (groups,)
                or shard.biases is None
                or shard.biases.shape != shard.scales.shape
                or (shard.group_size, shard.bits, shard.mode)
                != (first.group_size, first.bits, first.mode)
                or (shard.weight.dtype, shard.scales.dtype, shard.biases.dtype)
                != (first.weight.dtype, first.scales.dtype, first.biases.dtype)
            ):
                return False
        return words, groups

    def _uniform_dense_layout(self) -> tuple[str, mx.Dtype] | bool:
        shards = self.shards
        if not shards or not all(type(shard) is nn.Embedding for shard in shards):
            return False
        first = shards[0]
        dtype = first.weight.dtype
        if dtype not in (mx.bfloat16, mx.float16, mx.float32, mx.uint8):
            return False
        for shard in shards:
            if (
                shard.weight.ndim != 2
                or shard.weight.shape[1] != self.dims
                or shard.weight.dtype != dtype
            ):
                return False
        return ("dense", dtype)

    def fuse_quantized_shards(
        self, load_sources: Callable[[], list | None] | None = None
    ) -> bool:
        """Join compatible packed shards without dequantizing the PLE table.

        Resident Qwen4 PLE otherwise synchronizes token IDs to the host before
        every lookup so it can choose among 128 enormous shard buffers.  A
        single packed embedding keeps exactly the same affine rows while making
        the lookup a normal device-side gather.  The caller owns the temporary
        peak-memory admission check required while old and joined buffers
        coexist.  ``load_sources`` runs only once the shards can be joined, and
        its copies are used only when every packed array matches in shape and
        dtype.
        """

        if getattr(self, "fused", None) is not None:
            return False
        shards = list(self.shards)
        if not shards or not all(
            type(shard) is nn.QuantizedEmbedding for shard in shards
        ):
            return False
        first = shards[0]
        if not all(
            shard.dims == first.dims
            and shard.group_size == first.group_size
            and shard.bits == first.bits
            and shard.mode == first.mode
            and shard.weight.dtype == first.weight.dtype
            and shard.scales.dtype == first.scales.dtype
            and (shard.biases is None) == (first.biases is None)
            and (shard.biases is None or shard.biases.dtype == first.biases.dtype)
            for shard in shards
        ):
            return False

        total_rows = sum(int(shard.weight.shape[0]) for shard in shards)
        if total_rows != self.shard_offsets[-1] or first.dims != self.dims:
            return False

        sources = load_sources() if load_sources is not None else None
        if not sources or [_packed_layout(s) for s in sources] != [
            _packed_layout(s) for s in shards
        ]:
            sources = shards
        fused = nn.QuantizedEmbedding(
            1,
            self.dims,
            group_size=first.group_size,
            bits=first.bits,
            mode=first.mode,
        )
        fused.weight = mx.concatenate([shard.weight for shard in sources], axis=0)
        fused.scales = mx.concatenate([shard.scales for shard in sources], axis=0)
        if first.biases is None:
            fused.biases = None
        else:
            fused.biases = mx.concatenate([shard.biases for shard in sources], axis=0)
        fused.num_embeddings = total_rows
        arrays = [fused.weight, fused.scales]
        if fused.biases is not None:
            arrays.append(fused.biases)
        mx.eval(*arrays)
        self.fused = fused
        self.shards = []
        return True


def _packed_layout(shard) -> tuple:
    return tuple(
        None if array is None else (array.shape, array.dtype)
        for array in (
            getattr(shard, name, None) for name in ("weight", "scales", "biases")
        )
    )


def _droppable_ple_shards(layer_idx: int) -> list | None:
    """Read PLE shards lazily from a single layer.

    The loader continues to reference installed shards until loading completes.
    Joining the shards keeps them all in memory in addition to the joined table,
    doubling the table's memory consumption. Create a separate, uniquely droppable
    reference for the join, so the memory can be immediately freed.
    """
    if _PLE_RUNTIME_MODEL_PATH is None:
        return None
    index = _PLE_RUNTIME_MODEL_PATH / "model.safetensors.index.json"
    if not index.exists():
        return None
    key_re = re.compile(
        rf"layers\.{layer_idx}\.ple\.ple_embedding\.ngram_embedding"
        r"\.(?:shards?[._])?(\d+)\.(weight|scales|biases)$"
    )
    files, shards = {}, {}
    for key, filename in json.loads(index.read_text())["weight_map"].items():
        if match := key_re.search(key):
            if filename not in files:
                files[filename] = mx.load(str(index.parent / filename))
            shard = shards.setdefault(int(match[1]), {"biases": None})
            shard[match[2]] = files[filename][key]
    return [SimpleNamespace(**shards[i]) for i in sorted(shards)]


def fuse_resident_ple_embeddings(
    model: nn.Module,
    *,
    minimum_physical_memory: int = 192 * 1024**3,
) -> int:
    """Fuse resident affine PLE shards only where the temporary peak is safe."""

    if get_ple_runtime_mode() != "resident":
        return 0
    physical_memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if physical_memory < minimum_physical_memory:
        return 0

    fused = 0
    language_model = getattr(model, "language_model", None)
    layers = getattr(getattr(language_model, "model", None), "layers", ())
    for layer in layers:
        ple = getattr(layer, "ple", None)
        embedding = getattr(
            getattr(ple, "ple_embedding", None),
            "ngram_embedding",
            None,
        )
        if type(embedding) is ShardedEmbedding and embedding.fuse_quantized_shards(
            partial(_droppable_ple_shards, ple.ple_embedding.layer_idx)
        ):
            fused += 1
    if fused:
        # Drop any unused cache items, such as PLE shards, to prevent OOM. Make sure the
        # GPU is not referencing them first
        mx.synchronize()
        mx.clear_cache()
    return fused


_NGRAM_ROWS_SOURCE = """
    const int64_t end = END;
    const int at = int(history_shape[1]) - int(threads_per_grid.x) + int(thread_position_in_grid.x);
    const auto tokens = history + size_t(thread_position_in_grid.y) * history_shape[1];
    device int64_t* out = rows
        + (size_t(thread_position_in_grid.y) * threads_per_grid.x + thread_position_in_grid.x) * (NGRAM - 1) * HEADS;
    int64_t mixed = tokens[at] * multipliers[0];
    bool same_text = true;
    for (int shift = 1; shift < NGRAM; ++shift) {
        same_text = same_text && at >= shift && tokens[at - shift] != end;
        mixed ^= (same_text ? tokens[at - shift] : end) * multipliers[shift];
        for (int head = (shift - 1) * HEADS; head < shift * HEADS; ++head) {
            out[head] = mixed % sizes[head] + offsets[head];
        }
    }
"""


@functools.cache
def _ngram_rows_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_ngram_rows",
        input_names=["history", "multipliers", "sizes", "offsets"],
        output_names=["rows"],
        source=_NGRAM_ROWS_SOURCE,
    )


_NGRAM_GATE_SOURCE = """
    const uint lane = thread_position_in_threadgroup.x;
    const size_t row = threadgroup_position_in_grid.y, stream = threadgroup_position_in_grid.x;
    const size_t at = (row * STREAMS + stream) * H;
    threadgroup float parts[3][8];
    threadgroup float gates[8];
    const uint sg = simdgroup_index_in_threadgroup;
    float kk = 0, qq = 0, kq = 0;
    for (uint i = lane; i < H; i += 256) {
        const float k = float(keys[at + i]), q = float(queries[at + i]);
        const float wk = 1.0f + float(key_scale[stream * H + i]), wq = 1.0f + float(query_scale[stream * H + i]);
        kk += k * k;
        qq += q * q;
        kq += k * wk * q * wq;
    }
    parts[0][sg] = simd_sum(kk);
    parts[1][sg] = simd_sum(qq);
    parts[2][sg] = simd_sum(kq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sums[3] = {0, 0, 0};
    for (int i = 0; i < 24; ++i) sums[i / 8] += parts[i / 8][i % 8];
    const float eps = eps_in[0];
    float g = sums[2] * rsqrt(sums[0] / H + eps) * rsqrt(sums[1] / H + eps) / sqrt(float(H));
    g = sign(g) * sqrt(max(abs(g), 1e-6f));
    g = 1.0f / (1.0f + exp(-g));
    float vv = 0;
    for (uint i = lane; i < H; i += 256) {
        const T v = T(g * float(values[row * H + i]));
        gated[at + i] = v;
        vv += float(v) * float(v);
    }
    gates[sg] = simd_sum(vv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (int i = 0; i < 8; ++i) total += gates[i];
    const float scale = rsqrt(total / H + eps);
    for (uint i = lane; i < H; i += 256) {
        const T v = T(g * float(values[row * H + i]));
        normed[at + i] = T(float(v) * scale * (1.0f + float(conv_scale[stream * H + i])));
    }
"""


@functools.cache
def _ngram_gate_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_ngram_gate",
        input_names=[
            "keys", "queries", "values", "key_scale", "query_scale", "conv_scale", "eps_in"
        ],
        output_names=["gated", "normed"],
        source=_NGRAM_GATE_SOURCE,
    )


def _ngram_gate(layer, hidden, keys, values):
    """The values a row's n-grams add to its residual streams, and their norm."""
    return _ngram_gate_kernel()(
        inputs=[
            keys,
            hidden,
            values,
            layer.norm_key.weight,
            layer.norm_query.weight,
            layer.norm_conv.weight,
            mx.array([layer.norm_key.eps], dtype=mx.float32),
        ],
        template=[
            ("T", hidden.dtype),
            ("H", layer.hidden_size),
            ("STREAMS", layer.hc_count),
        ],
        grid=(256 * layer.hc_count, hidden.size // hidden.shape[-1], 1),
        threadgroup=(256, 1, 1),
        output_shapes=[hidden.shape] * 2,
        output_dtypes=[hidden.dtype] * 2,
    )


class Qwen4ExpNGramEmbedding(nn.Module):
    def __init__(
        self,
        config: TextConfig,
        embedding_dim: int,
        layer_idx: int,
        ple_layer_index: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.seed = config.seed
        eos = config.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, list) else eos

        head_vocab_sizes = []
        head_offsets = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(
                config.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self.layer_multipliers = _build_layer_multipliers(
            self.unigram_vocab_size,
            self.ngram_size,
            ple_layer_index,
            self.seed,
        )
        self.ngram_heads_vocab_sizes = mx.array(head_vocab_sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(head_offsets, dtype=mx.int64)
        # The same hash constants for host-side hashing (SSD-backed tables).
        self._host_hash = (
            np.asarray(self.layer_multipliers.tolist(), dtype=np.int64),
            np.asarray(head_vocab_sizes, dtype=np.int64),
            np.asarray(head_offsets, dtype=np.int64),
        )
        # Rows each head's indices fall in (the sharded lookup picks shards
        # per head on the device).
        self._head_row_ranges = tuple(
            (offset, offset + size)
            for offset, size in zip(head_offsets, head_vocab_sizes)
        )
        if _ngram_tables_per_head(layer_idx):
            shard_sizes = tuple(head_vocab_sizes)
        else:
            divisor = config.make_ngram_vocab_size_divisible_by
            padded_vocab_size = math.ceil(total_vocab_size / divisor) * divisor
            shard_sizes = even_shard_sizes(padded_vocab_size, config.split_ngram_parts)
        embedding_args = (shard_sizes, embedding_dim // self.ngram_heads)
        if _PLE_RUNTIME_MODE == "mmap":
            if _PLE_RUNTIME_MODEL_PATH is None:
                raise RuntimeError("SSD-backed PLE has no configured model path")
            prefix = (
                f"model.language_model.layers.{layer_idx}.ple.ple_embedding."
                "ngram_embedding"
            )
            self.ngram_embedding = DiskBackedShardedEmbedding(
                _PLE_RUNTIME_MODEL_PATH,
                prefix,
                *embedding_args,
            )
        else:
            self.ngram_embedding = ShardedEmbedding(*embedding_args)

    def _previous_context(
        self, input_ids: mx.array, cache: ArraysCache | None
    ) -> mx.array:
        batch = input_ids.shape[0]
        if cache is not None and cache[3] is not None:
            return cache[3]
        return mx.full(
            (batch, self.context_len), self.eos_token_id, dtype=mx.int64
        )

    def _ngram_indices(self, token_history: mx.array, length: int) -> mx.array:
        """Hashed table rows for the last ``length`` tokens of ``token_history``."""
        batch = token_history.shape[0]
        return _ngram_rows_kernel()(
            inputs=[
                token_history,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ],
            template=[
                ("NGRAM", self.ngram_size),
                ("HEADS", self.heads_per_ngram),
                ("END", self.eos_token_id),
            ],
            grid=(length, batch, 1),
            threadgroup=(min(length, 64), 1, 1),
            output_shapes=[(batch, length, self.ngram_heads)],
            output_dtypes=[mx.int64],
        )[0]

    def _host_shift_right_ignore_eos(self, tokens: np.ndarray, shift: int) -> np.ndarray:
        """The tokens ``shift`` places back, or end-of-text ids across one."""
        if shift == 0:
            return tokens
        batch, seq_len = tokens.shape
        positions = np.arange(seq_len, dtype=np.int64)
        eos_positions = np.where(tokens == self.eos_token_id, positions, -1)
        previous_eos_inclusive = np.maximum.accumulate(eos_positions, axis=1)
        previous_eos = np.concatenate(
            [np.full((batch, 1), -1, dtype=np.int64), previous_eos_inclusive[:, :-1]],
            axis=1,
        )
        position_in_segment = positions[None] - (previous_eos + 1)
        source_positions = positions - shift
        shifted = tokens[:, np.maximum(source_positions, 0)]
        valid = (position_in_segment >= shift) & (source_positions[None] >= 0)
        return np.where(valid, shifted, self.eos_token_id)

    def _host_ngram_indices(self, token_history: np.ndarray, length: int) -> np.ndarray:
        """``_ngram_indices`` on the host. The multipliers keep every product
        below 2**63 for in-vocabulary tokens, so int64 arithmetic matches."""
        multipliers, sizes, offsets = self._host_hash
        shifted_tokens = [
            self._host_shift_right_ignore_eos(token_history, shift)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * multipliers[0]
            for position in range(1, ngram):
                mixed_ids = np.bitwise_xor(
                    mixed_ids, shifted_tokens[position] * multipliers[position]
                )
            blocks.append(
                mixed_ids[..., None] % sizes[None, None, start:end]
                + offsets[None, None, start:end]
            )
        return np.concatenate(blocks, axis=-1)[:, -length:]

    def schedule_host_inputs(self, input_ids: mx.array, cache) -> None:
        """Queue what ``_call_host`` reads back ahead of the forward's layers.

        Evaluated here, before the first layer is queued, the token ids and
        the previous token window are ready when this layer reads them,
        instead of waiting for the layers queued in between."""
        if not hasattr(self.ngram_embedding, "gather_host"):
            return
        if cache is not None and cache[3] is not None:
            mx.async_eval(input_ids, cache[3])
        else:
            mx.async_eval(input_ids)
        if (
            getattr(self.ngram_embedding, "_packed_reader", None) is not None
            and os.environ.get("OMLX_PLE_L0_PREFETCH", "1") != "0"
            and input_ids.ndim >= 2
            and input_ids.shape[1] > 8
        ):
            tokens = np.asarray(input_ids).astype(np.int64)
            history = np.concatenate(
                [self._host_previous_context(tokens, cache), tokens], axis=-1
            )
            indices = self._host_ngram_indices(history, tokens.shape[1])
            self.ngram_embedding.prefetch_host(indices.reshape(-1))

    def _host_previous_context(self, tokens: np.ndarray, cache) -> np.ndarray:
        """The previous ``context_len`` tokens on the host."""
        if cache is None or cache[3] is None:
            return np.full(
                (tokens.shape[0], self.context_len), self.eos_token_id, dtype=np.int64
            )
        return np.asarray(cache[3]).astype(np.int64)

    def _call_host(self, input_ids: mx.array, cache: Optional[ArraysCache]):
        """``__call__`` for an SSD-backed table, hashing the rows on the host.

        The rows must be read on the host, so the token ids are needed there.
        ``schedule_host_inputs`` queued the ids and the previous window before
        the first layer, so reading them waits only for the step that produced
        them; hashing on the device would also wait for the layers queued
        before this one (and one more device round trip)."""
        tokens = np.asarray(input_ids).astype(np.int64)
        history = np.concatenate(
            [self._host_previous_context(tokens, cache), tokens], axis=-1
        )
        if cache is not None:
            token_history = mx.concatenate(
                [self._previous_context(input_ids, cache), input_ids.astype(mx.int64)],
                axis=-1,
            )
            cache.update_window(3, token_history, self.context_len)
        indices = self._host_ngram_indices(history, tokens.shape[1])
        embeddings = self.ngram_embedding.gather_host(indices.reshape(-1), indices.shape)
        return embeddings.reshape(*embeddings.shape[:-2], -1)

    def prefetch(self, next_ids: mx.array, previous_context: mx.array) -> None:
        """Gather the rows of an upcoming chunk ahead of time (SSD-backed tables only)."""
        prefetch = getattr(self.ngram_embedding, "prefetch", None)
        if prefetch is None:
            return
        next_ids = next_ids.astype(mx.int64)
        history = mx.concatenate([previous_context.astype(mx.int64), next_ids], axis=-1)
        prefetch(self._ngram_indices(history, next_ids.shape[1]))

    def __call__(self, input_ids: mx.array, cache: Optional[ArraysCache]):
        if hasattr(self.ngram_embedding, "gather_host"):
            return self._call_host(input_ids, cache)
        input_ids = input_ids.astype(mx.int64)
        previous_context = self._previous_context(input_ids, cache)

        token_history = mx.concatenate([previous_context, input_ids], axis=-1)
        if cache is not None:
            cache.update_window(3, token_history, self.context_len)

        ngram_ids = self._ngram_indices(token_history, input_ids.shape[1])
        if type(self.ngram_embedding) is ShardedEmbedding:
            embeddings = self.ngram_embedding(ngram_ids, self._head_row_ranges)
        else:
            embeddings = self.ngram_embedding(ngram_ids)
        return embeddings.reshape(*embeddings.shape[:-2], -1)


# MLX sends dilated depthwise convolutions through its grouped implicit GEMM
# (one GEMM group per channel: ~8.7 ms for the 6k-row, 10240-channel PLE short
# conv). This kernel is MLX's own depthwise_conv_1d arithmetic (sequential fp32
# sum of bf16 products, one rounding) with a dilation; it is checked bit-equal
# against mx.conv1d on first use.
_DEPTHWISE_CONV_SOURCE = r"""
    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    if (c >= C) return;
    // Row counts come from the grid so one pipeline serves every length.
    const size_t t_out = threads_per_grid.y;
    const size_t t_in = t_out + (K - 1) * DIL;
    const device T* src = x + ((size_t)b * t_in + t) * C + c;
    float acc = 0.0f;
    for (int i = 0; i < K; ++i) {
        acc += static_cast<float>(src[(size_t)i * DIL * C]) *
            static_cast<float>(w[c * K + i]);
    }
    y[((size_t)b * t_out + t) * C + c] = static_cast<T>(acc);
"""
_DEPTHWISE_CONV_STATE = {
    "enabled": True,
    "kernel": None,
    "validated": False,
}


def _depthwise_conv1d(conv: nn.Conv1d, x: mx.array) -> mx.array:
    """``conv(x)`` for a bias-free depthwise (groups == channels) Conv1d."""

    weight = getattr(conv, "weight", None)
    state = _DEPTHWISE_CONV_STATE
    if not (
        state["enabled"]
        and isinstance(weight, mx.array)
        and x.ndim == 3
        and weight.ndim == 3
        and weight.shape[-1] == 1
        and weight.shape[0] == x.shape[-1] == getattr(conv, "groups", None)
        and getattr(conv, "stride", None) == 1
        and getattr(conv, "padding", None) == 0
        and isinstance(getattr(conv, "dilation", None), int)
        and "bias" not in conv
        and x.dtype == weight.dtype
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.default_device() == mx.gpu
    ):
        return conv(x)
    batch, rows, channels = x.shape
    taps = weight.shape[1]
    out_rows = rows - (taps - 1) * conv.dilation
    if out_rows <= 0:
        return conv(x)
    try:
        if state["kernel"] is None:
            state["kernel"] = live_rows.kernel(
                name="omlx_qwen4_depthwise_conv1d",
                input_names=["x", "w"],
                output_names=["y"],
                source=_DEPTHWISE_CONV_SOURCE,
                row="int(threadgroup_position_in_grid.y)",
                rows=live_rows.grid_rows(1),
            )

        def launch():
            return state["kernel"](
                inputs=[x, weight],
                template=[
                    ("T", x.dtype),
                    ("C", channels),
                    ("K", taps),
                    ("DIL", conv.dilation),
                ],
                grid=(channels, out_rows, batch),
                threadgroup=(min(256, channels), 1, 1),
                output_shapes=[(batch, out_rows, channels)],
                output_dtypes=[x.dtype],
            )[0]

        if state["validated"]:
            return launch()
        with live_rows.paused():
            output = launch()
            reference = conv(x)
            mx.eval(output, reference)
            if not mx.array_equal(output, reference).item():
                raise RuntimeError("depthwise conv kernel differs from mx.conv1d")
            state["validated"] = True
            return reference
    except Exception as exc:  # noqa: BLE001 - optional fast path
        state["enabled"] = False
        logger.warning("Qwen4 PLE depthwise conv kernel disabled: %s", exc)
        return conv(x)


class Qwen4ExpPLELayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config, config.ple_embed_dim, layer_idx, ple_layer_index
        )
        self.key_proj = nn.Linear(config.ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.norm_query = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.norm_conv = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.conv_dilation = config.ngram_size
        self.short_conv_state_len = (
            config.ple_conv_kernel_size - 1
        ) * self.conv_dilation
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=config.ple_conv_kernel_size,
            dilation=self.conv_dilation,
            groups=hc_hidden_size,
            bias=False,
        )

    def _short_conv(self, x: mx.array, cache: Optional[ArraysCache]):
        batch = x.shape[0]
        if cache is not None and cache[2] is not None:
            state = cache[2]
        else:
            state = mx.zeros(
                (batch, self.short_conv_state_len, x.shape[-1]), dtype=x.dtype
            )
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache.update_window(2, conv_input, self.short_conv_state_len)
        return nn.silu(_depthwise_conv1d(self.conv1d, conv_input)), state

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: Optional[ArraysCache],
        mask: Optional[mx.array],
        target_verify: bool = False,
    ):
        capture_speculative_state = target_verify and input_ids.shape[1] > 1
        if cache is not None:
            cache._qwen4_exp_ple_speculative_state = None
        history = None
        if capture_speculative_state and cache is not None:
            history = self.ple_embedding._previous_context(
                input_ids.astype(mx.int64), cache
            )
        # Any other table dtype would promote the residual stream to fp32.
        embeddings = self.ple_embedding(input_ids, cache).astype(hidden_states.dtype)
        keys, values = (
            _target_verify_linear(linear, embeddings) if target_verify else linear(embeddings)
            for linear in (self.key_proj, self.value_proj)
        )
        gated_values, normed = _ngram_gate(self, hidden_states, keys, values)
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            gated_values = mx.where(mask[..., None], gated_values, 0)
            normed = mx.where(mask[..., None], normed, 0)
        conv_output, conv_state = self._short_conv(normed, cache)
        if history is not None and cache is not None:
            cache._qwen4_exp_ple_speculative_state = _PLESpeculativeState(
                history=history,
                input_ids=input_ids.astype(mx.int64),
                conv_state=conv_state,
                conv_inputs=normed,
            )
        return gated_values + conv_output


def _hc_write(hyper_input, branch, weights):
    injection = branch[..., None, :] * weights[..., None]
    return hyper_input + injection.reshape(*hyper_input.shape)


def _prefill_moe(mlp, x):
    routed, rows = None, x.shape[1]
    if rows > 1 and isinstance(mlp, Qwen3_5MoeSparseMoeBlock):
        limit = getattr(mlp.switch_mlp, INT8_ROUTE_TAG, None) or WEIGHTED_SUM_MIN_TOKENS
        routed = routed_grouped_rows(mlp, x, prompt=True)
        if routed is None and rows < limit:
            routed = routed_nax_moe(mlp, x)
    return mlp(x) if routed is None else routed


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.is_linear = config.layer_types[layer_idx] == "linear_attention"
        if self.is_linear:
            self.linear_attn = Qwen4ExpGatedDeltaNet(config)
        else:
            self.self_attn = Qwen4ExpAttention(config)
        self.mlp = Qwen3_5MoeSparseMoeBlock(config)
        ple_index = (
            config.ple_layer_ids.index(layer_idx + 1)
            if layer_idx + 1 in config.ple_layer_ids
            else None
        )
        if ple_index is not None:
            self.ple = Qwen4ExpPLELayer(config, layer_idx, ple_index)
        self.attn_hyper_connection = Qwen4ExpGatedResidual(config)
        self.mlp_hyper_connection = Qwen4ExpGatedResidual(config)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        gdn_sink=None,
        target_verify: bool = False,
        write=None,
        defer_write: bool = False,
        attention_sink=None,
    ):
        """``write`` is the previous layer's pending (branch, gate) residual
        write onto ``hidden_states``. ``defer_write`` returns this layer's own
        pending write as ``(residual, branch, gate)`` instead of applying it."""
        # Children by item (one dict lookup, not nn.Module.__getattr__):
        # this runs for every layer of every decode step.
        if "ple" in self:
            if write is not None:
                # The PLE block reads the full residual.
                hidden_states = _hc_write(hidden_states, *write)
                write = None
            hidden_states = hidden_states + packed_rows.by_request(
                self["ple"],
                hidden_states,
                input_ids,
                cache,
                mask,
                target_verify=target_verify,
            )

        mixed, hyper_input, injection_weights = self["attn_hyper_connection"](
            hidden_states,
            target_verify=target_verify,
            write=write,
        )
        if attention_sink is not None:
            attention_sink.append(mixed)
        if self.is_linear:
            linear_attn = self["linear_attn"]
            if not target_verify:
                branch = linear_attn(mixed, mask=mask, cache=cache)
            else:
                branch = qwen4_gdn_packed_step.verify_rows(
                    linear_attn, mixed, mask, cache
                )
                if branch is None:
                    verify = partial(_VERIFIER._gated_delta, linear_attn)
                    branch = packed_rows.by_request(verify, mixed, mask, cache)
        else:
            attention = self["self_attn"]
            branch = attention.verify_rows(mixed, cache, position_ids)
            if branch is None:
                branch = packed_rows.by_request(
                    attention,
                    mixed,
                    mask=mask,
                    cache=cache,
                    position_ids=position_ids,
                    target_verify=target_verify,
                )
        mixed, hyper_input, injection_weights = self["mlp_hyper_connection"](
            hyper_input,
            target_verify=target_verify,
            write=(branch, injection_weights),
        )
        feed_forward = _VERIFIER._feed_forward if target_verify else _prefill_moe
        branch = feed_forward(self["mlp"], mixed)
        if defer_write:
            return hyper_input, branch, injection_weights
        return _hc_write(hyper_input, branch, injection_weights)


_LOOP_LORA_SCOPE: ContextVar[Optional[tuple[str, int, bool]]] = ContextVar(
    "qwen4_exp_loop_lora_scope", default=None
)


def _loop_lora_target(layer, sub: str):
    """Resolve ``sub`` ("linear_attn.in_proj_qkv", "mlp.gate.lora_proj", ...)
    to the module that emits the LoRA output on ``layer``.

    ``mlp.gate.lora_proj`` rides on the router logits, so the target is the
    router module itself; every other subkey names a projection module.
    """
    parts = ["mlp", "gate"] if sub.startswith("mlp.gate.") else sub.split(".")
    parent = layer
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


class _LoopLoraProj(nn.Module):
    """Adds a pre-folded extra-pass LoRA on top of a projection or router."""

    def __init__(self, base: nn.Module, adapter, kind: str, layer_idx: int, sub: str):
        super().__init__()
        self.base = base
        self.adapter = adapter
        self.kind = kind
        self.layer_idx = layer_idx
        self.sub = sub

    def __call__(self, x, *args, **kwargs):
        y = self.base(x, *args, **kwargs)
        scope = _LOOP_LORA_SCOPE.get()
        if scope is None or scope[0] != self.kind:
            return y
        pass_idx, row_exact = scope[1], scope[2]
        if self.kind == "core":
            if pass_idx < 1:
                return y
            delta = self.adapter.core_lora(
                pass_idx, self.layer_idx, self.sub, x, row_exact=row_exact
            )
        else:
            delta = self.adapter.coda_lora(
                self.layer_idx, self.sub, x, row_exact=row_exact
            )
        return y if delta is None else y + delta


class _CommitP1QSASnap:
    """Zero-COW tail snapshot/rewind/restore for QSA caches under ``commit_p1``.

    Saves ONLY the ``[pre_offset : end_offset]`` Pass-0 slice (L tokens) into
    independent contiguous buffers so Pass 1 and Pass 2 can reuse the main
    cache buffers in-place without triggering full-context copy-on-write, then
    restores the exact Pass-0 anchor state.
    """

    __slots__ = (
        "cache",
        "is_batch",
        "pre_off",
        "end_off",
        "pre_idx",
        "end_idx",
        "pre_pool",
        "end_pool",
        "k_tail",
        "v_tail",
        "idx_k_tail",
        "idx_p_tail",
        "pooled_tail",
        "pre_offset_arr",
        "end_offset_arr",
        "pre_bank_meta",
        "p1_bank_snap",
    )

    @staticmethod
    def record_pre(c: Any):
        if isinstance(c, BatchQSAKVCache):
            bank = c._pooled_bank
            bank_meta = (
                None
                if bank is None
                else (list(bank.blocks), list(bank.tokens))
            )
            return (
                True,
                int(c.kv_cache._idx),
                mx.array(c.kv_cache.offset),
                int(c.index_offset),
                bank_meta,
            )
        c._commit_p1_hold_compact = True
        return (
            False,
            int(c.offset),
            int(c._index_offset),
            int(c._pooled_index_offset),
        )

    @classmethod
    def capture_p1(cls, c: Any, meta: tuple) -> "_CommitP1QSASnap":
        s = cls()
        s.cache = c
        s.is_batch = bool(meta[0])
        s.pre_offset_arr = None
        s.end_offset_arr = None
        s.pre_bank_meta = None
        s.p1_bank_snap = None
        if s.is_batch:
            _, pre_off, pre_off_arr, pre_idx, bank_meta = meta
            s.pre_off = pre_off
            s.end_off = int(c.kv_cache._idx)
            s.pre_offset_arr = pre_off_arr
            s.end_offset_arr = mx.array(c.kv_cache.offset)
            s.pre_idx = pre_idx
            s.end_idx = int(c.index_offset)
            s.pre_pool = 0
            s.end_pool = 0
            s.pre_bank_meta = bank_meta
            kv = c.kv_cache
            if kv.keys is None or s.end_off <= s.pre_off:
                s.k_tail = s.v_tail = None
            elif isinstance(kv.keys, tuple):
                s.k_tail = tuple(
                    mx.contiguous(p[..., s.pre_off : s.end_off, :]) for p in kv.keys
                )
                s.v_tail = tuple(
                    mx.contiguous(p[..., s.pre_off : s.end_off, :]) for p in kv.values
                )
            else:
                s.k_tail = mx.contiguous(kv.keys[..., s.pre_off : s.end_off, :])
                s.v_tail = mx.contiguous(kv.values[..., s.pre_off : s.end_off, :])
            if c._index_keys is not None and s.end_idx > s.pre_idx:
                s.idx_k_tail = mx.contiguous(c._index_keys[:, s.pre_idx : s.end_idx])
                s.idx_p_tail = mx.contiguous(
                    c._index_position_ids[..., s.pre_idx : s.end_idx]
                )
            else:
                s.idx_k_tail = s.idx_p_tail = None
            s.pooled_tail = None
            bank = c._pooled_bank
            if bank is not None:
                s.p1_bank_snap = (
                    list(bank.blocks),
                    list(bank.tokens),
                    None if bank.keys is None else mx.contiguous(bank.keys),
                )
            return s

        _, pre_off, pre_idx, pre_pool = meta
        s.pre_off = pre_off
        s.end_off = int(c.offset)
        s.pre_idx = pre_idx
        s.end_idx = int(c._index_offset)
        s.pre_pool = pre_pool
        s.end_pool = int(c._pooled_index_offset)
        if c.keys is None or s.end_off <= s.pre_off:
            s.k_tail = s.v_tail = None
        elif isinstance(c.keys, tuple):
            s.k_tail = tuple(
                mx.contiguous(p[..., s.pre_off : s.end_off, :]) for p in c.keys
            )
            s.v_tail = tuple(
                mx.contiguous(p[..., s.pre_off : s.end_off, :]) for p in c.values
            )
        else:
            s.k_tail = mx.contiguous(c.keys[..., s.pre_off : s.end_off, :])
            s.v_tail = mx.contiguous(c.values[..., s.pre_off : s.end_off, :])
        base = int(c._index_base_offset)
        ls = s.pre_idx - base
        le = s.end_idx - base
        if c._index_keys is not None and le > ls:
            s.idx_k_tail = mx.contiguous(c._index_keys[:, ls:le])
            s.idx_p_tail = mx.contiguous(c._index_position_ids[..., ls:le])
        else:
            s.idx_k_tail = s.idx_p_tail = None
        if c._pooled_index_keys is not None and s.end_pool > s.pre_pool:
            s.pooled_tail = mx.contiguous(
                c._pooled_index_keys[:, s.pre_pool : s.end_pool]
            )
        else:
            s.pooled_tail = None
        return s

    def tail_arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        for item in (self.k_tail, self.v_tail):
            if item is None:
                continue
            if isinstance(item, tuple):
                out.extend(item)
            else:
                out.append(item)
        for item in (self.idx_k_tail, self.idx_p_tail, self.pooled_tail):
            if item is not None:
                out.append(item)
        if self.p1_bank_snap is not None and self.p1_bank_snap[2] is not None:
            out.append(self.p1_bank_snap[2])
        return out

    def rewind_to_pre(self) -> None:
        c = self.cache
        if self.is_batch:
            c.kv_cache._idx = self.pre_off
            c.kv_cache.offset = mx.array(self.pre_offset_arr)
            c.index_offset = self.pre_idx
            if c._pooled_bank is not None and self.pre_bank_meta is not None:
                c._pooled_bank.blocks = list(self.pre_bank_meta[0])
                c._pooled_bank.tokens = list(self.pre_bank_meta[1])
            elif self.pre_bank_meta is None:
                c._pooled_bank = None
            return
        c.offset = self.pre_off
        c._index_offset = self.pre_idx
        if c._pooled_index_keys is not None:
            c._pooled_index_offset = min(c._pooled_index_offset, self.pre_pool)

    def rewind_to_row(self, r: int) -> None:
        c = self.cache
        c.offset = self.pre_off + r
        c._index_offset = self.pre_idx + r
        if c._pooled_index_keys is not None and c._pooled_index_ratio:
            c._pooled_index_offset = min(
                c._pooled_index_offset, (self.pre_idx + r) // c._pooled_index_ratio
            )

    def restore_kv_row_only(self, r: int) -> None:
        c = self.cache
        s = self.pre_off + r
        e = s + 1
        if self.k_tail is not None:
            if isinstance(c.keys, tuple):
                for p, t in zip(c.keys, self.k_tail):
                    p[..., s:e, :] = t[..., r : r + 1, :]
                for p, t in zip(c.values, self.v_tail):
                    p[..., s:e, :] = t[..., r : r + 1, :]
            else:
                c.keys[..., s:e, :] = self.k_tail[..., r : r + 1, :]
                c.values[..., s:e, :] = self.v_tail[..., r : r + 1, :]

    def restore_row(self, r: int) -> None:
        c = self.cache
        s = self.pre_off + r
        e = s + 1
        if self.k_tail is not None:
            if isinstance(c.keys, tuple):
                for p, t in zip(c.keys, self.k_tail):
                    p[..., s:e, :] = t[..., r : r + 1, :]
                for p, t in zip(c.values, self.v_tail):
                    p[..., s:e, :] = t[..., r : r + 1, :]
            else:
                c.keys[..., s:e, :] = self.k_tail[..., r : r + 1, :]
                c.values[..., s:e, :] = self.v_tail[..., r : r + 1, :]
        if self.idx_k_tail is not None and c._index_keys is not None:
            ls = (self.pre_idx + r) - int(c._index_base_offset)
            c._index_keys[:, ls : ls + 1] = self.idx_k_tail[:, r : r + 1]
            c._index_position_ids[..., ls : ls + 1] = self.idx_p_tail[..., r : r + 1]
        if (
            self.pooled_tail is not None
            and c._pooled_index_keys is not None
            and c._pooled_index_ratio
        ):
            ratio = c._pooled_index_ratio
            b_after = (self.pre_idx + r + 1) // ratio
            b_before = (self.pre_idx + r) // ratio
            if b_after > b_before:
                b = b_after - 1
                if self.pre_pool <= b < self.end_pool:
                    off = b - self.pre_pool
                    c._pooled_index_keys[:, b : b + 1] = self.pooled_tail[
                        :, off : off + 1
                    ]
                    c._pooled_index_offset = max(c._pooled_index_offset, b + 1)

    def restore_all(self) -> None:
        c = self.cache
        if self.is_batch:
            kv = c.kv_cache
            if self.k_tail is not None and kv.keys is not None:
                if isinstance(kv.keys, tuple):
                    for p, t in zip(kv.keys, self.k_tail):
                        p[..., self.pre_off : self.end_off, :] = t
                    for p, t in zip(kv.values, self.v_tail):
                        p[..., self.pre_off : self.end_off, :] = t
                else:
                    kv.keys[..., self.pre_off : self.end_off, :] = self.k_tail
                    kv.values[..., self.pre_off : self.end_off, :] = self.v_tail
            kv._idx = self.end_off
            kv.offset = mx.array(self.end_offset_arr)
            if self.idx_k_tail is not None and c._index_keys is not None:
                c._index_keys[:, self.pre_idx : self.end_idx] = self.idx_k_tail
                c._index_position_ids[..., self.pre_idx : self.end_idx] = (
                    self.idx_p_tail
                )
            c.index_offset = self.end_idx
            if self.p1_bank_snap is not None and c._pooled_bank is not None:
                c._pooled_bank.blocks = list(self.p1_bank_snap[0])
                c._pooled_bank.tokens = list(self.p1_bank_snap[1])
                if self.p1_bank_snap[2] is not None:
                    c._pooled_bank.keys = self.p1_bank_snap[2]
            return

        if self.k_tail is not None and c.keys is not None:
            if isinstance(c.keys, tuple):
                for p, t in zip(c.keys, self.k_tail):
                    p[..., self.pre_off : self.end_off, :] = t
                for p, t in zip(c.values, self.v_tail):
                    p[..., self.pre_off : self.end_off, :] = t
            else:
                c.keys[..., self.pre_off : self.end_off, :] = self.k_tail
                c.values[..., self.pre_off : self.end_off, :] = self.v_tail
        c.offset = self.end_off
        if self.idx_k_tail is not None and c._index_keys is not None:
            base = int(c._index_base_offset)
            ls = self.pre_idx - base
            le = self.end_idx - base
            c._index_keys[:, ls:le] = self.idx_k_tail
            c._index_position_ids[..., ls:le] = self.idx_p_tail
        c._index_offset = self.end_idx
        if self.pooled_tail is not None and c._pooled_index_keys is not None:
            c._pooled_index_keys[:, self.pre_pool : self.end_pool] = self.pooled_tail
            c._pooled_index_offset = self.end_pool


_DRAFT_FEATURES = {
    "qwen4_moe_text": "attention_input",
    "qwen4_exp_text": "stream_mean",
}


class Qwen4ExpModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.args = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            Qwen4ExpDecoderLayer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(config, use_combine=False)
        self.ssm_idx = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), 0
        )
        self.fa_idx = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), 0
        )
        self._ple_layer_ids = tuple(
            i for i, layer in enumerate(self.layers) if "ple" in layer
        )
        self.loop: Optional[LoopAdapter] = None

    def attach_loop(
        self,
        path,
        *,
        loop_cd_omega: float | None = None,
        loop_cd_ref: str | None = None,
    ) -> None:
        loop = LoopAdapter.from_dir(
            path, loop_cd_omega=loop_cd_omega, loop_cd_ref=loop_cd_ref
        )
        if loop.hc_count != self.args.hc_count or (
            loop.hidden_size != self.args.hidden_size
        ):
            raise ValueError(
                f"loop adapter is hc={loop.hc_count}x{loop.hidden_size}, model "
                f"is {self.args.hc_count}x{self.args.hidden_size}"
            )
        n = len(self.layers)
        if not (0 < loop.core_start < loop.core_end <= n):
            raise ValueError(
                f"loop core [{loop.core_start}, {loop.core_end}) outside "
                f"{n} layers"
            )
        installed = 0
        for kind in ("core", "coda"):
            for layer_idx, subs in loop.lora_sites(kind).items():
                layer = self.layers[layer_idx]
                for sub in sorted(subs):
                    parent, leaf = _loop_lora_target(layer, sub)
                    base = getattr(parent, leaf)
                    if isinstance(base, _LoopLoraProj):
                        base = base.base
                    setattr(
                        parent,
                        leaf,
                        _LoopLoraProj(base, loop, kind, layer_idx, sub),
                    )
                    installed += 1
        if installed:
            logger.info(
                "Attached %d loop LoRA sites (core passes 1..%d, coda)%s",
                installed,
                loop.num_passes - 1,
                "; sidecar also carries dflash bridges, which the MLX runtime "
                "does not use"
                if loop.dflash_bridges
                else "",
            )
        self.loop = loop
        self._omlx_loop_signature = loop.signature

    def _run_loop_segment(
        self,
        h,
        layers,
        caches,
        inputs,
        position_ids,
        target_verify,
        gdn_sink,
        ssm_mask_override,
        eager,
        defer_write,
        flush_write: bool = True,
        lora_scope: Optional[tuple[str, int, bool]] = None,
        layer_offset: int = 0,
        capture: Optional[set[int]] = None,
        draft_capture: bool = False,
        captured_by_id: Optional[dict[int, Any]] = None,
        skip_first_draft_capture: bool = False,
        dispatch_offset: int = 0,
    ):
        fa_cache = next(
            (c for layer, c in zip(layers, caches) if not layer.is_linear), None
        )
        lin_cache = next(
            (c for layer, c in zip(layers, caches) if layer.is_linear), None
        )
        fa_mask = (
            _create_qwen3_5_attention_mask(h, fa_cache)
            if fa_cache is not None
            else None
        )
        ssm_mask = (
            q35_language._create_qwen3_5_ssm_mask(h, lin_cache)
            if lin_cache is not None
            else None
        )
        if ssm_mask_override is not None:
            ssm_mask = ssm_mask_override
        write = None
        for index, (layer, layer_cache) in enumerate(zip(layers, caches)):
            phys_idx = layer_offset + index
            attn_sink = (
                []
                if (
                    draft_capture
                    and captured_by_id is not None
                    and capture
                    and not (skip_first_draft_capture and index == 0)
                    and (phys_idx - 1) in capture
                )
                else None
            )
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            token = _LOOP_LORA_SCOPE.set(lora_scope)
            try:
                h = layer(
                    h,
                    inputs,
                    mask=layer_mask,
                    cache=layer_cache,
                    position_ids=position_ids,
                    gdn_sink=gdn_sink,
                    target_verify=target_verify,
                    write=write,
                    defer_write=defer_write,
                    attention_sink=attn_sink,
                )
            finally:
                _LOOP_LORA_SCOPE.reset(token)
            if attn_sink:
                captured_by_id[phys_idx - 1] = attn_sink[0]
            if defer_write:
                h, write = h[0], h[1:]
            dispatch_idx = dispatch_offset + index
            if eager and (
                dispatch_idx < _EAGER_DISPATCH_WARMUP
                or dispatch_idx % _EAGER_DISPATCH_EVERY == 0
            ):
                mx.async_eval(h, *(write or ()))
            if (
                not draft_capture
                and captured_by_id is not None
                and capture
                and phys_idx in capture
            ):
                if write is None:
                    cap_mixed = self.hyper_connection_mixer(
                        h, target_verify=target_verify
                    )
                else:
                    cap_mixed, h = self.hyper_connection_mixer(
                        h, target_verify=target_verify, write=write
                    )
                    write = None
                captured_by_id[phys_idx] = cap_mixed
        if flush_write:
            if write is not None:
                h = _hc_write(h, *write)
            return h
        return h, write

    @staticmethod
    def _resolve_loop_cd_thinking_mask(
        cache: list[Any] | None, batch_size: int
    ) -> bool | mx.array | None:
        if not cache:
            return None
        carrier = next(
            (
                c
                for c in cache
                if c is not None and hasattr(c, "_loop_cd_thinking")
            ),
            None,
        )
        if carrier is None:
            return None
        flag = getattr(carrier, "_loop_cd_thinking", None)
        if flag is None:
            return None
        if isinstance(flag, bool):
            return flag
        if isinstance(flag, list):
            bools = [f is not False for f in flag]
            if all(bools):
                return True
            if not any(bools):
                return False
            if len(bools) == batch_size:
                return mx.array(bools, dtype=mx.bool_)
            return True
        return None

    def _looped_call(
        self,
        inputs,
        inputs_embeds,
        mask,
        cache,
        position_ids,
        capture_layer_ids,
        hidden_sink,
        gdn_sink,
        thinking_mask=None,
        **kwargs,
    ):
        del kwargs
        loop = self.loop
        if loop.cache_policy == "commit_p1":
            return self._looped_call_commit_p1(
                inputs,
                inputs_embeds,
                mask,
                cache,
                position_ids,
                capture_layer_ids,
                hidden_sink,
                gdn_sink,
                thinking_mask=thinking_mask,
            )
        cs, ce, T = loop.core_start, loop.core_end, loop.num_passes
        n_core = ce - cs
        prelude, core, coda = (
            self.layers[:cs],
            self.layers[cs:ce],
            self.layers[ce:],
        )
        n_cache = cs + T * n_core + len(coda)
        capture_list = list(capture_layer_ids) if capture_layer_ids else []
        capture = set(capture_list)
        n_phys = len(self.layers)
        for lid in capture:
            if lid < 0 or lid >= n_phys:
                raise ValueError(
                    f"capture_layer_id {lid} out of range for {n_phys} physical layers"
                )
        draft_capture = False
        if capture and self.args.model_type == "qwen4_moe_text":
            owner = getattr(self, "_omlx_mtp_prime_host", None)
            draft_capture = (
                owner is not None
                and getattr(owner(), "_omlx_drafter", None) is not None
            )
        captured_by_id: Optional[dict[int, Any]] = (
            {} if (hidden_sink is not None and capture) else None
        )
        if cache is None:
            cache = [None] * n_cache
        else:
            if len(cache) < n_cache:
                raise ValueError(
                    f"loop cache has {len(cache)} slots, expected {n_cache} "
                    f"(prelude {cs} + {T} x core {n_core} + coda {len(coda)})"
                )
            cache = cache[:n_cache]
            if any(getattr(c, "_speculation", None) is not None for c in cache):
                gdn_sink = []
        target_verify = gdn_sink is not None
        core_caches = [
            cache[cs + p * n_core : cs + (p + 1) * n_core] for p in range(T)
        ]
        coda_cache = cache[cs + T * n_core :]

        hidden_states = (
            self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        )
        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        row_exact = (
            target_verify
            and _row_exact_verify_armed()
            and hidden_states.ndim == 3
            and hidden_states.shape[0] == 1
            and hidden_states.shape[1] > 1
        )
        defer_write = hc_fused.write_enabled()
        eager = (
            _EAGER_DISPATCH
            and hidden_states.shape[0] * hidden_states.shape[1]
            <= _EAGER_DISPATCH_MAX_ROWS
        )
        ssm_mask_override = (
            mask if isinstance(mask, mx.array) and mask.ndim == 2 else None
        )
        if inputs is not None and self._ple_layer_ids:
            for index in self._ple_layer_ids:
                ple_embed = self.layers[index]["ple"].ple_embedding
                if index < cs:
                    ple_embed.schedule_host_inputs(inputs, cache[index])
                elif index < ce:
                    core_off = index - cs
                    for p in range(T):
                        ple_embed.schedule_host_inputs(
                            inputs, core_caches[p][core_off]
                        )
                else:
                    ple_embed.schedule_host_inputs(inputs, coda_cache[index - ce])

        hidden_states = self._run_loop_segment(
            hidden_states,
            prelude,
            cache[:cs],
            inputs,
            position_ids,
            target_verify,
            gdn_sink,
            ssm_mask_override,
            eager,
            defer_write,
            flush_write=True,
            layer_offset=0,
            capture=capture,
            draft_capture=draft_capture,
            captured_by_id=captured_by_id,
        )
        anchor = hidden_states

        core0_capture = (
            capture
            if T == 1
            else (
                {cs - 1}
                if (draft_capture and (cs - 1) in capture)
                else None
            )
        )
        m_prev = self._run_loop_segment(
            anchor,
            core,
            core_caches[0],
            inputs,
            position_ids,
            target_verify,
            gdn_sink,
            ssm_mask_override,
            eager,
            defer_write,
            flush_write=True,
            layer_offset=cs,
            capture=core0_capture,
            draft_capture=draft_capture,
            captured_by_id=captured_by_id,
            dispatch_offset=cs,
        )
        s0 = m_prev
        s_prev = m_prev
        for p in range(1, T):
            is_final_pass = p == T - 1
            out = loop.workspace_entry(p, anchor, m_prev, row_exact=row_exact)
            pass_caches = core_caches[p]
            fa_cache = next(
                (c for l, c in zip(core, pass_caches) if not l.is_linear), None
            )
            lin_cache = next(
                (c for l, c in zip(core, pass_caches) if l.is_linear), None
            )
            fa_mask = (
                _create_qwen3_5_attention_mask(out, fa_cache)
                if fa_cache is not None
                else None
            )
            ssm_mask = (
                q35_language._create_qwen3_5_ssm_mask(out, lin_cache)
                if lin_cache is not None
                else None
            )
            if ssm_mask_override is not None:
                ssm_mask = ssm_mask_override
            write = None
            for index, (layer, layer_cache) in enumerate(
                zip(core, pass_caches)
            ):
                phys_idx = cs + index
                if (cs + index) in loop.mixer_layers:
                    if write is not None:
                        out = _hc_write(out, *write)
                        write = None
                    out = loop.mixer(
                        p, cs + index, out, m_prev, row_exact=row_exact
                    )
                attn_sink = (
                    []
                    if (
                        is_final_pass
                        and draft_capture
                        and captured_by_id is not None
                        and capture
                        and index > 0
                        and (phys_idx - 1) in capture
                    )
                    else None
                )
                layer_mask = ssm_mask if layer.is_linear else fa_mask
                token = _LOOP_LORA_SCOPE.set(("core", p, row_exact))
                try:
                    out = layer(
                        out,
                        inputs,
                        mask=layer_mask,
                        cache=layer_cache,
                        position_ids=position_ids,
                        gdn_sink=gdn_sink,
                        target_verify=target_verify,
                        write=write,
                        defer_write=defer_write,
                        attention_sink=attn_sink,
                    )
                finally:
                    _LOOP_LORA_SCOPE.reset(token)
                if attn_sink:
                    captured_by_id[phys_idx - 1] = attn_sink[0]
                if defer_write:
                    out, write = out[0], out[1:]
                dispatch_idx = cs + p * n_core + index
                if eager and (
                    dispatch_idx < _EAGER_DISPATCH_WARMUP
                    or dispatch_idx % _EAGER_DISPATCH_EVERY == 0
                ):
                    mx.async_eval(out, *(write or ()))
                if (
                    is_final_pass
                    and not draft_capture
                    and captured_by_id is not None
                    and capture
                    and phys_idx in capture
                ):
                    if write is None:
                        cap_mixed = self.hyper_connection_mixer(
                            out, target_verify=target_verify
                        )
                    else:
                        cap_mixed, out = self.hyper_connection_mixer(
                            out, target_verify=target_verify, write=write
                        )
                        write = None
                    captured_by_id[phys_idx] = cap_mixed
            if write is not None:
                out = _hc_write(out, *write)
            s_prev = m_prev
            m_prev = out

        ref = s0 if loop.loop_cd_ref == "first" else s_prev
        eff_thinking_mask = (
            thinking_mask
            if thinking_mask is not None
            else self._resolve_loop_cd_thinking_mask(cache, m_prev.shape[0])
        )
        hidden_states = loop.apply_loop_cd(
            m_prev,
            ref,
            thinking_mask=eff_thinking_mask,
            row_exact=row_exact,
        )
        hidden_states, write = self._run_loop_segment(
            hidden_states,
            coda,
            coda_cache,
            inputs,
            position_ids,
            target_verify,
            gdn_sink,
            ssm_mask_override,
            eager,
            defer_write,
            flush_write=False,
            lora_scope=("coda", 0, row_exact),
            layer_offset=ce,
            capture=capture,
            draft_capture=draft_capture,
            captured_by_id=captured_by_id,
            dispatch_offset=cs + T * n_core,
        )

        mixed = None
        if write is not None:
            mixed, hidden_states = self.hyper_connection_mixer(
                hidden_states, target_verify=target_verify, write=write
            )

        if inputs_embeds is None and gdn_sink is None and not _MTP_ONE_ROW_STEP.get():
            host_ref = getattr(self, "_omlx_mtp_prime_host", None)
            host = host_ref() if host_ref is not None else None
            if host is not None:
                from omlx.patches.mlx_lm_mtp import prompt_priming

                if prompt_priming.capture_eligible(host, cache):
                    prompt_priming.maybe_capture(
                        host,
                        inputs,
                        hidden_states,
                        cache,
                    )

        if hidden_sink is not None and capture_layer_ids == []:
            # Lightning MTP consumes all residual streams before the final
            # mixer. Ordinary layer captures retain their mixed representation.
            hidden_sink.append(hidden_states)

        if mixed is None:
            mixed = self.hyper_connection_mixer(
                hidden_states, target_verify=target_verify
            )
        if (
            draft_capture
            and captured_by_id is not None
            and (n_phys - 1) in capture
        ):
            captured_by_id[n_phys - 1] = mixed
        if hidden_sink is not None and captured_by_id is not None:
            for lid in capture_list:
                hidden_sink.append(captured_by_id[lid])
        return mixed

    @staticmethod
    def _gather_gdn_pre_row_states(
        layer_cache: Any,
        pre_gdn_state: list[Any],
        active_rows: list[int],
        total_len: int,
    ) -> Any:
        """Build an ephemeral ArraysCache stacked across ``active_rows`` from
        each row's exact Pass-0 pre-step GDN state (zero recomputation)."""
        spec = getattr(layer_cache, "_speculation", None)
        records = spec["records"] if spec is not None else {}
        eph = ArraysCache(size=len(pre_gdn_state))
        for slot in range(len(pre_gdn_state)):
            init_arr = pre_gdn_state[slot]
            rec = records.get(slot)
            per_row = []
            sample = None
            for r in active_rows:
                if r == 0 or rec is None:
                    arr = init_arr
                elif rec[0] == "states":
                    arr = layer_cache._select_speculative_states(
                        rec, init_arr, [r], total_len
                    )
                elif rec[0] == "deferred":
                    _, d_start, d_final, d_len, d_resolve = rec
                    if r >= d_len:
                        arr = d_final
                    else:
                        arr = d_resolve(r)
                elif rec[0] == "window_pair":
                    _, prev_w, rows_w, width_w = rec
                    if r >= width_w:
                        arr = rows_w[:, r - width_w : r]
                    else:
                        arr = mx.concatenate([prev_w[:, r:], rows_w[:, :r]], axis=1)
                elif rec[0] == "replay":
                    from omlx.patches.qwen35_gdn_verify_fused import replay_state

                    _, r_start, r_rows, r_len, r_layer, r_final = rec
                    if r >= r_len:
                        arr = r_final
                    else:
                        arr = replay_state(
                            r_layer, r_start, r_rows, mx.array([r], dtype=mx.int32)
                        )
                else:
                    arr = layer_cache._select_speculative_window(rec, [r])
                if arr is not None and sample is None:
                    sample = arr
                per_row.append(arr)
            if sample is None:
                eph.cache[slot] = None
            else:
                filled = [
                    mx.zeros_like(sample) if a is None else a for a in per_row
                ]
                eph.cache[slot] = (
                    filled[0] if len(filled) == 1 else mx.concatenate(filled, axis=0)
                )
        return eph

    def _run_commit_p1_sparse_pass(
        self,
        p: int,
        out: mx.array,
        m_prev_act: mx.array,
        core: list[Any],
        core_caches: list[Any],
        pre_gdn_states: dict[int, list[Any]],
        pre_qsa_meta: dict[int, Any],
        qsa_snaps: dict[int, Any],
        active_rows: list[int],
        total_len: int,
        position_ids: Optional[mx.array],
        target_verify: bool,
        eager: bool,
        defer_write: bool,
        row_exact: bool,
        cs: int,
        n_core: int,
    ) -> mx.array:
        """Run one extra core pass (p >= 1) strictly on ``active_rows`` using
        each row's exact Pass-0 anchor KV and GDN state.

        Produces outputs identical to L=1 autoregressive commit_p1 decode while
        skipping all early-exited tokens across GDN, QSA, and MoE FFN.
        """
        loop = self.loop
        k_act = len(active_rows)
        use_tv = target_verify and k_act > 1
        write = None
        for index, (layer, layer_cache) in enumerate(zip(core, core_caches)):
            phys_idx = cs + index
            if phys_idx in loop.mixer_layers:
                if write is not None:
                    out = _hc_write(out, *write)
                    write = None
                out = loop.mixer(p, phys_idx, out, m_prev_act, row_exact=row_exact)
            mixed, hyper_input, injection_weights = layer["attn_hyper_connection"](
                out, target_verify=use_tv, write=write
            )
            if layer.is_linear:
                if layer_cache is not None:
                    eph = self._gather_gdn_pre_row_states(
                        layer_cache,
                        pre_gdn_states[index],
                        active_rows,
                        total_len,
                    )
                else:
                    eph = None
                # Batch active rows as (k_act, 1, H) for a single 1-step GDN kernel.
                mixed_b = mixed.transpose(1, 0, 2)
                branch_b = layer["linear_attn"](mixed_b, mask=None, cache=eph)
                branch = branch_b.transpose(1, 0, 2)
            else:
                meta = pre_qsa_meta.get(index)
                snap = qsa_snaps.get(index)
                self_attn = layer["self_attn"]
                if (
                    meta is not None
                    and snap is None
                    and not meta[0]
                    and self_attn.can_shadow_commit_p1_dense(
                        layer_cache, meta[1] + total_len
                    )
                ):
                    branch = self_attn.shadow_commit_p1_dense_forward(
                        mixed,
                        layer_cache,
                        meta[1],
                        total_len,
                        active_rows,
                        position_ids,
                        target_verify,
                    )
                elif (
                    meta is not None
                    and snap is not None
                    and not meta[0]
                    and self_attn.can_shadow_commit_p1_gathered(
                        layer_cache, meta[1] + total_len
                    )
                ):
                    branch = self_attn.shadow_commit_p1_gathered_forward(
                        mixed,
                        layer_cache,
                        snap,
                        meta[1],
                        total_len,
                        active_rows,
                        position_ids,
                        target_verify,
                    )
                elif snap is None or layer_cache is None:
                    branch = self_attn(
                        mixed,
                        mask=None,
                        cache=layer_cache,
                        position_ids=position_ids,
                        target_verify=use_tv,
                    )
                elif k_act == 1:
                    r = active_rows[0]
                    snap.rewind_to_row(r)
                    row_pos = (
                        None if position_ids is None else position_ids[..., r : r + 1]
                    )
                    branch = self_attn(
                        mixed,
                        mask=None,
                        cache=layer_cache,
                        position_ids=row_pos,
                        target_verify=False,
                    )
                    snap.restore_row(r)
                else:
                    branches = []
                    for pos_i, r in enumerate(active_rows):
                        snap.rewind_to_row(r)
                        row_pos = (
                            None
                            if position_ids is None
                            else position_ids[..., r : r + 1]
                        )
                        b_i = self_attn(
                            mixed[:, pos_i : pos_i + 1, :],
                            mask=None,
                            cache=layer_cache,
                            position_ids=row_pos,
                            target_verify=False,
                        )
                        snap.restore_row(r)
                        branches.append(b_i)
                    branch = mx.concatenate(branches, axis=1)

            mixed, hyper_input, injection_weights = layer["mlp_hyper_connection"](
                hyper_input,
                target_verify=use_tv,
                write=(branch, injection_weights),
            )
            mlp = layer["mlp"]
            branch = _VERIFIER._feed_forward(mlp, mixed) if use_tv else mlp(mixed)
            if defer_write:
                out, write = hyper_input, (branch, injection_weights)
            else:
                out = _hc_write(hyper_input, branch, injection_weights)
                write = None
            dispatch_idx = cs + p * n_core + index
            if eager and (
                dispatch_idx < _EAGER_DISPATCH_WARMUP
                or dispatch_idx % _EAGER_DISPATCH_EVERY == 0
            ):
                mx.async_eval(out, *(write or ()))
        if write is not None:
            out = _hc_write(out, *write)
        return out

    def _looped_call_commit_p1(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array],
        mask: Optional[mx.array],
        cache,
        position_ids: Optional[mx.array],
        capture_layer_ids,
        hidden_sink,
        gdn_sink,
        thinking_mask=None,
    ):
        """Recurrent-depth forward under 1x Pass-1 Anchor cache policy (`commit_p1`)
        with optional 4-stream HC pairwise unit-residual syndrome early exit."""
        loop = self.loop
        cs, ce = loop.core_start, loop.core_end
        n_core = ce - cs
        prelude, core, coda = (
            self.layers[:cs],
            self.layers[cs:ce],
            self.layers[ce:],
        )
        n_phys = len(self.layers)
        capture_list = list(capture_layer_ids) if capture_layer_ids else []
        capture = set(capture_list)
        for lid in capture:
            if lid < 0 or lid >= n_phys:
                raise ValueError(
                    f"capture_layer_id {lid} out of range for {n_phys} physical layers"
                )
        draft_capture = False
        if capture and self.args.model_type == "qwen4_moe_text":
            owner = getattr(self, "_omlx_mtp_prime_host", None)
            draft_capture = (
                owner is not None
                and getattr(owner(), "_omlx_drafter", None) is not None
            )
        captured_by_id: Optional[dict[int, Any]] = (
            {} if (hidden_sink is not None and capture) else None
        )
        if cache is None:
            cache = [None] * n_phys
        else:
            if len(cache) < n_phys:
                raise ValueError(
                    f"commit_p1 loop cache has {len(cache)} slots, expected {n_phys}"
                )
            cache = cache[:n_phys]
            if any(getattr(c, "_speculation", None) is not None for c in cache):
                gdn_sink = []
        target_verify = gdn_sink is not None
        core_caches = cache[cs:ce]
        coda_cache = cache[ce:]

        hidden_states = (
            self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        )
        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        B, L, _ = hidden_states.shape
        is_prefill = (not target_verify) and (L > 1)
        T = (
            loop.effective_prefill_passes()
            if is_prefill
            else loop.effective_num_passes()
        )
        row_exact = (
            target_verify
            and _row_exact_verify_armed()
            and hidden_states.ndim == 3
            and B == 1
            and L > 1
        )
        defer_write = hc_fused.write_enabled()
        eager = (
            _EAGER_DISPATCH
            and B * L <= _EAGER_DISPATCH_MAX_ROWS
        )
        ssm_mask_override = (
            mask if isinstance(mask, mx.array) and mask.ndim == 2 else None
        )
        if inputs is not None and self._ple_layer_ids:
            for index in self._ple_layer_ids:
                ple_embed = self.layers[index]["ple"].ple_embedding
                ple_embed.schedule_host_inputs(inputs, cache[index])

        # 1. Prelude (`0 .. cs - 1`)
        hidden_states = self._run_loop_segment(
            hidden_states,
            prelude,
            cache[:cs],
            inputs,
            position_ids,
            target_verify,
            gdn_sink,
            ssm_mask_override,
            eager,
            defer_write,
            flush_write=True,
            layer_offset=0,
            capture=capture,
            draft_capture=draft_capture,
            captured_by_id=captured_by_id,
        )
        anchor = hidden_states

        # 2. Pre-Pass-0 snapshots (zero-copy MLX array refs for GDN; offsets for QSA)
        pre_gdn_states: dict[int, list[Any]] = {}
        pre_qsa_meta: dict[int, Any] = {}
        gdn_need_states_set: list[Any] = []
        if T >= 2:
            want_gdn_states = target_verify and B == 1 and L > 1
            for idx, (layer, c) in enumerate(zip(core, core_caches)):
                if c is None:
                    continue
                if layer.is_linear:
                    pre_gdn_states[idx] = list(c.cache)
                    if want_gdn_states:
                        c._commit_p1_need_states = True
                        gdn_need_states_set.append(c)
                else:
                    pre_qsa_meta[idx] = _CommitP1QSASnap.record_pre(c)

        # 3. Core Pass 0 (`p = 0`) — commits the 1x Pass-1 Anchor state
        try:
            s_0 = self._run_loop_segment(
                anchor,
                core,
                core_caches,
                inputs,
                position_ids,
                target_verify,
                gdn_sink,
                ssm_mask_override,
                eager,
                defer_write,
                flush_write=True,
                layer_offset=cs,
                capture=capture if T == 1 else None,
                draft_capture=draft_capture,
                captured_by_id=captured_by_id,
                dispatch_offset=cs,
            )

            use_adapt = loop.adaptive_active() and T == 3
            tau1, tau2 = loop.syndrome_taus() if use_adapt else (0.0, 0.0)
            s_final = s_0
            s_penultimate = s_0

            if T <= 1:
                if not is_prefill:
                    loop.record_stats(p1=B * L, p2=0, p3=0)
            elif (
                B == 1
                and (L == 1 or target_verify)
                and not any(m[0] for m in pre_qsa_meta.values())
            ):
                # --- Fast decode (L=1) & per-row sparse MTP verify (L=2..16) ---
                # Pre-build gathered QSA snapshots lazily (empty when <=2048 dense)
                # so syn1 and tail copies resolve in ONE single GPU sync!
                qsa_snaps: dict[int, Any] = {}
                eval_tails: list[mx.array] = []
                for idx, meta in pre_qsa_meta.items():
                    c_qsa = core_caches[idx]
                    if not meta[0] and core[idx]["self_attn"].can_shadow_commit_p1_dense(
                        c_qsa, meta[1] + L
                    ):
                        continue
                    snap = _CommitP1QSASnap.capture_p1(c_qsa, meta)
                    qsa_snaps[idx] = snap
                    eval_tails.extend(snap.tail_arrays())

                if use_adapt:
                    syn1 = loop.syndrome_l27(s_0)
                    if eval_tails:
                        mx.eval(syn1, *eval_tails)
                    syn1_vals = syn1[0].tolist()
                    active1 = [r for r in range(L) if syn1_vals[r] > tau1]
                else:
                    if eval_tails:
                        mx.eval(eval_tails)
                    active1 = list(range(L))

                if not active1:
                    loop.record_stats(p1=L, p2=0, p3=0)
                    s_final = s_0
                else:
                    try:
                        # Pass 1 on ONLY active1 rows
                        if len(active1) == L:
                            anchor1, m_prev1 = anchor, s_0
                        else:
                            idx1_arr = mx.array(active1, dtype=mx.int32)
                            anchor1 = anchor[:, idx1_arr, :]
                            m_prev1 = s_0[:, idx1_arr, :]
                        out1 = loop.workspace_entry(
                            1, anchor1, m_prev1, row_exact=row_exact and len(active1) > 1
                        )
                        s1_act = self._run_commit_p1_sparse_pass(
                            1,
                            out1,
                            m_prev1,
                            core,
                            core_caches,
                            pre_gdn_states,
                            pre_qsa_meta,
                            qsa_snaps,
                            active1,
                            L,
                            position_ids,
                            target_verify,
                            eager,
                            defer_write,
                            row_exact and len(active1) > 1,
                            cs,
                            n_core,
                        )
                        s_penultimate = s1_act

                        # Decide Pass 2 active rows
                        if T < 3:
                            active2_sub = []
                        elif use_adapt:
                            syn2 = loop.syndrome_l27(s1_act)
                            syn2_vals = syn2[0].tolist()
                            active2_sub = [
                                j for j, v in enumerate(syn2_vals) if v > tau2
                            ]
                        else:
                            active2_sub = list(range(len(active1)))

                        n_p1 = L - len(active1)
                        n_p2 = len(active1) - len(active2_sub)
                        n_p3 = len(active2_sub)
                        loop.record_stats(p1=n_p1, p2=n_p2, p3=n_p3)

                        # Build final per-row result tensor
                        if not active2_sub:
                            if len(active1) == L:
                                s_final = s1_act
                            else:
                                rows_out = [
                                    s_0[:, r : r + 1, :] for r in range(L)
                                ]
                                for j, r in enumerate(active1):
                                    rows_out[r] = s1_act[:, j : j + 1, :]
                                s_final = mx.concatenate(rows_out, axis=1)
                        else:
                            active2 = [active1[j] for j in active2_sub]
                            if len(active2_sub) == len(active1):
                                anchor2, m_prev2 = anchor1, s1_act
                            else:
                                sub_arr = mx.array(active2_sub, dtype=mx.int32)
                                anchor2 = anchor1[:, sub_arr, :]
                                m_prev2 = s1_act[:, sub_arr, :]
                            out2 = loop.workspace_entry(
                                2,
                                anchor2,
                                m_prev2,
                                row_exact=row_exact and len(active2) > 1,
                            )
                            s2_act = self._run_commit_p1_sparse_pass(
                                2,
                                out2,
                                m_prev2,
                                core,
                                core_caches,
                                pre_gdn_states,
                                pre_qsa_meta,
                                qsa_snaps,
                                active2,
                                L,
                                position_ids,
                                target_verify,
                                eager,
                                defer_write,
                                row_exact and len(active2) > 1,
                                cs,
                                n_core,
                            )
                            if len(active2) == L:
                                s_final = s2_act
                            else:
                                rows_out = [
                                    s_0[:, r : r + 1, :] for r in range(L)
                                ]
                                for j, r in enumerate(active1):
                                    rows_out[r] = s1_act[:, j : j + 1, :]
                                for j, r in enumerate(active2):
                                    rows_out[r] = s2_act[:, j : j + 1, :]
                                s_final = mx.concatenate(rows_out, axis=1)
                    finally:
                        for snap in qsa_snaps.values():
                            snap.restore_all()
            else:
                # --- Prefill (L > 1, not verify) or multi-row batch (B > 1) ---
                done1 = None
                out_adapt = s_0
                run_extra = True
                if use_adapt:
                    syn1 = loop.syndrome_l27(s_0)
                    done1 = syn1 <= tau1
                    # For small batches (e.g. B>1 decode), check full convergence.
                    if L == 1 and bool(mx.all(done1).item()):
                        loop.record_stats(p1=B * L, p2=0, p3=0)
                        run_extra = False

                if run_extra:
                    p1_gdn_states = {
                        idx: list(core_caches[idx].cache)
                        for idx in pre_gdn_states
                    }
                    qsa_snaps = {}
                    eval_tails = []
                    for idx, meta in pre_qsa_meta.items():
                        snap = _CommitP1QSASnap.capture_p1(core_caches[idx], meta)
                        qsa_snaps[idx] = snap
                        eval_tails.extend(snap.tail_arrays())
                    if eval_tails:
                        mx.eval(eval_tails)

                    m_prev = s_0
                    done2 = None
                    # Pass 1..T-1 are scratch passes whose cache mutations are
                    # discarded in finally:. Suspend any active speculative
                    # transaction so ArraysCache.record_speculative_window only
                    # records the committed Pass-0 Anchor update.
                    saved_spec = {}
                    for idx in pre_gdn_states:
                        c_lin = core_caches[idx]
                        if getattr(c_lin, "_speculation", None) is not None:
                            saved_spec[idx] = c_lin._speculation
                            c_lin._speculation = None
                    try:
                        for p in range(1, T):
                            if p == T - 1:
                                s_penultimate = m_prev
                            # Rewind core caches to pre-Pass-0 state
                            for idx, pre_state in pre_gdn_states.items():
                                core_caches[idx].cache = list(pre_state)
                            for snap in qsa_snaps.values():
                                snap.rewind_to_pre()
                            out = loop.workspace_entry(
                                p, anchor, m_prev, row_exact=False
                            )
                            fa_cache = next(
                                (
                                    c
                                    for l, c in zip(core, core_caches)
                                    if not l.is_linear
                                ),
                                None,
                            )
                            lin_cache = next(
                                (
                                    c
                                    for l, c in zip(core, core_caches)
                                    if l.is_linear
                                ),
                                None,
                            )
                            fa_mask = (
                                _create_qwen3_5_attention_mask(out, fa_cache)
                                if fa_cache is not None
                                else None
                            )
                            ssm_mask = (
                                q35_language._create_qwen3_5_ssm_mask(out, lin_cache)
                                if lin_cache is not None
                                else None
                            )
                            if ssm_mask_override is not None:
                                ssm_mask = ssm_mask_override
                            write = None
                            for index, (layer, layer_cache) in enumerate(
                                zip(core, core_caches)
                            ):
                                phys_idx = cs + index
                                if phys_idx in loop.mixer_layers:
                                    if write is not None:
                                        out = _hc_write(out, *write)
                                        write = None
                                    out = loop.mixer(
                                        p, phys_idx, out, m_prev, row_exact=False
                                    )
                                layer_mask = (
                                    ssm_mask if layer.is_linear else fa_mask
                                )
                                out = layer(
                                    out,
                                    inputs,
                                    mask=layer_mask,
                                    cache=layer_cache,
                                    position_ids=position_ids,
                                    gdn_sink=None,
                                    target_verify=False,
                                    write=write,
                                    defer_write=defer_write,
                                    attention_sink=None,
                                )
                                if defer_write:
                                    out, write = out[0], out[1:]
                            if write is not None:
                                out = _hc_write(out, *write)
                            m_prev = out
                            if use_adapt:
                                if p == 1:
                                    syn2 = loop.syndrome_l27(m_prev)
                                    done2 = (~done1) & (syn2 <= tau2)
                                    out_adapt = mx.where(
                                        done2[..., None], m_prev, out_adapt
                                    )
                                    if L == 1 and bool(mx.all(done1 | done2).item()):
                                        m_prev = out_adapt
                                        break
                                elif p == 2:
                                    need3 = (~done1) & (~done2)
                                    out_adapt = mx.where(
                                        need3[..., None], m_prev, out_adapt
                                    )
                                    m_prev = out_adapt
                        s_final = m_prev
                    finally:
                        # Commit Pass-1 Anchor state back into core_caches
                        for idx, p1_state in p1_gdn_states.items():
                            core_caches[idx].cache = list(p1_state)
                        for idx, spec in saved_spec.items():
                            core_caches[idx]._speculation = spec
                        for snap in qsa_snaps.values():
                            snap.restore_all()
        finally:
            for c in gdn_need_states_set:
                c._commit_p1_need_states = False
            for idx in pre_qsa_meta:
                c = core_caches[idx]
                if hasattr(c, "_commit_p1_hold_compact"):
                    c._commit_p1_hold_compact = False

        # 4. Optional LoopCD-Hidden
        ref = s_0 if loop.loop_cd_ref == "first" else s_penultimate
        eff_thinking_mask = (
            thinking_mask
            if thinking_mask is not None
            else self._resolve_loop_cd_thinking_mask(cache, s_final.shape[0])
        )
        hidden_states = loop.apply_loop_cd(
            s_final,
            ref,
            thinking_mask=eff_thinking_mask,
            row_exact=row_exact,
        )

        # 5. Coda (`ce .. n_phys - 1`) + final mixer
        hidden_states, write = self._run_loop_segment(
            hidden_states,
            coda,
            coda_cache,
            inputs,
            position_ids,
            target_verify,
            gdn_sink,
            ssm_mask_override,
            eager,
            defer_write,
            flush_write=False,
            lora_scope=("coda", 0, row_exact),
            layer_offset=ce,
            capture=capture,
            draft_capture=draft_capture,
            captured_by_id=captured_by_id,
            dispatch_offset=cs + T * n_core,
        )

        mixed = None
        if write is not None:
            mixed, hidden_states = self.hyper_connection_mixer(
                hidden_states, target_verify=target_verify, write=write
            )

        if inputs_embeds is None and gdn_sink is None and not _MTP_ONE_ROW_STEP.get():
            host_ref = getattr(self, "_omlx_mtp_prime_host", None)
            host = host_ref() if host_ref is not None else None
            if host is not None:
                from omlx.patches.mlx_lm_mtp import prompt_priming

                if prompt_priming.capture_eligible(host, cache):
                    prompt_priming.maybe_capture(
                        host,
                        inputs,
                        hidden_states,
                        cache,
                    )

        if hidden_sink is not None and capture_layer_ids == []:
            hidden_sink.append(hidden_states)

        if mixed is None:
            mixed = self.hyper_connection_mixer(
                hidden_states, target_verify=target_verify
            )
        if (
            draft_capture
            and captured_by_id is not None
            and (n_phys - 1) in capture
        ):
            captured_by_id[n_phys - 1] = mixed
        if hidden_sink is not None and captured_by_id is not None:
            for lid in capture_list:
                hidden_sink.append(captured_by_id[lid])
        return mixed

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        position_ids: Optional[mx.array] = None,
        capture_layer_ids=None,
        hidden_sink=None,
        gdn_sink=None,
        **kwargs,
    ):
        thinking_mask = kwargs.pop("thinking_mask", None)
        del kwargs
        if self.loop is not None:
            return self._looped_call(
                inputs,
                inputs_embeds,
                mask,
                cache,
                position_ids,
                capture_layer_ids,
                hidden_sink,
                gdn_sink,
                thinking_mask=thinking_mask,
            )
        if cache is not None and any(
            getattr(c, "_speculation", None) is not None for c in cache
        ):
            gdn_sink = []
        hidden_states = (
            self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        )
        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        if cache is None:
            cache = [None] * len(self.layers)
        for layer_cache in cache:
            if hasattr(layer_cache, "_qwen3_5_decode_left_padding"):
                delattr(layer_cache, "_qwen3_5_decode_left_padding")

        fa_cache = cache[self.fa_idx]
        fa_masks = {
            type(fa_cache): _create_qwen3_5_attention_mask(hidden_states, fa_cache)
        }
        ssm_mask = q35_language._create_qwen3_5_ssm_mask(
            hidden_states, cache[self.ssm_idx]
        )
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            ssm_mask = mask

        capture = set(capture_layer_ids or [])
        draft_capture = None
        if capture and self.args.model_type in _DRAFT_FEATURES:
            owner = getattr(self, "_omlx_mtp_prime_host", None)
            if owner is not None and getattr(owner(), "_omlx_drafter", None) is not None:
                draft_capture = _DRAFT_FEATURES[self.args.model_type]
        target_verify = gdn_sink is not None
        # Each layer's tail residual write stays pending and is applied inside
        # the next hyper-connection norm; ``hidden_states`` is the residual
        # before it.
        defer_write = hc_fused.write_enabled()
        # Every layer keeps the residual's leading (batch, rows) dims.
        eager = (
            _EAGER_DISPATCH
            and hidden_states.shape[0] * hidden_states.shape[1]
            <= _EAGER_DISPATCH_MAX_ROWS
        )
        if inputs is not None:
            for index in self._ple_layer_ids:
                self.layers[index]["ple"].ple_embedding.schedule_host_inputs(
                    inputs, cache[index]
                )
        write = None
        block = hidden_states
        layout = packed_rows.current()
        if layout is not None:
            hidden_states = layout.pack(hidden_states)[None]
        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            if layer.is_linear:
                layer_mask = ssm_mask
            else:
                if type(layer_cache) not in fa_masks:
                    fa_masks[type(layer_cache)] = _create_qwen3_5_attention_mask(
                        block, layer_cache
                    )
                layer_mask = fa_masks[type(layer_cache)]
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=layer_cache,
                position_ids=position_ids,
                gdn_sink=gdn_sink,
                target_verify=target_verify,
                write=write,
                defer_write=defer_write,
                attention_sink=(
                    hidden_sink
                    if draft_capture == "attention_input" and index - 1 in capture
                    else None
                ),
            )
            if defer_write:
                hidden_states, write = hidden_states[0], hidden_states[1:]
            reads = moe_verify_gather.pending_reads.get()
            if (
                eager
                and (reads is None or reads.slots is None)
                and (
                    index < _EAGER_DISPATCH_WARMUP
                    or index % _EAGER_DISPATCH_EVERY == 0
                )
            ):
                mx.async_eval(hidden_states, *(write or ()))
            if hidden_sink is not None and draft_capture == "stream_mean" and index in capture:
                completed = hidden_states if write is None else _hc_write(hidden_states, *write)
                hidden_sink.append(
                    completed.reshape(
                        *completed.shape[:-1], self.args.hc_count, -1
                    ).mean(axis=-2)
                )
            if hidden_sink is not None and not draft_capture and index in capture:
                if write is None:
                    mixed = self.hyper_connection_mixer(
                        hidden_states, target_verify=target_verify
                    )
                else:
                    mixed, hidden_states = self.hyper_connection_mixer(
                        hidden_states, target_verify=target_verify, write=write
                    )
                    write = None
                hidden_sink.append(mixed)

        mixed = None
        if write is not None:
            # The final mixer applies the last write and returns the residual.
            mixed, hidden_states = self.hyper_connection_mixer(
                hidden_states, target_verify=target_verify, write=write
            )

        if inputs_embeds is None and gdn_sink is None and not _MTP_ONE_ROW_STEP.get():
            host_ref = getattr(self, "_omlx_mtp_prime_host", None)
            host = host_ref() if host_ref is not None else None
            if host is not None:
                from omlx.patches.mlx_lm_mtp import prompt_priming

                if prompt_priming.capture_eligible(host, cache):
                    prompt_priming.maybe_capture(
                        host,
                        inputs,
                        hidden_states,
                        cache,
                    )

        if hidden_sink is not None and capture_layer_ids == []:
            # Lightning MTP consumes all residual streams before the final
            # mixer. Ordinary layer captures retain their mixed representation.
            hidden_sink.append(hidden_states)

        if mixed is None:
            mixed = self.hyper_connection_mixer(
                hidden_states, target_verify=target_verify
            )
        if (
            draft_capture == "attention_input"
            and len(self.layers) - 1 in capture
            and hidden_sink is not None
        ):
            hidden_sink.append(mixed)
        return mixed


class Qwen4ExpMTPModule(nn.Module):
    """Embedded one-layer draft head for Qwen4 Lightning MTP."""

    def __init__(self, args: TextConfig):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_hidden_size = self.hc_count * self.hidden_size
        self.pre_fc_norm_embedding = Qwen4ExpRMSNorm(
            self.hidden_size,
            eps=args.rms_norm_eps,
        )
        self.pre_fc_norm_hidden = Qwen4ExpRMSNorm(
            hc_hidden_size,
            eps=args.rms_norm_eps,
        )
        self.fc_embedding = nn.Linear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
        )
        self.fc_hidden = nn.Linear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
        )

        layer_config = replace(
            args,
            num_hidden_layers=1,
            num_experts=(
                args.mtp_num_experts
                if args.mtp_num_experts is not None
                else args.num_experts
            ),
            num_experts_per_tok=(
                args.mtp_num_experts_per_tok
                if args.mtp_num_experts_per_tok is not None
                else args.num_experts_per_tok
            ),
            layer_types=["qwen_sparse_attention"],
            full_attention_interval=1,
            ple_layer_ids=[],
        )
        self.layers = [Qwen4ExpDecoderLayer(layer_config, layer_idx=0)]
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(
            layer_config,
            use_combine=False,
        )

    def fuse_inputs(
        self,
        token_embeddings: mx.array,
        hidden_states: mx.array,
    ) -> mx.array:
        expected_width = self.hc_count * self.hidden_size
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.reshape(
                *hidden_states.shape[:-2],
                expected_width,
            )
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != expected_width:
            raise ValueError(
                "Qwen4 Lightning MTP expects hidden shape "
                "[batch, tokens, hc_count * hidden_size]."
            )

        projected_embedding = self.fc_embedding(
            self.pre_fc_norm_embedding(token_embeddings)
        )
        hidden_streams = self.pre_fc_norm_hidden(hidden_states).reshape(
            *hidden_states.shape[:-1],
            self.hc_count,
            self.hidden_size,
        )
        projected_hidden = self.fc_hidden(hidden_streams)
        return (projected_embedding[..., None, :] + projected_hidden).reshape(
            hidden_states.shape
        )

    def __call__(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        embed_tokens,
        cache=None,
    ) -> tuple[mx.array, mx.array]:
        hidden_states = self.fuse_inputs(
            embed_tokens(next_token_ids),
            hidden_states,
        )
        if cache is None:
            cache = [None] * len(self.layers)
        if cache and isinstance(cache[0], BatchQSAKVCache):
            # Head history can have different left padding after every fold.
            # Keep the full mask through sparse selection and chained decode.
            mask = cache[0].make_mask(hidden_states.shape[1], return_array=True)
        else:
            mask = _create_qwen3_5_attention_mask(
                hidden_states,
                cache[0] if cache else None,
            )
        # Fused mRoPE indexes position IDs per batch row.
        offset = cache[0].offset if cache and cache[0] is not None else 0
        positions = mx.maximum(mx.array(offset), 0).reshape(-1, 1)
        positions = positions + mx.arange(hidden_states.shape[1])[None]
        position_ids = mx.broadcast_to(positions, hidden_states.shape[:2])
        defer_write = hc_fused.write_enabled()
        write = None
        for layer, layer_cache in zip(self.layers, cache):
            hidden_states = layer(
                hidden_states,
                next_token_ids,
                mask=mask,
                cache=layer_cache,
                position_ids=position_ids,
                write=write,
                defer_write=defer_write,
            )
            if defer_write:
                hidden_states, write = hidden_states[0], hidden_states[1:]
        if write is not None:
            # The mixer applies the last write and returns (mixed, residual).
            return self.hyper_connection_mixer(hidden_states, write=write)
        return self.hyper_connection_mixer(hidden_states), hidden_states


_SAMPLED_MULTI_ROW_FROM = (
    6 if is_nax_available() or 0 < get_apple_gpu_generation() < 15 else math.inf
)


class LanguageModel(Qwen3_5LanguageModel):
    _omlx_mtp_multi_request = True
    _omlx_mtp_batch_rollback = True
    # Lightning MTP verify rows reproduce one-row decode arithmetic, so
    # greedy MTP output equals MTP-off output (batch_generator._row_exact_verify).
    _omlx_mtp_row_exact_verify = True
    @property
    def _omlx_mtp_wide_copy_rows(self) -> int:
        env = os.environ.get("OMLX_QWEN4_WIDE_COPY_ROWS")
        if env is not None:
            return max(16, int(env))
        inner = getattr(self, "model", None)
        if _PLE_RUNTIME_MODE == "mmap" or getattr(inner, "loop", None) is not None:
            return 16
        return 512

    def __init__(self, args: TextConfig, config: ModelConfig = None):
        nn.Module.__init__(self)
        self.args = args
        self.config = config
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args)
        self.model._omlx_mtp_prime_host = weakref.ref(self)
        self._position_ids = None
        self._rope_deltas = None
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self):
        held = self.model.layers
        loop = self.model.loop
        if loop is None or loop.cache_policy == "commit_p1":
            return held
        # Each extra core pass gets its own cache slot, so the layer list
        # repeats the core span once per pass.
        cs, ce = loop.core_start, loop.core_end
        return held[:cs] + held[cs:ce] * loop.num_passes + held[ce:]

    def get_rope_index(
        self, input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None
    ):
        # mlx-vlm: reads vision_config.spatial_merge_size before checking for media.
        if self.config.vision_config is not None:
            return super().get_rope_index(
                input_ids, image_grid_thw, video_grid_thw, attention_mask
            )
        batch, length = input_ids.shape
        if attention_mask is None:
            positions = mx.broadcast_to(mx.arange(length)[None], (batch, length))
            return positions, mx.zeros((batch, 1), dtype=input_ids.dtype)
        positions = mx.cumsum(attention_mask.astype(mx.int64), axis=-1) - 1
        deltas = (
            positions.max(axis=-1, keepdims=True)
            + 1
            - attention_mask.sum(axis=-1, keepdims=True)
        )
        return mx.where(attention_mask == 0, mx.ones_like(positions), positions), deltas

    def bind_mtp_owner(self, owner) -> None:
        """Reference a root-level Lightning MTP head without double registration."""
        self._omlx_qwen4_mtp_owner = weakref.ref(owner)
        self._enable_mtp_decode_markers()

    def _enable_mtp_decode_markers(self) -> None:
        from omlx.patches.mlx_lm_mtp import get_mtp_depth, is_mtp_depth_fixed

        self._omlx_mtp_decode_enabled = True
        self._omlx_mtp_chain = True
        self._omlx_mtp_depth = get_mtp_depth()
        self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()
        self._omlx_mtp_head_prenorm = True

    def get_mtp_module(self):
        module = getattr(self, "mtp", None)
        if module is not None:
            return module
        owner_ref = getattr(self, "_omlx_qwen4_mtp_owner", None)
        owner = owner_ref() if owner_ref is not None else None
        return getattr(owner, "mtp", None) if owner is not None else None

    def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        return_hidden = bool(kwargs.get("return_hidden", False))
        mtp_capture = return_hidden and kwargs.get("capture_layer_ids") is None
        drafter = getattr(self, "_omlx_drafter", None)
        scope = getattr(drafter, "scope_uids", None)
        observe = (
            scope
            and not return_hidden
            and kwargs.get("capture_layer_ids") is None
            and inputs is not None
            and tuple(inputs.shape) == (len(scope), 1)
        )
        if observe:
            kwargs["capture_layer_ids"] = list(drafter.target_layer_ids)
        elif mtp_capture:
            kwargs["capture_layer_ids"] = []
        verify = return_hidden and (mtp_capture or drafter is not None)
        text_ids = inputs_embeds is None and inputs is not None
        single_token = text_ids and tuple(inputs.shape) == (1, 1)
        batched_decode = (
            text_ids
            and cache is not None
            and inputs.shape[0] > 1
            and (inputs.shape[1] == 1 or mtp_capture)
        )
        # One-row windows (the activation step, depth-0 cycles) have no draft to
        # reject, so they run the serial decode step rather than a verify forward.
        one_row_step = (
            verify
            and single_token
            and cache is not None
            and not any(getattr(c, "_speculation", None) is not None for c in cache)
        )
        transaction = (
            start_speculative_cache(cache or [], inputs.shape[1])
            if verify and not one_row_step
            else None
        )
        step = _MTP_ONE_ROW_STEP.set(True) if one_row_step else None
        try:
            with (
                half_products.scope(0 if inputs is None else inputs.shape[-1]),
                moe_verify_gather.read_scope(
                    single_token or batched_decode or _row_exact_verify_armed()
                ),
            ):
                output = super().__call__(inputs, inputs_embeds, mask, cache, **kwargs)
            if observe:
                drafter.observe(scope, output.hidden_states)
            if mtp_capture and output.hidden_states:
                output.hidden_states = [output.hidden_states[0]]
            output.gdn_states = transaction
            return output
        except BaseException:
            if transaction is not None:
                transaction.abort()
                self._discard_ple_snapshots(cache or [])
            raise
        finally:
            if step is not None:
                _MTP_ONE_ROW_STEP.reset(step)

    def ple_gathers_ahead(self) -> bool:
        """True when an SSD-backed PLE table gathers rows one prefill chunk ahead."""
        for layer in self.model.layers:
            ple = getattr(layer, "ple", None)
            if ple is not None and getattr(ple.ple_embedding.ngram_embedding, "prefetch", None) is not None:
                return True
        return False

    def prefetch_ple(self, next_ids: mx.array, current_ids: mx.array) -> None:
        """Start gathering the next prefill chunk's PLE rows while ``current_ids`` runs."""
        for layer in self.model.layers:
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            embedding = ple.ple_embedding
            if getattr(embedding.ngram_embedding, "prefetch", None) is None:
                continue
            fill = mx.full(
                (current_ids.shape[0], embedding.context_len),
                embedding.eos_token_id,
                dtype=mx.int64,
            )
            history = mx.concatenate([fill, current_ids.astype(mx.int64)], axis=-1)
            embedding.prefetch(next_ids, history[:, -embedding.context_len :])
            if not getattr(self, "_ple_lookahead_logged", False):
                self._ple_lookahead_logged = True
                logger.info("PLE gather-ahead active: next prefill chunk rows are gathered during the current chunk")

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        mtp_cache,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        mtp = self.get_mtp_module()
        if mtp is None:
            raise RuntimeError(
                "Qwen4 Lightning MTP forward called without an attached head."
            )
        mtp_output, hc_hidden = mtp(
            hidden_states,
            next_token_ids,
            self.model.embed_tokens,
            mtp_cache,
        )
        logits_source = mtp_output
        if logits_keep and logits_source.shape[1] > logits_keep:
            logits_source = logits_source[:, -logits_keep:, :]
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(logits_source)
        else:
            logits = self.lm_head(logits_source)
        if return_hidden:
            return logits, hc_hidden
        return logits

    # Logits are lm_head(mixer output); draft chains may score candidates themselves.
    mtp_forward._omlx_lm_head_logits = True
    # The head reads only its own cache, so it can draft before the backbone commit.
    mtp_forward._omlx_head_cache_only = True

    def make_mtp_cache(self):
        mtp = self.get_mtp_module()
        if mtp is None:
            return []
        if (
            os.environ.get("OMLX_MTP_KV_Q4", "1") != "0"
            and self.args.head_dim % 64 == 0
        ):
            return [QSAQuantizedKVCache(group_size=64, bits=4) for _ in mtp.layers]
        return [QSAKVCache() for _ in mtp.layers]

    def _omlx_mtp_sampled_multi_row(self, rows: int, cache) -> bool:
        if rows < _SAMPLED_MULTI_ROW_FROM:
            return False
        # Invariant: attention over gathered blocks computes the rows past a live window.
        kv = cache[self.model.fa_idx]
        attention = self.model.layers[self.model.fa_idx]["self_attn"]
        return (
            not live_rows.active(rows)
            or kv.offset + rows <= self.args.indexer_budget
            or attention._reads_blocks_in_place(kv)
        )

    prefills_last_token = True

    def make_cache(self):
        caches = []
        for layer in self.layers:
            if layer.is_linear:
                caches.append(ArraysCache(size=4 if "ple" in layer else 2))
            else:
                caches.append(QSAKVCache())
        return caches

    @staticmethod
    def _normalize_accepted_counts(accepted):
        if isinstance(accepted, int):
            return [accepted]
        if isinstance(accepted, mx.array):
            return [int(value) for value in accepted.reshape(-1).tolist()]
        return [int(value) for value in accepted]

    @staticmethod
    def _discard_ple_snapshots(caches):
        for cache in caches:
            if getattr(cache, "_qwen4_exp_ple_speculative_state", None) is not None:
                cache._qwen4_exp_ple_speculative_state = None

    @staticmethod
    def _validate_ple_snapshot(snapshot, accepted_values):
        batch, window = snapshot.input_ids.shape
        if len(accepted_values) not in (1, batch):
            raise ValueError(
                "PLE speculative rollback accepted count does not match batch size"
            )
        if any(value < 0 or value >= window for value in accepted_values):
            raise ValueError(
                "PLE speculative rollback accepted count is outside the verify window"
            )

    @staticmethod
    def _restore_ple_state(cache, snapshot, accepted_values):
        batch = snapshot.input_ids.shape[0]
        values = accepted_values * batch if len(accepted_values) == 1 else accepted_values
        accepted_array = mx.array(values, dtype=mx.int32)
        retained = accepted_array + 1

        history_len = snapshot.history.shape[1]
        history = mx.concatenate([snapshot.history, snapshot.input_ids], axis=1)
        history_positions = retained[:, None] + mx.arange(
            history_len, dtype=mx.int32
        )[None, :]
        cache[3] = mx.contiguous(
            mx.take_along_axis(history, history_positions, axis=1)
        )

        state_len = snapshot.conv_state.shape[1]
        if state_len:
            conv_input = mx.concatenate(
                [snapshot.conv_state, snapshot.conv_inputs], axis=1
            )
            conv_positions = retained[:, None] + mx.arange(
                state_len, dtype=mx.int32
            )[None, :]
            conv_positions = mx.broadcast_to(
                conv_positions[..., None],
                (batch, state_len, snapshot.conv_state.shape[-1]),
            )
            cache[2] = mx.contiguous(
                mx.take_along_axis(conv_input, conv_positions, axis=1)
            )

    @staticmethod
    def packs_rows(cache) -> bool:
        """Whether a verify may give each request its own number of rows."""
        return all(isinstance(c, (ArraysCache, BatchQSAKVCache)) for c in cache)

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        """Restore PLE state to the accepted prefix after inherited rollback."""
        accepted_values = self._normalize_accepted_counts(accepted)

        pending = []
        try:
            for cache in caches:
                snapshot = getattr(cache, "_qwen4_exp_ple_speculative_state", None)
                if snapshot is None:
                    continue
                self._validate_ple_snapshot(snapshot, accepted_values)
                pending.append((cache, snapshot))
            result = super().rollback_speculative_cache(
                caches, gdn_states, accepted, block_size
            )
            for cache, snapshot in pending:
                self._restore_ple_state(cache, snapshot, accepted_values)
            return result
        finally:
            self._discard_ple_snapshots(caches)
