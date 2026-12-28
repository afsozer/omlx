# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: N803, N806
"""Route Qwen3.5/3.6/4 Gated DeltaNet prefill to an optimized Metal kernel.

Default route (``_IMPL = "auto"``): chooses between upstream
``gated_delta_blocks`` (matrix products over blocks of 16 rows for ``B==1``),
``mx.fast.gated_delta_update`` (MLX native NAX kernel for long ``bf16``/``fp16``
prefill when ``T >= _NAX_MIN_T``), and ``gated_delta_pipelined`` (the exact
sequential recurrence with 8 lanes per value row, 16-row threadgroups and a
software-pipelined, unrolled 12-token block). Layouts that those do not cover
run ``gated_delta_blocked_seq``. All assume 128-wide heads, so the route only
engages for Dk = Dv = 128.

Optional route (``_IMPL = "chunked"``): the FLA chunked WY-representation
kernels — accuracy-validated but slower than the stock kernel E2E; kept for
future iteration.

This rebinds ``gated_delta_update`` in ``mlx_vlm.models.qwen3_5.language`` for
scalar-gated prefill with T >= ``_MIN_T``. Decode (T==1) and
masked/vectorized paths keep the original kernel.
"""

import logging
import os

import mlx.core as mx

from omlx.custom_kernels.attention.gated_delta_blocks import gated_delta_blocks

logger = logging.getLogger(__name__)

_PATCHED = False
# Prefill kernel: "auto" | "blocks" | "nax" | "pipelined" | "blocked_seq" | "chunked".
_IMPL = "auto"
# Minimum prefill length that takes the Metal kernel.
_MIN_T = 64
# Minimum prefill length where MLX native NAX kernel outperforms pipelined.
_NAX_MIN_T = 2048
# Head pairs (Hk, Hv) covered by upstream metal/gated_delta_update.cpp.
_NAX_SUPPORTED_HEADS = frozenset(
    {(16, 16), (16, 32), (16, 48), (16, 64), (24, 24), (32, 32)}
)


def _can_use_mlx_nax(q, v, min_t: int) -> bool:
    """Return True when upstream ``mx.fast.gated_delta_update`` supports this prefill."""
    q_dtype = getattr(q, "dtype", None)
    return (
        hasattr(mx.fast, "gated_delta_update")
        and q.shape[1] >= min_t
        and (q.shape[2], v.shape[2]) in _NAX_SUPPORTED_HEADS
        and (q_dtype is None or q_dtype != mx.float32)
    )


def apply_qwen35_gdn_prefill_patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return True
    if not mx.metal.is_available():
        return False

    try:
        from mlx_vlm.models.qwen3_5 import gated_delta as gd
        from mlx_vlm.models.qwen3_5 import language as lang
    except ImportError:
        logger.debug("mlx_vlm qwen3_5 not importable; GDN prefill patch skipped")
        return False

    original = gd.gated_delta_update

    from omlx.custom_kernels.attention.gated_delta import (
        gated_delta_blocked_seq,
        gated_delta_chunked_metal,
        gated_delta_pipelined,
    )

    kernels = {
        "blocks": gated_delta_blocks,
        "pipelined": gated_delta_pipelined,
        "chunked": gated_delta_chunked_metal,
        "blocked_seq": gated_delta_blocked_seq,
    }
    impl = os.environ.get("OMLX_GDN_PREFILL_IMPL", _IMPL).strip().lower()
    nax_min_t = int(os.environ.get("OMLX_GDN_NAX_MIN_T", _NAX_MIN_T))
    fast_prefill = (
        kernels["blocks"] if impl in ("auto", "nax") else kernels[impl]
    )

    def gated_delta_update_metal(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state=None,
        mask=None,
        use_kernel=True,
        state_steps=None,
        cache=None,
        cache_index=1,
    ):
        if cache is not None or state_steps is not None:
            return original(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                state,
                mask,
                use_kernel=use_kernel,
                state_steps=state_steps,
                cache=cache,
                cache_index=cache_index,
            )
        if (
            use_kernel
            and mask is None
            and q.shape[1] >= _MIN_T
            # Both the chunked kernel (A) and the default blocked_seq
            # kernel (S) hard-assume Dk=128/Dv=128 internally; this gate
            # used to admit any multiple of 16/32, which would silently
            # misbehave rather than error on other head dims that satisfy
            # the modulus but not the hard-coded 128 assumption.
            # See docs/qwen35-hardening-and-optimization.md E2.
            and q.shape[-1] == 128
            and v.shape[-1] == 128
            and a.ndim == 3  # scalar per-head gating
        ):
            g, beta = gd._compute_g_beta(A_log, a, b, dt_bias)
            if (impl == "auto" and _can_use_mlx_nax(q, v, nax_min_t)) or (
                impl == "nax" and _can_use_mlx_nax(q, v, _MIN_T)
            ):
                out = mx.fast.gated_delta_update(
                    q, k, v, g, beta, initial_state=state
                )
                return out[0], out[1]
            return fast_prefill(q, k, v, g, beta, state)
        return original(
            q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=use_kernel
        )

    lang.gated_delta_update = gated_delta_update_metal
    gd.gated_delta_update = gated_delta_update_metal
    _PATCHED = True
    logger.info(
        "Qwen3.5/3.6/4 GDN prefill kernel patch applied (Metal, impl=%s, min_t=%d, nax_min_t=%d)",
        impl,
        _MIN_T,
        nax_min_t,
    )
    return True


def apply_qwen35_gdn_chunked_patch() -> bool:
    """Backward-compatible name for older callers/configuration."""
    return apply_qwen35_gdn_prefill_patch()
