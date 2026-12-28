# SPDX-License-Identifier: Apache-2.0
"""Online rank-16 fast-weight residual adapter for DFlash-2 CandidateSelector.

Adds a tiny per-request/session low-rank residual ``Delta_z = B @ (A @ h)`` to
``CandidateSelector.hidden_projection(h)`` before scoring bilinear predecessor /
successor edges. ``A`` is a fixed scaled orthonormal/random projection
``[rank, hidden_size]`` (BF16, ~213 KB at D=6656, r=16) and ``B`` is initialized
to exact zero ``[rank_out, rank]`` (FP32, 16 KB at R=256, r=16), so behavior at
step 0 is 100% bit-identical to stock DFlash-2.

On each rejected first draft position, the target 30B model has already
computed ``target_top1_token`` for free. A single margin/logistic contrastive
rank-1 update steers ``B`` toward ``target_top1`` and away from
``rejected_draft`` with L2-norm clamping, weight decay, and NaN/Inf guards.
Because the target model always verifies every proposal, output remains
100% lossless.

Feature-flagged behind ``OMLX_DFLASH_FAST_WEIGHT=1`` (default ``0``).
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

_DEFAULT_RANK = 16
_DEFAULT_LR = 0.08
_DEFAULT_DECAY = 0.005
_DEFAULT_MAX_NORM = 4.0
_DEFAULT_DELTA_CLIP = 2.0
_DEFAULT_MARGIN = 1.0
_DEFAULT_MAX_STATES = 8


def enabled() -> bool:
    val = os.environ.get("OMLX_DFLASH_FAST_WEIGHT", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def _build_fixed_basis(hidden_size: int, rank: int, seed: int = 1337) -> mx.array:
    """Deterministic unit-variance random projection ``[rank, hidden_size]``."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((rank, hidden_size), dtype=np.float32)
    # Orthogonalize rows via QR when feasible so rank directions stay independent.
    if hidden_size >= rank:
        q, _ = np.linalg.qr(mat.T, mode="reduced")
        basis = q.T.astype(np.float32)
    else:
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
        basis = (mat / norms).astype(np.float32)
    arr = mx.array(basis, dtype=mx.bfloat16)
    mx.eval(arr)
    return arr


@dataclass
class _AdapterState:
    b: mx.array  # (rank_out, rank) float32, initialized to zeros
    updates: int = 0
    skipped: int = 0


@dataclass
class _LastDraftRecord:
    hidden: mx.array  # (length, hidden_size) bfloat16/float16
    anchor: int
    drafts: tuple[int, ...]


class FastWeightAdapter:
    """Per-session/request online rank-r residual LoRA for DFlash-2 selector."""

    def __init__(
        self,
        hidden_size: int,
        rank_out: int,
        *,
        rank: int = _DEFAULT_RANK,
        lr: float | None = None,
        decay: float | None = None,
        max_norm: float | None = None,
        delta_clip: float | None = None,
        margin: float | None = None,
        max_states: int = _DEFAULT_MAX_STATES,
    ):
        self.hidden_size = int(hidden_size)
        self.rank_out = int(rank_out)
        self.rank = int(rank)
        self.lr = float(
            os.environ.get("OMLX_DFLASH_FAST_WEIGHT_LR", str(_DEFAULT_LR))
            if lr is None
            else lr
        )
        self.decay = float(
            os.environ.get("OMLX_DFLASH_FAST_WEIGHT_DECAY", str(_DEFAULT_DECAY))
            if decay is None
            else decay
        )
        self.max_norm = float(
            os.environ.get("OMLX_DFLASH_FAST_WEIGHT_MAX_NORM", str(_DEFAULT_MAX_NORM))
            if max_norm is None
            else max_norm
        )
        self.delta_clip = float(
            os.environ.get("OMLX_DFLASH_FAST_WEIGHT_DELTA_CLIP", str(_DEFAULT_DELTA_CLIP))
            if delta_clip is None
            else delta_clip
        )
        self.margin = float(_DEFAULT_MARGIN if margin is None else margin)
        self.max_states = max(1, int(max_states))
        self.basis_a = _build_fixed_basis(self.hidden_size, self.rank)
        self._states: OrderedDict[Any, _AdapterState] = OrderedDict()
        self._last_drafts: OrderedDict[Any, _LastDraftRecord] = OrderedDict()
        self.skip_reasons: dict[str, int] = {}
        self.record_draft_calls: int = 0
        self.forget_calls: int = 0
        self.last_record_info: dict[str, Any] = {}

    def _bump_skip(self, reason: str, st: _AdapterState | None = None) -> None:
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1
        if st is not None:
            st.skipped += 1

    def _state(self, key: Any) -> _AdapterState:
        st = self._states.get(key)
        if st is None:
            b = mx.zeros((self.rank_out, self.rank), dtype=mx.float32)
            mx.eval(b)
            st = _AdapterState(b=b)
            self._states[key] = st
            while len(self._states) > self.max_states:
                self._states.popitem(last=False)
        else:
            self._states.move_to_end(key)
        return st

    def forget(self, keys: Any) -> None:
        self.forget_calls += 1
        for key in keys:
            self._states.pop(key, None)
            self._last_drafts.pop(key, None)

    def clear(self) -> None:
        self._states.clear()
        self._last_drafts.clear()
        self.skip_reasons.clear()
        self.record_draft_calls = 0
        self.forget_calls = 0
        self.last_record_info = {}

    def b_norm(self, key: Any) -> float:
        st = self._states.get(key)
        if st is None:
            return 0.0
        return float(mx.sqrt(mx.sum(st.b * st.b)).item())

    def stats(self, key: Any) -> dict[str, Any]:
        st = self._states.get(key)
        if st is None:
            return {
                "updates": 0,
                "skipped": 0,
                "b_norm": 0.0,
                "skip_reasons": dict(self.skip_reasons),
            }
        return {
            "updates": st.updates,
            "skipped": st.skipped,
            "b_norm": float(mx.sqrt(mx.sum(st.b * st.b)).item()),
            "skip_reasons": dict(self.skip_reasons),
        }

    def global_stats(self) -> dict[str, Any]:
        updates = sum(st.updates for st in self._states.values())
        skipped = sum(st.skipped for st in self._states.values())
        max_norm = max((self.b_norm(k) for k in self._states), default=0.0)
        return {
            "record_draft_calls": self.record_draft_calls,
            "forget_calls": self.forget_calls,
            "live_states": len(self._states),
            "live_drafts": len(self._last_drafts),
            "total_updates": updates,
            "total_skipped": skipped,
            "max_b_norm": max_norm,
            "skip_reasons": dict(self.skip_reasons),
            "last_record_info": dict(self.last_record_info),
        }

    def record_draft(
        self, key: Any, hidden_row: mx.array, anchor: int, drafts: tuple[int, ...] = ()
    ) -> None:
        """Cache last draft hidden states for ``key`` so rejection updates can use them."""
        if hidden_row.ndim == 3:
            hidden_row = hidden_row[0]
        elif hidden_row.ndim == 1:
            hidden_row = hidden_row[None]
        cached = mx.stop_gradient(hidden_row.astype(mx.bfloat16))
        draft_tuple = tuple(int(t) for t in drafts)
        self._last_drafts[key] = _LastDraftRecord(
            hidden=cached, anchor=int(anchor), drafts=draft_tuple
        )
        self.record_draft_calls += 1
        self.last_record_info = {
            "key": key,
            "shape": tuple(int(s) for s in cached.shape),
            "anchor": int(anchor),
            "n_drafts": len(draft_tuple),
        }
        while len(self._last_drafts) > self.max_states:
            self._last_drafts.popitem(last=False)

    def delta(self, keys: list[Any], hidden: mx.array) -> mx.array | None:
        """Return ``Delta_z`` of shape ``(B, L, rank_out)`` matching ``hidden.dtype``."""
        if not keys or all(self._states.get(k) is None or self._states[k].updates == 0 for k in keys):
            return None
        # Compute f = hidden @ A^T in float32 for numerical stability.
        h_f = hidden.astype(mx.float32)
        a_f = self.basis_a.astype(mx.float32)
        f = mx.matmul(h_f, a_f.T)  # (B, L, rank)
        parts = []
        for idx, k in enumerate(keys):
            st = self._states.get(k)
            if st is None or st.updates == 0:
                parts.append(mx.zeros((1, hidden.shape[1], self.rank_out), dtype=mx.float32))
            else:
                parts.append(mx.matmul(f[idx : idx + 1], st.b.T))
        dz = mx.concatenate(parts, axis=0)
        if self.delta_clip > 0:
            dz = mx.clip(dz, -self.delta_clip, self.delta_clip)
        return dz.astype(hidden.dtype)

    def apply(self, keys: list[Any], hidden: mx.array, projected: mx.array) -> mx.array:
        """Add ``Delta_z`` onto ``selector.hidden_projection(hidden)``."""
        dz = self.delta(keys, hidden)
        if dz is None:
            return projected
        return projected + dz.astype(projected.dtype)

    def observe_rejection(
        self,
        key: Any,
        selector: Any,
        *,
        h_draft: mx.array | None = None,
        position: int = 0,
        predecessor_token: int | None = None,
        target_token: int,
        rejected_token: int,
    ) -> bool:
        """Apply one contrastive rank-1 update toward ``target_token``.

        Returns ``True`` if ``B`` was updated, ``False`` if skipped by guards.
        """
        t_tok = int(target_token)
        r_tok = int(rejected_token)
        if t_tok == r_tok:
            self._bump_skip("same_token")
            return False
        if t_tok < 0 or r_tok < 0:
            self._bump_skip("neg_token")
            return False

        rec = self._last_drafts.get(key)
        if h_draft is None:
            if rec is None:
                self._bump_skip("no_draft_record")
                return False
            if position < 0 or position >= int(rec.hidden.shape[0]):
                self._bump_skip("pos_oob")
                return False
            h_draft = rec.hidden[position]
        elif h_draft.ndim > 1:
            if h_draft.size == self.hidden_size:
                h_draft = h_draft.reshape(-1)
            else:
                self._bump_skip("hidden_dim_mismatch")
                return False

        if predecessor_token is None:
            if rec is None:
                self._bump_skip("no_predecessor")
                return False
            if position == 0:
                predecessor_token = rec.anchor
            elif 0 < position <= len(rec.drafts):
                predecessor_token = rec.drafts[position - 1]
            else:
                self._bump_skip("pred_pos_oob")
                return False
        u_tok = int(predecessor_token)

        pcb_w = selector.predecessor_codebook.weight
        scb_w = selector.successor_codebook.weight
        vocab = int(scb_w.shape[0])
        if not (0 <= u_tok < int(pcb_w.shape[0]) and 0 <= t_tok < vocab and 0 <= r_tok < vocab):
            self._bump_skip("vocab_oob")
            return False

        st = self._state(key)
        h_f = h_draft.astype(mx.float32)
        if int(h_f.shape[0]) != self.hidden_size:
            self._bump_skip("hidden_dim_mismatch", st)
            return False

        # Projected basis coordinates f = A @ h, unit-clamped for bounded step size.
        f = mx.matmul(self.basis_a.astype(mx.float32), h_f)  # (rank,)
        f_norm = mx.sqrt(mx.sum(f * f) + 1e-8)
        f_unit = f / mx.maximum(f_norm, 1.0)

        p_u = pcb_w[u_tok].astype(mx.float32)
        diff_c = scb_w[t_tok].astype(mx.float32) - scb_w[r_tok].astype(mx.float32)
        g = p_u * diff_c  # (rank_out,)
        g_norm = mx.sqrt(mx.sum(g * g) + 1e-8)

        # Compute current residual margin on the bilinear edge term.
        z_base = selector.hidden_projection(h_draft[None, None])[0, 0].astype(mx.float32)
        dz = mx.matmul(st.b, f)
        margin_score = mx.sum(g * (z_base + dz))
        # Logistic margin weight: sigma(margin - (s_target - s_rejected)).
        weight = mx.sigmoid(self.margin - margin_score)
        g_scaled = g / mx.maximum(g_norm, 1.0)
        step = (self.lr * weight) * (g_scaled[:, None] * f_unit[None, :])

        new_b = st.b * (1.0 - self.decay) + step
        norm = mx.sqrt(mx.sum(new_b * new_b))
        # Guard against NaN/Inf and clamp Frobenius norm.
        finite = mx.all(mx.isfinite(new_b)) & mx.isfinite(norm)
        clamped_b = mx.where(
            norm > self.max_norm, new_b * (self.max_norm / mx.maximum(norm, 1e-8)), new_b
        )
        mx.eval(finite, clamped_b)
        if not bool(finite.item()):
            self._bump_skip("nonfinite", st)
            return False
        st.b = clamped_b
        st.updates += 1
        return True
