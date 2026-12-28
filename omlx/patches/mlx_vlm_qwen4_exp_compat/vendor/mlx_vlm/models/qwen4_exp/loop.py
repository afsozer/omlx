from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

__all__ = [
    "LoopAdapter",
]

_EPS = 1e-6
_COMPILE_SHAPELESS = functools.partial(mx.compile, shapeless=True)


def _loop_matmul(x: mx.array, w_t: mx.array, *, row_exact: bool = False) -> mx.array:
    """Multiply ``x @ w_t``, matching one-row decode arithmetic per row when armed."""
    if row_exact and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 1:
        return mx.concatenate(
            [x[:, r : r + 1, :] @ w_t for r in range(x.shape[1])],
            axis=1,
        )
    return x @ w_t


def _rms_match(src: mx.array, ref: mx.array, eps: float = _EPS) -> mx.array:
    """Match the last-axis RMS of `src` to `ref` in FP32."""
    src_rms = mx.sqrt(mx.mean(src * src, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref * ref, axis=-1, keepdims=True) + eps)
    return src * (ref_rms / src_rms)


def _rms_norm_one_plus(x: mx.array, w: mx.array, eps: float = _EPS) -> mx.array:
    # Sidecar norm weights are stored zero-centered: the scale is `1 + w`.
    ms = mx.mean(x * x, axis=-1, keepdims=True)
    return x * mx.rsqrt(ms + eps) * (1.0 + w.astype(mx.float32))


@_COMPILE_SHAPELESS
def _rms_norm_scaled(x: mx.array, scale_f32: mx.array) -> mx.array:
    ms = mx.mean(x * x, axis=-1, keepdims=True)
    return x * mx.rsqrt(ms + _EPS) * scale_f32


@_COMPILE_SHAPELESS
def _ws_pre_rms_match(
    af: mx.array,
    sf: mx.array,
    scale_s: mx.array,
    scale_a: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    ns = sf * mx.rsqrt(mx.mean(sf * sf, axis=-1, keepdims=True) + _EPS) * scale_s
    na = af * mx.rsqrt(mx.mean(af * af, axis=-1, keepdims=True) + _EPS) * scale_a
    ns_rms = mx.sqrt(mx.mean(ns * ns, axis=-1, keepdims=True) + _EPS)
    af_rms = mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + _EPS)
    s_hat = ns * (af_rms / ns_rms)
    return s_hat, ns, na


@_COMPILE_SHAPELESS
def _ws_pre_mul_ref(
    af: mx.array,
    sf: mx.array,
    scale_s: mx.array,
    scale_a: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    ns = sf * mx.rsqrt(mx.mean(sf * sf, axis=-1, keepdims=True) + _EPS) * scale_s
    na = af * mx.rsqrt(mx.mean(af * af, axis=-1, keepdims=True) + _EPS) * scale_a
    s_hat = ns * mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + _EPS)
    return s_hat, ns, na


@_COMPILE_SHAPELESS
def _ws_post_rms_match(
    af: mx.array,
    s_hat: mx.array,
    delta: mx.array,
    gs_tanh: mx.array,
    gm: mx.array,
) -> mx.array:
    d_rms = mx.sqrt(mx.mean(delta * delta, axis=-1, keepdims=True) + _EPS)
    af_rms = mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + _EPS)
    return af + gs_tanh * (s_hat - af) + gm * (delta * (af_rms / d_rms))


@_COMPILE_SHAPELESS
def _ws_post_plain(
    af: mx.array,
    s_hat: mx.array,
    delta: mx.array,
    gs_tanh: mx.array,
    gm: mx.array,
) -> mx.array:
    return af + gs_tanh * (s_hat - af) + gm * delta


@_COMPILE_SHAPELESS
def _mix_post_rms_match(
    x4: mx.array,
    delta: mx.array,
    one_plus_dk: mx.array,
    gamma: mx.array,
) -> mx.array:
    d_rms = mx.sqrt(mx.mean(delta * delta, axis=-1, keepdims=True) + _EPS)
    x_rms = mx.sqrt(mx.mean(x4 * x4, axis=-1, keepdims=True) + _EPS)
    return one_plus_dk * x4 + gamma * (delta * (x_rms / d_rms))


@_COMPILE_SHAPELESS
def _mix_post_plain(
    x4: mx.array,
    delta: mx.array,
    one_plus_dk: mx.array,
    gamma: mx.array,
) -> mx.array:
    return one_plus_dk * x4 + gamma * delta


@_COMPILE_SHAPELESS
def _hc_syndrome_l27_compiled(x: mx.array) -> mx.array:
    """Zero-parameter 4-stream HC pairwise unit-residual syndrome in [0, hc].

    ``x`` has shape ``(*prefix, hc, d)``.
    """
    xf = x.astype(mx.float32)
    hc = float(xf.shape[-2])
    u = xf / (mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True)) + 1e-8)
    s_vec = mx.sum(u, axis=-2)
    return hc - mx.sum(s_vec * s_vec, axis=-1) / hc


class LoopAdapter:
    """Runtime for a pre-folded `loop_adapter_mlx` recurrent-depth sidecar.

    Loops the core layer span `core_start..core_end` for `num_passes` total
    passes. Each extra pass re-enters through the workspace entry gate, and
    the mixer layers blend the previous pass's core-exit stream into the
    layer input. The trunk weights are untouched; all adapter math runs on
    the `[..., hc_count * hidden_size]` hyper-connection stream.

    The sidecar format is `mlx_serve_looped_qwen4_exp_v1`; per-pass gates are
    pre-folded for the sidecar's `num_passes`, so T is fixed at load time.
    """

    def __init__(self, weights: dict[str, mx.array], meta: dict[str, Any]):
        self.weights = weights
        self.meta = meta
        self.num_passes = int(meta["num_passes"])
        self.core_start = int(meta["core_start"])
        self.core_end = int(meta["core_end"])
        self.hc_count = int(meta["hc_count"])
        self.hidden_size = int(meta["hidden_size"])
        self.mixer_layers = {int(x) for x in meta["mixer_layers"]}
        self.mixer_source = str(meta["mixer_source"])
        self.s_hat_mode = str(meta["s_hat_mode"])
        self.delta_rms_match = bool(meta["delta_rms_match"])
        self.sushi_compat = bool(meta.get("sushi_compat", False))
        self.cache_policy = str(meta.get("cache_policy", "separate"))
        if self.cache_policy not in ("separate", "commit_p1"):
            raise ValueError(f"unsupported cache_policy {self.cache_policy!r}")
        syn_cfg = meta.get("syndrome_early_exit") or {}
        self.syndrome_enabled = bool(syn_cfg.get("enabled", False))
        self.syndrome_tau_p1 = float(syn_cfg.get("tau_p1", 2.536153))
        self.syndrome_tau_p2 = float(syn_cfg.get("tau_p2", 2.607781))
        self.loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))
        self.loop_cd_ref = str(meta.get("loop_cd_ref", "first"))
        self.loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "per_stream"))
        self.loop_cd_rms_match = bool(meta.get("loop_cd_rms_match", True))
        self.stats = {"tokens": 0, "p1": 0, "p2": 0, "p3": 0}
        if not math.isfinite(self.loop_cd_omega) or self.loop_cd_omega < 0.0:
            raise ValueError(
                f"loop_cd_omega must be finite and >= 0.0, got {self.loop_cd_omega!r}"
            )
        if self.loop_cd_ref not in ("first", "prev"):
            raise ValueError(f"unsupported loop_cd_ref {self.loop_cd_ref!r}")
        if self.loop_cd_rms_mode not in ("per_stream", "global"):
            raise ValueError(
                f"unsupported loop_cd_rms_mode {self.loop_cd_rms_mode!r}"
            )
        if self.mixer_source != "core_exit":
            raise ValueError(f"unsupported mixer_source {self.mixer_source!r}")
        if self.s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"unsupported s_hat_mode {self.s_hat_mode!r}")
        if self.num_passes < 2:
            raise ValueError("loop sidecar requires num_passes >= 2")
        self.lora_prefixes = {
            key.rsplit(".", 1)[0]
            for key in weights
            if key.endswith((".a_t", ".b_eff_t"))
        }
        self.dflash_bridges = bool(meta.get("has_dflash_bridges", False))
        self.signature = self._compute_signature(weights, meta)
        self._precompute_f32()

    def _precompute_f32(self) -> None:
        """Pre-fold constant FP32 scales and per-pass gates once at init."""
        w = self.weights
        if "workspace_entry.norm_s.weight" in w:
            self._ws_scale_s = 1.0 + w["workspace_entry.norm_s.weight"].astype(mx.float32)
        else:
            self._ws_scale_s = None
        if "workspace_entry.norm_a.weight" in w:
            self._ws_scale_a = 1.0 + w["workspace_entry.norm_a.weight"].astype(mx.float32)
        else:
            self._ws_scale_a = None
        self._ws_gates: dict[int, tuple[mx.array, mx.array]] = {}
        self._mix_scales: dict[int, mx.array] = {}
        self._mix_gates: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
        for lid in self.mixer_layers:
            key = f"mixer.{lid}.norm.weight"
            if key in w:
                self._mix_scales[lid] = 1.0 + w[key].astype(mx.float32)
        for p in range(1, self.num_passes):
            gs_key = f"pass.{p}.workspace_entry.gs_tanh"
            gm_tanh_key = f"pass.{p}.workspace_entry.gm_tanh"
            gm_key = f"pass.{p}.workspace_entry.gm"
            if gs_key in w and (gm_tanh_key in w or gm_key in w):
                gs = w[gs_key].astype(mx.float32)
                if (
                    gm_tanh_key in w
                    and (self.delta_rms_match and not self.sushi_compat or gm_key not in w)
                ):
                    gm = w[gm_tanh_key].astype(mx.float32)
                else:
                    gm = w[gm_key].astype(mx.float32)
                    if self.delta_rms_match and not self.sushi_compat:
                        gm = mx.tanh(gm)
                self._ws_gates[p] = (gs, gm)
            for lid in self.mixer_layers:
                dk_tanh_key = f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"
                ga_tanh_key = f"pass.{p}.mixer.{lid}.gamma_tanh"
                dk_key = f"pass.{p}.mixer.{lid}.one_plus_dkappa"
                ga_key = f"pass.{p}.mixer.{lid}.gamma"
                has_dk = dk_tanh_key in w or dk_key in w
                has_ga = ga_tanh_key in w or ga_key in w
                if has_dk and has_ga:
                    use_pre_tanh = self.delta_rms_match and not self.sushi_compat
                    if dk_tanh_key in w and (use_pre_tanh or dk_key not in w):
                        dk = w[dk_tanh_key].astype(mx.float32)
                    else:
                        dk = w[dk_key].astype(mx.float32)
                        if use_pre_tanh:
                            dk = 1.0 + mx.tanh(dk - 1.0)
                    if ga_tanh_key in w and (use_pre_tanh or ga_key not in w):
                        ga = w[ga_tanh_key].astype(mx.float32)
                    else:
                        ga = w[ga_key].astype(mx.float32)
                        if use_pre_tanh:
                            ga = mx.tanh(ga)
                    self._mix_gates[(p, lid)] = (dk, ga)
        to_eval = [
            self._ws_scale_s,
            self._ws_scale_a,
            *self._mix_scales.values(),
            *(x for pair in self._ws_gates.values() for x in pair),
            *(x for pair in self._mix_gates.values() for x in pair),
        ]
        if to_eval:
            mx.eval(to_eval)

    @staticmethod
    def _compute_signature(weights: dict[str, mx.array], meta: dict[str, Any]) -> str:
        """Stable 16-hex-char cache revision for SSD prefix cache isolation."""
        payload = {
            "sha256": meta.get("sha256")
            or [
                (k, list(v.shape), str(v.dtype))
                for k, v in sorted(weights.items())
            ],
            "num_passes": int(meta["num_passes"]),
            "core_start": int(meta["core_start"]),
            "core_end": int(meta["core_end"]),
            "mixer_layers": sorted(int(x) for x in meta["mixer_layers"]),
            "mixer_source": str(meta["mixer_source"]),
            "s_hat_mode": str(meta["s_hat_mode"]),
            "delta_rms_match": bool(meta["delta_rms_match"]),
            "loop_cd_omega": float(meta.get("loop_cd_omega", 0.0)),
            "loop_cd_ref": str(meta.get("loop_cd_ref", "first")),
            "loop_cd_rms_mode": str(meta.get("loop_cd_rms_mode", "per_stream")),
        }
        if not bool(meta.get("loop_cd_rms_match", True)):
            payload["loop_cd_rms_match"] = False
        if bool(meta.get("sushi_compat", False)):
            payload["sushi_compat"] = True
        if str(meta.get("cache_policy", "separate")) != "separate":
            payload["cache_policy"] = str(meta["cache_policy"])
            if str(meta["cache_policy"]) == "commit_p1":
                raw_pf = os.environ.get("OMLX_LOOP_PREFILL_PASSES", "1").strip().lower()
                payload["prefill_passes"] = raw_pf or "1"
        syn = meta.get("syndrome_early_exit")
        if isinstance(syn, dict) and syn.get("enabled"):
            payload["syndrome_early_exit"] = {
                "enabled": True,
                "tau_p1": float(syn.get("tau_p1", 2.536153)),
                "tau_p2": float(syn.get("tau_p2", 2.607781)),
            }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return digest[:16]

    @classmethod
    def from_dir(
        cls,
        path: str | Path,
        *,
        loop_cd_omega: float | None = None,
        loop_cd_ref: str | None = None,
    ) -> "LoopAdapter":
        path = Path(path)
        if path.is_dir():
            return cls._load(
                path / "loop_adapter_mlx.safetensors",
                path / "loop_adapter_mlx.json",
                loop_cd_omega=loop_cd_omega,
                loop_cd_ref=loop_cd_ref,
            )
        return cls._load(
            path,
            path.with_suffix(".json"),
            loop_cd_omega=loop_cd_omega,
            loop_cd_ref=loop_cd_ref,
        )

    @classmethod
    def _load(
        cls,
        st_path: Path,
        json_path: Path,
        *,
        loop_cd_omega: float | None = None,
        loop_cd_ref: str | None = None,
    ) -> "LoopAdapter":
        meta = dict(json.loads(json_path.read_text()))
        if not meta.get("sha256"):
            meta["sha256"] = hashlib.sha256(st_path.read_bytes()).hexdigest()
        if loop_cd_omega is not None:
            meta["loop_cd_omega"] = float(loop_cd_omega)
        if loop_cd_ref is not None:
            meta["loop_cd_ref"] = str(loop_cd_ref)
        weights = mx.load(str(st_path))
        # mx.load arrays bind to the loading stream; evaluate here or the
        # first request on another thread has no stream to run them on.
        mx.eval(list(weights.values()))
        if any(k.startswith("dflash_bridges.") for k in weights):
            logger.warning(
                "loop sidecar carries dflash_bridges tensors; "
                "this runtime does not consume them"
            )
        return cls(weights, meta)

    def effective_num_passes(self) -> int:
        raw = os.environ.get("OMLX_LOOP_PASSES", "").strip()
        if raw:
            try:
                return max(1, min(self.num_passes, int(raw)))
            except ValueError:
                pass
        return self.num_passes

    def effective_prefill_passes(self) -> int:
        """Pass count for commit_p1 prompt prefill chunks (decode/verify stays full).

        Under ``commit_p1``, core caches (layers 0..27) commit only Pass 0;
        running Pass 0 during prefill skips redundant Pass 1/2 compute on
        prompt tokens (~1.8x faster TTFT) while keeping full adaptive depth
        for every decode and MTP verify step. Override with
        ``OMLX_LOOP_PREFILL_PASSES=3`` (or ``full``) for 3-pass prefill.
        """
        t_max = self.effective_num_passes()
        if self.cache_policy != "commit_p1":
            return t_max
        raw = os.environ.get("OMLX_LOOP_PREFILL_PASSES", "1").strip().lower()
        if raw in ("", "1"):
            return 1
        if raw in ("full", "auto"):
            return t_max
        try:
            return max(1, min(t_max, int(raw)))
        except ValueError:
            return 1

    def adaptive_active(self) -> bool:
        if not self.syndrome_enabled or self.effective_num_passes() != 3:
            return False
        raw = os.environ.get("OMLX_LOOP_ADAPTIVE", "1").strip().lower()
        return raw not in ("0", "false", "no", "off")

    def syndrome_taus(self) -> tuple[float, float]:
        t1_s = os.environ.get("OMLX_LOOP_TAU_P1", "").strip()
        t2_s = os.environ.get("OMLX_LOOP_TAU_P2", "").strip()
        t1 = float(t1_s) if t1_s else self.syndrome_tau_p1
        t2 = float(t2_s) if t2_s else self.syndrome_tau_p2
        return t1, t2

    def syndrome_l27(self, h: mx.array) -> mx.array:
        x = h.reshape(*h.shape[:-1], self.hc_count, self.hidden_size)
        return _hc_syndrome_l27_compiled(x)

    def reset_stats(self) -> None:
        self.stats = {"tokens": 0, "p1": 0, "p2": 0, "p3": 0}

    def record_stats(self, p1: int, p2: int, p3: int) -> None:
        self.stats["p1"] += int(p1)
        self.stats["p2"] += int(p2)
        self.stats["p3"] += int(p3)
        self.stats["tokens"] += int(p1 + p2 + p3)

    def mean_passes(self) -> float:
        toks = self.stats["tokens"]
        if toks <= 0:
            return 0.0
        return (
            self.stats["p1"] * 1 + self.stats["p2"] * 2 + self.stats["p3"] * 3
        ) / toks

    def workspace_entry(
        self,
        pass_idx: int,
        anchor: mx.array,
        s_prev: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array:
        """Gated re-entry for extra pass `pass_idx` (1..T-1)."""
        w = self.weights
        hc, d = self.hc_count, self.hidden_size
        prefix = anchor.shape[:-1]
        af = anchor.astype(mx.float32).reshape(*prefix, hc, d)
        sf = s_prev.astype(mx.float32).reshape(*prefix, hc, d)

        if self.s_hat_mode == "mul_ref_rms":
            s_hat, ns, na = _ws_pre_mul_ref(
                af, sf, self._ws_scale_s, self._ws_scale_a
            )
        else:
            s_hat, ns, na = _ws_pre_rms_match(
                af, sf, self._ws_scale_s, self._ws_scale_a
            )

        cat = mx.concatenate(
            [ns.reshape(*prefix, hc * d), na.reshape(*prefix, hc * d)], axis=-1
        )
        a_t = w["workspace_entry.entry_a_t"]
        mid = _loop_matmul(cat.astype(a_t.dtype), a_t, row_exact=row_exact)
        delta = _loop_matmul(mid, w["workspace_entry.entry_b_t"], row_exact=row_exact)
        delta = delta.astype(mx.float32).reshape(*prefix, hc, d)

        gs_tanh, gm = self._ws_gates[pass_idx]
        if self.delta_rms_match:
            out = _ws_post_rms_match(af, s_hat, delta, gs_tanh, gm)
        else:
            out = _ws_post_plain(af, s_hat, delta, gs_tanh, gm)
        return out.reshape(*prefix, hc * d).astype(anchor.dtype)

    def mixer(
        self,
        pass_idx: int,
        layer_idx: int,
        h: mx.array,
        m_prev: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array:
        """Cross-pass message blend before layer `layer_idx` on pass `pass_idx`."""
        if layer_idx not in self.mixer_layers:
            return h
        w = self.weights
        hc, d = self.hc_count, self.hidden_size
        prefix = h.shape[:-1]
        m4 = m_prev.astype(mx.float32).reshape(*prefix, hc, d)
        u = _rms_norm_scaled(m4, self._mix_scales[layer_idx])
        a_t = w[f"mixer.{layer_idx}.mix_a_t"]
        mid = _loop_matmul(
            u.reshape(*prefix, hc * d).astype(a_t.dtype), a_t, row_exact=row_exact
        )
        delta = _loop_matmul(
            mid, w[f"mixer.{layer_idx}.mix_b_t"], row_exact=row_exact
        )
        delta = delta.astype(mx.float32).reshape(*prefix, hc, d)

        x4 = h.astype(mx.float32).reshape(*prefix, hc, d)
        one_plus_dk, gamma = self._mix_gates[(pass_idx, layer_idx)]
        if self.delta_rms_match:
            out = _mix_post_rms_match(x4, delta, one_plus_dk, gamma)
        else:
            out = _mix_post_plain(x4, delta, one_plus_dk, gamma)
        return out.reshape(*prefix, hc * d).astype(h.dtype)

    def lora_delta(
        self, prefix: str, x: mx.array, *, row_exact: bool = False
    ) -> mx.array | None:
        """``(x @ a_t) @ b_eff_t`` for ``prefix``, or None when absent."""
        a = self.weights.get(f"{prefix}.a_t")
        b = self.weights.get(f"{prefix}.b_eff_t")
        if a is None or b is None:
            return None
        mid = _loop_matmul(x.astype(a.dtype), a, row_exact=row_exact)
        delta = _loop_matmul(mid, b, row_exact=row_exact)
        return delta.astype(x.dtype)

    def core_lora(
        self,
        pass_idx: int,
        layer_idx: int,
        sub: str,
        x: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array | None:
        """Extra-pass Core LoRA for ``sub`` on layer ``layer_idx`` (pass >= 1)."""
        return self.lora_delta(
            f"pass.{pass_idx}.layers.{layer_idx}.{sub}", x, row_exact=row_exact
        )

    def coda_lora(
        self,
        layer_idx: int,
        sub: str,
        x: mx.array,
        *,
        row_exact: bool = False,
    ) -> mx.array | None:
        """Coda LoRA for ``sub`` on layer ``layer_idx``."""
        return self.lora_delta(
            f"coda.layers.{layer_idx}.{sub}", x, row_exact=row_exact
        )

    def lora_sites(self, scope: str) -> dict[int, set[str]]:
        """``layer_idx -> {projection subkey, ...}`` carrying LoRAs in ``scope``."""
        sites: dict[int, set[str]] = {}
        core_prefixes = tuple(
            f"pass.{p}.layers." for p in range(1, self.num_passes)
        )
        coda_prefix = "coda.layers."
        for prefix in self.lora_prefixes:
            if scope == "core":
                split = next(
                    (
                        prefix[len(cp) :]
                        for cp in core_prefixes
                        if prefix.startswith(cp)
                    ),
                    None,
                )
            else:
                split = (
                    prefix[len(coda_prefix) :]
                    if prefix.startswith(coda_prefix)
                    else None
                )
            if not split:
                continue
            lid_s, _, sub = split.partition(".")
            if not sub:
                continue
            sites.setdefault(int(lid_s), set()).add(sub)
        return sites

    def apply_loop_cd(
        self,
        s_final: mx.array,
        s_ref: mx.array,
        omega: float | None = None,
        *,
        thinking_mask: bool | mx.array | None = None,
        row_exact: bool = False,
    ) -> mx.array:
        """Optional LoopCD-Hidden contrastive decode before the coda."""
        eff = self.loop_cd_omega if omega is None else float(omega)
        if eff == 0.0 or self.num_passes < 2 or thinking_mask is False:
            return s_final
        if (
            row_exact
            and s_final.ndim == 3
            and s_final.shape[0] == 1
            and s_final.shape[1] > 1
        ):
            rows = []
            for r in range(s_final.shape[1]):
                row_tm = (
                    thinking_mask[:, r : r + 1]
                    if isinstance(thinking_mask, mx.array) and thinking_mask.ndim >= 2
                    else thinking_mask
                )
                rows.append(
                    self.apply_loop_cd(
                        s_final[:, r : r + 1, :],
                        s_ref[:, r : r + 1, :],
                        omega=eff,
                        thinking_mask=row_tm,
                        row_exact=False,
                    )
                )
            return mx.concatenate(rows, axis=1)
        prefix = s_final.shape[:-1]
        if self.loop_cd_rms_mode == "global":
            mf = s_final.astype(mx.float32)
            rf = s_ref.astype(mx.float32)
            ext = mf + eff * (mf - rf)
            if self.loop_cd_rms_match:
                ext = _rms_match(ext, mf)
            out = ext.astype(s_final.dtype)
        else:
            hc, d = self.hc_count, self.hidden_size
            mf4 = s_final.astype(mx.float32).reshape(*prefix, hc, d)
            rf4 = s_ref.astype(mx.float32).reshape(*prefix, hc, d)
            ext4 = mf4 + eff * (mf4 - rf4)
            if self.loop_cd_rms_match:
                ext4 = _rms_match(ext4, mf4)
            out = ext4.reshape(*prefix, hc * d).astype(s_final.dtype)
        if isinstance(thinking_mask, mx.array):
            m = thinking_mask.astype(mx.bool_)
            if m.ndim == 1:
                m = m.reshape(m.shape[0], *([1] * (s_final.ndim - 1)))
            elif m.ndim == s_final.ndim - 1:
                m = m[..., None]
            out = mx.where(m, out, s_final)
        return out
