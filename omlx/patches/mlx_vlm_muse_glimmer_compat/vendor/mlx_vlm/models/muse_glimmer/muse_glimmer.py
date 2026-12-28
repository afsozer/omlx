import fcntl
import inspect
import json
import logging
import os
import threading
import time
import weakref
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.patches.mlx_vlm_masked_scatter import masked_scatter

from ..base import InputEmbeddingsFeatures
from .config import ModelConfig
from .language import LanguageModel, RMSNormNoScale
from .vision import VisionModel, gelu

logger = logging.getLogger(__name__)

_VISION_PREFIXES = ("vision_tower.", "vision_adapter.", "vision_projection.")


def _normalize_vision_key(key: str) -> str:
    if key.startswith("model."):
        return key[len("model.") :]
    return key


def _is_vision_key(key: str) -> bool:
    return _normalize_vision_key(key).startswith(_VISION_PREFIXES)


def _safetensors_to_mx(raw: bytes, dtype: str, shape: list[int]) -> mx.array:
    if dtype == "BF16":
        arr = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return mx.array(np.ascontiguousarray(arr)).view(mx.bfloat16)
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").reshape(shape)
        return mx.array(np.ascontiguousarray(arr))
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape)
        return mx.array(np.ascontiguousarray(arr))
    if dtype == "U32":
        arr = np.frombuffer(raw, dtype="<u4").reshape(shape)
        return mx.array(np.ascontiguousarray(arr))
    if dtype == "U8":
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        return mx.array(np.ascontiguousarray(arr))
    raise TypeError(f"Unsupported lazy vision safetensors dtype: {dtype}")


class _LazyDtypeStub:
    def __init__(self, dtype: mx.Dtype):
        self.dtype = dtype


class _LazyWeightStub:
    def __init__(self, dtype: mx.Dtype):
        self.weight = _LazyDtypeStub(dtype)


class _LazyPatchEmbedderStub:
    def __init__(self, dtype: mx.Dtype):
        self.patch_embedding = _LazyWeightStub(dtype)


class _LazyVisionTowerStub:
    def __init__(self, dtype: mx.Dtype = mx.bfloat16):
        self.patch_embedder = _LazyPatchEmbedderStub(dtype)


class _LazyVisionStack:
    """On-demand F_NOCACHE loader for Muse Glimmer's vision tower + adapter + projection.

    Keeps all ~1.59 GiB of vision weights out of wired GPU RAM during pure-text
    turns, loads them from NVMe only when an uncached image/video arrives, and
    releases them after an idle TTL or above the active-memory ceiling.
    """

    def __init__(self, config: ModelConfig, model_path: Path):
        self._config = config
        self._model_path = Path(model_path)
        self._lock = threading.Lock()
        self._cached: tuple[VisionModel, "VisionAdapter", nn.Linear, RMSNormNoScale] | None = None
        self._evict_timer: threading.Timer | None = None
        self._ttl_s = float(os.environ.get("OMLX_LAZY_VISION_TTL", "60"))
        self._evict_gb = float(os.environ.get("OMLX_LAZY_VISION_EVICT_GB", "24.0"))
        self.tower_stub = _LazyVisionTowerStub(mx.bfloat16)

    def _cancel_timer_locked(self) -> None:
        if self._evict_timer is not None:
            self._evict_timer.cancel()
            self._evict_timer = None

    def _evict_locked(self, reason: str) -> None:
        self._cancel_timer_locked()
        if self._cached is not None:
            self._cached = None
            mx.clear_cache()
            logger.info("Muse Glimmer lazy F_NOCACHE ViT evicted (%s; 0 MB retained)", reason)

    @staticmethod
    def _ttl_evict_callback(self_ref: weakref.ref) -> None:
        inst = self_ref()
        if inst is None:
            return
        with inst._lock:
            inst._evict_timer = None
            if inst._cached is not None:
                # Drop Python/MLX references only; avoid mx.clear_cache() on a
                # background timer thread while text decode may be active.
                inst._cached = None
                logger.info("Muse Glimmer lazy F_NOCACHE ViT idle TTL expired (refs released)")

    def evict(self) -> None:
        """Release cached vision weights and call ``mx.clear_cache()``.

        Must only be invoked on the MLX executor thread (never from an asyncio,
        HTTP, or background timer thread while Metal work may be active).
        """
        with self._lock:
            self._evict_locked("manual")

    def _resolve_quant_cfg(self) -> dict:
        cfg = self._config.quantization or self._config.quantization_config
        if isinstance(cfg, dict):
            return cfg
        cfg_file = self._model_path / "config.json"
        if cfg_file.is_file():
            raw = json.loads(cfg_file.read_text())
            qcfg = raw.get("quantization") or raw.get("quantization_config")
            if isinstance(qcfg, dict):
                return qcfg
        return {}

    def _load_vision_weights(self) -> dict[str, mx.array]:
        index_path = self._model_path / "model.safetensors.index.json"
        by_file: dict[str, list[str]] = {}
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text()).get("weight_map", {})
            for k, fname in weight_map.items():
                if _is_vision_key(k):
                    by_file.setdefault(fname, []).append(k)
        else:
            for sf in sorted(self._model_path.glob("*.safetensors")):
                by_file[sf.name] = []

        weights: dict[str, mx.array] = {}
        nocache = getattr(fcntl, "F_NOCACHE", None)
        for fname, keys in by_file.items():
            fpath = self._model_path / fname
            if not fpath.is_file():
                continue
            fd = os.open(str(fpath), os.O_RDONLY)
            try:
                if nocache is not None:
                    try:
                        fcntl.fcntl(fd, nocache, 1)
                    except OSError:
                        pass
                hlen = int.from_bytes(os.pread(fd, 8, 0), "little")
                hdr = json.loads(os.pread(fd, hlen, 8))
                dstart = 8 + hlen
                target_keys = keys or [
                    k for k in hdr if k != "__metadata__" and _is_vision_key(k)
                ]
                for k in target_keys:
                    ent = hdr[k]
                    s_off, e_off = ent["data_offsets"]
                    rem = e_off - s_off
                    off = dstart + s_off
                    chunks = []
                    while rem > 0:
                        part = os.pread(fd, min(rem, 16 * 1024 * 1024), off)
                        if not part:
                            raise OSError(f"Short read for Muse vision tensor {k}")
                        chunks.append(part)
                        off += len(part)
                        rem -= len(part)
                    raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
                    weights[_normalize_vision_key(k)] = _safetensors_to_mx(
                        raw, ent["dtype"], ent["shape"]
                    )
            finally:
                os.close(fd)
        return weights

    def _build_and_load(self):
        weights = self._load_vision_weights()
        if not weights:
            raise FileNotFoundError(
                f"No Muse Glimmer vision tensors found in {self._model_path}"
            )
        vt = VisionModel(self._config.vision_config)
        adapter = VisionAdapter(self._config)
        projection = nn.Linear(
            self._config.projector_hidden_size,
            self._config.text_config.hidden_size,
            bias=False,
        )
        norm = RMSNormNoScale(self._config.text_config.rms_norm_eps)

        qcfg = self._resolve_quant_cfg()
        default_q = {
            "group_size": int(qcfg.get("group_size", 64)),
            "bits": int(qcfg.get("bits", 4)),
            "mode": str(qcfg.get("mode", "affine")),
        }

        def _quantize_sub(module: nn.Module, prefix: str) -> None:
            if not qcfg:
                return

            def predicate(path: str, mod: nn.Module) -> bool | dict:
                if not hasattr(mod, "to_quantized"):
                    return False
                full = f"{prefix}.{path}" if path else prefix
                if f"{full}.scales" not in weights:
                    return False
                override = qcfg.get(full)
                if isinstance(override, dict):
                    return {
                        "group_size": int(override.get("group_size", default_q["group_size"])),
                        "bits": int(override.get("bits", default_q["bits"])),
                        "mode": str(override.get("mode", default_q["mode"])),
                    }
                return default_q

            nn.quantize(module, class_predicate=predicate)

        _quantize_sub(vt, "vision_tower")
        _quantize_sub(adapter, "vision_adapter")
        if "vision_projection.scales" in weights:
            override = qcfg.get("vision_projection")
            params = (
                {
                    "group_size": int(override.get("group_size", default_q["group_size"])),
                    "bits": int(override.get("bits", default_q["bits"])),
                    "mode": str(override.get("mode", default_q["mode"])),
                }
                if isinstance(override, dict)
                else default_q
            )
            projection = projection.to_quantized(**params)

        def _subset(prefix: str) -> list[tuple[str, mx.array]]:
            plen = len(prefix)
            return [(k[plen:], v) for k, v in weights.items() if k.startswith(prefix)]

        vt.load_weights(_subset("vision_tower."), strict=True)
        adapter.load_weights(_subset("vision_adapter."), strict=True)
        projection.load_weights(_subset("vision_projection."), strict=True)
        mx.eval(vt.parameters(), adapter.parameters(), projection.parameters())
        del weights
        return (vt, adapter, projection, norm)

    def encode(self, pixel_values: mx.array, image_grid_thw: mx.array) -> mx.array:
        with self._lock:
            self._cancel_timer_locked()
            t0 = time.perf_counter()
            hit = self._cached is not None
            try:
                if self._cached is None:
                    self._cached = self._build_and_load()
                t_load = time.perf_counter()
                vt, adapter, projection, norm = self._cached
                dtype = vt.patch_embedder.patch_embedding.weight.dtype
                features = vt(pixel_values.astype(dtype), image_grid_thw)
                features = adapter(features)
                features = projection(features)
                out = norm(features)
                mx.eval(out)
                t_gpu = time.perf_counter()
            except Exception:
                self._evict_locked("error")
                raise

            active_gb = mx.get_active_memory() / (1024**3)
            if self._ttl_s <= 0 or active_gb > self._evict_gb:
                self._evict_locked(
                    f"active_ram={active_gb:.2f}GB>{self._evict_gb:.1f}GB"
                    if self._ttl_s > 0
                    else "ttl=0"
                )
                retained = "0 MB retained"
            else:
                timer = threading.Timer(
                    self._ttl_s,
                    _LazyVisionStack._ttl_evict_callback,
                    args=(weakref.ref(self),),
                )
                timer.daemon = True
                timer.start()
                self._evict_timer = timer
                retained = f"cached ttl={self._ttl_s:.0f}s"

            logger.info(
                "Muse Glimmer lazy F_NOCACHE ViT encoded (hit=%s): load=%.0f ms gpu=%.0f ms (total=%.0f ms, %s)",
                hit,
                (t_load - t0) * 1e3,
                (t_gpu - t_load) * 1e3,
                (t_gpu - t0) * 1e3,
                retained,
            )
            return out


class VisionAdapter(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(
            config.out_hidden_size, config.projector_hidden_size, bias=False
        )
        self.fc2 = nn.Linear(
            config.projector_hidden_size, config.projector_hidden_size, bias=False
        )

    def __call__(self, x: mx.array) -> mx.array:
        return gelu(self.fc2(gelu(self.fc1(x))))


class Model(nn.Module):
    # oMLX: Float16 Activations leaves these in bfloat16. Recast to float16,
    # they garble every image.
    bf16_only_prefixes = ("vision_tower.", "vision_adapter.", "vision_projection.")

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config)
        model_path_str = getattr(config, "model_path", None)
        lazy_vis = (
            config.vision_config is not None
            and os.environ.get("OMLX_LAZY_VISION", "1") != "0"
            and bool(model_path_str)
            and Path(model_path_str).is_dir()
        )
        object.__setattr__(self, "_lazy_vision", lazy_vis)
        if lazy_vis:
            object.__setattr__(
                self,
                "_lazy_vision_proxy",
                _LazyVisionStack(config, Path(model_path_str)),
            )
            logger.info(
                "Muse Glimmer lazy F_NOCACHE vision stack active (0 MB idle wired RAM)"
            )
        else:
            self.vision_tower = VisionModel(config.vision_config)
            self.vision_adapter = VisionAdapter(config)
            self.vision_projection = nn.Linear(
                config.projector_hidden_size,
                config.text_config.hidden_size,
                bias=False,
            )
            self.perception_emb_norm = RMSNormNoScale(config.text_config.rms_norm_eps)

    def __getattr__(self, key: str):
        if key == "vision_tower":
            try:
                if object.__getattribute__(self, "_lazy_vision"):
                    proxy = object.__getattribute__(self, "_lazy_vision_proxy")
                    return proxy._cached[0] if proxy._cached is not None else proxy.tower_stub
            except AttributeError:
                pass
        return super().__getattr__(key)

    def _encode_image(self, pixel_values, image_grid_thw=None):
        if image_grid_thw is None:
            raise ValueError(
                "image_grid_thw is required to encode Muse Glimmer images."
            )
        if getattr(self, "_lazy_vision", False):
            return object.__getattribute__(self, "_lazy_vision_proxy").encode(
                pixel_values, image_grid_thw
            )
        dtype = self.vision_tower.patch_embedder.patch_embedding.weight.dtype
        features = self.vision_tower(pixel_values.astype(dtype), image_grid_thw)
        features = self.vision_adapter(features)
        features = self.vision_projection(features)
        return self.perception_emb_norm(features)

    # oMLX: public alias so oMLX's vision feature cache can precompute and
    # persist image features (engine/vlm.py::_compute_vision_features probes
    # for an `encode_image` attribute and replays them at generation time via
    # the `cached_image_features` kwarg of get_input_embeddings).
    def encode_image(self, pixel_values, image_grid_thw=None, **kwargs):
        return self._encode_image(pixel_values, image_grid_thw=image_grid_thw)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ):
        language_model = self.language_model.model
        inputs_embeds = language_model.embed_norm(
            language_model.embed_tokens(input_ids)
        )
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values_videos")
        if pixel_values is None:
            return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

        grid_thw = kwargs.get("image_grid_thw")
        if grid_thw is None:
            grid_thw = kwargs.get("video_grid_thw")
        cached = kwargs.get("cached_image_features")
        image_features = (
            cached
            if cached is not None
            else self._encode_image(pixel_values, image_grid_thw=grid_thw)
        ).astype(inputs_embeds.dtype)

        token_mask = (input_ids == self.config.image_token_id) | (
            input_ids == self.config.video_token_id
        )
        expanded_mask = mx.broadcast_to(token_mask[..., None], inputs_embeds.shape)
        if int(token_mask.sum().item()) != image_features.shape[0]:
            raise ValueError(
                "Image features and image tokens do not match: "
                f"tokens={int(token_mask.sum().item())}, "
                f"features={image_features.shape[0]}"
            )
        inputs_embeds = masked_scatter(inputs_embeds, expanded_mask, image_features)
        return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

    def _lm_forward_kwargs(self, kwargs: dict) -> dict:
        if not kwargs:
            return {}
        forwarded = {}
        call = type(self.language_model).__call__
        cached_params = getattr(self, "_lm_call_sig_cache", None)
        if cached_params is None or cached_params[0] is not call:
            sig = inspect.signature(call)
            has_var_kw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            cached_params = (call, frozenset(sig.parameters), has_var_kw)
            object.__setattr__(self, "_lm_call_sig_cache", cached_params)
        _, param_names, has_var_kw = cached_params
        for key in ("logits_to_keep", "skip_lm_head"):
            if key in kwargs and (has_var_kw or key in param_names):
                forwarded[key] = kwargs[key]
        return forwarded

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        **kwargs,
    ):
        embeddings = self.get_input_embeddings(
            input_ids=input_ids, pixel_values=pixel_values, **kwargs
        )
        return self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=embeddings.inputs_embeds,
            **self._lm_forward_kwargs(kwargs),
        )

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights):
        lazy_vis = getattr(self, "_lazy_vision", False) and not getattr(
            self, "_omlx_preserve_vision_for_quantization", False
        )
        dropped_vis = 0
        sanitized = {}
        for key, value in weights.items():
            if "rotary_emb.inv_freq" in key:
                continue
            if key.startswith("model.language_model."):
                key = key.replace("model.language_model.", "language_model.model.", 1)
            elif key.startswith("model."):
                key = key[len("model.") :]
            elif key.startswith("lm_head."):
                key = "language_model." + key
            if lazy_vis and key.startswith(_VISION_PREFIXES):
                dropped_vis += 1
                continue
            sanitized[key] = value
        if dropped_vis:
            logger.info(
                "Dropped %d Muse Glimmer vision tensors at load for lazy F_NOCACHE ViT",
                dropped_vis,
            )
        return sanitized
