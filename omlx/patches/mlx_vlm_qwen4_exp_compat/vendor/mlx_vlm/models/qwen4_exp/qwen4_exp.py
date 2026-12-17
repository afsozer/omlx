import fcntl
import json
import logging
import os
import re
import threading
import time
import weakref
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.patches.mlx_vlm_mtp.qwen38_fp8 import dequantize_fp8_weights

from ..qwen3_5 import Model as Qwen3_5Model
from ..qwen3_5.qwen3_5 import sanitize_key
from .config import ModelConfig
from .language import (
    LanguageModel,
    Qwen4ExpMTPModule,
    Qwen4ExpRMSNorm,
    compile_hyper_connections,
    fuse_hyper_connection_projections,
    fuse_resident_ple_embeddings,
    get_loop_adapter_path,
    get_loop_cd_overrides,
    get_mtp_runtime,
    get_ple_runtime_mode,
    get_ple_runtime_model_path,
)
from .vision import VisionModel

logger = logging.getLogger(__name__)

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?=\.)")
_NGRAM_STORAGE_RE = re.compile(
    r"\.ple\.ple_embedding\.ngram_embedding\."
    r"(?:shard_\d+|shards\.\d+)\.(?:weight|scales|biases)$"
)
_MTP_PREFIXES = (
    "language_model.model.mtp.",
    "model.language_model.mtp.",
    "language_model.mtp.",
    "model.mtp.",
    "mtp.",
)
# mlx-lm: its Qwen4 conversion saves the text model at the top level.
_MLX_LM_PREFIXES = (
    ("model.vision_tower.", "vision_tower."),
    ("model.mtp.", "mtp."),
    ("model.", "language_model.model."),
    ("lm_head.", "language_model.lm_head."),
)
_MLX_LM_NGRAM_TABLE_RE = re.compile(r"\.ngram_embedding\.(\d+)\.")
_PLE_ID_CONSTANTS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
_LOOP_TENSOR_RE = re.compile(r"^(workspace_entry|mixer|pass|coda|dflash_bridges)\.")
_RMSNORM_CENTER_ANCHOR_RE = re.compile(
    r"^language_model\.model\.layers\.\d+"
    r"\.attn_hyper_connection\.hc_norm\.weight$"
)
_RMSNORM_CENTER_MIN_ANCHORS = 8
_RMSNORM_ONES_CENTERED_VOTE = 0.9
_RMSNORM_ONES_CENTERED_MEDIAN_MIN = 0.75
_RMSNORM_ONES_CENTERED_MEDIAN_MAX = 1.5
_RMSNORM_ZERO_CENTERED_VOTE = 0.1
_RMSNORM_ZERO_CENTERED_MEDIAN_MIN = -0.5
_RMSNORM_ZERO_CENTERED_MEDIAN_MAX = 0.25


def _normalize_ones_centered_rmsnorm_weights(model, weights):
    """Canonicalize legacy direct-gamma Qwen4 RMSNorm checkpoints.

    Qwen4 stores most RMSNorm parameters as a residual around zero and applies
    ``1 + weight`` at runtime. Some early community MLX conversions instead
    stored the direct gamma around one. Use the stable per-layer attention
    hyper-connection norms to identify that checkpoint-wide conversion, then
    recenter only modules backed by :class:`Qwen4ExpRMSNorm`.

    The MTP head is normalized using the base-model decision. Its trained norm
    means are not independently centered near zero, so sampling the MTP head
    alone would be ambiguous.
    """
    named_modules = getattr(model, "named_modules", None)
    if named_modules is None:
        return

    anchors = [
        value
        for key, value in weights.items()
        if _RMSNORM_CENTER_ANCHOR_RE.fullmatch(key)
        and isinstance(value, mx.array)
        and mx.issubdtype(value.dtype, mx.floating)
    ]
    if len(anchors) < _RMSNORM_CENTER_MIN_ANCHORS:
        return

    means = mx.stack([mx.mean(value.astype(mx.float32)) for value in anchors])
    median = mx.median(means)
    ones_count = mx.sum((means > 0.5).astype(mx.int32))
    mx.eval(median, ones_count)
    median_value = float(median.item())
    ones_vote_value = int(ones_count.item()) / len(anchors)

    ones_centered = (
        ones_vote_value >= _RMSNORM_ONES_CENTERED_VOTE
        and _RMSNORM_ONES_CENTERED_MEDIAN_MIN
        <= median_value
        <= _RMSNORM_ONES_CENTERED_MEDIAN_MAX
    )
    zero_centered = (
        ones_vote_value <= _RMSNORM_ZERO_CENTERED_VOTE
        and _RMSNORM_ZERO_CENTERED_MEDIAN_MIN
        <= median_value
        <= _RMSNORM_ZERO_CENTERED_MEDIAN_MAX
    )
    if not ones_centered:
        if not zero_centered:
            logger.warning(
                "Qwen4-Exp RMSNorm checkpoint centering is ambiguous "
                "(%d anchors, median %.4f, ones-centered vote %.1f%%); "
                "leaving weights unchanged",
                len(anchors),
                median_value,
                ones_vote_value * 100.0,
            )
        return

    logger.info(
        "Canonicalized %d ones-centered Qwen4-Exp RMSNorm tensors "
        "(%d anchors, median %.4f)",
        _recenter_rmsnorm_weights(model, weights),
        len(anchors),
        median_value,
    )


def _recenter_rmsnorm_weights(model, weights) -> int:
    target_keys = {
        f"{path}.weight"
        for path, module in model.named_modules()
        if isinstance(module, Qwen4ExpRMSNorm)
    }
    normalized = 0
    for key in target_keys:
        value = weights.get(key)
        if not isinstance(value, mx.array) or not mx.issubdtype(
            value.dtype, mx.floating
        ):
            continue
        # Subtract in FP32: in BF16 it can lose information for direct gamma
        # values below 0.5, which occur in the trained MTP head. Keep the
        # checkpoint dtype when it holds the residual exactly (gammas in
        # [0.5, 2] always do), so 1 + weight is unchanged and BF16-only kernels
        # such as the fused hyper-connection norm still apply.
        residual = value.astype(mx.float32) - 1.0
        narrow = residual.astype(value.dtype)
        exact = mx.array_equal(narrow.astype(mx.float32), residual).item()
        weights[key] = narrow if exact else residual
        normalized += 1
    return normalized


def _from_mlx_lm_layout(model, weights):
    """Runtime names and splits for a checkpoint saved by mlx-lm's Qwen4 port."""
    if not any(key.startswith("model.layers.") for key in weights):
        return weights
    text = model.config.text_config
    renamed = {}
    for key, value in weights.items():
        for old, new in _MLX_LM_PREFIXES:
            if key.startswith(old):
                key = new + key[len(old) :]
                break
        table = _MLX_LM_NGRAM_TABLE_RE.sub(r".ngram_embedding.shards.\1.", key)
        if table != key:
            model._renamed_module_paths.add(table.rpartition(".")[0])
        renamed[table] = value
    # mlx-lm: appends each block's injection rows to its mix-down projection.
    for key in [k for k in renamed if "_hyper_connection.input_mix_weight_down." in k]:
        stacked = renamed[key]
        if stacked.shape[0] > text.hc_lowrank:
            inject = key.replace("input_mix_weight_down", "block_inject_weight")
            renamed[key] = stacked[: text.hc_lowrank]
            renamed[inject] = stacked[text.hc_lowrank :]
            model._renamed_module_paths.add(inject.rpartition(".")[0])
    # mlx-lm: drops the n-gram id constants, which the config determines.
    for path, module in model.named_modules():
        if path.endswith("ple.ple_embedding"):
            for name in _PLE_ID_CONSTANTS:
                renamed.setdefault(f"{path}.{name}", getattr(module, name))
    # mlx-lm: stores each Qwen4ExpRMSNorm weight as 1 + weight.
    _recenter_rmsnorm_weights(model, renamed)
    patch_key = "vision_tower.patch_embed.proj.weight"
    if patch_key in renamed and renamed[patch_key].ndim == 2:
        vision = model.config.vision_config
        renamed[patch_key] = renamed[patch_key].reshape(
            -1,
            vision.in_channels,
            vision.temporal_patch_size,
            vision.patch_size,
            vision.patch_size,
        )
    return renamed


_VISION_KEY_PREFIXES = (
    "vision_tower.",
    "model.vision_tower.",
    "model.visual.",
    "language_model.model.visual.",
)


def _is_vision_weight_key(key: str) -> bool:
    return any(key.startswith(p) for p in _VISION_KEY_PREFIXES)


def _safetensors_dtype_to_mx(raw: bytes, dtype: str, shape: list[int]) -> mx.array:
    if dtype == "BF16":
        arr = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return mx.array(np.ascontiguousarray(arr)).view(mx.bfloat16)
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").reshape(shape)
        return mx.array(np.ascontiguousarray(arr))
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape)
        return mx.array(np.ascontiguousarray(arr))
    if dtype == "F8_E4M3":
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        return mx.from_fp8(mx.array(np.ascontiguousarray(arr)), dtype=mx.bfloat16)
    raise TypeError(f"Unsupported lazy vision safetensors dtype: {dtype}")


class _LazyVisionDtypeStub:
    """Minimal attribute chain so ``model.vision_tower.patch_embed.proj.weight.dtype``
    resolves without loading the 893 MB vision tower into wired GPU memory."""

    def __init__(self, dtype: mx.Dtype):
        self.dtype = dtype


class _LazyVisionProjStub:
    def __init__(self, dtype: mx.Dtype):
        self.weight = _LazyVisionDtypeStub(dtype)


class _LazyVisionPatchStub:
    def __init__(self, dtype: mx.Dtype):
        self.proj = _LazyVisionProjStub(dtype)


class _LazyVisionTower:
    """On-demand F_NOCACHE vision_tower proxy: 0 MB idle wired RAM on 32 GB Macs."""

    def __init__(self, vision_config, model_path: Path):
        self._vision_config = vision_config
        self._model_path = Path(model_path)
        self.patch_embed = _LazyVisionPatchStub(mx.bfloat16)
        self._lock = threading.Lock()
        self._cached_vt: VisionModel | None = None
        self._evict_timer: threading.Timer | None = None
        self._ttl_s = float(os.environ.get("OMLX_LAZY_VISION_TTL", "60"))
        self._ram_evict_gb = float(os.environ.get("OMLX_LAZY_VISION_EVICT_GB", "24.0"))

    def _cancel_timer_locked(self) -> None:
        if self._evict_timer is not None:
            self._evict_timer.cancel()
            self._evict_timer = None

    def _evict_locked(self, reason: str) -> None:
        self._cancel_timer_locked()
        if self._cached_vt is not None:
            self._cached_vt = None
            mx.clear_cache()
            logger.info("Lazy F_NOCACHE ViT evicted (%s; 0 MB retained)", reason)

    @staticmethod
    def _ttl_evict_callback(self_ref: weakref.ref) -> None:
        inst = self_ref()
        if inst is None:
            return
        with inst._lock:
            if inst._evict_timer is not None:
                inst._evict_timer = None
            if inst._cached_vt is not None:
                # Release Python/MLX array references without calling mx.clear_cache()
                # from the background timer thread so active text decode never suffers
                # a surprise Metal buffer-pool flush.
                inst._cached_vt = None
                logger.info("Lazy F_NOCACHE ViT idle TTL expired (weights released)")

    def evict(self) -> None:
        with self._lock:
            self._evict_locked("manual")

    def _load_vision_weights(self) -> list[tuple[str, mx.array]]:
        index_path = self._model_path / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text()).get("weight_map", {})
            by_file: dict[str, list[str]] = {}
            for k, fname in weight_map.items():
                if _is_vision_weight_key(k):
                    by_file.setdefault(fname, []).append(k)
        else:
            single = self._model_path / "model.safetensors"
            by_file = {single.name: []}

        weights: dict[str, mx.array] = {}
        nocache = getattr(fcntl, "F_NOCACHE", None)
        for fname, keys in by_file.items():
            fpath = self._model_path / fname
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
                    k for k in hdr if k != "__metadata__" and _is_vision_weight_key(k)
                ]
                for k in target_keys:
                    ent = hdr[k]
                    s_off, e_off = ent["data_offsets"]
                    nbytes = e_off - s_off
                    chunks = []
                    off = dstart + s_off
                    rem = nbytes
                    while rem > 0:
                        part = os.pread(fd, min(rem, 16 * 1024 * 1024), off)
                        if not part:
                            raise OSError(f"Short read for vision tensor {k}")
                        chunks.append(part)
                        off += len(part)
                        rem -= len(part)
                    raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
                    norm_key = k
                    if norm_key.startswith("model.vision_tower."):
                        norm_key = "vision_tower." + norm_key[len("model.vision_tower.") :]
                    elif norm_key.startswith("model.visual."):
                        norm_key = "vision_tower." + norm_key[len("model.visual.") :]
                    elif norm_key.startswith("language_model.model.visual."):
                        norm_key = "vision_tower." + norm_key[len("language_model.model.visual.") :]
                    norm_key = sanitize_key(norm_key)
                    if norm_key.startswith("vision_tower."):
                        norm_key = norm_key[len("vision_tower.") :]
                    arr = _safetensors_dtype_to_mx(raw, ent["dtype"], ent["shape"])
                    if norm_key == "patch_embed.proj.weight":
                        vc = self._vision_config
                        if arr.ndim == 2:
                            arr = arr.reshape(
                                -1,
                                vc.in_channels,
                                vc.temporal_patch_size,
                                vc.patch_size,
                                vc.patch_size,
                            )
                        if (
                            arr.ndim == 5
                            and arr.shape[1] == vc.in_channels
                            and arr.shape[-1] != vc.in_channels
                        ):
                            arr = arr.transpose(0, 2, 3, 4, 1)
                    weights[norm_key] = arr
            finally:
                os.close(fd)
        return list(weights.items())

    def __call__(self, pixel_values: mx.array, grid_thw: mx.array):
        with self._lock:
            self._cancel_timer_locked()
            t0 = time.perf_counter()
            cache_hit = self._cached_vt is not None
            try:
                if self._cached_vt is None:
                    vt = VisionModel(self._vision_config)
                    vis_weights = self._load_vision_weights()
                    vt.load_weights(vis_weights, strict=True)
                    mx.eval(vt.parameters())
                    del vis_weights
                    self._cached_vt = vt
                t_load = time.perf_counter()
                out = self._cached_vt(pixel_values, grid_thw)
                if isinstance(out, tuple):
                    mx.eval(*[x for x in out if isinstance(x, mx.array)])
                else:
                    mx.eval(out)
                t_gpu = time.perf_counter()
            except Exception:
                self._evict_locked("error")
                raise

            active_gb = mx.get_active_memory() / (1024**3)
            if self._ttl_s <= 0 or active_gb > self._ram_evict_gb:
                self._evict_locked(
                    f"active_ram={active_gb:.2f}GB>{self._ram_evict_gb:.1f}GB"
                    if self._ttl_s > 0
                    else "ttl=0"
                )
                retained = "0 MB retained"
            else:
                timer = threading.Timer(
                    self._ttl_s, _LazyVisionTower._ttl_evict_callback, args=(weakref.ref(self),)
                )
                timer.daemon = True
                timer.start()
                self._evict_timer = timer
                retained = f"cached ttl={self._ttl_s:.0f}s"

            logger.info(
                "Lazy F_NOCACHE ViT encoded image (hit=%s): load=%.0f ms gpu=%.0f ms (total=%.0f ms, %s)",
                cache_hit,
                (t_load - t0) * 1e3,
                (t_gpu - t_load) * 1e3,
                (t_gpu - t0) * 1e3,
                retained,
            )
            return out


class Model(Qwen3_5Model):
    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config
        self._renamed_module_paths = set()
        ple_path = get_ple_runtime_model_path()
        lazy_vis = (
            config.vision_config is not None
            and os.environ.get("OMLX_LAZY_VISION", "1") != "0"
            and get_ple_runtime_mode() == "mmap"
            and ple_path is not None
        )
        object.__setattr__(self, "_lazy_vision", lazy_vis)
        if lazy_vis:
            object.__setattr__(
                self,
                "_lazy_vision_proxy",
                _LazyVisionTower(config.vision_config, ple_path),
            )
            logger.info(
                "Qwen4-Exp lazy F_NOCACHE vision_tower active (0 MB idle wired RAM)"
            )
        elif config.vision_config is not None:
            self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config, config)
        if get_mtp_runtime().enabled:
            self.mtp = Qwen4ExpMTPModule(config.text_config)
            self.language_model.bind_mtp_owner(self)

    def __getattr__(self, key: str):
        if key == "vision_tower":
            try:
                if object.__getattribute__(self, "_lazy_vision"):
                    return object.__getattribute__(self, "_lazy_vision_proxy")
            except AttributeError:
                pass
        return super().__getattr__(key)

    def quantization_path_aliases(self, path):
        if path not in self._renamed_module_paths:
            return ()
        source = path.replace("block_inject_weight", "input_mix_weight_down")
        source = source.replace(".ngram_embedding.shards.", ".ngram_embedding.")
        return source, source.removeprefix("language_model.")

    def sanitize(self, weights):
        weights = _from_mlx_lm_layout(self, weights)
        if get_loop_adapter_path() is not None:
            # The loop_adapter_mlx.safetensors shards share the model
            # directory but are not trunk weights.
            weights = {
                key: value
                for key, value in weights.items()
                if not _LOOP_TENSOR_RE.match(key)
            }
        if get_ple_runtime_mode() == "mmap" and not getattr(
            self, "_omlx_preserve_qwen4_ple_for_quantization", False
        ):
            for key in [key for key in weights if _NGRAM_STORAGE_RE.search(key)]:
                weights.pop(key)
        if getattr(self, "_lazy_vision", False) and not getattr(
            self, "_omlx_preserve_qwen4_ple_for_quantization", False
        ):
            dropped_vis = 0
            for key in [key for key in weights if _is_vision_weight_key(key)]:
                weights.pop(key)
                dropped_vis += 1
            if dropped_vis:
                logger.info(
                    "Dropped %d vision_tower tensors at load for lazy F_NOCACHE ViT",
                    dropped_vis,
                )
        weights = dequantize_fp8_weights(weights, copy_weights=False)
        for layer_id in getattr(self.config.text_config, "ple_layer_ids", ()):
            source_scale_key = (
                f"model.language_model.layers.{int(layer_id) - 1}.ple."
                "ple_embedding.ngram_embedding.weight_scale"
            )
            runtime_scale_key = (
                f"language_model.model.layers.{int(layer_id) - 1}.ple."
                "ple_embedding.ngram_embedding.weight_scale"
            )
            # Converted MLX checkpoints already use the runtime prefix. Do not
            # add the raw-HF default as a second key: sanitize_key() maps both
            # spellings to runtime_scale_key, and the default would otherwise
            # overwrite a real shared FP8 PLE scale during normalization.
            if (
                source_scale_key not in weights
                and runtime_scale_key not in weights
            ):
                weights[source_scale_key] = mx.ones((1,), dtype=mx.bfloat16)
        mtp_enabled = get_mtp_runtime().enabled

        normalized = {}
        for key, value in weights.items():
            mtp_key = next(
                (prefix for prefix in _MTP_PREFIXES if key.startswith(prefix)),
                None,
            )
            if mtp_key is not None:
                if not mtp_enabled:
                    continue
                key = "mtp." + key[len(mtp_key) :]
            normalized[key] = value
        weights = normalized

        if self.config.text_config.tie_word_embeddings:
            weights.pop("lm_head.weight", None)

        num_experts = int(getattr(self.config.text_config, "num_experts", 0) or 0)

        def stack_experts(prefix, expert_count):
            if f"{prefix}.switch_mlp.gate_proj.weight" in weights:
                return

            gate_up_key = next(
                (
                    key
                    for key in (
                        f"{prefix}.experts.gate_up_proj",
                        f"{prefix}.experts.gate_up_proj.weight",
                    )
                    if key in weights
                ),
                None,
            )
            if gate_up_key is not None:
                gate, up = mx.split(weights.pop(gate_up_key), 2, axis=-2)
                weights[f"{prefix}.switch_mlp.gate_proj.weight"] = gate
                weights[f"{prefix}.switch_mlp.up_proj.weight"] = up
                for down_key in (
                    f"{prefix}.experts.down_proj",
                    f"{prefix}.experts.down_proj.weight",
                ):
                    if down_key in weights:
                        weights[f"{prefix}.switch_mlp.down_proj.weight"] = weights.pop(
                            down_key
                        )
                        break
                for suffix in ("scales", "biases"):
                    key = f"{prefix}.experts.gate_up_proj.{suffix}"
                    if key in weights:
                        gate, up = mx.split(weights.pop(key), 2, axis=-2)
                        weights[f"{prefix}.switch_mlp.gate_proj.{suffix}"] = gate
                        weights[f"{prefix}.switch_mlp.up_proj.{suffix}"] = up
                    key = f"{prefix}.experts.down_proj.{suffix}"
                    if key in weights:
                        weights[f"{prefix}.switch_mlp.down_proj.{suffix}"] = (
                            weights.pop(key)
                        )
                return

            if f"{prefix}.experts.0.gate_proj.weight" not in weights:
                return
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for suffix in ("weight", "scales", "biases"):
                    first = f"{prefix}.experts.0.{projection}.{suffix}"
                    if first not in weights:
                        continue
                    weights[f"{prefix}.switch_mlp.{projection}.{suffix}"] = mx.stack(
                        [
                            weights.pop(
                                f"{prefix}.experts.{expert}.{projection}.{suffix}"
                            )
                            for expert in range(expert_count)
                        ]
                    )

        for layer_idx in range(self.config.text_config.num_hidden_layers):
            stack_experts(f"model.language_model.layers.{layer_idx}.mlp", num_experts)

        if mtp_enabled:
            mtp_num_experts = getattr(self.config.text_config, "mtp_num_experts", None)
            if mtp_num_experts is None:
                mtp_num_experts = num_experts
            mtp_layer_indices = sorted(
                {
                    int(key.split(".")[2])
                    for key in weights
                    if key.startswith("mtp.layers.")
                    and len(key.split(".")) > 2
                    and key.split(".")[2].isdigit()
                }
            )
            for layer_idx in mtp_layer_indices:
                stack_experts(f"mtp.layers.{layer_idx}.mlp", mtp_num_experts)

        sanitized = {}
        for key, value in weights.items():
            key = sanitize_key(key)
            key = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", key)
            if "conv1d.weight" in key and value.shape[-1] != 1:
                value = value.moveaxis(2, 1)
            sanitized[key] = value
        _normalize_ones_centered_rmsnorm_weights(self, sanitized)
        return sanitized

    def load_weights(self, weights, strict=True):
        result = super().load_weights(weights, strict=strict)
        loop_dir = get_loop_adapter_path()
        if loop_dir is not None:
            cd_omega, cd_ref = get_loop_cd_overrides()
            self.language_model.model.attach_loop(
                loop_dir, loop_cd_omega=cd_omega, loop_cd_ref=cd_ref
            )
            loop = self.language_model.model.loop
            logger.info(
                "Attached Qwen4-Exp loop sidecar from %s (T=%d, core %d-%d, omega=%.3f, ref=%s)",
                loop_dir,
                loop.num_passes,
                loop.core_start,
                loop.core_end,
                loop.loop_cd_omega,
                loop.loop_cd_ref,
            )
        mtp_enabled = get_mtp_runtime().enabled
        hybrid = 0 if mtp_enabled else fuse_hyper_connection_projections(self)
        fused_ple = fuse_resident_ple_embeddings(self)
        compiled = compile_hyper_connections(self)
        if mtp_enabled:
            logger.info(
                "Skipped Qwen4-Exp exact hybrid projections while "
                "Lightning MTP target verification is enabled"
            )
        logger.info(
            "Enabled Qwen4-Exp hyper-connection optimizations: "
            "%d exact hybrid projection pairs, %d compiled decode paths",
            hybrid,
            compiled,
        )
        if fused_ple:
            logger.info(
                "Fused %d resident Qwen4-Exp PLE table into one packed "
                "device-side embedding",
                fused_ple,
            )
        return result

    def close(self):
        """Release external PLE mmap handles during oMLX model unload."""
        for layer in self.language_model.model.layers:
            ple = getattr(layer, "ple", None)
            embedding = getattr(
                getattr(ple, "ple_embedding", None), "ngram_embedding", None
            )
            close = getattr(embedding, "close", None)
            if close is not None:
                close()

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
