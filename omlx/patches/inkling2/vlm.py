# SPDX-License-Identifier: Apache-2.0
"""Serve the mlx-lm Inkling 2 module on the VLM engine through mlx-vlm's model
interface."""

from __future__ import annotations

from pathlib import Path
import json
import logging
import os
import threading
from types import SimpleNamespace

import mlx.core as mx
import mlx_vlm.prompt_utils as prompt_utils
from mlx_lm.utils import load_model
from mlx_vlm.models.base import InputEmbeddingsFeatures, install_auto_processor_patch
from mlx_vlm.utils import get_model_path, load_processor

from . import INKLING2_MODEL_TYPES, apply_inkling2_patch
from . import model as inkling2
from .loader import _vision_name, _vlm_vision_name
from .processing import Inkling2Processor
from .vision import VisionTower

logger = logging.getLogger(__name__)

_UNSUPPORTED_INPUTS = ("pixel_values_videos", "input_values", "input_features")
_REGISTERED = False


class _LazyInkling2Vision:
    """On-demand Inkling 2 VisionTower loader (0 MiB idle wired RAM).

    Drops the ~607 MiB vision tower after load when OMLX_LAZY_VISION != "0",
    streaming vision weights from disk on image requests and evicting after
    OMLX_LAZY_VISION_TTL seconds of inactivity without calling mx.clear_cache()
    from the background timer thread.
    """

    def __init__(self, model_path: Path, vision_args, text_hidden_size: int):
        self._path = Path(model_path)
        self._vision_args = vision_args
        self._text_hidden_size = int(text_hidden_size)
        self._lock = threading.Lock()
        self._tower: VisionTower | None = None
        self._timer: threading.Timer | None = None
        self._ttl_s = float(os.environ.get("OMLX_LAZY_VISION_TTL", "60"))

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _evict(self) -> None:
        with self._lock:
            self._tower = None
            self._timer = None

    def _schedule_evict_locked(self) -> None:
        self._cancel_timer_locked()
        if self._ttl_s > 0:
            timer = threading.Timer(self._ttl_s, self._evict)
            timer.daemon = True
            timer.start()
            self._timer = timer

    def _load_tower_locked(self) -> VisionTower:
        if self._tower is not None:
            return self._tower
        idx_file = self._path / "model.safetensors.index.json"
        raw: dict[str, mx.array] = {}
        if idx_file.is_file():
            wmap = json.loads(idx_file.read_text()).get("weight_map", {})
            vis_files = sorted(
                {
                    fn
                    for k, fn in wmap.items()
                    if "visual" in k or "vision_tower" in k
                }
            )
            for fn in vis_files:
                loaded = mx.load(str(self._path / fn))
                for k, v in loaded.items():
                    if "visual" in k or "vision_tower" in k:
                        raw[k] = v
        else:
            single = self._path / "model.safetensors"
            if single.is_file():
                loaded = mx.load(str(single))
                for k, v in loaded.items():
                    if "visual" in k or "vision_tower" in k:
                        raw[k] = v
        tower = VisionTower(self._vision_args, self._text_hidden_size)
        mapped: list[tuple[str, mx.array]] = []
        for k, v in raw.items():
            if k.startswith("model.visual."):
                full = _vision_name(k)
            elif k.startswith("vision_tower."):
                full = _vlm_vision_name(k)
            elif k.startswith("model.vision_tower."):
                full = _vlm_vision_name(k[len("model.") :])
            else:
                continue
            if full.startswith("vision_tower."):
                mapped.append((full[len("vision_tower.") :], v))
        tower.load_weights(mapped, strict=False)
        mx.eval(tower.parameters())
        self._tower = tower
        return tower

    def __call__(self, pixel_values: mx.array, image_grid_thw) -> mx.array:
        with self._lock:
            self._cancel_timer_locked()
            tower = self._load_tower_locked()
            try:
                out = tower(pixel_values, image_grid_thw)
                mx.eval(out)
                return out
            finally:
                self._schedule_evict_locked()


def _register_mlx_vlm() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    # Without a MODEL_CONFIG entry apply_chat_template drops the image parts.
    model_config = getattr(prompt_utils, "MODEL_CONFIG", None)
    message_format = getattr(prompt_utils, "MessageFormat", None)
    for model_type in INKLING2_MODEL_TYPES:
        install_auto_processor_patch(model_type, Inkling2Processor)
        if isinstance(model_config, dict) and message_format is not None:
            model_config.setdefault(model_type, message_format.LIST_WITH_IMAGE_FIRST)
    _REGISTERED = True


class _LanguageModel:
    """The text forward of ``Model`` with the mlx-vlm call signature.

    It is not a module, so the model tree holds the text layers once. A block
    drafter attached to this object is passed to the forward explicitly.
    """

    def __init__(self, model: Model):
        self._model = model

    def __call__(self, inputs, cache=None, inputs_embeds=None, **kwargs):
        drafter = self.__dict__.get("_omlx_drafter")
        return self._model.forward(
            inputs, cache, inputs_embeds, drafter=drafter, **kwargs
        )

    @property
    def args(self):
        return self._model.args.text

    def __getattr__(self, name):
        return getattr(self._model, name)


class Model(inkling2.Model):
    @property
    def language_model(self) -> _LanguageModel:
        return _LanguageModel(self)

    def encode_image(self, pixel_values, image_grid_thw=None, **kwargs):
        lazy_vis = self.__dict__.get("_omlx_lazy_vision")
        if lazy_vis is not None:
            return lazy_vis(pixel_values, image_grid_thw)
        return super().encode_image(pixel_values, image_grid_thw)

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        for name in _UNSUPPORTED_INPUTS:
            if kwargs.get(name) is not None:
                raise ValueError(f"Inkling 2 does not support {name} in oMLX.")
        embeds = self.embed_inputs(
            input_ids,
            pixel_values,
            kwargs.get("image_grid_thw"),
            features=kwargs.get("cached_image_features"),
        )
        return InputEmbeddingsFeatures(inputs_embeds=embeds)


def load(model_path: str | Path, *, lazy: bool = False):
    """Load an Inkling 2 checkpoint with mlx-lm and its processor."""
    apply_inkling2_patch()
    _register_mlx_vlm()
    path = get_model_path(str(model_path))
    model, config = load_model(
        path,
        lazy=lazy,
        get_model_classes=lambda config: (Model, inkling2.ModelArgs),
    )
    if (
        os.environ.get("OMLX_LAZY_VISION", "1") != "0"
        and getattr(model, "vision_tower", None) is not None
        and model.args.vision is not None
    ):
        object.__setattr__(
            model,
            "_omlx_lazy_vision",
            _LazyInkling2Vision(path, model.args.vision, model.args.text.hidden_size),
        )
        delattr(model, "vision_tower")
        mx.clear_cache()
        logger.info(
            "Inkling 2 lazy vision_tower active (0 MiB idle wired RAM; loads on image)"
        )
    model.config = SimpleNamespace(
        model_type=model.model_type,
        image_token_id=model.args.image_token_id,
        eos_token_id=config.get("eos_token_id"),
        vocab_size=model.args.text.vocab_size,
        text_config=model.args.text,
        vision_config=model.args.vision,
    )
    processor = load_processor(path, True, eos_token_ids=model.config.eos_token_id)
    return model, processor
