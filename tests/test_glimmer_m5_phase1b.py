# SPDX-License-Identifier: Apache-2.0
"""Synthetic unit tests for Muse Glimmer M5 Phase 1B optimizations (<50 MB RAM)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from omlx.patches.mlx_lm_mtp import draft_tree
from omlx.patches.mlx_vlm_muse_glimmer_compat import (
    apply_mlx_vlm_muse_glimmer_compat_patch,
)
from omlx.speculative import dflash as dflash_mod
from omlx.speculative.dflash import drafter as drafter_mod
from omlx.speculative.dflash import variants, vocabulary


class _CountingLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.calls = 0

    def __call__(self, x: mx.array) -> mx.array:
        self.calls += 1
        return self.proj(x)


def test_variants_project_qkv_reads_kv_once():
    mx.random.seed(7)
    h, qd, kvd = 16, 16, 8

    class _FakeAttn:
        _project_kv = None
        n_heads = 2
        n_kv_heads = 1
        head_dim = 8

        def __init__(self):
            self.q_proj = _CountingLinear(h, qd)
            self.k_proj = _CountingLinear(h, kvd)
            self.v_proj = _CountingLinear(h, kvd)

    attn = _FakeAttn()
    x = mx.random.normal((1, 4, h)).astype(mx.bfloat16)
    ctx = mx.random.normal((1, 3, h)).astype(mx.bfloat16)

    q, kc, vc, kb, vb = variants.project_qkv(attn, x, ctx)
    mx.eval(q, kc, vc, kb, vb)
    assert attn.q_proj.calls == 1
    assert attn.k_proj.calls == 1
    assert attn.v_proj.calls == 1
    assert mx.allclose(q, attn.q_proj.proj(x), atol=1e-2)
    assert mx.allclose(kc, attn.k_proj.proj(ctx), atol=1e-2)
    assert mx.allclose(vc, attn.v_proj.proj(ctx), atol=1e-2)
    assert mx.allclose(kb, attn.k_proj.proj(x), atol=1e-2)
    assert mx.allclose(vb, attn.v_proj.proj(x), atol=1e-2)

    # Empty context edge case
    empty_ctx = mx.zeros((1, 0, h), dtype=mx.bfloat16)
    q2, kc2, vc2, kb2, vb2 = variants.project_qkv(attn, x, empty_ctx)
    assert kc2.shape == (1, 0, kvd) and vc2.shape == (1, 0, kvd)
    assert mx.allclose(kb2, kb, atol=1e-5) and mx.allclose(vb2, vb, atol=1e-5)


def test_vocabulary_zero_copy_avoids_large_scattered_copy(monkeypatch):
    # Build a Muse-like vocabulary where leading Latin group is scattered and huge.
    vocab = 81920
    first_added = 80000
    scripts = (["latin", "cyrillic", "latin", "cjk"] * (first_added // 4)) + [None] * (
        vocab - first_added
    )
    monkeypatch.setattr(vocabulary, "_list_tokens", lambda *_: (scripts, [first_added]))
    monkeypatch.setattr(vocabulary, "token_script", lambda s: s)
    monkeypatch.setenv("OMLX_DFLASH_VOCAB_MODE", "auto")
    monkeypatch.setenv("OMLX_DFLASH_VOCAB_MAX_COPY_ROWS", "4096")
    monkeypatch.setenv("OMLX_DFLASH_VOCAB_PREFIX_ROWS", "32768")

    head = nn.QuantizedLinear(64, vocab, bias=False, group_size=64, bits=4)
    mx.eval(head.parameters())

    take_calls = []
    orig_take = mx.take
    monkeypatch.setattr(
        mx, "take", lambda *a, **kw: (take_calls.append(1), orig_take(*a, **kw))[1]
    )

    dv = vocabulary.DraftVocabulary.build(head, object())
    assert dv is not None
    sel = dv.select([[10, 500, 80001]])
    assert sel is not None
    assert sel.rows == 32768 + (vocab - first_added)
    assert take_calls == []  # Zero mx.take copy!
    # Out-of-prefix token falls back cleanly to full head (None)
    assert dv.select([[40000]]) is None

    # Explicit off mode disables DraftVocabulary completely
    monkeypatch.setenv("OMLX_DFLASH_VOCAB_MODE", "off")
    assert vocabulary.DraftVocabulary.build(head, object()) is None


def test_drafter_kept_default_and_sidecar_roundtrip(tmp_path):
    assert drafter_mod._KEPT_REQUESTS <= 8

    # Minimal mock drafter instance without running full model init
    d = drafter_mod.DFlashDrafter.__new__(drafter_mod.DFlashDrafter)
    d._kept = drafter_mod.OrderedDict()
    ctx = mx.random.normal((1, 16, 64)).astype(mx.bfloat16)
    q = tuple(mx.quantize(ctx, group_size=64, bits=4))
    mx.eval(*q)
    d._kept["req1"] = drafter_mod._KeptContext(
        tokens=list(range(16)),
        context=q,
        end=16,
        dtype=mx.bfloat16,
        cache_keys=(("img", "abc"),),
    )
    sidecar = tmp_path / "dflash_ctx.safetensors"
    assert d.save_kept_sidecar("req1", sidecar)

    d2 = drafter_mod.DFlashDrafter.__new__(drafter_mod.DFlashDrafter)
    d2._kept = drafter_mod.OrderedDict()
    assert d2.load_kept_sidecar("req2", sidecar)
    restored = d2._kept["req2"]
    assert restored.end == 16
    assert restored.tokens == list(range(16))
    assert restored.cache_keys == (("img", "abc"),)
    for a, b in zip(q, restored.context):
        assert mx.array_equal(a, b).item()


def test_draft_tree_step_settle_greedy():
    # Tree: root(0)->1(token 5), root(0)->2(token 3), node 1->3(token 7)
    tokens = mx.array([1, 5, 3, 7], dtype=mx.int32)
    depths = mx.array([0, 1, 1, 2], dtype=mx.int32)
    paths = mx.array([0b0001, 0b0011, 0b0101, 0b1011], dtype=mx.int32)
    children = mx.full((4, 3), -1, dtype=mx.int32)
    candidates = mx.zeros((4, 4), dtype=mx.int32)
    laws = mx.zeros((4, 4), dtype=mx.float32)
    tree = draft_tree.DraftTree(tokens, depths, paths, children, candidates, laws, 16)
    step = draft_tree.TreeStep(tree)

    # Greedy target picks: root->5, node1->7, node2->9, node3->2
    logits = mx.full((1, 4, 16), -10.0, dtype=mx.float32)
    logits[0, 0, 5] = 10.0
    logits[0, 1, 7] = 10.0
    logits[0, 2, 9] = 10.0
    logits[0, 3, 2] = 10.0
    step.settle(logits, None)
    mx.eval(step.packet)
    slots, picks = step.kept_rows()
    assert slots == [0, 1, 3]
    assert picks == [5, 7, 2]


def test_lazy_vision_stack_quantized_roundtrip_and_ttl(tmp_path, monkeypatch):
    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer import Model
    from mlx_vlm.models.muse_glimmer.config import (
        ModelConfig,
        TextConfig,
        VisionConfig,
    )

    text = TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[10000.0, 0],
    )
    vision = VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        patch_size=2,
        patch_temporal=2,
        merge_size=2,
        pos_emb_height=4,
        pos_emb_width=4,
        max_position_embeddings=16,
        layer_types=["window_attention", "full_attention"],
    )
    cfg = ModelConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=7,
        video_token_id=6,
        out_hidden_size=256,
        projector_hidden_size=64,
    )
    eager = Model(cfg)
    qcfg = {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
        "vision_tower.layers.0.mlp.fc2": {"bits": 8, "group_size": 32, "mode": "affine"},
    }

    def pred(path, mod):
        if not hasattr(mod, "to_quantized"):
            return False
        if not path.startswith("vision_tower.layers."):
            return False
        return qcfg.get(path, {"bits": 4, "group_size": 32, "mode": "affine"})

    nn.quantize(eager, class_predicate=pred)
    mx.eval(eager.parameters())
    flat = dict(tree_flatten(eager.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), flat)
    cfg_dict = asdict(cfg)
    cfg_dict["quantization_config"] = qcfg
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict))

    monkeypatch.setenv("OMLX_LAZY_VISION", "1")
    monkeypatch.setenv("OMLX_LAZY_VISION_TTL", "0.2")
    lazy_cfg = ModelConfig.from_dict({**cfg_dict, "model_path": str(tmp_path)})
    lazy_cfg.model_path = str(tmp_path)
    lazy_model = Model(lazy_cfg)
    assert getattr(lazy_model, "_lazy_vision") is True
    # Vision parameters are not resident on the lazy module tree
    param_keys = {k for k, _ in tree_flatten(lazy_model.parameters())}
    assert not any(k.startswith(("vision_tower.", "vision_adapter.", "vision_projection.")) for k in param_keys)
    assert lazy_model.vision_tower.patch_embedder.patch_embedding.weight.dtype == mx.bfloat16

    # sanitize drops vision tensors when lazy
    sanitized = lazy_model.sanitize(flat)
    assert not any(k.startswith(("vision_tower.", "vision_adapter.", "vision_projection.")) for k in sanitized)

    # Cached image features bypass loading Shard 4 completely
    input_ids = mx.array([[1, 7, 7, 7, 7, 2]], dtype=mx.int32)
    dummy_pv = mx.zeros((16, 2 * 3 * 2 * 2), dtype=mx.bfloat16)
    dummy_grid = mx.array([[1, 4, 4]], dtype=mx.int32)
    cached_feat = mx.zeros((4, 64), dtype=mx.bfloat16)
    emb_cached = lazy_model.get_input_embeddings(
        input_ids=input_ids,
        pixel_values=dummy_pv,
        image_grid_thw=dummy_grid,
        cached_image_features=cached_feat,
    )
    mx.eval(emb_cached.inputs_embeds)
    assert object.__getattribute__(lazy_model, "_lazy_vision_proxy")._cached is None

    # Uncached encode matches eager output numerically and evicts after TTL
    ref_out = eager.encode_image(dummy_pv, image_grid_thw=dummy_grid)
    lazy_out = lazy_model.encode_image(dummy_pv, image_grid_thw=dummy_grid)
    mx.eval(ref_out, lazy_out)
    assert mx.allclose(ref_out, lazy_out, atol=1e-2, rtol=1e-2)
    assert object.__getattribute__(lazy_model, "_lazy_vision_proxy")._cached is not None
    time.sleep(0.35)
    assert object.__getattribute__(lazy_model, "_lazy_vision_proxy")._cached is None


def test_muse_glimmer_forwards_lm_head_kwargs():
    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer import Model
    from mlx_vlm.models.muse_glimmer.config import ModelConfig, TextConfig, VisionConfig

    cfg = ModelConfig(
        text_config=TextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            sliding_window=8,
            layer_types=["full_attention"],
            layer_rope_theta=[0],
        ),
        vision_config=VisionConfig(
            hidden_size=8,
            intermediate_size=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            patch_size=2,
            patch_temporal=2,
            merge_size=2,
            pos_emb_height=4,
            pos_emb_width=4,
            layer_types=["full_attention"],
        ),
        out_hidden_size=32,
        projector_hidden_size=16,
    )
    model = Model(cfg)
    seen = {}

    class _FakeLM(nn.Module):
        def __call__(self, inputs, cache=None, inputs_embeds=None, logits_to_keep=0, skip_lm_head=False):
            seen["logits_to_keep"] = logits_to_keep
            seen["skip_lm_head"] = skip_lm_head
            return SimpleNamespace(logits=None)

    model.language_model = _FakeLM()
    # Keep embed_norm / embed_tokens present for get_input_embeddings
    model.language_model.model = SimpleNamespace(
        embed_norm=lambda x: x,
        embed_tokens=lambda ids: mx.zeros((*ids.shape, 16), dtype=mx.bfloat16),
    )
    model(mx.array([[1, 2, 3]]), logits_to_keep=1, skip_lm_head=True)
    assert seen == {"logits_to_keep": 1, "skip_lm_head": True}
