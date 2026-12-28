# SPDX-License-Identifier: Apache-2.0
"""Synthetic M5 hardware & mathematical verification tests for Muse Glimmer Phase 1A.

Covers:
1. PackedLinear enablement for Muse Glimmer & DFlash-2, 4-way (q,k,v,gate) and
   2-way (gate,up) store fusion, and load-time quad_affine (gs=256 4x duplicate
   scale/bias deduplication) mixed with true gs=64 projections across all row
   regimes (matvec, small MPP, skinny NAX armed/unarmed, steel GEMM, oq_a8).
2. Zero persistent .T scale/bias allocation in qwen35_oq_a8 for PackedLinear.
3. Native M5 MPP TensorOps K4V2 (Affine4V2KVCache) attention (_MPP_ROWS_SOURCE
   and _MPP_ATTENTION_SOURCE) at Muse Glimmer GQA g=16 (32 Q / 2 KV, d=128) +
   DraftTree attend_rows spans.
4. Layer-wise "affine4_hybrid" (3.5-bit: 9x K4V2 + 4x K4V4 on 13 global layers).
5. Muse Glimmer LanguageModel skip_lm_head / skip_logits / logits_to_keep and
   packed 4-way attention + 2-way MLP parity.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.affine4 import (
    AFFINE4_HYBRID_SCHEME,
    Affine4KVCache,
    Affine4V2KVCache,
    _native_attention,
    _rows_lanes_as_assumed,
    hybrid_affine_cache_class,
)
from omlx.custom_kernels.nax import is_nax_available
from omlx.model_settings import validate_kv_compression_settings
from omlx.models.vlm import _SKIP_LOGITS_MODEL_TYPES
from omlx.patches import (
    mlx_vlm_muse_glimmer_compat,
    qwen35_oq_a8,
    qwen35_packed_linear,
    qwen35_verify_qmm,
)
from omlx.patches.mlx_lm_mtp import packed_rows
from omlx.turboquant_kv import quantized_cache_class

mlx_vlm_muse_glimmer_compat.apply_mlx_vlm_muse_glimmer_compat_patch()
from mlx_vlm.models.muse_glimmer.config import TextConfig  # noqa: E402
from mlx_vlm.models.muse_glimmer.language import LanguageModel  # noqa: E402


def _make_q4_linear(in_dims: int, out_dims: int, *, quad_gs256: bool, seed: int) -> nn.QuantizedLinear:
    mx.random.seed(seed)
    lin = nn.Linear(in_dims, out_dims, bias=False)
    lin.weight = (lin.weight * 0.05).astype(mx.bfloat16)
    qlin = lin.to_quantized(group_size=64, bits=4)
    if quad_gs256:
        # Simulate QAD/QAT gs=256 exported at gs=64: repeat every 4th scale/bias.
        s4 = mx.repeat(qlin.scales[:, ::4], 4, axis=1)
        b4 = mx.repeat(qlin.biases[:, ::4], 4, axis=1)
        qlin.scales = mx.contiguous(s4.astype(mx.bfloat16))
        qlin.biases = mx.contiguous(b4.astype(mx.bfloat16))
    else:
        # Force at least one distinct column per quad so true gs=64 is exercised.
        bump = (mx.arange(qlin.scales.shape[1], dtype=mx.bfloat16) % 4) * mx.array(
            1e-3, dtype=mx.bfloat16
        )
        qlin.scales = mx.contiguous((qlin.scales + bump[None, :]).astype(mx.bfloat16))
    mx.eval(qlin.weight, qlin.scales, qlin.biases)
    return qlin


@pytest.mark.skipif(not is_nax_available(), reason="Requires Apple M5 NAX TensorOps GPU")
def test_packed_linear_quad_affine_dedup_and_oq_a8_zero_copy():
    K = 512
    q_ref = _make_q4_linear(K, 256, quad_gs256=True, seed=11)
    k_ref = _make_q4_linear(K, 128, quad_gs256=True, seed=12)
    v_ref = _make_q4_linear(K, 128, quad_gs256=True, seed=13)
    g_ref = _make_q4_linear(K, 256, quad_gs256=True, seed=14)
    o_ref = _make_q4_linear(K, 256, quad_gs256=False, seed=15)  # abliterated-style gs=64

    assert qwen35_packed_linear.is_quad_affine(q_ref) is True
    assert qwen35_packed_linear.is_quad_affine(o_ref) is False

    orig_q_scale_bytes = q_ref.scales.nbytes
    orig_o_scale_bytes = o_ref.scales.nbytes

    class _DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _make_q4_linear(K, 256, quad_gs256=True, seed=11)
            self.k_proj = _make_q4_linear(K, 128, quad_gs256=True, seed=12)
            self.v_proj = _make_q4_linear(K, 128, quad_gs256=True, seed=13)
            self.gate_proj = _make_q4_linear(K, 256, quad_gs256=True, seed=14)
            self.o_proj = _make_q4_linear(K, 256, quad_gs256=False, seed=15)

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _DummyAttn()

    layer = _DummyLayer()
    replaced = qwen35_packed_linear._pack_layer(layer)
    assert replaced == 5

    attn = layer.self_attn
    # 4-way store fusion for (q, k, v, gate) with 4x deduplicated quad_affine scales!
    assert attn.q_proj.quad_affine is True
    assert attn.k_proj._store is attn.q_proj._store
    assert attn.v_proj._store is attn.q_proj._store
    assert attn.gate_proj._store is attn.q_proj._store
    assert attn.q_proj.packed_scales.nbytes == orig_q_scale_bytes // 4
    assert attn.q_proj.packed_biases.nbytes == orig_q_scale_bytes // 4

    # Abliterated-style o_proj automatically keeps full gs=64 scales!
    assert attn.o_proj.quad_affine is False
    assert attn.o_proj.packed_scales.nbytes == orig_o_scale_bytes

    # quantized_rows round-trip on quad_affine PackedLinear
    ids = mx.array([0, 7, 129, 255], dtype=mx.int32)
    rw, rs, rb = attn.q_proj.quantized_rows(ids)
    mx.eval(rw, rs, rb)
    assert mx.array_equal(rw, mx.take(q_ref.weight, ids, axis=0)).item()
    assert mx.array_equal(rs, mx.take(q_ref.scales, ids, axis=0)).item()
    assert mx.array_equal(rb, mx.take(q_ref.biases, ids, axis=0)).item()

    # Parity across all kernel regimes: matvec (1), small (2,5,8), skinny (16,33),
    # steel gemm (129), plus verify-armed skinny (2,8).
    mx.random.seed(99)
    for rows in (1, 2, 5, 8, 16, 33, 129):
        x = mx.random.normal((1, rows, K)).astype(mx.bfloat16)
        ref_outs = [q_ref(x), k_ref(x), v_ref(x), g_ref(x)]
        fused_outs = qwen35_packed_linear.project(
            (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj), x
        )
        assert fused_outs is not None
        o_ref_out = o_ref(x)
        o_pack_out = attn.o_proj(x)
        mx.eval(*ref_outs, *fused_outs, o_ref_out, o_pack_out)
        for ref_y, pack_y in zip(ref_outs, fused_outs):
            diff = float(mx.max(mx.abs(ref_y.astype(mx.float32) - pack_y.astype(mx.float32))).item())
            assert diff < 1e-2, f"rows={rows} quad fused diff={diff}"
        o_diff = float(mx.max(mx.abs(o_ref_out.astype(mx.float32) - o_pack_out.astype(mx.float32))).item())
        assert o_diff < 1e-2, f"rows={rows} gs64 diff={o_diff}"

    # Verify armed skinny route on M=2..8
    qwen35_verify_qmm.set_verify_qmm_armed(True)
    try:
        for rows in (2, 8):
            x = mx.random.normal((1, rows, K)).astype(mx.bfloat16)
            fused_outs = qwen35_packed_linear.project(
                (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj), x
            )
            o_pack_out = attn.o_proj(x)
            mx.eval(*fused_outs, o_pack_out)
            assert float(mx.max(mx.abs(q_ref(x).astype(mx.float32) - fused_outs[0].astype(mx.float32))).item()) < 1e-2
            assert float(mx.max(mx.abs(o_ref(x).astype(mx.float32) - o_pack_out.astype(mx.float32))).item()) < 1e-2
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)

    # qwen35_oq_a8 interaction: zero persistent .T cache on quad_affine PackedLinear,
    # zero-copy buffer alias on gs=64 PackedLinear, accurate prefill output at M=160!
    if qwen35_oq_a8._kernels_available():
        x_prefill = mx.random.normal((1, 160, K)).astype(mx.bfloat16)
        q_plan = qwen35_oq_a8.classify_linear(attn.q_proj)
        o_plan = qwen35_oq_a8.classify_linear(attn.o_proj)
        assert q_plan is not None and q_plan.packed is True
        assert o_plan is not None and o_plan.packed is True
        stage = qwen35_oq_a8.stage_a(x_prefill, q_plan.act_mode, q_plan.layout)
        yq_a8 = qwen35_oq_a8.apply_plan(attn.q_proj, stage, q_plan)
        yo_a8 = qwen35_oq_a8.apply_plan(attn.o_proj, stage, o_plan)
        mx.eval(yq_a8, yo_a8)
        # quad_affine module caches NO expanded scales on _omlx_oq_a8_prepared
        assert getattr(attn.q_proj, qwen35_oq_a8._PREPARED_ATTR, None) is None
        # gs=64 PackedLinear reuses packed_scales directly (zero .T copy)
        o_prep = getattr(attn.o_proj, qwen35_oq_a8._PREPARED_ATTR)
        assert o_prep[1] is attn.o_proj.packed_scales
        assert o_prep[2] is attn.o_proj.packed_biases
        # Accuracy vs BF16 reference (INT8 activation quant tolerance)
        q_rel = float(
            mx.max(mx.abs(yq_a8.astype(mx.float32) - q_ref(x_prefill).astype(mx.float32))).item()
            / mx.max(mx.abs(q_ref(x_prefill).astype(mx.float32))).item()
        )
        o_rel = float(
            mx.max(mx.abs(yo_a8.astype(mx.float32) - o_ref(x_prefill).astype(mx.float32))).item()
            / mx.max(mx.abs(o_ref(x_prefill).astype(mx.float32))).item()
        )
        assert q_rel < 0.05
        assert o_rel < 0.05


@pytest.mark.skipif(not is_nax_available(), reason="Requires Apple M5 NAX TensorOps GPU")
def test_native_mpp_k4v2_attention_muse_glimmer_gqa16():
    # Muse Glimmer exact head geometry: head_dim=128, kv_heads=2, q_heads=32 (g=16)
    mx.random.seed(2026)
    head_dim = 128
    kv_heads = 2
    q_heads = 32
    seq_len = 2048

    assert _rows_lanes_as_assumed(head_dim, 4, 2) is True

    cache = Affine4V2KVCache()
    keys = (mx.random.normal((1, kv_heads, seq_len, head_dim)) * 0.5).astype(mx.bfloat16)
    values = (mx.random.normal((1, kv_heads, seq_len, head_dim)) * 0.5).astype(mx.bfloat16)
    ks_proxy, vs_proxy = cache.update_and_fetch(keys, values)
    ks, vs = cache._unwrap(ks_proxy), cache._unwrap(vs_proxy)
    mx.eval(ks.norms, ks.indices, vs.norms, vs.indices)

    # Exact dequantized reference K and V in BF16/FP32
    k_deq = cache.key_codec.dequantize(ks).astype(mx.float32)
    v_deq = cache.value_codec.dequantize(vs).astype(mx.float32)
    mx.eval(k_deq, v_deq)
    scale = head_dim**-0.5

    for rows in (1, 4, 8, 16):
        q = (mx.random.normal((1, q_heads, rows, head_dim)) * 0.5).astype(mx.bfloat16)
        mask = "causal" if rows > 1 else None

        # Test both _MPP_ROWS_SOURCE (rows_kernel=True) and _MPP_ATTENTION_SOURCE (rows_kernel=False)
        out_rows = _native_attention(cache, q, ks, vs, scale, mask, rows_kernel=True)
        out_mpp = _native_attention(cache, q, ks, vs, scale, mask, rows_kernel=False)
        out_auto = cache.attention(q, ks_proxy, vs_proxy, scale=scale, mask=mask)
        assert out_rows is not None, f"_MPP_ROWS_SOURCE returned None for rows={rows}"
        assert out_mpp is not None, f"_MPP_ATTENTION_SOURCE returned None for rows={rows}"

        ref = mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32), k_deq, v_deq, scale=scale, mask=mask
        )
        mx.eval(out_rows, out_mpp, out_auto, ref)

        for label, cand in (("rows", out_rows), ("mpp", out_mpp), ("auto", out_auto)):
            cand_f = cand.astype(mx.float32)
            max_diff = float(mx.max(mx.abs(cand_f - ref)).item())
            assert max_diff < 5e-3, f"K4V2 {label} rows={rows} max_diff={max_diff}"

    # Verify DraftTree / packed_rows attend_rows path on Affine4V2KVCache
    tree_rows = 8
    depth = mx.arange(tree_rows, dtype=mx.int32)
    layout = packed_rows.RowLayout(mx.zeros_like(depth), depth, 1, tree_rows)
    starts, ends = cache.open_rows(tree_rows)
    spans = layout.spans(starts, ends, None)
    new_k = (mx.random.normal((tree_rows, kv_heads, head_dim)) * 0.5).astype(mx.bfloat16)
    new_v = (mx.random.normal((tree_rows, kv_heads, head_dim)) * 0.5).astype(mx.bfloat16)
    k_span, v_span = cache.append_rows(new_k, new_v, layout)
    q_span = (mx.random.normal((tree_rows, q_heads, 1, head_dim)) * 0.5).astype(mx.bfloat16)
    out_span = cache.attend_rows(q_span, k_span, v_span, scale, spans, layout)
    mx.eval(out_span)
    assert out_span.shape == (tree_rows, q_heads, 1, head_dim)
    assert cache.attends_rows() is True


def test_affine4_hybrid_scheme_assignment_and_settings():
    validate_kv_compression_settings(AFFINE4_HYBRID_SCHEME, 3.5)
    with pytest.raises(ValueError):
        validate_kv_compression_settings(AFFINE4_HYBRID_SCHEME, 4)

    # Muse Glimmer has 13 full-attention global layers: 9x K4V2 + 4x K4V4
    classes = [
        quantized_cache_class(AFFINE4_HYBRID_SCHEME, kv_ordinal=i, total_kv_layers=13)
        for i in range(13)
    ]
    assert all(cls is Affine4V2KVCache for cls in classes[:9])
    assert all(cls is Affine4KVCache for cls in classes[9:])
    assert hybrid_affine_cache_class(8, 13) is Affine4V2KVCache
    assert hybrid_affine_cache_class(9, 13) is Affine4KVCache

    caches = [cls(bits=cls.bits) for cls in classes]
    assert LanguageModel.packs_rows(caches) is True

    # Regression test for PagedSSDCacheManager / prefix_cache block signature bits:
    # mixed Affine4V2KVCache (3.0) + Affine4KVCache (4.0) must stamp 3.5 (not 3.0)
    # so expected turboquant_kv_bits=3.5 matches 100% on SSD / hot-cache prefix hits.
    from omlx.cache.paged_ssd_cache import (
        _block_turboquant_bits,
        _cache_compat_signature,
    )

    layer_types = ["RotatingKVCache", *[type(c).__name__ for c in caches]]
    layer_metas = [
        ("128", "128"),
        *[
            ("128", str(c.bits), "0", c.quantization_scheme, "128", "128")
            for c in caches
        ],
    ]
    assert _block_turboquant_bits(layer_types, layer_metas) == 3.5
    # Uniform affine4_v2 and affine4 keep their exact 3.0 and 4.0 stamps
    assert (
        _block_turboquant_bits(
            ["Affine4V2KVCache", "Affine4V2KVCache"],
            [
                ("128", "3.0", "0", "affine4_v2", "128", "128"),
                ("128", "3.0", "0", "affine4_v2", "128", "128"),
            ],
        )
        == 3.0
    )
    assert (
        _block_turboquant_bits(
            ["Affine4KVCache", "Affine4KVCache"],
            [
                ("128", "4", "0", "affine4", "128", "128"),
                ("128", "4", "0", "affine4", "128", "128"),
            ],
        )
        == 4.0
    )
    sig = _cache_compat_signature(
        model_name="muse_test",
        num_layers=len(layer_types),
        block_size=2048,
        layer_cache_types=layer_types,
        turboquant_kv_bits=_block_turboquant_bits(layer_types, layer_metas),
    )
    assert '"turboquant_kv_bits":3.5' in sig.replace(" ", "")


@pytest.mark.skipif(not is_nax_available(), reason="Requires Apple M5 NAX TensorOps GPU")
def test_muse_glimmer_language_skip_lm_head_and_packed_parity():
    assert "muse_glimmer" in _SKIP_LOGITS_MODEL_TYPES

    cfg = TextConfig(
        model_type="muse_glimmer",
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        sliding_window=128,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        layer_rope_theta=[10000.0, 10000.0, 10000.0, 0.0],
    )
    mx.random.seed(77)
    lm_ref = LanguageModel(cfg)
    lm_ref.apply(lambda x: x.astype(mx.bfloat16))
    nn.quantize(
        lm_ref,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: isinstance(m, nn.Linear),
    )
    # Repeat scales 4x on q/k/v/gate and gate/up/lm_head; keep true gs=64 on o_proj/down_proj
    for layer in lm_ref.layers:
        for proj in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.gate_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
        ):
            proj.scales = mx.contiguous(mx.repeat(proj.scales[:, ::4], 4, axis=1))
            proj.biases = mx.contiguous(mx.repeat(proj.biases[:, ::4], 4, axis=1))
    lm_ref.lm_head.scales = mx.contiguous(mx.repeat(lm_ref.lm_head.scales[:, ::4], 4, axis=1))
    lm_ref.lm_head.biases = mx.contiguous(mx.repeat(lm_ref.lm_head.biases[:, ::4], 4, axis=1))
    mx.eval(lm_ref.parameters())

    # Clone into packed model
    lm_packed = LanguageModel(cfg)
    lm_packed.apply(lambda x: x.astype(mx.bfloat16))
    nn.quantize(
        lm_packed,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: isinstance(m, nn.Linear),
    )
    lm_packed.load_weights(list(mlx_vlm_flat_params(lm_ref)))
    mx.eval(lm_packed.parameters())

    assert qwen35_packed_linear.enabled(lm_packed) is True
    packed_count = qwen35_packed_linear.pack_model(lm_packed)
    assert packed_count == 4 * 8 + 1  # 4 layers * 8 projections + lm_head = 33

    tokens = mx.array([[1, 15, 42, 108, 255, 300]], dtype=mx.int32)
    ref_out = lm_ref(tokens)
    pack_out = lm_packed(tokens)
    keep1_out = lm_packed(tokens, logits_to_keep=1)
    mx.eval(ref_out.logits, pack_out.logits, keep1_out.logits)

    diff = float(
        mx.max(mx.abs(ref_out.logits.astype(mx.float32) - pack_out.logits.astype(mx.float32))).item()
    )
    assert diff < 2e-2, f"Packed LanguageModel logits diff={diff}"
    assert mx.array_equal(keep1_out.logits, pack_out.logits[:, -1:]).item()

    # Verify skip_lm_head and skip_logits do NOT invoke lm_head at all
    head_calls = 0
    real_head = lm_packed.lm_head

    def _counted_head(x):
        nonlocal head_calls
        head_calls += 1
        return real_head(x)

    lm_packed.lm_head = _counted_head
    cache = lm_packed.make_cache()
    skipped1 = lm_packed(tokens[:, :4], cache=cache, skip_lm_head=True)
    skipped2 = lm_packed(tokens[:, 4:], cache=cache, skip_logits=True)
    mx.eval(skipped1.logits, skipped2.logits)
    assert head_calls == 0
    assert skipped1.logits.shape == (1, 1, 1)
    assert skipped2.logits.shape == (1, 1, 1)
    assert cache[3].offset == 6


def mlx_vlm_flat_params(module: nn.Module):
    from mlx.utils import tree_flatten

    return tree_flatten(module.parameters())


@pytest.mark.skipif(not is_nax_available(), reason="Requires Apple M5 NAX TensorOps GPU")
def test_pack_drafter_subslice_kv_fusion_and_unaligned_batch_k4v2():
    from omlx.affine4 import BatchAffine4V2KVCache

    K = 256

    class _DraftEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = _make_q4_linear(K * 2, K, quad_gs256=True, seed=201)

    class _DraftAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _make_q4_linear(K, 256, quad_gs256=True, seed=202)
            self.k_proj = _make_q4_linear(K, 128, quad_gs256=True, seed=203)
            self.v_proj = _make_q4_linear(K, 128, quad_gs256=True, seed=204)
            self.o_proj = _make_q4_linear(256, K, quad_gs256=True, seed=205)

    class _DraftMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = _make_q4_linear(K, 256, quad_gs256=True, seed=206)
            self.up_proj = _make_q4_linear(K, 256, quad_gs256=True, seed=207)
            self.down_proj = _make_q4_linear(256, K, quad_gs256=True, seed=208)

    class _DraftLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _DraftAttn()
            self.mlp = _DraftMLP()

    class _Drafter(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = _DraftEncoder()
            self.layers = [_DraftLayer()]

    drafter = _Drafter()
    k_ref = _make_q4_linear(K, 128, quad_gs256=True, seed=203)
    v_ref = _make_q4_linear(K, 128, quad_gs256=True, seed=204)
    count = qwen35_packed_linear.pack_drafter(drafter)
    assert count == 8  # encoder.fc + 7 layer projections
    assert isinstance(drafter.encoder.fc, qwen35_packed_linear.PackedLinear)
    assert drafter.encoder.fc.quad_affine is True

    # DFlash variants.py calls qwen35_verify_qmm.project(ctx_x, attn.k_proj, attn.v_proj)
    ctx_x = mx.random.normal((1, 9, K)).astype(mx.bfloat16)
    attn = drafter.layers[0].self_attn
    k_out, v_out = qwen35_verify_qmm.project(ctx_x, attn.k_proj, attn.v_proj)
    mx.eval(k_out, v_out)
    assert float(mx.max(mx.abs(k_out.astype(mx.float32) - k_ref(ctx_x).astype(mx.float32))).item()) < 1e-2
    assert float(mx.max(mx.abs(v_out.astype(mx.float32) - v_ref(ctx_x).astype(mx.float32))).item()) < 1e-2

    # Unaligned L=2053 batched K4V2 with left-padding across both native MPP kernels
    bcache = BatchAffine4V2KVCache(left_padding=[0, 19])
    bk = (mx.random.normal((2, 2, 2053, 128)) * 0.5).astype(mx.bfloat16)
    bv = (mx.random.normal((2, 2, 2053, 128)) * 0.5).astype(mx.bfloat16)
    bks, bvs = bcache.update_and_fetch(bk, bv)
    bq = (mx.random.normal((2, 32, 4, 128)) * 0.5).astype(mx.bfloat16)
    out_b = bcache.attention(bq, bks, bvs, scale=128**-0.5, mask="causal")
    out_b_rows = _native_attention(
        bcache,
        bq,
        bcache._unwrap(bks),
        bcache._unwrap(bvs),
        128**-0.5,
        "causal",
        rows_kernel=True,
    )
    assert out_b_rows is not None
    mx.eval(out_b, out_b_rows)
    assert float(mx.max(mx.abs(out_b.astype(mx.float32) - out_b_rows.astype(mx.float32))).item()) < 5e-3
