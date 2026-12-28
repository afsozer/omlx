# SPDX-License-Identifier: Apache-2.0
"""Synthetic 52-layer (39 sliding + 13 NoPE) tests for omlx.nope_vm."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_vlm.turboquant import TurboQuantMSEState

from omlx.nope_vm import (
    NoPECentroidIndex,
    excise_nope_span,
    mount_nope_cartridge,
    save_nope_cartridge,
)

_MockState = TurboQuantMSEState


def _muse_layer_types() -> list[str]:
    return [
        "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
        for i in range(52)
    ]


def _make_mock_caches(layer_types: list[str], total_tokens: int = 4096, quantized: bool = False):
    mx.random.seed(123)
    caches = []
    for idx, lt in enumerate(layer_types):
        if lt == "sliding_attention":
            # Rotating 2048 buffer
            k = mx.full((1, 2, 2048, 128), float(idx + 1), dtype=mx.bfloat16)
            v = mx.full((1, 2, 2048, 128), float(idx + 2), dtype=mx.bfloat16)
            caches.append(SimpleNamespace(keys=k, values=v, offset=total_tokens, max_size=2048))
        elif quantized:
            norms = mx.arange(total_tokens, dtype=mx.float32).reshape(1, 1, total_tokens)
            norms = mx.broadcast_to(norms, (1, 2, total_tokens)) + float(idx)
            inds = mx.arange(total_tokens, dtype=mx.uint32).reshape(1, 1, total_tokens, 1)
            inds = mx.broadcast_to(inds, (1, 2, total_tokens, 16))
            k_st = _MockState(norms=mx.contiguous(norms), indices=mx.contiguous(inds))
            v_st = _MockState(norms=mx.contiguous(norms) + 100.0, indices=mx.contiguous(inds) + 1)
            caches.append(
                SimpleNamespace(
                    keys=k_st,
                    values=v_st,
                    offset=total_tokens,
                    quantization_scheme="affine4",
                )
            )
        else:
            pos = mx.arange(total_tokens, dtype=mx.float32).reshape(1, 1, total_tokens, 1)
            k = mx.broadcast_to(pos + float(idx), (1, 2, total_tokens, 128)).astype(mx.bfloat16)
            v = mx.broadcast_to(pos + float(idx) + 500.0, (1, 2, total_tokens, 128)).astype(mx.bfloat16)
            caches.append(SimpleNamespace(keys=k, values=v, offset=total_tokens))
    return caches


@pytest.mark.parametrize("quantized", [False, True])
def test_excise_nope_span_preserves_sliding_and_data_exactness(quantized: bool):
    layer_types = _muse_layer_types()
    caches = _make_mock_caches(layer_types, total_tokens=4096, quantized=quantized)
    sliding_snaps = [
        (caches[i].keys, caches[i].values, caches[i].offset)
        for i, lt in enumerate(layer_types)
        if lt == "sliding_attention"
    ]

    # Snapshot original NoPE tensors before excision for exact bit-identity check
    orig_nope = {
        i: (caches[i].keys, caches[i].values)
        for i, lt in enumerate(layer_types)
        if lt == "full_attention"
    }

    # Guard rejects excising inside the 2048-token sliding tail
    with pytest.raises(ValueError, match="tail guard"):
        excise_nope_span(caches, layer_types, 1000, 2500, min_tail=2048)

    res = excise_nope_span(caches, layer_types, 512, 1536, min_tail=2048)
    assert res == {"removed_tokens": 1024, "layers_excised": 13}

    # All 39 sliding layers remain strictly untouched
    after_sliding = [
        (caches[i].keys, caches[i].values, caches[i].offset)
        for i, lt in enumerate(layer_types)
        if lt == "sliding_attention"
    ]
    for (k0, v0, o0), (k1, v1, o1) in zip(sliding_snaps, after_sliding):
        assert o0 == o1 == 4096
        assert mx.array_equal(k0, k1).item()
        assert mx.array_equal(v0, v1).item()

    # All 13 NoPE layers shrank from 4096 -> 3072 with exact bit-identical kept tokens
    expected_pos = np.concatenate([np.arange(0, 512), np.arange(1536, 4096)])
    for i, lt in enumerate(layer_types):
        if lt != "full_attention":
            continue
        c = caches[i]
        assert c.offset == 3072
        if quantized:
            got = np.asarray(c.keys.norms[0, 0], dtype=np.float32) - float(i)
            assert np.array_equal(got, expected_pos.astype(np.float32))
            assert c.keys.indices.shape == (1, 2, 3072, 16)
        else:
            ok, ov = orig_nope[i]
            ref_k = mx.concatenate([ok[:, :, :512], ok[:, :, 1536:4096]], axis=2)
            ref_v = mx.concatenate([ov[:, :, :512], ov[:, :, 1536:4096]], axis=2)
            assert c.keys.shape == (1, 2, 3072, 128)
            assert mx.array_equal(c.keys, ref_k).item()
            assert mx.array_equal(c.values, ref_v).item()


@pytest.mark.parametrize("quantized", [False, True])
def test_nope_cartridge_save_and_mount_roundtrip(tmp_path, quantized: bool):
    layer_types = _muse_layer_types()
    src = _make_mock_caches(layer_types, total_tokens=2048, quantized=quantized)
    cart_path = tmp_path / "libc_disasm.safetensors"

    saved = save_nope_cartridge(
        cart_path,
        src,
        layer_types,
        metadata={"model_id": "muse-glimmer-1.5", "content_desc": "libc.so.6 stubs"},
    )
    assert saved["num_tokens"] == 2048
    assert len(saved["nope_layer_indices"]) == 13

    # Mount in replace mode onto empty caches
    dst = [
        SimpleNamespace(
            keys=None,
            values=None,
            offset=0,
            **({"quantization_scheme": "affine4"} if quantized else {}),
        )
        for lt in layer_types
    ]
    mounted = mount_nope_cartridge(cart_path, dst, layer_types, mode="replace")
    assert mounted["mounted_tokens"] == 2048
    assert mounted["layers_mounted"] == 13
    assert mounted["metadata"]["content_desc"] == "libc.so.6 stubs"

    # Verify bit-exactness across all 13 NoPE layers and append mode (2048 -> 4096)
    mount_nope_cartridge(cart_path, dst, layer_types, mode="append")
    for i, lt in enumerate(layer_types):
        if lt != "full_attention":
            continue
        assert dst[i].offset == 4096
        if quantized:
            assert mx.array_equal(dst[i].keys.norms[:, :, :2048], src[i].keys.norms).item()
            assert mx.array_equal(dst[i].keys.norms[:, :, 2048:], src[i].keys.norms).item()
            assert mx.array_equal(dst[i].values.indices[:, :, 2048:], src[i].values.indices).item()
        else:
            assert mx.array_equal(dst[i].keys[:, :, :2048], src[i].keys).item()
            assert mx.array_equal(dst[i].keys[:, :, 2048:], src[i].keys).item()


@pytest.mark.parametrize("quantize_int8", [False, True])
def test_nope_centroid_index_top1_recall_16k(quantize_int8: bool):
    rng = np.random.default_rng(2026)
    total_tokens = 16384
    block_size = 64
    target_block = 173  # arbitrary deep needle block
    t0 = target_block * block_size

    # Background noise keys + sharp planted needle direction in kv_head 1
    keys = rng.standard_normal((1, 2, total_tokens, 128)).astype(np.float32) * 0.2
    needle_dir = rng.standard_normal((128,)).astype(np.float32)
    needle_dir /= np.linalg.norm(needle_dir)
    keys[0, 1, t0 : t0 + block_size, :] = needle_dir[None, :] * 3.0 + keys[0, 1, t0 : t0 + block_size, :] * 0.1

    idx = NoPECentroidIndex(block_size=block_size, quantize_int8=quantize_int8)
    idx.add_layer(3, keys)

    # GQA 32 Q heads -> 2 KV heads (16 Q heads each); only one head aims at needle_dir
    q = rng.standard_normal((32, 128)).astype(np.float32) * 0.05
    q[20] = needle_dir * 5.0

    t_start = time.perf_counter()
    top_blocks, top_scores = idx.query(3, q, top_k=5)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    assert top_blocks[0] == target_block
    assert top_scores[0] > top_scores[1]
    assert idx.block_token_range(3, target_block) == (t0, t0 + block_size)
    assert elapsed_ms < 10.0
    assert idx.memory_bytes() > 0


def test_nope_hybrid_cartridge_and_rebuild_codecs_hook(tmp_path):
    layer_types = _muse_layer_types()
    nope_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    rebuilt = []

    class _FakeHybridCache:
        def __init__(self, scheme: str, offset: int, dim: int = 128):
            self.quantization_scheme = scheme
            self.offset = offset
            self._dim = dim
            self.key_codec = None
            self.value_codec = None
            if offset > 0:
                norms = mx.zeros((1, 2, offset), dtype=mx.float16)
                w = 16 if scheme == "affine4" else 16
                vw = 16 if scheme == "affine4" else 8
                self.keys = _MockState(norms=norms, indices=mx.zeros((1, 2, offset, w), dtype=mx.uint32))
                self.values = _MockState(norms=norms, indices=mx.zeros((1, 2, offset, vw), dtype=mx.uint32))
            else:
                self.keys = None
                self.values = None

        @property
        def meta_state(self):
            return (str(self.offset), "3.0", "0", self.quantization_scheme, str(self._dim), str(self._dim))

        @meta_state.setter
        def meta_state(self, val):
            self.offset = int(val[0])
            self._dim = int(val[4])

        def rebuild_codecs(self, k, v):
            self.key_codec = f"k:{self.quantization_scheme}:{self._dim}"
            self.value_codec = f"v:{self.quantization_scheme}:{self._dim}"
            rebuilt.append(self.key_codec)

    src = []
    dst = []
    for i, lt in enumerate(layer_types):
        if lt != "full_attention":
            src.append(SimpleNamespace(keys=None, values=None, offset=512))
            dst.append(SimpleNamespace(keys=None, values=None, offset=0))
        else:
            ord_idx = nope_indices.index(i)
            sch = "affine4_v2" if ord_idx < 9 else "affine4"
            src.append(_FakeHybridCache(sch, 512))
            dst.append(_FakeHybridCache(sch, 0))

    cart = tmp_path / "hybrid.safetensors"
    saved = save_nope_cartridge(cart, src, layer_types, {"content_desc": "hybrid test"})
    assert saved["kv_scheme"] == "hybrid"
    assert sorted(saved["kv_schemes"]) == ["affine4", "affine4_v2"]

    mount_nope_cartridge(cart, dst, layer_types, mode="replace")
    assert len(rebuilt) == 13
    assert dst[nope_indices[0]].key_codec == "k:affine4_v2:128"
    assert dst[nope_indices[-1]].key_codec == "k:affine4:128"


def test_nope_cartridge_rejects_untrusted_namedtuple_class(tmp_path):
    layer_types = _muse_layer_types()
    src = _make_mock_caches(layer_types, total_tokens=64, quantized=True)
    cart_path = tmp_path / "tampered.safetensors"
    save_nope_cartridge(cart_path, src, layer_types)

    meta_path = cart_path.with_suffix(".safetensors.json")
    sidecar = json.loads(meta_path.read_text())
    first_nope = str(sidecar["nope_layer_indices"][0])
    sidecar["layers"][first_nope]["k"]["module"] = "os"
    sidecar["layers"][first_nope]["k"]["qualname"] = "system"
    meta_path.write_text(json.dumps(sidecar))

    dst = [
        SimpleNamespace(
            keys=None,
            values=None,
            offset=0,
            **({"quantization_scheme": "affine4"} if lt == "full_attention" else {}),
        )
        for lt in layer_types
    ]
    with pytest.raises(ValueError, match="Disallowed or mismatched cartridge state class"):
        mount_nope_cartridge(cart_path, dst, layer_types, mode="replace")

