# SPDX-License-Identifier: Apache-2.0
"""FastAPI tests for NoPE KV Cartridges & Surgical GC endpoints (/v1/nope/cartridges*).

Uses a tiny synthetic 4-layer Muse Glimmer MLX model (< 20 MB RAM) and an
isolated tmp_path cartridge directory — never loads the 30B checkpoint and
never touches ~/.omlx/nope_cartridges/.
"""

from __future__ import annotations

import concurrent.futures
from types import SimpleNamespace

import mlx.core as mx
import pytest
from fastapi.testclient import TestClient

from omlx import server as omlx_server
from omlx.patches import mlx_vlm_muse_glimmer_compat

mlx_vlm_muse_glimmer_compat.apply_mlx_vlm_muse_glimmer_compat_patch()
from mlx_vlm.models.muse_glimmer.config import TextConfig  # noqa: E402
from mlx_vlm.models.muse_glimmer.language import LanguageModel  # noqa: E402


class _TinyTokenizer:
    """Deterministic byte/token-id tokenizer for synthetic NoPE API testing."""

    eos_token_id = 255

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (b % 250) for b in text.encode("utf-8")]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        chars = [chr(65 + (int(t) % 26)) for t in token_ids]
        return "".join(chars)

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = True
    ) -> str:
        body = "\n".join(f"{m.get('role', 'user')}:{m.get('content', '')}" for m in messages)
        if add_generation_prompt:
            body += "\nassistant:"
        return body


@pytest.fixture()
def nope_test_client(monkeypatch, tmp_path):
    cart_dir = tmp_path / "nope_cartridges"
    monkeypatch.setenv("OMLX_NOPE_CARTRIDGE_DIR", str(cart_dir))

    # Build tiny synthetic 4-layer Muse Glimmer LanguageModel (2 sliding + 2 full NoPE)
    # head_dim=64 satisfies Affine4V2KVCache's power-of-two RHT dimension >= 32.
    cfg = TextConfig(
        model_type="muse_glimmer",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        sliding_window=8,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        layer_rope_theta=[10000.0, 0.0, 10000.0, 0.0],
    )
    mx.random.seed(1234)
    lm = LanguageModel(cfg)
    lm.apply(lambda x: x.astype(mx.bfloat16))
    mx.eval(lm.parameters())

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="nope-test-mlx")
    busy_flag = {"busy": False}
    fake_scheduler = SimpleNamespace(
        has_unfinished_requests=lambda: busy_flag["busy"],
        max_model_len=512,
    )
    fake_core = SimpleNamespace(
        _mlx_executor=executor, _mlx_stream=None, scheduler=fake_scheduler
    )
    fake_engine = SimpleNamespace(
        _vlm_model=SimpleNamespace(language_model=lm),
        _tokenizer=_TinyTokenizer(),
        _engine=SimpleNamespace(engine=fake_core),
    )

    lease_calls = {"acquire": 0, "release": 0}

    async def _fake_get_engine_for_model(model_id, lease=None, **kwargs):
        lease_calls["acquire"] += 1
        if lease is not None:
            lease.model_id = "Muse-Glimmer-Synthetic-Test"
        return fake_engine

    class _FakePool:
        async def release_engine(self, model_id):
            lease_calls["release"] += 1

    monkeypatch.setattr(omlx_server, "get_engine_for_model", _fake_get_engine_for_model)
    monkeypatch.setattr(omlx_server, "get_engine_pool", lambda: _FakePool())
    monkeypatch.setattr(omlx_server, "_accepts_requests_without_key", lambda: False)
    monkeypatch.setattr(omlx_server._server_state, "api_key", "test-secret-key")
    monkeypatch.setattr(omlx_server, "allows_unauthenticated_inference", lambda: False)

    client = TestClient(omlx_server.app)
    yield client, cart_dir, lease_calls, busy_flag
    executor.shutdown(wait=True)


def test_nope_api_auth_and_path_traversal_rejection(nope_test_client):
    client, cart_dir, lease_calls, _busy_flag = nope_test_client

    # 1. Missing or wrong API key -> 401
    r_no_auth = client.get("/v1/nope/cartridges")
    assert r_no_auth.status_code == 401
    r_bad_auth = client.get(
        "/v1/nope/cartridges", headers={"Authorization": "Bearer wrong-key"}
    )
    assert r_bad_auth.status_code == 401

    headers = {"Authorization": "Bearer test-secret-key"}

    # 2. Path traversal and malformed names rejected with 400 before touching engine_pool!
    bad_names = [
        "../etc_passwd",
        "..",
        "sub/dir",
        ".hidden",
        "bad$name",
        "space name",
        "",
        "a" * 65,
    ]
    for bad in bad_names:
        r_save = client.post(
            "/v1/nope/cartridges/save",
            headers=headers,
            json={"name": bad, "model": "muse-glimmer-1.5-omlx", "text": "hello world"},
        )
        assert r_save.status_code in (400, 422), f"save accepted bad name {bad!r}"

        if bad:
            r_query = client.post(
                "/v1/nope/cartridges/query",
                headers=headers,
                json={"cartridges": [bad], "prompt": "question?"},
            )
            assert r_query.status_code in (400, 422), f"query accepted bad name {bad!r}"

    r_del_trav = client.delete("/v1/nope/cartridges/..%2Fescape", headers=headers)
    assert r_del_trav.status_code == 400
    r_del_slash = client.delete("/v1/nope/cartridges/nested/cart", headers=headers)
    assert r_del_slash.status_code == 400

    # Zero engine leases acquired during rejected requests!
    assert lease_calls["acquire"] == 0
    assert not cart_dir.exists() or list(cart_dir.iterdir()) == []


def test_nope_api_save_excise_list_multi_query_and_delete(nope_test_client):
    client, cart_dir, lease_calls, busy_flag = nope_test_client
    headers = {"Authorization": "Bearer test-secret-key"}

    # 1. Save cartridge A (plain text)
    text_a = "CVE_A vuln_alpha_parse at 0xdeadbeef1337cafe "
    r_save_a = client.post(
        "/v1/nope/cartridges/save",
        headers=headers,
        json={
            "name": "cve_alpha",
            "model": "muse-glimmer-1.5-omlx",
            "text": text_a,
            "description": "Alpha binary audit notes",
        },
    )
    assert r_save_a.status_code == 200, r_save_a.text
    body_a = r_save_a.json()
    assert body_a["name"] == "cve_alpha"
    assert body_a["num_tokens"] == len(text_a.encode("utf-8"))
    assert body_a["excised_tokens"] == 0
    assert body_a["kv_schemes"] == ["affine4", "affine4_v2"]
    assert body_a["size_mb"] > 0
    assert (cart_dir / "cve_alpha.safetensors").is_file()
    assert (cart_dir / "cve_alpha.safetensors.json").is_file()

    # 2. Save cartridge B with mid-context O(1) surgical excision [5, 15)
    # Total len = 36 bytes/tokens, sliding_window=8 -> end=15 <= 36 - 8 = 28 (valid!)
    text_b = "HEAD_01234_JUNK_56789_CVE_B_TAIL_END"
    r_save_b = client.post(
        "/v1/nope/cartridges/save",
        headers=headers,
        json={
            "name": "cve_beta",
            "model": "muse-glimmer-1.5-omlx",
            "text": text_b,
            "description": "Beta stack pivot notes (excised)",
            "excise": [5, 15],
        },
    )
    assert r_save_b.status_code == 200, r_save_b.text
    body_b = r_save_b.json()
    assert body_b["excised_tokens"] == 10
    assert body_b["num_tokens"] == len(text_b.encode("utf-8")) - 10
    assert body_b["excise_ms"] >= 0.0

    # Verify tail-guard violation returns HTTP 400 cleanly
    r_bad_excise = client.post(
        "/v1/nope/cartridges/save",
        headers=headers,
        json={
            "name": "bad_tail",
            "text": text_b,
            "excise": [5, 33],  # 33 > 36 - 8
        },
    )
    assert r_bad_excise.status_code == 400

    # 3. GET /v1/nope/cartridges lists both cartridges
    r_list = client.get("/v1/nope/cartridges", headers=headers)
    assert r_list.status_code == 200
    listed = r_list.json()
    assert listed["count"] == 2
    by_name = {item["name"]: item for item in listed["cartridges"]}
    assert set(by_name) == {"cve_alpha", "cve_beta"}
    assert by_name["cve_alpha"]["num_tokens"] == body_a["num_tokens"]
    assert by_name["cve_beta"]["num_tokens"] == body_b["num_tokens"]
    assert by_name["cve_beta"]["description"] == "Beta stack pivot notes (excised)"

    # 4. POST /v1/nope/cartridges/query mounting BOTH cartridges (replace + append)
    # plus post-mount excision [2, 6), zero re-prefill of cartridge tokens!
    short_q = "Summarize both CVEs"
    r_query = client.post(
        "/v1/nope/cartridges/query",
        headers=headers,
        json={
            "cartridges": ["cve_alpha", "cve_beta"],
            "model": "muse-glimmer-1.5-omlx",
            "prompt": short_q,
            "raw_prompt": True,
            "max_tokens": 12,
            "temperature": 0.0,
            "excise": [2, 6],
        },
    )
    assert r_query.status_code == 200, r_query.text
    q_body = r_query.json()
    expected_mounted = body_a["num_tokens"] + body_b["num_tokens"] - 4
    assert q_body["mounted_tokens"] == expected_mounted
    assert q_body["excised_tokens"] == 4
    assert q_body["prompt_tokens"] == len(short_q.encode("utf-8"))
    assert q_body["completion_tokens"] == 12
    assert len(q_body["text"]) == 12
    assert q_body["mount_ms"] >= 0.0

    # Deterministic greedy check: same query without post-mount excise gives identical text twice
    r_q1 = client.post(
        "/v1/nope/cartridges/query",
        headers=headers,
        json={
            "cartridges": ["cve_alpha", "cve_beta"],
            "prompt": short_q,
            "raw_prompt": True,
            "max_tokens": 8,
            "temperature": 0.0,
        },
    )
    r_q2 = client.post(
        "/v1/nope/cartridges/query",
        headers=headers,
        json={
            "cartridges": ["cve_alpha", "cve_beta"],
            "prompt": short_q,
            "raw_prompt": True,
            "max_tokens": 8,
            "temperature": 0.0,
        },
    )
    assert r_q1.status_code == 200 and r_q2.status_code == 200
    assert r_q1.json()["text"] == r_q2.json()["text"]

    # Missing cartridge -> 404
    r_missing_q = client.post(
        "/v1/nope/cartridges/query",
        headers=headers,
        json={"cartridges": ["cve_alpha", "nonexistent_cart"], "prompt": "hi"},
    )
    assert r_missing_q.status_code == 404

    # DoS guard 1: > 16 cartridges per query rejected with 400 before lease
    r_too_many = client.post(
        "/v1/nope/cartridges/query",
        headers=headers,
        json={"cartridges": ["cve_alpha"] * 17, "prompt": "hi"},
    )
    assert r_too_many.status_code == 400

    # DoS guard 2: total mounted + prompt tokens exceeding max_model_len (512) -> 400
    r_ctx_overflow = client.post(
        "/v1/nope/cartridges/query",
        headers=headers,
        json={
            "cartridges": ["cve_alpha"] * 12,  # 12 * 45 = 540 > 512
            "prompt": "hi",
            "raw_prompt": True,
        },
    )
    assert r_ctx_overflow.status_code == 400

    # DoS guard 3: invalid kv_scheme -> 400
    r_bad_scheme = client.post(
        "/v1/nope/cartridges/save",
        headers=headers,
        json={"name": "bad_scheme", "text": "hello", "kv_scheme": "fp64_evil"},
    )
    assert r_bad_scheme.status_code == 400

    # Concurrency guard: busy scheduler returns 409 and releases engine lease!
    busy_flag["busy"] = True
    try:
        r_busy_save = client.post(
            "/v1/nope/cartridges/save",
            headers=headers,
            json={"name": "busy_test", "text": "hello"},
        )
        assert r_busy_save.status_code == 409
        r_busy_query = client.post(
            "/v1/nope/cartridges/query",
            headers=headers,
            json={"cartridges": ["cve_alpha"], "prompt": "hi"},
        )
        assert r_busy_query.status_code == 409
    finally:
        busy_flag["busy"] = False

    # Every acquired engine lease was properly released (including on 400/409)!
    assert lease_calls["acquire"] == lease_calls["release"]

    # 5. DELETE /v1/nope/cartridges/{name}
    r_del = client.delete("/v1/nope/cartridges/cve_alpha", headers=headers)
    assert r_del.status_code == 200
    assert r_del.json() == {"status": "deleted", "name": "cve_alpha"}
    assert not (cart_dir / "cve_alpha.safetensors").exists()
    assert not (cart_dir / "cve_alpha.safetensors.json").exists()

    # Deleting again returns 404
    r_del_again = client.delete("/v1/nope/cartridges/cve_alpha", headers=headers)
    assert r_del_again.status_code == 404

    # List now returns only cve_beta
    r_list_after = client.get("/v1/nope/cartridges", headers=headers)
    assert r_list_after.json()["count"] == 1
    assert r_list_after.json()["cartridges"][0]["name"] == "cve_beta"
