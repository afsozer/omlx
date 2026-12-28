# SPDX-License-Identifier: Apache-2.0
"""Synthetic unit tests for Moonshot A prototypes: FastWeightAdapter & AtemSkeletonJumper."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from omlx.speculative.dflash import atem_jump, fast_weight, selection


class _MiniSelector(nn.Module):
    def __init__(self, vocab: int = 128, rank: int = 32, hidden: int = 64, top_k: int = 4):
        super().__init__()
        self.top_k = top_k
        self.hidden_projection = nn.Linear(hidden, rank, bias=False)
        self.predecessor_codebook = nn.Embedding(vocab, rank)
        self.successor_codebook = nn.Embedding(vocab, rank)


def _edge_margin(selector, adapter, key, h, u, t_tok, r_tok):
    z = selector.hidden_projection(h[None, None])
    if adapter is not None:
        z = adapter.apply([key], h[None, None], z)
    z = z[0, 0].astype(mx.float32)
    pu = selector.predecessor_codebook.weight[u].astype(mx.float32)
    ct = selector.successor_codebook.weight[t_tok].astype(mx.float32)
    cr = selector.successor_codebook.weight[r_tok].astype(mx.float32)
    return float(mx.sum(pu * (ct - cr) * z).item())


def test_fast_weight_default_off_and_zero_init_identity(monkeypatch):
    monkeypatch.delenv("OMLX_DFLASH_FAST_WEIGHT", raising=False)
    assert fast_weight.enabled() is False
    monkeypatch.setenv("OMLX_DFLASH_FAST_WEIGHT", "1")
    assert fast_weight.enabled() is True

    mx.random.seed(11)
    sel = _MiniSelector()
    mx.eval(sel.parameters())
    adapter = fast_weight.FastWeightAdapter(64, 32, rank=16)
    h = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    proj = sel.hidden_projection(h)
    assert adapter.delta(["u1"], h) is None
    assert mx.array_equal(adapter.apply(["u1"], h, proj), proj).item()
    assert adapter.b_norm("u1") == 0.0


def test_fast_weight_steers_novel_symbol_and_clamps_norm():
    mx.random.seed(19)
    sel = _MiniSelector(vocab=128, rank=32, hidden=64, top_k=4)
    mx.eval(sel.parameters())
    adapter = fast_weight.FastWeightAdapter(
        64, 32, rank=16, lr=0.25, decay=0.005, max_norm=2.5, delta_clip=3.0
    )
    h = mx.random.normal((64,)).astype(mx.bfloat16)
    u, target_tok, rejected_tok = 5, 42, 7
    m0 = _edge_margin(sel, adapter, "session", h, u, target_tok, rejected_tok)

    # Simulate repeated novel hex/symbol rejections on the same hidden pattern.
    adapter.record_draft("session", h[None], anchor=u, drafts=(rejected_tok,))
    for _ in range(12):
        ok = adapter.observe_rejection(
            "session",
            sel,
            position=0,
            target_token=target_tok,
            rejected_token=rejected_tok,
        )
        assert ok is True
    m1 = _edge_margin(sel, adapter, "session", h, u, target_tok, rejected_tok)
    assert m1 > m0 + 0.2, f"expected margin lift, got {m0:.4f} -> {m1:.4f}"

    # Stress-test norm clamping & NaN guard over many updates.
    for _ in range(200):
        adapter.observe_rejection(
            "session",
            sel,
            h_draft=h,
            predecessor_token=u,
            target_token=target_tok,
            rejected_token=rejected_tok,
        )
    assert adapter.b_norm("session") <= 2.5 + 1e-4

    # NaN input is rejected without corrupting state
    bad_h = mx.full((64,), float("nan"), dtype=mx.float32)
    assert (
        adapter.observe_rejection(
            "session",
            sel,
            h_draft=bad_h,
            predecessor_token=u,
            target_token=target_tok,
            rejected_token=rejected_tok,
        )
        is False
    )
    assert adapter.b_norm("session") <= 2.5 + 1e-4

    # Integration with selection.select_sampled
    logits = mx.zeros((1, 2, 128), dtype=mx.float32)
    logits[0, 0, target_tok] = 1.0
    logits[0, 0, rejected_tok] = 1.0
    out = selection.select_sampled(
        sel,
        mx.stack([h, h])[None],
        logits,
        mx.array([u], dtype=mx.int32),
        [None],
        fast_weight_adapter=adapter,
        fast_weight_keys=["session"],
    )
    assert len(out) == 1 and out[0][0].shape == (1, 2)


class _DummyByteTokenizer:
    """Bijective char-level tokenizer for deterministic skeleton testing."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids)


def test_atem_jump_default_off_triggers_cap_and_cooldown(monkeypatch):
    monkeypatch.delenv("OMLX_DFLASH_ATEM_JUMP", raising=False)
    assert atem_jump.enabled() is False
    monkeypatch.setenv("OMLX_DFLASH_ATEM_JUMP", "1")
    assert atem_jump.enabled() is True

    tok = _DummyByteTokenizer()
    jumper = atem_jump.AtemSkeletonJumper(tok, max_tokens=31)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "gui_click",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                    "required": ["x", "y"],
                },
            },
        }
    ]
    jumper.register_tools("req1", tools)

    # self / user channels must NOT trigger
    assert jumper.build_skeleton("assistant to=self<|message|>", "req1") is None
    assert jumper.build_skeleton("assistant to=user<|message|>", "req1") is None

    # Trigger A: recipient + <|message|> (single tool fallback too)
    sk_a = jumper.build_skeleton("assistant to=computer<|message|>", "req1")
    assert (
        sk_a
        == '<atem:function_calls>\n<atem:invoke name="gui_click">\n<atem:parameter name="x">'
    )
    ids_a = jumper.propose(tok.encode("assistant to=computer<|message|>"), request_id="req1", position=100)
    assert ids_a is not None and 1 <= len(ids_a) <= 31

    # Cooldown suppresses exact same rejected position
    jumper.note_miss("req1", 100)
    assert jumper.propose(tok.encode("assistant to=computer<|message|>"), request_id="req1", position=100) is None
    assert jumper.propose(tok.encode("assistant to=computer<|message|>"), request_id="req1", position=101) is not None

    # Trigger B: after <atem:invoke name="gui_click">\n
    sk_b = jumper.build_skeleton('<atem:function_calls>\n<atem:invoke name="gui_click">\n', "req1")
    assert sk_b == '<atem:parameter name="x">'

    # Trigger C: after </atem:parameter>\n -> next required parameter `y`
    seen_txt = (
        '<atem:function_calls>\n<atem:invoke name="gui_click">\n'
        '<atem:parameter name="x">987</atem:parameter>\n'
    )
    sk_c = jumper.build_skeleton(seen_txt, "req1")
    assert sk_c == '<atem:parameter name="y">'

    # Unknown tool still jumps the common XML prefix cleanly
    sk_u = jumper.build_skeleton("assistant to=mystery_tool<|message|>", "req_empty")
    assert sk_u == '<atem:function_calls>\n<atem:invoke name="'

    # Cleanup forgets schema & cooldown
    jumper.forget("req1")
    assert jumper.build_skeleton(seen_txt, "req1") is None


def test_live_hook_helpers_on_drafter_when_enabled(monkeypatch):
    monkeypatch.setenv("OMLX_DFLASH_FAST_WEIGHT", "1")
    monkeypatch.setenv("OMLX_DFLASH_ATEM_JUMP", "1")

    from omlx.speculative.dflash import drafter as drafter_mod

    tok = _DummyByteTokenizer()
    d = drafter_mod.DFlashDrafter.__new__(drafter_mod.DFlashDrafter)
    d.model = type("M", (), {"candidate_selector": _MiniSelector()})()
    mx.eval(d.model.candidate_selector.parameters())
    d.fast_weight = fast_weight.FastWeightAdapter(64, 32, rank=16)
    d.atem_jumper = None
    d.bind_atem_tokenizer(tok)
    assert d.atem_jumper is not None

    d.register_atem_tools(
        "r_live",
        [{"type": "function", "function": {"name": "gui_click", "parameters": {"required": ["x", "y"]}}}],
    )
    jump = d.maybe_atem_jump(tok.encode("to=computer<|message|>"), request_id="r_live", position=10)
    assert jump is not None and len(jump) <= 31
    d.note_atem_miss("r_live", 10)
    assert d.maybe_atem_jump(tok.encode("to=computer<|message|>"), request_id="r_live", position=10) is None

    h = mx.random.normal((64,)).astype(mx.bfloat16)
    d.fast_weight.record_draft("u_live", h[None], anchor=2, drafts=(5,))
    assert d.observe_rejection("u_live", position=0, target_token=9, rejected_token=5) is True
    assert d.fast_weight.stats("u_live")["updates"] == 1


def test_fast_weight_skip_reasons_and_adopt_predraft_updates():
    from omlx.speculative.dflash import drafter as drafter_mod

    mx.random.seed(23)
    sel = _MiniSelector(vocab=128, rank=32, hidden=64, top_k=4)
    mx.eval(sel.parameters())
    fw = fast_weight.FastWeightAdapter(64, 32, rank=16)

    # Every early skip records an exact reason code.
    assert fw.observe_rejection("u0", sel, position=0, target_token=5, rejected_token=5) is False
    assert fw.observe_rejection("u0", sel, position=0, target_token=-1, rejected_token=5) is False
    assert fw.observe_rejection("u0", sel, position=0, target_token=9, rejected_token=5) is False
    h_row = mx.random.normal((3, 64)).astype(mx.bfloat16)
    fw.record_draft("u0", h_row, anchor=2, drafts=(5, 6, 7))
    assert fw.observe_rejection("u0", sel, position=9, target_token=9, rejected_token=5) is False
    assert fw.observe_rejection("u0", sel, position=0, target_token=999, rejected_token=5, predecessor_token=2) is False
    bad_dim = mx.random.normal((16,)).astype(mx.bfloat16)
    assert fw.observe_rejection("u0", sel, h_draft=bad_dim, position=0, target_token=9, rejected_token=5, predecessor_token=2) is False
    bad_h = mx.full((64,), float("nan"), dtype=mx.float32)
    assert fw.observe_rejection("u0", sel, h_draft=bad_h, position=0, target_token=9, rejected_token=5, predecessor_token=2) is False
    reasons = fw.global_stats()["skip_reasons"]
    for key in ("same_token", "neg_token", "no_draft_record", "pos_oob", "vocab_oob", "hidden_dim_mismatch", "nonfinite"):
        assert reasons.get(key, 0) >= 1, f"missing skip reason {key}: {reasons}"

    # Simulate adopt_predraft_batch -> observe_rejection -> non-zero delta.
    d = drafter_mod.DFlashDrafter.__new__(drafter_mod.DFlashDrafter)
    d.model = type("M", (), {"candidate_selector": sel})()
    d.fast_weight = fw
    d._cohort = drafter_mod._Cohort(uids=(7,), keys=[], values=[], pos=mx.zeros((1, 4), dtype=mx.int32))
    row = drafter_mod._RowContext(keys=None, values=None, pos=None)
    d._rows = {7: row}
    d._predraft = drafter_mod._Predraft(
        uids=(7,),
        keys=[],
        values=[],
        pos=mx.zeros((1, 4), dtype=mx.int32),
        bases=[0],
        unfed=[0],
        proposals=[(mx.array([[5, 6, 7]], dtype=mx.int32), [])],
        contexts=[mx.zeros((1, 1, 8), dtype=mx.bfloat16)],
        fast_weight_records=[(mx.stop_gradient(h_row), mx.array([2], dtype=mx.int32), mx.array([[5, 6, 7]], dtype=mx.int32))],
    )
    st = type("S", (), {"uid": 7, "drafts": None, "draft_lps": [], "draft_accept_lps": [], "block_drafts": None})()
    d.adopt_predraft_batch([st], [1])
    assert d.observe_rejection(7, position=1, target_token=11, rejected_token=6, predecessor_token=5) is True
    gs = fw.global_stats()
    assert gs["record_draft_calls"] == 2
    assert gs["total_updates"] == 1
    assert fw.delta([7], h_row[None]) is not None


def test_atem_jump_real_muse_tokenizer_and_nongreedy_hook():
    import os
    from pathlib import Path

    import pytest
    from transformers import AutoTokenizer

    raw_path = os.environ.get("OMLX_TEST_MUSE_TOKENIZER_PATH", "").strip()
    if not raw_path:
        pytest.skip("OMLX_TEST_MUSE_TOKENIZER_PATH not set")
    mpath = Path(raw_path)
    if not mpath.exists():
        pytest.skip(f"Muse Glimmer tokenizer not present at {mpath}")

    tok = AutoTokenizer.from_pretrained(str(mpath), trust_remote_code=False)
    jumper = atem_jump.AtemSkeletonJumper(tok)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "gui_click",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                    "required": ["x", "y"],
                },
            },
        }
    ]
    jumper.register_tools("req_muse", tools)

    # commentary channel must NOT trigger ATEM XML
    assert jumper.build_skeleton("assistant to=commentary<|message|>", "req_muse") is None

    full = (
        "<|start|>assistant to=self<|message|>Click blue button.<|eom|>"
        "<|start|>assistant to=gui_click<|message|>"
        '<atem:function_calls>\n<atem:invoke name="gui_click">\n'
        '<atem:parameter name="x">985</atem:parameter>\n'
        '<atem:parameter name="y">550</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    ids = tok.encode(full, add_special_tokens=False)
    exact_matches = []
    for i in range(1, len(ids)):
        prop = jumper.propose(ids[:i], request_id="req_muse", position=i)
        if prop:
            assert prop == ids[i : i + len(prop)], (
                f"mismatch at pos={i}: {tok.decode(prop)!r} vs {tok.decode(ids[i:i+len(prop)])!r}"
            )
            exact_matches.append((i, len(prop)))
    # Triggers A (22), B (8), C (8), and C-close (10) all match 100% token-for-token.
    assert [ln for _, ln in exact_matches] == [22, 8, 8, 10], exact_matches
    assert jumper.stats()["proposals_fired"] == 4

    # Verify batch_generator removes is_greedy gate and supplies one-hot q when temp > 0.
    bg_src = (
        Path(__file__).resolve().parents[1]
        / "omlx"
        / "patches"
        / "mlx_lm_mtp"
        / "batch_generator.py"
    ).read_text()
    idx = bg_src.index("Check ATEM skeleton jump BEFORE adopting predraft")
    snippet = bg_src[idx : idx + 1800]
    assert "and is_greedy" not in snippet.split("if drafter is not None and jump_ids:")[0]
    assert "_copy_draft_q(jump_ids, combined_lp.shape[-1])" in snippet

