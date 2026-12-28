# SPDX-License-Identifier: Apache-2.0
"""Deterministic ATEM XML skeleton jumper for Muse Glimmer tool calls.

When Muse Glimmer emits ``to=<FUNC><|message|>`` (or closes an ``<atem:invoke>``
header / ``</atem:parameter>`` tag with a known required parameter), the next
~10-31 XML tokens follow its exact ``chat_template.jinja`` format::

    <atem:function_calls>
    <atem:invoke name="FUNC">
    <atem:parameter name="PARAM">

Jumping those tokens directly into target verification skips DFlash-2 draft
compute entirely. Because the target model still verifies every token, output
remains 100% lossless.

Feature-flagged behind ``OMLX_DFLASH_ATEM_JUMP=1`` (default ``0``).
"""

from __future__ import annotations

import os
import re
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

# Hard ceiling inside span_attention.MAX_ROWS=32 (1 anchor + <= 31 drafts).
MAX_ATEM_JUMP_TOKENS = 31

_RECIPIENT_MSG_RE = re.compile(r"to=([^\s<]+)<\|message\|>\s*$")
_INVOKE_OPEN_RE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>\s*$')
_PARAM_CLOSE_RE = re.compile(r"</atem:parameter>\s*$")
_LAST_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*)$', re.S)
_SEEN_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>')


def enabled() -> bool:
    val = os.environ.get("OMLX_DFLASH_ATEM_JUMP", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def _extract_tool_schema(
    tools: Sequence[dict] | None,
) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    """Map tool name -> (ordered required parameter names, all declared property names)."""
    schemas: dict[str, list[str]] = {}
    all_props: dict[str, set[str]] = {}
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace" and isinstance(tool.get("tools"), list):
            ns = str(tool.get("name") or "")
            for member in tool["tools"]:
                if isinstance(member, dict):
                    sub, sub_all = _extract_tool_schema([member])
                    for k, v in sub.items():
                        schemas[k] = v
                        all_props[k] = sub_all[k]
                        if ns:
                            schemas[f"{ns}.{k}"] = v
                            all_props[f"{ns}.{k}"] = sub_all[k]
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        req = params.get("required")
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        prop_names = {str(p) for p in props.keys()}
        if isinstance(req, list) and req:
            ordered = [str(p) for p in req if isinstance(p, str)]
        else:
            ordered = [str(p) for p in props.keys()]
        schemas[name] = ordered
        all_props[name] = prop_names or set(ordered)
    return schemas, all_props


def _normalize_tool_name(recipient: str, schemas: dict[str, list[str]]) -> str | None:
    if recipient in schemas:
        return recipient
    head, _, tail = recipient.partition(".")
    if head == "functions" and tail in schemas:
        return tail
    if head in schemas and tail in ("", head):
        return head
    if len(schemas) == 1:
        return next(iter(schemas))
    return None


class AtemSkeletonJumper:
    """Builds and caches deterministic ATEM XML draft jumps for Muse Glimmer."""

    def __init__(self, tokenizer: Any, *, max_tokens: int = MAX_ATEM_JUMP_TOKENS):
        self._tokenizer = tokenizer
        self.max_tokens = max(1, min(int(max_tokens), MAX_ATEM_JUMP_TOKENS))
        self._schemas: OrderedDict[Any, dict[str, list[str]]] = OrderedDict()
        self._all_props: OrderedDict[Any, dict[str, set[str]]] = OrderedDict()
        self._tok_cache: dict[str, list[int]] = {}
        self._cooldown: set[tuple[Any, int]] = set()
        self.propose_calls: int = 0
        self.proposals_fired: int = 0
        self.misses: int = 0
        self.skip_reasons: dict[str, int] = {}

    def _bump_skip(self, reason: str) -> None:
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1

    def stats(self) -> dict[str, Any]:
        return {
            "propose_calls": self.propose_calls,
            "proposals_fired": self.proposals_fired,
            "misses": self.misses,
            "registered_requests": len(self._schemas),
            "skip_reasons": dict(self.skip_reasons),
        }

    def register_tools(self, request_id: Any, tools: Sequence[dict] | None) -> None:
        schemas, all_props = _extract_tool_schema(tools)
        self._schemas[request_id] = schemas
        self._all_props[request_id] = all_props
        while len(self._schemas) > 32:
            self._schemas.popitem(last=False)
            self._all_props.popitem(last=False)

    def forget(self, request_id: Any) -> None:
        self._schemas.pop(request_id, None)
        self._all_props.pop(request_id, None)
        self._cooldown = {k for k in self._cooldown if k[0] != request_id}

    def note_miss(self, request_id: Any, position: int) -> None:
        """Prevent re-proposing the exact same rejected jump position."""
        self.misses += 1
        self._cooldown.add((request_id, int(position)))

    def _encode_cached(self, text: str) -> list[int]:
        cached = self._tok_cache.get(text)
        if cached is not None:
            return cached
        try:
            ids = list(self._tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            ids = list(self._tokenizer.encode(text))
        if len(self._tok_cache) > 256:
            self._tok_cache.clear()
        self._tok_cache[text] = ids
        return ids

    def _decode(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        try:
            return str(self._tokenizer.decode(list(token_ids), skip_special_tokens=False))
        except TypeError:
            return str(self._tokenizer.decode(list(token_ids)))

    def build_skeleton(self, recent_text: str, request_id: Any = None) -> str | None:
        """Return deterministic ATEM XML continuation string, or ``None``."""
        schemas = self._schemas.get(request_id) or {}
        all_props = self._all_props.get(request_id) or {}

        # Trigger A: right after `to=<FUNC><|message|>`
        m_msg = _RECIPIENT_MSG_RE.search(recent_text)
        if m_msg:
            recipient = m_msg.group(1)
            if recipient in ("self", "user", "commentary"):
                self._bump_skip("non_tool_channel")
                return None
            tool = _normalize_tool_name(recipient, schemas)
            if tool is None:
                return '<atem:function_calls>\n<atem:invoke name="'
            params = schemas.get(tool) or []
            if params:
                return (
                    f'<atem:function_calls>\n<atem:invoke name="{tool}">\n'
                    f'<atem:parameter name="{params[0]}">'
                )
            return f'<atem:function_calls>\n<atem:invoke name="{tool}">\n'

        # Trigger B: right after `<atem:invoke name="FUNC">`
        m_inv = _INVOKE_OPEN_RE.search(recent_text)
        if m_inv:
            tool = m_inv.group(1)
            params = schemas.get(tool) or []
            if params:
                return f'<atem:parameter name="{params[0]}">'
            self._bump_skip("invoke_no_params")
            return None

        # Trigger C: right after `</atem:parameter>` inside an open invoke
        if _PARAM_CLOSE_RE.search(recent_text):
            m_last = _LAST_INVOKE_RE.search(recent_text)
            if m_last:
                tool = m_last.group(1)
                body = m_last.group(2)
                if "</atem:invoke>" not in body:
                    seen = set(_SEEN_PARAM_RE.findall(body))
                    for p in schemas.get(tool) or ():
                        if p not in seen:
                            return f'<atem:parameter name="{p}">'
                    # Trigger C-close: every declared property already emitted.
                    declared = all_props.get(tool)
                    if declared and declared.issubset(seen):
                        return "</atem:invoke>\n</atem:function_calls>"
        self._bump_skip("no_trigger")
        return None

    def propose(
        self,
        recent_token_ids: Sequence[int],
        *,
        request_id: Any = None,
        position: int | None = None,
    ) -> list[int] | None:
        """Return ``<= max_tokens`` draft token IDs for immediate verification."""
        self.propose_calls += 1
        if position is not None and (request_id, int(position)) in self._cooldown:
            self._bump_skip("cooldown")
            return None
        tail = list(recent_token_ids[-48:])
        if not tail:
            self._bump_skip("empty_tail")
            return None
        text = self._decode(tail)
        skeleton = self.build_skeleton(text, request_id=request_id)
        if not skeleton:
            return None
        # Match BPE boundary: if the trailing marker ended with '\n' or similar
        # that merges with '<atem:', trim the already-emitted suffix cleanly.
        if text.endswith("\n") and skeleton.startswith("\n"):
            skeleton = skeleton[1:]
        ids = self._encode_cached(skeleton)
        if not ids:
            self._bump_skip("empty_ids")
            return None
        self.proposals_fired += 1
        return ids[: self.max_tokens]
