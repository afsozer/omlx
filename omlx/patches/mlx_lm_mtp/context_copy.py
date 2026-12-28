# SPDX-License-Identifier: Apache-2.0
"""Context-copy drafts for Lightning MTP (prompt lookup + C++ Suffix Automaton).

When the text being written repeats something already in the context (a file
being edited, quoted code, a table, a legal document), the tokens that followed
the earlier occurrence are a better draft than the MTP head can make. The
target model still verifies every draft, so greedy output is bit-exact and
stochastic acceptance preserves the exact target distribution.

Two engines are available (controlled dynamically via ``OMLX_SUFFIX_SAM``):

1. ``SamContextCopy`` (default when ``OMLX_SUFFIX_SAM != "0"`` and
   ``libomlx_sam.dylib`` is present):
   - Exact O(N) C++ Blumer Suffix Automaton over the full context (no 32-hit
     candidate cap; 512K prompt builds in ~52 ms, queries in ~0.4 µs).
   - Tracks dual positions ``(pos1, pos2)`` and occurrence count ``occ`` so
     unique occurrences (``prev_occ == 1``) can trigger early on 6-8 token
     identifiers, paths, JSON schemas, and citations while common multi-match
     boilerplate still requires 12+ tokens.
   - Supports both 16-row verbatim windows (``MAX_COPY = 15``) and upstream
     wide-copy escalation (63, 255, then 511 tokens) when ``wide_limit`` allows.
   - Cross-turn 32K ``SessionRingBank`` (``OMLX_SAM_SESSION_RING != "0"``)
     retaining recent committed outputs per model/vocab across turns.
   - Post-draft MTP/DSpark-Anchored Suffix Extension
     (``OMLX_SAM_ANCHOR_EXTEND != "0"``): when MTP/DSpark drafts complete a
     rare/partial context tail into a strong suffix match, extends the draft
     window up to ``MAX_COPY = 15`` in one verify forward, gated by a zero-sync
     tail signal check so non-matching prose pays zero extra GPU syncs.

2. ``ContextCopy`` (stock 3-gram numpy lookup; used when ``OMLX_SUFFIX_SAM=0``
   or when the compiled shared library is unavailable). Follows TensorFold's
   ``SuffixLookupProposer`` (MIT): 12-token match entry, 32 most recent
   occurrences, 7-token narrow copies (or drafter block size), 15-token wide
   copies, and 63/255/511-token wide escalation on targets that verify longer
   windows.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# One verify window carries the pending token plus the drafts. Qwen4-Exp's
# row-exact verify kernels (MoE routed window, router, row-exact qmv, fused
# attention, GDN verify, hyper-connections), Inkling 2's compiled verify and
# Muse cover 16 rows, so there a copy proposes at most 15 tokens. An 8-row window
# costs about 55% of a 16-row one (M5 Ultra), so the wide window is kept for
# verbatim runs, where it is accepted whole. Other targets keep 8-row windows
# (GLM-5.3's sparse caches cannot undo a longer verify block), so their copies
# stay at 7 tokens.
MAX_COPY = 15
_WIDE_COPIES = ((15, MAX_COPY), (30, 63), (64, 255), (64, 511))
_NARROW_COPY = 7
_MAX_MATCH = 64
_ENTER_MATCH = 12
_DRAFTER_ENTER_MATCH = 8
_MIN_COPY = 2
_CANDIDATES = 32
_MISSES_BEFORE_QUIET = 4
_QUIET_CYCLES = 8
# Token ids fit in 20 bits (Qwen vocabularies are ~250K), so a 3-gram packs
# into one int.
_KEY_BITS = 20

# SAM-specific thresholds
_UNIQUE_ENTER_MTP = 6
_UNIQUE_ENTER_BLOCK = 8
_UNIQUE_SHORT_TAKE = 5
_TURN_SEP = 0x7FFFFFFF
_SESSION_CAP = 32768
_SESSION_KEEP = 24576
_SESSION_TURN_CAP = 12288
_ANCHOR_MISSES_BEFORE_QUIET = 3
_ANCHOR_QUIET_CYCLES = 12
_ANCHOR_PROBE_MISSES_BEFORE_QUIET = 3
_ANCHOR_PROBE_QUIET_CYCLES = 16


def _key(a: int, b: int, c: int) -> int:
    return (a << (2 * _KEY_BITS)) | (b << _KEY_BITS) | c


def suffix_sam_enabled() -> bool:
    return os.environ.get("OMLX_SUFFIX_SAM", "1") != "0"


def session_ring_enabled() -> bool:
    return os.environ.get("OMLX_SAM_SESSION_RING", "1") != "0"


def anchor_extend_enabled() -> bool:
    return os.environ.get("OMLX_SAM_ANCHOR_EXTEND", "1") != "0"


# ---------------------------------------------------------------------------
# Native C++ Suffix Automaton loader
# ---------------------------------------------------------------------------

_SAM_LIB_LOCK = threading.Lock()
_SAM_LIB_LOADED = False
_SAM_LIB: Optional[ctypes.CDLL] = None


def _get_sam_lib() -> Optional[ctypes.CDLL]:
    global _SAM_LIB_LOADED, _SAM_LIB
    if _SAM_LIB_LOADED:
        return _SAM_LIB
    with _SAM_LIB_LOCK:
        if _SAM_LIB_LOADED:
            return _SAM_LIB
        dylib = (
            Path(__file__).resolve().parents[2]
            / "custom_kernels"
            / "suffix_sam"
            / "libomlx_sam.dylib"
        )
        if dylib.is_file():
            try:
                lib = ctypes.CDLL(str(dylib))
                i32_p = ctypes.POINTER(ctypes.c_int32)
                lib.sam_create.argtypes = [ctypes.c_int32]
                lib.sam_create.restype = ctypes.c_void_p
                lib.sam_destroy.argtypes = [ctypes.c_void_p]
                lib.sam_destroy.restype = None
                lib.sam_build.argtypes = [ctypes.c_void_p, i32_p, ctypes.c_int32]
                lib.sam_build.restype = None
                lib.sam_append.argtypes = [ctypes.c_void_p, i32_p, ctypes.c_int32]
                lib.sam_append.restype = None
                lib.sam_size.argtypes = [ctypes.c_void_p]
                lib.sam_size.restype = ctypes.c_int32
                lib.sam_query_tail.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    i32_p,
                    i32_p,
                    i32_p,
                ]
                lib.sam_query_tail.restype = None
                lib.sam_query_probe.argtypes = [
                    ctypes.c_void_p,
                    i32_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    i32_p,
                    i32_p,
                    i32_p,
                ]
                lib.sam_query_probe.restype = None
                lib.sam_copy_following.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    i32_p,
                ]
                lib.sam_copy_following.restype = ctypes.c_int32
                _SAM_LIB = lib
            except Exception as exc:
                logger.warning("Failed to load libomlx_sam.dylib: %s", exc)
                _SAM_LIB = None
        _SAM_LIB_LOADED = True
        return _SAM_LIB


# ---------------------------------------------------------------------------
# Cross-turn Session Ring Bank (keyed per model/vocab)
# ---------------------------------------------------------------------------


class _SessionRingBank:
    """Thread-safe 32K-token cross-turn Suffix Automaton ring."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._lock = threading.Lock()
        self._tokens: List[int] = []
        self._handle = lib.sam_create(4096)

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._handle = None
            try:
                self._lib.sam_destroy(h)
            except Exception:
                pass

    def clear(self) -> None:
        with self._lock:
            self._tokens.clear()
            if self._handle:
                empty = np.zeros(0, dtype=np.int32)
                self._lib.sam_build(
                    self._handle,
                    empty.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    0,
                )

    def size(self) -> int:
        return len(self._tokens)

    def record(self, tokens: Sequence[int]) -> None:
        if len(tokens) < 4:
            return
        chunk = list(tokens[-_SESSION_TURN_CAP:])
        with self._lock:
            if not self._handle:
                return
            add = ([_TURN_SEP] if self._tokens else []) + chunk
            if len(self._tokens) + len(add) > _SESSION_CAP:
                merged = (self._tokens + add)[-_SESSION_KEEP:]
                self._tokens = merged
                arr = np.asarray(merged, dtype=np.int32)
                self._lib.sam_build(
                    self._handle,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    len(arr),
                )
            else:
                self._tokens.extend(add)
                arr = np.asarray(add, dtype=np.int32)
                self._lib.sam_append(
                    self._handle,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    len(arr),
                )

    def query_and_copy(
        self,
        probe: np.ndarray,
        *,
        min_unique: int,
        min_general: int,
        take_fn,
    ) -> Tuple[int, int, List[int]]:
        """Probe session SAM and copy continuation if match qualifies."""
        if len(self._tokens) < min_unique + 2 or len(probe) == 0:
            return 0, 0, []
        with self._lock:
            if not self._handle or len(self._tokens) < min_unique + 2:
                return 0, 0, []
            ml = ctypes.c_int32(0)
            pe = ctypes.c_int32(-1)
            po = ctypes.c_int32(0)
            self._lib.sam_query_probe(
                self._handle,
                probe.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(probe),
                -1,
                ctypes.byref(ml),
                ctypes.byref(pe),
                ctypes.byref(po),
            )
            match_len, prev_end, prev_occ = ml.value, pe.value, po.value
            if prev_end < 0:
                return 0, 0, []
            if not (
                (prev_occ == 1 and match_len >= min_unique)
                or match_len >= min_general
            ):
                return match_len, prev_occ, []
            want = int(take_fn(match_len, prev_occ))
            if want < _MIN_COPY:
                return match_len, prev_occ, []
            out = np.empty(want, dtype=np.int32)
            got = self._lib.sam_copy_following(
                self._handle,
                prev_end,
                want,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            if got < _MIN_COPY:
                return match_len, prev_occ, []
            return match_len, prev_occ, out[:got].tolist()


_BANKS_LOCK = threading.Lock()
_SESSION_BANKS: Dict[str, _SessionRingBank] = {}


def _get_session_bank(session_key: Optional[str], lib: ctypes.CDLL) -> Optional[_SessionRingBank]:
    if not session_key or not session_ring_enabled():
        return None
    with _BANKS_LOCK:
        bank = _SESSION_BANKS.get(session_key)
        if bank is None:
            bank = _SessionRingBank(lib)
            _SESSION_BANKS[session_key] = bank
        return bank


def clear_session_banks() -> None:
    """Reset all cross-turn session suffix banks (for isolated benchmarks/tests)."""
    with _BANKS_LOCK:
        for bank in _SESSION_BANKS.values():
            bank.clear()
        _SESSION_BANKS.clear()


# ---------------------------------------------------------------------------
# Stock 3-gram ContextCopy (kept intact for OMLX_SUFFIX_SAM=0 and fallback)
# ---------------------------------------------------------------------------


class ContextCopy:
    """Suffix lookup over one request's committed tokens.

    The prompt (everything known when the index is built) is indexed once
    with numpy: 3-gram keys sorted stably, so each key's end positions are a
    contiguous ascending run. Tokens appended later go into a dict.
    """

    def __init__(
        self,
        wide_window: bool = False,
        *,
        wide_after_one_window: bool = False,
        block: int | None = None,
    ) -> None:
        """``wide_window``: the target verifies 16-row windows (MAX_COPY + 1).

        ``block``: tokens of the drafter's block, which a narrow copy fills.
        """
        self._wide_window = wide_window
        self._narrow_copy = block or _NARROW_COPY
        self._enter_match, self._wide_match = _ENTER_MATCH, _MAX_MATCH
        if wide_after_one_window:
            self._enter_match = _DRAFTER_ENTER_MATCH
            self._wide_match = _DRAFTER_ENTER_MATCH + _NARROW_COPY
        self._ids: List[int] = []
        self._sorted_keys = np.zeros(0, dtype=np.int64)
        self._sorted_ends = np.zeros(0, dtype=np.int64)
        self._recent: Dict[int, List[int]] = {}
        self._misses = 0
        self._quiet = 0
        self._whole_copies = 0

    @property
    def wide_window(self) -> bool:
        return self._wide_window

    def _rebuild(self, history: Sequence[int]) -> None:
        self._ids = list(history)
        self._recent = {}
        if len(history) < 3:
            self._sorted_keys = np.zeros(0, dtype=np.int64)
            self._sorted_ends = np.zeros(0, dtype=np.int64)
            return
        t = np.asarray(history, dtype=np.int64)
        keys = (t[:-2] << (2 * _KEY_BITS)) | (t[1:-1] << _KEY_BITS) | t[2:]
        order = np.argsort(keys, kind="stable")
        self._sorted_keys = keys[order]
        self._sorted_ends = order + 2

    def extend(self, history: Sequence[int], committed: Sequence[int]) -> bool:
        """Index ``history + committed``; True when the index was rebuilt.

        ``history`` is the request's token list before this cycle's emits.
        The index normally already holds exactly it (the previous cycle
        appended the same committed tokens); anything else — the first
        cycle, a standard step, a re-entry, a fallback — rebuilds from
        ``history`` (about 3 ms per 44K prompt tokens on M5 Ultra).
        """
        ids = self._ids
        known = len(ids)
        rebuilt = not 0 < known <= len(history) or ids[-1] != history[known - 1]
        if rebuilt:
            self._rebuild(history)
            ids = self._ids
        recent = self._recent
        for token in [*history[len(ids) :], *committed]:
            ids.append(token)
            end = len(ids) - 1
            if end >= 2:
                key = _key(ids[end - 2], ids[end - 1], token)
                bucket = recent.get(key)
                if bucket is None:
                    recent[key] = [end]
                else:
                    bucket.append(end)
        return bool(rebuilt)

    def propose(self, limit: int, wide_limit: int | None = None) -> List[int]:
        """Tokens that followed the longest earlier match of the tail.

        ``wide_limit`` (default ``limit``) caps a verbatim wide copy, so a
        block drafter's caller can let one run past its block.
        """
        if self._quiet:
            self._quiet -= 1
            return []
        ids = self._ids
        n = len(ids)
        if limit < _MIN_COPY or n <= self._enter_match:
            return []
        key = _key(ids[-3], ids[-2], ids[-1])
        # Newest first; the tail's own entry is skipped below.
        candidates = list(reversed(self._recent.get(key, ())[-_CANDIDATES:]))
        if len(candidates) < _CANDIDATES:
            lo = int(np.searchsorted(self._sorted_keys, key, "left"))
            hi = int(np.searchsorted(self._sorted_keys, key, "right"))
            lo = max(lo, hi - (_CANDIDATES - len(candidates)))
            candidates.extend(reversed(self._sorted_ends[lo:hi].tolist()))
        best_end, best_len = -1, 0
        tail = n - 1
        for end in candidates[:_CANDIDATES]:
            if end >= tail:
                continue
            length = 3
            cap = min(_MAX_MATCH, end + 1)
            while length < cap and ids[end - length] == ids[tail - length]:
                length += 1
            if length > best_len:
                best_end, best_len = end, length
                if length == _MAX_MATCH:
                    break
        if best_len < self._enter_match:
            return []
        verbatim = (
            self._wide_window and self._whole_copies and best_len >= self._wide_match
        )
        if verbatim:
            widest = max(
                width
                for matched, width in _WIDE_COPIES[: self._whole_copies]
                if best_len >= matched
            )
            take = min(limit if wide_limit is None else wide_limit, widest)
        else:
            take = min(limit, self._narrow_copy)
        copied = ids[best_end + 1 : best_end + 1 + take]
        return copied if len(copied) >= _MIN_COPY else []

    def observe(self, accepted: int, drafted: int) -> None:
        """Allow a wide copy after one accepted whole; pause copies after
        several rounds whose first token missed."""
        self._whole_copies = self._whole_copies + 1 if accepted == drafted else 0
        if accepted:
            self._misses = 0
            return
        self._misses += 1
        if self._misses >= _MISSES_BEFORE_QUIET:
            self._misses = 0
            self._quiet = _QUIET_CYCLES

    def should_try_anchor_extend(self, draft_len: int, room: int) -> bool:
        return False

    def propose_anchored_extension(
        self, draft_ids: Sequence[int], room: int
    ) -> List[int]:
        return []

    def observe_anchor(self, accepted_total: int, base_k: int, ext_len: int) -> None:
        pass

    def commit_to_session(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Fast C++ Suffix Automaton + Session Ring + Anchored Extension Proposer
# ---------------------------------------------------------------------------


class SamContextCopy:
    """Zero-GPU C++ Suffix Automaton proposer with unique-occurrence entry,
    cross-turn session ring fallback, and MTP/DSpark-anchored suffix extension.
    """

    def __init__(
        self,
        lib: ctypes.CDLL,
        wide_window: bool = False,
        *,
        wide_after_one_window: bool = False,
        session_key: Optional[str] = None,
        is_moe: bool = False,
        block: Optional[int] = None,
    ) -> None:
        self._lib = lib
        self._wide_window = wide_window
        self._wide_after_one = wide_after_one_window
        self._session_key = session_key
        self._is_moe = is_moe
        self._narrow_copy = block or _NARROW_COPY
        self._handle = lib.sam_create(4096)
        self._ids: List[int] = []
        self._turn_out: List[int] = []
        self._session_committed = False
        self._misses = 0
        self._quiet = 0
        self._wide = False
        self._whole_copies = 0
        self._anchor_misses = 0
        self._anchor_probe_misses = 0
        self._anchor_quiet = 0
        self._last_tail: Tuple[int, int, int] = (0, -1, 0)  # (len, prev_end, prev_occ)
        self._copy_buf = np.empty(513, dtype=np.int32)

    def __del__(self) -> None:
        try:
            self.commit_to_session()
        except Exception:
            pass
        h = getattr(self, "_handle", None)
        if h:
            self._handle = None
            try:
                self._lib.sam_destroy(h)
            except Exception:
                pass

    @property
    def wide_window(self) -> bool:
        return self._wide_window

    def _query_tail_refresh(self) -> Tuple[int, int, int]:
        ml = ctypes.c_int32(0)
        pe = ctypes.c_int32(-1)
        po = ctypes.c_int32(0)
        self._lib.sam_query_tail(
            self._handle,
            _MAX_MATCH,
            ctypes.byref(ml),
            ctypes.byref(pe),
            ctypes.byref(po),
        )
        res = (ml.value, pe.value, po.value)
        self._last_tail = res
        return res

    def _copy_from_request(self, prev_end: int, want: int) -> List[int]:
        if want < _MIN_COPY or prev_end < 0:
            return []
        cap = min(want, len(self._copy_buf) - 1)
        got = self._lib.sam_copy_following(
            self._handle,
            prev_end,
            cap,
            self._copy_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if got < _MIN_COPY:
            return []
        return self._copy_buf[:got].tolist()

    def extend(self, history: Sequence[int], committed: Sequence[int]) -> bool:
        ids = self._ids
        rebuilt = len(ids) != len(history) or (ids and ids[-1] != history[-1])
        if rebuilt:
            self._ids = list(history)
            ids = self._ids
            if ids:
                arr = np.asarray(ids, dtype=np.int32)
                self._lib.sam_build(
                    self._handle,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    len(arr),
                )
            else:
                empty = np.zeros(0, dtype=np.int32)
                self._lib.sam_build(
                    self._handle,
                    empty.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    0,
                )
        if committed:
            ids.extend(committed)
            self._turn_out.extend(committed)
            arr = np.asarray(committed, dtype=np.int32)
            self._lib.sam_append(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(arr),
            )
        self._query_tail_refresh()
        return bool(rebuilt)

    def propose(self, limit: int, wide_limit: int | None = None) -> List[int]:
        if self._quiet:
            self._quiet -= 1
            return []
        if limit < _MIN_COPY or len(self._ids) < _UNIQUE_ENTER_MTP + 2:
            return []

        is_block = wide_limit is not None
        ml, pe, po = self._last_tail
        raw_wide = limit if wide_limit is None else wide_limit
        if raw_wide > MAX_COPY and self._whole_copies > 0:
            matched_thresholds = [
                width
                for matched, width in _WIDE_COPIES[: self._whole_copies]
                if ml >= matched or (po == 1 and ml >= max(12, matched // 2))
            ]
            if matched_thresholds:
                wide_cap = min(raw_wide, max(matched_thresholds))
            else:
                wide_cap = min(raw_wide, MAX_COPY)
        else:
            wide_cap = min(raw_wide, MAX_COPY)

        # 1. Request SAM lookup (exact longest earlier match over full context).
        if pe >= 0:
            if not is_block:
                if self._is_moe:
                    # Sparse MoE (e.g. 256 experts / 8 active): each rejected draft
                    # token wakes up additional cold experts across all MoE layers.
                    # Keep narrow 5-7 token copies high-precision (unique >= 8 or
                    # general >= 12) and reserve wide windows strictly for
                    # confirmed verbatim runs (_wide + >= 20, or unique >= 28).
                    qualifies = (ml >= _ENTER_MATCH) or (po == 1 and ml >= 10)
                    if qualifies:
                        verbatim = self._wide_window and self._wide and (
                            ml >= 64 or (po == 1 and ml >= 32)
                        )
                        if verbatim:
                            take = wide_cap
                        elif ml >= _ENTER_MATCH:
                            take = min(limit, self._narrow_copy)
                        else:
                            take = min(limit, _UNIQUE_SHORT_TAKE)
                        copied = self._copy_from_request(pe, take)
                        if copied:
                            return copied
                else:
                    # Dense native MTP: 16-row verify is bandwidth-flat vs 8-row.
                    qualifies = (ml >= _ENTER_MATCH) or (
                        po == 1 and ml >= _UNIQUE_ENTER_MTP
                    )
                    if qualifies:
                        verbatim = self._wide_window and (
                            (self._wide and (ml >= 14 or (po == 1 and ml >= 10)))
                            or (po == 1 and ml >= 24)
                        )
                        if verbatim:
                            take = wide_cap
                        elif ml >= _ENTER_MATCH or (po == 1 and ml >= 8):
                            take = min(limit, self._narrow_copy)
                        else:
                            take = min(limit, _UNIQUE_SHORT_TAKE)
                        copied = self._copy_from_request(pe, take)
                        if copied:
                            return copied
            else:
                # Block drafter (DSpark/DFlash): replace block on strong match,
                # or jump straight to a wide window on confirmed verbatim runs.
                qualifies = (ml >= _ENTER_MATCH) or (
                    po == 1 and ml >= _UNIQUE_ENTER_BLOCK
                )
                if qualifies:
                    if self._is_moe:
                        verbatim = self._wide_window and (
                            (self._wide and ml >= 20) or (po == 1 and ml >= 28)
                        )
                    else:
                        verbatim = self._wide_window and (
                            (self._wide and (ml >= 16 or (po == 1 and ml >= 12)))
                            or (po == 1 and ml >= 16)
                            or ml >= 24
                        )
                    take = wide_cap if verbatim else min(limit, self._narrow_copy)
                    copied = self._copy_from_request(pe, take)
                    if copied:
                        return copied

        # 2. Cross-turn Session Ring fallback (only on strong matches).
        bank = _get_session_bank(self._session_key, self._lib)
        if bank is not None and bank.size() >= 12:
            probe = np.asarray(self._ids[-32:], dtype=np.int32)
            min_u = 10 if is_block else 8
            min_g = 14

            def _session_take(sml: int, spo: int) -> int:
                if self._wide_window and (
                    (self._wide and sml >= 16) or (spo == 1 and sml >= 20)
                ):
                    return min(wide_cap, MAX_COPY)
                return min(limit, self._narrow_copy)

            _, _, copied = bank.query_and_copy(
                probe,
                min_unique=min_u,
                min_general=min_g,
                take_fn=_session_take,
            )
            if copied:
                return copied

        return []

    def observe(self, accepted: int, drafted: int) -> None:
        whole = accepted == drafted and drafted > 0
        self._wide = whole
        self._whole_copies = self._whole_copies + 1 if whole else 0
        if accepted:
            self._misses = 0
            return
        self._misses += 1
        if self._misses >= _MISSES_BEFORE_QUIET:
            self._misses = 0
            self._quiet = _QUIET_CYCLES

    def should_try_anchor_extend(self, draft_len: int, room: int) -> bool:
        """Zero-GPU-sync pre-gate before reading draft tokens for suffix extension."""
        if not anchor_extend_enabled() or not self._wide_window:
            return False
        if self._anchor_quiet > 0:
            self._anchor_quiet -= 1
            return False
        if draft_len <= 0 or draft_len >= MAX_COPY or room < draft_len + _MIN_COPY:
            return False
        if len(self._ids) < 16:
            return False
        ml, _, po = self._last_tail
        # High-signal gate right below pre-draft SAM entry thresholds:
        # syncing state.drafts from GPU costs ~10ms on async predraft, so only
        # probe when the tail is already locked onto a strong context prefix.
        min_u = 6 if self._is_moe else 5
        min_g = 9 if self._is_moe else 8
        return (ml >= min_g) or (po == 1 and ml >= min_u)

    def propose_anchored_extension(
        self, draft_ids: Sequence[int], room: int
    ) -> List[int]:
        """Extend MTP/DSpark draft_ids with SAM suffix tokens when tail+draft
        locks onto a strong earlier occurrence."""
        d = len(draft_ids)
        avail = min(MAX_COPY, room) - d
        if d <= 0 or avail < _MIN_COPY:
            return []

        tail_slice = self._ids[-48:]
        probe = np.asarray(tail_slice + list(draft_ids), dtype=np.int32)

        ml = ctypes.c_int32(0)
        pe = ctypes.c_int32(-1)
        po = ctypes.c_int32(0)
        self._lib.sam_query_probe(
            self._handle,
            probe.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(probe),
            -1,
            ctypes.byref(ml),
            ctypes.byref(pe),
            ctypes.byref(po),
        )
        match_len, prev_end, prev_occ = ml.value, pe.value, po.value

        if prev_end >= 0:
            if self._is_moe:
                # On sparse MoE, only anchor-extend onto very high-confidence verbatim runs.
                qualifies = (
                    (prev_occ == 1 and match_len >= max(10, d + 3))
                    or (match_len >= max(14, d + 3))
                )
            else:
                qualifies = (
                    (prev_occ == 1 and match_len >= max(8, d + 2))
                    or (match_len >= max(12, d + 2))
                    or (d >= 6 and prev_occ == 1 and match_len >= d + 1)
                )
            if qualifies:
                if (prev_occ == 1 and match_len >= (14 if self._is_moe else 10)) or match_len >= 16:
                    want = avail
                else:
                    want = min(avail, 4 if (d >= 7 or self._is_moe) else 6)
                ext = self._copy_from_request(prev_end, want)
                if ext:
                    self._anchor_probe_misses = 0
                    return ext

        # Session ring fallback for anchored extension (stricter threshold).
        bank = _get_session_bank(self._session_key, self._lib)
        if bank is not None and bank.size() >= 16:
            _, _, ext = bank.query_and_copy(
                probe,
                min_unique=max(9, d + 2),
                min_general=max(14, d + 2),
                take_fn=lambda sml, spo: avail
                if ((spo == 1 and sml >= 12) or sml >= 16)
                else min(avail, 4),
            )
            if ext:
                self._anchor_probe_misses = 0
                return ext

        self._anchor_probe_misses += 1
        if self._anchor_probe_misses >= _ANCHOR_PROBE_MISSES_BEFORE_QUIET:
            self._anchor_probe_misses = 0
            self._anchor_quiet = _ANCHOR_PROBE_QUIET_CYCLES
        return []

    def observe_anchor(self, accepted_total: int, base_k: int, ext_len: int) -> None:
        if ext_len <= 0 or accepted_total < base_k:
            return
        ext_acc = accepted_total - base_k
        if ext_acc > 0:
            self._anchor_misses = 0
            if ext_acc == ext_len:
                # Full anchored verbatim run accepted — prime wide mode!
                self._wide = True
                self._whole_copies = max(self._whole_copies, 1)
            return
        self._anchor_misses += 1
        if self._anchor_misses >= _ANCHOR_MISSES_BEFORE_QUIET:
            self._anchor_misses = 0
            self._anchor_quiet = _ANCHOR_QUIET_CYCLES

    def commit_to_session(self) -> None:
        if self._session_committed:
            return
        self._session_committed = True
        if not self._turn_out or not self._session_key or not session_ring_enabled():
            return
        bank = _get_session_bank(self._session_key, self._lib)
        if bank is not None:
            bank.record(self._turn_out)


def make_context_copy(
    wide_window: bool = False,
    *,
    wide_after_one_window: bool = False,
    session_key: Optional[str] = None,
    is_moe: bool = False,
    block: Optional[int] = None,
):
    """Instantiate SamContextCopy when enabled & available, else stock ContextCopy."""
    if suffix_sam_enabled():
        lib = _get_sam_lib()
        if lib is not None:
            return SamContextCopy(
                lib,
                wide_window=wide_window,
                wide_after_one_window=wide_after_one_window,
                session_key=session_key,
                is_moe=is_moe,
                block=block,
            )
    return ContextCopy(
        wide_window=wide_window,
        wide_after_one_window=wide_after_one_window,
        block=block,
    )
