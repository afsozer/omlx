# SPDX-License-Identifier: Apache-2.0
"""F_NOCACHE 80B packed PLE reader with userspace LRU and zero-copy MLX handoff."""
from __future__ import annotations

import logging

import mlx.core as mx

logger = logging.getLogger(__name__)

AVAILABLE = False
Reader = None

try:
    from . import _ext as _native

    if _native.abi_probe(mx.zeros((4,), dtype=mx.bfloat16)) == 4:
        AVAILABLE = True
        Reader = _native.Reader
except Exception as exc:  # noqa: BLE001
    logger.debug("ple_staging native extension unavailable: %s", exc)
    _native = None
    AVAILABLE = False
    Reader = None
