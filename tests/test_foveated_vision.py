# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Foveated Dual-Res GUI composer and 28x28 dirty-tile diff."""

from __future__ import annotations

import time

import numpy as np
from PIL import Image, ImageDraw

from omlx.foveated_vision import (
    DEFAULT_FOVEA_SIZE,
    DEFAULT_OVERVIEW_SIZE,
    TILE_PX,
    build_foveated_grounding_prompt,
    compose_foveated,
    diff_dirty_tiles,
    remap_fovea_to_screen,
    remap_overview_to_screen,
)


def _make_retina(w: int = 3024, h: int = 1964) -> Image.Image:
    arr = np.full((h, w, 3), 30, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_dirty_tile_diff_exact_and_fast():
    prev = _make_retina(3024, 1964)
    curr = prev.copy()
    # Flip a small 40x30 region near (2100, 1100)
    draw = ImageDraw.Draw(curr)
    draw.rectangle((2100, 1100, 2140, 1130), fill=(255, 255, 255))

    # Warm numpy/PIL path once so cold allocator jitter doesn't flake under load.
    _ = diff_dirty_tiles(prev, curr, tile_px=TILE_PX)
    t0 = time.perf_counter()
    report = diff_dirty_tiles(prev, curr, tile_px=TILE_PX)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert report.dirty_count >= 4
    assert report.dirty_count <= 9
    assert report.dirty_ratio < 0.002
    assert report.dirty_bbox is not None
    x0, y0, x1, y1 = report.dirty_bbox
    assert x0 <= 2100 and x1 >= 2140 and y0 <= 1100 and y1 >= 1130
    assert report.dirty_center is not None
    # Sanity check: stays well under 80 ms even on full 6M-pixel Retina Python numpy
    assert elapsed_ms < 80.0

    # Identical frame -> zero dirty tiles
    empty = diff_dirty_tiles(prev, prev, tile_px=TILE_PX)
    assert empty.dirty_count == 0 and empty.dirty_bbox is None and empty.dirty_center is None


def test_compose_foveated_token_budget_and_exact_remap():
    prev = _make_retina(3024, 1964)
    curr = prev.copy()
    target_xy = (2420, 1340)
    draw = ImageDraw.Draw(curr)
    draw.rectangle(
        (target_xy[0] - 20, target_xy[1] - 10, target_xy[0] + 20, target_xy[1] + 10),
        fill=(40, 140, 255),
    )

    frame = compose_foveated(curr, prev_image=prev)
    assert frame.overview.size == DEFAULT_OVERVIEW_SIZE
    assert frame.fovea.size == DEFAULT_FOVEA_SIZE
    assert frame.overview_tokens == 384
    assert frame.fovea_tokens == 256
    assert frame.total_tokens == 640
    assert frame.dirty_ratio is not None and frame.dirty_ratio < 0.005

    x0, y0, x1, y1 = frame.fovea_bbox
    assert x0 <= target_xy[0] < x1 and y0 <= target_xy[1] < y1
    # Exact pixel roundtrip inside 1:1 native fovea crop
    local_x = target_xy[0] - x0
    local_y = target_xy[1] - y0
    assert remap_fovea_to_screen(local_x, local_y, frame.fovea_bbox) == target_xy

    # Normalized [0..1000] roundtrip
    nx = local_x / (x1 - x0) * 1000.0
    ny = local_y / (y1 - y0) * 1000.0
    rx, ry = remap_fovea_to_screen(nx, ny, frame.fovea_bbox, normalized=True, screen_size=(3024, 1964))
    assert abs(rx - target_xy[0]) <= 1 and abs(ry - target_xy[1]) <= 1

    # Edge clamp check near bottom-right corner
    edge = compose_foveated(curr, focus_xy=(3020, 1960))
    assert edge.fovea_bbox == (3024 - 448, 1964 - 448, 3024, 1964)

    # Overview remap
    ox, oy = remap_overview_to_screen(336, 224, DEFAULT_OVERVIEW_SIZE, (3024, 1964))
    assert abs(ox - 1512) <= 1 and abs(oy - 982) <= 1

    # Grounding prompt explicitly anchors [0..1000] to Image 2 (fovea crop).
    prompt = build_foveated_grounding_prompt(frame, "Click Patch Now.")
    assert "0..1000" in prompt
    assert "RELATIVE TO IMAGE 2" in prompt
    assert "NOT raw pixels" in prompt
