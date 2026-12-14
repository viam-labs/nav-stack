"""Collapsing the height layers into the published map, without stacking them.

Mapping IILABS 3D's mecanum run from its Livox (eight 25 cm layers, a 64 m
canvas, 2026-12-12), SLAM's memory peaked at 337 MB where it held about 75:
every painted scan copied each layer onto the shared canvas, stacked the
copies, and built two masks as large, 150 MB for a moment, six times a second.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from src.slam_builtin import height_bands as hb
from src.slam_builtin.types import LogOddsGrid


def _stacked(bands) -> LogOddsGrid:
    """The collapse as it was written before: every layer copied, then stacked."""
    aligned = hb.cover_bands(bands)
    first = next(iter(aligned.values()))
    if len(aligned) == 1:
        return first
    stack = np.stack([g.log_odds for g in aligned.values()])
    any_occ = (stack >= hb._OCC).any(axis=0)  # noqa: SLF001
    any_free = (stack <= hb._FREE).any(axis=0)  # noqa: SLF001
    out = np.zeros(first.log_odds.shape, dtype=np.float32)
    out[any_occ] = stack.max(axis=0)[any_occ]
    rest = ~any_occ & any_free
    out[rest] = stack.min(axis=0)[rest]
    return LogOddsGrid(out, first.resolution, first.origin_x, first.origin_y)


def _layer(rng, rows, cols, x=0.0, y=0.0, dtype=np.float32) -> LogOddsGrid:
    # Mostly unseen (0), some free, some occupied, a few right at the two marks.
    cells = rng.choice(
        [0.0, -0.4, -0.2, -0.19, 0.5, 0.49, 0.85, 2.5], size=(rows, cols)
    ).astype(dtype)
    return LogOddsGrid(cells, 0.05, x, y)


def _same(a: LogOddsGrid, b: LogOddsGrid) -> None:
    assert a.log_odds.dtype == b.log_odds.dtype == np.float32
    assert np.array_equal(a.log_odds, b.log_odds)
    assert (a.resolution, a.origin_x, a.origin_y) == (
        b.resolution,
        b.origin_x,
        b.origin_y,
    )


def test_layers_on_one_canvas_collapse_as_before():
    rng = np.random.default_rng(0)
    bands = {b: _layer(rng, 60, 80, x=-1.0, y=2.0) for b in (0, 1, 2, 5, 7)}
    _same(hb.compress_bands(bands), _stacked(bands))


def test_layers_of_different_sizes_and_places_collapse_as_before():
    rng = np.random.default_rng(1)
    bands = {
        0: _layer(rng, 60, 80, x=0.0, y=0.0),
        1: _layer(rng, 40, 100, x=-0.5, y=0.25),
        3: _layer(rng, 90, 30, x=1.0, y=-1.5),
        4: _layer(rng, 60, 80, x=0.0, y=0.0, dtype=np.float64),
    }
    _same(hb.compress_bands(bands), _stacked(bands))


def test_one_layer_comes_back_as_its_own_copy():
    rng = np.random.default_rng(2)
    only = _layer(rng, 20, 30, x=3.0, y=4.0)
    out = hb.compress_bands({2: only})
    _same(out, _stacked({2: only}))
    out.log_odds[0, 0] = 9.0
    assert only.log_odds[0, 0] != 9.0


def test_the_layers_are_left_as_they_were():
    rng = np.random.default_rng(3)
    bands = {b: _layer(rng, 50, 50) for b in range(4)}
    before = {b: g.log_odds.copy() for b, g in bands.items()}
    out = hb.compress_bands(bands)
    assert all(np.array_equal(before[b], bands[b].log_odds) for b in bands)
    assert all(out.log_odds is not g.log_odds for g in bands.values())


def test_collapsing_eight_layers_takes_a_fraction_of_stacking_them():
    rng = np.random.default_rng(4)
    bands = {b: _layer(rng, 600, 600) for b in range(8)}
    one_layer = 600 * 600 * 4

    def peak(fn) -> int:
        tracemalloc.start()
        try:
            fn(bands)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    # Stacked: eight copies, the stack of them and two masks. Folded: the
    # running highest and lowest, three masks and the result.
    assert peak(_stacked) > 18 * one_layer
    assert peak(hb.compress_bands) < 5 * one_layer


@pytest.mark.parametrize("seed", range(5))
def test_any_mix_of_layers_collapses_as_before(seed):
    rng = np.random.default_rng(100 + seed)
    bands = {}
    for b in rng.choice(12, size=int(rng.integers(2, 7)), replace=False):
        rows, cols = (int(v) for v in rng.integers(5, 70, size=2))
        x, y = (float(v) * 0.05 for v in rng.integers(-20, 20, size=2))
        bands[int(b)] = _layer(rng, rows, cols, x=x, y=y)
    _same(hb.compress_bands(bands), _stacked(bands))


def test_taking_the_layers_gives_what_covering_them_gives_and_empties_the_set():
    rng = np.random.default_rng(7)
    bands = {
        0: _layer(rng, 60, 80, x=0.0, y=0.0),
        2: _layer(rng, 40, 100, x=-0.5, y=0.25),
        5: _layer(rng, 90, 30, x=1.0, y=-1.5),
    }
    covered = hb.cover_bands(bands)
    taken = hb.take_bands(bands)
    assert not bands and list(taken) == list(covered)
    for band in covered:
        _same(taken[band], covered[band])
    assert hb.take_bands({}) == {}
