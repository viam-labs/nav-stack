"""SLAM's ray painter (src/native/paint.c)."""

from __future__ import annotations

import hashlib
import threading

import numpy as np
import pytest

from src.slam_builtin import occupancy as occ

from .native_cases import paint_case

FREE, OCC = np.float32(occ.L_FREE), np.float32(occ.L_OCC)
CLEARED = np.float32(occ.CLEARED_LOG_ODDS)


def paint(lo, row0, col0, rows1, cols1, extend_only=False, protect=None, offset=(0, 0)):
    occ._paint_rays(
        lo,
        row0,
        col0,
        np.asarray(rows1, dtype=np.int32),
        np.asarray(cols1, dtype=np.int32),
        extend_only=extend_only,
        protect_lo=protect,
        protect_offset=offset,
    )


def cells(lo, value):
    return {(int(r), int(c)) for r, c in zip(*np.nonzero(lo == np.float32(value)))}


# -- what a paint does --------------------------------------------------------


def test_a_ray_marks_its_cells_free_and_its_end_occupied():
    lo = np.zeros((10, 10), dtype=np.float32)
    paint(lo, 2, 2, [2], [7])
    assert cells(lo, FREE) == {(2, 2), (2, 3), (2, 4), (2, 5), (2, 6)}
    assert cells(lo, OCC) == {(2, 7)}
    assert np.count_nonzero(lo) == 6


def test_a_diagonal_ray_rounds_halves_to_even():
    # Steps along the longer axis; the shorter one at rint(row0 + dr * t / steps):
    # 2.5 rounds to 2, 3.5 to 4 and 4.5 to 4.
    lo = np.zeros((10, 10), dtype=np.float32)
    paint(lo, 2, 2, [5], [8])
    assert cells(lo, FREE) == {(2, 2), (2, 3), (3, 4), (4, 5), (4, 6), (4, 7)}
    assert cells(lo, OCC) == {(5, 8)}


def test_rays_through_one_cell_each_update_it():
    lo = np.zeros((6, 6), dtype=np.float32)
    paint(lo, 1, 1, [1, 1], [4, 4])
    assert lo[1, 2] == FREE + FREE
    assert lo[1, 4] == OCC + OCC


def test_a_ray_of_no_length_is_only_a_hit():
    lo = np.zeros((5, 5), dtype=np.float32)
    paint(lo, 2, 2, [2], [2])
    assert cells(lo, OCC) == {(2, 2)}
    assert np.count_nonzero(lo) == 1


def test_only_cells_inside_the_grid_are_painted():
    lo = np.zeros((4, 4), dtype=np.float32)
    paint(lo, 1, 1, [1], [9])  # leaves through the right edge: no hit
    assert cells(lo, FREE) == {(1, 1), (1, 2), (1, 3)}
    assert cells(lo, OCC) == set()
    lo[:] = 0.0
    paint(lo, 1, -3, [1], [2])  # the sensor is outside the grid
    assert cells(lo, FREE) == {(1, 0), (1, 1)}
    assert cells(lo, OCC) == {(1, 2)}


def test_a_cleared_cell_starts_again_from_unknown():
    for extend_only in (False, True):
        lo = np.zeros((3, 6), dtype=np.float32)
        lo[1, 2] = lo[1, 4] = CLEARED
        paint(lo, 1, 0, [1], [4], extend_only=extend_only)
        assert lo[1, 2] == FREE
        assert lo[1, 4] == OCC


def test_values_are_clamped_only_in_the_box_the_rays_cover():
    lo = np.zeros((6, 6), dtype=np.float32)
    lo[0, 3] = 4.5  # inside the box, not on the ray
    lo[5, 5] = 4.5  # outside it
    paint(lo, 0, 0, [2] * 40, [3] * 40)
    assert lo[2, 3] == np.float32(occ.L_MAX)
    assert lo[0, 0] == np.float32(occ.L_MIN)
    assert lo[0, 3] == np.float32(occ.L_MAX)
    assert lo[5, 5] == np.float32(4.5)


def test_extend_only_writes_only_unknown_cells_judged_before_the_scan():
    lo = np.zeros((3, 8), dtype=np.float32)
    lo[1, 2] = 0.85  # known: stays
    lo[1, 3] = -0.4  # known: stays
    lo[1, 4] = 0.05  # within the unknown band: written
    paint(lo, 1, 0, [1, 1], [6, 6], extend_only=True)
    assert lo[1, 2] == np.float32(0.85)
    assert lo[1, 3] == np.float32(-0.4)
    # Crossed twice in one scan: both updates land, as both judged the cell
    # by its value before the scan.
    assert lo[1, 1] == FREE + FREE
    assert lo[1, 4] == np.float32(0.05) + FREE + FREE
    assert lo[1, 6] == OCC + OCC


def test_protect_leaves_writable_what_its_grid_never_saw():
    lo = np.full((3, 8), -0.4, dtype=np.float32)  # all known
    protect = np.zeros((3, 6), dtype=np.float32)
    protect[1, 2] = 0.85  # known there: lo[1, 4] stays (offset 2 columns)
    protect[1, 3] = CLEARED  # cleared there: counts as never seen
    paint(lo, 1, 0, [1], [7], extend_only=True, protect=protect, offset=(0, -2))
    assert lo[1, 4] == np.float32(-0.4)
    assert lo[1, 5] == np.float32(-0.4) + FREE
    assert lo[1, 3] == np.float32(-0.4) + FREE  # inside protect, unobserved
    assert lo[1, 0] == np.float32(-0.4) + FREE  # outside protect
    assert lo[1, 7] == np.float32(-0.4) + OCC


# -- the same grids as the NumPy painter it replaced -------------------------

# sha256 over 60 scenes' grids after three paints each, from the NumPy painter
# this replaced (nav-stack 1.7.0; see tests/native_cases.py). C also matched it
# on every paint of a LILocBench 3D mapping replay (90,272 calls).
FINGERPRINTS = {
    "basic": "08c437d2d8e0b4ee50d933d15e0057440906b53ffad7067d95751545839a7cbe",
    "extend_only": "35de6dc30f59fd97eaa0889382632c160a286c753993ebf88d98e5ee400334da",
    "protect": "273accca5b876287a8daa274ea300e659ab48a133c70cd189585373940626ea6",
}


@pytest.mark.parametrize("mode", sorted(FINGERPRINTS))
def test_paints_the_grids_the_numpy_painter_did(mode):
    digest = hashlib.sha256()
    for seed in range(60):
        lo, row0, col0, rows1, cols1, protect, offset = paint_case(seed)
        for _ in range(3):
            paint(
                lo,
                row0,
                col0,
                rows1,
                cols1,
                extend_only=mode != "basic",
                protect=protect if mode == "protect" else None,
                offset=offset,
            )
        digest.update(lo.tobytes())
    assert digest.hexdigest() == FINGERPRINTS[mode]


# -- calling it ---------------------------------------------------------------


def test_threads_paint_at_once_as_they_would_one_by_one():
    scenes = [paint_case(seed) for seed in range(20, 28)]

    def run(lo, row0, col0, rows1, cols1):
        for _ in range(40):
            paint(lo, row0, col0, rows1, cols1)

    alone = []
    for lo, row0, col0, rows1, cols1, _, _ in scenes:
        grid = lo.copy()
        run(grid, row0, col0, rows1, cols1)
        alone.append(grid)
    together = [s[0].copy() for s in scenes]
    threads = [
        threading.Thread(target=run, args=(together[i], *scenes[i][1:5]))
        for i in range(len(scenes))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for a, b in zip(alone, together):
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_arrays_it_cannot_paint_in_place_are_refused():
    rows1, cols1 = np.array([2], np.int32), np.array([3], np.int32)
    as_f64 = np.zeros((5, 5))
    strided = np.zeros((5, 10), dtype=np.float32)[:, ::2]
    read_only = np.zeros((5, 5), dtype=np.float32)
    read_only.flags.writeable = False
    for bad in (as_f64, strided, read_only):
        with pytest.raises(ValueError):
            occ._paint_rays(bad, 0, 0, rows1, cols1)
    with pytest.raises(ValueError):
        occ._paint_rays(np.zeros((5, 5), np.float32), 0, 0, rows1, np.array([1, 2]))
