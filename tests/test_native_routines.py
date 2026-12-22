"""SLAM's C routines besides the ray painter (tests/test_native_paint.py), and loading them."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src import native
from src.nav.localize.global_localize import OccupancyMap
from src.slam_builtin import loop_closure as lc
from src.slam_builtin import map_health as mh
from src.slam_builtin import scan_match as sm

from .native_cases import fingerprint, ghost_case, lattice_case, scoring_case

NATIVE_DIR = Path(native.__file__).resolve().parent

# sha256 of what the NumPy code each routine replaced (nav-stack 1.7.0)
# returned for 80 generated cases (tests/native_cases.py).
FINGERPRINTS = {
    "lattice_sum": "b91e5e296575d447021d67d4ed8274303d2104f3265f4f26243aaa334a55eb80",
    "scan_scores": "efbd3faa842608ad46262db4b094d5784307a9d7ba4395df692f3ac4bbba1a9a",
    "ghost_mask": "aeb62ae6212a3f3b64b6754bdfb55ba7356ccc6504340aa6470c9f78ddfe1990",
}


def _match_grid(h, w, res, ox, oy, table):
    return lc._MatchGrid(
        resolution=res,
        origin_x=ox,
        origin_y=oy,
        height=h,
        width=w,
        coarse=table,
        fine=table,
        known=table,
    )


# -- loop closure's lattice sum ------------------------------------------------


def test_lattice_sum_adds_the_table_under_each_shifted_point():
    # A 2 x 3 grid of 1 m cells; the table has its one-cell border (4 x 5) and
    # each entry is its own index, so a sum names the cells it read.
    table = np.arange(20, dtype=np.int16)
    mg = _match_grid(2, 3, 1.0, 0.0, 0.0, table)
    offs = np.array([-1, 0, 1], dtype=np.int64)
    one = lc._lattice_sum(mg, table, np.array([[1.5, 0.5]]), 0.0, 0.0, 0.0, offs)
    # The point is in row 0, column 1: table row 1, column 2, shifted by offs.
    assert one.tolist() == [[1, 2, 3], [6, 7, 8], [11, 12, 13]]
    two = lc._lattice_sum(
        mg, table, np.array([[1.5, 0.5], [1.5, 0.5]]), 0.0, 0.0, 0.0, offs
    )
    assert (two == 2 * one).all()


def test_lattice_sum_clamps_shifts_onto_the_border():
    table = np.arange(20, dtype=np.int16)
    mg = _match_grid(2, 3, 1.0, 0.0, 0.0, table)
    far = lc._lattice_sum(
        mg, table, np.array([[-9.5, 7.5]]), 0.0, 0.0, 0.0, np.array([0, 2])
    )
    # Left of the grid: border column 0. Above it: border row 3.
    assert far.tolist() == [[15, 15], [15, 15]]


def test_lattice_sum_turns_the_points_by_yaw():
    table = np.arange(20, dtype=np.int16)
    mg = _match_grid(2, 3, 1.0, 0.0, 0.0, table)
    # (0.5, -1.5) turned by 90 degrees lands at (1.5, 0.5): row 0, column 1.
    turned = lc._lattice_sum(
        mg, table, np.array([[0.5, -1.5]]), 0.0, 0.0, np.pi / 2, np.array([0])
    )
    assert turned.tolist() == [[7]]


@pytest.mark.parametrize("seeds", [range(80)])
def test_lattice_sum_returns_what_the_numpy_code_did(seeds):
    outs = []
    for seed in seeds:
        (h, w, res, ox, oy, table), pts, x0, y0, yaw, offs = lattice_case(seed)
        mg = _match_grid(h, w, res, ox, oy, table)
        outs.append(lc._lattice_sum(mg, table, pts, x0, y0, yaw, offs))
    assert fingerprint(outs) == FINGERPRINTS["lattice_sum"]


# -- scan-match scoring -------------------------------------------------------


def _row_map():
    # Cells: unknown, free, wall, and a mid-probability cell inside the
    # inflated wall ring (a hit and free at once).
    grid = np.array([[-1, 0, 100, 30]], dtype=np.int16)
    lookup = np.array([[False, False, True, True]])
    return OccupancyMap(grid=grid, resolution=1.0, origin_x=0.0, origin_y=0.0), lookup


def test_scan_scores_count_walls_free_cells_and_what_is_judged():
    occ_map, lookup = _row_map()
    scan = np.array([[0.5, 0.5], [1.5, 0.5], [2.5, 0.5], [3.5, 0.5], [7.5, 0.5]])
    scores, coverage = sm._candidate_scores_with_coverage(
        occ_map,
        scan,
        np.array([0.0, -1.0]),
        np.array([0.0, 0.0]),
        0.0,
        occupied_lookup=lookup,
        min_known_points=1,
        min_known_ratio=0.0,
    )
    # At 0: two hits, two free (cells 1 and 3), three judged (cell 3 once);
    # unknown and off-grid endpoints do not count.
    assert scores[0] == pytest.approx((2 - 0.7 * 2) / 3)
    assert coverage[0] == pytest.approx(3 / 5)
    # Shifted a cell left: one hit, one free, two judged.
    assert scores[1] == pytest.approx((1 - 0.7 * 1) / 2)
    assert coverage[1] == pytest.approx(2 / 5)


def test_scan_scores_refuse_candidates_that_judge_too_little():
    occ_map, lookup = _row_map()
    scan = np.array([[0.5, 0.5], [1.5, 0.5], [2.5, 0.5], [3.5, 0.5], [7.5, 0.5]])
    scores, _ = sm._candidate_scores_with_coverage(
        occ_map,
        scan,
        np.array([0.0, -1.0]),
        np.array([0.0, 0.0]),
        0.0,
        occupied_lookup=lookup,
        min_known_points=3,
        min_known_ratio=0.0,
    )
    assert np.isfinite(scores[0])
    assert scores[1] == float("-inf")


def test_scan_scores_round_the_cell_formula_one_step_at_a_time():
    # (cand + r) - origin = (-4.0 + 3.3) + 1.7 = 0.9999999999999998: cell 0,
    # the wall. Grouped as cand + (r - origin) it is exactly 1.0: cell 1.
    occ_map = OccupancyMap(
        grid=np.array([[100, 0]], dtype=np.int16),
        resolution=1.0,
        origin_x=-1.7,
        origin_y=0.0,
    )
    scores, _ = sm._candidate_scores_with_coverage(
        occ_map,
        np.array([[3.3, 0.5]]),
        np.array([-4.0]),
        np.array([0.0]),
        0.0,
        occupied_lookup=np.array([[True, False]]),
        min_known_points=1,
        min_known_ratio=0.0,
    )
    assert scores[0] == 1.0


def test_scan_scores_return_what_the_numpy_code_did():
    outs = []
    for seed in range(80):
        (grid, res, ox, oy), lookup, scan_xy, cand_x, cand_y, yaw = scoring_case(seed)
        occ_map = OccupancyMap(grid=grid, resolution=res, origin_x=ox, origin_y=oy)
        scores, coverage = sm._candidate_scores_with_coverage(
            occ_map, scan_xy, cand_x, cand_y, yaw, occupied_lookup=lookup
        )
        outs += [scores, coverage]
    assert fingerprint(outs) == FINGERPRINTS["scan_scores"]


# -- map health's doubled walls -----------------------------------------------

# At 5 cm a ghost's walls are 4 to 11 cells apart.
RES = 0.05


def _row(occupied, free, n=20):
    occ = np.zeros((1, n), dtype=bool)
    fr = np.zeros((1, n), dtype=bool)
    occ[0, list(occupied)] = True
    fr[0, list(free)] = True
    return occ, fr


def _marked(mask):
    return set(np.flatnonzero(mask.ravel()).tolist())


def test_two_walls_across_a_free_gap_are_both_marked():
    occ, free = _row([2, 8], range(3, 8))
    assert _marked(mh._ghost_mask(occ, free, RES)) == {2, 8}
    # The same down a column.
    assert _marked(mh._ghost_mask(occ.T, free.T, RES)) == {2, 8}


def test_walls_too_close_or_too_far_apart_are_not_ghosts():
    occ, free = _row([2, 4], [3])
    assert _marked(mh._ghost_mask(occ, free, RES)) == set()
    occ, free = _row([2, 16], range(3, 16))
    assert _marked(mh._ghost_mask(occ, free, RES)) == set()


def test_the_gap_between_must_be_more_than_60_percent_free():
    occ, free = _row([2, 8], [3, 4, 5])  # 3 of 5
    assert _marked(mh._ghost_mask(occ, free, RES)) == set()
    occ, free = _row([2, 8], [3, 4, 5, 6])  # 4 of 5
    assert _marked(mh._ghost_mask(occ, free, RES)) == {2, 8}


def test_a_wall_pairs_with_the_first_wall_that_qualifies():
    occ, free = _row([2, 7, 10], [3, 4, 5, 6, 8, 9])
    # 2 pairs with 7; 7 and 10 are too close to pair.
    assert _marked(mh._ghost_mask(occ, free, RES)) == {2, 7}


def test_ghost_mask_returns_what_the_numpy_code_did():
    outs = [mh._ghost_mask(*ghost_case(seed)) for seed in range(80)]
    assert fingerprint(outs) == FINGERPRINTS["ghost_mask"]


# -- loading the library ------------------------------------------------------


def test_a_missing_library_says_how_to_build_it(tmp_path):
    with pytest.raises(ImportError, match="native/build.sh"):
        native.load_library(tmp_path / "_native.missing.so")


def test_a_library_from_another_abi_is_refused(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    lib = tmp_path / "_native.abi99.so"
    subprocess.run(
        [cc, "-shared", "-fPIC", "-DNAV_NATIVE_ABI=99", "-o", str(lib)]
        + [str(p) for p in sorted(NATIVE_DIR.glob("*.c"))]
        + ["-lm"],
        check=True,
    )
    with pytest.raises(ImportError, match="ABI 99"):
        native.load_library(lib)
