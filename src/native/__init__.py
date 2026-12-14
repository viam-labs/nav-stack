"""nav-stack's hottest loops, in C, loaded with ctypes.

``build.sh`` compiles the ``*.c`` files here into one library,
``_native.<os>-<arch>.so``. The module's build does that for each platform it
publishes; in a checkout, run ``src/native/build.sh`` once (the tests build it
themselves). Without the library the module does not start.

Each routine replaced NumPy or Python code and returns the same results to
the last bit. SLAM's routines release Python's interpreter lock for the
length of each call, so other threads keep running meanwhile; they run long
and mostly in SLAM's own process. The footprint guard's keep the lock: they
take microseconds and navigation makes thousands of them, and handing the
lock back after each one is what stalled a maneuver search when another
thread was busy (see ``nav/control/maneuver.py``).
"""

from __future__ import annotations

import ctypes
import platform
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# Must match NAV_NATIVE_ABI in native.h.
NATIVE_ABI = 3

_I32 = ctypes.c_int32
_I64 = ctypes.c_int64
_F32 = ctypes.c_float
_F64 = ctypes.c_double
_PTR = ctypes.c_void_p
_I32_LIMIT = 2**31 - 1

_SIGNATURES = {
    "nav_paint_rays": (
        _I32,
        [
            _PTR, _I32, _I32, _I32, _I32,  # lo, h, w, row0, col0
            _PTR, _PTR, _I32,  # rows1, cols1, n
            _I32, _PTR, _I32, _I32, _I32, _I32,  # extend_only, protect, ph, pw, offsets
            _F32, _F32, _F32, _F32, _F32, _F32,  # l_free, l_occ, l_min, l_max, cleared, unknown
        ],
    ),
    "nav_lattice_sum": (
        _I32,
        [_PTR, _I64, _I64, _PTR, _PTR, _I64, _PTR, _I64, _PTR],
    ),  # table, h, w, rows, cols, n, offs, k, out
    "nav_scan_counts": (
        None,
        [
            _PTR, _PTR, _I64, _I64,  # grid, lookup, h, w
            _F64, _F64, _F64,  # origin_x, origin_y, res
            _PTR, _PTR, _I64,  # rx, ry, n
            _PTR, _PTR, _I64,  # cand_x, cand_y, k
            _PTR, _PTR, _PTR,  # hits, free, known
        ],
    ),
    "nav_ghost_mask": (
        None,
        [_PTR, _PTR, _I64, _I64, _I64, _I64, _PTR],
    ),  # occ, free, h, w, sep_min, sep_max, out
    # Footprint guard: poses as x, y, cos, sin arrays and their count.
    "nav_fp_body": (None, [_PTR, _PTR, _PTR, _PTR, _I64, _PTR, _I64, _PTR, _PTR]),
    "nav_fp_inside": (None, [_PTR, _PTR, _PTR, _PTR, _I64, _PTR, _I64, _F64, _F64, _PTR]),
    "nav_fp_rect_dist": (None, [_PTR, _PTR, _PTR, _PTR, _I64, _PTR, _I64, _F64, _F64, _PTR]),
    "nav_fp_parts_inside": (None, [_PTR, _PTR, _I64, _PTR, _I64, _F64, _PTR]),
    "nav_fp_parts_dist": (None, [_PTR, _PTR, _I64, _PTR, _I64, _PTR]),
    "nav_fp_hits": (
        None,
        [
            _PTR, _PTR, _PTR, _PTR, _I64,  # poses
            _PTR, _I64,  # far, nf
            _PTR, _PTR, _I64, _I64,  # near, floor, floor columns, nn
            _PTR, _I64,  # parts, np
            _F64, _F64, _F64, _PTR,  # hl, hw, pad, hit
        ],
    ),
}  # fmt: skip


def platform_tag() -> str:
    """``linux-x86_64``, ``linux-aarch64``, ``darwin-arm64``: as build.sh names it."""
    return f"{sys.platform}-{platform.machine().lower()}"


def library_path(directory: Optional[Path] = None) -> Path:
    base = Path(__file__).resolve().parent if directory is None else Path(directory)
    return base / f"_native.{platform_tag()}.so"


def load_library(path: Path, *, hold_gil: bool = False) -> ctypes.CDLL:
    """The compiled routines at ``path``; ImportError when missing or wrong.

    With ``hold_gil`` the calls keep Python's interpreter lock (ctypes.PyDLL).
    """
    path = Path(path)
    if not path.is_file():
        raise ImportError(
            f"nav-stack's C routines {path.name} are missing from {path.parent}: this"
            f" package was not built for {platform_tag()}. In a checkout, run"
            " src/native/build.sh."
        )
    try:
        lib = (ctypes.PyDLL if hold_gil else ctypes.CDLL)(str(path))
        abi = lib.nav_native_abi
    except (OSError, AttributeError) as exc:
        raise ImportError(f"nav-stack's C routines {path} did not load: {exc}") from exc
    abi.restype = _I32
    abi.argtypes = []
    if int(abi()) != NATIVE_ABI:
        raise ImportError(
            f"nav-stack's C routines {path} are ABI {int(abi())}, expected {NATIVE_ABI}:"
            " rebuild them with src/native/build.sh."
        )
    for name, (restype, argtypes) in _SIGNATURES.items():
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = argtypes
    return lib


_LIB = load_library(library_path())
_HELD = load_library(library_path(), hold_gil=True)


def paint_rays(
    lo: np.ndarray,
    row0: int,
    col0: int,
    rows1: np.ndarray,
    cols1: np.ndarray,
    *,
    extend_only: bool,
    protect_lo: Optional[np.ndarray],
    protect_offset: Tuple[int, int],
    consts: Tuple[float, float, float, float, float, float],
) -> None:
    """``nav_paint_rays``: see ``occupancy._paint_rays`` and ``paint.c``.

    ``consts`` are L_FREE, L_OCC, L_MIN, L_MAX, the cleared value and the
    unknown band.
    """
    _check_grid(lo, "lo", writable=True)
    if protect_lo is not None:
        _check_grid(protect_lo, "protect_lo", writable=False)
    row0, col0 = int(row0), int(col0)
    off_r, off_c = int(protect_offset[0]), int(protect_offset[1])
    if max(abs(row0), abs(col0), abs(off_r), abs(off_c)) > _I32_LIMIT // 4:
        raise ValueError(f"cell index out of range: {row0, col0, off_r, off_c}")
    r1 = np.ascontiguousarray(rows1, dtype=np.int32)
    c1 = np.ascontiguousarray(cols1, dtype=np.int32)
    if r1.ndim != 1 or r1.shape != c1.shape:
        raise ValueError(f"rows1 {r1.shape} and cols1 {c1.shape} must match")
    if protect_lo is None:
        prot, ph, pw = None, 0, 0
    else:
        prot, (ph, pw) = protect_lo.ctypes.data, protect_lo.shape
    h, w = lo.shape
    status = _LIB.nav_paint_rays(
        lo.ctypes.data, h, w, row0, col0,
        r1.ctypes.data, c1.ctypes.data, int(r1.shape[0]),
        1 if extend_only else 0, prot, ph, pw, off_r, off_c,
        *consts,
    )  # fmt: skip
    if status != 0:
        raise MemoryError("SLAM's ray painter could not allocate its cell list")


def lattice_sum(
    table: np.ndarray,
    height: int,
    width: int,
    rows: np.ndarray,
    cols: np.ndarray,
    offs: np.ndarray,
) -> np.ndarray:
    """``nav_lattice_sum``: see ``loop_closure._lattice_sum`` and ``lattice.c``."""
    table = np.ascontiguousarray(table, dtype=np.int16)
    if table.size != (int(height) + 2) * (int(width) + 2):
        raise ValueError(f"table has {table.size} cells for a {height}x{width} grid")
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    cols = np.ascontiguousarray(cols, dtype=np.int64)
    offs = np.ascontiguousarray(offs, dtype=np.int64)
    if rows.shape != cols.shape or rows.ndim != 1 or offs.ndim != 1:
        raise ValueError(f"rows {rows.shape}, cols {cols.shape}, offs {offs.shape}")
    k = int(offs.shape[0])
    out = np.empty((k, k), dtype=np.int64)
    status = _LIB.nav_lattice_sum(
        table.ctypes.data, int(height), int(width),
        rows.ctypes.data, cols.ctypes.data, int(rows.shape[0]),
        offs.ctypes.data, k, out.ctypes.data,
    )  # fmt: skip
    if status != 0:
        raise MemoryError("SLAM's lattice sum could not allocate its offsets")
    return out


def scan_counts(
    grid: np.ndarray,
    lookup: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution: float,
    rx: np.ndarray,
    ry: np.ndarray,
    cand_x: np.ndarray,
    cand_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``nav_scan_counts``: per candidate, endpoints on walls, on free cells, on either.

    See ``scan_match._candidate_scores_with_coverage`` and ``scan_score.c``.
    """
    grid = np.ascontiguousarray(grid, dtype=np.int16)
    lookup = np.ascontiguousarray(lookup, dtype=np.bool_)
    if grid.ndim != 2 or lookup.shape != grid.shape:
        raise ValueError(f"grid {grid.shape} and lookup {lookup.shape} must match")
    rx = np.ascontiguousarray(rx, dtype=np.float64)
    ry = np.ascontiguousarray(ry, dtype=np.float64)
    cand_x = np.ascontiguousarray(cand_x, dtype=np.float64)
    cand_y = np.ascontiguousarray(cand_y, dtype=np.float64)
    if rx.shape != ry.shape or cand_x.shape != cand_y.shape or rx.ndim != 1:
        raise ValueError(f"rx {rx.shape}, ry {ry.shape}, candidates {cand_x.shape}")
    k = int(cand_x.shape[0])
    hits = np.empty(k, dtype=np.int64)
    free = np.empty(k, dtype=np.int64)
    known = np.empty(k, dtype=np.int64)
    h, w = grid.shape
    _LIB.nav_scan_counts(
        grid.ctypes.data, lookup.ctypes.data, h, w,
        float(origin_x), float(origin_y), float(resolution),
        rx.ctypes.data, ry.ctypes.data, int(rx.shape[0]),
        cand_x.ctypes.data, cand_y.ctypes.data, k,
        hits.ctypes.data, free.ctypes.data, known.ctypes.data,
    )  # fmt: skip
    return hits, free, known


def ghost_mask(
    occ: np.ndarray, free: np.ndarray, sep_min: int, sep_max: int
) -> np.ndarray:
    """``nav_ghost_mask``: see ``map_health._ghost_mask`` and ``ghost.c``."""
    occ = np.ascontiguousarray(occ, dtype=np.bool_)
    free = np.ascontiguousarray(free, dtype=np.bool_)
    if occ.ndim != 2 or free.shape != occ.shape:
        raise ValueError(f"occ {occ.shape} and free {free.shape} must match")
    out = np.zeros(occ.shape, dtype=np.bool_)
    h, w = occ.shape
    _LIB.nav_ghost_mask(
        occ.ctypes.data, free.ctypes.data, h, w, int(sep_min), int(sep_max),
        out.ctypes.data,
    )  # fmt: skip
    return out


# -- the footprint guard (nav/control/footprint_guard.py, footprint.c) --------


def _poses(x, y, c, s) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    x, y, c, s = (
        np.ascontiguousarray(a, dtype=np.float64).ravel() for a in (x, y, c, s)
    )
    if not (x.shape == y.shape == c.shape == s.shape):
        raise ValueError(f"pose arrays differ: {x.shape} {y.shape} {c.shape} {s.shape}")
    return x, y, c, s, int(x.shape[0])


def _points(pts: np.ndarray) -> Tuple[np.ndarray, int]:
    pts = np.ascontiguousarray(pts, dtype=np.float64).reshape(-1, 2)
    return pts, int(pts.shape[0])


def _parts(parts: np.ndarray) -> Tuple[np.ndarray, int]:
    parts = np.ascontiguousarray(parts, dtype=np.float64).reshape(-1, 4)
    return parts, int(parts.shape[0])


def fp_body(x, y, c, s, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(K, N) body-frame x and y of N points at K poses."""
    x, y, c, s, k = _poses(x, y, c, s)
    pts, n = _points(pts)
    bx = np.empty((k, n))
    by = np.empty((k, n))
    _HELD.nav_fp_body(
        x.ctypes.data, y.ctypes.data, c.ctypes.data, s.ctypes.data, k,
        pts.ctypes.data, n, bx.ctypes.data, by.ctypes.data,
    )  # fmt: skip
    return bx, by


def fp_inside(x, y, c, s, pts: np.ndarray, hl: float, hw: float) -> np.ndarray:
    """(K, N) bool: point inside the ``2 hl`` x ``2 hw`` rectangle at each pose."""
    x, y, c, s, k = _poses(x, y, c, s)
    pts, n = _points(pts)
    out = np.empty((k, n), dtype=np.bool_)
    _HELD.nav_fp_inside(
        x.ctypes.data, y.ctypes.data, c.ctypes.data, s.ctypes.data, k,
        pts.ctypes.data, n, float(hl), float(hw), out.ctypes.data,
    )  # fmt: skip
    return out


def fp_rect_dist(x, y, c, s, pts: np.ndarray, hl: float, hw: float) -> np.ndarray:
    """(K, N) distance from the rectangle at each pose to each point (0 inside)."""
    x, y, c, s, k = _poses(x, y, c, s)
    pts, n = _points(pts)
    out = np.empty((k, n))
    _HELD.nav_fp_rect_dist(
        x.ctypes.data, y.ctypes.data, c.ctypes.data, s.ctypes.data, k,
        pts.ctypes.data, n, float(hl), float(hw), out.ctypes.data,
    )  # fmt: skip
    return out


def fp_parts_inside(
    bx: np.ndarray, by: np.ndarray, parts: np.ndarray, pad: float
) -> np.ndarray:
    """Body-frame points inside any part (rows ``x0, x1, y0, y1``) grown by ``pad``."""
    shape = np.shape(bx)
    bx = np.ascontiguousarray(bx, dtype=np.float64).ravel()
    by = np.ascontiguousarray(by, dtype=np.float64).ravel()
    parts, npart = _parts(parts)
    out = np.empty(bx.shape, dtype=np.bool_)
    _HELD.nav_fp_parts_inside(
        bx.ctypes.data, by.ctypes.data, int(bx.shape[0]), parts.ctypes.data, npart,
        float(pad), out.ctypes.data,
    )  # fmt: skip
    return out.reshape(shape)


def fp_parts_dist(bx: np.ndarray, by: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Signed distance from body-frame points to the nearest part (negative inside)."""
    shape = np.shape(bx)
    bx = np.ascontiguousarray(bx, dtype=np.float64).ravel()
    by = np.ascontiguousarray(by, dtype=np.float64).ravel()
    parts, npart = _parts(parts)
    out = np.empty(bx.shape)
    _HELD.nav_fp_parts_dist(
        bx.ctypes.data, by.ctypes.data, int(bx.shape[0]), parts.ctypes.data, npart,
        out.ctypes.data,
    )  # fmt: skip
    return out.reshape(shape)


def fp_hits(
    x, y, c, s,
    far: np.ndarray,
    near: np.ndarray,
    floor: np.ndarray,
    parts: np.ndarray,
    hl: float,
    hw: float,
    pad: float,
) -> np.ndarray:  # fmt: skip
    """``FootprintGuard._hits``: whether each pose collides (see ``footprint.c``)."""
    x, y, c, s, k = _poses(x, y, c, s)
    far, nf = _points(far)
    near, nn = _points(near)
    floor = (
        np.ascontiguousarray(floor, dtype=np.float64).reshape(nn, -1)
        if nn
        else np.empty((0, 1))
    )
    parts, npart = _parts(parts)
    hit = np.empty(k, dtype=np.bool_)
    _HELD.nav_fp_hits(
        x.ctypes.data, y.ctypes.data, c.ctypes.data, s.ctypes.data, k,
        far.ctypes.data, nf,
        near.ctypes.data, floor.ctypes.data, int(floor.shape[1]), nn,
        parts.ctypes.data, npart,
        float(hl), float(hw), float(pad), hit.ctypes.data,
    )  # fmt: skip
    return hit


def _check_grid(a: np.ndarray, name: str, *, writable: bool) -> None:
    if not (
        isinstance(a, np.ndarray)
        and a.dtype == np.float32
        and a.ndim == 2
        and a.flags.c_contiguous
        and a.flags.aligned
        and (a.flags.writeable or not writable)
        and a.size < _I32_LIMIT
    ):
        raise ValueError(
            f"{name} must be a C-contiguous{' writable' if writable else ''}"
            f" 2-D float32 array, got {getattr(a, 'dtype', type(a))}"
            f" {getattr(a, 'shape', '')}"
        )
