"""Save / load each height's grid next to ``map.pgm``.

With lidars at more than one height, SLAM keeps one grid per 25 cm height band
and publishes them collapsed into one. ``map.pgm`` holds only the collapsed
grid, and a collapsed grid cannot be judged the way the live map is: a wall
seen at one height and a desk edge 20-55 cm in front of it at another read as
a wall drawn twice. G2-Genie's map, judged per height while it was drawn
(23% of its walls doubled), came back from a restart judged collapsed (40%),
was taken for torn, and froze in extend-only paint: old specks stayed for
good. Keeping the height grids lets a resumed session judge the map as it was
drawn, and paint on in the height each wall belongs to.

The file is tied to the image it was saved with by a hash; if the image
changes without it (an older module, an external edit), it is ignored.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np

from .height_bands import cover_bands
from .types import LogOddsGrid

BANDS_FILENAME = "height_bands.npz"
FORMAT_VERSION = 1


def bands_path(map_dir: Path) -> Path:
    return Path(map_dir) / BANDS_FILENAME


def save_bands(
    map_dir: Path, bands: Mapping[int, LogOddsGrid], *, image_sha1: str
) -> Path:
    """Atomically write the height grids for the image hashed ``image_sha1``.

    Log-odds are kept as float16: every value a scan, clamp or clear writes
    (within +/-4, the cleared mark -2.125) survives to within 0.002.
    """
    aligned = cover_bands(bands)
    if not aligned:
        raise ValueError("no height grids to save")
    first = next(iter(aligned.values()))
    order = sorted(aligned)
    arrays = {
        "version": np.array(FORMAT_VERSION, dtype=np.int32),
        "image_sha1": np.array(image_sha1),
        "resolution": np.array(float(first.resolution)),
        "origin": np.array([first.origin_x, first.origin_y], dtype=np.float64),
        "band": np.array(order, dtype=np.int32),
        "log_odds": np.stack(
            [np.asarray(aligned[b].log_odds, dtype=np.float16) for b in order]
        ),
    }
    path = bands_path(map_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
    return path


def load_bands(
    map_dir: Path, *, image_sha1: Optional[str], resolution: float
) -> Optional[Dict[int, LogOddsGrid]]:
    """The saved height grids, or None when missing, stale or unreadable."""
    path = bands_path(map_dir)
    if image_sha1 is None or not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != FORMAT_VERSION:
                return None
            if str(z["image_sha1"]) != str(image_sha1):
                return None
            res = float(z["resolution"])
            if abs(res - float(resolution)) > 1e-9:
                return None
            ox, oy = (float(v) for v in z["origin"])
            ids = [int(b) for b in z["band"]]
            stack = np.asarray(z["log_odds"], dtype=np.float32)
    except (OSError, KeyError, ValueError, IndexError):
        return None
    if stack.ndim != 3 or stack.shape[0] != len(ids):
        return None
    return {
        band: LogOddsGrid(
            log_odds=np.array(stack[k], dtype=np.float32, copy=True),
            resolution=res,
            origin_x=ox,
            origin_y=oy,
        )
        for k, band in enumerate(ids)
    }


def remove_bands(map_dir: Path) -> bool:
    """Delete a saved height-grid file; True when there was one."""
    path = bands_path(map_dir)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False
