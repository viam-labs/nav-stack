"""Height grids saved with a map, so a resumed map is judged as it was drawn.

G2-Genie (2026-12-07), two Livox lidars painted into 25 cm height bands: the
map it drew scored 23% doubled walls per height while it was drawn, then 40%
collapsed into one grid when it came back from a module restart. Collapsed, a
wall at one height and a desk edge 20-55 cm in front of it at another read
as a wall drawn twice. Over 35% the resumed map is untrusted and paint is
extend-only, so stray specks on it were never cleared.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from src.config import SlamConfig
from src.geom import conversions as conv
from src.nav.stores import bundle
from src.nav.stores.maps import MapStore
from src.slam_builtin import band_store, map_health
from src.slam_builtin import occupancy as occ
from src.slam_builtin.engine import MODE_LOCALIZING, MODE_MAPPING, BuiltinSlamEngine

KW = dict(resolution=0.05, origin_x=0.0, origin_y=0.0)
WALLS = [40, 80, 120, 160, 200, 240, 280]


def _wall_cells(*, rows=(), cols=(), shape=(320, 320), span=(20, 300)):
    cells = np.zeros(shape, dtype=np.int16)
    for r in rows:
        cells[r, span[0] : span[1]] = 100
    for c in cols:
        cells[span[0] : span[1], c] = 100
    return cells


def _office():
    """A wall at 1.2 m and a desk edge 30 cm in front of it at 0.2 m."""
    low = _wall_cells(rows=[r + 6 for r in WALLS], cols=[30, 290])
    high = _wall_cells(rows=WALLS, cols=[30, 290])
    return low, high


def _engine(tmp_path):
    class _Sensors:
        def get_scan(self, max_age_s: float = 2.0, *, fresh: bool = False):
            return None

        def get_odom(self):
            return None

    cfg = SlamConfig.from_dict(
        {"base": "b", "lidar": "front", "maps_dir": str(tmp_path), "mode": "mapping"}
    )
    return BuiltinSlamEngine(cfg, _Sensors(), MapStore(str(tmp_path)), rate_hz=5.0)  # type: ignore[arg-type]


def _drawn_map(tmp_path):
    """An engine that drew the office at two heights, saved to ``map_dir``."""
    low, high = _office()
    engine = _engine(tmp_path / "robot")
    engine._mode = MODE_MAPPING  # noqa: SLF001
    engine._grid = occ.from_occupancy_int16(np.maximum(low, high), **KW)  # noqa: SLF001
    engine._height_bands = {  # noqa: SLF001
        0: occ.from_occupancy_int16(low, **KW),
        4: occ.from_occupancy_int16(high, **KW),
    }
    map_dir = tmp_path / "robot" / "office"
    out = engine.save_map(map_dir, repair=False)
    return map_dir, out


def _resume(tmp_path, map_dir, mode=MODE_MAPPING):
    engine = _engine(tmp_path / "robot")
    engine.configure_mode(mode, map_dir)
    return engine


def test_the_office_is_doubled_only_when_collapsed():
    low, high = _office()
    whole = map_health.assess_occupancy(np.maximum(low, high), **KW)
    per, _rows = map_health.assess_heights({0: low, 4: high}, **KW)
    assert whole.ghost_frac >= map_health._DEGRADING_GHOST
    assert per.ghost_frac < map_health._WATCH_GHOST


def test_a_resumed_map_is_judged_per_height_and_painted_in_full(tmp_path):
    map_dir, out = _drawn_map(tmp_path)
    assert out["height_bands"] == "saved"
    assert (map_dir / band_store.BANDS_FILENAME).is_file()

    engine = _resume(tmp_path, map_dir)
    assert sorted(engine._height_bands) == [0, 4]  # noqa: SLF001
    baseline = engine.refresh_map_health(force=True)["baseline"]
    assert baseline["rule"] == "per_height"
    assert baseline["trusted"] is True
    assert baseline["ghost_frac"] < map_health._WATCH_GHOST
    assert engine.diagnostics()["paint"]["extend_only"] is False


def test_without_its_height_grids_a_resumed_map_is_judged_collapsed(tmp_path):
    map_dir, _out = _drawn_map(tmp_path)
    band_store.remove_bands(map_dir)

    engine = _resume(tmp_path, map_dir)
    assert engine._height_bands == {}  # noqa: SLF001
    baseline = engine.refresh_map_health(force=True)["baseline"]
    assert baseline["rule"] == "collapsed"
    assert baseline["trusted"] is False
    assert engine.diagnostics()["paint"]["extend_only"] is True


def test_height_grids_saved_for_another_image_are_ignored(tmp_path):
    map_dir, _out = _drawn_map(tmp_path)
    grid = occ.from_occupancy_int16(_office()[1], **KW)
    occ.mark_disk(grid, 5.0, 5.0, 0.5)
    from src.slam_builtin import persistence

    persistence.save_occupancy(map_dir, grid)  # an image edited without them

    engine = _resume(tmp_path, map_dir)
    assert engine._height_bands == {}  # noqa: SLF001
    assert engine.refresh_map_health(force=True)["baseline"]["rule"] == "collapsed"


def test_height_grids_that_disagree_with_the_image_are_not_used(tmp_path):
    map_dir, _out = _drawn_map(tmp_path)
    low, high = _office()
    # Same image hash, different walls: written by something other than a save.
    sha = hashlib.sha1((map_dir / "map.pgm").read_bytes()).hexdigest()
    band_store.save_bands(
        map_dir,
        {
            0: occ.from_occupancy_int16(low, **KW),
            4: occ.from_occupancy_int16(np.zeros_like(high), **KW),
        },
        image_sha1=sha,
    )
    engine = _resume(tmp_path, map_dir)
    assert engine._height_bands == {}  # noqa: SLF001


def _band_scan(points_xy, z: float) -> conv.LaserScan2D:
    pts = np.column_stack([points_xy, np.full(len(points_xy), z)])
    return conv.points_to_scan(
        pts, angle_min=-math.pi, angle_max=math.pi, num_bins=720,
        range_min=0.05, range_max=25.0,
    )  # fmt: skip


def test_a_map_resumed_collapsed_is_not_saved_as_height_grids(tmp_path):
    """Its lowest height grid holds the whole collapsed map."""
    map_dir, _out = _drawn_map(tmp_path)
    band_store.remove_bands(map_dir)
    engine = _resume(tmp_path, map_dir)

    wall = np.column_stack([np.full(40, 2.0), np.linspace(-1.0, 1.0, 40)])
    scans = {0: _band_scan(wall, 0.1), 4: _band_scan(wall, 1.1)}
    pose = conv.Pose2D(8.0, 8.0, 0.0)
    engine._paint_prepared([(scans[0], pose, 1.0, scans)])  # noqa: SLF001
    assert sorted(engine._height_bands) == [0, 4]  # noqa: SLF001
    assert engine._bands_clean is False  # noqa: SLF001

    out = engine.save_map(map_dir, repair=False)
    assert out["height_bands"] == "none"
    assert not (map_dir / band_store.BANDS_FILENAME).exists()


def test_a_localizing_save_carries_the_height_grids_to_the_new_image(tmp_path):
    map_dir, _out = _drawn_map(tmp_path)
    engine = _resume(tmp_path, map_dir, mode=MODE_LOCALIZING)
    engine.add_obstacles(5.0, 5.0, 0.3)
    out = engine.save_map(map_dir, repair=False)
    assert out["height_bands"] == "updated"

    sha = hashlib.sha1((map_dir / "map.pgm").read_bytes()).hexdigest()
    bands = band_store.load_bands(map_dir, image_sha1=sha, resolution=0.05)
    assert bands is not None and sorted(bands) == [0, 4]
    for grid in bands.values():
        r, c = grid.world_to_cell(5.0, 5.0)
        assert grid.log_odds[r, c] > 0.0

    resumed = _resume(tmp_path, map_dir)
    assert sorted(resumed._height_bands) == [0, 4]  # noqa: SLF001


def test_the_file_keeps_every_value_a_scan_or_clear_writes(tmp_path):
    lo = np.array(
        [[0.0, occ.L_OCC, occ.L_FREE, occ.L_MAX], [occ.L_MIN, occ.CLEARED_LOG_ODDS, 1.7, -0.8]],
        dtype=np.float32,
    )  # fmt: skip
    grids = {
        1: conv_grid(lo, 0.0, 0.0),
        3: conv_grid(-lo, 0.1, 0.0),  # a different origin is aligned on save
    }
    band_store.save_bands(tmp_path, grids, image_sha1="abc")
    back = band_store.load_bands(tmp_path, image_sha1="abc", resolution=0.05)
    assert back is not None and sorted(back) == [1, 3]
    assert back[1].origin_x == pytest.approx(0.0)
    assert back[1].log_odds.shape == (2, 6)
    np.testing.assert_allclose(back[1].log_odds[:, :4], lo, atol=0.002)
    assert back[1].log_odds[1, 1] == np.float32(occ.CLEARED_LOG_ODDS)
    np.testing.assert_allclose(back[3].log_odds[:, 2:], -lo, atol=0.002)

    assert band_store.load_bands(tmp_path, image_sha1="other", resolution=0.05) is None
    assert band_store.load_bands(tmp_path, image_sha1="abc", resolution=0.1) is None
    (tmp_path / band_store.BANDS_FILENAME).write_bytes(b"not a zip")
    assert band_store.load_bands(tmp_path, image_sha1="abc", resolution=0.05) is None


def conv_grid(lo, ox, oy):
    from src.slam_builtin.types import LogOddsGrid

    return LogOddsGrid(log_odds=lo.copy(), resolution=0.05, origin_x=ox, origin_y=oy)


def test_height_grids_travel_with_an_exported_map(tmp_path):
    map_dir, _out = _drawn_map(tmp_path)
    out = bundle.export_map(map_dir, tmp_path / "office.tar.gz")
    assert band_store.BANDS_FILENAME in out["files"]

    robot_b = MapStore(str(tmp_path / "b"))
    result = bundle.import_map(robot_b, tmp_path / "office.tar.gz", name="office")
    assert band_store.BANDS_FILENAME in result["files"]
    assert (robot_b.handle("office").root / band_store.BANDS_FILENAME).is_file()

    # Saved for another image: left out on export.
    band_store.save_bands(
        map_dir,
        {0: conv_grid(np.zeros((4, 4), np.float32), 0.0, 0.0)},
        image_sha1="another image",
    )
    out = bundle.export_map(map_dir, tmp_path / "office2.tar.gz")
    assert band_store.BANDS_FILENAME not in out["files"]
    assert any(band_store.BANDS_FILENAME in note for note in out["notes"])


def test_clearing_a_map_deletes_its_height_grids(tmp_path):
    store = MapStore(str(tmp_path))
    handle = store.create_map("office")
    band_store.save_bands(
        handle.root,
        {0: conv_grid(np.zeros((4, 4), np.float32), 0.0, 0.0)},
        image_sha1="x",
    )
    handle.clear_serialized_data()
    assert not (handle.root / band_store.BANDS_FILENAME).exists()


def _room_scan(pose: conv.Pose2D, half_m: float, seq: int, band: int):
    """A 720-beam scan of a square room centered on the origin, from ``pose``."""
    from src.slam_builtin.pose_graph import GraphScan

    angles = -math.pi + np.arange(720) * (2 * math.pi / 720)
    world = angles + pose.theta
    c, s = np.cos(world), np.sin(world)
    with np.errstate(divide="ignore"):
        tx = np.where(c > 0, (half_m - pose.x) / c, (-half_m - pose.x) / c)
        ty = np.where(s > 0, (half_m - pose.y) / s, (-half_m - pose.y) / s)
    ranges = np.minimum(np.abs(tx), np.abs(ty)).astype(np.float32)
    return GraphScan(
        seq=seq, rel=conv.Pose2D(0.0, 0.0, 0.0), ranges=ranges,
        angle_min=-math.pi, angle_increment=2 * math.pi / 720,
        range_min=0.05, range_max=25.0, band=band,
    )  # fmt: skip


def test_a_map_saved_without_height_grids_is_judged_by_its_keyframes(tmp_path):
    """Saved by 1.5.1 or earlier: keyframes at each height, no height grids."""
    from src.slam_builtin import graph_store, persistence
    from src.slam_builtin import pose_graph as pg

    # Walls at 1.1 m, a ring of desks 30 cm in front of them at 0.1 m.
    nodes = []
    seq = 0
    for x, y in ((0.0, 0.0), (0.4, 0.3), (-0.3, 0.4)):
        pose = conv.Pose2D(x, y, 0.0)
        scans = []
        for half, band in ((4.0, 4), (3.7, 0)):
            seq += 1
            scans.append(_room_scan(pose, half, seq, band))
        nodes.append(pg.GraphNode(pose=pose, travel_m=0.0, scans=scans, inserts=1))
    graph = pg.PoseGraph()
    graph.load(nodes, [], seq)
    image = pg.render_grid(graph.snapshot(), resolution=0.05)

    map_dir = tmp_path / "robot" / "office"
    sha = persistence.save_occupancy(map_dir, image)
    graph_store.save_graph(
        map_dir, nodes=nodes, edges=[], last_seq=seq, resolution=0.05,
        image_sha1=sha,
    )  # fmt: skip
    collapsed = map_health.assess_occupancy(
        occ.to_occupancy_int16(persistence.load_log_odds(map_dir)),
        resolution=0.05, origin_x=0.0, origin_y=0.0,
    )  # fmt: skip
    assert collapsed.ghost_frac >= map_health._DEGRADING_GHOST

    engine = _resume(tmp_path, map_dir)
    baseline = engine.refresh_map_health(force=True)["baseline"]
    assert baseline["rule"] == "per_height_keyframes"
    assert baseline["ghost_frac"] < map_health._WATCH_GHOST
    assert baseline["trusted"] is True
    assert engine.diagnostics()["paint"]["extend_only"] is False

    # A map torn at every height stays untrusted.
    torn = []
    seq = 0
    for x, y, off in (
        (0.0, 0.0, 0.0),
        (0.4, 0.3, 0.3),
        (-0.3, 0.4, 0.0),
        (0.2, -0.3, 0.3),
    ):
        pose = conv.Pose2D(x, y, 0.0)
        scans = []
        for band in (0, 4):
            seq += 1
            # Every other keyframe saw the room 30 cm off: a pose error.
            scans.append(_room_scan(conv.Pose2D(x - off, y - off, 0.0), 4.0, seq, band))
        torn.append(pg.GraphNode(pose=pose, travel_m=0.0, scans=scans, inserts=1))
    graph = pg.PoseGraph()
    graph.load(torn, [], seq)
    torn_dir = tmp_path / "robot" / "torn"
    sha = persistence.save_occupancy(
        torn_dir, pg.render_grid(graph.snapshot(), resolution=0.05)
    )
    graph_store.save_graph(
        torn_dir, nodes=torn, edges=[], last_seq=seq, resolution=0.05,
        image_sha1=sha,
    )  # fmt: skip
    engine = _resume(tmp_path, torn_dir)
    baseline = engine.refresh_map_health(force=True)["baseline"]
    assert baseline["rule"] == "per_height_keyframes"
    assert baseline["ghost_frac"] >= map_health._DEGRADING_GHOST
    assert baseline["trusted"] is False
