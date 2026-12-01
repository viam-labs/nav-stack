"""OpenLORIS-Scene in the LILocBench harness: layout helpers and challenge start times."""

from __future__ import annotations

import math

import numpy as np

from src.geom import conversions as conv
from tools.fetch_openloris import (
    BODY_FROM_OPTICAL,
    _matrix_quat,
    _quat_matrix,
    _tf_entry,
    measure_scan_shift,
)
from tools.vision_eval.challenge import START_TIMES, start_times
from tools.vision_eval.lilocbench import _transform

from .test_fine_fit import FURNITURE, ROOM, _occupancy, _scan


def _turning(t: float) -> conv.Pose2D:
    """A robot turning on the spot at 30 deg/s, then 10 deg/s, near the room's middle."""
    yaw = math.radians(30.0) * min(t, 4.0) + math.radians(10.0) * max(0.0, t - 4.0)
    return conv.Pose2D(0.3 + 0.02 * t, -0.4, conv.normalize_angle(yaw))


def test_a_scan_stamped_early_is_measured_against_the_map():
    occ = _occupancy(ROOM, FURNITURE)
    stamps = np.arange(1.0, 7.0, 0.1)
    # Each scan was taken half a second after its stamp says.
    late = [(float(t), _scan(_turning(t + 0.5), ROOM, FURNITURE)) for t in stamps]
    shift, judged = measure_scan_shift(occ, late, _turning)
    assert judged >= 10
    assert shift is not None and abs(shift - 0.5) <= 0.025
    on_time = [(float(t), _scan(_turning(t), ROOM, FURNITURE)) for t in stamps]
    shift, _judged = measure_scan_shift(occ, on_time, _turning)
    assert shift is not None and abs(shift) <= 0.025
    # Driving straight shows nothing: no shift is claimed.
    straight = [
        (float(t), _scan(conv.Pose2D(0.1 * t, 0.0, 0.0), ROOM, FURNITURE))
        for t in stamps
    ]
    shift, _judged = measure_scan_shift(
        occ, straight, lambda t: conv.Pose2D(0.1 * t, 0.0, 0.0)
    )
    assert shift is None


def test_a_transform_written_for_the_harness_reads_back_the_same():
    yaw = math.radians(30.0)
    mat = np.eye(4)
    mat[:3, :3] = [
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw), math.cos(yaw), 0],
        [0, 0, 1],
    ]
    mat[:3, 3] = (0.144, -0.096, 0.998)
    back = _transform(_tf_entry("base_link", "scan_front_link", mat))
    assert np.allclose(back, mat, atol=1e-9)
    assert np.allclose(_quat_matrix(_matrix_quat(mat[:3, :3])), mat[:3, :3], atol=1e-9)


def test_a_camera_optical_frame_looks_along_the_body_x_axis():
    # The optical z axis (forward) is the body's x; optical x (right) is -y.
    assert np.allclose(BODY_FROM_OPTICAL[:3, 2], [1.0, 0.0, 0.0])
    assert np.allclose(BODY_FROM_OPTICAL[:3, 0], [0.0, -1.0, 0.0])


def test_challenge_start_times_come_from_the_dataset_when_not_lilocbench(tmp_path):
    (tmp_path / "office1-5").mkdir()
    (tmp_path / "office1-5" / "challenge_starts.yaml").write_text(
        "starts_s: [0.0, 15.0, 30.0]\n"
    )
    assert start_times(tmp_path, "office1-5") == (0.0, 15.0, 30.0)
    assert start_times(tmp_path, "static_0") == START_TIMES["static_0"]
    assert start_times(tmp_path, "nowhere") == ()
