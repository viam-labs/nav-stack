"""OpenLORIS-Scene in the LILocBench harness: layout helpers and challenge start times."""

from __future__ import annotations

import math

import numpy as np

from tools.fetch_openloris import (
    BODY_FROM_OPTICAL,
    _matrix_quat,
    _quat_matrix,
    _tf_entry,
)
from tools.vision_eval.challenge import START_TIMES, start_times
from tools.vision_eval.lilocbench import _transform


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
