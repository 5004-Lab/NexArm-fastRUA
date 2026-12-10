import cv2
import numpy as np
import pytest

from nexarm_fastrua.chessboard import estimate_pose, object_points


def test_checkerboard_camera_pose_and_heldout_reprojection():
    points = object_points(9, 6, .02)
    k = {"fx": 400, "fy": 405, "ppx": 320, "ppy": 240, "coeffs": [0]*5}
    matrix = np.array([[400, 0, 320], [0, 405, 240], [0, 0, 1]], float)
    rvec, tvec = np.array([.1, -.15, .03]), np.array([-.08, -.04, .4])
    pixels, _ = cv2.projectPoints(points, rvec, tvec, matrix, None)
    result = estimate_pose(pixels, 9, 6, .02, k)
    assert result["validation_reprojection_max_px"] < 1e-4
    assert np.allclose(np.asarray(result["T_camera_board"])[:3, 3], tvec, atol=1e-6)
    pixels[0] += 5
    with pytest.raises(ValueError, match="reprojection"):
        estimate_pose(pixels, 9, 6, .02, k)


def test_checkerboard_uses_inner_corner_counts_and_metric_square_edge():
    with pytest.raises(ValueError):
        object_points(2, 6, .02)
    with pytest.raises(ValueError):
        object_points(9, 6, 20)
    assert object_points(9, 6, .02)[-1].tolist() == pytest.approx([.16, .1, 0])
