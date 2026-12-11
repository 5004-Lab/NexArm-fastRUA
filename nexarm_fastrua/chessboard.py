"""Measured chessboard pose in camera coordinates; never assumes a robot-base pose."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def object_points(columns, rows, square_m):
    if not 3 <= columns <= 30 or not 3 <= rows <= 30 or not .001 <= square_m <= .1:
        raise ValueError("Use inner-corner dimensions >=3 and measured square edge 1..100 mm")
    points = np.zeros((columns*rows, 3), np.float64)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square_m
    return points


def estimate_pose(corners, columns, rows, square_m, intrinsics, *, max_validation_px=1.5):
    points = object_points(columns, rows, square_m)
    pixels = np.asarray(corners, np.float64).reshape(-1, 2)
    if pixels.shape != (len(points), 2) or not np.isfinite(pixels).all():
        raise ValueError("Corner coordinates do not match the chessboard")
    k = intrinsics
    matrix = np.array([[k["fx"], 0, k["ppx"]], [0, k["fy"], k["ppy"]], [0, 0, 1]], float)
    distortion = np.asarray(k.get("coeffs", [0]*5), float)
    if np.any(distortion) and "brown_conrady" not in str(k.get("model", "")):
        raise ValueError("Unsupported distortion model for this PnP calibration")
    validation = np.arange(len(points)) % 4 == 0
    ok, rvec, tvec = cv2.solvePnP(points[~validation], pixels[~validation], matrix, distortion,
                                flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2, 0] <= 0:
        raise ValueError("Chessboard PnP failed or is behind the camera")
    projected, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    err = np.linalg.norm(projected.reshape(-1, 2)-pixels, axis=1)
    if max_validation_px is not None and err[validation].max() > max_validation_px:
        raise ValueError(f"Held-out chessboard reprojection error too large: {err[validation].max():.2f}px")
    rotation, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, tvec[:, 0]
    return {"T_camera_board": transform.tolist(), "fit_reprojection_rms_px": float(np.sqrt(np.mean(err[~validation]**2))),
            "validation_reprojection_max_px": float(err[validation].max()), "board_points_m": points.tolist(),
            "pixels": pixels.tolist(), "validation_indices": np.flatnonzero(validation).tolist()}


def board_corners(rgb, columns, rows):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (columns, rows), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not found:
        raise ValueError("未找到完整棋盘。请核对内角点数量，保持棋盘清晰且无遮挡。")
    # Consistent corner indexing for the unmarked board used at this station.
    if corners[0, 0].sum() > corners[-1, 0].sum():
        corners = corners[::-1].copy()
    return corners


def draw_board(rgb, corners, columns, rows):
    preview = rgb.copy()
    cv2.drawChessboardCorners(preview, (columns, rows), corners, True)
    pixels = np.rint(corners.reshape(-1, 2)).astype(int)
    for i, (x, y) in enumerate(pixels):
        cv2.putText(preview, str(i), (x+3, y-3), cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 0, 0), 1, cv2.LINE_AA)
    origin = tuple(pixels[0])
    cv2.arrowedLine(preview, origin, tuple(pixels[columns-1]), (255, 0, 0), 2)
    cv2.arrowedLine(preview, origin, tuple(pixels[(rows-1)*columns]), (0, 180, 0), 2)
    return Image.fromarray(preview)


def capture_board(frame, output, *, columns, rows, square_mm, save_failure=True, corners=None):
    if not frame.metadata.get("rgb_depth_registered"):
        raise ValueError("Chessboard pose requires rectified color intrinsics and registered native depth")
    output = Path(output)
    if corners is None and not save_failure:
        corners = board_corners(frame.rgb, columns, rows)
    output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(frame.rgb).save(output/"rgb.jpg")
    np.save(output/"depth_m.npy", frame.depth)
    (output/"camera_metadata.json").write_text(json.dumps(frame.metadata, indent=2), encoding="utf-8")
    if corners is None:
        corners = board_corners(frame.rgb, columns, rows)
    draw_board(frame.rgb, corners, columns, rows).save(output/"corners.jpg")
    result = estimate_pose(corners, columns, rows, square_mm/1000, frame.metadata["intrinsics"])
    result.update(serial=frame.metadata["serial"], resolution=[frame.rgb.shape[1], frame.rgb.shape[0]],
                  square_mm=square_mm, inner_corners=[columns, rows], frame="board_to_camera_optical",
                  robot_base_calibrated=False,
                  note="T_camera_board is not T_base_camera. Camera mounting and measured board-to-base geometry are still required.")
    camera_points, valid_ids = [], []
    k = frame.metadata["intrinsics"]
    for i, (u, v) in enumerate(result["pixels"]):
        x, y = int(round(u)), int(round(v))
        patch = frame.depth[max(0,y-2):y+3, max(0,x-2):x+3]
        valid = patch[np.isfinite(patch) & (patch > .02) & (patch < 2)]
        if len(valid) < 5 or np.ptp(valid) > .015:
            continue
        z = float(np.median(valid))
        camera_points.append([(u-k["ppx"])*z/k["fx"], (v-k["ppy"])*z/k["fy"], z])
        valid_ids.append(i)
    result.update(valid_depth_corner_ids=valid_ids, camera_depth_points_m=camera_points)
    (output/"board_pose.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
