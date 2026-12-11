"""Compute calibration reports from captured evidence only."""

import cv2
import numpy as np

from .chessboard import estimate_pose, object_points
from .handeye import solve_for_link, transform


MODES = {
    "wrist": {"min_samples": 12, "method": "OpenCV Park 手眼求解"},
    "external": {"min_samples": 12, "method": "OpenCV RGB 内参 + Park 眼在手外"},
    "rgbd": {"min_samples": 3, "method": "D405 工厂 RGB-D 几何验证"},
}


def metric(label, value, unit, threshold, *, minimum=False):
    value = float(value)
    return {"label": label, "value": value, "unit": unit, "threshold": threshold,
            "rule": "≥" if minimum else "≤", "passed": value >= threshold if minimum else value <= threshold}


def wrist_report(records, limit):
    mount = "firmware_tcp"
    fit = solve_for_link(records, mount, limit, strict=False)
    return {
        "checks": [metric("拟合棋盘角点 RMS", fit["fit_rms_mm"], "mm", limit),
                   metric("留出姿态最大角点误差", fit["validation_max_mm"], "mm", limit),
                   metric("留出姿态最大旋转误差", fit["validation_rotation_max_deg"], "°", 2)],
        "calibration": fit,
        "samples": fit["pose_errors"],
        "steps": ["对各帧 D405 棋盘角点做 PnP，采用同期六轴反馈计算工具位姿。",
                  f"用 {fit['fit_poses']} 组姿态求相机到腕部的变换，保留 {fit['validation_poses']} 组姿态独立验证。",
                  "将留出姿态的棋盘角点转换至基座，和拟合得到的固定棋盘位置比较。"],
    }


def external_report(records, limit):
    first = records[0]
    columns, rows = first["inner_corners"]
    points = object_points(columns, rows, first["square_mm"]/1000).astype(np.float32)
    train = [record for i, record in enumerate(records) if i % 4 != 3]
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        [points] * len(train), [np.asarray(r["pixels"], np.float32) for r in train],
        tuple(first["resolution"]), None, None,
    )
    if not np.isfinite(matrix).all() or not np.isfinite(distortion).all() or min(matrix[0,0], matrix[1,1]) <= 0:
        raise ValueError("外部相机内参求解失败。请采集包含倾斜、远近变化并覆盖画面各处的棋盘。")
    intrinsics = {"fx": float(matrix[0,0]), "fy": float(matrix[1,1]),
                  "ppx": float(matrix[0,2]), "ppy": float(matrix[1,2]),
                  "coeffs": distortion.ravel().tolist(), "model": "brown_conrady"}
    adapted = []
    for record in records:
        board = estimate_pose(record["pixels"], columns, rows, first["square_mm"]/1000,
                              intrinsics, max_validation_px=None)
        # T_tool_board = inv(T_base_tool) @ T_base_camera @ T_camera_board.
        # Invert the robot input to reuse the same AX=XB solver with a fixed camera.
        inverse_mount = np.linalg.inv(transform(record["T_base_mounts"]["firmware_tcp"]))
        adapted.append({**record, **board, "T_base_mounts": {"inverse_mount": inverse_mount.tolist()}})
    fit = solve_for_link(adapted, "inverse_mount", limit, strict=False)
    errors = [{**error, "reprojection_max_px": record["validation_reprojection_max_px"]}
              for error, record in zip(fit["pose_errors"], adapted)]
    image_max = max(error["reprojection_max_px"] for error in errors if error["validation"])
    checks = [metric("内参拟合重投影 RMS", rms, "px", 1.5),
              metric("留出姿态最大重投影误差", image_max, "px", 1.5),
              metric("拟合棋盘角点 RMS", fit["fit_rms_mm"], "mm", limit),
              metric("留出姿态最大角点误差", fit["validation_max_mm"], "mm", limit),
              metric("留出姿态最大旋转误差", fit["validation_rotation_max_deg"], "°", 2)]
    return {
        "checks": checks, "samples": errors,
        "calibration": {"frame": "camera_optical_to_nexarm_base", "mount": "fixed", "units": "m",
                        "source": first["serial"], "resolution": first["resolution"], "intrinsics": intrinsics,
                        "T_base_camera": fit["T_mount_camera"], "T_tool_board_reference": fit["T_base_board_reference"],
                        "kinematics_sha256": first["kinematics_sha256"], "fit_poses": fit["fit_poses"],
                        "validation_poses": fit["validation_poses"], "rotation_excitation_rad": fit["rotation_excitation_rad"],
                        "verified": all(check["passed"] for check in checks)},
        "steps": [f"用 {len(train)} 组姿态拟合固定 RGB 相机内参及畸变，隔离其余姿态。",
                  "用棋盘 PnP 和机器人基座到工具位姿求解固定相机到基座外参。",
                  "在留出姿态中比较重投影误差，以及棋盘角点在工具坐标系中的一致性。"],
    }


def depth_observation(record):
    pose = transform(record["T_camera_board"])
    points = np.asarray(record["board_points_m"])
    indices = record["valid_depth_corner_ids"]
    predicted = points @ pose[:3,:3].T + pose[:3,3]
    residuals = (np.asarray(record["camera_depth_points_m"]).reshape(-1, 3) - predicted[indices]) * 1000
    return {"distance_mm": float(np.median(predicted[:,2])*1000),
            "valid_percent": 100*len(indices)/len(points), "valid_corners": len(indices),
            "z_residuals_mm": residuals[:,2].tolist(),
            "xyz_errors_mm": np.linalg.norm(residuals, axis=1).tolist()}


def rgbd_report(records, limit):
    observations = [depth_observation(r) for r in records]
    distances = [r["distance_mm"] for r in observations]
    errors = [error for r in observations for error in r["xyz_errors_mm"]]
    z_errors = [error for r in observations for error in r["z_residuals_mm"]]
    checks = [metric("采样距离跨度", np.ptp(distances), "mm", 50, minimum=True),
              metric("单帧最少有效深度角点比例", min(r["valid_percent"] for r in observations), "%", 60, minimum=True)]
    if errors:
        checks.extend([metric("三维角点误差 P95", np.percentile(errors, 95), "mm", limit),
                       metric("轴向深度偏差绝对值", abs(np.median(z_errors)), "mm", limit)])
    return {
        "checks": checks, "samples": observations,
        "calibration": {"serial": records[0]["serial"], "geometry_sha256": records[0]["geometry_sha256"],
                        "resolution": records[0]["resolution"], "intrinsics": records[0]["intrinsics"],
                        "mount": "factory_rgbd", "verified": all(check["passed"] for check in checks)},
        "steps": ["使用本机 D405 的工厂几何将原始深度对齐到校正后的 RGB。",
                  "用 RGB 棋盘角点和实测格长计算三维参考点，从同帧原始深度独立反投影。",
                  "汇总近、中、远位置的有效深度比例、三维误差 P95 与轴向偏差。"],
    }


def solve(mode, records, limit):
    minimum = MODES[mode]["min_samples"]
    if len(records) < minimum:
        raise ValueError(f"至少需要 {minimum} 组有效样本，目前只有 {len(records)} 组。")
    identity = ("serial", "resolution", "kinematics_sha256", "geometry_sha256", "inner_corners", "square_mm")
    if any(any(r.get(key) != records[0].get(key) for key in identity) for r in records[1:]):
        raise ValueError("采集中相机、分辨率、工厂几何、机器人模型或棋盘参数发生变化，请新建会话。")
    result = {"wrist": wrist_report, "external": external_report, "rgbd": rgbd_report}[mode](records, limit)
    result["passed"] = all(check["passed"] for check in result["checks"])
    result["method"] = MODES[mode]["method"]
    for report, capture in zip(result["samples"], records):
        report["id"] = capture["id"]
    return result
