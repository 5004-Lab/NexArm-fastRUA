"""Eye-in-hand calibration: B_T_board = B_T_mount @ mount_T_camera @ camera_T_board."""
from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np

from .chessboard import capture_board


def transform(value):
    t = np.asarray(value, float)
    if t.shape != (4,4) or not np.isfinite(t).all() or not np.allclose(t[3], [0,0,0,1]):
        raise ValueError("Invalid hand-eye transform")
    if not np.allclose(t[:3,:3].T@t[:3,:3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(t[:3,:3]), 1, atol=1e-5):
        raise ValueError("Hand-eye rotation is not rigid/right-handed")
    return t


def rotation_deg(a, b):
    cosine = (np.trace(a[:3,:3].T@b[:3,:3])-1)/2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def mean_pose(poses):
    result = np.eye(4)
    u, _, vt = np.linalg.svd(np.mean([p[:3,:3] for p in poses], axis=0))
    rotation = u@vt
    if np.linalg.det(rotation) < 0:
        u[:,-1] *= -1
        rotation = u@vt
    result[:3,:3], result[:3,3] = rotation, np.mean([p[:3,3] for p in poses], axis=0)
    return result


def refine_training_poses(robot,camera,points,train,x,reference):
    """Refine only hand-eye and fixed-board transforms; no robot/board-scale fitting."""
    from scipy.optimize import least_squares
    def pack(t):return np.r_[cv2.Rodrigues(t[:3,:3])[0][:,0],t[:3,3]]
    def unpack(v):
        t=np.eye(4);t[:3,:3]=cv2.Rodrigues(v[:3])[0];t[:3,3]=v[3:6];return t
    def error(v):
        eye,board=unpack(v[:6]),unpack(v[6:])
        ideal=points@board[:3,:3].T+board[:3,3]
        errors=[]
        for i in train:
            p=robot[i]@eye@camera[i]
            errors.extend((1000*(points@p[:3,:3].T+p[:3,3]-ideal)).ravel())
        return np.asarray(errors)
    fit=least_squares(error,np.r_[pack(x),pack(reference)],loss="soft_l1",f_scale=3,max_nfev=200)
    singular=np.linalg.svd(fit.jac,compute_uv=False)
    condition=float(singular[0]/singular[-1])
    if not fit.success or not np.isfinite(condition) or condition>1e5:
        raise ValueError("Hand-eye training refinement is ill-conditioned; collect more diverse rotations")
    return unpack(fit.x[:6]),unpack(fit.x[6:]),condition


def solve_for_link(records, link, max_error_mm=5, *, strict=True):
    if len(records) < 12:
        raise ValueError("Collect at least 12 distinct stationary poses; recommend 16-20")
    identities = {(r["serial"], tuple(r["resolution"]), r["square_mm"], tuple(r["inner_corners"]), r["kinematics_sha256"],r.get("geometry_sha256")) for r in records}
    if len(identities) != 1:
        raise ValueError("Camera, board or robot kinematic model changed between samples")
    robot = [transform(r["T_base_mounts"][link]) for r in records]
    camera = [transform(r["T_camera_board"]) for r in records]
    heldout = np.arange(len(records)) % 4 == 3
    train = np.flatnonzero(~heldout)
    relative = np.array([cv2.Rodrigues(robot[0][:3,:3].T@robot[i][:3,:3])[0][:,0] for i in train])
    excitation = np.linalg.svd(relative-relative.mean(0), compute_uv=False)/np.sqrt(len(relative))
    if excitation[1] < .05:
        raise ValueError("Insufficient independent rotations: vary pitch and another rotation axis")
    r, t = cv2.calibrateHandEye([robot[i][:3,:3] for i in train], [robot[i][:3,3] for i in train],
                               [camera[i][:3,:3] for i in train], [camera[i][:3,3] for i in train],
                               method=cv2.CALIB_HAND_EYE_PARK)
    x = np.eye(4)
    x[:3,:3], x[:3,3] = r, np.asarray(t).reshape(3)
    transform(x)
    boards = [g@x@c for g,c in zip(robot,camera)]
    reference = mean_pose([boards[i] for i in train])
    points = np.asarray(records[0]["board_points_m"], float)
    initial_ideal=points@reference[:3,:3].T+reference[:3,3]
    initial=np.array([1000*np.linalg.norm(points@boards[i][:3,:3].T+boards[i][:3,3]-initial_ideal,axis=1) for i in train])
    refined=False;condition=None
    if np.sqrt(np.mean(initial**2))>.5:
        x,reference,condition=refine_training_poses(robot,camera,points,train,x,reference)
        boards=[g@x@c for g,c in zip(robot,camera)]
        refined=True
    ideal = points@reference[:3,:3].T + reference[:3,3]
    errors = np.array([1000*np.linalg.norm(points@p[:3,:3].T+p[:3,3]-ideal,axis=1) for p in boards])
    fit_rms = float(np.sqrt(np.mean(errors[~heldout]**2)))
    validation_max = float(errors[heldout].max())
    rotation_max = max(rotation_deg(reference, boards[i]) for i in np.flatnonzero(heldout))
    verified = fit_rms <= max_error_mm and validation_max <= max_error_mm and rotation_max <= 2
    if strict and not verified:
        raise ValueError(f"Hand-eye validation failed for {link}: fit {fit_rms:.2f}mm, validation {validation_max:.2f}mm, rotation {rotation_max:.2f}deg; board must stay fixed")
    first = records[0]
    return {"frame":"camera_optical_to_nexarm_mount", "mount":"wrist", "mount_link":link,
            "units":"m", "serial":first["serial"], "resolution":first["resolution"],
            "kinematics_sha256":first["kinematics_sha256"], "T_mount_camera":x.tolist(),
            "geometry_sha256":first.get("geometry_sha256"),
            "T_base_board_reference":reference.tolist(), "verified":verified,
            "fit_rms_mm":fit_rms, "validation_max_mm":validation_max,
            "validation_rotation_max_deg":rotation_max, "fit_poses":int((~heldout).sum()),
            "validation_poses":int(heldout.sum()), "square_mm":first["square_mm"],
            "inner_corners":first["inner_corners"], "rotation_excitation_rad":excitation.tolist(),
            "pose_errors":[{"validation":bool(heldout[i]), "rms_mm":float(np.sqrt(np.mean(error**2))),
                            "max_mm":float(error.max()), "rotation_deg":rotation_deg(reference, boards[i])}
                           for i,error in enumerate(errors)],
            "method":"OpenCV CALIB_HAND_EYE_PARK; independent held-out board point consistency",
            "training_only_se3_refinement":refined,"refinement_jacobian_condition":condition,
            "scope":"Kinematics/PnP consistency; still requires independent physical TCP/target checks"}


def solve_handeye(records, link="auto", max_error_mm=5):
    if link != "auto":
        return solve_for_link(records, link, max_error_mm)
    candidates, errors = [], []
    available=set(records[0]["T_base_mounts"]) if records else set()
    for candidate in ("link4", "gripper_link","firmware_tcp"):
        if candidate not in available:continue
        try:
            candidates.append(solve_for_link(records, candidate, max_error_mm))
        except ValueError as exc:
            errors.append(str(exc))
    if not candidates:
        raise ValueError("; ".join(errors))
    candidates.sort(key=lambda c:c["validation_max_mm"])
    if len(candidates)>1 and candidates[1]["validation_max_mm"]-candidates[0]["validation_max_mm"] < 1:
        raise ValueError("Camera mounting link is ambiguous: include wrist J5 rotation or select the physically verified mount link")
    return candidates[0]


def collect(cameras, output, *, columns, rows, square_mm, count=16, seconds=600, resume=False):
    if cameras.config.get("camera_mount") != "wrist":
        raise ValueError("Set camera_mount=wrist and console_source before collecting hand-eye poses")
    if not 12 <= count <= 40:
        raise ValueError("Choose 12..40 poses")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    records = json.loads((output/"samples.json").read_text()) if resume and (output/"samples.json").exists() else []
    if records and (records[0]["square_mm"]!=square_mm or records[0]["inner_corners"]!=[columns,rows]):
        raise ValueError("Resumed collection must use the same physical chessboard")
    attempt=max([int(p.name.rsplit('-',1)[1]) for p in output.glob('sample-*-attempt-*')]+[0])
    deadline=time.monotonic()+seconds
    print("Read-only collection: keep board fixed; change robot pose using the inspected console, then wait for a saved sample.", flush=True)
    while len(records) < count and time.monotonic() < deadline:
        attempt += 1
        try:
            frame = cameras.capture("head", refresh=True)
            poses = frame.metadata["T_base_mounts"]
            if records:
                key="firmware_tcp" if "firmware_tcp" in poses else "gripper_link"
                position = transform(poses[key])
                if any(np.linalg.norm(position[:3,3]-transform(r["T_base_mounts"][key])[:3,3]) < .01
                       and rotation_deg(position, transform(r["T_base_mounts"][key])) < 5 for r in records):
                    time.sleep(1)
                    continue
            record = capture_board(frame, output/f"sample-{len(records):03d}-attempt-{attempt:04d}",
                                   columns=columns, rows=rows, square_mm=square_mm, save_failure=False)
            record.update(T_base_mounts=poses, kinematics_sha256=frame.metadata["kinematics_sha256"],
                          geometry_sha256=frame.metadata["geometry_sha256"],
                          feedback=frame.metadata["robot_feedback"], stamp=frame.stamp)
            records.append(record)
            (output/"samples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
            print(json.dumps({"saved":len(records),"required":count,"stamp":frame.stamp,
                              "heldout_reprojection_max_px":record["validation_reprojection_max_px"]}),flush=True)
        except (RuntimeError, ValueError) as exc:
            # Failures are observations, not permission to generate substitute poses.
            print(f"Waiting: {exc}", flush=True)
        time.sleep(1)
    if len(records) < count:
        raise RuntimeError(f"Collection ended with {len(records)}/{count} valid distinct poses; samples are preserved")
    return records
