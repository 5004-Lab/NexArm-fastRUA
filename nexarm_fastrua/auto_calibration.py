"""Choose calibration views from measured robot poses and a stationary board."""
from itertools import combinations, product
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .cameras import Cameras
from .chessboard import board_corners, estimate_pose
from .handeye import rotation_deg, transform
from .native_kinematics import forward


MIN_MARGIN_PX = 12
STEP_DEG = 6
MAX_STEPS = 44


class BoardView:
    def __init__(self, metadata, size, columns, rows, square_m):
        self.width, self.height = size
        k = metadata["intrinsics"]
        self.matrix = np.array([[k["fx"], 0, k["ppx"]], [0, k["fy"], k["ppy"]], [0, 0, 1]], float)
        self.distortion = np.asarray(k.get("coeffs", [0] * 5), float)
        self.outline = square_m * np.array([[-1, -1, 0], [columns, -1, 0], [columns, rows, 0], [-1, rows, 0]], float)
        self.center = self.outline.mean(axis=0)
        squares = np.array(list(product(range(-1, columns), range(-1, rows))), int)
        self.centers = square_m * np.column_stack((squares + .5, np.zeros(len(squares))))
        self.parity = squares.sum(axis=1) % 2
        self.square_m = square_m

    def project(self, pose, points):
        optical = points @ pose[:3, :3].T + pose[:3, 3]
        if np.min(optical[:, 2]) <= .04:
            return None, optical
        projected, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), self.matrix, self.distortion)
        return projected.reshape(-1, 2), optical

    def measure(self, pose):
        pixels, _ = self.project(pose, self.outline)
        if pixels is None:
            return -1e6, 0., 0.
        x, y = pixels.T
        margin = min(x.min(), self.width - 1 - x.max(), y.min(), self.height - 1 - y.max())
        edge = np.linalg.norm(pixels - np.roll(pixels, 1, axis=0), axis=1).min()
        depth = float((pose[:3, :3] @ self.center + pose[:3, 3])[2])
        return float(margin), float(edge), depth

    def checker_support(self, frame, gray, pose, offset=(0, 0)):
        pixels, optical = self.project(pose, self.centers)
        if pixels is None:
            return 0
        xy = np.rint(pixels + offset).astype(int)
        keep = np.all((xy >= 3) & (xy < [self.width - 3, self.height - 3]), axis=1)
        u, v = xy[keep].T
        parity = self.parity[keep]
        if min(np.count_nonzero(parity == 0), np.count_nonzero(parity == 1)) < 4:
            return 0
        depth = frame.depth[v, u]
        depth_match = np.isfinite(depth) & (np.abs(depth - optical[keep, 2]) < .025)
        if np.count_nonzero(depth_match) < max(8, len(depth) * .55):
            return 0
        colors = gray[v[depth_match], u[depth_match]].astype(float)
        dark, light = (colors[parity[depth_match] == side] for side in (0, 1))
        if min(len(dark), len(light)) < 3:
            return 0
        if np.median(dark) > np.median(light):
            light, dark = dark, light
        contrast = np.quantile(light, .2) - np.quantile(dark, .8)
        return int(len(colors)) if contrast > 35 else 0

    def matches_partial(self, frame, pose):
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        return any(self.checker_support(frame, gray, pose, offset) >= 8
                   for offset in product((0, -4, 4, -8, 8), repeat=2))

    def partial_poses(self, frame):
        """Recover the board plane from visible squares and keep plausible board extents."""
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        binary = cv2.erode(binary, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        square = self.square_m * np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        ranked = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            if not 140 < cv2.contourArea(contour) < .07 * self.width * self.height:
                continue
            polygon = cv2.approxPolyDP(contour, .035 * cv2.arcLength(contour, True), True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            quad = polygon.reshape(4, 2).astype(np.float32)
            lengths = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
            if lengths.min() < 10 or lengths.max() > 2.3 * lengths.min():
                continue
            u, v = np.rint(quad.mean(axis=0)).astype(int)
            distance = float(frame.depth[v, u])
            if not .08 < distance < .8 or np.any(quad < 5) or np.any(quad >= [self.width - 5, self.height - 5]):
                continue
            cv2.cornerSubPix(gray, quad, (4, 4), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .01))
            if cv2.contourArea(quad, oriented=True) < 0:
                quad = quad[::-1].copy()
            for turn in range(4):
                ok, rvec, tvec = cv2.solvePnP(square, np.roll(quad, turn, axis=0).astype(float),
                                             self.matrix, self.distortion, flags=cv2.SOLVEPNP_IPPE)
                if not ok:
                    continue
                plane = np.eye(4)
                plane[:3, :3] = cv2.Rodrigues(rvec)[0]
                plane[:3, 3] = tvec.ravel()
                if abs((plane[:3, :3] @ square.mean(axis=0) + plane[:3, 3])[2] - distance) > .020:
                    continue
                for center in self.centers:
                    pose = plane.copy()
                    pose[:3, 3] -= pose[:3, :3] @ (center - square.mean(axis=0))
                    score = self.checker_support(frame, gray, pose)
                    if score >= 10:
                        ranked.append((score, pose))
        poses = []
        for score, pose in sorted(ranked, key=lambda x: x[0], reverse=True):
            if score < ranked[0][0] - 2:
                break
            center = pose[:3, :3] @ self.center + pose[:3, 3]
            if any(np.linalg.norm(center - p[:3, :3] @ self.center - p[:3, 3]) < .023 for p in poses):
                continue
            poses.append(pose)
        return poses


def record_pose(record):
    return transform(record["T_base_mounts"]["firmware_tcp"])


def excitation(poses):
    if len(poses) < 3:
        return 0.
    relative = np.array([cv2.Rodrigues(poses[0][:3, :3].T @ pose[:3, :3])[0].ravel() for pose in poses])
    return float(np.linalg.svd(relative - relative.mean(axis=0), compute_uv=False)[1] / np.sqrt(len(poses)))


class AutomaticCalibration:
    def __init__(self, console, config, session, cancel, command_lock, publish, samples, capture, calculate):
        self.console, self.config, self.session = console, config, session
        self.cancel, self.command_lock, self.publish = cancel, command_lock, publish
        self.samples, self.capture, self.calculate = samples, capture, calculate
        self.native = console.native
        self.cameras = Cameras(console, config)
        self.columns, self.rows, self.square = (session["columns"], session["rows"], session["square_mm"] / 1000)
        self.wrist = session["mode"] == "wrist"
        self.target = 16 if self.wrist else 4
        self.minimum = session["min_samples"]
        self.visited = []

    def stopped(self):
        if self.cancel.is_set():
            raise RuntimeError("自动标定已停止。")

    def observe(self, *, base_reference=None):
        self.stopped()
        frame = self.cameras.capture("head", not_before=time.monotonic())
        self.stopped()
        metadata = frame.metadata
        if not metadata.get("rgb_depth_registered") or "firmware_tcp" not in metadata.get("T_base_mounts", {}):
            raise ValueError("自动标定需要腕部 D405、原生深度和同步的六轴反馈。")
        tool = record_pose(metadata)
        try:
            corners = board_corners(frame.rgb, self.columns, self.rows)
        except ValueError:
            return frame, tool, None, None
        pose = transform(estimate_pose(corners, self.columns, self.rows, self.square, metadata["intrinsics"])["T_camera_board"])
        corners, pose = self.order_corners(tool, corners, pose, base_reference)
        return frame, tool, corners, pose

    def order_corners(self, tool, corners, pose, base_reference):
        if base_reference is None or pose is None:
            return corners, pose
        reference = np.linalg.inv(tool @ self.mount_camera) @ base_reference
        # An unmarked board permits a 180-degree index reversal.
        alternate = np.diag([-1., -1., 1., 1.])
        alternate[:2, 3] = self.square * np.array([self.columns - 1, self.rows - 1])
        if rotation_deg(reference, pose @ alternate) < rotation_deg(reference, pose):
            return corners[::-1].copy(), pose @ alternate
        return corners, pose

    def seed(self, frame):
        path = self.config.get("calibration")
        if not path:
            raise ValueError("缺少腕部相机安装参考，无法预测自动调姿后的棋盘位置。")
        calibration = json.loads(Path(path).read_text(encoding="utf-8"))
        if (calibration.get("frame"), calibration.get("mount_link"), calibration.get("units")) != (
                "camera_optical_to_nexarm_mount", "firmware_tcp", "m"):
            raise ValueError("相机安装参考与当前腕部模型不一致。")
        if (calibration.get("serial") != frame.metadata["serial"]
                or calibration.get("resolution") != list(frame.rgb.shape[:2][::-1])
                or calibration.get("kinematics_sha256") != frame.metadata["kinematics_sha256"]
                or calibration.get("geometry_sha256") != frame.metadata.get("geometry_sha256")):
            raise ValueError("D405 或六轴几何已更换，需要更新腕部相机安装参考。")
        return transform(calibration.get("T_mount_camera"))

    def geometry(self, start, target, base_board, view):
        margins = []
        start_tool = None
        for fraction in (0., .25, .5, .75, 1.):
            pulses = start + fraction * (target - start)
            angles = (pulses * self.native.slope + self.native.intercept) / 10
            tool = forward(angles, self.native.parameters)
            if tool[2, 3] < self.config["table_z_m"] + self.config.get("minimum_tcp_clearance_m", .01):
                return None
            if start_tool is None:
                start_tool = tool
            if np.linalg.norm(tool[:3, 3] - start_tool[:3, 3]) > .045:
                return None
            camera = np.linalg.inv(tool @ self.mount_camera) @ base_board
            margin, edge, depth = view.measure(camera)
            if edge < 60:
                return None
            margins.append(margin)
        return tool, margins, depth

    def candidates(self, state):
        start = np.asarray(state["feedback"], int)[:, 0]
        current = self.native.angles(state)
        for step in (3, STEP_DEG):
            for joint in range(5):
                for direction in (-1, 1):
                    q = current.copy()
                    q[joint] += direction * step
                    goal = self.native.pulses(q)
                    goal[np.arange(6) != joint] = start[np.arange(6) != joint]
                    yield goal
        for (j, k), (a, b) in product(combinations(range(5), 2), product((-1, 1), repeat=2)):
            q = current.copy()
            q[j] += STEP_DEG * a
            q[k] += STEP_DEG * b
            goal = self.native.pulses(q)
            unchanged = ~np.isin(np.arange(6), [j, k])
            goal[unchanged] = start[unchanged]
            yield goal

    def plan(self, state, base_boards, view, records, *, recovering=False):
        self.console.check_joint_readiness(state)
        model = self.console.vendor_model
        start = np.asarray(state["feedback"], int)[:, 0]
        bounds = np.asarray(model.joint_limits(start))
        poses = [record_pose(record) for record in records] if self.wrist else []
        training = [pose for i, pose in enumerate(poses) if i % 4 != 3]
        distances = [record["depth_summary"]["distance_mm"] / 1000 for record in records] if not self.wrist else []
        ranked = []
        for goal in self.candidates(state):
            if np.any((goal < bounds[:, 0]) | (goal > bounds[:, 1])) or np.array_equal(start, goal):
                continue
            if any(np.max(np.abs(goal - used)) < 14 for used in self.visited):
                continue
            paths = [self.geometry(start, goal, board, view) for board in base_boards]
            if any(path is None for path in paths):
                continue
            pose, margins, depth = paths[0]
            if recovering:
                margins_by_board = [p[1] for p in paths]
                if any(m[-1] < m[0] + 4 or min(np.diff(m)) < -1 for m in margins_by_board):
                    continue
                final_margin = min(m[-1] for m in margins_by_board)
                score = final_margin
            else:
                if min(margins) < min(MIN_MARGIN_PX, margins[0]) - .5 or margins[-1] < 8:
                    continue
                if self.wrist:
                    novelty = min((max(np.linalg.norm(p[:3, 3] - pose[:3, 3]) / .01,
                                       np.linalg.norm(p[:3, :3] - pose[:3, :3]) / .123) for p in poses), default=1.)
                    score = min(3., novelty) + 14 * excitation([*training, pose])
                else:
                    novelty = min((abs(depth - d) for d in distances), default=.03)
                    span = np.ptp([*distances, depth])
                    score = min(novelty, .030) * 70 + min(span, .090) * 25
                final_margin = margins[-1]
                score += min(final_margin, 60) / 300
            ranked.append((score, goal, final_margin))
        for _, goal, margin in sorted(ranked, key=lambda row: row[0], reverse=True):
            try:
                angles = self.console.check_joint_command(state, goal)
            except RuntimeError as exc:
                if isinstance(exc.__cause__, ValueError):
                    continue
                raise
            angles = [angle if goal[i] != start[i] else None for i, angle in enumerate(angles)]
            return goal, angles, margin
        return None

    def move(self, goal, angles, observed):
        with self.command_lock:
            self.stopped()
            state = self.console.state()
            if np.max(np.abs(np.asarray(state["feedback"])[:, 0] - observed)) > 3:
                raise RuntimeError("取景后关节位置发生变化，本次动作未下发。")
            self.console.check_joint_command(state, goal)
            self.console._claim_control()
            self.console.post("move-joints", {"angles": angles})
        result = self.console.wait_motion(timeout=8)
        self.visited.append(goal)
        return result

    def valid_records(self):
        return [record for record in self.samples() if not record["error"] and not record["excluded"]]

    def distinct(self, tool, depth, records):
        if not self.wrist:
            return all(abs(r["depth_summary"]["distance_mm"] - depth * 1000) >= 13 for r in records)
        for record in records:
            previous = record_pose(record)
            if np.linalg.norm(previous[:3, 3] - tool[:3, 3]) < .01 and rotation_deg(previous, tool) < 5:
                return False
        return True

    def run(self):
        if self.native is None or self.console.vendor_model is None or self.config.get("camera_mount") != "wrist":
            raise ValueError("自动标定需要腕部安装的 D405 和已核验的 NexArm 运动模型。")
        if not np.isfinite(self.config.get("table_z_m", float("nan"))):
            raise ValueError("自动标定需要已测量的桌面高度。")
        self.console.check_joint_readiness(self.console.state())
        frame, tool, corners, camera_board = self.observe()
        self.mount_camera = self.seed(frame)
        metadata = frame.metadata
        view = BoardView(metadata, frame.rgb.shape[:2][::-1], self.columns, self.rows, self.square)
        records = self.valid_records()
        for record in records:
            if (record["serial"] != metadata["serial"]
                    or record["resolution"] != list(frame.rgb.shape[:2][::-1])
                    or record.get("geometry_sha256") != metadata.get("geometry_sha256")
                    or (self.wrist and record["kinematics_sha256"] != metadata["kinematics_sha256"])):
                raise ValueError("保留样本的相机或运动模型已变化，请新建会话。")
        base_board = None
        if self.wrist and records:
            last = records[-1]
            base_board = record_pose(last) @ self.mount_camera @ transform(last["T_camera_board"])
            corners, camera_board = self.order_corners(tool, corners, camera_board, base_board)
        recovering_steps = 0
        for step in range(MAX_STEPS + 1):
            self.stopped()
            observed = np.asarray(frame.metadata["robot_feedback"], int)[:, 0]
            visible = camera_board is not None
            if visible:
                # The old mount estimate only projects the next short move.
                # Absolute board consistency is evaluated after fitting the new hand-eye transform.
                base_board = tool @ self.mount_camera @ camera_board
                margin, _, depth = view.measure(camera_board)
                if margin >= 2 and self.distinct(tool, depth, records):
                    self.publish("capturing", "整盘已入镜，正在记录角点和同期六轴反馈。",
                                 valid=len(records), margin_px=round(margin, 1), step=step)
                    result = self.capture(frame, corners)
                    records = self.valid_records()
                    self.publish("sample", f'{result["id"]} · {result["error"] or "有效样本"}',
                                 valid=len(records), sample=result["id"])
            if self.ready_to_solve(records) or step == MAX_STEPS:
                break
            if visible:
                base_boards = [base_board]
            else:
                if recovering_steps >= 10:
                    raise ValueError("已多次调整取景，但仍无法确认整盘，已停止调姿。")
                self.publish("recovering", "棋盘部分入镜，正在用可见方格和深度估计完整范围。", valid=len(records))
                poses = view.partial_poses(frame)
                if not poses and base_board is not None:
                    previous = np.linalg.inv(tool @ self.mount_camera) @ base_board
                    if view.matches_partial(frame, previous):
                        poses = [previous]
                if not poses:
                    raise ValueError("实时画面里没有足够的棋盘方格和有效深度，无法确定调姿方向。")
                base_boards = [tool @ self.mount_camera @ pose for pose in poses]
                recovering_steps += 1
            state = self.console.state()
            if np.max(np.abs(np.asarray(state["feedback"])[:, 0] - observed)) > 3:
                raise RuntimeError("D405 图像与当前关节位置已不同步。")
            self.publish("planning", "正在挑选能让整盘入镜并扩大样本覆盖的姿态。", valid=len(records), step=step)
            plan = self.plan(state, base_boards, view, records, recovering=not visible or margin < 8)
            if plan is None:
                if not visible:
                    raise ValueError("当前取景边缘受限，找不到经过控制器检查且能改善棋盘可见性的路径。")
                break
            goal, angles, margin = plan
            framing = f"预计整盘入镜，边缘余量 {margin:.0f} px" if margin >= 0 else "正在把棋盘移入画面"
            self.publish("moving", f"第 {step + 1} 次调姿 · {framing}。",
                         valid=len(records), step=step + 1, margin_px=round(margin, 1))
            result = self.move(goal, angles, observed)
            self.publish("settled", "已收到停稳反馈，正在采集新的 D405 画面。",
                         tcp_mm=[round(x, 1) for x in result["tcp"]])
            frame, tool, corners, camera_board = self.observe(base_reference=base_board)
        if len(records) < self.minimum:
            raise ValueError(f"已采集 {len(records)} 组有效样本，当前视野和关节范围内未找到更多合适姿态。")
        self.stopped()
        message = "采集结束，正在求解手眼变换并验证留出姿态。" if self.wrist else "采集结束，正在对比 RGB 棋盘几何和原生深度。"
        self.publish("solving", message, valid=len(records))
        return self.calculate()

    def ready_to_solve(self, records):
        if len(records) < self.target:
            return False
        if self.wrist:
            training = [record_pose(r) for i, r in enumerate(records) if i % 4 != 3]
            return excitation(training) >= .05
        return np.ptp([r["depth_summary"]["distance_mm"] for r in records]) >= 50
