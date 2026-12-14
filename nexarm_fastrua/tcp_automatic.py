"""Supervised, non-contact four-pose TCP alignment. No user-supplied base coordinates."""
from itertools import product
import math
import time

import numpy as np

from .console import GRIPPER_OPEN_PULSE, MotionRefused, joint_motion_timeout, settled_receipt
from .lento_tcp import (check_calibration_stillness, fingerprint, save_auto_pivot, tolerance)
from .native_kinematics import forward, inverse
from .tcp_pivot import DWELL, MIN_ANGLE, rotation_distance, solve
from .tcp_target import Target


class AutoPivot:
    def __init__(self, robot, record, cancel, command_lock, monitored):
        from scripts.run_real_hover import Hover
        self.r, self.record, self.cancel = robot, record, cancel
        self.lock, self.monitored = command_lock, monitored
        self.target = Target(robot, np.asarray(record["click"], float))
        self.hover = Hover(robot, self.target.cameras, None, [], None, False)
        self.native = robot.native
        self.claimed = False
        self.deadline = time.monotonic() + 150
        self.step = min(float(robot.config["max_step_m"]), .04)
        if (not self.native or not robot.overlay_signature or not robot.config.get("workspace_m")
                or not 0 < self.step <= .04 or not np.isfinite(robot.config["table_z_m"])):
            raise MotionRefused("缺少现场几何模型、桌面高度或步长配置")

    def report(self, message):
        self.record["message"] = message
        save_auto_pivot(self.record)

    def guard(self):
        if self.cancel.is_set() or not self.monitored():
            raise MotionRefused("已停止或页面连接中断")
        if time.monotonic() > self.deadline or fingerprint(self.r.config) != self.record["signature"]:
            raise MotionRefused("标定超时或现场配置已变化")

    def idle(self):
        self.guard()
        s = self.r.state()
        self.r.check_joint_readiness(s)
        if (s.get("armed") is not self.claimed or self.r.owned != self.claimed
                or not s.get("fastrua_pose_settling")
                or s.get("fastrua_native_geometry_signature") != self.native.signature):
            raise MotionRefused("控制权或现场运动模型已变化，取消后续姿态")
        check_calibration_stillness(s)
        if hasattr(self, "jaw") and abs(s["angles"][5]-self.jaw) > 1.:
            raise MotionRefused("夹爪开度发生变化")
        return s

    def pose(self, pulses):
        return forward((pulses*self.native.slope+self.native.intercept)/10, self.native.parameters)

    def tip(self, pose):
        return pose[:3, 3] + pose[:3, :3] @ self.target.offset

    def segment(self, start, end):
        if end[5] != start[5] or np.max(np.abs((end-start)*self.native.slope)) > 120:
            raise MotionRefused("标定步幅异常")
        self.hover.check_joint_segment(start, end)
        if not self.target.in_view(self.pose(end)):
            raise MotionRefused("预计标记会离开腕部相机画面，已取消该路径")
        origin = self.pose(start)
        for pulses in np.linspace(start, end, max(3, math.ceil(max(abs(end-start))/8)+1)):
            pose = self.pose(pulses)
            for a, b in ((origin[:3, 3], pose[:3, 3]), (self.tip(origin), self.tip(pose))):
                self.r.target(b)
                if (np.linalg.norm(b-a) > self.step or b[2] < self.r.config["table_z_m"]+.075
                        or np.linalg.norm(b-self.goal) > .095):
                    raise MotionRefused("标定路径超出近距离范围或桌面净空不足")

    def plan(self, start, pitch, roll, goal):
        # At fixed pitch and roll only base yaw changes the rotated tool offset.
        seed = (start*self.native.slope+self.native.intercept)/10
        seed[3], seed[4] = pitch-seed[1]-seed[2], roll
        q = seed.copy()
        for _ in range(4):
            point = goal - forward(q, self.native.parameters)[:3, :3] @ self.target.offset
            q = inverse(point, seed, self.native.parameters)[0]
        end = self.native.pulses(q)
        end[5] = start[5]
        if np.linalg.norm(self.tip(self.pose(end))-goal) > .001:
            raise MotionRefused("逆解误差过大")
        span = max(abs((end-start)*self.native.slope))/10
        if span > 40:
            raise MotionRefused("所选点离当前姿态过远")
        distance = np.linalg.norm(self.pose(end)[:3, 3]-self.pose(start)[:3, 3])
        steps = max(1, math.ceil(span/8), math.ceil(distance/(.72*self.step)))
        if steps > 5:
            raise MotionRefused("请选择更靠近夹爪正下方的标记")
        route = np.rint(np.linspace(start, end, steps+1)).astype(int)
        for a, b in zip(route, route[1:]):
            self.segment(a, b)
        return route[1:]

    def select(self, start):
        # Search both pitch and roll directions before taking ownership.
        q = (start*self.native.slope+self.native.intercept)/10
        roll = float(np.clip(q[4], -12, 12))
        for middle in sorted((-95., -89., -83., -77.), key=lambda x: abs(x-q[1:4].sum())):
            for a, b in product((-1, 1), repeat=2):
                poses = [(middle+8*i, roll+10*j) for i, j in ((a,b),(-a,b),(-a,-b),(a,-b))]
                current = start
                try:
                    for pitch, angle in poses:
                        current = self.plan(current, pitch, angle, self.goal)[-1]
                    return poses
                except (MotionRefused, ValueError):
                    self.guard()
        raise MotionRefused("找不到四个完整可达的姿态，请将标记放在夹爪下方附近并保持双相机可见")

    def move(self, start, end):
        with self.lock:
            state = self.idle()
            actual = np.asarray(state["feedback"])[:, 0]
            if max(abs(actual-start)) > 2:
                raise MotionRefused("路径检查后关节发生移动")
            end = end.copy()
            end[5] = actual[5]
            self.segment(actual, end)
            angles = self.r.check_joint_command(state, end)
            if not self.claimed:
                self.r._claim_control()
                self.claimed = True
            self.guard()
            self.r.post("move-joints", {"angles": [*angles[:5], None], "completion_mode": "settled_pose"})
        result = self.r.wait_motion(timeout=joint_motion_timeout(max(abs(end-actual))), target=end,
                                    settle_to_pose=True)
        self.guard()
        if not self.r.owned or not result.get("armed") or not settled_receipt(result, end):
            raise MotionRefused("未收到本次调姿的停稳回执")
        time.sleep(.55)
        measured = np.asarray(self.idle()["feedback"])[:, 0]
        if (np.linalg.norm(self.tip(self.pose(measured))-self.tip(self.pose(end))) > .012
                or max(abs((measured-end)*self.native.slope)[:5]) > 35):
            raise MotionRefused("调姿后偏差过大，停止后续标定")
        return measured

    def travel(self, start, route):
        for end in route:
            self.guard()
            if max(abs(end[:5]-start[:5])) <= 2:
                continue
            start = self.move(start, end)
            self.target.measure()  # Reacquire the physical reference after every step.
        return start

    def alignment(self):
        point, tip, pose, frame = self.target.measure()
        visual = point+self.lift - (pose[:3, 3]+pose[:3, :3] @ tip)
        base = self.goal-self.tip(pose)
        return visual, base, pose, frame

    def capture(self, index):
        self.report(f"姿态 {index}/4 · 正在核对标记和夹持中心，持续停稳后自动记录")
        started = time.monotonic()
        anchor = self.idle()
        stamps, errors = [], []
        while True:
            visual, base, pose, frame = self.alignment()
            current = self.idle()
            check_calibration_stillness(current, seconds=1.)
            if (np.max(np.abs(np.subtract(current["angles"], anchor["angles"]))) > .25
                    or np.linalg.norm(np.subtract(current["tcp"], anchor["tcp"])) > 1.
                    or np.linalg.norm(pose[:3, 3]-self.native.pose(current)[:3, 3]) > .001):
                raise MotionRefused("停稳采样期间发生位移")
            errors.append(float(np.linalg.norm(visual)*1000))
            if errors[-1] > 5 or np.linalg.norm(base) > .003:
                raise MotionRefused(f"第 {index} 个姿态未对准，视觉偏差 {errors[-1]:.1f} mm，基座偏差 {np.linalg.norm(base)*1000:.1f} mm")
            stamps.append(frame.stamp)
            if len(stamps) >= 3 and time.monotonic()-started >= DWELL:
                break
            time.sleep(.20)
        samples = self.record["samples"]
        if any(rotation_distance(pose[:3, :3], s["rotation"]) < MIN_ANGLE for s in samples):
            raise MotionRefused("关节实测姿态角度差不足，不能计作新姿态")
        samples.append({"at": time.time(), "revision": current["revision"], "feedback": frame.metadata["robot_feedback"],
                        "jaw_deg": current["angles"][5], "rotation": pose[:3, :3].tolist(),
                        "tcp_mm": (pose[:3, 3]*1000).tolist(), "stamps": stamps, "visual_errors_mm": errors})
        self.report(f"已记录 {index}/4 · 最大视觉偏差 {max(errors):.2f} mm")

    def run(self):
        first = self.idle()
        if abs(first["feedback"][5][0] - GRIPPER_OPEN_PULSE) > 12:
            raise MotionRefused("请确保夹爪已张开、未夹持物体。自动标定不会操作夹爪。")
        self.jaw = first["angles"][5]
        self.target.confirm_click()
        frames = [self.target.measure() for _ in range(3)]
        points, offsets = (np.array([f[i] for f in frames]) for i in (0, 1))
        self.target.base = points.mean(axis=0)
        self.target.offset = offsets.mean(axis=0)
        if (max(np.linalg.norm(points-self.target.base, axis=1)) > .002
                or max(np.linalg.norm(offsets-self.target.offset, axis=1)) > .0015):
            raise MotionRefused("标记或夹持中心连续三帧测量不稳定")
        initial = self.tip(self.native.pose(first))
        height = float(np.clip(initial[2]-self.target.base[2], .110, .145))
        self.lift = np.array([0., 0., height])
        self.goal = self.r.target(self.target.base+self.lift)
        if np.linalg.norm(self.goal-initial) > .060:
            raise MotionRefused("参考点距离过远，请将标记放在夹爪正下方附近，初始夹持中心离桌面约 11 至 15 cm")
        self.record.update(marker_mm=(self.target.base*1000).tolist(), height_mm=round(1000*height, 1),
                           goal_mm=(self.goal*1000).tolist())
        self.report(f"双相机已锁定 · 在标记正上方 {height*1000:.1f} mm 检查四个姿态及路径")
        start = np.asarray(self.idle()["feedback"])[:, 0]
        poses = self.select(start)
        self.record["angles_deg"] = poses
        self.target.confirm_click()
        self.target.measure()
        for i, (pitch, roll) in enumerate(poses, 1):
            self.report(f"自动调姿 {i}/4 · 俯仰 {pitch:.1f}° · 滚转 {roll:.1f}°")
            start = self.travel(start, self.plan(start, pitch, roll, self.goal))
            visual, base, pose, frame = self.alignment()
            distance = np.linalg.norm(base)
            if distance > .003 or np.linalg.norm(visual) > .005:
                # One bounded visual correction only when two independent observations agree.
                if not (.001 < distance <= .010 and np.linalg.norm(visual) <= .010
                        and np.linalg.norm(visual-base) < .003 and visual @ base > 0):
                    raise MotionRefused("视觉与实测位姿不一致，取消补动")
                self.report(f"姿态 {i}/4 · 视觉微调一次，禁止往返补偿")
                delta = .5*(visual+base)
                step = delta*min(1., .008/np.linalg.norm(delta))
                route = self.plan(start, pitch, roll, self.tip(pose)+step)
                if len(route) != 1:
                    raise MotionRefused("视觉微调超出单段范围")
                start = self.travel(start, route)
            self.capture(i)
            start = np.asarray(self.idle()["feedback"])[:, 0]
        self.guard()
        # Only genuine synchronized FK readings enter the original four-pose solve.
        fit = solve(self.record["samples"], tolerance(self.r.config))
        if (np.linalg.norm(np.asarray(fit["reference_mm"])-self.goal*1000) > 5
                or np.linalg.norm(np.asarray(fit["offset_mm"])-self.target.offset*1000) > 5):
            raise MotionRefused("四点解与实测参考点或夹指中心偏差超过 5 mm，未应用")
        return fit
