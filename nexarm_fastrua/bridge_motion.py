"""Execute checked paths on the NexArm LeRobot bridge (CMD 56/96/97/98)."""

import math
import struct
import threading
import time
from collections import deque

from .motion_profile import advance
import time

# Allow the encoder to alternate by a couple of counts at rest. This is
# measured relative to another feedback sample, never to the goal.
ENCODER_JITTER_COUNTS = 2
STATIONARY_SECONDS = .35
CORRECTION_SPEED = 75
TRIM_SPEED = 125
MAX_TRIM_COUNTS = 24
MAX_TRIMS = 2
PRECISION_TICKS = 5
TRANSIT_TICKS = 15


def install_bridge_motion(server):
    """Use the installed driver's serial owner, geometry and stop handler."""
    class CalibratedController(server.Controller):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.lock = threading.RLock()
            self.drive_samples = deque(maxlen=24)
            self.last_bridge_request = 0.

        def transmit(self, link, frame):
            super().transmit(link, frame)
            if frame[4] == server.BRIDGE_READ:
                self.last_bridge_request = time.monotonic()

        def update_feedback(self, joints, now):
            previous = self.last_feedback
            if not super().update_feedback(joints, now):
                return False
            if previous <= 0 or now - previous > server.FEEDBACK_TIMEOUT:
                self.drive_samples.clear()
            m = self.motion
            command = self.commands[-1] if self.commands and self.bridge_started is not None else None
            phase = ('policy' if self.policy_stream else 'idle') if not m else (
                'correct' if m.get('corrections') else 'settle' if m.get('final_after') is not None
                else m.get('profile_phase', 'start'))
            # Preserve the setpoint actually transmitted *before* the feedback arrived.
            self.drive_samples.append((
                round(now, 5), self.positions(), list(command[1]) if command else None,
                list(m['target']) if m and m.get('target') else None,
                phase, round(command[0], 5) if command else None,
                m.get('sent_speed') if m else None,
            ))
            return True

        def snapshot(self, client):
            with self.lock:
                result = super().snapshot(client)
                result['servo_scope'] = {
                    'profile': 'smoothstep', 'samples': list(self.drive_samples) if result['connected'] else [],
                    'age_ms': round((time.monotonic()-self.last_feedback)*1000) if self.last_feedback else None,
                }
                return result

        def act(self, action, client, data):
            jaw_jog = action == "jog" and data.get("device") == 6
            settled_pose = (action == "move-joints" or jaw_jog) and data.get("completion_mode") == "settled_pose"
            ticks = data.get("completion_tolerance_ticks") if action == "move-joints" else None
            transit = type(ticks) is int and ticks == TRANSIT_TICKS
            if action == "move-joints" and (settled_pose or transit):
                # The vendor still validates ownership, power and the joint
                # path. Only the completion contract is selected by the caller.
                with self.lock:
                    answer = super().act(action, client, {**data, "completion_tolerance_ticks": PRECISION_TICKS})
                    if self.motion is None:
                        return answer
                    if settled_pose and (not jaw_jog or self.motion["target"][5] <= self.motion["origin"][5]):
                        self.motion["completion_mode"] = "settled_pose"
                    elif transit:
                        self.motion["tolerance_ticks"] = TRANSIT_TICKS
                    self.report_arrival(self.motion, self.positions(), "tracking")
                    return answer
            if action == "disarm":
                with self.lock:
                    now = time.monotonic()
                    hold = getattr(self, "fastrua_hold", None)
                    if (hold is not None and client is not None and self.owner == client and now < self.lease_end
                            and self.bridge_ready and self.feedback_ok(now) and self.power_ok(now)
                            and not (self.motion or self.policy_stream or self.task or self.pending or self.moving)
                            and self.board is None and now >= self.in_flight_until
                            and self.commands and list(self.commands[-1][1]) == hold["drive_target"]):
                        actual = self.positions()
                        if self.hold_within_tolerance(hold, actual):
                            # Release command ownership without replacing the
                            # servo's already checked, stationary setpoint.
                            self.owner = self.limits = None
                            self.report_arrival(hold, actual, "arrived", settled=True)
                            self.message("控制已锁定，保持已到位姿态")
                            return {}
            return super().act(action, client, data)

        def set_motion_leg(self, motion, start, target):
            super().set_motion_leg(motion, start, target)
            self.fastrua_hold = None
            motion.update(profile_at=None, profile_elapsed=0., profile_phase="start",
                          still_sample=None, final_after=None, corrections=0, trims=0,
                          drive_target=list(target), initial=list(start),
                          active_axes=[i for i, (a, b) in enumerate(zip(start, target)) if a != b])
            self.report_arrival(motion, start, "tracking")

        def report_arrival(self, motion, actual, status, *, settled=False):
            self.fastrua_arrival = {
                "status": status, "settled": settled, "arrived": status == "arrived",
                "actual": list(actual), "target": list(motion["target"]),
                "drive_target": motion["drive_target"],
                "residual": [a - b for a, b in zip(actual, motion["target"])],
                "active_axes": [i + 1 for i in motion["active_axes"]],
                "tolerance_ticks": None if motion.get("completion_mode") == "settled_pose" else motion["tolerance_ticks"],
                "corrections": motion["corrections"],
                "leg": motion["phase_index"] + 1, "legs": len(motion["phases"]),
            }

        def hold(self, now):
            hold = getattr(self, "fastrua_hold", None)
            if hold is not None:
                self.fastrua_hold = None
                if self.feedback_ok(now):
                    self.moving.update(i + 1 for i in hold["active_axes"])
                    if not self.motion:
                        self.report_arrival(hold, self.positions(), "interrupted")
            super().hold(now)

        def stop(self, now, lock, text):
            motion = self.motion
            if motion and self.feedback is not None:
                prior = getattr(self, "fastrua_arrival", {})
                if prior.get("status") != "not_reached":
                    self.report_arrival(motion, self.positions(), "interrupted")
            super().stop(now, lock, text)

        def correct_residual(self, link, motion, actual, now, *, settled):
            goal = motion["target"]
            residual = [wanted - measured for wanted, measured in zip(goal, actual)]
            missed = [i for i in motion["active_axes"] if abs(residual[i]) > motion["tolerance_ticks"]]
            # A loaded closing jaw is handled by the contact-aware caller.
            # Reissuing its closed target would squeeze the workpiece again.
            jaw_closing = 5 in motion["active_axes"] and goal[5] > motion["initial"][5]
            drive = list(goal) if not motion["corrections"] else motion["drive_target"].copy()
            if motion["corrections"] and motion["trims"] < MAX_TRIMS:
                for i in missed:
                    # The trim corrects a measured deadband after actual
                    # travel. Never push harder against a motionless axis.
                    if abs(actual[i] - motion["initial"][i]) <= ENCODER_JITTER_COUNTS:
                        continue
                    if abs(residual[i]) > 2 * MAX_TRIM_COUNTS:
                        continue
                    bias = drive[i] - goal[i] + residual[i]
                    drive[i] = goal[i] + max(-MAX_TRIM_COUNTS, min(MAX_TRIM_COUNTS, bias))
            if jaw_closing or (motion["corrections"] and drive == motion["drive_target"]):
                description = "、".join(f"J{i + 1} 实测 {actual[i]} / 目标 {goal[i]}" for i in missed)
                self.report_arrival(motion, actual, "not_reached", settled=settled)
                state = "停稳未到位" if settled else "未到位"
                self.stop(now, True, f"{motion['label']}{state}（{description}）")
                return
            try:
                # The compensated setpoint is the command. The nominal goal
                # remains the encoder arrival reference; no return leg is sent.
                server.kinematics.check_path(actual, drive, motion["bounds"])
            except ValueError as exc:
                self.report_arrival(motion, actual, "not_reached", settled=settled)
                self.stop(now, True, f"到位修正路径未通过：{exc}")
                return
            motion.update(origin=actual, cursor=0., command=None, final_after=None, still_sample=None,
                          profile_at=None, profile_elapsed=0., profile_phase='start',
                          drive_target=drive, corrections=motion["corrections"] + 1,
                          trims=motion["trims"] + bool(motion["corrections"]))
            self.report_arrival(motion, actual, "correcting", settled=settled)
            self.log("text", f"按实测位置调整剩余轨迹，第 {motion['corrections']} 次到位修正")

        def tick_motion(self, link, now):
            motion = self.motion
            actual = self.positions()
            if motion["replan"]:
                self.tick_replan(motion, actual, now)
                return
            if motion["sampled_feedback"] == self.last_feedback:
                return

            goal, start = motion["target"], motion["origin"]
            settle_to_pose = motion.get("completion_mode") == "settled_pose"
            if not motion["corrections"] and motion["command"] is None and actual == list(goal):
                self.finish_leg(link, now, actual, settle_to_pose=settle_to_pose)
                return
            if not self.prepare_bridge(link, now):
                return

            motion["sampled_feedback"] = self.last_feedback
            drive = motion["drive_target"]
            deltas = [b - a for a, b in zip(start, drive)]
            span = max(map(abs, deltas))
            preferred_speed = motion["preferred_speed"] or (125 if motion["xyz"] else 165)
            speed = TRIM_SPEED if motion["trims"] else CORRECTION_SPEED if motion["corrections"] else max(75, min(210, round(preferred_speed)))
            if motion["phase_started"] is None:
                motion["phase_started"] = now
                motion["phase_deadline"] = now + max(4.5, 3 + 2.8 * span / speed)

            # CMD 97 is an unacknowledged sync write. Observe fresh CMD 96
            # samples after the last command has had time to execute.
            settled = False
            if motion["final_after"] is not None:
                if now >= motion["final_after"]:
                    sample = motion["still_sample"]
                    if sample is None or self.encoder_changed(actual, sample[1]):
                        motion["still_sample"] = (self.last_feedback, actual)
                    else:
                        dwell = self.last_feedback - sample[0]
                        settled = dwell >= STATIONARY_SECONDS
                        if settled and settle_to_pose:
                            self.finish_leg(link, now, actual, settle_to_pose=True)
                            return
                        arrived = all(abs(actual[i] - goal[i]) <= motion["tolerance_ticks"] for i in motion["active_axes"])
                        if settled and arrived:
                            self.finish_leg(link, now, actual)
                            return
                        # Let the gripper-contact observer finish its dwell
                        # before classifying a stalled closing jaw as a fault.
                        if dwell >= 2 * STATIONARY_SECONDS and now < motion["phase_deadline"]:
                            self.correct_residual(link, motion, actual, now, settled=True)
                            return
                self.report_arrival(motion, actual, "settling", settled=settled)

            if now > motion["phase_deadline"]:
                self.report_arrival(motion, actual, "not_reached", settled=settled)
                reason = "停稳未到位" if settled else "轨迹未执行完毕"
                self.stop(now, True, f"{motion['label']}超时（{reason}）")
                return
            if motion["final_after"] is not None:
                return

            # Bound lookahead along a shared cursor. This controls the path
            # sent to the board and does not compare final position for a fault.
            lead = 55
            ceiling = min(
                (((a - origin) * (1 if delta > 0 else -1) + lead) / abs(delta)
                 for a, origin, delta in zip(actual, start, deltas) if abs(delta) > lead),
                default=1,
            )
            old_command = motion["command"]
            cursor = advance(motion, now, span, speed, ceiling)
            if old_command is None and cursor < .5 and span:
                return
            if old_command is not None and cursor < motion["cursor"] + .5 and cursor < span:
                if now - motion["sent_at"] >= 2 * STATIONARY_SECONDS:
                    sample = motion["still_sample"]
                    if sample is None or self.encoder_changed(actual, sample[1]):
                        motion["still_sample"] = (self.last_feedback, actual)
                    elif self.last_feedback - sample[0] >= STATIONARY_SECONDS:
                        self.correct_residual(link, motion, actual, now, settled=True)
                return
            fraction = max(0, cursor) / span if span else 1
            command = [round(origin + fraction * delta) for origin, delta in zip(start, deltas)]
            if command == old_command:
                return
            try:
                server.kinematics.check_path(actual, command, motion["bounds"])
            except ValueError as exc:
                self.request_replan(link, motion, actual, now, None, f"实测路径校验失败：{exc}")
                return
            if motion.get("sent_speed") != speed:
                self.transmit(link, server.packet(server.BRIDGE_PARAMS, struct.pack("<BH", 75, speed)))
                motion["sent_speed"] = speed
            self.transmit(link, server.bridge_move(command))
            motion.update(command=command, cursor=cursor, sent_at=now, still_sample=None)
            self.report_arrival(motion, actual, "correcting" if motion["corrections"] else "tracking")
            if command == drive:
                remaining = max(abs(a - b) for a, b in zip(actual, command))
                motion["final_after"] = now + max(.25, remaining / speed)
            self.in_flight_until = now + .25
            self.moving.update(i + 1 for i, (a, b) in enumerate(zip(actual, command)) if a != b)

        @staticmethod
        def encoder_changed(actual, previous):
            return any(abs(a - b) > ENCODER_JITTER_COUNTS for a, b in zip(actual, previous))

        @staticmethod
        def hold_within_tolerance(hold, actual):
            return all(abs(actual[i] - hold["target"][i]) <= hold["tolerance_ticks"] for i in hold["active_axes"])

        def prepare_bridge(self, link, now):
            if self.bridge_started is None:
                self.transmit(link, server.packet(server.BRIDGE_MODE, b"\x01"))
                self.bridge_started = now
                self.bridge_reference = self.feedback[:]
                self.torque[:] = [None] * 6
                self.log("text", "切换到 LeRobot 桥接模式")
                return False
            if not self.bridge_ready:
                return False
            motion = self.motion
            if motion["torque_ready_at"] is None:
                if any(value is not True for value in self.torque):
                    self.transmit(link, server.bridge_move(self.positions()))
                    self.transmit(link, server.packet(server.BRIDGE_TORQUE, b"\x01"))
                    self.torque[:] = [True] * 6
                    motion["torque_ready_at"] = now + .05
                    return False
                motion["torque_ready_at"] = now
            return now >= motion["torque_ready_at"]

        def finish_leg(self, link, now, actual, *, settle_to_pose=False):
            motion = self.motion
            goal = motion["target"]
            next_index = motion["phase_index"] + 1
            if next_index < len(motion["phases"]):
                phase = motion["phases"][next_index]
                next_goal = phase["positions"]
                if phase["name"] == "底座转向":
                    next_goal = [next_goal[0], *actual[1:]]
                try:
                    server.kinematics.check_path(actual, next_goal, motion["bounds"])
                except ValueError as exc:
                    self.request_replan(link, motion, actual, now, None, f"按实测姿态复查后续路径：{exc}")
                    return
                motion["phase_index"] = next_index
                self.set_motion_leg(motion, actual, next_goal)
                self.log("text", f"第 {next_index + 1}/{len(motion['phases'])} 段：{phase['name']}")
                return
            self.motion = None
            self.in_flight_until = now
            self.moving.clear()
            status = "settled_pose" if settle_to_pose else "arrived"
            self.report_arrival(motion, actual, status, settled=True)
            if not settle_to_pose and motion["drive_target"] != list(goal):
                self.fastrua_hold = {**motion, "hold_drift_at": None}
            details = f"实测编码器 {actual}，目标 {goal}"
            if motion["xyz"] is not None:
                distance = math.dist(server.kinematics.tcp(actual), motion["xyz"])
                details = f"末端距目标 {distance:.1f} mm，{details}"
            completion = "已停稳，等待位姿验收" if settle_to_pose else "已停稳且到位"
            self.message(f"{motion['label']}{completion}，{details}")

        def tick(self, link, now):
            super().tick(link, now)
            # Use the existing serial reader and only request a new sample once
            # the preceding one arrived. Idle and timeout polling remain unchanged.
            if (self.motion and self.bridge_ready and self.last_feedback >= self.last_bridge_request
                    and now - self.last_bridge_request >= .048):
                self.read_pending = True
            hold = getattr(self, "fastrua_hold", None)
            if hold is None or self.motion or self.policy_stream or self.task:
                return
            if not self.commands or list(self.commands[-1][1]) != hold["drive_target"]:
                self.fastrua_hold = None
                return
            if not self.feedback_ok(now):
                return
            actual = self.positions()
            if self.hold_within_tolerance(hold, actual):
                hold["hold_drift_at"] = None
            elif hold["hold_drift_at"] is None:
                hold["hold_drift_at"] = self.last_feedback
            elif self.last_feedback - hold["hold_drift_at"] >= STATIONARY_SECONDS:
                self.stop(now, True, "关节保持偏离到位范围，已停止")

    server.Controller = CalibratedController
