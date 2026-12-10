"""Execute checked paths on the NexArm LeRobot bridge (CMD 56/96/97/98)."""

import math
import struct

# Allow the encoder to alternate by a couple of counts at rest. This is
# measured relative to another feedback sample, never to the goal.
ENCODER_JITTER_COUNTS = 2
STATIONARY_SECONDS = .35


def install_bridge_motion(server):
    """Use the installed driver's serial owner, geometry and stop handler."""
    class CalibratedController(server.Controller):
        def set_motion_leg(self, motion, start, target):
            super().set_motion_leg(motion, start, target)
            motion.update(still_sample=None, final_after=None, moved=False)

        def tick_motion(self, link, now):
            motion = self.motion
            actual = self.positions()
            if motion["replan"]:
                self.tick_replan(motion, actual, now)
                return
            if motion["sampled_feedback"] == self.last_feedback:
                return

            goal, start = motion["target"], motion["origin"]
            if motion["command"] is None and actual == list(goal):
                self.finish_leg(link, now, actual)
                return
            if not self.prepare_bridge(link, now):
                return

            motion["sampled_feedback"] = self.last_feedback
            deltas = [b - a for a, b in zip(start, goal)]
            span = max(map(abs, deltas))
            preferred_speed = motion["preferred_speed"] or (125 if motion["xyz"] else 165)
            speed = max(75, min(210, round(preferred_speed)))
            if motion["phase_started"] is None:
                motion["phase_started"] = now
            if actual == list(goal) or self.encoder_changed(actual, start):
                motion["moved"] = True

            # CMD 97 is an unacknowledged sync write. Observe fresh CMD 96
            # samples after the last command has had time to execute.
            if motion["final_after"] is not None:
                if now >= motion["final_after"] and motion["moved"]:
                    sample = motion["still_sample"]
                    if sample is None or self.encoder_changed(actual, sample[1]):
                        motion["still_sample"] = (self.last_feedback, actual)
                    elif self.last_feedback - sample[0] >= STATIONARY_SECONDS:
                        self.finish_leg(link, now, actual)
                        return

            if now - motion["phase_started"] > max(4.5, 3 + 2.8 * span / speed):
                reason = "舵机未开始运动或未停稳" if motion["final_after"] is not None else "轨迹未执行完毕"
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
            step = speed * min(.16, now - motion["sent_at"]) if old_command is not None else lead
            cursor = min(span, ceiling * span, motion["cursor"] + step)
            if old_command is not None and cursor < motion["cursor"] + 2 and cursor < span:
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
            motion.update(command=command, cursor=cursor, sent_at=now)
            if command == list(goal):
                remaining = max(abs(a - b) for a, b in zip(actual, command))
                motion["final_after"] = now + max(.25, remaining / speed)
            self.in_flight_until = now + .25
            self.moving.update(i + 1 for i, (a, b) in enumerate(zip(actual, command)) if a != b)

        @staticmethod
        def encoder_changed(actual, previous):
            return any(abs(a - b) > ENCODER_JITTER_COUNTS for a, b in zip(actual, previous))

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

        def finish_leg(self, link, now, actual):
            motion = self.motion
            goal = motion["target"]
            if motion["command"] is not None and actual != list(goal):
                self.transmit(link, server.bridge_move(actual))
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
            details = f"实测编码器 {actual}，目标 {goal}"
            if motion["xyz"] is not None:
                distance = math.dist(server.kinematics.tcp(actual), motion["xyz"])
                details = f"末端距目标 {distance:.1f} mm，{details}"
            self.message(f"{motion['label']}已停稳，{details}")

    server.Controller = CalibratedController
