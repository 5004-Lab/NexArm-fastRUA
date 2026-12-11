"""Execute checked paths on the NexArm LeRobot bridge (CMD 56/96/97/98)."""

import math
import struct

# Allow the encoder to alternate by a couple of counts at rest. This is
# measured relative to another feedback sample, never to the goal.
ENCODER_JITTER_COUNTS = 2
STATIONARY_SECONDS = .35
CORRECTION_SPEED = 75
MAX_CORRECTIONS = 2


def install_bridge_motion(server):
    """Use the installed driver's serial owner, geometry and stop handler."""
    class CalibratedController(server.Controller):
        def set_motion_leg(self, motion, start, target):
            super().set_motion_leg(motion, start, target)
            motion.update(still_sample=None, final_after=None, corrections=0, correction_errors=None,
                          active_axes=[i for i, (a, b) in enumerate(zip(start, target)) if a != b])
            self.report_arrival(motion, start, "tracking")

        def report_arrival(self, motion, actual, status, *, settled=False):
            self.fastrua_arrival = {
                "status": status, "settled": settled, "arrived": status == "arrived",
                "actual": list(actual), "target": list(motion["target"]),
                "residual": [a - b for a, b in zip(actual, motion["target"])],
                "active_axes": [i + 1 for i in motion["active_axes"]],
                "tolerance_ticks": motion["tolerance_ticks"],
                "corrections": motion["corrections"],
                "leg": motion["phase_index"] + 1, "legs": len(motion["phases"]),
            }

        def stop(self, now, lock, text):
            motion = self.motion
            if motion and self.feedback is not None:
                prior = getattr(self, "fastrua_arrival", {})
                if prior.get("status") != "not_reached":
                    self.report_arrival(motion, self.positions(), "interrupted")
            super().stop(now, lock, text)

        def correct_residual(self, link, motion, actual, now, *, settled):
            residual = [abs(a - b) for a, b in zip(actual, motion["target"])]
            missed = [i for i in motion["active_axes"] if residual[i] > motion["tolerance_ticks"]]
            last = motion["correction_errors"]
            progressed = last is None or any(last[i] - residual[i] > ENCODER_JITTER_COUNTS for i in missed)
            # A loaded closing jaw is handled by the contact-aware caller.
            # Reissuing its closed target would squeeze the workpiece again.
            jaw_closing = motion["active_axes"] == [5] and motion["target"][5] > motion["origin"][5]
            if jaw_closing or not progressed or motion["corrections"] >= MAX_CORRECTIONS:
                description = "、".join(f"J{i + 1} 实测 {actual[i]} / 目标 {motion['target'][i]}" for i in missed)
                self.report_arrival(motion, actual, "not_reached", settled=settled)
                state = "停稳未到位" if settled else "未到位"
                self.stop(now, True, f"{motion['label']}{state}（{description}）")
                return
            try:
                server.kinematics.check_path(actual, motion["target"], motion["bounds"])
            except ValueError as exc:
                self.stop(now, True, f"到位修正路径未通过：{exc}")
                return
            motion.update(origin=actual, cursor=0., command=None, final_after=None, still_sample=None,
                          correction_errors=residual, corrections=motion["corrections"] + 1)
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
            if motion["command"] is None and actual == list(goal):
                self.finish_leg(link, now, actual)
                return
            if not self.prepare_bridge(link, now):
                return

            motion["sampled_feedback"] = self.last_feedback
            deltas = [b - a for a, b in zip(start, goal)]
            span = max(map(abs, deltas))
            preferred_speed = motion["preferred_speed"] or (125 if motion["xyz"] else 165)
            speed = CORRECTION_SPEED if motion["corrections"] else max(75, min(210, round(preferred_speed)))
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
            step = speed * min(.16, now - motion["sent_at"]) if old_command is not None else lead
            cursor = min(span, ceiling * span, motion["cursor"] + step)
            if old_command is not None and cursor < motion["cursor"] + 2 and cursor < span:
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
            self.report_arrival(motion, actual, "arrived", settled=True)
            details = f"实测编码器 {actual}，目标 {goal}"
            if motion["xyz"] is not None:
                distance = math.dist(server.kinematics.tcp(actual), motion["xyz"])
                details = f"末端距目标 {distance:.1f} mm，{details}"
            self.message(f"{motion['label']}已停稳且到位，{details}")

    server.Controller = CalibratedController
