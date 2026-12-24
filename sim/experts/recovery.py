"""Show how to go on from a scene in which a policy had stalled.

Every episode restores one recorded scene (joints, oranges and plate). The arm then goes back to one orange with the
final approach, close and lift of a human grasp, puts it into the plate and moves on towards the next orange. A small smooth
disturbance is added to the executed commands outside the human part, and the undisturbed commands are recorded, so that
the recordings also show how to get back on course.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from experts.arm import STUCK_STEPS
from pick_orange.human_grasps import HumanGrasps
from pick_orange.kinematics import DATA, folded

RESTORE_STEPS, REST_STEPS, AIR_M = 23, 2, 0.3
TURN = 0.02                                     # rad per step while the folded arm turns
APPROACH_SPEED, CARRY_SPEED, RETREAT_SPEED = 0.0035, 0.007, 0.006  # m per step
SPEED_UP = 0.0005                               # m per step^2
BLEND, GRIP_BLEND = 10, 20                      # steps over which the arm and gripper join the human's commands
OPEN_STEPS, OPEN_WAIT, RETREAT_STEPS, WATCH_STEPS = 7, 3, 45, 80
RELEASE_M, LOST_M = 0.015, 0.06
NOISE, NOISE_MEMORY = 0.5, 0.9                  # lerobot units
# median pose of the demonstrations 37 steps after letting go: when another grasp follows, and after the last orange
BETWEEN, LAST, LAST_GRIP = [-4.4, 15.4, -5.6, 90.1, 19.9, 50.0], [21.5, -74.5, 86.4, 67.2, 25.0, 50.0], 5.4


class RecoveryExpert:
    corrects_policy, kind = False, "recovery"

    def __init__(self, sim, arm, grasps: HumanGrasps, seed: int) -> None:
        self.sim, self.arm, self.grasps = sim, arm, grasps
        self.scenes = json.loads((DATA / "stall_scenes.json").read_text(encoding="utf-8"))
        self.rng = np.random.default_rng(seed)
        self.poses = {}
        for name, pose in (("between", BETWEEN), ("last", LAST)):
            self.poses[name] = arm.tensor(arm.kinematics.grasp_point(pose)[0]), sim.to_radians(np.array([pose]))[0, 3:5]
        self.grip_last = float(sim.to_radians(np.array([[0, 0, 0, 0, 0, LAST_GRIP]]))[0, 5])
        self.episode = -1

    def reset(self) -> None:
        self.episode += 1
        self.scene = self.scenes[self.episode % len(self.scenes)]
        self.table = self.arm.oranges()[:, 2].clone()
        self.recording = self.disturbed = False
        self.noise, self.orange = np.zeros(5), None

    def watch(self, policy, step: int):
        return self._demonstrate()

    def disturb(self, command: torch.Tensor) -> torch.Tensor:
        """the command that is executed; the one that was passed in is recorded"""
        if not self.disturbed:
            self.noise = np.zeros(5)
            return command
        fresh = np.sqrt(1 - NOISE_MEMORY**2) * NOISE * self.rng.standard_normal(5)
        self.noise = NOISE_MEMORY * self.noise + fresh
        lo, hi = self.arm.robot.data.soft_joint_pos_limits[0, self.arm.arm_ids].T
        out = command.clone()
        degrees_per_unit = np.array([1.1, 1.0, 0.95, 0.95, 1.6])
        out[0, :5] = torch.clamp(out[0, :5] + self.arm.tensor(np.radians(self.noise * degrees_per_unit)), lo, hi)
        return out

    def _restore(self, lift: float) -> None:
        s, tensor = self.scene, self.arm.tensor
        q = tensor(s["joints"]).unsqueeze(0)
        self.sim.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        for asset, position, turn in zip([self.sim.plate, *self.sim.oranges], [s["plate"], *s["oranges"]], [None, *s["orange_quat"]]):
            state = asset.data.root_state_w.clone()
            state[0, :3], state[0, 7:] = tensor(position), 0.0
            state[0, 2] += lift
            if turn is not None:
                state[0, 3:7] = tensor(turn)
            asset.write_root_state_to_sim(state)

    def _demonstrate(self):
        arm, scene = self.arm, self.scene
        hold = arm.tensor(scene["command"]).unsqueeze(0)
        for i in range(RESTORE_STEPS):  # first everything in the air, so that old contacts end, then in place
            self._restore(AIR_M if i == 0 else 0.0)
            yield hold
        for _ in range(REST_STEPS):
            yield hold
        moved = max(float(torch.linalg.norm(o.data.root_pos_w[0] - arm.tensor(p))) for o, p in zip(self.sim.oranges, scene["oranges"]))
        if moved > 0.01:
            return "the scene moved"
        target = self._target()
        if target is None:
            return "no human grasp fits"
        self.orange, grasp, kind = target
        self.grasps.use(grasp)
        self.recording = True
        why = yield from self._pick(grasp, kind)
        self.grasps.note(grasp, why is None)
        why = why or (yield from self._place())
        self.recording = self.disturbed = False
        last = arm.send()
        for _ in range(0 if why else WATCH_STEPS):  # does the orange stay in the plate?
            yield last
        return why

    def _target(self):
        """the orange nearest to the hand that a human grasp fits"""
        arm, inside, hand = self.arm, self.sim.in_plate(), self.arm.grasp_point()
        oranges = arm.oranges()
        near_first = sorted(range(len(oranges)), key=lambda k: float(torch.linalg.norm(oranges[k] - hand)))
        for k in near_first:
            reach = float(torch.linalg.norm(oranges[k, :2] - arm.base[:2]))
            if inside[k] or abs(float(oranges[k, 2] - self.table[k])) > 0.015 or not arm.reach[0] <= reach <= arm.reach[1]:
                continue
            for kind in ("start", "near") if folded(self.sim.joints()) else ("near",):
                grasp = self.grasps.fitting(oranges[k].cpu().numpy().astype(float), kind)
                if grasp is not None:
                    return k, grasp, kind
        return None

    def _pick(self, grasp: dict, kind: str):
        arm, k, table = self.arm, self.orange, float(self.table[self.orange])
        commands = self.sim.to_radians(grasp["commands"])
        first = self.sim.to_radians(grasp["joints"][:1])[0]
        self.grip_open = float(commands[:grasp["close_row"], 5].max())
        resting = float(arm.oranges()[k, 2])
        arm.take_over()
        self.disturbed = True
        if kind == "start":  # turn the folded arm to where the human's was
            for _ in range(250):
                arm.command = arm.command + torch.clamp(first[:5] - arm.command, -TURN, TURN)
                yield arm.send()
                if float((first[:5] - arm.angles()).abs().max()) < 0.05:
                    break
            else:
                return "could not reach the start of the grasp"
        else:
            goal = arm.tensor(grasp["first"])
            arm.go([arm.raised(arm.grasp_point(), table), arm.raised(goal, table), goal], first[3:5], float(commands[0, 5]))
            for _ in range(420):
                yield arm.follow(APPROACH_SPEED, via=0.03)
                if arm.on_last() and arm.distance() < 0.015:
                    break
            else:
                return "could not reach the start of the grasp"

        self.disturbed = False
        arm_gap, grip_gap = arm.command - commands[0, :5], arm.grip - float(commands[0, 5])
        grip_blend = max(1, min(GRIP_BLEND, grasp["close_row"] - 5))
        for i, command in enumerate(commands):  # the human's own commands, up to the lift
            arm.command = command[:5] + max(0.0, 1.0 - i / BLEND) * arm_gap
            arm.grip = float(command[5]) + max(0.0, 1.0 - i / grip_blend) * grip_gap
            yield torch.cat([arm.command, arm.tensor([arm.grip])]).unsqueeze(0)
        centre = arm.oranges()[k]
        if float(centre[2]) < resting + 0.015 or float(torch.linalg.norm(centre - arm.grasp_point())) > LOST_M:
            return "missed the orange"
        return None

    def _place(self):
        arm, k, table = self.arm, self.orange, float(self.table[self.orange])
        goal, wrist = arm.on_plate(k)
        arm.go([arm.raised(arm.grasp_point(), table), arm.raised(goal, table), goal], wrist, arm.grip)
        self.disturbed, speed, lost = True, 0.002, 0
        for _ in range(300):
            speed = min(CARRY_SPEED, speed + SPEED_UP)
            yield arm.follow(speed, via=0.05)
            centre = arm.oranges()[k]
            lost = lost + 1 if float(torch.linalg.norm(centre - arm.grasp_point())) > LOST_M else 0
            if lost == 10:
                return "dropped the orange"
            over_plate = float((centre[:2] - arm.plate()[:2]).abs().max()) < 0.10
            if over_plate and arm.on_last() and (arm.distance() < RELEASE_M or (arm.stuck() and arm.distance() < 0.03)):
                break
        else:
            return "took too long"

        self.disturbed, start = False, arm.grip
        for i in range(OPEN_STEPS + OPEN_WAIT):
            arm.grip = start + (self.grip_open - start) * min(1.0, (i + 1) / OPEN_STEPS)
            yield arm.send()

        self.disturbed, speed = True, 0.001
        goal, wrist, last = self._next(table)
        arm.go([arm.raised(arm.grasp_point(), table), arm.raised(goal, table)], wrist)
        for i in range(RETREAT_STEPS):
            if last and arm.on_last():
                arm.grip_goal = self.grip_last
            speed = min(RETREAT_SPEED, speed + SPEED_UP)
            yield arm.follow(speed, via=0.05)
            if i > STUCK_STEPS and arm.on_last() and arm.distance() < 0.03:
                break
        return None

    def _next(self, table: float):
        """where the hand goes after letting go: towards the next orange, or to the demonstrations' usual pose"""
        arm, oranges, inside = self.arm, self.arm.oranges(), self.sim.in_plate()
        left = [j for j in range(len(oranges)) if j != self.orange and not inside[j]]
        for j in sorted(left, key=lambda j: float(torch.linalg.norm(oranges[j] - arm.grasp_point()))):
            if abs(float(oranges[j, 2] - self.table[j])) <= 0.015:
                grasp = self.grasps.fitting(oranges[j].cpu().numpy().astype(float), "near")
                if grasp is not None:
                    return arm.tensor(grasp["first"]), self.sim.to_radians(grasp["joints"][:1])[0, 3:5], False
        return *self.poses["between" if left else "last"], not left
