"""Scripted control of the simulated arm. Angles in radians, positions in metres (world)."""

from __future__ import annotations

import json

import numpy as np
import torch

from pick_orange.kinematics import DATA, Kinematics

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CLEAR_Z = 0.10                  # height above the table at which the hand crosses the scene
GAIN = 0.15                     # share of the remaining distance per step
WRIST_STEP, GRIP_STEP = 0.01, 0.025  # rad per step
STUCK_STEPS, STUCK_M = 20, 0.002     # the hand moved less than this over that many steps: it touches something


def rotation(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
    ])


class Arm:
    def __init__(self, sim) -> None:
        self.sim, self.robot, self.kinematics = sim, sim.robot, Kinematics()
        self.hand = self.robot.data.body_names.index("gripper")
        self.arm_ids = self.robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
        self.grip_id = self.robot.find_joints(["gripper"])[0][0]
        self.grasp_offset = self.tensor(self.kinematics.grasp_offset)
        usual = json.loads((DATA / "policy_grasps.json").read_text(encoding="utf-8"))
        self.usual_grasps, self.usual_places, self.grip_hold = usual["grasps"], usual["places"], usual["grip_hold"]
        self.reach = min(g["reach"] for g in self.usual_grasps) - 0.03, max(g["reach"] for g in self.usual_grasps) + 0.03
        self.base = self.robot.data.root_pos_w[0]
        if (self.base - self.tensor(self.kinematics.root[:3, 3])).abs().max() > 0.002:
            raise RuntimeError("the robot is not where the kinematics file has it")

    # ---- what the scene looks like ----
    def tensor(self, values) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=self.sim.env.device)

    def grasp_point(self) -> torch.Tensor:
        r = self.robot.data
        return r.body_pos_w[0, self.hand] + rotation(r.body_quat_w[0, self.hand]) @ self.grasp_offset

    def oranges(self) -> torch.Tensor:
        """centres of mass: unlike an asset's origin, they do not move when an orange rolls on the spot"""
        return torch.stack([o.data.root_com_pos_w[0] for o in self.sim.oranges])

    def plate(self) -> torch.Tensor:
        return self.sim.plate.data.root_pos_w[0]

    def angles(self) -> torch.Tensor:
        return self.robot.data.joint_pos[0, self.arm_ids]

    # ---- commands ----
    def take_over(self) -> None:
        """start from where the arm is now"""
        self.command = self.angles().clone()
        self.grip = float(self.robot.data.joint_pos[0, self.grip_id])

    def send(self) -> torch.Tensor:
        lo, hi = self.robot.data.soft_joint_pos_limits[0, self.arm_ids].T
        self.command = torch.clamp(self.command, lo, hi)
        return torch.cat([self.command, self.tensor([self.grip])]).unsqueeze(0)

    def go(self, points: list[torch.Tensor], wrist: torch.Tensor | None = None, grip: float | None = None) -> None:
        """set the points the hand passes; wrist angles and gripper are turned to the given values on the way"""
        self.points, self.trail = points, []
        self.wrist = self.command[3:5].clone() if wrist is None else wrist
        self.grip_goal = self.grip if grip is None else grip

    def follow(self, speed: float, via: float = 0.01) -> torch.Tensor:
        """one step towards the next point, at most `speed` m. A via point counts as passed within `via` m, or when the
        arm cannot get closer to it."""
        r, at = self.robot.data, self.grasp_point()
        self.trail = (self.trail + [at.clone()])[-STUCK_STEPS:]
        if len(self.points) > 1 and (float(torch.linalg.norm(self.points[0] - at)) < via or self.stuck()):
            self.points, self.trail = self.points[1:], []
        error = self.points[0] - at
        step = error * min(GAIN, speed / max(float(torch.linalg.norm(error)), 1e-6))

        # velocity of the grasp point with respect to pan, lift and elbow
        jacobian = self.robot.root_physx_view.get_jacobians()[0, self.hand - 1 if self.robot.is_fixed_base else self.hand]
        x, y, z = at - r.body_com_pos_w[0, self.hand]
        lever = torch.stack([torch.stack([0 * x, -z, y]), torch.stack([z, 0 * x, -x]), torch.stack([-y, x, 0 * x])])
        J = (jacobian[0:3] - lever @ jacobian[3:6])[:, self.arm_ids[:3]]
        turn = torch.linalg.solve(J.T @ J + 1e-4 * torch.eye(3, device=J.device), J.T @ step)
        now = self.angles()[:3]
        self.command[:3] = torch.clamp(self.command[:3] + turn, now - 0.25, now + 0.25)
        self.command[3:5] += torch.clamp(self.wrist - self.command[3:5], -WRIST_STEP, WRIST_STEP)
        self.grip += float(np.clip(self.grip_goal - self.grip, -GRIP_STEP, GRIP_STEP))
        return self.send()

    def distance(self) -> float:
        """from the grasp point to the last point of the path"""
        return float(torch.linalg.norm(self.points[-1] - self.grasp_point()))

    def on_last(self) -> bool:
        return len(self.points) == 1

    def stuck(self) -> bool:
        return len(self.trail) == STUCK_STEPS and float(torch.linalg.norm(self.trail[-1] - self.trail[0])) < STUCK_M

    # ---- places ----
    def raised(self, point: torch.Tensor, table_z: float) -> torch.Tensor:
        """straight above `point`, high enough to cross the scene"""
        out = point.clone()
        out[2] = max(table_z + CLEAR_Z, float(point[2]))
        return out

    def above_orange(self, centre: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """where the policy's hand usually is before it grasps an orange at this distance from the base, and that grasp"""
        u = centre[:2] - self.base[:2]
        reach = float(torch.linalg.norm(u))
        usual = min(self.usual_grasps, key=lambda g: abs(g["reach"] - reach))
        radial, sideways, up = usual["offset"]
        u = u / reach
        goal = centre.clone()
        goal[:2] += radial * u + sideways * torch.stack([-u[1], u[0]])
        goal[2] += up
        return goal, usual

    def on_plate(self, orange: int) -> tuple[torch.Tensor, torch.Tensor]:
        """where to let go of an orange (grasp point and wrist angles): the policy's usual placement that keeps it
        farthest from the oranges already in the plate"""
        plate = self.plate()
        others = [c for k, (c, there) in enumerate(zip(self.oranges(), self.sim.in_plate())) if there and k != orange]
        if others:
            clearance = lambda p: min(float(torch.linalg.norm(plate[:2] + self.tensor(p["rest"][:2]) - c[:2])) for c in others)  # noqa: E731
            place = max(self.usual_places, key=clearance)
        else:
            middle = np.median([p["offset"] for p in self.usual_places], axis=0)
            place = min(self.usual_places, key=lambda p: np.linalg.norm(np.array(p["offset"]) - middle))
        return plate + self.tensor(place["offset"]), self.tensor(place["joints"][3:5])
