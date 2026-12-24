"""Run a policy in LeIsaac PickOrange (Isaac Sim 5.1, Isaac Lab 2.3, LeIsaac 0.4.0) and judge the episodes.

Based on the rollout script of the team repository (ChanLumerico/aiku-hands), which goes back to
scripts/evaluation/policy_inference.py of LeIsaac 0.4.0 (Apache-2.0).

An episode: reset, 120 steps in the folded pose the demonstrations start from, then the policy for at most 1,800 steps
(30 s). It is a success when all oranges are in the plate and the gripper is away from them for 60 steps in a row.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

TASK = "LeIsaac-SO101-PickOrange-v0"
HORIZON = 25                                      # rows executed per answer of the policy
START_POSE = [27.3, -99.7, 96.6, 67.5, 30.6, 9.0]  # lerobot units
WARMUP, MAX_STEPS, HOLD_STEPS = 120, 1800, 60
PLATE_BOX = (0.10, 0.10, 0.07)                    # an orange is in the plate within these distances of its centre (m)
RELEASE_M = 0.10                                  # gripper and jaw must be farther than this from every orange


def launch(parser: argparse.ArgumentParser):
    """parse the arguments and start Isaac Sim; Isaac Lab can only be imported after this"""
    from isaaclab.app import AppLauncher

    parser.add_argument("--port", type=int, default=5765, help="port of the policy server")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = args.enable_cameras = True
    return args, AppLauncher(vars(args)).app


class Sim:
    """the PickOrange scene, with joints and commands in lerobot units"""

    def __init__(self, seed: int, device: str) -> None:
        if "LEISAAC_ASSETS_ROOT" not in os.environ:  # LeIsaac would look for assets/ in the current git repository
            package = Path(importlib.util.find_spec("leisaac").origin).resolve()
            os.environ["LEISAAC_ASSETS_ROOT"] = str(package.parents[3] / "assets")
        import gymnasium as gym
        import leisaac.tasks.pick_orange  # noqa: F401  registers the task
        from isaaclab_tasks.utils import parse_env_cfg
        from leisaac.utils import env_utils, robot_utils

        cfg = parse_env_cfg(TASK, device=device, num_envs=1)
        cfg.use_teleop_device("so101leader")
        cfg.seed, cfg.recorders = seed, None
        cfg.episode_length_s = 60.0  # the 30 s limit is counted here, without the warm-up
        self.env = gym.make(TASK, cfg=cfg).unwrapped
        self._utils, self._reset_grip_limit = robot_utils, env_utils.dynamic_reset_gripper_effort_limit_sim
        objects = self.env.scene.rigid_objects
        self.oranges = [o for name, o in objects.items() if "orange" in name.lower()]
        self.plate = next(o for name, o in objects.items() if "plate" in name.lower())
        self.robot = self.env.scene["robot"]
        self.hand = [i for i, n in enumerate(self.robot.data.body_names) if "gripper" in n.lower() or "jaw" in n.lower()]
        self.obs, self.already_reset = None, False

    def reset(self) -> None:
        if not self.already_reset:  # Isaac Lab has already reset the scene when it ended the episode itself
            with torch.inference_mode():
                self.obs, _ = self.env.reset()
        self.already_reset = False
        start = self.to_radians(np.array([START_POSE]))
        for _ in range(WARMUP):  # also skips the first frames, which are rendered without textures
            self.step(start)

    def step(self, action: torch.Tensor) -> bool:
        """action: (1, 6) joint targets in radians. True when LeIsaac's own success test ended the episode."""
        if self.env.cfg.dynamic_reset_gripper_effort_limit:
            self._reset_grip_limit(self.env, "so101leader")
        self.obs, _, done, _, _ = self.env.step(action)
        self.already_reset = bool(done[0])
        return self.already_reset

    def to_radians(self, units: np.ndarray) -> torch.Tensor:
        rad = self._utils.convert_lerobot_action_to_leisaac(np.asarray(units, dtype=np.float32))
        return torch.from_numpy(np.asarray(rad)).float().to(self.env.device)

    def to_units(self, rad: torch.Tensor) -> np.ndarray:
        out = self._utils.convert_leisaac_action_to_lerobot(rad)
        return out.cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out)

    def joints(self) -> np.ndarray:
        return self.to_units(self.obs["policy"]["joint_pos"])[0]

    def images(self, cameras: list[str]) -> dict[str, np.ndarray]:
        return {c: self.obs["policy"][c][0].cpu().numpy().astype(np.uint8) for c in cameras}

    def in_plate(self) -> list[bool]:
        box = torch.tensor(PLATE_BOX, device=self.env.device)
        centre = self.plate.data.root_pos_w[0]
        return [bool(((o.data.root_pos_w[0] - centre).abs() < box).all()) for o in self.oranges]

    def hand_distance(self) -> float:
        hand = self.robot.data.body_pos_w[0, self.hand]
        return float(min(torch.linalg.norm(hand - o.data.root_pos_w[0], dim=-1).min() for o in self.oranges))

    def layout(self) -> dict:
        xy = lambda o: [round(float(v), 3) for v in o.data.root_pos_w[0, :2]]  # noqa: E731
        return dict(plate=xy(self.plate), oranges=[xy(o) for o in self.oranges])


class Video:
    """mp4 of the camera images side by side, real time at 30 fps"""

    def __init__(self, path: Path):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("--video_dir needs ffmpeg")
        self.path, self.process = path, None

    def add(self, images: dict[str, np.ndarray]) -> None:
        frame = np.concatenate(list(images.values()), axis=1)
        if self.process is None:
            size = f"{frame.shape[1]}x{frame.shape[0]}"
            self.process = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", "30",
                 "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(self.path)], stdin=subprocess.PIPE)
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        if self.process is not None:
            self.process.stdin.close()
            self.process.wait()


class Policy:
    """asks the policy server every HORIZON steps and hands out one row per step"""

    def __init__(self, sim: Sim, client) -> None:
        self.sim, self.client, self.cameras = sim, client, client.info["cameras"]

    def reset(self) -> None:
        self.client.reset()
        self.ask_again()

    def ask_again(self) -> None:
        """the next step starts with a new answer"""
        self.row = HORIZON

    def act(self) -> torch.Tensor:
        if self.row == HORIZON:
            self.chunk = self.client.infer(self.sim.joints(), self.sim.images(self.cameras))
            self.actions, self.row = self.sim.to_radians(self.chunk[:HORIZON]), 0
        self.row += 1
        self.action = self.actions[self.row - 1:self.row]
        return self.action


def run_episode(sim: Sim, driver, video: Video | None = None) -> dict:
    """driver: reset() and act() -> (1, 6) joint targets in radians, asked at every step; it can set `finished`"""
    sim.reset()
    driver.reset()
    record = dict(layout=sim.layout(), success=False, placed=0, most_placed=0)
    held = 0
    for step in range(1, MAX_STEPS + 1):
        with torch.inference_mode():
            if sim.step(driver.act()):  # LeIsaac's test asks for the arm to be folded back as well: stricter than ours
                record.update(success=True, placed=len(sim.oranges), most_placed=len(sim.oranges))
                break
            placed = sum(sim.in_plate())
            record.update(placed=placed, most_placed=max(placed, record["most_placed"]))
            if video and step % 2 == 0:
                video.add(sim.images(["front", "wrist"]))
            held = held + 1 if placed == len(sim.oranges) and sim.hand_distance() > RELEASE_M else 0
            if held == HOLD_STEPS:
                record["success"] = True
                break
            if getattr(driver, "finished", False):
                break
    if video:
        video.close()
    return record | dict(steps=step)
