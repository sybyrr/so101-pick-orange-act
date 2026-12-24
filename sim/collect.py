"""Let a script correct a policy in the simulator, and record both. Runs in the Isaac Sim environment.

    python sim/collect.py --expert align   --episodes 100 --seed 14000 --out runs/align        # needs a policy server
    python sim/collect.py --expert regrasp --episodes 100 --seed 21000 --out runs/regrasp      # needs a policy server
    python sim/collect.py --expert recovery --episodes 146 --seed 130000 --out runs/recovery --human_grasps data/human_grasps.json

Every episode with a takeover or a success gets a folder ep### with the camera images, rows.npz (joints, commands, who gave
them, and where the oranges, the plate and the hand were) and episode.json. scripts/build_dataset.py turns the good parts
into a dataset. Take other seeds than for the evaluation.
"""

import argparse
import json
import multiprocessing
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]
POLICY, NOBODY = -1, -2  # who gave the command; 0, 1, ... is the takeover of the episode


class Collector:
    """drives the arm like a policy (see rollout.run_episode): the policy's commands, or the expert's while it steps in"""

    def __init__(self, sim, policy, expert, out: Path) -> None:
        self.sim, self.policy, self.expert, self.out, self.episode = sim, policy, expert, out, 0

    def reset(self) -> None:
        if self.policy:
            self.policy.reset()
        self.expert.reset()
        self.script, self.takeovers, self.rows, self.finished = None, [], [], False
        self.episode += 1
        self.folder = self.out / f"ep{self.episode:03d}"
        self.folder.mkdir()

    def act(self) -> torch.Tensor:
        step, who = len(self.rows), POLICY
        if self.policy and (self.script is None or self.expert.corrects_policy):
            command = self.policy.act()
        if self.script is None:
            self.script = self.expert.watch(self.policy, step)
            if self.script:
                self.takeovers.append(dict(gave_up="episode ended"))
        if self.script:
            try:
                command, who = next(self.script), len(self.takeovers) - 1
            except StopIteration as done:
                self.script, self.takeovers[-1]["gave_up"] = None, done.value
                if not self.policy:
                    self.finished, who = True, NOBODY
                    command = self.sim.robot.data.joint_pos[:, :6].clone()
                elif not self.expert.corrects_policy:
                    self.policy.ask_again()
                    command = self.policy.act()
        if self.takeovers:
            self.takeovers[-1].update(kind=self.expert.kind, orange=self.expert.orange)
        if not getattr(self.expert, "recording", True):
            who = NOBODY
        self._record(command, who)
        return self.expert.disturb(command) if hasattr(self.expert, "disturb") else command

    def _record(self, command: torch.Tensor, who: int) -> None:
        r, xyz = self.sim.robot.data, lambda a: a.data.root_pos_w[0].cpu().numpy()  # noqa: E731
        self.rows.append(dict(
            joints=self.sim.joints(), command=self.sim.to_units(command)[0], who=who,
            oranges=np.array([xyz(o) for o in self.sim.oranges]), plate=xyz(self.sim.plate),
            hand=r.body_pos_w[0, self.sim.hand].cpu().numpy()))
        if who != NOBODY:
            for camera, image in self.sim.images(["front", "wrist"]).items():
                Image.fromarray(image).save(self.folder / f"{len(self.rows) - 1:04d}_{camera}.jpg", quality=95)

    def close(self, record: dict) -> None:
        if not self.takeovers and not record["success"]:  # a failure without a correction teaches nothing
            shutil.rmtree(self.folder)
            return
        np.savez_compressed(self.folder / "rows.npz", **{k: np.stack([r[k] for r in self.rows]) for k in self.rows[0]})
        (self.folder / "episode.json").write_text(json.dumps(record | dict(takeovers=self.takeovers)), encoding="utf-8")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    from rollout import Policy, Sim, launch, run_episode

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expert", choices=["align", "regrasp", "recovery"], required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--human_grasps", type=Path, help="library of scripts/build_human_grasps.py (recovery only)")
    args, app = launch(ap)

    from bridge import PolicyClient
    from experts import EXPERTS
    from experts.arm import Arm

    args.out.mkdir(parents=True)  # an existing collection is never overwritten
    sim = Sim(args.seed, args.device)
    if args.expert == "recovery":
        from pick_orange.human_grasps import HumanGrasps

        policy, extra = None, (HumanGrasps(args.human_grasps), args.seed)
    else:
        policy, extra = Policy(sim, PolicyClient(port=args.port)), ()
    collector = Collector(sim, policy, EXPERTS[args.expert](sim, Arm(sim), *extra), args.out)
    for episode in range(1, args.episodes + 1):
        record = dict(seed=args.seed, episode=episode) | run_episode(sim, collector)
        collector.close(record)
        what = [f"{t['kind']} ({t['gave_up'] or 'done'})" for t in collector.takeovers]
        print(f"episode {episode}: {'success' if record['success'] else 'failure'} after {record['steps']} steps, "
              f"takeovers: {', '.join(what) or 'none'}", flush=True)
    sim.env.close()  # without this Isaac Sim does not exit
    app.close()
