"""Train one policy from a config.

    python scripts/train.py configs/main.yaml --seed 3000
    python scripts/train.py configs/main.yaml --seed 3000 --steps=200      # any lerobot-train flag can be added

The config becomes the arguments of lerobot-train 0.7.0. Two parts of lerobot-train are replaced at run time, nothing in
the installed package is changed: the training sampler (task_share, start_share) and the list of cameras that are
augmented (augment_cameras). Checkpoints go to runs/<config name>_s<seed>/checkpoints/<step>/pretrained_model.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "base" in cfg:
        base = load_config(path.with_name(cfg.pop("base")))
        cfg = {**base, **cfg, "lerobot": {**base["lerobot"], **cfg.get("lerobot", {})}}
    return cfg


def expand(ranges: str) -> list[int]:
    """"0-2,5" -> [0, 1, 2, 5]"""
    out = []
    for part in "".join(ranges.split()).split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def lerobot_args(cfg: dict, name: str, seed: int) -> list[str]:
    flags = dict(cfg["lerobot"], **{"dataset.root": ROOT / cfg["dataset"], "seed": seed,
                                    "output_dir": ROOT / "runs" / name, "job_name": name})
    if "episodes" in cfg:
        flags["dataset.episodes"] = expand(cfg["episodes"])
    return [f"--{k}={v if isinstance(v, (str, Path)) else json.dumps(v)}" for k, v in flags.items()]


def augment_only(lerobot_train, cameras: list[str]) -> None:
    make_step = lerobot_train._make_image_augmentation

    def make_step_for_cameras(cfg, dataset, device, process_index):
        step = make_step(cfg, dataset, device, process_index)
        unknown = set(cameras) - set(step.image_keys)
        if unknown:
            raise ValueError(f"augment_cameras names cameras the dataset does not have: {sorted(unknown)}")
        step.image_keys = cameras
        return step

    lerobot_train._make_image_augmentation = make_step_for_cameras


def sample_by_task(lerobot_train, task_share: dict[int, float], start_share: dict | None) -> None:
    from pick_orange.sampling import TaskShareSampler

    make_dataloaders, default_sampler = lerobot_train.make_dataloaders, lerobot_train.EpisodeAwareSampler
    start = dict(start_rows=start_share["rows"], start_share=start_share["share"]) if start_share else {}

    def make_dataloaders_with_shares(cfg, dataset, eval_dataset, step, parallel_dims):
        tasks, episode_tasks = dataset.meta.tasks, dataset.meta.episodes["tasks"]
        groups = []
        for task, share in task_share.items():
            name = tasks.index[tasks["task_index"] == task][0]
            groups.append(([i for i, names in enumerate(episode_tasks) if name in names], share))
        built = []

        def sampler(*args, **kwargs):  # the training sampler is built first, the held-out one stays lerobot's
            built.append(default_sampler(*args, **kwargs) if built else TaskShareSampler(*args, groups=groups, **start, **kwargs))
            return built[-1]

        lerobot_train.EpisodeAwareSampler = sampler
        try:
            loaders = make_dataloaders(cfg, dataset, eval_dataset, step, parallel_dims)
        finally:
            lerobot_train.EpisodeAwareSampler = default_sampler
        s = built[0]
        logging.info("frames per epoch: %s, other tasks %d, all %d",
                     ", ".join(f"task {t} {n}" for t, n in zip(task_share, s.group_draws)), len(s.rest), len(s))
        return loaders

    lerobot_train.make_dataloaders = make_dataloaders_with_shares


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--seed", type=int, default=1000)
    a, extra = ap.parse_known_args()
    cfg = load_config(a.config)
    given = tuple(x.split("=", 1)[0] + "=" for x in extra)
    args = [x for x in lerobot_args(cfg, f"{a.config.stem}_s{a.seed}", a.seed) if not x.startswith(given)] + extra

    import lerobot.scripts.lerobot_train as lerobot_train

    from pick_orange import augment

    augment.register()
    if "augment_cameras" in cfg:
        augment_only(lerobot_train, cfg["augment_cameras"])
    if "task_share" in cfg:
        sample_by_task(lerobot_train, cfg["task_share"], cfg.get("start_share"))
    sys.argv = ["lerobot-train", *args]
    lerobot_train.main()


if __name__ == "__main__":
    main()
