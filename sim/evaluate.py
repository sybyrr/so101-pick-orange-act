"""Evaluate the policy of a running policy server. Runs in the Isaac Sim environment.

    python sim/evaluate.py --episodes 50 --seed 61000 --out results/teacher.jsonl

The same seed gives the same layouts, so two policies can be compared layout by layout (scripts/summarize.py).
"""

import argparse
import json
import multiprocessing
import sys
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rollout import Policy, Sim, Video, launch, run_episode

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=61000)
    ap.add_argument("--out", type=Path, required=True, help="one line per episode is added to this file")
    ap.add_argument("--video_dir", type=Path, help="write ep###.mp4 here (needs ffmpeg)")
    args, app = launch(ap)

    from bridge import PolicyClient

    sim, client = Sim(args.seed, args.device), PolicyClient(port=args.port)
    policy, successes = Policy(sim, client), 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.video_dir:
        args.video_dir.mkdir(parents=True, exist_ok=True)
    for episode in range(1, args.episodes + 1):
        video = Video(args.video_dir / f"ep{episode:03d}.mp4") if args.video_dir else None
        record = dict(policy=client.info, seed=args.seed, episode=episode) | run_episode(sim, policy, video)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        successes += record["success"]
        print(f"episode {episode}: {'success' if record['success'] else 'failure'} after {record['steps']} steps, "
              f"{record['placed']} oranges in the plate -> {successes}/{episode}", flush=True)
    client.close()
    sim.env.close()  # without this Isaac Sim does not exit
    app.close()
