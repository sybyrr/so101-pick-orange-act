"""Serve a trained policy to the simulator. Runs in the training environment (Python 3.12, lerobot 0.7.0).

    python sim/policy_server.py --policy <checkpoint>                              # one policy
    python sim/policy_server.py --policy <checkpoint> --recovery <checkpoint>      # the Teacher

<checkpoint> is runs/<name>/checkpoints/040000/pretrained_model, or pretrained_model_ema for the averaged weights.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from bridge import PORT, listen, pack, unpack  # noqa: E402

from pick_orange.teacher import Teacher  # noqa: E402


class ActPolicy:
    """an ACT checkpoint with its normalization: joints and images in, a chunk of joint targets out"""

    def __init__(self, checkpoint: Path, device: str):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        cfg.device = device
        self.policy = ACTPolicy.from_pretrained(checkpoint, config=cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=str(checkpoint), preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.image_keys = [k for k, f in cfg.input_features.items() if f.type.name == "VISUAL"]
        self.info = {"checkpoint": str(checkpoint), "chunk_size": cfg.chunk_size,
                     "cameras": [k.split(".")[-1] for k in self.image_keys]}

    def reset(self) -> None:
        self.policy.reset()

    @torch.no_grad()
    def infer(self, joints: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        obs = {"observation.state": torch.from_numpy(np.asarray(joints, dtype=np.float32))}
        for key, camera in zip(self.image_keys, self.info["cameras"]):
            obs[key] = torch.from_numpy(images[camera]).permute(2, 0, 1).float().div(255.0)
        return self.post(self.policy.predict_action_chunk(self.pre(obs)))[0].float().numpy()


def answer(policy, message: dict) -> dict:
    if message["cmd"] == "hello":
        return policy.info
    if message["cmd"] == "reset":
        policy.reset()
        return {}
    actions = policy.infer(unpack(message["joints"]), {k: unpack(v) for k, v in message["images"].items()})
    return {"actions": pack(actions.astype(np.float32))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, type=Path)
    ap.add_argument("--recovery", type=Path, help="second policy that takes over when the arm has stalled")
    ap.add_argument("--no_free_spot", action="store_true", help="Teacher without the rule that needs the camera map")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    policy = ActPolicy(a.policy, a.device)
    if a.recovery:
        policy = Teacher(policy, ActPolicy(a.recovery, a.device), free_spot=not a.no_free_spot)
    with listen(a.host, a.port) as listener:
        logging.info("serving %s on port %d", policy.info, a.port)
        while True:
            with listener.accept() as conn:
                try:
                    while True:
                        message = conn.recv()
                        try:
                            conn.send(answer(policy, message))
                        except Exception as e:  # tell the simulator, keep serving
                            logging.exception("request failed")
                            conn.send({"error": f"{type(e).__name__}: {e}"})
                except (EOFError, ConnectionResetError):
                    logging.info("simulator disconnected")


if __name__ == "__main__":
    main()
