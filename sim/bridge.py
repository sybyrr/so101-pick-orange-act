"""Connection between the policy server and the simulator, which need different Python environments.

lerobot 0.7.0 needs Python 3.12, Isaac Sim 5.1 needs 3.11. Messages are dicts of plain Python values; arrays travel as
bytes with their type and shape, because pickled arrays of numpy 1 and 2 are not interchangeable.
"""

from __future__ import annotations

from multiprocessing.connection import Client, Listener
from typing import Any

import numpy as np

PORT = 5765
AUTHKEY = b"pick-orange"


def pack(a: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape), "data": a.tobytes()}


def unpack(d: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(d["data"], dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()


def listen(host: str, port: int) -> Listener:
    return Listener((host, port), authkey=AUTHKEY)


class PolicyClient:
    """used by the simulator"""

    def __init__(self, host: str = "127.0.0.1", port: int = PORT):
        self.conn = Client((host, port), authkey=AUTHKEY)
        self.info = self._call(cmd="hello")

    def _call(self, **message) -> dict[str, Any]:
        self.conn.send(message)
        reply = self.conn.recv()
        if "error" in reply:
            raise RuntimeError(f"policy server: {reply['error']}")
        return reply

    def reset(self) -> None:
        self._call(cmd="reset")

    def infer(self, joints: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        """joints: (6,) in lerobot units, images: {camera: (H, W, 3) uint8} -> (chunk, 6) joint targets"""
        reply = self._call(cmd="infer", joints=pack(np.asarray(joints, dtype=np.float32)),
                           images={k: pack(v) for k, v in images.items()})
        return unpack(reply["actions"])

    def close(self) -> None:
        self.conn.close()
