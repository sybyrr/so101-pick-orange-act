"""Random affine augmentation that fills the uncovered border by mirroring the image.

lerobot's RandomAffine fills the border with one colour. Such a band never appears at test time, and its width tells
the model how far the image was moved.
"""

from __future__ import annotations

from typing import Any

import torch
from lerobot.transforms import transforms as lerobot_transforms
from torch import Tensor


class RandomAffineReflect(lerobot_transforms.BatchedRandomAffine):
    def transform(self, frames: Tensor, params: dict[str, Any]) -> Tensor:
        batch, num_frames, channels, height, width = frames.shape
        center = torch.zeros(batch, 2, device=frames.device)
        if self.center is not None:
            center[:, 0] = self.center[0] - width * 0.5
            center[:, 1] = self.center[1] - height * 0.5
        theta = lerobot_transforms.inverse_affine_matrix_batched(
            params["angle"], params["translate"], params["scale"], params["shear"], center
        )
        grid = lerobot_transforms.affine_grid_batched(theta.to(frames.dtype), height, width)
        flat = frames.reshape(batch, num_frames * channels, height, width)
        flat = torch.nn.functional.grid_sample(
            flat, grid, mode=self.interpolation, padding_mode="reflection", align_corners=False
        )
        return flat.reshape(batch, num_frames, channels, height, width)


def register() -> None:
    """Make the name RandomAffineReflect available to --dataset.image_transforms.tfs (GPU backend)."""
    lerobot_transforms._BATCHED_TRANSFORMS["RandomAffineReflect"] = RandomAffineReflect
