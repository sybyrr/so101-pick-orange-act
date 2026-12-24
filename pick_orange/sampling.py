"""Training sampler that keeps some tasks at a fixed share of every epoch.

lerobot draws every frame once per epoch, so the correction segments, which are short and few, would hardly be seen.
Here the tasks without a share are drawn once per epoch, and every other group contributes a fresh random subset of the
size its share asks for (with whole extra passes when it has too few frames).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch
from lerobot.datasets.sampler import EpisodeAwareSampler


def draw(positions: np.ndarray, n: int, generator: torch.Generator) -> np.ndarray:
    """n random elements; none is repeated before all have been used"""
    passes = -(-n // len(positions))
    order = torch.cat([torch.randperm(len(positions), generator=generator) for _ in range(passes)])[:n]
    return positions[order.numpy()]


class TaskShareSampler(EpisodeAwareSampler):
    def __init__(self, dataset_from_indices, dataset_to_indices, *, groups: Sequence[tuple[Sequence[int], float]],
                 start_rows: int = 0, start_share: float = 0.0, **kwargs):
        """groups: (episode indices, share of the epoch) pairs, shares summing to less than 1.

        start_share of the draws of the remaining episodes come from their first start_rows frames.
        """
        super().__init__(dataset_from_indices, dataset_to_indices, **{**kwargs, "shuffle": True})
        first, end = np.asarray(dataset_from_indices), np.asarray(dataset_to_indices)
        lengths = np.diff(self._cum_lengths, prepend=0)
        frame = np.concatenate([np.arange(s, s + n) for s, n in zip(self._starts, lengths)])  # sampler position -> frame

        group_of = np.full(int(end.max()), -1)
        for g, (episodes, _) in enumerate(groups):
            for e in episodes:
                group_of[first[e]:end[e]] = g
        group_of = group_of[frame]
        self.group_positions = [np.flatnonzero(group_of == g) for g in range(len(groups))]
        self.rest = np.flatnonzero(group_of == -1)

        shares = [share for _, share in groups]
        if min(shares) <= 0 or sum(shares) >= 1:
            raise ValueError(f"shares must be positive and sum to less than 1, got {shares}")
        if not len(self.rest) or not all(len(p) for p in self.group_positions):
            raise ValueError("every group and the remaining tasks need at least one training frame")
        epoch = len(self.rest) / (1 - sum(shares))
        self.group_draws = [round(epoch * share) for share in shares]

        is_start = np.zeros(int(end.max()), dtype=bool)
        for a, b in zip(first, end):
            is_start[a:min(a + start_rows, b)] = True
        self.rest_starts = self.rest[is_start[frame[self.rest]]]
        self.start_draws = round(len(self.rest) * start_share)

    def _iter_epoch(self, epoch: int, start: int) -> Iterator[int]:
        g = self._epoch_generator(epoch)
        parts = [self.rest]
        if self.start_draws:
            parts = [draw(self.rest_starts, self.start_draws, g), draw(self.rest, len(self.rest) - self.start_draws, g)]
        parts += [draw(p, n, g) for p, n in zip(self.group_positions, self.group_draws)]
        positions = np.concatenate(parts)
        for k in positions[torch.randperm(len(positions), generator=g).numpy()][start:]:
            yield self._frame_index(int(k))

    def __len__(self) -> int:
        return len(self.rest) + sum(self.group_draws)
