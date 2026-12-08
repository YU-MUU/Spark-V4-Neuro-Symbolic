# Copyright (C) 2026 YU-MUU
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A tiny linear proposer. Probabilities are used only to rank proposals.

Nothing in here writes a probability into the V4 store: the caller passes the
chosen action, and V4 records only that action and its outcome.
"""
from __future__ import annotations

import numpy as np

from .world import ACTIONS


class Proposer:
    def __init__(self, size: int = 3, seed: int = 0):
        self.size = size
        self.n_feat = size * size * 2 + 1
        self.w = np.zeros((self.n_feat, len(ACTIONS)))
        self.rng = np.random.default_rng(seed)

    def features(self, pos, visited) -> np.ndarray:
        f = np.zeros(self.n_feat)
        f[pos[0] * self.size + pos[1]] = 1.0
        for r, c in visited:
            f[self.size * self.size + r * self.size + c] = 1.0
        f[-1] = 1.0
        return f

    def probs(self, pos, visited) -> np.ndarray:
        z = self.features(pos, visited) @ self.w
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def propose(self, pos, visited, greedy: bool = False):
        p = self.probs(pos, visited)
        a = int(np.argmax(p)) if greedy else int(self.rng.choice(len(p), p=p))
        return a, p

    def update(self, pos, visited, action: int, reward: float, lr: float = 0.05):
        p = self.probs(pos, visited)
        grad = -p
        grad[action] += 1.0
        self.w += lr * reward * np.outer(self.features(pos, visited), grad)

    def imitate(self, pos, visited, action: int, lr: float = 0.2):
        """Supervised warm start: learn an action label, still only a proposal."""
        p = self.probs(pos, visited)
        grad = -p
        grad[action] += 1.0
        self.w += lr * np.outer(self.features(pos, visited), grad)
