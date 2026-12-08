# Copyright (C) 2026 YU-MUU
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A 3x3 grid with one goal. Cells are distinct byte observations."""
from __future__ import annotations

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # N E S W
NAMES = ["N", "E", "S", "W"]


class Grid:
    def __init__(self, size: int = 3, goal=(2, 2)):
        self.size = size
        self.goal = goal

    def step(self, pos, action: int):
        dr, dc = ACTIONS[action]
        r = min(self.size - 1, max(0, pos[0] + dr))
        c = min(self.size - 1, max(0, pos[1] + dc))
        return (r, c), self.observe((r, c))

    def observe(self, pos) -> bytes:
        tag = b":goal" if pos == self.goal else b""
        return f"cell:{pos[0]},{pos[1]}".encode() + tag
