#!/usr/bin/env python3
# Copyright (C) 2026 YU-MUU
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare pure symbolic V4 with the neuro-symbolic seam on a 3x3 grid."""
from __future__ import annotations

import statistics

from ns.agent import NeuroSymbolicAgent
from ns.neural import Proposer
from ns.world import ACTIONS, Grid

STEPS = 30


def neighbours(pos, size=3):
    out = []
    for a, (dr, dc) in enumerate(ACTIONS):
        r = min(size - 1, max(0, pos[0] + dr))
        c = min(size - 1, max(0, pos[1] + dc))
        out.append(((r, c), a))
    return out


def bfs_action(grid, pos):
    from collections import deque
    q = deque([(pos, None)])
    seen = {pos}
    while q:
        p, first = q.popleft()
        if p == grid.goal:
            return first
        for nxt, a in neighbours(p, grid.size):
            if nxt in seen:
                continue
            seen.add(nxt)
            q.append((nxt, a if first is None else first))
    return 0


def train_imitation(prop, grid, rounds=30):
    cells = [(r, c) for r in range(grid.size) for c in range(grid.size)]
    for _ in range(rounds):
        for pos in cells:
            prop.imitate(pos, set(), bfs_action(grid, pos))


def episode(agent, grid, neural: bool, greedy=False):
    pos = (0, 0)
    agent.observe(pos, grid.observe(pos))
    v4_before = agent.j.reward_total()
    for step in range(STEPS):
        if pos == grid.goal:
            break
        if neural:
            a, source, _p = agent.act(pos, greedy=greedy)
        else:
            a = agent.symbolic_action(pos)
            source = "symbolic"
            if a is None:
                break                      # pure V4: no record-backed move
        prev = pos
        pos, obs = grid.step(pos, a)
        agent.observe(pos, obs)
        if neural:
            v4_delta = agent.j.reward_total() - v4_before
            v4_before = agent.j.reward_total()
            predicted = ("resolution" if v4_delta >= 2.0 else
                         "contradiction" if v4_delta <= -1.0 else None)
            if source == "neural":
                agent.write_back(prev, a, predicted)
            elif source == "method":
                agent.note_method_use(v4_delta)
            reward = -0.02 + (1.0 if pos == grid.goal else 0.0) + 0.05 * v4_delta
            agent.learn(prev, set(agent.visited), a, reward)
    gaps = len(agent.j.open_gaps())
    closed = sum(1 for e in agent.j.record.of("reward")
                 if e.note == "resolution")
    contradictions = sum(1 for e in agent.j.record.of("reward")
                         if e.note == "contradiction")
    return {"reached": pos == grid.goal, "steps": step + 1,
            "cells": len(agent.visited), "gaps": gaps, "closed": closed,
            "contradictions": contradictions,
            "neural_moves": agent.neural_moves,
            "symbolic_moves": agent.symbolic_moves}


def run(label, neural, prop=None, seeds=20, greedy=False):
    rows = []
    grid = Grid()
    for s in range(seeds):
        p = prop or Proposer(seed=s)
        ag = NeuroSymbolicAgent(p, seed=s)
        rows.append(episode(ag, grid, neural, greedy))
    reached = sum(1 for r in rows if r["reached"])
    return {"label": label,
            "reached": reached, "of": seeds,
            "steps": statistics.mean(r["steps"] for r in rows),
            "cells": statistics.mean(r["cells"] for r in rows),
            "gaps": statistics.mean(r["gaps"] for r in rows),
            "closed": statistics.mean(r["closed"] for r in rows),
            "contradictions": sum(r["contradictions"] for r in rows),
            "neural": statistics.mean(r["neural_moves"] for r in rows),
            "symbolic": statistics.mean(r["symbolic_moves"] for r in rows)}


def main() -> None:
    grid = Grid()
    pure = run("pure V4 (no neural)", neural=False, seeds=20)

    random_rows = [run("...", True, Proposer(seed=s), seeds=1) for s in range(20)]
    trained = Proposer(seed=0)
    train_imitation(trained, grid)
    trained_rows = [run("...", True, trained, seeds=1, greedy=True)
                    for _ in range(20)]

    def agg(rows, label):
        n = len(rows)
        return {"label": label,
                "reached": sum(r["reached"] for r in rows), "of": n,
                "steps": sum(r["steps"] for r in rows) / n,
                "cells": sum(r["cells"] for r in rows) / n,
                "gaps": sum(r["gaps"] for r in rows) / n,
                "closed": sum(r["closed"] for r in rows) / n,
                "contradictions": sum(r["contradictions"] for r in rows),
                "neural": sum(r["neural"] for r in rows) / n,
                "symbolic": sum(r["symbolic"] for r in rows) / n}

    rows = [pure, agg(random_rows, "NS + random proposer"),
            agg(trained_rows, "NS + imitation proposer")]
    print(f"{'run':28s} {'reached':>8s} {'steps':>6s} {'cells':>6s} "
          f"{'gaps':>5s} {'closed':>6s} {'contr':>5s} {'neural':>6s} {'sym':>5s}")
    for r in rows:
        print(f"{r['label']:28s} {r['reached']:>4d}/{r['of']:<3d} "
              f"{r['steps']:6.1f} {r['cells']:6.1f} {r['gaps']:5.1f} "
              f"{r['closed']:6.1f} {r['contradictions']:5d} "
              f"{r['neural']:6.1f} {r['symbolic']:5.1f}")


if __name__ == "__main__":
    main()
