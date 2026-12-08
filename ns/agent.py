# Copyright (C) 2026 YU-MUU
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The seam: symbolic first, neural only when no record-backed move exists."""
from __future__ import annotations

from Body.core import Judgment, Method, MethodBook

from .neural import Proposer
from .world import ACTIONS


class NeuroSymbolicAgent:
    def __init__(self, neural: Proposer, seed: int = 0):
        self.j = Judgment()
        self.neural = neural
        self.book = MethodBook(self.j.record)
        self.learned = {}          # (pos, action) -> Method
        self.last_method = None
        self.visited = {}          # (r,c) -> record id
        self.open_cells = set()    # cells whose gap is still open
        self.t = 0
        self.neural_moves = 0
        self.symbolic_moves = 0
        self.hypotheses = 0

    def observe(self, pos, obs: bytes):
        kind, rec = self.j.judge_part("P", self.t, f"cell_{pos[0]}_{pos[1]}", obs)
        self.t += 1
        if pos not in self.visited:
            self.visited[pos] = rec if kind != "gap" else rec.id
        if kind == "gap":
            self.open_cells.add(pos)
        elif pos in self.open_cells:
            self.open_cells.discard(pos)   # revisit closed the gap (+2)
        return kind

    def symbolic_action(self, pos):
        """Any adjacent cell already in the store is a record-backed move."""
        for a, (dr, dc) in enumerate(ACTIONS):
            nxt = (min(2, max(0, pos[0] + dr)), min(2, max(0, pos[1] + dc)))
            if nxt == pos:
                continue          # walking into a wall is not a record-backed move
            if nxt in self.open_cells:
                return a
        return None

    def method_action(self, pos):
        """A method learned from an earlier neural hypothesis at this cell."""
        cands = [m for (p, _a), m in self.learned.items()
                 if p == pos and self.book.value(m) > 0]
        if not cands:
            return None
        best = max(cands, key=self.book.value)
        self.last_method = best
        return best.action

    def act(self, pos, greedy: bool = False):
        a = self.symbolic_action(pos)
        if a is not None:
            self.symbolic_moves += 1
            return a, "symbolic", None
        a = self.method_action(pos)
        if a is not None:
            self.symbolic_moves += 1
            return a, "method", None
        a, p = self.neural.propose(pos, set(self.visited), greedy=greedy)
        self.neural_moves += 1
        self.hypotheses += 1
        self.j.record.add("hypothesis", str(a), self.t,
                          value={"source": "neural"})
        return a, "neural", p

    def note_method_use(self, delta: float):
        """One use, one explicit record; a use without +2 retires the method."""
        m = self.last_method
        if m is None:
            return
        self.j.record.add("method_used", m.id, self.t,
                          value={"v4_delta": delta, "predicted": m.predicted})
        if delta < 2.0:
            m.predicted = None
            self.j.record.add("method_retired", m.id, self.t,
                              value={"reason": "no_resolution_on_use"})

    def demote_last(self):
        """Compatibility alias: retirement on a use without +2."""
        m = self.last_method
        if m is not None:
            m.predicted = None
            self.j.record.add("method_retired", m.id, self.t,
                              value={"reason": "no_resolution_on_use"})

    def learn(self, pos, visited, action, reward):
        self.neural.update(pos, visited, action, reward)

    def write_back(self, pos, action, predicted):
        """The hypothesis becomes a record-backed method at this cell.

        predicted is the judged event kind (resolution / contradiction / None),
        never a probability. The method's value is computed by reward(), exactly
        like every other method.
        """
        mid = f"neural:{pos[0]},{pos[1]}:{action}"
        m = Method(mid, action, gap_id="", judged="A",
                   predicted=predicted, reason="observed after hypothesis",
                   source="neural")
        self.book.adopt([m])
        self.learned[(pos, action)] = m
        self.j.record.add("method_learned", mid, self.t,
                          value={"predicted": predicted, "source": "neural"})
        return m
