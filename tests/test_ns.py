# Copyright (C) 2026 YU-MUU
# SPDX-License-Identifier: AGPL-3.0-or-later
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ns.agent import NeuroSymbolicAgent
from ns.neural import Proposer
from ns.world import Grid


class SeamTest(unittest.TestCase):
    def setUp(self):
        self.g = Grid()
        self.ag = NeuroSymbolicAgent(Proposer(seed=0), seed=0)

    def test_start_is_a_gap_and_no_symbolic_move(self):
        kind = self.ag.observe((0, 0), self.g.observe((0, 0)))
        self.assertEqual(kind, "gap")
        self.assertIsNone(self.ag.symbolic_action((0, 0)))

    def test_revisit_closes_gap_and_earns_two(self):
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        self.ag.observe((0, 1), self.g.observe((0, 1)))
        before = self.ag.j.reward_total()
        # go back to the still-open start cell
        a = self.ag.symbolic_action((0, 1))
        self.assertEqual(a, 3)  # west
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        self.assertEqual(self.ag.j.reward_total() - before, 2.0)

    def test_neural_is_only_used_when_no_open_cell_is_adjacent(self):
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        a, source, p = self.ag.act((0, 0))
        self.assertEqual(source, "neural")
        self.assertIsNotNone(p)

    def test_hypothesis_is_recorded_but_not_a_claim(self):
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        self.ag.act((0, 0))
        hyps = self.ag.j.record.of("hypothesis")
        self.assertEqual(len(hyps), 1)
        self.assertEqual(hyps[0].value["source"], "neural")
        self.assertEqual(len(self.ag.j.claims), 0)

    def test_no_probability_in_a_or_n_records(self):
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        for _ in range(5):
            self.ag.act((0, 0))
        for rec in self.ag.j.recs.values():
            text = repr(rec.key) + repr(rec.grounds)
            self.assertNotIn("prob", text.lower())
            self.assertNotIn("confidence", text.lower())

    def test_imitation_reaches_goal(self):
        from run_ns_grid import train_imitation, episode
        p = Proposer(seed=0)
        train_imitation(p, self.g)
        ag = NeuroSymbolicAgent(p, seed=0)
        out = episode(ag, self.g, neural=True, greedy=True)
        self.assertTrue(out["reached"])
        self.assertGreaterEqual(out["cells"], 3)

    def test_write_back_adopts_a_method(self):
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        m = self.ag.write_back((0, 0), 1, "resolution")
        self.assertEqual(m.predicted, "resolution")
        self.assertEqual(m.source, "neural")
        self.assertEqual(self.ag.book.value(m), 2.0)
        self.assertIn(m, self.ag.book.methods.values())
        self.assertTrue(self.ag.j.record.of("method_learned"))

    def test_learned_method_is_used_by_the_symbolic_side(self):
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        self.ag.write_back((0, 0), 1, "resolution")
        self.assertEqual(self.ag.method_action((0, 0)), 1)
        self.ag.demote_last()
        self.assertIsNone(self.ag.method_action((0, 0)))

    def test_method_use_records_and_retires_on_miss(self):
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        self.ag.write_back((0, 0), 1, "resolution")
        self.assertEqual(self.ag.method_action((0, 0)), 1)
        self.ag.note_method_use(0.0)
        self.assertTrue(self.ag.j.record.of("method_used"))
        self.assertTrue(self.ag.j.record.of("method_retired"))
        self.assertIsNone(self.ag.method_action((0, 0)))

    def test_method_use_with_two_keeps_method(self):
        self.ag.observe((0, 0), self.g.observe((0, 0)))
        self.ag.write_back((0, 0), 1, "resolution")
        self.assertEqual(self.ag.method_action((0, 0)), 1)
        self.ag.note_method_use(2.0)
        self.assertTrue(self.ag.j.record.of("method_used"))
        self.assertFalse(self.ag.j.record.of("method_retired"))
        self.assertEqual(self.ag.method_action((0, 0)), 1)

    def test_pure_symbolic_is_stuck_at_start(self):
        from run_ns_grid import episode
        ag = NeuroSymbolicAgent(Proposer(seed=0), seed=0)
        out = episode(ag, self.g, neural=False)
        self.assertFalse(out["reached"])
        self.assertEqual(out["cells"], 1)


if __name__ == "__main__":
    unittest.main()
