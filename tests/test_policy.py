import unittest
from adaptive import Planner

import discard_policy
import mahjong_engine as engine
from test_risk_model import game
from train_risk import samples


class Policy(unittest.TestCase):
    def test_sanma_adjustment_is_bounded_and_preserves_planner(self):
        board = engine.BoardState('1p 1p 1p 4p 4p 5p 7p 2s 4s 6s 7s 5z 5z 6s'.split(), player_count=3)
        advice = engine.recommend_discards(board)
        Planner().apply(board, advice, -1)
        before = [c.adaptive_score for c in advice.candidates]
        Planner(policies={3: [100.]}).apply(board, advice, -1)
        self.assertIn('3人候选模型', advice.plan)
        for c, old in zip(advice.candidates, before):
            self.assertAlmostEqual(c.adaptive_score, old + 24)

    def test_decision_precedes_discard_and_result(self):
        def check(board, chosen):
            self.assertEqual(chosen, '0p')
            self.assertIn(chosen, board.hand)
            self.assertEqual(board.scores, [25000]*4)
            self.assertFalse(any(board.rivers))
            advice = engine.recommend_discards(board)
            trees = [[14, .5, -1., 1.]]
            discard_policy.rerank(board, advice, trees)
            self.assertEqual(advice.adaptive_best.code, '0p')
            return [chosen]

        self.assertEqual(samples(game(), check), ['0p'])

    def test_does_not_override_sanma_or_riichi(self):
        for players, ready in [(3, False), (4, True)]:
            board = engine.BoardState([], player_count=players, riichi=[ready]*4)
            discard_policy.rerank(board, None, None)
