import unittest
from copy import deepcopy
from types import SimpleNamespace

from adaptive import Planner
from autoplay import Action, Settings
from mahjong_engine import BoardState, recommend_discards
from strategy_view import strategy_text


def preview(board, action, *prompts):
    session = SimpleNamespace(planner=Planner(), settings=Settings(), prompts=prompts)
    record = SimpleNamespace(action=action, candidate=None)
    return strategy_text(board, recommend_discards(board), record, session)


class StrategyView(unittest.TestCase):
    def test_pon_preview_keeps_visible_state_and_mentions_closed_cost(self):
        board = BoardState('5z 5z 2m 3m 4m 2p 3p 4p 4s 5s 6s 2s 8s'.split())
        board.rivers[1] = ['5z']
        before = deepcopy(board)
        _, call = preview(board, Action('pon', consume=('5z', '5z'), called='5z'), 'pon', 'skip')
        self.assertIn('不鸣', call)
        self.assertIn('碰白后切', call)
        self.assertIn('失去门清', call)
        self.assertEqual(board, before)

    def test_ambiguous_pass_does_not_invent_a_call(self):
        board = BoardState('5z 5z 2m 3m 4m 2p 3p 4p 4s 5s 6s 2s 2s'.split())
        board.rivers[1], board.rivers[2] = ['5z'], ['2s']
        board.riichi[1] = True
        stance, call = preview(board, Action('skip'), 'pon', 'skip')
        self.assertIn('立直', stance)
        self.assertIn('来牌未确认', call)

    def test_concealed_kan_does_not_open_hand_or_forecast_dora(self):
        board = BoardState('1m 1m 1m 1m 4p 5p 6p 7p 8p 4s 5s 6s 2s 8s'.split())
        _, call = preview(board, Action('kan', consume=('1m',) * 4), 'kan')
        self.assertIn('补牌前', call)
        self.assertIn('不含新宝牌', call)
        self.assertNotIn('失去门清', call)
