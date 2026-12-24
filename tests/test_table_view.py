import unittest
from types import SimpleNamespace

from adaptive import Match
from mahjong_engine import BoardState, OpponentRisk, code_to_34
from table_view import settlement_text, table_details


class TableView(unittest.TestCase):
    def test_riichi_payment_and_exhaustive_draw_ranges(self):
        board = BoardState([], player_count=3, wall_remaining=9)
        match = Match((35000, 35500, 34500))
        text = settlement_text(board, match, True)
        self.assertIn('34,000 点 · 暂列第3位', text)
        self.assertIn('听牌第1～2位 / 未听第2～3位', text)
        board.riichi = [True, True, False]
        self.assertNotIn('未听', settlement_text(board, match, False))
        self.assertEqual(settlement_text(board, Match(), True), '')

    def test_sanma_dora_and_nearest_scores(self):
        board = BoardState(['9m', '0p'], player_count=3, dora_indicators=['1m', '4p', '3z'])
        board.melds[0] = [['5p'] * 3]
        board.kita[0] = 1
        rows, dora, gaps = table_details(board, Match((35000, 40000, 30000)), None)
        self.assertEqual([r[0] for r in rows], ['自家', '下家', '上家'])
        self.assertEqual(dora, '宝牌 九万 五筒 北 · 持有计6番 · 赤1 · 拔北1')
        self.assertEqual(gaps, '距上一位 5,000 · 领先下一位 5,000')

    def test_safe_tiles_are_per_seat_and_include_called_discards(self):
        board = BoardState(['0p', '2s', '2s'])
        board.called_discards[1] = ['5p']
        board.riichi[1] = True
        board.post_riichi_safe[1] = board.post_riichi_safe[2] = [code_to_34('2s')]
        candidate = SimpleNamespace(opponent_risks=[OpponentRisk(2, 42, .01, 5000, 50)])
        rows, dora, gaps = table_details(board, Match(), candidate)
        self.assertEqual(rows[1][3], '现物 赤五筒 二索')
        self.assertEqual(rows[2][3], '估计危险度 42/100 · 现物 —')
        self.assertIn('未识别', dora)
        self.assertIn('未识别', gaps)
