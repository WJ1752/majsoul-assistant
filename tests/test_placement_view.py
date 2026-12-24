import unittest

from adaptive import Match
from mahjong_engine import BoardState
from placement_view import placement_text


class PlacementView(unittest.TestCase):
    def test_direct_hit_must_pass_and_not_tie(self):
        board = BoardState([], seat_wind='南')
        result = placement_text(board, Match((24000, 26000, 30000, 20000)))
        self.assertIn('直击下家 1,300', result)
        self.assertIn('荣和他家 2,300', result)
        self.assertIn('自摸 2,000', result)

    def test_sanma_dealer_payment_and_table_bonus(self):
        board = BoardState([], player_count=3, seat_wind='南', honba=1, riichi_sticks=1)
        result = placement_text(board, Match((33000, 35400, 35600)))
        self.assertIn('自摸 2,300', result)
        self.assertIn('直击下家 2,200', result)
        result = placement_text(board, Match((33000, 35600, 35400)))
        self.assertIn('自摸 2,000', result)

    def test_unknown_and_tied(self):
        board = BoardState([])
        self.assertIn('点数确认', placement_text(board, Match()))
        self.assertIn('庄闲未确认', placement_text(board, Match((23000, 25000, 24000, 28000))))
        self.assertIn('并列', placement_text(board, Match((25000,) * 4)))
