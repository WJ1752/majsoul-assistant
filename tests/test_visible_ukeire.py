import unittest

from mahjong_engine import BoardState, code_to_34, recommend_discards


class VisibleUkeire(unittest.TestCase):
    def test_sanma_opponent_kan_exhausts_one_side_of_riichi_wait(self):
        board = BoardState('4p 0p 7p 8p 9p 2s 3s 4s 5s 6s 7s 1z 1z 2s'.split(), player_count=3)
        board.melds[2] = [['6p'] * 4]
        advice = recommend_discards(board)
        cut = next(c for c in advice.candidates if c.code == '2s')
        self.assertEqual(advice.visible34[code_to_34('6p')], 4)
        self.assertEqual(cut.ukeire_tiles, [(code_to_34('3p'), 4)])
        self.assertEqual((cut.shanten, cut.ukeire, cut.route_ukeire), (0, 4, 4))

        board.rivers[0].append(board.hand.pop())
        board.riichi[0] = True
        current = recommend_discards(board)
        self.assertEqual((current.current_shanten, current.current_ukeire), (0, 4))

    def test_red_and_regular_fives_share_four_copies_across_visible_sources(self):
        board = BoardState('3p 4p 7p 8p 9p 1s 2s 3s 7s 8s 9s 2z 2z 0p'.split(),
                           player_count=3, dora_indicators=['5p'])
        board.rivers[1] = ['5p', '2p']
        advice = recommend_discards(board)
        cut = next(c for c in advice.candidates if c.code == '0p')
        # The discarded red five stays visible alongside the indicator and river five.
        self.assertEqual(cut.ukeire_tiles, [(code_to_34('2p'), 3), (code_to_34('5p'), 1)])
        self.assertEqual(cut.ukeire, 4)
        self.assertTrue(cut.furiten)
