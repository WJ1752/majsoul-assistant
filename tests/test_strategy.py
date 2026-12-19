"""Offline sanma strategy checks with known wait counts."""
import unittest
from unittest.mock import patch

from autoplay import Action, Settings, decide
from mahjong_engine import BoardState, code_to_34, recommend_discards


READY = '1m 1m 1p 2p 3p 5s 6s 7s 2s 3s 5z 5z 5z 7z'


def candidate(advice, code):
    return next(c for c in advice.candidates if c.code == code)


class Strategy(unittest.TestCase):
    def test_ron_value_stacks_dora_kita_and_dealer(self):
        board = BoardState(READY.split(), player_count=3, seat_wind='西',
                           dora_indicators=['4s', '4s', '3z'])
        board.kita[1:3] = [1, 1]
        board.riichi[1:3] = [True, True]
        with patch('risk_model.load', return_value=None):
            result = candidate(recommend_discards(board), '5s')
        dealer, other = result.opponent_risks
        self.assertEqual((dealer.seat, other.seat), (1, 2))
        self.assertEqual(other.ron_points, 5200 + 1300 * 4)
        self.assertEqual(dealer.ron_points, other.ron_points * 1.5)
        self.assertEqual(result.deal_in_points, round(dealer.loss + other.loss))

    def test_genbutsu_only_cancels_risk_against_that_opponent(self):
        board = BoardState(READY.split(), player_count=4)
        board.rivers[1].append('5s')
        board.riichi[1:3] = [True, True]
        result = candidate(recommend_discards(board), '5s')
        safe, riichi, quiet = result.opponent_risks
        self.assertEqual((safe.exposure, safe.ron_points, safe.loss), (0, 0, 0))
        self.assertGreater(riichi.ron_points, quiet.ron_points)
        self.assertGreater(riichi.loss, quiet.loss)
        self.assertGreater(quiet.loss, 0)

    def test_exhausted_side_still_causes_furiten(self):
        board = BoardState(READY.split(), player_count=3)
        board.rivers[0] = ['1s']
        board.rivers[1] = ['1s'] * 3
        advice = recommend_discards(board)
        wait = candidate(advice, '7z')
        self.assertEqual(wait.ukeire_tiles, [(code_to_34('4s'), 4)])
        self.assertTrue(wait.furiten)
        self.assertFalse(advice.can_riichi)
        self.assertIsNone(advice.riichi_eff_best)

    def test_discarding_a_winning_tile_creates_furiten(self):
        board = BoardState(READY.replace('7z', '1s').split(), player_count=3)
        advice = recommend_discards(board)
        self.assertEqual(advice.current_shanten, -1)
        self.assertTrue(candidate(advice, '1s').furiten)
        self.assertFalse(advice.can_riichi)
        self.assertEqual(board.rivers[0], [])

    def test_dead_wait_does_not_trigger_riichi(self):
        board = BoardState(READY.split(), player_count=3)
        board.rivers[1] = ['1s'] * 4
        board.rivers[2] = ['4s'] * 4
        advice = recommend_discards(board)
        dead = candidate(advice, '7z')
        self.assertFalse(dead.furiten)
        self.assertEqual(dead.ukeire, 0)
        self.assertFalse(advice.can_riichi)
        self.assertIsNone(advice.riichi_points_best)
        self.assertNotEqual(advice.balanced_best, dead)

    def test_stacked_dora_aka_open_dragons_and_north(self):
        board = BoardState('1p 2p 3p 4s 5s 6s 2s 3s 0p 5p 7z'.split(), player_count=3,
                           dora_indicators=['4p', '4p', '7z', '3z'])
        board.melds[0] = [['5z'] * 3]
        board.kita[0] = 1
        advice = recommend_discards(board)
        # Two fives x2, red x1, white x3, North x2, dragon triplet x1.
        self.assertEqual(advice.confirmed_han, 11)
        self.assertTrue(advice.expected_han_range.startswith('11~'))
        self.assertIn('役牌', candidate(advice, '7z').yaku_tags)
        for code, dora in [('7z', 10), ('5p', 8), ('0p', 7)]:
            self.assertIn(f'宝牌×{dora}', candidate(advice, code).yaku_tags)
        board.hand.pop()
        self.assertEqual(recommend_discards(board).confirmed_han, 11)

    def test_simulated_draw_is_no_longer_in_the_wall(self):
        board = BoardState('1p 2p 3p 1s 2s 3s 7s 8s 9s 1z 2z 3z 3z 6z'.split(), player_count=3)
        advice = recommend_discards(board)
        discard = candidate(advice, '6z')
        self.assertEqual(discard.ukeire, 8)
        # Six East/South draws give a four-copy double pair wait. Two West
        # draws complete a triplet and leave a three-copy single wait.
        self.assertEqual(discard.two_step_score, (6 * 4 + 2 * 3) / 8)
        self.assertEqual(advice.visible34[code_to_34('1z')], 1)

    def test_early_width_yields_to_riichi_defense(self):
        board = BoardState('1s 2s 3s 2s 2s 2s 3p 4p 5p 9p 9p 1p 2p 7p'.split(), player_count=3,
                           dora_indicators=['4z'], rivers=['6s 4s 5z 4s'.split(), '2p 7s 3s 4p'.split(),
                                                          '1p 4z 6p 5p'.split(), []])
        advice = recommend_discards(board)
        self.assertEqual(advice.balanced_best.code, '7p')
        self.assertEqual(advice.balanced_best.ukeire, 6)
        self.assertEqual(decide(board, advice, {'riichi', 'skip'}, Settings()), Action('riichi', '7p'))
        board.riichi[2] = True
        advice = recommend_discards(board)
        self.assertEqual(advice.balanced_best.code, '1p')
        self.assertLess(advice.balanced_best.danger, candidate(advice, '7p').danger)

    def test_furiten_does_not_receive_extra_ron_weight(self):
        board = BoardState('3s 4s 5s 5p 6p 7p 7p 8p 9p 3s 3s 2s 3s 9m'.split(), player_count=3,
                           dora_indicators=['6z'], rivers=['9s 1s 6s 1s'.split(), '3p 9m 5z 6s'.split(),
                                                          '6p 1z 4p 7s'.split(), []])
        advice = recommend_discards(board)
        self.assertTrue(candidate(advice, '9m').furiten)
        self.assertEqual(advice.balanced_best.code, '2s')
        self.assertFalse(advice.balanced_best.furiten)
        self.assertEqual(advice.riichi_eff_best.code, '2s')
