import unittest
from types import SimpleNamespace

from autoplay import Action
from candidate_view import candidate_rows, hand_details
from mahjong_engine import BoardState, recommend_discards


class CandidateView(unittest.TestCase):
    def test_only_rank_legal_policy_tiles_and_show_furiten_after_red_discard(self):
        board = BoardState('3p 4p 7p 8p 9p 1s 2s 3s 7s 8s 9s 2z 2z 0p'.split(), player_count=3)
        advice = recommend_discards(board)
        by_code = {c.code: c for c in advice.candidates}
        for tile, probability in [('3p', .2), ('0p', .5), ('9s', .05), ('2z', .25)]:
            by_code[tile].policy_probability = probability
        record = SimpleNamespace(action=Action('discard', '0p'), candidate=by_code['0p'])
        rows = candidate_rows(advice, record)
        self.assertEqual([r[0] for r in rows], ['赤五筒', '南', '三筒'])
        self.assertEqual(candidate_rows(advice, None), [])
        detail, _, warning = hand_details(board, advice, record)
        self.assertIn('五筒×3', detail)
        self.assertIn('振听', warning)

    def test_waiting_shows_exhausted_side_and_ron_options(self):
        board = BoardState('1m 1m 1p 2p 3p 0s 6s 7s 2s 3s 5z 5z 5z'.split(), seat_wind='南')
        board.melds[1] = [['1s'] * 4]
        detail, tags, ron = hand_details(board, recommend_discards(board), None)
        self.assertIn('一索×0', detail)
        self.assertIn('四索×4', detail)
        self.assertIn('役牌', tags)
        self.assertIn('默听 2,600', ron)
        self.assertIn('立直 5,200', ron)
