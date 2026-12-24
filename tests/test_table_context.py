import unittest
from unittest.mock import patch

import numpy as np

import table_context as tc
from hand_rules import Rules
from autoplay import Action, counts
from autoplay_session import defensive_discard
from mahjong_engine import BoardState, _estimate_hand_value, recommend_discards
from match_state import RoundTracker


class DefensiveDiscardTests(unittest.TestCase):
    def setUp(self):
        # East 2, turn 240. The seven-pairs wait has only three live copies.
        self.board = BoardState(
            '9m 9m 3p 3p 8p 8p 3s 4s 7s 8s 8s 2z 2z 4s'.split(), ['1z'],
            rivers=['1m 6z 7z 6z 1z 5z 2s 4p 1s 5s 9s'.split(),
                    '2z 8s 2s 1s 2s 1m 6z 1s 5z 7z 1z 6s 9p'.split(),
                    '1m 9m 5z 9p 8p 9m 9p 2p 3z 1p 4p 0p 5s'.split(), []],
            melds=[[], [['3z'] * 3], [], []], riichi=[False, False, True, False],
            player_count=3, kita=[0, 1, 2, 0], rounds_to_all_last=1,
            round_label='东2局', seat_wind='西', wall_remaining=14, riichi_sticks=1)
        self.advice = recommend_discards(self.board)
        self.push = next(c for c in self.advice.candidates if c.code == '3s')
        self.safe = Action('discard', '9m')
        self.choices = [(Action('discard', '3s'), .99), (self.safe, .01)]

    def test_break_narrow_wait_only_for_legal_safe_tile(self):
        self.assertEqual(defensive_discard(self.board, self.advice, self.choices), self.safe)
        self.assertIsNone(defensive_discard(self.board, self.advice, self.choices[:1]))
        self.choices[0] = (Action('riichi', '3s'), .99)
        self.assertEqual(defensive_discard(self.board, self.advice, self.choices), self.safe)
        self.board.riichi[0] = True
        self.assertIsNone(defensive_discard(self.board, self.advice, self.choices))

    def test_preserve_strong_wait_and_last_place_chase(self):
        self.push.ukeire, self.push.dama_points = 6, 8000
        self.assertIsNone(defensive_discard(self.board, self.advice, self.choices))
        self.push.ukeire = 3
        self.board.rounds_to_all_last = 0
        self.board.scores = [22300, 43000, 38700]
        self.assertIsNone(defensive_discard(self.board, self.advice, self.choices))

    def test_require_both_high_exposure_and_cost_against_same_riichi(self):
        other, threat = self.push.opponent_risks
        other.ron_points = 12000
        threat.ron_points = 5200
        self.assertIsNone(defensive_discard(self.board, self.advice, self.choices))
        threat.ron_points, threat.exposure = 12000, .01
        self.assertIsNone(defensive_discard(self.board, self.advice, self.choices))


class TableContextTests(unittest.TestCase):
    def test_riichi_cut_in_hides_river_on_north_draw(self):
        tracker = RoundTracker()
        board = BoardState('1p 2p 3p 5p 6p 7p 9p 9p 5z 5z'.split(), player_count=3)
        board.melds[0] = [['3z'] * 3]
        river = '1m 6z 2z 2s 1z 5p 9m 8s'.split()
        board.rivers[2] = river
        tracker.observe(board)
        board.hand.append('4z')
        board.rivers[2] = river[:5]
        self.assertTrue(tracker.obscured(board))
        board.rivers[2] = river + ['6s']
        self.assertFalse(tracker.obscured(board))

    def test_cut_in_and_open_riichi(self):
        tracker = RoundTracker()
        board = BoardState([], player_count=3)
        board.melds[0] = [['3z'] * 3]
        board.riichi[0] = True
        tracker.observe(board)
        self.assertFalse(board.riichi[0])
        board.player_count = 4
        self.assertTrue(tracker.obscured(board))
        board.player_count = 3
        board.rivers[2] = ['5z'] * 13
        self.assertTrue(tracker.obscured(board))

    def test_confirmed_kita_survives_prompts_until_round_reset(self):
        tracker = RoundTracker()
        board = BoardState([], player_count=3)
        for count in (2, 2, 1, 1):
            board.kita[0] = count
            tracker.observe(board)
            self.assertEqual(board.kita[0], 2)
        board.hand = ['4z'] * 3
        board.kita[0] = 1
        tracker.observe(board)
        self.assertEqual(board.kita[0], 1)
        tracker.active = False
        board.hand = []
        board.kita[0] = 0
        tracker.observe(board)
        self.assertEqual(board.kita[0], 0)

    def test_retry_dimmed_scores_requires_unique_total(self):
        cells = [[4, 3, 0, 0, 0], [2, 2, 3, 0, 0], [3, 0, 2, 0, 0]]
        for first, expected in [([], [43000, 22300, 39700]), ([5, 2, 5, 0, 0], [])]:
            reads = []
            with (patch.object(tc, '_score_digits', side_effect=cells),
                  patch.object(tc, '_score_ink', return_value=None),
                  patch.object(tc, '_dimmed_digits', side_effect=[first, [], [3, 9, 7, 0, 0]]),
                  patch.object(tc, '_read', side_effect=lambda a, *args: a)):
                self.assertEqual(tc._read_scores(self.table(), range(3), 0, reads), expected)
            self.assertEqual(reads, [43000, 22300, 30200])

    def test_rounds(self):
        for players in (3, 4):
            self.assertEqual(tc.rounds_left(players, 0, 0, players), 0)
            self.assertEqual(tc.rounds_left(players, 1, 0, 1), 2 * players - 1)
            self.assertEqual(tc.rounds_left(players, 1, 1, 1), players - 1)
            self.assertEqual(tc.rounds_left(players, 1, 1, players), 0)
            self.assertIsNone(tc.rounds_left(players, 0, 1, 1))
            self.assertIsNone(tc.rounds_left(players, 1, 2, 1))
            self.assertIsNone(tc.rounds_left(players, None, 0, 2))
            self.assertIsNone(tc.rounds_left(players, 1, 0, players + 1))

    @staticmethod
    def table(red=(2,)):
        bev = np.zeros((1280, 1280, 3), np.uint8)
        for i, (x, y) in enumerate(((52, 216), (211, 216), (211, 60), (52, 60))):
            if i != 1:
                bev[530+y:550+y, 500+x:520+x] = (235, 10, 10) if i in red else 245
        return bev

    def test_single_dealer_required(self):
        for red in [(), (0, 2), (0,), (3,)]:
            center = tc._scoreboard(self.table(red))
            self.assertEqual(tc._dealer_seat(center, (0, 2, 3)), red[0] if len(red) == 1 else None)
            self.assertIsNone(tc._dealer_seat(center, (0, 1, 2, 3)))

    def test_blank(self):
        blank = np.zeros_like(self.table())
        self.assertEqual(tc.compass_seats(blank), ())
        self.assertEqual(tc.read_context(blank, blank, (0, 2, 3)), {})
        self.assertIsNone(tc._read(blank[:, :, 0], 'digit'))

    def test_anchor_tracks_cropped_capture(self):
        for offset in (-13, 0, 9):
            bev = np.zeros_like(self.table())
            bev[652+offset:674+offset, 625:649] = (0, 200, 240)
            self.assertEqual(tc._scoreboard(bev)[112, 120, 2], 240)

    def test_enlarged_compass_restores_score_spacing(self):
        bev = np.zeros_like(self.table())
        bev[633:657, 614:666] = (0, 200, 240)
        # A five-digit score spans 52px in the enlarged compass.
        bev[703:720, 614:666] = (245, 208, 30)
        center = tc._scoreboard(bev)
        self.assertEqual(len(tc._score_digits(center, 0)), 5)
        self.assertEqual(center[112, 130, 2], 240)

    def test_scores_checked_against_riichi_sticks(self):
        bev = self.table()
        for sticks, valid in [(None, False), (0, False), (1, True), (2, False)]:
            with (patch.object(tc, '_center_text', return_value=([0, 3], [5, 4])),
                  patch.object(tc, '_format_and_sticks', return_value=(0, sticks)),
                  patch.object(tc, '_score_digits', side_effect=[[3, 4, 0, 0, 0], [3, 5, 0, 0, 0], [3, 5, 0, 0, 0]]),
                  patch.object(tc, '_read', side_effect=lambda a, *args: a)):
                ctx = tc.read_context(bev, bev, (0, 2, 3))
                self.assertEqual(ctx.get('scores'), [34000, 35000, 35000] if valid else None)
                self.assertEqual(ctx['seat_wind'], '西')
                self.assertFalse(ctx['self_dealer'])
                self.assertEqual(ctx['rounds_to_all_last'], 0)

    def test_one_ambiguous_digit_needs_visual_support_and_known_total(self):
        cells = [[2, None, 0, 0, 0]] + [[2, 5, 0, 0, 0]] * 3
        for support, sticks, expected in [(.68, 0, [25000]*4), (.5, 0, []), (.68, None, []), (.68, 1, [])]:
            similarity = np.zeros(10)
            similarity[5], similarity[6] = support, .7
            with (patch.object(tc, '_score_digits', side_effect=cells),
                  patch.object(tc, '_read', side_effect=lambda a, *args: a),
                  patch.object(tc, '_similarities', return_value=similarity)):
                self.assertEqual(tc._read_scores(None, range(4), sticks), expected)

    def test_partial_scores_survive_missing_round_text_and_unknown_sticks(self):
        bev = self.table()
        with (patch.object(tc, '_format_and_sticks', return_value=(None, None)),
              patch.object(tc, '_score_digits', side_effect=[[3, 4, 0, 0, 0], [], [3, 6, 0, 0, 0]]),
              patch.object(tc, '_read', side_effect=lambda a, *args: a)):
            ctx = tc.read_context(bev, bev, (0, 2, 3))
        self.assertEqual(ctx['score_reads'], [34000, None, 36000])
        self.assertIsNone(ctx['score_sticks'])
        self.assertNotIn('scores', ctx)
        self.assertNotIn('round_label', ctx)

    def test_ambiguous_seats_require_unique_total(self):
        cells = [[2, None, 0, 0, 0]] * 2 + [[2, 5, 0, 0, 0]] * 2
        similarity = np.zeros(10)
        similarity[4:6] = [.68, .7]
        for sticks, expected in [(0, [25000]*4), (1, [])]:
            reads = []
            with (patch.object(tc, '_score_digits', side_effect=cells),
                  patch.object(tc, '_read', side_effect=lambda a, *args: a),
                  patch.object(tc, '_similarities', return_value=similarity)):
                self.assertEqual(tc._read_scores(None, range(4), sticks, reads), expected)
            self.assertEqual(reads, [None, None, 25000, 25000])

    def test_dimmed_score_band(self):
        center = np.zeros((260, 260, 3), np.uint8)
        center[175:190, 105:151] = (115, 108, 50)
        self.assertEqual(len(tc._score_digits(center, 0)), 5)

    def test_score_votes_and_round_boundary(self):
        tracker = tc.ScoreTracker()
        board = BoardState([], score_sticks=0)
        for i in range(3):
            board.score_reads = [32000, 23500, 18000, 26500]
            board.score_reads[i] = None
            result = tracker.observe(board, 1, ())
        self.assertEqual(result, (32000, 23500, 18000, 26500))
        self.assertEqual(tracker.source, 'consensus')
        board.score_reads = []
        self.assertEqual(tracker.observe(board, 1, result), result)
        self.assertEqual(tracker.observe(board, 2, result), ())

    def test_missing_seat_requires_known_sticks_and_stable_peers(self):
        tracker = tc.ScoreTracker()
        board = BoardState([], player_count=3, score_reads=[34000, None, 35000])
        for _ in range(2):
            self.assertFalse(tracker.observe(board, 1, ()))
        board.score_sticks = 1
        self.assertFalse(tracker.observe(board, 1, ()))
        result = tracker.observe(board, 1, ())
        self.assertEqual(result, (34000, 35000, 35000))
        self.assertEqual(tracker.source, 'inferred')
        board.riichi[2] = True
        self.assertFalse(tracker.observe(board, 1, result))
        board.score_sticks = 2
        self.assertFalse(tracker.observe(board, 1, result))

    def test_wind_yaku(self):
        board = BoardState([], round_label='东1局', seat_wind='西')
        def wind_score():
            hand = counts(['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '1m'])
            return Rules.from_board(board).score(tuple(hand), 0).points
        board.melds[0] = [['2z'] * 3]
        self.assertFalse(wind_score())
        board.melds[0] = [['3z'] * 3]
        self.assertTrue(wind_score())
        board.melds[0] = [['1z'] * 3]
        self.assertTrue(wind_score())
        def value():
            return _estimate_hand_value([1] * 10 + [0] * 24, board, 0, board.fixed_counts(), 2, 1)[0]
        single = value()
        board.self_dealer = True
        self.assertEqual(value(), single + 1)
