import json
import tempfile
from copy import deepcopy
import unittest
from pathlib import Path
from unittest.mock import patch
from random import Random

from adaptive import Match, Planner, Preferences, forecast
from mahjong_engine import BoardState, code_to_34, recommend_discards
from match_state import RoundTracker


class Planning(unittest.TestCase):
    def setUp(self):
        self.board = BoardState('1p 1p 1p 4p 4p 5p 7p 2s 4s 6s 7s 5z 5z 6s'.split(), player_count=3)
        self.advice = recommend_discards(self.board)

    def test_neutral_style_uses_original_scoring(self):
        self.board.riichi[1] = True
        self.board.wall_remaining = 9
        advice = recommend_discards(self.board)
        planner = Planner(Match((42000, 34000, 29000), 1, True))
        planner.apply(self.board, advice, float('inf'))
        for c in advice.candidates:
            value = min(c.est_points / 1000, 12) * 1.12 * .25
            loss = .009 * c.deal_in_points * 1.3
            expected = c.balanced_score + value - (.13 + .32) * c.danger - loss + 22 * c.forecast
            self.assertEqual(c.adaptive_score, round(expected, 2))

    def test_style_changes_actual_discard_without_changing_risk(self):
        for players, river, expected in [
            (3, '5s 5z 2z 4p 9s 7s 7z', ('5z', '7s')),
            (4, '1p 6p 8s 2p 8p 1z 1s', ('1p', '5p')),
        ]:
            with self.subTest(players=players):
                board = BoardState(self.board.hand, player_count=players, wall_remaining=12,
                                   dora_indicators=['2s'])
                board.riichi[1] = True
                board.rivers[1] = river.split()
                with patch('risk_model.load', return_value=None):
                    advice = recommend_discards(board)
                def risks():
                    return [(c.danger, c.deal_in_points, c.opponent_risks) for c in advice.candidates]
                original = deepcopy(risks())
                picks = []
                for value in (-10, 10):
                    Planner(aggression=value).apply(board, advice, float('inf'))
                    self.assertEqual(original, risks())
                    picks.append(advice.adaptive_best)
                self.assertEqual(tuple(c.code for c in picks), expected)
                self.assertLess(picks[0].deal_in_points, picks[1].deal_in_points)
                self.assertLess(picks[0].ukeire, picks[1].ukeire)

    def test_deterministic_sanma_search_and_timeout(self):
        planner = Planner()
        rng = Random(42)
        with patch('adaptive.Random', return_value=rng), patch.object(rng, 'sample', wraps=rng.sample) as sample:
            planner.apply(self.board, self.advice, float('inf'))
            self.assertEqual(sample.call_count, 32)
            pool, n = sample.call_args.args
            self.assertEqual(n, 18)
            self.assertEqual(self.advice.forecast_depth, n)
            self.assertEqual(self.advice.forecast_samples, 32)
            self.assertFalse(set(range(1, 8)).intersection(pool))
            self.assertEqual(pool.count(9), 1)
        planner.apply(self.board, self.advice, float('inf'))
        expected = [c.forecast for c in self.advice.candidates]
        self.assertTrue(all(0 < score <= 1 for score in expected))
        planner.apply(self.board, self.advice, float('inf'))
        self.assertEqual(expected, [c.forecast for c in self.advice.candidates])
        planner.apply(self.board, self.advice, -1)
        self.assertTrue(all(c.forecast == 0 for c in self.advice.candidates))
        self.assertIn('静态评分', self.advice.plan)

    def test_standings_and_remaining_rounds(self):
        self.assertEqual(Match((42000, 34000, 29000), 1).pressure(3)[0], 1.)
        pressure, text = Match((29000, 34000, 42000), 4).pressure(3)
        self.assertEqual(pressure, -.5)
        self.assertIn('第3位', text)
        self.assertEqual(Match((42000, 34000, 29000), 1).pressure(4)[0], 0.)

    def test_missing_match_context_is_unknown_not_all_last(self):
        pressure, text = Match().pressure(4)
        self.assertEqual(pressure, 0.)
        self.assertIn('庄家未识别', text)
        self.assertIn('点数未识别', text)
        self.assertIn('距All Last未知', text)

    def test_board_context_merges_and_is_kept_when_a_field_is_unknown(self):
        planner = Planner(Match((25000, 35000, 40000), 3, False))
        self.board.scores = [42000, 34000, 29000]
        self.board.self_dealer = True
        self.board.rounds_to_all_last = 1
        planner.apply(self.board, self.advice, -1)
        self.assertEqual(planner.match, Match((42000, 34000, 29000), 1, True))
        self.board.scores = []
        self.board.self_dealer = None
        self.board.rounds_to_all_last = None
        planner.apply(self.board, self.advice, -1)
        self.assertEqual(planner.match, Match((42000, 34000, 29000), 1, True))

    def test_wall_limits_depth_and_clears_expired_forecast(self):
        planner = Planner()
        for tiles, depth in [(33, 11), (5, 1), (2, 0), (0, 0)]:
            self.board.wall_remaining = tiles
            planner.apply(self.board, self.advice, float('inf'))
            self.assertEqual(self.advice.forecast_depth, depth)
            self.assertEqual(self.advice.forecast_samples, 32 if depth else 0)
            if not depth:
                self.assertFalse(any(c.forecast for c in self.advice.candidates))
                self.assertFalse(any(c.tenpai_samples or c.complete_samples or c.completion_turns
                                     for c in self.advice.candidates))

    def test_draw_outcomes_keep_conditional_mean_separate_from_score(self):
        board = BoardState('1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z 7z'.split(), wall_remaining=8)
        advice = recommend_discards(board)
        draws = [[code_to_34(t) for t in pair.split()] for pair in ('1s 6z', '6z 4s', '6z 7z')]
        with patch('adaptive.Random') as rng:
            rng.return_value.sample.side_effect = draws
            self.assertEqual(forecast(board, advice, float('inf'), samples=3), 3)
        c = next(c for c in advice.candidates if c.code == '7z')
        self.assertEqual((c.tenpai_samples, c.complete_samples, c.completion_turns), (3, 2, 3))
        self.assertEqual(c.forecast, round((1 + .96 + .6 * .96) / 3, 4))
        forecast(board, advice, -1)
        self.assertEqual((c.forecast, c.tenpai_samples, c.complete_samples, c.completion_turns), (0, 0, 0, 0))

    def test_observations_merge_only_within_same_round(self):
        planner = Planner()
        self.board.scores = [42000, 34000, 29000]
        self.board.round_label = '东1局'
        self.board.self_dealer = True
        planner.observe(self.board)
        self.assertTrue(planner.match.dealer)
        self.board.scores = []
        self.board.self_dealer = None
        self.board.round_label = '东2局'
        planner.observe(self.board)
        self.assertEqual(planner.match, Match())

    def test_reset_round_clears_dealer_repeat_but_keeps_configuration(self):
        policies = {3: [1.]}
        weights = (1.,) * 6
        planner = Planner(Match((42000, 34000, 29000), 1, True), weights, -6, policies=policies)
        self.board.round_label = '南2局'
        self.board.seat_wind = '东'
        self.board.riichi[1] = True
        planner.apply(self.board, recommend_discards(self.board), -1)
        self.assertTrue(planner.policy_applied)
        self.assertTrue(planner.riichi_start)
        self.assertEqual(planner.threat, 1.)

        planner.reset_round()
        self.assertIs(planner.policies, policies)
        self.assertEqual((planner.weights, planner.aggression), (weights, -6))
        self.assertEqual(planner.match, Match())
        self.assertFalse(planner.policy_applied)
        self.assertFalse(planner.riichi_start)
        self.assertIsNone(planner.last)
        self.assertEqual((planner.last_hand, planner.seat_wind, planner.round_label), ((), '', ''))
        self.board.riichi[1] = False
        planner.apply(self.board, self.advice, -1)
        self.assertEqual(planner.threat, 0.)
        self.assertTrue(planner.policy_applied)

    def test_policy_flag_tracks_only_successful_rerank_in_current_apply(self):
        planner = Planner(policies={3: [1.]})
        planner.apply(self.board, self.advice, -1)
        self.assertTrue(planner.policy_applied)
        with patch('discard_policy.rerank', return_value=False) as rerank:
            planner.apply(self.board, self.advice, -1)
            rerank.assert_called_once()
        self.assertFalse(planner.policy_applied)
        planner.apply(self.board, self.advice, -1)
        self.assertTrue(planner.policy_applied)
        self.board.hand.pop()
        planner.apply(self.board, recommend_discards(self.board), -1)
        self.assertFalse(planner.policy_applied)

    def test_passed_tiles_use_history_counts_without_assuming_call_order(self):
        planner = Planner()
        self.board.riichi[1] = True
        self.board.called_discards[2] = ['1s']
        self.board.rivers[2] = ['2s']
        planner.observe(self.board)
        self.board.rivers[2].append('0s')
        planner.observe(self.board)
        self.assertEqual(self.board.post_riichi_safe[1], [code_to_34('5s')])
        self.board.called_discards[2].append(self.board.rivers[2].pop())
        self.board.rivers[2].append('2s')
        planner.observe(self.board)
        self.assertEqual(self.board.post_riichi_safe[1], [code_to_34('2s'), code_to_34('5s')])
        self.board.rivers[2].clear()
        planner.observe(self.board)
        self.assertFalse(self.board.post_riichi_safe[1])

    def test_dealer_lead_and_last_round_change_risk(self):
        def score(dealer, left, scores):
            planner = Planner(Match(scores, left, dealer))
            self.board.riichi[1] = True
            for c in self.advice.candidates:
                c.danger = 50
            planner.apply(self.board, self.advice, -1)
            return self.advice.candidates[0].adaptive_score
        lead = (42000, 34000, 29000)
        self.assertLess(score(False, 0, lead), score(False, 2, lead))
        self.assertGreater(score(True, 0, lead), score(False, 0, lead))
        self.assertGreater(score(False, 0, lead[::-1]), score(False, 0, lead))
        self.assertIn('并列', Match((35000,)*3).pressure(3)[1])

    def test_threat_only_decays_on_table_changes(self):
        planner = Planner()
        self.board.riichi[1] = True
        planner.observe(self.board)
        self.assertEqual(planner.threat, 1.)
        self.board.riichi[1] = False
        planner.observe(self.board)
        planner.observe(self.board)
        self.assertEqual(planner.threat, .7)
        self.board.rivers[1].append('1s')
        planner.observe(self.board)
        self.assertAlmostEqual(planner.threat, .49)

    def test_round_change_on_river_reset(self):
        tracker = RoundTracker()
        self.board.rivers[0] = self.board.hand[:6]
        tracker.observe(self.board)
        self.board.rivers[0] = []
        self.board.hand[-1] = '7z'
        self.assertTrue(tracker.observe(self.board))
        self.assertFalse(tracker.observe(self.board))
        self.assertEqual(tracker.number, 2)


class Feedback(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'prefs.json'
        self.prefs = Preferences(self.path)
        self.good = {'schema': 'advisor.feedback.v1', 'delta': {'safety': 1.0}}

    def test_style_is_independent_of_feedback_and_legacy_config(self):
        self.path.write_text(json.dumps({'schema': 'advisor.preferences.v1', 'weights': {'points': 1}}))
        prefs = Preferences(self.path)
        self.assertEqual(prefs.aggression, 0)
        prefs.set_aggression(-10)
        prefs.update(self.good)
        self.assertEqual(Preferences(self.path).aggression, -10)
        prefs.set_aggression(7)
        prefs.undo()
        restored = Preferences(self.path)
        self.assertEqual(restored.aggression, 7)
        self.assertEqual(restored.weights[2:4], (0., 1.))
        self.assertEqual(len(restored.history), 1)

    def test_style_rejects_invalid_values_and_rolls_back_failed_writes(self):
        self.prefs.set_aggression(5)
        before = self.path.read_bytes()
        for value in (-11, 11, False, None, '2', 2.5):
            with self.assertRaises(ValueError):
                self.prefs.set_aggression(value)
            with self.assertRaises(ValueError):
                Planner(aggression=value)
        with patch.object(Path, 'replace', side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.prefs.set_aggression(-4)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(self.prefs.aggression, 5)
        self.assertEqual(before, self.path.read_bytes())
        broken = json.dumps({'schema': 'advisor.preferences.v1', 'aggression': 20})
        self.path.write_text(broken)
        prefs = Preferences(self.path)
        self.assertEqual(prefs.aggression, 0)
        with self.assertRaises(ValueError):
            prefs.set_aggression(1)
        self.assertEqual(self.path.read_text(), broken)

    def test_persistence_bounds_and_undo(self):
        for _ in range(6):
            self.prefs.update(self.good)
        with self.assertRaises(ValueError):
            self.prefs.update(self.good)
        restored = Preferences(self.path)
        self.assertEqual(restored.weights[2], 6)
        restored.undo()
        self.assertEqual(Preferences(self.path).weights[2], 5)

    def test_invalid_feedback_cannot_change_weights(self):
        self.prefs.update(self.good)
        before = self.path.read_bytes()
        for bad in [None, [], {'schema': 'other'}, *[dict(self.good, delta={key: value})
                for key, value in [('bad', 1), ('safety', 2), ('points', float('nan')),
                                   ('ukeire', True), ('forecast', '3')]]]:
            with self.assertRaises(ValueError):
                self.prefs.update(bad)
        self.assertEqual(before, self.path.read_bytes())

    def test_broken_file_is_preserved(self):
        self.path.write_bytes(b'[[1]]')
        prefs = Preferences(self.path)
        with self.assertRaises(ValueError):
            prefs.update(self.good)
        self.assertEqual(self.path.read_bytes(), b'[[1]]')

