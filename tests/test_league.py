import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from arena import resume
from benchmark_policy import wilson
from event_policy import EventPolicy, FEATURES
from fit_shape import metrics
from league_report import rate_verdict
from selfplay import start_half
from train_event import contrasts, rank_baselines


class OfflineLeague(unittest.TestCase):
    def test_separate_first_place_targets_and_confidence_bounds(self):
        def evaluate(players, wins):
            return rate_verdict(dict(first_rate=wins/1536, first_rate_ci95=wilson(wins, 1536)), players)
        for n, point, lower in ((4,384,418), (3,461,497)):
            self.assertFalse(evaluate(n, point-1)['point_estimate_pass'])
            self.assertTrue(evaluate(n, point)['point_estimate_pass'])
            self.assertFalse(evaluate(n, lower-1)['lower_bound_pass'])
            self.assertTrue(evaluate(n, lower)['lower_bound_pass'])

    def test_deterministic_session_and_exploration_labels(self):
        _, observations = start_half(3, 71)
        o = observations[0]
        first = o.legal_actions()[0]
        second = next(a for a in o.legal_actions() if a.tile//4 != first.tile//4)
        base = Mock(seat=0)
        base.ranked.return_value = (first, [(first, .51), (second, .49)])
        session = EventPolicy(base, 3, [0.]*len(FEATURES), explore_seed=13)
        choice = session.act(o)
        self.assertIs(session.ranked(o)[0], choice)
        base.ranked.assert_called_once()
        _, row = session.sample
        self.assertEqual((row['hand'], row['seat'], row['propensity']), (0, 0, .35))
        self.assertEqual(row['alt'], int(choice is second))
        self.assertNotIn('payments', row)
        self.assertEqual(session.wall, 54)

    def test_counterfactual_payment_is_counted_only_once(self):
        # The final placement is unchanged, but one discard deals into 8000.
        estimates = []
        for alt in (0, 1):
            row = dict(seat=0, hand=0, margin=.1, propensity=.35, alt=alt,
                       payments=[0, 8000], delta=[0]*len(FEATURES))
            game = dict(hands=1, starts=[[50000,20000,20000,10000]],
                        scores=[50000-8000*alt,20000+8000*alt,20000,10000],
                        ranks=[1,2,3,4], records=[row])
            estimates.append(next(contrasts(game, 4))[3])
        self.assertAlmostEqual(.65*estimates[0]+.35*estimates[1], -.35*np.tanh(1))

    def test_payment_contrast_when_the_safe_branch_later_wins(self):
        values = []
        for alt in (0, 1):
            row = dict(seat=0, hand=0, margin=.1, propensity=.3, alt=alt,
                       payments=[0, 8000], delta=[0]*len(FEATURES))
            gain = -8000 if alt else 8000
            game = dict(hands=1, starts=[[50000,20000,20000,10000]],
                        scores=[50000+gain,20000-gain,20000,10000],
                        ranks=[1,2,3,4], records=[row])
            values.append(next(contrasts(game, 4))[3])
        self.assertAlmostEqual(.7*values[0]+.3*values[1], -.7*np.tanh(1))

    def test_rank_baseline_excludes_the_whole_match(self):
        starts = [[35000]*3, [49000, 26000, 30000]]
        games = [(seed, starts, [1,3,2]) for seed in range(24)]
        before, stats = rank_baselines(games, 3)
        games[0] = (0, [starts[0], [3000, 61000, 41000]], [3,1,2])
        after, _ = rank_baselines(games, 3)
        self.assertEqual(stats['seat_hands'], 144)
        for seat in range(3):
            self.assertAlmostEqual(before[0,0,seat], after[0,0,seat])
        self.assertGreater(before[0,1,0], after[0,1,0])
        with self.assertRaisesRegex(ValueError, 'independent'):
            rank_baselines(games[:1], 3)

    def test_preserve_seed_schedule_on_resume(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            schedule = dict(players=3, start=2, count=3)
            self.assertEqual(resume(folder, schedule), {})
            (folder/'game-2.json').write_text(json.dumps(dict(seed=2, seat=2)))
            self.assertEqual(list(resume(folder, schedule)), [2])
            with self.assertRaises(ValueError):
                resume(folder, dict(schedule, count=6))
            (folder/'game-3.json').write_text(json.dumps(dict(seed=3, seat=1)))
            with self.assertRaises(ValueError):
                resume(folder, schedule)

    def test_rank_groups_and_stable_ties(self):
        result = metrics(np.array([1,1,2,4,5,7]), np.array([0,1,1,0,0,0]), np.array([2,4]))
        self.assertEqual(result['top1'], 0)
        self.assertEqual(result['top3'], .5)
        self.assertEqual(result['mrr'], .375)
