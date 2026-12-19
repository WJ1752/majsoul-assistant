import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import benchmark_policy as benchmark


class BenchmarkPolicy(unittest.TestCase):
    def test_paired_transitions_and_differences(self):
        games = [dict(first_diff=d) for d in (1, 1, -1, 0, 0)]
        candidate = dict(firsts=3, avg_place=1.6, dealins=2, dealin_rate=2/40)
        baseline = dict(firsts=2, avg_place=2., dealins=3, dealin_rate=3/50)
        result = benchmark.paired_summary(games, candidate, baseline)
        self.assertEqual(result['paired_first_gained'], 2)
        self.assertEqual(result['paired_first_lost'], 1)
        self.assertEqual(result['paired_both_first'], 1)
        self.assertEqual(result['paired_neither_first'], 1)
        self.assertEqual(result['paired_first_rate_diff'], .2)
        self.assertAlmostEqual(result['paired_avg_place_diff'], -.4)
        self.assertEqual(result['paired_dealins_diff'], -1)
        self.assertAlmostEqual(result['paired_dealin_rate_diff'], -.01)
        self.assertEqual(result['paired_first_rate_diff_ci95'], [-1., 1.])

    def test_no_transitions_still_has_uncertainty(self):
        stats = dict(firsts=0, avg_place=2., dealins=0, dealin_rate=0.)
        result = benchmark.paired_summary([dict(first_diff=0)] * 100, stats, stats)
        low, high = result['paired_first_rate_diff_ci95']
        self.assertLess(-1, low)
        self.assertLess(low, 0)
        self.assertEqual(high, -low)

    @patch.object(benchmark, '_play')
    @patch.object(benchmark, 'load')
    def test_model_pair_and_legacy_jobs(self, load, play):
        current = dict(trees=[1.], weights=[0.] * 4)
        previous = [2.]
        load.side_effect = [current, previous, previous, current]
        play.return_value = dict(ranks=[2, 1, 3], hands=5, final_scores=[35000]*3,
                                 policy_turns=2, duel_wins=1, duel_dealins=0)
        game = benchmark.match(('new', 3, 17, True, 'old'))
        seat = benchmark.half_seat(3, 17)
        for side in (game, game['baseline']):
            self.assertEqual(side['seat'], seat)
            self.assertEqual(side['aggression'], benchmark.half_aggression(3, 17, seat))
            self.assertEqual(side['initial_dealer'], 0)
        self.assertIs(play.call_args_list[0].kwargs['policy'], current)
        self.assertIs(play.call_args_list[1].kwargs['policy'], previous)
        legacy = benchmark.match(('old', 3, 17, True))
        self.assertEqual(play.call_args.kwargs['policy'], [])
        self.assertEqual(legacy['baseline']['turns'], 0)
        self.assertEqual(legacy['opponent_turns'], 0)
        self.assertIsNone(play.call_args.kwargs['opponent'])
        self.assertNotIn('baseline', benchmark.match(('new', 3, 17, False)))

    def test_protect_inputs_and_reports(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            models = [root / 'new.json', root / 'old.json']
            for output in [*models, root / 'REPORT.JSON', root / 'sub' / 'report.json']:
                with self.assertRaises(ValueError):
                    benchmark.check_output(output, *models)
            benchmark.check_output(root / 'new.matches.json', *models)

    @patch('builtins.print')
    @patch.object(benchmark, 'ProcessPoolExecutor')
    def test_baseline_option_implies_paired(self, executor, _print):
        with TemporaryDirectory() as folder:
            model = Path(folder) / 'new.json'
            old = Path(folder) / 'old.json'
            model.write_bytes(b'new')
            old.write_bytes(b'old')
            pool = executor.return_value.__enter__.return_value
            stats = dict(place=2, hands=4, wins=0, turns=2, dealins=0)
            pool.map.return_value = [dict(stats, baseline=stats, first_diff=0)]
            benchmark.main([str(model), '--baseline-model', str(old), '--count', '1'])
            self.assertEqual(list(pool.map.call_args.args[1]), [(model, 4, 640000, True, old)])
            report = json.loads(model.with_suffix('.matches.json').read_bytes())
            self.assertTrue(report['paired'])
            self.assertEqual(report['baseline_sha256'], hashlib.sha256(b'old').hexdigest())
            self.assertEqual(report['paired_first_rate_diff'], 0)
            self.assertNotIn('opponent_sha256', report)

    @patch('builtins.print')
    @patch.object(benchmark, 'ProcessPoolExecutor')
    @patch.object(benchmark, '_play')
    @patch.object(benchmark, 'load')
    def test_shared_opponent_and_per_game_counts(self, load, play, executor, _print):
        with TemporaryDirectory() as folder:
            model = Path(folder) / 'new.json'
            opponent = Path(folder) / 'opponent.json'
            model.write_bytes(b'new')
            opponent.write_bytes(b'frozen')
            policies = {model: [1.], opponent: [2.]}
            load.side_effect = lambda path, n: policies[path]
            stats = dict(ranks=[2, 1, 3], hands=5, final_scores=[35000]*3,
                         policy_turns=2, duel_wins=1, duel_dealins=0)
            play.side_effect = [dict(stats, opponent_turns=count) for count in (9, 7)]
            executor.return_value.__enter__.return_value.map.side_effect = map
            benchmark.main([str(model), '--players', '3', '--count', '1', '--paired',
                            '--opponent-model', str(opponent)])
            candidate, baseline = play.call_args_list
            self.assertIs(candidate.kwargs['policy'], policies[model])
            self.assertEqual(baseline.kwargs['policy'], [])
            for call in (candidate, baseline):
                self.assertIs(call.kwargs['opponent'], policies[opponent])
            report = json.loads(model.with_suffix('.matches.json').read_bytes())
            self.assertEqual(report['opponent_sha256'], hashlib.sha256(b'frozen').hexdigest())
            game = report['games'][0]
            self.assertEqual(game['opponent_turns'], 9)
            self.assertEqual(game['baseline']['opponent_turns'], 7)
