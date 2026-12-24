from collections import Counter
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import selfplay


class RiverAccounting(unittest.TestCase):
    def test_only_the_claimed_physical_tile_leaves_its_source_river(self):
        obs = SimpleNamespace(
            discards=[[10], [0, 1, 2, 3, 20], [30]],
            melds=[[], [SimpleNamespace(opened=True, from_who=1, tiles=[2, 48, 49])], []],
        )
        rivers = selfplay.uncalled_rivers(obs, 3)
        self.assertEqual(rivers, [[10], [0, 1, 3, 20], [30]])
        self.assertEqual(obs.discards[1], [0, 1, 2, 3, 20])

    def test_closed_or_invalid_source_meld_does_not_remove_a_discard(self):
        obs = SimpleNamespace(
            discards=[[0, 1], [], []],
            melds=[[SimpleNamespace(opened=False, from_who=0, tiles=[0, 1, 2, 3])],
                   [SimpleNamespace(opened=True, from_who=9, tiles=[1, 5, 6])], []],
        )
        self.assertEqual(selfplay.uncalled_rivers(obs, 3), [[0, 1], [], []])


class DuelAccounting(unittest.TestCase):
    def test_double_ron_is_one_dealin_with_combined_payment(self):
        def hora(actor, target, payment):
            deltas = [0, 0, 0]
            deltas[target] = -payment
            return {'type': 'hora', 'actor': actor, 'target': target, 'deltas': deltas}

        events = [hora(1, 0, 4000), hora(2, 0, 8000), hora(1, 2, 3900)]
        self.assertEqual(selfplay.dealin_summary(events, 0), (1, 12000))
        self.assertEqual(selfplay.dealin_summary(events, 2), (1, 3900))

    def test_baseline_uses_rules_and_only_candidate_seat_loads_weights(self):
        for n in (3, 4):
            with self.subTest(players=n), patch.object(selfplay.model, 'load') as load:
                stats = Counter()
                path = selfplay.candidate_path(n)
                self.assertEqual(path, selfplay.ROOT / f'ron{n}-selfplay-candidate.json')
                job = (n, 1, None, 1, 1, None, path)
                self.assertIsNone(selfplay._duel_load(job, 0, stats))
                load.assert_not_called()
                self.assertIs(selfplay._duel_load(job, 1, stats), load.return_value)
                load.assert_called_once_with(path, players=n)
                self.assertEqual(stats, {'candidate_model_loads': 1, 'rule_fallbacks': 1})

    def test_explicit_models_are_isolated_by_seat(self):
        for n in (3, 4):
            with self.subTest(players=n), patch.object(selfplay.model, 'load') as load:
                job = (n, 1, None, 0, 0, 'baseline.json', 'candidate.json')
                stats = Counter()
                for seat, expected in ((1, 'baseline.json'), (0, 'candidate.json')):
                    selfplay._duel_load(job, seat, stats)
                    load.assert_called_with(Path(expected), players=n)
                self.assertEqual(stats, {'candidate_model_loads': 1, 'baseline_model_loads': 1})
                load.return_value = None
                with self.assertRaisesRegex(ValueError, f'Invalid {n}-player model'):
                    selfplay._duel_load(job, 0, stats)

    def test_failed_decision_restores_enclosing_predictor(self):
        actions = [SimpleNamespace(action_type=selfplay.T.DISCARD, tile=t) for t in (0, 4)]
        obs = SimpleNamespace(round_wind=0, kyoku_index=0, honba=0, legal_actions=lambda: actions)
        env = SimpleNamespace(reset=lambda **kw: {0: obs}, done=lambda: False, kita_tiles=[[]]*3, wall=[])
        board = SimpleNamespace(dora_indicators=['4s'])
        outer, candidate = object(), object()

        def fail(_):
            self.assertIs(selfplay.model.offline_predictor.get(), candidate)
            raise RuntimeError('simulation failed')

        token = selfplay.model.offline_predictor.set(outer)
        try:
            with patch.object(selfplay, 'RiichiEnv', return_value=env), patch.object(selfplay, 'Planner'), \
                    patch.object(selfplay, 'board_view', return_value=board), \
                    patch.object(selfplay.model, 'load', return_value=candidate) as load, \
                    patch.object(selfplay.eng, 'recommend_discards', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'simulation failed'):
                    selfplay.play((3, 1, None, 0, 0, 'baseline.json', 'candidate.json'))
                load.assert_called_once_with(Path('candidate.json'), players=3)
            self.assertIs(selfplay.model.offline_predictor.get(), outer)
        finally:
            selfplay.model.offline_predictor.reset(token)

    def test_duel_report_and_generation_cannot_escape_experiments(self):
        outside = selfplay.model.EXPERIMENT_ROOT.parent / 'outside'
        with self.assertRaisesRegex(ValueError, 'build-next'):
            selfplay.duel(4, 1, 2, report_path=outside / 'report.json')
        with self.assertRaisesRegex(ValueError, 'build-next'):
            selfplay.generate(3, 1, 2, 1, outside)
        with self.assertRaisesRegex(ValueError, 'must differ'):
            selfplay.duel(3, 1, 2, report_path=selfplay.candidate_path(3))

    def test_generation_statistics_exclude_scores_and_model_counts(self):
        stats = {'DISCARD': 8, 'PON': 1, 'final_scores': [35000] * 3, 'duel_trace': [],
                 'duel_candidate_model_loads': 5, 'duel_wins': 1}
        self.assertEqual(selfplay.action_counts(stats), {'DISCARD': 8, 'PON': 1})

    def test_immediate_end_saves_a_valid_empty_matrix(self):
        env = SimpleNamespace(reset=lambda **kw: {}, done=lambda: True, scores=lambda: [35000] * 3)
        with tempfile.TemporaryDirectory() as folder, patch.object(selfplay, 'RiichiEnv', return_value=env):
            with patch.object(selfplay.model, 'EXPERIMENT_ROOT', Path(folder).resolve()):
                selfplay.play((3, 1, folder))
            with np.load(Path(folder) / '1.npz') as archive:
                self.assertEqual(archive['rows'].shape, (0, len(selfplay.model.SANMA_FEATURES) + len(selfplay.META)))


if __name__ == '__main__':
    unittest.main()
