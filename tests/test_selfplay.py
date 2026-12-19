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

    def test_baseline_cannot_load_sanma_candidate_and_candidate_loads_it(self):
        stats = {'candidate_model_loads': 0, 'baseline_model_loads': 0, 'rule_fallbacks': 0}
        token = selfplay._DUEL_STATS.set(stats)
        native = object()
        try:
            with patch.object(selfplay, '_NATIVE_LOAD', return_value=native) as load:
                baseline = selfplay._DUEL_CANDIDATE.set(False)
                self.assertIsNone(selfplay._duel_load(players=3))
                selfplay._DUEL_CANDIDATE.reset(baseline)
                self.assertEqual(load.call_count, 0)
                candidate = selfplay._DUEL_CANDIDATE.set(True)
                self.assertIs(selfplay._duel_load(players=3), native)
                selfplay._DUEL_CANDIDATE.reset(candidate)
                load.assert_called_once_with(selfplay.model.SANMA_PATH, players=3)
        finally:
            selfplay._DUEL_STATS.reset(token)
        self.assertEqual(stats, {'candidate_model_loads': 1, 'baseline_model_loads': 0, 'rule_fallbacks': 1})

    def test_explicit_models_are_isolated_by_seat(self):
        baseline = selfplay._DUEL_BASELINE_PATH.set(Path('baseline.json'))
        candidate = selfplay._DUEL_CANDIDATE_PATH.set(Path('candidate.json'))
        try:
            with patch.object(selfplay, '_NATIVE_LOAD', return_value={}) as load:
                for use_candidate, expected in ((False, 'baseline.json'), (True, 'candidate.json')):
                    token = selfplay._DUEL_CANDIDATE.set(use_candidate)
                    try:
                        selfplay._duel_load(players=3)
                        load.assert_called_with(Path(expected), players=3)
                    finally:
                        selfplay._DUEL_CANDIDATE.reset(token)
            with patch.object(selfplay, '_NATIVE_LOAD', return_value=None):
                with self.assertRaisesRegex(ValueError, 'Invalid 3-player model'):
                    selfplay._duel_load(players=3)
        finally:
            selfplay._DUEL_BASELINE_PATH.reset(baseline)
            selfplay._DUEL_CANDIDATE_PATH.reset(candidate)

    def test_four_player_models_use_four_player_features_for_both_policies(self):
        baseline = selfplay._DUEL_BASELINE_PATH.set(Path('baseline4.json'))
        candidate = selfplay._DUEL_CANDIDATE_PATH.set(Path('candidate4.json'))
        try:
            with patch.object(selfplay, '_NATIVE_LOAD', return_value={}) as load:
                for use_candidate, expected in ((False, 'baseline4.json'), (True, 'candidate4.json')):
                    token = selfplay._DUEL_CANDIDATE.set(use_candidate)
                    try:
                        selfplay._duel_load()
                        load.assert_called_with(Path(expected), players=4)
                    finally:
                        selfplay._DUEL_CANDIDATE.reset(token)
        finally:
            selfplay._DUEL_BASELINE_PATH.reset(baseline)
            selfplay._DUEL_CANDIDATE_PATH.reset(candidate)

    def test_failed_game_restores_model_loader_and_enclosing_context(self):
        original = selfplay.model.load
        stats = selfplay._DUEL_STATS.set({'outer': 1})
        baseline = selfplay._DUEL_BASELINE_PATH.set(Path('outer-base.json'))
        candidate = selfplay._DUEL_CANDIDATE_PATH.set(Path('outer-candidate.json'))
        try:
            def fail(job, counts):
                self.assertIs(selfplay.model.load, selfplay._duel_load)
                self.assertEqual(selfplay._DUEL_BASELINE_PATH.get(), Path('inner-base.json'))
                self.assertEqual(selfplay._DUEL_CANDIDATE_PATH.get(), Path('inner-candidate.json'))
                raise RuntimeError('simulation failed')

            with patch.object(selfplay, '_play', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'simulation failed'):
                    selfplay.play((3, 1, None, 0, 0, 'inner-base.json', 'inner-candidate.json'))
            self.assertIs(selfplay.model.load, original)
            self.assertEqual(selfplay._DUEL_STATS.get(), {'outer': 1})
            self.assertEqual(selfplay._DUEL_BASELINE_PATH.get(), Path('outer-base.json'))
            self.assertEqual(selfplay._DUEL_CANDIDATE_PATH.get(), Path('outer-candidate.json'))
        finally:
            selfplay._DUEL_STATS.reset(stats)
            selfplay._DUEL_BASELINE_PATH.reset(baseline)
            selfplay._DUEL_CANDIDATE_PATH.reset(candidate)

    def test_generation_statistics_exclude_scores_and_model_counts(self):
        stats = {'DISCARD': 8, 'PON': 1, 'final_scores': [35000] * 3, 'duel_trace': [],
                 'duel_candidate_model_loads': 5, 'duel_wins': 1}
        self.assertEqual(selfplay.action_counts(stats), {'DISCARD': 8, 'PON': 1})

    def test_immediate_end_saves_a_valid_empty_matrix(self):
        env = SimpleNamespace(reset=lambda **kw: {}, done=lambda: True, scores=lambda: [35000] * 3)
        with tempfile.TemporaryDirectory() as folder, patch.object(selfplay, 'RiichiEnv', return_value=env):
            selfplay.play((3, 1, folder))
            with np.load(Path(folder) / '1.npz') as archive:
                self.assertEqual(archive['rows'].shape, (0, len(selfplay.model.SANMA_FEATURES) + len(selfplay.META)))


if __name__ == '__main__':
    unittest.main()
