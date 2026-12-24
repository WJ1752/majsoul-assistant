import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mahjong_engine as engine
import risk_model
from review_export import _candidate
from train_risk import payments, samples


def game():
    return [dict(type='start_game'),
            dict(type='start_kyoku', tehais=[['1m','2m','3m','4m','5m','6m','7m','8m','9m','1p','2p','3p','4p'] for _ in range(4)],
                 oya=0, bakaze='E', dora_marker='5s', scores=[25000]*4),
            dict(type='tsumo', actor=0, pai='5pr'),
            dict(type='dahai', actor=0, pai='5pr'),
            dict(type='hora', actor=1, target=0, deltas=[-3900,4900,0,0]),
            dict(type='hora', actor=3, target=0, deltas=[-1300,0,0,1300]),
            dict(type='end_kyoku'), dict(type='end_game')]


class Labels(unittest.TestCase):
    def test_double_ron_excludes_sticks_and_unplayed_candidates(self):
        rows = samples(game())
        self.assertEqual([r[-1] for r in rows], [3900,0,1300])
        self.assertEqual(rows[0][risk_model.FEATURES.index('red')],1)

    def test_only_decision_time_inputs(self):
        data = game()
        reference = samples(data)
        data[1]['tehais'][1] = ['6p']*13
        data[4]['ura_markers'] = ['3m']
        data[4]['deltas'] = [-8000,9000,0,0]
        changed = samples(data)
        self.assertEqual([r[:-1] for r in reference],[r[:-1] for r in changed])
        self.assertNotEqual(reference[0][-1],changed[0][-1])

    def test_tsumo_and_robbed_kan_are_not_ron_on_previous_discard(self):
        for t in ('tsumo','kakan'):
            data = game()
            data.insert(4,dict(type=t,actor=1,pai='6s'))
            self.assertEqual(payments(data,3), [0]*4)

    def test_no_incomplete_or_mismatched_results(self):
        with self.assertRaises(ValueError):
            samples(game()[:-1])
        with self.assertRaises(ValueError):
            samples(game()[:4]+game()[6:])
        data = game()
        data[4]['target'] = 2
        with self.assertRaises(ValueError):
            samples(data)


class RiskForecast(unittest.TestCase):
    def board(self):
        b = engine.BoardState('1m 1m 1p 2p 3p 5s 6s 7s 2s 3s 5z 5z 5z 7z'.split(),
                              dora_indicators=['4s'],seat_wind='南',round_label='东一局')
        b.riichi[1] = True
        b.rivers[1] = ['5s']
        return b

    def test_default_estimators_never_look_up_weights(self):
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('implicit model read')):
            self.assertIsNone(risk_model.load())
            self.assertIsNone(risk_model.load(players=3))
        for players in (3, 4):
            for markers in ([], ['4s']):
                with self.subTest(players=players, markers=markers), patch.object(risk_model, 'load') as load:
                    board = self.board()
                    board.player_count = players
                    board.dora_indicators = markers
                    result = engine.recommend_discards(board)
                    details = []
                    engine.discard_risk(engine.code_to_34('7z'), False, board, result.visible34,
                                        result.dora_tiles34, details=details)
                    load.assert_not_called()
                    self.assertEqual(len(details), players - 1)
                    self.assertTrue(all(r.source == 'rule' for r in details))
                    self.assertTrue(all(r.source == 'rule' for c in result.candidates for r in c.opponent_risks))

    def test_rule_risk_is_exported_and_safe_tile_costs_nothing(self):
        c = next(c for c in engine.recommend_discards(self.board()).candidates if c.code=='5s')
        first,second,third = _candidate(c)['opponent_risks']
        self.assertEqual(first['loss'],0)
        self.assertEqual(first['source'],'rule')
        self.assertEqual(second['source'],'rule')
        self.assertTrue(0 < second['exposure'] < 1)
        self.assertEqual(c.deal_in_points,round(second['loss']+third['loss']))

    def test_explicit_offline_model_requires_matching_features_and_checksum(self):
        for n, features in ((3, risk_model.SANMA_FEATURES), (4, risk_model.FEATURES)):
            with self.subTest(players=n), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'candidate.json'
                payload = dict(version=1, features=list(features), calibration=[1., 0.],
                               binary=[0.], regression=[3900.])
                digest = hashlib.sha256(risk_model.encode(payload)).hexdigest()
                path.write_bytes(risk_model.encode(dict(model=payload, sha256=digest)))
                predictor = risk_model.load(path, players=n)
                self.assertEqual(predictor, payload)
                self.assertIsNone(risk_model.load(path, players=7-n))
                board = self.board()
                board.player_count = n
                token = risk_model.offline_predictor.set(predictor)
                try:
                    c = next(c for c in engine.recommend_discards(board).candidates if c.code == '5s')
                    safe, other = c.opponent_risks[:2]
                    self.assertEqual((safe.source, safe.loss), ('rule', 0))
                    self.assertEqual((other.exposure, other.ron_points), (.5, 3900))
                finally:
                    risk_model.offline_predictor.reset(token)
                damaged = path.with_suffix('.damaged')
                damaged.write_bytes(risk_model.encode(dict(model=payload, sha256='invalid')))
                self.assertIsNone(risk_model.load(damaged, players=n))
                self.assertIsNone(risk_model.load(path.with_suffix('.absent'), players=n))

    def test_sanma_feature_seat_winds(self):
        board = self.board()
        board.player_count = 3
        board.self_dealer = True
        board.seat_wind = '东'
        visible = [0]*34
        south = risk_model.sanma_features(board,1,28,False,visible,[],50,5200)
        west = risk_model.sanma_features(board,2,29,False,visible,[],50,5200)
        north = risk_model.sanma_features(board,1,30,False,visible,[],50,5200)
        honor = risk_model.SANMA_FEATURES.index('value_honor')
        self.assertEqual(south[honor],1)
        self.assertEqual(west[honor],1)
        self.assertEqual(north[honor],0)

    def test_fourth_orphan_can_complete_kokushi(self):
        seen = [0]*34
        seen[27] = 4
        def risk(river, melds):
            return engine._single_opponent_danger(27,False,river,False,10,melds,seen,set())[0]
        self.assertGreater(risk(set(),0),0)
        self.assertEqual(risk({27},0),0)
        self.assertEqual(risk(set(),1),0)
        seen[8] = 4
        self.assertEqual(risk(set(),0),0)

