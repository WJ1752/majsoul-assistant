import hashlib
import json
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

    def test_model_and_report_match(self):
        report = json.loads((risk_model.MODEL_PATH.parents[1]/'risk_report.json').read_bytes())
        self.assertEqual(hashlib.sha256(risk_model.MODEL_PATH.read_bytes()).hexdigest(),report['model_sha256'])
        self.assertIsNotNone(risk_model.load())
        self.assertLess(report['model']['loss_rmse'],report['probability_only_loss_rmse'])

    def test_model_used_for_four_players_and_exported(self):
        c = next(c for c in engine.recommend_discards(self.board()).candidates if c.code=='5s')
        first,second,third = _candidate(c)['opponent_risks']
        self.assertEqual(first['loss'],0)
        self.assertEqual(first['source'],'rule')
        self.assertEqual(second['source'],'ron4-v1')
        self.assertTrue(0 < second['exposure'] < 1)
        self.assertEqual(c.deal_in_points,round(second['loss']+third['loss']))

    def test_missing_and_damaged_model(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'invalid.json'
            path.write_text('{"model": {},"sha256":"invalid"}')
            self.assertIsNone(risk_model.load(path))
            self.assertIsNone(risk_model.load(path.with_suffix('.absent')))
        with patch.object(risk_model,'load',return_value=None):
            self.assertTrue(all(r.source=='rule' for c in engine.recommend_discards(self.board()).candidates
                                for r in c.opponent_risks))

    def test_sanma_and_missing_markers_use_rules(self):
        board = self.board()
        board.player_count = 3
        board.rivers = board.rivers[:3] + [[]]
        board.melds = board.melds[:3] + [[]]
        board.riichi = board.riichi[:3] + [False]
        with patch.object(risk_model,'load',return_value=None) as load:
            board.dora_indicators = []
            engine.recommend_discards(board)
            load.assert_not_called()
            board.dora_indicators = ['4s']
            result = engine.recommend_discards(board)
            self.assertEqual(load.call_count, 1)
            load.assert_called_with(players=3,path=risk_model.SANMA_PATH)
            self.assertTrue(all(r.source=='rule' for c in result.candidates for r in c.opponent_risks))

    def test_selfplay_sanma_model_calibration_and_use(self):
        path = risk_model.SANMA_PATH
        packet = json.loads(path.read_bytes())
        self.assertEqual(hashlib.sha256(risk_model.encode(packet['model'])).hexdigest(),packet['sha256'])
        report = json.loads((path.parents[1]/'risk_report_sanma.json').read_bytes())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),report['model_sha256'])
        self.assertLess(report['model']['brier'],report['baseline']['brier'])
        self.assertLess(report['model']['expected_loss_rmse'],report['baseline']['expected_loss_rmse'])
        board = self.board()
        board.player_count = 3
        board.rivers = board.rivers[:3]+[[]]
        board.melds = board.melds[:3]+[[]]
        board.riichi = board.riichi[:3]+[False]
        candidates = engine.recommend_discards(board).candidates
        self.assertTrue(any(r.source=='ron3-selfplay-v1' for c in candidates for r in c.opponent_risks))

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

