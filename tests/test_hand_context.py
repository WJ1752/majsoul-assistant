import unittest
from unittest.mock import patch

import mahjong_engine as engine
import risk_model


READY = '1m 1m 1p 2p 3p 0s 6s 7s 2s 3s 5z 5z 5z 7z'


class HandContext(unittest.TestCase):
    def test_called_discard_causes_furiten_but_is_visible_only_in_the_meld(self):
        board = engine.BoardState(READY.split(), honba=1, riichi_sticks=2)
        board.rivers[0] = ['7p']
        board.called_discards[0] = ['1s']
        board.melds[1] = [['1s'] * 3]
        advice = engine.recommend_discards(board)
        wait = next(c for c in advice.candidates if c.code == '7z')
        self.assertCountEqual(board.river_history(0), ['7p', '1s'])
        self.assertEqual(board.rivers[0], ['7p'])
        self.assertEqual(wait.ukeire_tiles, [(engine.code_to_34('1s'), 1), (engine.code_to_34('4s'), 4)])
        self.assertTrue(wait.furiten)
        self.assertFalse(advice.can_riichi)
        self.assertEqual((wait.est_points, wait.dama_points, wait.riichi_points), (6300, 0, 0))

    def test_riichi_and_table_bonuses_are_scored_once_including_red_five(self):
        for players, bonus, tsumo, declared in [(3, 2400, 3000, 5900), (4, 2600, 4000, 7900)]:
            with self.subTest(players=players):
                board = engine.BoardState(READY.split(), player_count=players, seat_wind='南',
                                          honba=2, riichi_sticks=2)
                wait = next(c for c in engine.recommend_discards(board).candidates if c.code == '7z')
                self.assertEqual((wait.est_points, wait.dama_points, wait.riichi_points),
                                 (tsumo + bonus, 2600 + bonus, 5200 + bonus))
                board.riichi[0] = True
                advice = engine.recommend_discards(board)
                self.assertFalse(advice.can_riichi)
                self.assertEqual([c.code for c in advice.candidates], ['7z'])
                locked = advice.balanced_best
                self.assertIn('立直', locked.yaku_tags)
                self.assertEqual((locked.est_han, locked.est_points, locked.riichi_points),
                                 (4, declared + bonus, wait.riichi_points))
                board.hand.pop()
                self.assertEqual(engine.recommend_discards(board).current_points, declared + bonus)

    def test_called_red_is_safe_only_for_its_discarder_and_honba_follows_prediction(self):
        tile = engine.code_to_34('5s')
        for players, bonus in [(3, 400), (4, 600)]:
            board = engine.BoardState(['5s'], player_count=players, honba=2, riichi_sticks=3,
                                      dora_indicators=['1p'])
            board.riichi[1] = True
            board.called_discards[players-1] = ['0s']
            board.melds[0] = [['0s', '5s', '5s']]
            for predictor, base in [(None, 5200), (True, 3900)]:
                with self.subTest(players=players, predictor=predictor):
                    risks = []
                    with patch.object(risk_model, 'predict', return_value=(.1, 3900)) as predict:
                        options = {'predictor': predictor} if predictor else {}
                        engine.discard_risk(tile, False, board, engine.build_visible34(board), [10],
                                            details=risks, **options)
                    safe = risks[-1]
                    self.assertEqual((safe.danger, safe.ron_points, safe.loss), (0, 0, 0))
                    self.assertEqual(risks[0].ron_points, base + bonus)
                    if predictor:
                        row = dict(zip(risk_model.FEATURES, predict.call_args_list[0].args[1]))
                        self.assertEqual(row['rule_points'], 5200)
                        self.assertEqual((row['river_count'], row['recent'], row['last']), (0, 0, 0))
                        self.assertEqual(risks[0].loss, .1 * (base + bonus))
                    else:
                        predict.assert_not_called()
                        self.assertEqual(risks[0].source, 'rule')
