"""Offline decisions and session replays. No live game or mouse events."""
import os
import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

from action_recognizer import Hit, center, discard_box
from adaptive import Planner
from autoplay import Action, Settings, STRATEGIES, decide, forbidden_discards, offered_tile, valid_hand
from autoplay_session import AutoplaySession
from board_recognizer import DetectedBox, RecognitionResult
from settlement import Settlement
from mahjong_engine import BoardState, code_to_34, recommend_discards


DRAW = '1m 2m 4m 0m 6m 8m 1p 2p 3p 3s 8s 9s 4z 7z'
READY = '1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z 7z'
TENPAI = READY[:-3]  # 1s or 4s
SANMA_DRAW = '1p 1p 1p 4p 4p 5p 7p 2s 4s 6s 7s 5z 5z 6s'
SANMA_OPEN = '1m 1p 3p 3p 6p 6p 1s 3s 7s 9s 5z'
PON = '5z 5z 2m 3m 4m 2p 3p 4p 4s 5s 6s 2s 8s'
CHI = '2m 3m 2p 3p 4p 6p 7p 8p 4s 5s 6s 2s 8s'
KAN = '1m 1m 1m 1m 4p 5p 6p 7p 8p 4s 5s 6s 2s 8s'
NORTH = '1m 1m 2p 3p 4p 6p 7p 8p 4s 5s 6s 2s 8s 4z'


def make_board(codes, *, players=4, offered='', groups=()):
    board = BoardState(codes.split(), player_count=players)
    board.melds[0] = [group.split() for group in groups]
    if offered:
        board.rivers[players - 1] = [offered]
    return board


def choose(board, *buttons, settings=Settings(), previous=None):
    prompts = set(buttons)
    return decide(board, recommend_discards(board), prompts, settings, offered_tile(board, prompts), previous)


class Decisions(unittest.TestCase):
    def test_all_discard_strategies(self):
        board = make_board(DRAW)
        advice = recommend_discards(board)
        for strategy, field in STRATEGIES.items():
            with self.subTest(strategy=strategy):
                self.assertEqual(choose(board, settings=Settings(strategy)),
                                 Action('discard', getattr(advice, field).code))

    def test_wins_and_invalid_prompts(self):
        board = make_board(READY.replace('7z', '1s'))
        self.assertIsNone(choose(board))
        self.assertEqual(choose(board, 'tsumo', 'kan', 'skip'), Action('tsumo'))
        self.assertEqual(choose(make_board(TENPAI, offered='1s'), 'ron', 'skip'), Action('ron'))
        self.assertIsNone(choose(make_board(''), 'ron'))
        self.assertIsNone(choose(make_board(PON), 'tsumo'))
        self.assertIsNone(choose(make_board(READY), 'skip'))

    def test_false_win_cannot_overrule_a_discard_or_call(self):
        for board in (make_board(SANMA_DRAW, players=3),
                      make_board(SANMA_OPEN, players=3, groups=['3z 3z 3z'])):
            self.assertEqual(recommend_discards(board).current_shanten, 2)
            expected = choose(board)
            self.assertEqual(expected.kind, 'discard')
            for prompts in [('ron',), ('tsumo',), ('pon', 'ron', 'skip'), ('chi',)]:
                self.assertEqual(choose(board, *prompts), expected)
            board.hand.pop()
            self.assertIsNone(choose(board, 'ron'))
        board = make_board(PON, offered='5z')
        self.assertEqual(choose(board, 'pon', 'ron', 'skip'), choose(board, 'pon', 'skip'))

    def test_ron_requires_a_real_wait_and_respects_discard_furiten(self):
        board = make_board(TENPAI, offered='4s')
        self.assertEqual(choose(board, 'ron'), Action('ron'))
        board.rivers[0] = ['1s']
        self.assertIsNone(choose(board, 'ron'))
        board.hand.append('4s')
        self.assertEqual(choose(board, 'tsumo'), Action('tsumo'))
        board = make_board(TENPAI, offered='8p')
        self.assertIsNone(choose(board, 'ron'))
        board.rivers[1] = ['1s']
        self.assertEqual(choose(board, 'ron'), Action('ron'))
        self.assertIsNone(decide(board, recommend_discards(board), {'ron'}, Settings(), offered='8p'))

    def test_called_discard_still_blocks_ron_on_another_wait(self):
        board = make_board(TENPAI, offered='4s')
        board.melds[1] = [['1s', '2s', '3s']]
        board.called_discards[0] = ['1s']
        self.assertIsNone(choose(board, 'ron'))
        self.assertFalse(board.rivers[0])
        self.assertEqual(recommend_discards(board).visible34[code_to_34('1s')], 1)

    def test_open_hand_seven_pairs_and_orphans_win(self):
        for board in (make_board('1p 2p 3p 4s 5s 6s 2s 3s 5z 5z', players=3,
                                 groups=['7z 7z 7z'], offered='1s'),
                      make_board('1p 1p 3p 3p 8p 8p 1s 1s 2s 2s 6s 6s 5s', players=3, offered='0s'),
                      make_board('1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z', players=3, offered='1z')):
            self.assertEqual(choose(board, 'ron'), Action('ron'))
        impossible = make_board('1p 2p 3p 4s 5s 6s 7s 8s 9s 5z', players=3,
                                groups=['5z 5z 5z'], offered='5z')
        self.assertIsNone(choose(impossible, 'ron'))  # fifth copy

    def test_riichi_requires_button_and_live_non_furiten_wait(self):
        board = make_board(READY)
        self.assertEqual(choose(board, 'riichi', 'skip'), Action('riichi', '7z'))
        self.assertEqual(choose(board), Action('discard', '7z'))
        self.assertEqual(choose(board, 'riichi', 'skip', settings=Settings(riichi=False)), Action('skip'))
        board.rivers[0] = ['1s']
        self.assertEqual(choose(board, 'riichi', 'skip'), Action('skip'))
        board.riichi[0] = True
        self.assertIsNone(choose(board))

    def test_meld_modes_and_danger(self):
        for codes, offer, kind, consume in [(PON, '5z', 'pon', ('5z', '5z')), (CHI, '4m', 'chi', ('2m', '3m'))]:
            board = make_board(codes, offered=offer)
            self.assertEqual(choose(board, kind, 'skip'), Action(kind, consume=consume, called=offer))
            self.assertEqual(choose(board, kind, 'skip', settings=Settings(calls='不吃碰')), Action('skip'))
            board.riichi[1] = True
            self.assertEqual(choose(board, kind, 'skip'), Action('skip'))
            self.assertEqual(choose(board, kind, 'skip', settings=Settings(calls='有就吃碰')).kind, kind)

    def test_ambiguous_river(self):
        board = make_board(PON.replace('8s', '2s'), offered='5z')
        board.rivers[1] = ['2s']
        self.assertEqual(offered_tile(board, {'pon'}), '')
        self.assertEqual(choose(board, 'pon', 'skip'), Action('skip'))
        self.assertEqual(choose(board, 'pon', 'skip', settings=Settings(calls='有就吃碰')), Action('pon'))

    def test_selective_chi_preserves_tanyao_on_actual_discard(self):
        codes = CHI.replace('8s', '1p')
        before = make_board(codes, offered='4m')
        after = make_board(codes[6:], groups=['2m 3m 4m'])
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                settings = Settings(strategy=strategy)
                call = choose(before, 'chi', 'skip', settings=settings)
                self.assertEqual(call.kind, 'chi')
                self.assertEqual(choose(after, settings=settings, previous=call), Action('discard', '1p'))

    def test_call_uses_planned_discard_without_advancing_live_state(self):
        # This test policy prefers a discard that breaks tenpai, erasing the gain from calling.
        planner = Planner(policies={4: [[1, .5, -3., 3.]]})
        for codes, offered, kind in [(PON, '5z', 'pon'), (CHI, '4m', 'chi')]:
            with self.subTest(kind=kind):
                board = make_board(codes, offered=offered)
                advice = recommend_discards(board)
                planner.apply(board, advice, -1)
                args = (board, advice, {kind, 'skip'}, Settings(), offered)
                self.assertEqual(decide(*args).kind, kind)
                before = deepcopy((board, advice, vars(planner)))
                with patch('adaptive.forecast') as forecast:
                    self.assertEqual(decide(*args, planner=planner), Action('skip'))
                    forecast.assert_not_called()
                self.assertEqual((board, advice, vars(planner)), before)

    def test_hypothetical_call_does_not_start_live_riichi_tracking(self):
        board = make_board(PON, offered='5z')
        board.riichi[1] = True
        planner = Planner(policies={4: [1.]})
        advice = recommend_discards(board)
        planner.apply(board, advice, -1)
        self.assertFalse(planner.riichi_start)
        call = decide(board, advice, {'pon', 'skip'}, Settings(calls='有就吃碰'), '5z', planner=planner)
        self.assertEqual(call.kind, 'pon')
        self.assertFalse(planner.riichi_start)
        self.assertFalse(planner.policy_applied)

    def test_kan_closed_open_and_added(self):
        self.assertEqual(choose(make_board(KAN), 'kan').consume, ('1m',) * 4)
        opened = make_board(KAN[3:], offered='1m')
        # Opening the terminal triplet leaves no ordinary winning route in one step.
        self.assertEqual(choose(opened, 'kan', 'pon', 'skip'), Action('skip'))
        opened = make_board('1m 1m 1m 4p 5p 6p 7p 8p 2s 8s', groups=['5z 5z 5z'], offered='1m')
        self.assertEqual(choose(opened, 'kan', 'pon', 'skip'), Action('kan', consume=('1m',) * 3, called='1m'))
        added = make_board(KAN[9:], groups=['1m 1m 1m'])
        self.assertEqual(choose(added, 'kan', 'skip'), Action('skip'))
        added = make_board('1m 4p 5p 6p 7p 8p 2s 8s', groups=['5z 5z 5z', '1m 1m 1m'])
        self.assertEqual(choose(added, 'kan'), Action('kan', consume=('1m',)))
        self.assertEqual(choose(added, 'kan', 'skip', settings=Settings(kan=False)), Action('skip'))

    def test_north(self):
        board = make_board(NORTH, players=3)
        self.assertEqual(choose(board, 'kita', 'skip'), Action('kita'))
        self.assertEqual(choose(board, 'kita', 'skip', settings=Settings(kita=False)), Action('skip'))
        self.assertEqual(choose(make_board(NORTH), 'kita', 'skip'), Action('skip'))
        self.assertFalse(valid_hand(make_board(DRAW, players=3)))

    def test_validation_and_kuikae(self):
        self.assertFalse(valid_hand(make_board(DRAW[9:])))
        self.assertFalse(valid_hand(make_board(DRAW[9:], groups=['1m 2m 6m'])))
        self.assertFalse(valid_hand(make_board(KAN.replace('4p', '1m'))))
        call = Action('chi', consume=('2m', '3m'), called='4m')
        self.assertEqual(forbidden_discards(call), {code_to_34('1m'), code_to_34('4m')})
        board = make_board('1m 4m 2p 3p 4p 6p 7p 8p 4s 5s 6s', groups=['2m 3m 4m'])
        self.assertNotIn(choose(board, previous=call).tile, ('1m', '4m'))

    def test_preserve_red_five(self):
        boxes = [DetectedBox(c, .83, (i * 20, 0, i * 20 + 18, 32)) for i, c in enumerate(['5m', '5m', '0m'])]
        self.assertIs(discard_box(boxes, '5m'), boxes[1])
        self.assertIs(discard_box(boxes, '0m'), boxes[2])
        self.assertIsNone(discard_box(boxes, '1m'))


class Replay(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((540, 960, 3), dtype=np.uint8)
        self.recognizer = Mock()
        self.click = Mock(return_value=True)
        self.session = AutoplaySession(self.recognizer, Settings(), burst=False)
        self.session.detector = Mock()
        self.clock = self.enterContext(patch('autoplay_session.monotonic', return_value=10.))

    def show(self, board, *buttons):
        self.boxes = [DetectedBox(code, .91, (i * 40, 461, i * 40 + 36, 530))
                      for i, code in enumerate(board.hand)]
        self.recognizer.recognize_hand_quick.return_value = ('default', self.boxes)
        self.recognizer.recognize_frames.return_value = RecognitionResult(board, 'default', self.boxes)
        self.session.detector.buttons.return_value = {k: Hit((660 + 100 * i, 400), .94)
                                                      for i, k in enumerate(buttons)}

    def tick(self, step=0.5):
        self.clock.return_value += step
        return self.session.tick(lambda: self.frame, self.click)

    @patch('autoplay_session.detect_settlement')
    def test_settlement_and_opt_in_rematch(self, detect):
        s = self.session
        s.round.observe(make_board(READY))
        s.planner.observe(make_board(READY))
        s.pending = Mock()
        detect.return_value = Settlement('hand', (800, 500))
        self.assertIn('单局结算', self.tick())
        self.tick()
        self.assertFalse(s.round.active)
        self.assertIsNone(s.pending)
        self.assertIsNotNone(s.prior_round)
        self.click.assert_called_once_with((800, 500))
        detect.return_value = Settlement('ranking', (820, 510))
        self.assertIn('自动连战已关闭', self.tick())
        self.assertIsNone(s.prior_round)
        self.assertEqual(s.clicks, 1)
        s.auto_rematch = True
        for kind in ('ranking', 'rank', 'rewards'):
            detect.return_value = Settlement(kind, (820, 510), (700, 510) if kind == 'rewards' else None)
            self.tick()
            self.tick()
        self.assertEqual([c.args[0] for c in self.click.call_args_list],
                         [(800, 500), (820, 510), (820, 510), (700, 510)])
        self.assertTrue(any(e.get('recognition', {}).get('target') == 'again' for e in s.review.events))
        self.recognizer.recognize_hand_quick.assert_not_called()
        detect.return_value = None
        self.show(make_board(TENPAI))
        self.tick()
        self.assertEqual(s.round.number, 2)
        self.assertFalse(s.result_pages)

    @patch('autoplay_session.detect_settlement')
    def test_rematch_requires_stable_button_and_permission(self, detect):
        page = Settlement('rewards', (820, 510), (700, 510))
        s = self.session
        s.auto_rematch = True
        detect.side_effect = [page, None, Settlement('rewards', page.confirm)]
        self.assertIn('等待画面稳定', self.tick())
        self.assertIn('未找到', self.tick())
        detect.side_effect = None
        detect.return_value = page
        for settings in (Settings(preview=True), Settings(coverage=True)):
            s.settings = settings
            self.assertIn('仅识别', self.tick())
        self.click.assert_not_called()
        s.settings = Settings()
        self.click.side_effect = [False, True]
        self.assertIn('已取消', self.tick())
        self.assertIn('已点再来一场', self.tick())
        self.assertEqual(s.clicks, 1)

    def test_cooldown_and_same_draw_on_next_turn(self):
        # Discard the drawn 7z, see the resulting hand, then draw 7z again.
        self.show(make_board(READY))
        self.tick()
        self.tick(.05)
        self.tick()
        self.assertEqual(self.click.call_count, 1)
        self.assertEqual(self.session.discard_attempt.action.tile, '7z')
        self.show(make_board(TENPAI))
        self.assertIn('等待摸牌', self.tick())
        self.show(make_board(READY))
        self.tick()
        self.assertEqual(self.click.call_count, 2)

    def test_false_ron_on_first_or_fresh_frame_does_not_freeze_draw(self):
        ghost = {'ron': Hit((660, 400), .96)}
        board = make_board(SANMA_DRAW, players=3)
        waiting = make_board(SANMA_DRAW, players=3)
        waiting.hand.remove(choose(board).tile)
        for prompts in ([ghost, {}], [{}, ghost], [ghost, ghost]):
            self.show(board)
            self.session.detector.buttons.side_effect = prompts
            self.assertIn('已点击 · 切', self.tick())
            self.assertEqual(self.click.call_args.args[0], center(discard_box(self.boxes, choose(board).tile)))
            self.show(waiting, 'ron')
            self.session.detector.buttons.side_effect = None
            self.assertIn('等待摸牌', self.tick())
        self.assertEqual(self.click.call_count, 3)

    def test_missing_tile_cannot_reset_a_spent_discard_retry(self):
        board = make_board(SANMA_DRAW, players=3)
        self.show(board)
        full = self.boxes
        self.tick()
        self.tick(2.)
        self.assertEqual(self.click.call_count, 2)
        # The draw is temporarily hidden, but the intended discard is still there.
        self.show(make_board(SANMA_DRAW[:-3], players=3))
        self.assertIn('确认切牌', self.tick())
        self.show(board)
        self.assertIn('接手', self.tick(2.))
        # Even the intended tile can be obscured for one frame.
        waiting = make_board(SANMA_DRAW, players=3)
        waiting.hand.remove(choose(board).tile)
        self.show(waiting, 'ron')
        self.recognizer.recognize_hand_quick.side_effect = [('default', self.boxes), ('default', full)]
        self.assertIn('确认切牌', self.tick())
        self.recognizer.recognize_hand_quick.side_effect = None
        self.show(board)
        self.assertIn('接手', self.tick(2.))
        self.assertEqual(self.click.call_count, 2)

    def test_stuck_discard_retries_once_then_rearms_on_river_progress(self):
        board = make_board(DRAW)
        self.show(board)
        self.tick()
        self.tick(.8)
        self.click.assert_called_once()
        self.tick(1.)
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.click.call_args_list[0], self.click.call_args_list[1])
        self.assertIn('接手', self.tick(5.))
        self.tick(10.)
        self.assertEqual(self.click.call_count, 2)
        board.rivers[0].append(choose(board).tile)
        self.show(board)
        self.tick(2.)
        self.assertEqual(self.click.call_count, 3)

    def test_discard_retry_rechecks_fresh_hand_and_cancelled_click(self):
        self.show(make_board(DRAW))
        self.tick()
        self.recognizer.recognize_hand_quick.side_effect = [('default', self.boxes), ('default', self.boxes[:-1])]
        self.tick(2.)
        self.click.assert_called_once()
        self.recognizer.recognize_hand_quick.side_effect = None
        self.click.return_value = False
        self.assertIn('取消', self.tick())
        self.click.return_value = True
        self.tick()
        self.tick(2.)
        self.assertEqual(self.click.call_count, 3)

    def test_false_ron_does_not_bypass_pending_checks(self):
        self.show(make_board(NORTH, players=3), 'kita')
        self.tick()
        self.show(make_board(NORTH, players=3), 'ron')
        self.assertIn('等待拔北', self.tick())
        self.click.assert_called_once()
        self.show(make_board(NORTH[:-3] + ' 7z', players=3), 'ron')
        self.tick()
        self.assertEqual(self.click.call_count, 2)

    def test_false_ron_during_riichi_selection(self):
        self.show(make_board(READY), 'riichi', 'skip')
        self.tick()
        self.show(make_board(READY), 'back', 'ron')
        self.tick()
        self.click.assert_called_with(center(self.boxes[-1]))
        self.assertIsNone(self.session.pending)

    def test_preview_never_sends_input(self):
        self.session.settings = Settings(preview=True)
        self.show(make_board(READY), 'riichi', 'skip')
        self.assertIn('未点击', self.tick())
        self.assertIsNone(self.session.pending)
        self.click.assert_not_called()

    def test_search_leaves_time_for_scoring_and_fresh_frame_checks(self):
        self.session.settings = Settings(coverage=True)
        self.show(make_board(READY))
        calls = 0

        def buttons(frame):
            nonlocal calls
            calls += 1
            if calls > 1:
                self.clock.return_value += .6
            return {}

        def search(board, advice, deadline):
            self.clock.return_value = max(self.clock.return_value, deadline)

        self.session.detector.buttons.side_effect = buttons
        with patch.object(self.session.planner, 'apply', side_effect=search):
            self.assertIn('未点击', self.tick())
        self.assertIsNotNone(self.session.last_key)
        self.click.assert_not_called()

    def test_slow_final_validation_still_cancels_input(self):
        self.show(make_board(READY))
        calls = 0

        def buttons(frame):
            nonlocal calls
            calls += 1
            if calls > 1:
                self.clock.return_value += 4.
            return {}

        self.session.detector.buttons.side_effect = buttons
        self.assertIn('过期', self.tick())
        self.assertIsNone(self.session.last_key)
        self.click.assert_not_called()

    def test_last_recommendation_keeps_original_sample_and_skips_repeats(self):
        s = self.session
        s.settings = Settings(coverage=True)
        board = make_board(READY)
        board.wall_remaining = 8
        self.show(board)
        from adaptive import forecast
        with patch('adaptive.forecast', side_effect=lambda b, a, deadline: forecast(b, a, float('inf'))):
            self.tick()
            self.tick()
            board.wall_remaining = 7
            self.tick()
        self.assertIsNone(s.previous_record)
        record = s.current_record
        self.assertEqual(record.samples, 32)
        self.assertEqual(record.candidate.code, s.scores[0].code)
        self.show(make_board(READY[3:]))  # user discarded a different tile
        self.tick()
        self.assertIs(s.previous_record, record)
        self.assertEqual(record.status, '建议')
        self.assertIsNone(s.current_record)
        self.show(make_board(DRAW))
        self.tick()
        self.assertIs(s.previous_record, record)
        self.assertIsNotNone(s.current_record)
        self.assertEqual(record.candidate.tenpai_samples, 32)
        s._reset_round()
        self.assertIsNone(s.previous_record)
        self.assertIsNone(s.current_record)
        self.click.assert_not_called()

    def test_consecutive_draws_without_waiting_frame_and_skip(self):
        s = self.session
        s.settings = Settings(preview=True)
        self.show(make_board(READY))
        self.tick()
        first = s.current_record
        next_board = make_board(READY)
        next_board.rivers[0] = ['7z']
        self.show(next_board)
        self.tick()
        self.assertIs(s.previous_record, first)
        second = s.current_record
        self.assertIsNot(first, second)
        self.show(make_board(PON, offered='7z'), 'pon', 'skip')
        self.tick()
        self.assertIs(s.previous_record, second)
        self.assertEqual(s.current_record.action.kind, 'skip')
        self.show(make_board(PON, offered='7z'))
        self.tick()
        self.assertEqual(s.previous_record.action.kind, 'skip')
        self.assertIsNone(s.previous_record.candidate)
        self.assertIsNone(s.current_record)
        self.click.assert_not_called()

    def test_failed_discard_and_retry_do_not_replace_history(self):
        s = self.session
        self.show(make_board(READY))
        self.click.return_value = False
        self.tick()
        self.assertIsNone(s.current_record)
        self.click.return_value = True
        self.tick()
        original = s.current_record
        self.tick(2.)
        self.assertIs(s.current_record, original)
        self.assertIsNone(s.previous_record)
        self.show(make_board(TENPAI))
        self.tick()
        self.assertEqual(s.previous_record.status, '已确认')
        self.assertIs(s.previous_record.candidate, original.candidate)
        self.assertIsNone(s.current_record)

    def test_sanma_coverage_matches_exported_decision(self):
        session = self.session
        session.settings = Settings(coverage=True)
        board = make_board(SANMA_DRAW, players=3)
        board.riichi[1] = True
        board.rivers[1] = '5s 5z 2z 4p 9s 7s 7z'.split()
        board.dora_indicators = ['2s']
        self.show(board)
        self.tick()
        self.assertIsNotNone(session.analysis)
        event = session.review.events[-1]
        self.assertEqual(event['input'], 'coverage')
        self.assertEqual(event['decision']['tile'], session.scores[0].code)
        self.assertEqual(session.decision.tile, '7s')
        self.click.assert_not_called()

    def test_changed_discard_blocks_retry_until_round_reset(self):
        session = self.session
        self.show(make_board(READY))
        self.tick()
        self.assertEqual(session.discard_attempt.action, Action('discard', '7z'))
        with patch('autoplay_session.decide', return_value=Action('discard', '5z')):
            self.assertIn('请接手', self.tick(2.))
        self.click.assert_called_once()
        session._reset_round()
        self.assertIsNone(session.discard_attempt)
        self.assertIsNone(session.last_key)

    def test_coverage_reuses_scores_until_board_change_and_clears_on_pause(self):
        session = self.session
        session.settings = Settings(coverage=True)
        board = make_board(READY)
        self.show(board)
        self.assertIn('未点击', self.tick())
        scores = session.scores
        self.assertEqual(len(scores), 3)
        self.assertEqual(session.review.events[-1]['input'], 'coverage')
        self.tick()
        self.assertIsNone(session.analysis)
        self.assertEqual(session.scores, scores)
        board.riichi[1] = True
        self.tick()
        self.assertIsNotNone(session.analysis)
        self.show(make_board(TENPAI))
        self.tick()
        self.assertFalse(session.scores)
        self.show(make_board(READY), 'riichi', 'skip')
        self.tick()
        self.assertEqual([m.code for m in session.scores], ['7z'])
        session.tick(lambda: None, self.click)
        self.assertFalse(session.scores)
        self.assertIsNone(session.coverage_cache)
        self.assertIsNone(session.pending)
        self.click.assert_not_called()

    def test_riichi_then_confirmed_discard_once(self):
        self.show(make_board(READY), 'riichi', 'skip')
        self.tick()
        self.click.assert_called_once_with((660, 400))
        self.show(make_board(READY), 'back')
        self.tick()
        self.click.assert_called_with(center(self.boxes[-1]))
        self.assertIsNone(self.session.pending)
        self.show(make_board(READY))
        self.tick()
        self.assertEqual(self.click.call_count, 2)
        self.show(make_board(TENPAI))
        self.tick()
        self.assertEqual(self.session.previous_record.action, Action('riichi', '7z'))
        self.assertEqual(self.session.previous_record.status, '已确认')

    def test_riichi_cancels_on_changed_hand_timeout_or_focus_loss(self):
        self.show(make_board(READY), 'riichi')
        self.tick()
        self.show(make_board(DRAW), 'back')  # same rightmost tile, different rest
        self.tick()
        self.tick(7.)
        self.assertIsNone(self.session.pending)
        self.assertEqual(self.click.call_count, 1)
        self.show(make_board(READY), 'riichi', 'skip')
        self.tick()
        self.assertIsNotNone(self.session.pending)
        self.session.tick(lambda: None, self.click)
        self.assertIsNone(self.session.pending)
        self.show(make_board(READY), 'back')
        self.tick()
        self.assertEqual(self.click.call_count, 2)

    def test_chi_picker_and_discard(self):
        self.show(make_board(CHI, offered='4m'), 'chi', 'skip')
        self.tick()
        self.show(make_board(CHI), 'back')
        with patch('autoplay_session.picker_point', return_value=(440, 320)):
            self.tick()
            self.tick()
        self.click.assert_called_with((440, 320))
        self.show(make_board(CHI[6:], groups=['2m 3m 4m']))
        self.tick()
        self.assertIsNone(self.session.pending)
        self.assertEqual(self.click.call_count, 3)

    def test_chi_preview_and_confirmed_discard_share_static_policy(self):
        hand = '2m 3m 8m 9m 1p 3p 6p 6p 1s 2s 7s'
        before = make_board(hand + ' 7p 8p', offered='9p')
        after = make_board(hand, groups=['7p 8p 9p'])
        after.called_discards[3] = ['9p']
        planner = self.session.planner
        # Penalize terminals so the discard changes from 9m to 8m.
        planner.policies[4] = [[10, .5, -1., 1.]]
        self.show(before, 'chi', 'skip')
        with patch.object(planner, 'preview_discards', wraps=planner.preview_discards) as preview:
            self.tick()
            preview.assert_called_once()
            simulated = preview.call_args.args[0]
        self.assertEqual(simulated.rivers, after.rivers)
        self.assertEqual(simulated.called_discards, after.called_discards)
        self.assertEqual(before.rivers[3], ['9p'])
        self.assertFalse(planner.policy_applied)
        call = self.session.decision
        self.assertEqual(call.kind, 'chi')
        self.assertEqual(choose(after, previous=call), Action('discard', '9m'))
        self.show(after)
        with patch('adaptive.Random') as rng:
            self.tick()
            rng.assert_not_called()
        self.assertTrue(planner.policy_applied)
        self.assertEqual(self.session.decision, Action('discard', '8m'))

    def test_partial_skip_requires_legal_pon_and_no_possible_ron(self):
        self.session.settings = Settings(calls='不吃碰')
        for hand, offered in [('1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 2s 5z 5z', '5z'), (PON, '1z')]:
            self.show(make_board(hand, offered=offered), 'pon', 'skip')
            self.session.detector.buttons.return_value['skip'] = Hit((760, 400), .8, partial=True)
            self.assertIn('操作提示未确认', self.tick())
        self.click.assert_not_called()
        self.show(make_board(PON, offered='5z'), 'pon', 'skip')
        hits = self.session.detector.buttons.return_value
        hits['skip'] = Hit((760, 400), .8, partial=True)
        self.session.detector.buttons.side_effect = [hits, {'pon': hits['pon']}]
        self.assertIn('操作提示有变化', self.tick())
        self.click.assert_not_called()
        self.session.detector.buttons.side_effect = None
        self.assertIn('已点击 · 跳过', self.tick())
        self.click.assert_called_once()

    def test_pon_and_unconfirmed_meld(self):
        self.show(make_board(PON, offered='5z'), 'pon', 'skip')
        self.tick()
        self.show(make_board(PON[6:], groups=['2m 3m 4m']))
        self.tick()
        self.click.assert_called_once()
        self.show(make_board(PON[6:], groups=['5z 5z 5z']))
        self.tick()
        self.assertEqual(self.click.call_count, 2)

    def test_second_pon_discards_once_despite_false_ron(self):
        # Three-player replay. West is already called when 2p is offered.
        self.session.settings = Settings(calls='有就吃碰')
        before = make_board('2p 2p 3p 7p 7p 8p 9p 9p 2z 2z', players=3,
                            groups=['3z 3z 3z'], offered='2p')
        self.show(before, 'pon', 'skip')
        self.assertIn('已点击 · 碰', self.tick())
        after = make_board('3p 7p 7p 8p 9p 9p 2z 2z', players=3, groups=['3z 3z 3z', '2p 2p 2p'])
        self.show(after, 'ron', 'skip')
        self.assertIn('已点击 · 切三筒', self.tick())
        self.click.assert_called_with(center(self.boxes[0]))
        self.assertIsNone(self.session.pending)
        after.hand.pop(0)
        after.rivers[0] = ['3p']
        after.rivers[1] = ['6z']
        after.rivers[2] = ['6p']
        self.show(after, 'ron')  # This hand waits on 8p, neither river ends with it.
        self.assertIn('等待摸牌', self.tick())
        self.assertEqual(self.click.call_count, 2)

    def test_chi_with_wrong_sequence_waits_for_the_expected_meld(self):
        self.show(make_board(CHI, offered='4m'), 'chi', 'skip')
        self.tick()
        self.show(make_board(CHI[6:], groups=['1m 2m 3m']))
        self.tick()
        self.click.assert_called_once()
        self.show(make_board(CHI[6:], groups=['2m 3m 4m']))
        self.tick()
        self.assertEqual(self.click.call_count, 2)

    def test_third_pon_waits_for_visible_call_and_restores_missing_old_group(self):
        from autoplay_session import Pending
        groups = ['5p 4p 6p', '4m 2m 3m']
        before = make_board('7m 2p 2p 8p 8p 9p 5z', groups=groups, offered='8p')
        action = Action('pon', consume=('8p', '8p'), called='8p')
        self.session.pending = Pending(action, RecognitionResult(before, 'default'), self.frame.shape, 10.)
        # A single dropped face must not route the session to the fast waiting loop.
        self.show(make_board('7m 2p 2p 9p', groups=groups))
        self.assertIn('接手', self.tick(3.1))
        self.assertEqual(self.session.phase, '需接手')
        self.show(make_board('7m 2p 2p 9p 5z', groups=groups))
        self.assertIn('接手', self.tick(3.1))
        self.click.assert_not_called()
        partial = make_board('7m 2p 2p 9p 5z', groups=[groups[1], '8p 8p 8p'])
        self.show(partial)
        self.assertIn('已点击 · 切', self.tick())
        self.assertTrue(self.session.recognition['recovered'])
        self.assertEqual(self.session.confirmed, action)
        self.assertEqual(len(partial.melds[0]), 2)
        self.tick()
        self.click.assert_called_once()

    def test_fourth_pon_rejects_conflicting_then_accepts_visible_group(self):
        from autoplay_session import Pending
        groups = ['5p 4p 6p', '4m 2m 3m', '8p 8p 8p']
        before = make_board('7m 2p 2p 9p', groups=groups, offered='2p')
        action = Action('pon', consume=('2p', '2p'), called='2p')
        self.session.pending = Pending(action, RecognitionResult(before, 'default'), self.frame.shape, 10.)
        self.show(make_board('7m 9p', groups=[groups[0], '2p 3p 4p']))
        self.tick()
        self.click.assert_not_called()
        self.show(make_board('7m 9p', groups=[groups[0], '2p 2p 2p']))
        self.tick()
        self.assertEqual(self.session.confirmed, action)
        self.click.assert_called_once()

    def test_declined_kita_then_normal_discard(self):
        board = make_board('1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z 2s', players=3)
        self.show(board, 'kita', 'riichi', 'skip')
        self.tick()
        self.assertEqual(self.session.decision, Action('skip'))
        self.show(board)
        self.tick()
        self.assertEqual(self.session.decision, Action('discard', '2s'))
        self.assertEqual(self.click.call_count, 2)

    def test_no_yaku_draw_discards_once_and_real_win_waits_for_prompt(self):
        board = make_board('3p 4p 5p 6p 7p 8p 2s 3s 5s 5s 1s', groups=['2m 3m 4m'])
        board.wall_remaining = 30
        self.show(board)
        self.tick()
        self.assertEqual(self.session.decision, Action('discard', '1s'))
        self.tick()
        self.click.assert_called_once_with(center(self.boxes[-1]))
        board.hand.pop()
        self.show(board)
        self.tick()
        board.hand.append('4s')
        self.show(board)
        self.tick()
        self.click.assert_called_once()
        self.show(board, 'tsumo')
        self.tick()
        self.assertEqual(self.session.decision, Action('tsumo'))
        self.assertEqual(self.click.call_count, 2)

    def test_only_new_river_end_resolves_ambiguous_pon(self):
        board = make_board('4m 6m 6m 7m 3p 4p 6p 1s 1s 9s 1z 7z 7z')
        board.dora_indicators = ['4z']
        board.rivers = [['6z','2z'], ['3z','1s'], ['5z','9s'], ['9m','6z']]
        board.melds[3] = [['5z']*3]
        board.round_label, board.seat_wind = '东3局', '东'
        board.rounds_to_all_last, board.self_dealer = 1, True
        self.session.settings = Settings(calls='有就吃碰')
        self.show(board)
        self.tick()
        board.rivers[3].append('7z')
        self.assertFalse(offered_tile(board, {'pon'}))
        self.show(board, 'pon', 'skip')
        self.tick()
        self.assertEqual(self.session.decision, Action('pon', consume=('7z','7z'), called='7z'))
        self.session._reset_round()
        board.round_label, board.seat_wind = '', '北'
        board.rounds_to_all_last, board.self_dealer = None, False
        self.session._carry_round(board)
        self.assertEqual(self.session.planner.match.remaining, 0)
        self.assertEqual(self.session.planner.round_label, '东4局')
        self.assertFalse(self.session.planner.match.scores)
        self.assertIsNone(self.session.planner.last_discard_seat)

    def test_replacement_complete_hand_waits_for_delayed_rinshan(self):
        from autoplay_session import Pending
        self.show(make_board('1m 1m 1m 1m 3p 4p 5p 2s 3s 5s 5s', groups=['2m 3m 4m']))
        before = self.recognizer.recognize_frames.return_value
        self.session.pending = Pending(Action('kan'), before, self.frame.shape, 10.)
        board = make_board('3p 4p 5p 2s 3s 5s 5s 1s', groups=['2m 3m 4m', '1m 1m 1m 1m'])
        board.concealed_kans = [0]
        self.show(board)
        for _ in range(2):
            self.assertIn('等待补牌自摸', self.tick())
        self.click.assert_not_called()
        self.show(board, 'tsumo', 'skip')
        self.tick()
        self.assertEqual(self.session.decision, Action('tsumo'))

    def test_kan_waits_for_replacement(self):
        self.show(make_board(KAN), 'kan')
        self.tick()
        self.show(make_board(KAN))
        self.tick()
        self.click.assert_called_once()
        self.show(make_board(KAN[12:] + ' 7z', groups=['1m 1m 1m 1m']))
        self.tick()
        self.assertEqual(self.click.call_count, 2)

    def test_kita_waits_for_replacement_including_second_north(self):
        self.show(make_board(NORTH, players=3), 'kita')
        self.tick()
        self.tick()
        self.show(make_board(NORTH, players=3))
        self.tick()
        self.click.assert_called_once()
        again = make_board(NORTH, players=3)
        again.kita[0] = 1
        self.show(again, 'kita')
        self.tick()
        self.assertEqual(self.click.call_count, 2)

    def test_changed_buttons_hand_or_target(self):
        self.show(make_board(TENPAI, offered='4s'), 'ron', 'skip')
        self.session.detector.buttons.side_effect = [{'ron': Hit((660, 400), .96)}, {}]
        self.tick()
        self.session.detector.buttons.side_effect = None
        self.recognizer.recognize_hand_quick.side_effect = [('default', self.boxes), ('default', self.boxes[:-1])]
        self.tick()
        self.recognizer.recognize_hand_quick.side_effect = None
        self.session.tick(Mock(side_effect=[self.frame, None]), self.click)
        self.click.assert_not_called()
        self.tick()
        self.click.assert_called_once_with((660, 400))

    def test_failed_click_can_retry(self):
        self.show(make_board(NORTH, players=3), 'kita')
        self.click.return_value = False
        self.tick()
        self.assertIsNone(self.session.last_key)
        self.tick()
        self.assertEqual(self.click.call_count, 2)
        self.assertEqual(self.recognizer.recognize_frames.call_args.kwargs['mode_pref'], '3p')

    def test_unresponsive_buttons_retry_only_once(self):
        for board, prompt, expected in [
            (make_board(READY), 'riichi', 'riichi'),
            (make_board(NORTH, players=3), 'kita', 'kita'),
            (make_board(TENPAI, offered='1s'), 'ron', 'ron'),
            (make_board(READY.replace('7z', '1s')), 'tsumo', 'tsumo'),
            (make_board(PON, offered='5z'), 'pon', 'pon'),
            (make_board(KAN), 'kan', 'kan'),
            (make_board(PON, offered='7z'), 'pon', 'skip'),
        ]:
            with self.subTest(prompt=prompt, expected=expected):
                self.session = AutoplaySession(self.recognizer, Settings(), burst=False)
                self.session.detector = Mock()
                self.click.reset_mock()
                self.show(board, prompt, 'skip')
                self.tick()
                self.assertEqual(self.session.decision.kind, expected)
                self.tick(1.4)
                self.click.assert_called_once()
                self.assertIn('重试', self.tick(.2))
                self.assertIn('接手', self.tick(2))
                self.tick(10)
                self.assertEqual(self.click.call_count, 2)
                self.assertEqual(self.session.retries, 1)
                self.assertEqual(self.click.call_args_list[0], self.click.call_args_list[1])

    def test_retry_rejects_movement_table_change_and_unstable_frame(self):
        board = make_board(TENPAI, offered='1s')
        self.show(board, 'ron', 'skip')
        self.tick()
        self.show(board, 'skip', 'ron')
        self.assertIn('接手', self.tick(2))
        board.dora_indicators.append('9s')
        self.show(board, 'ron', 'skip')
        self.assertIn('牌桌信息变化', self.tick(2))
        board.dora_indicators.clear()
        self.session.detector.buttons.side_effect = [self.session.detector.buttons.return_value, {}]
        self.assertIn('提示有变化', self.tick(2))
        self.click.assert_called_once()

    def test_missed_prompt_does_not_rearm_until_river_progress(self):
        board = make_board(PON, offered='7z')
        self.show(board, 'pon', 'skip')
        self.tick()
        self.tick(2)
        self.show(board)
        self.tick(2)
        self.show(board, 'pon', 'skip')
        self.assertIn('接手', self.tick(2))
        self.assertEqual(self.click.call_count, 2)
        board.rivers[1].append('6z')
        self.tick()
        self.assertEqual((self.session.clicks, self.session.retries), (3, 1))

    def test_riichi_selection_retry_then_confirm(self):
        self.show(make_board(READY), 'riichi', 'skip')
        self.tick()
        self.show(make_board(READY), 'back')
        self.tick()
        self.tick(2)
        self.assertIn('接手', self.tick(2))
        self.assertEqual((self.session.clicks, self.session.retries), (3, 1))
        self.show(make_board(TENPAI))
        self.tick()
        self.assertEqual(self.session.confirmed, Action('discard', '7z'))
        self.assertEqual(self.session.phase, '等待摸牌')
        self.assertIsNone(self.session.selection)

    def test_picker_retry_only_once(self):
        self.show(make_board(CHI, offered='4m'), 'chi', 'skip')
        self.tick()
        self.show(make_board(CHI), 'back')
        with patch('autoplay_session.picker_point', return_value=(440, 320)):
            self.tick()
            self.tick(2)
            self.assertIn('接手', self.tick(2))
        self.assertEqual((self.session.clicks, self.session.retries), (3, 1))

    def test_retry_rechecks_rivers_after_analysis(self):
        self.show(make_board(TENPAI, offered='1s'), 'ron', 'skip')
        self.tick()
        first = self.recognizer.recognize_frames.return_value
        self.show(make_board(TENPAI, offered='4s'), 'ron', 'skip')
        self.recognizer.recognize_frames.side_effect = [first, self.recognizer.recognize_frames.return_value]
        self.assertIn('已取消重试', self.tick(2))
        self.click.assert_called_once()

    def test_preview_rechecks_after_fresh_frame_rejection(self):
        self.session.settings = Settings(preview=True)
        self.show(make_board(READY))
        self.tick()
        self.show(make_board(READY), 'riichi', 'skip')
        detector = self.session.detector.buttons
        detector.side_effect = [detector.return_value, {}]
        self.assertIn('提示有变化', self.tick())
        detector.side_effect = None
        self.assertIn('预演 · 立直', self.tick())
        self.click.assert_not_called()

    def test_opponent_actions_are_seen_while_waiting(self):
        board = make_board(TENPAI)
        self.show(board)
        self.tick()
        self.assertEqual(self.session.phase, '等待摸牌')
        board.rivers[1].append('9m')
        board.riichi[1] = True
        self.tick(2.2)
        self.assertEqual(self.session.planner.threat, 1.)
        self.assertEqual(self.session.review.events[-1]['board']['rivers'][1], ['9m'])
        self.click.assert_not_called()

    def test_lone_skip_on_added_kan_never_clicks_and_reports_delay(self):
        board = make_board('0p 7p 9p 6s 6s 7s 8s 9s 6z 6z 1z', players=3, groups=['1z 1z 1z'])
        self.show(board, 'skip')
        self.assertNotIn('接手', self.tick())
        self.assertIn('请接手', self.tick(1.6))
        self.click.assert_not_called()
        self.show(board, 'kan', 'skip')
        self.session.detector.buttons.return_value['kan'] = Hit((660, 400), .94, partial=True)
        self.tick()
        self.click.assert_called_once()

    def test_partial_kan_without_a_pon_stays_unconfirmed(self):
        self.show(make_board(READY), 'kan', 'skip')
        self.session.detector.buttons.return_value['kan'] = Hit((660, 400), .94, partial=True)
        self.tick()
        self.assertEqual(self.session.prompts, ('skip',))
        self.click.assert_not_called()

    def test_deal_and_result_fragments_do_not_request_takeover(self):
        self.show(make_board('1z'))
        self.tick()
        self.tick(2.1)
        self.show(make_board('1p 2p 3p 4p 5p 6p 7p 8p'))
        self.assertNotIn('接手', self.tick(1.5))
        self.show(make_board(TENPAI))
        self.tick(2.1)
        self.show(make_board('1z', groups=['3z 3z 3z']))
        for step in (.5, 2.1, 2.1, 2.1):
            self.assertIn('等待手牌稳定', self.tick(step))
            self.assertEqual(self.session.waiting_hand, tuple(TENPAI.split()))
        self.assertEqual(self.session.round.number, 1)
        self.click.assert_not_called()

        # A plausible hand with a persistently missing group still needs help.
        self.show(make_board(SANMA_OPEN, players=3))
        self.assertNotIn('接手', self.tick())
        self.assertIn('接手', self.tick(3.1))

    def test_focus_loss_is_not_elapsed_settlement_time(self):
        self.show(make_board(TENPAI))
        self.tick()
        self.show(make_board(''))
        self.tick()
        self.session.tick(lambda: None, self.click)
        self.tick(10.)
        self.assertTrue(self.session.round.active)

    def test_preview_reacts_to_opponent_without_hand_change(self):
        self.session.settings = Settings(preview=True)
        board = make_board(READY)
        self.show(board)
        self.tick()
        self.tick(2)
        self.assertIsNone(self.session.analysis)
        board.riichi[1] = True
        board.rivers[1].append('2p')
        self.tick(2)
        self.assertIsNotNone(self.session.analysis)
        self.assertEqual(self.session.review.events[-1]['input'], 'preview')
        self.click.assert_not_called()

    def test_json_records_actual_input_confirmation_and_frozen_board(self):
        board = make_board(READY)
        self.show(board)
        self.tick()
        self.tick(2)
        board.hand.clear()
        self.show(make_board(TENPAI))
        self.tick()
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'review.json'
        self.session.review.save(path)
        data = json.loads(path.read_text(encoding='utf8'))
        self.assertEqual(data['schema'], 'advisor.review.v1')
        first, retry, confirm = data['events']
        self.assertEqual(first['board']['hand'], READY.split())
        self.assertEqual(first['input'], 'sent')
        self.assertIn('forecast_depth', first)
        self.assertIn('forecast_samples', first)
        self.assertIn('7z', [c['code'] for c in first['candidates']])
        self.assertEqual(retry['input'], 'retry')
        self.assertEqual(confirm['confirmed'], first['decision'])
        self.assertEqual(confirm['board_id'], retry['id'])
        self.assertNotIn('frame', first)

    def test_tsumo_animation_waits_until_sustained_absence(self):
        board = make_board('3m 3m 6m 6m 7m 7m 8p 8p 5s 6s 6s 6z 6z 5s')
        board.riichi[0] = True
        self.show(board, 'tsumo', 'skip')
        self.assertIn('已点击 · 自摸', self.tick())
        self.show(board)
        self.assertIn('等待结算', self.tick(1.3))
        self.assertEqual(self.session.phase, '自摸待确认')
        self.show(make_board(TENPAI))  # partial hand under the animation
        self.assertIn('等待结算', self.tick(1.5))
        self.show(make_board(''))
        self.assertIn('等待结算', self.tick(.8))
        self.assertIn('疑似结算 · 已点自摸', self.tick(2.6))
        self.assertFalse(any('confirmed' in e or e['phase'] == '需接手'
                             for e in self.session.review.events))
        self.click.assert_called_once()

    def test_ron_animation_timeout_does_not_claim_success_or_click(self):
        board = make_board(TENPAI, offered='1s')
        self.show(board, 'ron', 'skip')
        self.tick()
        self.show(board)
        self.assertIn('等待结算', self.tick(2))
        self.assertEqual(self.session.phase, '荣和待确认')
        self.assertIn('接手', self.tick(6))
        self.assertIsNone(self.session.confirmed)
        self.assertTrue(self.session.round.active)
        self.click.assert_called_once()

    def test_false_white_dragon_tail_does_not_block_next_draw(self):
        board = make_board('4p 4p 5p 5p 3s 3s 3s 7s 8s 9s 3z 3z 6z', players=3)
        board.rivers[0] = '2z 1p 1m 1z 2s'.split()
        board.rivers[1] = '9m 9p 9s 6z 1z 1s 7p'.split()
        board.rivers[2] = '1m 9m 1p 8s 5z 5z'.split()
        board.melds[1] = [['7z'] * 3]
        self.show(board)
        self.tick()
        board.rivers[2].extend(['1m', '5z', '5z', '5z'])
        self.assertIn('遮挡', self.tick(2.1))
        self.assertEqual(self.session.round.rivers[2], 6)
        del board.rivers[2][-3:]
        board.hand.append('7p')
        self.show(board)
        self.assertIn('已点击 · 切', self.tick())
        self.click.assert_called_once()

    def test_riichi_animation_does_not_publish_truncated_river(self):
        board = make_board(TENPAI)
        board.rivers[0] = '2m 3z 1p 7z 7z 2z'.split()
        self.show(board)
        self.tick()
        board.riichi[0] = True
        board.rivers[0] = ['2m', '1s']
        self.assertIn('等待复核', self.tick(2.1))
        self.assertNotIn('board', self.session.review.events[-1])
        self.assertEqual(self.session.round.rivers[0], 6)
        board.rivers[0] = '2m 3z 1p 7z 7z 2z 1s'.split()
        self.tick(2.1)
        self.assertEqual(self.session.round.rivers[0], 7)
        self.assertEqual(self.session.phase, '已立直')
        self.click.assert_not_called()

    def test_settlement_flash_does_not_count_or_play_old_hand_again(self):
        self.show(make_board(SANMA_DRAW, players=3))
        self.tick()
        self.show(make_board(''))
        self.tick(1.)
        self.tick(3.)
        self.show(make_board(SANMA_DRAW, players=4))
        self.assertIn('疑似结算', self.tick(4.))
        self.assertFalse(self.session.round.active)
        self.assertEqual(self.session.round.number, 1)
        self.assertEqual(self.click.call_count, 1)
        self.show(make_board(READY))
        self.tick()
        self.assertEqual(self.session.round.number, 2)

    def test_sustained_absence_resets_round_and_preserves_weights(self):
        from adaptive import Match
        planner = self.session.planner
        planner.policies[4] = [1.]
        self.session.planner.match = Match((25000,) * 4, 1)
        self.session.planner.weights = (1.,) * 6
        self.show(make_board(TENPAI, offered='1s'), 'ron')
        self.tick()
        self.show(make_board(''))
        self.tick()
        self.tick(2)
        self.assertTrue(self.session.round.active)
        self.assertIn('已点荣和', self.tick(1))
        self.assertIsNone(self.session.button_attempt)
        self.assertEqual(self.session.planner.match, Match())
        self.assertEqual(self.session.planner.weights, (1.,) * 6)
        self.show(make_board(READY))
        self.tick()
        self.assertEqual(self.session.round.number, 2)
        self.assertIs(self.session.planner, planner)
        self.assertTrue(planner.policy_applied)
