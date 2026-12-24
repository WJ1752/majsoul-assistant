from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from autoplay import Action, Settings
from autoplay_session import AutoplaySession
from mahjong_engine import BoardState, recommend_discards
from screen_actor import DesktopActors, ScreenActor, action_for, verified_path
from screen_events import Claim, IncompleteBoard, check_board, interval, turns
from screen_opponent import ReplayObservation, discard
from selfplay import T


class ScreenPolicy(unittest.TestCase):
    def test_vision_release_binds_both_versions_and_keeps_inference_checks(self):
        from certify_actors import VISION_FILES, validate_runtime
        schedule = {'files': dict.fromkeys(VISION_FILES, 'original')}
        schedule['files']['screen_actor.py'] = 'policy'
        vision = {name: dict(assessment_sha256='original', desktop_sha256='updated') for name in VISION_FILES}
        live = dict.fromkeys(VISION_FILES, 'updated')
        live['screen_actor.py'] = 'policy'
        with patch('certify_actors.actor_files', side_effect=live.copy):
            validate_runtime(schedule, vision)
            with self.assertRaises(ValueError):
                validate_runtime(schedule)
            for name in VISION_FILES:
                for field in ('assessment_sha256', 'desktop_sha256'):
                    with self.assertRaises(ValueError):
                        validate_runtime(schedule, {**vision, name: {**vision[name], field: 'other'}})
            live['screen_actor.py'] = 'other'
            with self.assertRaises(ValueError):
                validate_runtime(schedule, vision)

    def test_verify_both_files_and_detect_changed_weights(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            actors = {}
            for n in (3,4):
                raw = bytes([n])
                actors[str(n)] = {'sha256':sha256(raw).hexdigest()}
                (root/f'actor{n}.safetensors').write_bytes(raw)
            (root/'manifest.json').write_text(json.dumps(dict(version=1, actors=actors)))
            path = verified_path(4, root)
            path.write_bytes(b'wrong actor')
            with self.assertRaises(ValueError):
                verified_path(4, root)
            self.assertTrue(verified_path(3, root).is_file())

    def test_same_draw_after_dismissing_prompt_keeps_one_history(self):
        hand = '1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z 7z'.split()
        b = BoardState(hand)
        frame = SimpleNamespace(actions=((0, dict(type='dahai', pai='C')),
                                         (1, dict(type='reach_dahai', pai='C'))))
        infer = Mock(return_value=np.array([2.,1.]))
        with patch('screen_actor.ScreenProjector') as projector:
            projector.return_value.stats = Counter()
            projector.return_value.project.return_value = ([frame], True)
            actor = ScreenActor(4, infer)
            desktop = object.__new__(DesktopActors)
            desktop.current = actor
            self.assertEqual(desktop.decide(b, {'skip','riichi'}, None, None), Action('skip'))
            self.assertEqual(desktop.decide(b, set(), None, None), Action('discard', '7z'))
            self.assertEqual(infer.call_count, 1)
            self.assertEqual(actor.choices, [(Action('discard','7z'),1.)])
            session = AutoplaySession(None, Settings(), actor=desktop)
            advice = recommend_discards(b)
            self.assertEqual(session._model_action(b, {'skip','riichi'}, None, advice, False), Action('skip'))
            b.scores = [26000, 24000, 25000, 25000]
            self.assertEqual(session._model_action(b, set(), None, advice, False), Action('discard', '7z'))
            self.assertEqual(infer.call_count, 1)
            b.rivers[0].append('7z')
            session._model_action(b, set(), None, advice, False)
            self.assertEqual(infer.call_count, 2)
            self.assertIsNone(session.skipped_draw)
            desktop.reset()
            self.assertIsNone(desktop.decide(b, {'skip'}, None, None))
            self.assertIsNone(actor.ranking)

    def test_called_discard_must_leave_a_live_offer(self):
        tails = [['4s'], ['1p','8s'], ['2p'], []]
        claims = [Claim(1,'pon',('3p','3p','3p')), Claim(3,'chi',('3p','4p','5p'))]
        result = turns(0, tails, claims, {3}, '4s', responding=True)
        self.assertEqual(result[-1], (2,'2p',None))
        self.assertEqual(len(result), 6)
        self.assertIsNone(turns(0, tails, claims, {3}, '1s', responding=True))

    def test_interrupted_turn_order_requires_a_separate_unprompted_draw(self):
        hand = '1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z 7z'.split()
        b = BoardState(hand, ['4m'], seat_wind='东', rivers=[['1p'], ['5p'], [], ['9p']])
        with self.assertRaises(IncompleteBoard):
            interval(None, None, b, set())
        with self.assertRaises(IncompleteBoard):
            interval(None, None, b, {'riichi'}, gaps=2)
        events, source = interval(None, None, b, set(), gaps=2)
        self.assertIsNone(source)
        self.assertEqual([(e['actor'],e['pai']) for e in events if e['type'] == 'dahai'],
                         [(0,'1p'), (1,'5p'), (3,'9p')])
        self.assertEqual(events[-1], dict(type='tsumo', actor=0, pai='C'))

    def test_recovery_cannot_skip_the_callers_discard(self):
        claim = Claim(0, 'pon', ('2s','2s','2s'))
        self.assertIsNone(turns(2, [[],[],['8p']], [claim], {0}, '2s', gaps=2))
        plan = turns(2, [['6s'],[],['8p']], [claim], {0}, '2s', gaps=2)
        self.assertEqual(plan, ((2,'2s',claim), (0,'6s',None), (2,'8p',None)))

    def test_red_variant_riichi_and_visible_abort(self):
        self.assertEqual(action_for(dict(type='reach_dahai',pai='5pr')), Action('riichi','0p'))
        self.assertEqual(action_for(dict(type='ryukyoku',reason='kyuushu')), Action('abort'))
        self.assertEqual(action_for(dict(type='kita')), Action('kita'))
        legal = [SimpleNamespace(action_type=T.DISCARD,tile=t) for t in (52,53,54)]
        self.assertIs(discard('0p', legal, 54), legal[0])
        self.assertIs(discard('5p', legal, 54), legal[2])
        with self.assertRaises(IncompleteBoard):
            check_board(BoardState('1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z 7z'.split(),player_count=3))

    def test_replay_restores_unclaimed_river_and_rightmost_draw(self):
        events = [dict(type='start_kyoku'),dict(type='dahai',actor=1,pai='3p'),
                  dict(type='chi',actor=2,target=1,pai='3p'),dict(type='dahai',actor=2,pai='2s'),
                  dict(type='tsumo',actor=3,pai='?'),dict(type='dahai',actor=3,pai='E'),
                  dict(type='tsumo',actor=0,pai='1m')]
        o = Mock(player_id=0,round_wind=0,kyoku_index=0)
        o.new_events.return_value = list(map(json.dumps, events))
        o.legal_actions.return_value = [SimpleNamespace(action_type=T.DISCARD)]*2
        b = BoardState('1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z 7z'.split())
        with patch('screen_observation.board_view',return_value=b):
            board, buttons = ReplayObservation(4).read(o)
        self.assertEqual(board.hand[-1], '1m')
        self.assertEqual(board.rivers, [[],[],['2s'],['1z']])
        self.assertFalse(buttons)
