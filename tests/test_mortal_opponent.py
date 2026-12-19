from importlib.util import find_spec
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from riichienv import Action, ActionType as T, GameRule, RiichiEnv
from riichienv.convert import mjai_to_tid_list, tid_to_mjai

from mortal_opponent import MortalOpponent, S42Opponent, _action_id, _inference_session


MODEL = Path(__file__).resolve().parents[1] / 'build-next/external/mortal3/mortal.onnx'
S42_MODEL = MODEL.parents[1] / 's42/model.onnx'
HAND = '8m 1p 2p 3p 4p 6p 8p 3s 5sr 8s 9s N F'


def start(hand, seat=0):
    hands = [['?'] * 13 for _ in range(4)]
    hands[seat] = hand.split()
    return dict(type='start_kyoku', bakaze='E', dora_marker='8p', honba=0, kyoku=seat + 1,
                kyotaku=0, oya=seat, scores=[25000] * 4, tehais=hands)


def observation(events, actions, seat=0, drawn=None):
    # Only expose the incremental seat view, no referee or accumulated log.
    return SimpleNamespace(player_id=seat, drawn_tile=drawn, legal_actions=lambda: actions,
                           new_events=lambda: [json.dumps(e) for e in events])


def draw(hand, tile, extra=(), seat=0, *, dora_marker='8p'):
    ids = mjai_to_tid_list(hand.split() + [tile])
    events = [dict(start(hand, seat), dora_marker=dora_marker), dict(type='tsumo', actor=seat, pai=tile)]
    actions = [Action(T.DISCARD, t) for t in ids] + list(extra)
    return observation(events, actions, seat, ids[-1])


def scores(*choices):
    # Drive rare branches through the real encoder and legal-mask filtering.
    return [(np.eye(1, 46, choice, dtype=np.float32),) for choice in choices]


class MortalProtocol(unittest.TestCase):
    @unittest.skipUnless(find_spec('onnxruntime'), 'requires ONNX Runtime')
    def test_cuda_requires_an_active_provider_and_disables_fallback(self):
        import onnxruntime as ort

        with self.assertRaisesRegex(ValueError, 'device'):
            MortalOpponent(MODEL, device='auto')
        cuda = 'CUDAExecutionProvider'
        cpu = 'CPUExecutionProvider'
        with (patch.object(ort, 'get_available_providers', return_value=[cpu]) as available,
              patch.object(ort, 'preload_dlls', create=True) as preload,
              patch.object(ort, 'InferenceSession') as load):
            with self.assertRaisesRegex(RuntimeError, cuda):
                _inference_session(b'', 'cuda')
            load.assert_not_called()
            preload.assert_not_called()
            available.return_value = [cuda, cpu]
            load.return_value.get_providers.return_value = [cpu]
            with self.assertRaisesRegex(RuntimeError, 'failed to initialize'):
                _inference_session(b'', 'cuda')
            load.return_value.get_providers.return_value = [cuda, cpu]
            model = _inference_session(b'', 'cuda')
            preload.assert_called()
            model.disable_fallback.assert_called()
            self.assertFalse(load.call_args.kwargs['enable_fallback'])
            provider, options = load.call_args.kwargs['providers'][0]
            self.assertEqual((provider, options['use_tf32']), (cuda, 0))

    def test_sha_checked_before_loading(self):
        meta = dict(siblings=[dict(rfilename='mortal.onnx', lfs=dict(sha256='0' * 64))])
        with patch.object(Path, 'read_bytes', side_effect=[json.dumps(meta), b'bad model']):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                MortalOpponent(MODEL)

    def test_s42_pinned_sha_checked_before_loading(self):
        with patch.object(Path, 'read_bytes', return_value=b'wrong S42 weights'):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                S42Opponent(S42_MODEL)

    def test_tile_call_and_kan_ids(self):
        tiles = [16, 17, 52, 53, 88, 89, 135]
        self.assertEqual([_action_id(Action(T.DISCARD, t)) for t in tiles], [34, 4, 35, 13, 36, 22, 33])
        runs = [[16, 20], [16, 8], [4, 8]]
        self.assertEqual([_action_id(Action(T.CHI, 12, r)) for r in runs], [38, 39, 40])
        types = [T.RIICHI, T.PON, T.ANKAN, T.KAKAN, T.DAIMINKAN, T.RON, T.TSUMO, T.KYUSHU_KYUHAI, T.PASS]
        self.assertEqual([_action_id(Action(t)) for t in types], [37, 41, 42, 42, 42, 43, 43, 44, 45])
        self.assertEqual(_action_id(Action(T.KAKAN, 52), kan_select=True), 13)


@unittest.skipUnless(S42_MODEL.is_file() and S42_MODEL.with_name('libriichi.pyd').is_file()
                     and find_spec('onnxruntime'), 'requires the offline S42 model and v4 encoder')
class S42Inference(unittest.TestCase):
    def test_private_v4_batch_and_single_agree(self):
        opponent = S42Opponent(S42_MODEL.parent)
        self.assertEqual(opponent.sha256, S42Opponent.SHA256)
        self.assertEqual(opponent._model.get_providers(), ['CPUExecutionProvider'])
        options = opponent._model.get_session_options()
        self.assertEqual((options.intra_op_num_threads, options.inter_op_num_threads), (1, 1))

        # Same seat-private opening as the bundled check_v4.py.
        hand = '1m 2m 4m 6m 3p 5pr 7p 9p 2s 4s 6s E P'
        a = draw(hand, '8s', dora_marker='N')
        b = draw(HAND, '3m', seat=2)
        sessions = [opponent.new_session(4, p) for p in (0, 2)]
        with patch.object(opponent._model, 'run', wraps=opponent._model.run) as run:
            result = opponent.act_batch(zip(sessions, (a, b)))
            run.assert_called_once()
            feed = run.call_args.args[1]
        self.assertEqual(feed['obs'].shape, (2, 1012, 34))
        self.assertTrue(np.isfinite(feed['obs']).all())
        self.assertEqual(feed['mask'].shape, (2, 46))
        self.assertEqual(np.flatnonzero(feed['mask'][0]).tolist(),
                         [0, 1, 3, 5, 11, 15, 17, 19, 21, 23, 25, 27, 31, 35])
        self.assertIs(result[0], opponent.new_session(4, 0).act(a))
        self.assertIs(result[1], opponent.new_session(4, 2).act(b))
        self.assertEqual(opponent.stats['mask_mismatches'], 0)


@unittest.skipUnless(MODEL.is_file() and find_spec('mjai') and find_spec('onnxruntime'),
                     'requires the offline Mortal arena and local v3 weights')
class MortalInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.opponent = MortalOpponent(MODEL.parent)

    def setUp(self):
        self.session = self.opponent.new_session(4, 0)

    def test_shared_cpu_model_batch_matches_single_and_preserves_order(self):
        model = self.opponent._model
        self.assertEqual(self.opponent.device, 'cpu')
        self.assertEqual(self.opponent.backend, 'ort')
        self.assertEqual(model.get_providers(), ['CPUExecutionProvider'])
        options = model.get_session_options()
        self.assertEqual((options.intra_op_num_threads, options.inter_op_num_threads), (1, 1))
        a = draw(HAND, '3m')
        b = draw('4m 2p 4p 5pr 5p 8p 2s 7s 9s S N P F', 'F', seat=3)
        forced = observation([start(HAND), dict(type='tsumo', actor=0, pai='3m')], [Action(T.DISCARD, 8)])
        sessions = [self.opponent.new_session(4, p) for p in (3, 0, 0)]
        with patch.object(model, 'run', wraps=model.run) as run:
            result = self.opponent.act_batch(zip(sessions, [b, forced, a]))
            run.assert_called_once()
            self.assertEqual(run.call_args.args[1]['obs'].shape, (2, 934, 34))
        self.assertIs(result[0], self.opponent.new_session(4, 3).act(b))
        self.assertIs(result[1], forced.legal_actions()[0])
        self.assertIs(result[2], self.session.act(a))
        self.assertEqual(sessions[1].stats['forced'], 1)
        self.assertEqual(sessions[1].stats['inferences'], 0)
        self.assertIsNot(sessions[1]._state, sessions[2]._state)
        self.assertTrue(all(s.stats['mask_mismatches'] == 0 for s in sessions))

    @unittest.skipUnless(find_spec('torch'), 'requires optional Torch runtime')
    def test_torch_cpu_matches_ort_on_legal_scores_and_actions(self):
        candidate = MortalOpponent(MODEL, backend='torch')
        self.assertEqual(candidate.device, 'cpu')
        self.assertEqual(candidate.backend, 'torch')
        cases = [draw(HAND, tile) for tile in ('3m', '5mr', '5pr', '5s', '3p', 'N', 'F')]
        cases.append(draw('1m 2m 3m 4m 5mr 6m 1s 2s 3s 4p 4p 5p 6p', '5p', [Action(T.RIICHI)]))
        cases.append(observation([start('2m 2m 4m 5mr 5m 6m 1p 4p 7p 2s 2s 3s 8s'),
                                  dict(type='tsumo', actor=3, pai='?'),
                                  dict(type='dahai', actor=3, pai='4m', tsumogiri=True)],
                                 [Action(T.CHI, 13, [16, 20]), Action(T.PASS)]))
        expected = [self.opponent.new_session(4, 0).act(o) for o in cases]
        score = candidate._scores

        def compare(obs, mask):
            actual = score(obs, mask)
            reference = self.opponent._scores(obs, mask)
            np.testing.assert_array_equal(np.isneginf(actual), ~mask)
            np.testing.assert_allclose(actual[mask], reference[mask], rtol=0, atol=2e-5)
            np.testing.assert_array_equal(actual.argmax(1), reference.argmax(1))
            return actual

        with patch.object(candidate, '_scores', side_effect=compare):
            result = candidate.act_batch((candidate.new_session(4, 0), o) for o in cases)
        self.assertEqual([a.to_dict() for a in result], [a.to_dict() for a in expected])

    @unittest.skipUnless(os.environ.get('MORTAL_TEST_CUDA') == '1', 'opt-in CUDA parity check')
    def test_cuda_actions_match_cpu(self):
        gpu = MortalOpponent(MODEL, device='cuda')
        self.assertEqual(gpu.sha256, self.opponent.sha256)
        self.assertEqual(gpu.device, 'cuda')
        if gpu.backend == 'ort':
            self.assertEqual(gpu._model.get_providers()[0], 'CUDAExecutionProvider')
        # Distinct draws in one batch, including different physical copies of a tile.
        cases = [draw(HAND, tid_to_mjai(4 * t + 1)) for t in range(34)]
        expected = [self.opponent.new_session(4, 0).act(o).to_dict() for o in cases]
        for size in (1, 8, 32):
            actual = []
            for i in range(0, len(cases), size):
                requests = [(gpu.new_session(4, 0), o) for o in cases[i:i + size]]
                actual.extend(a.to_dict() for a in gpu.act_batch(requests))
            self.assertEqual(actual, expected, f'CUDA batch size {size}')

        # Compare physical actions throughout one CPU-driven match, including calls and forced moves.
        seed = 641209
        env = RiichiEnv(game_mode='4p-red-half', seed=seed, rule=GameRule.default_mjsoul(),
                        validate_actions=True)
        obs = env.reset(seed=seed, oya=0)
        reference = [self.opponent.new_session(4, p) for p in range(4)]
        candidate = [gpu.new_session(4, p) for p in range(4)]
        while not env.done():
            actions = {p: reference[p].act(o) for p, o in obs.items()}
            batch = gpu.act_batch((candidate[p], o) for p, o in obs.items())
            self.assertEqual([a.to_dict() for a in batch], [a.to_dict() for a in actions.values()])
            obs = env.step(actions)
        self.assertGreater(gpu.stats['inferences'], len(cases) * 3)

    def test_reach_discard_passed_ron_forced_draw_and_new_hand(self):
        s = self.session
        hand = '1m 2m 3m 4m 5mr 6m 1s 2s 3s 4p 4p 5p 6p'
        reach = Action(T.RIICHI)
        discards = [Action(T.DISCARD, t) for t in (48, 49, 53, 54, 56)]
        passed = Action(T.PASS)
        with patch.object(self.opponent._model, 'run', side_effect=scores(37, 13, 45)) as run:
            self.assertIs(s.act(draw(hand, '5p', [reach])), reach)
            after_reach = observation([dict(type='reach', actor=0)], discards, drawn=54)
            self.assertEqual(s.act(after_reach).tile, 54)
            self.assertEqual(np.flatnonzero(run.call_args.args[1]['mask']).tolist(), [12, 13, 14])
            events = [dict(type='dahai', actor=0, pai='5p', tsumogiri=True),
                      dict(type='reach_accepted', actor=0), dict(type='tsumo', actor=1, pai='?'),
                      dict(type='dahai', actor=1, pai='4p', tsumogiri=True)]
            self.assertIs(s.act(observation(events, [Action(T.RON), passed])), passed)
            events = [dict(type='furiten', actor=0), dict(type='tsumo', actor=2, pai='?'),
                      dict(type='dahai', actor=2, pai='7p', tsumogiri=True),
                      dict(type='tsumo', actor=3, pai='?'),
                      dict(type='dahai', actor=3, pai='N', tsumogiri=True),
                      dict(type='tsumo', actor=0, pai='1p')]
            self.assertEqual(s.act(observation(events, [Action(T.DISCARD, 36)], drawn=36)).tile, 36)
            self.assertEqual(run.call_count, 3)
        self.assertTrue(s._state.at_furiten and s._state.self_riichi_accepted)
        self.assertEqual(s.stats['furiten_events'], 1)
        self.assertEqual(s.stats['mask_mismatches'], 0)
        s.act(observation([dict(type='end_kyoku'), start(HAND), dict(type='tsumo', actor=0, pai='3m')],
                          [Action(T.DISCARD, 8)]))
        self.assertFalse(s._state.at_furiten or s._state.self_riichi_accepted)
        self.assertEqual(s.stats['hands'], 2)

    def test_red_chi_and_second_kan_inference(self):
        events = [start('2m 2m 4m 5mr 5m 6m 1p 4p 7p 2s 2s 3s 8s'),
                  dict(type='tsumo', actor=3, pai='?'), dict(type='dahai', actor=3, pai='4m', tsumogiri=True)]
        red = Action(T.CHI, 13, [16, 20])
        chi = observation(events, [Action(T.CHI, 13, [17, 20]), red, Action(T.PASS)])
        kan = Action(T.ANKAN, None, [52, 53, 54, 55])
        o = draw('5p 5p 5pr 5p 4m 4m 4m 1p 1p 1p 1s 2s 3s', '4m',
                 [Action(T.ANKAN, 12, [12, 13, 14, 15]), kan])
        with patch.object(self.opponent._model, 'run', side_effect=scores(38, 42, 13)) as run:
            self.assertIs(self.session.act(chi), red)
            other = self.opponent.new_session(4, 0)
            self.assertIs(other.act(o), kan)
            self.assertEqual(np.flatnonzero(run.call_args.args[1]['mask']).tolist(), [3, 13])
        self.assertEqual(self.session.stats['call_variants'], 1)
        self.assertEqual(other.stats['kan_select'], 1)
        self.assertEqual(other.stats['mask_mismatches'], 0)

    def test_disagreements_are_counted_and_illegal_scores_never_win(self):
        s = self.session
        red = Action(T.DISCARD, 88)
        events = [start(HAND), dict(type='tsumo', actor=0, pai='3m')]
        o = observation(events, [red, Action(T.RIICHI)])
        with patch.object(self.opponent._model, 'run', side_effect=scores(37)):
            self.assertIs(s.act(o), red)
        self.assertEqual((s.stats['mask_mismatches'], s.stats['env_only'], s.stats['mortal_only']), (1, 1, 13))
        with self.assertRaisesRegex(ValueError, 'No common'):
            s.act(observation(events, [Action(T.PASS), Action(T.RON)]))
        self.assertEqual(s.stats['no_overlap'], 1)

    def test_invalid_requests_do_not_advance_the_seat(self):
        with self.assertRaises(ValueError):
            self.opponent.new_session(3, 0)
        with self.assertRaises(ValueError):
            self.opponent.new_session(4, 4)
        with self.assertRaises(ValueError):
            self.session.act(draw(HAND, '3m', seat=1))
        with self.assertRaises(ValueError):
            self.opponent.act_batch([(self.session, draw(HAND, '3m'))] * 2)
        self.assertFalse(self.session.stats)

    def test_stale_or_three_player_events_cannot_drive_a_decision(self):
        s = self.session
        s.act(draw(HAND, '3m'))
        forced = [Action(T.DISCARD, 8)]
        with self.assertRaisesRegex(ValueError, 'new seat events'):
            s.act(observation([], forced))
        with self.assertRaisesRegex(ValueError, 'legal actions'):
            s.act(observation([start(HAND)], []))
        sanma = start(HAND)
        sanma['tehais'].pop()
        with self.assertRaisesRegex(ValueError, 'four-player'):
            s.act(observation([sanma], forced))
        self.assertEqual((s.stats['empty_events'], s.stats['empty_legal'], s.stats['event_errors']), (1, 1, 1))
        self.assertEqual((s.stats['hands'], s.stats['inferences'], s.stats['forced']), (1, 1, 0))
