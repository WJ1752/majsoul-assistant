"""Check the MJAI bridge against RiichiEnv without loading a DLL or weights."""
import json
import unittest
from unittest.mock import Mock, patch

from riichienv import ActionType as T, GameRule, RiichiEnv

from miai_opponent import MiaiOpponent


def result(reply, *scores):
    return dict(reply=reply, top_k=[dict(mjai=move, prob=prob) for move, prob in scores])


class MiaiBridge(unittest.TestCase):
    def start(self, n):
        env = RiichiEnv(game_mode=f'{n}p-red-half', seed=11, rule=GameRule.default_mjsoul(),
                        validate_actions=True)
        with patch('miai_opponent._library') as library:
            lib = library.return_value
            lib.bots.return_value = ('A', 'B')
            model = lib.load_file.return_value
            model.info.players = n
            model.info.actions = 409 if n == 3 else 684
            model.new_mjai_session.side_effect = lambda **kwargs: Mock()
            opponent = MiaiOpponent(__file__, bot='B')
        self.addCleanup(opponent.close)
        return env, env.reset(seed=11, oya=0), opponent

    def test_three_player_kita_and_atomic_reach(self):
        env, obs, bot = self.start(3)
        obs = env.step({0: obs[0].select_action_from_mjai(dict(type='dahai', pai='1p'))})
        north = bot.new_session(3, 1)
        kita = dict(type='kita', actor=1, pai='N')
        north._native.feed.return_value = result(kita, (kita, 1.))
        action = north.act(obs[1])
        self.assertEqual(action.action_type, T.KITA)
        obs = env.step({1: action})
        obs = env.step({1: obs[1].select_action_from_mjai(dict(type='dahai', pai='1m'))})

        s = bot.new_session(3, 2)
        reach = dict(type='reach', actor=2)
        red = dict(type='reach_dahai', actor=2, pai='5pr', tsumogiri=False)
        plain = dict(red, pai='5p')
        s._native.feed.side_effect = [
            result(reach, (red, .7), (plain, .3)), result(dict(red, type='dahai'))]
        action, scores = s.ranked(obs[2])
        self.assertEqual(scores, [(action, .7)])
        self.assertIs(s.act(obs[2]), action)
        batch = s._native.feed.call_args.args[0]
        self.assertEqual(batch, [json.loads(line) for line in obs[2].new_events()])
        self.assertIn(kita, batch)
        self.assertEqual(action.action_type, T.RIICHI)
        obs = env.step({2: action})
        discard, scores = s.ranked(obs[2])
        self.assertEqual([(a.tile, p) for a, p in scores], [(52, .7), (54, .3)])
        self.assertIs(discard, scores[0][0])
        env.step({2: discard})
        self.assertIsNone(env.last_error)
        self.assertEqual(s._native.feed.call_count, 2)
        s._native.feed.assert_called_with([reach])
        self.assertEqual(s.stats['reach_echoes'], 1)
        self.assertEqual(bot.stats['observations'], 3)

    def test_four_player_forced_and_new_hand(self):
        _, obs, bot = self.start(4)
        with self.assertRaises(ValueError):
            bot.new_session(3, 0)
        s = bot.new_session(4, 0)
        native = s._native
        o = obs[0]
        move = dict(type='dahai', actor=0, pai='3s', tsumogiri=True)
        invalid = dict(move, pai='N')
        native.feed.side_effect = [result(None), result(invalid, (invalid, .9), (move, .1))]
        forced = Mock(player_id=0, scores=o.scores)
        only = o.select_action_from_mjai(move)
        forced.legal_actions.return_value = [only]
        forced.new_events.return_value = o.new_events()
        self.assertIs(s.act(forced), only)
        self.assertEqual(s.ranked(forced)[1], [])
        self.assertEqual(s.stats['forced_fallbacks'], 1)
        action, scores = s.ranked(o)
        self.assertEqual(action.tile, only.tile)
        self.assertEqual(scores, [(action, .1)])
        self.assertEqual(s.stats['hands'], 2)
        self.assertEqual(s.stats['unmatched_candidate_dahai'], 1)
        self.assertEqual(s.stats['ranked_fallbacks'], 1)
        bot.close()
        native.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            s.act(o)

    def test_no_arbitrary_discard_on_protocol_failure(self):
        _, obs, bot = self.start(4)
        s = bot.new_session(4, 0)
        s._native.feed.return_value = result(dict(type='dahai', actor=0))
        with self.assertRaisesRegex(RuntimeError, 'No legal Mikiri choice'):
            s.act(obs[0])
        self.assertEqual(s.stats['unmatched_reply_dahai'], 1)
        self.assertEqual(bot.stats['errors'], 1)

    def test_replay_keeps_masked_interval_and_follows_recorded_move(self):
        _, obs, bot = self.start(4)
        s = bot.new_session(4, 0, bot='A')
        events = list(map(json.loads, obs[0].new_events()))
        events[0]['names'] = ['private'] * 4
        events[1]['tehais'][1] = ['1s'] * 13
        events[1]['scores'] = [28000, 21000, 35000, 16000]
        events.append(dict(type='dahai', actor=0, pai='1m', tsumogiri=False))
        for p in (1, 2, 3):
            events.append(dict(type='tsumo', actor=p, pai='9s'))
            events.append(dict(type='dahai', actor=p, pai='9s', tsumogiri=True))
        events.append(dict(type='tsumo', actor=0, pai='N'))
        suggested = dict(type='dahai', actor=0, pai='3s', tsumogiri=True)
        actual = dict(suggested, pai='N')
        other = bot.new_session(4, 0)
        for session in (s, other):
            session._native.feed.side_effect = [
                result(suggested, (suggested, 1.)), result(actual, (actual, 1.))]
        first, second = s.replay(events)
        for i, o, chosen, _ in (first, second):
            action, _ = other.ranked(o)
            self.assertEqual(action.to_dict(), chosen.to_dict())
            self.assertIs(other.act(o), action)
            self.assertEqual(other.stats['events'], i + 1)
        self.assertEqual(other._native.feed.call_args_list, s._native.feed.call_args_list)
        self.assertEqual((first[0], second[0]), (2, 10))
        self.assertEqual(second[1].scores, events[1]['scores'])
        self.assertNotIn(3, second[1].hand)  # recorded 1m, not Mikiri's 3s
        opening, interval = [call.args[0] for call in s._native.feed.call_args_list]
        self.assertEqual(opening[0], {'type': 'start_game'})
        self.assertEqual(opening[1]['tehais'][1], ['?'] * 13)
        self.assertEqual(events[1]['tehais'][1], ['1s'] * 13)
        self.assertEqual(len(interval), 8)
        self.assertEqual(interval[0], events[3])
        self.assertEqual([e['pai'] for e in interval if e['type'] == 'tsumo'], ['?', '?', '?', 'N'])
