"""Small in-memory MJAI fixtures, no archive downloads or model weights."""
from collections import Counter
import io
import json
import tarfile
import unittest
from unittest.mock import Mock, patch

from riichienv import Action, ActionType as T, Observation

import throne_replay as replay
import train_risk as data
from league_report import verify_replay


def game(draw='9m', reach=False):
    hands = ['P P P F F F C C C 1m 2m 5p 5pr',
             '2p 3p 4p 6p 7p 8p 1s 2s 3s 4s 6s 7s 8s',
             '1m 2m 4m 5mr 7m 8m 2p 3p 4p E S W N',
             '1p 2p 3p 4p 5p 6p 7p 8p 9p 5sr 6s 7s E']
    events = [dict(type='start_game', names=['private']*4, seed=12),
              dict(type='start_kyoku', bakaze='E', kyoku=1, honba=0, kyotaku=0,
                   oya=0, scores=[25000]*4, dora_marker='S', tehais=[h.split() for h in hands]),
              dict(type='tsumo', actor=0, pai=draw, meta='hidden')]
    if reach:
        events.append(dict(type='reach', actor=0))
    events.append(dict(type='dahai', actor=0, pai=draw, tsumogiri=True))
    if reach:
        events.append(dict(type='reach_accepted', actor=0))
    return events + [
        dict(type='tsumo', actor=1, pai='3m'),
        dict(type='dahai', actor=1, pai='3m', tsumogiri=True),
        dict(type='hora', actor=0, target=1, deltas=[49000 if reach else 48000, -48000, 0, 0]),
        dict(type='end_kyoku'), dict(type='end_game')]


class FirstMove:
    """A stateful wrapper. Only ranked() is intended to receive observations."""

    def __init__(self):
        self.sessions = []

    def new_session(self, n, seat):
        session = FirstMove()
        session.seat = seat
        session.intervals = []
        session.closed = False
        self.sessions.append(session)
        return session

    def replay(self, events):
        raise AssertionError('Unmasked records must never enter a policy')

    def ranked(self, o):
        if not isinstance(o, Observation) or o.player_id != self.seat:
            raise AssertionError('Wrong observation')
        if any(h for s, h in enumerate(o.hands) if s != self.seat):
            raise AssertionError('Private hand')
        self.intervals.append(list(map(json.loads, o.new_events())))
        legal = o.legal_actions()
        return legal[0], [(legal[0], 1.)]

    def close(self):
        self.closed = True


def archive(records):
    """Exercise the real batches() path and its cross-record content key in memory."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:
        for i, events in enumerate(records):
            name = f'majsoul-throne-2021/210101_{i:08x}_abcd_1234_abcd_0123456789ab.mjai.json.zst'
            blob = data.zstd.compress(b'\n'.join(json.dumps(e).encode() for e in events))
            member = tarfile.TarInfo(name)
            member.size = len(blob)
            tar.addfile(member, io.BytesIO(blob))
    path = Mock()
    path.name = 'fixture.tar'
    path.read_bytes.return_value = buf.getvalue()
    path.stat.return_value.st_size = len(buf.getvalue())
    buf.seek(0)
    return path, tarfile.open(fileobj=buf)


class ThroneReplay(unittest.TestCase):
    def test_masked_incremental_history_on_forced_moves_and_competing_calls(self):
        events = game(reach=True)
        bot = FirstMove()
        report = replay.replay_game(events, bot)
        self.assertEqual(len(bot.sessions), 4)
        self.assertTrue(all(s.closed for s in bot.sessions))
        self.assertEqual(report['observations'], 5)
        self.assertEqual(report['forced'], 1)
        self.assertEqual(report['censored'], 1)
        self.assertEqual(report['metrics']['pass']['count'], 0)
        self.assertEqual(report['metrics']['reach']['count'], 1)
        self.assertEqual(report['metrics']['win']['count'], 1)
        self.assertEqual(report['discards'], 2)
        self.assertEqual(report['metrics']['discard']['count'], 1)
        self.assertEqual(report['metrics']['discard']['top1'], 1.)
        self.assertEqual(bot.sessions[0].intervals[1], [dict(type='reach', actor=0)])
        self.assertEqual(bot.sessions[0].intervals[-1][0], events[4])
        for seat, session in enumerate(bot.sessions):
            history = [e for batch in session.intervals for e in batch]
            self.assertEqual([e['type'] for e in history], [e['type'] for e in events[:len(history)]])
            for e in history:
                self.assertFalse({'names', 'seed', 'meta'} & e.keys())
                if e['type'] == 'start_kyoku':
                    for p, hand in enumerate(e['tehais']):
                        self.assertEqual(hand, events[1]['tehais'][p] if p == seat else ['?']*13)
                if e['type'] == 'tsumo' and e['actor'] != seat:
                    self.assertEqual(e['pai'], '?')
        self.assertEqual(events[5]['type'], 'reach_accepted')
        self.assertEqual(events[6]['pai'], '3m')
        self.assertIn('5pr', events[1]['tehais'][0])

    def test_red_five_distinct_and_invalid_predictions_are_audited(self):
        _, o, _ = next(replay.decisions(game()))
        plain = o.select_action_from_mjai(dict(type='dahai', pai='5p'))
        red = o.select_action_from_mjai(dict(type='dahai', pai='5pr'))
        illegal = Action(T.DISCARD, 88, actor=0)
        stats = Counter()
        replay._score(stats, o, replay._key(red), plain,
                      [(plain, .5), (illegal, .2), (plain, .2), (red, .1)])
        replay._score(stats, o, replay._key(red), illegal, [(red, 1.)])
        summary = replay.summarize(stats)
        self.assertEqual(summary['duplicate_candidates'], 1)
        self.assertEqual(summary['illegal_candidates'], 1)
        self.assertEqual(summary['illegal_actions'], 1)
        self.assertEqual(summary['metrics']['discard'],
                         dict(count=2, hits1=0, hits3=1, top1=0., top3=.5))

    def test_do_not_score_partial_or_impossible_games(self):
        events = game()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            replay.replay_game(events[:-1], FirstMove())
        events[-3]['deltas'] = [8000, -8000, 0, 0]
        with self.assertRaisesRegex(ValueError, 'short_game'):
            replay.replay_game(events, FirstMove())
        events = game()
        events[-3]['actor'] = 3  # No legal ron on this tile.
        bot = FirstMove()
        with self.assertRaises(ValueError):
            replay.replay_game(events, bot)
        self.assertTrue(all(s.closed for s in bot.sessions))

    def test_fixed_window_and_parallel_deduplication(self):
        duplicate = game()
        duplicate[0]['names'] = ['changed']*4
        records = [game()[:-1], game(), duplicate, game('8m', reach=True)]

        def evaluate(**kwargs):
            path, tar = archive(records)
            with patch('train_risk.tarfile.open', return_value=tar):
                return replay.evaluate([path], FirstMove, split='train', **kwargs)

        result = evaluate(count=2, workers=2)
        self.assertEqual(result['completed'], 2)
        self.assertEqual(result['duplicate'], 1)
        self.assertEqual(result['invalid'], 1)
        self.assertEqual(result['audit']['rejected']['incomplete'], 1)
        self.assertEqual(result['metrics']['discard']['count'], 3)
        self.assertEqual(result['games'][1:], evaluate(start=1)['games'])
        self.assertNotIn('private', json.dumps(result))
        verify_replay(result)
        result['metrics']['discard']['hits1'] += 1
        with self.assertRaisesRegex(ValueError, 'metrics'):
            verify_replay(result)
        result['games'][1]['sha256'] = result['games'][0]['sha256']
        with self.assertRaisesRegex(ValueError, 'manifest'):
            verify_replay(result)
