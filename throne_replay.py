"""Replay complete four-player throne games from each seat's public perspective.

Pass evaluate() a zero-argument opponent factory (picklable with workers > 1),
or call replay_game(events, opponent) with an existing model. Each game has four
fresh new_session(4, seat) instances. Only masked RiichiEnv observations enter
ranked(), including forced moves and responses with an unknowable outcome.

Top one is the policy's chosen action, followed by its distinct legal rankings.
The discard metric restricts that ordering to discards when at least two tile
codes are legal. discard_action also counts competing actions such as riichi.
Red and ordinary fives differ, identical copies and tsumogiri do not.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
import hashlib
from heapq import merge
from itertools import batched
import json
from multiprocessing.util import Finalize
from operator import itemgetter
from pathlib import Path
import re
from types import SimpleNamespace

from riichienv import Action, ActionType as T, GameRule, RiichiEnv
from riichienv.convert import tid_to_mjai

import train_risk as data
from event_policy import EventOpponent, EventPolicy
from miai_opponent import _Session


CALLS = ('chi', 'pon', 'daiminkan')
TURNS = ('tsumo', 'reach', 'chi', 'pon')
RECORDED = (*CALLS, 'dahai', 'reach', 'ankan', 'kakan', 'hora')
METRICS = ('all', 'nonforced', 'discard', 'discard_action', 'reach_discard',
           'vs_riichi', 'all_last', 'reach', 'call', 'pass', 'win')


def validate_game(events):
    """Use the training parser without computing any risk features or labels."""
    data.samples(events, discard_hook=lambda board, tile: ())
    last = -1
    for e in events:
        if e['type'] == 'start_kyoku':
            hand = 'ESW'.index(e['bakaze']) * 4 + e['kyoku'] - 1
            data.require(e['kyoku'] in range(1, 5) and e['oya'] == hand % 4 and
                         hand in (last, last + 1), 'round_order')
            if last == -1:
                data.require(not e.get('honba') and not e.get('kyotaku'), 'opening')
            last = hand
            scores = list(e['scores'])
        elif e['type'] == 'reach_accepted':
            scores[e['actor']] -= 1000
        elif e['type'] in ('hora', 'ryukyoku'):
            scores = [s + d for s, d in zip(scores, e['deltas'])]
    # An early bankruptcy can end even an East-only prefix of a half game.
    data.require(last >= 0 and (last >= 7 or min(scores) < 0), 'short_game')


class _Timeline(_Session):
    """Use the MJAI bridge purely as an observation source, without inference."""

    def __init__(self, seat):
        super().__init__(SimpleNamespace(players=4, stats=Counter()), seat, None)

    def ranked(self, o):
        # Keep the unmasked record inside the referee. Invoke the real wrapper
        # only after merging the four streams in chronological order.
        return None, ()

    def observations(self, events):
        for i, o, _, _ in self.replay(events):
            yield i, o


def _key(action):
    return action.action_type, action.tile, tuple(sorted(action.consume_tiles)), action.target


def _label(o, move):
    action = o.select_action_from_mjai(move)
    data.require(action is not None, 'illegal_' + move['type'])
    # The selector can accept underspecified moves. Check exact red tiles too.
    picked = json.loads(action.to_mjai())
    if move['type'] in (*CALLS, 'dahai', 'kakan'):
        data.require(picked['pai'] == move['pai'], 'illegal_tile')
    if move['type'] in (*CALLS, 'ankan', 'kakan'):
        data.require(sorted(picked['consumed']) == sorted(move['consumed']), 'illegal_meld')
    return _key(action)


def decisions(events):
    """Yield (event index, masked observation, recorded action key or None).

    Only the referee reads ahead. A passed-over caller may have submitted a
    lower-priority claim, so feed that seat but do not invent a pass label.
    """
    pending = {i for i, e in enumerate(events) if e['type'] in RECORDED}
    streams = [_Timeline(s).observations(events) for s in range(4)]
    for i, o in merge(*streams, key=itemgetter(0)):
        seat = o.player_id
        e = events[i]
        j = i + 1
        while events[j]['type'] in ('reach_accepted', 'dora'):
            j += 1
        move = events[j]
        if e['type'] in TURNS:
            data.require(e['actor'] == seat and move.get('actor', seat) == seat, 'turn_order')
        elif move['type'] in (*CALLS, 'hora'):
            source = events[i-1] if e['type'] == 'dora' else e
            while (move['type'] == 'hora' and move['actor'] != seat and
                   events[j+1]['type'] == 'hora'):
                j += 1
                move = events[j]
            if move['actor'] != seat:
                yield i, o, None
                continue
            data.require(move['target'] == source['actor'], 'claim_source')
            if move['type'] in CALLS:
                data.require(move['pai'] == source['pai'], 'call_source')
        else:
            move = dict(type='none', actor=seat)
        if move['type'] in RECORDED:
            data.require(j in pending, 'duplicate_label')
            pending.remove(j)
        yield i, o, _label(o, move)
    data.require(not pending, 'illegal_recorded_action')


class RonReferee:
    """Check immediate legal ron offers only after the policy has committed.

    Advance the full record in a separate environment. Neither opponent hands
    nor the sampled wall of a counterfactual continuation go to a policy.
    """
    def __init__(self, events):
        self.events = events
        self.cursor = 0
        self.env = RiichiEnv(game_mode='4p-red-half', validate_actions=True,
                             rule=GameRule.default_mjsoul())

    def offered(self, actor, tile):
        obs = self.env.get_observation(actor)
        move = obs.select_action_from_mjai(dict(type='dahai', actor=actor, pai=tile))
        data.require(move is not None and tid_to_mjai(move.tile) == tile, 'comparison_discard')
        responses = self.env.clone().step({actor:move})
        return any(a.action_type == T.RON for o in responses.values() for a in o.legal_actions())

    def compare(self, stats, index, o, label, chosen):
        if (not label or label[0] != T.DISCARD or chosen.action_type != T.DISCARD
                or o.riichi_declared[o.player_id]
                or len({tid_to_mjai(a.tile) for a in o.legal_actions() if a.action_type == T.DISCARD}) < 2):
            return
        while self.cursor <= index:
            self.env.apply_event(self.events[self.cursor])
            data.require(self.env.last_error is None, 'comparison_history')
            self.cursor += 1
        recorded = tid_to_mjai(label[1])
        proposed = tid_to_mjai(chosen.tile)
        original = self.offered(o.player_id, recorded)
        alternative = original if recorded == proposed else self.offered(o.player_id, proposed)
        discard = index+1
        while self.events[discard]['type'] in ('reach_accepted', 'dora'):
            discard += 1
        data.require(self.events[discard]['type'] == 'dahai'
                     and self.events[discard]['pai'] == recorded, 'comparison_label')
        actual = self.events[discard+1]['type'] == 'hora'
        stats['compared_discards'] += 1
        stats['different_discards'] += proposed != recorded
        stats['observed_ron'] += actual
        stats['recorded_ron_offer'] += original
        stats['policy_ron_offer'] += alternative
        stats['avoided_offer'] += original and not alternative
        stats['new_offer'] += alternative and not original
        stats['missed_observed_ron'] += actual and not original
        stats['unclaimed_offer'] += original and not actual


def _score(stats, o, label, chosen, ranked):
    # Validate physical actions before collapsing repeated copies. Action.encode
    # alone loses the distinction between an ordinary five and a red five.
    legal = {}
    for a in o.legal_actions():
        key = _key(a)
        legal[key] = (T.DISCARD, tid_to_mjai(a.tile)) if a.action_type == T.DISCARD else key
    options = set(legal.values())
    stats['observations'] += 1
    stats['forced'] += len(options) == 1

    def checked(a):
        if isinstance(a, Action) and a.actor in (None, o.player_id):
            return legal.get(_key(a))

    first = checked(chosen)
    seen = set()
    order = [first]
    for a, _ in ranked:
        key = checked(a)
        if key is None:
            stats['illegal_candidates'] += 1
        elif key in seen:
            stats['duplicate_candidates'] += 1
        else:
            seen.add(key)
            if key != first:
                order.append(key)
    if first is None:
        stats['illegal_actions'] += 1
        order = []  # A bad recommendation is a miss, never promote a fallback.
    if label is None:
        stats['censored'] += 1
        return
    data.require(label in legal, 'illegal_label')
    label = legal[label]

    def add(group, choices=order):
        stats[group] += 1
        stats[group + '_top1'] += label in choices[:1]
        stats[group + '_top3'] += label in choices[:3]

    add('all')
    if len(options) > 1:
        add('nonforced')
    kind = label[0]
    if kind == T.DISCARD:
        stats['discards'] += 1
        if sum(k[0] == T.DISCARD for k in options) > 1:
            discards = [k for k in order if k[0] == T.DISCARD]
            add('discard', discards)
            add('discard_action')
            if any(ready for p, ready in enumerate(o.riichi_declared) if p != o.player_id):
                add('vs_riichi', discards)
            if o.round_wind > 1 or (o.round_wind == 1 and o.kyoku_index % 4 == 3):
                add('all_last', discards)
            if o.events[-1]['type'] == 'reach':
                add('reach_discard', discards)
    elif kind == T.RIICHI:
        add('reach')
    elif kind in (T.CHI, T.PON, T.DAIMINKAN):
        add('call')
    elif kind == T.PASS:
        add('pass')
    elif kind in (T.RON, T.TSUMO):
        add('win')


def _play(events, opponent):
    stats = Counter(hands=sum(e['type'] == 'start_kyoku' for e in events))
    referee = RonReferee(events)
    with ExitStack() as stack:
        sessions = []
        for seat in range(4):
            session = opponent.new_session(4, seat)
            if hasattr(session, 'close'):
                stack.callback(session.close)
            sessions.append(session)
        for index, o, label in decisions(events):
            try:
                session = sessions[o.player_id]
                chosen, ranked = session.ranked(o)
            except Exception as exc:
                raise PolicyError(f'Policy failed at event {index}, seat {o.player_id}') from exc
            if isinstance(session, EventPolicy):
                # The original result is cached in the same personal session.
                # Compare the two choices without a second model invocation.
                original, _ = session.base.ranked(o)
                if original is not chosen and label is not None and label[0] == T.DISCARD:
                    stats['changed_discards'] += 1
                    target = tid_to_mjai(label[1])
                    stats['match_gains'] += tid_to_mjai(chosen.tile) == target
                    stats['match_losses'] += tid_to_mjai(original.tile) == target
            _score(stats, o, label, chosen, ranked)
            if chosen is not None and not stats['illegal_actions']:
                referee.compare(stats, index, o, label, chosen)
    return stats


def summarize(stats):
    result = {k: stats[k] for k in ('hands', 'observations', 'forced', 'censored', 'discards',
                                    'illegal_actions', 'illegal_candidates', 'duplicate_candidates',
                                    'changed_discards', 'match_gains', 'match_losses')}
    result['metrics'] = {}
    result['ron'] = {k:stats[k] for k in ('compared_discards', 'different_discards', 'observed_ron',
                     'recorded_ron_offer', 'policy_ron_offer', 'avoided_offer', 'new_offer',
                     'missed_observed_ron', 'unclaimed_offer')}
    for group in METRICS:
        n = stats[group]
        one, three = stats[group + '_top1'], stats[group + '_top3']
        result['metrics'][group] = dict(count=n, hits1=one, hits3=three,
                                        top1=one/n if n else None, top3=three/n if n else None)
    return result


def replay_game(events, opponent):
    """Score one complete MJAI record. The caller retains ownership of opponent."""
    validate_game(events)
    return summarize(_play(events, opponent))


class PolicyError(RuntimeError):
    """Failure with a public location and no raw model diagnostics."""


def _reason(error):
    # Only publish short validation codes, never raw input or native diagnostics.
    if isinstance(error, ValueError) and re.fullmatch('[a-z_]+', str(error)):
        return str(error)
    return type(error).__name__


def sample_games(paths, audit, *, start=0, count=1, split=None):
    """Take a fixed window after archive deduplication and whole-game validation."""
    if start < 0 or count < 1 or split not in (None, 'train', 'valid', 'test'):
        raise ValueError('Invalid start, count or split')
    audit.update(files={}, rejected=Counter(), skipped=0, selected=0)
    for _, batch in data.batches(paths, audit['files']):
        for partition, blob in batch:
            if split is not None and partition != split:
                continue
            try:
                raw = data.decompress(blob)
                events = list(map(json.loads, raw.splitlines()))
                validate_game(events)
            except (ValueError, KeyError, StopIteration, IndexError, TypeError,
                    AttributeError, data.zstd.ZstdError) as exc:
                audit['rejected'][_reason(exc)] += 1
                continue
            if audit['skipped'] < start:
                audit['skipped'] += 1
                continue
            # Match the content key used by batches(), excluding the names line.
            digest = hashlib.sha256(raw.partition(b'\n')[2]).hexdigest()
            audit['selected'] += 1
            yield digest, events
            if audit['selected'] == count:
                return


def _init_worker(factory):
    global _opponent
    _opponent = factory()
    if hasattr(_opponent, 'close'):
        Finalize(None, _opponent.close, exitpriority=10)


def _job(game, opponent=None):
    digest, events = game
    try:
        stats = _play(events, _opponent if opponent is None else opponent)
    except PolicyError as exc:
        return digest, None, str(exc)
    except (ValueError, KeyError, IndexError) as exc:
        return digest, None, _reason(exc)
    return digest, stats, None


def evaluate(paths, factory, *, start=0, count=1, split=None, workers=1, batch_size=0, cache=None):
    """Evaluate factory() on the same validated games regardless of worker count."""
    if workers < 1 or batch_size < 0 or (batch_size and workers != 1):
        raise ValueError('Use a single process for batched evaluation')
    audit, totals, games = {}, Counter(), []
    order = {}

    def ordered_records():
        for digest, events in sample_games(paths, audit, start=start, count=count, split=split):
            order[digest] = len(order)
            if cache and (cache/f'{digest}.json').is_file():
                stats = Counter(json.loads((cache/f'{digest}.json').read_bytes()))
                games.append(dict(sha256=digest, **summarize(stats)))
                totals.update(stats)
                continue
            yield digest, events

    records = ordered_records()
    with ExitStack() as stack:
        if workers == 1:
            opponent = factory()
            if hasattr(opponent, 'close'):
                stack.callback(opponent.close)
            play = partial(_job, opponent=opponent)
            if batch_size:
                from batch_arena import cooperative
                results = cooperative(records, batch_size, play)
            else:
                results = map(play, records)
        else:
            pool = stack.enter_context(ProcessPoolExecutor(min(workers, count),
                                       initializer=_init_worker, initargs=(factory,)))
            # Python 3.12 pool.map consumes its input eagerly. Bound the queue.
            results = (r for batch in batched(records, workers * 3) for r in pool.map(_job, batch))
        for digest, stats, error in results:
            if error:
                games.append(dict(sha256=digest, error=error))
                continue
            games.append(dict(sha256=digest, **summarize(stats)))
            totals.update(stats)
            if cache:
                from arena import write_json
                write_json(cache/f'{digest}.json', stats)
            if (batch_size or cache) and len(games) % 16 == 0:
                print('Replayed', len(games), 'of', count, flush=True)
        if workers == 1 and hasattr(opponent, 'model'):
            audit['inference'] = dict(opponent.model.stats)
    archive = Counter()
    for info in audit['files'].values():
        archive.update(info['counts'])
    failed = sum('error' in g for g in games)
    invalid = archive['wrong_id'] + archive['zstd'] + sum(audit['rejected'].values())
    return dict(start=start, requested=count, split=split, audit=audit, duplicate=archive['duplicate'],
                invalid=invalid + failed, replay_errors=failed,
                completed=len(games)-failed, games=sorted(games, key=lambda g:order[g['sha256']]),
                **summarize(totals))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, nargs='+')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--screen', action='store_true', help='Use the visible desktop actor')
    parser.add_argument('--cache', type=Path, help='Checkpoint a native desktop replay by game hash')
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--batch-size', type=int, default=0)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--bot', default='A')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--split', choices=('train', 'valid', 'test'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.start < 0 or min(args.count, args.workers) < 1:
        parser.error('start must be nonnegative and count and workers must be positive')
    if args.output and args.output.exists():
        parser.error('Choose a new report path')
    identity = dict(bot=args.bot, model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())
    if args.screen:
        from arena import actor_files, digest, write_json
        from screen_opponent import ScreenOpponent
        if args.policy or args.bot != 'A' or args.batch_size:
            parser.error('Native desktop replay requires a standalone actor file')
        factory = partial(ScreenOpponent, args.model, replay=True)
        identity.update(inference='native-visible', actor_files=actor_files(),
                        replay_sha256=digest(Path(__file__)))
        if args.cache:
            args.cache.mkdir(exist_ok=True, parents=True)
            path = args.cache/'identity.json'
            if path.exists():
                if json.loads(path.read_bytes()) != identity:
                    parser.error('Replay identity changed. Choose a new cache.')
            elif any(args.cache.iterdir()):
                parser.error('Unidentified replay cache')
            else:
                write_json(path, identity)
    else:
        if args.cache:
            parser.error('Checkpointing requires --screen')
        factory = partial(EventOpponent, args.model, args.policy, bot=args.bot,
                          batch_size=args.batch_size, device=args.device)
    report = evaluate(args.archives, factory, start=args.start, count=args.count,
                      split=args.split, workers=args.workers, batch_size=args.batch_size, cache=args.cache)
    report.update(identity)
    if args.policy:
        report['policy_sha256'] = hashlib.sha256(args.policy.read_bytes()).hexdigest()
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
        del report['games']
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
