"""Audit complete schedules, compare frozen candidates and grade offline results."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from arena import actor_files, digest, game_lineup, model_path, parse, report, write_json
from benchmark_policy import paired_summary
from event_policy import read_weights
from selfplay import half_seat


TARGETS = {3: .30, 4: .25}
FINAL = {3: (2100000, 1536, 'hakugin'), 4: (2000000, 1536, 'mortal')}
CROSS = (2200000, 256, 's42')
CONTROL_COUNT = 384
THRONE = '02267f3e3c6e2248112d54ec3e1eac3031b3866d1cdc804ed4520533fba5d377'


def rate_verdict(result, players):
    """Compare unrounded first-place rates with the target for this table size."""
    target = TARGETS[players]
    return dict(target_rate=target, point_estimate_pass=result['first_rate'] >= target,
                lower_bound_pass=result['first_rate_ci95'][0] >= target,
                equal_seat_share=1/players)


def audit_game(g, n, seed, seat, lineup):
    """Validate the referee and every session for a scheduled half-game."""
    if (g['seed'] != seed or g['seat'] != seat or g['initial_dealer'] != 0
            or g['lineup'] != lineup or g['place'] != g['ranks'][seat]
            or sorted(g['ranks']) != list(range(1,n+1)) or len(g['scores']) != n
            or sum(g['scores']) != (100000 if n == 4 else 105000)
            or sorted(range(n), key=lambda p:g['ranks'][p])
            != sorted(range(n), key=lambda p:-g['scores'][p])
            or g['hands'] <= 0 or g['turns'] <= 0 or not 0 <= g['wins'] <= g['hands']
            or not 0 <= g['dealins'] <= g['hands'] or len(g['stats']) != n
            or g['points'] < 0 or bool(g['points']) != bool(g['dealins'])):
        raise ValueError(f'Invalid game {seed}')
    for p, stats in enumerate(g['stats']):
        kind = parse(lineup[p])[0]
        if (kind != 'desktop' and (not stats.get('observations') or not stats.get('events'))
                or kind in ('mortal', 's42', 'hakugin', 'actor') and not stats.get('inferences')
                or kind == 'actor' and (stats['observations'] != stats['inferences']
                    or stats.get('ranked_fallbacks') or stats.get('riichi', 0) != stats.get('reach_echoes', 0))
                or any(stats.get(k) for k in ('errors', 'event_errors', 'no_overlap'))):
            raise ValueError(f'Invalid session {seed} seat {p}')


def audit(folder):
    schedule = json.loads((folder/'schedule.json').read_bytes())
    if schedule['explore']:
        raise ValueError('Exploration games cannot count as evaluation')
    n = schedule['players']
    if n not in FINAL or schedule['count'] % n or schedule['count'] < n:
        raise ValueError('An equal number of starts per seat is required')
    expected = set(range(schedule['start'], schedule['start']+schedule['count']))
    files = list(folder.glob('game-*.json'))
    if len(files) != len(expected):
        raise ValueError(f'{folder} is incomplete')
    for file, checksum in schedule['files'].items():
        if digest(Path(file)) != checksum:
            raise ValueError(f'Changed model or configuration {file}')
    rows = {}
    stream = sha256()
    for seed in sorted(expected):
        raw = (folder/f'game-{seed}.json').read_bytes()
        stream.update(sha256(raw).digest())
        g = rows[seed] = json.loads(raw)
        seat = half_seat(n, seed)
        lineup = game_lineup(n, seat, schedule['candidate'], schedule['rivals'])
        audit_game(g, n, seed, seat, lineup)
    summary = report(list(rows.values()))
    summary.update(schedule=schedule, games_sha256=stream.hexdigest(),
                   placements=Counter(g['place'] for g in rows.values()))
    return summary, rows


def paired(new, after, old, before):
    for key in ('players', 'start', 'count', 'rivals', 'riichienv', 'device', 'batch_size', 'graph', 'torch'):
        if new['schedule'].get(key) != old['schedule'].get(key):
            raise ValueError(f'Paired evaluation requires identical {key}')
    common = old['schedule']['files'].keys() & new['schedule']['files'].keys()
    if any(old['schedule']['files'][p] != new['schedule']['files'][p] for p in common):
        raise ValueError('Opponent or configuration changed')
    games = [dict(first_diff=int(g['place']==1)-int(before[seed]['place']==1))
             for seed,g in after.items()]
    diff = paired_summary(games, new, old)
    diff['points_lost_per_hand_diff'] = new['points_lost_per_hand']-old['points_lost_per_hand']
    diff['changed_games'] = sum(after[s]['scores'] != before[s]['scores'] for s in after)
    return diff


def compare(candidate, baseline):
    new, after = audit(candidate)
    old, before = audit(baseline)
    diff = paired(new, after, old, before)
    # A development selection rule, never a claim of statistical superiority.
    promote = (new['firsts'] > old['firsts'] and new['avg_place'] <= old['avg_place']+.02
               and diff['points_lost_per_hand_diff'] <= 25 and not new['target'].get('ranked_fallbacks'))
    return dict(candidate=new, baseline=old, paired=diff, promote=promote)


def control_result(result, games, folder):
    """Only the predeclared prefix is paired. Do not select weights on these games."""
    old, before = audit(folder)
    schedule = result['schedule']
    kind, bot, policy = parse(schedule['candidate'])
    if (not policy or parse(old['schedule']['candidate']) != (kind, bot, None)
            or len(before) != CONTROL_COUNT):
        raise ValueError('Expected the unmodified actor on the registered control window')
    start = schedule['start']
    after = {s:games[s] for s in range(start, start+CONTROL_COUNT)}
    new = report(list(after.values()))
    new['schedule'] = dict(schedule, count=CONTROL_COUNT)
    return dict(candidate=new, baseline=old, paired=paired(new, after, old, before))


def grade(folder, replay=None, control=None, cross=None, native_replay=None):
    result, games = audit(folder)
    schedule = result['schedule']
    n = schedule['players']
    start, count, opponent = FINAL[n]
    kind, bot, policy_path = parse(schedule['candidate'])
    if (schedule['start'] != start or len(games) != count or schedule['rivals'] != [opponent]
            or kind not in ('miai', 'miaiH')):
        raise ValueError('This is not the registered independent evaluation')
    if policy_path:
        read_weights(policy_path, n, digest(model_path(kind, n)), bot)
        training = json.loads(policy_path.with_name('report.json').read_bytes())
        if (training['model_sha256'] != digest(policy_path) or not training['sources']
                or parse(training['base']) != (kind, bot, None)):
            raise ValueError('Unexpected training report')
        for source in training['sources']:
            prior = source['schedule']
            if (not prior['explore'] or prior['players'] != n
                    or max(start, prior['start']) < min(start+count, prior['start']+prior['count'])):
                raise ValueError('Training and evaluation must use disjoint schedules')
    if result['opponents'].get('inferences',0) <= 0:
        raise ValueError('No independent inferences')
    if control:
        result['control'] = control_result(result, games, control)
    if cross:
        extra, _ = audit(cross)
        config = extra['schedule']
        if (n != 4 or config['players'] != n or config['candidate'] != schedule['candidate']
                or (config['start'], config['count'], config['rivals']) != (CROSS[0], CROSS[1], [CROSS[2]])
                or config['riichienv'] != schedule['riichienv']):
            raise ValueError('Expected the same frozen actor on the S42 cross-check schedule')
        extra.update(rate_verdict(extra, n))
        result['cross_check'] = extra
    result.update(rate_verdict(result, n), live_status='pending', throne_replay=None,
                  native_replay_check=None, replay_complete=False,
                  ranked_fallbacks=result['target'].get('ranked_fallbacks', 0),
                  residual_sha256=digest(policy_path) if policy_path else None)
    if replay:
        summary = replay_result(replay, 256, n, kind, bot, result['residual_sha256'])
        result['throne_replay'] = summary
        result['replay_complete'] = (summary['completed'] == summary['requested']
                                     and not summary['errors'] and not summary['illegal']
                                     and not summary['illegal_candidates'])
    if native_replay:
        result['native_replay_check'] = replay_result(native_replay, 16, n, kind, bot, result['residual_sha256'])
    return result


def replay_result(replay, count, n, kind, bot, policy_sha256, *, actor_path=None):
    from throne_replay import sample_games
    record = json.loads(replay.read_bytes())
    hashes = [item['sha256'] for item in record['audit']['files'].values()]
    if kind == 'actor' and (not actor_path or record.get('inference') != 'native-visible'
            or record.get('actor_files') != actor_files()
            or record.get('replay_sha256') != digest(Path('throne_replay.py'))):
        raise ValueError('Replay must use the same visible desktop policy and code')
    if (n != 4 or hashes != [THRONE] or record['requested'] != count or record['start'] != 0
            or record['split'] != 'test' or record['bot'] != bot
            or record['model_sha256'] != digest(actor_path if kind == 'actor' else model_path(kind, n))
            or record.get('policy_sha256') != policy_sha256):
        raise ValueError('Replay evaluation must use the same frozen policy on unseen throne games')
    verify_replay(record)
    archive = Path('build-next/data/2026-16.tar')
    if digest(archive) != THRONE:
        raise ValueError('The registered throne archive has changed')
    ordered = [key for key, _ in sample_games([archive], {}, count=count, split='test')]
    if len(ordered) != count or ordered != [g['sha256'] for g in record['games']]:
        raise ValueError('Replay changed or omitted a registered game')
    return dict(completed=record['completed'], requested=record['requested'],
                errors=record['replay_errors'], metrics=record['metrics'],
                illegal=record['illegal_actions'], sha256=digest(replay),
                illegal_candidates=record['illegal_candidates'],
                hands=record['hands'], observations=record['observations'],
                ron=record['ron'], changed_discards=record['changed_discards'],
                match_gains=record['match_gains'], match_losses=record['match_losses'])


def verify_replay(record):
    """Recompute aggregate counts from distinct whole games, keeping failed games visible."""
    from throne_replay import METRICS
    games = record['games']
    valid = [g for g in games if 'error' not in g]
    if (set(record['metrics']) != set(METRICS) or not record['ron']
            or len({g['sha256'] for g in games}) != len(games) or len(games) != record['audit']['selected']
            or len(valid) != record['completed'] or len(games)-len(valid) != record['replay_errors']
            or any(g['hands'] <= 0 or g['observations'] <= 0 for g in valid)):
        raise ValueError('Invalid replay manifest')
    for key in ('hands', 'observations', 'illegal_actions', 'illegal_candidates',
                'changed_discards', 'match_gains', 'match_losses'):
        if sum(g[key] for g in valid) != record[key]:
            raise ValueError(f'Inconsistent replay total for {key}')
    for key, value in record['ron'].items():
        if sum(g['ron'][key] for g in valid) != value:
            raise ValueError(f'Inconsistent replay ron count for {key}')
    for group, values in record['metrics'].items():
        count, one, three = (sum(g['metrics'][group][k] for g in valid)
                             for k in ('count', 'hits1', 'hits3'))
        if not 0 <= one <= three <= count or values != dict(
                count=count, hits1=one, hits3=three,
                top1=one/count if count else None, top3=three/count if count else None):
            raise ValueError(f'Inconsistent replay metrics for {group}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--baseline', type=Path, help='Paired development comparison instead of final grading')
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--native-replay', type=Path, help='Native CPU check on the first 16 throne test games')
    parser.add_argument('--control', type=Path, help='Unmodified actor on the first 384 registered seeds')
    parser.add_argument('--cross', type=Path, help='Additional four-player S42 evaluation')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new report path')
    if args.baseline:
        if args.replay or args.native_replay or args.control or args.cross:
            parser.error('Development comparisons cannot include final evaluation evidence')
        result = compare(args.candidate, args.baseline)
        print(result['paired'], 'promote', result['promote'])
    else:
        result = grade(args.candidate, args.replay, args.control, args.cross, args.native_replay)
        print(result['firsts'], result['count'], result['first_rate'], result['first_rate_ci95'])
    write_json(args.output, result)
