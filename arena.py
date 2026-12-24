"""Reproducible offline half-games against external bots, with optional exploration."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import time

from atomic_json import write_json
from benchmark_policy import summarize
from discard_policy import load_policy
from event_policy import EventPolicy, FEATURES, read_weights
from selfplay import _play, consequences, half_seat


ROOT = Path('build-next/external')


def model_path(kind, n):
    if kind in ('miai', 'miaiH'):
        suffix = '-H' if kind == 'miaiH' else ''
        return ROOT/'mikiri'/f'riichi-{n}p{suffix}-2612.safetensors'
    if kind == 'mortal' and n == 4:
        return ROOT/'mortal3/mortal.onnx'
    if kind == 's42' and n == 4:
        return ROOT/'s42/model.onnx'
    if kind == 'hakugin' and n == 3:
        return ROOT/'hakugin/weights/hakugin-v8-boost1b-best.pth'
    raise ValueError(f'Unknown {n}p model {kind}')


@cache
def digest(path):
    raw = path.read_bytes()
    if path.suffix == '.py':
        raw = raw.replace(b'\r\n', b'\n')
    return sha256(raw).hexdigest()


@cache
def opponent(kind, n):
    path = model_path(kind, n)
    if kind == 'mortal':
        from mortal_opponent import MortalOpponent
        return MortalOpponent(path)
    if kind == 's42':
        from mortal_opponent import S42Opponent
        return S42Opponent(path)
    if kind == 'hakugin':
        from hakugin_opponent import HakuginOpponent
        import torch
        torch.set_num_threads(1)
        return HakuginOpponent(path)
    from miai_opponent import MiaiOpponent
    return MiaiOpponent(path)


def parse(spec):
    kind, _, rest = spec.partition(':')
    if kind in ('desktop', 'actor'):
        return kind, None, Path(rest) if rest else None
    bot, _, path = rest.partition(':')
    return kind, bot or 'A', Path(path) if path else None


@cache
def weights(path, kind, n, bot):
    return read_weights(path, n, digest(model_path(kind, n)), bot) if path else [0.]*len(FEATURES)


def new_session(spec, n, seat, explore_seed=None, provider=opponent):
    kind, bot, path = parse(spec)
    if kind == 'actor':
        if not path or explore_seed is not None:
            raise ValueError('Specify actor:<weights> for a frozen evaluation')
        from screen_opponent import ScreenOpponent
        return ScreenOpponent(path).new_session(n, seat)
    model = provider(kind, n)
    if kind in ('mortal', 'hakugin', 's42'):
        if path or explore_seed is not None:
            raise ValueError('External evaluation bots cannot be trained')
        return model.new_session(n, seat)
    session = model.new_session(n, seat, bot=bot)
    if path or explore_seed is not None:
        session = EventPolicy(session, n, weights(path, kind, n, bot), explore_seed=explore_seed)
    return session


def game_lineup(n, seat, candidate, rivals):
    return [candidate if p == seat else rivals[(p-seat-1)%n % len(rivals)] for p in range(n)]


def run_game(job, provider=opponent, *, seat=None, actor_session=None, check=None):
    n, seed, candidate, rivals, explore, *options = job
    frozen = options and options[0]
    seat = half_seat(n, seed) if seat is None else seat
    if seat not in range(n):
        raise ValueError('Invalid target seat')
    lineup = game_lineup(n, seat, candidate, rivals)
    sessions = {}
    policy, records = [], []

    def label(env, p, session):
        if check:
            check()
        if explore and getattr(session, 'sample', None) is not None:
            actions, row = session.sample
            row['payments'] = [sum(consequences(env, p, action, n)) for action in actions]
            records.append(row)

    try:
        for p, spec in enumerate(lineup):
            kind, _, path = parse(spec)
            if kind == 'desktop':
                if p != seat or explore:
                    raise ValueError('The desktop policy must be the evaluation target')
                if path:
                    policy = load_policy(path, n)
            elif kind == 'actor' and actor_session is not None and not explore:
                sessions[p] = actor_session(path, n, p)
            else:
                sampling = explore and (p == seat or not frozen)
                sessions[p] = new_session(spec, n, p, seed*n+p if sampling else None, provider)
        result = _play((n, seed, None, seat), Counter(), policy=policy, sessions=sessions,
                       training_hook=label if explore or check else None)
        hands, ranks = result['hands'], result['ranks']
        stats = []
        for p in range(n):
            session = sessions.get(p)
            if isinstance(session, EventPolicy):
                stats.append({**session.base.stats, **session.stats})
            elif session is not None:
                stats.append(dict(session.stats))
            else:
                stats.append(dict(policy_turns=result['policy_turns']))
        if hands <= 0 or sorted(ranks) != list(range(1, n+1)) or any(
                not result[f'session_seat_{p}'] for p in sessions):
            raise ValueError(f'Invalid game {seed}')
        game = dict(seed=seed, seat=seat, initial_dealer=0, lineup=lineup, ranks=ranks,
                    scores=result['final_scores'], place=ranks[seat], hands=hands,
                    turns=result[f'session_seat_{seat}'] or result['policy_turns'],
                    wins=result['duel_wins'], dealins=result['duel_dealins'],
                    points=result['duel_deal_in_points'], stats=stats)
        if explore:
            game.update(starts=result['starts'], records=records, losses=result['losses'])
        return game
    finally:
        for session in sessions.values():
            if hasattr(session, 'close'):
                session.close()


def actor_files():
    from miai_opponent import _DLL
    names = ('screen_actor.py', 'screen_events.py', 'screen_observation.py', 'screen_opponent.py',
             'tile_codes.py', 'autoplay.py', 'mahjong_engine.py', 'selfplay.py', 'miai_opponent.py',
             'autoplay_session.py', 'main_app.py', 'board_recognizer.py', 'action_recognizer.py',
             'table_context.py', 'match_state.py', 'screen_capture.py', 'hand_rules.py',
             'adaptive.py', 'risk_model.py')
    files = {name:digest(Path(name)) for name in names}
    for item in (_DLL, _DLL.with_name('mikiri.json'),
                 _DLL.parents[2]/'bindings/python/mikiri/__init__.py',
                 _DLL.parents[2]/'bindings/python/mikiri/runtime.py'):
        files[str(item.relative_to(Path.cwd()))] = digest(item)
    for name in ('actions.npz', 'templates.npz', 'scoreboard.npz'):
        path = Path('assets')/name
        files[str(path)] = digest(path)
    return files


def describe(args):
    files = {}
    for spec in [args.candidate, *args.rivals]:
        kind, bot, path = parse(spec)
        if kind not in ('desktop', 'actor'):
            base = model_path(kind, args.players)
            files[str(base)] = digest(base)
        if path:
            files[str(path)] = digest(path)
        if kind in ('miai', 'miaiH'):
            from miai_opponent import _DLL
            for item in (_DLL, _DLL.with_name('mikiri.json')):
                files[str(item.relative_to(Path.cwd()))] = digest(item)
        elif args.explore:
            raise ValueError('Use only Miai seats for exploration')
    screen = parse(args.candidate)[0] == 'actor'
    if screen:
        if args.explore or args.batch_size:
            raise ValueError('Use native desktop inference without exploration or batching')
        files.update(actor_files())
        files['arena.py'] = digest(Path('arena.py'))
    if args.batch_size or screen:
        if args.batch_size:
            for name in ('selfplay.py', 'event_policy.py', 'batch_miai.py', 'miai_opponent.py'):
                files[name] = digest(Path(name))
        for spec in args.rivals:
            kind = parse(spec)[0]
            if kind == 's42':
                path = ROOT/'s42/libriichi.pyd'
                files[str(path)] = digest(path)
            if kind == 'hakugin':
                path = ROOT/'hakugin/.venv/Lib/site-packages/libriichi.pyd'
                files[str(path)] = digest(path)
            if kind in ('hakugin','s42','mortal'):
                name = 'hakugin_opponent.py' if kind == 'hakugin' else 'mortal_opponent.py'
                files[name] = digest(Path(name))
    return dict(players=args.players, candidate=args.candidate, rivals=args.rivals,
                start=args.start, count=args.count, explore=args.explore,
                riichienv=version('riichienv'), files=files, features=[] if screen else list(FEATURES),
                **(dict(inference='native-visible', device='cpu') if screen else {}),
                **(dict(frozen_rivals=True) if args.frozen_rivals else {}),
                **(dict(batch_size=args.batch_size, device=args.device,
                        graph=not args.no_graph, torch=version('torch')) if args.batch_size else {}))


def resume(folder, description):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'schedule.json'
    if path.exists():
        if json.loads(path.read_bytes()) != description:
            raise ValueError('Schedule or model changed. Use a new folder.')
    else:
        if any(p != path.with_suffix('.tmp') for p in folder.iterdir()):
            raise ValueError('Need a new folder or a valid schedule')
        write_json(path, description)
    start = description['start']
    results = {}
    for p in folder.glob('game-*.json'):
        row = json.loads(p.read_bytes())
        seed = row['seed']
        if (seed in results or seed not in range(start, start+description['count'])
                or row['seat'] != half_seat(description['players'], seed)):
            raise ValueError(f'Invalid checkpoint {p}')
        results[seed] = row
    return results


def report(games):
    result = summarize(games)
    result['by_seat'] = {str(p): summarize([g for g in games if g['seat'] == p])
                         for p in sorted({g['seat'] for g in games})}
    result['points_lost_per_hand'] = sum(g['points'] for g in games)/result['hands']
    for label, select in [('target', True), ('opponents', False)]:
        stats = Counter()
        for game in games:
            for p, row in enumerate(game['stats']):
                if (p == game['seat']) == select:
                    stats.update(row)
        result[label] = stats
    return result


def simulate(args, jobs):
    if args.batch_size:
        from batch_arena import simulate_tables
        yield from simulate_tables(args, jobs)
    else:
        pool = ProcessPoolExecutor(args.workers)
        try:
            for future in as_completed([pool.submit(run_game, job) for job in jobs]):
                yield future.result()
        finally:
            pool.shutdown(cancel_futures=True)


def run(args):
    description = describe(args)
    games = resume(args.output, description)
    schedule = range(args.start, args.start+args.count)
    jobs = [(args.players, seed, args.candidate, args.rivals, args.explore, args.frozen_rivals)
            for seed in schedule if seed not in games]
    start = time.monotonic()
    print('Remaining', len(jobs), 'of', args.count, flush=True)
    for i, game in enumerate(simulate(args, jobs), 1):
        seed = game['seed']
        write_json(args.output/f'game-{seed}.json', game)
        games[seed] = game
        if i <= 2 or i % 8 == 0:
            print(len(games), round(time.monotonic()-start, 2), 's', flush=True)
    summary = report([games[seed] for seed in schedule])
    write_json(args.output/'report.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--players', type=int, choices=(3,4), required=True)
    parser.add_argument('--candidate', default='miai:A')
    parser.add_argument('--rivals', nargs='+', required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=0, help='Cooperatively batch concurrent games')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--no-graph', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--explore', action='store_true', help='Self-play training data only')
    parser.add_argument('--frozen-rivals', action='store_true',
                        help='Only explore from the target seat against frozen historical models')
    args = parser.parse_args()
    if min(args.count, args.workers) < 1 or min(args.start, args.batch_size) < 0:
        parser.error('Expected a positive count, worker count and nonnegative start')
    if args.frozen_rivals and not args.explore:
        parser.error('--frozen-rivals is only meaningful during exploration')
    run(args)
