"""Antithetic policy search with terminal half-game rewards."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from random import Random

from discard_policy import load_policy
from selfplay import _play, half_seat


load = lru_cache(maxsize=2)(load_policy)


def reward(place, n):
    return .65 * (place == 1) + .35 * (n-place)/(n-1)


def perturb(center, direction, scale):
    return [max(-1., min(1., w+scale*d)) for w, d in zip(center, direction)]


def generation_paths(root, n, generation):
    def directory(index):
        if index == 0:
            return root/f'rank{n}'
        suffix = f'-g{index}' if index > 1 else ''
        return root/f'selfrank{n}{suffix}'

    parent = directory(generation-1)
    start = 900032 if n == 4 else 910008
    if generation > 1:
        report = json.loads((parent/'report.json').read_bytes())
        if not report.get('selfplay') or report['players'] != n:
            raise ValueError('Expected a previous self-play generation')
        start = report['start'] + report['rounds'] * report['pairs_per_round']
    return parent/f'discard{n}.json', directory(generation), start


def evaluate(job):
    path, n, seed, center, direction, selfplay = job
    seat = half_seat(n, seed)
    parent = load(path, n)
    trees = parent['trees'] if selfplay else parent
    opponent = dict(parent, weights=center) if selfplay else None
    places, costs = [], []
    turns = []
    for sign in (1, -1):
        policy = dict(parent) if selfplay else dict(version=1, players=n, trees=trees)
        policy['weights'] = perturb(center, direction, .55*sign)
        stats = _play((n, seed, None, seat), Counter(), policy=policy, opponent=opponent)
        places.append(stats['ranks'][seat])
        costs.append(stats.get('duel_deal_in_points', 0)/max(1, stats.get('hands', 0)))
        if selfplay:
            turns.append([stats[f'policy_seat_{p}'] for p in range(n)])
    delta = reward(places[0], n) - reward(places[1], n)
    delta -= .05*(min(1., costs[0]/2000)-min(1., costs[1]/2000))
    return dict(seed=seed, seat=seat, direction=direction, places=places, delta=delta, turns=turns,
                deal_in_per_hand=costs)


def train(pool, path, folder, n, start, rounds, batch, *, selfplay=False):
    parent = load(path, n)
    if selfplay != isinstance(parent, dict):
        raise ValueError('Self-play needs a rank policy, initial training needs a tree list')
    trees = parent['trees'] if selfplay else parent
    report = json.loads(path.with_name('report.json').read_bytes())
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() == path.parent.resolve():
        raise ValueError('Output must be separate from the source')
    rng = Random(start)
    center = parent['weights'] if selfplay else [0.]*4
    history = []
    for step in range(rounds):
        jobs = [(path, n, start+step*batch+i, center, [rng.choice((-1, 1)) for _ in center], selfplay)
                for i in range(batch)]
        pairs = list(pool.map(evaluate, jobs))
        gradient = [sum(p['delta']*p['direction'][j] for p in pairs)/batch for j in range(4)]
        history.append(dict(center=center, gradient=gradient, pairs=pairs))
        center = perturb(center, gradient, 2.5/(step+1)**.5)
        print(n, step+1, center, flush=True)
        (folder/'history.json').write_text(json.dumps(history, indent=2))
    trained = dict(parent) if selfplay else dict(version=1, players=n, trees=trees)
    trained['weights'] = center
    raw = json.dumps(trained, separators=(',', ':')).encode()
    (folder/path.name).write_bytes(raw)
    summary = dict(source=report.get('source', 'throne'), trees=len(trees), players=n,
                   parent_sha256=report['model_sha256'], model_sha256=hashlib.sha256(raw).hexdigest(),
                   start=start, rounds=rounds, pairs_per_round=batch, weights=center, selfplay=selfplay)
    (folder/'report.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--root', type=Path, default=Path('build-next'))
    parser.add_argument('--selfplay', action='store_true', help='Freeze the current rank policy for all opponents per update')
    parser.add_argument('--generation', type=int, default=1, help='Continue from the preceding self-play generation')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('Expected positive rounds')
    if args.generation < 1 or (not args.selfplay and args.generation != 1):
        parser.error('Use a positive generation with --selfplay')
    with ProcessPoolExecutor(args.workers) as pool:
        for n, name, start, batch in [(4, 'policy', 800000, 24), (3, 'sanma-policy', 810000, 18)]:
            if args.selfplay:
                path, folder, first = generation_paths(args.root, n, args.generation)
                train(pool, path, folder, n, first, args.rounds, 32 if n == 4 else 18, selfplay=True)
            else:
                train(pool, args.root/name/f'discard{n}.json', args.root/f'rank{n}', n,
                      start, args.rounds, batch)
