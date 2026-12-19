"""Build compact, game-disjoint ranking groups using the desktop's public board."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np

import train_risk as data
from discard_policy import shape_observations


def extract(job):
    folder, chunk, batch, stride = job
    stats, rows, sizes, games = Counter(), [], [], []

    def collect(board, chosen):
        if board.riichi[0] or rng.randrange(stride) or len(set(board.hand)) < 2:
            return []
        candidates = data.engine.recommend_discards(board).candidates
        if len(candidates) < 2:
            return []
        group = [(int(c.code == chosen), *x)
                 for c, x in zip(candidates, shape_observations(board, candidates))]
        if sum(r[0] for r in group) != 1:
            raise RuntimeError('Discard missing from decision group')
        return [group]

    for split, blob in batch:
        raw = data.decompress(blob)
        key = sha256(raw.partition(b'\n')[2]).hexdigest()
        rng = random.Random(key)
        try:
            events = list(map(json.loads, raw.splitlines()))
            data.require(events[1].get('kyoku') == 1 and events[1]['oya'] == 0
                         and events[1]['bakaze'] == 'E', 'opening')
            groups = data.samples(events, collect)
        except (KeyError, IndexError, ValueError, StopIteration) as error:
            stats['reject_'+str(error)] += 1
            continue
        games.append((key, split, len(groups)))
        stats['games'] += 1
        stats['turns'] += len(groups)
        for group in groups:
            sizes.append(len(group))
            rows.extend(group)
    path = folder/f'chunk-{chunk:05}.npz'
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f, rows=np.asarray(rows, dtype=np.float32),
                            sizes=np.asarray(sizes, dtype=np.int16), games=json.dumps(games))
    path.with_suffix('.tmp').replace(path)
    return stats


def cache(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output/'manifest.json'
    if manifest.exists() or any(args.output.glob('chunk-*.npz')):
        raise ValueError('Use an empty cache directory')
    audit, counts = {}, Counter()
    with ProcessPoolExecutor(args.workers, initializer=data.init_worker) as pool:
        jobs = ((args.output, i, batch, args.stride)
                for i, (_, batch) in enumerate(data.batches(args.archives, audit)))
        for i, stats in enumerate(pool.map(extract, jobs, buffersize=2*args.workers), 1):
            counts.update(stats)
            if i%8 == 0:
                print(i, counts, flush=True)
    if not counts['turns']:
        raise ValueError('No usable turns')
    manifest.write_text(json.dumps(dict(archives=audit, stride=args.stride, counts=counts), indent=2))
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--stride', type=int, default=12)
    args = parser.parse_args()
    if args.stride <= 0:
        parser.error('--stride must be positive')
    cache(args)
