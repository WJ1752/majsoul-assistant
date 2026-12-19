"""Fit a four-player discard ranker on a deterministic sample of MJAI turns."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random

from discard_policy import observations
import train_risk as data


def extract(job):
    split, compressed, stride = job
    raw = data.decompress(compressed)
    rng = random.Random(hashlib.sha256(raw).digest())

    def collect(board, chosen):
        if board.riichi[0] or rng.randrange(stride) or len(set(board.hand)) < 2:
            return []
        candidates = data.engine.recommend_discards(board).candidates
        return [[(int(c.code == chosen), *x)
                 for c, x in zip(candidates, observations(board, candidates))]]

    try:
        groups = data.samples(list(map(json.loads, raw.splitlines())), collect)
    except (ValueError, KeyError, StopIteration, IndexError) as exc:
        return 'reject_'+str(exc), []
    return split, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='+', type=Path)
    parser.add_argument('--stride', type=int, default=40)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--output', type=Path, default=Path('build-next/policy'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audit, counts = {}, Counter()
    jobs = [(split, blob, args.stride) for _, batch in data.batches(args.archives, audit)
            for split, blob in batch]
    print('Matches', len(jobs))
    with ProcessPoolExecutor(args.workers, initializer=data.init_worker) as pool, (
            args.output/'groups.jsonl').open('w') as stream:
        for i, (split, groups) in enumerate(pool.map(extract, jobs, chunksize=4)):
            counts[split] += 1
            if groups:
                print(json.dumps([split, groups]), file=stream)
            if i%250 == 0:
                print(i, counts)
    (args.output/'audit.json').write_text(json.dumps(dict(files=audit, matches=counts, stride=args.stride)))
    fit(args.output)


def fit(folder, players=4):
    import lightgbm as lgb
    import numpy as np

    splits = {key: [] for key in ('train', 'valid', 'test')}
    with (folder/'groups.jsonl').open() as stream:
        for line in stream:
            split, groups = json.loads(line)
            splits[split].extend(groups)

    def matrix(key):
        groups = splits.pop(key)
        sizes = list(map(len, groups))
        rows = np.asarray([r for g in groups for r in g], dtype=float)
        return rows[:, 1:], rows[:, 0], sizes

    def dataset(key):
        x, y, sizes = matrix(key)
        return lgb.Dataset(x, label=y, group=sizes)

    booster = lgb.train(dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[1],
                             learning_rate=.06, num_leaves=31, min_data_in_leaf=80,
                             num_threads=8, verbosity=-1), dataset('train'), 250,
                        valid_sets=[dataset('valid')], callbacks=[lgb.early_stopping(25)])
    trees = data.forest(booster)
    x, y, sizes = matrix('test')
    scores = booster.predict(x)
    from risk_model import score
    np.testing.assert_allclose(scores[:1000], [score(trees, r) for r in x[:1000]], atol=1e-8)

    def accuracy(values):
        start = hits = 0
        for size in sizes:
            hits += y[start + np.argmax(values[start:start+size])]
            start += size
        return hits / len(sizes)

    report = json.loads((folder/'audit.json').read_text())
    report.update(model_sha256=hashlib.sha256(json.dumps(trees, separators=(',', ':')).encode()).hexdigest(),
                  test_turns=len(sizes), top1=accuracy(scores), balanced_top1=accuracy(x[:, 9]),
                  trees=len(trees))
    (folder/f'discard{players}.json').write_text(json.dumps(trees, separators=(',', ':')))
    (folder/'report.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
