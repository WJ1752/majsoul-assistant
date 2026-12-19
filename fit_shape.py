"""Fit or evaluate a four-player LambdaRank policy from train_shape caches."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import risk_model
from train_risk import forest


def load(folders, splits):
    """Preallocate the two matrices without making a Python object per row."""
    files, used = [], set()
    archives, counts, rows = {}, Counter(), Counter()
    for folder in folders:
        manifest = json.loads((folder/'manifest.json').read_bytes())
        archives[folder.name] = manifest
        actual = 0
        for path in sorted(folder.glob('chunk-*.npz')):
            with np.load(path, allow_pickle=False) as data:
                sizes, games = data['sizes'], json.loads(str(data['games']))
            start = offset = 0
            spans = []
            for key, split, length in games:
                if key in used or split not in splits:
                    raise ValueError(f'Unexpected or duplicate game in {path} ({split})')
                used.add(key)
                group = sizes[start:start+length]
                end = offset+int(group.sum())
                spans.append((split, group, offset, end))
                rows[split] += end-offset
                counts[split] += 1
                actual += length
                start += length
                offset = end
            if start != len(sizes):
                raise ValueError(f'Unexpected number of groups in {path}')
            files.append((path, spans))
        if actual != manifest['counts']['turns']:
            raise ValueError(f'Incomplete cache {folder}')
    if not all(rows[k] for k in splits):
        raise ValueError('Missing data split')
    matrices = {}
    positions, groups = Counter(), {split: [] for split in splits}
    for path, spans in files:
        with np.load(path, allow_pickle=False) as data:
            values = data['rows']
        if not len(values):
            continue
        if not matrices:
            matrices = {key: np.empty((rows[key], values.shape[1]), dtype='float32') for key in splits}
        for split, group, offset, end in spans:
            i = positions[split]
            matrices[split][i:i+end-offset] = values[offset:end]
            groups[split].extend(group)
            positions[split] += end-offset
    result = {}
    for split, matrix in matrices.items():
        sizes = np.asarray(groups[split], dtype=np.int32)
        if (sizes.min() < 2 or not np.isfinite(matrix).all()
                or not np.all(np.add.reduceat(matrix[:, 0], offsets(sizes)) == 1)):
            raise ValueError(f'Invalid {split} labels')
        result[split] = (matrix[:, 1:], matrix[:, 0], sizes)
        print(split, counts[split], 'games', len(sizes), 'turns', matrix.shape, flush=True)
    return result, dict(caches=archives, games=counts, turns={k:len(v) for k,v in groups.items()},
                        game_keys_sha256=sha256(''.join(sorted(used)).encode()).hexdigest())


def offsets(sizes):
    return sizes.cumsum()-sizes


def metrics(pred, y, sizes):
    """Rank the recorded discard, breaking exact ties by stable candidate order."""
    start = offsets(sizes)
    label = np.flatnonzero(y)
    chosen = np.repeat(pred[label], sizes)
    ahead = (pred > chosen) | ((pred == chosen) & (np.arange(len(y)) < np.repeat(label, sizes)))
    rank = 1 + np.add.reduceat(ahead.astype(np.int32), start)
    return dict(top1=float(np.mean(rank==1)), top3=float(np.mean(rank<=3)),
                mrr=float(np.mean(1./rank)), turns=len(rank))


def check_scores(booster, trees, x, threads):
    predicted = booster.predict(x, num_threads=threads)
    np.testing.assert_allclose(predicted[:1024], [risk_model.score(trees, row.tolist())
                                                  for row in x[:1024]], atol=1e-8)
    return predicted


def fit(folders, output, threads, rounds):
    import lightgbm as lgb

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use an empty training directory')
    data, report = load(folders, ['train', 'valid'])
    x, y, sizes = data.pop('train')
    train = lgb.Dataset(x, label=y, group=sizes)
    del x, y, sizes
    v, w, groups = data['valid']
    valid = lgb.Dataset(v, label=w, group=groups, reference=train)
    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[1],
                  learning_rate=.055, num_leaves=63, min_data_in_leaf=150,
                  max_bin=127, lambda_l2=1., feature_fraction=.88,
                  lambdarank_truncation_level=5, force_col_wise=True,
                  seed=2641, num_threads=threads, verbosity=-1)
    booster = lgb.train(params, train, rounds, valid_sets=[valid],
                        callbacks=[lgb.log_evaluation(25), lgb.early_stopping(40)])
    booster.save_model(str(output/'discard4.txt'))
    trees = forest(booster)
    logits = check_scores(booster, trees, v, threads)
    blends = {a:metrics(logits+a*v[:, 9], w, groups) for a in (0., .002, .005, .01, .02, .04)}
    blend = max(blends, key=lambda a:blends[a]['top1'])
    policy = dict(version=2, players=4, weights=[0.]*4, trees=trees, balanced_blend=blend,
                  features=v.shape[1])
    raw = json.dumps(policy, separators=(',', ':')).encode()
    report.update(model_sha256=sha256(raw).hexdigest(), trees=len(trees), parameters=params,
                  source='throne-shape', players=4, validation=blends[blend], blends=blends,
                  validation_balanced=metrics(v[:, 9], w, groups))
    (output/'discard4.json').write_bytes(raw)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(report['validation'], 'blend', blend, flush=True)


def evaluate(folders, source, output, threads, reference=None):
    import lightgbm as lgb
    from discard_policy import load_policy

    policy = load_policy(source/'discard4.json', 4)
    data, report = load(folders, ['test'])
    x, y, sizes = data['test']
    booster = lgb.Booster(model_file=str(source/'discard4.txt'))
    if forest(booster) != policy['trees']:
        raise ValueError('The evaluation and deployed forests differ')
    pred = check_scores(booster, policy['trees'], x, threads)
    report['model_sha256'] = sha256((source/'discard4.json').read_bytes()).hexdigest()
    report['balanced'] = metrics(x[:,9], y, sizes)
    report['model'] = metrics(pred+policy['balanced_blend']*x[:,9], y, sizes)
    if reference:
        original = load_policy(reference, 4)
        if not isinstance(original, list):
            raise ValueError('Expected the original discard ranking forest')
        scores = np.fromiter((risk_model.score(original, row.tolist()) for row in x[:, :27]),
                             dtype=np.float64, count=len(y))
        report['previous_sha256'] = sha256(reference.read_bytes()).hexdigest()
        report['previous'] = metrics(scores, y, sizes)
    with output.open('x', encoding='utf8') as stream:
        json.dump(report, stream, indent=2)
    print(report['model'], 'balanced', report['balanced'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('caches', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluate', type=Path, help='Frozen model directory for test-only evaluation')
    parser.add_argument('--reference', type=Path, help='Previous ranking forest for identical test turns')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--rounds', type=int, default=450)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.caches, args.evaluate, args.output, args.threads, args.reference)
    else:
        fit(args.caches, args.output, args.threads, args.rounds)
