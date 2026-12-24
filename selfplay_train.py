"""Train and compare visible-only ron models on whole-game self-play partitions."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from selfplay import META, ROOT, candidate_path
import risk_model as model
from train_risk import calibrate, forest, require

SEED_RANGE = {3: (310000, 311800), 4: (410000, 410480)}
REPLACEMENT_METRICS = ('brier', 'logloss', 'expected_loss_rmse', 'conditional_points_rmse')


def feature_names(n):
    return model.SANMA_FEATURES if n == 3 else model.FEATURES


def collect(n, data_dir=None, seed_range=None):
    start, end = SEED_RANGE[n] if seed_range is None else seed_range
    require(start < end, 'seed range must be nonempty')
    folder = ROOT / (data_dir or f'data{n}')
    parts, seed_ids = [], []
    width = len(feature_names(n)) + len(META)
    for seed in range(start, end):
        path = folder / f'{seed}.npz'
        require(path.is_file(), f'missing self-play game {path}')
        with np.load(path, allow_pickle=False) as archive:
            data = archive['rows']
        require(data.ndim == 2 and data.shape[1] == width, f'invalid row shape in {path}')
        require(data.dtype.kind in 'biuf' and np.isfinite(data).all(), f'invalid values in {path}')
        require((data[:, 0] >= 0).all() and (data[:, -1] >= 0).all(),
                f'negative risk or payment in {path}')
        # Immediate wins can produce no decisions. Their files still prove
        # that the seeds were generated and belong to whole-game folds.
        if len(data):
            parts.append(data)
            seed_ids.extend([seed] * len(data))
    require(bool(parts), 'self-play corpus contains no decision rows')
    return np.concatenate(parts), np.asarray(seed_ids, dtype=np.int64) % 10


def metrics(y, probability, points):
    y, probability, points = (np.asarray(a, dtype=np.float64) for a in (y, probability, points))
    require(y.ndim == 1 and y.shape == probability.shape == points.shape and len(y),
            'metrics require equally sized nonempty vectors')
    require(all(np.isfinite(a).all() for a in (y, probability, points)), 'non-finite predictions')
    require(((probability >= 0) & (probability <= 1)).all(), 'probability outside [0, 1]')
    positive = y > 0
    count = int(positive.sum())
    p = np.clip(probability, 1e-10, 1 - 1e-10)
    auc = ((rankdata(probability)[positive].sum() - count * (count + 1) / 2)
           / (count * (len(y) - count))) if 0 < count < len(y) else None
    return dict(rows=len(y), positive_label_rows=count, prevalence=float(positive.mean()),
                mean_probability=float(probability.mean()),
                brier=float(np.mean((probability - positive) ** 2)),
                logloss=float(-np.log(np.where(positive, p, 1 - p)).mean()),
                auc=float(auc) if auc is not None else None,
                conditional_points_rmse=float(np.sqrt(np.mean((points[positive] - y[positive]) ** 2)))
                if count else None,
                expected_loss_rmse=float(np.sqrt(np.mean((probability * points - y) ** 2))),
                mean_actual_points=float(y[positive].mean()) if count else None)


def tree_scores(trees, x):
    result = np.zeros(len(x), dtype=np.float64)
    for tree in trees:
        stack = [(tree, np.arange(len(x)))]
        while stack:
            node, ids = stack.pop()
            if not len(ids):
                continue
            if not isinstance(node, list):
                result[ids] += node
                continue
            left = x[ids, node[0]] <= node[1]
            stack.extend(((node[2], ids[left]), (node[3], ids[~left])))
    return result


def predict_batch(payload, x):
    """Match runtime tree inference, zero-risk gating and point rounding."""
    probability = np.zeros(len(x), dtype=np.float64)
    points = np.zeros(len(x), dtype=np.float64)
    eligible = x[:, 0] > 0
    scale, offset = payload['calibration']
    probability[eligible] = expit(scale * tree_scores(payload['binary'], x[eligible]) + offset)
    points[eligible] = np.maximum(1000, np.rint(tree_scores(payload['regression'], x[eligible])))
    return probability, points


def fit(data, fold, n, kind, fc):
    x, y = data[:, :fc], data[:, -1]
    eligible = x[:, 0] > 0
    train, valid = (fold <= 6) & eligible, (fold == 7) & eligible
    if kind == 'binary':
        # Stable negative sampling preserves every positive label.
        ix = np.flatnonzero(train & ((y > 0) | ((np.arange(len(y)) * 2654435761 % 100) < 20)))
        label = (y[ix] > 0).astype(float)
        weight = np.where(label, 1., 5.)
        leaves, minleaf, objective = 17, 80, 'binary'
        vx = np.flatnonzero(valid)
        vy = (y[vx] > 0).astype(float)
        require(len(np.unique(label)) == 2 and len(np.unique(vy)) == 2,
                'classifier fit and early-stop partitions need both label classes')
    else:
        ix = np.flatnonzero(train & (y > 0))
        label, weight = y[ix], None
        leaves, minleaf, objective = 10, 65, 'regression'
        vx = np.flatnonzero(valid & (y > 0))
        vy = y[vx]
        require(len(ix) > 0 and len(vx) > 0, 'point regression partitions need positive labels')
    ds = lgb.Dataset(x[ix], label=label, weight=weight, feature_name=list(feature_names(n)))
    vd = lgb.Dataset(x[vx], label=vy, reference=ds)
    params = dict(objective=objective, learning_rate=.07, num_leaves=leaves,
                  min_data_in_leaf=minleaf, lambda_l2=3, max_bin=96, num_threads=6,
                  seed=782431 + n, verbosity=-1, force_col_wise=True, deterministic=True)
    return lgb.train(params, ds, 160, [vd], callbacks=[lgb.early_stopping(12, verbose=False)])


def export(n, boosters, calibration, path):
    path = model.experiment_path(path)
    payload = dict(version=1, features=list(feature_names(n)), calibration=calibration,
                   binary=forest(boosters[0]), regression=forest(boosters[1]))
    packet = dict(model=payload, sha256=hashlib.sha256(model.encode(payload)).hexdigest())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.encode(packet))
    model.load.cache_clear()
    return path


def replacement_checks(candidate, references):
    checks = []
    for name, reference in references.items():
        for metric in REPLACEMENT_METRICS:
            value, baseline = candidate[metric], reference[metric]
            checks.append(dict(reference=name, metric=metric, candidate=value, baseline=baseline,
                               passed=value is not None and baseline is not None and value < baseline))
    return checks


def evaluate(data, fold, n, candidate_path, baseline_path, seed_range, data_dir=None):
    fc = len(feature_names(n))
    holdout = fold == 9
    x, y = data[holdout, :fc], data[holdout, -1]
    require(len(x) > 0, 'final holdout contains no decisions')
    eligible = x[:, 0] > 0
    require(eligible.any(), 'final holdout contains no nonzero rule-risk rows')
    model.load.cache_clear()
    candidate = model.load(Path(candidate_path), players=n)
    require(candidate is not None, f'invalid candidate model {candidate_path}')
    predictions = {'model': predict_batch(candidate, x),
                   'baseline': (data[holdout, -4], data[holdout, -3])}
    comparison = {}
    if baseline_path is not None:
        baseline_path = Path(baseline_path)
        baseline = model.load(baseline_path, players=n)
        require(baseline is not None, f'invalid comparison model {baseline_path}')
        # Preserve the existing report keys for explicit two-model comparisons.
        predictions['packaged_model'] = predict_batch(baseline, x)
        comparison = dict(packaged_model_path=str(baseline_path),
                          packaged_model_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest())
    result = {name: metrics(y[eligible], p[eligible], c[eligible])
              for name, (p, c) in predictions.items()}
    checks = replacement_checks(result['model'], {k: v for k, v in result.items() if k != 'model'})
    start, end = seed_range
    partitions = {}
    for name, folds in (('fit', range(7)), ('early_stop', (7,)), ('calibration', (8,)), ('test', (9,))):
        selected = np.isin(fold, folds)
        partitions[name] = dict(seed_folds=list(folds),
                                games=sum(seed % 10 in folds for seed in range(start, end)),
                                rows=int(selected.sum()),
                                positive_label_rows=int(np.count_nonzero(data[selected, -1] > 0)))
    return dict(model_sha256=hashlib.sha256(Path(candidate_path).read_bytes()).hexdigest(),
                model_path=str(candidate_path), **comparison, **result,
                all_holdout_rows={name: metrics(y, p, c) for name, (p, c) in predictions.items()},
                training=dict(data_dir=str(ROOT / (data_dir or f'data{n}')),
                              data_seeds=[start, end], feature_count=fc, rows_all_folds=len(data),
                              rows_dtype=str(data.dtype),
                              rows_sha256=hashlib.sha256(memoryview(np.ascontiguousarray(data)).cast('B')).hexdigest(),
                              folds_sha256=hashlib.sha256(memoryview(np.ascontiguousarray(fold)).cast('B')).hexdigest(),
                              tree_counts=[len(candidate[k]) for k in ('binary', 'regression')],
                              partitions=partitions),
                validation=dict(replacement_eligible=all(check['passed'] for check in checks),
                                replacement_checks=checks,
                                comparison_rows='identical fold-9 rows with nonzero rule danger',
                                zero_rule_risk_rows=int((~eligible).sum()),
                                positive_zero_rule_risk_rows=int(np.count_nonzero(y[~eligible] > 0)),
                                label_unit='alternative-discard/opponent rows; labels within a game are correlated',
                                baseline_source='estimates recorded by the corpus-generating policy',
                                limitation='same simulator distribution; metrics do not establish real-game improvement'))


def write_report(path, report):
    path = model.experiment_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--players', nargs='+', type=int, choices=(3, 4), default=(3, 4))
    parser.add_argument('--data-dir', help='corpus folder below build-next/selfplay')
    parser.add_argument('--seeds', nargs=2, type=int, metavar=('START', 'END'))
    parser.add_argument('--model-output', type=Path, help='candidate output under build-next')
    parser.add_argument('--evaluate-model', type=Path, help='evaluate an existing candidate without fitting')
    parser.add_argument('--baseline-model', type=Path, help='also compare against this explicit model')
    parser.add_argument('--report', type=Path, help='candidate report under build-next')
    args = parser.parse_args(argv)
    custom = (args.data_dir, args.seeds, args.model_output, args.evaluate_model, args.baseline_model, args.report)
    if any(custom) and len(args.players) != 1:
        parser.error('custom corpus, model and report paths require exactly one player count')
    if len(set(args.players)) != len(args.players):
        parser.error('player counts must be unique')
    if args.evaluate_model and args.model_output:
        parser.error('--evaluate-model cannot be combined with --model-output')
    for n in args.players:
        baseline_path = args.baseline_model.resolve() if args.baseline_model else None
        try:
            if args.evaluate_model:
                path = args.evaluate_model.resolve()
            else:
                path = model.experiment_path(args.model_output) if args.model_output else candidate_path(n)
            default_report = path.with_suffix('.report.json')
            if model.EXPERIMENT_ROOT not in path.parents:
                default_report = ROOT / default_report.name
            report_path = model.experiment_path(args.report or default_report)
        except ValueError as exc:
            parser.error(str(exc))
        if report_path in (path, baseline_path):
            parser.error('candidate report must have a separate path from all models')
        if not args.evaluate_model and path == baseline_path:
            parser.error('candidate output must differ from the comparison model')
        seed_range = args.seeds or SEED_RANGE[n]
        data, fold = collect(n, args.data_dir, seed_range)
        if not args.evaluate_model:
            fc = len(feature_names(n))
            boosters = [fit(data, fold, n, kind, fc) for kind in ('binary', 'regression')]
            ix = (fold == 8) & (data[:, 0] > 0)
            labels = (data[ix, -1] > 0).astype(float)
            require(len(np.unique(labels)) == 2, 'calibration partition needs both label classes')
            calibration = calibrate(boosters[0].predict(data[ix, :fc], raw_score=True, num_threads=6), labels)
            export(n, boosters, calibration, path)
        report = evaluate(data, fold, n, path, baseline_path, seed_range, args.data_dir)
        write_report(report_path, report)
        print(json.dumps(dict(players=n, candidate=str(path), report=str(report_path),
                              replacement_eligible=report['validation']['replacement_eligible'],
                              model=report['model'], baseline=report['baseline'],
                              packaged_model=report.get('packaged_model')), ensure_ascii=False),
              flush=True)
    return 0


if __name__ == '__main__':
    main()
