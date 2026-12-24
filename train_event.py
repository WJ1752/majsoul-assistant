"""Learn a bounded discard preference from randomized, full-game self-play."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil

import numpy as np

from arena import digest, model_path, parse, ROOT, write_json
from event_policy import FEATURES, MAX_LOG_SHIFT, read_weights
from train_rank import reward


RANK_SHARE = .65


def mean_reward(n):
    return sum(reward(p, n) for p in range(1, n+1))/n


def rank_baselines(episodes, n):
    """Estimate the expected centered rank reward before each hand, holding out whole games."""
    center = mean_reward(n)
    keys, inputs, targets, folds = [], [], [], []
    for seed, starts, ranks in episodes:
        # Keep all hands and seats together. Mixing the seed also avoids a seat-based split.
        fold = ((seed*2654435761) & 0xffffffff) >> 29
        for hand, scores in enumerate(starts):
            stage = min(1.5, hand/(2*n))
            for p, score in enumerate(scores):
                others = scores[:p]+scores[p+1:]
                gap = min(3., max(-3., (score-max(others))/12000))
                relative = min(3., max(-3., (score-sum(scores)/n)/12000))
                ahead = sum(score > s for s in others)/(n-1)
                lead = max(0., gap)
                inputs.append((1., stage, relative, gap, lead, stage*relative, stage*gap,
                               stage*lead, ahead, stage*ahead, float(gap > 0), stage*(gap > 0)))
                keys.append((seed, hand, p))
                targets.append(reward(ranks[p], n)-center)
                folds.append(fold)
    x, y, fold = map(np.asarray, (inputs, targets, folds))
    groups = np.unique(fold)
    if len(groups) < 2:
        raise ValueError('Score baseline needs independent training games')
    predicted = np.empty_like(y)
    for k in groups:
        held = fold == k
        train = x[~held]
        beta = np.linalg.solve(train.T @ train + 5.*np.eye(x.shape[1]), train.T @ y[~held])
        predicted[held] = np.clip(x[held] @ beta, -center, 1-center)
    return dict(zip(keys, predicted)), dict(
        folds=len(groups), seat_hands=len(y), mean_rmse=float(np.mean(y*y)**.5),
        score_rmse=float(np.mean((y-predicted)**2)**.5))


def exploration_effect(row, starts, ranks, players, baseline=0.):
    """Estimate the alternate-minus-primary effect from randomized logged decisions.

    The placement objective uses the observed terminal rank. For the local points
    term the referee can settle ron for both options. Use this pair as a
    control variate independent of which action was actually drawn.
    """
    i, p = row['hand'], row['seat']
    a, prob = row['alt'], row['propensity']
    paid = row['payments']
    if (not 0 <= i < len(starts)-1 or p not in range(players) or not 0 < prob < 1
            or a not in (0,1) or len(paid) != 2 or min(paid) < 0):
        raise ValueError('Invalid exploration decision')
    rank = reward(ranks[p], players)-mean_reward(players)-baseline
    scale = 10000 if players == 3 else 8000
    gain = starts[i+1][p]-starts[i][p]
    immediate = [math.tanh(-loss/scale) for loss in paid]
    points = math.tanh(gain/scale)-immediate[a]
    # Bernoulli inverse propensity, conditional on the seat's visible history.
    effect = ((a-prob)/(prob*(1-prob))) * (RANK_SHARE*rank + .35*points)
    effect += .35*(immediate[1]-immediate[0])
    return effect


def contrasts(game, players):
    starts = game['starts']+[game['scores']]
    if len(starts) != game['hands']+1 or sorted(game['ranks']) != list(range(1,players+1)):
        raise ValueError('Incomplete exploration game')
    for row in game['records']:
        if len(row['delta']) != len(FEATURES):
            raise ValueError('Invalid exploration decision')
        effect = exploration_effect(row, starts, game['ranks'], players)
        yield row['delta'], row['margin'], row['propensity'], effect, int(len(set(row['payments'])) > 1)


def training_rows(folders, n, model_hash, *, score_baseline=False):
    seen, sources = set(), []
    examples, episodes, decisions = [], [], []
    for folder in folders:
        schedule = json.loads((folder/'schedule.json').read_bytes())
        if (not schedule['explore'] or schedule['players'] != n
                or schedule['features'] != list(FEATURES) or model_hash not in schedule['files'].values()):
            raise ValueError(f'Unexpected training source {folder}')
        stream = sha256()
        for seed in range(schedule['start'], schedule['start']+schedule['count']):
            raw = (folder/f'game-{seed}.json').read_bytes()
            stream.update(sha256(raw).digest())
            game = json.loads(raw)
            if game['seed'] != seed or seed in seen:
                raise ValueError('Wrong or repeated training game')
            seen.add(seed)
            for row in contrasts(game, n):
                examples.append((seed, *row))
            if score_baseline:
                episodes.append((seed, game['starts'], game['ranks']))
                decisions.extend(((seed, r['hand'], r['seat']), r['alt']) for r in game['records'])
        sources.append(dict(schedule=schedule, records_sha256=stream.hexdigest()))
    if not examples:
        raise ValueError('No training decisions')
    rows = [np.asarray(a) for a in zip(*examples)]
    diagnostics = {}
    if score_baseline:
        baseline, stats = rank_baselines(episodes, n)
        # A control variate, independent of the randomized choice conditional on past scores.
        # Only center the rank reward. The two immediate ron payments are already contrasted.
        prob, effect = rows[3:5]
        advantage = np.array([(a-p)*baseline[key] for (key,a),p in zip(decisions, prob, strict=True)])
        stats['raw_effect_std'] = float(effect.std())
        effect -= RANK_SHARE*advantage/(prob*(1-prob))
        stats['adjusted_effect_std'] = float(effect.std())
        diagnostics['score_baseline'] = stats
    return rows, sources, diagnostics


def update(rows, previous):
    seed, x, margin, prob, effect, distinct = rows
    if not all(np.isfinite(a).all() for a in rows):
        raise ValueError('Non-finite training data')
    # Stabilize low-frequency features. Prefer the prior in uncertain positions.
    p = (prob*(1-prob))[:, None]
    covariance = x.T @ (x*p)
    ridge = max(3., len(seed)*.001)
    correction = np.linalg.solve(covariance+ridge*np.eye(x.shape[1]), x.T @ (effect*p[:,0]))
    # A bounded step and the log-odds safeguard prevent an exploratory run from
    # overriding confident moves. The live policy never sees rewards or labels.
    w = np.clip(previous+5.*correction, -.75, .75)
    swap = np.clip(x @ w, -MAX_LOG_SHIFT, MAX_LOG_SHIFT) > margin
    return w.tolist(), dict(games=len(np.unique(seed)), decisions=len(x),
                            different_payments=int(distinct.sum()), changes=int(swap.sum()),
                            ridge=ridge, correction=correction.tolist())


def fit(folders, output, players, spec, parent, *, score_baseline=False):
    kind, bot, path = parse(spec)
    if path or kind not in ('miai', 'miaiH'):
        raise ValueError('Specify a frozen scoring preset, not a policy path')
    model_hash = digest(model_path(kind, players))
    base = np.zeros(len(FEATURES)) if not parent else np.array(read_weights(parent, players, model_hash, bot))
    rows, sources, diagnostics = training_rows(folders, players, model_hash, score_baseline=score_baseline)
    if parent:
        inherited = json.loads(parent.with_name('report.json').read_bytes())['sources']
        for source in inherited:
            schedule = source['schedule']
            start = schedule['start']
            if np.any((rows[0] >= start) & (rows[0] < start+schedule['count'])):
                raise ValueError('A parent training seed would be counted twice')
        sources = inherited + sources
    params, stats = update(rows, base)
    stats.update(diagnostics)
    policy = dict(version=1, players=players, features=list(FEATURES), weights=params,
                  base_sha256=model_hash, bot=bot)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use a new output folder')
    name = output/f'event{players}.json'
    write_json(name, policy)
    report = dict(model_sha256=digest(name), base=spec, parent_sha256=digest(parent) if parent else None,
                  sources=sources, **stats)
    write_json(output/'report.json', report)
    shutil.copyfile(ROOT/'mikiri/MODEL-LICENSE.txt', output/'MODEL-LICENSE.txt')
    (output/'NOTICE.txt').write_text(
        'Miai Mahjong by nanomena, https://riichi.miai.moe/\n'
        'Modified policy under Miai Model License 1.0. Frozen Miai actor with an additional '
        'linear preference fitted to close discard pairs from exploratory self-play, '
        'terminal placements and counterfactual ron payments. No imitation distillation.\n',
        encoding='utf8')
    print(name, json.dumps(stats))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--players', type=int, choices=(3,4), required=True)
    parser.add_argument('--base', default='miai:A')
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--score-baseline', action='store_true',
                        help='Reduce reward variance using pre-hand scores from held-out self-play folds')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fit(args.folders, args.output, args.players, args.base, args.parent, score_baseline=args.score_baseline)
