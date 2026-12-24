"""Tune the native tile and global readouts on complete, randomized self-play games."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
from random import Random
import shutil

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from arena import digest, model_path, ROOT, write_json
from collect_actor import read_game
from train_event import exploration_effect, rank_baselines


NOTICE = """Miai Mahjong by nanomena, https://riichi.miai.moe/
Modified 3p and 4p models based on Miai v2612. Both are distributed under
the Miai Model License 1.0. We fine-tuned the actor tile and global output
layers by distilling the teacher's legal-action logits into a student using
visible table histories. Randomized self-play supplies additional feedback
from half-game placements, hand points and counterfactual ron payments.
The original encoder and outcome weights are frozen. These derivatives are
not official releases of Miai Mahjong.
"""
HEAD = 'actor.readout.'


def prepare(play, features, cfg, model_hash):
    source = json.loads((features/'source.json').read_bytes())
    sched = json.loads((play/'schedule.json').read_bytes())
    n = sched['players']
    if (source['schedule'] != sched or sched['teacher_sha256'] != model_hash
            or cfg['riichi']['players'] != n or sched['count'] < 16):
        raise ValueError('Mismatched training data, feature cache or model')
    for k, sha in (sched['code_sha256'] | source['code_sha256']).items():
        if digest(Path(k)) != sha:
            raise ValueError(f'Changed training source {k}')
    all_seeds = range(sched['start'], sched['start']+sched['count'])
    held = set(sorted(all_seeds, key=lambda s: sha256(str(s).encode()).digest())[:len(all_seeds)//8])
    episodes, checksums = [], {}
    summary = Counter()
    data, vectors = sha256(), sha256()
    for seed in all_seeds:
        path = play/f'game-{seed}.json.zst'
        game = read_game(path)
        if (game['seed'] != seed or not game['records'] or not game['hands']
                or len(game['starts']) != game['hands'] or sorted(game['ranks']) != list(range(1,n+1))
                or any(len(scores) != n for scores in game['starts']+[game['scores']])):
            raise ValueError(f'Incomplete game {seed}')
        checksums[seed] = digest(path)
        data.update(bytes.fromhex(checksums[seed]))
        vectors.update(bytes.fromhex(digest(features/f'{seed}.npz')))
        summary.update(games=1, hands=game['hands'], records=len(game['records']))
        if seed not in held:
            episodes.append((seed, game['starts'], game['ranks']))
    baseline, diag = rank_baselines(episodes, n)
    samples = {'train': [], 'validation': []}
    counts = {split: Counter() for split in samples}
    arch = cfg['actor']
    for seed in all_seeds:
        split = 'validation' if seed in held else 'train'
        game = read_game(play/f'game-{seed}.json.zst')
        with np.load(features/f'{seed}.npz') as f:
            if str(f['sha256']) != checksums[seed]:
                raise ValueError(f'Wrong feature source for {seed}')
            labels = f['labels']
            stats = json.loads(str(f['stats']))
        idx, ids, target = labels.T
        first = np.r_[0, 1+np.flatnonzero(np.diff(idx))]
        lengths = np.diff(np.r_[first,len(idx)])
        if (len(first) != stats['decisions'] or len(set(idx)) != len(first)
                or not np.isfinite(labels).all() or min(lengths) < 2
                or not (0 <= ids.min() <= ids.max() < arch['actions'])
                or np.any(ids != ids.astype(int)) or np.any(idx != idx.astype(int))):
            raise ValueError(f'Invalid groups for {seed}')
        counts[split].update(stats)
        counts[split].update(games=1, candidates=len(idx), records=len(game['records']))
        adjusted = target.copy()
        starts = game['starts']+[game['scores']]
        for j in first:
            row = game['records'][int(idx[j])]
            if not np.array_equal(labels[j:j+2,1:], np.array(row['scores'][:2], np.float32)):
                raise ValueError('Exploration pair no longer matches teacher')
            if 'alt' not in row:
                continue
            counts[split]['sampled_second'] += row['alt']
            counts[split]['different_payments'] += int(len(set(row['payments'])) > 1)
            if split == 'train':
                prior = baseline[seed, row['hand'], row['seat']]
                effect = exploration_effect(row, starts, game['ranks'], n, prior)
                # Limit the change in pairwise log-odds. Do not use holdout rewards.
                adjusted[j+1] += .15*max(-1.5, min(1.5, effect))
        families = arch['tile_families']
        boundary = families*arch['tile_keys']
        rows = np.where(ids < boundary, ids % families, ids-boundary+families).astype(np.int64)
        samples[split].append((features/f'{seed}.npz', rows, lengths, adjusted))
    for stats in counts.values():
        eligible = stats['records']-stats['win_prompts']
        stats['decision_coverage'] = stats['decisions']/eligible
        if stats['decisions']+stats['incomplete']+stats['unpaired'] != eligible:
            raise ValueError('Inconsistent number of projected decisions')
    report = dict(source=source, records_sha256=data.hexdigest(), features_sha256=vectors.hexdigest(),
                  score_baseline=diag, matches=summary, splits=counts, validation_seeds=sorted(held))
    return samples, report


def minibatches(examples, size, device):
    for group in batched(examples, size):
        paths, rows, lengths, targets = zip(*group)
        x = []
        for path in paths:
            with np.load(path) as f:
                x.append(f['vectors'])
        lens = np.concatenate(lengths)
        def tensor(arr):
            return torch.as_tensor(arr, device=device)
        yield (tensor(np.concatenate(x)).float(), tensor(np.concatenate(rows)),
               tensor(np.arange(len(lens)).repeat(lens)), tensor(np.cumsum(lens)-lens),
               tensor(np.concatenate(targets)))


def log_probs(values, groups, count):
    maxima = values.new_full((count,), -torch.inf)
    maxima.scatter_reduce_(0, groups, values.detach(), reduce='amax')
    centered = values-maxima[groups]
    normalizer = values.new_zeros(count).scatter_add_(0, groups, centered.exp())
    return centered-normalizer.log()[groups]


def top_indices(logits, groups, count):
    best = logits.new_full((count,), -torch.inf)
    best.scatter_reduce_(0, groups, logits, reduce='amax')
    positions = torch.arange(len(logits), device=logits.device)
    tied = torch.where(logits == best[groups], positions, len(logits))
    return groups.new_full((count,), len(logits)).scatter_reduce_(0, groups, tied, reduce='amin')


def epoch(examples, w, b, args, optimizer=None):
    total = decisions = hits = changes = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, rows, groups, first, target in minibatches(examples, args.batch_size, w.device):
            count = len(first)
            # Evaluate the serialized precision, including the initial baseline.
            weight = w if optimizer else w.bfloat16().float()
            logits = (weight[rows]*x).sum(1)+b[rows]
            logp = log_probs(logits, groups, count)
            logq = log_probs(target, groups, count)
            loss = (logq.exp()*(logq-logp)).sum()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (loss/count).backward()
                torch.nn.utils.clip_grad_norm_([w,b], 1., error_if_nonfinite=True)
                optimizer.step()
            else:
                best = top_indices(logits, groups, count)
                hits += int((first == best).sum())
                old_w, old_b = args.initial
                prior = (old_w[rows]*x).sum(1)+old_b[rows]
                changes += int((best != top_indices(prior, groups, count)).sum())
            decisions += count
            total += loss.detach().item()
    result = dict(kl=total/decisions, decisions=decisions)
    if not optimizer:
        result.update(teacher_top1=hits/decisions, changed_top1=changes)
    return result


def train(args):
    n = json.loads((args.play/'schedule.json').read_bytes())['players']
    model = args.model or model_path('miai', n)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    name = out/f'actor{n}.safetensors'
    if name.exists() or (out/'manifest.json').exists():
        raise ValueError('Refusing to overwrite an actor or release')
    torch.set_num_threads(1)
    with safe_open(model, framework='pt') as f:
        cfg = json.loads(f.metadata()['mikiri'])
        state = {k:f.get_tensor(k) for k in f.keys()}
    samples, report = prepare(args.play, args.features, cfg, digest(model))
    print(n, 'players', json.dumps(report['splits']), flush=True)
    heads = [HEAD+'tile.', HEAD+'global.']
    def parameters(which):
        return torch.cat([state[h+which].float() for h in heads]).to(args.device)
    args.initial = parameters('weight'), parameters('bias')
    w, b = [torch.nn.Parameter(p.clone()) for p in args.initial]
    optimizer = torch.optim.AdamW([w,b], lr=args.lr, weight_decay=0.)
    rng = Random(2612)
    before = epoch(samples['validation'], w, b, args)
    print('Initial', before, flush=True)
    history = []
    best = float('inf')
    for i in range(1, args.epochs+1):
        rng.shuffle(samples['train'])
        fit = epoch(samples['train'], w, b, args, optimizer)
        validation = epoch(samples['validation'], w, b, args)
        row = dict(epoch=i, train=fit, validation=validation)
        history.append(row)
        print(json.dumps(row), flush=True)
        if validation['kl'] < best:
            best = validation['kl']
            chosen = i
            weights = w.detach().cpu().bfloat16().clone(), b.detach().cpu().clone()
    if not np.isfinite(best):
        raise ValueError('No finite validation result')
    changed = {}
    for which, values in zip(('weight','bias'), weights):
        start = 0
        for h in heads:
            key = h+which
            old = state[key]
            size = len(old)
            state[key] = values[start:start+size].clone()
            changed[key] = int((old != state[key]).sum())
            start += size
    if not all(changed.values()):
        raise ValueError('A native policy head was not updated')
    cfg.update(release=f'majsoul-assistant-{n}p-2612-selfplay', source_sha256=digest(model))
    tmp = name.with_suffix('.tmp.safetensors')
    save_file(state, tmp, metadata={'mikiri':json.dumps(cfg, separators=(',',':'))})
    from miai_opponent import _library
    check = _library().load_file(tmp.resolve())
    try:
        if check.info.players != n or check.info.actions != cfg['actor']['actions']:
            raise ValueError('Wrong native actor dimensions')
    finally:
        check.close()
    tmp.replace(name)
    report.update(model_sha256=digest(name), before=before, history=history, selected_epoch=chosen,
                  changed_parameters=changed, lr=args.lr, batch_size=args.batch_size, device=args.device,
                  torch=torch.__version__, trainer_sha256={k:digest(Path(k)) for k in
                  ('train_actor.py','train_event.py','train_rank.py')})
    write_json(out/f'training{n}.json', report)
    shutil.copyfile(ROOT/'mikiri/MODEL-LICENSE.txt', out/'MODEL-LICENSE.txt')
    (out/'NOTICE.txt').write_text(NOTICE, encoding='utf8')
    print('Saved', name, report['model_sha256'], chosen, changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('play', type=Path)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=4, help='Matches per step')
    parser.add_argument('--lr', type=float, default=.0001)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) <= 0 or not 0 < args.lr < .01:
        parser.error('Invalid batch size, epochs or learning rate')
    train(args)
