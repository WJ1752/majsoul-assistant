"""Train the native policy heads or the final FFN and heads on randomized self-play."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import batched
import json
from math import ceil
from pathlib import Path
from random import Random
import shutil

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from actor_examples import frozen_digest, last_ffn
from arena import digest, model_path, ROOT, write_json
from batch_miai import residual_ffn
from collect_actor import read_game
from train_event import exploration_effect, rank_baselines


NOTICE = """Miai Mahjong by nanomena, https://riichi.miai.moe/
Modified 3p and 4p models based on Miai v2612. Both are distributed under
the Miai Model License 1.0. We fine-tuned the actor tile and global output
layers by distilling the teacher's legal-action logits into a student using
visible table histories. Randomized self-play supplies additional feedback
from half-game placements, hand points and counterfactual ron payments.
Training stages 1 and 2 update the readouts. Stage 3 additionally tunes the
last encoder feed-forward block with a policy gradient on randomized discard
pairs. All stages preserve the outcome weights. These derivatives are not
official releases of Miai Mahjong.
"""
HEAD = 'actor.readout.'
REWARD_SCALE = .15
MAX_EFFECT = 1.5


def game_seeds(schedule):
    return range(schedule['start'], schedule['start']+schedule['count'])


def prepare(play, features, cfg, model_hash, *, stage, frozen):
    source = json.loads((features/'source.json').read_bytes())
    sched = json.loads((play/'schedule.json').read_bytes())
    n = sched['players']
    if (source['schedule'] != sched or (model_hash is not None and sched['teacher_sha256'] != model_hash)
            or source.get('stage') != stage or source.get('frozen_sha256') != frozen
            or cfg['riichi']['players'] != n or sched['count'] < 16):
        raise ValueError('Mismatched training data, feature cache or model')
    for k, sha in (sched['code_sha256'] | source['code_sha256']).items():
        if digest(Path(k)) != sha:
            raise ValueError(f'Changed training source {k}')
    all_seeds = game_seeds(sched)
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
        if labels.ndim != 2 or not len(labels) or labels.shape[1] != 3:
            raise ValueError(f'Invalid labels for {seed}')
        idx, ids, target = labels.T
        first = np.r_[0, 1+np.flatnonzero(np.diff(idx))]
        lengths = np.diff(np.r_[first,len(idx)])
        if (len(first) != stats['decisions'] or len(set(idx)) != len(first)
                or not np.isfinite(labels).all() or min(lengths) < 2
                or not (0 <= ids.min() <= ids.max() < arch['actions'])
                or not (0 <= idx.min() <= idx.max() < len(game['records']))
                or np.any(ids != ids.astype(int)) or np.any(idx != idx.astype(int))):
            raise ValueError(f'Invalid groups for {seed}')
        counts[split].update(stats)
        counts[split].update(games=1, candidates=len(idx), records=len(game['records']))
        adjusted = target.copy()
        effects = np.zeros(len(first), np.float32)
        starts = game['starts']+[game['scores']]
        for k, j in enumerate(first):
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
                if not np.isfinite(effect):
                    raise ValueError('Invalid exploration effect')
                bounded = max(-MAX_EFFECT, min(MAX_EFFECT, effect))
                if stage == 3:
                    effects[k] = bounded
                else:
                    # Limit the change in pairwise log-odds. Never use holdout rewards.
                    adjusted[j+1] += REWARD_SCALE*bounded
        families = arch['tile_families']
        boundary = families*arch['tile_keys']
        rows = np.where(ids < boundary, ids % families, ids-boundary+families).astype(np.int64)
        samples[split].append((features/f'{seed}.npz', rows, lengths, adjusted, effects))
    for stats in counts.values():
        eligible = stats['records']-stats['win_prompts']
        stats['decision_coverage'] = stats['decisions']/eligible
        if stats['decisions']+stats['incomplete']+stats['unpaired'] != eligible:
            raise ValueError('Inconsistent number of projected decisions')
    report = dict(source=source, records_sha256=data.hexdigest(), features_sha256=vectors.hexdigest(),
                  score_baseline=diag, matches=summary, splits=counts, validation_seeds=sorted(held))
    return samples, report


def training_samples(args, cfg, model, stage):
    replay = getattr(args, 'replay', None) or []
    if stage == 1 and replay:
        raise ValueError('Replay requires stage 2 or 3')
    frozen = frozen_digest(model, stage)
    samples, report = prepare(args.play, args.features, cfg, digest(model), stage=stage, frozen=frozen)
    report.update(stage=stage, replay=[])
    seen = set(game_seeds(report['source']['schedule']))
    for play, features in replay:
        # An older teacher may have a different readout or trainable suffix.
        # Validate the frozen prefix, projection and held-out split independently.
        history, record = prepare(play, features, cfg, None, stage=stage, frozen=frozen)
        seeds = game_seeds(record['source']['schedule'])
        if not seen.isdisjoint(seeds):
            raise ValueError('Repeated training or validation seeds in replay')
        seen.update(seeds)
        samples['train'].extend(history['train'])
        report['replay'].append(record)
    if stage == 3 and not report['splits']['train']['explored']:
        raise ValueError('Policy gradient requires randomized training decisions')
    return samples, report


def minibatches(examples, size, device):
    for group in batched(examples, size):
        paths, rows, lengths, targets, effects = zip(*group)
        x = []
        for path, indices in zip(paths, rows):
            with np.load(path) as f:
                vectors = f['vectors']
            if vectors.ndim != 2 or len(vectors) != len(indices) or not np.isfinite(vectors).all():
                raise ValueError(f'Invalid feature vectors in {path}')
            x.append(vectors)
        lens = np.concatenate(lengths)
        def tensor(arr):
            return torch.as_tensor(arr, device=device)
        yield (tensor(np.concatenate(x)).float(), tensor(np.concatenate(rows)),
               tensor(np.arange(len(lens)).repeat(lens)), tensor(np.cumsum(lens)-lens),
               tensor(np.concatenate(targets)), tensor(np.concatenate(effects)))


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


class PolicySuffix(torch.nn.Module):
    """The only parameters that can change in a local generation."""
    def __init__(self, state, arch, stage):
        super().__init__()
        self.heads = [HEAD+'tile.', HEAD+'global.']
        self.n_tile = len(state[self.heads[0]+'weight'])
        for key in ('weight','bias'):
            value = torch.cat([state[h+key].float() for h in self.heads])
            self.register_parameter(key, torch.nn.Parameter(value))
        self.advanced = stage == 3
        if self.advanced:
            self.prefix = last_ffn(arch)
            self.eps = arch['rms_eps']
            self.register_buffer('norm', state['actor.output_norm'].float())
            for name in ('up','down'):
                value = state[self.prefix+name+'.weight'].float()
                self.register_parameter(name, torch.nn.Parameter(value))

    def forward(self, x, rows):
        # Model matrices are stored as BF16. Evaluate the values that will ship.
        def matrix(w):
            return w if self.training else w.bfloat16().float()
        if self.advanced:
            x = residual_ffn(x, matrix(self.up), matrix(self.down), self.eps)
            x = torch.nn.functional.rms_norm(x, (x.size(-1),), self.norm, self.eps)
        return (matrix(self.weight)[rows]*x).sum(1)+self.bias[rows]

    def serialized(self):
        changes = {}
        for name in ('weight','bias'):
            pair = getattr(self, name).detach().cpu()
            if name == 'weight':
                pair = pair.bfloat16()
            for head, part in zip(self.heads, (pair[:self.n_tile],pair[self.n_tile:])):
                changes[head+name] = part.clone()
        if self.advanced:
            for name in ('up','down'):
                changes[self.prefix+name+'.weight'] = getattr(self, name).detach().cpu().bfloat16()
        return changes


def policy_gain(logits, first, effects):
    """Expected reward contrast of the two actions with known sampling probabilities.

    exploration_effect already applies the inverse propensity and a rank baseline.
    Differentiate the alternative's probability only within that sampled pair.
    Other legal actions remain anchored by the full teacher KL.
    """
    return (effects * (logits[first+1]-logits[first]).sigmoid()).sum()


def epoch(examples, policy, initial, args, tick, optimizer=None):
    total = decisions = hits = changes = gain = 0
    policy.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for x, rows, groups, first, target, effects in minibatches(examples, args.batch_size, args.device):
            count = len(first)
            logits = policy(x, rows)
            logp = log_probs(logits, groups, count)
            logq = log_probs(target, groups, count)
            loss = (logq.exp()*(logq-logp)).sum()
            total += loss.detach().item()
            if optimizer is not None:
                if policy.advanced:
                    value = policy_gain(logits, first, effects)
                    gain += value.detach().item()
                    loss = loss-REWARD_SCALE*value
                optimizer.zero_grad(set_to_none=True)
                (loss/count).backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            else:
                best = top_indices(logits, groups, count)
                hits += int((first == best).sum())
                prior = initial(x, rows)
                changes += int((best != top_indices(prior, groups, count)).sum())
            decisions += count
            tick()
    result = dict(kl=total/decisions, decisions=decisions)
    if not optimizer:
        result.update(teacher_top1=hits/decisions, changed_top1=changes)
    elif policy.advanced:
        result.update(policy_gain=gain/decisions)
    return result


def train(args):
    stage = getattr(args, 'stage', 1)
    threads = getattr(args, 'threads', 1)
    if min(args.batch_size, args.epochs, threads) <= 0 or not 0 < args.lr < .01:
        raise ValueError('Invalid batch size, epochs, threads or learning rate')
    n = json.loads((args.play/'schedule.json').read_bytes())['players']
    model = args.model or model_path('miai', n)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    name = out/f'actor{n}.safetensors'
    if name.exists() or (out/'manifest.json').exists() or (out/f'training{n}.json').exists():
        raise ValueError('Refusing to overwrite an actor or release')
    torch.set_num_threads(threads)
    with safe_open(model, framework='pt') as f:
        cfg = json.loads(f.metadata()['mikiri'])
        state = {k:f.get_tensor(k) for k in f.keys()}
    samples, report = training_samples(args, cfg, model, stage)
    print(n, 'players', json.dumps(report['splits']), flush=True)
    policy = PolicySuffix(state, cfg['actor'], stage).to(args.device)
    initial = deepcopy(policy).eval().requires_grad_(False)
    groups = [dict(params=[policy.weight,policy.bias])]
    report.update(objective='distillation', reward_scale=REWARD_SCALE, max_effect=MAX_EFFECT)
    if policy.advanced:
        report.update(objective='pair_policy_gradient_with_kl', encoder_lr=args.lr*.1)
        groups.append(dict(params=[policy.up,policy.down], lr=report['encoder_lr']))
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.)
    progress = getattr(args, 'progress', None)
    done = 0
    total = sum(ceil(len(s)/args.batch_size) for s in samples.values())*args.epochs
    total += ceil(len(samples['validation'])/args.batch_size)
    def tick():
        nonlocal done
        done += 1
        if progress:
            progress(done, total)
    if progress:
        progress(0, total)
    rng = Random(2612)
    checkpoint = getattr(args, 'checkpoint', None)
    identity = (digest(model), stage, args.lr, args.batch_size, args.epochs,
                [(r['records_sha256'], r['features_sha256']) for r in [report, *report['replay']]])
    if checkpoint and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['identity'] != identity:
            raise ValueError('Training checkpoint does not match the model or samples')
        policy.load_state_dict(saved['policy'])
        optimizer.load_state_dict(saved['optimizer'])
        before, history = saved['before'], saved['history']
        chosen, weights = saved['chosen'], saved['weights']
        best = history[chosen-1]['validation']['kl']
        done = saved['done']
        # Recreate the exact minibatch order without serializing sample paths.
        for _ in history:
            rng.shuffle(samples['train'])
        if progress:
            progress(done, total)
    else:
        before = epoch(samples['validation'], policy, initial, args, tick)
        print('Initial', before, flush=True)
        history = []
        best = float('inf')
    for i in range(len(history)+1, args.epochs+1):
        rng.shuffle(samples['train'])
        fit = epoch(samples['train'], policy, initial, args, tick, optimizer)
        validation = epoch(samples['validation'], policy, initial, args, tick)
        row = dict(epoch=i, train=fit, validation=validation)
        history.append(row)
        print(json.dumps(row), flush=True)
        if not np.isfinite(validation['kl']):
            raise ValueError('Non-finite validation result')
        if validation['kl'] < best:
            best = validation['kl']
            chosen = i
            weights = policy.serialized()
        if checkpoint:
            temp = checkpoint.with_suffix('.tmp')
            torch.save(dict(identity=identity, policy=policy.state_dict(), optimizer=optimizer.state_dict(),
                            before=before, history=history, chosen=chosen, weights=weights, done=done), temp)
            temp.replace(checkpoint)
    if not np.isfinite(best):
        raise ValueError('No finite validation result')
    changed = {key:int((state[key] != value).sum()) for key,value in weights.items()}
    if not all(changed.values()):
        raise ValueError('A trainable matrix or bias was not updated')
    state.update(weights)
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
                  threads=threads,
                  torch=torch.__version__, trainer_sha256={k:digest(Path(k)) for k in
                  ('train_actor.py','train_event.py','train_rank.py')})
    write_json(out/f'training{n}.json', report)
    shutil.copyfile(ROOT/'mikiri/MODEL-LICENSE.txt', out/'MODEL-LICENSE.txt')
    (out/'NOTICE.txt').write_text(NOTICE, encoding='utf8')
    print('Saved', name, report['model_sha256'], chosen, changed)
    return report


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
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--stage', type=int, choices=(1,2,3), default=1)
    parser.add_argument('--replay', nargs=2, type=Path, action='append', metavar=('PLAY','FEATURES'))
    args = parser.parse_args()
    train(args)
