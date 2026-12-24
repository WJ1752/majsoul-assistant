"""Produce per-action hidden states for both desktop policies from logged self-play."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
import time

import numpy as np

from arena import digest, model_path, write_json
from collect_actor import read_game
from mahjong_engine import BoardState
from screen_events import IncompleteBoard, ScreenProjector


def last_ffn(arch):
    return f"actor.blocks.{arch['layers']-1}.post_ffn."


def frozen_digest(path, stage):
    """Only replay cached vectors when their entire producer still matches."""
    from safetensors import safe_open
    import torch
    if stage not in (1,2,3):
        raise ValueError('Unknown training stage')
    with safe_open(path, framework='pt') as model:
        cfg = json.loads(model.metadata()['mikiri'])
        arch = cfg['actor']
        # The last FFN acts independently per key. Stage 3 caches its input,
        # so the changing suffix can be re-evaluated on historical games.
        skip = ('actor.readout.',)
        if stage == 3:
            skip += (last_ffn(arch), 'actor.output_norm')
        result = sha256(json.dumps([arch, cfg['encoding']], sort_keys=True).encode())
        for name in sorted(model.keys()):
            if name.startswith('actor.') and not name.startswith(skip):
                result.update(name.encode())
                result.update(model.get_tensor(name).view(torch.uint8).numpy())
    return result.hexdigest()


def project_game(job):
    path, n, seed = job
    game = read_game(path)
    if game['seed'] != seed or not game['records']:
        raise ValueError(f'Invalid match {seed}')
    streams, picks, stats = [], [], Counter()
    views = [ScreenProjector(n) for _ in range(n)]
    active = [None]*n
    hands = [-1]*n
    try:
        for index, row in enumerate(game['records']):
            seat = row['seat']
            view = views[seat]
            if row['hand'] != hands[seat]:
                view.reset()
                hands[seat] = row['hand']
            if {'tsumo','ron'}.intersection(row['buttons']):
                stats['win_prompts'] += 1
                continue
            try:
                frames, reset = view.project(BoardState(**row['board']), set(row['buttons']))
            except IncompleteBoard:
                view.reset()
                stats['incomplete'] += 1
                continue
            if reset:
                active[seat] = len(streams)
                streams.append([])
                picks.append([])
            stream = active[seat]
            streams[stream].extend(f.cells for f in frames)
            # Teacher probabilities and the exploration record are targets only.
            # Never use the teacher's mask, rank or moves in the screen encoder.
            legal = frames[-1].mask
            options = [(i, score) for i, score in row['scores'] if legal[i]]
            if len(options) < 2 or options[:2] != [tuple(v) for v in row['scores'][:2]]:
                stats['unpaired'] += 1
                continue
            picks[stream].extend((len(streams[stream])-1, index, i, z) for i,z in options)
            stats['decisions'] += 1
            stats['explored'] += int('alt' in row)
        for view in views:
            stats.update(view.stats)
    finally:
        for view in views:
            view.close()
    blocks = [(np.stack(s), np.asarray(p, np.float32)) for s,p in zip(streams,picks) if p]
    return seed, sorted(blocks, key=lambda v:len(v[0])), stats, digest(path)


def encode_game(encoder, blocks, batch, *, stage=1):
    import torch
    labels, vectors = [], []
    a = encoder.a
    for items in batched(blocks, batch):
        length = max(len(seq) for seq,_ in items)
        cells = np.full((len(items), length, a.keys, a.slots), -1, dtype=np.int16)
        indices = []
        for k, (seq, options) in enumerate(items):
            cells[k,:len(seq)] = seq
            ids = options[:,2].astype(np.int64)
            rows = np.where(ids < a.tile_keys*a.tile_families, ids//a.tile_families, a.keys-1)
            indices.append(np.stack((np.full(len(rows),k), options[:,0].astype(np.int64), rows)))
            labels.append(options[:,1:])
        y = encoder.encode(cells, before_last_ffn=stage == 3)
        ix = torch.as_tensor(np.concatenate(indices, axis=1), device=encoder.device)
        vectors.append(y[ix[0], ix[1], ix[2]].half().cpu().numpy())
    x = np.concatenate(vectors)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite actor features')
    return np.concatenate(labels), x


def extract(args):
    source = args.play/'schedule.json'
    schedule = json.loads(source.read_bytes())
    n = schedule['players']
    path = args.model or model_path('miai', n)
    if digest(path) != schedule['teacher_sha256']:
        raise ValueError('Expected the frozen self-play teacher')
    args.output.mkdir(parents=True, exist_ok=True)
    meta = args.output/'source.json'
    sources = ('screen_events.py','actor_examples.py','batch_miai.py','tile_codes.py')
    stage = getattr(args, 'stage', 1)
    identity = dict(schedule=schedule, code_sha256={k: digest(Path(k)) for k in sources},
                    stage=stage, frozen_sha256=frozen_digest(path, stage))
    if meta.exists():
        if json.loads(meta.read_bytes()) != identity:
            raise ValueError('Changed projection or schedule')
    elif any(args.output.iterdir()):
        raise ValueError('Choose a new features directory')
    else:
        write_json(meta, identity)
    work, done = [], 0
    for seed in range(schedule['start'], schedule['start']+schedule['count']):
        record = args.play/f'game-{seed}.json.zst'
        if not record.is_file():
            if getattr(args, 'partial', False):
                continue
            raise ValueError(f'Missing self-play game {seed}')
        if (args.output/f'{seed}.npz').is_file():
            done += 1
        else:
            work.append((record, n, seed))
    progress = getattr(args, 'progress', None)
    if progress:
        progress(done, schedule['count'])
    if not work:
        return
    from batch_miai import SequenceEncoder
    import torch
    torch.set_num_threads(getattr(args, 'threads', 1))
    encoder = SequenceEncoder(path, args.device, 1)
    start = time.monotonic()
    print('Remaining', len(work), flush=True)
    total = Counter()
    with (ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext()) as pool:
        project = pool.map if pool else map
        for chunk in batched(work, args.workers*3):
            for seed, blocks, stats, checksum in project(project_game, chunk):
                labels, vectors = encode_game(encoder, blocks, args.batch_size, stage=stage)
                out = args.output/f'{seed}.npz'
                tmp = out.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez(f, labels=labels, vectors=vectors, sha256=checksum, stats=json.dumps(stats))
                tmp.replace(out)
                total.update(stats)
                total['games'] += 1
                if progress:
                    progress(done+total['games'], schedule['count'])
                if total['games'] == 1 or total['games'] % 16 == 0:
                    print(total['games'], total['decisions'], round(time.monotonic()-start, 1), 's', flush=True)
    print(json.dumps(total))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('play', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=3)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--stage', type=int, choices=(1,2,3), default=1)
    parser.add_argument('--partial', action='store_true', help='Prepare only completed matches')
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.threads) < 1:
        parser.error('Expected positive workers, threads and batch size')
    extract(args)
