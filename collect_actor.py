"""Record complete self-play matches for training the desktop 3p and 4p actors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import time

import zstandard as zstd

from arena import digest, model_path, write_json
from miai_opponent import MiaiOpponent
from screen_observation import ScreenObservation
from selfplay import CODES, T, consequences, start_half


MARGIN = 1.25
ALTERNATIVE = .30


@cache
def native(path):
    return MiaiOpponent(path)


def read_game(path):
    return json.loads(zstd.ZstdDecompressor().decompress(path.read_bytes()))


def explore(env, seat, session, o, rng, screen):
    visible = screen.read(o)
    chosen = session.act(o)
    if visible is None or not session.candidates:
        return chosen, None
    board, prompts = visible
    choices = session.candidates
    row = dict(hand=screen.hand, seat=seat, board=vars(board), buttons=sorted(prompts),
               scores=[[c['action_id'], c['logit']] for c in choices])
    if (len(choices) > 1 and chosen.action_type == T.DISCARD
            and all(c['mjai']['type'] == 'dahai' for c in choices[:2])
            and choices[0]['logit']-choices[1]['logit'] <= MARGIN):
        alt = o.select_action_from_mjai(choices[1]['mjai'])
        if alt is not None and CODES[chosen.tile] != CODES[alt.tile]:
            pick = int(rng.random() < ALTERNATIVE)
            pair = chosen, alt
            # The referee may inspect settlement *after* sampling. The policy cannot.
            row.update(alt=pick, propensity=ALTERNATIVE,
                       payments=[sum(consequences(env, seat, a, board.player_count)) for a in pair])
            chosen = pair[pick]
    return chosen, row


def play(seed, *, n, path, folder, model=None, rivals=None, check=None):
    """Only the teacher seats supply targets, even when a rival explores."""
    model = model if model is not None else native(path)
    rivals = rivals or {}
    env, observations = start_half(n, seed)
    views = [ScreenObservation(n) for _ in range(n)]
    sessions = []
    streams = [Random(seed*n+p) for p in range(n)]
    rows = []
    try:
        for seat in range(n):
            actor = rivals[seat][0] if seat in rivals else model
            sessions.append(actor.new_session(n, seat, bot='A'))
        for _ in range(12000):
            if env.done():
                break
            if check:
                check()
            actions = {}
            for p, o in observations.items():
                if p in rivals and not rivals[p][1]:
                    actions[p] = sessions[p].act(o)
                    continue
                actions[p], row = explore(env, p, sessions[p], o, streams[p], views[p])
                if row is not None and p not in rivals:
                    rows.append(row)
            observations = env.step(actions)
        if not env.done() or any(s.stats['ranked_fallbacks'] for s in sessions):
            raise ValueError(f'Invalid self-play match {seed}')
        starts = [e['scores'] for e in env.mjai_log if e['type'] == 'start_kyoku']
        game = dict(seed=seed, starts=starts, hands=len(starts), scores=env.scores(),
                    ranks=env.ranks(), records=rows)
        raw = json.dumps(game, separators=(',', ':'), ensure_ascii=False).encode()
        dest = folder/f'game-{seed}.json.zst'
        temp = dest.with_suffix('.tmp')
        temp.write_bytes(zstd.ZstdCompressor(level=2).compress(raw))
        temp.replace(dest)
        return len(starts), len(rows), sum('alt' in r for r in rows)
    finally:
        for session in sessions:
            session.close()


def run(args):
    n, folder = args.players, args.output
    path = args.model or model_path('miai', n)
    folder.mkdir(exist_ok=True, parents=True)
    schedule = dict(players=n, start=args.start, count=args.count, bot='A',
                    teacher_sha256=digest(path), margin=MARGIN, propensity=ALTERNATIVE,
                    batch_size=args.batch_size, riichienv=version('riichienv'),
                    code_sha256={k:digest(Path(k)) for k in ('collect_actor.py','screen_observation.py')})
    file = folder/'schedule.json'
    if file.exists():
        if json.loads(file.read_bytes()) != schedule:
            raise ValueError('Different data collection configuration')
    elif any(folder.iterdir()):
        raise ValueError('Choose a new dataset directory')
    else:
        write_json(file, schedule)
    work = [seed for seed in range(args.start, args.start+args.count)
            if not (folder/f'game-{seed}.json.zst').exists()]
    job = partial(play, n=n, path=path, folder=folder)
    start = time.monotonic()
    print('Remaining', len(work), 'of', args.count)

    def progress(results):
        hands = rows = trials = 0
        for i, (h, r, t) in enumerate(results, 1):
            hands += h
            rows += r
            trials += t
            if i == 1 or i == len(work) or i % 16 == 0:
                print(i, hands, rows, trials, round(time.monotonic()-start, 1), 's', flush=True)

    if args.batch_size:
        from batch_arena import cooperative, submit
        from batch_miai import BatchedMiai
        import torch
        torch.set_num_threads(1)
        size = args.batch_size
        model = BatchedMiai(path, device='cuda', capacity=size*n, batch_size=size, submit=submit)
        try:
            progress(cooperative(work, size, partial(job, model=model)))
        finally:
            model.close()
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            progress(pool.map(job, work))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--players', type=int, choices=(3,4), required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.count, args.workers) < 1 or min(args.start, args.batch_size) < 0:
        parser.error('Invalid match count, workers, start or batch size')
    run(args)
