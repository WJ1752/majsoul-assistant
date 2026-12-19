"""Check batched inference against native decisions on the same personal streams."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import time

import torch

from arena import model_path
from batch_miai import BatchedMiai
from miai_opponent import MiaiOpponent
from selfplay import start_half


def key(action):
    return (str(action.action_type), action.tile, tuple(action.consume_tiles))


def verify(n, device, count, graph, kind='miai'):
    path = model_path(kind, n)
    stats = Counter()
    worst = 0.
    # Use two slots with different histories, including riichi echoes and resets.
    start = time.monotonic()
    with (closing(MiaiOpponent(path)) as reference,
          closing(BatchedMiai(path, device=device, capacity=2, batch_size=2,
                              submit=lambda batch, row:batch.predict([row])[0], graph=graph)) as batched):
        env, observations = start_half(n, 171564)
        expected = [reference.new_session(n, p) for p in range(2)]
        actual = [batched.new_session(n, p) for p in range(2)]
        while stats['observations'] < count and not env.done():
            actions = {}
            for p, o in observations.items():
                if p >= 2:
                    actions[p] = o.legal_actions()[0]
                    continue
                choice, scores = expected[p].ranked(o)
                result, predictions = actual[p].ranked(o)
                actions[p] = choice
                stats['observations'] += 1
                stats['different'] += int(key(choice) != key(result))
                left = {key(a):v for a, v in scores}
                right = {key(a):v for a, v in predictions}
                if left.keys() != right.keys():
                    raise ValueError(f'Mismatched candidate sets at {stats}')
                error = max((abs(v-right[k]) for k, v in left.items()), default=0.)
                worst = max(worst, error)
                if error > .025:
                    raise ValueError(f'Divergence {error} at {stats}')
            observations = env.step(actions)
        if stats['different']:
            raise ValueError(f'Changed decisions {stats}')
        return dict(players=n, model=path.name, device=device, worst_probability_error=worst, **stats,
                    frames=batched.batch.frames, seconds=round(time.monotonic()-start, 3),
                    torch=torch.__version__, stats=batched.stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--count', type=int, default=40)
    parser.add_argument('--alternate', action='store_true', help='Check only the four-player H weights')
    parser.add_argument('--no-graph', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    reports = []
    for players in ([4] if args.alternate else [3, 4]):
        reports.append(verify(players, args.device, args.count, not args.no_graph,
                              'miaiH' if args.alternate else 'miai'))
        print(reports[-1], flush=True)
    if args.output:
        args.output.write_text(json.dumps(reports, indent=2))
