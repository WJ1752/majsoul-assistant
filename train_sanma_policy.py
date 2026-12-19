"""Distill sanma decisions with counterfactual ron penalties from the simulator."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from discard_policy import observations
from selfplay import _play, consequences
from train_policy import fit


def generate(seed):
    groups = []

    def collect(env, seat, board, advice, legal):
        candidates = [c for c in advice.candidates if c.code in legal]
        # Only the teacher sees settlement. Features are from the unmodified board.
        def utility(c):
            paid = sum(consequences(env, seat, legal[c.code], 3))
            return c.adaptive_score - .009 * paid

        chosen = max(candidates, key=utility)
        groups.append([(int(c is chosen), *x)
                       for c, x in zip(candidates, observations(board, candidates))])

    _play((3, seed, None), Counter(), collect=collect)
    split = 'train' if seed % 10 < 8 else ('valid' if seed % 10 == 8 else 'test')
    return split, groups


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=720000)
    parser.add_argument('--count', type=int, default=600)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--output', type=Path, default=Path('build-next/sanma-policy'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    counts, turns = Counter(), Counter()
    seeds = range(args.start, args.start+args.count)
    with ProcessPoolExecutor(args.workers) as pool, (args.output/'groups.jsonl').open('w') as stream:
        for split, groups in pool.map(generate, seeds):
            counts[split] += 1
            turns[split] += len(groups)
            print(json.dumps([split, groups]), file=stream)
    audit = dict(source='sanma-selfplay', start=args.start, hands=counts, decisions=turns)
    (args.output/'audit.json').write_text(json.dumps(audit))
    fit(args.output, players=3)
