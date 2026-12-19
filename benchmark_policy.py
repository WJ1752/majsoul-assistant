"""Evaluate a frozen discard policy in three- or four-player half games."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from math import log, sqrt
from pathlib import Path

from selfplay import _play, half_aggression, half_seat
from discard_policy import load_policy


load = lru_cache(maxsize=3)(load_policy)


def play(n, seed, seat, policy, opponent=None):
    result = _play((n, seed, None, seat), Counter(), policy=policy, opponent=opponent)
    ranks = result['ranks']
    hands = result['hands']
    turns = result['policy_turns'] if policy else 0
    if sorted(ranks) != list(range(1, n + 1)) or hands <= 0 or (policy and not turns):
        raise ValueError((seed, ranks, hands, turns))
    return dict(seed=seed, seat=seat, aggression=half_aggression(n, seed, seat),
                initial_dealer=0, scores=result['final_scores'], ranks=ranks,
                place=ranks[seat], turns=turns, hands=hands,
                opponent_turns=result['opponent_turns'] if opponent is not None else 0,
                wins=result['duel_wins'], dealins=result['duel_dealins'])


def match(job):
    path, n, seed, paired, *extra = job
    baseline_path = extra[0] if extra else None
    opponent_path = extra[1] if len(extra) > 1 else None
    opponent = load(opponent_path, n) if opponent_path is not None else None
    seat = half_seat(n, seed)
    game = play(n, seed, seat, load(path, n), opponent)
    if paired or baseline_path is not None:
        policy = load(baseline_path, n) if baseline_path is not None else []
        baseline = play(n, seed, seat, policy, opponent)
        game['baseline'] = baseline
        game['first_diff'] = int(game['place'] == 1) - int(baseline['place'] == 1)
    return game


def wilson(successes, total):
    z = 1.959963984540054
    p = successes / total
    center = successes + z*z / 2
    margin = z * sqrt(successes * (1 - p) + z*z / 4)
    return [max(0.0, (center - margin) / (total + z*z)),
            min(1.0, (center + margin) / (total + z*z))]


def summarize(games):
    count = len(games)
    firsts = sum(g['place'] == 1 for g in games)
    hands = sum(g['hands'] for g in games)
    wins = sum(g['wins'] for g in games)
    dealins = sum(g['dealins'] for g in games)
    return dict(count=count, firsts=firsts, first_rate=firsts / count,
                first_rate_ci95=wilson(firsts, count),
                avg_place=sum(g['place'] for g in games) / count,
                hands=hands, turns=sum(g['turns'] for g in games),
                wins=wins, win_rate=wins / hands, win_rate_ci95=wilson(wins, hands),
                dealins=dealins, dealin_rate=dealins / hands,
                dealin_rate_ci95=wilson(dealins, hands))


def paired_summary(games, candidate, baseline):
    """Differences are candidate minus baseline, with one pair per seed."""
    changes = Counter(g['first_diff'] for g in games)
    count = len(games)
    diff = (changes[1] - changes[-1]) / count
    both_first = candidate['firsts'] - changes[1]
    # Two-sided Hoeffding bound for independent differences in [-1, 1].
    margin = sqrt(2 * log(2 / .05) / count)
    return dict(paired_first_gained=changes[1], paired_first_lost=changes[-1],
                paired_both_first=both_first, paired_neither_first=changes[0] - both_first,
                paired_first_rate_diff=diff,
                paired_first_rate_diff_ci95=[max(-1., diff - margin), min(1., diff + margin)],
                paired_avg_place_diff=candidate['avg_place'] - baseline['avg_place'],
                paired_dealins_diff=candidate['dealins'] - baseline['dealins'],
                paired_dealin_rate_diff=candidate['dealin_rate'] - baseline['dealin_rate'],
                paired_note='Candidate minus baseline. Each deal-in rate uses its own total hands. '
                            'The conservative Hoeffding interval assumes independent seed pairs '
                            'and does not correct for repeated model selection.')


def check_output(output, *models):
    resolved = output.resolve()
    if 'report.json' in (output.name.casefold(), resolved.name.casefold()):
        raise ValueError('--output cannot overwrite report.json')
    for model in models:
        if model is None:
            continue
        for path in (model, model.with_name('report.json')):
            if resolved == path.resolve() or (output.exists() and path.exists() and output.samefile(path)):
                raise ValueError('--output must differ from model and training report paths')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--start', type=int, default=640000)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--players', type=int, choices=(3, 4), default=4)
    parser.add_argument('--paired', action='store_true', help='Replay each seed and seat with the original policy')
    parser.add_argument('--baseline-model', type=Path,
                        help='Replay against a previous candidate instead of the original policy (implies --paired)')
    parser.add_argument('--opponent-model', type=Path, metavar='PATH',
                        help='Use the same frozen policy for all non-target seats in each game and replay')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error('--count must be positive')
    output = args.output or args.model.with_suffix('.matches.json')
    try:
        check_output(output, args.model, args.baseline_model, args.opponent_model)
    except ValueError as error:
        parser.error(str(error))
    paired = args.paired or args.baseline_model is not None
    opponents = (args.opponent_model,) if args.opponent_model is not None else ()
    jobs = ((args.model, args.players, seed, paired, args.baseline_model, *opponents)
            for seed in range(args.start, args.start + args.count))
    with ProcessPoolExecutor(args.workers) as pool:
        games = list(pool.map(match, jobs))
    report = dict(sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  players=args.players, paired=paired, opening='E1', **summarize(games))
    if args.opponent_model is not None:
        report['opponent_sha256'] = hashlib.sha256(args.opponent_model.read_bytes()).hexdigest()
    report['interval_note'] = ('Wilson intervals are descriptive. Hands within a half game '
                               'can be correlated. Simulation results may not generalize to live play.')
    if paired:
        if args.baseline_model is not None:
            report['baseline_sha256'] = hashlib.sha256(args.baseline_model.read_bytes()).hexdigest()
        report['baseline'] = summarize([g['baseline'] for g in games])
        report.update(paired_summary(games, report, report['baseline']))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(report, games=games), indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
