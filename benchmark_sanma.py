"""Reproducible early sanma tenpai comparisons. This does not simulate match outcomes."""
import argparse
import random

from autoplay import counts
from mahjong_engine import BoardState, calc_shanten, code_to_34, idx34_to_code, is_agari, recommend_discards


def early_boards(seed, samples):
    rng = random.Random(seed)
    wall = [idx34_to_code(t) for t in range(34) if not 1 <= t <= 7 for _ in range(4)]
    while samples > 0:
        hand = []
        for _ in range(3):
            if rng.random() < .72:
                suit, first = rng.choice('ps'), rng.randint(1, 7)
                hand.extend(f'{n}{suit}' for n in range(first, first + 3))
            else:
                hand.extend([rng.choice(wall)] * 3)
        hand.extend([rng.choice(wall)] * 2)
        suit, first = rng.choice('ps'), rng.randint(1, 8)
        hand.extend([f'{first}{suit}', f'{first + 1}{suit}', rng.choice(wall)])
        held = counts(hand)
        if max(held) > 4 or is_agari(held):
            continue
        pool = wall.copy()
        for tile in hand:
            pool.remove(tile)
        rng.shuffle(pool)
        if calc_shanten(held) == 0:
            samples -= 1
            yield BoardState(hand, player_count=3, dora_indicators=pool[12:13],
                             rivers=[pool[i:i + 4] for i in (0, 4, 8)] + [[]])


def measure(boards, recommend=recommend_discards):
    totals = dict(hands=0, left_tenpai=0, furiten=0, dead_waits=0, live_non_furiten=0, below_max=0)
    for board in boards:
        result = recommend(board)
        chosen = result.balanced_best
        totals['hands'] += 1
        totals['left_tenpai'] += int(chosen.shanten > 0)
        totals['dead_waits'] += int(chosen.shanten == 0 and not chosen.ukeire)
        own_river = set(map(code_to_34, board.rivers[0]))
        live = {}
        for option in result.candidates:
            if option.shanten != 0:
                continue
            # Check furiten independently so the two versions use the same definition.
            rest = counts(board.hand)
            rest[option.idx34] -= 1
            for tile in own_river | {option.idx34}:
                if rest[tile] == 4:
                    continue
                rest[tile] += 1
                win = is_agari(rest)
                rest[tile] -= 1
                if win:
                    totals['furiten'] += int(option == chosen)
                    break
            else:
                live[option.code] = option.ukeire
        selected = live.get(chosen.code, 0)
        totals['live_non_furiten'] += selected
        totals['below_max'] += int(selected < max(live.values(), default=0))
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=192011)
    parser.add_argument('--samples', type=int, default=500)
    args = parser.parse_args()
    print(measure(early_boards(args.seed, args.samples)))
