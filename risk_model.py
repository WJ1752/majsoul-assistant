"""Visible-only features and portable ron trees for offline experiments."""
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

FEATURES = ('danger', 'rule_points', 'riichi', 'river', 'melds', 'dealer', 'value_honor',
            'rank_from_edge', 'seen', 'red', 'dora', 'dora_near', 'indicators', 'suji',
            'wall', 'neighbor', 'own_count', 'river_count', 'recent', 'last', 'same_suit',
            'meld_suit', 'triplets', 'open_bonus', 'seen_bonus', 'total_river', 'others_ready',
            'last_central', 'safe_count', 'round')


def features(board, p, tile, red, visible, doras, danger, rule_points):
    from mahjong_engine import code_to_34
    seat = '东' if board.self_dealer else board.seat_wind
    winds = '东南西北'[:board.player_count]
    wind = (winds.index(seat) + p) % len(winds) if seat and seat in winds else -1
    round_id = '东南西北'.find(board.round_label[:1] or '?')
    honors = (31, 32, 33, 27 + wind if wind >= 0 else -1, 27 + round_id if round_id >= 0 else -1)
    # Both v1 models learned counts and recency from unclaimed discards.
    # river_history() includes calls without their original turn positions.
    rivers = [list(map(code_to_34, r)) for r in board.rivers]
    river = rivers[p]
    suit = tile // 9
    rank = tile % 9
    suji = wall = neighbor = 0
    if tile < 27:
        suji = int(rank >= 3 and tile-3 in river) + int(rank <= 5 and tile+3 in river)
        neighbor = sum(visible[tile+i] for i in (-1, 1) if 0 <= rank+i <= 8)
        wall = min(max(visible[tile+a], visible[tile+b]) for a,b in ((-2,-1),(-1,1),(1,2))
                   if rank+a >= 0 and rank+b <= 8)
    groups = board.melds[p]
    triplets = bonus = meld_suit = 0
    for group in groups:
        ids = list(map(code_to_34, group))
        if ids and len(set(ids)) == 1:
            triplets += 1
            bonus += honors.count(ids[0])
        bonus += sum(doras.count(x) for x in ids) + sum(x.startswith('0') for x in group)
        meld_suit += int(bool(ids) and ids[0] // 9 == suit)
    return (int(danger*100), int(rule_points), int(board.riichi[p]), len(river), len(groups),
            int(wind == 0), honors.count(tile), min(rank, 8-rank) if tile < 27 else 5,
            visible[tile], int(red), doras.count(tile),
            int(tile < 27 and any(d//9 == suit and abs(tile-d)==1 for d in doras)), len(doras), suji,
            wall, neighbor, sum(code_to_34(c)==tile for c in board.hand),
            sum(r.count(tile) for r in rivers), sum(tile in r[-2:] for r in rivers),
            int(bool(rivers[board.player_count-1]) and rivers[board.player_count-1][-1]==tile), sum(t//9 == suit for t in river),
            meld_suit, triplets, bonus, sum(visible[d] for d in doras), sum(map(len,rivers)),
            sum(board.riichi[1:])-int(board.riichi[p]),
            sum(t<27 and 2<=t%9<=6 for t in river[-3:]), len(set(river)), round_id)


SANMA_FEATURES = FEATURES + ('kita', 'isolated_man')


def sanma_features(board, p, tile, red, visible, doras, danger, rule_points):
    return features(board, p, tile, red, visible, doras, danger, rule_points) + (
        board.kita[p], int(tile in (0, 8)))


# A duel seat and its nested call previews share a predictor only during that decision.
offline_predictor = ContextVar('offline_ron_predictor', default=None)
EXPERIMENT_ROOT = Path(__file__).resolve().parent / 'build-next'


def experiment_path(path):
    """Keep risk training artifacts inside this checkout's build-next directory."""
    path = Path(path).resolve()
    if EXPERIMENT_ROOT not in path.parents or (path.is_file() and path.stat().st_nlink > 1):
        raise ValueError(f'Expected an unshared output under build-next: {path}')
    return path


def encode(payload):
    return json.dumps(payload, separators=(',',':'), allow_nan=False).encode('ascii')


@lru_cache(maxsize=2)
def load(path=None, *, players=4):
    if path is None:
        return None
    expected = SANMA_FEATURES if players == 3 else FEATURES
    try:
        packet = json.loads(Path(path).read_bytes())
        model = packet['model']
        if (packet['sha256'] == hashlib.sha256(encode(model)).hexdigest()
                and model['version'] == 1 and tuple(model['features']) == expected
                and model['binary'] and model['regression'] and len(model['calibration']) == 2):
            return model
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return None


def score(trees, x):
    total = 0.
    for tree in trees:
        node = tree
        while isinstance(node, list):
            node = node[2] if x[node[0]] <= node[1] else node[3]
        total += node
    return total


def predict(model, x):
    if not x[0]:
        return 0., 0
    scale, offset = model['calibration']
    probability = 1 / (1 + math.exp(-(scale*score(model['binary'], x)+offset)))
    return probability, max(1000, round(score(model['regression'], x)))

