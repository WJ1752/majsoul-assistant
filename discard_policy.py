"""Optional three- and four-player discard policy. Uses only information visible to the acting seat."""
from array import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import mahjong_engine as eng
import risk_model


def load_policy(path, players):
    path = Path(path)
    raw = path.read_bytes()
    report = json.loads(path.with_name('report.json').read_bytes())
    trained_players = 3 if report.get('source') == 'sanma-selfplay' else 4
    if trained_players != players or hashlib.sha256(raw).hexdigest() != report['model_sha256']:
        raise ValueError(f'{players} 人模型与训练报告不匹配')
    policy = json.loads(raw)
    trees = policy
    if isinstance(policy, dict):
        trees = policy['trees']
        weights = policy['weights']
        if (policy.get('version') not in (1, 2) or policy.get('players') != players
                or len(weights) != 4 or not all(math.isfinite(w) and abs(w) <= 1 for w in weights)):
            raise ValueError('顺位策略参数无效')
        if policy['version'] == 2 and (players != 4 or policy['features'] != 73
                                       or not 0 <= policy['balanced_blend'] <= .04):
            raise ValueError('牌形策略参数无效')
    if not isinstance(trees, list) or not trees or len(trees) != report['trees']:
        raise ValueError('弃牌模型格式错误')
    return policy


def observations(board, candidates):
    hand = Counter(map(eng.code_to_34, board.hand))
    visible = eng.build_visible34(board)
    dora = [eng.dora_indicator_to_dora34(c, board.player_count) for c in board.dora_indicators]
    honors = board.value_honors()
    best = min(c.shanten for c in candidates)
    outs = max(c.ukeire for c in candidates if c.shanten == best)
    scores = board.scores if len(board.scores) == board.player_count else [25000]*board.player_count
    for c in candidates:
        t = c.idx34
        near = [hand[t+i] if t < 27 and 0 <= t%9+i < 9 else 0 for i in (-3,-2,-1,1,2,3)]
        if t%9 > 4:
            near.reverse()
        yield (best, c.shanten-best, c.ukeire, c.ukeire-outs, c.two_step_score,
               int(c.furiten), c.danger, c.deal_in_points, c.est_points, c.balanced_score,
               min(t%9, 8-t%9) if t < 27 else -1, honors.count(t), hand[t], visible[t]-hand[t],
               dora.count(t)+int(eng.is_aka5(c.code)), *near, len(board.rivers[0]),
               len(board.melds[0]), sum(board.riichi[1:]), int(board.seat_wind == '东'),
               scores[0]-min(scores), max(scores)-scores[0])


def shape_observations(board, candidates):
    """Rank discards relative to the other choices available on this turn."""
    ids = list(map(eng.code_to_34, board.hand))
    fixed = board.fixed_counts()
    hand = Counter(ids)
    seen = eng.build_visible34(board)
    rivers = [set(map(eng.code_to_34, board.river_history(p))) for p in range(board.player_count)]
    doras = Counter(eng.dora_indicator_to_dora34(c, board.player_count) for c in board.dora_indicators)
    suits = [sum(hand[i]+fixed[i] for i in range(s, min(34, s+9))) for s in (0,9,18,27)]
    scores = board.scores if len(board.scores) == board.player_count else [25000]*board.player_count
    gap = scores[0]-max(scores[1:])
    opponents = range(1, board.player_count)
    threatened = [p for p in opponents if board.riichi[p]]
    pairs = sum(v >= 2 for v in hand.values())
    borders = sum(1 for t in ids if t >= 27 or t%9 in (0,8))
    dora_count = sum(doras[t] for t in ids) + sum(map(eng.is_aka5,board.hand))
    min_loss = min(c.deal_in_points for c in candidates)
    max_score = max(c.balanced_score for c in candidates)
    best_sh = min(c.shanten for c in candidates)
    best = [c for c in candidates if c.shanten == best_sh]
    best_outs = max(c.ukeire for c in best)
    max_two = max(c.two_step_score for c in best)
    best_loss = min(c.deal_in_points for c in best if c.ukeire == best_outs)
    common = (len(hand), pairs, borders, max(suits[:3]), dora_count, int(board.closed),
              sum(len(board.melds[p]) for p in opponents), max(len(board.melds[p]) for p in opponents),
              board.wall_remaining if board.wall_remaining is not None else 36,
              board.rounds_to_all_last if board.rounds_to_all_last is not None else 4,
              sum(s > scores[0] for s in scores), gap, board.honba, board.riichi_sticks,
              best_outs, max_two, min_loss, best_loss)
    for c, base in zip(candidates, observations(board, candidates)):
        t = c.idx34
        adjacent = [t+d if t<27 and 0<=t%9+d<9 else -1 for d in (-2,-1,1,2)]
        if t%9 > 4:
            adjacent.reverse()
        neighbor_seen = [seen[v]-hand[v] if v >= 0 else 4 for v in adjacent]
        shape = [hand[v] for v in adjacent]
        runs = sum(shape[j]*shape[j+1] for j in range(3))
        safe = sum(t in rivers[p] for p in opponents)
        ready_safe = sum(t in rivers[p] or t in board.post_riichi_safe[p] for p in threatened)
        red = eng.is_aka5(c.code)
        yield (*base, *common, *neighbor_seen, *(doras[v] for v in adjacent),
               runs, suits[t//9], int(red), int(t in rivers[0]), safe, ready_safe,
               int(t>=31), int(t>=27 and t<31), int(t<27 and t%9 in (0,8)),
               len(c.ukeire_tiles), c.two_step_score-max_two, c.balanced_score-max_score,
               c.deal_in_points-min_loss, c.danger == 0, c.route_shanten, c.route_ukeire,
               c.dama_points, c.riichi_points, c.est_han,
               max((r.loss for r in c.opponent_risks), default=0.))


def rerank(board, advice, trees, *, players=4):
    if board.player_count != players or board.riichi[0] or len(advice.candidates) < 2:
        return False
    blend, defense, value, late = (0.,)*4
    shape = None
    if isinstance(trees, dict):
        if trees['version'] == 2:
            shape = trees['balanced_blend']
        blend, defense, value, late = trees['weights']
        trees = trees['trees']
    pressure = advice.pressure if board.rounds_to_all_last in (0, 1) else 0.
    encode = shape_observations if shape is not None else observations
    for c, x in zip(advice.candidates, encode(board, advice.candidates)):
        risk = min(24., .018*c.deal_in_points + .12*c.danger)
        change = value * min(12., c.est_points/1000) - (defense + late*pressure)*risk
        if shape is not None:
            # Preserve the planner's live forecast, match pressure and preferences.
            prior = risk_model.score(trees, array('f', x)) + shape*c.balanced_score
            change += (14 + 6*blend)*prior - c.balanced_score
        else:
            prior = max(-3., min(3., risk_model.score(trees, x)))
            change = max(-36., min(36., change + (8 + 6*blend)*prior))
        c.adaptive_score += change
    advice.adaptive_best = max(advice.candidates, key=lambda c: c.adaptive_score)
    return True
