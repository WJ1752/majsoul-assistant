"""Wall-limited self-draw search and local preference learning."""
from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import dataclass
import math
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from random import Random
from functools import lru_cache
from time import monotonic

from mahjong_engine import calc_shanten, code_to_34, is_agari, recommend_discards, winning_tiles
from hand_rules import Rules


@dataclass(frozen=True)
class Match:
    scores: tuple[int, ...] = ()  # self first
    remaining: int = -1  # rounds to All Last, 0 means at All Last, -1 means unknown
    dealer: bool | None = None

    def pressure(self, players):
        dealer_text = '庄家' if self.dealer is True else '闲家' if self.dealer is False else '庄家未识别'
        horizon = f'距All Last {self.remaining}局' if self.remaining >= 0 else '距All Last未知'
        if len(self.scores) != players:
            return 0., f'{dealer_text} · 点数未识别 · {horizon}'
        lead = self.scores[0] - max(self.scores[1:])
        rank = 1 + sum(x > self.scores[0] for x in self.scores[1:])
        denominator = math.sqrt(max(1, self.remaining)) if self.remaining >= 0 else 1.7
        urgency = min(1., abs(lead) / 8000) / denominator
        if self.remaining == 0:
            urgency *= 1.25
        # Near the end, protect a narrow lead over the next seat or chase a
        # reachable promotion. Equal scores do not assume a tie breaker.
        if self.remaining in (0, 1) and rank > 1:
            above = min(x - self.scores[0] for x in self.scores if x > self.scores[0])
            below = min((self.scores[0] - x for x in self.scores if x < self.scores[0]), default=math.inf)
            defend = max(0., 1 - below / 8000)
            chase = max(0., 1 - above / 8000)
            urgency = .4 * urgency + .8 * (chase - defend)
        position = ('并列' if self.scores.count(self.scores[0]) > 1 else '') + f'第{rank}位'
        return (urgency if lead >= 0 else -urgency), f'{dealer_text} · {position} · 与最高分对手差{lead:+,} · {horizon}'

    def with_board_context(self, board):
        """Merge optional recognition fields without discarding known context.

        A screenshot often exposes only one of score, dealer or round count.
        Unknown fields therefore keep the last supplied value, while an
        explicitly recognised false dealer value is still applied.
        """
        scores = tuple(getattr(board, 'scores', ()) or ()) or self.scores
        remaining = getattr(board, 'rounds_to_all_last', None)
        if remaining is None:
            remaining = self.remaining
        dealer = getattr(board, 'self_dealer', None)
        if dealer is None:
            dealer = self.dealer
        return Match(scores, remaining, dealer)


FEATURES = ('low_shanten', 'ukeire', 'safety', 'points', 'forecast', 'avoid_furiten')
MAX_AGGRESSION = 10


def checked_aggression(value):
    if type(value) is not int or not -MAX_AGGRESSION <= value <= MAX_AGGRESSION:
        raise ValueError('攻守偏好必须是 -10 到 10 之间的整数')
    return value


class Preferences:
    """Store the manual play style independently of external feedback history."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else Path.home() / '.majsoul-advisor' / 'preferences.json'
        self.weights = (0.0,) * len(FEATURES)
        self.aggression = 0
        self.history = [dict(zip(FEATURES, self.weights))]
        self.error = ''
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict) or data.get('schema') != 'advisor.preferences.v1':
                raise ValueError('偏好文件格式无效')
            weights = data.get('weights', {})
            if not isinstance(weights, dict):
                raise ValueError('偏好权重格式无效')
            values = []
            for key in FEATURES:
                value = weights.get(key, 0.0)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError('偏好权重格式无效')
                values.append(float(value))
            self.aggression = checked_aggression(data.get('aggression', 0))
            self.weights = tuple(values)
            history = data.get('history')
            self.history = history if isinstance(history, list) and history else [dict(zip(FEATURES, self.weights))]
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            # Do not overwrite a broken file. An update will surface the error
            # and leave the original bytes untouched.
            self.error = str(exc)

    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {'schema': 'advisor.preferences.v1',
                'aggression': self.aggression,
                'weights': dict(zip(FEATURES, self.weights)),
                'history': self.history}
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
        f = NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, delete=False)
        temp = Path(f.name)
        try:
            with f:
                f.write(payload)
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)

    def set_aggression(self, value):
        if self.error:
            raise ValueError(self.error)
        previous = self.aggression
        self.aggression = checked_aggression(value)
        try:
            self._write()
        except (OSError, TypeError, ValueError):
            self.aggression = previous
            raise

    def update(self, feedback):
        if self.error:
            raise ValueError(self.error)
        if not isinstance(feedback, dict) or feedback.get('schema') != 'advisor.feedback.v1':
            raise ValueError('反馈文件格式无效')
        delta = feedback.get('delta')
        if not isinstance(delta, dict) or any(key not in FEATURES for key in delta):
            raise ValueError('反馈字段无效')
        updated = list(self.weights)
        for key, value in delta.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not -1 <= value <= 1:
                raise ValueError('反馈数值必须在 -1 到 1 之间')
            index = FEATURES.index(key)
            updated[index] += float(value)
            if not -6 <= updated[index] <= 6:
                raise ValueError('累计权重超出范围')
        previous = self.weights
        self.weights = tuple(updated)
        self.history.append(dict(zip(FEATURES, self.weights)))
        try:
            self._write()
        except Exception:
            self.weights = previous
            self.history.pop()
            raise

    def undo(self):
        if len(self.history) <= 1:
            return
        self.history.pop()
        state = self.history[-1]
        self.weights = tuple(float(state.get(key, 0.0)) for key in FEATURES)
        self.error = ''
        self._write()


def features(c):
    return (-min(c.shanten, 5) / 5, min(1., c.ukeire / 20), -min(1., c.danger / 100),
            min(1., c.est_points / 12000), c.forecast, -float(c.furiten))


def forecast(board, advice, deadline, samples=32):
    """Common draws without replacement. Commit only complete candidate sets."""
    advice.forecast_depth = advice.forecast_samples = 0
    for c in advice.candidates:
        c.forecast = 0.
        c.tenpai_samples = c.complete_samples = c.completion_turns = 0
    if deadline < 0:
        return 0
    pool = [t for t, n in enumerate(advice.visible34) if board.player_count != 3 or not 1 <= t <= 7
            for _ in range(4 - n)]
    players = board.player_count
    # After our discard every complete orbit gives us one more normal draw.
    # Missing wall counter: use the public turn count as an upper estimate.
    wall = board.wall_remaining
    if wall is None:
        wall = (55 if players == 3 else 70) - 1 - sum(map(len, board.rivers)) - sum(board.kita)
    depth = min(len(pool), wall // players)
    if depth < 1 or not advice.candidates:
        return 0
    rng = Random(bytes(advice.visible34))
    fixed = len(board.melds[0])
    committed = tuple(board.fixed_counts())
    rules = Rules.from_board(board)
    closed = board.closed
    initial = [0] * 34
    for tile in board.hand:
        initial[code_to_34(tile)] += 1

    @lru_cache(maxsize=50000)
    def shanten(state):
        return calc_shanten(state, fixed, committed, players)

    @lru_cache(maxsize=4096)
    def waits(state):
        return sum(1 << t for t in winning_tiles(list(state), fixed, players, committed)
                   if advice.visible34[t] < 4 and (closed or rules.score(state, t).points))

    @lru_cache(maxsize=30000)
    def step(state, draw, before, last, exhausted):
        a = list(state)
        a[draw] += 1
        if (before == 0 and is_agari(a, fixed) and
                (closed or rules.score(state, draw, last=last).points)):
            return state, -1
        # Try isolated tiles first. A single draw can improve shanten by at
        # most one, so the first such improvement wins all remaining ties.
        options = []
        for i, count in enumerate(a):
            if not count:
                continue
            links = (count-1) * 3
            if i < 27:
                n = i % 9
                links += (a[i-1]*2 if n else 0) + (a[i+1]*2 if n < 8 else 0)
                links += (a[i-2] if n > 1 else 0) + (a[i+2] if n < 7 else 0)
            options.append((links, i))
        best = before + 2
        for _, i in sorted(options):
            a[i] -= 1
            next_state = tuple(a)
            a[i] += 1
            distance = before if i == draw else shanten(next_state)
            rank = distance + int(distance == 0 and not (waits(next_state) & ~exhausted))
            if rank < best:
                best, after, after_sh = rank, next_state, distance
                if best == max(0, before-1):
                    break
        return after, after_sh

    starts = {}
    for c in advice.candidates:
        initial[c.idx34] -= 1
        starts[c.idx34] = tuple(initial), c.shanten
        initial[c.idx34] += 1
    totals = {i: [0., 0, 0, 0] for i in starts}
    completed = 0
    timed = math.isfinite(deadline)
    # Discount future turns by a public-information estimate of the chance
    # that another hand ends the round first. Never count it as our win.
    survival = 1.
    for p in range(1, players):
        readiness = 1. if board.riichi[p] else min(.85, .16 * len(board.melds[p]) + len(board.rivers[p]) / 36)
        survival *= 1. - readiness * min(.2, 6 / max(len(pool), 1))
    discounts = [.96 ** i * survival ** (i+1) for i in range(depth)]
    while timed or completed < samples:
        if timed and monotonic() >= deadline:
            break
        draws = rng.sample(pool, depth)
        # Draws remain visible even if discarded. All candidates share the
        # same exhausted tile types on each turn of this sample.
        seen = list(advice.visible34)
        exhausted = 0
        exhausted_by_turn = []
        for draw in draws:
            seen[draw] += 1
            if seen[draw] == 4:
                exhausted |= 1 << draw
            exhausted_by_turn.append(exhausted)
        batch = {}
        for i, (state, sh) in starts.items():
            for turn, draw in enumerate(draws):
                if timed and monotonic() >= deadline:
                    break
                state, sh = step(state, draw, sh, board.wall_remaining == (turn + 1) * players,
                                 exhausted_by_turn[turn])
                if sh < 0:
                    batch[i] = discounts[turn], sh, turn + 1
                    break
            else:
                if sh == 0 and not (waits(state) & ~exhausted):
                    sh = 1
                batch[i] = .6 * discounts[-1] / (1 + sh), sh, 0
            if i not in batch:
                break
        if len(batch) != len(starts) or (timed and monotonic() >= deadline):
            break
        for i, (score, sh, turns) in batch.items():
            result = totals[i]
            result[0] += score
            result[1] += sh <= 0
            result[2] += sh < 0
            result[3] += turns
        completed += 1
    waits.cache_clear()
    step.cache_clear()
    shanten.cache_clear()
    if completed:
        advice.forecast_depth = depth
        advice.forecast_samples = completed
        for c in advice.candidates:
            score, c.tenpai_samples, c.complete_samples, c.completion_turns = totals[c.idx34]
            c.forecast = round(score / completed, 4)
    return completed


class Planner:
    def __init__(self, match=Match(), weights=(0.,)*6, aggression=0, *, policies=None):
        self.policies = policies if policies is not None else {}
        self.weights = weights
        self.aggression = checked_aggression(aggression)
        self.reset_round()
        self.match = match

    def reset_round(self):
        """Clear observations for a new hand, including a dealer repeat."""
        self.match = Match()
        self.policy_applied = False
        self.threat = 0.
        self.last = None
        self.round_label = ''
        self.players = None
        self.riichi_start = {}
        self.last_discard_seat = None
        self.last_hand = ()
        self.seat_wind = ''

    def observe(self, board):
        if ((self.players and self.players != board.player_count) or
                (board.round_label and self.round_label and self.round_label != board.round_label)):
            self.reset_round()
        self.seat_wind = board.seat_wind or self.seat_wind
        self.players = board.player_count
        self.round_label = board.round_label or self.round_label
        self.match = self.match.with_board_context(board)
        # Only visible river ends have a known order. Called tiles remain in
        # the history for safety, where counts distinguish repeated discards.
        rivers = tuple(map(tuple, board.rivers))
        history = None
        if any(board.riichi[1:]):
            history = Counter((p, c) for p in range(board.player_count) for c in board.river_history(p))
        signature = (rivers, tuple(board.riichi), tuple(map(len, board.melds)), history)
        continuous = self.last and all(new[:len(old)] == old for old, new in zip(self.last[0], rivers))
        hand = tuple(board.hand)
        if not continuous or self.last_hand != hand or self.last[2] != signature[2]:
            self.last_discard_seat = None
        elif rivers != self.last[0]:
            added = [i for i, (old, new) in enumerate(zip(self.last[0], rivers))
                     for _ in new[len(old):]]
            self.last_discard_seat = added[0] if len(added) == 1 and added[0] else None
        self.last_hand = hand
        board.post_riichi_safe = [[], [], [], []]
        # A river may shrink after a call. Missing discards without a
        # corresponding history entry still invalidate the safety evidence.
        history_continuous = (self.last and self.last[3] is not None and history is not None
                              and self.last[3] <= history and (continuous or any(board.called_discards)))
        for p in range(1, board.player_count):
            if not board.riichi[p]:
                self.riichi_start.pop(p, None)
                continue
            if not history_continuous and p in self.riichi_start:
                self.riichi_start[p] = None
            if len(board.hand) % 3 != 2:
                continue  # the latest discard may still be awaiting a response
            baseline = self.riichi_start.setdefault(p, history)
            if baseline is not None:
                board.post_riichi_safe[p] = sorted({code_to_34(c) for i, c in history - baseline if i != p})
        if signature != self.last:
            self.last = signature
            danger = 1. if any(board.riichi[1:]) else min(.7, max(map(len, board.melds[1:])) * .22)
            self.threat = max(danger, self.threat * .7)

    def preview_discards(self, board):
        """Score a hypothetical meld on its own board without sampling or advancing live state."""
        branch = copy(self)
        # Snapshots and model trees are read-only. Only the per-seat map changes in place.
        branch.riichi_start = self.riichi_start.copy()
        branch.observe(board)
        advice = recommend_discards(board)
        branch._score(board, advice)
        return advice

    def apply(self, board, advice, deadline):
        self.policy_applied = False
        self.observe(board)
        if advice.candidates:
            forecast(board, advice, deadline)
        self._score(board, advice)

    def _score(self, board, advice):
        match = self.match
        pressure, label = match.pressure(board.player_count)
        advice.pressure = pressure
        advice.aggression = bias = self.aggression / MAX_AGGRESSION
        if not advice.candidates:
            return
        dealer_bonus = 1.12 if match.dealer is True else 1.0
        risk = self.threat * (.13 if match.dealer is True else .15) + pressure * (.32 if pressure > 0 else .12)
        risk = max(-advice.defense_weight, risk)
        for c in advice.candidates:
            bonus = sum(w * x for w, x in zip(self.weights, features(c)))
            value = min(c.est_points / 1000, 12) * dealer_bonus * (.25 + max(0., -pressure))
            # Use the same uncapped expected-loss scale as call decisions.
            # A fixed ceiling made high-value threats tie even when their
            # expected payment differed by many thousand points.
            loss = .009 * c.deal_in_points * (1 + .3 * pressure)
            progress = 22 * c.forecast
            score = c.balanced_score + bonus + value - risk * c.danger - loss + progress
            # The engine has already charged defense_weight * danger. Adjust
            # the combined penalty once, leaving raw forecasts and risks intact.
            defense = max(0., advice.defense_weight + risk) * c.danger + loss
            c.adaptive_score = round(score + bias * (.45 * defense + .20 * (value + progress)), 2)
        advice.adaptive_best = max(advice.candidates, key=lambda c: (c.adaptive_score, c.eff_score, -c.danger))
        n = advice.forecast_samples
        search = f'{advice.forecast_depth}巡 · {n}组样本' if n else '静态评分'
        advice.plan = f'{label}  /  威胁 {self.threat:.0%}  /  {search}'
        trees = self.policies.get(board.player_count)
        if trees and len(board.hand) % 3 == 2 and advice.current_shanten >= 0:
            from discard_policy import rerank
            if rerank(board, advice, trees, players=board.player_count):
                self.policy_applied = True
                advice.plan += f' / {board.player_count}人候选模型'
