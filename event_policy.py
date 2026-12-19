"""Seat-local, bounded discard adjustments for an offline MJAI policy."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random

import mahjong_engine as engine
from selfplay import board_view, CODES, T


FEATURES = ('shanten', 'outs', 'second', 'points', 'safe', 'loss', 'furiten',
            'dora', 'ready_loss', 'lead_loss', 'chase_points', 'late_outs',
            'dealer_points', 'tenpai_loss', 'late_safe', 'danger_max')
MAX_LOG_SHIFT = 1.25


def read_weights(path, n, base_sha256, bot):
    path = Path(path)
    raw = path.read_bytes()
    report = json.loads(path.with_name('report.json').read_bytes())
    policy = json.loads(raw)
    weights = policy['weights']
    if (sha256(raw).hexdigest() != report['model_sha256'] or policy['players'] != n
            or policy['version'] != 1 or policy['base_sha256'] != base_sha256
            or policy['bot'] != bot or policy['features'] != list(FEATURES)
            or len(weights) != len(FEATURES) or not all(math.isfinite(w) for w in weights)):
        raise ValueError('Policy version, feature schema, weights or base model mismatch')
    return weights


def features(board, c):
    """All estimates are from the same private hand and public table as the planner."""
    lead = board.scores[0]-max(board.scores[1:])
    late = board.rounds_to_all_last in (0, 1)
    danger = min(2., c.danger/40)
    loss = min(3., c.deal_in_points/800)
    pts = min(2., c.est_points/8000)
    outs = min(2., c.ukeire/30)
    dora = sum(engine.dora_indicator_to_dora34(t, board.player_count) == c.idx34
               for t in board.dora_indicators) + engine.is_aka5(c.code)
    return (-c.shanten, outs, min(2., c.two_step_score/40), pts, -danger, -loss,
            -int(c.furiten), -dora, -loss*any(board.riichi[1:]), -loss*(lead > 0),
            pts*(lead < -4000), outs*late, pts*board.self_dealer, -loss*(c.shanten == 0),
            -danger*late, -min(2., max((r.loss for r in c.opponent_risks), default=0.)/800))


class EventPolicy:
    """Change only near-tied discard choices. Leave declarations and calls atomic."""
    def __init__(self, base, players, weights, *, explore_seed=None):
        self.base = base
        self.seat = base.seat
        self.n = players
        self.weights = weights
        self.rng = None if explore_seed is None else Random(explore_seed)
        self.stats = Counter()
        self.sample = None
        self._last = self._result = None
        self.hand = -1
        self.kita = [0]*players
        self.wall = 0

    def close(self):
        self.base.close()

    def act(self, o):
        return self.ranked(o)[0]

    def ranked(self, o):
        if self._last is o:
            return self._result
        primary, scored = self.base.ranked(o)
        self._result = self.adjust(o, primary, scored, map(json.loads, o.new_events()))
        self._last = o
        return self._result

    def adjust(self, o, primary, scored, events):
        self.sample = None
        for event in events:
            if event['type'] == 'start_kyoku':
                self.hand += 1
                self.kita = [0]*self.n
                self.wall = 70 if self.n == 4 else 55
            elif event['type'] == 'tsumo':
                self.wall -= 1
            elif event['type'] == 'kita':
                self.kita[event['actor']] += 1
        self.stats['observations'] += 1
        if (primary.action_type != T.DISCARD or o.riichi_declared[self.seat]
                or len(scored) < 2 or scored[0][0] is not primary):
            return primary, scored
        first, second = scored[:2]
        alt = second[0]
        if (alt.action_type != T.DISCARD or second[1] <= 0 or first[1] <= 0
                or CODES[primary.tile] == CODES[alt.tile]):
            return primary, scored
        margin = math.log(first[1]/second[1])
        if margin > MAX_LOG_SHIFT:
            return primary, scored
        board = board_view(o, self.kita, max(0, self.wall))
        board.rounds_to_all_last = max(0, (2-o.round_wind)*self.n-1-o.kyoku_index%self.n)
        by_tile = {c.code:c for c in engine.recommend_discards(board).candidates}
        actions = (primary, alt)
        if any(CODES[a.tile] not in by_tile for a in actions):
            self.stats['unavailable'] += 1
            return primary, scored
        x, y = (features(board, by_tile[CODES[a.tile]]) for a in actions)
        delta = tuple(b-a for a, b in zip(x, y))
        shift = sum(w*d for w, d in zip(self.weights, delta, strict=True))
        shift = max(-MAX_LOG_SHIFT, min(MAX_LOG_SHIFT, shift))
        swap = shift > margin
        self.stats['comparisons'] += 1
        if self.rng is not None:
            # Exploration propensities are recorded before the referee settles any action.
            prob = .65 if swap else .35
            swap = self.rng.random() < prob
            self.sample = (actions, dict(hand=self.hand, seat=self.seat, margin=margin,
                                         delta=delta, alt=int(swap), propensity=prob))
        if swap:
            self.stats['changes'] += 1
            return alt, [second, first, *scored[2:]]
        return primary, scored


class EventOpponent:
    """Frozen model for recorded games and trusted offline RiichiEnv sessions."""
    def __init__(self, model, path, *, bot='A', batch_size=0, device='cpu'):
        model = Path(model)
        if batch_size:
            from batch_arena import submit
            from batch_miai import BatchedMiai
            self.model = BatchedMiai(model, device=device, capacity=4*batch_size,
                                     batch_size=batch_size, submit=submit)
        else:
            from miai_opponent import MiaiOpponent
            self.model = MiaiOpponent(model, bot)
        self.bot = bot
        self.players = self.model.players
        self.weights = None if not path else read_weights(
            path, self.players, sha256(model.read_bytes()).hexdigest(), bot)
        self.stats = Counter()

    def new_session(self, n, seat):
        base = self.model.new_session(n, seat, bot=self.bot)
        if self.weights is None:
            return base
        return EventPolicy(base, n, self.weights)

    def close(self):
        self.stats.update(self.model.stats)
        self.model.close()
