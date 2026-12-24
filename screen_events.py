"""Translate consecutive visible decision boards into a private MJAI stream.

The viewer is always seat zero. Opponent hands and draws are unknown. When a
call removes a discard, turn order constrains where it could have occurred.
Unobserved opponent tsumogiri flags and the precise timing of some opponent
melds cannot be recovered from screenshots.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from autoplay import offered_tile, valid_hand
from mahjong_engine import code_to_34, valid_meld
from miai_opponent import _library
from tile_codes import CODES, MJAI, WINDS


class IncompleteBoard(ValueError):
    """A partial or inconsistent screen must not cause a guessed click."""


def require(condition):
    if not condition:
        raise IncompleteBoard('牌面历史不完整')


def check_board(b):
    n = b.player_count
    require(n in (3, 4) and valid_hand(b) and len(b.dora_indicators) <= 5)
    seen = list(b.hand) + list(b.dora_indicators)
    for p in range(n):
        require(len(b.melds[p]) <= 4 and len(b.rivers[p]) <= 32)
        require(0 <= b.kita[p] <= (4 if n == 3 else 0))
        seen.extend(b.rivers[p])
        seen.extend(['4z'] * b.kita[p])
        for group in b.melds[p]:
            require(valid_meld(group, n))
            seen.extend(group)
    require(all(t in MJAI for t in seen))
    counts = Counter(map(code_to_34, seen))
    require(max(counts.values()) <= 4 and (n == 4 or not any(counts[i] for i in range(1, 8))))
    require(all(seen.count('0'+suit) <= 1 for suit in 'mps'))


def dealer(b):
    winds = WINDS[:b.player_count]
    return -winds.index(b.seat_wind) % b.player_count if b.seat_wind in tuple(winds) else 0


def opening(b, hand):
    n = b.player_count
    label = b.round_label
    kyoku = int(label[1]) if len(label) > 1 and label[1] in '1234'[:n] else 1
    wind = 'ESWN'[WINDS.index(label[0])] if label and label[0] in WINDS else 'E'
    if len(b.scores) >= n:
        scores = list(b.scores[:n])
        for p in range(n):
            if b.riichi[p]:
                scores[p] += 1000
        sticks = max(0, ((105000 if n == 3 else 100000)-sum(scores))//1000)
    else:
        scores = [35000 if n == 3 else 25000]*n
        sticks = max(0, b.riichi_sticks-sum(b.riichi[:n]))
    return dict(type='start_kyoku', bakaze=wind, kyoku=kyoku, honba=b.honba,
                kyotaku=sticks, oya=dealer(b), scores=scores,
                dora_marker=MJAI[b.dora_indicators[0]] if b.dora_indicators else '?',
                tehais=[hand]+[['?']*13 for _ in range(n-1)])


@dataclass(frozen=True)
class Claim:
    actor: int
    kind: str
    group: tuple

    def accepts(self, source, n, tile=None):
        return (self.actor != source and (tile is None or tile in self.group)
                and (self.kind != 'chi' or (source+1)%n == self.actor))

    def event(self, source, tile):
        consumed = list(self.group)
        consumed.remove(tile)
        return dict(type=self.kind, actor=self.actor, target=source,
                    pai=MJAI[tile], consumed=list(map(MJAI.get, consumed)))


def changes(before, b):
    """Separate visible river tails, open calls and replacement draws."""
    tails, calls, quads, replacements = [], [], [], []
    removed = None
    for p in range(b.player_count):
        old = before.rivers[p] if before else []
        now = b.rivers[p]
        if now[:len(old)] != old:
            require(removed is None and old and now[:len(old)-1] == old[:-1])
            removed = p, old[-1]
            old = old[:-1]
        tails.append(now[len(old):])
        north = b.kita[p] - (before.kita[p] if before else 0)
        require(north >= 0)
        replacements.append([dict(type='kita', actor=p, pai='N') for _ in range(north)])
        prev = Counter(tuple(sorted(g)) for g in before.melds[p]) if before else Counter()
        curr = Counter(tuple(sorted(g)) for g in b.melds[p])
        missing = prev - curr
        for g in (curr - prev).elements():
            if len(g) == 3:
                kind = 'pon' if len(set(map(code_to_34, g))) == 1 else 'chi'
                calls.append(Claim(p, kind, g))
                continue
            triplet = next((k for k, v in missing.items() if v and len(k) == 3
                            and Counter(k) <= Counter(g)), None)
            if triplet:
                missing[triplet] -= 1
                tile, = (Counter(g)-Counter(triplet)).elements()
                replacements[p].append(dict(type='kakan', actor=p, pai=MJAI[tile],
                                            consumed=list(map(MJAI.get, triplet))))
            elif p == 0 and code_to_34(g[0]) in b.concealed_kans:
                replacements[p].append(dict(type='ankan', actor=p, consumed=list(map(MJAI.get, g))))
            elif p == 0:
                calls.append(Claim(p, 'daiminkan', g))
            else:
                quads.append(Claim(p, 'daiminkan', g))
        require(not +missing)
    return tails, calls, quads, replacements, removed


def turns(first, tails, claims, ends, forced_tile=None, *, responding=False, final_call=None, gaps=0):
    """Solve the short interval between observed decisions in cyclic seat order."""
    n = len(tails)
    limit = 3000

    @lru_cache(maxsize=limit)
    def search(p, remaining, pending, forced, left):
        nonlocal limit
        limit -= 1
        if limit < 0:
            return None
        if not any(remaining) and not pending:
            return () if (p in ends or left) and not forced else None
        # A live chi/pon prompt must end on an unclaimed discard. Backtrack
        # here so an earlier plausible ordering cannot hide the actual offer.
        if responding and not any(remaining):
            return None
        if remaining[p]:
            tile = tails[p][-remaining[p]]
            if not forced or tile == forced:
                rest = list(remaining)
                rest[p] -= 1
                result = search((p+1)%n, tuple(rest), pending, None, left)
                if result is not None and (result or not final_call):
                    return ((p, tile, None),) + result
        for i, claim in enumerate(pending):
            if claim.accepts(p, n, forced):
                result = search(claim.actor, remaining, pending[:i]+pending[i+1:], None, left)
                if result is not None:
                    if gaps:
                        # A missing turn cannot skip the caller's mandatory
                        # discard. Only our open kan can end on a fresh draw.
                        if result and result[0][0] != claim.actor:
                            continue
                        if not result and (claim.actor or claim.kind != 'daiminkan'):
                            continue
                    if not result and final_call:
                        if (claim.actor or claim.kind != final_call.kind
                                or forced and forced != final_call.called
                                or Counter(claim.group) != Counter((*final_call.consume, final_call.called))):
                            continue
                        tile = final_call.called
                    else:
                        tile = forced or next((t for t in claim.group if t[0] != '0'), claim.group[0])
                    return ((p, tile, claim),) + result
        # Only for a separately confirmed draw. Preserve every visible tile
        # and each river's order, without inventing the contents of a lost meld.
        if left and not forced:
            for step in range(1, n):
                result = search((p+step)%n, remaining, pending, None, left-1)
                if result is not None:
                    return result
        return None

    return search(first, tuple(map(len, tails)), tuple(claims), forced_tile, gaps)


def _draw(p, tile=None):
    return dict(type='tsumo', actor=p, pai=MJAI[tile] if tile else '?')


def _initial_hand(b, events):
    # For mid-hand attachment, walk back from the known hand. An earlier
    # unknown self draw is paired with the visible discard it could replace.
    hand = [MJAI[t] for t in b.hand]
    for e in reversed(events):
        if e.get('actor') != 0:
            continue
        kind = e['type']
        if kind == 'tsumo':
            if e['pai'] == '?':
                e['pai'] = hand[-1]
            require(e['pai'] in hand)
            hand.remove(e['pai'])
        elif kind in ('kakan', 'kita', 'dahai'):
            hand.append(e['pai'])
        elif kind in ('chi', 'pon', 'ankan', 'daiminkan'):
            hand.extend(e['consumed'])
    return hand


def estimate_discards(events, before, n):
    """Approximate unknown opponent tsumogiri flags, never the drawn tile.

    Repeats and late terminals are more often discarded immediately in our
    self-play sample. Never assume a discard after chi or pon was a draw.
    """
    rivers = [list(before.rivers[p]) if before else [] for p in range(n)]
    drawn = set()
    terminal_turn, other_turn = (8,13) if n == 4 else (10,15)
    for event in events:
        p = event.get('actor')
        if event['type'] == 'tsumo':
            drawn.add(p)
        elif event['type'] == 'dahai':
            tile = CODES[event['pai']]
            if p and p in drawn and not event['tsumogiri']:
                t = code_to_34(tile)
                turn = len(rivers[p])
                event['tsumogiri'] = (t in map(code_to_34, rivers[p]) or (turn >= 5 and t >= 27)
                                      or (turn >= terminal_turn and t % 9 in (0,8)) or turn >= other_turn)
            rivers[p].append(tile)
            drawn.discard(p)


def interval(before, last_source, b, buttons, previous=None, *, last_draw=False, gaps=0):
    """Return newly observed events and the latest discard source, if any."""
    n = b.player_count
    drawing = len(b.hand) % 3 == 2
    if gaps:
        require(before is None and drawing and not buttons and not previous and not b.riichi[0])
    tails, calls, quads, extra, removed = changes(before, b)
    if before:
        require(before.player_count == n and b.dora_indicators[:len(before.dora_indicators)]
                == before.dora_indicators)
        require(not any(before.riichi[p] and not b.riichi[p] for p in range(n)))
    start = dealer(b) if before is None else (last_source+1)%n if last_source else 0
    needs_draw = before is None or bool(last_source)
    forced = None
    if before and not last_source and not extra[0]:
        rest = b.hand[:-1] if drawing else b.hand
        dropped = list((Counter(before.hand)-Counter(rest)).elements())
        require(len(dropped) == 1)
        forced = dropped[0]
    if drawing:
        sources = set()
        ends = {0}
    else:
        sources = {p for p in range(1,n) if tails[p] and offered_tile(b, buttons, p) == tails[p][-1]}
        if 'chi' in buttons:
            sources &= {n-1}
        require(sources)
        ends = {(p+1)%n for p in sources}
    events = []
    for opened in product((False, True), repeat=len(quads)):
        pending = calls + [q for q, flag in zip(quads, opened) if flag]
        first, prior = start, None
        if removed:
            p, tile = removed
            require(p == last_source)
            prior = next((c for c in pending if c.accepts(p, n, tile) and
                          (not previous or c.actor == 0)), None)
            if not prior:
                continue
            pending.remove(prior)
            first = prior.actor
        plan = turns(first, tails, pending, ends, forced, responding=not drawing,
                     final_call=previous if not prior else None, gaps=gaps)
        if plan is not None and (drawing or (plan and not plan[-1][2] and plan[-1][0] in sources)):
            break
    else:
        raise IncompleteBoard('无法确认出牌顺序')
    for q, flag in zip(quads, opened):
        if not flag:
            extra[q.actor].append(dict(type='ankan', actor=q.actor, consumed=list(map(MJAI.get, q.group))))
    if prior:
        events.append(prior.event(*removed))
        needs_draw = prior.kind == 'daiminkan'

    def replacements(p):
        for move in extra[p]:
            events.append(move)
            events.append(_draw(p))
        extra[p].clear()

    declared = [bool(before and before.riichi[p]) for p in range(n)]
    for p, tile, claim in plan:
        if needs_draw:
            events.append(_draw(p))
        replacements(p)
        ready = b.riichi[p] and not declared[p]
        if ready:
            events.append(dict(type='reach', actor=p))
        events.append(dict(type='dahai', actor=p, pai=MJAI[tile],
                           tsumogiri=bool(declared[p] or (p == 0 and before and last_draw
                                          and before.hand[-1] == tile and not last_source))))
        if ready:
            events.append(dict(type='reach_accepted', actor=p))
            declared[p] = True
        if claim:
            events.append(claim.event(p, tile))
        needs_draw = not claim or claim.kind == 'daiminkan'
    if drawing:
        if needs_draw:
            events.append(_draw(0))
        replacements(0)
        require(events and events[-1]['actor'] == 0)
        if events[-1]['type'] == 'tsumo':
            events[-1]['pai'] = MJAI[b.hand[-1]]
        else:
            require(events[-1]['type'] in ('chi', 'pon'))
            # A cold screenshot of a completed chi does not say which end was
            # called. Do not invent that tile for the mandatory discard.
            if events[-1]['type'] == 'chi':
                require(previous or (prior and prior.actor == 0))
            if previous:
                require(events[-1]['pai'] == MJAI[previous.called])
    require(not any(extra))
    # Keep indicators before the final semantic frame, so they are visible to it.
    offset = max(1, len(before.dora_indicators)) if before else 1
    if len(b.dora_indicators) > offset:
        end = -2 if events[-1]['type'] == 'reach_accepted' else -1
        events[end:end] = [dict(type='dora', dora_marker=MJAI[t]) for t in b.dora_indicators[offset:]]
    hand = _initial_hand(b, events)
    if before:
        require(Counter(hand) == Counter(MJAI[t] for t in before.hand))
    else:
        require(len(hand) == 13)
        events.insert(0, opening(b, hand))
    estimate_discards(events, before, n)
    return events, None if drawing else plan[-1][0]


class ScreenProjector:
    """Advance only on a new decision. A reset also invalidates the neural history."""
    def __init__(self, n, *, east_only=False):
        self.native = _library().new_projector(players=n, seat=0, east_only=east_only, bot='A')
        self.reset()
        self.stats = Counter()

    def reset(self):
        self.before = self.source = None
        self.last_draw = False

    def close(self):
        self.native.close()

    def project(self, board, buttons, previous=None, *, confirmed_draw=False):
        check_board(board)
        if self.before is not None and (board.round_label != self.before.round_label
                                        or board.seat_wind != self.before.seat_wind):
            self.reset()
        try:
            events, source = interval(self.before, self.source, board, buttons, previous,
                                      last_draw=self.last_draw)
        except IncompleteBoard:
            try:
                if self.before is None:
                    raise
                self.reset()
                self.stats['rebuilds'] += 1
                events, source = interval(None, None, board, buttons, previous)
            except IncompleteBoard:
                if not confirmed_draw:
                    raise
                events, source = interval(None, None, board, buttons, previous, gaps=2)
                self.stats['partial_snapshots'] += 1
        reset = self.before is None
        try:
            frames = [frame for event in events if (frame := self.native.apply(event)) is not None]
            require(frames and frames[-1].actions)
            held = {34+'mps'.index(t[1]) if t[0] == '0' else code_to_34(t) for t in board.hand}
            require(set(frames[-1].held) == held)
        except Exception:
            self.reset()
            raise
        self.before, self.source = board, source
        self.last_draw = events[-1]['type'] == 'tsumo'
        self.stats['events'] += len(events)
        self.stats['frames'] += len(frames)
        self.stats['observations'] += 1
        self.stats['hands'] += int(reset)
        return frames, reset
