"""Decisions for visible, legal Mahjong Soul prompts. No window access or mouse input."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations

from hand_rules import Rules
from mahjong_engine import (
    BoardState, CandidateEval, RecommendationResult,
    code_to_34, code_to_cn, is_agari, recommend_discards, valid_meld, winning_tiles,
)


STRATEGIES = {
    '智能推演': 'adaptive_best',
    '牌效+防御': 'balanced_best', '牌效': 'efficiency_best', '防御': 'defense_best',
    '点数': 'points_best', '牌效+点数': 'eff_points_best', '防御+点数': 'def_points_best',
}
CALL_MODES = ('择机吃碰', '有就吃碰', '不吃碰')
LABELS = {
    'ron': '荣和', 'tsumo': '自摸', 'riichi': '立直', 'kita': '拔北',
    'kan': '杠', 'pon': '碰', 'chi': '吃', 'skip': '跳过', 'discard': '切', 'choose': '选牌',
}


@dataclass(frozen=True)
class Settings:
    # The live page exposes one strategy only.  Keep the other strategy keys in
    # STRATEGIES for offline callers, but make every new session use the
    # adaptive planner by default.
    strategy: str = '智能推演'
    calls: str = '择机吃碰'
    riichi: bool = True
    kan: bool = True
    kita: bool = True
    preview: bool = False
    # Coverage mode keeps game input disabled while drawing recommendations
    # over the game client. preview remains the compatibility flag.
    coverage: bool = False

    @property
    def passive(self) -> bool:
        return bool(self.preview or self.coverage)


@dataclass(frozen=True)
class Action:
    kind: str
    tile: str = ''                     # discard or planned riichi discard
    consume: tuple[str, ...] = ()       # hand tiles to select in a meld picker
    called: str = ''

    @property
    def label(self) -> str:
        return LABELS[self.kind] + (('切' if self.kind == 'riichi' else '') + code_to_cn(self.tile)
                                    if self.tile else '')


def counts(tiles):
    result = [0] * 34
    for code in tiles:
        result[code_to_34(code)] += 1
    return result


def valid_hand(board: BoardState) -> bool:
    """Avoid interpreting three missed tiles as an open meld."""
    if board.player_count not in (3, 4):
        return False
    groups = board.melds[0]
    if len(board.hand) + 3 * len(groups) not in (13, 14) or len(groups) > 4:
        return False
    if not all(valid_meld(group, board.player_count) for group in groups):
        return False
    own = [a + b for a, b in zip(counts(board.hand), board.fixed_counts())]
    return max(own) <= 4 and not (board.player_count == 3 and any(own[1:8]))


def _can_ron(board: BoardState, offered: str) -> bool:
    waits = winning_tiles(counts(board.hand), len(board.melds[0]), board.player_count, board.fixed_counts())
    if not waits or any(code_to_34(c) in waits for c in board.river_history(0)):
        return False
    if offered:
        return code_to_34(offered) in waits
    # A still frame has no turn order. Check all possible river ends, including
    # the last copy of a wait. Robbing a kan / North need not add a river tile.
    ends = {code_to_34(r[-1]) for r in board.rivers[1:board.player_count] if r}
    if not ends or waits & ends:
        return True
    if board.player_count == 3 and 30 in waits and any(board.kita[1:3]):
        return True
    return any(len(group) == 4 and code_to_34(group[0]) in waits
               for groups in board.melds[1:board.player_count] for group in groups)


def compatible_buttons(board: BoardState, buttons: set[str], offered: str = '') -> set[str]:
    """Filter template matches using the same hand on both sides of the fresh-frame check."""
    result = buttons.copy()
    if len(board.hand) % 3 == 2:
        result.difference_update({'chi', 'pon', 'ron'})
        if 'tsumo' in result and not is_agari(counts(board.hand), len(board.melds[0])):
            result.remove('tsumo')
        if result == {'skip'} and result != buttons:
            result.clear()  # residual skip from an impossible opponent prompt
    else:
        result.difference_update({'tsumo', 'kita', 'riichi', 'abort'})
        if board.player_count == 3:
            result.discard('chi')
        if 'ron' in result and not _can_ron(board, offered):
            result.remove('ron')
    return result


def _call_options(board, offered, buttons):
    """Enumerate exact red/normal tile variants, including runs with two possible ends."""
    if not offered:
        return
    tile = code_to_34(offered)
    seen = set()
    for pair in combinations(board.hand, 2):
        if pair in seen:
            continue
        seen.add(pair)
        a, b, c = sorted([tile, *map(code_to_34, pair)])
        if a == c and 'pon' in buttons:
            yield Action('pon', consume=pair, called=offered)
        elif ('chi' in buttons and board.player_count == 4 and c < 27
              and a // 9 == c // 9 and a + 1 == b == c - 1):
            yield Action('chi', consume=pair, called=offered)


def offered_tile(board: BoardState, buttons: set[str], last_seat=None) -> str:
    """Infer only an unambiguous river end consistent with the client's legal calls."""
    if 'chi' in buttons:
        seats = (3,) if board.player_count == 4 else ()
    elif buttons.intersection({'pon', 'kan'}):
        seats = range(1, board.player_count)
    else:
        return ''
    if last_seat in seats and len(seats) > 1:
        seats = (last_seat,)
    held = counts(board.hand)
    possible = set()
    for seat in seats:
        if not board.rivers[seat]:
            continue
        code = board.rivers[seat][-1]
        n = held[code_to_34(code)]
        if ('kan' in buttons and n != 3) or ('pon' in buttons and n < 2):
            continue
        if 'chi' in buttons and not any(_call_options(board, code, {'chi'})):
            continue
        possible.add(code)
    return possible.pop() if len(possible) == 1 else ''


def forbidden_discards(action: Action) -> set[int]:
    """Kuikae includes the opposite end of a sequence when calling its end tile."""
    if not action.called or action.kind not in ('chi', 'pon'):
        return set()
    tile = code_to_34(action.called)
    illegal = {tile}
    if action.kind == 'chi':
        a, b = sorted(map(code_to_34, action.consume))
        if b == a + 1:
            other = b + 1 if tile < a else a - 1
            if other // 9 == tile // 9:
                illegal.add(other)
    return illegal


def _rank(candidate: CandidateEval, strategy: str):
    if strategy == '防御':
        return (-candidate.danger, -candidate.shanten, candidate.ukeire, candidate.eff_score)
    field = {'智能推演': 'adaptive_score', '牌效': 'eff_score', '点数': 'points_score', '牌效+点数': 'eff_points_score',
             '防御+点数': 'def_points_score'}.get(strategy, 'balanced_score')
    return (getattr(candidate, field), candidate.eff_score, -candidate.danger)


def _discard_after_call(advice, call, settings):
    """Use the same legal discards and yaku priorities before and after a call."""
    illegal = forbidden_discards(call)
    strategy = settings.strategy
    # Unplanned recommendations have no adaptive scores. A single zero is a valid score.
    if strategy == '智能推演' and not any(c.adaptive_score for c in advice.candidates):
        strategy = '牌效+防御'

    def rank(candidate):
        viable = candidate.route_ukeire > 0 and candidate.route_shanten == candidate.shanten
        keeps_yaku = settings.calls != '择机吃碰' or viable
        return keeps_yaku, _rank(candidate, strategy)

    legal = (c for c in advice.candidates if c.idx34 not in illegal)
    best = max(legal, key=rank, default=None)
    return best, rank(best) if best else None


def _take_from_river(board, offered, chi=False):
    """Move a claimed tile out of the visible river, retaining its source for safety."""
    for seat in ((3,) if chi else range(1, board.player_count)):
        if board.rivers[seat] and board.rivers[seat][-1] == offered:
            rivers = [r.copy() for r in board.rivers]
            called = [r.copy() for r in board.called_discards]
            called[seat].append(rivers[seat].pop())
            return replace(board, rivers=rivers, called_discards=called)
    return board


def _best_call(board, advice, buttons, offered, settings, caution, *, planner=None):
    if settings.calls == '不吃碰' or board.riichi[0]:
        return 0., None
    eager = settings.calls == '有就吃碰'
    base = _position(advice.route_shanten, advice.route_ukeire, advice.current_points)
    best, best_rank = None, None
    for call in _call_options(board, offered, buttons):
        hand = board.hand.copy()
        for code in call.consume:
            hand.remove(code)
        groups = board.melds[0] + [[*call.consume, offered]]
        # The called tile moves from the river into our meld.
        source = _take_from_river(board, offered, call.kind == 'chi')
        after = replace(source, hand=hand, melds=[groups, *board.melds[1:]])
        if not valid_hand(after):
            continue
        if planner is not None and settings.strategy == '智能推演':
            result = planner.preview_discards(after)
        else:
            result = recommend_discards(after)
        cand, discard_rank = _discard_after_call(result, call, settings)
        if not cand:
            continue
        viable, score = discard_rank
        # Compare passing with the forced discard, including its immediate
        # risk and the lost ability to riichi. An empty wait earns no speed.
        gain = _position(cand.shanten, cand.ukeire, cand.est_points) - base
        gain -= 4 * board.closed + 10 * cand.furiten
        gain -= caution * (result.defense_weight * cand.danger + .009 * cand.deal_in_points
                           + 20 * sum(board.riichi[1:]))
        if not eager and (not viable or gain <= 0):
            continue
        rank = (gain, score, call.kind == 'pon')
        if best_rank is None or rank > best_rank:
            best_rank, best = rank, call
    if best is None and eager and not offered:
        # The client itself confirms legality even if a discard is obscured.
        for kind in ('pon', 'chi'):
            if kind in buttons and (kind == 'pon' or board.player_count == 4):
                return float('inf'), Action(kind)
    return (best_rank[0], best) if best else (0., None)


def _replacements(board, offered, drawing, buttons, settings):
    """Positions immediately before a replacement draw, keeping public counts intact."""
    if board.wall_remaining == 0:
        return
    if drawing and 'kita' in buttons and settings.kita and board.player_count == 3 and '4z' in board.hand:
        hand = board.hand.copy()
        hand.remove('4z')
        yield Action('kita'), replace(board, hand=hand, kita=[board.kita[0] + 1, *board.kita[1:]])
    if 'kan' not in buttons or not settings.kan or (not drawing and (board.riichi[0] or not offered)):
        return
    triplets = {code_to_34(g[0]): i for i, g in enumerate(board.melds[0])
                if len(g) == 3 and len(set(map(code_to_34, g))) == 1}
    for tile, n in Counter(map(code_to_34, board.hand)).items():
        consume = tuple(c for c in board.hand if code_to_34(c) == tile)
        groups = board.melds[0].copy()
        concealed = board.concealed_kans.copy()
        source = board
        if not drawing and n == 3 and tile == code_to_34(offered):
            groups.append([*consume, offered])
            source = _take_from_river(board, offered)
        elif drawing and n == 4:
            groups.append(list(consume))
            concealed.append(tile)
        elif drawing and n == 1 and tile in triplets:
            i = triplets[tile]
            groups[i] = groups[i] + list(consume)
        else:
            continue
        rest = [c for c in board.hand if code_to_34(c) != tile]
        after = replace(source, hand=rest, melds=[groups, *board.melds[1:]],
                        concealed_kans=concealed)
        if valid_hand(after):
            yield Action('kan', consume=consume, called='' if drawing else offered), after


def _position(shanten, ukeire, points):
    # Same units for keeping the hand and taking a replacement draw.
    if shanten <= 1 and not ukeire:
        shanten += 1
    return -32 * shanten + min(24, ukeire * (1.4 if not shanten else .7)) + min(32, points / 1000)


def _declaration(board, advice, buttons, settings, offered, candidate, *, planner=None):
    drawing = len(board.hand) % 3 == 2
    threat = sum(board.riichi[1:]) + .15 * sum(map(len, board.melds[1:]))
    caution = (1 + .4 * advice.pressure) * (1 - .45 * advice.aggression)
    best_gain, best = 0., None
    if not drawing and buttons.intersection({'chi', 'pon'}):
        best_gain, best = _best_call(board, advice, buttons, offered, settings, caution, planner=planner)
    if candidate:
        base = _position(candidate.route_shanten, candidate.route_ukeire, candidate.est_points)
        # A declaration must be compatible with the chosen discard. Compare
        # the extra ron value to the stick and the cost of losing flexibility.
        if ('riichi' in buttons and settings.riichi and advice.can_riichi and
                candidate.shanten == 0 and candidate.ukeire and not candidate.furiten):
            gain = (candidate.riichi_points - candidate.dama_points) / 1000
            gain += 4 * (1 - candidate.dama_points / max(1, candidate.riichi_points))
            gain -= caution * (1 + 3 * threat + candidate.deal_in_points / 300)
            if gain > best_gain:
                best_gain, best = gain, Action('riichi', candidate.code)
    else:
        base = _position(advice.route_shanten, advice.route_ukeire, advice.current_points)
    for action, after in _replacements(board, offered, drawing, buttons, settings):
        if board.riichi[0]:
            # A locked hand can only use its new tile and retain every wait.
            drawn = code_to_34(board.hand[-1])
            if drawn != (30 if action.kind == 'kita' else code_to_34(action.consume[0])):
                continue
            before_waits = winning_tiles(counts(board.hand[:-1]), len(board.melds[0]),
                                         board.player_count, board.fixed_counts())
            after_waits = winning_tiles(counts(after.hand), len(after.melds[0]),
                                        after.player_count, after.fixed_counts())
            if not before_waits or before_waits != after_waits:
                continue
        result = recommend_discards(after)
        sh, uk = result.current_shanten, result.current_ukeire
        if sh > max(0, advice.current_shanten) or not uk:
            continue
        gain = _position(sh, uk, result.current_points) - base
        # Chance of improving immediately from an unseen tile. New indicators
        # benefit every opponent, especially a player already in riichi.
        unseen = sum(4 - n for i, n in enumerate(result.visible34)
                     if board.player_count == 4 or not 1 <= i <= 7)
        gain += 32 * uk / max(1, unseen)
        if action.kind == 'kan':
            gain -= caution * (1 + 9 * threat)
        if board.closed and not after.closed:
            gain -= 4
        if gain > max(0., best_gain):
            best_gain, best = gain, action
    return best


def _wait_for_win(board):
    # A completed open shape without yaku still needs a discard. Keep the
    # guard for delayed win prompts, including the last draw of the wall.
    if board.closed or board.wall_remaining == 0:
        return True
    return bool(Rules.from_board(board).score(tuple(counts(board.hand[:-1])),
                                               code_to_34(board.hand[-1])).points)


def decide(board: BoardState, advice: RecommendationResult, buttons: set[str], settings: Settings,
           offered: str = '', previous_call: Action | None = None, *, planner=None) -> Action | None:
    """Only a positively detected game button can trigger a declaration."""
    if not valid_hand(board) or 'back' in buttons:
        return None
    drawing = len(board.hand) % 3 == 2
    buttons = compatible_buttons(board, buttons, offered)
    if 'tsumo' in buttons:
        return Action('tsumo')
    if 'ron' in buttons:
        return Action('ron')
    if drawing and not previous_call and advice.current_shanten < 0 and _wait_for_win(board):
        return None
    candidate = getattr(advice, STRATEGIES[settings.strategy])
    if previous_call:
        candidate, _ = _discard_after_call(advice, previous_call, settings)
    elif buttons.intersection({'kan', 'kita', 'riichi', 'chi', 'pon'}):
        declaration = _declaration(board, advice, buttons, settings, offered, candidate, planner=planner)
        if declaration:
            return declaration
    if buttons:
        # A lone skip may mean a missed win button. Wait for a clearer frame.
        if 'skip' in buttons and buttons.intersection({'chi', 'pon', 'kan', 'riichi', 'kita', 'abort'}):
            return Action('skip')
        if not buttons.issubset({'riichi', 'kan', 'kita', 'abort'}):
            return None
    if not drawing or board.riichi[0]:
        return None
    if candidate and candidate.code in board.hand:
        return Action('discard', candidate.code)
    return None
