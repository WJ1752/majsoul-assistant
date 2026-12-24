"""
Riichi Mahjong Shanten, Ukeire, Defense Danger Evaluation, and Nani-kiru Recommender.

Tile encoding:
- Base 34 index (0..33):
    0..8   : 1m..9m (万子)
    9..17  : 1p..9p (筒子)
    18..26 : 1s..9s (索子)
    27..33 : 1z..7z (東南西北白發中)
- String code (37 variants):
    '0m','0p','0s' = red fives (赤宝牌)
    '1m'..'9m', '1p'..'9p', '1s'..'9s', '1z'..'7z'
"""
from __future__ import annotations

import risk_model
from hand_rules import Rules
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple


TILE_CN = [
    '一万', '二万', '三万', '四万', '五万', '六万', '七万', '八万', '九万',
    '一筒', '二筒', '三筒', '四筒', '五筒', '六筒', '七筒', '八筒', '九筒',
    '一索', '二索', '三索', '四索', '五索', '六索', '七索', '八索', '九索',
    '东', '南', '西', '北', '白', '发', '中',
]

TERMINALS_AND_HONORS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def code_to_34(code: str) -> int:
    num = int(code[0])
    suit = code[1]
    if num == 0:
        num = 5
    base = {'m': 0, 'p': 9, 's': 18, 'z': 27}[suit]
    return base + num - 1


def is_aka5(code: str) -> bool:
    return len(code) == 2 and code[0] == '0' and code[1] in ('m', 'p', 's')


def valid_meld(group: List[str], player_count: int = 4) -> bool:
    """Validate a chi, pon or kan while treating a red five as a five."""
    if len(group) not in (3, 4):
        return False
    ids = sorted(map(code_to_34, group))
    if ids[0] == ids[-1]:
        return True
    return (player_count == 4 and len(ids) == 3 and ids[-1] < 27
            and ids[0] // 9 == ids[-1] // 9 and ids == list(range(ids[0], ids[0] + 3)))


def code_to_cn(code: str) -> str:
    if is_aka5(code):
        return {'0m': '赤五万', '0p': '赤五筒', '0s': '赤五索'}[code]
    return TILE_CN[code_to_34(code)]


def idx34_to_code(idx: int) -> str:
    if idx < 9:
        return f'{idx + 1}m'
    if idx < 18:
        return f'{idx - 8}p'
    if idx < 27:
        return f'{idx - 17}s'
    return f'{idx - 26}z'


def dora_indicator_to_dora34(ind_code: str, player_count: int = 4) -> int:
    idx = code_to_34(ind_code)
    if player_count == 3 and idx == 0:
        return 8  # 3-player mahjong: 1m indicator wraps directly to 9m
    if idx < 27:
        suit_base = (idx // 9) * 9
        return suit_base + ((idx % 9 + 1) % 9)
    if idx < 31:  # winds 27..30 -> E->S->W->N->E
        return 27 + ((idx - 27 + 1) % 4)
    # dragons 31..33 -> Wh->G->R->Wh
    return 31 + ((idx - 31 + 1) % 3)


@lru_cache(maxsize=65536)
def _suit_all_mentsu(c: Tuple[int, ...]) -> bool:
    """Return True iff a 9-tile suit count tuple decomposes completely into mentsu."""
    if sum(c) % 3 != 0:
        return False
    arr = list(c)

    def dfs(i: int) -> bool:
        while i < 9 and arr[i] == 0:
            i += 1
        if i >= 9:
            return True
        if arr[i] >= 3:
            arr[i] -= 3
            if dfs(i):
                return True
            arr[i] += 3
        if i <= 6 and arr[i] >= 1 and arr[i + 1] >= 1 and arr[i + 2] >= 1:
            arr[i] -= 1
            arr[i + 1] -= 1
            arr[i + 2] -= 1
            if dfs(i):
                return True
            arr[i] += 1
            arr[i + 1] += 1
            arr[i + 2] += 1
        return False

    return dfs(0)


@lru_cache(maxsize=65536)
def _suit_mentsu_and_pair(c: Tuple[int, ...]) -> bool:
    """Return True iff a 9-tile suit count tuple decomposes into mentsu + 1 pair."""
    if sum(c) % 3 != 2:
        return False
    arr = list(c)
    for i in range(9):
        if arr[i] >= 2:
            arr[i] -= 2
            if _suit_all_mentsu(tuple(arr)):
                return True
            arr[i] += 2
    return False


def is_agari(counts34: List[int], num_melds: int = 0) -> bool:
    """Fast exact check for winning hand (shanten == -1)."""
    max_m = 4 - num_melds
    if max_m < 0:
        return False
    if sum(counts34) != 3 * max_m + 2 or max(counts34) > 4:
        return False

    # 1. Chiitoi & Kokushi (closed hand only)
    if num_melds == 0:
        if sum(1 for c in counts34 if c == 2) == 7:
            return True
        if all(counts34[i] >= 1 for i in TERMINALS_AND_HONORS) and any(counts34[i] >= 2 for i in TERMINALS_AND_HONORS):
            return True

    # 2. Standard 4-mentsu + 1-pair
    honor_pairs = 0
    for i in range(27, 34):
        c = counts34[i]
        if c == 1 or c == 4:
            return False
        if c == 2:
            honor_pairs += 1
            if honor_pairs > 1:
                return False

    s0 = tuple(counts34[0:9])
    s1 = tuple(counts34[9:18])
    s2 = tuple(counts34[18:27])
    m0 = sum(s0) % 3
    m1 = sum(s1) % 3
    m2 = sum(s2) % 3
    if m0 == 1 or m1 == 1 or m2 == 1:
        return False
    if honor_pairs + (m0 == 2) + (m1 == 2) + (m2 == 2) != 1:
        return False

    if not (_suit_mentsu_and_pair(s0) if m0 == 2 else _suit_all_mentsu(s0)):
        return False
    if not (_suit_mentsu_and_pair(s1) if m1 == 2 else _suit_all_mentsu(s1)):
        return False
    if not (_suit_mentsu_and_pair(s2) if m2 == 2 else _suit_all_mentsu(s2)):
        return False
    return True


# Profiles give minimum missing tiles for 0..4 melds, with/without a
# pair, at indices 2 * melds + pair. Only our own fixed tiles limit capacity.
_EMPTY = (0,) + (99,) * 9
_FREE = (0,) * 34


@lru_cache(maxsize=65536)
def _profile(held, fixed, sequences, due=0, following=0, outside=False):
    if not held:
        return _EMPTY
    result = [99] * 10
    capacity = 4 - fixed[0] - due
    # Carry unfinished runs forward, accounting for overlaps at each rank.
    allow_run = sequences and len(held) >= 3 and (not outside or len(held) in (9, 3))
    for starts in range(1 + (capacity if allow_run else 0)):
        tail = _profile(held[1:], fixed[1:], sequences, following + starts, starts, outside)
        for use, shift in ((0, 0), (2, 1), (3, 2)):
            if starts + use > capacity or (outside and use and len(held) not in (9, 1)):
                continue
            cost = max(0, due + starts + use - held[0])
            offset = starts * 2 + shift
            for j in range(0, 10 - offset, 2 if shift == 1 else 1):
                if cost + tail[j] < result[j + offset]:
                    result[j + offset] = cost + tail[j]
    return tuple(result)


@lru_cache(maxsize=32768)
def _combine(left, right):
    result = [99] * 10
    for i, a in enumerate(left):
        for j in range(0, 10 - i, 2 if i % 2 else 1):
            result[i+j] = min(result[i+j], a + right[j])
    return tuple(result)


def shanten_standard(counts34, num_melds=0, fixed34=None, player_count=4):
    if not 0 <= num_melds <= 4:
        return 99
    fixed = tuple(fixed34) if fixed34 else _FREE
    hand = tuple(counts34)
    man_fixed = fixed[:9] if player_count == 4 else (fixed[0],) + (4,) * 7 + (fixed[8],)
    man = _profile(hand[:9], man_fixed, player_count == 4)
    pin = _profile(hand[9:18], fixed[9:18], True)
    sou = _profile(hand[18:27], fixed[18:27], True)
    honors = _profile(hand[27:], fixed[27:], False)
    return _combine(_combine(man, pin), _combine(sou, honors))[9 - 2*num_melds] - 1


def _open_routes(board):
    """Each route reserves mandatory sets or restricts all remaining groups."""
    groups = [tuple(sorted(map(code_to_34, g))) for g in board.melds[0]]
    sets = {g[:3] for g in groups}
    honors = set(board.value_honors())
    if any((i,)*3 in sets for i in honors) or sum(len(g) == 4 for g in groups) >= 3:
        yield (), (), True, False
        return
    if all(t not in TERMINALS_AND_HONORS for g in groups for t in g):
        yield (), TERMINALS_AND_HONORS, True, False
    if all(any(t in TERMINALS_AND_HONORS for t in g) for g in groups):
        yield (), (), True, True
    # Toitoi, or three concealed triplets alongside a single open run.
    if all(g[0] == g[-1] for g in groups) or len(groups) - len(board.concealed_kans) == 1:
        yield (), (), False, False
    for suit in range(3):
        if all(t >= 27 or t // 9 == suit for g in groups for t in g):
            yield (), tuple(t for t in range(27) if t // 9 != suit), True, False
    required = [[(i,)*3] for i in sorted(honors)]
    required.extend([tuple(range(i, i+3)) for i in range(base, base+9, 3)] for base in (0, 9, 18))
    required.extend([tuple(range(i, i+3)) for i in (n, n+9, n+18)] for n in range(7))
    required.extend([(i,)*3 for i in (n, n+9, n+18)] for n in range(9))
    for pattern in required:
        missing = [g for g in pattern if g not in sets]
        if len(missing) + len(groups) <= 4:
            yield tuple(t for g in missing for t in g), (), True, False


def _route_distance(hand, blocked, slots, route):
    required, forbidden, runs, outside = route
    held, fixed = list(hand), list(blocked)
    for t in forbidden:
        fixed[t] = 4
    missing = 0
    for t in required:
        if fixed[t] >= 4:
            return 99
        fixed[t] += 1
        if held[t]:
            held[t] -= 1
        else:
            missing += 1
    result = _EMPTY
    for start in (0, 9, 18, 27):
        part = _profile(tuple(held[start:start+9]), tuple(fixed[start:start+9]),
                        runs and start < 27, 0, 0, outside and start < 27)
        result = _combine(result, part)
    cost = result[2*(slots-len(required)//3)+1]
    return 99 if cost >= 99 else missing + cost - 1


def _open_progress(board, hand, visible, sh, uk, tiles):
    # At 0/1 shanten we have already checked every winning tile directly.
    if board.closed or (sh <= 1 and uk):
        return sh, uk, tiles
    blocked = [v-h for v, h in zip(visible, hand)]
    if board.player_count == 3:
        blocked[1:8] = [4]*7
    slots = 4 - len(board.melds[0])
    distances = [(route, _route_distance(hand, blocked, slots, route)) for route in _open_routes(board)]
    best = min((d for _, d in distances), default=99)
    if best >= 99:
        return 99, 0, []
    routes = [route for route, d in distances if d == best]
    # Only a nearest route can improve the minimum in one draw.
    live = []
    for t, v in enumerate(visible):
        if v >= 4 or blocked[t] == 4:
            continue
        hand[t] += 1
        if any(_route_distance(hand, blocked, slots, route) < best for route in routes):
            live.append((t, 4-v))
        hand[t] -= 1
    return best, sum(n for _, n in live), live


def shanten_chiitoi(counts34: List[int]) -> int:
    pairs = sum(1 for c in counts34 if c >= 2)
    kinds = sum(1 for c in counts34 if c >= 1)
    return 6 - pairs + max(0, 7 - kinds)


def shanten_kokushi(counts34: List[int]) -> int:
    uniq = sum(1 for i in TERMINALS_AND_HONORS if counts34[i] >= 1)
    has_pair = any(counts34[i] >= 2 for i in TERMINALS_AND_HONORS)
    return 13 - uniq - (1 if has_pair else 0)


def calc_shanten(counts34, num_melds=0, fixed34=None, player_count=4):
    sh = shanten_standard(counts34, num_melds, fixed34, player_count)
    if num_melds == 0:
        if fixed34 and any(fixed34):
            pairs = sorted(2 - min(2, n) for i, n in enumerate(counts34) if fixed34[i] <= 2)
            sh = min(sh, sum(pairs[:7]) - 1)
            if all(fixed34[i] < 4 for i in TERMINALS_AND_HONORS):
                sh = min(sh, shanten_kokushi(counts34))
        else:
            sh = min(sh, shanten_chiitoi(counts34), shanten_kokushi(counts34))
    return sh


def _can_complete_tenpai_tile(counts34: List[int], t: int, kokushi_tenpai: bool) -> bool:
    if counts34[t] > 0:
        return True
    if kokushi_tenpai and t in TERMINALS_AND_HONORS:
        return True
    if t < 27:
        n = t % 9
        if (
            (n >= 1 and counts34[t - 1] > 0)
            or (n >= 2 and counts34[t - 2] > 0)
            or (n <= 7 and counts34[t + 1] > 0)
            or (n <= 6 and counts34[t + 2] > 0)
        ):
            return True
    return False


def winning_tiles(
    counts34: List[int],
    num_melds: int,
    player_count: int = 4,
    fixed34: Optional[List[int]] = None,
) -> set[int]:
    """Shape waits, including exhausted tiles but excluding a fifth copy in our own hand."""
    if sum(counts34) + 3 * num_melds != 13:
        return set()
    kokushi_tenpai = (num_melds == 0) and (shanten_kokushi(counts34) == 0)
    waits = set()
    trial = counts34.copy()
    for t in range(34):
        if player_count == 3 and 1 <= t <= 7:
            continue
        if counts34[t] + (fixed34[t] if fixed34 else 0) >= 4:
            continue
        if _can_complete_tenpai_tile(counts34, t, kokushi_tenpai):
            trial[t] += 1
            if is_agari(trial, num_melds):
                waits.add(t)
            trial[t] -= 1
    return waits


def calc_ukeire(
    counts34: List[int],
    num_melds: int,
    visible34: List[int],
    cur_shanten: Optional[int] = None,
    player_count: int = 4,
    fixed34=None, rules=None,
) -> Tuple[int, int, List[Tuple[int, int]]]:
    """
    Return (shanten, total_live_ukeire, [(tile34, live_rem), ...]) for a 13-3*m tile hand.
    """
    sh = calc_shanten(counts34, num_melds, fixed34, player_count) if cur_shanten is None else cur_shanten
    if sh < 0:
        return sh, 0, []
    total = 0
    tiles: List[Tuple[int, int]] = []
    if sh == 0:
        for t in sorted(winning_tiles(counts34, num_melds, player_count, fixed34)):
            rem = max(0, 4 - visible34[t])
            if rules and rem and not rules.score(tuple(counts34), t).points:
                continue
            total += rem
            if rem > 0:
                tiles.append((t, rem))
        return sh, total, tiles

    for t in range(34):
        if player_count == 3 and 1 <= t <= 7:
            continue  # 2m..8m do not exist in 3-player mahjong
        if visible34[t] >= 4 or counts34[t] + (fixed34[t] if fixed34 else 0) >= 4:
            continue
        counts34[t] += 1
        ns = calc_shanten(counts34, num_melds, fixed34, player_count)
        counts34[t] -= 1
        if ns < sh:
            rem = max(0, 4 - visible34[t])
            total += rem
            if rem > 0:
                tiles.append((t, rem))
    return sh, total, tiles


def format_shanten(sh: int) -> str:
    if sh < 0:
        return '牌型完成 (-1向听)'
    if sh == 0:
        return '听牌 (0向听)'
    return f'{sh}向听'


@dataclass
class BoardState:
    hand: List[str]                          # 1..14 tiles in self hand
    dora_indicators: List[str] = field(default_factory=list)
    rivers: List[List[str]] = field(default_factory=lambda: [[], [], [], []])   # in turn order, self first
    melds: List[List[List[str]]] = field(default_factory=lambda: [[], [], [], []])
    riichi: List[bool] = field(default_factory=lambda: [False, False, False, False])
    theme: str = 'auto'
    player_count: int = 4                    # 3 (三麻) or 4 (四麻)
    kita: List[int] = field(default_factory=lambda: [0, 0, 0, 0])  # peeled North (拔北) counts per player
    # Match context is optional because ordinary screenshots may not expose
    # reliable score text.  When supplied, the adaptive planner uses it to
    # adjust attack, defense and end-of-game urgency.
    scores: List[int] = field(default_factory=list)
    self_dealer: Optional[bool] = None
    rounds_to_all_last: Optional[int] = None
    round_label: str = ''
    wall_remaining: Optional[int] = None
    seat_wind: str = ''

    concealed_kans: List[int] = field(default_factory=list)  # our closed quads, 34 indices

    post_riichi_safe: List[List[int]] = field(default_factory=lambda: [[], [], [], []])
    # These discards have left the river and are already visible in a caller's meld.
    called_discards: List[List[str]] = field(default_factory=lambda: [[], [], [], []])
    honba: int = 0
    riichi_sticks: int = 0
    score_reads: List[Optional[int]] = field(default_factory=list)
    score_sticks: Optional[int] = None  # None distinguishes an unread counter from zero

    def river_history(self, seat: int) -> List[str]:
        """All discards for safety checks. Calls do not preserve their original positions."""
        return self.rivers[seat] + self.called_discards[seat]

    @property
    def honba_points(self) -> int:
        """Total honba payment for estimates without a scored hand."""
        return 100 * (self.player_count - 1) * self.honba

    @property
    def closed(self):
        return all(len(g) == 4 and code_to_34(g[0]) in self.concealed_kans for g in self.melds[0])

    def value_honors(self) -> Tuple[int, ...]:
        """Include the wind twice when round and seat winds coincide."""
        seat = '东' if self.self_dealer else self.seat_wind
        winds = (self.round_label[:1], seat)
        return (31, 32, 33) + tuple(27 + '东南西北'.index(w) for w in winds if w and w in '东南西北')

    def fixed_counts(self) -> List[int]:
        """Tiles already committed to our melds and North extractions."""
        fixed = [0] * 34
        for group in self.melds[0]:
            for tile in group:
                fixed[code_to_34(tile)] += 1
        if self.player_count == 3:
            fixed[30] += self.kita[0]
        return fixed


@dataclass
class OpponentRisk:
    seat: int
    danger: float
    exposure: float
    ron_points: int
    loss: float
    source: str = 'rule'


@dataclass
class CandidateEval:
    code: str
    idx34: int
    shanten: int
    ukeire: int
    ukeire_tiles: List[Tuple[int, int]]
    two_step_score: float
    furiten: bool
    danger: float
    danger_tags: List[str]
    eff_score: float
    balanced_score: float
    est_han: float = 1.0
    est_points: int = 1000
    points_score: float = 0.0
    eff_points_score: float = 0.0
    def_points_score: float = 0.0
    yaku_tags: List[str] = field(default_factory=list)
    # Average across live winning tiles. Zero when that ron is unavailable.
    dama_points: int = 0
    riichi_points: int = 0
    forecast: float = 0.0
    adaptive_score: float = 0.0
    # Expected loss in points, summed over possible ron winners.
    deal_in_points: int = 0
    opponent_risks: List[OpponentRisk] = field(default_factory=list)
    # Counts from the same complete draw sequences used by the planner.
    tenpai_samples: int = 0  # includes completed shapes
    complete_samples: int = 0
    completion_turns: int = 0  # total draws across completed shapes only
    route_shanten: int = 0
    route_ukeire: int = 0


@dataclass
class RecommendationResult:
    current_shanten: int
    efficiency_best: Optional[CandidateEval]
    defense_best: Optional[CandidateEval]
    balanced_best: Optional[CandidateEval]
    points_best: Optional[CandidateEval]
    eff_points_best: Optional[CandidateEval]
    def_points_best: Optional[CandidateEval]
    candidates: List[CandidateEval]
    dora_tiles34: List[int]
    visible34: List[int]
    can_riichi: bool = False
    riichi_eff_best: Optional[CandidateEval] = None
    riichi_def_best: Optional[CandidateEval] = None
    riichi_points_best: Optional[CandidateEval] = None
    confirmed_han: int = 0
    expected_han_range: str = '1~2番'
    summary_note: str = ''
    adaptive_best: Optional[CandidateEval] = None
    plan: str = ''
    forecast_depth: int = 0
    forecast_samples: int = 0
    defense_weight: float = 0.
    pressure: float = 0.
    aggression: float = 0.
    route_shanten: int = 0
    route_ukeire: int = 0
    current_ukeire: int = 0
    current_points: int = 0


def build_visible34(board: BoardState, *, clamp=True) -> List[int]:
    vis = [0] * 34
    for c in board.hand:
        vis[code_to_34(c)] += 1
    for c in board.dora_indicators:
        vis[code_to_34(c)] += 1
    for rv in board.rivers:
        for c in rv:
            vis[code_to_34(c)] += 1
    for pm in board.melds:
        for grp in pm:
            for c in grp:
                vis[code_to_34(c)] += 1
    for k_cnt in board.kita:
        vis[30] += max(0, int(k_cnt))  # 30 = 4z (北)
    return [min(4, x) for x in vis] if clamp else vis


def _single_opponent_danger(
    tile34: int,
    is_aka: bool,
    opp_river34: set,
    opp_riichi: bool,
    opp_river_len: int,
    opp_melds: int,
    visible34: List[int],
    dora_set34: set,
    opp_kita: int = 0,
    player_count: int = 4,
) -> Tuple[float, List[str]]:
    """
    Evaluate danger [0..100] of discarding `tile34` against one opponent.
    Uses: Genbutsu, 0-copy/Kabe (No-Chance & One-Chance), Suji, Honor visibility, 3P terminal rules, and Dora proximity.
    """
    tags: List[str] = []
    if tile34 in opp_river34:
        return 0.0, ['现物']

    # Copies potentially held by others (4 - total visible on board & our hand)
    rem_out = max(0, 4 - visible34[tile34])

    # With all copies visible, a closed opponent can still be missing this
    # terminal/honor for kokushi. A second exhausted orphan rules that out.
    kokushi = (tile34 in TERMINALS_AND_HONORS and not opp_melds and rem_out == 0
               and all(visible34[t] < 4 for t in TERMINALS_AND_HONORS
                       if t != tile34))

    # Honor tile (27..33) OR 1m/9m in 3-player mahjong (cannot form sequences)
    is_isolated_3p_man = (player_count == 3 and tile34 in (0, 8))
    if tile34 >= 27 or is_isolated_3p_man:
        kind_lbl = '幺九' if is_isolated_3p_man else '字牌'
        if rem_out == 0:
            if kokushi:
                return 1.0, ['留意国士无双']
            return 0.0, ['绝张(4见)']
        if rem_out == 1:
            base = 5.0
            tags.append(f'3枚见{kind_lbl}')
        elif rem_out == 2:
            base = 16.0
            tags.append(f'2枚见{kind_lbl}')
        elif rem_out == 3:
            base = 28.0
            tags.append(f'1枚见{kind_lbl}')
        else:
            base = 44.0
            tags.append(f'生牌{kind_lbl}')
        if tile34 in dora_set34:
            base += 12.0
            tags.append('宝牌')
        if opp_kita > 0:
            tags.append(f'拔北×{opp_kita}')
        return min(100.0, base), tags

    # Number tile (0..26)
    suit_base = (tile34 // 9) * 9
    n = (tile34 % 9) + 1  # 1..9

    # Check Suji against opponent's river
    left_suji = (n >= 4) and ((suit_base + (n - 4)) in opp_river34)
    right_suji = (n <= 6) and ((suit_base + (n + 2)) in opp_river34)

    if n in (1, 9):
        suji_safe = left_suji if n == 9 else right_suji
        if suji_safe:
            base = 13.0
            tags.append('外筋19')
        else:
            base = 38.0
            tags.append('无筋19')
    elif n in (2, 8):
        suji_safe = left_suji if n == 8 else right_suji
        if suji_safe:
            base = 18.0
            tags.append('筋28')
        else:
            base = 48.0
            tags.append('无筋28')
    elif n in (3, 7):
        suji_safe = left_suji if n == 7 else right_suji
        if suji_safe:
            base = 22.0
            tags.append('筋37')
        else:
            base = 58.0
            tags.append('无筋37')
    else:  # 4, 5, 6
        if left_suji and right_suji:
            base = 18.0
            tags.append('両筋456')
        elif left_suji or right_suji:
            base = 46.0
            tags.append('片筋456')
        else:
            base = 68.0
            tags.append('无筋456')

    # Check Kabe (Wall / No-Chance / One-Chance) on sequences containing n
    rem_suit = [max(0, 4 - visible34[suit_base + k]) for k in range(9)]
    seq_min_rem = []
    idx0 = n - 1
    if idx0 >= 2:
        seq_min_rem.append(min(rem_suit[idx0 - 2], rem_suit[idx0 - 1]))  # (n-2, n-1, n)
    if 1 <= idx0 <= 7:
        seq_min_rem.append(min(rem_suit[idx0 - 1], rem_suit[idx0 + 1]))  # (n-1, n, n+1)
    if idx0 <= 6:
        seq_min_rem.append(min(rem_suit[idx0 + 1], rem_suit[idx0 + 2]))  # (n, n+1, n+2)

    if all(r == 0 for r in seq_min_rem):
        # Complete Wall (No Chance) - can only lose to tanki / shanpon!
        if rem_out == 0:
            if kokushi:
                return 1.0, ['留意国士无双']
            return 0.0, ['绝张(4见)']
        base = min(base, 7.0 if rem_out == 1 else 11.0)
        tags.append('完全壁')
    elif all(r <= 1 for r in seq_min_rem):
        base *= 0.65
        tags.append('半壁(1-Chance)')

    if rem_out == 0:
        # Cannot lose to tanki/shanpon/ryanmen? Wait: ryanmen needs only neighbors, NOT tile34 itself!
        # Wait: if rem_out == 0 (all 4 in our hand/visible), opponent CAN STILL RON on ryanmen/kanchan/penchan!
        # Only tanki/shanpon are impossible. So do NOT return 0 for number tiles when rem_out == 0 unless complete wall!
        base *= 0.90

    # Dora / Red-5 / Dora-adjacent penalty
    if tile34 in dora_set34:
        base += 14.0
        tags.append('宝牌')
    elif is_aka:
        base += 6.0
        tags.append('赤宝牌')
    elif any(abs(tile34 - d) == 1 and (tile34 // 9 == d // 9) and d < 27 for d in dora_set34):
        base += 5.0
        tags.append('宝牌旁张')

    if opp_kita > 0:
        tags.append(f'拔北×{opp_kita}')

    return min(100.0, base), tags


_AUTO_RISK_MODEL = object()


def discard_risk(tile34, is_aka, board, visible34, dora_set34, *, details=None,
                 predictor=_AUTO_RISK_MODEL):
    opp_scores = []
    all_tags: List[str] = []
    weights = []

    active_opps = (1, 2) if board.player_count == 3 else (1, 2, 3)
    for p in active_opps:
        history = board.river_history(p)
        rv_set = {code_to_34(c) for c in history}
        rv_len = len(history)
        m_cnt = len(board.melds[p])
        is_r = board.riichi[p]
        opp_kita = board.kita[p] if p < len(board.kita) else 0
        d_p, tags_p = _single_opponent_danger(
            tile34, is_aka, rv_set, is_r, rv_len, m_cnt, visible34, dora_set34,
            opp_kita=opp_kita, player_count=board.player_count,
        )
        if is_r and tile34 in board.post_riichi_safe[p] and d_p:
            d_p, tags_p = 0., ['立直后通过']
        # Threat weight: Riichi = 1.0, active late/melded/kita player scales up
        if is_r:
            w = 1.0
        else:
            w = min(0.90, 0.18 + 0.025 * rv_len + 0.12 * m_cnt + 0.07 * opp_kita)
        opp_scores.append((d_p, w, p, tags_p, is_r))
        weights.append(w)

    if not opp_scores:
        return 0.0, [], 0

    # Combined threat: emphasize max weighted danger + weighted average across active opponents
    max_wd = max(d * w for d, w, _, _, _ in opp_scores)
    avg_wd = sum(d * w for d, w, _, _, _ in opp_scores) / max(1e-6, sum(weights))
    combined = 0.65 * max_wd + 0.35 * avg_wd

    # Pick informative tags from the highest-threat opponent (or '全员安牌' if all 0)
    if all(d == 0.0 for d, _, _, _, _ in opp_scores):
        all_tags = ['全员安牌']
    else:
        top = max(opp_scores, key=lambda x: (x[1] * x[0], x[4]))
        all_tags = list(top[3])
        if top[4]:
            all_tags.insert(0, '对立直')
    loss = 0.
    if predictor is _AUTO_RISK_MODEL:
        predictor = (risk_model.load(players=3, path=risk_model.SANMA_PATH)
                     if board.player_count == 3 and board.dora_indicators else
                     risk_model.load() if board.player_count == 4 and board.dora_indicators else None)
    source_name = 'ron3-selfplay-v1' if board.player_count == 3 else 'ron4-v1'
    for danger, weight, p, _, _ in opp_scores:
        exposure = .19 * weight ** 1.6 * (danger / 100.) ** 1.25
        value = estimated_ron_value(board, p, tile34, is_aka, dora_set34) if danger else 0
        source = 'rule'
        if predictor and danger:
            make_features = risk_model.sanma_features if board.player_count == 3 else risk_model.features
            row = make_features(board, p, tile34, is_aka, visible34, list(dora_set34), danger, value)
            exposure, value = risk_model.predict(predictor, row)
            source = source_name
        # Keep the model's rule_points input independent of table counters.
        # The discarder pays honba only, and never pays for a safe tile.
        if value:
            value += board.honba_points
        loss += exposure * value
        if details is not None:
            details.append(OpponentRisk(p, round(danger, 2), round(exposure, 6),
                                        int(value), round(exposure * value, 4), source))
    return round(combined, 2), all_tags, round(loss)


def evaluate_danger(tile34, is_aka, board, visible34, dora_set34):
    return discard_risk(tile34, is_aka, board, visible34, dora_set34)[:2]


def estimated_ron_value(board, p, tile34, is_aka, dora_set34):
    """Base ron cost before honba, shared with the risk training features."""
    seat = '东' if board.self_dealer else board.seat_wind
    winds = '东南西北'[:board.player_count]
    wind = winds[(winds.index(seat) + p) % len(winds)] if seat and seat in winds else ''
    honors = [31, 32, 33] + [27 + '东南西北'.index(w) for w in (wind, board.round_label[:1])
                             if w and w in '东南西北']
    # Membership is enough for danger, but repeated indicators stack in the payout.
    def dora_count(tile):
        return sum(d == tile for d in dora_set34)

    bonus = int(is_aka) + dora_count(tile34)
    if board.player_count == 3 and p < len(board.kita):
        bonus += board.kita[p] * (1 + dora_count(30))
    for group in board.melds[p]:
        tiles = list(map(code_to_34, group))
        if len(set(tiles)) == 1:
            bonus += honors.count(tiles[0])
        bonus += sum(map(dora_count, tiles)) + sum(map(is_aka5, group))
    base = 5200 if board.riichi[p] else 2200 + 350 * len(board.melds[p])
    return min(16000, base + 1300 * bonus) * (1.5 if wind == '东' else 1.)


def _estimate_hand_value(
    c13: List[int],
    board: BoardState,
    total_dora: int,
    fixed34: List[int],
    sh: int,
    num_melds: int,
) -> Tuple[float, int, List[str]]:
    """Estimate expected han, points, and yaku tags for the remaining 13-tile hand."""
    tags: List[str] = []
    han = 0.0

    # 1. Dora & Akadora remaining in hand (plus melds)
    if total_dora > 0:
        han += float(total_dora)
        tags.append(f'宝牌×{total_dora}')

    # 2. Menzen / Riichi potential
    if board.closed:
        han += 1.2  # Riichi + tsumo/ura potential
        tags.append('门清立直')

    # 3. Tanyao (断幺九)
    term_honor_cnt = sum(c13[i] for i in (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33))
    meld_has_term = any(
        code_to_34(c) in (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
        for grp in board.melds[0] for c in grp
    )
    if not meld_has_term:
        if term_honor_cnt == 0:
            han += 1.0
            tags.append('断幺九')
        elif term_honor_cnt <= 2:
            han += 0.35

    # 4. Yakuhai (三元牌 & 风牌)
    yakuhai_han = 0.0
    for z in board.value_honors():
        if c13[z] >= 3 or fixed34[z] >= 3:
            yakuhai_han += 1.0
        elif c13[z] == 2:
            yakuhai_han += 0.45
    if yakuhai_han > 0:
        han += yakuhai_han
        tags.append('役牌')

    # 5. Flush (清一色 / 混一色)
    suit_cnts = [sum(c13[s * 9:(s + 1) * 9]) for s in range(3)]
    honor_cnt = sum(c13[27:34])
    meld_suits = set()
    meld_has_honor = False
    for grp in board.melds[0]:
        for c in grp:
            idx = code_to_34(c)
            if idx >= 27:
                meld_has_honor = True
            else:
                meld_suits.add(idx // 9)
    max_suit_idx = max(range(3), key=lambda s: suit_cnts[s])
    other_suit_cnt = sum(suit_cnts[s] for s in range(3) if s != max_suit_idx)
    if len(meld_suits) <= 1 and (not meld_suits or max_suit_idx in meld_suits):
        if other_suit_cnt == 0:
            if honor_cnt == 0 and not meld_has_honor:
                han += 6.0 if board.closed else 5.0
                tags.append('清一色')
            else:
                han += 3.0 if board.closed else 2.0
                tags.append('混一色')
        elif other_suit_cnt <= 2:
            han += 0.8
            tags.append('一色倾向')

    # 6. Chiitoitsu (七对子)
    if num_melds == 0 and shanten_chiitoi(c13) <= max(1, sh):
        pairs = sum(1 for x in c13 if x >= 2)
        if pairs >= 4:
            han = max(han, 2.0 + total_dora)
            tags.append('七对子')

    han = max(1.0, han)
    # Approximate Ron/Tsumo points table (non-dealer)
    if han < 1.5:
        pts = 1000
    elif han < 2.5:
        pts = 2000
    elif han < 3.5:
        pts = 3900
    elif han < 4.5:
        pts = 7700
    elif han < 6.0:
        pts = 8000
    elif han < 8.0:
        pts = 12000
    elif han < 11.0:
        pts = 16000
    else:
        pts = 24000
    return round(han, 1), pts + board.honba_points + 1000 * board.riichi_sticks, tags


def _next_waits(c13, uk_tiles, num_melds, p_cnt, fixed34, visible34, rules, closed):
    # Expected tenpai ukeire on next draw
    weighted_next = 0.0
    productive = []
    for t, rem in uk_tiles:
        c13[t] += 1
        # Best discard after drawing t (check if discarding d2 leaves tenpai before counting waits)
        best_next_uk = 0
        for d2 in range(34):
            if c13[d2] > 0:
                c13[d2] -= 1
                if calc_shanten(c13, num_melds, fixed34, p_cnt) == 0:
                    # The simulated draw consumes a copy, even if discarded again.
                    waits = winning_tiles(c13, num_melds, p_cnt, fixed34)
                    if not closed:
                        waits = [w for w in waits if visible34[w] + int(w == t) < 4
                                 and rules.score(tuple(c13), w).points]
                    uk2 = sum(max(0, 4 - visible34[w] - int(w == t)) for w in waits)
                    if uk2 > best_next_uk:
                        best_next_uk = uk2
                c13[d2] += 1
        c13[t] -= 1
        if best_next_uk:
            productive.append((t, rem))
        weighted_next += rem * best_next_uk
    uk_tiles = productive
    uk = sum(n for _, n in uk_tiles)
    two_step = weighted_next / max(1, uk)
    return uk, uk_tiles, two_step


def _ready_value(rules, hand, live, closed, *, can_ron=True):
    # Only tsumo is guaranteed to be a yaku in a closed, undeclared hand.
    state = tuple(hand)
    total = sum(n for _, n in live)
    if not total:
        return 0., 0, [], 0, 0
    tsumo = dama = riichi = han = 0
    tags = set()
    for t, n in live:
        value = rules.score(state, t)
        tsumo += n * value.points
        han += n * value.han
        tags.update(value.tags)
        if not can_ron:
            continue
        if not rules.riichi:
            dama += n * rules.score(state, t, tsumo=False).points
        if closed:
            riichi += n * rules.score(state, t, tsumo=False, riichi=True).points
    return (round(han / total, 1), round(tsumo / total), sorted(tags),
            round(dama / total), round(riichi / total))


def recommend_discards(board: BoardState) -> RecommendationResult:
    p_cnt = 3 if board.player_count == 3 else 4
    num_melds = len(board.melds[0])
    dora_tiles34 = [dora_indicator_to_dora34(ind, player_count=p_cnt) for ind in board.dora_indicators]
    visible34 = build_visible34(board)
    predictor = (risk_model.load(players=3, path=risk_model.SANMA_PATH)
                 if p_cnt == 3 and board.dora_indicators else
                 risk_model.load() if board.dora_indicators else None)

    hand_counts34 = [0] * 34
    for c in board.hand:
        hand_counts34[code_to_34(c)] += 1

    fixed34 = board.fixed_counts()
    # Repeated indicators stack, also on red fives and in exposed sets.
    conf_dora = sum(is_aka5(c) for c in board.hand) + sum(is_aka5(c) for g in board.melds[0] for c in g)
    conf_dora += sum(hand_counts34[d] + fixed34[d] for d in dora_tiles34)
    if p_cnt == 3:
        conf_dora += board.kita[0]
    conf_yakuhai = sum(hand_counts34[z] >= 3 or fixed34[z] >= 3 for z in board.value_honors())
    declared = board.closed and board.riichi[0]
    confirmed_han = conf_dora + conf_yakuhai + int(declared)

    # Handle both 14-tile (3k+2, discard turn) and 13-tile (3k+1, waiting) gracefully
    cur_sh = calc_shanten(hand_counts34, num_melds, fixed34, p_cnt)
    kita_note = '手牌含北，需比较拔北与保留后的牌型' if (p_cnt == 3 and '4z' in board.hand) else ''

    if len(board.hand) % 3 != 2:
        # Not discard turn (e.g. 13 tiles): still compute current shanten & ukeire for display
        rules = Rules.from_board(board)
        sh, uk, uk_tiles = calc_ukeire(hand_counts34, num_melds, visible34, cur_sh, p_cnt,
                                       fixed34, None if board.closed else rules)
        if sh == 1:
            uk, uk_tiles, _ = _next_waits(hand_counts34, uk_tiles, num_melds, p_cnt, fixed34,
                                           visible34, rules, board.closed)
        route, progress, live = _open_progress(board, hand_counts34, visible34, sh, uk, uk_tiles)
        uk, uk_tiles = (progress, live) if route == sh else (0, [])
        if sh == 0:
            ready_han, points, _, _, _ = _ready_value(rules, hand_counts34, uk_tiles, board.closed,
                                                      can_ron=False)
        else:
            ready_han, points, _ = _estimate_hand_value(hand_counts34, board, conf_dora, fixed34, sh, num_melds)
        if not board.closed and not uk:
            ready_han = points = confirmed_han = 0
        note = f'当前手牌共 {len(board.hand)} 张（非摸打切牌回合），当前向听：{format_shanten(sh)}，有效进张 {uk} 枚'
        if kita_note:
            note = f'{note}；{kita_note}'
        return RecommendationResult(
            current_shanten=sh, current_ukeire=uk, current_points=points,
            route_shanten=route, route_ukeire=progress,
            efficiency_best=None,
            defense_best=None,
            balanced_best=None,
            points_best=None,
            eff_points_best=None,
            def_points_best=None,
            candidates=[],
            dora_tiles34=dora_tiles34,
            visible34=visible34,
            can_riichi=False,
            confirmed_han=confirmed_han,
            expected_han_range=f'{ready_han:g}番' if points else '无有效进张',
            summary_note=note,
        )

    raw_evals: List[CandidateEval] = []
    self_river34 = {code_to_34(c) for c in board.river_history(0)}
    # After riichi only the drawn tile can be discarded. Keep red fives distinct.
    candidate_codes = board.hand[-1:] if declared else dict.fromkeys(board.hand)

    for code in candidate_codes:
        idx = code_to_34(code)
        aka = is_aka5(code)
        c13 = list(hand_counts34)
        c13[idx] -= 1

        rules = Rules.from_board(board, code)
        sh, uk, uk_tiles = calc_ukeire(c13, num_melds, visible34, None, p_cnt,
                                       fixed34, None if board.closed else rules)

        # Even a dead side of a multi-sided wait causes furiten. The tile we are
        # about to discard will also be in our river when the next player acts.
        furiten = sh == 0 and bool(winning_tiles(c13, num_melds, p_cnt, fixed34) & (self_river34 | {idx}))

        # 2-step / good-shape tiebreaker
        two_step = 0.0
        if sh == 0:
            # Prefer non-furiten and wider wait
            two_step = float(uk) * (0.25 if furiten else 1.0)
        elif sh == 1 and uk > 0:
            uk, uk_tiles, two_step = _next_waits(c13, uk_tiles, num_melds, p_cnt, fixed34,
                                                  visible34, rules, board.closed)
        else:
            # Slight preference for keeping middle tiles / connected shapes
            two_step = float(uk)

        route, progress, live = _open_progress(board, c13, visible34, sh, uk, uk_tiles)
        uk, uk_tiles = (progress, live) if route == sh else (0, [])
        if sh > 1:
            two_step = float(uk)
        # Dora & Aka retention bonus (higher = better to KEEP, i.e., penalty to discard)
        is_kita_north = (p_cnt == 3 and code == '4z')
        dora_count = dora_tiles34.count(idx)
        dora_lost = (1.5 if aka else 0.0) + 2.0 * (dora_count + int(is_kita_north))

        risks = []
        danger, d_tags, deal_in_points = discard_risk(
            idx, aka, board, visible34, dora_tiles34, details=risks, predictor=predictor)
        if is_kita_north:
            d_tags = list(d_tags) + ['可拔北(+1宝牌)']

        # Pure efficiency score (higher is better)
        furiten_pen = -25.0 if furiten else 0.0
        eff_score = -route * 1000.0 + progress * 10.0 + two_step * 0.45 - dora_lost * 2.5 + furiten_pen

        dama = riichi = 0
        if sh == 0:
            est_han, est_points, yaku_tags, dama, riichi = _ready_value(
                rules, c13, uk_tiles, board.closed, can_ron=not furiten)
            retained = conf_dora - int(aka) - dora_count
            if retained:
                yaku_tags.append(f'宝牌×{retained}')
        else:
            est_han, est_points, yaku_tags = _estimate_hand_value(
                c13, board, conf_dora - int(aka) - dora_count, fixed34, sh, num_melds
            )
        if not board.closed and not uk:
            est_han, est_points = 0., 0
            yaku_tags = ['需改形或补役']
        points_score = est_points - route * 1400.0 + progress * 35.0 - (1500.0 if furiten else 0.0)
        eff_points_score = eff_score + est_points * 0.08
        def_points_score = est_points * 0.06 - danger * 18.0 - deal_in_points * 0.010 - route * 220.0

        raw_evals.append(CandidateEval(
            code=code,
            idx34=idx,
            shanten=sh, route_shanten=route, route_ukeire=progress,
            ukeire=uk,
            ukeire_tiles=uk_tiles,
            two_step_score=round(two_step, 2),
            furiten=furiten,
            danger=danger,
            danger_tags=d_tags,
            eff_score=round(eff_score, 2),
            balanced_score=0.0,
            est_han=est_han,
            est_points=est_points,
            points_score=round(points_score, 1),
            eff_points_score=round(eff_points_score, 1),
            def_points_score=round(def_points_score, 1),
            yaku_tags=yaku_tags, dama_points=dama, riichi_points=riichi,
            deal_in_points=deal_in_points,
            opponent_risks=risks,
        ))

    if not raw_evals:
        return RecommendationResult(
            cur_sh, None, None, None, None, None, None, [], dora_tiles34, visible34,
            can_riichi=False, summary_note=kita_note
        )

    best_sh = min(e.route_shanten for e in raw_evals)
    active_opps = (1, 2) if p_cnt == 3 else (1, 2, 3)
    any_riichi = any(board.riichi[p] for p in active_opps)
    max_turn = max((len(board.river_history(p)) for p in active_opps), default=0)
    early_tenpai = (p_cnt == 3 and best_sh == 0 and not any_riichi and max_turn <= 7
                    and all(len(board.melds[p]) < 2 for p in active_opps))

    # Adaptive defense weight for Balanced (牌效+防御)
    if any_riichi:
        def_w = 0.55 if best_sh == 0 else (1.05 if best_sh == 1 else 1.45)
    elif early_tenpai:
        def_w = 0.12
    else:
        def_w = 0.25 + min(0.45, max_turn * 0.025)

    def wait_value(e: CandidateEval) -> float:
        # A furiten wait keeps its self-draw value, but gains no extra ron opportunities.
        return e.route_ukeire * (2.4 if early_tenpai and not e.furiten else 1.4)

    best_wait_value = max(wait_value(e) for e in raw_evals if e.route_shanten == best_sh)
    for e in raw_evals:
        sh_loss = (e.route_shanten - best_sh) * 32.0
        uk_loss = best_wait_value - wait_value(e) if e.route_shanten == best_sh else 0.0
        is_kita_north = (p_cnt == 3 and e.code == '4z')
        dora_pen = (3.5 if is_aka5(e.code) else 0.0) + 5.0 * (dora_tiles34.count(e.idx34) + int(is_kita_north))
        fur_pen = 18.0 if e.furiten else 0.0
        if e.route_shanten == 0 and e.ukeire == 0:
            fur_pen = 36.0
        shape_bonus = min(8.0, e.two_step_score * 0.25)
        e.balanced_score = round(100.0 - sh_loss - uk_loss - dora_pen - fur_pen + shape_bonus - def_w * e.danger, 2)

    eff_best = max(raw_evals, key=lambda e: (e.eff_score, -e.danger))
    def_best = min(raw_evals, key=lambda e: (e.danger, e.shanten, -e.ukeire, -e.eff_score))
    bal_best = max(raw_evals, key=lambda e: (e.balanced_score, e.eff_score))
    pts_best = max(raw_evals, key=lambda e: (e.points_score, e.est_points, e.eff_score))
    eff_pts_best = max(raw_evals, key=lambda e: (e.eff_points_score, e.eff_score))
    def_pts_best = max(raw_evals, key=lambda e: (e.def_points_score, -e.danger, e.est_points))

    # The game prompt remains necessary even with a live wait.
    tenpai_cands = [e for e in raw_evals if e.shanten == 0 and e.ukeire > 0 and not e.furiten]
    can_riichi = (board.closed and not board.riichi[0] and bool(tenpai_cands)
                   and (not board.scores or board.scores[0] >= 1000)
                   and (board.wall_remaining is None or board.wall_remaining >= p_cnt))
    riichi_eff_best = None
    riichi_def_best = None
    riichi_pts_best = None
    if can_riichi:
        riichi_eff_best = max(tenpai_cands, key=lambda e: (e.ukeire, -int(e.furiten), e.eff_score, -e.danger))
        riichi_def_best = min(tenpai_cands, key=lambda e: (e.danger, int(e.furiten), -e.ukeire))
        riichi_pts_best = max(tenpai_cands, key=lambda e: (e.est_points, e.ukeire, -int(e.furiten)))

    candidates_sorted = sorted(raw_evals, key=lambda e: (-e.balanced_score, -e.eff_score))

    best_han_est = max((e.est_han for e in raw_evals), default=1.0)
    min_han = max(1, confirmed_han + int(board.closed and cur_sh <= 1 and not board.riichi[0]))
    max_han = max(min_han + 1, int(round(best_han_est)) + (2 if board.closed else 1))
    expected_han_range = f'{min_han}~{max_han}番'
    if not board.closed and not any(e.ukeire for e in raw_evals):
        confirmed_han, expected_han_range = 0, '需改形或补役'
    elif best_sh == 0:
        ready = [e.est_han for e in raw_evals if e.shanten == 0 and e.ukeire]
        if ready:
            expected_han_range = f'{min(ready):g}~{max(ready):g}番'

    return RecommendationResult(
        current_shanten=cur_sh,
        efficiency_best=eff_best,
        defense_best=def_best,
        balanced_best=bal_best,
        adaptive_best=bal_best,
        defense_weight=def_w,
        points_best=pts_best,
        eff_points_best=eff_pts_best,
        def_points_best=def_pts_best,
        candidates=candidates_sorted,
        dora_tiles34=dora_tiles34,
        visible34=visible34,
        can_riichi=can_riichi,
        riichi_eff_best=riichi_eff_best,
        riichi_def_best=riichi_def_best,
        riichi_points_best=riichi_pts_best,
        confirmed_han=confirmed_han,
        expected_han_range=expected_han_range,
        summary_note=kita_note,
    )
