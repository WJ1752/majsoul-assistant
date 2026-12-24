"""Minimum ordinary hand payments to pass the next higher score."""
from functools import lru_cache

from mahjong.constants import EAST, SOUTH
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.hand_calculating.scores import ScoresCalculator

from screen_events import dealer
from tile_codes import WINDS


@lru_cache(maxsize=64)
def _payments(players, banker, tsumo, honba, sticks):
    config = HandConfig(is_tsumo=tsumo, player_wind=EAST if banker else SOUTH,
                        tsumi_number=honba, kyoutaku_number=sticks,
                        options=OptionalRules(is_three_player=players == 3))
    # Standard payment ladder through single yakuman. Pinfu tsumo starts at
    # two han, and a self-drawn seven pairs hand has at least three han.
    hands = [(han, fu) for han in range(1, 5) for fu in range(30, 111, 10)
             if not (tsumo and han == 1 and fu == 110)]
    hands += [(han, 25) for han in range(3 if tsumo else 2, 5)]
    if tsumo:
        hands += [(han, 20) for han in range(2, 5)]
    hands += [(han, 30) for han in (5, 6, 8, 11, 13)]
    result = set()
    for han, fu in hands:
        cost = ScoresCalculator.calculate_scores(han, fu, config)
        result.add((cost['total'], cost['main'] + cost['main_bonus'],
                    cost['additional'] + cost['additional_bonus']))
    return sorted(result)


def placement_text(board, match):
    """Show the minimum gain including bonuses, without assuming a tie breaker."""
    players, scores = board.player_count, match.scores
    if len(scores) != players:
        return '升位条件待点数确认'
    target = min((s for s in scores if s > scores[0]), default=None)
    if target is None:
        return '并列最高分 · 和牌可独占首位' if scores.count(scores[0]) > 1 else '当前领先'
    gap = target - scores[0]
    names = ('自家', '下家', '上家') if players == 3 else ('自家', '下家', '对家', '上家')
    seats = [i for i, score in enumerate(scores) if score == target]
    rivals = '或'.join(names[i] for i in seats)
    east = dealer(board) if board.seat_wind in tuple(WINDS[:players]) else None
    banker = east == 0 if east is not None else match.dealer
    if banker is None:
        banker = board.self_dealer
    if banker is None:
        return f'超越{rivals}需净追超过 {gap:,} 点 · 庄闲未确认'

    def minimum(tsumo, payer):
        for cost in _payments(players, banker, tsumo, board.honba, board.riichi_sticks):
            if cost[0] + (cost[payer] if payer else 0) > gap:
                return f'{cost[0]:,}'
        return '超单倍役满'

    direct = f'直击{rivals} {minimum(False, 1)}'
    if len(seats) < players - 1:
        direct += f' · 荣和他家 {minimum(False, 0)}'
    # Passing either of two tied opponents suffices for one place.
    if not banker and east is None:
        draw = f'自摸 {minimum(True, 2)}（按目标为闲家）'
    else:
        draw = f'自摸 {minimum(True, 1 if east in seats else 2)}'
    sticks = f'供托{board.riichi_sticks}' if board.score_sticks is not None or board.riichi_sticks else '供托按0'
    return f'升位最低收入（同分不算 · 按{board.honba}本场 · {sticks}）\n{direct} · {draw}'
