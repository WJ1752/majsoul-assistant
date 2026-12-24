"""Player-facing table summaries from the current public observation."""
from collections import Counter

from mahjong_engine import TILE_CN, code_to_34, code_to_cn, dora_indicator_to_dora34, is_aka5


def _dora_text(board):
    doras = [dora_indicator_to_dora34(code, board.player_count) for code in board.dora_indicators]
    hand = Counter(map(code_to_34, board.hand))
    fixed = board.fixed_counts()
    red = sum(map(is_aka5, board.hand)) + sum(is_aka5(c) for group in board.melds[0] for c in group)
    if doras:
        names = ' '.join(TILE_CN[i] for i in doras)
        held = sum(hand[i] + fixed[i] for i in doras)
        text = f'宝牌 {names} · 持有计{held}番'
    else:
        text = '宝牌未识别'
    text += f' · 赤{red}'
    if board.player_count == 3:
        text += f' · 拔北{board.kita[0]}'
    return text


def _gaps(scores):
    if not scores:
        return '点差未识别'
    own = scores[0]
    parts = ['同分并列'] if own in scores[1:] else []
    above = [s - own for s in scores if s > own]
    below = [own - s for s in scores if s < own]
    if above:
        parts.append(f'距上一位 {min(above):,}')
    if below:
        parts.append(f'领先下一位 {min(below):,}')
    return ' · '.join(parts)


def table_details(board, match, candidate):
    names = ('自家', '下家', '上家') if board.player_count == 3 else ('自家', '下家', '对家', '上家')
    scores = match.scores if len(match.scores) == board.player_count else ()
    risks = {r.seat: r.danger for r in candidate.opponent_risks} if candidate else {}
    rows = []
    for i, name in enumerate(names):
        history = board.river_history(i)
        state = f'{len(history)}弃 {len(board.melds[i])}副露'
        if board.kita[i]:
            state += f' 拔北{board.kita[i]}'
        if board.riichi[i]:
            state += ' 立直'
        detail = '—'
        if i:
            safe = set(map(code_to_34, history))
            if board.riichi[i]:
                safe.update(board.post_riichi_safe[i])
            tiles = [code_to_cn(c) for c in dict.fromkeys(board.hand) if code_to_34(c) in safe]
            detail = '现物 ' + (' '.join(tiles) or '—')
            if i in risks:
                detail = f'估计危险度 {risks[i]:.0f}/100 · {detail}'
        rows.append((name, f'{scores[i]:,}' if scores else '—', state, detail))
    return rows, _dora_text(board), _gaps(scores)
