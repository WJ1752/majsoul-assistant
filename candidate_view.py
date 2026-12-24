"""Player-facing details from the current rules and legal policy results."""
from autoplay import counts
from hand_rules import Rules
from mahjong_engine import (
    TILE_CN, _next_waits, _open_progress, _ready_value, calc_ukeire, code_to_34,
    code_to_cn, winning_tiles,
)


def _selected(record):
    if record and record.action.kind in ('discard', 'riichi'):
        return record.candidate


def candidate_rows(advice, record):
    selected = _selected(record)
    if not selected or selected.policy_probability is None:
        return []
    # The actor sets a probability only for legal moves of the chosen kind.
    legal = [c for c in advice.candidates if c.policy_probability is not None]
    if not any(c.code == selected.code for c in legal):
        return []
    rows = []
    for c in sorted(legal, key=lambda c: -c.policy_probability)[:3]:
        shape = '听牌' if not c.shanten else f'{c.shanten}向听'
        if c.route_shanten != c.shanten:
            shape = '需补役' if c.route_shanten >= 99 else f'有役{c.route_shanten}向听'
        rows.append((code_to_cn(c.code), f'{c.policy_probability:.1%}', shape,
                     f'{c.route_ukeire}枚', f'{c.est_points:,}' if c.est_points else '—',
                     f'{c.deal_in_points:,}'))
    return rows


def _ron_text(board, dama, riichi):
    if board.riichi[0]:
        return f'立直荣和约 {riichi:,} 点' if riichi else '—'
    if not board.closed:
        return f'荣和约 {dama:,} 点' if dama else '—'
    quiet = f'默听 {dama:,}' if dama else '默听无役'
    return f'荣和估点 · {quiet} / 立直 {riichi:,}' if riichi else '—'


def _progress(board, advice, hand, sh, rules):
    melds, players = len(board.melds[0]), board.player_count
    visible, fixed = advice.visible34, board.fixed_counts()
    _, total, tiles = calc_ukeire(hand, melds, visible, sh, players, fixed, None if board.closed else rules)
    # The next-draw filter only removes tiles. Skip its full search when the
    # engine's filtered count already agrees with every shape improvement.
    if sh == 1 and total and total != advice.current_ukeire:
        total, tiles, _ = _next_waits(hand, tiles, melds, players, fixed, visible, rules, board.closed)
    return _open_progress(board, hand, visible, sh, total, tiles)[2]


def hand_details(board, advice, record):
    c = _selected(record)
    hand = counts(board.hand)
    waits = ()
    if c:
        sh, route = c.shanten, c.route_shanten
        hand[c.idx34] -= 1
        tiles = c.ukeire_tiles
        if route != sh:
            tiles = _open_progress(board, hand, advice.visible34, sh, 0, [])[2]
        tags, han = c.yaku_tags, f'{c.est_han:g}番' if c.est_points else ''
        dama, riichi, furiten = c.dama_points, c.riichi_points, c.furiten
    elif len(board.hand) + 3 * len(board.melds[0]) == 13:
        sh, route = advice.current_shanten, advice.route_shanten
        rules = Rules.from_board(board)
        tiles = _progress(board, advice, hand, sh, rules)
        tags, han = [], advice.expected_han_range if advice.current_points else ''
        furiten = False
        dama = riichi = 0
    else:
        return '—', '—', '—'

    if sh == 0:
        waits = winning_tiles(hand, len(board.melds[0]), board.player_count, board.fixed_counts())
        if not c:
            furiten = not waits.isdisjoint(map(code_to_34, board.river_history(0)))
            if not route:
                _, _, tags, dama, riichi = _ready_value(rules, hand, tiles, board.closed, can_ron=not furiten)

    live = dict(tiles)
    if route == sh == 0:
        live.update((i, 0) for i in waits if advice.visible34[i] >= 4)
    title = '切后' if c else '当前'
    if route != sh:
        title += '有役路线'
    detail = '  '.join(f'{TILE_CN[i]}×{n}' for i, n in sorted(live.items()))
    progress = f'{title} {len(tiles)}种{sum(live.values())}枚  {detail}'.rstrip()
    # Tags can come from different winning tiles. The han estimate is an average.
    value = ('预计自摸' if sh == 0 else '预计') + han if han else '—'
    if tags and han:
        value += ' · ' + ' / '.join(tags)

    notes = []
    if furiten:
        notes.append('舍牌振听，不能荣和')
    if route >= 99:
        notes.append('未找到有役路线')
    elif route != sh:
        notes.append('需改形或补役')
    elif sh == 0:
        if any(advice.visible34[i] < 4 and i not in live for i in waits):
            notes.append('已排除无役听牌')
        if not tiles and all(advice.visible34[i] >= 4 for i in waits):
            notes.append('听牌已全部可见')
        elif tiles and not furiten:
            notes.append(_ron_text(board, dama, riichi))
    return progress, value, ' · '.join(notes) or '—'
