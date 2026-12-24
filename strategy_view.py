"""Read-only strategy notes. Hypothetical calls use rule scores, never actor input."""
from collections import Counter
from dataclasses import replace

from autoplay import (
    _call_options, _discard_after_call, _replacements, _take_from_river,
    compatible_buttons, offered_tile, valid_hand,
)
from mahjong_engine import code_to_cn, recommend_discards


CALL_PROMPTS = {'chi', 'pon', 'kan', 'kita'}


def _approach(board, advice, record, match):
    if record and record.action.kind in ('ron', 'tsumo', 'abort'):
        return record.action.label
    if board.riichi[0]:
        return '已立直 · 手牌锁定，留意和牌提示'
    if record and record.action.kind == 'riichi':
        return '进攻 · 立直后不能自由换牌防守'
    candidate = record.candidate if record and record.action.kind == 'discard' else None
    if advice.candidates and not candidate:
        return '待选牌 · 确认切牌后再判断攻守'
    sh = candidate.route_shanten if candidate else advice.route_shanten
    draws = candidate.route_ukeire if candidate else advice.route_ukeire
    ready = sh == 0 and draws > 0
    opponents = sum(board.riichi[1:board.player_count])
    if opponents:
        if not draws or sh >= 2:
            return f'偏守 · {opponents}家立直，手牌较慢，优先核对共同现物'
        if ready:
            return f'均衡 · {opponents}家立直，保听时比较打点与放铳损失'
        return f'偏守 · {opponents}家立直，优先用现物维持一向听'
    if not draws or sh >= 99:
        return '调整牌形 · 暂无有效进张，注意保留安全牌'
    if match.remaining in (0, 1) and len(match.scores) == board.player_count:
        if match.scores[0] > max(match.scores[1:]):
            return '保位 · 终盘领先，优先低风险推进'
        if sh <= 1 and match.scores[0] < max(match.scores[1:]):
            return '争位 · 终盘接近和牌，对照升位所需打点'
    if max(map(len, board.melds[1:board.player_count])) >= 2:
        return '均衡 · 对手已有多组副露，注意牌河与现物'
    if sh <= 1:
        return f'进攻 · 有役路线{"已听牌" if ready else "一向听"}，保留{draws}枚有效进张'
    return '均衡 · 扩大进张，保留安全牌'


def _position(sh, draws, points):
    if sh >= 99:
        return '未找到有役路线'
    shape = f'{sh}向听' if sh else '听牌'
    value = f'{points:,}点' if points else '估点未知'
    return f'{shape} / {draws}枚 / {value}'


def _call_text(board, advice, action, buttons, session):
    drawing = len(board.hand) % 3 == 2
    offered = action.called or offered_tile(board, buttons, session.planner.last_discard_seat)
    if not drawing and not offered:
        return '来牌未确认，暂不估算鸣牌收益'
    before = _position(advice.route_shanten, advice.route_ukeire, advice.current_points)
    if not drawing and not board.riichi[0] and action.kind in ('skip', 'chi', 'pon'):
        previews = []
        for call in _call_options(board, offered, buttons):
            if action.kind != 'skip' and (call.kind != action.kind or
                                          Counter(call.consume) != Counter(action.consume)):
                continue
            hand = board.hand.copy()
            for code in call.consume:
                hand.remove(code)
            groups = board.melds[0] + [[*call.consume, offered]]
            source = _take_from_river(board, offered, call.kind == 'chi')
            after = replace(source, hand=hand, melds=[groups, *board.melds[1:]])
            if not valid_hand(after):
                continue
            best, rank = _discard_after_call(recommend_discards(after), call, session.settings)
            if best:
                previews.append((rank, call, best))
        if previews:
            _, call, best = max(previews, key=lambda p: p[0])
            pair = '、'.join(map(code_to_cn, call.consume))
            result = _position(best.route_shanten, best.route_ukeire, best.est_points)
            note = ' · 失去门清，不能立直' if board.closed else ''
            if best.furiten:
                note += ' · 舍牌振听'
            return (f'规则试算 · 不鸣 {before}\n'
                    f'用{pair}{call.label}{code_to_cn(offered)}后切{code_to_cn(best.code)} → {result}{note}')
    if action.kind in ('kan', 'kita', 'skip', 'discard') and buttons & {'kan', 'kita'}:
        for move, after in _replacements(board, offered, drawing, buttons, session.settings):
            if action.kind in ('kan', 'kita'):
                if move.kind != action.kind or Counter(move.consume) != Counter(action.consume):
                    continue
            elif board.riichi[0]:
                continue  # The prompt alone cannot identify a legal locked-hand replacement.
            result = recommend_discards(after)
            value = _position(result.route_shanten, result.route_ukeire, result.current_points)
            title = '拔北' if move.kind == 'kita' else '杠' + code_to_cn(move.consume[0])
            note = ' · 不含新宝牌' if move.kind == 'kan' else ''
            if board.closed and not after.closed:
                note += ' · 失去门清'
            base = '' if drawing else f'不鸣 {before}\n'
            return f'规则试算 · {base}{title}补牌前 {value}{note}'
    return '鸣牌组合未确认，暂不估算'


def strategy_text(board, advice, record, session):
    """Return a concise rule-based stance and, for confirmed prompts, a call comparison."""
    planner = session.planner
    stance = _approach(board, advice, record, planner.match)
    prompts = set(session.prompts) & CALL_PROMPTS
    if not prompts or not record or record.action.kind not in CALL_PROMPTS | {'skip', 'discard'}:
        return stance, ''
    prompts = compatible_buttons(board, prompts)
    if not prompts:
        return stance, ''
    effective = replace(board, round_label=board.round_label or planner.round_label,
                        seat_wind=board.seat_wind or planner.seat_wind, scores=list(planner.match.scores))
    return stance, _call_text(effective, advice, record.action, prompts, session)
