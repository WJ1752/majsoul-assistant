"""One foreground autoplay session. Capture and input are injected for offline replay."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from time import monotonic, sleep
from typing import Callable

import numpy as np
from adaptive import Planner
from match_state import RoundTracker
from table_context import ScoreTracker

from action_recognizer import ActionRecognizer, center, discard_box, picker_point
from autoplay import (Action, Settings, _can_ron, _replacements, _wait_for_win, compatible_buttons,
                      decide, offered_tile, valid_hand)
from board_recognizer import BoardRecognizer, RecognitionResult
from mahjong_engine import CandidateEval, build_visible34, code_to_34, recommend_discards
from review_export import ReviewExport
from overlay import markers
from screen_events import IncompleteBoard
from settlement import detect_settlement


RESULT_PHASES = {'hand': '单局结算', 'ranking': '整场结算 · 排名',
                 'rank': '整场结算 · 段位', 'rewards': '整场结算 · 奖励'}


@dataclass
class Pending:
    action: Action
    rec: RecognitionResult
    shape: tuple
    start: float
    picked: bool = False
    pick_point: tuple | None = None
    pick_retry: bool = False


@dataclass(frozen=True)
class DecisionRecord:
    key: tuple
    action: Action
    status: str
    candidate: CandidateEval | None
    depth: int
    samples: int


@dataclass(frozen=True)
class DiscardAttempt:
    action: Action
    river: tuple[str, ...]
    shape: tuple
    boxes: list
    retried: bool


@dataclass(frozen=True)
class ButtonAttempt:
    action: Action
    key: tuple
    shape: tuple
    boxes: list
    point: tuple
    board_key: tuple
    retried: bool


def defensive_discard(board, advice, choices) -> Action | None:
    """Prefer a legal safe discard over a costly push into riichi, before declaring."""
    if board.riichi[0] or not choices or choices[0][0].kind not in ('discard', 'riichi'):
        return None
    move = choices[0][0]
    candidates = {c.code: c for c in advice.candidates}
    push = candidates.get(move.tile)
    if not push:
        return None
    # Exposure is per opponent. Never combine one player's likelihood with
    # another's hand value, or interpret the UI's danger score as a probability.
    cost = max((r.ron_points for r in push.opponent_risks
                if board.riichi[r.seat] and r.exposure >= .09), default=0)
    if cost < 7700:
        return None
    if push.shanten == 0 and push.ukeire and not push.furiten:
        points = push.riichi_points if move.kind == 'riichi' else push.dama_points
        if push.ukeire >= 6 and points >= cost:
            return None
        if (board.rounds_to_all_last == 0 and len(board.scores) == board.player_count
                and board.scores[0] < min(board.scores[1:])):
            return None
    # The actor already filtered for legality (including kuikae and red fives).
    # Preserve model preference among discards safe against every opponent.
    for action, _ in choices:
        if action.kind != 'discard' or action.tile == move.tile:
            continue
        candidate = candidates.get(action.tile)
        if (candidate and len(candidate.opponent_risks) == board.player_count - 1
                and all(r.danger == 0 for r in candidate.opponent_risks)):
            return action
    return None


def table_key(board):
    return (board.player_count, tuple(map(tuple, board.rivers)), tuple(board.riichi),
            tuple(board.kita), tuple(board.dora_indicators),
            tuple(tuple(map(tuple, groups)) for groups in board.melds),
            tuple(getattr(board, 'scores', ()) or ()),
            getattr(board, 'self_dealer', None),
            getattr(board, 'rounds_to_all_last', None), board.round_label, board.wall_remaining,
            board.seat_wind, tuple(board.concealed_kans))


def _checked_buttons(board, hits):
    buttons = compatible_buttons(board, set(hits))
    # A cropped Skip glyph is only evidence alongside a legal Pon. A hidden
    # Ron could otherwise be lost by either passing or calling.
    if 'skip' in buttons and hits['skip'].partial and 'ron' not in buttons:
        if buttons != {'pon', 'skip'} or not offered_tile(board, buttons) or _can_ron(board, ''):
            return None
    return buttons


def _same_hand(boxes, other):
    if len(boxes) != len(other) or not boxes:
        return False
    for a, b in zip(boxes, other):
        if a.label != b.label or min(a.score, b.score) < 0.51:
            return False
        if abs(center(a)[0] - center(b)[0]) > (a.box[2] - a.box[0]) * 0.22:
            return False
        if abs(center(a)[1] - center(b)[1]) > (a.box[3] - a.box[1]) * 0.30:
            return False
    return True


def _restore_faces(image: np.ndarray, boxes) -> np.ndarray:
    # The client dims tiles that cannot be played during riichi selection.
    result = image.copy()
    for box in boxes:
        l, t, r, b = box.box
        face = result[t:b, l:r]
        white = float(np.percentile(face[::4, ::4], 90))
        if 50 < white < 205:
            face[:] = np.minimum(255, face.astype(np.float32) * (235 / white))
    return result


def _confirmed_call(pending, board):
    """Recover the actual called tile even when the river was obscured before calling."""
    before = pending.rec.board
    used = Counter(before.hand) - Counter(board.hand)
    if sum(used.values()) != 2 or len(before.hand) != len(board.hand) + 2:
        return None
    old = Counter(tuple(sorted(group)) for group in before.melds[0])
    new = Counter(tuple(sorted(group)) for group in board.melds[0])
    added = list((new - old).elements())
    if old - new or len(added) != 1 or len(added[0]) != 3 or not used <= Counter(added[0]):
        return None
    called, = (Counter(added[0]) - used).elements()
    triplet = len(set(map(code_to_34, added[0]))) == 1
    if triplet != (pending.action.kind == 'pon'):
        return None
    if pending.action.consume and (used != Counter(pending.action.consume) or called != pending.action.called):
        return None
    return Action(pending.action.kind, consume=tuple(used.elements()), called=called)


def _restore_melds(before, board, call):
    """Reuse only previously seen groups. A new call must itself be visible."""
    if (not before or not before.melds[0] or not board.melds[0]
            or before.player_count != board.player_count
            or (before.round_label and board.round_label and before.round_label != board.round_label)
            or (before.seat_wind and board.seat_wind and before.seat_wind != board.seat_wind)
            or (before.wall_remaining is not None and board.wall_remaining is not None
                and board.wall_remaining > before.wall_remaining)):
        return None
    old = {tuple(sorted(g)) for g in before.melds[0]}
    seen = [tuple(sorted(g)) for g in board.melds[0]]
    added = [g for g in board.melds[0] if tuple(sorted(g)) not in old]
    if len(set(seen)) != len(seen) or len(added) != int(bool(call)):
        return None
    groups = before.melds[0] + added
    if len(groups) <= len(seen):
        return None
    restored = replace(board, melds=[groups, *board.melds[1:]], concealed_kans=before.concealed_kans)
    if not valid_hand(restored) or max(build_visible34(restored, clamp=False)) > 4:
        return None
    if call and not _confirmed_call(call, restored):
        return None
    return restored


class AutoplaySession:
    def __init__(self, recognizer: BoardRecognizer, settings: Settings,
                  theme='auto', mode='auto', burst=True, planner=None, actor=None):
        self.recognizer = recognizer
        self.settings = settings
        self.theme = theme
        self.mode = mode
        self.burst = burst
        self.detector = ActionRecognizer()
        self.auto_rematch = False
        self.result_pages = {}
        self.pending: Pending | None = None
        self.last_key = None
        self.last_status = ''
        self.analysis = None
        self.last_click = float('-inf')
        self.discard_attempt: DiscardAttempt | None = None
        self.button_attempt: ButtonAttempt | None = None
        self.clicks = self.retries = 0
        self.prompts = ()
        self.round = RoundTracker()
        self.score_tracker = ScoreTracker()
        self.prior_round = None
        self.replacement_hand = None
        self.planner = planner or Planner()
        self.actor = actor
        self.skipped_draw = None
        # Keep a structured event stream for external AI analysis.  The UI does
        # not show a replay editor, but callers can still save this data or use
        # the automatic stop export performed by the dashboard.
        self.review = ReviewExport(settings, self.planner)
        if actor is not None:
            self.review.header['actor_sha256'] = getattr(actor, 'hashes', {})
            self.review.header.pop('weights')
            self.review.header['guide'].pop('feedback')
            self.review.header['guide'].pop('example')
        self.last_scan = float('-inf')
        self.last_board_key = None
        self.recheck_river = False
        self.phase = '待开局'
        self.selection = None
        self.decision = None
        self.input_status = 'withheld'
        self.current_record = self.previous_record = None
        self.waiting_hand = ()
        self.rest_key = None
        self.confirmed = None
        self.preview_key = None
        self.coverage_cache = None
        self.scores = ()
        self.recognition = self.meld_history = self.invalid_since = None
        self.lone_skip = None

    def _reset_round(self):
        self.skipped_draw = None
        self.lone_skip = None
        self.meld_history = self.invalid_since = None
        self.current_record = self.previous_record = None
        self.waiting_hand = ()
        self.rest_key = None
        self.pending = self.last_key = self.button_attempt = self.discard_attempt = None
        self.last_board_key = None
        self.recheck_river = False
        self.coverage_cache = self.selection = self.preview_key = None
        self.replacement_hand = None
        if self.planner.players:
            self.prior_round = (self.planner.players, self.planner.seat_wind, self.planner.round_label,
                                self.planner.match.remaining, monotonic())
        self.planner.reset_round()
        if self.actor is not None:
            self.actor.reset()

    def _carry_round(self, board):
        # Carry only the schedule, never scores. A dealer repeat leaves the
        # wind unchanged. A one-seat rotation advances the schedule by one.
        if not self.prior_round or board.round_label or not board.seat_wind or self.planner.round_label:
            return
        players, seat, label, left, ended = self.prior_round
        winds = '东南西北'[:players]
        if (players != board.player_count or not seat or seat not in winds or board.seat_wind not in winds
                or left < 0 or monotonic() - ended > 60 or len(label) != 3 or not label[1].isdigit()):
            return
        delta = (winds.index(seat) - winds.index(board.seat_wind)) % players
        if delta <= min(1, left) and int(label[1]) + delta <= players:
            self.planner.match = replace(self.planner.match, remaining=left-delta)
            self.planner.round_label = f'{label[0]}{int(label[1])+delta}局'

    def _model_action(self, board, buttons, previous, advice, confirmed_draw):
        # Dismissing a prompt does not create a second draw. A score becoming
        # readable must not make the projector replay the same turn from scratch.
        model_board = board
        key = (tuple(board.hand), table_key(replace(board, scores=[])), board.honba)
        if self.skipped_draw is not None:
            old_key, scores = self.skipped_draw
            if key == old_key:
                model_board = replace(board, scores=scores)
            else:
                self.skipped_draw = None
        action = self.actor.decide(model_board, buttons, previous, advice, confirmed_draw=confirmed_draw)
        if (not action or action.kind not in ('discard', 'riichi', 'skip')
                or len(board.hand) % 3 != 2 or board.riichi[0]):
            return action

        choices = self.actor.current.choices
        safe = defensive_discard(board, advice, choices)
        if safe and (action.kind != 'riichi' or 'skip' in buttons):
            advice.plan = f'防守 · {safe.label}（模型建议{choices[0][0].label}）'
            advice.adaptive_best = next(c for c in advice.candidates if c.code == safe.tile)
            action = Action('skip') if 'skip' in buttons else safe
        if action.kind == 'skip':
            self.skipped_draw = (key, model_board.scores)
        return action

    def _finish_decision(self, confirmed=False):
        record = self.current_record
        if record:
            self.previous_record = replace(record, status='已确认') if confirmed else record
            self.current_record = None

    def _remember_decision(self, board, advice, action):
        # Re-scoring the same draw must not advance the history. Distinguish
        # consecutive calls on identical hands by the public discard sequence.
        drawing = len(board.hand) % 3 == 2
        rivers = (tuple(board.rivers[0]),) if drawing else tuple(map(tuple, board.rivers))
        key = (tuple(board.hand), rivers, board.kita[0], len(board.melds[0]))
        if self.current_record and self.current_record.key != key:
            self._finish_decision(self.confirmed == self.current_record.action)
        candidate = next((c for c in advice.candidates if c.code == action.tile), None)
        status = '建议' if self.settings.passive else '已点击'
        self.current_record = DecisionRecord(key, action, status, replace(candidate) if candidate else None,
                                             advice.forecast_depth, advice.forecast_samples)

    def _send_input(self, point, click, retry=False):
        if self.settings.passive or not click(point):
            self.input_status = 'cancelled'
            return False
        self.input_status = 'retry' if retry else 'sent'
        self.last_click = monotonic()
        self.clicks += 1
        self.retries += int(retry)
        return True

    def _commit(self, action, point, key, click, *, retry=False):
        self.decision = action
        if self.settings.passive:
            self.input_status = 'coverage' if self.settings.coverage else 'preview'
            prefix = '覆盖' if self.settings.coverage else '预演'
            message = f'{prefix} · {action.label}（未点击）'
        elif self._send_input(point, click, retry):
            message = f'已重试 · {action.label}' if retry else f'已点击 · {action.label}'
        else:
            return '点击已取消，等待前台窗口和鼠标空闲', False
        self.last_status = message
        self.last_key = key
        self.discard_attempt = None
        self.button_attempt = None
        return message, True

    def _waiting_for_draw(self, boxes, theme, grab):
        self.skipped_draw = None
        attempt = self.discard_attempt
        if attempt:
            # Missing a tile for a single frame must not reset the retry limit.
            # Confirm that the intended tile left the hand, allowing reordering.
            expected = Counter(b.label for b in attempt.boxes)
            expected[attempt.action.tile] -= 1
            if Counter(b.label for b in boxes) != expected:
                return '等待确认切牌结果'
            fresh = grab()
            if fresh is None or fresh.shape != attempt.shape:
                return '画面已变化，正在复核'
            _, checked = self.recognizer.recognize_hand_quick(fresh, theme)
            if not _same_hand(boxes, checked):
                return '等待确认切牌结果'
            self.confirmed = attempt.action
            self.selection = None
            self._finish_decision(confirmed=True)
        elif self.current_record and self.current_record.action.kind == 'skip':
            self._finish_decision()
        elif self.settings.passive and self.current_record:
            # A recommendation does not tell us which tile the user discarded.
            record = self.current_record
            if (record.action.kind in ('discard', 'riichi') and len(boxes) == len(record.key[0]) - 1
                    and Counter(b.label for b in boxes) <= Counter(record.key[0])):
                fresh = grab()
                if fresh is not None:
                    _, checked = self.recognizer.recognize_hand_quick(fresh, theme)
                    if _same_hand(boxes, checked):
                        self._finish_decision()
        if self.round.active and not self.round.win_request and self.round.phase != '已立直':
            self.round.phase = '等待摸牌'
        self.waiting_hand = tuple(b.label for b in boxes)
        if self.button_attempt is None:
            self.last_key = None  # the next draw may be identical to the last discard
        self.discard_attempt = None
        return '等待摸牌或操作提示'

    def _follow_up(self, pending, frame, buttons, grab, click):
        action, rec = pending.action, pending.rec
        if frame.shape != pending.shape:
            self.pending = None
            return '窗口尺寸变化，已取消后续选牌'
        if action.kind == 'riichi':
            buttons = compatible_buttons(rec.board, buttons)
            if buttons - {'back', 'skip'}:
                return None
            if pending.picked:
                if monotonic() - self.last_click < 1.5:
                    return '等待确认立直切牌'
                if pending.pick_retry:
                    return '未确认立直切牌，请接手'
            def locate(image):
                _, boxes = self.recognizer.recognize_hand_quick(image, rec.detected_theme)
                # Only a bright selectable tile can be clicked. Recover dimmed faces
                # solely to validate that the rest of the original hand is unchanged.
                tile = discard_box(boxes, action.tile)
                if not tile:
                    return None
                if not _same_hand(rec.hand_boxes, boxes):
                    restored = _restore_faces(image, rec.hand_boxes)
                    _, boxes = self.recognizer.recognize_hand_quick(restored, rec.detected_theme)
                    if not _same_hand(rec.hand_boxes, boxes):
                        return None
                expected = discard_box(rec.hand_boxes, action.tile)
                if not expected or abs(center(tile)[0] - center(expected)[0]) > (expected.box[2] - expected.box[0]) / 3:
                    return None
                return center(tile)

            next_action = Action('discard', action.tile)
        elif 'back' in buttons and action.kind in ('chi', 'pon', 'kan'):
            if pending.picked and monotonic() - self.last_click < 1.5:
                return '已选组合，等待牌局更新'
            if pending.pick_retry:
                return '未确认选牌结果，请接手'

            def locate(image):
                return picker_point(image, self.recognizer, rec.detected_theme, action)

            next_action = Action('choose')
        else:
            return None

        point = locate(frame)
        if not point:
            return '等待可选牌，识别不清时请接手'
        fresh = grab()
        if fresh is None or fresh.shape != frame.shape or monotonic() - pending.start > 6:
            self.pending = None
            return '选牌已取消，请确认游戏画面'
        current = set(self.detector.buttons(fresh))
        if action.kind == 'riichi':
            current = compatible_buttons(rec.board, current)
        if current != buttons or locate(fresh) != point or monotonic() - pending.start > 6:
            return '选牌画面已变化，正在复核'
        key = (tuple(rec.board.hand), 'discard') if next_action.kind == 'discard' else ('choose', point)
        if pending.picked and pending.pick_point != point:
            return '选牌位置变化，请接手'
        message, committed = self._commit(next_action, point, key, click, retry=pending.picked)
        if committed:
            pending.pick_retry = pending.picked
            pending.pick_point = point
            pending.picked = True
            if next_action.kind == 'discard':
                self.pending = None
                self.selection = pending
                self.discard_attempt = DiscardAttempt(next_action, tuple(rec.board.rivers[0]), frame.shape,
                                                      rec.hand_boxes, pending.pick_retry)
        return message

    def tick(self, grab: Callable[[], np.ndarray | None], click: Callable[[tuple[int, int]], bool]) -> str:
        self.recognition = None
        self.decision = self.confirmed = None
        self.input_status = 'withheld'
        message = self._tick(grab, click)
        self.phase = self.round.phase
        if '暂停' in message:
            self.phase = '暂停'
        elif '接手' in message or '手动' in message:
            self.phase = '需接手'
        elif self.pending:
            self.phase = {'riichi': '立直选牌', 'kan': '等补牌', 'kita': '等补牌'}.get(self.pending.action.kind, '等副露')
        elif self.discard_attempt:
            self.phase = '确认切牌'
        self.review.record(self, message)
        return message

    @property
    def requires_rematch(self):
        return bool(self.recognition and self.recognition.get('settlement') in ('ranking', 'rank', 'rewards'))

    def _settle(self, page, frame, grab, click):
        kind = page.kind
        self.prompts = ()
        self.recognition = dict(settlement=kind, auto_rematch=self.auto_rematch)
        phase = RESULT_PHASES[kind]
        if not self.result_pages:
            self._reset_round()
            self.round.active = False
            self.round.win_request = ''
            self.score_tracker = ScoreTracker()
            self.last_scan = float('-inf')
            self.last_status = ''
        if kind != 'hand':
            self.prior_round = None
        self.round.phase = phase
        sent = self.result_pages.setdefault(kind, False)
        if self.settings.passive:
            return phase + ' · 仅识别'
        if sent:
            return phase + (' · 已点再来一场，等待匹配' if kind == 'rewards' else ' · 已点击确认，等待切换')
        if self.requires_rematch and not self.auto_rematch:
            return phase + ' · 自动连战已关闭'
        if kind == 'rewards' and page.again is None:
            return phase + ' · 未找到再来一场'

        # Confirm the page and target again. Several end screens share a
        # confirm button, and the last one exits instead of starting a match.
        fresh = grab()
        if fresh is None or fresh.shape != frame.shape or detect_settlement(fresh) != page:
            return phase + ' · 等待画面稳定'
        if self.requires_rematch and not self.auto_rematch:
            return phase + ' · 自动连战已关闭'
        point = page.again if kind == 'rewards' else page.confirm
        sent = self._send_input(point, click)
        self.recognition.update(input=self.input_status, target='again' if kind == 'rewards' else 'confirm')
        if not sent:
            return phase + ' · 点击已取消'
        self.result_pages[kind] = True
        self.last_status = phase + (' · 已点再来一场，等待匹配' if kind == 'rewards' else ' · 已点击确认')
        return self.last_status

    def _tick(self, grab, click):
        self.analysis = None
        self.scores = ()
        start = monotonic()
        frame = grab()
        if frame is None:
            self.lone_skip = None
            self.pending = self.selection = self.preview_key = self.coverage_cache = None
            self.round.seen()  # time out of focus is not evidence of a settlement
            self.prompts = ()
            return f'已暂停 · 上次{self.last_status}' if self.last_status else '已暂停，请将雀魂切回前台'
        if start - self.last_click < 0.35:
            return self.last_status
        page = detect_settlement(frame)
        if page is not None:
            return self._settle(page, frame, grab, click)
        hits = self.detector.buttons(frame)
        buttons = set(hits)
        if 'skip' not in buttons:
            self.lone_skip = None
        self.prompts = tuple(sorted(buttons))
        if self.selection and 'back' in buttons:
            if start - self.selection.start > 6 or self.selection.shape != frame.shape:
                self.selection = None
                return '立直切牌已过期，请接手'
            result = self._follow_up(self.selection, frame, buttons, grab, click)
            return result or '立直画面变化，请接手'
        call = self.pending if self.pending and self.pending.action.kind in ('chi', 'pon') else None
        if self.pending and not call and start - self.pending.start > 6:
            self.pending = None
        if self.pending and start - self.pending.start <= 6:
            if 'back' in buttons and self.pending.action.kind in ('riichi', 'pon', 'chi', 'kan'):
                self.button_attempt = None
            result = self._follow_up(self.pending, frame, buttons, grab, click)
            if result is not None:
                return result
        if 'back' in buttons:
            return '未确认选牌来源，请手动选牌'

        theme, boxes = self.recognizer.recognize_hand_quick(frame, self.theme)
        hand = tuple(b.label for b in boxes)
        if not hand and self.round.missing(start):
            self._reset_round()
            call = None
        # The results animation can briefly reveal the previous board, even
        # with a dimmed scoreboard. Do not act or count that hand twice.
        if self.result_pages and (not hand or hand == self.round.last_hand):
            if self.result_pages.get('rewards'):
                return '已点再来一场，等待匹配'
            return self.round.phase + '，等待切换'
        if self.round.number and not self.round.active and hand == self.round.last_hand:
            return self.round.phase + '，等待下一局'
        if hand:
            self.round.seen()
        # A win animation hides the controls before the tiles. Keep observing
        # disappearance, without treating it as a confirmed win or a missed click.
        attempt = self.button_attempt
        if (attempt and attempt.action.kind in ('tsumo', 'ron')
                and attempt.action.kind not in buttons):
            if start - self.last_click < 8:
                return f'已点{attempt.action.label}，等待结算画面'
            if hand == attempt.key[0]:
                return f'未确认{attempt.action.label}结果，请接手'
        audit = (len(hand) % 3 == 1 and not buttons and not self.pending and
                 not self.discard_attempt and start - self.last_scan >= 2.)
        if not buttons and len(hand) % 3 != 2 and not (call and hand):
            if len(hand) % 3 == 1:
                if not audit:
                    # A partial hand during a transition must not replace the
                    # last verified waiting hand used to confirm the next draw.
                    if (not self.pending and not self.discard_attempt and
                            (not self.round.active or len(hand) < len(self.round.last_hand) - 1)):
                        return '等待手牌稳定'
                    return self._waiting_for_draw(boxes, theme, grab)
            else:
                if not hand and self.round.number and not self.round.active:
                    return self.round.phase + '，等待下一局'
                return f'识别到 {len(hand)} 张，等待手牌稳定' if hand else '等待进入牌局'
        if not hand:
            return '等待手牌稳定'

        frames = [frame]
        if self.burst and not buttons and not audit:
            for _ in range(2):
                sleep(0.08)
                extra = grab()
                if extra is None or extra.shape != frame.shape:
                    self.pending = None
                    return '画面已变化，正在复核'
                frames.append(extra)
        # The North prompt is specific to three-player tables, even before any discards.
        mode = '3p' if self.mode == 'auto' and 'kita' in buttons and '4z' in hand else self.mode
        rec = self.recognizer.recognize_frames(frames, theme_pref=self.theme, mode_pref=mode, hint_theme=theme)
        board = rec.board
        self.last_scan = start
        stable = _same_hand(boxes, rec.hand_boxes)
        if not valid_hand(board) or not stable:
            if self.invalid_since is None:
                self.invalid_since = call.start if call else start
            history = call.rec.board if call else self.meld_history
            restored = _restore_melds(history, board, call) if stable and (call or not self.pending) else None
            self.recognition = dict(hand_count=len(board.hand), meld_count=len(board.melds[0]),
                                    failure_reason='invalid_hand_or_meld' if stable else 'hand_changed',
                                    recovered=restored is not None)
            if call:
                self.recognition.update(expected_hand_count=len(history.hand)-2,
                                        expected_meld_count=len(history.melds[0])+1)
            if not restored:
                # Background scans have no prompt or discard to act on. Deal
                # and result animations often leave just one visible tile.
                if (audit and max(len(hand), len(board.hand)) <= 4 and len(board.melds[0]) <= 1
                        and (not self.round.active or len(self.round.last_hand) >= 10)):
                    self.invalid_since = None
                    return '等待手牌稳定'
                if start - self.invalid_since >= 3:
                    return '手牌或副露持续未确认，请接手，正在复核'
                return '手牌或副露未确认，暂不操作'
            board = restored
            rec = replace(rec, board=board)
        self.invalid_since = None
        if not buttons.intersection({'tsumo', 'ron'}) and self.round.obscured(board):
            return '牌桌被遮挡，等待复核'
        # Riichi effects can obscure most of our river for one background scan.
        # Suppress that snapshot, but never delay an actionable prompt or draw.
        if (audit and not self.recheck_river and board.riichi[0] and self.round.rivers
                and len(board.rivers[0]) + 1 < self.round.rivers[0]):
            self.recheck_river = True
            return '立直后牌河暂不完整，等待复核'
        self.recheck_river = False
        # Compare fresh scans before applying history. A prompt can hide
        # the same North tile on both scans.
        raw_table = table_key(board)
        if self.round.observe(board):
            self._reset_round()
            call = None
        self.result_pages.clear()
        buttons = _checked_buttons(board, hits)
        if buttons is None:
            return '操作提示未确认，正在复核'
        drawing = len(hand) % 3 == 2
        if 'kan' in buttons and hits['kan'].partial:
            # A partial glyph may only recover an added kan on our own draw.
            if not drawing or not any(len(move.consume) == 1 for move, _ in
                                      _replacements(board, '', True, {'kan'}, self.settings)):
                buttons.discard('kan')
                self.prompts = tuple(sorted(buttons))
        if buttons != {'skip'}:
            self.lone_skip = None
        if call:
            # Do not mistake one missed face for a manual or timed discard.
            before = call.rec.board
            river = before.rivers[0]
            advanced = (len(board.rivers[0]) > len(river) and board.rivers[0][:len(river)] == river)
            missed = (start - call.start > 6 and board.melds[0] == before.melds[0]
                      and any(len(now) > len(old) and now[:len(old)] == old
                              for now, old in zip(board.rivers[1:], before.rivers[1:])))
            if advanced or missed:
                self.pending = self.button_attempt = None
            elif not drawing and not buttons and start - call.start >= 3:
                return '鸣牌结果未确认，请接手，正在复核'
        if not self.pending:
            self.meld_history = board if board.melds[0] else None
        board_key = (hand, table_key(board))
        self._carry_round(board)
        self.planner.observe(board)
        round_id = (self.round.number, self.planner.round_label, self.planner.seat_wind)
        scores = self.score_tracker.observe(board, round_id, self.planner.match.scores)
        self.planner.match = replace(self.planner.match, scores=scores)
        # Apply reliable context to hand rules without changing the raw export.
        effective = replace(board, round_label=board.round_label or self.planner.round_label,
                            seat_wind=board.seat_wind or self.planner.seat_wind,
                            scores=list(scores))
        button = self.button_attempt
        if button and (button.key[0] != hand or board.kita[0] > button.board_key[3][0] or
                       any(len(now) > len(old) and now[:len(old)] == old
                           for now, old in zip(board_key[1][1], button.board_key[1]))):
            self.button_attempt = button = None
            self.last_key = None
        if self.settings.passive:
            preview_key = (board_key, frozenset(buttons))
            if self.preview_key == preview_key and self.last_key:
                if self.settings.coverage and self.coverage_cache:
                    self.scores = markers(rec.hand_boxes, *self.coverage_cache)
                return self.last_status
            self.preview_key = None
        if not drawing and not buttons:
            self.rest_key = (Counter(hand), board.melds[0], board.player_count)
            if board_key != self.last_board_key:
                self.last_board_key = board_key
                self.analysis = (frames[-1], rec, recommend_discards(effective), (monotonic()-start)*1000)
            return self._waiting_for_draw(rec.hand_boxes, rec.detected_theme, grab)
        key = (hand, frozenset(buttons))
        retry = False
        if button and button.key[0] == hand and button.action.kind in buttons:
            current_key = table_key(board)
            if current_key == button.board_key:
                if start - self.last_click < 1.5:
                    return self.last_status + ' · 等待响应'
                if (button.retried or button.key != key or button.shape != frame.shape
                        or not _same_hand(button.boxes, rec.hand_boxes)
                        or max(abs(a-b) for a,b in zip(hits[button.action.kind].point, button.point)) > .018 * frame.shape[0]):
                    return '未确认按钮结果，请接手'
                retry = True
            else:
                return '牌桌信息变化，等待确认按钮结果'
        elif button and buttons and 'ron' not in buttons and 'tsumo' not in buttons:
            return '操作提示变化，等待确认按钮结果'
        elif button and not buttons and button.action.kind not in ('skip', 'kita', 'kan'):
            return '等待确认按钮结果，请接手'
        if button and not buttons and not self.pending and button.action.kind in ('kan', 'kita'):
            return '补牌未确认，请接手'
        if buttons == {'skip'}:
            # Keep the first analysis for review, then rescan quickly. Never
            # infer the missing action from the hand.
            if self.lone_skip and self.lone_skip[0] == hand:
                if start - self.lone_skip[1] >= 1.5:
                    return '持续只识别到跳过，请接手，正在复核'
                return '等待可确认的操作'
            self.lone_skip = (hand, start)
        advice = recommend_discards(effective)
        self.last_board_key = board_key
        if self.actor is None and self.settings.strategy == '智能推演':
            # Calls and replacement draws can require additional hand scoring
            # after search. Reserve 0.8 seconds for that work and fresh-frame
            # validation, plus another 0.3 seconds for a full retry scan.
            immediate = bool({'tsumo', 'ron'} & buttons) or board.riichi[0] or advice.current_shanten < 0
            budget = 0 if immediate else 1.9 if retry or self.discard_attempt else 2.2
            # Match the static preview when choosing the mandatory discard after chi/pon.
            after_call = drawing and self.pending and self.pending.action.kind in ('chi', 'pon')
            self.planner.apply(effective, advice, -1 if after_call else start + budget)
        self.analysis = (frames[-1], rec, advice, (monotonic() - start) * 1000)

        previous = None
        if self.replacement_hand != hand:
            self.replacement_hand = None
        if self.pending and drawing and not retry:
            if self.pending.action.kind in ('chi', 'pon'):
                previous = _confirmed_call(self.pending, board)
                if previous is None:
                    if start - self.pending.start >= 3:
                        return '鸣牌后的手牌未确认，请接手，正在复核'
                    return '鸣牌后的手牌未确认，暂不操作'
                self.confirmed = previous
                self.meld_history = board
            elif self.pending.action.kind == 'kan':
                old_kans = sum(len(g) == 4 for g in self.pending.rec.board.melds[0])
                if sum(len(g) == 4 for g in board.melds[0]) != old_kans + 1:
                    return '等待杠后补牌'
                self.confirmed = self.pending.action
                self.replacement_hand = hand
                self.pending = None
            elif self.pending.action.kind == 'kita':
                before = self.pending.rec.board
                if board.hand == before.hand and board.kita[0] <= before.kita[0]:
                    return '等待拔北后补牌'
                self.confirmed = self.pending.action
                self.replacement_hand = hand
                self.pending = None
                self.last_key = None
        if self.pending and self.pending.action.kind in ('kan', 'kita') and not drawing and not retry:
            return '等待补牌'
        if self.replacement_hand and advice.current_shanten < 0 and 'tsumo' not in buttons:
            return '等待补牌自摸提示'
        if self.actor is not None:
            if (drawing and not previous and advice.current_shanten < 0
                    and 'tsumo' not in buttons and _wait_for_win(effective)):
                return '等待自摸提示'
            try:
                # A stable 13-tile stage can establish a true draw even if the
                # river order is interrupted by a missed opponent meld.
                confirmed_draw = bool(drawing and not previous and not buttons and not board.riichi[0]
                    and board.dora_indicators and effective.seat_wind and board.wall_remaining is not None
                    and self.rest_key == (Counter(hand[:-1]), board.melds[0], board.player_count)
                    and Counter(self.waiting_hand) == Counter(hand[:-1]))
                action = self._model_action(effective, buttons, previous, advice, confirmed_draw)
            except IncompleteBoard:
                return '牌面历史未确认，等待复核'
            self.analysis = (frames[-1], rec, advice, (monotonic()-start)*1000)
        else:
            offered = offered_tile(board, buttons, self.planner.last_discard_seat)
            action = decide(effective, advice, buttons, self.settings, offered, previous, planner=self.planner)
        self.decision = action
        if not action:
            return '等待可确认的操作'
        if action.tile and not discard_box(rec.hand_boxes, action.tile):
            return '切牌位置未确认，暂不操作'

        if retry and action != button.action:
            return '按钮建议变化，请接手'
        if action.kind == 'discard':
            # Transient prompts must neither rearm a click nor block the next identical draw.
            key = (hand, 'discard')
            attempt = self.discard_attempt
            if self.last_key == key and not self.settings.passive:
                if not attempt or start - self.last_click < 1.5:
                    return self.last_status
                river = tuple(board.rivers[0])
                advanced = (len(river) > len(attempt.river) and river[:len(attempt.river)] == attempt.river
                            and river[len(attempt.river)] == attempt.action.tile)
                if not advanced:
                    if self.selection:
                        return '立直切牌待确认，请接手'
                    if (attempt.retried or attempt.action != action or attempt.river != river
                            or frame.shape != attempt.shape or not _same_hand(attempt.boxes, rec.hand_boxes)):
                        return '未确认切牌结果，请接手'
                    retry = True

        # Reacquire AFTER analysis. No retained screenshot can directly drive input.
        fresh = grab()
        if fresh is None or fresh.shape != frame.shape or monotonic() - start > 3:
            self.pending = None
            return '分析已过期，正在复核'
        current = self.detector.buttons(fresh)
        if _checked_buttons(board, current) != buttons:
            return '操作提示有变化，正在复核'
        _, checked = self.recognizer.recognize_hand_quick(fresh, rec.detected_theme)
        if not _same_hand(rec.hand_boxes, checked):
            return '手牌已变化，正在复核'
        if retry or (self.actor is not None and action.kind in ('chi', 'pon', 'kan')):
            # The same prompts can reappear on another player's discard.
            latest = self.recognizer.recognize_frames([fresh], theme_pref=self.theme,
                mode_pref=mode, hint_theme=rec.detected_theme)
            if table_key(latest.board) != raw_table or not _same_hand(checked, latest.hand_boxes):
                return '牌桌有变化，已取消重试' if retry else '牌桌有变化，已取消鸣牌'
            fresh = grab()
            if fresh is None or fresh.shape != frame.shape:
                return '画面已变化，已取消重试'
            current = self.detector.buttons(fresh)
            _, checked = self.recognizer.recognize_hand_quick(fresh, rec.detected_theme)
            if _checked_buttons(board, current) != buttons or not _same_hand(rec.hand_boxes, checked):
                return '手牌或提示变化，已取消重试'
        if action.kind == 'discard':
            tile = discard_box(checked, action.tile)
            if not tile:
                return '切牌位置未确认，暂不操作'
            point = center(tile)
        else:
            point = current[action.kind].point
            origin = button.point if retry else hits[action.kind].point
            if max(abs(a - b) for a, b in zip(point, origin)) > 0.018 * min(frame.shape[0], frame.shape[1]*9/16):
                return '按钮尚未稳定'
        if monotonic() - start > 3:
            return '分析已过期，正在复核'
        message, committed = self._commit(action, point, key, click, retry=retry)
        if committed and not retry:
            self._remember_decision(board, advice, action)
        if committed and self.settings.passive:
            self.preview_key = preview_key
            if self.settings.coverage:
                self.coverage_cache = (advice.candidates, action, previous)
                self.scores = markers(checked, *self.coverage_cache)
        if committed and not self.settings.passive:
            if action.kind in ('tsumo', 'ron'):
                self.round.request_win(action.label)
            if action.kind == 'discard':
                self.selection = None
                self.discard_attempt = DiscardAttempt(action, tuple(board.rivers[0]), frame.shape,
                                                      rec.hand_boxes, retry)
            else:
                self.button_attempt = ButtonAttempt(action, key, frame.shape, rec.hand_boxes,
                                                    point, table_key(board), retry)
            if action.kind in ('riichi', 'chi', 'pon', 'kan', 'kita'):
                self.pending = Pending(action, rec, frame.shape, self.last_click)
            else:
                self.pending = None
        return message
