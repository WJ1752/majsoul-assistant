"""Single-page intelligent inference monitor."""
import logging
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from logging.handlers import RotatingFileHandler
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from autoplay import LABELS
from candidate_view import candidate_rows, hand_details
from placement_view import placement_text
from review_view import show_review
from strategy_view import CALL_PROMPTS, strategy_text
from table_view import settlement_text, table_details
from mahjong_engine import code_to_cn, format_shanten

BG, PANEL, TEXT, MUTED = '#111720', '#1E2836', '#EDF4FC', '#A4B5C9'
GREEN, BLUE, GOLD, RED = '#51E2BE', '#66C8FF', '#FFC875', '#FF7894'
TRAINING_STATE = {
    'stopped': ('已停止', MUTED), 'running': ('训练中', GREEN), 'waiting': ('等待中', GOLD),
    'paused': ('已暂停', GOLD), 'stopping': ('正在停止', GOLD), 'error': ('训练异常', RED),
}


def label(parent, text, color=TEXT, size=10, bold=False, side='left', **kw):
    item = tk.Label(parent, text=text, fg=color, bg=parent['bg'], anchor='w',
                    font=('Microsoft YaHei UI', size, 'bold' if bold else 'normal'), **kw)
    item.pack(side=side, padx=6)
    return item


def line(parent, text='', color=TEXT, size=10, bold=False):
    item = tk.Label(parent, text=text, fg=color, bg=parent['bg'], anchor='w',
                    justify='left', font=('Microsoft YaHei UI', size, 'bold' if bold else 'normal'))
    item.pack(fill='x', pady=1)
    item.bind('<Configure>', lambda e: item.configure(wraplength=max(80, e.width - 8)))
    return item


def scrollable_body(parent):
    """Keep the header controls visible on smaller or high-DPI screens."""
    viewport = tk.Canvas(parent, bg=BG, highlightthickness=0)
    scroll = ttk.Scrollbar(parent, command=viewport.yview)
    scroll.pack(side='right', fill='y')
    viewport.configure(yscrollcommand=scroll.set)
    viewport.pack(fill='both', expand=True, padx=(12, 0))
    body = tk.Frame(viewport, bg=BG)
    panel = viewport.create_window(0, 0, window=body, anchor='nw')
    viewport.bind('<Configure>', lambda e: viewport.itemconfigure(panel, width=e.width))
    body.bind('<Configure>', lambda e: viewport.configure(scrollregion=viewport.bbox('all')))

    def wheel(event):
        if viewport.winfo_ismapped() and body.winfo_height() > viewport.winfo_height():
            viewport.yview_scroll(-1 if event.delta > 0 else 1, 'units')
    parent.winfo_toplevel().bind('<MouseWheel>', wheel, add='+')
    return body


def expectation(record, *, past=False):
    if record is None:
        return '—'
    c = record.candidate
    if not c:
        return '此操作无对应的切牌推演'
    if getattr(c, 'policy_probability', None) is not None:
        return f'模型选择概率 {c.policy_probability:.1%}  ·  {route_text(c, past=past)}  ·  估点 {c.est_points:,}'
    if not record.samples:
        return '静态评分 · 无完整摸牌样本'
    average = f'{c.completion_turns / c.complete_samples:.1f} 巡' if c.complete_samples else '—'
    return (f'{record.depth} 巡内 · {record.samples:,} 组    有役听牌及以上 {c.tenpai_samples / record.samples:.1%}'
            f'    模拟自摸和牌 {c.complete_samples / record.samples:.1%}    和牌平均 {average}')


def route_text(c, *, past=False):
    title = '当时进张' if past else '进张'
    if c.route_shanten >= 99:
        return '未找到有役路线'
    if c.route_shanten != c.shanten:
        return f'牌形{c.shanten}向听 · 有役{c.route_shanten}向听 · {title} {c.route_ukeire} 枚'
    return f'{format_shanten(c.shanten)}  ·  {title} {c.ukeire} 枚'


def previous_decision(record):
    if not record:
        return '本局暂无上一手'
    text = f'{record.action.label}  ·  {record.status}'
    c = record.candidate
    if c:
        text += (f'  ·  切后 {route_text(c, past=True)}'
                 f'  ·  估点 {c.est_points:,}  ·  预计放铳损失 {c.deal_in_points:,} 点')
    return text


class Dashboard:
    def __init__(self, app):
        self.app = app
        self.data_dir = Path.home() / '.majsoul-advisor'
        self.exports = self.data_dir / 'exports'
        self.review_window = None
        self.learning_window = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='call-preview')
        self.pending = None
        self.round_number = 0
        self.last_event = None
        self.previous = None
        self.projection = '—'
        self.review = None
        self.auto_rematch = False
        self.hand = ()
        self.plan = '等待牌局数据'
        self.action = '—'
        self.window = None
        self.metrics = ['未启动', '—', '—', '0 / 0', '—']
        self.hint = '推荐看面板，覆盖看牌面，托管会点击游戏。按 F8 随时停止。'
        self.live = '尚无操作'
        self.clear_details()
        self.context = '庄家未识别 · 点数未识别 · 距 All Last 未知'
        self.trace = logging.getLogger('majsoul.activity')
        self.trace.setLevel(logging.INFO)
        self.trace.propagate = False
        if not self.trace.handlers:
            try:
                self.data_dir.mkdir(parents=True, exist_ok=True)
                handler = RotatingFileHandler(self.data_dir / 'activity.log', maxBytes=300000,
                                              backupCount=1, encoding='utf8')
                handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
                self.trace.addHandler(handler)
            except OSError:
                self.trace.addHandler(logging.NullHandler())

    def clear_details(self):
        self._cancel_preview()
        self.stance = self.calls = self.placement = self.settlement = ''
        self.public = '等待牌桌数据'
        self.options = []
        self.option_record = None
        self.snapshot = False
        self.draws = self.value = self.ready = '—'
        self.dora = self.gaps = '—'

    def _cancel_preview(self):
        if self.pending:
            self.pending.cancel()
            self.pending = None

    def _waiting_after_discard(self, hand):
        """A quick hand check can arrive before the next full table scan."""
        self._cancel_preview()
        self.calls = ''
        self.snapshot = True
        self.hand = tuple(hand)
        self.action = '等待摸牌'
        before = Counter(self.previous.key[0])
        after = Counter(self.hand)
        removed = before - after
        if after <= before and removed.total() == 1:
            self.action = '已切' + code_to_cn(next(iter(removed)))

    def _strategy(self, board, advice, record, session):
        self._cancel_preview()
        args = (board, advice, record, session)
        if CALL_PROMPTS.isdisjoint(session.prompts):
            self.stance, self.calls = strategy_text(*args)
            return
        self.stance, self.calls = '', '正在比较鸣牌选择…'
        task = self.pending = self.worker.submit(strategy_text, *args)

        def poll():
            if task is not self.pending or not self.window:
                return
            if not task.done():
                self.window.after(40, poll)
                return
            self.pending = None
            try:
                self.stance, self.calls = task.result()
            except Exception:
                self.trace.exception('鸣牌分析失败')
                self.calls = '当前牌面无法推演鸣牌'
            self.refresh()

        if self.window:
            self.window.after(40, poll)

    def open_exports(self):
        try:
            self.exports.mkdir(parents=True, exist_ok=True)
            os.startfile(self.exports)
        except OSError as exc:
            self.hint = f'无法打开记录目录 {self.exports} · {exc}'
            self.refresh()

    def open_review(self):
        if self.review_window and self.review_window.winfo_exists():
            self.review_window.deiconify()
            self.review_window.lift()
            return
        self.review_window = show_review(self.window, self.exports,
                                         lambda: self.review.events.copy() if self.review else [])

    def open_learning(self):
        from learning_view import LearningWindow
        if self.learning_window and self.learning_window.winfo_exists():
            self.learning_window.deiconify()
            self.learning_window.lift()
            return
        self.learning_window = LearningWindow(self.window, self.app)

    def refresh_coach(self):
        snapshot = self.app.coach.snapshot()
        status, color = TRAINING_STATE[snapshot['status']]
        if snapshot['status'] == 'stopped':
            self.learning_button.configure(text='本地训练', fg=GREEN)
        else:
            self.learning_button.configure(text=f'本地训练 · {status}', fg=color)
        if self.learning_window and self.learning_window.winfo_exists():
            self.learning_window.refresh(snapshot)

    def event(self, message):
        if self.last_event != message:
            self.last_event = message
            self.trace.info('%s | %s', ' · '.join(self.metrics), message)

    def _auto_save(self, message):
        """Persist the structured event stream for external AI analysis."""
        if not self.review or not self.review.events:
            return None
        try:
            self.exports.mkdir(parents=True, exist_ok=True)
            path = self.exports / datetime.now().strftime('majsoul-%Y%m%d-%H%M%S-%f.json')
            self.review.stop(message)
            self.review.save(path)
            return path
        except (OSError, TypeError, ValueError) as exc:
            self.hint = f'保存失败 · {exc}'
            return None

    def stopped(self, message):
        self.auto_rematch = False
        if self.pending:
            self._cancel_preview()
            self.calls = ''
        saved = self._auto_save(message)
        self.metrics[0] = '已停止'
        self.live = message
        if saved:
            self.hint = f'AI 分析数据已保存 · {saved.name}'
        self.event(message)
        self.refresh()

    def update(self, session, message, analysis):
        if self.review is not session.review or self.round_number != session.round.number or (
                not session.round.active and self.hand):
            self.review = session.review
            self.round_number = session.round.number
            self.metrics[2] = self.metrics[4] = '—'
            self.clear_details()
            self.plan = '等待牌局数据'
            self.context = '庄家未识别 · 点数未识别 · 距 All Last 未知'
            self.hint = ('模型偏好不代表胜率 · 进张为未见张数 · ' + (
                '绿 安全 / 黄 不确定 / 红 危险 · F8 停止' if session.settings.coverage
                else '按 F8 停止并自动保存本次分析数据。'))
            self.hand = ()
            self.action = '—'
            self.projection = '—'
            if self.window:
                self.render_hand()
        self.metrics[0] = f'{session.round.number} 局 · {session.phase}' if session.round.number else session.phase
        self.metrics[1] = '  '.join(LABELS.get(k, k) for k in session.prompts) or '无'
        self.metrics[3] = f'{session.clicks} / {session.retries}'
        self.live = message
        finished = session.previous_record is not self.previous and session.current_record is None
        self.previous = session.previous_record
        if analysis:
            self.snapshot = False
            _, rec, advice, ms = analysis
            b = rec.board
            self.metrics[2] = f'{ms:.0f} ms'
            if getattr(session, 'actor', None) is not None:
                self.metrics[4] = '三麻模型' if b.player_count == 3 else '四麻模型'
                version = getattr(session.actor, 'versions', {}).get(b.player_count, 'official')
                if version != 'official':
                    self.metrics[4] += f' · 本地 {version}'
            elif advice.candidates:
                self.metrics[4] = (f'{advice.forecast_depth} 巡 / {advice.forecast_samples:,} 组'
                                   if advice.forecast_samples else '静态评分')
            match = session.planner.match
            # Use the same confirmed winds as the session's scoring snapshot.
            b = replace(b, round_label=b.round_label or session.planner.round_label,
                        seat_wind=b.seat_wind or session.planner.seat_wind)
            self.hand = tuple(b.hand)
            self.plan = f'{format_shanten(advice.current_shanten)}  ·  对手威胁 {session.planner.threat:.0%}'
            record = session.current_record
            if record and (session.decision != record.action or session.input_status == 'cancelled'):
                record = None
            best = record.candidate if record and record.action.kind in ('discard', 'riichi') else None
            # Keep only the preceding discard's alternatives during passive
            # table updates. Never reuse them as live risk or action inputs.
            waiting = not record and len(b.hand) + 3 * len(b.melds[0]) == 13
            if not (waiting and self.previous and self.option_record == self.previous.key):
                self.options = candidate_rows(advice, record)
                self.option_record = record.key if self.options else None
            self.draws, self.value, self.ready = hand_details(b, advice, record)
            seats, self.dora, self.gaps = table_details(b, match, best)
            self.placement = placement_text(b, match)
            self.settlement = settlement_text(b, match, 'riichi' in session.prompts)
            self._strategy(b, advice, record, session)
            rows = []
            for i, (name, points, state, safety) in enumerate(seats):
                if i and b.player_count == 3 and len(rec.seat_positions) == 3:
                    name += f'（{"下右上左"[rec.seat_positions[i]]}）'
                rows.append(f'{name} {points}   {state}')
                if i and safety and safety != '—':
                    rows.append(f'    {safety}')
            self.public = '\n'.join(rows)
            self.action = record.action.label if record else '观察中'
            self.projection = expectation(record)
            if best:
                self.plan += f'  ·  预计放铳损失 {best.deal_in_points:,} 点'
                if best.danger_tags:
                    self.plan += '  ·  ' + ' / '.join(best.danger_tags)
            elif len(b.hand) + 3 * len(b.melds[0]) == 13:
                if advice.route_shanten >= 99:
                    self.plan += '  ·  未找到有役路线'
                elif advice.route_shanten != advice.current_shanten:
                    self.plan += f'  ·  有役{advice.route_shanten}向听  ·  有役进张 {advice.route_ukeire} 枚'
                else:
                    self.plan += f'  ·  当前进张 {advice.current_ukeire} 枚'
                if not record:
                    self.projection = self.draws
            info = ['三麻' if b.player_count == 3 else '四麻', b.round_label]
            if b.seat_wind:
                info.append(f'自风{b.seat_wind}')
            if b.wall_remaining is not None:
                info.append(f'余 {b.wall_remaining} 张')
            info.append(match.pressure(b.player_count)[1])
            if len(match.scores) == b.player_count and not b.scores:
                info.append('沿用本局点数')
            self.context = ' · '.join(filter(None, info))
            if self.window:
                self.render_hand()
        elif finished and self.previous and self.previous.action.kind in ('discard', 'riichi'):
            self._waiting_after_discard(session.waiting_hand)
            if self.window:
                self.render_hand()
        elif finished and self.previous:
            self.clear_details()
            self.hand = session.waiting_hand
            self.action = '等待摸牌'
            self.plan = '等待摸牌或操作提示'
            self.projection = '—'
            if self.window:
                self.render_hand()
        self.event(message)
        self.refresh()

    def refresh(self):
        if not self.window:
            return
        phase, prompts, latency, clicks, strategy = self.metrics
        self.runtime.configure(text=f'{strategy}    分析 {latency}    点击 / 重试 {clicks}')
        self.phase.configure(text=f'{phase}    操作提示  {prompts}')
        for widget, text in ((self.draw_label, self.draws), (self.value_label, self.value),
                             (self.ready_label, self.ready), (self.dora_label, self.dora),
                             (self.gap_label, self.gaps)):
            widget.configure(text=text)
        for widget, text in ((self.stance_label, self.stance), (self.calls_label, self.calls),
                             (self.placement_label, self.placement), (self.settlement_label, self.settlement)):
            widget.configure(text=text)
            if not text:
                widget.pack_forget()
            elif not widget.winfo_manager():
                widget.pack(fill='x', pady=1)
        for i, cells in enumerate(self.option_cells):
            values = self.options[i] if i < len(self.options) else ('—',) * len(cells)
            for cell, value in zip(cells, values):
                cell.configure(text=value)
        self.status.configure(text=self.live, fg=GOLD if ('接手' in self.live or '暂停' in self.live) else GREEN)
        past = self.options and self.previous and self.option_record == self.previous.key and len(self.hand) % 3 == 1
        self.option_title.configure(text='上一手候选切牌' if past else '候选切牌与有效进张')
        self.table_title.configure(text='上一手牌桌与危险度' if self.snapshot else '牌桌与防守  ·  推荐牌危险度')
        self.target.configure(text=self.app.status_var.get())
        self.table.configure(text=self.public)
        self.context_label.configure(text=self.context)
        self.note.configure(text=self.hint)
        self.current_expectation.configure(text=('上一手 · ' if self.snapshot else '') + self.projection,
                                           fg=GOLD if self.snapshot else MUTED)
        if self.options and not self.option_grid.winfo_manager():
            self.option_grid.pack(fill='x', pady=(2, 6), before=self.current_expectation)
        elif not self.options:
            self.option_grid.pack_forget()
        if self.projection == self.draws:
            self.draw_label.pack_forget()
        elif not self.draw_label.winfo_manager():
            self.draw_label.pack(fill='x', pady=1, before=self.value_label)
        self.previous_label.configure(text=previous_decision(self.previous))
        if self.previous and self.previous.action.kind in ('discard', 'riichi'):
            self.previous_hand.configure(text='出牌前  ' + ' '.join(map(code_to_cn, self.previous.key[0])))
            if not self.previous_hand.winfo_manager():
                self.previous_hand.pack(fill='x', pady=1, before=self.previous_label)
        else:
            self.previous_hand.pack_forget()
        self.previous_expectation.configure(text=expectation(self.previous, past=True))
        active = self.app._autoplay
        mode = '覆盖' if self.app.coverage_var.get() else '推荐' if self.app.preview_var.get() else '托管'
        if mode != '托管':
            self.auto_rematch = False
        self.rematch_button.configure(text='自动连战 · ' + ('开' if self.auto_rematch else '关'),
                                      state='normal' if mode == '托管' else 'disabled',
                                      bg=GOLD if self.auto_rematch else PANEL,
                                      fg=BG if self.auto_rematch else TEXT)
        self.run.configure(text=('停止' if active else '开启') + mode, bg=RED if active else '#087C70')
        if hasattr(self, 'mode_var') and not active:
            self.mode_var.set(mode)

    def render_hand(self):
        for w in self.tiles.winfo_children():
            w.destroy()
        for code in self.hand:
            icon = self.app.tk_icons_sm.get(code)
            if icon:
                tk.Label(self.tiles, image=icon, bg=PANEL).pack(side='left', padx=1)
        self.best.configure(text=self.action)
        self.detail.configure(text=('上一手快照 · 等待牌桌更新    ' if self.snapshot else '') + self.plan,
                              fg=GOLD if self.snapshot else TEXT)

    def _mode_changed(self, _event=None):
        self.app.coverage_var.set(self.mode_var.get() == '覆盖')
        self.app.preview_var.set(self.mode_var.get() == '推荐')
        self.app._autoplay_setting_changed()

    def _toggle_rematch(self):
        if self.app.preview_var.get() or self.app.coverage_var.get():
            return
        self.auto_rematch = not self.auto_rematch
        if self.app._autoplay:
            session, _ = self.app._autoplay
            session.auto_rematch = self.auto_rematch and not session.settings.passive
        self.refresh()

    def show(self):
        if self.window:
            self.window.deiconify()
            self.window.lift()
            return
        w = self.window = tk.Toplevel(self.app.root, bg=BG)
        w.title('雀魂麻将助手 · 智能推演')
        sw, sh = w.winfo_screenwidth(), w.winfo_screenheight()
        w.geometry(f'{min(1180, max(820, sw - 80))}x{min(730, max(520, sh - 100))}')
        w.minsize(820, 520)

        def close():
            self._cancel_preview()
            self.worker.shutdown(wait=False, cancel_futures=True)
            self.window = None
            try:
                self.app.on_close()
            except Exception:
                w.destroy()
        w.protocol('WM_DELETE_WINDOW', close)

        def strip(side='top'):
            frame = tk.Frame(w, bg=BG)
            frame.pack(side=side, fill='x', padx=12, pady=4)
            return frame

        top = strip()
        label(top, '智能推演', TEXT, 15, True)
        self.run = self.app._btn(top, '开启托管', self.app._toggle_autoplay, bg=RED, bold=True)
        self.run.pack(side='right')
        self.mode_var = tk.StringVar(value='托管')
        mode_box = ttk.Combobox(top, textvariable=self.mode_var, values=('托管', '推荐', '覆盖'), state='readonly', width=8)
        mode_box.pack(side='right', padx=8)
        mode_box.bind('<<ComboboxSelected>>', self._mode_changed)
        self.folder_button = self.app._btn(top, '打开 JSON 文件夹', self.open_exports)
        self.folder_button.pack(side='right', padx=4)
        self.review_button = self.app._btn(top, '牌局复盘', self.open_review, fg=BLUE, bold=True)
        self.review_button.pack(side='right', padx=4)
        self.target = label(top, '', MUTED, 9)

        footer = strip('bottom')
        self.note = line(footer, color=MUTED, size=9)
        self.runtime = label(footer, '', MUTED, 9, side='right')
        self.phase = label(footer, '', BLUE, 9)
        status = strip()
        self.rematch_button = self.app._btn(status, '自动连战 · 关', self._toggle_rematch, bold=True)
        self.rematch_button.pack(side='right', padx=(8, 0))
        self.learning_button = self.app._btn(status, '本地训练', self.open_learning, fg=GREEN, bold=True)
        self.learning_button.pack(side='right', padx=(8, 0))
        self.status = line(status, color=GREEN, bold=True)

        body = scrollable_body(w)

        self.context_label = line(body, color=GOLD, bold=True)
        current = tk.Frame(body, bg=PANEL, padx=10, pady=5)
        current.pack(fill='x', pady=4)
        hand = tk.Frame(current, bg=PANEL)
        hand.pack(fill='x')
        self.best = label(hand, '', GREEN, 13, True, 'right')
        self.tiles = tk.Frame(hand, bg=PANEL, height=45)
        self.tiles.pack(side='left')
        self.detail = line(current, color=TEXT)
        self.stance_label = line(current, color=BLUE, bold=True)
        self.calls_label = line(current, color=GOLD)

        columns = tk.Frame(body, bg=BG)
        columns.pack(fill='x')
        columns.columnconfigure(0, weight=56, uniform='analysis')
        columns.columnconfigure(1, weight=44, uniform='analysis')

        def column(index, title):
            frame = tk.Frame(columns, bg=PANEL, padx=10, pady=6)
            frame.grid(row=0, column=index, sticky='nsew', padx=(0, 4) if not index else (4, 0))
            return frame, line(frame, title, BLUE, 11, True)

        left, self.option_title = column(0, '候选切牌与有效进张')
        grid = self.option_grid = tk.Frame(left, bg=PANEL)
        self.option_cells = []
        for i, title in enumerate(('切牌', '模型偏好', '向听', '进张', '估点', '预计铳损')):
            grid.columnconfigure(i, weight=1)
            tk.Label(grid, text=title, fg=MUTED, bg=PANEL, font=('Microsoft YaHei UI', 9)).grid(row=0, column=i)
        for r in range(3):
            cells = []
            for i in range(6):
                cell = tk.Label(grid, text='—', bg='#183B40' if not r else PANEL,
                                fg=GREEN if not r else TEXT, font=('Microsoft YaHei UI', 10))
                cell.grid(row=r+1, column=i, sticky='ew', ipady=2)
                cells.append(cell)
            self.option_cells.append(cells)
        self.current_expectation = line(left, color=MUTED, size=9)
        self.draw_label = line(left)
        self.value_label = line(left, color=MUTED)
        self.ready_label = line(left, color=GOLD, bold=True)

        right, self.table_title = column(1, '牌桌与防守  ·  推荐牌危险度')
        self.table = line(right)
        self.dora_label = line(right, color=GOLD)
        self.gap_label = line(right, color=BLUE, bold=True)
        self.placement_label = line(right, size=9)
        self.settlement_label = line(right, color=GOLD, size=9)

        line(body, '上一手决策', BLUE, 10, True)
        self.previous_hand = line(body, color=MUTED, size=9)
        self.previous_label = line(body, size=9)
        self.previous_expectation = line(body, color=MUTED, size=9)
        self.render_hand()
        self.refresh()
