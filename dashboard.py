"""Single-page intelligent inference monitor."""
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
import tkinter as tk
from tkinter import ttk

from adaptive import MAX_AGGRESSION, Preferences
from autoplay import LABELS
from mahjong_engine import format_shanten

BG, PANEL, TEXT, MUTED = '#111720', '#1E2836', '#EDF4FC', '#A4B5C9'
GREEN, BLUE, GOLD, RED = '#51E2BE', '#66C8FF', '#FFC875', '#FF7894'


def label(parent, text, color=TEXT, size=10, bold=False, side='left', **kw):
    item = tk.Label(parent, text=text, fg=color, bg=parent['bg'], anchor='w',
                    font=('Microsoft YaHei UI', size, 'bold' if bold else 'normal'), **kw)
    item.pack(side=side, padx=6)
    return item


def expectation(record):
    if record is None:
        return '—'
    c = record.candidate
    if not c:
        return '此操作无对应的切牌推演'
    if not record.samples:
        return '静态评分 · 无完整摸牌样本'
    average = f'{c.completion_turns / c.complete_samples:.1f} 巡' if c.complete_samples else '—'
    return (f'{record.depth} 巡内 · {record.samples:,} 组    有役听牌及以上 {c.tenpai_samples / record.samples:.1%}'
            f'    模拟自摸和牌 {c.complete_samples / record.samples:.1%}    和牌平均 {average}')


def route_text(c):
    if c.route_shanten >= 99:
        return '未找到有役路线'
    if c.route_shanten != c.shanten:
        return f'牌形{c.shanten}向听 · 有役{c.route_shanten}向听 · 进张 {c.route_ukeire} 枚'
    return f'{format_shanten(c.shanten)}  ·  进张 {c.ukeire} 枚'


def previous_decision(record):
    if not record:
        return '本局暂无上一手'
    text = f'{record.action.label}  ·  {record.status}'
    c = record.candidate
    if c:
        text += (f'  ·  切后 {route_text(c)}'
                 f'  ·  估点 {c.est_points:,}  ·  预计放铳损失 {c.deal_in_points:,} 点')
    return text


class Dashboard:
    def __init__(self, app):
        self.app = app
        self.prefs = Preferences()
        self._save_style_job = None
        self.round_number = 0
        self.last_event = None
        self.previous = None
        self.projection = '—'
        self.review = None
        self.hand = ()
        self.plan = '等待牌局数据'
        self.action = '—'
        self.window = None
        self.metrics = ['未启动', '—', '—', '0 / 0', '—']
        self.hint = self.prefs.error or '推荐看面板，覆盖看牌面，托管会点击游戏。按 F8 随时停止。'
        self.live = '尚无操作'
        self.public = '等待牌桌数据'
        self.context = '庄家未识别 · 点数未识别 · 距 All Last 未知'
        self.trace = logging.getLogger('majsoul.activity')
        self.trace.setLevel(logging.INFO)
        self.trace.propagate = False
        if not self.trace.handlers:
            try:
                self.prefs.path.parent.mkdir(parents=True, exist_ok=True)
                handler = RotatingFileHandler(self.prefs.path.with_name('activity.log'), maxBytes=300000,
                                              backupCount=1, encoding='utf8')
                handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
                self.trace.addHandler(handler)
            except OSError:
                self.trace.addHandler(logging.NullHandler())

    def event(self, message):
        if self.last_event != message:
            self.last_event = message
            self.trace.info('%s | %s', ' · '.join(self.metrics), message)

    def _auto_save(self, message):
        """Persist the structured event stream for external AI analysis."""
        if not self.review or not self.review.events:
            return None
        try:
            out = self.prefs.path.parent / 'exports'
            out.mkdir(parents=True, exist_ok=True)
            path = out / datetime.now().strftime('majsoul-%Y%m%d-%H%M%S-%f.json')
            self.review.stop(message)
            self.review.save(path)
            return path
        except (OSError, TypeError, ValueError) as exc:
            self.hint = f'保存失败 · {exc}'
            return None

    def stopped(self, message):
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
            self.public = self.plan = '等待牌局数据'
            self.context = '庄家未识别 · 点数未识别 · 距 All Last 未知'
            self.hint = self.prefs.error or ('推演仅模拟自家摸牌 · ' + (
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
            _, rec, advice, ms = analysis
            b = rec.board
            self.metrics[2] = f'{ms:.0f} ms'
            if advice.candidates:
                self.metrics[4] = (f'{advice.forecast_depth} 巡 / {advice.forecast_samples:,} 组'
                                   if advice.forecast_samples else '静态评分')
            names = ('自家', '下家', '上家') if b.player_count == 3 else ('自家', '下家', '对家', '上家')
            match = session.planner.match
            scores = match.scores if len(match.scores) == b.player_count else ()
            rows = []
            for i, name in enumerate(names):
                if i and b.player_count == 3 and len(rec.seat_positions) == 3:
                    name += f'（{"下右上左"[rec.seat_positions[i]]}）'
                points = f' {scores[i]:,}' if scores else ''
                rows.append(f'{name}{points}   {len(b.rivers[i])}弃 {len(b.melds[i])}副露' +
                            (f' 拔北{b.kita[i]}' if b.kita[i] else '') + (' 立直' if b.riichi[i] else ''))
            self.public = '      '.join(rows)
            self.hand = tuple(b.hand)
            self.plan = f'{format_shanten(advice.current_shanten)}  ·  对手威胁 {session.planner.threat:.0%}'
            record = session.current_record
            if record and (session.decision != record.action or session.input_status == 'cancelled'):
                record = None
            best = record.candidate if record else None
            if best:
                self.plan += f'  ·  切后 {route_text(best)}  ·  估点 {best.est_points:,}  ·  放铳风险折合 {best.deal_in_points:,} 点'
            self.action = record.action.label if record else '观察中'
            self.projection = expectation(record)
            info = ['三麻' if b.player_count == 3 else '四麻', b.round_label]
            if b.seat_wind:
                info.append(f'自风{b.seat_wind}')
            if b.wall_remaining is not None:
                info.append(f'余 {b.wall_remaining} 张')
            info.append(match.pressure(b.player_count)[1])
            if scores and not b.scores:
                info.append('沿用本局点数')
            self.context = ' · '.join(filter(None, info))
            if self.window:
                self.render_hand()
        elif finished and self.previous:
            self.hand = session.waiting_hand
            self.action = '切牌已确认' if self.previous.status == '已确认' else '等待摸牌'
            self.plan = '等待摸牌或操作提示'
            self.projection = '—'
            if self.window:
                self.render_hand()
        self.event(message)
        self.refresh()

    def refresh(self):
        if not self.window:
            return
        for metric, text in zip(self.cards, self.metrics):
            metric.configure(text=text)
        self.status.configure(text=self.live, fg=GOLD if ('接手' in self.live or '暂停' in self.live) else GREEN)
        self.target.configure(text=self.app.status_var.get())
        self.table.configure(text=self.public)
        self.context_label.configure(text=self.context)
        self.note.configure(text=self.hint)
        self.current_expectation.configure(text=self.projection)
        self.previous_label.configure(text=previous_decision(self.previous))
        self.previous_expectation.configure(text=expectation(self.previous))
        active = self.app._autoplay
        mode = '覆盖' if self.app.coverage_var.get() else '推荐' if self.app.preview_var.get() else '托管'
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
        self.detail.configure(text=self.plan)

    def _mode_changed(self, _event=None):
        self.app.coverage_var.set(self.mode_var.get() == '覆盖')
        self.app.preview_var.set(self.mode_var.get() == '推荐')
        self.app._autoplay_setting_changed()

    def _display_style(self, value):
        text = f'偏防守 {abs(value)}' if value < 0 else f'偏进攻 {value}' if value else '均衡'
        self.style_label.configure(text=text, fg=BLUE if value < 0 else GOLD if value else GREEN)

    def _style_changed(self, *_):
        value = self.style_var.get()
        if value == self.app._aggression:
            return
        self._display_style(value)
        self.app._set_aggression(value)
        if self.app._autoplay:
            self.action = '待更新'
            self.plan = '攻守偏好已调整，下次推演生效'
            self.projection = '—'
            self.current_expectation.configure(text=self.projection)
            self.best.configure(text=self.action)
            self.detail.configure(text=self.plan)
        if self._save_style_job is not None:
            self.app.root.after_cancel(self._save_style_job)
        self._save_style_job = self.app.root.after(300, self.save_style)

    def save_style(self):
        if self._save_style_job is None:
            return
        self.app.root.after_cancel(self._save_style_job)
        self._save_style_job = None
        try:
            self.prefs.set_aggression(self.style_var.get())
        except (OSError, TypeError, ValueError) as exc:
            self.hint = f'攻守偏好仅本次有效，保存失败 · {exc}'
            self.refresh()

    def show(self):
        if self.window:
            self.window.deiconify()
            self.window.lift()
            return
        w = self.window = tk.Toplevel(self.app.root, bg=BG)
        w.title('雀魂麻将助手 · 智能推演')
        sw, sh = w.winfo_screenwidth(), w.winfo_screenheight()
        w.geometry(f'{min(1120, max(860, sw - 80))}x{min(600, max(520, sh - 120))}')
        w.minsize(820, 520)

        def close():
            self.window = None
            try:
                self.app.on_close()
            except Exception:
                w.destroy()
        w.protocol('WM_DELETE_WINDOW', close)

        def row(bg=PANEL, pad=5):
            r = tk.Frame(w, bg=bg, padx=8, pady=pad)
            r.pack(fill='x', padx=14, pady=2)
            return r

        top = row(BG, 8)
        label(top, '智能推演', TEXT, 16, True)
        self.target = label(top, '', MUTED, 9)
        self.run = self.app._btn(top, '开启托管', self.app._toggle_autoplay, bg='#087C70', bold=True)
        self.run.pack(side='right')
        self.mode_var = tk.StringVar(value='托管')
        mode_box = ttk.Combobox(top, textvariable=self.mode_var, values=('托管', '推荐', '覆盖'), state='readonly', width=8)
        mode_box.pack(side='right', padx=8)
        mode_box.bind('<<ComboboxSelected>>', self._mode_changed)
        self.shape4_var = tk.BooleanVar(master=w, value=False)
        self.shape4 = tk.Checkbutton(top, text='四麻新版排序', variable=self.shape4_var,
                                     command=self.app._autoplay_setting_changed,
                                     bg=BG, fg=TEXT, activebackground=BG, activeforeground=GREEN,
                                     selectcolor=PANEL, font=('Microsoft YaHei UI', 9), cursor='hand2')
        self.shape4.pack(side='right', padx=4)
        self.status = label(row(BG, 0), '', GREEN, 10, True)

        style = row(PANEL, 3)
        label(style, '攻守偏好', TEXT, 10, True)
        self.style_label = label(style, '', size=10, bold=True, width=10)
        self.style_var = tk.IntVar(master=w, value=self.prefs.aggression)
        self.style_reset = self.app._btn(style, '恢复均衡', lambda: self.style_var.set(0), bg='#304053')
        self.style_reset.pack(side='right', padx=4)
        label(style, '进攻', GOLD, side='right')
        label(style, '防守', BLUE)
        self.style_scale = tk.Scale(style, from_=-MAX_AGGRESSION, to=MAX_AGGRESSION,
                                    orient='horizontal', resolution=1, showvalue=False,
                                    variable=self.style_var, bg=GREEN, activebackground=TEXT,
                                    troughcolor=BG, width=12, sliderlength=20, bd=0,
                                    highlightthickness=1, highlightbackground=PANEL,
                                    highlightcolor=BLUE, cursor='hand2', takefocus=True)
        self.style_scale.pack(side='left', fill='x', expand=True, padx=6)
        self._display_style(self.style_var.get())
        self.style_var.trace_add('write', self._style_changed)

        band = row(BG, 0)
        self.cards = []
        titles = ('牌局状态', '操作提示', '最近分析', '点击 / 重试', '最近推演 · 巡数 / 样本')
        colors = (GREEN, BLUE, TEXT, GOLD, '#C9A7FF')
        for i, (title, color) in enumerate(zip(titles, colors)):
            band.columnconfigure(i, weight=1, uniform='cards')
            card = tk.Frame(band, bg=PANEL, pady=6)
            card.grid(row=0, column=i, sticky='ew', padx=3)
            label(card, title, MUTED, 9, side='top')
            self.cards.append(label(card, '', color, 11, True, 'top'))

        self.context_label = label(row(BG, 1), '', GOLD, 10, True, justify='left')
        self.context_label.master.bind('<Configure>', lambda e: self.context_label.configure(wraplength=max(100, e.width-36)))
        self.table = label(row(), '', MUTED, justify='left')
        self.table.master.bind('<Configure>', lambda e: self.table.configure(wraplength=max(100, e.width-36)))

        current = row(BG, 4)
        label(current, '当前决策', TEXT, 11, True)
        self.detail = label(current, '', MUTED, 9)
        hand = row()
        self.tiles = tk.Frame(hand, bg=PANEL, height=45)
        self.tiles.pack(side='left')
        self.best = label(hand, '', GREEN, 12, True, 'right')

        def result_row(title, color, bg=PANEL):
            line = row(bg, 2)
            line.pack_configure(expand=True, fill='both')
            label(line, title, color, 10, True, width=10)
            return label(line, '', TEXT, 10)

        self.current_expectation = result_row('推演期望', GREEN)
        self.previous_label = result_row('上一手决策', BLUE, BG)
        self.previous_expectation = result_row('上一手期望', BLUE)
        self.note = label(row(BG, 1), '', MUTED, 9)
        self.render_hand()
        self.refresh()

