"""Single-page intelligent inference monitor."""
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from autoplay import LABELS, counts
from mahjong_engine import TILE_CN, format_shanten, winning_tiles

BG, PANEL, TEXT, MUTED = '#111720', '#1E2836', '#EDF4FC', '#A4B5C9'
GREEN, BLUE, GOLD, RED = '#51E2BE', '#66C8FF', '#FFC875', '#FF7894'


def label(parent, text, color=TEXT, size=10, bold=False, side='left', **kw):
    item = tk.Label(parent, text=text, fg=color, bg=parent['bg'], anchor='w',
                    font=('Microsoft YaHei UI', size, 'bold' if bold else 'normal'), **kw)
    item.pack(side=side, padx=6)
    return item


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


def wait_detail(board, advice):
    """Include exhausted shape waits without presenting no-yaku tiles as live."""
    if advice.current_shanten != 0 or advice.route_shanten != 0:
        return '—'
    waits = winning_tiles(counts(board.hand), len(board.melds[0]), board.player_count, board.fixed_counts())
    unseen = [(i, 4 - advice.visible34[i]) for i in sorted(waits)]
    if not unseen or sum(n for _, n in unseen) != advice.current_ukeire:
        return '仅统计有役的有效进张'
    tiles = '   '.join(f'{TILE_CN[i]}×{n}' for i, n in unseen)
    return f'听牌未见张数  ·  {tiles}'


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
        self.hint = '推荐看面板，覆盖看牌面，托管会点击游戏。按 F8 随时停止。'
        self.live = '尚无操作'
        self.public = '等待牌桌数据'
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

    def event(self, message):
        if self.last_event != message:
            self.last_event = message
            self.trace.info('%s | %s', ' · '.join(self.metrics), message)

    def _auto_save(self, message):
        """Persist the structured event stream for external AI analysis."""
        if not self.review or not self.review.events:
            return None
        try:
            out = self.data_dir / 'exports'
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
            self.hint = ('选择概率仅反映模型偏好 · ' + (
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
            if getattr(session, 'actor', None) is not None:
                self.metrics[4] = '三麻模型' if b.player_count == 3 else '四麻模型'
            elif advice.candidates:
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
            self.action = record.action.label if record else '观察中'
            self.projection = expectation(record)
            if best:
                self.plan += f'  ·  切后 {route_text(best)}  ·  估点 {best.est_points:,}  ·  放铳风险折合 {best.deal_in_points:,} 点'
            elif len(b.hand) + 3 * len(b.melds[0]) == 13:
                if advice.route_shanten >= 99:
                    self.plan += '  ·  未找到有役路线'
                elif advice.route_shanten != advice.current_shanten:
                    self.plan += f'  ·  有役{advice.route_shanten}向听  ·  有役进张 {advice.route_ukeire} 枚'
                else:
                    self.plan += f'  ·  当前进张 {advice.current_ukeire} 枚'
                if not record:
                    self.projection = wait_detail(b, advice)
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
        self.previous_expectation.configure(text=expectation(self.previous, past=True))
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
        self.status = label(row(BG, 0), '', GREEN, 10, True)

        band = row(BG, 0)
        self.cards = []
        titles = ('牌局状态', '操作提示', '最近分析', '点击 / 重试', '当前策略')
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

        self.current_expectation = result_row('当前分析', GREEN)
        self.previous_label = result_row('上一手决策', BLUE, BG)
        self.previous_expectation = result_row('上一手分析', BLUE)
        self.note = label(row(BG, 1), '', MUTED, 9)
        self.render_hand()
        self.refresh()

