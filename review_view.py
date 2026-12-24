"""Read-only inspection of local advisor.review.v1 events."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from autoplay import Action
from mahjong_engine import code_to_cn, format_shanten


INPUT_NAMES = {
    'preview': '仅推荐', 'coverage': '仅覆盖', 'withheld': '未执行',
    'cancelled': '已取消', 'sent': '已发送', 'retry': '已重试',
}


def read_events(path):
    data = json.loads(Path(path).read_bytes())
    if not isinstance(data, dict) or data.get('schema') != 'advisor.review.v1':
        raise ValueError('请选择助手导出的 advisor.review.v1 记录')
    events = data.get('events')
    if not isinstance(events, list) or not all(
            isinstance(e, dict) and isinstance(e.get('id'), int)
            and isinstance(e.get('round', 0), int) and isinstance(e.get('board_id'), (int, type(None)))
            for e in events):
        raise ValueError('记录缺少有效事件列表')
    return events


def _tiles(codes):
    return ' '.join(map(code_to_cn, codes)) or '—'


def _action(data):
    if not data:
        return '—'
    try:
        move = Action(**data)
        return move.label + (f'（{_tiles(move.consume)}）' if move.consume else '')
    except (KeyError, ValueError, TypeError, IndexError):
        return '未知操作'


def _round(event):
    n = event.get('round', 0)
    return f'第 {n} 局' if n else '局外'


def _seat(board, key, i, default):
    values = board.get(key, [])
    return values[i] if i < len(values) else default


def _board_lines(frame):
    b = frame['board']
    seats = ('自家', '下家', '上家') if b.get('player_count') == 3 else ('自家', '下家', '对家', '上家')
    scores = frame.get('match', {}).get('scores') or b.get('scores', [])
    wind = frame.get('effective_seat') or b.get('seat_wind') or '—'
    label = frame.get('effective_round') or b.get('round_label') or '局风未知'
    left = b.get('wall_remaining')
    yield f"{label}    自风 {wind}    余 {left if left is not None else '—'} 张    指示牌 {_tiles(b.get('dora_indicators', []))}"
    yield f"手牌    {_tiles(b.get('hand', []))}"
    if frame.get('shanten') is not None:
        line = format_shanten(frame['shanten'])
        if not frame.get('candidates') and frame.get('current_ukeire') is not None:
            line += f"    当前进张 {frame['current_ukeire']} 枚"
        yield line
    for i, seat in enumerate(seats):
        row = [seat, f'{scores[i]:,} 点' if len(scores) == len(seats) else '点数未知']
        if _seat(b, 'riichi', i, False):
            row.append('立直')
        kita = _seat(b, 'kita', i, 0)
        if kita:
            row.append(f'拔北 {kita}')
        row.extend(f'[{_tiles(group)}]' for group in _seat(b, 'melds', i, []))
        yield '    '.join(row)
        yield '牌河    ' + _tiles(_seat(b, 'rivers', i, []))


def _candidates(frame):
    # Older exports have adaptive scores but no policy probability.
    candidates = frame.get('candidates', [])
    for c in sorted(candidates, key=lambda c: -(c.get('policy_probability') or 0)):
        p = c.get('policy_probability')
        prob = f'{p:.1%}' if p is not None else '—'
        sh = c.get('route_shanten', c['shanten'])
        shape = '未找到有役路线' if sh >= 99 else format_shanten(sh)
        count = c.get('route_ukeire', c.get('ukeire', '—'))
        yield (f"{code_to_cn(c['code'])}    偏好 {prob}    {shape}    {count} 枚"
               f"    估点 {c.get('est_points', '—')}    危险度 {c.get('danger', '—')}"
               f"    预计铳损 {c.get('deal_in_points', '—')}")
        details = ['舍牌振听'] if c.get('furiten') else []
        details.extend(c.get('danger_tags', []))
        details.extend(c.get('yaku_tags', []))
        details.extend(f'{code_to_cn(t)}×{n}' for t, n in c.get('ukeire_tiles', {}).items())
        if details:
            yield '    ' + '  '.join(details)


def event_text(event, frames):
    status = event.get('input', '—')
    lines = [f"#{event['id']}    {_round(event)}    {event.get('phase', '')}    {event.get('at', '')}",
             str(event.get('message', '')),
             f"决策  {_action(event.get('decision'))}    输入  {INPUT_NAMES.get(status, status)}"
             f"    本条确认  {_action(event.get('confirmed'))}"]
    frame = event if event.get('board') else frames.get(event.get('board_id'))
    if not frame or frame.get('round') != event.get('round') or frame['id'] > event['id']:
        return '\n'.join(lines + ['', '本条事件没有可用牌面'])
    lines.extend(['', f"牌面快照  #{frame['id']}", *_board_lines(frame)])
    if frame.get('candidates'):
        lines.extend(['', '候选分析  ·  偏好为模型选择概率，危险度为估计分值', *_candidates(frame)])
    return '\n'.join(lines)


def show_review(parent, folder, snapshot):
    from dashboard import BG, PANEL, TEXT, MUTED, GREEN

    window = tk.Toplevel(parent, bg=BG)
    window.minsize(740, 440)
    window.geometry(f'{min(1080, parent.winfo_screenwidth()-60)}x{min(680, parent.winfo_screenheight()-110)}')
    bar = tk.Frame(window, bg=BG)
    bar.pack(fill='x', padx=10, pady=10)
    source = []
    frames = {}
    visible = []

    def select(index):
        if not 0 <= index < len(visible):
            return
        timeline.selection_clear(0, 'end')
        timeline.selection_set(index)
        timeline.activate(index)
        timeline.see(index)
        try:
            text = event_text(visible[index], frames)
        except (TypeError, ValueError, IndexError, KeyError, AttributeError):
            text = '这条记录的牌面数据无法解析，请查看其他事件。'
        render(text)

    def render(text):
        detail.configure(state='normal')
        detail.delete('1.0', 'end')
        detail.insert('end', text)
        for index, row in enumerate(text.splitlines(), 1):
            if row.startswith(('决策 ', '牌面快照 ', '候选分析 ')):
                detail.tag_add('heading', f'{index}.0', f'{index}.end')
        detail.yview_moveto(0)
        detail.configure(state='disabled')

    def refresh(_event=None):
        visible.clear()
        timeline.delete(0, 'end')
        selected = rounds.get() if rounds.current() > 0 else None
        filtered = decisions.get()
        for event in source:
            if selected and _round(event) != selected:
                continue
            if filtered and not (event.get('decision') or event.get('confirmed')):
                continue
            visible.append(event)
            action = _action(event.get('decision'))
            if event.get('confirmed'):
                action = '确认 ' + _action(event['confirmed'])
            elif not event.get('decision'):
                action = event.get('phase', '观察')
            timeline.insert('end', f"#{event['id']}   {_round(event)}   {action}")
        if visible:
            select(0)
        elif source:
            render('本局没有符合筛选条件的事件。')
        else:
            render('暂无事件。可点击「打开 JSON」查看已导出的牌局记录。')

    def load(data, name):
        window.title('牌局复盘 · ' + name)
        source[:] = data
        frames.clear()
        frames.update((e['id'], e) for e in source if e.get('board'))
        rounds.configure(values=['全部牌局', *dict.fromkeys(map(_round, source))])
        rounds.current(0)
        refresh()

    def open_file():
        path = filedialog.askopenfilename(parent=window, title='打开牌局记录',
                                          initialdir=str(folder if folder.is_dir() else folder.parent),
                                          filetypes=[('牌局记录', '*.json')])
        if not path:
            return
        try:
            load(read_events(path), Path(path).name)
        except (OSError, ValueError, RecursionError) as exc:
            messagebox.showerror('无法打开记录', str(exc), parent=window)

    def step(offset):
        if timeline.curselection():
            select(timeline.curselection()[0] + offset)

    for title, command in [('当前会话', lambda: load(snapshot(), '当前会话快照')), ('打开 JSON', open_file),
                           ('上一条', lambda: step(-1)), ('下一条', lambda: step(1))]:
        ttk.Button(bar, text=title, command=command).pack(side='left', padx=3)
    decisions = tk.BooleanVar(window)
    tk.Checkbutton(bar, text='仅决策与确认', variable=decisions, command=refresh, bg=BG, fg=TEXT,
                   selectcolor=PANEL, activebackground=BG, activeforeground=GREEN).pack(side='left', padx=6)
    rounds = ttk.Combobox(bar, state='readonly', width=13)
    rounds.pack(side='right')
    rounds.bind('<<ComboboxSelected>>', refresh)
    tk.Label(window, text='只读快照  ·  已发送不代表已确认  ·  缺失的模型偏好以 — 表示',
             bg=BG, fg=MUTED).pack(side='bottom', pady=6)
    timeline = tk.Listbox(window, width=27, exportselection=False, bg=PANEL, fg=TEXT,
                          selectbackground='#087C70', selectforeground='white', relief='flat',
                          font=('Microsoft YaHei UI', 10))
    detail = tk.Text(window, width=1, wrap='char', bg=PANEL, fg=TEXT, padx=14, pady=10,
                     spacing3=6, relief='flat', font=('Microsoft YaHei UI', 10), insertbackground=GREEN)
    detail.tag_configure('heading', foreground=GREEN, font=('Microsoft YaHei UI', 10, 'bold'))
    for widget in (timeline, detail):
        scroll = ttk.Scrollbar(window, command=widget.yview)
        widget.configure(yscrollcommand=scroll.set)
        widget.pack(side='left', fill='both', expand=widget is detail, padx=(10, 0))
        scroll.pack(side='left', fill='y')
    timeline.bind('<<ListboxSelect>>', lambda _: step(0))
    load(snapshot(), '当前会话快照')
    return window
