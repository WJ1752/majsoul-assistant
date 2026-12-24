"""Local training controls and model history, without importing the trainer."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from dashboard import BG, BLUE, GOLD, GREEN, MUTED, PANEL, RED, TEXT, TRAINING_STATE, label, line, scrollable_body
from local_coach import LIMITS


RULES = {3: '三麻', 4: '四麻'}
STAGES = {
    1: '冻结编码器，用新对局微调动作输出层。',
    2: '引入历史模型对手，回放过去的训练样本，同时微调输出层。',
    3: '在联赛和回放基础上解冻部分编码器，用对局奖励强化学习。时间和内存占用更高。',
}
OPTIONS = {
    'stage': {'一 · 输出层微调': 1, '二 · 历史联赛与回放': 2, '三 · 部分解冻与强化学习': 3},
    'players': {'三麻 + 四麻': [3, 4], '三麻': [3], '四麻': [4]},
    'idle_only': {'仅在电脑空闲 60 秒后': True, '持续训练': False},
    'device': {'自动选择': 'auto', 'CPU': 'cpu', 'CUDA': 'cuda'},
}
FIELDS = (
    ('stage', '训练阶段'), ('players', '训练对象'), ('idle_only', '运行时机'), ('device', '计算设备'),
    ('games', '每轮半庄'), ('evaluation', '评测牌山'), ('epochs', '训练轮数'), ('threads', 'CPU 线程'),
    ('vram_percent', '显存上限 %'), ('cache_gb', '缓存上限 GB'),
)


def _card(parent):
    frame = tk.Frame(parent, bg=PANEL, padx=12, pady=8)
    frame.pack(fill='x', pady=(8, 0))
    return frame


def _entry(parent, value):
    item = tk.Entry(parent, width=10, bg=BG, fg=TEXT, insertbackground=GREEN, relief='flat',
                    disabledbackground=PANEL, disabledforeground=MUTED, font=('Microsoft YaHei UI', 10))
    item.insert(0, str(value))
    return item


def _version_name(item):
    if item['version'] == 'official':
        return '内置发布模型'
    outcome = '已晋级' if item['promoted'] else '候选'
    if not item['available']:
        outcome += ' · 已清理'
    return f"{item['version']}  ·  阶段 {item['stage']}  ·  {outcome}"


class LearningWindow(tk.Toplevel):
    def __init__(self, parent, app):
        super().__init__(parent, bg=BG)
        self.title('本地持续训练 · 模型管理')
        self.minsize(760, 480)
        self.geometry(f'{min(960, self.winfo_screenwidth()-60)}x{min(690, self.winfo_screenheight()-100)}')
        self.app = app
        self.coach = app.coach
        self.export_task = None
        self.fields = {}
        self.versions = []
        self.protocol('WM_DELETE_WINDOW', self._close)
        snapshot = self.coach.snapshot()
        header = tk.Frame(self, bg=BG)
        header.pack(fill='x', padx=12, pady=(10, 0))
        label(header, '本地持续训练', TEXT, 15, True)
        self.status = label(header, '', GREEN, 11, True)
        self.stop = app._btn(header, '停止训练', lambda: self._command(self.coach.stop), fg=RED)
        self.stop.pack(side='right')
        self.toggle = app._btn(header, '开始训练', self._toggle, bg='#087C70', bold=True)
        self.toggle.pack(side='right', padx=8)
        info = tk.Frame(self, bg=BG)
        info.pack(fill='x', padx=16, pady=(4, 8))
        self.progress_label = line(info)
        style = ttk.Style(self)
        style.configure('Coach.Horizontal.TProgressbar', background=GREEN, troughcolor=PANEL, thickness=8)
        self.progress = ttk.Progressbar(info, style='Coach.Horizontal.TProgressbar', length=100)
        self.progress.pack(fill='x', pady=4)
        self.message = line(info, color=MUTED)
        self.notice = line(info, color=GOLD)
        self.notice.pack_forget()

        style.configure('Coach.TNotebook', background=BG, borderwidth=0)
        style.configure('Coach.TNotebook.Tab', background=PANEL, foreground=MUTED, padding=(18, 6))
        style.map('Coach.TNotebook.Tab', background=[('selected', '#087C70')], foreground=[('selected', TEXT)])
        tabs = ttk.Notebook(self, style='Coach.TNotebook')
        tabs.pack(fill='both', expand=True, padx=4, pady=(0, 8))
        setup, models = tk.Frame(tabs, bg=BG), tk.Frame(tabs, bg=BG)
        tabs.add(setup, text='训练设置')
        tabs.add(models, text='模型版本与导出')
        self._settings(scrollable_body(setup), snapshot['settings'])
        self._history(scrollable_body(models), snapshot['players'] or snapshot['settings']['players'][0])
        self.refresh(snapshot)

    def _settings(self, body, settings):
        card = _card(body)
        line(card, '推荐、覆盖或托管会话期间自动暂停。关闭此窗口后，训练可在后台继续。', GREEN)
        grid = tk.Frame(card, bg=PANEL)
        grid.pack(fill='x', pady=6)
        for col in (1, 3):
            grid.columnconfigure(col, weight=1, uniform='field')
        for i, (key, title) in enumerate(FIELDS):
            row, col = divmod(i, 2)
            tk.Label(grid, text=title, bg=PANEL, fg=TEXT, font=('Microsoft YaHei UI', 10)).grid(
                row=row, column=2*col, sticky='w', padx=(12 if col else 0, 8))
            if key in OPTIONS:
                choices = OPTIONS[key]
                field = ttk.Combobox(grid, width=10, values=list(choices), state='readonly')
                value = sorted(settings[key]) if key == 'players' else settings[key]
                field.current(list(choices.values()).index(value))
            else:
                field = _entry(grid, settings[key])
            self.fields[key] = field
            field.grid(row=row, column=2*col+1, sticky='ew', pady=5, ipady=3)
        stage = self.fields['stage']
        hint = line(card, STAGES[settings['stage']], BLUE)
        stage.bind('<<ComboboxSelected>>', lambda _: hint.configure(text=STAGES[OPTIONS['stage'][stage.get()]]))
        line(card, '每个评测牌山上，候选与基准分别轮换全部座位。', MUTED)
        env = _card(body)
        line(env, '训练环境  ·  留空使用默认环境，也可选择含训练依赖的 Python 3.12 解释器。', BLUE)
        row = tk.Frame(env, bg=PANEL)
        row.pack(fill='x', pady=4)
        self.browse = self.app._btn(row, '浏览…', self._browse, fg=GREEN)
        self.browse.pack(side='right')
        self.fields['trainer'] = _entry(row, settings['trainer'])
        self.fields['trainer'].pack(side='left', expand=True, fill='x', ipady=3)
        line(env, '停止后可修改设置、回滚或导出模型。变更在下一次游戏会话生效。', MUTED)

    def _history(self, body, players):
        card = _card(body)
        row = tk.Frame(card, bg=PANEL)
        row.pack(fill='x')
        self.rules = ttk.Combobox(row, values=list(RULES.values()), width=8, state='readonly')
        self.rules.current(players-3)
        self.rules.pack(side='left')
        self.rules.bind('<<ComboboxSelected>>', lambda _: self._show_models())
        self.current = label(row, '', GREEN, 11, True)
        line(card, '最近 24 次评测的平均顺位改善  ·  基准减候选，正值表示候选领先', MUTED)
        self.chart = tk.Canvas(card, bg=PANEL, highlightthickness=0, height=130)
        self.chart.pack(fill='x')
        self.chart.bind('<Configure>', lambda _: self._draw_chart())
        versions = _card(body)
        actions = tk.Frame(versions, bg=PANEL)
        actions.pack(fill='x', pady=4)
        self.export_button = self.app._btn(actions, '导出所选模型', self._export, bg='#087C70', bold=True)
        self.export_button.pack(side='right')
        self.restore = self.app._btn(actions, '切换至此版本', self._restore, fg=BLUE)
        self.restore.pack(side='right', padx=6)
        self.selector = ttk.Combobox(actions, state='readonly', width=20)
        self.selector.pack(side='left', fill='x', expand=True)
        self.selector.bind('<<ComboboxSelected>>', lambda _: self._selected())
        self.detail = line(versions)
        line(versions, '停止训练后可导出或切换。仅晋级版本和内置模型可在下一次游戏会话启用。', MUTED)
        line(versions, '导出的 ZIP 可提交给维护者评测，不会自动上传或替换官方模型。', MUTED)

    def _browse(self):
        path = filedialog.askopenfilename(parent=self, title='选择训练环境的 Python 解释器',
                                          filetypes=[('Python', 'python.exe')])
        if path:
            field = self.fields['trainer']
            field.delete(0, 'end')
            field.insert(0, path)

    def _read_settings(self):
        settings = {'trainer': self.fields['trainer'].get().strip()}
        for key, title in FIELDS:
            value = self.fields[key].get()
            try:
                settings[key] = OPTIONS[key][value] if key in OPTIONS else int(value)
            except (KeyError, ValueError):
                raise ValueError(f'请检查「{title}」的输入') from None
            if key in LIMITS:
                lo, hi = LIMITS[key]
                if not lo <= settings[key] <= hi:
                    raise ValueError(f'「{title}」应为 {lo} 至 {hi} 的整数')
        return settings

    def _notify(self, text, color=GOLD):
        self.notice.configure(text=text, fg=color)
        if text:
            self.notice.pack(fill='x', pady=2)
        else:
            self.notice.pack_forget()

    def _command(self, action):
        self._notify('')
        try:
            action()
        except Exception as exc:
            self._notify(str(exc), RED)
        self.app.dashboard.refresh_coach()

    def _toggle(self):
        action = {'running': self.coach.pause, 'waiting': self.coach.pause, 'paused': self.coach.resume}
        self._command(action.get(self.run_state, self._start))

    def _start(self):
        settings = self._read_settings()
        self.coach.start(settings)
        if self.n not in settings['players']:
            self.rules.current(settings['players'][0]-3)

    def refresh(self, snapshot):
        if self.export_task and self.export_task.done():
            try:
                self._notify(f'已导出至 {self.export_task.result()}', GREEN)
            except Exception as exc:
                self._notify(f'导出失败 · {exc}', RED)
            self.export_task = None
        self.run_state = snapshot['status']
        title, color = TRAINING_STATE[self.run_state]
        self.status.configure(text=title, fg=color)
        phase = snapshot['phase'] or '本地自对抗'
        if snapshot['players']:
            phase = RULES[snapshot['players']] + '  ·  ' + phase
        done, total = snapshot['done'], snapshot['total']
        self.progress.configure(value=done if total else 0, maximum=total or 1)
        self.progress_label.configure(text=phase + (f'    {done:,} / {total:,}' if total else ''))
        self.message.configure(text=snapshot['message'], fg=RED if self.run_state == 'error' else MUTED)
        self.editable = self.run_state in ('stopped', 'error') and self.export_task is None
        enabled = 'normal' if self.editable else 'disabled'
        for key, field in self.fields.items():
            field.configure(state='readonly' if key in OPTIONS and self.editable else enabled)
        self.browse.configure(state=enabled)
        active = self.run_state in ('running', 'waiting', 'paused')
        self.stop.configure(state='normal' if active else 'disabled')
        self.toggle.configure(text='继续训练' if self.run_state == 'paused' else '暂停训练' if active else '开始训练',
                              state='normal' if active else enabled)
        self.models = snapshot['models']
        self._show_models()

    def _show_models(self):
        self.n = 3 + self.rules.current()
        if not self.models:
            self.current.configure(text='本地模型索引不可用')
            for widget in (self.restore, self.export_button, self.selector):
                widget.configure(state='disabled')
            return
        self.selector.configure(state='readonly')
        model = self.models[str(self.n)]
        active = model['active']
        name = '内置发布模型' if active == 'official' else active
        self.current.configure(text=f"当前启用 {name}    累计自对抗 {model['games']:,} 场")
        versions = model['versions'][::-1]
        if self.versions != versions:
            self.versions = versions
            self.selector.configure(values=list(map(_version_name, versions)))
            self.selector.current(0)
            self._draw_chart()
        self._selected()

    def _selected(self):
        row = self.versions[self.selector.current()]
        active = self.models[str(self.n)]['active'] == row['version']
        available = self.editable and row['available']
        self.restore.configure(state='normal' if available and row['promoted'] and not active else 'disabled')
        self.export_button.configure(state='normal' if available and row['version'] != 'official' else 'disabled')
        text = '内置发布模型' if row['version'] == 'official' else f"本轮自对抗 {row['games']:,} 场"
        if row['rank'] is not None and row['baseline'] is not None:
            text += f"  ·  平均顺位 {row['rank']:.3f}  ·  基准 {row['baseline']:.3f}"
            if row.get('lower_bound') is not None:
                text += f"  ·  改善下限 {row['lower_bound']:+.3f}"
        if active:
            text += '  ·  已启用'
        if not row['promoted']:
            text += '  ·  未晋级，仅供送评'
        self.detail.configure(text=text)

    def _draw_chart(self):
        data = [row for row in self.versions if row['rank'] is not None and row['baseline'] is not None][:24]
        canvas = self.chart
        canvas.delete('all')
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if not data:
            canvas.create_text(w/2, h/2, text='完成评测后显示顺位变化', fill=MUTED)
            return
        canvas.create_text(62, h, text=data[-1]['version'], anchor='sw', fill=MUTED)
        if len(data) > 1:
            canvas.create_text(w-10, h, text=data[0]['version'], anchor='se', fill=MUTED)
        h -= 20
        gains = [row['baseline'] - row['rank'] for row in reversed(data)]
        scale = max(.001, max(map(abs, gains)))
        for level in (-1, 0, 1):
            y = h/2 - (h/2-16)*level
            canvas.create_text(0, y, text=f'{level*scale:+.3f}', anchor='w', fill=MUTED)
            canvas.create_line(62, y, w-10, y, fill=MUTED if not level else '#354256')
        points = [(70 + (w-90)*i/max(1, len(gains)-1), h/2 - (h/2-16)*gain/scale)
                  for i, gain in enumerate(gains)]
        if len(points) > 1:
            canvas.create_line(points, fill=BLUE, width=2)
        for (x, y), gain in zip(points, gains):
            canvas.create_oval(x-4, y-4, x+4, y+4, fill=GREEN if gain > 0 else RED if gain < 0 else MUTED, outline='')

    def _restore(self):
        version = self.versions[self.selector.current()]['version']
        self._command(lambda: self.coach.rollback(self.n, version))

    def _export(self):
        n = self.n
        version = self.versions[self.selector.current()]['version']
        folder = filedialog.askdirectory(parent=self, title='选择导出目录')
        if folder:
            worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='model-export')
            self.export_task = worker.submit(self.coach.export, n, Path(folder), version=version)
            worker.shutdown(wait=False)
            self._notify(f'正在导出 {RULES[n]} {version}…')
            self.app.dashboard.refresh_coach()

    def _close(self):
        if self.export_task:
            self.withdraw()
        else:
            self.destroy()
