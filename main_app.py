"""Single-page monitor and foreground-only session worker."""
from __future__ import annotations

import os
from copy import copy
import threading
import time
import tkinter as tk
from tkinter import ttk

# Tile scans are already parallel. Avoid nested BLAS pools.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from PIL import ImageTk
import win32gui

from overlay import ScoreOverlay
from autoplay import Settings
from autoplay_session import AutoplaySession
from adaptive import Planner
from discard_policy import load_policy
from dashboard import Dashboard, PANEL, TEXT
from board_recognizer import BoardRecognizer, resource_path
from screen_capture import GameTarget, StopHotkey, capture_rect, list_candidate_windows, stop_key_down


class MajsoulAdvisorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.withdraw()
        self.stop_event = threading.Event()
        self._cfg_lock = threading.Lock()
        self._autoplay = None
        self.recognizer = BoardRecognizer()
        self.target = None
        self.overlay = None
        self.overlay_deadline = 0.
        self.coverage_var = tk.BooleanVar(value=False)
        self.preview_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value='等待雀魂窗口')
        self.tk_icons_sm = {code: ImageTk.PhotoImage(im.resize((28, 45)))
                            for code, im in self.recognizer.ui_icons.items()}
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TCombobox', fieldbackground=PANEL, background=PANEL, foreground=TEXT)
        style.map('TCombobox', fieldbackground=[('readonly', PANEL)], foreground=[('readonly', TEXT)],
                  selectbackground=[('readonly', PANEL)], selectforeground=[('readonly', TEXT)])
        self.dashboard = Dashboard(self)
        self._aggression = self.dashboard.prefs.aggression
        self._style_changed = False
        self.dashboard.show()
        self._discover()
        self._start_monitor_thread()
        self._poll_stop_key()
        root.protocol('WM_DELETE_WINDOW', self.on_close)

    def _find_target(self):
        self.target = None
        for win in list_candidate_windows(exclude_hwnds=self._own_hwnds()):
            if win.is_majsoul and (target := GameTarget.bind(win)) is not None:
                self.target = target
                self.status_var.set(f'已连接雀魂  {win.rect[2]} × {win.rect[3]}')
                break
        if not self.target:
            self.status_var.set('等待雀魂窗口')
        self.dashboard.refresh()

    def _discover(self):
        if self._autoplay is None:
            self._find_target()
        self.root.after(2500, self._discover)

    def _toggle_autoplay(self):
        if self._autoplay is not None:
            self._stop_autoplay('已停止' + self.dashboard.mode_var.get())
            return
        self._find_target()
        if self.target is None:
            self.dashboard.live = '请先打开雀魂游戏窗口'
            self.dashboard.refresh()
            return
        try:
            settings = Settings(preview=self.preview_var.get(), coverage=self.coverage_var.get())
            if settings.coverage and not self.overlay:
                self.overlay = ScoreOverlay()
            paths = {n: os.getenv(f'MAJSOUL_POLICY_{n}') for n in (3, 4)}
            if self.dashboard.shape4_var.get():
                paths[4] = resource_path('models/offline/shape4/discard4.json')
            policies = {n: load_policy(path, n) for n, path in paths.items() if path}
            planner = Planner(weights=self.dashboard.prefs.weights, aggression=self._aggression,
                              policies=policies)
            session = AutoplaySession(self.recognizer, settings, planner=planner)
            self._stop_hotkey = StopHotkey()
        except Exception as exc:
            self.dashboard.live = f'启动失败 · {exc}'
            self.dashboard.refresh()
            return
        with self._cfg_lock:
            self._autoplay = (session, self.target)
            self._style_changed = False
        self.dashboard.update(session, '请切回雀魂前台', None)

    def _stop_autoplay(self, message='已停止'):
        with self._cfg_lock:
            if self._autoplay is None:
                return
            self._autoplay = None
        if self.overlay:
            self.overlay.hide()
        self._stop_hotkey.close()
        self.dashboard.stopped(message)

    def _autoplay_setting_changed(self):
        self._stop_autoplay('已切换设置，请重新开启')
        self.dashboard.refresh()

    def _set_aggression(self, value):
        with self._cfg_lock:
            self._aggression = value
            if self._autoplay is None:
                return
            # A fresh binding rejects clicks and queued UI updates from the
            # previous calculation without losing round or input history.
            session, target = self._autoplay
            self._autoplay = (session, target)
            self._style_changed = True
        if self.overlay:
            self.overlay.hide()

    def _start_monitor_thread(self):
        threading.Thread(target=self._monitor_thread_fn, daemon=True).start()

    def _monitor_thread_fn(self):
        while not self.stop_event.wait(.15):
            with self._cfg_lock:
                binding = self._autoplay
            if binding is None:
                continue
            if not win32gui.IsWindow(binding[1].hwnd):
                self.root.after(0, self._on_autoplay_update, binding, '目标窗口已关闭', None, True)
            else:
                self._run_autoplay_tick(binding)

    def _btn(self, parent, text, cmd, bg=PANEL, fg=TEXT, bold=False):
        font = ('Microsoft YaHei UI', 9, 'bold' if bold else 'normal')
        return tk.Button(
            parent, text=text, command=cmd, bg=bg, fg=fg,
            activebackground='#475569', activeforeground='#FFFFFF',
            relief=tk.FLAT, padx=10, pady=4, font=font, cursor='hand2'
        )

    def _own_hwnds(self) -> set:
        hwnds = set()
        for widget in (self.root, getattr(self.dashboard, 'window', None)):
            if widget is None:
                continue
            try:
                wid = widget.winfo_id()
                if wid:
                    hwnds.add(wid)
                    parent = win32gui.GetParent(wid)
                    if parent:
                        hwnds.add(parent)
            except Exception:
                pass
        return hwnds

    def _poll_stop_key(self):
        if self.stop_event.is_set():
            return
        if self._autoplay is not None and (stop_key_down() or self._stop_hotkey.pressed.is_set()):
            self._stop_autoplay('F8 已停止')
        if self.overlay and self.overlay.rect and (not self._autoplay or
                time.monotonic() > self.overlay_deadline or
                self._autoplay[1].foreground_rect() != self.overlay.rect):
            self.overlay.hide()
        self.root.after(40, self._poll_stop_key)

    def _run_autoplay_tick(self, binding):
        session, target = binding
        with self._cfg_lock:
            if self._autoplay is not binding:
                return
            if self._style_changed:
                session.planner.aggression = self._aggression
                session.preview_key = session.coverage_cache = None
                self._style_changed = False

        def active():
            with self._cfg_lock:
                return (self._autoplay is binding and not self.stop_event.is_set()
                        and not self._stop_hotkey.pressed.is_set())

        try:
            rect = target.foreground_rect()

            def grab():
                if not rect or not active() or target.foreground_rect() != rect:
                    return None
                image = capture_rect(*rect, layered=not session.settings.coverage)
                if image is None or not active() or target.foreground_rect() != rect:
                    return None
                return np.asarray(image, dtype=np.uint8)

            def click(point):
                return bool(not session.settings.passive and rect and active() and target.click(point, rect, active))

            message = session.tick(grab, click)
            if active():
                if session.settings.coverage:
                    self.root.after(0, self._set_scores, binding, rect, session.scores, time.monotonic())
                # Keep this frame's decision and prediction together even if
                # Tk processes the callback after the next observation.
                view = copy(session)
                view.round = copy(session.round)
                view.planner = copy(session.planner)
                self.root.after(0, self._on_autoplay_update, binding, message, view.analysis, False, view)
        except Exception as exc:
            if active():
                self.root.after(0, self._on_autoplay_update, binding, str(exc), None, True)

    def _set_scores(self, binding, rect, scores, observed):
        if self._autoplay is not binding or self.stop_event.is_set():
            return
        self.overlay_deadline = observed + 1.3
        try:
            if rect and rect == binding[1].foreground_rect() and time.monotonic() < self.overlay_deadline:
                self.overlay.show(rect, scores)
            else:
                self.overlay.hide()
        except Exception as exc:
            self._stop_autoplay(f'覆盖显示失败 · {exc}')

    def _on_autoplay_update(self, binding, message, analysis, error=False, view=None):
        if self._autoplay is not binding or self.stop_event.is_set():
            return
        if error:
            self._stop_autoplay('已停止 · ' + message)
            return
        self.dashboard.update(view if view is not None else binding[0], message, analysis)

    def on_close(self):
        self.stop_event.set()
        self.dashboard.save_style()
        self._stop_autoplay()
        try:
            if self.overlay:
                self.overlay.close()
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass


def main():
    root = tk.Tk()
    app = MajsoulAdvisorApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
