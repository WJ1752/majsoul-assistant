"""Verify foreground guards and Tk controls with input/capture mocked."""
import sys
from pathlib import Path
import tempfile
import logging
import json
import unittest
from unittest.mock import Mock, call, patch

if sys.platform == 'win32':
    import main_app as app
    from PIL import Image
    from board_recognizer import RecognitionResult
    from mahjong_engine import BoardState, recommend_discards
    import screen_capture as capture


@unittest.skipUnless(sys.platform == 'win32', 'Windows only')
class MouseInput(unittest.TestCase):
    rect = (-1100, 30, 960, 540)
    point = (650, 400)

    def setUp(self):
        self.api = self.enterContext(patch.object(capture, 'win32api'))
        self.gui = self.enterContext(patch.object(capture, 'win32gui'))
        self.proc = self.enterContext(patch.object(capture, 'win32process'))
        self.enterContext(patch.object(capture, 'get_client_screen_rect', return_value=self.rect))
        self.enterContext(patch.object(capture.time, 'sleep'))
        self.gui.GetForegroundWindow.return_value = 17
        self.gui.WindowFromPoint.return_value = 23
        self.gui.GetAncestor.return_value = 17
        self.gui.GetWindowText.return_value = '雀魂 - Browser'
        self.proc.GetWindowThreadProcessId.return_value = (1, 42)
        self.api.GetAsyncKeyState.return_value = 0
        self.api.GetCursorPos.side_effect = [(7, 12), (-450, 430), (-450, 430)]
        self.target = capture.GameTarget(17, 42, True)

    def send(self):
        return self.target.click(self.point, self.rect, lambda: True)

    def test_foreground_click_and_restore(self):
        self.assertTrue(self.send())
        self.assertEqual(self.api.SetCursorPos.call_args_list, [call((-450, 430)), call((7, 12))])
        self.assertEqual(self.api.mouse_event.call_args_list, [
            call(capture.win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0),
            call(capture.win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)])

    def test_hotkey_message_is_latched_and_released(self):
        self.gui.PeekMessage.return_value = (1, (0, capture.win32con.WM_HOTKEY, 1, 0, 0, (0, 0)))
        hotkey = capture.StopHotkey()
        try:
            self.assertTrue(hotkey.pressed.wait(1))
        finally:
            hotkey.close()
        self.gui.UnregisterHotKey.assert_called_once_with(None, 1)

    def test_wrong_target_or_window_size(self):
        self.assertFalse(self.target.click((960, 400), self.rect, lambda: True))
        self.assertFalse(self.target.click(self.point, (0, 0, 1920, 1080), lambda: True))
        self.gui.GetForegroundWindow.return_value = 18
        self.assertFalse(self.send())
        self.gui.GetForegroundWindow.return_value = 17
        self.gui.GetWindowText.return_value = 'Unrelated Tab'
        self.assertFalse(self.send())
        self.gui.GetWindowText.return_value = '雀魂'
        self.proc.GetWindowThreadProcessId.return_value = (1, 75)
        self.assertFalse(self.send())
        self.api.SetCursorPos.assert_not_called()
        self.api.mouse_event.assert_not_called()

    def test_key_down_or_occluded(self):
        for key in (capture.win32con.VK_F8, capture.win32con.VK_LBUTTON, capture.win32con.VK_RBUTTON):
            self.api.GetAsyncKeyState.side_effect = lambda vk: 0x8000 if vk == key else 0
            self.assertFalse(self.send())
        self.api.GetAsyncKeyState.side_effect = None
        self.gui.GetAncestor.return_value = 99
        self.assertFalse(self.send())
        self.api.mouse_event.assert_not_called()

    def test_cancelled_during_mouse_movement(self):
        active = Mock(side_effect=[True, False])
        self.assertFalse(self.target.click(self.point, self.rect, active))
        self.api.mouse_event.assert_not_called()

    def test_manual_cursor_movement(self):
        self.api.GetCursorPos.side_effect = [(7, 12), (30, 40), (30, 40)]
        self.assertFalse(self.send())
        self.api.SetCursorPos.assert_called_once()
        self.api.mouse_event.assert_not_called()


@unittest.skipUnless(sys.platform == 'win32', 'Windows only')
class NativeOverlay(unittest.TestCase):
    def test_offscreen_paint_hit_test_and_cleanup(self):
        from overlay import GREEN, Marker, ScoreOverlay
        layer = ScoreOverlay()
        self.addCleanup(layer.close)
        gui, con = layer.gui, layer.con
        marker = Marker('1m', -238.7, GREEN, (50, 420, 88, 440))
        # Only exercise the helper's own window, outside the visible desktop.
        with patch.object(gui, 'DrawText', wraps=gui.DrawText) as draw:
            layer.show((-28000, -28000, 960, 540), (marker,))
            self.assertIn('-238.7', [c.args[1] for c in draw.call_args_list])
        hwnd, = layer.items
        ex = gui.GetWindowLong(hwnd, con.GWL_EXSTYLE)
        self.assertTrue(ex & con.WS_EX_TRANSPARENT)
        self.assertTrue(ex & con.WS_EX_NOACTIVATE)
        self.assertEqual(gui.SendMessage(hwnd, con.WM_NCHITTEST, 0, 0), con.HTTRANSPARENT)
        layer.show(layer.rect, ())
        self.assertFalse(gui.IsWindow(hwnd))
        self.assertIsNone(layer.rect)


@unittest.skipUnless(sys.platform == 'win32', 'Windows only')
class Controls(unittest.TestCase):
    def setUp(self):
        root = app.tk.Tk()
        root.withdraw()
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('dashboard.Path.home', return_value=self.home))
        self.enterContext(patch('dashboard.RotatingFileHandler', return_value=logging.NullHandler()))
        window = capture.WindowInfo(17, '雀魂', (0, 0, 1280, 720), True)
        self.enterContext(patch.object(app, 'list_candidate_windows', return_value=[window]))
        self.enterContext(patch.object(app.MajsoulAdvisorApp, '_start_monitor_thread'))
        self.target = self.enterContext(patch.object(app.GameTarget, 'bind')).return_value
        self.target.foreground_rect.return_value = window.rect
        self.capture = self.enterContext(patch.object(app, 'capture_rect', return_value=Image.new('RGB', (1280, 720))))
        self.stop = self.enterContext(patch.object(app, 'stop_key_down', return_value=False))
        self.hotkey = self.enterContext(patch.object(app, 'StopHotkey')).return_value
        self.hotkey.pressed.is_set.return_value = False
        self.ui = app.MajsoulAdvisorApp(root)
        self.addCleanup(self.ui.on_close)
        # A later test may run the Tk event loop in another interpreter.
        # Remove outstanding timers before destroying this test's widgets.
        def cancel_callbacks():
            for job in root.tk.call('after', 'info'):
                root.after_cancel(job)
        self.addCleanup(cancel_callbacks)
        self.ui.dashboard.window.geometry('820x520+-28000+-28000')

    def test_dashboard_controls_fit_minimum_size(self):
        page = self.ui.dashboard
        self.ui.root.update()
        def children(parent):
            for widget in parent.winfo_children():
                yield widget
                yield from children(widget)
        controls = list(children(page.window))
        self.assertFalse(any(isinstance(w, (app.tk.Scale, app.ttk.Scale, app.tk.Checkbutton)) for w in controls))
        mode_box, = (w for w in controls if isinstance(w, app.ttk.Combobox))
        self.assertEqual(mode_box.get(), '托管')
        self.assertEqual(page.run['text'], '开启托管')
        for widget in (mode_box, page.run, page.folder_button, page.review_button, page.rematch_button, page.learning_button,
                       page.best, page.current_expectation,
                       page.previous_label, page.previous_expectation, page.note):
            self.assertTrue(widget.winfo_ismapped())
        self.assertFalse(hasattr(page, 'log'))
        self.target.click.assert_not_called()

    def test_training_controls_without_game_and_session_pause(self):
        page, coach = self.ui.dashboard, self.ui.coach
        snapshot = coach.snapshot()
        self.assertEqual(snapshot['status'], 'stopped')
        self.enterContext(patch.object(coach, 'snapshot', return_value=snapshot))
        start = self.enterContext(patch.object(coach, 'start'))
        with patch.object(app, 'list_candidate_windows', return_value=[]):
            self.ui._find_target()
            self.assertIsNone(self.ui.target)
            page.learning_button.invoke()
        window = page.learning_window
        window.geometry('760x480+-28000+-28000')
        page.learning_button.invoke()
        self.assertIs(window, page.learning_window)
        self.ui.root.update()
        for widget in (window.toggle, window.stop, window.fields['stage'], window.fields['players']):
            self.assertTrue(widget.winfo_ismapped())
            self.assertGreater(widget.winfo_width(), 60)
        window.fields['stage'].current(2)
        window.fields['players'].current(2)
        window.fields['device'].current(1)
        window.fields['threads'].delete(0, 'end')
        window.toggle.invoke()
        start.assert_not_called()
        self.assertIn('CPU', window.notice['text'])
        window.fields['threads'].insert(0, '4')
        window.toggle.invoke()
        start.assert_called_once_with(snapshot['settings'] | dict(stage=3, players=[4], device='cpu', threads=4))
        self.assertEqual(window.rules.get(), '四麻')
        snapshot.update(status='running', players=4, phase='自对抗', done=3, total=16)
        page.refresh_coach()
        self.assertEqual(window.fields['threads']['state'], 'disabled')
        self.assertIn('3 / 16', window.progress_label['text'])
        for state, action in [('running', 'pause'), ('paused', 'resume'), ('waiting', 'stop')]:
            snapshot.update(status=state)
            page.refresh_coach()
            with patch.object(coach, action) as method:
                (window.stop if action == 'stop' else window.toggle).invoke()
                method.assert_called_once_with()
        window.destroy()
        with patch.object(coach, 'set_playing') as playing:
            with patch.object(app, 'session_actors', side_effect=ValueError('模型无效')):
                page.run.invoke()
            self.assertIsNone(self.ui._autoplay)
            page.run.invoke()
            page.run.invoke()
            self.assertEqual(playing.call_args_list, [call(True), call(False)] * 2)
        self.target.click.assert_not_called()

    def test_training_history_candidate_export_and_rollback(self):
        page, coach = self.ui.dashboard, self.ui.coach
        snapshot = coach.snapshot()
        model = snapshot['models']['3']
        model['active'] = 'v000001'
        model['versions'].extend([
            dict(version='v000001', stage=1, games=16, rank=1.8, baseline=2., promoted=True, available=True),
            dict(version='v000002', stage=2, games=32, rank=2.1, baseline=2., promoted=False, available=True)])
        self.enterContext(patch.object(coach, 'snapshot', return_value=snapshot))
        page.learning_button.invoke()
        window = page.learning_window
        window.geometry('760x480+-28000+-28000')
        tabs, = (w for w in window.winfo_children() if isinstance(w, app.ttk.Notebook))
        tabs.select(1)
        self.ui.root.update()
        self.assertIn('仅供送评', window.detail['text'])
        self.assertEqual(window.restore['state'], 'disabled')
        self.assertEqual(len([i for i in window.chart.find_all() if window.chart.type(i) == 'oval']), 2)
        for widget in (window.export_button, window.restore, window.selector):
            self.assertTrue(widget.winfo_ismapped())
            self.assertGreater(widget.winfo_width(), 60)
        with patch('learning_view.filedialog.askdirectory', return_value=str(self.home)), \
             patch.object(coach, 'export', return_value=self.home/'model.zip') as export:
            window.export_button.invoke()
            if window.export_task:
                window.export_task.result(timeout=2)
                page.refresh_coach()
            export.assert_called_once_with(3, self.home, version='v000002')
            self.assertIn('model.zip', window.notice['text'])
        window.selector.current(2)
        window.selector.event_generate('<<ComboboxSelected>>')
        self.assertEqual(window.export_button['state'], 'disabled')
        with patch.object(coach, 'rollback') as rollback:
            window.restore.invoke()
            rollback.assert_called_once_with(3, 'official')
        self.capture.assert_not_called()

    def test_rematch_is_opt_in_for_one_autoplay_session(self):
        page = self.ui.dashboard
        self.assertFalse(page.auto_rematch)
        page.rematch_button.invoke()
        page.run.invoke()
        session = self.ui._autoplay[0]
        self.assertTrue(session.auto_rematch)
        page.update(session, '单场结算 · 等待再来一场', None)
        self.assertIn('单场结算', page.status['text'])
        page.rematch_button.invoke()
        self.assertFalse(session.auto_rematch)
        page.rematch_button.invoke()
        self.assertTrue(session.auto_rematch)
        page.run.invoke()
        self.assertFalse(page.auto_rematch)
        page.rematch_button.invoke()
        for mode in ('推荐', '覆盖'):
            page.mode_var.set(mode)
            page._mode_changed()
            self.assertEqual(page.rematch_button['state'], 'disabled')
            page.rematch_button.invoke()
            self.assertFalse(page.auto_rematch)
        self.target.click.assert_not_called()

    def test_record_shortcuts_without_game(self):
        page = self.ui.dashboard
        folder = self.home / '.majsoul-advisor' / 'exports'
        with patch('dashboard.os.startfile') as launch:
            page.folder_button.invoke()
            launch.assert_called_once_with(folder)
            self.assertTrue(folder.is_dir())
            launch.side_effect = OSError('拒绝访问')
            page.folder_button.invoke()
            self.assertIn('无法打开记录目录', page.hint)
        page.review_button.invoke()
        window = page.review_window
        window.geometry('820x520+-28000+-28000')
        page.review_button.invoke()
        self.assertIs(page.review_window, window)
        path = folder / 'round.json'
        path.write_text(json.dumps(dict(schema='advisor.review.v1', events=[
            dict(id=1, round=1, board=dict(hand=['1m'])), dict(id=2, round=1, board_id=1)
        ])), encoding='utf8')
        buttons = {button['text']: button for bar in window.winfo_children()
                   for button in bar.winfo_children() if isinstance(button, app.ttk.Button)}
        detail, = (w for w in window.winfo_children() if isinstance(w, app.tk.Text))
        with patch('review_view.filedialog.askopenfilename', return_value=str(path)):
            buttons['打开 JSON'].invoke()
        buttons['下一条'].invoke()
        self.assertIn('#2', detail.get('1.0', 'end'))
        self.assertIn('一万', detail.get('1.0', 'end'))
        buttons['当前会话'].invoke()
        self.assertIn('暂无事件', detail.get('1.0', 'end'))
        window.destroy()
        self.target.click.assert_not_called()

    def test_current_and_previous_projections_and_round_reset(self):
        page = self.ui.dashboard
        page.mode_var.set('推荐')
        page._mode_changed()
        page.run.invoke()
        s = self.ui._autoplay[0]
        b = BoardState('1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z 7z'.split(), wall_remaining=24)
        s.round.observe(b)
        advice = recommend_discards(b)
        s.planner.observe(b)
        s.decision = s.actor.decide(b, {'riichi'}, None, advice)
        label = s.decision.label
        s.input_status = 'preview'
        s._remember_decision(b, advice, s.decision)
        page.update(s, '预演', (None, RecognitionResult(b, 'default'), advice, 100))
        text = page.current_expectation['text']
        self.assertIn('模型选择概率', text)
        self.assertTrue(page.options)
        self.assertEqual(page.option_cells[0][0]['text'], page.options[0][0])
        self.assertIn('切后', page.draw_label['text'])
        self.assertIn('估计危险度', page.table['text'])
        self.assertIn('四麻模型', page.metrics[4])
        self.assertIn('进张', text)
        self.assertIn('暂无', page.previous_label['text'])
        options, public = page.options, page.public
        s._finish_decision()
        # The player can ignore a recommendation and the client may reorder tiles.
        actual = '1m' if s.previous_record.action.tile != '1m' else '2m'
        b.hand.remove(actual)
        b.hand.reverse()
        s.waiting_hand = tuple(b.hand)
        s.decision = None
        page.update(s, '等待摸牌', None)
        self.assertIn(text, page.current_expectation['text'])
        self.assertIn('上一手快照', page.detail['text'])
        self.assertEqual(page.hand, s.waiting_hand)
        self.assertEqual(page.action, '已切一万' if actual == '1m' else '已切二万')
        self.assertEqual(page.options, options)
        self.assertEqual(page.public, public)
        self.assertIn('上一手', page.option_title['text'])
        self.assertIn('一万 二万 三万', page.previous_hand['text'])
        self.assertEqual(page.previous_expectation['text'], text.replace('进张', '当时进张'))
        self.assertIn(label, page.previous_label['text'])
        self.assertIn('建议', page.previous_label['text'])
        self.assertIn('预计放铳损失', page.previous_label['text'])
        b.rivers[0].append(actual)
        page.update(s, '等待摸牌', (None, RecognitionResult(b, 'default'), recommend_discards(b), 80))
        self.assertEqual(page.options, options)
        self.assertIn('上一手', page.option_title['text'])
        self.assertIn('当前', page.current_expectation['text'])
        self.assertNotIn('估计危险度', page.table['text'])
        self.assertFalse(page.snapshot)
        self.ui.root.update()
        for widget in (page.previous_label, page.previous_expectation, page.note):
            self.assertGreaterEqual(widget.winfo_width(), widget.winfo_reqwidth())
            self.assertGreaterEqual(widget.winfo_height(), widget.winfo_reqheight())
        s.round.active = False
        s._reset_round()
        page.update(s, '结算', None)
        self.assertIn('暂无', page.previous_label['text'])
        self.assertFalse(page.options)
        self.assertEqual(page.previous_expectation['text'], '—')
        self.target.click.assert_not_called()

    def test_current_wait_changes_after_kan_without_rewriting_previous_decision(self):
        from autoplay import Action
        page = self.ui.dashboard
        page.mode_var.set('推荐')
        page._mode_changed()
        page.run.invoke()
        session = self.ui._autoplay[0]
        board = BoardState('4p 0p 7p 8p 9p 2s 3s 4s 5s 6s 7s 1z 1z 2s'.split(), player_count=3)
        session.round.observe(board)
        session.planner.observe(board)
        advice = recommend_discards(board)
        cut = next(c for c in advice.candidates if c.code == '2s')
        cut.policy_probability = 1.
        session._remember_decision(board, advice, Action('riichi', '2s'))
        session._finish_decision(confirmed=True)
        board.rivers[0].append(board.hand.pop())
        board.riichi[0] = True
        rec = RecognitionResult(board, 'cat', seat_positions=(0, 1, 3))
        for melds, total in (([], 8), ([['6p'] * 4, ['6z'] * 3], 4)):
            board.melds[2] = melds
            page.update(session, '等待摸牌', (None, rec, recommend_discards(board), 100))
            self.assertIn(f'当前进张 {total} 枚', page.detail['text'])
            self.assertIn('当时进张 8 枚', page.previous_label['text'])
            self.assertIn('当时进张 8 枚', page.previous_expectation['text'])
        self.assertIn('三筒×4', page.current_expectation['text'])
        self.assertIn('六筒×0', page.current_expectation['text'])
        self.assertIn('2副露', page.table['text'])
        self.target.click.assert_not_called()

    def test_expectation_distinguishes_missing_samples_and_zero_completions(self):
        from dashboard import expectation
        record = Mock(samples=0, depth=0, candidate=Mock(policy_probability=None))
        self.assertIn('静态评分', expectation(record))
        self.assertNotIn('%', expectation(record))
        record.samples, record.depth = 20, 4
        record.candidate.tenpai_samples = 5
        record.candidate.complete_samples = 0
        self.assertIn('有役听牌及以上 25.0%', expectation(record))
        self.assertIn('模拟自摸和牌 0.0%', expectation(record))
        self.assertIn('和牌平均 —', expectation(record))
        record.candidate = None
        self.assertNotIn('%', expectation(record))

    def test_coverage_discards_late_updates_after_focus_loss_and_stop(self):
        ui = self.ui
        ui.dashboard.mode_var.set('覆盖')
        ui.dashboard._mode_changed()
        with patch.object(app, 'ScoreOverlay') as overlay:
            ui.dashboard.run.invoke()
        binding = ui._autoplay
        self.assertTrue(binding[0].settings.coverage)
        rect = self.target.foreground_rect.return_value
        layer = overlay.return_value
        layer.rect = rect
        scores = (Mock(),)
        now = app.time.monotonic()
        ui._set_scores(binding, rect, scores, now)
        layer.show.assert_called_once_with(rect, scores)
        self.target.foreground_rect.return_value = None
        ui._poll_stop_key()
        layer.hide.assert_called_once()
        self.target.foreground_rect.return_value = rect
        ui.dashboard.run.invoke()
        self.assertEqual(layer.hide.call_count, 2)
        ui._set_scores(binding, rect, scores, now)
        layer.show.assert_called_once()
        self.target.click.assert_not_called()

    def test_default_off_preview_and_hotkey(self):
        ui = self.ui
        self.assertIsNone(ui._autoplay)
        ui.preview_var.set(True)
        ui._autoplay_setting_changed()
        ui.dashboard.run.invoke()
        binding = ui._autoplay
        self.assertTrue(binding[0].settings.preview)
        self.stop.return_value = True
        ui._poll_stop_key()
        self.assertIsNone(ui._autoplay)
        self.assertIn('F8', ui.dashboard.live)
        ui._on_autoplay_update(binding, 'stale', None)
        self.assertIn('F8', ui.dashboard.live)
        self.target.click.assert_not_called()

    def test_short_stop_press_blocks_click_until_tk_stops(self):
        self.ui.dashboard.run.invoke()
        binding = self.ui._autoplay
        self.hotkey.pressed.is_set.return_value = True
        binding[0].tick = lambda grab, click: self.assertFalse(click((10, 20)))
        self.ui._run_autoplay_tick(binding)
        self.target.click.assert_not_called()
        self.ui._poll_stop_key()
        self.assertIsNone(self.ui._autoplay)
        self.hotkey.close.assert_called_once()

    def test_dashboard_automatic_export_and_restart(self):
        page = self.ui.dashboard
        page.mode_var.set('推荐')
        page._mode_changed()
        page.run.invoke()
        session = self.ui._autoplay[0]
        self.assertEqual(session.settings.strategy, '智能推演')
        session.tick(lambda: None, self.target.click)
        page.run.invoke()
        path, = (self.home / '.majsoul-advisor/exports').glob('*.json')
        data = json.loads(path.read_text(encoding='utf8'))
        self.assertTrue(data['settings']['preview'])
        self.assertEqual(set(data['actor_sha256']), {'3', '4'})
        self.assertNotIn('weights', data)
        self.assertEqual(data['events'][0]['phase'], '暂停')
        self.assertIn(path.name, page.hint)
        page.run.invoke()
        self.assertEqual(self.ui._autoplay[0].planner.match.remaining, -1)
        self.assertIn('未知', page.context)
        self.target.click.assert_not_called()

    def test_mode_change_stops_and_requires_restart(self):
        page = self.ui.dashboard
        page.run.invoke()
        page.mode_var.set('推荐')
        page._mode_changed()
        self.assertIsNone(self.ui._autoplay)
        self.assertEqual(page.run['text'], '开启推荐')
        self.target.click.assert_not_called()

    def test_absent_target_blocks_session(self):
        with patch.object(app, 'list_candidate_windows', return_value=[]):
            self.ui.dashboard.run.invoke()
        self.assertIsNone(self.ui._autoplay)
        self.assertIn('打开雀魂', self.ui.dashboard.live)
        self.capture.assert_not_called()

    def test_three_player_details_and_reset(self):
        page = self.ui.dashboard
        page.run.invoke()
        session = self.ui._autoplay[0]
        board = BoardState('1p 2p 3p 4s 5s 6s 2s 3s 5z 5z 7z 7z 7z 1z'.split(), player_count=3,
                           scores=[39900, 21800, 43300], self_dealer=True, rounds_to_all_last=0,
                           round_label='东3局', wall_remaining=18)
        board.riichi[2] = True
        session.round.observe(board)
        advice = recommend_discards(board)
        session.planner.apply(board, advice, float('inf'))
        for seats, labels in [((0, 2, 3), ('下家（上）', '上家（左）')),
                              ((0, 1, 2), ('下家（右）', '上家（上）')),
                              ((), ('下家', '上家'))]:
            rec = RecognitionResult(board, 'default', seat_positions=seats)
            page.update(session, '预演', (None, rec, advice, 300))
            self.assertIn(labels[0] + ' 21,800', page.public)
            self.assertIn(labels[1] + ' 43,300', page.public)
            self.assertIn('立直', page.public)
            self.assertNotIn('对家', page.public)
            self.assertIn('东3局', page.context)
            self.assertIn('直击上家', page.placement)
            self.assertIn('荒牌流局', page.settlement)
            self.assertEqual(page.metrics[4], '三麻模型')
        session.round.active = False
        session._reset_round()
        page.update(session, '结算', None)
        self.assertIn('未知', page.context)
        self.assertNotIn('43,300', page.public)
        self.assertFalse(page.placement or page.settlement or page.stance)
        self.assertEqual(page.metrics[4], '—')

    def test_cancellation_between_capture_and_input(self):
        ui = self.ui
        ui.dashboard.run.invoke()
        binding = ui._autoplay
        actions = []

        def tick(grab, click):
            actions.append(grab() is not None)
            ui._stop_autoplay()
            ui.dashboard.run.invoke()
            actions.append(click((50, 40)))
            actions.append(grab() is not None)

        binding[0].tick = tick
        ui._run_autoplay_tick(binding)
        self.assertEqual(actions, [True, False, False])
        restarted = ui._autoplay
        self.assertIsNotNone(restarted)
        ui._on_autoplay_update(binding, 'stale', None, True)
        self.assertIs(ui._autoplay, restarted)
        binding[0].tick = Mock()
        ui._run_autoplay_tick(binding)
        binding[0].tick.assert_not_called()
        self.target.click.assert_not_called()
