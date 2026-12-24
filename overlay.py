"""Client-pixel score markers. No game input or focus changes."""
from dataclasses import dataclass

from action_recognizer import discard_box
from autoplay import forbidden_discards

GREEN, YELLOW, RED = (72, 233, 151), (255, 215, 66), (255, 95, 94)


@dataclass(frozen=True)
class Marker:
    code: str
    score: float
    color: tuple
    box: tuple


def markers(boxes, candidates, action, previous=None):
    if not action or action.kind not in ('discard', 'riichi'):
        return ()
    illegal = forbidden_discards(previous) if previous else set()
    result = []
    neural = any(getattr(c, 'policy_probability', None) is not None for c in candidates)
    for c in sorted(candidates, key=lambda c: (c.adaptive_score, c.eff_score, -c.danger), reverse=True):
        if c.idx34 in illegal or any(m.code == c.code for m in result):
            continue
        if neural and c.policy_probability is None:
            continue
        if not neural and action.kind == 'riichi' and (c.shanten != 0 or not c.ukeire or c.furiten):
            continue
        tile = discard_box(boxes, c.code)
        if not tile:
            continue
        l, t, r, _ = tile.box
        h = max(14, round((r - l) * .51))
        color = RED if c.danger >= 45 or c.deal_in_points >= 500 else (
            GREEN if c.danger <= 12 and c.deal_in_points < 100 else YELLOW)
        result.append(Marker(c.code, c.adaptive_score, color, (l+1, t-h-4, r-1, t-4)))
        if len(result) == 3:
            break
    return tuple(result)


class ScoreOverlay:
    """One layered, non-activating tool window per visible tile, on Tk's UI thread."""
    def __init__(self):
        import win32gui as gui
        import win32con as con
        self.gui, self.con = gui, con
        self.rect = None
        self.items = {}
        wc = gui.WNDCLASS()
        wc.lpszClassName = f'MajsoulScores{id(self)}'
        wc.hInstance = gui.GetModuleHandle(None)
        wc.lpfnWndProc = {
            con.WM_PAINT: self._paint,
            con.WM_NCHITTEST: self._transparent_hit_test,
        }
        self.instance = wc.hInstance
        self.atom = gui.RegisterClass(wc)

    def _transparent_hit_test(self, *_):
        return self.con.HTTRANSPARENT

    def _paint(self, hwnd, *_):
        from win32api import RGB
        g, k = self.gui, self.con
        dc, ps = g.BeginPaint(hwnd)
        try:
            m = self.items[hwnd]
            rect = g.GetClientRect(hwnd)
            brush = g.CreateSolidBrush(RGB(*m.color))
            try:
                g.FillRect(dc, rect, brush)
            finally:
                g.DeleteObject(brush)
            font = g.LOGFONT()
            font.lfFaceName, font.lfWeight = 'Segoe UI', 700
            text = f'{m.score:.1f}'
            font.lfHeight = -min(round(rect[3]*.78), int(rect[2] / (.59*len(text))))
            handle = g.CreateFontIndirect(font)
            old = g.SelectObject(dc, handle)
            try:
                g.SetBkMode(dc, k.TRANSPARENT)
                g.SetTextColor(dc, RGB(12, 26, 35))
                g.DrawText(dc, text, -1, rect, k.DT_SINGLELINE | k.DT_CENTER | k.DT_VCENTER)
            finally:
                g.SelectObject(dc, old)
                g.DeleteObject(handle)
        finally:
            g.EndPaint(hwnd, ps)
        return 0

    def show(self, rect, scores):
        g, k = self.gui, self.con
        if not scores or not rect:
            self.hide()
            return
        if self.rect == rect and tuple(self.items.values()) == scores:
            return
        self.hide()
        self.rect = rect
        x, y, w, h = rect
        ex = k.WS_EX_LAYERED | k.WS_EX_TRANSPARENT | k.WS_EX_NOACTIVATE | k.WS_EX_TOOLWINDOW
        for m in scores:
            l, t, r, b = m.box
            if not (0 <= l < r <= w and 0 <= t < b <= h):
                continue
            hwnd = g.CreateWindowEx(ex, self.atom, '', k.WS_POPUP, x+l, y+t, r-l, b-t,
                                    0, 0, self.instance, None)
            self.items[hwnd] = m
            g.SetLayeredWindowAttributes(hwnd, 0, 255, k.LWA_ALPHA)
            g.SetWindowPos(hwnd, k.HWND_TOPMOST, x+l, y+t, r-l, b-t, k.SWP_NOACTIVATE | k.SWP_SHOWWINDOW)
            g.UpdateWindow(hwnd)

    def hide(self):
        for hwnd in self.items:
            self.gui.DestroyWindow(hwnd)
        self.items.clear()
        self.rect = None

    def close(self):
        self.hide()
        self.gui.UnregisterClass(self.atom, self.instance)
