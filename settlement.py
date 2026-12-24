"""Identify result screens and their visible controls in RGB captures."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from board_recognizer import _effective_height, frame_bounds, resource_path


@dataclass(frozen=True)
class Settlement:
    kind: str
    confirm: tuple[int, int]
    again: tuple[int, int] | None = None


@lru_cache(maxsize=1)
def _templates():
    with np.load(resource_path('assets/settlement.npz'), allow_pickle=False) as data:
        return dict(data)


def _matches(region, name, scale, threshold):
    template = _templates()[name]
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    normalized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    if any(a < b for a, b in zip(normalized.shape, template.shape)):
        return False
    return cv2.minMaxLoc(cv2.matchTemplate(normalized, template, cv2.TM_CCOEFF_NORMED))[1] >= threshold


def _button(strip, name, unit):
    # Check both the button body and the label, never just the expected point.
    if name == 'confirm':
        mask = cv2.inRange(strip, (185, 135, 40), (255, 255, 180))
        height = 30
    else:
        mask = cv2.inRange(strip, (15, 30, 70), (95, 115, 185))
        height = 43 if name == 'hand' else 49
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (.048 * unit <= h <= .09 * unit and 2.5 * h <= w <= 3.7 * h):
            continue
        # At small scales the cursor can cut into the lower button edge.
        if cv2.contourArea(contour) < .70 * w * h:
            continue
        if _matches(strip[y:y+h, x:x+w], name, height / h, .72):
            return x + w // 2, y + h // 2
    return None


def detect_settlement(frame: np.ndarray) -> Settlement | None:
    left, top, right, bottom = frame_bounds(frame)
    unit = _effective_height(right - left, bottom - top)
    if unit < 210:
        return None
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x0, y0 = round(cx + .55 * unit), round(cy + .33 * unit)
    strip = frame[y0:bottom, x0:right]
    confirm = _button(strip, 'confirm', unit)
    if not confirm:
        hand = _button(strip, 'hand', unit)
        if hand and _matches(frame[round(cy + .14 * unit):y0, x0:right], 'point', 720 / unit, .65):
            return Settlement('hand', (x0 + hand[0], y0 + hand[1]))
        return None

    # A yellow 确认 alone can belong to an unrelated dialog. Require 终局.
    title = frame[top:round(cy - .32 * unit), round(cx - .12 * unit):round(cx + .12 * unit)]
    if not _matches(title, 'title', 672 / unit, .68):
        return None
    point = x0 + confirm[0], y0 + confirm[1]
    x, y = point
    x1, y1 = round(x - .41 * unit), round(y - .06 * unit)
    again = _button(frame[y1:round(y + .06 * unit), x1:round(x - .13 * unit)], 'again', unit)
    if again:
        return Settlement('rewards', point, (x1 + again[0], y1 + again[1]))

    # The winner has a red score band. The rank page shows cyan progress.
    score = frame[round(cy - .28 * unit):round(cy - .19 * unit), round(cx):round(cx + .43 * unit)]
    if cv2.inRange(score, (135, 16, 22), (240, 92, 115)).mean() > 55:
        return Settlement('ranking', point)
    progress = frame[round(cy - .1 * unit):round(cy + .06 * unit),
                     round(cx + .36 * unit):round(cx + .79 * unit)]
    if cv2.inRange(progress, (45, 150, 190), (145, 255, 255)).mean() > 1.5:
        return Settlement('rank', point)
    return None
