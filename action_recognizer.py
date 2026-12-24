"""Locate action prompts and the optional meld picker in client-area RGB frames."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from autoplay import Action
from board_recognizer import BoardRecognizer, DetectedBox, _effective_height, frame_bounds, resource_path
from mahjong_engine import code_to_34


@dataclass(frozen=True)
class Hit:
    point: tuple[int, int]
    score: float
    partial: bool = False


def center(box: DetectedBox) -> tuple[int, int]:
    x0, y0, x1, y1 = box.box
    return (x0 + x1) // 2, (y0 + y1) // 2


def discard_box(boxes, code):
    # Prefer drawing and discarding the same tile when possible. Keep red fives distinct.
    return next((b for b in reversed(boxes) if b.label == code and b.score >= 0.60), None)


def _canvas(frame):
    left, top, right, bottom = frame_bounds(frame)
    return (left + right) / 2, (top + bottom) / 2, _effective_height(right - left, bottom - top)


class ActionRecognizer:
    def __init__(self):
        # Scale the search strip once, then search for the central glyphs at several UI sizes.
        self.templates = []
        with np.load(resource_path('assets/actions.npz'), allow_pickle=False) as data:
            for name in data.files:
                # A 144px glyph at the native 1080p UI scale becomes 40px here.
                # Small controls need closer steps to distinguish the two scripts.
                widths = (range(11, 23) if name == 'back' else
                          (26, 28, 30, 32, 34, 36, 38, 40, 42, 45, 49, 53, 57, 63))
                for sample in data[name]:
                    for width in widths:
                        height = round(width * sample.shape[0] / sample.shape[1])
                        template = cv2.resize(sample, (width, height), interpolation=cv2.INTER_AREA)
                        self.templates.append((name, template))
                        if name == 'back' and width <= 14:
                            # At small scales a pixel of offset can crop the arrow's edge.
                            short = cv2.resize(sample, (width, height - 1), interpolation=cv2.INTER_AREA)
                            self.templates.append((name, short))

    def buttons(self, frame: np.ndarray) -> dict[str, Hit]:
        cx, cy, unit = _canvas(frame)
        if unit < 240:
            return {}
        # Search relative to the table, but return points in capture coordinates.
        top, bottom = round(cy + 0.055 * unit), round(cy + 0.365 * unit)
        left, right = round(cx - 0.84 * unit), round(cx + 0.88 * unit)
        ratio = 300 / unit
        strip = cv2.resize(frame[top:bottom, left:right], None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
        if gray.max() < 135:
            return {}
        hits, widths = {}, {}
        for name, template in self.templates:
            # The return arrow belongs only to the multi-choice dialog.
            xoff = gray.shape[1] // 2 if name == 'back' else 0
            response = cv2.matchTemplate(gray[:, xoff:], template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(response)
            if score < (0.79 if name == 'back' else 0.71) or (name in hits and hits[name].score >= score):
                continue
            th, tw = template.shape
            point = (left + round((xoff + x + tw / 2) / ratio), top + round((y + th / 2) / ratio))
            hits[name] = Hit(point, score)
            widths[name] = tw
        # Suppress weak secondary matches at the same physical location.
        result = {}
        for name, hit in sorted(hits.items(), key=lambda item: -item[1].score):
            if not any(abs(other.point[0] - hit.point[0]) < 0.09 * unit and
                       abs(other.point[1] - hit.point[1]) < 0.06 * unit for other in result.values()):
                result[name] = hit
        # The river also falls inside this strip. A weak isolated match there
        # is insufficient for ron. Keep small glyphs beside a real action row.
        # A replay control can resemble a faint, isolated North prompt.
        if 'kita' in result and result['kita'].score < .78 and 'skip' not in result:
            del result['kita']
        ron = result.get('ron')
        if ron and ron.score < 0.80 and not any(
                name in {'skip', 'pon', 'chi', 'kan'} and abs(hit.point[1] - ron.point[1]) < 0.045 * unit
                for name, hit in result.items()):
            del result['ron']
        if len(result) == 1 and result.keys() & {'skip', 'pon'}:
            anchor, = result
            if anchor == 'skip' and result[anchor].score < .78:
                return result
            # A highlight at either edge of the button can wash out the full
            # template. Require a stronger central glyph match on the same
            # row and scale as the full button, never a guessed position.
            target = 'kan' if anchor == 'skip' else 'skip'
            minimum = .82 if target == 'kan' else .75
            sx, sy = result[anchor].point
            width = widths[anchor]
            for name, template in self.templates:
                th, tw = template.shape
                if name != target or abs(tw - width) > .15 * width:
                    continue
                inset = round(.23 * tw)
                glyph = template[:, inset:-inset]
                response = cv2.matchTemplate(gray, glyph, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(response)
                if score < minimum or (name in result and score <= result[name].score):
                    continue
                x = left + round((x + glyph.shape[1] / 2) / ratio)
                y = top + round((y + th / 2) / ratio)
                if abs(y - sy) < .03 * unit and 1.1 * tw < abs(x - sx) * ratio < 3 * tw:
                    result[name] = Hit((x, y), score, partial=True)
        return result


def _picker_tiles(frame: np.ndarray, recognizer: BoardRecognizer, theme: str):
    """Find upright 80x120 faces, grouping touching tiles but excluding the hand and river."""
    cx, cy, unit = _canvas(frame)
    if unit < 240:
        return []
    x0, y0 = round(cx - 0.61 * unit), round(cy - 0.04 * unit)
    roi = frame[y0:round(cy + 0.34 * unit), x0:round(cx + 0.61 * unit)]
    mask = cv2.inRange(roi, (158, 158, 150), (255, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects, crops = [], []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not 0.078 * unit <= height <= 0.128 * unit:
            continue
        n = round(width / (height * 0.68))
        if not 1 <= n <= 4 or not 0.55 <= width / (height * n) <= 0.81:
            continue
        pitch = width / n
        for i in range(n):
            l, r = round(x + i * pitch), round(x + (i + 1) * pitch)
            rects.append((x0 + l, y0 + y, x0 + r, y0 + y + height))
            # Compare both full-body and inner-face layouts.
            for inset_x, inset_y in ((0.045, 0.11), (0.025, 0.03)):
                dx, dy = round(inset_x * pitch), round(inset_y * height)
                crop = roi[y + dy:y + height - round(height * 0.03), l + dx:r - dx]
                crops.append(cv2.resize(crop, (recognizer.hand_w, recognizer.hand_h)))
    if not crops:
        return []
    scores, labels, _ = recognizer.hand_face_banks[theme].match_batch(np.stack(crops))
    tiles = []
    for i, rect in enumerate(rects):
        j = 2 * i + int(scores[2 * i + 1] > scores[2 * i])
        if scores[j] >= 0.54:
            tiles.append(DetectedBox(labels[j], float(scores[j]), rect))
    return tiles


def picker_point(frame, recognizer, theme: str, action: Action):
    tiles = _picker_tiles(frame, recognizer, theme)
    groups = []
    for tile in sorted(tiles, key=lambda b: b.box[0]):
        l, t, r, b = tile.box
        for group in groups:
            prev = group[-1].box
            if abs(t - prev[1]) < 0.18 * (b - t) and abs(l - prev[2]) < 0.26 * (r - l):
                group.append(tile)
                break
        else:
            groups.append([tile])
    for group in groups:
        labels = [tile.label for tile in group]
        if action.consume:
            if action.kind == 'kan':
                if not all(code_to_34(c) == code_to_34(action.consume[0]) for c in labels):
                    continue
            elif Counter(labels) not in (Counter(action.consume), Counter((*action.consume, action.called))):
                continue
        elif len(group) < 2:
            continue
        return center(group[0])
    return None
