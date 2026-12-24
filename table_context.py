"""Read the public scoreboard from the same rectified image as the rivers."""
from collections import Counter, deque
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import cv2
import numpy as np


@lru_cache(maxsize=1)
def templates():
    base = Path(getattr(sys, '_MEIPASS', Path(__file__).parent))
    with np.load(base / 'assets' / 'scoreboard.npz', allow_pickle=False) as data:
        return dict(data)


def _trim(a):
    y, x = np.where(a > 0.31)
    if not len(y):
        return a[:0, :0]
    return a[y.min():y.max()+1, x.min():x.max()+1]


def glyph(a):
    crop = _trim(a)
    if crop.size < 18:
        return np.zeros(16 * 12, np.float32)
    v = cv2.resize(crop.astype(np.float32), (12, 16)).ravel()
    v -= v.mean()
    return v / max(.001, float(np.linalg.norm(v)))


def _similarities(a, family):
    data = templates()
    scores = np.einsum("ij,j->i", data[family], glyph(a))
    by_label = np.full(10, -1.)
    np.maximum.at(by_label, data[family + '_labels'], scores)
    return by_label


def _read(a, family, threshold=.56, margin=.045):
    by_label = _similarities(a, family)
    second, first = by_label.argsort()[-2:]
    if by_label[first] >= threshold and by_label[first] - by_label[second] >= margin:
        return int(first)
    return None


def _score_ink(center, seat):
    r, g, b = np.rot90(center, -seat)[153:211, 80:182].astype(np.float32).transpose(2, 0, 1)
    # Select a band of thin yellow strokes. The much wider turn light is nearby.
    return np.clip(np.minimum((r-b-7)/88, (g-75)/120), 0, 1)


def _dimmed_digits(ink):
    return _split_digits(np.minimum(ink * 1.35, 1.))


def _score_digits(center, seat):
    ink = _score_ink(center, seat)
    cells = _split_digits(ink)
    if cells:
        return cells
    # Dimmed digits can lose the upper and lower strokes of their band.
    # Keep the same geometry and template thresholds on the second pass.
    return _dimmed_digits(ink)


def _split_digits(ink):
    rows = (ink > .31).sum(axis=1)
    good = np.where((rows >= 3) & (rows < 50))[0]
    bands = np.split(good, np.where(np.diff(good) > 1)[0]+1)
    for band in bands:
        if not 12 <= len(band) <= 19:
            continue
        line = _trim(ink[band])
        width = line.shape[1]
        n = round(width / 9.45)
        if not 1 <= n <= 6 or not -4.5 <= width - 9.45*n <= 3:
            continue
        # The least significant digit is always zero. Align the narrow 1
        # from the right edge to avoid shifting the following digits.
        cuts = [0] + [round(width + .5 - 9.45*k) for k in reversed(range(1, n))] + [width]
        return [line[:, l:h] for l,h in zip(cuts, cuts[1:])]
    return []


def _scoreboard(bev):
    # Capturing a client area instead of a decorated window changes the
    # vertical origin of the rectified table. Anchor to the cyan round line.
    r, g, b = bev[620:688, 605:675].astype(np.int16).transpose(2, 0, 1)
    cyan = np.minimum(g, b) - r > 54
    rows = np.flatnonzero(cyan.sum(axis=1) >= 4)
    origin = 540
    for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        if 18 <= len(run) <= 27:
            origin = 620 + int(run[0]) - 112
            # Narrow views enlarge the compass independently of the rivers.
            # Restore the 47px round line and the surrounding digit spacing.
            width = _trim(cyan[run]).shape[1]
            if len(run) >= 23 and 50 <= width <= 54:
                scale = 47. / width
                transform = np.float32([[scale, 0, 130 - 640 * scale],
                                        [0, scale, 112 - (origin + 112) * scale]])
                return cv2.warpAffine(bev, transform, (260, 260))
            break
    return bev[origin:origin+260, 510:770]


def compass_seats(bev):
    center = _scoreboard(bev)
    seats = tuple(i for i in range(4) if _score_digits(center, i))
    if len(seats) in (3, 4) and 0 in seats and _dealer_seat(center, seats) is not None:
        return seats
    return ()


def _dealer_seat(center, seats):
    red = []
    for i, (x,y) in enumerate(((52,216), (211,216), (211,60), (52,60))):
        r,g,b = center[y-14:y+14, x-14:x+14].astype(np.int16).transpose(2,0,1)
        marked = ((r-g > 55) & (r-b > 45) & (r > 120)).sum() > 220
        white = ((b > 130) & (r > 120) & (g > 120)).sum() > 100
        if (marked or white) != (i in seats) or (marked and white):
            return None
        if marked:
            red.append(i)
    return red[0] if len(red) == 1 else None


def _center_text(center):
    r,g,b = center[104:177,100:163].astype(np.float32).transpose(2,0,1)
    ink = np.clip((np.minimum(g,b)-r-15)/125, 0, 1)
    top, bottom = _trim(ink[:38]), _trim(ink[39:])
    if not 42 <= top.shape[1] <= 51 or not 18 <= len(top) <= 26:
        return [], []
    wind = top[:, :16]
    number = top[:,16:-16]
    wall = []
    if 13 <= len(bottom) <= 21 and 40 <= bottom.shape[1] <= 51:
        wall = [bottom[:, -26:-13], bottom[:, -13:]]
    return [wind, number], wall


def _header(frame):
    h,w = frame.shape[:2]
    scale = min(w / 1920., h / 1030.)
    region = cv2.resize(frame[:round(280*scale),:round(340*scale)], (340,280))
    r,g,b = region.astype(np.float32).transpose(2,0,1)
    gold = np.clip(np.minimum((r-b-14)/95,(g-70)/100), 0, 1)
    white = np.clip((np.minimum(np.minimum(r,g),b)-85)/120, 0, 1)
    return gold, white


def _format_and_sticks(frame):
    gold, white = _header(frame)
    score, pos = -1, None
    for scale in (.94, 1., 1.06):
        pattern = cv2.resize(templates()['person'], None, fx=scale, fy=scale)
        mat = cv2.matchTemplate(gold[166:276,115:289], pattern, cv2.TM_CCORR_NORMED)
        _, peak, _, (x,y) = cv2.minMaxLoc(mat)
        if peak > score:
            score, pos = peak, (115+x,166+y,scale)
    mode = None
    if score > .72:
        x,y,s = pos
        suffix = gold[y:y+round(32*s), x+round(30*s):x+round(60*s)]
        mode = _read(suffix, 'mode', .61, .08)
    # Locate the left riichi-stick counter independently from the mode text.
    mat = cv2.matchTemplate(white[105:229,22:160], templates()['stick'], cv2.TM_CCORR_NORMED)
    _, peak, _, (x,y) = cv2.minMaxLoc(mat)
    count = None
    if peak > .72:
        count = _read(white[y+105:y+141,x+78:x+109], 'counter', .66)
    return mode, count


def rounds_left(players, mode, wind, number):
    if players not in (3, 4) or mode not in (0,1) or wind not in (0,1) or number is None or not 1 <= number <= players:
        return None
    return (mode - wind + 1) * players - number if wind <= mode else None


def read_context(frame, bev, seats):
    center = _scoreboard(bev)
    dealer = _dealer_seat(center, seats)
    top, wall = _center_text(center)
    if dealer is None or len(seats) not in (3, 4) or seats[0] != 0:
        return {}
    mode, sticks = _format_and_sticks(frame)
    wind = _read(top[0], 'wind', .61) if top else None
    number = _read(top[1], 'round', .57) if top else None
    players = len(seats)
    left = rounds_left(players, mode, wind, number)
    # The empty position in sanma does not rotate through the winds.
    own_wind = '东南西北'[(-seats.index(dealer)) % players]
    result = dict(self_dealer=dealer == 0, seat_wind=own_wind, rounds_to_all_last=left)
    if sticks is not None:
        result['riichi_sticks'] = sticks
    if wind is not None and number and number <= players:
        result['round_label'] = '东南'[wind] + str(number) + '局'
    if wall:
        digits = [_read(d, 'wall') for d in wall]
        if None not in digits:
            tiles = 10*digits[0]+digits[1]
            if 0 <= tiles <= (55 if players == 3 else 70):
                result['wall_remaining'] = tiles
    result['score_sticks'] = sticks
    result['score_reads'] = []
    scores = _read_scores(center, seats, sticks, result['score_reads'])
    if scores:
        result['scores'] = scores
    return result


def score_target(players, sticks):
    return (105000 if players == 3 else 100000) - 1000 * (sticks or 0)


class ScoreTracker:
    """One vote per live observation, never per search branch or retry."""
    def __init__(self):
        self.frames = deque(maxlen=5)
        self.key = self.sticks = None
        self.source = 'unknown'

    def observe(self, board, round_id, previous):
        players, sticks = board.player_count, board.score_sticks
        key = (round_id, players, tuple(board.riichi[:players]))
        if key != self.key or (sticks is not None and self.sticks != sticks):
            self.frames.clear()
            if self.key is not None:
                previous = ()
            self.key, self.sticks = key, sticks
        if board.scores:
            self.frames.clear()
            self.source = 'frame'
            return tuple(board.scores)
        reads = tuple(board.score_reads)
        self.frames.append(reads if len(reads) == players else (None,) * players)
        self.source = 'history' if previous else 'unknown'
        if previous and not any(v is not None and v != old for v, old in zip(reads, previous)):
            return previous
        self.source = 'unknown'

        scores = []
        for column in zip(*self.frames):
            votes = Counter(v for v in column if v is not None)
            winner = votes.most_common(1)
            if winner and winner[0][1] >= 2 and winner[0][1] * 2 > sum(votes.values()):
                scores.append(winner[0][0])
            elif votes:
                return ()  # A split vote is not a missing seat.
            else:
                scores.append(None)
        target = score_target(players, self.sticks)
        if None in scores:
            if sticks is None or scores.count(None) != 1:
                return ()
            missing = target - sum(v for v in scores if v is not None)
            if missing < 0 or missing % 100:
                return ()
            scores[scores.index(None)] = missing
            self.source = 'inferred'
        elif sum(scores) == target:
            self.source = 'consensus'
        else:
            return ()
        return tuple(scores)


def _seat_scores(cells, allow_ambiguous):
    """Keep at most one visually ambiguous digit per seat."""
    if not cells:
        return []
    values = [0]
    for cell in cells:
        digit = _read(cell, 'digit')
        if digit is None:
            if not allow_ambiguous:
                return []
            allow_ambiguous = False
            sim = _similarities(cell, 'digit')
            digits = np.flatnonzero((sim >= .56) & (sim.max() - sim <= .045)).tolist()
            if not 1 <= len(digits) <= 3:
                return []
        else:
            digits = [digit]
        values = [v * 10 + d for v in values for d in digits]
    return [v for v in values if v % 100 == 0 and len(str(v)) == len(cells)]


def _read_scores(center, seats, sticks, reads=None):
    """Retain independent readings, but publish only a unique supported total."""
    options = [_seat_scores(_score_digits(center, seat), sticks is not None) for seat in seats]
    if reads is not None:
        reads.extend(values[0] if len(values) == 1 else None for values in options)
    target = score_target(len(seats), sticks)
    matches = [scores for scores in product(*options) if sum(scores) == target]
    if not matches and sticks is not None and center is not None:
        # A dim score can pass the band check but still lose digit strokes.
        # Preserve the independent reads and require one unique supported total.
        combined = [set(values).union(_seat_scores(_dimmed_digits(_score_ink(center, seat)), True))
                    for values, seat in zip(options, seats)]
        matches = [scores for scores in product(*combined) if sum(scores) == target]
    return list(matches[0]) if len(matches) == 1 else []
