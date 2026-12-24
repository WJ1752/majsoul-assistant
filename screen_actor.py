"""One policy for visible three- and four-player tables and the desktop benchmark."""
from collections import Counter
from functools import cache
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np

from autoplay import Action, compatible_buttons, forbidden_discards, valid_hand
from mahjong_engine import code_to_34
from miai_opponent import _library
from screen_events import ScreenProjector, require
from tile_codes import CODES


ACTORS = Path(__file__).resolve().parent / 'models/actors'


def verified_path(n, folder=ACTORS, *, manifest=None):
    if manifest is None:
        manifest = json.loads((folder/'manifest.json').read_bytes())
    if manifest.get('version') != 1 or set(manifest['actors']) != {'3', '4'} or n not in (3, 4):
        raise ValueError('模型清单无效')
    path = folder/f'actor{n}.safetensors'
    with path.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != manifest['actors'][str(n)]['sha256']:
            raise ValueError(f'{n} 人模型校验失败')
    return path


@cache
def load_actor(path, n, checksum=None):
    # Include the verified file identity in the desktop model cache key.
    model = _library().load_file(path.resolve(strict=True))
    if model.info.players != n:
        model.close()
        raise ValueError(f'{n} 人模型类型不匹配')
    return model


def action_for(move):
    """Keep the chosen red-five variant and atomic riichi continuation."""
    kind = move['type']
    if kind == 'none':
        return Action('skip')
    if kind in ('dahai', 'reach_dahai'):
        return Action('discard' if kind == 'dahai' else 'riichi', CODES[move['pai']])
    if kind == 'kita':
        return Action('kita')
    if kind == 'ryukyoku' and move.get('reason') == 'kyuushu':
        return Action('abort')
    if kind in ('chi', 'pon', 'daiminkan', 'ankan', 'kakan'):
        consumed = (move['pai'],) if kind == 'kakan' else move['consumed']
        offered = CODES[move['pai']] if kind in ('chi', 'pon', 'daiminkan') else ''
        return Action(kind if kind in ('chi', 'pon') else 'kan',
                      consume=tuple(CODES[c] for c in consumed), called=offered)
    return None


def allowed(board, buttons, previous, action):
    if action is None:
        return False
    if action.kind != 'discard' and action.kind not in buttons:
        return False
    if action.tile:
        return (action.tile in board.hand and (not previous or
                code_to_34(action.tile) not in forbidden_discards(previous)))
    return Counter(action.consume) <= Counter(board.hand)


class NativeInference:
    def __init__(self, model):
        self.model = model
        self.ring = model.new_ring()

    def close(self):
        self.ring.close()

    def __call__(self, frames, reset):
        if reset:
            self.ring.reset()
        result = self.model.advance(self.ring, np.stack([f.cells for f in frames]),
                                    np.stack([f.mask for f in frames]))
        return result.logits[-1]


class ScreenActor:
    def __init__(self, n, inference, *, east_only=False):
        self.n = n
        self.east_only = east_only
        self.infer = inference
        self.projector = ScreenProjector(n, east_only=east_only)
        self.stats = self.projector.stats
        self.reset()

    def reset(self):
        self.projector.reset()
        self.key = self.ranking = None
        self.choices = []

    def close(self):
        self.projector.close()
        self.infer.close()

    def decide(self, b, buttons, previous=None, advice=None, *, confirmed_draw=False):
        self.choices = []
        require(b.player_count == self.n and valid_hand(b))
        buttons = compatible_buttons(b, set(buttons))
        if 'back' in buttons or buttons == {'skip'}:
            return None
        for kind in ('tsumo', 'ron'):
            if kind in buttons:
                self.stats['win_prompts'] += 1
                self.choices = [(Action(kind), 1.)]
                return Action(kind)
        drawing = len(b.hand) % 3 == 2
        if b.riichi[0] and not buttons.intersection({'kan', 'kita'}):
            return None
        # A missing pass button must not turn an optional response into a
        # mandatory call if the prompt is only partly visible.
        if not drawing and ('skip' not in buttons or not buttons.intersection({'chi', 'pon', 'kan'})):
            return None
        key = (tuple(b.hand), tuple(map(tuple, b.rivers)), tuple(b.riichi), tuple(b.kita),
               tuple(tuple(map(tuple, groups)) for groups in b.melds), tuple(b.dora_indicators),
               b.round_label, b.seat_wind, b.wall_remaining, tuple(b.concealed_kans),
               tuple(b.scores), b.honba)
        if key != self.key:
            self.key = self.ranking = None
            frames, reset = self.projector.project(b, buttons, previous, confirmed_draw=confirmed_draw)
            try:
                logits = self.infer(frames, reset)
            except Exception:
                self.reset()
                raise
            self.stats['inferences'] += 1
            values = [(float(logits[i]), action_for(move)) for i, move in frames[-1].actions]
            if not all(np.isfinite(score) for score, _ in values):
                self.reset()
                raise ValueError('模型输出异常')
            self.ranking = sorted(values, key=lambda v: -v[0])
            self.key = key
        legal = [(score, move) for score, move in self.ranking if allowed(b, buttons, previous, move)]
        require(legal)
        choice = legal[0][1]
        weights = [math.exp(score-legal[0][0]) for score, _ in legal]
        total = sum(weights)
        self.choices = [(move, weight/total) for (_,move), weight in zip(legal, weights)]
        self.stats[choice.kind] += 1
        if advice is not None:
            advice.plan = f'{"三麻" if self.n == 3 else "四麻"}模型 · {choice.label}'
            if choice.tile:
                scores = Counter()
                for move, probability in self.choices:
                    if move.kind == choice.kind:
                        scores[move.tile] += probability
                for c in advice.candidates:
                    c.policy_probability = scores.get(c.code)
                    c.adaptive_score = scores[c.code]*100
                advice.adaptive_best = next((c for c in advice.candidates if c.code == choice.tile), None)
        return choice


class DesktopActors:
    """Share immutable weights and create a fresh native ring for each live session."""
    def __init__(self):
        manifest = json.loads((ACTORS/'manifest.json').read_bytes())
        self.hashes = {k:v['sha256'] for k,v in manifest['actors'].items()}
        self.models = {n:load_actor(verified_path(n, manifest=manifest), n, self.hashes[str(n)]) for n in (3,4)}
        self.current = None

    def reset(self):
        if self.current:
            self.current.reset()

    def decide(self, b, buttons, previous, advice, *, confirmed_draw=False):
        n = b.player_count
        same = self.current is not None and self.current.n == n
        east = same and self.current.east_only
        if b.round_label.startswith('南'):
            east = False
        elif (b.round_label.startswith('东') and len(b.round_label) > 1 and b.round_label[1] in '1234'
              and b.rounds_to_all_last is not None):
            east = b.rounds_to_all_last == n-int(b.round_label[1])
        if not same or east != self.current.east_only:
            if self.current:
                self.current.close()
            self.current = ScreenActor(n, NativeInference(self.models[n]), east_only=east)
        action = self.current.decide(b, buttons, previous, advice, confirmed_draw=confirmed_draw)
        if action and action.kind == 'discard':
            # The UI may require declining a declaration before playing the tile.
            # Re-use the same logits when the prompt disappears on this draw.
            if 'skip' in buttons:
                return Action('skip')
            if b.riichi[0]:
                return None
        return action


def self_check():
    """Verify both embedded weights and native projection without starting the UI."""
    from mahjong_engine import BoardState
    actors = DesktopActors()
    for n in (3,4):
        hand = '1m 9m 2p 3p 4p 5p 7p 8p 9p 1s 1s 3s 4s 7z'.split()
        board = BoardState(hand, ['6p'], player_count=n, seat_wind='东', round_label='东1局')
        action = actors.decide(board, set(), None, None)
        if not action or action.kind != 'discard' or action.tile not in hand:
            raise RuntimeError(f'Invalid {n}p decision')
