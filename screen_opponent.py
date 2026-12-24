"""Use the desktop actor in RiichiEnv. Only the referee maps physical tile IDs."""
import json

from mahjong_engine import code_to_34
from screen_actor import NativeInference, ScreenActor, load_actor
from screen_observation import PROMPTS, ScreenObservation
from selfplay import CODES, T
from tile_codes import CODES as TILES


class ReplayObservation(ScreenObservation):
    """Render the same screen when apply_event sorts draws and loses meld sources.

    In a replay the simulator does not assign distinct physical tile IDs.
    Only reconstruct the current public river layout and rightmost self draw.
    No hand history, meld source or opponent draw is passed to the policy.
    """
    def read(self, o):
        visible = super().read(o)
        drawn = None
        for line in o.new_events():
            e = json.loads(line)
            kind = e['type']
            if kind == 'start_kyoku':
                self.rivers = [[] for _ in range(self.players)]
            elif kind == 'dahai':
                self.rivers[e['actor']].append(TILES[e['pai']])
            elif kind in ('chi','pon','daiminkan'):
                if self.rivers[e['target']].pop() != TILES[e['pai']]:
                    raise ValueError('Inconsistent public river')
            elif kind == 'tsumo' and e['actor'] == o.player_id:
                drawn = TILES[e['pai']]
        if visible is not None:
            board, _ = visible
            board.rivers[:self.players] = [self.rivers[(o.player_id+i)%self.players].copy()
                                          for i in range(self.players)]
            if drawn:
                board.hand.remove(drawn)
                board.hand.append(drawn)
        return visible


def prompt(action):
    if action.action_type == T.KYUSHU_KYUHAI:
        return 'abort'
    return PROMPTS.get(action.action_type)


def discard(tile, legal, drawn):
    # Match the GUI's rightmost-copy rule when the draw and a held tile
    # share a code. Prefer a physical draw ID only after the model has chosen.
    copies = [a for a in legal if a.action_type == T.DISCARD and CODES[a.tile] == tile]
    return next((a for a in copies if a.tile == drawn), copies[0] if copies else None)


def physical(move, legal, drawn):
    if move.kind == 'discard':
        return discard(move.tile, legal, drawn)
    for a in legal:
        if move.kind != prompt(a):
            continue
        if move.kind in ('chi','pon') and sorted(CODES[t] for t in a.consume_tiles) != sorted(move.consume):
            continue
        if move.kind == 'kan':
            tile = a.tile if a.tile is not None else a.consume_tiles[0]
            if tile//4 != code_to_34(move.consume[0]):
                continue
        return a
    return None


class ScreenOpponent:
    def __init__(self, path, *, replay=False):
        self.path = path
        self.replay = replay

    def new_session(self, n, seat):
        return ScreenSeat(n, seat, NativeInference(load_actor(self.path, n)), replay=self.replay)


class ScreenSeat:
    def __init__(self, n, seat, inference, *, replay=False):
        self.seat = seat
        self.screen = ReplayObservation(n) if replay else ScreenObservation(n)
        self.actor = ScreenActor(n, inference)
        self.stats = self.actor.stats

    def close(self):
        self.actor.close()

    def act(self, o):
        return self.ranked(o)[0]

    def ranked(self, o):
        if o.player_id != self.seat:
            raise ValueError('Wrong player observation')
        legal = o.legal_actions()
        hand = self.screen.hand
        visible = self.screen.read(o)
        if hand != self.screen.hand:
            self.actor.reset()
        # Like selecting a lit tile in the desktop's riichi picker. The player
        # may have declared riichi in a recorded game against model advice.
        if o.events[-1]['type'] == 'reach' and o.events[-1]['actor'] == self.seat:
            self.stats['reach_echoes'] += 1
            moves = []
            for move, probability in self.actor.choices:
                if move.kind != 'riichi':
                    continue
                action = discard(move.tile, legal, o.hand[-1])
                if action is None:
                    raise ValueError('Illegal atomic riichi continuation')
                moves.append((action, probability))
            if not moves:
                raise ValueError('Missing atomic riichi continuation')
            return moves[0][0], moves
        if visible is None:
            if len(legal) != 1:
                raise ValueError('Skipped an actionable prompt')
            self.stats['automatic'] += 1
            return legal[0], [(legal[0], 1.)]
        board, buttons = visible
        # The opening abort button affects the final mask only. The training
        # projector already encodes the nine-terminals choice from the tiles.
        if any(a.action_type == T.KYUSHU_KYUHAI for a in legal):
            buttons.add('abort')
        choice = self.actor.decide(board, buttons)
        drawn = o.hand[-1]
        chosen = physical(choice, legal, drawn) if choice else None
        if chosen is None:
            raise ValueError(f'No legal mapping for {choice}, {buttons}, {board}')
        ranked = {}
        for move, prob in self.actor.choices:
            a = physical(move, legal, drawn)
            if a is not None:
                key = a.action_type, a.tile, tuple(sorted(a.consume_tiles))
                ranked.setdefault(key, (a, prob))
            else:
                raise ValueError(f'Unmatched legal candidate {move}, {buttons}, {board}')
        return chosen, list(ranked.values())
