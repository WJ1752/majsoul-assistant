"""Reduce a simulator observation to the information available in the desktop UI."""
import json

from selfplay import BUTTONS, T, board_view


PROMPTS = {**BUTTONS, T.TSUMO: 'tsumo', T.RON: 'ron'}


class ScreenObservation:
    """Keep only counters shown on the board. Never give the model an event log."""
    def __init__(self, players):
        self.players = players
        self.hand = -1
        self.kita = [0] * players
        self.wall = 0

    def read(self, o):
        for line in o.new_events():
            event = json.loads(line)
            if event['type'] == 'start_kyoku':
                self.hand += 1
                self.wall = 70 if self.players == 4 else 55
                self.kita = [0] * self.players
            elif event['type'] == 'kita':
                self.kita[event['actor']] += 1
            elif event['type'] == 'tsumo':
                self.wall -= 1
        legal = o.legal_actions()
        prompts = {PROMPTS[a.action_type] for a in legal if a.action_type in PROMPTS}
        # The client has no prompt for a forced pass or auto-discard after riichi.
        if (len(legal) == 1 and (legal[0].action_type == T.PASS or
                (legal[0].action_type == T.DISCARD and o.riichi_declared[o.player_id]))):
            return None
        board = board_view(o, self.kita, max(0, self.wall))
        board.rounds_to_all_last = max(0, (2-o.round_wind)*self.players-1-o.kyoku_index%self.players)
        # A photograph shows unclaimed river tiles, not the original called discards.
        board.called_discards = [[], [], [], []]
        board.honba = board.riichi_sticks = 0
        return board, prompts
