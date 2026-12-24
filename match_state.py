"""Round boundaries inferred from sustained absence or a reset of the public table."""
from itertools import chain

from autoplay import counts
from mahjong_engine import build_visible34


class RoundTracker:
    def __init__(self):
        self.number = 0
        self.phase = '待开局'
        self.absent = None
        self.active = False
        self.rivers = ()
        self.last_hand = ()
        self.players = None
        self.last_kita = self.confirmed_kita = ()
        self.win_request = ''

    def obscured(self, board):
        # Bright cut-ins can fill whole rivers with white dragons while the
        # hand still matches. Allow a single duplicated tile during a call.
        peak = max(build_visible34(board, clamp=False))
        if peak > 5:
            return True
        # A call can overlap a river and a meld, but never put five copies
        # in the rivers. Don't let a spurious tail block the next clean draw.
        if peak == 5 and max(counts(chain.from_iterable(board.rivers))) > 4:
            return True
        # During a riichi animation a whole section of one river can vanish
        # while our new draw and its prompts are already visible.
        if (self.active and tuple(board.hand[:-1]) == self.last_hand
                and any(old > len(now) + 1 for old, now in zip(self.rivers, board.rivers))):
            return True
        return (self.active and board.player_count != self.players
                and tuple(board.hand) == self.last_hand and not board.round_label)

    def _observe_kita(self, board, fresh):
        # A prompt may cover North tiles. Only carry counts seen twice in a
        # row, and never create a fifth North by restoring a missed tile.
        current = tuple(board.kita)
        if fresh or board.player_count != 3 or self.players != 3:
            self.confirmed_kita = (0,) * len(current)
        else:
            confirmed = tuple(max(old, min(a, b)) for old, a, b in
                              zip(self.confirmed_kita, self.last_kita, current))
            restored = [max(a, b) for a, b in zip(confirmed, current)]
            if build_visible34(board, clamp=False)[30] + sum(restored) - sum(current) <= 4:
                board.kita = restored
                self.confirmed_kita = confirmed
        self.last_kita = current
        self.players = board.player_count

    def request_win(self, label):
        self.win_request = label
        self.phase = f'{label}待确认'

    def seen(self):
        self.absent = None

    def missing(self, now):
        if not self.active:
            return False
        if self.absent is None:
            self.absent = now
        if now - self.absent < 2.5:
            return False
        self.phase = '疑似结算' + (f' · 已点{self.win_request}' if self.win_request else '')
        self.active = False
        return True

    def observe(self, board):
        self.seen()
        if board.riichi[0] and any(len(group) == 3 for group in board.melds[0]):
            board.riichi[0] = False
        rivers = tuple(map(len, board.rivers))
        fresh = not self.active or (sum(self.rivers) >= 6 and sum(rivers) <= 2
                and not any(board.melds) and not any(board.riichi)
                and len(board.hand) >= 13 and tuple(board.hand) != self.last_hand)
        if fresh:
            self.number += 1
            self.active = True
            self.win_request = ''
        elif sum(rivers) > sum(self.rivers):
            self.win_request = ''
        self._observe_kita(board, fresh)
        self.rivers = rivers
        self.last_hand = tuple(board.hand)
        self.phase = (f'{self.win_request}待确认' if self.win_request else '已立直' if board.riichi[0]
                      else '开局' if not sum(rivers)
                      else '待切牌' if len(board.hand) % 3 == 2 else '等待摸牌')
        return fresh and self.number > 1
