"""Round boundaries inferred from sustained absence or a reset of the public table."""
class RoundTracker:
    def __init__(self):
        self.number = 0
        self.phase = '待开局'
        self.absent = None
        self.active = False
        self.rivers = ()
        self.last_hand = ()
        self.win_request = ''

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
        self.rivers = rivers
        self.last_hand = tuple(board.hand)
        self.phase = (f'{self.win_request}待确认' if self.win_request else '已立直' if board.riichi[0]
                      else '开局' if not sum(rivers)
                      else '待切牌' if len(board.hand) % 3 == 2 else '等待摸牌')
        return fresh and self.number > 1
