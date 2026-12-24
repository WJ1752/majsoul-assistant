"""Offline RiichiEnv opponent using Mikiri v2612's official ctypes binding.

Keep the upstream bindings/python/mikiri package and its MIT LICENSE under
build-next/external/mikiri/bindings, alongside native/Mikiri-2612-win-x64.
Use one session per seat per game, including on forced moves. The only input
to Mikiri is that seat's incremental MJAI stream.
"""
from collections import Counter
from functools import cache
from importlib import import_module
import json
from pathlib import Path
import sys
from weakref import WeakSet


_ROOT = Path(__file__).resolve().parent / 'build-next/external/mikiri'
_DLL = _ROOT / 'native/Mikiri-2612-win-x64/libmikiri_c.dll'
_EVENTS = frozenset('start_game start_kyoku tsumo dahai chi pon daiminkan ankan kakan '
                    'kita dora reach reach_accepted hora ryukyoku end_kyoku end_game'.split())
_DECISIONS = frozenset('tsumo dahai reach chi pon ankan kakan kita'.split())
_FIELDS = ('type', 'actor', 'target', 'pai', 'tsumogiri', 'consumed', 'dora_marker',
           'bakaze', 'kyoku', 'honba', 'kyotaku', 'oya', 'scores', 'deltas', 'reason')


@cache
def _library():
    # Load the matching local binding lazily, without changing sys.path or PATH.
    if hasattr(sys, '_MEIPASS'):
        binding = import_module('mikiri')
        return binding.MikiriLibrary(Path(sys._MEIPASS) / 'mikiri_native' / _DLL.name)
    binding = import_module('build-next.external.mikiri.bindings.python.mikiri')
    return binding.MikiriLibrary(_DLL)


class MiaiOpponent:
    """One shared immutable model. stats totals all sessions, including closed ones."""

    def __init__(self, path, bot='A'):
        lib = _library()
        self._model = lib.load_file(Path(path).resolve(strict=True))
        self.players = self._model.info.players
        self.bot = bot
        self.stats = Counter()
        self._sessions = WeakSet()
        self.bots = lib.bots(self.players)
        if self.players not in (3, 4) or bot not in self.bots:
            self.close()
            raise ValueError(f'Invalid Mikiri bot {bot!r} for {self.players} players')

    def new_session(self, n, seat, *, bot=None):
        """Select a scoring preset without reloading the weights."""
        if self._model is None:
            raise RuntimeError('Miai opponent is closed')
        if n != self.players or seat not in range(self.players):
            raise ValueError(f'{self.players}p model cannot play {n}p seat {seat}')
        bot = self.bot if bot is None else bot
        if bot not in self.bots:
            raise ValueError(f'Invalid {n}p scoring preset {bot!r}, expected one of {self.bots}')
        native = self._model.new_mjai_session(seat=seat, bot=bot, top_k=self._model.info.actions)
        session = _Session(self, seat, native)
        self._sessions.add(session)
        return session

    def close(self):
        if self._model is not None:
            for session in self._sessions:
                session.close()
            self._model.close()
            self._model = None


class _Session:
    def __init__(self, opponent, seat, native):
        self._opponent = opponent
        self.seat = seat
        self._native = native
        self.stats = Counter()
        self._pending = []
        self._last = self._result = None
        self.candidates = ()

    def _count(self, name, amount=1):
        self.stats[name] += amount
        self._opponent.stats[name] += amount

    def close(self):
        if self._native is not None:
            self._native.close()
            self._native = self._last = self._result = None
            self._pending.clear()

    def act(self, o):
        return self._evaluate(o)[0]

    def ranked(self, o):
        """Return (action, [(legal_action, original_probability), ...]) in rank order.

        A reach represents its highest-ranked continuation. On the reach echo,
        return the original joint scores for the now-legal discards. No rescaling
        or fabricated scores. act and ranked share the current observation.
        """
        action, scores = self._evaluate(o)
        return action, list(scores)

    def replay(self, events, *, rule=None):
        """Yield (event_index, observation, action, scores) for one recorded game.

        Input is chronological MJAI dicts or JSON lines. Index identifies the
        event that opened a decision, before the recorded response. Only the
        recording advances the game, even if Mikiri would have played differently.
        Pass every yielded observation in order (including forced moves) to
        another same-seat session.ranked(o) to replay the identical history.
        """
        from riichienv import GameRule, Phase, RiichiEnv

        n = self._opponent.players
        env = RiichiEnv(game_mode=f'{n}p-red-half', validate_actions=True,
                        rule=GameRule.default_mjsoul() if rule is None else rule)
        previous = None
        pending = 0
        for i, raw in enumerate(events):
            source = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
            # Exclude names, annotations, wall/seed, other hands and hidden draws.
            event = {k: source[k] for k in _FIELDS if k in source}
            kind = event['type']
            if kind == 'start_kyoku':
                own = source['tehais'][self.seat]
                if len(own) != 13 or '?' in own or len(event['scores']) != n:
                    raise ValueError(f'Incomplete {n}p opening for seat {self.seat} at event {i}')
                event['tehais'] = [own if p == self.seat else ['?'] * 13 for p in range(n)]
            elif kind == 'tsumo' and event['actor'] != self.seat:
                event['pai'] = '?'
            elif kind == 'nukidora' and n == 3:
                event.update(type='kita', pai='N')
                self._count('nukidora_to_kita')
            # observe_event can advance the seat's event cursor even when it
            # returns None. Only collect a native observation on a decision.
            env.apply_event(event)
            pending += 1
            if env.last_error is not None:
                self._count('invalid_replay')
                raise ValueError(f'Invalid replay at event {i}: {env.last_error}')
            # A pending kan indicator can delay a ron opportunity until dora.
            delayed = (kind == 'dora' and previous in ('kakan', 'kita')
                       and env.phase == Phase.WaitResponse)
            previous = event['type']
            if previous not in _DECISIONS and not delayed:
                continue
            if self.seat not in env.active_players:
                continue
            o = env.get_observation(self.seat)
            if len(o.new_events()) != pending:
                self._count('replay_history_mismatches')
                raise ValueError(f'Incomplete MJAI interval for seat {self.seat} at event {i}')
            pending = 0
            action, scores = self.ranked(o)
            yield i, o, action, scores

    def _evaluate(self, o, events=None):
        if self._native is None:
            raise RuntimeError('Miai session is closed')
        if o is self._last:
            return self._result
        if o.player_id != self.seat or len(o.scores) != self._opponent.players:
            raise ValueError(f'Expected {self._opponent.players}p observation for seat {self.seat}')
        legal = o.legal_actions()
        if events is None:
            events = [json.loads(line) for line in o.new_events()]
        # Mikiri derives temporary furiten from missed claims. RiichiEnv can
        # additionally emit a seat-local notification outside standard MJAI.
        visible = [event for event in events if event['type'] != 'furiten']
        if len(visible) != len(events):
            self._count('furiten_events', len(events)-len(visible))
            events = visible
        if not events or not legal:
            self._count('empty_events' if not events else 'empty_legal')
            raise ValueError(f'Missing MJAI events or legal actions for seat {self.seat}')
        self._count('observations')
        self._count('events', len(events))
        if len(legal) == 1:
            self._count('forced')
        try:
            for event in events:
                kind = event['type']
                if kind not in _EVENTS:
                    # The native parser otherwise silently ignores unknown events.
                    self._count(f'unsupported_event_{kind}')
                    raise ValueError(f'Unsupported MJAI event {kind}')
                if kind in ('start_game', 'start_kyoku'):
                    self._pending.clear()
                if kind == 'start_kyoku':
                    self._count('hands')
            # Mikiri resets its own state on start_kyoku, even mid-batch.
            result = self._native.feed(events)
            self.candidates = result['top_k']
            self._result = self._choose(o, legal, events[-1], result)
        except Exception as error:
            # A failed native feed may have consumed part of this batch.
            self._count('errors')
            self.close()
            types = [event.get('type') for event in events]
            raise RuntimeError(f'Mikiri seat {self.seat}, events {types}: {error}') from error
        self._last = o
        return self._result

    def _select(self, o, move):
        if not move or move.get('actor', self.seat) != self.seat:
            return None
        if move['type'] == 'dahai' and not move.get('pai'):
            return None  # RiichiEnv otherwise accepts the first arbitrary discard.
        return o.select_action_from_mjai(move)

    def _choose(self, o, legal, last, result):
        reply = result['reply']
        action = self._select(o, reply)
        candidates = [(c['mjai'], c['prob']) for c in result['top_k']]
        previous, self._pending = self._pending, []
        if last['type'] == 'reach' and last['actor'] == self.seat:
            # v2612 caches the atomic reach_dahai and returns only a dahai
            # (zero new frames, empty top_k) when our declaration is echoed.
            self._count('reach_echoes')
            if not candidates:
                candidates = previous
            if not reply and previous:
                # In a replay a human can declare when the model preferred
                # dama. Use the best joint reach+discard conditional on reach.
                self._count('conditional_reach')
                action = self._select(o, previous[0][0])
            elif not previous or reply != previous[0][0]:
                self._count('reach_reply_mismatches')

        scores = {}
        for move, prob in candidates:
            kind = move['type'] if move else 'null'
            if kind == 'reach_dahai':
                discard = dict(move, type='dahai')
                candidate = self._select(o, {'type': 'reach', 'actor': self.seat})
                if candidate is not None and self._select(o, discard) is not None:
                    self._pending.append((discard, prob))
                else:
                    candidate = None
            else:
                candidate = self._select(o, move)
            if candidate is None:
                self._count(f'unmatched_candidate_{kind}')
                continue
            # RiichiEnv wraps the same legal action in distinct Python objects.
            key = candidate.action_type, candidate.tile, tuple(candidate.consume_tiles)
            scores.setdefault(key, (candidate, prob))

        ranked = list(scores.values())
        if action is not None:
            key = action.action_type, action.tile, tuple(action.consume_tiles)
            if key in scores:
                action = scores[key][0]
            else:
                self._count('unscored_replies')
        else:
            self._count('missing_reply' if not reply else f"unmatched_reply_{reply['type']}")
            if ranked:
                self._count('ranked_fallbacks')
                action = ranked[0][0]
            elif len(legal) == 1:
                self._count('forced_fallbacks')
                action = legal[0]
            else:
                raise ValueError(f'No legal Mikiri choice for reply {reply!r}, {len(legal)} actions')
        return action, ranked
