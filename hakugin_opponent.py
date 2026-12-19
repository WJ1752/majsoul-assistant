"""Offline three-player Hakugin V8 benchmark adapter for RiichiEnv.

Use the arena's Python 3.12 with torch. Keep the separately licensed
sources, local extension and non-commercial weights under build-next.
"""
from collections import Counter
from functools import cache
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from itertools import batched
import json
from pathlib import Path

import numpy as np
from riichienv import ActionType as T


ROOT = Path(__file__).resolve().parent / 'build-next' / 'external' / 'hakugin'
WEIGHTS = 'hakugin-v8-boost1b-best.pth'
# Nagarashima, v1.0.0 release SHA256SUMS.txt (CC BY-NC-SA 4.0).
SHA256 = 'c27e0a7fee26574a356437be8bee38cbdebe297a496de0f371c766d1c4e3d29b'
BATCH_SIZE = 32
CUDA_BATCH_SIZE = 16
# Standalone verification threshold only. The arena owns the shared allocator.
CUDA_ALLOCATOR_BYTES = 1_500_000_000
RED = {52: 35, 88: 36}
KAN, WIN = 40, 41
ACTION_IDS = {T.RIICHI: 37, T.KITA: 38, T.PON: 39, T.DAIMINKAN: KAN, T.ANKAN: KAN,
              T.KAKAN: KAN, T.RON: WIN, T.TSUMO: WIN, T.KYUSHU_KYUHAI: 42, T.PASS: 43}


@cache
def _module(path):
    # Load only the selected local files, without adding upstream to sys.path.
    spec = spec_from_file_location(f'_hakugin.{path.stem}', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _groups(legal, kan_select=False):
    groups = {}
    for action in legal:
        if kan_select:
            tile = action.tile if action.tile is not None else action.consume_tiles[0]
            key = tile // 4
        elif action.action_type == T.DISCARD:
            key = RED.get(action.tile, action.tile // 4)
        else:
            key = ACTION_IDS[action.action_type]
        groups.setdefault(key, []).append(action)
    return groups


class HakuginOpponent:
    """Share one model across seats and matches in the same arena process.

    Pass the installation or weights path. CUDA is opt-in. Bound inference
    batches locally so other models retain their allocator and graph pools.
    """

    players = 3

    def __init__(self, path, device='cpu'):
        if device not in ('cpu', 'cuda'):
            raise ValueError("Hakugin device must be 'cpu' or 'cuda'")
        self.device = device
        self.batch_size = CUDA_BATCH_SIZE if device == 'cuda' else BATCH_SIZE
        path = Path(path)
        if path.is_dir():
            path = (path / 'weights' if (path / 'weights').is_dir() else path) / WEIGHTS
        with path.open('rb') as stream:
            self.sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
            if self.sha256 != SHA256:
                raise ValueError(f'Unexpected Hakugin V8 boost1b SHA-256 for {path}')
            import torch
            if device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError("Hakugin device='cuda' requires CUDA-enabled torch and a visible GPU")
            target = torch.device('cuda', torch.cuda.current_device()) if device == 'cuda' else torch.device('cpu')
            stream.seek(0)
            checkpoint = torch.load(stream, weights_only=True, map_location='cpu')

        lib = _module(ROOT / '.venv' / 'Lib' / 'site-packages' / 'libriichi.pyd')
        if (lib.consts.NUM_PLAYERS, lib.consts.ACTION_SPACE, lib.consts.obs_shape(5)) != (3, 44, (780, 34)):
            raise ValueError('Expected the Hakugin v8-sanma libriichi build')
        self._state_type = lib.state.PlayerState
        source = ROOT / 'upstream' / 'mortal'
        model = _module(source / 'model_v8.py')
        # Initializing the layers must not consume the benchmark's random stream.
        with torch.random.fork_rng(devices=[]):
            brain, params, dqn, self.arch = model.build_v8_from_ckpt(checkpoint, is_oracle=False)
        brain.load_state_dict(params)
        dqn.load_state_dict(checkpoint['current_dqn'])
        self._engine = _module(source / 'engine.py').MortalEngine(
            brain, dqn, is_oracle=False, version=5, device=target, name='Hakugin')
        self.stats = Counter()

    def new_session(self, n, seat):
        if n != self.players or seat not in range(n):
            raise ValueError('Hakugin V8 requires three players and a seat in 0..2')
        return HakuginSession(self, seat)

    def act_batch(self, requests):
        """Evaluate independent sessions together, preserving the input order."""
        requests = list(requests)
        seen = set()
        for session, o in requests:
            if session.opponent is not self or session in seen or o.player_id != session.seat:
                raise ValueError('Foreign or repeated session, or wrong Hakugin seat')
            seen.add(session)

        result = [None] * len(requests)
        pending = {}
        for i, (session, o) in enumerate(requests):
            actions = o.legal_actions()
            if not actions:
                session._count('empty_legal')
                raise ValueError('Hakugin received no legal actions')
            session._observe(o)
            if len(actions) == 1:
                session._count('forced')
                result[i] = actions[0]
            else:
                pending[i] = _groups(actions)

        # A kan is one policy action, followed by a separate tile choice if needed.
        for kan_select in (False, True):
            next_pending = {}
            for indices in batched(pending, self.batch_size):
                rows = [requests[i][0]._encode(pending[i], kan_select) for i in indices]
                observations, masks = zip(*rows)
                choices, scores, _, _ = self._engine.react_batch(observations, masks, None)
                for i, mask, choice, values in zip(indices, masks, choices, scores, strict=True):
                    session, o = requests[i]
                    choice = session._guard(mask, choice, values)
                    actions = pending[i][choice]
                    if choice == KAN and len(actions) > 1:
                        next_pending[i] = _groups(actions, kan_select=True)
                        session._count('kan_select')
                    else:
                        result[i] = session._resolve(actions, o)
            pending = next_pending
        return result


class HakuginSession:
    def __init__(self, opponent, seat):
        self.opponent = opponent
        self.seat = seat
        self.stats = Counter()
        self._state = None

    def _count(self, key, amount=1):
        self.stats[key] += amount
        self.opponent.stats[key] += amount

    def act(self, o):
        """Call once per private observation, including forced moves, across hands."""
        return self.opponent.act_batch([(self, o)])[0]

    def _observe(self, o):
        events = o.new_events()
        if not events:
            self._count('empty_events')
            raise ValueError('Missing private Hakugin events. Enable RiichiEnv MJAI logging.')
        self._count('observations')
        self._count('events', len(events))
        for raw in events:
            if isinstance(raw, dict):
                raw = json.dumps(raw)
            event = json.loads(raw)
            kind = event['type']
            if kind == 'furiten':
                # The native state derives furiten itself.
                self._count('furiten_events')
                continue
            if kind in ('start_game', 'end_kyoku', 'end_game'):
                self._state = None
                continue
            if kind == 'start_kyoku':
                if len(event['tehais']) != self.opponent.players:
                    self._count('event_errors')
                    raise ValueError('Expected a three-player start_kyoku')
                self._state = self.opponent._state_type(self.seat)
                self._count('hands')
                hand = event['tehais'][self.seat]
                event['tehais'] = [hand if p == self.seat else ['?'] * 13 for p in range(3)]
                raw = json.dumps(event)
            elif kind == 'tsumo' and event['actor'] != self.seat:
                raw = json.dumps(dict(type='tsumo', actor=event['actor'], pai='?'))
            elif kind == 'kita':
                raw = json.dumps(dict(type='nukidora', actor=event['actor'], pai='N'))
            if self._state is None:
                self._count('event_errors')
                raise ValueError('Missing start_kyoku in Hakugin seat events')
            try:
                self._state.update(raw)
            except RuntimeError as error:
                self._state = None
                self._count('event_errors')
                raise ValueError(f'Hakugin rejected {kind} for seat {self.seat}') from error
        if self._state is None:
            self._count('event_errors')
            raise ValueError('No active Hakugin hand')

    def _encode(self, groups, kan_select):
        obs, mask = self._state.encode_obs(5, kan_select)
        legal = np.zeros(44, dtype=bool)
        legal[list(groups)] = True
        if not np.array_equal(mask, legal):
            self._count('mask_mismatches')
            self._count('env_only', int(np.count_nonzero(legal & ~mask)))
            self._count('hakugin_only', int(np.count_nonzero(mask & ~legal)))
            mask = mask & legal
            if not mask.any():
                self._count('no_overlap')
                raise ValueError(f'No shared Hakugin legal move for seat {self.seat}')
        self._count('inferences')
        return obs, mask

    def _resolve(self, actions, o):
        if len(actions) == 1:
            return actions[0]
        if actions[0].action_type == T.DISCARD:
            self._count('duplicate_discards')
            return next((a for a in actions if a.tile == o.drawn_tile), actions[0])
        self._count('call_variants')
        return max(actions, key=lambda a: any(t in RED for t in a.consume_tiles))

    def _guard(self, mask, choice, values):
        if not mask[choice] or not np.isfinite(np.asarray(values)[mask]).all():
            raise ValueError('Invalid Hakugin scores for legal actions')
        if choice == WIN and mask.sum() > 1 and not self._state.rule_based_agari():
            self._count('agari_guard')
            return max((k for k in np.flatnonzero(mask) if k != WIN), key=values.__getitem__)
        return choice
