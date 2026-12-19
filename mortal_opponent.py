"""Offline, four-player Mortal v3 and S42 v4 inference from RiichiEnv seat observations."""
from collections import Counter
from contextlib import nullcontext
from functools import cache
import hashlib
from importlib.metadata import distribution
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np
from riichienv import ActionType as T


RED = {16: 34, 52: 35, 88: 36}
KAN = 42
ACTION_IDS = {T.RIICHI: 37, T.PON: 41, T.DAIMINKAN: KAN, T.ANKAN: KAN, T.KAKAN: KAN,
              T.RON: 43, T.TSUMO: 43, T.KYUSHU_KYUHAI: 44, T.PASS: 45}


@cache
def _player_state():
    # Loading mjai itself would also import its simulator and network client.
    directory = str(distribution('mjai').locate_file('mjai'))
    sys.path.insert(0, directory)
    try:
        from mlibriichi.state import PlayerState
        return PlayerState
    finally:
        sys.path.remove(directory)


def _action_id(action, kan_select=False):
    tile = action.tile
    if kan_select:
        # The second kan decision uses 34 tile types, even for a red kakan.
        return (tile if tile is not None else action.consume_tiles[0]) // 4
    if action.action_type == T.DISCARD:
        return RED.get(tile, tile // 4)
    if action.action_type == T.CHI:
        # Position of the called tile in the completed run (low, middle, high).
        return 38 + sum(t // 4 < tile // 4 for t in action.consume_tiles)
    return ACTION_IDS[action.action_type]


def _groups(actions, kan_select=False):
    groups = {}
    for action in actions:
        groups.setdefault(_action_id(action, kan_select), []).append(action)
    return groups


def _session_options(ort):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return options


def _inference_session(data, device):
    import onnxruntime as ort

    options = _session_options(ort)
    if device == 'cpu':
        return ort.InferenceSession(data, sess_options=options, providers=['CPUExecutionProvider'])

    cuda = 'CUDAExecutionProvider'
    if cuda not in ort.get_available_providers():
        raise RuntimeError('CUDAExecutionProvider unavailable. Use an onnxruntime-gpu environment '
                           'with matching CUDA and cuDNN libraries.')
    if hasattr(ort, 'preload_dlls'):
        # ORT resolves compatible PyTorch/NVIDIA runtimes for its own CUDA build.
        ort.preload_dlls()
    # Preserve FP32 precision. Avoid exhaustive cuDNN searches for each new batch size.
    providers = [(cuda, {'use_tf32': 0, 'cudnn_conv_algo_search': 'HEURISTIC'})]
    model = ort.InferenceSession(data, sess_options=options, providers=providers, enable_fallback=False)
    model.disable_fallback()
    if model.get_providers()[:1] != [cuda]:
        raise RuntimeError('CUDAExecutionProvider failed to initialize. Check CUDA and cuDNN versions.')
    return model


def _torch_model(data, sha256, device):
    """Use the existing CPU ORT build to read the exported b40c192 tensors once."""
    import onnxruntime as ort

    # The residual block names and folded Conv/BatchNorm pairs belong to this export.
    if sha256 != 'ce6c44cb25f9381cb31065a035556df2ea5e86107b44151a8eff8c266e40971e':
        raise ValueError('The Torch backend requires the verified Mortal v3 b40c192 ONNX export')
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as error:
        raise RuntimeError('Torch is unavailable. CUDA requires a CUDA-enabled torch or ORT GPU build.') from error
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Torch CUDA requires a CUDA-enabled torch build and a visible GPU')
    target = torch.device('cuda', torch.cuda.current_device()) if device == 'cuda' else torch.device('cpu')
    weights = {}

    def collect(name, value, external_info):
        if name.startswith(('brain.', 'dqn.', 'onnx::Conv_')):
            weights[name] = torch.from_numpy(value.numpy().copy()).to(target)

    compiler = ort.ModelCompiler(_session_options(ort), data, get_initializer_location_func=collect)
    compiler.compile_to_stream(lambda chunk: None)
    # ONNX numbered the 40 folded weight/bias pairs in execution order.
    folded = [weights[k] for k in sorted(weights) if k.startswith('onnx::Conv_')]
    if len(folded) != 80:
        raise ValueError('Missing Mortal residual convolutions')
    net = 'brain.encoder.net.'

    def norm(x, key):
        return F.batch_norm(x, weights[key + '.running_mean'], weights[key + '.running_var'],
                            weights[key + '.weight'], weights[key + '.bias'], eps=1e-3)

    def linear(x, key):
        return F.linear(x, weights[key + '.weight'], weights[key + '.bias'])

    def mlp(x, key):
        return linear(F.mish(linear(x, key + '.0')), key + '.2')

    @torch.inference_mode()
    def forward(obs, mask):
        precision = torch.backends.flags(fp32_precision='ieee') if device == 'cuda' else nullcontext()
        with precision, torch.autocast(device, enabled=False):
            x = torch.from_numpy(obs).to(target)
            legal = torch.from_numpy(mask).to(target)
            x = F.conv1d(x, weights[net + '0.weight'], padding=1)
            for i in range(40):
                block = f'{net}{i + 1}.'
                y = F.mish(norm(x, block + 'res_unit.0'))
                y = F.conv1d(y, folded[2*i], folded[2*i+1], padding=1)
                y = F.conv1d(F.mish(y), weights[block + 'res_unit.5.weight'], padding=1)
                pooled = torch.stack((y.mean(-1), y.amax(-1)))
                gate = mlp(pooled, block + 'ca.shared_mlp').sum(0).sigmoid()
                x = x + gate.unsqueeze(-1) * y
            x = F.mish(norm(x, net + '41'))
            x = F.conv1d(x, weights[net + '43.weight'], weights[net + '43.bias'], padding=1)
            x = F.mish(linear(F.mish(x).flatten(1), net + '46'))
            advantage = mlp(x, 'dqn.a_head')
            value = mlp(x, 'dqn.v_head')
            mean = advantage.masked_fill(~legal, 0).sum(-1, keepdim=True) / legal.sum(-1, keepdim=True)
            return (value + advantage - mean).masked_fill(~legal, -torch.inf).cpu().numpy()

    return forward


class MortalOpponent:
    """One verified model shared by independent game/seat sessions.

    path is mortal.onnx or its directory, with the release's meta.json alongside.
    CUDA prefers ORT GPU and uses Torch CUDA when the ORT provider is absent.
    Set backend='ort' or 'torch' to pin the runtime. Neither retries CUDA batches on CPU.
    stats aggregates seat observations, hands and protocol counters across sessions.
    Only actions in both masks are scored. A disjoint mask raises after accounting.
    """

    players = 4
    version = 3
    obs_shape = (934, 34)

    def __init__(self, path, *, device='cpu', backend=None):
        if device not in ('cpu', 'cuda'):
            raise ValueError("Mortal device must be 'cpu' or 'cuda'")
        if backend not in (None, 'ort', 'torch'):
            raise ValueError("Mortal backend must be 'ort' or 'torch'")
        path = Path(path)
        if path.is_dir():
            path /= 'mortal.onnx'
        meta = json.loads(path.with_name('meta.json').read_bytes())
        expected = next((item.get('lfs', {}).get('sha256') for item in meta['siblings']
                         if item['rfilename'] == path.name), None)
        self._load_model(path, expected, device, backend)
        self._state_type = _player_state()

    def _load_model(self, path, expected, device, backend):
        self.device = device
        data = path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        if self.sha256 != expected:
            raise ValueError(f'Missing or mismatched SHA-256 for {path}')

        import onnxruntime as ort
        if backend is None:
            use_torch = device == 'cuda' and 'CUDAExecutionProvider' not in ort.get_available_providers()
            backend = 'torch' if use_torch else 'ort'
        self.backend = backend
        if backend == 'torch':
            self._model = _torch_model(data, self.sha256, device)
        else:
            self._model = _inference_session(data, device)
            inputs = {v.name: (v.type, v.shape[1:]) for v in self._model.get_inputs()}
            outputs = {v.name: (v.type, v.shape[1:]) for v in self._model.get_outputs()}
            if (inputs != {'obs': ('tensor(float)', list(self.obs_shape)), 'mask': ('tensor(bool)', [46])}
                    or outputs != {'q': ('tensor(float)', [46])}):
                raise ValueError(f'Expected a native Mortal v{self.version} ONNX model')
        self.stats = Counter()

    def new_session(self, n, seat):
        """Create one session per seat per match, keeping it across hand boundaries."""
        if n != self.players or seat not in range(self.players):
            raise ValueError(f'Mortal v{self.version} requires four players and a seat in 0..3')
        return MortalSession(self, seat)

    def _scores(self, obs, mask):
        if self.backend == 'torch':
            return self._model(obs, mask)
        return self._model.run(['q'], {'obs': obs, 'mask': mask})[0]

    def _predict(self, rows):
        obs, mask = map(np.stack, zip(*rows))
        q = self._scores(obs, mask)
        if q.shape != mask.shape or not np.isfinite(q[mask]).all():
            raise ValueError('Invalid Mortal scores for legal actions')
        return np.where(mask, q, -np.inf).argmax(axis=1)

    def act_batch(self, requests):
        """Return actions in the order of (session, observation) pairs, one per session."""
        requests = list(requests)
        seen = set()
        for session, o in requests:
            if session.opponent is not self or session in seen or o.player_id != session.seat:
                raise ValueError('Foreign or repeated session, or wrong observation seat')
            seen.add(session)

        result = [None] * len(requests)
        pending = {}
        for i, (session, o) in enumerate(requests):
            actions = session._observe(o)
            if len(actions) == 1:
                session._count('forced')
                result[i] = actions[0]
            else:
                pending[i] = _groups(actions)

        for kan_select in (False, True):
            if not pending:
                break
            rows = [requests[i][0]._encode(groups, kan_select) for i, groups in pending.items()]
            choices = self._predict(rows)
            next_pending = {}
            for (i, groups), choice in zip(pending.items(), choices, strict=True):
                session, o = requests[i]
                actions = groups[choice]
                if choice == KAN and len(actions) > 1:
                    session._count('kan_select')
                    next_pending[i] = _groups(actions, kan_select=True)
                else:
                    result[i] = session._resolve(actions, o)
            pending = next_pending
        return result


class S42Opponent(MortalOpponent):
    """CPU-only Mortal S42. Load model.onnx and its sibling four-player libriichi.pyd."""

    version = 4
    obs_shape = (1012, 34)
    SHA256 = '30381bf21389e2d25d3edf48fed11bf772336ef3daeee67d1bdae7fb9dd30cb4'

    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            path /= 'model.onnx'
        self._load_model(path, self.SHA256, device='cpu', backend='ort')
        self._state_type = self._load_encoder(path.with_name('libriichi.pyd').resolve(strict=True))

    @classmethod
    @cache
    def _load_encoder(cls, path):
        # Keep S42's native submodules separate from v3 and other libriichi builds.
        spec = spec_from_file_location('s42.libriichi', path)
        lib = module_from_spec(spec)
        spec.loader.exec_module(lib)
        if (lib.consts.MAX_VERSION < cls.version or lib.consts.ACTION_SPACE != 46
                or lib.consts.obs_shape(cls.version) != cls.obs_shape):
            raise ValueError('Expected a four-player Mortal v4 encoder')
        return lib.state.PlayerState


class MortalSession:
    def __init__(self, opponent, seat):
        self.opponent = opponent
        self.seat = seat
        self.stats = Counter()
        self._state = None

    def _count(self, name, amount=1):
        self.stats[name] += amount
        self.opponent.stats[name] += amount

    def act(self, o):
        """Feed every decision, including forced actions, exactly once and in order."""
        return self.opponent.act_batch([(self, o)])[0]

    def _observe(self, o):
        actions = o.legal_actions()
        events = o.new_events()
        if not actions or not events:
            self._count('empty_legal' if not actions else 'empty_events')
            raise ValueError('Expected legal actions and new seat events with MJAI logging enabled')
        self._count('observations')
        self._count('events', len(events))
        for raw in events:
            event = json.loads(raw)
            kind = event['type']
            if kind == 'furiten':
                # RiichiEnv notification. PlayerState derives furiten from the
                # preceding moves and passing a win, and rejects this event.
                self._count('furiten_events')
                continue
            if kind in ('start_game', 'end_kyoku', 'end_game'):
                self._state = None
                continue
            if kind == 'start_kyoku':
                if len(event['tehais']) != self.opponent.players:
                    self._count('event_errors')
                    raise ValueError('Expected four-player start_kyoku')
                self._state = self.opponent._state_type(self.seat)
                self._count('hands')
                hand = event['tehais'][self.seat]
                event['tehais'] = [hand if p == self.seat else ['?'] * 13 for p in range(4)]
                raw = json.dumps(event)
            elif kind == 'tsumo' and event['actor'] != self.seat:
                raw = json.dumps(dict(type='tsumo', actor=event['actor'], pai='?'))
            if self._state is None:
                self._count('event_errors')
                raise ValueError('Missing start_kyoku in seat events')
            try:
                self._state.update(raw)
            except RuntimeError as error:
                self._count('event_errors')
                raise ValueError(f'Mortal rejected {kind} for seat {self.seat}') from error
        if self._state is None:
            self._count('event_errors')
            raise ValueError('No active hand in seat events')
        return actions

    def _encode(self, groups, kan_select):
        obs, mask = self._state.encode_obs(self.opponent.version, kan_select)
        legal = np.zeros(46, dtype=bool)
        legal[list(groups)] = True
        if not np.array_equal(mask, legal):
            self._count('mask_mismatches')
            self._count('env_only', int(np.count_nonzero(legal & ~mask)))
            self._count('mortal_only', int(np.count_nonzero(mask & ~legal)))
            mask = mask & legal
            if not mask.any():
                self._count('no_overlap')
                raise ValueError(f'No common legal action for seat {self.seat}')
        self._count('inferences')
        return obs, mask

    def _resolve(self, actions, o):
        if len(actions) == 1:
            return actions[0]
        if actions[0].action_type == T.DISCARD:
            self._count('duplicate_discards')
            return next((a for a in actions if a.tile == o.drawn_tile), actions[0])
        # Mortal's chi and pon IDs do not distinguish red consumption.
        self._count('call_variants')
        return max(actions, key=lambda a: any(t in RED for t in a.consume_tiles))
