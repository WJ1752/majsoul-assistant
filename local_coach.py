"""Desktop controller for one isolated, resumable local learning process."""
from copy import deepcopy
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading

from atomic_json import write_json
from local_models import (ACTORS, HOME, actor_path, candidate_files, checked_model, checksum,
                          export_candidate, folder, read_index, record, session_actors,
                          validate_evidence, writer)


DEFAULTS = dict(players=[3,4], stage=2, device='auto', idle_only=True, threads=2,
                cache_gb=10, games=64, evaluation=32, epochs=3, vram_percent=75, trainer='')
LIMITS = dict(stage=(1,3), threads=(1,64), cache_gb=(1,512), games=(16,4096),
              evaluation=(24,4096), epochs=(1,64), vram_percent=(10,100))
SOURCE = Path(__file__).resolve().parent
FROZEN = getattr(sys, 'frozen', False)
WORKER = SOURCE/'coach_src' if FROZEN else SOURCE
WORKER_FILES = (
    'coach_worker.py', 'local_league.py', 'local_batch.py', 'local_models.py', 'atomic_json.py',
    'actor_examples.py', 'arena.py', 'batch_arena.py', 'batch_miai.py', 'collect_actor.py',
    'train_actor.py', 'train_event.py', 'train_rank.py', 'benchmark_policy.py', 'league_report.py',
    'autoplay.py', 'adaptive.py', 'selfplay.py', 'event_policy.py', 'discard_policy.py',
    'hand_rules.py', 'mahjong_engine.py', 'miai_opponent.py', 'risk_model.py', 'screen_actor.py',
    'screen_events.py', 'screen_observation.py', 'screen_opponent.py', 'tile_codes.py',
)


def settings_for(options):
    cfg = DEFAULTS | options
    if (cfg.keys() != DEFAULTS.keys() or cfg['device'] not in ('cpu','cuda','auto')
            or cfg['players'] not in ([3],[4],[3,4],[4,3])
            or type(cfg['idle_only']) is not bool or not isinstance(cfg['trainer'], str)):
        raise ValueError('请检查训练人数、设备和环境设置')
    for name, (lo, hi) in LIMITS.items():
        if type(cfg[name]) is not int or not lo <= cfg[name] <= hi:
            raise ValueError(f'{name} 应为 {lo} 至 {hi} 的整数')
    return deepcopy(cfg)


def interpreter(cfg):
    base = Path(sys.executable).parent if FROZEN else SOURCE
    if FROZEN and base.name == 'dist' and (base.parent/'build_desktop.py').is_file():
        base = base.parent
    path = base/'build-next/arena/Scripts/python.exe'
    if cfg['trainer'].strip():
        path = Path(cfg['trainer'].strip()).expanduser()
    elif not path.is_file() and not FROZEN:
        path = Path(sys.executable)
    if (not path.is_file() or os.name == 'nt' and path.name.lower() != 'python.exe'):
        raise ValueError('请选择已安装 PyTorch 和训练依赖的 Python 3.12 环境中的 python.exe')
    return path.absolute()


def idle():
    if os.name != 'nt':
        return False
    last = (ctypes.c_uint32 * 2)(8, 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last)):
        return False
    return (ctypes.windll.kernel32.GetTickCount()-last[1]) % (2**32) >= 60_000


def schedule(data, cfg, build):
    """Persist a seed reservation before launch, even if a round is later abandoned."""
    players = cfg['players']
    pending = data['pending']
    last = data.get('last')
    n = players[(players.index(last)+1) % len(players)] if last in players else players[0]
    model = data['models'][str(n)]
    spec = dict(players=n, parent=model['active'], stage=cfg['stage'], games=cfg['games'],
                evaluation=cfg['evaluation'], epochs=cfg['epochs'], build=build,
                device=cfg['device'], trainer=cfg['trainer'])
    if pending and pending['spec'] == spec:
        return pending
    data['serial'] += 1
    seed = data.get('next_seed') or random.randrange(10_000_000, 1_000_000_000, 10_000)
    if seed + 10_000 >= 2**31:
        raise ValueError('本地训练种子已用完')
    data['next_seed'] = seed + 10_000
    job = dict(version=f'v{data["serial"]:06d}', start=seed, spec=spec)
    data['pending'] = job
    return job


def finish_round(root, data, job):
    n = job['spec']['players']
    model = data['models'][str(n)]
    version = job['version']
    path = folder(root, 'weights', version)
    names = candidate_files(n)
    files = {k:checksum(path/k) for k in names}
    training, league = (json.loads((path/k).read_bytes()) for k in names[1:3])
    validate_evidence(n, files[names[0]], training, league)
    source = training['source']['schedule']
    if (data['pending'] != job or model['active'] != job['spec']['parent']
            or source['start'] != job['start'] or source['count'] != job['spec']['games']
            or training['stage'] != job['spec']['stage'] or league['count'] != job['spec']['evaluation']
            or checksum(actor_path(root, n, model, model['active'])) != source['teacher_sha256']):
        raise ValueError('当前任务与训练结果不匹配')
    row = dict(version=version, stage=training['stage'], games=source['count'],
               rank=league['candidate_rank'], baseline=league['incumbent_rank'],
               promoted=league['promoted'], available=True, files=files, sha256=files[names[0]],
               parent=model['active'], lower_bound=league['lower_bound'])
    if row['promoted']:
        checked_model(path/names[0], n).close()
        model['active'] = version
    model['versions'].append(row)
    model['games'] += row['games']
    # Keep the latest candidate, the current actor and five recent champions per ruleset.
    keep = {model['active'], version, 'official'}
    keep.update([r['version'] for r in model['versions'] if r['promoted']][-5:])
    for r in model['versions']:
        if r['version'] not in keep:
            r['available'] = False
    data.update(last=n, pending=None)
    write_json(root/'index.json', data)
    return row


class Coach:
    def __init__(self, root=HOME):
        self.root = Path(root).resolve()
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._thread = None
        self._playing = self._paused = self._stop = False
        self._state = dict(status='stopped', message='未启动', phase='', players=None, done=0, total=0,
                           settings=deepcopy(DEFAULTS), models={})
        try:
            data = read_index(self.root)
            self._show(models=data['models'], settings=settings_for(data.get('settings', {})))
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            self._show(status='error', message=f'本地训练设置或索引损坏 · {exc}')

    def _show(self, **changes):
        with self._lock:
            if self._stop and changes.get('status') in ('running', 'paused', 'waiting'):
                return
            self._state.update(changes)

    def snapshot(self):
        with self._lock:
            return deepcopy(self._state)

    def _require_stopped(self):
        if self._state['status'] not in ('stopped','error'):
            raise ValueError('请先停止训练')

    def start(self, settings):
        cfg = settings_for(settings)
        python = interpreter(cfg)
        with self._lock:
            self._require_stopped()
            self._stop = self._paused = False
            self._show(status='running', message='正在准备训练环境', settings=cfg,
                       phase='', players=None, done=0, total=0)
            self._thread = threading.Thread(target=self._run, args=(python,cfg), name='local-coach')
            self._thread.start()

    def pause(self):
        with self._lock:
            if self._state['status'] in ('running','waiting'):
                self._paused = True
                self._wake.set()

    def resume(self):
        with self._lock:
            self._paused = False
            self._wake.set()

    def set_playing(self, playing):
        with self._lock:
            if self._playing != playing:
                self._playing = playing
                self._wake.set()

    def stop(self):
        with self._lock:
            if self._state['status'] in ('running','waiting','paused'):
                self._stop = True
                self._show(status='stopping', message='正在保存进度')
                self._wake.set()

    def close(self):
        self.stop()
        # The non-daemon controller finishes the current checkpoint on exit.

    def rollback(self, n, version):
        with self._lock, writer(self.root):
            self._require_stopped()
            data = read_index(self.root)
            model = data['models'][str(n)]
            path = actor_path(self.root, n, model, version)
            checked_model(path, n).close()
            if model['active'] != version:
                model['active'] = version
                if data['pending'] and data['pending']['spec']['players'] == n:
                    data['pending'] = None
                write_json(self.root/'index.json', data)
            self._show(models=data['models'], message='已切换，下一次会话生效')

    def export(self, n, directory, version=None):
        with writer(self.root):
            with self._lock:
                self._require_stopped()
            model = read_index(self.root)['models'][str(n)]
            row = record(model, version or model['active'], active=False)
            return export_candidate(self.root, n, row, directory)

    def _reason(self, cfg):
        if self._paused:
            return '手动暂停'
        if self._playing:
            return '会话运行中，停止会话后继续'
        if cfg['idle_only'] and not idle():
            return '等待电脑空闲 60 秒'
        return ''

    def _run(self, python, cfg):
        try:
            with writer(self.root):
                code = sha256((ACTORS/'manifest.json').read_bytes())
                for name in WORKER_FILES:
                    code.update((WORKER/name).read_bytes().replace(b'\r\n', b'\n'))
                data = read_index(self.root)
                data['settings'] = cfg
                write_json(self.root/'index.json', data)
                self._show(models=deepcopy(data['models']))
                while not self._stop:
                    reason = self._reason(cfg)
                    if reason:
                        self._show(status='paused' if self._paused else 'waiting', message=reason)
                        self._wake.wait(1)
                        self._wake.clear()
                        continue
                    job = schedule(data, cfg, code.hexdigest())
                    write_json(self.root/'index.json', data)
                    self._show(status='running', players=job['spec']['players'],
                               phase='准备', done=0, total=0, message='正在加载训练组件')
                    if self._execute(python, cfg):
                        row = finish_round(self.root, data, job)
                        self._show(models=deepcopy(data['models']), message='已晋级' if row['promoted'] else '保留原模型')
            self._show(status='stopped', message='已停止，再次启动可继续')
        except Exception as exc:
            self._show(status='error', message=str(exc) or type(exc).__name__)

    def _execute(self, python, cfg):
        progress = self.root/'progress.json'
        progress.unlink(missing_ok=True)
        env = os.environ.copy()
        for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
            env[key] = str(cfg['threads'])
        # PyInstaller's DLL search path can shadow the external interpreter's runtime.
        if FROZEN and os.name == 'nt':
            env['PATH'] = os.pathsep.join(p for p in env['PATH'].split(os.pathsep)
                                         if not p.startswith(str(SOURCE)))
        cmd = [str(python), '-E', '-s', '-B', '-X', 'utf8', '-u', 'coach_worker.py',
               str(self.root), str(ACTORS)]
        log = self.root/'worker.log'
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
        with log.open('wb') as output:
            if FROZEN and os.name == 'nt':
                ctypes.windll.kernel32.SetDllDirectoryW(None)
            try:
                proc = subprocess.Popen(cmd, cwd=WORKER, env=env, creationflags=flags,
                                        stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT)
            finally:
                if FROZEN and os.name == 'nt':
                    ctypes.windll.kernel32.SetDllDirectoryW(str(SOURCE))
        with proc:
            suspended = False
            try:
                while proc.poll() is None:
                    if self._stop:
                        # EOF requests a clean stop and also handles unexpected desktop exit.
                        proc.stdin.close()
                        try:
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            proc.wait()
                        if proc.returncode != 0:
                            return False
                        break
                    reason = self._reason(cfg)
                    if bool(reason) != suspended:
                        try:
                            proc.stdin.write(b'P' if reason else b'R')
                            proc.stdin.flush()
                        except BrokenPipeError:
                            proc.wait()
                            break
                        suspended = bool(reason)
                    if reason:
                        self._show(status='paused' if self._paused else 'waiting', message=reason)
                    elif progress.is_file():
                        info = json.loads(progress.read_bytes())
                        self._show(status='running', **{k:info[k] for k in ('phase','done','total','message')})
                    else:
                        self._show(status='running', message='正在加载训练组件')
                    self._wake.wait(.5)
                    self._wake.clear()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        if proc.returncode:
            details = log.read_text(encoding='utf8', errors='replace').strip().splitlines()
            last = details[-1][:240] if details else str(proc.returncode)
            raise RuntimeError(f'训练中断 · {last}（详见 {log}）')
        return True
