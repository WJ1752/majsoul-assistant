"""Run exactly one local round. The desktop owns the version index and promotion."""
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from types import SimpleNamespace

from atomic_json import write_json
from local_models import actor_path, folder, read_index, verified_path


class Control:
    """Pause inside long games. Closing the parent's pipe ends the worker."""
    def __init__(self):
        self.ready = threading.Event()
        self.ready.set()
        self.closed = False

    def listen(self):
        try:
            while command := os.read(0, 1):
                if command == b'P':
                    self.ready.clear()
                elif command == b'R':
                    self.ready.set()
        finally:
            self.closed = True
            self.ready.set()

    def check(self):
        self.ready.wait()
        if self.closed:
            raise SystemExit(75)


def size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def prune(root, data):
    """Only remove generated subdirectories in this controller's private store."""
    current = data['pending']['version']
    keep = {'cache':{current}, 'weights':{current}}
    for model in data['models'].values():
        keep['weights'].update(r['version'] for r in model['versions'] if r['available'])
        last = model['versions'][-1]
        if last['stage'] >= 2 and last['stage'] == data['pending']['spec']['stage']:
            keep['cache'].add(last['version'])
    for kind, wanted in keep.items():
        for path in (root/kind).glob('v[0-9]*'):
            if (path.name not in wanted and path == folder(root, kind, path.name)
                    and (path/'.local-round').is_file()):
                shutil.rmtree(path)


def round_progress(root, cfg, check):
    budget = cfg['cache_gb'] * 1024**3
    scanned = 0
    def phase(name, message):
        last = 0
        def update(done, total):
            nonlocal last, scanned
            check()
            now = time.monotonic()
            if done in (0,total) or now-last > .5:
                write_json(root/'progress.json', dict(phase=name, done=done, total=total, message=message))
                last = now
                if shutil.disk_usage(root).free < 256*1024**2:
                    raise ValueError('磁盘可用空间不足，请至少保留 256 MiB')
                if done == total or now-scanned >= 5:
                    scanned = now
                    if size(root/'cache') > budget:
                        raise ValueError('训练缓存已达上限，请调高容量或减少每轮场数')
        return update
    return phase


def previous_games(root, model, stage, features):
    from arena import digest
    previous = model['versions'][-1]
    if stage < 2 or previous['stage'] != stage:
        return []
    prior = folder(root, 'cache', previous['version'])
    meta = prior/'features/source.json'
    if not meta.exists():
        return []
    source = json.loads(meta.read_bytes())
    current = json.loads((features/'source.json').read_bytes())
    files = source['code_sha256'] | source['schedule']['code_sha256']
    if (source['frozen_sha256'] != current['frozen_sha256']
            or any(digest(Path(k)) != v for k,v in files.items())):
        return []
    return [(prior/'play', prior/'features')]


def run(root, actors, check):
    import torch
    from actor_examples import extract
    from local_league import collect, evaluate
    from train_actor import train
    data = read_index(root)
    job, cfg = data['pending'], data['settings']
    spec = job['spec']
    n, stage = spec['players'], spec['stage']
    model = data['models'][str(n)]
    if model['active'] != spec['parent']:
        raise ValueError('训练基准模型发生变化')
    prune(root, data)
    work = folder(root, 'cache', job['version'])
    work.mkdir(parents=True, exist_ok=True)
    (work/'.local-round').touch()
    out = folder(root, 'weights', job['version'])
    out.parent.mkdir(parents=True, exist_ok=True)
    device = cfg['device']
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('未检测到 CUDA，请使用 CPU 或安装支持 CUDA 的 PyTorch')
        torch.cuda.set_per_process_memory_fraction(cfg['vram_percent']/100)
    phase = round_progress(root, cfg, check)
    options = dict(workers=cfg['threads'], batch_size=16 if device == 'cuda' else 0, check=check)
    official = verified_path(n, actors)
    parent = actor_path(root, n, model, spec['parent'], actors)
    history = [actor_path(root, n, model, r['version'], actors)
               for r in model['versions'] if r['promoted'] and r['available']
               and r['version'] not in (spec['parent'], 'official')] if stage >= 2 else []
    play, features = work/'play', work/'features'
    label = f'{n} 人 · {job["version"]} · 阶段 {stage} · {device.upper()}'
    if not out.exists():
        collect(n, parent, play, start=job['start'], count=spec['games'],
                official=official if stage >= 2 else None, history=history,
                progress=phase('自对抗', label), **options)
        common = dict(play=play, model=parent, stage=stage, device=device, threads=cfg['threads'])
        extract(SimpleNamespace(**common, workers=1, batch_size=1, output=features,
                                progress=phase('特征提取', label)))
        replay = previous_games(root, model, stage, features)
        fit = work/'fit'
        if fit.exists():
            if fit.resolve() != work/'fit':
                raise ValueError('训练临时目录异常')
            shutil.rmtree(fit)
        message = label + (' · 含经验回放' if replay else '')
        checkpoint = work/'epoch.pt'
        train(SimpleNamespace(**common, features=features, output=fit, batch_size=2, checkpoint=checkpoint,
                              epochs=spec['epochs'], lr=.0001, replay=replay,
                              progress=phase('强化学习' if stage == 3 else '微调', message)))
        (fit/'.local-round').touch()
        fit.replace(out)
        checkpoint.unlink(missing_ok=True)
        if device == 'cuda':
            torch.cuda.empty_cache()
    candidate = out/f'actor{n}.safetensors'
    result = evaluate(n, candidate, parent, work/'evaluation', start=job['start']+5000,
                      count=spec['evaluation'], official=official, history=history,
                      progress=phase('轮座评测', label), **options)
    write_json(out/f'league{n}.json', result)


if __name__ == '__main__':
    control = Control()
    threading.Thread(target=control.listen, daemon=True).start()
    try:
        run(Path(sys.argv[1]), Path(sys.argv[2]), control.check)
    except ModuleNotFoundError as exc:
        raise RuntimeError(f'训练环境缺少 {exc.name}，请检查 Python 3.12 和本地训练依赖') from exc
