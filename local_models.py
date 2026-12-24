"""Local actor storage shared by the desktop, trainer and release tools."""
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from screen_actor import ACTORS, DesktopActors, verified_path
from miai_opponent import _library


HOME = Path.home()/'.majsoul-advisor'/'learning'
FORMAT = 'advisor.candidate.v1'
LICENSE = 'MODEL-LICENSE.txt'
MIN_SEEDS = 24


def checksum(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


@contextmanager
def writer(root):
    """Only one controller may change the index, cache or active weights."""
    root.mkdir(parents=True, exist_ok=True)
    with (root/'writer.lock').open('a+b') as stream:
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError('另一个窗口正在管理本地训练，请先停止该任务') from exc
        yield


def read_index(root):
    path = root/'index.json'
    if path.is_file():
        data = json.loads(path.read_bytes())
        if (data['version'] != 1 or set(data['models']) != {'3','4'}
                or type(data['serial']) is not int or data['serial'] < 0):
            raise ValueError('无法识别本地模型索引')
        for model in data['models'].values():
            versions = model['versions']
            if (not versions or versions[0]['version'] != 'official'
                    or sum(row['games'] for row in versions) != model['games']
                    or any(not {'version','games','stage','promoted','available','rank','baseline'}
                           <= row.keys() for row in versions)):
                raise ValueError('本地版本记录不完整')
            record(model, model['active'])
        return data
    def initial():
        base = dict(version='official', stage=0, games=0, rank=None, baseline=None,
                    promoted=True, available=True)
        return dict(active='official', games=0, versions=[base])
    return dict(version=1, models={str(n):initial() for n in (3,4)}, serial=0, pending=None)


def folder(root, kind, version):
    if not re.fullmatch(r'v[0-9]{6,9}', version):
        raise ValueError('无效的本地版本编号')
    path = root/kind/version
    if path.resolve() != root.resolve()/kind/version:
        raise ValueError('本地训练目录不能是链接')
    return path


def record(model, version, *, active=True):
    for row in reversed(model['versions']):
        if row['version'] == version and row['available'] and (row['promoted'] or not active):
            return row
    raise ValueError('该版本不可用或尚未晋级')


def actor_path(root, n, model, version, official=ACTORS):
    if n not in (3,4):
        raise ValueError('请选择三麻或四麻')
    if version == 'official':
        return verified_path(n, official)
    row = record(model, version)
    path = folder(root, 'weights', version)/f'actor{n}.safetensors'
    if checksum(path) != row['sha256']:
        raise ValueError(f'{n} 人本地模型校验失败，请回滚')
    return path


def checked_model(path, n):
    model = _library().load_file(path.resolve(strict=True))
    if model.info.players != n or model.info.actions != {3:409, 4:684}[n]:
        model.close()
        raise ValueError('模型人数或动作维度不匹配')
    return model


def session_actors(root=HOME):
    """Take one immutable snapshot at session start. Never hot-swap a live ring."""
    actors = DesktopActors()
    models = read_index(root)['models']
    actors.versions = {n:models[str(n)]['active'] for n in (3,4)}
    for n, version in actors.versions.items():
        if version != 'official':
            model = models[str(n)]
            path = actor_path(root, n, model, version)
            # Local versions rotate; do not add them to the unbounded official cache.
            actors.models[n] = checked_model(path, n)
            actors.hashes[str(n)] = record(model, version)['sha256']
    return actors


def promotion(gains, candidate, incumbent):
    """Approximate paired 95% interval, clustering all seats of a seed together.

    2.07 rounds up the two-sided Student t critical value at 23+ degrees of
    freedom. This is a local selection criterion, not a test across generations.
    """
    count = len(gains)
    if count < MIN_SEEDS or candidate['count'] != incumbent['count']:
        raise ValueError('Incomplete comparison')
    n, remainder = divmod(candidate['count'], count)
    mean = fmean(gains)
    if (n not in (3,4) or remainder or any(not 1-n <= g <= n-1 for g in gains)
            or not math.isclose(incumbent['avg_place']-candidate['avg_place'], mean, abs_tol=1e-12)):
        raise ValueError('Inconsistent seat-paired gains')
    lower = mean-2.07*stdev(gains)/math.sqrt(count)
    promoted = (lower > 0 and candidate['firsts'] >= incumbent['firsts']
                and candidate['lasts'] <= incumbent['lasts']
                and candidate['points_lost_per_hand'] <= incumbent['points_lost_per_hand']+25)
    return dict(mean_gain=mean, lower_bound=lower, promoted=promoted)


def validate_evidence(n, sha, training, league):
    schedule = training['source']['schedule']
    stage = training['stage']
    count = league['count']
    gains = league['seed_gains']
    evaluated = league['schedule']
    if (stage not in (1,2,3) or schedule['players'] != n or league['players'] != n
            or training['model_sha256'] != sha or league['candidate_sha256'] != sha
            or league['incumbent_sha256'] != schedule['teacher_sha256']
            or sha == schedule['teacher_sha256'] or not 16 <= schedule['count'] <= 4096
            or schedule['start'] < 10_000_000 or league['start'] != schedule['start'] + 5000
            or not MIN_SEEDS <= count <= 4096 or len(gains) != count
            or any(evaluated[k] != league[k] for k in
                   ('start','count','players','candidate_sha256','incumbent_sha256'))
            or evaluated['explore']
            or any(league[k]['count'] != n*count or not 1 <= league[k+'_rank'] <= n
                   or league[k+'_rank'] != league[k]['avg_place'] for k in ('candidate','incumbent'))
            or type(league['promoted']) is not bool
            or not promotion(gains, league['candidate'], league['incumbent']).items() <= league.items()):
        raise ValueError('训练、权重和配对评测记录不一致')


def candidate_files(n):
    return (f'actor{n}.safetensors', f'training{n}.json', f'league{n}.json', LICENSE, 'NOTICE.txt')


def export_candidate(root, n, row, directory):
    version = row['version']
    if version == 'official':
        raise ValueError('请选择已完成评测的本地版本')
    source = folder(root, 'weights', version)
    names = candidate_files(n)
    files = {name:checksum(source/name) for name in names}
    if files != row['files'] or files[LICENSE] != checksum(ACTORS/LICENSE):
        raise ValueError('本地版本文件与训练记录不符')
    training, league = (json.loads((source/k).read_bytes()) for k in names[1:3])
    validate_evidence(n, files[names[0]], training, league)
    data = dict(format=FORMAT, players=n, version=version, files=files,
                promoted=league['promoted'], stage=training['stage'])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory/f'actor{n}-{version}-{row["sha256"][:12]}.zip'
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with ZipFile(path, 'w') as archive:
            for name in names:
                archive.write(source/name, name)
            archive.writestr('candidate.json', json.dumps(data, indent=2))
        # Publish without overwriting an existing file selected by the user.
        with ZipFile(path) as archive:
            if any(sha256(archive.read(k)).hexdigest() != v for k,v in files.items()):
                raise ValueError('导出校验失败')
        if dest.exists():
            raise FileExistsError(f'同名文件已存在，请选择其他目录 {dest.name}')
        path.rename(dest)
        return dest
    finally:
        path.unlink(missing_ok=True)
