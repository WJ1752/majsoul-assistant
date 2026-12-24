"""Resumable local self-play and paired, visible-only promotion matches."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from copy import copy
from hashlib import sha256
from importlib.metadata import version
from itertools import batched, islice
import json
from pathlib import Path
from random import Random
from statistics import fmean
from threading import Event
from weakref import WeakSet

from arena import digest, game_lineup, report, resume, run_game, write_json
from collect_actor import ALTERNATIVE, MARGIN, play
from league_report import audit_game
from local_models import MIN_SEEDS, checked_model, checksum, promotion
from miai_opponent import MiaiOpponent
from screen_actor import NativeInference
from screen_opponent import ScreenSeat
from selfplay import half_seat


def _dispatch(work, run, workers, total, progress, check, batch):
    """Bound pending work and report only completed, durable games on the caller."""
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError('Invalid number of league workers')
    done = total-len(work)
    cancelled = Event()

    def poll():
        if cancelled.is_set():
            raise CancelledError
        if check:
            check()

    def update():
        poll()
        if progress:
            progress(done, total)

    update()
    if batch is not None:
        for _ in batch.run(work, lambda job:run(job, poll)):
            done += 1
            update()
        return
    if workers == 1 or len(work) <= 1:
        for job in work:
            run(job, poll)
            done += 1
            update()
        return
    jobs = iter(work)
    with ThreadPoolExecutor(workers, thread_name_prefix='league') as pool:
        pending = set()
        try:
            while done < total:
                pending.update(pool.submit(run, job, poll) for job in islice(jobs, workers-len(pending)))
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
                done += len(finished)
                update()
        finally:
            cancelled.set()
            for future in pending:
                future.cancel()


def _register(files, path):
    # A resumed worker may see a new file under an old name. Never reuse a
    # path-only digest or native handle across rounds.
    path = path.resolve(strict=True)
    key = checksum(path)
    files[key] = path
    return key


def _schedule(n, model, start, count, official, history, batch_size, *, evaluate=False):
    if (n not in (3,4) or start < 0 or count < (MIN_SEEDS if evaluate else 1)
            or type(batch_size) is not int or not 0 <= batch_size <= 16
            or evaluate and official is None):
        raise ValueError('Invalid league size or seed window')
    files = {}
    current = _register(files, model)
    original = _register(files, official) if official is not None else None
    for path in history:
        _register(files, path)
    past = [key for key in files if key not in (current, original)]
    sources = ['local_league.py', 'arena.py', 'selfplay.py', 'screen_observation.py',
               'miai_opponent.py', 'tile_codes.py']
    if evaluate:
        sources += ['league_report.py', 'benchmark_policy.py', 'screen_actor.py',
                    'screen_opponent.py', 'screen_events.py', 'autoplay.py', 'mahjong_engine.py']
    else:
        sources += ['collect_actor.py']
    if batch_size:
        sources += ['batch_miai.py', 'batch_arena.py', 'local_batch.py']
    schedule = dict(players=n, start=start, count=count, official_sha256=original,
                    history_sha256=past, riichienv=version('riichienv'),
                    batch_size=batch_size, device='cuda' if batch_size else 'cpu',
                    code_sha256={name:digest(Path(name)) for name in sources})
    if batch_size:
        schedule['torch'] = version('torch')
    return files, current, schedule


def _batch(stack, n, files, batch_size, work):
    if batch_size and work:
        from local_batch import LocalBatch
        return stack.enter_context(LocalBatch(n, files, batch_size))


def _rivals(schedule, seed, load):
    """Reserve the rotating learner seat. Missing history falls back to the release."""
    n = schedule['players']
    teacher = schedule['teacher_sha256']
    original = schedule['official_sha256']
    history = schedule['history_sha256']
    if not original and not history:
        return {}
    rng = Random(f'league-{seed}')
    seats = {}
    for p in range(n):
        if p == half_seat(n, seed):
            continue
        draw = rng.randrange(10)
        if draw < 4 or draw == 9:
            key = teacher
        elif draw < 7 and history:
            key = rng.choice(history)
        else:
            key = original or teacher
        seats[p] = load(key), draw == 9
    return seats


def collect(n, model, output, *, start, count, official=None, history=(), progress=None,
            workers=1, check=None, batch_size=0):
    """With no opponent pool all seats explore and contribute training targets."""
    files, teacher, schedule = _schedule(n, model, start, count, official, history, batch_size)
    schedule.update(teacher_sha256=teacher, bot='A', margin=MARGIN, propensity=ALTERNATIVE)
    resume(output, schedule)
    work = [seed for seed in range(start, start+count)
            if not (output/f'game-{seed}.json.zst').is_file()]
    with ExitStack() as stack:
        batch = _batch(stack, n, files, batch_size, work)
        models = {}
        if work and batch is None:
            models = {k:stack.enter_context(closing(MiaiOpponent(p))) for k,p in files.items()}

        def simulate(seed, poll):
            # Mikiri shares immutable native handles. Each table owns its own
            # Python counters and weak session registry, and play closes all seats.
            table = {}
            for key, shared in models.items():
                actor = copy(shared)
                actor.stats, actor._sessions = Counter(), WeakSet()
                table[key] = actor
            load = batch.load if batch is not None else table.__getitem__
            play(seed, n=n, path=model, folder=output, model=load(teacher),
                 rivals=_rivals(schedule, seed, load), check=poll)

        _dispatch(work, simulate, workers, count, progress, check, batch)
    return schedule


def _check_training(candidate, key, n, start, count):
    path = candidate.with_name(f'training{n}.json')
    if path.exists():
        training = json.loads(path.read_bytes())
        if training['model_sha256'] != key:
            raise ValueError('Mismatched candidate training report')
        for item in [training, *training.get('replay', ())]:
            source = item['source']['schedule']
            if (source['players'] != n or
                    max(start, source['start']) < min(start+count, source['start']+source['count'])):
                raise ValueError('Training, replay and evaluation must use disjoint seeds')


def evaluate(n, candidate, incumbent, output, *, start, count, official, history=(), progress=None,
             workers=1, check=None, batch_size=0):
    """Compare both policies against the same frozen table at every seed and seat."""
    files, old, schedule = _schedule(n, incumbent, start, count, official, history, batch_size, evaluate=True)
    new = _register(files, candidate)
    _check_training(candidate, new, n, start, count)
    schedule.update(candidate_sha256=new, incumbent_sha256=old, explore=False,
                    inference='cuda-visible' if batch_size else 'native-visible')
    resume(output, schedule)
    past = schedule['history_sha256'] or [old]
    matches = []
    for seed in range(start, start+count):
        # Both arms play the same opponents, in the same relative seats.
        opponents = [schedule['official_sha256'], *(past[(seed+i)%len(past)] for i in range(n-2))]
        rivals = [f'actor:{key}' for key in opponents]
        for seat in range(n):
            for role, key in (('candidate',new), ('incumbent',old)):
                path = output/f'{role}-{seed}-{seat}.json'
                matches.append((path, role, seat, (n, seed, f'actor:{key}', rivals, False)))
    work = [m for m in matches if not m[0].is_file()]
    with ExitStack() as stack:
        batch = _batch(stack, n, files, batch_size, work)
        if work and batch is None:
            models = {k:stack.enter_context(closing(checked_model(p, n))) for k,p in files.items()}

        def session(path, players, seat):
            return ScreenSeat(players, seat, NativeInference(models[str(path)]))

        def simulate(match, poll):
            path, _, seat, job = match
            source = batch.session if batch is not None else session
            game = run_game(job, seat=seat, actor_session=source, check=poll)
            write_json(path, game)

        _dispatch(work, simulate, workers, len(matches), progress, check, batch)

    # Restore schedule order after parallel execution and audit resumed rows too.
    stream = sha256()
    results = dict(candidate=[], incumbent=[])
    for path, role, seat, (_, seed, spec, rivals, _) in matches:
        if check:
            check()
        raw = path.read_bytes()
        game = json.loads(raw)
        audit_game(game, n, seed, seat, game_lineup(n, seat, spec, rivals))
        stream.update(sha256(raw).digest())
        results[role].append(game)
    pairs = zip(results['incumbent'], results['candidate'], strict=True)
    gains = [fmean(a['place']-b['place'] for a,b in group) for group in batched(pairs, n)]
    summary = dict(schedule=schedule, players=n, start=start, count=count, seed_gains=gains,
                   candidate_sha256=new, incumbent_sha256=old, games_sha256=stream.hexdigest())
    for role, games in results.items():
        summary[role] = report(games)
        summary[role]['lasts'] = sum(g['place'] == n for g in games)
        summary[role+'_rank'] = summary[role]['avg_place']
    summary.update(promotion(gains, summary['candidate'], summary['incumbent']))
    write_json(output/'report.json', summary)
    return summary
