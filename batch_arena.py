"""Drive many unchanged RiichiEnv games in one process, batching only inference."""
from collections import defaultdict, deque
from functools import partial

from greenlet import getcurrent, greenlet
import torch

from arena import model_path, parse, run_game
from batch_miai import BatchedMiai


def submit(batch, row):
    """Suspend just the requesting table until its personal inference is ready."""
    return getcurrent().parent.switch((batch, row))


class ExternalBatch:
    def __init__(self, model):
        self.model = model
        self.predict = model.act_batch

    def new_session(self, n, seat):
        session = self.model.new_session(n, seat)
        return ExternalSeat(self, session)


class ExternalSeat:
    def __init__(self, batch, session):
        self.batch = batch
        self.session = session
        self.stats = session.stats

    def act(self, o):
        return submit(self.batch, (self.session, o))

    def close(self):
        if hasattr(self.session, 'close'):
            self.session.close()


def cooperative(jobs, size, run):
    """Use all requested seeds, including the last partial batch and slow games."""
    jobs = iter(jobs)
    queues = defaultdict(deque)
    ready = deque()
    for job in jobs:
        ready.append((greenlet(run), job))
        if len(ready) == size:
            break
    while ready or queues:
        while ready:
            table, value = ready.popleft()
            result = table.switch(value)
            if table.dead:
                yield result
                job = next(jobs, None)
                if job is not None:
                    ready.append((greenlet(run), job))
            else:
                batch, row = result
                queues[batch].append((table, row))
        if not queues:
            break
        batch = max(queues, key=lambda b:len(queues[b]))
        tables, rows = zip(*queues.pop(batch))
        predictions = batch.predict(rows)
        ready.extend(zip(tables, predictions, strict=True))


def external(kind, n, device):
    if kind == 'mortal':
        from mortal_opponent import MortalOpponent as Model
    elif kind == 's42':
        from mortal_opponent import S42Opponent
        return ExternalBatch(S42Opponent(model_path(kind, n)))
    elif kind == 'hakugin':
        from hakugin_opponent import HakuginOpponent as Model
    else:
        raise ValueError(f'Unknown opponent {kind}')
    return ExternalBatch(Model(model_path(kind, n), device=device))


def simulate_tables(args, jobs):
    if not jobs:
        return
    n, size = args.players, min(args.batch_size, len(jobs))
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable, choose --device cpu or use native simulation')
    torch.set_num_threads(1)
    models = {}
    try:
        for kind in {parse(spec)[0] for spec in [args.candidate, *args.rivals]}:
            if kind == 'desktop':
                continue
            if kind in ('miai', 'miaiH'):
                copies = int(parse(args.candidate)[0] == kind)
                copies += sum(parse(args.rivals[i%len(args.rivals)])[0] == kind for i in range(n-1))
                models[kind] = BatchedMiai(model_path(kind, n), device=args.device, capacity=size*copies,
                                           batch_size=size, submit=submit, graph=not args.no_graph)
            else:
                models[kind] = external(kind, n, args.device)
        run = partial(run_game, provider=lambda kind, n:models[kind])
        yield from cooperative(jobs, size, run)
    finally:
        for model in models.values():
            if hasattr(model, 'close'):
                model.close()
