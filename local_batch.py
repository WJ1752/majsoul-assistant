"""Cooperatively batch local league games, keeping one private ring per seat."""
from greenlet import getcurrent
import torch

from batch_arena import cooperative, submit
from batch_miai import BatchedMiai
from screen_opponent import ScreenSeat


MAX_TABLES = 16
MAX_MODELS = 8  # Release, current, candidate and five recent champions.


def table_limit(n, models, requested, device):
    if (n not in (3,4) or not 1 <= models <= MAX_MODELS or requested < 1
            or device not in ('cpu','cuda')):
        raise ValueError('Invalid local inference pool')
    size = min(MAX_TABLES, requested)
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA unavailable, choose CPU for local training')
        free, total = torch.cuda.mem_get_info()
        limit = total*torch.cuda.memory.get_per_process_memory_fraction()
        available = min(free, limit-torch.cuda.memory_allocated()) / 2**20
        # v2612 FP32 actor ~75 MiB plus graph buffers, BF16 KV ring <= 15 MiB
        # per seat. Leave headroom for the allocator and transient tensors.
        tables = int((.8*available - 128*models - 96) / (15*n))
        size = min(size, max(1, tables))
    return size


class VisibleInference:
    """Only replace the neural forward pass. ScreenActor still selects legal moves."""
    def __init__(self, model):
        if not model.free:
            raise ValueError('Too many concurrent screen sessions')
        self.model = model
        self.slot = model.free.pop()
        self.position = 0

    def __call__(self, frames, reset):
        if self.slot is None or not frames:
            raise ValueError('Closed session or empty frame sequence')
        if reset:
            self.position = 0
        for frame in frames:
            logits = submit(self.model.batch, (frame.cells, self.slot, self.position))
            self.position += 1
        return logits

    def close(self):
        if self.slot is not None:
            self.model.free.append(self.slot)
            self.slot = None


class LocalBatch:
    """Share KV storage across different weights without sharing a live slot."""
    def __init__(self, n, files, batch_size, *, device='cuda'):
        self.size = table_limit(n, len(files), batch_size, device)
        self.n, self.files, self.device = n, files, device
        self.models = {}
        self.active = set()

    def __enter__(self):
        first = None
        try:
            for key, path in self.files.items():
                model = BatchedMiai(path, device=self.device, capacity=0 if first else self.size*self.n,
                                    batch_size=self.size, submit=submit, graph=False)
                self.models[key] = model
                if model.players != self.n:
                    raise ValueError('Wrong league player count')
                if first is None:
                    first = model
                else:
                    if model.batch.actor.a != first.batch.actor.a:
                        raise ValueError('Incompatible league architectures')
                    # At most n seats per table, regardless of opponent mix. Both
                    # Projected and VisibleInference return slots on session close.
                    model.batch.actor.ring = first.batch.actor.ring
                    model.batch.capacity = first.batch.capacity
                    model.free = first.free
                # Graph warm-up writes slot zero. Finish all captures before
                # accepting any real seats, including after a resumed round.
                if self.device == 'cuda':
                    model.batch.capture()
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *exc):
        self.close()

    def load(self, key):
        return self.models[key]

    def session(self, path, n, seat):
        if n != self.n or seat not in range(n):
            raise ValueError('Invalid screen seat')
        infer = VisibleInference(self.load(str(path)))
        try:
            return ScreenSeat(n, seat, infer)
        except BaseException:
            infer.close()
            raise

    def run(self, jobs, run):
        def table(job):
            current = getcurrent()
            self.active.add(current)
            try:
                return run(job)
            finally:
                self.active.discard(current)
        try:
            yield from cooperative(jobs, self.size, table)
        finally:
            self.cancel()

    def cancel(self):
        # Explicitly run every suspended game's finally blocks on pause/error.
        for table in tuple(self.active):
            table.throw()

    def close(self):
        self.cancel()
        for model in self.models.values():
            model.close()
        self.models.clear()
