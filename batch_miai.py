"""Batched actor inference for the local Mikiri v2612 MJAI adapter.

Reuse the native session's projection, legal mask, action conversion and riichi
continuation. Only the actor forward pass is batched. The numerical contract is
documented in https://github.com/nanomena/mikiri/blob/v2612/spec/format_v1.md.
"""
import ctypes
import json
import math
from types import SimpleNamespace

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

from miai_opponent import MiaiOpponent


def residual_ffn(x, up, down, eps):
    """Mikiri's per-key feed-forward block, also used by the trainable suffix."""
    h = F.linear(F.rms_norm(x, (x.size(-1),), eps=eps), up)
    # Backpropagation through ReLU needs its output before squaring.
    return x + F.linear(h.relu_().square(), down)


class Actor:
    def __init__(self, path, device, capacity):
        self.device = torch.device(device)
        with safe_open(str(path), framework='pt', device=str(self.device)) as model:
            cfg = json.loads(model.metadata()['mikiri'])
            self.w = {k.removeprefix('actor.'): model.get_tensor(k).float()
                      for k in model.keys() if k.startswith('actor.')}
        if cfg['schema'] != 'mikiri_v1' or cfg['matrix_dtype'] != 'bf16':
            raise ValueError('Expected a BF16 Mikiri v1 package')
        a = self.a = SimpleNamespace(**cfg['actor'])
        self.encoding = cfg['encoding']
        self.entry = self.angles(a.width, torch.tensor(math.log(.003), device=self.device))
        self.cells = F.pad(self.w['embed.cell'], (0,0,1,0))
        self.clock = torch.arange(a.window, device=self.device)
        # Separate ring for each seat of each table. The last row is padding.
        self.ring = torch.zeros((a.layers, capacity+1, 2, a.keys, a.temporal_kv_heads,
                                 a.window, a.temporal_head_dim), dtype=torch.bfloat16, device=self.device)

    def angles(self, width, pos):
        f = torch.arange(0, width, 2, device=self.device) / width
        angle = pos[..., None] * torch.pow(self.a.rope_base, -f)
        return angle.cos(), angle.sin()

    @staticmethod
    def rotate(x, angles):
        c, s = angles
        left, right = x.chunk(2, dim=-1)
        return torch.cat((left*c-right*s, right*c+left*s), dim=-1)

    def norm(self, x, name=None):
        return F.rms_norm(x, (x.size(-1),), self.w[name] if name else None, self.a.rms_eps)

    def spatial(self, x, prefix):
        a = self.a
        qkv = F.linear(self.norm(x), self.w[prefix+'qkv.weight'])
        q, k, v = qkv.view(len(x), a.keys, 3, a.spatial_heads, a.spatial_head_dim).unbind(2)
        q = self.norm(q, prefix+'q_norm').transpose(1, 2)
        k = self.norm(k, prefix+'k_norm').transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2))
        return x + F.linear(y.transpose(1, 2).flatten(2), self.w[prefix+'output.weight'])

    def ffn(self, x, prefix):
        return residual_ffn(x, self.w[prefix+'up.weight'], self.w[prefix+'down.weight'], self.a.rms_eps)

    def temporal_inputs(self, x, prefix, angles):
        a = self.a
        heads, kv, d = a.temporal_heads, a.temporal_kv_heads, a.temporal_head_dim
        qkv = F.linear(self.norm(x), self.w[prefix+'qkv.weight']).view(len(x), a.keys, -1, d)
        q, k, v = qkv.split((heads, kv, kv), dim=2)
        q = self.rotate(self.norm(q, prefix+'q_norm'), angles)
        k = self.rotate(self.norm(k, prefix+'k_norm'), angles)
        return q, k, v

    def temporal(self, x, prefix, ring, slots, ix, angles, blocked):
        a = self.a
        heads, kv, d = a.temporal_heads, a.temporal_kv_heads, a.temporal_head_dim
        q, k, v = self.temporal_inputs(x, prefix, angles)
        ring[slots, :, :, :, ix, :] = torch.stack((k, v), dim=1).bfloat16()
        keys, values = ring.index_select(0, slots).unbind(1)
        q = q.view(len(x), a.keys, kv, heads//kv, d)
        sims = (q @ keys.float().transpose(-2,-1)) * (d**-.5)
        y = sims.masked_fill_(blocked, -torch.inf).softmax(dim=-1) @ values.float()
        return x + F.linear(y.flatten(2), self.w[prefix+'output.weight'])

    def hidden(self, cells, slots, positions, *, before_last_ffn=False):
        a = self.a
        ids = cells.view(-1, a.slots).long()+1
        emb = F.embedding_bag(ids, self.cells, mode='sum', padding_idx=0)
        x = self.rotate(emb.view(len(cells), a.keys, a.width)+self.w['embed.key'], self.entry)
        angles = self.angles(a.temporal_head_dim, positions[:, None, None])
        blocked = self.clock > positions[:, None, None, None, None]
        ix = positions % a.window
        for i in range(a.layers):
            prefix = f'blocks.{i}.'
            x = self.spatial(x, prefix+'pre_spatial.')
            x = self.ffn(x, prefix+'pre_ffn.')
            x = self.temporal(x, prefix+'temporal.', self.ring[i], slots, ix, angles, blocked)
            x = self.ffn(x, prefix+'mid_ffn.')
            x = self.spatial(x, prefix+'post_spatial.')
            if before_last_ffn and i == a.layers-1:
                return x
            x = self.ffn(x, prefix+'post_ffn.')
        return self.norm(x, 'output_norm')

    def forward(self, cells, slots, positions):
        a = self.a
        y = self.hidden(cells, slots, positions)
        tile = F.linear(y[:,:a.tile_keys], self.w['readout.tile.weight'], self.w['readout.tile.bias'])
        other = F.linear(y[:,-1], self.w['readout.global.weight'], self.w['readout.global.bias'])
        return torch.cat((tile.flatten(1), other), dim=1)


class SequenceEncoder(Actor):
    """Encode logged hands in parallel, with the same past-only window as the ring."""
    def temporal(self, x, prefix, ring, steps, ix, angles, blocked):
        q, k, v = self.temporal_inputs(x, prefix, angles)
        a = self.a
        def time_axis(z):
            return z.reshape(-1, steps, a.keys, *z.shape[-2:]).permute(0,2,3,1,4)
        q = time_axis(q)
        k, v = (time_axis(z.bfloat16().float()).repeat_interleave(
            a.temporal_heads//a.temporal_kv_heads, dim=2) for z in (k, v))
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible)
        y = result.permute(0,3,1,2,4).reshape(len(x), a.keys, -1)
        return x + F.linear(y, self.w[prefix+'output.weight'])

    @torch.inference_mode()
    def encode(self, sequences, *, before_last_ffn=False):
        batch, steps = sequences.shape[:2]
        positions = torch.arange(steps, device=self.device)
        delta = positions[:,None]-positions
        self.visible = (delta >= 0) & (delta < self.a.window)
        x = torch.as_tensor(sequences, device=self.device).flatten(0, 1)
        hidden = self.hidden(x, steps, positions.repeat(batch), before_last_ffn=before_last_ffn)
        return hidden.unflatten(0, (batch, steps))


class ActorBatch:
    """One independent frame per live stream. The same stream may appear only once."""
    def __init__(self, actor, batch_size, *, graph=True):
        self.actor = actor
        self.capacity = actor.ring.size(1)-1
        self.batch_size = batch_size
        self.graph = None
        self.frames = 0
        self.inputs = (torch.zeros(batch_size, actor.a.keys, actor.a.slots, device=actor.device,
                                   dtype=torch.int16),
                       torch.full((batch_size,), self.capacity, device=actor.device, dtype=torch.long),
                       torch.zeros(batch_size, device=actor.device, dtype=torch.long))
        if graph and actor.device.type == 'cuda':
            self.capture()

    @torch.inference_mode()
    def capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.actor.forward(*self.inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self.actor.forward(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)

    @torch.inference_mode()
    def predict(self, rows):
        count = len(rows)
        if not 0 < count <= self.batch_size:
            raise ValueError('Batch exceeds capacity')
        cells, slots, positions = zip(*rows)
        if (len(set(slots)) != count or min(slots) < 0 or max(slots) >= self.capacity
                or min(positions) < 0):
            raise ValueError('Duplicate or invalid ring slot or frame position')
        self.frames += count
        for target, values in zip(self.inputs, (np.stack(cells), slots, positions)):
            target[:count].copy_(torch.as_tensor(values), non_blocking=True)
        if self.graph is not None:
            self.inputs[1][count:].fill_(self.capacity)
            self.inputs[2][count:].zero_()
            self.graph.replay()
            output = self.output[:count]
        else:
            output = self.actor.forward(*(x[:count] for x in self.inputs))
        logits = output.cpu().numpy()
        if not np.isfinite(logits).all():
            raise ValueError('Non-finite actor output')
        return logits


class Projected:
    """Use the upstream session for every operation except neural inference."""
    def __init__(self, model, native, slot):
        self.model = model
        self.native = native
        self.slot = slot
        self.pos = 0
        consume = native._lib._lib.mikiri_session_consume_pending_riichi_json
        consume.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        consume.restype = ctypes.c_char_p
        self.consume = consume

    def close(self):
        if self.native is not None:
            self.native.close()
            self.native = None
            self.model.free.append(self.slot)

    def feed(self, events):
        frames = []
        for i, event in enumerate(events):
            if event['type'] == 'reach':
                cached = self.consume(self.native._ptr, json.dumps(event).encode(), len(frames))
                if cached is None:
                    raise RuntimeError(self.native._lib.last_error())
                if cached:
                    if i == len(events)-1:
                        return json.loads(cached)
                    continue
            emit, reset, cells, mask = self.native.apply_and_project(event)
            if reset:
                self.pos = 0
                frames.clear()
            if emit:
                frames.append((cells, mask))
        if not frames:
            return dict(reply=None, top_k=[])
        for cells, mask in frames:
            logits = self.model.submit(self.model.batch, (cells, self.slot, self.pos))
            self.pos += 1
        valid = mask.astype(bool)
        if not valid.any():
            raise ValueError('Empty native mask')
        logits = np.where(valid, logits, np.float32(-1.e30))
        prob = np.exp(logits-logits.max())
        prob /= prob.sum()
        return self.native.format_external_result(logits, prob, mask, frames_consumed=len(frames),
                                                  is_live_write=True)


class BatchedMiai(MiaiOpponent):
    def __init__(self, path, *, device, capacity, batch_size, submit, graph=True):
        super().__init__(path)
        self.batch = ActorBatch(Actor(path, device, capacity), batch_size, graph=graph)
        self.free = list(reversed(range(capacity)))
        self.submit = submit

    def new_session(self, n, seat, *, bot=None):
        if not self.free:
            raise ValueError('Too many concurrent Miai sessions')
        session = super().new_session(n, seat, bot=bot)
        session._native = Projected(self, session._native, self.free.pop())
        return session
