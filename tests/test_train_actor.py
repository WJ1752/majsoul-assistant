"""Small CPU checks for the local training stages. No new matches are played."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np


MODEL = Path(__file__).resolve().parents[1]/'models/actors/actor4.safetensors'
TRAINING = all(find_spec(k) for k in ('torch','safetensors','zstandard','riichienv'))


@unittest.skipUnless(TRAINING and MODEL.is_file(), 'requires the optional training environment')
class LocalTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from safetensors import safe_open
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with safe_open(MODEL, framework='pt') as f:
            cls.cfg = json.loads(f.metadata()['mikiri'])
            cls.state = {key:f.get_tensor(key) for key in f.keys()}

    def test_cached_suffix_reproduces_actor_and_receives_policy_gradient(self):
        import torch
        from batch_miai import SequenceEncoder
        from train_actor import PolicySuffix, policy_gain
        encoder = SequenceEncoder(MODEL, 'cpu', 1)
        arch = self.cfg['actor']
        cells = np.full((1,2,arch['keys'],arch['slots']), -1, np.int16)
        cells[0,1,0,0] = 0
        rows = torch.tensor([0,0,arch['tile_families']])
        full = encoder.encode(cells)[0,1,[0,1,-1]]
        cached = encoder.encode(cells, before_last_ffn=True)[0,1,[0,1,-1]]
        readout = PolicySuffix(self.state, arch, 1).eval()
        advanced = PolicySuffix(self.state, arch, 3).eval()
        torch.testing.assert_close(advanced(cached, rows), readout(full, rows))
        logits = advanced.train()(cached, rows)
        logits.retain_grad()
        gain = policy_gain(logits, torch.tensor([0]), torch.tensor([1.]))
        gain.backward()
        self.assertLess(logits.grad[0], 0)
        self.assertGreater(logits.grad[1], 0)
        self.assertEqual(logits.grad[2], 0)
        for w in (advanced.up, advanced.down):
            self.assertTrue(torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0)
        self.assertFalse(advanced.norm.requires_grad)
        self.assertEqual(len(readout.serialized()), 4)
        self.assertEqual(len(advanced.serialized()), 6)

    def games(self, folder, start, stage, teacher):
        import zstandard as zstd
        from actor_examples import frozen_digest
        from arena import digest, write_json
        play, features = folder/'play', folder/'features'
        play.mkdir(parents=True)
        features.mkdir()
        schedule = dict(players=4, count=16, start=start, teacher_sha256=teacher, code_sha256={})
        write_json(play/'schedule.json', schedule)
        write_json(features/'source.json', dict(schedule=schedule, stage=stage,
                   frozen_sha256=frozen_digest(MODEL, stage), code_sha256={}))
        for seed in range(start, start+16):
            # One synthetic decision per game, with a pair and a global action.
            row = dict(seat=0, hand=0, scores=[[0,1.],[20,.5],[680,-1.]],
                       payments=[0,1000], propensity=.3, alt=seed%2)
            game = dict(seed=seed, records=[row], hands=1, starts=[[25000]*4],
                        scores=[31000,25000,24000,20000], ranks=[1,2,3,4])
            path = play/f'game-{seed}.json.zst'
            path.write_bytes(zstd.ZstdCompressor().compress(json.dumps(game).encode()))
            labels = np.asarray([[0,*v] for v in row['scores']], np.float32)
            x = np.random.default_rng(seed).normal(size=(3,512)).astype(np.float16)
            np.savez(features/f'{seed}.npz', labels=labels, vectors=x, sha256=digest(path),
                     stats=json.dumps(dict(decisions=1, explored=1)))
        return play, features

    def test_replay_excludes_both_holdouts_and_incompatible_features(self):
        from train_actor import digest, training_samples
        with TemporaryDirectory() as temp:
            root = Path(temp)
            play, features = self.games(root/'current', 100, 3, digest(MODEL))
            previous = self.games(root/'previous', 200, 3, 'previous')
            args = SimpleNamespace(play=play, features=features, replay=[previous])
            samples, report = training_samples(args, self.cfg, MODEL, 3)
            train = {int(row[0].stem) for row in samples['train']}
            held = report['validation_seeds']+report['replay'][0]['validation_seeds']
            self.assertEqual(len(train), 28)
            self.assertTrue(train.isdisjoint(held))
            self.assertEqual(len(samples['validation']), 2)
            self.assertTrue(all(not np.any(s[-1]) for s in samples['validation']))
            self.assertTrue(any(np.any(s[-1]) for s in samples['train']))
            args.replay = [(play,features)]
            with self.assertRaisesRegex(ValueError, 'Repeated'):
                training_samples(args, self.cfg, MODEL, 3)
            for stage in (1,2):
                with self.assertRaises(ValueError):
                    training_samples(args, self.cfg, MODEL, stage)

    def test_resume_encoder_and_optimizer_from_last_complete_epoch(self):
        from train_actor import ROOT, digest, train
        from miai_opponent import _DLL
        if not _DLL.exists() or not (ROOT/'mikiri/MODEL-LICENSE.txt').exists():
            self.skipTest('requires native Mikiri')
        with TemporaryDirectory() as temp:
            root = Path(temp)
            play, features = self.games(root/'current', 100, 3, digest(MODEL))
            checkpoint = root/'epoch.pt'
            def interrupt(i, total):
                if checkpoint.exists():
                    raise InterruptedError
            args = SimpleNamespace(stage=3, play=play, features=features, model=MODEL,
                                   output=root/'out', batch_size=7, epochs=2, device='cpu',
                                   lr=.0001, checkpoint=checkpoint, progress=interrupt)
            with self.assertRaises(InterruptedError):
                train(args)
            ticks = []
            args.progress = lambda i, total:ticks.append(i)
            report = train(args)
            self.assertEqual(ticks, [0,4,5,6,7])
            self.assertEqual(len(report['changed_parameters']), 6)
            self.assertEqual(report['selected_epoch'],
                             min(report['history'], key=lambda row:row['validation']['kl'])['epoch'])

    def test_native_head_training_and_replay_counts(self):
        from miai_opponent import _DLL
        from train_actor import ROOT, digest, train
        if not _DLL.exists() or not (ROOT/'mikiri/MODEL-LICENSE.txt').exists():
            self.skipTest('requires native Mikiri')
        with TemporaryDirectory() as temp:
            for stage in (1,2):
                root = Path(temp)/str(stage)
                play, features = self.games(root/'current', 100, stage, digest(MODEL))
                replay = [self.games(root/'previous', 200, stage, 'previous')] if stage == 2 else []
                ticks = []
                args = SimpleNamespace(stage=stage, play=play, features=features, model=MODEL,
                                       replay=replay, output=root/'out', batch_size=2, epochs=1,
                                       device='cpu', lr=.0001, progress=lambda i,n:ticks.append((i,n)))
                report = train(args)
                self.assertEqual(ticks[-1][0], ticks[-1][1])
                self.assertEqual(report['history'][0]['train']['decisions'], 14*stage)
                self.assertEqual(report['history'][0]['validation']['decisions'], 2)
                self.assertEqual(len(report['changed_parameters']), 4)
                self.assertEqual(report['model_sha256'], digest(args.output/MODEL.name))
