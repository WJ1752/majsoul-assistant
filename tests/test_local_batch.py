"""Check the batch adapter using individual decisions, never a full match."""
from importlib.util import find_spec
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


TRAINING = all(find_spec(k) for k in ('greenlet','torch','safetensors','riichienv'))


@unittest.skipUnless(TRAINING, 'requires the offline training dependencies')
class LeagueBatch(unittest.TestCase):
    def test_sequential_frames_reset_and_release(self):
        from local_batch import VisibleInference, table_limit
        model = SimpleNamespace(batch=object(), free=[7])
        frame = SimpleNamespace(cells='cells')
        infer = VisibleInference(model)
        with patch('local_batch.submit', side_effect=lambda _, row:row) as predict:
            self.assertEqual(infer([frame,frame], True), ('cells',7,1))
            self.assertEqual(infer([frame], False), ('cells',7,2))
            self.assertEqual(infer([frame], True), ('cells',7,0))
            self.assertEqual(predict.call_count, 4)
        infer.close()
        infer.close()
        self.assertEqual(model.free, [7])
        with self.assertRaises(ValueError):
            infer([frame], False)
        self.assertEqual(table_limit(4, 8, 32, 'cpu'), 16)
        with self.assertRaises(ValueError):
            table_limit(4, 9, 1, 'cpu')
        with patch('local_batch.torch.cuda') as cuda:
            cuda.mem_get_info.return_value = (4*1024**3, 8*1024**3)
            cuda.memory.get_per_process_memory_fraction.return_value = .1
            cuda.memory_allocated.return_value = 0
            self.assertTrue(1 <= table_limit(4, 2, 16, 'cuda') < 16)

    def test_shared_storage_legal_decisions_and_interrupted_tasks(self):
        import torch
        from local_batch import LocalBatch
        from miai_opponent import _DLL
        from screen_actor import verified_path
        from selfplay import start_half
        if not _DLL.is_file():
            self.skipTest('requires native Mikiri')
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = verified_path(3)
        device = 'cuda' if os.environ.get('LOCAL_BATCH_CUDA') == '1' else 'cpu'
        with LocalBatch(3, {'a':model,'b':model}, 2, device=device) as pool:
            a, b = pool.load('a'), pool.load('b')
            self.assertIs(a.batch.actor.ring, b.batch.actor.ring)
            self.assertIs(a.free, b.free)
            def play(i):
                _, obs = start_half(3, 11)
                session = pool.session(Path('a'), 3, 0) if i%2 == 0 else b.new_session(3, 0)
                try:
                    if i < 0:
                        raise SystemExit(75)
                    move = session.act(obs[0]).to_dict()
                    self.assertIn(move, [action.to_dict() for action in obs[0].legal_actions()])
                    return i, move
                finally:
                    session.close()
            with self.assertRaises(SystemExit):
                list(pool.run([0,-1], play))
            self.assertFalse(pool.active)
            self.assertEqual(sorted(a.free), list(range(6)))
            result = dict(pool.run([0,1,2], play))
            self.assertEqual(set(result), {0,1,2})
            self.assertEqual(result[0], result[2])
            self.assertEqual(sorted(a.free), list(range(6)))
