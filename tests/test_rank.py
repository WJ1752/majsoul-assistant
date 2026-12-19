import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from discard_policy import load_policy
from selfplay import half_aggression, half_seat, start_half
from train_rank import evaluate, generation_paths, perturb, reward


class RankTraining(unittest.TestCase):
    @patch('train_rank.load')
    @patch('train_rank._play')
    def test_only_target_changes_within_pair(self, play, load):
        center = [.1, .2, .3, .4]
        load.return_value = dict(version=1, players=3, weights=[0.]*4, trees=[1.])
        play.return_value = dict(ranks=[1, 2, 3], policy_seat_0=9, policy_seat_1=8, policy_seat_2=7)
        pair = evaluate(('parent', 3, 36, center, [1, -1, 1, -1], True))
        left, right = play.call_args_list
        self.assertEqual(left.args[0], right.args[0])
        self.assertIs(left.kwargs['opponent'], right.kwargs['opponent'])
        self.assertEqual(left.kwargs['opponent']['weights'], center)
        self.assertNotEqual(left.kwargs['policy']['weights'], right.kwargs['policy']['weights'])
        self.assertEqual(pair['turns'], [[9, 8, 7]]*2)
        self.assertEqual(pair['delta'], 0.)

    def test_next_generation_uses_new_seeds_and_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, folder, start = generation_paths(root, 4, 1)
            folder.mkdir()
            meta = dict(players=4, selfplay=True, start=start, rounds=2, pairs_per_round=32)
            (folder/'report.json').write_text(json.dumps(meta))
            source, output, first = generation_paths(root, 4, 2)
            self.assertEqual(source.parent, folder)
            self.assertNotEqual(output, folder)
            self.assertEqual(first, start+64)

    def test_balanced_rotation(self):
        for n in (3, 4):
            rotations = set()
            for seed in range(4*n):
                seat = half_seat(n, seed)
                env, _ = start_half(n, seed)
                self.assertEqual((env.oya, env.kyoku_idx), (0, 0))
                rotations.add((seat, half_aggression(n, seed, seat)))
            self.assertEqual(len(rotations), 4*n)

    def test_first_place_priority_and_bounded_updates(self):
        for n in (3, 4):
            self.assertEqual(reward(1, n), 1.)
            self.assertEqual(reward(n, n), 0.)
            self.assertGreater(reward(1, n)-reward(2, n), reward(2, n))
        self.assertEqual(perturb([.9, -.9], [1., -1.], .55), [1., -1.])

    def test_policy_roundtrip_and_wrong_mode(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'discard4.json'
            report = path.with_name('report.json')
            for w in (0., 2.):
                policy = dict(version=1, players=4, weights=[w]*4, trees=[1.])
                path.write_text(json.dumps(policy))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                report.write_text(json.dumps(dict(model_sha256=digest, trees=1)))
                if w == 0.:
                    self.assertEqual(load_policy(path, 4), policy)
                    with self.assertRaises(ValueError):
                        load_policy(path, 3)
                else:
                    with self.assertRaises(ValueError):
                        load_policy(path, 4)
