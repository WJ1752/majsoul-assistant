import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, get_ident
from time import sleep
import unittest
from unittest.mock import patch

from arena import game_lineup
from local_league import _dispatch, _rivals, collect, evaluate
from local_models import MIN_SEEDS, checksum, promotion


class LocalLeague(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.actors = [self.root/f'{i}.safetensors' for i in range(4)]
        for i, path in enumerate(self.actors):
            path.write_bytes(bytes([i]))
        self.new, self.old, self.base, self.past = self.actors

    def test_rotating_teacher_and_reproducible_opponent_pool(self):
        root = self.root/'play'
        with patch('local_league.play'), patch('local_league.MiaiOpponent'):
            schedule = collect(4, self.old, root, start=0, count=20, official=self.base,
                               history=[self.old, self.base, self.past, self.past])
        self.assertEqual(schedule['history_sha256'], [checksum(self.past)])
        seen = set()
        for seed in range(20):
            rivals = _rivals(schedule, seed, str)
            self.assertEqual(set(rivals), set(range(4))-{seed%4})
            self.assertEqual(rivals, _rivals(schedule, seed, str))
            seen.update(rivals.values())
        self.assertEqual(seen, {(checksum(path), False) for path in self.actors[1:]}
                         | {(checksum(self.old), True)})
        self.past.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Schedule'):
            collect(4, self.old, root, start=0, count=20, official=self.base, history=[self.past])

    def test_paired_seats_resume_and_recheck_finished_games(self):
        jobs = []
        new = 'actor:'+checksum(self.new)

        def simulate(job, *, seat, actor_session, check):
            check()
            n, seed, spec, rivals, explore = job
            self.assertFalse(explore)
            jobs.append((seed, seat, rivals))
            order = [seat, (seat+1)%n, (seat+2)%n]
            if spec != new:
                order[:2] = order[1::-1]
            ranks = [order.index(p)+1 for p in range(n)]
            return dict(seed=seed, seat=seat, initial_dealer=0, lineup=game_lineup(n, seat, spec, rivals),
                        ranks=ranks, scores=[55000-10000*r for r in ranks], place=ranks[seat],
                        hands=3, turns=7, wins=1, dealins=0, points=0,
                        stats=[dict(observations=1, events=1, inferences=1)]*n)

        def pause(done, total):
            if done == 3:
                raise InterruptedError

        output = self.root/'comparison'
        args = dict(start=10, count=MIN_SEEDS, official=self.base, history=[self.past])
        with patch('local_league.run_game', side_effect=simulate), patch('local_league.checked_model'):
            with self.assertRaises(InterruptedError):
                evaluate(3, self.new, self.old, output, progress=pause, **args)
            result = evaluate(3, self.new, self.old, output, **args)
            self.assertEqual(jobs[::2], jobs[1::2])
            self.assertEqual([x[:2] for x in jobs[::2]],
                             [(s,p) for s in range(10,10+MIN_SEEDS) for p in range(3)])
            self.assertEqual(result['seed_gains'], [1]*MIN_SEEDS)
            self.assertTrue(result['promoted'])
            self.assertNotIn(str(self.root), json.dumps(result))
            checkpoint = output/'candidate-10-0.json'
            bad = json.loads(checkpoint.read_bytes())
            bad['lineup'][0] = 'actor:wrong'
            checkpoint.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'Invalid game'):
                evaluate(3, self.new, self.old, output, **args)

    def test_stop_cancels_active_workers_without_starting_queued_games(self):
        threads, started = set(), []
        ready = Barrier(2, timeout=5)

        def simulate(i, poll):
            started.append(i)
            ready.wait()
            if i == 1:
                for _ in range(100):
                    sleep(.01)
                    poll()
                self.fail('Worker did not receive cancellation')

        def progress(done, total):
            threads.add(get_ident())
            if done:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            _dispatch(range(12), simulate, 2, 12, progress, None, None)
        self.assertEqual(sorted(started), [0,1])
        self.assertEqual(threads, {get_ident()})

    def test_no_promotion_on_noise_or_safety_regression(self):
        old = dict(count=4*MIN_SEEDS, avg_place=2., firsts=4, lasts=2, points_lost_per_hand=80)
        new = dict(old, avg_place=2.-1/MIN_SEEDS)
        gains = [0.]*(MIN_SEEDS-1)+[1.]
        self.assertFalse(promotion(gains, new, old)['promoted'])
        for key, value in [('firsts',3), ('lasts',3), ('points_lost_per_hand',106)]:
            better = dict(old, avg_place=1.75)
            better[key] = value
            self.assertFalse(promotion([.25]*MIN_SEEDS, better, old)['promoted'])

    def test_holdout_must_exclude_replayed_training_seeds(self):
        def source(start):
            return dict(source=dict(schedule=dict(start=start, count=16, players=3)))
        training = dict(source(100), replay=[source(10)], model_sha256=checksum(self.new))
        (self.root/'training3.json').write_text(json.dumps(training))
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            evaluate(3, self.new, self.old, self.root/'eval', start=25, count=MIN_SEEDS,
                     official=self.base)
