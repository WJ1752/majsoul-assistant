"""Desktop controller tests without spinning up a long-running league."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from atomic_json import write_json
from coach_worker import Control, prune
from local_coach import Coach, DEFAULTS, finish_round, schedule, settings_for
from local_models import (ACTORS, candidate_files, checksum, folder, read_index,
                          session_actors, writer)


class LocalCoach(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = read_index(self.root)
        self.coach = Coach(self.root)

    def test_resume_schedule_and_interleave_rulesets(self):
        first = schedule(self.data, DEFAULTS, 'a')
        self.assertEqual(first, schedule(self.data, DEFAULTS | dict(threads=1), 'a'))
        changed = schedule(self.data, DEFAULTS | dict(games=128), 'a')
        self.assertGreater(changed['start'], first['start']+5000+32)
        self.data['last'] = 3
        self.assertEqual(schedule(self.data, DEFAULTS, 'a')['spec']['players'], 4)
        for bad in (dict(games=15),dict(threads=True),dict(players=[3,3]),dict(stage=4)):
            with self.assertRaises(ValueError):
                settings_for(bad)

    def test_closed_controller_and_competing_writers(self):
        control = Control()
        with patch('coach_worker.os.read', side_effect=[b'P',b'R',b'']):
            control.listen()
        with self.assertRaises(SystemExit):
            control.check()
        with writer(self.root), self.assertRaises(ValueError):
            with writer(self.root):
                self.fail()
        with self.assertRaises(ValueError):
            folder(self.root, 'cache', '../outside')

    def complete(self, gain):
        job = schedule(self.data, DEFAULTS | dict(players=[3]), 'a')
        dest = folder(self.root, 'weights', job['version'])
        dest.mkdir(parents=True)
        (dest/'.local-round').touch()
        weights, train, league, license, notice = [dest/k for k in candidate_files(3)]
        weights.write_text(job['version'])
        license.write_bytes((ACTORS/license.name).read_bytes())
        notice.write_text('modified')
        incumbent = checksum(ACTORS/weights.name)
        sha = checksum(weights)
        source = dict(players=3, teacher_sha256=incumbent, start=job['start'], count=64)
        write_json(train, dict(stage=2, source=dict(schedule=source), model_sha256=sha))
        spec = dict(players=3, start=job['start']+5000, count=32, candidate_sha256=sha,
                    incumbent_sha256=incumbent, explore=False)
        old = dict(count=96, avg_place=2., firsts=32, lasts=32, points_lost_per_hand=100)
        new = old | dict(avg_place=2.-gain)
        write_json(league, dict(**spec, schedule=spec, candidate=new, incumbent=old,
                   candidate_rank=2.-gain, incumbent_rank=2., mean_gain=gain,
                   lower_bound=gain, seed_gains=[gain]*32, promoted=gain>0))
        with patch('local_coach.checked_model'):
            return finish_round(self.root, self.data, job)

    def test_export_rejected_candidate_but_only_play_promoted_versions(self):
        rejected = self.complete(0.)
        self.assertEqual(read_index(self.root)['models']['3']['active'], 'official')
        with self.assertRaises(ValueError):
            self.coach.rollback(3, rejected['version'])
        dest = self.coach.export(3, self.root, rejected['version'])
        with ZipFile(dest) as archive:
            self.assertEqual(set(archive.namelist()), {*candidate_files(3), 'candidate.json'})
            self.assertFalse(json.loads(archive.read('candidate.json'))['promoted'])
        winner = self.complete(1.)
        with patch('local_models.DesktopActors'), patch('local_models.checked_model'):
            actors = session_actors(self.root)
            self.assertEqual(actors.versions, {3:winner['version'], 4:'official'})
            self.coach.rollback(3, 'official')
            self.assertEqual(actors.versions[3], winner['version'])
            self.assertEqual(session_actors(self.root).versions[3], 'official')
        changed = folder(self.root, 'weights', winner['version'])/'actor3.safetensors'
        changed.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.coach.rollback(3, winner['version'])
        with self.assertRaises(ValueError):
            self.coach.export(3, self.root, winner['version'])

    def test_pruning_only_removes_owned_obsolete_data(self):
        job = schedule(self.data, DEFAULTS, 'a')
        keep = folder(self.root, 'cache', job['version'])
        other = folder(self.root, 'cache', 'v000009')
        stale = folder(self.root, 'cache', 'v000008')
        for path in (keep, other, stale):
            path.mkdir(parents=True)
        for path in (keep, stale):
            (path/'.local-round').touch()
        prune(self.root, self.data)
        self.assertTrue(keep.exists() and other.exists())
        self.assertFalse(stale.exists())
