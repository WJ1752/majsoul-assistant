import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import risk_model
import selfplay_train as trainer


def save_model(path, probability, points):
    payload = dict(version=1, features=list(risk_model.SANMA_FEATURES), calibration=[1., 0.],
                   binary=[math.log(probability / (1 - probability))], regression=[points])
    path.write_bytes(risk_model.encode(dict(model=payload,
                     sha256=hashlib.sha256(risk_model.encode(payload)).hexdigest())))


class SelfplayTraining(unittest.TestCase):
    def test_vectorized_export_matches_runtime_including_thresholds_rounding_and_safe_tiles(self):
        payload = dict(calibration=[.7, -.2], binary=[[0, 1., -.8, .6], .1],
                       regression=[[0, 1., 1000.5, 1001.5]])
        x = np.asarray([[0.], [1.], [2.]])
        p, c = trainer.predict_batch(payload, x)
        runtime = [risk_model.predict(payload, row) for row in x]
        np.testing.assert_allclose(p, [row[0] for row in runtime], rtol=1e-14)
        np.testing.assert_array_equal(c, [0, 1000, 1002])
        np.testing.assert_array_equal(c, [row[1] for row in runtime])

    def test_corpus_keeps_whole_game_folds_and_accepts_a_rowless_game(self):
        width = len(risk_model.SANMA_FEATURES) + len(trainer.META)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for seed in range(100, 110):
                data = np.zeros((0 if seed == 101 else 3, width), dtype=np.float32)
                data[:, 0] = seed
                np.savez(folder / f'{seed}.npz', rows=data)
            data, folds = trainer.collect(3, folder, (100, 110))
            self.assertEqual(len(data), 27)
            np.testing.assert_array_equal(folds, data[:, 0].astype(int) % 10)
            (folder / '101.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'missing self-play game'):
                trainer.collect(3, folder, (100, 110))

    def test_corpus_rejects_wrong_feature_width_and_nonfinite_values(self):
        width = len(risk_model.SANMA_FEATURES) + len(trainer.META)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for data in (np.zeros((1, width - 1)), np.full((1, width), np.nan)):
                np.savez(folder / '100.npz', rows=data)
                with self.assertRaises(ValueError):
                    trainer.collect(3, folder, (100, 101))

    def test_beating_rules_does_not_allow_replacing_a_better_packaged_model(self):
        width = len(risk_model.SANMA_FEATURES) + len(trainer.META)
        data = np.zeros((10, width), dtype=np.float32)
        data[:, 0], data[:, -4], data[:, -3] = 10, .7, 900
        data[0, -1] = 2000
        with tempfile.TemporaryDirectory() as directory:
            candidate, baseline = (Path(directory) / name for name in ('candidate.json', 'baseline.json'))
            save_model(candidate, .2, 1500)
            save_model(baseline, .1, 1200)
            report = trainer.evaluate(data, np.full(10, 9), 3, candidate, baseline, (9, 10))
            checks = report['validation']['replacement_checks']
            self.assertTrue(all(check['passed'] for check in checks if check['reference'] == 'baseline'))
            self.assertFalse(report['validation']['replacement_eligible'])
            self.assertLess(report['packaged_model']['brier'], report['model']['brier'])
            self.assertEqual(report['model']['positive_label_rows'], 1)
            self.assertNotIn('ron_events', report['model'])
            self.assertEqual(report['training']['partitions']['test']['games'], 1)
            destination = Path(directory) / 'candidate.report.json'
            trainer.write_report(destination, report)
            self.assertFalse(json.loads(destination.read_bytes())['validation']['replacement_eligible'])
            with self.assertRaisesRegex(ValueError, 'did not improve'):
                trainer.publish(3, candidate, report)

    def test_no_positive_labels_have_explicit_undefined_conditional_metrics(self):
        result = trainer.metrics([0, 0], [0, .1], [0, 1000])
        self.assertIsNone(result['auc'])
        self.assertIsNone(result['conditional_points_rmse'])
        self.assertEqual(result['mean_probability'], .05)
        json.dumps(result, allow_nan=False)

    def test_ambiguous_output_and_packaged_paths_fail_before_loading_a_corpus(self):
        cases = (['--model-output', 'candidate.json'],
                 ['--players', '3', '--model-output', str(risk_model.SANMA_PATH)],
                 ['--players', '3', '--report', str(trainer.PROJECT / 'risk_report_sanma.json')],
                 ['--players', '3', '--evaluate-model', 'same.json', '--report', 'same.json'])
        with patch.object(trainer, 'collect', side_effect=AssertionError('must not read data')):
            for args in cases:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    trainer.main(args)

    def test_publish_preserves_the_model_and_report_together_and_backs_up_both(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            target, candidate = folder / 'ron3.json', folder / 'candidate.json'
            save_model(target, .2, 1000)
            save_model(candidate, .1, 2000)
            old_model = target.read_bytes()
            old_report = b'{"previous":true}'
            (folder / 'risk_report_sanma.json').write_bytes(old_report)
            report = dict(model_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                          packaged_model_sha256=hashlib.sha256(old_model).hexdigest(),
                          validation=dict(replacement_eligible=True))
            with patch.object(risk_model, 'SANMA_PATH', target), patch.object(trainer, 'PROJECT', folder), \
                    patch.object(trainer, 'ROOT', folder / 'training'):
                trainer.publish(3, candidate, report)
                self.assertEqual(target.read_bytes(), candidate.read_bytes())
                self.assertEqual(json.loads((folder / 'risk_report_sanma.json').read_bytes()), report)
                backups = list((folder / 'training' / 'backups').glob('*.json'))
                self.assertEqual({p.read_bytes() for p in backups}, {old_model, old_report})
                target.write_bytes(old_model)
                target_report = folder / 'risk_report_sanma.json'
                target_report.write_bytes(old_report)
                replace = Path.replace

                def report_is_locked(path, destination):
                    if path == target_report.with_suffix('.tmp'):
                        raise PermissionError('report is locked')
                    return replace(path, destination)

                with patch.object(Path, 'replace', report_is_locked):
                    with self.assertRaisesRegex(PermissionError, 'report is locked'):
                        trainer.publish(3, candidate, report)
                self.assertEqual(target.read_bytes(), old_model)
                self.assertEqual(target_report.read_bytes(), old_report)


if __name__ == '__main__':
    unittest.main()
