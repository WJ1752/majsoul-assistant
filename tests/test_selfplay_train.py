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

    def test_beating_the_corpus_baseline_does_not_beat_a_better_explicit_model(self):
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
            with patch.object(risk_model, 'EXPERIMENT_ROOT', Path(directory).resolve()):
                trainer.write_report(destination, report)
            self.assertFalse(json.loads(destination.read_bytes())['validation']['replacement_eligible'])

    def test_no_positive_labels_have_explicit_undefined_conditional_metrics(self):
        result = trainer.metrics([0, 0], [0, .1], [0, 1000])
        self.assertIsNone(result['auc'])
        self.assertIsNone(result['conditional_points_rmse'])
        self.assertEqual(result['mean_probability'], .05)
        json.dumps(result, allow_nan=False)

    def test_invalid_outputs_and_removed_publish_fail_before_loading_a_corpus(self):
        outside = risk_model.EXPERIMENT_ROOT / '..' / 'outside.json'
        same = str(trainer.ROOT / 'same.json')
        cases = (['--model-output', same],
                 ['--players', '3', '--publish'],
                 ['--players', '3', '--model-output', str(outside)],
                 ['--players', '3', '--report', str(outside)],
                 ['--players', '3', '--model-output', same, '--baseline-model', same],
                 ['--players', '3', '--evaluate-model', same, '--report', same])
        with patch.object(trainer, 'collect', side_effect=AssertionError('must not read data')):
            for args in cases:
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    trainer.main(args)
        with self.assertRaisesRegex(ValueError, 'build-next'):
            trainer.write_report(outside, {})
        with self.assertRaisesRegex(ValueError, 'build-next'):
            trainer.export(3, [], [], outside)

    def test_explicit_external_input_defaults_to_an_experiment_report_and_corpus_baseline(self):
        width = len(risk_model.SANMA_FEATURES) + len(trainer.META)
        data = np.zeros((2, width), dtype=np.float32)
        data[:, 0], data[:, -4], data[:, -3] = 10, .7, 900
        data[0, -1] = 2000
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            candidate = root / 'candidate.json'
            save_model(candidate, .2, 1500)
            original = candidate.read_bytes()
            experiments = root / 'build-next'
            with patch.object(risk_model, 'EXPERIMENT_ROOT', experiments), \
                    patch.object(trainer, 'ROOT', experiments / 'selfplay'), \
                    patch.object(trainer, 'collect', return_value=(data, np.full(2, 9))), \
                    contextlib.redirect_stdout(io.StringIO()):
                trainer.main(['--players', '3', '--evaluate-model', str(candidate), '--seeds', '9', '10'])
            self.assertEqual(candidate.read_bytes(), original)
            self.assertFalse(candidate.with_suffix('.report.json').exists())
            report = json.loads((experiments / 'selfplay' / 'candidate.report.json').read_bytes())
            self.assertNotIn('packaged_model', report)
            self.assertEqual(set(report['all_holdout_rows']), {'model', 'baseline'})
            self.assertEqual({c['reference'] for c in report['validation']['replacement_checks']}, {'baseline'})


if __name__ == '__main__':
    unittest.main()
