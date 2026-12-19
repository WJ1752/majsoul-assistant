import unittest
from types import SimpleNamespace

from autoplay import Action
from board_recognizer import DetectedBox
from overlay import GREEN, RED, YELLOW, markers


def candidate(code, idx, score, danger=20, points=0, shanten=1, ukeire=4):
    return SimpleNamespace(code=code, idx34=idx, adaptive_score=score,
                           eff_score=score - 1, danger=danger,
                           deal_in_points=points, shanten=shanten,
                           ukeire=ukeire, furiten=False)


class ScoreMarkers(unittest.TestCase):
    def setUp(self):
        self.boxes = [DetectedBox(c, .95, (i * 40, 460, i * 40 + 36, 530))
                      for i, c in enumerate(('1m', '2m', '3m', '4m', '5m'))]

    def test_three_sorted_scores_and_colors(self):
        cs = [candidate('1m', 0, 80, danger=5, points=50),
              candidate('2m', 1, 95, danger=20, points=220),
              candidate('3m', 2, 90, danger=60, points=900),
              candidate('4m', 3, 120, danger=2, points=0)]
        result = markers(self.boxes, cs, Action('discard', '1m'))
        self.assertEqual([m.code for m in result], ['4m', '2m', '3m'])
        self.assertEqual(result[0].color, GREEN)
        self.assertEqual(result[1].color, YELLOW)
        self.assertEqual(result[2].color, RED)
        self.assertEqual(len(result), 3)

    def test_riichi_filters_non_tenpai_and_missing_tile(self):
        cs = [candidate('1m', 0, 100, shanten=1),
              candidate('2m', 1, 95, shanten=0, ukeire=0),
              candidate('3m', 2, 90, shanten=0, ukeire=6)]
        result = markers(self.boxes, cs, Action('riichi', '3m'))
        self.assertEqual([m.code for m in result], ['3m'])

    def test_no_action_or_non_discard_has_no_overlay(self):
        cs = [candidate('1m', 0, 100)]
        self.assertEqual(markers(self.boxes, cs, None), ())
        self.assertEqual(markers(self.boxes, cs, Action('tsumo')), ())


if __name__ == '__main__':
    unittest.main()
