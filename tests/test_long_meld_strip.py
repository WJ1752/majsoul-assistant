import unittest

from board_recognizer import BoardRecognizer, DetectedBox


class LongMeldStrip(unittest.TestCase):
    def test_newest_call_is_inside_scan_after_three_and_four_calls(self):
        # Build from the right edge with the same 67 px margin as the
        # two-pon replay. Keep only boxes wholly inside the scan window.
        for hand_size, size, count in ((4, 4, 3), (5, 4, 3), (1, 3, 4), (2, 4, 4)):
            with self.subTest(hand_size=hand_size):
                left, _, right, _, _ = BoardRecognizer._self_meld_roi(hand_size)
                x = right - 67
                strip = []
                expected = []
                for i in range(count):
                    tile = f'{i + 1}p'
                    expected.append([tile] * size)
                    for j in range(size):
                        side = j == 1
                        w, h = (39, 29) if side else (29, 39)
                        if x - w >= left:
                            strip.append(DetectedBox(tile, .9, (x-w, 75-h, x, 75), is_rotated=side))
                        x -= 46 if side else 34
                    x -= 6
                self.assertEqual([g for g, _ in BoardRecognizer._split_melds(strip)], expected)

    def test_short_strips_keep_original_scan(self):
        for hand_size in (0, 7, 8, 10, 11, 13, 14):
            self.assertEqual(BoardRecognizer._self_meld_roi(hand_size), (620, 1015, 1130, 1150, 0))
