import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from action_recognizer import ActionRecognizer, picker_point
from autoplay import Action, Settings, valid_hand
from autoplay_session import AutoplaySession
from board_recognizer import BoardRecognizer, DetectedBox, frame_bounds, resource_path
from mahjong_engine import BoardState
import cv2
import numpy as np
from PIL import Image


def frame_with_buttons(names, height, variant=0, scale=1.0):
    unit = height / 300
    frame = np.full((height, round(height * 16 / 9), 3), [34, 86, 52], dtype=np.uint8)
    with np.load(resource_path('assets/actions.npz')) as features:
        for i, name in enumerate(names):
            img = features[name][0 if name == 'back' else variant]
            w = round((17 if name == 'back' else 49) * unit * scale)
            h = round(w * img.shape[0] / img.shape[1])
            x = round(frame.shape[1] * (.82 - i * .15)) - w // 2
            y = round(height * .76) - h // 2
            frame[y:y + h, x:x + w] = cv2.resize(img, (w, h))[:, :, None]
    return frame


def draw_hand(frame, recognizer, codes):
    for i, code in enumerate(codes.split()):
        x = round((.17 + i * .088 + (.02 if i == 13 else 0)) * 1080)
        tile = recognizer.ui_icons[code].resize((94, 152), Image.Resampling.LANCZOS)
        frame[920:1072, x:x + 94] = np.asarray(tile)[:, :, :3]


class MeldGroups(unittest.TestCase):
    def test_offset_white_dragon_pon(self):
        strip = [DetectedBox('5z', .8, (382, 35, 411, 74)),
                 DetectedBox('5z', .8, (410, 57, 449, 86), is_rotated=True),
                 DetectedBox('5z', .8, (469, 37, 498, 76))]
        self.assertEqual(BoardRecognizer._split_melds(strip), [(['5z'] * 3, strip)])
        strip[-1].box = (490, 37, 519, 76)
        self.assertEqual(BoardRecognizer._split_melds(strip), [])

    def test_two_adjacent_pons_with_spurious_backs(self):
        # Local detections in the replay immediately after calling 2p on top of West.
        strip = [
            DetectedBox('BACK', .70, (182, 39, 221, 68), True, True),
            DetectedBox('2p', .89, (212, 35, 241, 74)),
            DetectedBox('2p', .82, (250, 48, 289, 77), is_rotated=True),
            DetectedBox('2p', .86, (296, 35, 325, 74)),
            DetectedBox('BACK', .69, (317, 8, 346, 47), True),
            DetectedBox('3z', .87, (331, 35, 360, 74)),
            DetectedBox('3z', .86, (369, 48, 408, 77), is_rotated=True),
            DetectedBox('3z', .85, (414, 35, 443, 74)),
        ]
        groups = BoardRecognizer._split_melds(strip[::-1])
        self.assertEqual(groups, [(['3z'] * 3, strip[5:]), (['2p'] * 3, strip[1:4])])
        board = BoardState('3p 7p 7p 8p 9p 9p 2z 2z'.split(), player_count=3)
        board.melds[0] = [g for g, boxes in groups]
        self.assertTrue(valid_hand(board))

    @staticmethod
    def split(codes, rotated=()):
        boxes = [DetectedBox(c, .9, (35*i, 0, 35*i+29, 39), c == 'BACK', i in rotated)
                 for i, c in enumerate(codes.split())]
        return [g for g, _ in BoardRecognizer._split_melds(boxes)]

    def test_kan_chi_and_red_fives(self):
        self.assertEqual(self.split('BACK 0p 5p BACK'), [['5p', '0p', '5p', '5p']])
        self.assertEqual(self.split('4s 6s 0s 3z 3z 3z 3z', (2, 4)), [['3z']*4, ['4s', '6s', '0s']])
        self.assertEqual(self.split('5z 5z 5z', (0, 2)), [['5z']*3])
        self.assertEqual(self.split('BACK 5p 0p 5p', (2,)), [['5p', '0p', '5p']])

    def test_incomplete_or_inconsistent_calls(self):
        for strip in ('2p 2p', 'BACK 2p 2p', '2p 2p BACK', 'BACK 2p 3p BACK',
                      'BACK 2p BACK 2p', '1z 2z 3z', '8p 9p 1s', '2p 2p 2p 6s'):
            with self.subTest(strip=strip):
                self.assertEqual(self.split(strip), [])
        self.assertEqual(self.split('BACK 2p 2p BACK', (1,)), [])


class SyntheticScreens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recognizer = BoardRecognizer()
        cls.detector = ActionRecognizer()

    def test_quick_and_full_hand_across_discard_and_next_draw(self):
        # Across the three sequences, exercise all 34 faces plus all three red fives.
        cases = [
            (720, '4p', '1m 2m 3m 4m 0m 5m 6m 7m 8m 9m 1p 2p 3p 4p', '0m', '4z'),
            (1080, '3p', '0p 5p 6p 7p 8p 9p 1s 2s 3s 4s 0s 5s 6s 7s', '7s', '5p'),
            (1440, '3p', '1m 9m 1p 9p 8s 9s 1z 2z 3z 4z 5z 6z 7z 0s', '5z', '5z'),
        ]
        for height, mode, initial, cut, draw in cases:
            before = initial.split()
            waiting = before.copy()
            waiting.remove(cut)
            theme = 'auto'
            for stage, hand in enumerate((before, waiting, waiting + [draw])):
                with self.subTest(height=height, mode=mode, stage=stage):
                    frame = frame_with_buttons([], 1080)
                    draw_hand(frame, self.recognizer, ' '.join(hand))
                    frame = cv2.resize(frame, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
                    theme, boxes = self.recognizer.recognize_hand_quick(frame, theme)
                    result = self.recognizer.recognize_frames([frame], mode_pref=mode, hint_theme=theme)
                    self.assertEqual([box.label for box in boxes], hand)
                    self.assertEqual(result.board.hand, hand)

    def test_window_resize_and_caption_preserve_draw_coordinates(self):
        hand = '9m 4p 4p 5p 9p 1s 2s 7s 8s 9s 1z 5z 6z 5z'
        source = frame_with_buttons([], 1080)
        draw_hand(source, self.recognizer, hand)
        for width, height in ((480, 270), (862, 484), (960, 720), (1280, 800), (2560, 1080)):
            with self.subTest(width=width, height=height):
                unit = min(height, round(width * 9 / 16))
                canvas = cv2.resize(source, (round(unit * 16 / 9), unit), interpolation=cv2.INTER_AREA)
                margin = 140 if width == 960 else 0
                frame = np.full((31 + 2 * margin + height, width, 3), (10, 10, 22), np.uint8)
                frame[:31] = 0
                frame[9:20, 10:68] = 255
                top = 31 + margin
                frame[top:top + height] = (34, 86, 52)
                x, y = (width - canvas.shape[1]) // 2, top + (height - unit) // 2
                frame[y:y + unit, x:x + canvas.shape[1]] = canvas
                self.assertEqual(frame_bounds(frame), (0, top, width, top + height))
                _, boxes = self.recognizer.recognize_hand_quick(frame)
                self.assertEqual([b.label for b in boxes], hand.split())
                l, t, r, b = boxes[-1].box
                self.assertAlmostEqual((l + r) / 2, x + 1.378 * unit, delta=.02 * unit)
                self.assertAlmostEqual((t + b) / 2, y + .922 * unit, delta=.02 * unit)
        result = self.recognizer.recognize_frames([source, frame])
        self.assertEqual(result.board.hand, hand.split())

    def test_small_concealed_kan_requires_two_matching_backs(self):
        r = self.recognizer
        with np.load(resource_path('assets/templates.npz')) as tiles:
            face = tiles['mjp_templates'][r.mjp_variant_names.index('cat_clean'), r.tile_names.index('6p')]
            backs = tiles['back_mjp']
            pattern = backs[r.back_names.index('mjp_tianrandaiyouling')]
            other = backs[r.back_names.index('mjp_25chunjie')]
        # Off-row textures crowd the coarse shortlist. The two actual backs
        # agree with each other but individually match a stock template weakly.
        mat = (38, 65, 47)
        local = np.full((135, 530, 3), mat, np.uint8)
        weak = (.54 * pattern + .46 * other).astype(np.uint8)
        for x, tile in zip((348, 384, 420, 456), (weak, face, face, weak)):
            local[41:83, x:x+30] = tile
        for x in range(4, 500, 36):
            for y in (0, 92):
                local[y:y+42, x:x+30] = other

        def scan():
            return r._scan_meld_local(local, 'cat', (140, 560, 275, 1090), 1, 958, 420)

        groups, boxes = scan()
        self.assertEqual(groups, [['6p'] * 4])
        self.assertEqual([box.is_back for box in boxes], [True, False, False, True])
        local[41:83, 348:378] = mat
        self.assertEqual(scan(), ([], []))
        local[41:83, 348:378] = backs[r.back_names.index('mjp_2308event')]
        self.assertEqual(scan(), ([], []))

    def test_prompt_positions_and_variant_sizes(self):
        for height in (540, 720, 1080, 1440, 2160):
            for variant in (0, 1):
                for names in (['kan', 'chi', 'pon', 'skip'], ['ron', 'tsumo', 'riichi'],
                              ['back'], ['kita', 'abort', 'skip']):
                    with self.subTest(height=height, variant=variant, buttons=names):
                        hits = self.detector.buttons(frame_with_buttons(names, height, variant))
                        self.assertEqual(set(hits), set(names))
                        for i, name in enumerate(names):
                            x, y = hits[name].point
                            self.assertAlmostEqual(x / (height * 16 / 9), .82 - i * .15, delta=.01)
                            self.assertAlmostEqual(y / height, .76, delta=.01)

    def test_both_sanma_layouts_and_four_player_evidence(self):
        bev = np.zeros((1280, 1280, 3), dtype=np.uint8)
        bev[690:700, 620:660] = 255
        bev[570:580, 620:660] = 255
        bev[620:660, 570:580] = 255
        empty = [[], [], [], []]
        seats = self.recognizer._table_seats
        self.assertEqual(seats(bev, [], [], empty, empty, 'auto'), (0, 2, 3))
        self.assertEqual(seats(bev[:, ::-1], [], [], empty, empty, 'auto'), (0, 1, 2))
        self.assertEqual(len(seats(bev, [], [], empty, empty, '4p')), 4)
        man = DetectedBox('5m', .9, (0, 0, 1, 1))
        self.assertEqual(len(seats(bev, [man], [], empty, empty, 'auto')), 4)
        bev[620:660, 700:710] = 255
        self.assertEqual(len(seats(bev, [], [], empty, empty, 'auto')), 4)

    def test_sanma_opposite_empty_before_and_after_both_sides_discard(self):
        bev = np.zeros((1280, 1280, 3), dtype=np.uint8)
        yellow = (254, 234, 126)
        bev[710:714, 630:645] = bev[640:650, 584:588] = bev[640:650, 686:690] = yellow
        tile = DetectedBox('2s', .92, (0, 0, 1, 1))
        empty = [[], [], [], []]
        sides = [[], [tile], [], [tile]]
        seats = self.recognizer._table_seats
        for mode in ('auto', '3p'):
            for rivers in (empty, sides):
                self.assertEqual(seats(bev, [], [], rivers, empty, mode), (0, 1, 3))
        four = (0, 1, 2, 3)
        self.assertEqual(seats(bev, [], [], sides, empty, '4p'), four)
        self.assertEqual(seats(bev, [], [], sides, [[], [], [tile], []], 'auto'), four)
        bev[610:614, 630:645] = yellow
        self.assertEqual(seats(bev, [], [], sides, empty, 'auto'), four)

    def test_faint_scores_require_corresponding_rivers(self):
        bev = np.full((1280, 1280, 3), 150, dtype=np.uint8)
        bev[711:713, 610:625] = bev[605:607, 610:625] = bev[640:655, 590:592] = (254, 234, 126)
        tile = DetectedBox('1p', .9, (0, 0, 1, 1))
        empty = [[], [], [], []]
        rivers = [[tile, tile], [], [tile, tile], [tile, tile]]
        seats = self.recognizer._table_seats
        self.assertEqual(seats(bev, [], [], rivers, empty, 'auto'), (0, 2, 3))
        self.assertEqual(len(seats(bev, [], [], empty, empty, 'auto')), 4)

    def test_letterbox_button_coordinates(self):
        frame = frame_with_buttons(['kita', 'skip'], 720)
        for x, y, right, bottom in ((0, 120, 0, 120), (280, 0, 280, 0), (75, 90, 280, 120)):
            padded = np.pad(frame, ((y, bottom), (x, right), (0, 0)))
            hits = self.detector.buttons(padded)
            self.assertEqual(set(hits), {'kita', 'skip'})
            self.assertAlmostEqual(hits['kita'].point[0], x + .82 * 1280, delta=5)
            self.assertAlmostEqual(hits['kita'].point[1], y + .76 * 720, delta=5)

    def test_score_digits_ignore_gray_bezel_before_first_discard(self):
        # The gray compass is bright even at the vacant side in the cat replay.
        bev = np.zeros((1280, 1280, 3), dtype=np.uint8)
        bev[555:755, 540:740] = (163, 156, 172)
        yellow = (254, 234, 126)
        bev[711:727, 610:670:4] = yellow
        bev[605:620, 610:670:4] = yellow
        bev[634:694:4, 580:596] = yellow
        bev[625:628, 690:693] = 255  # a small glint on the vacant side
        empty = [[], [], [], []]
        seats = self.recognizer._table_seats
        for mode in ('auto', '3p'):
            self.assertEqual(seats(bev, [], [], empty, empty, mode), (0, 2, 3))
            self.assertEqual(seats(bev[:, ::-1], [], [], empty, empty, mode), (0, 1, 2))
        four = (0, 1, 2, 3)
        self.assertEqual(seats(bev, [], [], empty, empty, '4p'), four)
        tile = DetectedBox('1p', .9, (0, 0, 1, 1))
        right = [[], [tile], [], []]
        self.assertEqual(seats(bev, [], [], right, empty, 'auto'), four)
        self.assertEqual(seats(bev, [], [], empty, right, 'auto'), four)
        bev[634:694:4, 684:700] = yellow
        self.assertEqual(seats(bev, [], [], empty, empty, 'auto'), four)

    def test_left_and_top_opponents_keep_rivers_melds_riichi_and_north(self):
        frame = frame_with_buttons([], 540)
        bev = np.zeros((1280, 1280, 3), dtype=np.uint8)
        bev[690:700, 620:660] = bev[570:580, 620:660] = bev[620:660, 570:580] = 255
        r = self.recognizer
        box = lambda tile: DetectedBox(tile, .91, (100, 100, 124, 136))

        def river(local, theme, roi, rotation, *args):
            tile = {2: '6p', 1: '7s'}.get(rotation)
            return ([tile], rotation == 1, [box(tile)]) if tile else ([], False, [])

        def meld(local, theme, roi, rotation, *args):
            return ([['7z'] * 3], [box('7z')] * 3) if rotation == 1 else ([], [])

        def north(table, seat, *args):
            return [box('4z')] * {0: 0, 2: 1, 3: 2}[seat]

        self.enterContext(patch('board_recognizer.warp_table_to_bev', return_value=(bev, None)))
        self.enterContext(patch.object(r, '_recognize_hand_and_theme', return_value=('cat', [])))
        self.enterContext(patch.object(r, '_scan_river_local', side_effect=river))
        self.enterContext(patch.object(r, '_scan_meld_local', side_effect=meld))
        self.enterContext(patch.object(r, '_scan_kita_local', side_effect=north))
        for mode in ('auto', '3p'):
            rec = r.recognize_frames([frame], mode_pref=mode)
            self.assertEqual(rec.board.player_count, 3)
            self.assertEqual(rec.seat_positions, (0, 2, 3))
            self.assertEqual(rec.board.rivers, [[], ['6p'], ['7s'], []])
            self.assertEqual(rec.board.melds, [[], [], [['7z'] * 3], []])
            self.assertEqual(rec.board.riichi, [False, False, True, False])
            self.assertEqual(rec.board.kita, [0, 1, 2, 0])
            self.assertEqual(rec.river_boxes[2][0].label, '7s')
            self.assertEqual(len(rec.meld_boxes[2]), 3)
            self.assertEqual(len(rec.kita_boxes[2]), 2)
            self.assertIn('上家已立直', rec.notes)
            bev[:] = 0  # manual mode also works when the compass is hidden

    def test_reject_blank_and_noise(self):
        frame = np.random.default_rng(21).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        self.assertFalse(self.detector.buttons(frame))
        self.assertFalse(self.detector.buttons(np.zeros_like(frame)))

    @patch('autoplay_session.monotonic', return_value=1.)
    def test_synthetic_ron_button_only_accepts_ready_hand(self, _clock):
        ready = '1p 2p 3p 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z'
        unready = '1p 1p 1p 4p 4p 5p 7p 2s 4s 6s 7s 5z 5z'
        for variant in (0, 1):
            for codes in (ready, unready):
                with self.subTest(variant=variant, codes=codes):
                    frame = frame_with_buttons(['ron', 'skip'], 1080, variant)
                    draw_hand(frame, self.recognizer, codes)
                    self.assertIn('ron', self.detector.buttons(frame))
                    session = AutoplaySession(self.recognizer, Settings(preview=True), mode='3p')
                    click = Mock()
                    message = session.tick(lambda: frame, click)
                    self.assertIsNotNone(session.analysis, message)
                    self.assertEqual(session.analysis[1].board.hand, codes.split())
                    self.assertEqual('预演 · 荣和' in message, codes == ready)
                    if codes == unready:
                        self.assertIsNone(session.last_key)
                    click.assert_not_called()

    def test_highlighted_kan_beside_skip(self):
        # Without the central glyph pass only Skip survives this highlight.
        for variant in (0, 1):
            frame = frame_with_buttons(['kan', 'skip'], 720, variant)
            frame[518:576, 1086:1109] = 230
            hits = self.detector.buttons(frame)
            self.assertEqual(set(hits), {'kan', 'skip'})
            self.assertTrue(hits['kan'].partial)
            self.assertFalse(hits['skip'].partial)
            x, y = hits['kan'].point
            self.assertAlmostEqual(x, 1050, delta=3)
            self.assertAlmostEqual(y, 547, delta=3)
            frame[:, 970:] = np.roll(frame[:, 970:], -50, axis=0)
            self.assertEqual(set(self.detector.buttons(frame)), {'skip'})

        for name in ('pon', 'tsumo', 'ron', 'kita', 'chi', 'abort', 'riichi'):
            frame = frame_with_buttons([name, 'skip'], 720)
            frame[518:576, 1086:1109] = 230
            self.assertNotIn('kan', self.detector.buttons(frame), name)

    def test_highlighted_skip_beside_pon(self):
        for variant in (0, 1):
            frame = frame_with_buttons(['pon', 'skip'], 720, variant)
            frame[515:580, 798:825] = 230
            frame[515:580, 890:917] = 230
            hits = self.detector.buttons(frame)
            self.assertEqual(set(hits), {'pon', 'skip'})
            self.assertTrue(hits['skip'].partial)
            self.assertFalse(hits['pon'].partial)
            x, y = hits['skip'].point
            self.assertAlmostEqual(x, 858, delta=3)
            self.assertAlmostEqual(y, 547, delta=3)
            frame[:, :970] = np.roll(frame[:, :970], -50, axis=0)
            self.assertEqual(set(self.detector.buttons(frame)), {'pon'})

        for name in ('pon', 'ron', 'kan', 'chi'):
            frame = frame_with_buttons([name], 720)
            self.assertNotIn('skip', self.detector.buttons(frame))

    def test_weak_ron_needs_a_matching_action_row(self):
        frame = frame_with_buttons(['ron', 'skip'], 1080)
        frame[:, 1450:] = cv2.GaussianBlur(frame[:, 1450:], (0, 0), 20)
        self.assertIn('ron', self.detector.buttons(frame))
        frame[:, :1450] = [34, 86, 52]
        self.assertNotIn('ron', self.detector.buttons(frame))

    def test_cat_theme_overrides_unreliable_cached_theme(self):
        frame = frame_with_buttons([], 1080)
        codes = '1p 1p 1p 4p 4p 5p 7p 2s 4s 6s 7s 5z 5z 6s'.split()
        with np.load(resource_path('assets/templates.npz')) as data:
            faces = data['hand_templates'][self.recognizer.hand_variant_names.index('cat_clean')]
        for i, code in enumerate(codes):
            x = round((.17 + i * .088 + (.02 if i == 13 else 0)) * 1080)
            frame[920:1072, x:x + 94] = [227, 227, 222]
            frame[938:1068, x + 5:x + 90] = cv2.resize(faces[self.recognizer.tile_names.index(code)], (85, 130))
        rec = self.recognizer.recognize_frames([frame], hint_theme='default', mode_pref='3p')
        self.assertEqual(rec.detected_theme, 'cat')
        self.assertEqual(rec.board.hand, codes)

    @patch('autoplay_session.monotonic', return_value=1.)
    def test_lifted_draw_and_spurious_ron_still_discard(self, _clock):
        codes = '1p 1p 1p 4p 4p 5p 7p 2s 4s 6s 7s 5z 5z 6s'
        for lift in (25, 45):
            frame = frame_with_buttons(['ron', 'skip'], 1080)
            draw_hand(frame, self.recognizer, codes)
            frame[920 - lift:1072 - lift, 1430:] = frame[920:1072, 1430:].copy()
            frame[1072 - lift:, 1430:] = [34, 86, 52]
            session = AutoplaySession(self.recognizer, Settings(), mode='3p', burst=False)
            click = Mock(return_value=True)
            self.assertIn('已点击 · 切', session.tick(lambda: frame, click))
            self.assertEqual(session.analysis[1].board.hand, codes.split())
            self.assertGreater(session.analysis[1].hand_boxes[-1].score, .8)
            click.assert_called_once()
            self.assertGreater(click.call_args.args[0][1], 920)

    def test_small_buttons_on_full_size_table(self):
        for variant in (0, 1):
            for names in (['pon', 'kan', 'chi', 'skip'], ['kita', 'riichi', 'tsumo', 'ron']):
                frame = frame_with_buttons(names, 1080, variant, scale=0.65)
                self.assertEqual(set(self.detector.buttons(frame)), set(names))

    def test_multiple_chi_choices(self):
        frame = frame_with_buttons(['back'], 1080)
        for i, code in enumerate(['2m', '3m', '4m', '6m']):
            x = 555 + 80 * i + 55 * (i // 2)
            frame[650:770, x:x + 80] = np.asarray(self.recognizer.ui_icons[code].resize((80, 120)))[:, :, :3]
        pick = Action('chi', consume=('4m', '6m'), called='5m')
        x, y = picker_point(frame, self.recognizer, 'default', pick)
        self.assertTrue(770 <= x <= 850 and 650 <= y <= 770)
        missing = Action('chi', consume=('4m', '0m'), called='6m')
        self.assertIsNone(picker_point(frame, self.recognizer, 'default', missing))

    @patch('autoplay_session.monotonic', return_value=1.)
    def test_full_hand_with_call_prompts(self, _clock):
        # The top bevel is bright enough to mislead a scan based on brightness alone.
        for kind, codes in (
            ('kita', '1m 1m 2p 3p 4p 6p 7p 8p 4s 5s 6s 2s 8s 4z'),
            ('chi', '2m 3m 2p 3p 4p 6p 7p 8p 4s 5s 6s 2s 8s'),
            ('pon', '5z 5z 2m 3m 4m 2p 3p 4p 4s 5s 6s 2s 8s'),
            ('kan', '1m 1m 1m 1m 4p 5p 6p 7p 8p 4s 5s 6s 2s 8s'),
        ):
            with self.subTest(kind=kind):
                frame = frame_with_buttons([kind, 'skip'], 1080)
                draw_hand(frame, self.recognizer, codes)
                session = AutoplaySession(self.recognizer, Settings(calls='有就吃碰'))
                click = Mock(return_value=True)
                message = session.tick(lambda: frame, click)
                self.assertIsNotNone(session.analysis, message)
                self.assertEqual(session.analysis[1].board.hand, codes.split())
                self.assertEqual(session.analysis[1].board.player_count, 3 if kind == 'kita' else 4)
                self.assertEqual(session.pending.action.kind, kind)
                click.assert_called_once()
                self.assertAlmostEqual(click.call_args.args[0][0], 1574, delta=5)

    @patch('autoplay_session.monotonic', return_value=1.)
    def test_end_to_end_riichi(self, clock):
        codes = '1m 2m 3m 2p 3p 4p 4s 5s 6s 2s 3s 5z 5z 7z'
        frame = frame_with_buttons(['riichi', 'skip'], 1080)
        draw_hand(frame, self.recognizer, codes)
        session = AutoplaySession(self.recognizer, Settings(), burst=False)
        click = Mock(return_value=True)
        session.tick(lambda: frame, click)
        self.assertEqual(session.analysis[1].board.hand, codes.split())
        self.assertEqual(session.pending.action, Action('riichi', '7z'))
        self.assertAlmostEqual(click.call_args.args[0][0], 1574, delta=5)
        clock.return_value += .5
        frame = frame_with_buttons([], 1080)
        draw_hand(frame, self.recognizer, codes)
        # The client can tint every tile except the legal riichi discard.
        frame[870:, :1430] //= 2
        session.tick(lambda: frame, click)
        self.assertIsNone(session.pending)
        self.assertEqual(click.call_count, 2)
        x, y = click.call_args.args[0]
        self.assertTrue(1440 <= x <= 1534 and 920 <= y <= 1072)
