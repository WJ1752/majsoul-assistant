import json
import unittest
from unittest.mock import patch

from review_view import event_text, read_events


class ReviewView(unittest.TestCase):
    def test_old_candidate_without_probability_and_separate_confirmation(self):
        action = dict(kind='discard', tile='0p')
        frame = dict(id=1, round=2, board=dict(hand=['0p'], player_count=3),
                     decision=action, input='sent',
                     candidates=[dict(code='0p', shanten=0, danger=28, ukeire_tiles={'1s': 2})])
        with patch('review_view.Path.read_bytes', return_value=json.dumps(
                dict(schema='advisor.review.v1', events=[frame])).encode()):
            self.assertEqual(read_events('record.json'), [frame])
        frames = {1: frame}
        text = event_text(frame, frames)
        for part in ('已发送', '本条确认  —', '偏好 —', '危险度 28', '一索×2'):
            self.assertIn(part, text)
        self.assertNotIn('对家', text)
        receipt = dict(id=2, board_id=1, round=2, confirmed=action)
        self.assertIn('本条确认  切赤五筒', event_text(receipt, frames))
        self.assertIn('牌面快照  #1', event_text(receipt, frames))
        self.assertNotIn('牌面快照', event_text(dict(receipt, round=3), frames))

    def test_reject_unrelated_or_malformed_json(self):
        for raw in [b'{}', b'{"schema":"advisor.review.v1","events":[null]}']:
            with patch('review_view.Path.read_bytes', return_value=raw), self.assertRaises(ValueError):
                read_events('record.json')
