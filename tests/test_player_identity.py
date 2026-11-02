"""Controlled identity regressions, independent of detector/scorer accuracy."""
from copy import deepcopy
import unittest

from courtvision.player_identity import track_players


def person(x, confidence=.9):
    return dict(xyxy=[x, 50, x+30, 150], confidence=confidence)


class IdentityTests(unittest.TestCase):
    def test_detection_order_and_confidence_do_not_define_identity(self):
        rows = [dict(frame=f, players=[person(30+f), person(200-f)]) for f in range(10)]
        original = deepcopy(rows)
        for f, row in enumerate(rows):
            if f % 2:
                row['players'].reverse()
                row['players'][0]['confidence'] = .7
        tracked = track_players(rows)
        for row in tracked:
            self.assertEqual({p['player_id'] for p in row['players']}, {'P1','P2'})
            self.assertEqual(min(row['players'], key=lambda p:p['xyxy'][0])['player_id'], 'P1')
        self.assertTrue(all('player_id' not in p for r in rows for p in r['players']))
        self.assertEqual(track_players(original)[0]['players'][0]['player_id'], 'P1')

    def test_short_occlusion_is_bridged_without_inventing_observations(self):
        rows = [dict(frame=f, players=[] if 4 <= f <= 7 else [person(30+f)]) for f in range(12)]
        tracked = track_players(rows)
        self.assertEqual(tracked[5]['players'], [])
        self.assertEqual(tracked[8]['players'][0]['player_id'], 'P1')

    def test_long_absence_creates_new_identity_without_recycling(self):
        rows = [dict(frame=f, players=[] if 4 <= f < 25 else [person(30)]) for f in range(30)]
        tracked = track_players(rows)
        self.assertEqual(tracked[0]['players'][0]['player_id'], 'P1')
        self.assertEqual(tracked[25]['players'][0]['player_id'], 'P2')

    def test_ambiguous_overlap_withholds_ids_and_does_not_merge_people(self):
        rows = [dict(frame=f, players=[person(30), person(80)]) for f in range(4)]
        rows += [dict(frame=4, players=[person(55), person(56)])]
        rows += [dict(frame=f, players=[person(30), person(80)]) for f in range(5,9)]
        tracked = track_players(rows)
        self.assertTrue(all(p['player_id'] is None for p in tracked[4]['players']))
        self.assertEqual([p['player_id'] for p in tracked[-1]['players']], ['P1','P2'])

    def test_low_confidence_background_birth_does_not_take_player_number(self):
        rows = [dict(frame=f, players=[person(5,.3),person(70)]) for f in range(5)]
        tracked = track_players(rows)
        self.assertIsNone(tracked[-1]['players'][0]['player_id'])
        self.assertEqual(tracked[-1]['players'][1]['player_id'], 'P1')

    def test_duplicate_or_unordered_frames_rejected(self):
        with self.assertRaises(ValueError):
            track_players([dict(frame=1,players=[]),dict(frame=1,players=[])])


if __name__ == '__main__':
    unittest.main()
