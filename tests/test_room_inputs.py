"""Room recovery must not invent basket evidence or affect court inputs."""
import unittest
from unittest.mock import Mock, patch
import numpy as np
from test_dashboard_live import fixture, LiveSession
from courtvision.room_inputs import prepare_room_input, prepare_cnn_room_input, score_room_input, profile_for_model, observed_short_window


class RoomInputTests(unittest.TestCase):
    def setUp(self):
        self.models=fixture();self.start=0;self.end=90;self.anchor=40
        self.hoop=(100,100,140,125)
        self.xy=np.array([[120,100+(t-40)*3] for t in range(91)],float)

    def prepare(self,xy=None,points=()):
        return prepare_room_input(self.models.sampler,self.xy if xy is None else xy,
                                  0,90,self.hoop,40,points)

    def test_complete_short_window_uses_measured_points_and_preserves_input(self):
        before=self.xy.copy()
        raw,info=prepare_cnn_room_input(self.models.sampler,self.xy,0,90,self.hoop,40,())
        self.assertTrue(info['short_window_used'])
        self.assertEqual(info['time_scale'],.375)
        self.assertTrue(raw[:,4:].all())
        self.assertGreaterEqual(info['observed'],16)
        for tick in info['sampled_ticks']:
            self.assertTrue(np.isfinite(self.xy[tick]).all())
        np.testing.assert_array_equal(before,self.xy)

    def test_short_window_with_missing_slots_keeps_previous_input(self):
        xy=self.xy.copy();xy[35:39]=np.nan
        with patch('courtvision.room_inputs.observed_short_window',return_value=None):
            expected,_=prepare_cnn_room_input(self.models.sampler,xy,0,90,self.hoop,40,())
        raw,info=prepare_cnn_room_input(self.models.sampler,xy,0,90,self.hoop,40,())
        self.assertFalse(info['short_window_used'])
        np.testing.assert_array_equal(raw,expected)

    def test_repeated_samples_do_not_count_as_independent_short_evidence(self):
        xy=np.full_like(self.xy,np.nan);xy[::2]=self.xy[::2]
        # One-tick snapping could fill 32 slots using only ~12 distinct points.
        self.assertIsNone(observed_short_window(self.models.sampler,xy,0,90,self.hoop,40))

    def test_short_window_never_truncates_at_recording_boundaries(self):
        self.assertIsNone(observed_short_window(self.models.sampler,self.xy[:48],0,47,self.hoop,40))
        self.assertIsNone(observed_short_window(self.models.sampler,self.xy[35:],35,90,self.hoop,40))

    def test_unsupported_interaction_cannot_switch_to_short_window(self):
        xy=self.xy.copy();xy[41:55]=np.nan;xy[55:,1]+=100
        _,info=prepare_cnn_room_input(self.models.sampler,xy,0,90,self.hoop,40,())
        self.assertFalse(info['short_window_used'])

    def test_gru_never_uses_short_cnn_window(self):
        model=Mock();model.predict.return_value=[dict(predicted='made',made_score=.7)]
        self.models.classifiers={'gru':model}
        with patch('courtvision.room_inputs.observed_short_window',side_effect=AssertionError('CNN window used by GRU')):
            result=score_room_input(self.models,self.xy,0,90,self.hoop,40,(),'gru')
        self.assertEqual(result['room_input']['time_scale'],.5)

    def test_recovery_fills_real_gaps_without_overwriting_measurements(self):
        xy=self.xy.copy();xy[42:45]=np.nan;before=xy.copy()
        points=[(t,*self.xy[t]) for t in range(30,50)]
        points.append((46,130,140))  # Conflicting observation must not replace primary.
        raw,info=self.prepare(xy,points)
        self.assertEqual(info['recovered_ticks'],[42,43,44])
        np.testing.assert_equal(xy,before)
        j=info['sampled_ticks'].index(46)
        self.assertEqual(raw[j,0],0.)

    def test_unrelated_track_cannot_fill_a_missing_basket_interaction(self):
        xy=self.xy.copy();xy[41:51]=np.nan
        points=[(t,150,50) for t in range(30,51)]
        _,info=self.prepare(xy,points)
        self.assertEqual(info['recovered_ticks'],[])
        self.assertEqual(info['post_contact_observations'],0)

    def test_floor_reappearance_does_not_become_a_miss(self):
        xy=self.xy.copy();xy[41:55]=np.nan
        xy[55:,1] += 100  # Floor evidence is outside the basket neighbourhood.
        model=Mock();self.models.classifiers={'cnn':model}
        result=score_room_input(self.models,xy,0,90,self.hoop,40,(),'cnn')
        self.assertEqual(result['predictions']['cnn']['predicted'],'unknown')
        self.assertEqual(result['predictions']['cnn']['reason'],'basket_interaction_not_observed')
        model.predict.assert_not_called()

    def test_nearest_tick_does_not_interpolate_across_a_long_gap(self):
        xy=self.xy.copy();xy[39:47]=np.nan
        raw,info=self.prepare(xy)
        for j,t in enumerate(info['sampled_ticks']):
            if 39<=t<47:self.assertEqual(raw[j,4],0.)
        self.assertEqual(info['observed'],len(set(t for t,v in zip(info['sampled_ticks'],raw[:,4]) if v)))

    def test_unknown_empty_input_and_invalid_anchor(self):
        result=score_room_input(self.models,np.full_like(self.xy,np.nan),0,90,self.hoop,-1,(),'gru')
        self.assertEqual(result['predictions']['gru']['predicted'],'unknown')

    def test_selected_model_receives_room_inputs(self):
        for name in ['cnn','gru']:
            selected=Mock();selected.predict.side_effect=lambda batch: [dict(predicted='missed',made_score=.2) for _ in batch]
            other=Mock();self.models.classifiers={name:selected,('gru' if name=='cnn' else 'cnn'):other}
            result=score_room_input(self.models,self.xy,0,90,self.hoop,40,(),name)
            selected.predict.assert_called_once();other.predict.assert_not_called()
            self.assertEqual(selected.predict.call_args.args[0].shape,(2 if name=='cnn' else 1,32,6))
            self.assertEqual(result['predictions'][name]['predicted'],'missed')
            self.assertEqual(result['room_input']['profile'],profile_for_model(name))

    def test_delayed_exit_uses_real_evidence_and_model_decides_outcome(self):
        xy=self.xy.copy();xy[41:53]=np.nan;before=xy.copy()
        model=Mock();model.predict.side_effect=lambda batch: [dict(predicted='missed',made_score=.2) for _ in batch]
        self.models.classifiers={'cnn':model}
        result=score_room_input(self.models,xy,0,90,self.hoop,40,(),'cnn')
        self.assertEqual(result['room_input']['delayed_contact_ticks'],[53,54,55])
        self.assertEqual(result['predictions']['cnn']['predicted'],'missed')
        model.predict.assert_called_once()
        np.testing.assert_equal(xy,before)

    def test_departure_then_rebound_cannot_supply_delayed_support(self):
        xy=self.xy.copy();xy[41:53]=np.nan;xy[42]=[120,300]
        model=Mock();self.models.classifiers={'cnn':model}
        result=score_room_input(self.models,xy,0,90,self.hoop,40,(),'cnn')
        self.assertFalse(result['room_input']['delayed_contact_supported'])
        self.assertEqual(result['predictions']['cnn']['predicted'],'unknown')
        model.predict.assert_not_called()

    def test_sparse_window_uses_real_points_and_stays_inside_recording(self):
        xy=self.xy.copy();xy[::2]=np.nan
        raw,info=prepare_cnn_room_input(self.models.sampler,xy[:47],0,46,self.hoop,40,())
        self.assertLessEqual(max(info['sampled_ticks']),46)
        self.assertEqual(info['observed'],len(set(t for t,v in zip(info['sampled_ticks'],raw[:,4]) if v)))
        for tick,visible in zip(info['sampled_ticks'],raw[:,4]):
            if visible:self.assertTrue(np.isfinite(xy[tick]).all())

    def test_gru_keeps_original_missing_interaction_gate(self):
        xy=self.xy.copy();xy[41:53]=np.nan
        model=Mock();self.models.classifiers={'gru':model}
        result=score_room_input(self.models,xy,0,90,self.hoop,40,(),'gru')
        self.assertEqual(result['predictions']['gru']['predicted'],'unknown')
        model.predict.assert_not_called()

    def test_reflection_changes_only_horizontal_features_before_normalisation(self):
        self.xy[:,0] += np.arange(91)*.2
        before=self.xy.copy()
        model=Mock();model.predict.return_value=[dict(predicted='missed',made_score=.4),
                                                dict(predicted='made',made_score=.7)]
        self.models.classifiers={'cnn':model}
        result=score_room_input(self.models,self.xy,0,90,self.hoop,40,(),'cnn')
        original,reflected=model.predict.call_args.args[0]
        np.testing.assert_array_equal(reflected[:,[0,2]],-original[:,[0,2]])
        np.testing.assert_array_equal(reflected[:,[1,3,4,5]],original[:,[1,3,4,5]])
        np.testing.assert_array_equal(self.xy,before)
        self.assertAlmostEqual(result['predictions']['cnn']['made_score'],.55)
        self.assertEqual(result['predictions']['cnn']['predicted'],'made')
        self.assertEqual(result['room_input']['orientation_made_scores'],[.4,.7])

    def test_reflection_averages_scores_not_votes_or_maximum(self):
        model=Mock();model.predict.return_value=[dict(predicted='made',made_score=.6),
                                                dict(predicted='missed',made_score=.2)]
        self.models.classifiers={'cnn':model}
        result=score_room_input(self.models,self.xy,0,90,self.hoop,40,(),'cnn')
        self.assertEqual(result['predictions']['cnn']['predicted'],'missed')
        self.assertAlmostEqual(result['predictions']['cnn']['made_score'],.4)

    def test_court_session_never_calls_room_scorer(self):
        with patch('engine.score_room_input',side_effect=AssertionError('Room scorer in court mode')):
            session=LiveSession(self.models,1280,'cnn')
            recovery=session.recovery;recovery.last_tick=90
            recovery.primary.history.extend((t,*xy) for t,xy in enumerate(self.xy))
            recovery.primary.pending.append((0,90,self.hoop))
            final=session.finish()
            self.assertEqual(final['counts']['made'],1)
            self.assertNotIn('room_input_profile',final)
            self.assertNotIn('room_input',final['events'][0])

if __name__=='__main__':unittest.main()
