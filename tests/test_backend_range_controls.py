"""Range UX and metadata admission; generated media and simulated containers only."""
import unittest
from unittest.mock import Mock, patch
import cv2
from tools.backend_range_controls import FrameRangeControls, selected_range
from courtvision.backend.contracts import BackendError
from courtvision.backend import video_inputs as inputs
from tests import test_backend_video_inputs as fixtures
from tests import test_backend_walkthrough as walkthrough_fixtures


def video(frames=17916, fps=30.):
    return dict(filename='my_game.mp4', total_frames=frames, fps=fps, width=1920, height=1080)


class RangeTests(unittest.TestCase):
    def test_short_and_one_frame_sources_clamp_initial_end(self):
        controls=FrameRangeControls()
        for n in [1,4,150,151]:
            controls.set_video(video(n))
            self.assertEqual((controls.start.value,controls.end.value,controls.end.max),(0,n-1,n-1))
            self.assertEqual(selected_range(controls.video,0,controls.end.value)['selected_frames'],n)

    def test_large_source_opens_with_151_frames_and_prominent_metadata(self):
        controls=FrameRangeControls()
        controls.set_video(video(500000))
        self.assertEqual((controls.start.value,controls.end.value,controls.end.max),(0,150,499999))
        for text in ['my_game.mp4','500,000','499,999','30.000','1,920','1,080','16,666.67']:
            self.assertIn(text,controls.metadata.value)
        self.assertIn('151',controls.summary.value)
        self.assertIn('5.03 seconds',controls.summary.value)
        self.assertEqual(controls.progress.value,0)

    def test_invalid_indices_are_rejected_with_clear_range_messages(self):
        for start,end in [(-1,5),(0,-1),(10,10),(0,10),(7,6),(True,1),(0,None),(0,1.5)]:
            with self.subTest(start=start,end=end),self.assertRaisesRegex(BackendError,'Frame'):
                selected_range(video(10),start,end)
        self.assertEqual(selected_range(video(10),9,9)['selected_frames'],1)

    def test_reference_change_resets_default_and_invalidation_callback(self):
        changed=Mock();selection=Mock();controls=FrameRangeControls(changed,selection)
        controls.set_video(video(1000));changed.assert_not_called();selection.assert_not_called()
        controls.start.value=800
        self.assertEqual((controls.end.min,controls.end.value),(800,950))
        changed.assert_called_once();selection.assert_called_once()
        controls.end.value=999
        self.assertEqual(changed.call_count,1)
        self.assertIn('200',controls.summary.value)
        controls.start.value=995
        self.assertEqual(controls.end.value,999)
        self.assertIn('5</b>',controls.summary.value)

    def test_switching_lengths_and_clear_resets_bounds_selection_progress(self):
        controls=FrameRangeControls();controls.set_video(video(500000))
        controls.start.value=499900;controls.end.value=499999
        controls.show_progress(dict(status='completed',requested_range=[499900,499999],processed_frames=100))
        controls.set_video(video(8))
        self.assertEqual((controls.start.min,controls.start.max,controls.start.value),(0,7,0))
        self.assertEqual((controls.end.min,controls.end.max,controls.end.value),(0,7,7))
        self.assertEqual(controls.progress.value,0)
        controls.set_video(video(20000));self.assertEqual(controls.end.value,150)
        controls.set_video(None)
        self.assertTrue(controls.start.disabled and controls.end.disabled)
        self.assertIsNone(controls.video)

    def test_missing_unreliable_metadata_disables_range_instead_of_guessing(self):
        controls=FrameRangeControls()
        for key,value in [('total_frames',None),('total_frames',0),('total_frames',3.5),
                ('total_frames',float('nan')),('fps',0),('fps',float('inf')),('width',0)]:
            controls.set_video(video())
            with self.subTest(key=key,value=value),self.assertRaisesRegex(BackendError,'metadata'):
                controls.set_video(dict(video(),**{key:value}))
            self.assertTrue(controls.start.disabled and controls.end.disabled)
            self.assertIsNone(controls.video)

    def test_large_job_warning_threshold_and_progress_use_selected_length(self):
        controls=FrameRangeControls();controls.set_video(video())
        controls.end.value=599;self.assertNotIn('Large job',controls.summary.value)
        controls.end.value=600;self.assertIn('Large job',controls.summary.value)
        controls.start.value=100;controls.end.value=400
        controls.show_progress(dict(status='processing',requested_range=[100,400],processed_frames=150))
        self.assertEqual((controls.progress.value,controls.progress.max),(150,301))
        for text in ['150 / 301','49.8%','100–400','5.00 seconds','17,916']:
            self.assertIn(text,controls.status.value)


class MetadataAdmissionTests(unittest.TestCase):
    # Reuse only fixture setup/cleanup; do not duplicate its test methods.
    setUp=fixtures.AdmissionTests.setUp
    tearDown=fixtures.AdmissionTests.tearDown
    assertCode=fixtures.AdmissionTests.assertCode

    def container(self, **changes):
        values={cv2.CAP_PROP_FRAME_WIDTH:320.,cv2.CAP_PROP_FRAME_HEIGHT:240.,
                cv2.CAP_PROP_FPS:25.,cv2.CAP_PROP_FRAME_COUNT:4.}
        for name,value in changes.items():values[getattr(cv2,name)]=value
        decoder=Mock();decoder.isOpened.return_value=True
        decoder.get.side_effect=values.get
        decoder.read.return_value=(True,self.frame)
        return decoder

    def test_bad_container_counts_and_fps_fail_before_first_decode(self):
        for key,value in [('CAP_PROP_FRAME_COUNT',0),('CAP_PROP_FRAME_COUNT',float('nan')),
                ('CAP_PROP_FRAME_COUNT',4.25),('CAP_PROP_FPS',0),('CAP_PROP_FPS',float('inf'))]:
            decoder=self.container(**{key:value})
            with self.subTest(key=key,value=value),patch.object(inputs.cv2,'VideoCapture',return_value=decoder):
                self.assertCode('invalid_video_metadata',self.service.create_session,self.path)
                decoder.read.assert_not_called()

    def test_large_indexed_container_reads_one_frame_and_does_not_scan_or_process(self):
        decoder=self.container(CAP_PROP_FRAME_COUNT=500000.)
        with patch.object(inputs.cv2,'VideoCapture',return_value=decoder):
            s=self.service.create_session(self.path)
        self.assertEqual(s['video']['total_frames'],500000)
        self.assertEqual(s['video']['duration_seconds'],20000)
        self.assertTrue(s['video']['duration_is_estimate'])
        self.assertEqual(s['processing']['status'],'not_started')
        decoder.read.assert_called_once();decoder.grab.assert_not_called()


class RangeSubmissionTests(unittest.TestCase):
    setUp=walkthrough_fixtures.StateTests.setUp
    tearDown=walkthrough_fixtures.StateTests.tearDown

    def test_submission_rechecks_bounds_and_long_ack_before_starting_job(self):
        self.run.reference(0)
        self.run.set_draft(walkthrough_fixtures.POINTS,walkthrough_fixtures.ORIENTATION)
        self.run.preview();self.run.confirm(orientation_confirmed=True)
        # Simulate a long video's admitted metadata; never process 1000 fixture frames.
        self.run.session['video']['total_frames']=1000
        with patch.object(self.run.service,'process_video') as start:
            for end in [-1,1000,None]:
                with self.subTest(end=end),self.assertRaises(BackendError):self.run.process(end)
            start.assert_not_called()
            self.run.process(599)
            start.assert_called_once_with(self.run.sid,end_frame=599,background=True)
            start.reset_mock()
            with self.assertRaisesRegex(ValueError,'601'):self.run.process(600)
            start.assert_not_called()
            self.run.process(600,allow_long=True)
            start.assert_called_once_with(self.run.sid,end_frame=600,background=True)


if __name__=='__main__':unittest.main()
