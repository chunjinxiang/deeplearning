"""Notebook video/range presentation. No decoding, inference or calibration."""
from html import escape

from courtvision.backend.contracts import BackendError
from courtvision.backend.video_inputs import validate_video_metadata


def metadata_info(video):
    return validate_video_metadata(*(video.get(k) for k in ('total_frames', 'fps', 'width', 'height')))


def selected_range(video, start, end):
    info = metadata_info(video)
    last = info['total_frames'] - 1
    for name, value in [('Start / Reference Frame', start), ('End Frame (inclusive)', end)]:
        if type(value) is not int or not 0 <= value <= last:
            raise BackendError('invalid_frame_range', f'{name} must be a whole number from 0 to {last:,}.')
    if start > end:
        raise BackendError('invalid_frame_range', 'End Frame must be at or after Start / Reference Frame.')
    return dict(start=start, end=end, selected_frames=end-start+1,
                selected_video_seconds=(end-start+1)/info['fps'], **info)


class FrameRangeControls:
    """One shared start/reference value; loading a source never starts a job.

    Widgets bound indices; selected_range validates again before submission.
    Callbacks are suppressed while switching sources so old calibration is not
    accidentally attached to the newly displayed source.
    """
    def __init__(self, on_reference_change=None, on_range_change=None):
        import ipywidgets as widgets
        self.video = None
        self._updating = False
        self.on_reference_change = on_reference_change
        self.on_range_change = on_range_change
        style = {'description_width': 'initial'}
        self.start = widgets.BoundedIntText(value=0, min=0, max=0, disabled=True,
            description='Start / Reference Frame:', style=style, layout=widgets.Layout(width='360px'))
        self.end = widgets.BoundedIntText(value=0, min=0, max=0, disabled=True,
            description='End Frame (inclusive):', style=style, layout=widgets.Layout(width='360px'))
        self.metadata = widgets.HTML()
        self.summary = widgets.HTML()
        self.progress = widgets.IntProgress(value=0, min=0, max=1, description='Progress:')
        self.status = widgets.HTML('Not started')
        self.start.observe(self._changed, names='value')
        self.end.observe(self._changed, names='value')
        self.set_video(None)

    def set_video(self, video):
        # Fail closed if a caller supplies stale/missing metadata.
        self._updating = True
        try:
            self.video = None
            for control in (self.start, self.end):
                control.disabled = True
                control.min = 0
                control.value = 0
                control.max = 0
            self.metadata.value = 'Open a video to see its filename, frame count, duration and resolution.'
            self.summary.value = 'No video selected. Processing is unavailable.'
            self.progress.max = 1
            self.progress.value = 0
            self.status.value = 'Not started'
            if video is not None:
                info = metadata_info(video)
                self.video = dict(video, **info)
                self.start.max = self.end.max = info['total_frames']-1
                self.end.value = min(150, self.end.max)
                self.start.disabled = self.end.disabled = False
                self.metadata.value = (
                    f'<div style="border:1px solid #888;padding:10px;margin:6px 0">'
                    f'<b>Video: {escape(str(video.get("filename", "Selected video")))}</b><br>'
                    f'<b>Total Video Frames: {info["total_frames"]:,}</b> &nbsp; '
                    f'Available Indices: 0–{self.end.max:,}<br>'
                    f'FPS: {info["fps"]:.3f} &nbsp; '
                    f'Approx. video duration: {info["duration_seconds"]:,.2f} seconds &nbsp; '
                    f'Resolution: {info["width"]:,} × {info["height"]:,}</div>')
                self.refresh()
        finally:
            self._updating = False

    def _changed(self, change):
        if self._updating or self.video is None:
            return
        self._updating = True
        try:
            if change['owner'] is self.start:
                self.end.min = self.start.value
                self.end.value = min(self.start.value+150, self.end.max)
            self.refresh()
            self.progress.value = 0
            self.status.value = 'Selection changed; ready to run after calibration confirmation.'
        finally:
            self._updating = False
        if self.on_range_change:
            self.on_range_change()
        if change['owner'] is self.start and self.on_reference_change:
            self.on_reference_change()

    def refresh(self):
        if self.video is None:
            return
        r = selected_range(self.video, self.start.value, self.end.value)
        self.summary.value = (
            f'<b>Selected Range: Frame {r["start"]:,}–{r["end"]:,} (inclusive)</b><br>'
            f'Frames to Process: <b>{r["selected_frames"]:,}</b> of {r["total_frames"]:,} total video frames<br>'
            f'Selected video duration: approximately {r["selected_video_seconds"]:,.2f} seconds. '
            'Processing time depends on your computer.<br>'
            'Processing starts at the confirmed reference frame. Changing Start requires loading '
            'that reference and confirming its four corners again.'
            + ('<br><b>Large job: more than 600 frames. This may take substantial time and disk space. '
               'Tick the long-run acknowledgment below before running.</b>' if r['selected_frames']>600 else ''))

    def show_progress(self, status):
        if self.video is None or not status.get('requested_range'):
            self.progress.value = 0
            self.status.value = 'Not started'
            return
        r = selected_range(self.video, *status['requested_range'])
        processed = status.get('processed_frames', 0)
        if type(processed) is not int or not 0 <= processed <= r['selected_frames']:
            raise ValueError('Invalid processed-frame count for the selected range.')
        self.progress.max = r['selected_frames']
        self.progress.value = processed
        self.status.value = (
            f'<b>{escape(status["status"].replace("_", " "))}: '
            f'{processed:,} / {r["selected_frames"]:,} selected frames '
            f'({100*processed/r["selected_frames"]:.1f}%)</b><br>'
            f'Selected absolute range: {r["start"]:,}–{r["end"]:,} (inclusive). '
            f'Processed video: approximately {processed/r["fps"]:,.2f} seconds. '
            f'Total video: {r["total_frames"]:,} frames.')
