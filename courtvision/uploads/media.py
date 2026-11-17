"""Decode original frames by PTS; an independently verified VFR playback copy.

No frame-number / average-FPS timestamp approximation is used. The source is
never modified. Display rotation is applied identically to inference and preview.
"""
from fractions import Fraction
import math
import numpy as np
from .storage import write, sha


def frames(path):
    import av
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError('No video stream. Choose a playable MP4 or MOV.')
        stream = container.streams.video[0]
        origin = previous = None
        shape = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('Video has missing presentation timestamps; export a timestamped MP4.')
            stamp = frame.pts * frame.time_base
            if origin is None:
                origin = stamp
            seconds = float(stamp - origin)
            if not math.isfinite(seconds) or (previous is not None and seconds <= previous):
                raise ValueError('Video timestamps repeat or go backwards; export a repaired MP4.')
            previous = seconds
            image = frame.to_ndarray(format='bgr24')
            rotation = float(frame.rotation)
            if abs(rotation / 90 - round(rotation / 90)) > .001:
                raise ValueError('Unsupported video rotation. Export with upright pixels first.')
            image = np.ascontiguousarray(np.rot90(image, round(rotation / 90)))
            if shape is not None and image.shape != shape:
                raise ValueError('Video dimensions change mid-recording. Export a fixed-size MP4.')
            shape = image.shape
            yield dict(index=index, seconds=seconds, pts=frame.pts,
                       time_base=str(frame.time_base), origin=str(origin), rotation=rotation,
                       duration=float(frame.duration * frame.time_base) if frame.duration else None,
                       image=image)


def prepare(source, folder, progress=lambda **kw: None, check=lambda: None):
    import av
    import cv2
    target = folder / 'playback.mp4'
    stamps, timeline = [], []
    output = av.open(str(target), 'w', options={'movflags': '+faststart'})
    stream = None
    try:
        for row in frames(source):
            check()
            image = row.pop('image')
            if stream is None:
                height, width = image.shape[:2]
                stream = output.add_stream('libx264', rate=30)
                stream.width, stream.height = width + width % 2, height + height % 2
                stream.pix_fmt = 'yuv420p'
                stream.time_base = stream.codec_context.time_base = Fraction(1, 1000000)
                stream.options = {'crf': '20', 'preset': 'fast', 'bf': '0'}
                cv2.imwrite(str(folder / 'poster.jpg'), image)
            # Pad only the browser copy for yuv420p; native coordinates are retained.
            image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
            frame = av.VideoFrame.from_ndarray(image, format='bgr24')
            frame.pts = round(row['seconds'] * 1000000)
            frame.time_base = Fraction(1, 1000000)
            for packet in stream.encode(frame):
                output.mux(packet)
            stamps.append(row['seconds'])
            timeline.append(row)
            if len(stamps) % 30 == 0:
                progress(stage='Preparing timestamped preview', frames=len(stamps), seconds=stamps[-1])
        if stream is None:
            raise ValueError('The video contains no decodable frames.')
        for packet in stream.encode():
            output.mux(packet)
    finally:
        output.close()
    check()
    # Independently decode playback: seeking/overlay must share the source clock.
    playback_times = [r['seconds'] for r in frames(target)]
    if len(playback_times) != len(stamps) or not np.allclose(playback_times, stamps, atol=.0001, rtol=0):
        raise ValueError('Playback timestamps differ from the source. Preview was not accepted.')
    write(folder / 'timeline.json', timeline)
    delta = np.diff(stamps)
    info = dict(width=width, height=height, frame_count=len(stamps),
                duration=stamps[-1] + (timeline[-1]['duration'] or (float(np.median(delta)) if len(delta) else 1 / 30)),
                fps=float(1 / np.median(delta)) if len(delta) else 30,
                variable_frame_rate=bool(len(delta) and np.ptp(delta) > .001),
                source_time_origin=timeline[0]['origin'], rotation=timeline[0]['rotation'],
                timestamp_basis='decoded PTS minus first decoded PTS',
                playback_sha256=sha(target), timeline_sha256=sha(folder / 'timeline.json'),
                playback_audio=False)
    return info


def frame_at(source, seconds):
    """Exact setup frame, decoded from original (also supplies its stable index)."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Choose a nonnegative setup time.')
    last = None
    for row in frames(source):
        last = row
        if row['seconds'] >= seconds:
            return row
    if last is None:
        raise ValueError('No setup frame is available.')
    return last
