"""Make one browser-compatible video; no detection or model training."""
import json
import subprocess
import cv2
import imageio_ffmpeg
from .data import SOURCE, MEDIA_DIR, digest, load_review, verified_media


def main():
    data = load_review()
    cached = verified_media(data)
    if cached:
        print(f'Existing verified video reused: {cached}')
        return
    if digest(SOURCE) != data['source_sha256']:
        raise ValueError('Source differs from the video used for these predictions.')
    folder = MEDIA_DIR / data['source_sha256'][:12]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'review.mp4'
    if target.exists():
        raise FileExistsError('An incomplete cache exists. Inspect it before retrying.')
    temporary = folder / 'review.partial.mp4'
    print('Preparing 720p browser playback; no model inference.', flush=True)
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
        '-i', str(SOURCE), '-map', '0:v:0', '-vf', 'scale=1280:-2', '-an',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(temporary),
    ], check=True)
    capture = cv2.VideoCapture(str(temporary))
    try:
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, _ = capture.read()
        capture.set(cv2.CAP_PROP_POS_FRAMES, frames - 1)
        last_ok, _ = capture.read()
        duration = frames / fps if fps > 0 else 0
        source_cap = cv2.VideoCapture(str(SOURCE))
        try:
            source_duration = source_cap.get(cv2.CAP_PROP_FRAME_COUNT) / source_cap.get(cv2.CAP_PROP_FPS)
        finally:
            source_cap.release()
        if (not ok or not last_ok or abs(duration - source_duration) > 0.2
                or duration < max(r['playback']['decision_seconds'] for r in data['records'])):
            raise ValueError('Playback copy failed its decode/timeline check.')
    finally:
        capture.release()
    temporary.replace(target)
    info = {'source_sha256': data['source_sha256'], 'video_sha256': digest(target),
            'frames': frames, 'fps': fps, 'duration_seconds': duration,
            'purpose': 'Silent 720p H264 playback; no predictions modified.'}
    (folder / 'manifest.json').write_text(json.dumps(info, indent=2) + '\n')
    print(f'Playback ready: {target}\nValidated first/last frames and timeline ({duration:.2f} seconds).')


if __name__ == '__main__':
    main()
