"""Local encoder detection, verified browser MP4, and explicit desktop fallback."""
from pathlib import Path
import os
import shutil
import subprocess
import cv2


def find_h264_encoder():
    candidates = [shutil.which('ffmpeg')]
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError, OSError):
        pass
    for executable in dict.fromkeys(candidates):
        if not executable or not Path(executable).is_file():continue
        try:
            result=subprocess.run([executable,'-hide_banner','-encoders'],capture_output=True,
                text=True,timeout=10,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode==0 and 'libx264' in result.stdout:return executable
        except (OSError,subprocess.TimeoutExpired):pass
    return None


def inspect_export(path, count, fps, size):
    cap=cv2.VideoCapture(str(path));timestamps=[]
    try:
        fourcc=int(cap.get(cv2.CAP_PROP_FOURCC))
        codec=''.join(chr((fourcc >> 8*i)&255) for i in range(4))
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.01:
            raise ValueError('Video FPS differs from the processed timeline.')
        while True:
            ok,image=cap.read()
            if not ok:break
            if (image.shape[1],image.shape[0])!=tuple(size):raise ValueError('Export resolution changed.')
            timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
        if len(timestamps)!=count:raise ValueError(f'Only {len(timestamps)} of {count} export frames decode.')
        if any(abs(t-i/fps)>.003 for i,t in enumerate(timestamps)):
            raise ValueError('Export timestamps do not match the constant-FPS frame grid.')
        return dict(decoded_frames=len(timestamps),fps=fps,width=size[0],height=size[1],
            codec=codec,first_timestamp=timestamps[0],last_timestamp=timestamps[-1],
            timestamp_grid_verified=True,audio=False)
    finally:cap.release()


def prepare_playback(original, count, fps, size):
    """Always preserve original mp4v; failure to transcode is a usable fallback."""
    original=Path(original)
    info=dict(original=str(original.resolve()),original_validation=inspect_export(original,count,fps,size),
              browser_compatible=False,video=str(original.resolve()),reason=None)
    encoder=find_h264_encoder()
    if encoder is None:
        info['reason']='No local libx264 encoder. Use Open in external player or the contact sheet.'
        return info
    target=original.with_name(original.stem+'_h264.mp4')
    log=original.with_suffix('.encoding.log')
    try:
        with log.open('x',encoding='utf-8') as stream:
            result=subprocess.run([encoder,'-n','-hide_banner','-loglevel','error','-i',str(original),
                '-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(target)],stdout=stream,stderr=stream,
                timeout=300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:raise RuntimeError('H.264 encoder failed; see '+str(log))
        verified=inspect_export(target,count,fps,size)
        if verified['codec'].lower() not in {'avc1','h264'}:raise ValueError('Output is not H.264.')
        info.update(video=str(target.resolve()),browser_compatible=True,validation=verified,
            encoder=encoder,webview_playback_verified=False)
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
        info['reason']=str(exc)+' Original export preserved; open externally.'
    return info


def open_external(path):
    """Invoke only from an explicit user action; no shell interpolation."""
    path=Path(path).resolve()
    if not path.is_file() or path.suffix.lower()!='.mp4':raise ValueError('Choose an exported MP4.')
    if os.name=='nt':os.startfile(str(path))
    else:subprocess.Popen(['open' if __import__('sys').platform=='darwin' else 'xdg-open',str(path)])
