from pathlib import Path
import subprocess
import cv2
import imageio_ffmpeg

root=Path(r'C:\Users\zisty\Documents\JX\deeplearning')
source=root/'videos/practice_session_02_camera_a_test_375_555_cfr30.mp4'
target=root/'outputs/shooting_workflow_smoke_v1/input_first_20s.mp4'
target.parent.mkdir(parents=True,exist_ok=True)
if not target.exists():
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-i',str(source),
                    '-t','20','-an','-c:v','libx264','-preset','veryfast','-crf','18',
                    '-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',str(target)],check=True)
cap=cv2.VideoCapture(str(target))
count=0
while True:
    ok,frame=cap.read()
    if not ok:break
    count+=1
cap.release()
assert count==600,count
print('Validated 20-second integration clip: 600 frames. Source is previously evaluated footage.')
