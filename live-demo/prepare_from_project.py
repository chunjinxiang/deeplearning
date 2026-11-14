"""Copy the existing local model bundle into this demo. Run on the project machine."""
from pathlib import Path
import argparse
import json
import shutil

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=here.parent)
root = parser.parse_args().root
assets = here / "assets"
gru = root / "outputs/gru_combined_reflected_long_v1"
manifest = json.loads((gru/"frozen_manifest.json").read_text())
def copy(source, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,dest)
for name in ["frozen_manifest.json","sampling.py"]+[c["path"] for c in manifest["checkpoints"]]:
    copy(gru/name,assets/"combined"/name)
copy(root/"outputs/detector_adaptation_audit_v1/best_custom_v2.pt",assets/"best_custom_v2.pt")
copy(root/"app/shooting/practice_camera_a.json",assets/"practice_camera_a.json")
for name in ["__init__","core","trajectory_classifier","pipeline","practice_candidate","scoring","retry","hoop_recovery","live_recovery"]:
    copy(root/"courtvision"/f"{name}.py",assets/"courtvision"/f"{name}.py")
# The sample is optional for camera use; encode a small silent copy for the Mac handoff.
sample = root/"outputs/shooting_workflow_smoke_v1/input_first_20s.mp4"
if sample.is_file():
    import subprocess
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y","-i",str(sample),
                    "-t","20","-vf","scale=1280:720","-an","-c:v","libx264","-preset","fast","-crf","19",
                    "-pix_fmt","yuv420p","-movflags","+faststart",str(assets/"sample.mp4")],check=True)
print("Ready:",assets)
