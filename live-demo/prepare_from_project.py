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
for name in ["__init__","core","trajectory_classifier","pipeline","practice_candidate","scoring","retry","hoop_recovery","live_recovery","trajectory_cnn"]:
    copy(root/"courtvision"/f"{name}.py",assets/"courtvision"/f"{name}.py")

# Package the already-trained trajectory CNN; no fitting or checkpoint conversion.
import hashlib
cnn = root / "outputs/trajectory_architecture_comparison_v1"
cnn_source = json.loads((cnn / "result_manifest.json").read_text())
checkpoints = []
for seed in [17, 29, 43]:
    name = f"1d_cnn_seed_{seed}.pt"
    expected = cnn_source["checkpoint_hashes"][name]
    assert hashlib.sha256((cnn/name).read_bytes()).hexdigest() == expected, name
    copy(cnn/name, assets/"cnn"/name)
    checkpoints.append(dict(seed=seed, path=name, sha256=expected))
cnn_manifest = dict(architecture="trajectory_1d_cnn", input_shape=[32,6],
    label_order=["missed","made"], checkpoints=checkpoints,
    training_hash=cnn_source["training_hash"], plan=cnn_source["plan"],
    source_manifest_sha256=hashlib.sha256((cnn/"result_manifest.json").read_bytes()).hexdigest(),
    sampler_sha256=manifest["sampler_sha256"], seconds_before=manifest["seconds_before"],
    seconds_after=manifest["seconds_after"])
(assets/"cnn/frozen_manifest.json").write_text(json.dumps(cnn_manifest,indent=2)+"\n",encoding="utf-8")

# The sample is optional for camera use; encode a small silent copy for the Mac handoff.
sample = root/"outputs/shooting_workflow_smoke_v1/input_first_20s.mp4"
if sample.is_file():
    import subprocess
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y","-i",str(sample),
                    "-t","20","-vf","scale=1280:720","-an","-c:v","libx264","-preset","fast","-crf","19",
                    "-pix_fmt","yuv420p","-movflags","+faststart",str(assets/"sample.mp4")],check=True)
print("Ready:",assets)
