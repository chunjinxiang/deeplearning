"""Shared project paths. Notebook algorithms stay visible in the notebooks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
VIDEO_DIR = DATA_DIR / "videos"
ANNOTATION_DIR = DATA_DIR / "annotations"
FIXED_CAMERA_DIR = DATA_DIR / "fixed_camera"
OUTPUT_DIR = ROOT / "outputs"
PIPELINE_OUTPUT_DIR = OUTPUT_DIR / "pipeline"
FEATURE_OUTPUT_DIR = OUTPUT_DIR / "features"
MODEL_RESULT_DIR = OUTPUT_DIR / "model_results"
EDA_OUTPUT_DIR = OUTPUT_DIR / "eda"
ARCHIVE_DIR = ROOT / "archive"
CACHE_DIR = ROOT / ".cache"

YOLO_MODEL_PATH = MODELS_DIR / "basketball_yolo_best.pt"
YOLO_MODEL_INFO_PATH = MODELS_DIR / "basketball_yolo_model_info.json"
GENERIC_YOLO_PATH = MODELS_DIR / "yolo11n.pt"
ORIGINAL_YOLO_PATH = ROOT / "best.pt"  # Preserve the user's original checkpoint.
DEMO_VIDEO_PATH = VIDEO_DIR / "demo.mp4"
DATASET_ZIP_PATH = DATA_DIR / "basketball_dataset.zip"
YOLO_DATA_DIR = DATA_DIR / "basketball"
YOLO_DATA_YAML = YOLO_DATA_DIR / "data.yaml"
DETECTOR_RESULTS_DIR = MODEL_RESULT_DIR / "detector"
DETECTOR_METRICS_PATH = DETECTOR_RESULTS_DIR / "evaluation.json"
YOLO_TRAIN_DIR = MODEL_RESULT_DIR / "yolo_training"

DETECTIONS_PATH = PIPELINE_OUTPUT_DIR / "detections.csv"
OBSERVATIONS_PATH = PIPELINE_OUTPUT_DIR / "observations.json"
SHOTS_JSON_PATH = PIPELINE_OUTPUT_DIR / "shots.json"
SHOTS_CSV_PATH = PIPELINE_OUTPUT_DIR / "shots.csv"
PIPELINE_METADATA_PATH = PIPELINE_OUTPUT_DIR / "metadata.json"
TRAJECTORY_IMAGE_PATH = PIPELINE_OUTPUT_DIR / "trajectory_example.png"
TRAJECTORY_VIDEO_PATH = PIPELINE_OUTPUT_DIR / "courtvision_demo.mp4"
GROUND_TRUTH_PATH = ANNOTATION_DIR / "shot_ground_truth.csv"
SESSIONS_PATH = FIXED_CAMERA_DIR / "sessions.csv"
LABELLED_SHOTS_PATH = FIXED_CAMERA_DIR / "shots.csv"
FRAMES_PATH = FIXED_CAMERA_DIR / "frames.csv"

for directory in (MODELS_DIR, VIDEO_DIR, ANNOTATION_DIR, FIXED_CAMERA_DIR,
                  PIPELINE_OUTPUT_DIR, FEATURE_OUTPUT_DIR, MODEL_RESULT_DIR,
                  DETECTOR_RESULTS_DIR, EDA_OUTPUT_DIR, CACHE_DIR):
    directory.mkdir(parents=True, exist_ok=True)
