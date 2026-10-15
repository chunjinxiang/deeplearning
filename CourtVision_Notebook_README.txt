CourtVision notebooks — reorganised from deeplearning.ipynb

1) CourtVision_Cleaned_Local.ipynb
   Open in VS Code using .venv; keep at the deeplearning project root alongside courtvision/, configs/,
   best.pt, best_custom.pt, data/ and outputs/. Place your videos in videos/ (or video/).
   By default it DOES NOT retrain YOLO or rerun full-video inference.
   Full-video predictions are read from outputs/custom_yolo_full_video/<video_stem>/shots.csv.
   Manual annotations are read from data/fixed_camera/shot_ground_truth.csv.

2) CourtVision_YOLO_Training_Colab.ipynb
   Open in Google Colab with a T4 GPU; upload best.pt and courtvision_grouped_train_val.zip.
   Saves the fine-tuned model and runs the YOLO comparison. Training is separate from local inference.

3) CourtVision_Development_Diagnostics.ipynb (optional archive)
   Stores synthetic MLP/CNN smoke tests and development diagnostics removed from the main notebook.
   Run sections individually. The synthetic 100% accuracy is NOT a real-shot evaluation.

Your original notebook is not modified. Recorded evaluation is development-footage only:
37 manually labelled shots; 32 correct outcomes, 4 incorrect, 1 unknown (86.49% including unknown).
