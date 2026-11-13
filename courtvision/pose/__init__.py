"""Reusable pose/form code: loaders, projection, faults and models."""
import os

# Ultralytics installs missing packages on its own by default (it added onnx when an ONNX model was first loaded). Every environment here is
# pinned (requirements-pose.lock.txt, requirements-export.txt), so nothing may install itself: a missing package is an error instead.
# Set before Ultralytics is imported, which reads it once; an explicit YOLO_AUTOINSTALL in the shell still wins.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
