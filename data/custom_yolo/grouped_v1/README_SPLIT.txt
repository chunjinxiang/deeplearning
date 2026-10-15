CourtVision provisional shot-grouped train/validation dataset

Source: Basketball Player Ball and Hoop.yolov11.zip (185 annotated frames from 37 shots; 2 videos).

Split (seed=42): 29 shot groups for training (145 frames), 8 shot groups for validation (40 frames). Six made-shot groups and two missed-shot groups are reserved for validation.

No independent test split is included. You MUST collect holdout data from new, independent recording sessions for final evaluation. Splitting by shot avoids consecutive frames from the same shot being shared between train and validation, but both videos still appear in both splits; backgrounds/camera viewpoints remain shared. This is a provisional development validation set and must not be presented as evidence of out-of-session generalisation.

YOLO classes: 0=ball, 1=hoop, 2=player

Use the included data.yaml and do not overwrite the original model weights.
