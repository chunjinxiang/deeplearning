# Shooting notebook milestone notes before the November 14 cleanup

These are historical snapshots, not current status. The original notebooks and outputs also remain in Git history at `b393e04d31e1ee1201555d82f9471e9e33a10b61`. The active notebooks retain all experiment cells and plots; their introductions and final summaries now describe the later GRU work.


## shot_01_data_and_eda: former final summary

## Findings and next step
- Own-shot labels and public dataset curation are documented; detector boxes and shot-outcome labels serve different tasks.
- The existing practice cache has 132 attempts; 109 train and 23 development validation. Both recordings come from the same visit.
- The 31 public attempts are a separate candidate addition. Their feature extraction is not classifier training or evidence of accuracy.
- The 17 assisted TrackID3x3 labels now have reviewed SAM trajectories and a separate training-only admission record. The original annotation snapshot is preserved; see the public-trajectory audit above.
- Continue in [shot_02_modelling](shot_02_modelling.ipynb) for baseline, learned models and tuning. Keep new source groups together when assigning splits.

**Your Q&A notes:** explain one annotation ambiguity, why 32 frames are not 32 independent examples, and the limitations of fixed camera crops. Rewrite these evidence notes in your own words after running the notebook.

- Public-data GRU comparison completed: balanced accuracy 65.18% → 69.20%, correct count unchanged at 17/23. Development evidence only; no deployment promotion.

- Separate Drone collection evaluation completed: both frozen GRU averages score 13/20, 65.48% balanced accuracy. No external improvement; see the new results and input-window visuals above.

- Bulk trajectory preparation now has 300 training-only candidates across 30 Basketball-51 game groups. Detector audit completed; prompts/tracks still require review before admission.

- User-downloaded TrackID3x3 Outdoor batch is now prepared: 12 verified recordings, 75.645 new minutes, 156 gap-free review blocks. Shot annotation is next; Basketball-51 fallback is paused.

- TrackID batch annotation v3 covers all 12 recordings: 400 provisional assistant labels (161 made, 239 missed), full-scene review clips and visual evidence. Earlier 50 rows preserved; uncertain actions excluded. Next: combined trajectory extraction and quality review before retraining; no new batch samples admitted yet.

- Full Outdoor batch: 400 reviewed ball prompts prepared; frozen SAM extraction uses 50,836 annotated frames. Inspect the live progress and trajectory figures above. Dense-track QA and training admission remain pending.


## shot_02_modelling: former final summary

## Findings and next step
- We have actually trained MLP and temporal CNN outcome heads; the MLP is the stronger own-practice development candidate.
- The weaker CNN variants remain documented with curves and confusion matrices; more layers did not establish a better model.
- New public features are separate candidates. Do not retune against the completed 21-shot test or present same-visit validation as cross-camera generalization.
- Continue in [shot_03_evaluation](shot_03_evaluation.ipynb). Integration into automatic shot detection and the app remains unfinished.

**Your Q&A notes:** explain the frozen encoder, trainable layers, loss, early stopping, the majority-class failure and why the CNN was not promoted.

- Public-data GRU comparison completed: balanced accuracy 65.18% → 69.20%, correct count unchanged at 17/23. Development evidence only; no deployment promotion.


## Former modelling fusion placeholder

## 5. Fusion model — planned, not implemented
**Why consider it:** combine complementary learned evidence if a measured baseline limitation justifies it.
The fusion inputs and architecture have not been agreed or tested. A possible future comparison is visual features plus tracked motion, but that must be evaluated against the same eligible attempts and include missing-track handling. It must not secretly substitute geometric rules for the requested learned outcome classifier.
**Required before implementation:** specify input tensors, source grouping, baseline comparison, training loss, validation selection and an untouched evaluation set. No fusion result or trained weights currently exist.



## shot_03_evaluation: former final summary

## Findings and next step
- The public CNN test is above 70% balanced accuracy, but the practice-adapted MLP has weak made recall on the same-visit test. These are different models, datasets and claims.
- Current evaluation assumes known attempt windows. Full-video attempt detection, tracking coverage and end-to-end accuracy still require separate evaluation.
- Grad-CAM, calibration, cross-camera evaluation and a working model-selection demo remain planned.
- Return to development data in notebook 01/02 for the next justified change. Preserve the frozen test record. Use `app/` for later deployment with shared models, not a duplicate notebook-only implementation.

**Your Q&A notes:** explain why 71.43% accuracy is not sufficient here, the difference between validation and test, and what remains untested.

- Public-data GRU comparison completed: balanced accuracy 65.18% → 69.20%, correct count unchanged at 17/23. Development evidence only; no deployment promotion.

- Separate Drone collection evaluation completed: both frozen GRU averages score 13/20, 65.48% balanced accuracy. No external improvement; see the new results and input-window visuals above.

**Latest milestone:** the frozen 525-attempt GRU scores 19/21 on the own repeat
clip and 17/20 on the public Drone repeat check, with 84.56% and 79.76% balanced
accuracy respectively. Preserve the prior 126-attempt model too: it scores
20/21 on the own repeat clip. These are known-attempt repeat evaluations, not
automatic full-video or fresh independent-test results. No model was replaced.

**Automatic-window milestone:** the cached full-video proposal detector matches
all 21 own-repeat attempts with zero extra proposals under the existing matcher.
Frozen learned scoring gets 19/21 (prior GRU) and 18/21 (expanded GRU), versus
13/21 for the legacy geometric pipeline. This remains offline same-visit
development evaluation; camera-specific proposal rules are still present.

**Review-demo milestone:** a validated three-minute video compares both frozen
GRUs on automatic shot windows. The notebook and shooting review tool use a
shared scorer that reproduces 170 saved predictions. This is offline cached
review; a new-video pipeline and complete runtime benchmark remain outstanding.

**Current integration milestone:** the complete offline shooting workflow now
accepts a compatible video and produces automatic proposals, SAM trajectories,
frozen learned outcomes and an annotated review video. The 20-second check
takes about 40 seconds. Previous new-upload wiring is now complete for the
explicit practice-camera preset; other cameras and real-time deployment remain unverified.


## Former evaluation extension status

## 5. Grad-CAM — planned
Not implemented. The current classifier consumes cached ResNet features; those arrays alone cannot produce a spatial Grad-CAM heatmap. A valid implementation must reconnect the image encoder and selected head, retain spatial activations and differentiate the selected class logit with the exact checkpoint, crop and normalization. It needs a new image forward/backward pass, not retraining.
Inspect successes and failures; do not treat a heatmap as proof that the model understands the ball. No fabricated heatmaps are shown.

## 6. Calibration — planned
Not implemented. Existing prediction tables contain classes, not the complete probability records required for calibration analysis. Save logits/probabilities under a frozen protocol, evaluate reliability, Brier score and ECE, and fit any temperature using validation data only. Never fit a calibrator to the test labels. A reliability plot is appropriate once those records exist.

## 7. Cross-camera / new-session test — not available yet
The two own recordings are from one visit and the same angle. The public indoor court overlaps with prior development footage. The two new public videos are unassigned candidates, not automatically an independent test.
Define a source/session/camera grouping before any new training; reserve a genuinely untouched group if feasible. More images from one clip do not create independent evidence.

