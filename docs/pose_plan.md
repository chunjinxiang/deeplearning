# Pose / form plan (pose owner: chunjinxiang)

Read this file before every pose task. It is the source of truth for the pose part of
CourtVision (AAI3001). The shooting part belongs to a teammate; do not edit shooting files.

## Goal

A **personalised motion assessment model**. From 5-10 reference shots it learns a player's
own form. For every new shot it outputs:
- a 0-100 consistency score against the player's own reference;
- per-phase scores (load / set / release / follow-through);
- which joint and phase deviated (feedback such as "elbow further out than usual at release");
- who is shooting.

Basketball is the main application. Rehabilitation exercise data is used only as
**scalability evidence**: the same model on a different domain. No medical claims.

## Status (2 Nov)

- `pose_01` (data, EDA, preprocessing, fault injection) is done.
- `pose_02` baselines are done; the best is B2 (PCA + Mahalanobis): mean AUC 0.830 fixed camera,
  0.765 random cameras.
- v1 (temporal CNN, multi-view NT-Xent) failed: it ignores the arms (AUC 0.50 on elbow flare,
  guide-hand push and short follow-through) and is well below B2. Objective fixes (task 8) raised
  the CNN to 0.636 fixed but not on random cameras.
- Task 9: v2 (spatio-temporal transformer, masked motion modelling) with dense per-token
  Mahalanobis scoring reached 0.724 fixed / 0.586 random, 0 of 5 players better than B2. On the
  fixed camera this equals B5, the same dense scoring on raw coordinates (0.723), so the learned
  features add almost nothing. The deviation map localises above chance on the fixed camera
  (top token on an affected joint 72% vs 37% chance) but not on random cameras.
- Task 10: the comparator, trained on 4 synthetic fault types and tested on the held-out 5th
  (leave-one-fault-type-out x leave-one-player-out), scored 0.613 fixed / 0.533 random mean AUC
  over the held-out faults, 0 of 5 players better than B2 (0.809 / 0.744 on the same query sets).
  It learns the fault types it is trained on but does not generalise to unseen ones.

**Decision (task 10): pose modelling is frozen.** B2 (PCA + Mahalanobis) is the scoring model and
B5-kNN (dense per-token kNN on raw 2D coordinates) is the localiser for the deviation map. The deep
models (v1, CNN variants, v2, comparator) stay in `pose_02` as weaker attempts with their results.

**Reopened for two cheap checks (task 10b).** Before the freeze is final, two checks choose between
"stay 2D with more data", "3D lifting", both, or the task 10 freeze:
- Data scaling: learning curves of v2 and B2 with 1, 2 or 3 training players and half vs all trials.
- 3D oracle: B2 and B5-kNN on the true SPL 3D sequences (canonical frame), leave-one-fault-type-out
  on the same queries as task 10, with added 3D noise of 0.02-0.15 torso lengths.

| Result | Decision |
|---|---|
| Curve rising + 3D gain small | Stay 2D, add data for pre-training |
| Curve flat + 3D gain >= 0.05 over B2-2D random (0.744) and still above 0.744 at 0.05 noise | Build the 3D lifter |
| Both | 3D lifter trained on more data |
| Neither | Keep the task 10 freeze |

Task 10b Part A results (`pose_02` section 6):
- Data scaling: v2 is flat (0.719-0.722 fixed, 0.583-0.586 random from 1 player to all 3); B2
  rises only slightly at full data (+0.014 fixed, +0.010 random).
- 3D oracle (leave-one-fault-type-out): B2-3D 0.882 without noise, but 0.794 / 0.709 / 0.632 / 0.589
  with i.i.d. noise of 0.02 / 0.05 / 0.10 / 0.15 torso lengths; B5-kNN-3D 0.821, 0.748 at 0.05.
- Read strictly, the table gives "neither". Because real lifting errors are smooth over time and
  consistent per player (and may cancel against the player's references, which go through the
  same lifter), **one time-boxed lifter test** (about 4 h) measures the real effect.

ADOPT rule for the lifter test: lifting joins the final system if B2-lifted or B5-kNN-lifted beats
B2-2D on random cameras for at least 4 of 5 players, and is not more than 0.02 below B2-2D on the
fixed camera. **If the rule fails, the task 10 freeze becomes final.**

Task 10b Part B result (`pose_02` section 6.1): a minimal lifter (v2 encoder + per-token 3D head,
SPL only) reached MPJPE 0.127 torso lengths (6.5 cm; PA-MPJPE 4.4 cm) under random cameras. Its
errors are smooth (lag-1 autocorrelation 0.99) and mostly constant per player (82% of the error
energy), unlike i.i.d. noise, but downstream it lost: B2-lifted 0.728 fixed / 0.657 random and
B5-kNN-lifted 0.630 / 0.578, below B2-2D for 5 of 5 players on both cameras. The ADOPT rule fails.

**Final decision (task 10b): the task 10 freeze is final.** B2 (2D, PCA + Mahalanobis) gives the
score and B5-kNN (2D, dense per-token kNN) gives the deviation map. No 3D lifting in the final system.

**Final pose modelling decision.** B2 scores consistency; B5-kNN gives the deviation map; both work on
2D keypoints. The 3D lifter failed because it shrinks the faults it should reveal: the lifted change
between a faulted and a clean shot was about 47% of the true 3D change for elbow flare and guide-hand
push (61% short follow-through, 72% timing shift), so lifted scores lost to B2-2D for every player.

## Online test videos (pre-registered 6 Nov, before any of these videos is processed)

Public YouTube free-throw videos of adult shooters, one shooter each, all new people. When this was first written, only the videos'
container headers had been read (length, size, frame rate). No frame had been decoded or viewed, and no pose, score or result existed.

| Short name | Video | Channel | URL |
|---|---|---|---|
| `olsino` | Uncut Free Throw 100 Shots - Shooting Challenge! | Peter Olsino Jr. | https://www.youtube.com/watch?v=hzY3IyfOcQE |
| `babic` | 100 Free Throw Challenge | Joe Babic | https://www.youtube.com/watch?v=C8Z1lVMWJrk |
| `hamforfree` | 91/100 FREE THROWS (No Rebounder) | Ham For Free | https://www.youtube.com/watch?v=Tcj-aJOss-8 |

**Update, 6 Nov: two videos excluded for consent reasons.** The first version of this section listed five videos. The owner excluded
two: one is unlisted on YouTube, and one may show a minor. This was decided before any pose extraction, shot detection, label or score
on them. Until then only the registration check had read them (hashes, a low-resolution pass and boundary frames). Everything derived
from them was deleted, and the manifest keeps only an anonymous row with the reason. The protocol is otherwise unchanged.

**The set.** The online test is `olsino`, `babic` and `hamforfree`: on 6 Nov the owner decided to add no more videos for now. Any video
added later must be public, listed and of an adult shooter, follow the same protocol and constants, and be added before any score
exists on this set.

**Status of this set.** The videos are private copies in `videos/online/`, git-ignored, and are never committed or redistributed. No
frame from them goes into a committed image, and no committed file shows a face. This is a locked test set: it is used only after the
12 Nov freeze, and never for training, tuning, thresholds or choosing a variant. Labelling looks at the footage by eye and shows no score.

**The test, per video:**
- **Scorers:** B2, upper-body variant A, block 1, the fusion, and any candidate of task 10h added by 12 Nov, frozen as for the
  recording-session test.
- **Keypoints:** `yolo11m-pose` at 1280 px, the shooter's known hand and `release.own_shot_release`. Lite poses are saved for this
  footage, but they aren't part of this test unless added by 12 Nov.
- **Shots:** labelled real shots inside the video's usable stretch (`data/pose/online_manifest.csv`), in time order. Replays are
  labelled N. A shot whose window crosses a hard cut is unusable.
- **Enrolment:** the shooter's first 10 usable labelled real shots, with no outlier review. Unusable shots are counted and reported.
- **Scored:** all later real shots, clean, and with the 2D synthetic faults injected into those same shots: elbow flare 15 and 20
  degrees, short follow-through 0.6 and 0.8, and the knee check of the session test at fractions 0.45 and 0.6.
- **Reported, per scorer:** the clean score distribution per shooter, as relative distance r (defined in the session test) for every
  scorer, and on the 0-100 score as well for B2 and A, the two with a mapping. Fault AUC, clean later shots against the same shots with
  a fault, as the mean over shooters of each shooter's AUC, with arm faults and the knee check reported apart. Joints above the hips
  don't move in the knee check, so A is at exactly 0.5 there by construction.
- **CIs:** 95% bootstrap, paired against B2, with shooters resampled and then shots within each shooter.
- **Hand:** the owner confirms each shooter's hand. The majority `side` of the labelled shots is only a suggestion.
- **It decides nothing,** with one exception. The result is reported only, and no scorer, default or rule changes because of it, except by
  the rule of task 10h below.

**Amendment, 6 Nov, before any score exists on this set.** Task 10h uses this set as the deciding test for V3-early, V3-late, V3b and
A-real, by the rule in "Task 10h: pre-registration". So for those scorers only, the set can choose a variant and change the default, once,
after the 12 Nov freeze. This replaces "It decides nothing" and "choosing a variant" for them. The protocol, the faults and the rule that
this set is never used for training or tuning all stay.

**Amendment, 7 Nov, before any online or session score.** The candidates on this set are now V1 upper tokens, V1 upper tokens + A,
V3-early (block 1, upper tokens) and A-real, under one rule: see "One rule for all candidates" in "Task 10h: pre-registration". V3-aug of
task 10i passed its bar and joins them, so 5 are compared. The protocol, the faults and the rule on training and tuning still stay.

**Hands, 7 Nov.** `hamforfree` is right-handed, confirmed by the owner. On its real shots the detected `side` says left 33 times and right
68 times, which is why it needed confirming; `side` stays as the detector wrote it, and the new `hand` column of `data/pose/online_review.csv`
holds the confirmed hand. `olsino` and `babic` aren't confirmed yet, and `hand` is blank for them. Their majority `side` is left (88 of 98 and
99 of 101 real shots), which is only a suggestion. The owner confirms both before the online test.

**Dropping a video.** A video is left out only if it has fewer than 30 usable real shots (10 for enrolment and 20 later), or if the
owner decides so. Either must happen before any score exists on this set, and the reason is recorded. No video is dropped because of
its score.

**No tuning.** The release rule, the ball filter and their constants are not changed on these videos. A shot the rule misses stays
missed, and the shortfall is reported against the shot count in the video's title. These videos run at 25 and 30 fps and earlier
footage was all about 30 fps, so limits that count frames are converted to the same time, from the frame rate alone (the 60 fps values
apply if an added video needs them):
- the tracking gap (`extract.MAX_GAP`, 5 frames at 30 fps) becomes 10 frames at 60 fps and 4 at 25 fps;
- the scan stride is 4 at 60 fps, the session's 15 samples a second, and stays 2 at 25 fps, 12.5 a second;
- `own_shot_release` looks back 0.5 s instead of 15 frames.

**Limits, stated now.**
- Each video is one spot and one camera, so enrolment and scored shots share a view. This test says nothing about a change of view or
  spot.
- Free throws are the motion all the scorers were fitted on (SPL), so this is friendlier to them than the session test.
- Channels that post these challenges probably show consistent, skilled shooters, so clean scores here don't speak for everyday players.
- Faults are synthetic. Like the session test, this says nothing about real faults.
- With 3 shooters, resampling shooters gives very few distinct draws, so CIs over shooters are rough.
- Shots the release rule misses aren't in the test, so the set is selected by the detector. Web videos are also compressed and vary in
  quality, and any editing the usable stretch doesn't catch stays in.

## Task 10h: pre-registration (6 Nov, before any scoring on the 6 Nov or online footage)

**Question.** Can a deep scorer beat A? Deep variants lost on own footage so far, because MotionBERT's attention mixes leg information
into every feature, camera angle and footwork both change between spots, and no deep model was ever trained on real video. Time box 1.5
days (36 h, wall clock). Variants run in the priority order below, and the work stops at the time box.

**State when this was written.** No form score, identity result or model comparison exists on the 6 Nov or online footage. Poses and a
ball filter were run for labelling. Lite's detection counts on the online videos were read as a health check, and nothing further.

**Who is tested where.**
- V3-early, V3-late, V3b and A-real train or fit on all our own footage, including the whole 6 Nov session. So they are never evaluated on
  that session or on the old own footage. Their deciding test is the 3 online videos (`olsino`, `babic`, `hamforfree`), already
  pre-registered as a locked test.
- The frozen-scorer session test stays exactly as pre-registered.
- V1, V2 and their fusion with A don't train, so they can join the session and online tests.

**Variants.** Each is scored with the same enrolment and calibration procedure as A.
1. **V1, legs removed at the input:** hips, knees and ankles go to frozen MotionBERT with confidence 0, coordinates centred on the shoulder
   midpoint; block 1 features, all tokens and upper tokens only.
   **V2, lifted 3D in a body-facing frame:** frozen MotionBERT 3D output, rotated per shot so the shoulder line faces a fixed direction
   (from the release frame), then A-style scoring on the upper-body joints in 3D, shoulder-centred.
   **Fusion** of the better of V1 and V2 with A, equal weights.
2. **V3-early:** fine-tune MotionBERT's input embedding and blocks 1-2, later blocks frozen with gradients passing through them; scored
   with block 1 and block 2 features, all tokens and upper tokens only.
3. **V3-late:** the same training, only the last block trainable; scored with last-layer pooled features, all tokens and upper tokens only.
4. **V3b:** our v2 transformer from its SPL pre-training, same training data and losses, scored as in task 9.

**Control.** A-real refits A's PCA and normal-variation model on the same real footage, with SPL mixed in the same way, and nothing else.
It is evaluated wherever V3 is.

**Training data and losses for V3-early, V3-late and V3b.** The old own footage, never the reserved clips, and the whole 6 Nov session
(both phones, all shooters, including the unlabelled group videos), with masked motion modelling and a multi-view contrastive loss where
the same 6 Nov shot seen from phone A and phone B is a positive pair, mixed 50/50 with SPL random-camera windows to avoid forgetting. No
made/missed labels. Accurate poses. Never the online videos. One model per left-out SPL player (5 folds, or 2 if the estimate exceeds the
time box, reported as such), plus one final model on all SPL players for the online test. Training curves are kept.

**Evaluation before the freeze.** V1 and V2 exactly as in task 10g, against A and B2: SPL per fault with random cameras, the view-shift
test, own-footage arm-fault AUC with CIs. V3-early, V3-late, V3b and A-real on SPL and the view-shift test only, as a check that they
haven't forgotten mocap.

**Decision rule.** The parts after the freeze are replaced by "One rule for all candidates", below. The rest stands as the record of 6 Nov.
- **V1, V2:** a variant becomes the app's default if its own-footage arm-fault AUC beats A by at least 0.03 with the CI of the difference
  above 0, and its SPL random-camera AUC over non-knee faults is not more than 0.02 below A's noise-robust figure (A with keypoint noise
  0.01). Any variant within 0.03 of A on own footage joins the session and online tests as a candidate.
- **V3-early, V3-late, V3b:** each joins the online test as a candidate if its SPL random-camera AUC over non-knee faults is not more than
  0.03 below block 1's. After the freeze, the best candidate becomes the default if, on the 3 online videos, its fault AUC beats A with
  the CI of the difference above 0 (resampling shooters and shots) and its median clean score is not lower than A's by more than 5 points.
- **A-real:** if it beats A on the online test by the same rule, it replaces A as the classical scorer, and the deep candidates are then
  compared against A-real.
- Otherwise A stays. All candidates are recorded here before the freeze.

**Details fixed with this rule, before any result.**
- **Best candidate:** the candidate with the highest SPL random-camera AUC over non-knee faults, named here before the freeze. The others
  are reported on the online test and can't become the default. Choosing the best on the online videos and testing it on the same videos
  would flatter it.
- **Fault AUC on the online test:** arm faults only, as in the own-footage rule. A is at exactly 0.5 on the knee check by construction, which
  would hand any leg-aware scorer a free gain. The knee check stays reported apart.
- **One scoring per trained model:** V3-early's 4 feature sets and V3-late's 2 aren't separate candidates. Each model keeps the one with
  the best mean AUC on the SPL validation players, as components are chosen. The others are reported and aren't eligible.
- **The SPL bar for V1 and V2** compares their clean AUC with A at keypoint noise 0.01, as the rule says. Their AUC at noise 0.01 is
  reported beside it.
- **Fusion:** "the better of V1 and V2" is the highest own-footage AUC among V1 all tokens, V1 upper tokens and V2.
- **The whole session, in training:** on solo videos, the shots the owner marked real; rows marked N aren't shots. On the unlabelled group
  videos, rows with a ball Y or a ball rise, which on solo videos were 98% and 80% real; the other rows were 2% real and are left out.
  `random.MOV` overlaps nothing and is left out. `3ppl` has no phone B file, so it is used on phone A only. The shooting hand is known on
  solo shots, and on group rows it is the candidate's unconfirmed `side`. Old own footage comes from `score_diagnosis.own_shots(mined=True)`,
  which refuses the reserved clips.
- **Multi-view pairs:** group rows on phone B get poses and the same arm-rise match as the labelled shots, keeping confident or colour
  matches. Those matches go to a separate file. All 6 Nov video is already 1080p, and nothing new is extracted from the 4K old footage.
- **Settings, from task 10d, with nothing chosen on results.** Backbone learning rate 1e-5, heads 1e-4, batch 32 (half SPL, half real), mask ratio
  0.4, noise 0.01, dropout 0.05, up to 150 epochs, 10 warm-up, patience 20, bf16, one seed. Contrastive weight 0.5, temperature 0.1, on a
  new projection head. Early stopping on the masked loss of a held-out 10% of real shots, with both phones of a shot kept together, plus
  the SPL validation player; final models have no validation player, so they use a held-out 10% of SPL trials instead. V3b starts from each
  fold's `v2-stt-nce0`, and its final model from a new all-SPL pre-training with the same settings.
- **V1 uses the `fixed` scale.** `crop` measures the box of the visible joints, so with no legs it would rescale to the arms. `crop` is a
  sensitivity row and isn't eligible.
- **PCA for V3** is fitted on the same real + SPL mix as A-real, so A-real is a fair control. A-real keeps A's 240 components.
- If V1 or V2 qualifies as the default, the result is recorded here, and wiring it into the app is a separate decision.

**Limits, stated now.**
- V3 and A-real can only be judged on 3 shooters, so a CI over shooters is rough, and a pass or a fail says little about other people.
- Task 10d's fine-tuning made things worse, and about 1,000 real shots may be too few to change that. One seed only.
- A/B pairs are few, and in 4-player footage a wrong match is possible. The colour tie-break has not been tested on real shots.
- Own-footage arm faults favour leg-free scorers by construction, as in task 10g, and all faults here are synthetic.

**One rule for all candidates, 7 Nov, before any online or session score.** This replaces, for the online test, the V3 and A-real rules above
and the detail that only the best V3 candidate can become the default. The fault AUC stays arm faults only, as fixed above.
- **Candidates:** V1 upper tokens, V1 upper tokens + A (the fusion), V3-early (block 1, upper tokens), and A-real as the classical control.
- **To pass, each must** beat A on the 3 online videos with the CI of the difference in fault AUC above 0 (resampling shooters and shots), and
  have a median clean score not lower than A's by more than 5 points.
- **Among those that pass,** the one with the highest online fault AUC becomes the default. The report states that 4 candidates were compared.
- **If A-real passes and beats the others,** it replaces A as the classical scorer. Otherwise A stays. The candidates are compared with A in
  every case, so the earlier line comparing them with A-real no longer applies.
- **The fusion's 0-100 mapping,** needed for this rule, is fitted on SPL with A's procedure, leave-one-player-out, before the freeze. A z-score
  can be negative, so the fusion's distance for this mapping is softplus(z), log(1 + exp(z)), which is positive and keeps each player's shots in
  order, so every AUC is unchanged. exp(z) was tried first and rejected before any of this was recorded: one SPL player set the fault anchor
  through its tail, and medium faults scored 57 where the procedure aims at 40.

## Task 12b: pre-registration, fine-tuning for generality (7 Nov, before any training or result)

**Question.** Task 12's Lite improved on our court and on TrackID Indoor but lost general person detection: it collapsed on TrackID Drone, and on
unfamiliar scenes it often finds nobody. The cause is fine-tuning on narrow data without replay. Does replay with COCO fix that, and does
fine-tuning Accurate help?

**Data.** Never the 6 Nov session, the online test videos, the reserved own clips or the TrackID3x3 test videos. `generality.check_lists` refuses them.
- **COCO person keypoints train2017 as replay,** about 40% of every epoch, with a fresh draw each epoch. Provenance and licence are in
  `data/pose/generality_manifest.json`. The data is kept outside the repository and isn't redistributed.
- **Teacher labels as in task 12** (yolo11x-pose at 1920 px with the flip): own footage, task 12's training frames; TrackID Indoor training clips, with the
  human labels merged as before; TrackID Outdoor except `IMG_0104`, a frame every 0.5 s; Basketball-51, one frame per sampled clip, up to 3,000.
- **Validation by video or game, never by frame:** Outdoor `IMG_0114` and `IMG_0115`; Indoor `basket_S6T7_post`; Basketball-51 games by a seeded shuffle of the
  game IDs, 70/15/15, and the test games are never opened; 1,000 COCO train2017 images held out, to watch general detection during training.
  Own footage keeps task 12's time blocks: it is two long recordings, and those blocks keep the replay clip and the two-player clip out of training.

**Models.** L2: yolo11n-pose from its COCO weights at 960 px, first. M2: yolo11m-pose from its COCO weights at 960 px, second, only if time allows. Ultralytics
defaults as in task 12, except at most 50 epochs with patience 15, as an epoch here is about 3.5 times task 12's, and batch 12 for M2.

**Evaluation, no locked data.** COCO val2017 keypoint AP (stock vs task 12 Lite vs L2; stock Accurate vs M2); TrackID3x3 test PCK at 0.1 per subset (Indoor,
Outdoor `IMG_0104`, Drone) with found rates; own validation agreement with the teacher, and the other validation scenes; the 1080p replay test (click and
automatic recall, FPS); jitter.

**Decision rule.**
- **L2 replaces the task 12 Lite** if its COCO val AP is not more than 0.03 below stock yolo11n-pose, its TrackID3x3 Outdoor PCK is not lower than task 12
  Lite's (CI not entirely below 0), its Drone PCK and found rate are clearly above task 12 Lite's, and its 1080p click recall is at least task 12 Lite's at
  25 FPS or more.
- **M2 is offered in the app as "Accurate (fine-tuned)"** if its TrackID3x3 Outdoor PCK beats stock Accurate with the CI above 0, and its COCO val AP is not more
  than 0.03 below stock. The pre-registered scorer tests keep using stock Accurate poses either way.
- Otherwise the current models stay. All results are reported.

**Details fixed with this rule, before any result.**
- **COCO AP:** mAP 0.5:0.95 for pose from Ultralytics' COCO-style validation, on the val2017 images with labelled people. `pycocotools` isn't installed, so it can
  differ slightly from published figures; all models go through the same code. Each model runs at its app size: 960 px for Lite-sized models, 1280 px for
  Accurate-sized ones. 640 px and 960 px rows are reported beside them.
- **M2 runs at 1280 px in the comparisons,** as stock Accurate does in the app, though it trains at 960 px. Its 960 px row is reported, with stock Accurate at 960 px.
- **"CI" for TrackID:** a 95% bootstrap of the paired difference over images, resampling 2-second blocks, as frames of one moment aren't independent.
- **"Clearly above" on Drone:** the CI of the paired difference is above 0, for PCK and for found rate. Drone is a stated criterion here, unlike task 12.
- **Click recall:** the median of 3 runs at 960 px on the 1080p clip, with task 12's Lite re-run beside L2 on the same day, and FPS the median of L2's runs.
- **If time runs out,** M2 is reported as not trained, and the current Accurate stays.

**Limits, stated now.**
- Outdoor's other videos are the same setting as `IMG_0104`, so training on them flatters the Outdoor number, as S6 did for Indoor in task 12. Drone and COCO are the
  fairer checks of generality.
- Teacher labels carry the teacher's mistakes, and they come from 320x240 frames on Basketball-51, so that source is noisy.
- `basket_S6T7_post` moves to validation, so L2 sees 6 Indoor clips where task 12's Lite saw 7.
- One seed. The Drone clip is short, and one 21-shot clip is a small replay test.

## Task 10i: pre-registration, V3-early with geometric augmentation (7 Nov, before any training)

**Question.** V3-early's real windows got only keypoint noise and joint dropout, with phone A and B as real view pairs. It landed 0.043 below the same scoring frozen on SPL. With a few hundred real shots, fine-tuning may be overfitting. Does geometric augmentation on the real footage help? Time box 8 h. No score is computed on the 6 Nov session or the online videos.

**V3-aug** is exactly V3-early: same data, losses, layers (input embedding and blocks 1-2 trainable), settings and Accurate poses, and the same scoring, block 1 upper tokens, so no new search over scorings. The only change is geometric augmentation on the real training windows, before noise and dropout:

| Change | Setting, fixed now and not tuned |
|---|---|
| Rotation | uniform +-10 degrees, about mid-hip at release |
| Scale | uniform +-10% |
| Time jitter | whole frames, -2 to +2, with edge frames repeated |
| Mirror | `preprocess.mirror` on the normalised window, probability 0.5 |

All four are drawn once per shot, and both phones of a pair get the same draw, so a pair stays a real view change. SPL windows, the held-out validation windows and the PCA's real windows aren't augmented. Geometry has its own random stream, so batches, masks and noise match V3-early's.

**Two things the settings can't do, stated before any result.**
- **Mirroring:** windows are already normalised so the shooting hand is on one side. Mirroring the image and swapping the hand gives back the same window, so the mirror is applied after normalisation. Half the real windows then show the shooting arm on the other side, which scoring never sees.
- **Scale has no effect here.** MotionBERT's `crop` input rescales each window to its own box: a scale of 1.1 changes the input by 0.0000002, against 0.28 for a 10-degree rotation. Scale stays in the code as specified.

**Runs and evaluation.** Folds 0 and 1 (test players P0001 and P0002), chosen before any per-player number was looked at, plus a final model on all SPL players for the online test. One seed. SPL and the view-shift test only, reported as a 2-player check, next to V3-early and frozen block 1 on the same 2 players.

**Rule.** V3-aug joins the online test if its SPL random-camera AUC over non-knee faults is not more than 0.03 below block 1's on the same 2 players. A 2-player mean against the 5-player bar of 0.745 would mostly show which players were picked, so that bar is reported and doesn't decide. If V3-aug joins, it is a fifth candidate under "One rule for all candidates", and the report states how many were compared, 4 or 5. Its 0-100 mapping then rests on 2 players, as only 2 fold models exist, and is reported as such.

## Task 12c: pre-registration, M3 (17 Nov, before any training or result; `data/pose/generality_results.json`, `data/pose/m3_agreement.json`)

**Question.** M2 passed TrackID Outdoor but failed COCO val AP (0.348 at 1280 px, where 0.354 was needed). Do more COCO replay and a gentler
learning rate keep general pose skill while keeping the court gain? **M3 is the third pose fine-tune attempt, after L2 and M2, and there will be
no fourth, whatever the result.** No frozen scorer, rule threshold or M2 result changes.

**Recipe: M2's, with exactly two changes.** M2's settings are read from its run (`args.yaml`, Ultralytics 8.4.173): yolo11m-pose from its COCO
weights, 960 px, batch 12, at most 50 epochs with patience 15, seed 0, deterministic, the task 12b data lists (`generality.yaml`), Ultralytics
defaults otherwise. M2 had `optimizer: auto`, which chose MuSGD with lr0 0.01 and warmup bias lr 0 (the head's class layers at 3x).
It built the optimizer with momentum 0.9, but warmup sets momentum from the first step, ending at the default 0.937, which M2 trained with.
1. **COCO replay 60%:** every epoch is all 20,428 scene images plus a fresh draw of 30,642 COCO images, shuffled, so each batch of 12 is 60% COCO
   on average (M2: 13,619, 40%). Epochs are 1.5 times M2's (4,256 batches), so training takes about 15-16 h.
2. **Half the learning rate:** MuSGD, lr0 0.005, warmup bias lr 0, set explicitly, as `auto` ignores lr0; momentum stays at the
   default, as for M2. The 3x groups halve too.

The only other code difference: M3's COCO draw is keyed to the epoch number, so a run resumed from `last.pt` after a restart draws the same
images as an uninterrupted one. M2's sampler is unchanged.

**Data.** The same lists as task 12b: never the TrackID3x3 test videos, the 6 Nov session, the online test videos or the reserved own clips
(`generality.check_lists` refuses them).

**Primary rule, M2's, unchanged.** M3 qualifies as "Accurate (fine-tuned)" only if both hold, at 1280 px against stock Accurate at 1280 px:
- COCO val2017 pose AP (Ultralytics' COCO-style metric, as for M2) at least 0.354, which is stock's 0.384 minus 0.03;
- TrackID3x3 Outdoor (`IMG_0104`) PCK at 0.1 above stock's, with the 95% paired bootstrap CI (2-second blocks) above 0.

**Secondary rule, score agreement, the method of post-freeze task A ("max") unchanged.** The 102 labelled old own adaptation shots (01 navy,
01 red, 02 red); the app's scoring path (`live.FormScorer`, frozen fits and mappings, PyTorch on the GPU); each group enrols its first 10
usable shots per pose model and scores every later shot. M3 at 1280 px may feed the scorers only if the Spearman between its scores and stock
Accurate's (the stored keypoints), pooled over the later shots both made usable, is at least 0.9 for both V1 upper and V1 upper + A. Otherwise
M3 is for pose display and player finding only: no enrolment and no score. The secondary rule only matters if the primary one passes; if the
primary fails, M3 isn't offered at all. Both are reported either way.

**Reported, not deciding:** the 960 px rows, COCO keypoints-only AP, Indoor and Drone PCK, agreement with the teacher on the validation scenes,
jitter, per-group Spearman, the mean score difference, and Spearman on the shots in own validation blocks only.

**Limits, stated now.** One seed. Unlike max, M3 trained on teacher labels of frames from some of the agreement shots (own training blocks), so
the validation-block subset is reported beside the pooled number. Wiring a qualifying M3 into the app is a separate task.

## Post-M3 task: M3 in the V1 upper chain (pre-registered 17 Nov, before any result; `data/pose/m3_chain.json`)

**Question.** Does M3 improve V1 upper's fault detection? M3 passed its pose rule but failed score agreement, so it doesn't feed the scorers
(task 12c). This test asks whether its poses would make V1 upper better at catching arm faults. **This is development data, not an
independent test.** Nothing in the app changes, whatever the result: scoring stays stock Accurate, then V1 upper. No frozen fit, mapping,
score or rule changes.

**Data.**
- Old own footage only: the same shots and injected faults as the earlier own-footage arm-fault test (tasks 10g and 10h).
- The shots are the labelled old own adaptation shots (`score_diagnosis.own_shots`). The faults are 2D elbow flare and short follow-through at 4
  sizes (`generalisation.fault_windows`).
- Never the 6 Nov session, the online videos, the TrackID3x3 test or the reserved own clips.
- **M3's keypoints were extracted on 17 Nov for task 12c's agreement check.** They cover these 102 shots, at 1280 px, with the M3 weights
  (sha256 `0e2023b9...0155`), and they are reused. No fault AUC has been computed from them.

**Two chains, same shots, same enrolment.**
- **Chains:** stock Accurate's keypoints, then the frozen V1 upper; and M3's keypoints, then the same frozen V1 upper (`frozen.saved_fit`, the
  app's scorer).
- **Each chain's own release and window:** each chain finds the release and the 48-frame window from its own poses (`datasets.own_sequence`).
- **What is fixed from the stock chain, as in the earlier test (`generalisation.own_groups`):**
  - the groups and the order of shots;
  - the enrolment shots: the first 10 usable shots of each group, minus the ones B2 flags as outliers;
  - the later shots.
- **Common shots only:** both chains use only shots that both pose models made usable. A shot M3 makes unusable is dropped from both chains.

**Measure.**
- **AUC:** the mean arm-fault AUC over groups, the 2 faults and 4 sizes (`generalisation.mean_auc`), on the raw V1 upper distance, with no 0-100
  mapping. Dividing by a group's typical distance, the distance ratio, gives the same AUC.
- **CI:** a paired bootstrap of the difference, M3 minus stock. 1000 resamples of later shots within groups, the same picks for both chains, and
  seed 0, as in task 10g.

**Rule.** "M3 helps" only if the 95% CI's lower bound is above 0; otherwise there is no evidence that M3 helps.

**Reported, not deciding:**
- A, frozen, on both chains, as a reference;
- AUC per group and per fault;
- how many shots each pose model made usable, of 102;
- the stock chain on all of its usable shots, beside the recorded 0.583. The frozen fit isn't the fit of 6 Nov, so a small gap is possible.

**Limits, stated now.**
- Development data: these shots were used to develop the scorers.
- The faults are synthetic 2D changes to the arm.
- M3 trained on teacher labels of frames from some of these shots (own training blocks), which may flatter it.
- One run.

## UI-PRMD transfer test (pre-registered 16 Nov, before any score; `data/pose/uiprmd_results.json`)

A separate experiment: does our personalised consistency scoring, exactly as frozen, separate correct from incorrect rehab exercise
repetitions when each subject enrols on their own correct repetitions? Scalability evidence only, with no medical claim. No frozen scorer,
mapping, setting or result changes: the fits come through `frozen.load`. Results go in `pose_03` section 7.

**Data and licence.** UI-PRMD (Vakanski, Jun, Paul, Baker, "A Data Set of Human Body Movements for Physical Rehabilitation Exercises",
Data 3(1):2, 2018, doi 10.3390/data3010002), Open Data Commons PDDL-1.0, from the authors' Zenodo record (doi 10.5281/zenodo.23104965; the
old university page now returns 404). The segmented correct and incorrect Kinect v2 recordings, the README and the authors' Visualize code
were downloaded into `data/raw/uiprmd/` (git-ignored, never committed), each checked against its Zenodo MD5 (`data/pose/uiprmd_manifest.json`).
10 healthy subjects, 10 movements, 10 correct and 10 incorrect repetitions each (the incorrect ones acted "in a suboptimal manner"): 2000
repetitions, all converted, none skipped. Before this was written, only the data were checked (anatomy and drawn skeletons); no score.

**Conversion** (`courtvision/pose/uiprmd.py`). Kinect positions are relative to the parent joint in the parent's frame; they are made absolute
exactly as the authors' `UI-PRMD Visualize/Animation.m` does (offsets rotated by the chain of ancestors' Z*Y*X Euler angles), without the
smoothing that file applies for display. Units are centimetres (the paper says millimetres; bone lengths of 20-40 show centimetres). Then a
pinhole projection from the Kinect's own viewpoint (front view; the subjects face the camera), COCO-17 mapping (head to nose; upper arm,
forearm, hand to shoulder, elbow, wrist; upper leg, lower leg, foot to hip, knee, ankle), eyes and ears at confidence 0 as V1 already does for
the legs, every mapped joint at confidence 1, each repetition resampled linearly to the 48-frame window, and our 2D normalisation
(`preprocess.normalise_2d`). No mirroring: every enrolment and score is within one subject and one movement.

**Known data limit, found in the check before any score.** The authors write that their conversion "is correct for the upper body joints,
but it is not entirely correct for all lower body joints", naming m03, m04 and m05. Our drawn skeletons agree: the arms are plausible in every
movement, while legs cross or collapse in parts of m01, m04 and m05. So the lower-body results rest on an unreliable reconstruction, whatever
they show.

**Design.** Per subject and movement: enrol 5 correct repetitions chosen at random (seed from movement and subject, base seed 0), score the
other 5 correct and all 10 incorrect. AUC = correct vs incorrect on the scorer's distance (V1 upper + A: its z-score sum). Inside one
enrolment the raw distance ratio is the distance over a constant, so its AUC is the same; the 0-100 mappings were calibrated on basketball
shots and are not used. Scorers exactly as frozen: V1 upper, V1 upper + A, block 1 (full body), A, B2. Labelled extra: A and B2 with their
whitened PCA refitted on UI-PRMD, leave one subject out (the other 9 subjects' correct repetitions of all 10 movements), same class and
component count as frozen (B2 160, A 240).

**Groups.** Upper-limb: m07-m10 (shoulder abduction, extension, internal-external rotation, scaption). Lower-body: m01-m06 (deep squat,
hurdle step, inline lunge, side lunge, sit to stand, standing active straight leg raise). **Expected by design:** the upper-body scorers
(V1 upper, V1 upper + A, A) don't look at the legs, so they should fail on the lower-body movements. Descriptive row: lower-body without
the authors' flagged m03-m05 (m01, m02, m06).

**Statistics.** Each subject's group AUC is the mean over the group's movements; the group result is the mean over the 10 subjects with a
95% bootstrap CI (2000 resamples of subjects, seed 0). Each scorer against A: the paired difference of subject means, with the same bootstrap.

**Rules, fixed now.** Primary, "transfers": frozen V1 upper's mean AUC over the upper-limb movements has a CI lower bound above 0.6.
Secondary: block 1 and B2 on the lower-body movements, same rule. Everything else is descriptive, including the refit extra and the
descriptive lower-body row. Limitations reported whatever the result: healthy subjects acting the errors, Kinect noise and the lower-body
conversion, front view only, each repetition (2-5 s) compressed into our 1.3 s window, small n (10 subjects; 5 vs 10 repetitions per AUC).

- **Result, 16 Nov (run once; `pose_03` section 7).**
  - Primary: frozen V1 upper on the upper-limb movements, AUC 0.940, CI 0.890 to 0.977: **the rule passes**.
  - Secondary: block 1 0.946 (0.927 to 0.964) and B2 0.956 (0.939 to 0.973) on the lower-body movements: both pass.
  - A: 0.795 upper-limb and 0.818 lower-body.
  - But the upper-body scorers also did well on lower-body movements (V1 upper 0.906), against the design's expectation.
  - **Post-hoc check (not pre-registered, added after the run):** static body proportions alone (Kinect bone lengths over the trunk, no
    motion), same design, separate correct from incorrect repetitions with AUC 0.972 (upper-limb) and 0.976 (lower-body). The correct and
    incorrect recordings differ in the Kinect skeleton fit itself, so every scorer can use that.
  - **So this test can't show that the scoring transfers**, although its rule passes as written. A fair test needs both classes on the same
    skeleton fit, for example retargeted to fixed bone lengths; that would be a new pre-registration.

## UI-PRMD re-test with a confound gate (pre-registered 16 Nov, before any control or score; `data/pose/uiprmd_retest_results.json`)

The first UI-PRMD run is **invalid: confounded by skeleton fit** (above). This re-test picks data without that confound, gates the scorer test on
a control fixed here, and only then runs the same protocol once. No frozen file changes. Nothing below was computed before this was written:
not even the Vicon control.

**Static-proportions control** (a data check, not a result; recorded either way). The scorers' design (per subject and movement, enrol 5
correct, score the other 5 correct and the 10 incorrect, same seeds), but the score is the distance of a repetition's mean segment lengths over
its trunk length from the enrolment mean, in units of the enrolment's spread. AUC correct vs incorrect, subject means, 95% bootstrap CI over
subjects (2000 resamples, seed 0), over all 10 movements. Vicon segments (markers, paper Table 2): upper arms LSHO-LELB and RSHO-RELB, forearms
elbow to wrist (wrist = mean of WRA and WRB), thighs ASI-KNE, shins KNE-ANK, shoulder width LSHO-RSHO, pelvis width LASI-RASI; trunk C7-T10
plus CLAV-mid(LASI, RASI). Markers sit on skin and bony landmarks, not joint centres, so some of these distances change with posture: a Vicon
AUC above 0.5 can come partly from the movement itself, and it is treated as confound anyway, the conservative choice.

**1. Data choice.** Compute the control on the Vicon positions. **Use Vicon** if its CI includes 0.5 or its upper bound is below 0.6;
otherwise **use Kinect, canonicalised**: absolute joints as in the first run, then for each subject every bone keeps its direction and gets
that subject's median length across all repetitions, correct and incorrect together; root-centred (waist at the origin in every frame);
projected with one fixed virtual front camera (3 m in front of the root, at chest height) for every repetition. On canonical Kinect the
control is 0.5 by construction, so the gate then only rules out bone-length differences; other recording differences (Kinect noise, placement)
remain possible and are reported as limits.

**2. Gate.** On the chosen data the control's CI must include 0.5 or have an upper bound below 0.6. **If it fails, stop:** UI-PRMD is
reported as "inconclusive due to a recording confound", and no scorer result is computed or claimed.

**Vicon conversion, if chosen.** 39 Plug-in Gait markers, absolute, millimetres, Z up, 100 Hz. COCO-17: nose = mean(LFHD, RFHD); eyes and
ears at confidence 0; shoulders LSHO, RSHO; elbows LELB, RELB; wrists mean(WRA, WRB); hips mean(ASI, PSI) on each side (an approximation of
the hip joint); knees LKNE, RKNE; ankles LANK, RANK. One fixed virtual pinhole camera for every repetition of every subject: looking
horizontally at the mean pelvis position over all repetitions (correct and incorrect together), from 3 m along the mean facing direction (mean
of front-head minus back-head markers over all repetitions), at 1.3 m height. Then each repetition resampled to the 48-frame window and our 2D
normalisation, as in the first run. Vicon has no m03 for subject 3, so that subject's lower-body mean uses their other movements.

**3. If the gate passes,** the first run's protocol and rules, run once: enrol 5 correct (same seeds), score 5 correct and 10 incorrect, AUC
on the distance (equal to the raw distance ratio's inside one enrolment). Scorers V1 upper, V1 upper + A, block 1, A, B2 exactly as frozen;
A and B2 refitted on the chosen data (leave one subject out) as a labelled extra. **Primary:** V1 upper on upper-limb m07-m10, CI lower bound
above 0.6. **Secondary:** block 1 and B2 on lower-body m01-m06, same rule. Everything else descriptive. Limits reported whatever the result:
healthy subjects acting the errors, the data source's own noise and the marker-to-joint approximation (Vicon) or remaining recording
differences (Kinect), one virtual front view, time compression into our window, small n.

- **Result, 16 Nov: inconclusive due to a recording confound** (`pose_03` section 7).
  - Data choice: the Vicon control was 0.965 (CI 0.946 to 0.979), so canonical Kinect was used.
  - Gate: the canonical Kinect control was 0.911 (CI 0.883 to 0.937), so the gate failed. No scorer was run and no scorer result is
    claimed.
  - **Correction to this pre-registration:** it said the control would be 0.5 by construction on canonical Kinect. That was wrong. 8 of the
    12 distances are single bones and are constant there, but shoulder width and hip width span two joints and change with the collar and
    hip bone directions, so the control partly measures posture. The gate was applied as written anyway.
  - On Vicon, marker distances also change with posture. Neither control isolates the recording from the movement, so UI-PRMD can't test
    the transfer claim with this design.

## Outcome-from-pose test (pre-registered 16 Nov, before any feature or result; `data/pose/outcome_results.json`)

A separate question from the consistency score: does the pose up to the moment of release carry information about make or miss? No frozen
scorer, mapping or result changes: the frozen fits are read through `frozen.load`, and `final_tests.json` is untouched. The 6 Nov session was the
frozen scorers' test data; this experiment reads it again for a new question and recomputes no frozen test result. A score is still never a
make/miss probability; this test asks only whether pose features predict the outcome at all.

**Data.** Only label counts were looked at before this was written (no feature, no model).
- 6 Nov solo videos, phone A: labelled real shots with made or missed (10 "unknown" dropped). p1 27 made / 71 missed, p2 5 / 41, p3 15 / 39,
  p4 6 / 42. Windows from `final_tests.session_shots()`: stock Accurate poses, the known hand, the tests' release search.
- Old own footage: the labelled adaptation shots only (`splits_own.json`); both reserved own clips are excluded, which covers every other own shot.
  navy 15 / 24, red 16 / 47. Windows from the stored Accurate keypoints (`distill_eval.usable_windows`).
- No online video is read. The window ends at release: no ball flight is used anywhere.
- **People:** p1 is old "navy" and p2 is old "red" (`session_20261106_players.csv`), so there are 4 people: p1, p2, p3, p4. Every split is by person.
- **Enrolment:** each of the 7 recording groups (01 navy, 01 red, 02 red, p1-p4) enrols its first 10 usable windows. Those shots are left out of
  the whole experiment, so every feature set has the same rows.

**Features** (normalised windows: torso units, y up, mirrored to right-handed).
- (a) Kinematics: shooting elbow angle at release; shooting wrist height above the shoulder at release; knee bend (smallest knee angle from
  -1.0 to -0.1 s); shooting wrist speed over the last 0.1 s before release.
- (b) Consistency against the group's 10 enrolment shots, frozen V1 upper through `live.FormScorer`. **Main, masked:** frames after release get
  confidence 0 and zero coordinates in references and shots alike (as V1 already does for the legs); features are the distance over the
  enrolment's leave-one-out median, and the load, set and release phase deviations over the enrolment's (the 0-100 mapping was fitted on full
  windows, so it isn't used). **Secondary, full window:** the frozen scorer as it is (-1.0 to +0.3 s): the 0-100 score and the four calibrated
  phase scores.
- (c) Frozen block 1 upper-body tokens, mean-pooled over the frames up to release (all frames in the secondary run); PCA inside each training
  fold, 10 components.

**Models,** fixed now, no tuning and no deep training: logistic regression (main; L2, C = 1, balanced class weights, features standardised
inside each fold) and `HistGradientBoostingClassifier` (max_depth 3, learning_rate 0.05, max_iter 200, balanced weights, seed 0).
**Baselines:** chance (0.5), and each person's base make rate (each test shot gets its person's rate from that person's other shots, leave one
shot out; this baseline knows the held-out person's rate, which the models don't).

**Evaluation.** Leave one person out (4 folds): out-of-fold probabilities pooled, AUC with a 95% bootstrap CI (2000 shot resamples stratified by
person, seed 0). Within person: stratified 5-fold CV inside each person, repeated 5 times (fewer folds if a person has fewer made shots), AUC per
person and their unweighted mean. Reported rows: the main model on a+b+c (masked); each feature set alone; the small model; the full-window
secondary; the baselines. Most useful features: the main model's standardised coefficients on a+b refitted on all rows, and permutation
importance by feature group.

**"Pose helps" only if** the main model, logistic regression on a+b+c (masked, up to release), has a leave-one-person-out pooled AUC whose 95% CI
lower bound is above 0.5. Every other row is descriptive. Caveats reported whatever the result: 4 people; distance and spot not controlled;
about a quarter of shots made; a pooled AUC can partly reflect differences between people's make rates (hence the base-rate row).

- **Result, 16 Nov (run once; `pose_03` section 10):** 270 shots, 64 made. Main model: leave-one-person-out AUC 0.519, 95% CI 0.438 to
  0.593; within person 0.454. **Pose doesn't help** by the pre-registered rule. No other row's CI lower bound was above 0.5 either:
  - kinematics alone 0.525 (0.449 to 0.602);
  - consistency alone 0.511;
  - block 1 alone 0.455;
  - gradient boosting 0.524;
  - full window 0.484.

  The base-rate baseline came out at 0.429. Permuting any feature group dropped the main model's AUC by 0.012 or less.

## Post-freeze task A: the teacher as a "max" pose model (pre-registered 13 Nov, before any result; `data/pose/max_model.json`)

No frozen test result, model or setting changes: the defaults stay, and max is a new option. Max is yolo11x-pose, task 12's teacher, at
1920 px in one pass with no flip (task 12's `teacher-1920` row). It is for video files only, never the default, and refused for a webcam
or stream. It runs on TensorRT FP16, with PyTorch as the fallback; there are no ONNX or OpenVINO exports of it.

- **Parity:** keypoint difference of the TensorRT engine from PyTorch at 1920 px, on the same 200 old own validation frames as the other
  exports. **Speed:** FPS at 1080p on this PC, PyTorch on CUDA and TensorRT, on `random.MOV` and the 1080p replay clip.
- **Score agreement, deciding whether max may feed the scorers.** Old own adaptation shots only: the 102 labelled adaptation shots, in the
  three own groups of `score_diagnosis.players` (01 navy, 01 red, 02 red). Never the reserved own test clips, the 6 Nov session or the
  online videos. The scoring path is the app's (`live.FormScorer` with the frozen fit and its mapping, PyTorch on the GPU), as in the
  final tests. Each group enrols its first 10 usable shots separately per pose model and scores every later shot. Spearman between the
  scores from max and from stock Accurate (`yolo11m-pose` at 1280, the stored keypoints) is pooled over the later shots both models made
  usable.
- **Rule:** max may feed the scorers only if the pooled Spearman is at least 0.9 for both V1 upper and V1 upper + A. Otherwise it is offered
  for pose display only: the skeleton is drawn, with no enrolment and no score. Per-group Spearman and the mean score difference (max minus
  Accurate) are reported, but don't decide.
- **Result, 13 Nov:** max fails, so it is for pose display only (`app/pose/README.md`, model card). Pooled Spearman over 66 later shots:
  V1 upper 0.86, V1 upper + A 0.79; scores from max were 7.0 and 7.8 points lower on average. Per group (01 navy, 01 red, 02 red): 0.48,
  0.90, 0.95 and 0.50, 0.63, 0.93. TensorRT against PyTorch: 0.0016 box heights, all people matched. At 1080p on this PC: TensorRT 30 FPS,
  PyTorch 12-13 FPS.

## Deployment, 12 Nov 2026 (`pose_03` section 8, `data/pose/deploy_results.json`, `tools/setup_demo_machine.md`)

No model, setting or test result changed. The app has `--device auto|cuda|mps|cpu` and `--backend torch|onnx|openvino|tensorrt`
(`--int8` for OpenVINO INT8 of the Lite models), and its default stays `--backend torch`. Exports (not committed, `.cache/models/exports/`,
sizes and hashes in `data/pose/deploy_exports.json`): ONNX and OpenVINO of lite-general and lite-court at 960 and 640 and of accurate at 1280,
OpenVINO INT8 of both Lites (calibrated on 300 old own training frames), TensorRT FP16 engines built on this PC (`tools/build_tensorrt.py`), and
MotionBERT block 1 to ONNX (largest token difference 3e-5 over 64 windows).

- **Keypoints**, against PyTorch on 200 old own frames: 0.0004-0.006 box heights in FP32 and FP16, 0.008-0.011 with INT8; 98-100% of PyTorch's
  people matched.
- **TrackID3x3 PCK at 0.1**: no export is more than 0.003 below PyTorch on any subset, and some are higher, by up to 0.09. The exports take
  a fixed square input, while PyTorch pads only to a multiple of 32. The largest change is lite-general at 960 (indoor 0.206 to 0.268,
  outdoor 0.118 to 0.210). INT8 lite-general loses about 0.04 indoors against its FP32 export.
- **Score**, the rule fixed before the result (at most 0.5 points from PyTorch on 50 old own shots): deep passed (max 0.29), so its
  MotionBERT may run on ONNX Runtime. v1-upper failed (max 1.17) and always runs on PyTorch. The difference is the GPU's bf16:
  ONNX and PyTorch on the CPU agree exactly. So a CPU-only machine scores v1-upper up to about 1 point away from the GPU, where the final
  tests ran.
- **Speed**, project PC, 1080p frames: TensorRT 270-370 FPS for the Lites and 108-116 for accurate (PyTorch on CUDA: 92-102 and 58). CPU only:
  OpenVINO INT8 35-93 FPS for the Lites (PyTorch 27-49), OpenVINO FP32 about as fast as PyTorch, and ONNX Runtime 3-4 times slower (7-15 FPS). Accurate runs at 2-3
  FPS on a CPU. Scoring: 11-37 ms per shot on any setup except deep with ONNX on the CPU (66-97 ms); every setup is under the 0.5 s target.

## Final test results, 10 Nov 2026 (`pose_03` sections 1-4, `data/pose/final_tests.json`)

Each test ran once on the frozen models, as pre-registered. Every result is in `pose_03`.

**The online test ran twice. The first run, on 10 Nov, is invalid,** caused by a labelling error, not a model change: `olsino` and `babic` were set to
left-handed at the freeze, and both shoot right-handed (owner, 11 Nov). The hands were corrected and the online test re-run once, with the same
frozen models, settings and rules. The invalid run is kept, labelled, in `data/pose/final_tests.json` (`online_invalid_run_1`) and in `pose_03`.

**Decisions.**

| Question | Answer | From |
|---|---|---|
| Default score | **V1 upper** | Online test re-run, one rule for all candidates (5 compared) |
| Classical scorer | **A**, unchanged | Online test re-run |
| Deep option | **V1 upper + A** (`--scorer deep`), not the default | Session angle test |
| Pose models | Unchanged | Task 12b |

The app changed in separate commits: first to A-real after the invalid run, then to `--scorer v1-upper` as the default after the re-run. `deep`, `upper` and `b2` stay.

**Online test, re-run** (299 of 300 labelled real shots usable; 87, 91 and 91 scored). Arm-fault AUC: B2 0.820, V1 upper 0.801, B2 + block 1 0.801, A-real 0.792, V1 upper + A 0.790, block 1 0.774, V3-aug 0.763, A 0.744, V3-early 0.742.

| Candidate | Difference from A (CI) | Median clean score (A 79.4) | Passes |
|---|---|---|---|
| V1 upper | +0.057 (+0.034 to +0.078) | 76.2 | **Yes, highest AUC** |
| A-real | +0.048 (+0.007 to +0.084) | 80.7 | Yes |
| V1 upper + A | +0.046 (+0.031 to +0.063) | 78.0 | Yes |
| V3-aug | +0.019 (-0.021 to +0.052) | 77.6 | No |
| V3-early | -0.002 (-0.034 to +0.028) | 79.8 | No |

**The invalid first run, for the record only:** A-real passed with the highest AUC (0.815, +0.053 against A) and was made the default; V1 upper + A
passed; V1 upper missed (CI from -0.0001). With the right hands, V1 upper rose and A-real fell, so the order changed.

**Session angle test** (p1-p4, 213 later shots on phone A, 205 on phone B). Arm-fault AUC on phone A / phone B: A 0.610 / 0.595, V1 upper + A 0.628 / 0.599, V1 upper 0.625 / 0.594, B2 0.557 / 0.533, block 1 0.550 / 0.535, B2 + block 1 0.554 / 0.534. Deep rule against A: V1 upper and V1 upper + A pass on both phones; block 1 fails on both (-0.093 to -0.029 and -0.089 to -0.032). Clean drop in r from phone A to B: A 0.11, B2 0.28 (CI of the difference -0.309 to -0.021). B2's 0-100 score falls by 18 points on average.

**Cross-day test, report only.** On phone A, the gap in r from a 26 Oct enrolment: p1 A 0.24, B2 1.39, block 1 1.19; p2 A 0.51, B2 0.35. Fault AUC moves by 0.03 or less for most scorers, and A's CIs include 0 for both shooters.

**What to keep in mind:**
- **B2 had the best online arm-fault AUC,** 0.820, above V1 upper (CI of the difference -0.088 to +0.032). The rule compared candidates with A, the default at the time, so B2 didn't enter it. On one camera and one spot per shooter, the legs didn't hurt B2 as on our multi-spot footage. In the session it was the other way: the upper-body scorers beat B2 on both phones.
- **V1 upper runs MotionBERT on every shot,** so the default score wants a GPU; `--scorer upper` (A) needs none.
- **3 online shooters, one view each.** V1 upper also took the session test and passed the Deep rule there, level with A.
- **The knee check is near chance in the session** for the scorers that see the legs (0.51 to 0.56). Online, B2 reaches 0.757, and A and the leg-free scorers are at 0.5 by construction.
- **All faults are synthetic 2D changes.** There is still no real-fault test.

## Freeze, 10 Nov 2026, before the final tests

**From this commit on, no model, setting or candidate changes.** The owner set the freeze for today, two days before the 12 Nov date written
earlier. No score exists yet on the online videos or the 6 Nov session. Full hashes are in `data/pose/frozen_models.json`.

**Poses for every test:** stock `yolo11m-pose` at 1280 px, sha256 `29b17eaf3a3117cb`. The app's Lite
models aren't used in the tests. **Checkpoints:** MotionBERT-Lite `6a6ad0055c7ad50d`; V3-early final `902f079df0a449ef`; V3-aug final `01ea9eacca36de21`.

**Scorers and candidates.** Each is fitted on all 5 SPL players, saved, and loaded only through `frozen.load`, which checks the file's hash and
a fingerprint, the distances of 30 fixed SPL shots. The tests read the 0-100 mappings by the hash below.

| Scorer | Role | Tests | Settings | Saved fit, sha256 | Mapping, sha256 |
|---|---|---|---|---|---|
| B2 | reference | online, session | PCA + Mahalanobis on all 17 joints, 160 components | `d517d4067dc0560d` | `20f4a426f9881880` |
| A | default | online, session | B2 on nose, shoulders, elbows and wrists, centred on the shoulders in every frame, 240 components | `33b62b2be96016c5` | `f0876adf71b57127` |
| block 1 | Deep candidate (session) | online, session | frozen MotionBERT block 1, pooled, 240 components | `832409ecc38fd516` | none |
| B2 + block 1 | report only | online, session | z-scores of B2 (160) and block 1 (240) against the enrolment, equal weights | `26e99c82df0f37c5` | none |
| V1 upper | candidate (online and session) | online, session | frozen MotionBERT block 1 with the legs masked, fixed scale, upper tokens, 240 components | `f494fd832bc6cad0` | `31189dcf7393fdfd` |
| V1 upper + A | candidate (online and session) | online, session | z-scores of V1 upper and A against the enrolment, equal weights; mapping on softplus(z) | `d92db7553a065f79` | `9ef0aee87601f43c` |
| V3-early | candidate (online) | online | MotionBERT with blocks 1-2 fine-tuned on real footage, final model, block 1 upper tokens, 160 components, PCA on real + SPL | `60b5bf17b63138f3` | `0531e4cfac3c36e4` |
| V3-aug | candidate (online) | online | V3-early with geometric augmentation, final model, block 1 upper tokens, 200 components, PCA on real + SPL | `9e1419ccfadfc7a5` | `1e35a888af514a82` |
| A-real | classical control (online) | online | A with its PCA and normal-variation model on real + SPL, 240 components | `e8dd6490e647c397` | `bc93d68f4477f587` |

**Note, 13 Nov:** B2's mapping was frozen with CRLF line endings from the Windows working copy; committed byte-exact on 13 Nov with a
.gitattributes -text rule. Content unchanged; frozen hash unchanged.

**Environment note, 13 Nov.** The export task's install (11 Nov, after the final-test re-run) brought in nncf, which needs numpy below 2.3,
and pip replaced numpy 2.5.3 with 2.2.6. In that environment `frozen.load` refused V1 upper, B2 + block 1, V3-early and V3-aug: their SPL
fingerprints moved. V1 upper's 30 fingerprint distances moved by at most 3.1e-5 (relative 7e-7; 4 of 30 changed at the 4th decimal), and its
0-100 scores on 20 old own adaptation shots by at most 0.00003 points. No test result was computed in that environment. The freeze environment
(numpy 2.5.3, networkx 3.7, the rest unchanged) was rebuilt fresh as `.venv-pose` and pinned in `requirements-pose.lock.txt`: there,
`frozen.load` passes for all 9 scorers, unchanged. The export tools moved to their own environment (`requirements-export.txt`). The app warns at
start if its environment differs from the lock, and Ultralytics' automatic installs are off. The fingerprints also depend on the CPU thread
setting: importing Ultralytics first sets OMP_NUM_THREADS=1, so every thread pool runs one thread. That failed four fingerprints (block 1,
V1 upper, V3-early, V3-aug) and moved V1 upper's distances by up to 2.7e-5 and its scores on 20 old own shots by up to 6e-5 points. Since
14 Nov, `frozen.load` and every frozen fit's scoring run at the freeze's 14 threads and restore the previous count
(`courtvision/pose/threads.py`), so they pass and give the freeze's scores in either import order (`tests/test_pose_threads.py`).

**Choices fixed with the freeze, before any score.**
- **Block 1 uses 240 components,** the median of its 5 validation-chosen counts (160, 240, 200, 240, 240), as A and V1 got theirs. Before this,
  block 1 had no fit on all 5 players. The B2 + block 1 fusion uses B2's 160 and block 1's 240, with equal weights on z-scores.
- **Hands:** the owner gave `hamforfree` right and p1-p4 in the session. The owner's message for `olsino` and `babic` had placeholders, so their hand
  is left, a choice made here: both are filmed side-on facing left, the arm holding the ball is the one nearer the camera, and the detector's
  `side` agrees on 88 of 98 and 99 of 101 real shots. A wrong hand would make their windows invalid.
- **`olsino-021802-0` has no label in the file,** so it isn't a labelled real shot and isn't used. Its ball filter shows no attempt and no rise.
- **Release search:** 0.5 s either side of the candidate's release on every video, which is 15 frames at the session's 30 fps, as before.
- **"Median clean score"** in the one rule is the app's 0-100 score (`spread` norm), the median per shooter, then the mean over shooters, as the drop
  is summarised. **Fault AUC** in both rules is arm faults only.
- **CIs:** 2,000 bootstrap draws, shooters and then shots within each shooter. The cross-day test has 2 shooters and resamples shots only, as
  pre-registered, with 500 draws for the AUC difference and 2,000 for the gap.
- **r isn't defined for the two z-score fusions** (B2 + block 1, V1 upper + A), as for the view-shift test. Their AUC and, for V1 upper + A, the 0-100 score
  are reported.
- **The Deep option:** if several deep candidates pass, the one with the higher mean arm-fault AUC over the two phones is offered.

## Remaining tasks (in order)

Decision after task 9: all deep models so far learned without seeing a fault, and better features
did not help. The comparator (trained on synthetic faults, tested only on held-out fault types) is
brought forward. Own-footage adaptation and Basketball-51 pre-training are postponed.

10. Comparator (leave-one-fault-type-out x leave-one-player-out). Done: below B2.
11. Decision point: **if the comparator does not beat B2 on held-out fault types, modelling is
    frozen: B2 for the score, the best localiser for the deviation map.** Done: frozen with B2 for
    the score and B5-kNN for the map.
10b. Data-scaling and 3D oracle checks (above), then the owner's decision from the table. Done:
    one time-boxed lifter test; the ADOPT rule failed, so the task 10 freeze is final.

Remaining pose tasks (after the final modelling decision):

11. Live pipeline with click-to-select: webcam or video at real speed, streaming ball-free release
    detection, B2 score and B5-kNN deviation map against the player's enrolled profile (`app/pose/`).
    Done.
11b. Make the live pipeline robust for the demo: re-acquire the clicked player by torso colour,
    reviewed enrolment (10 shots, Y/N, outlier flags), consistency score calibrated on SPL
    (`data/pose/score_calibration.json`), identity as a suggestion only, Lite input 960 px for video
    files and 640 px for the webcam. Done.
11c. Make the score meaningful on real footage. Done, in part: see "Task 11c result" below.
10d. Fine-tune a pretrained skeleton backbone (MotionBERT), time box about 2 days. Done: recorded as an
    ablation, see "Task 10d result" below.
10e. Combine models to beat B2 (middle layers, score fusion, view-augmented enrolment), time box 1.5 days.
    Done: no combination qualifies, all recorded as ablations, see "Task 10e result" below.
10g. Upper-body-focused scoring, time box half a day. Done: variant A qualifies and is the app's default score, see "Task 10g
    result" below.
10h. Last attempts at a deep scorer that beats A, time box 1.5 days, see "Task 10h: pre-registration" above. Done before the freeze: no default
    change, candidates recorded in "Task 10h result, before the freeze" below; the online and session tests come after the freeze, by
    "One rule for all candidates".
10i. V3-early with geometric augmentation, time box 8 h, see "Task 10i: pre-registration" above. Done: it joins the online test as a fifth candidate, with no gain over
    V3-early, see "Task 10i result" below.
12. Distil yolo11x-pose into a fine-tuned yolo11n-pose for the Lite live model. Done: the student with
    TrackID3x3 frames qualifies and is now Lite, see "Task 12 result" below.
12b. Online test videos: public free-throw videos of new adult shooters as a locked test set, see "Online test videos" above. Pre-registered 6 Nov;
    used only after the 12 Nov freeze.
12b. (Pose estimators.) Fine-tune Lite and Accurate for generality, with COCO replay, see "Task 12b: pre-registration" above. This shares its number with the
    online test videos line. Done: neither qualifies, so the task 12 Lite and stock Accurate stay, see "Task 12b result, M2" and "Task 12b result, L2"
    below.
12c. (Pose estimators.) M3: Accurate fine-tuned with 60% COCO replay and half M2's learning rate, the third and last pose fine-tune, see
    "Task 12c: pre-registration, M3" above. Done: M3 passes the primary rule and fails score agreement, so it is for pose display and player
    finding only, see "Task 12c result, M3" below.
13. (Optional) temporal keypoint refiner.
14. `pose_03` final evaluation. Models frozen 10 Nov; the final tests are done, see "Final test results, 10 Nov 2026" above. After the online
    re-run (11 Nov, corrected hands), V1 upper is the default, A the classical scorer and V1 upper + A the Deep option.
15. Rehab scalability.
16. ONNX export and dashboard integration. Export done 12 Nov, see "Deployment, 12 Nov 2026" above; the dashboard part is open.

Postponed: pre-training + own-footage adaptation, Basketball-51 pre-training ablation.
Tier 3 if ahead: phone camera.

## Task 11c result (`data/pose/score_diagnosis.json`, `data/pose/live_score_eval.json`)

- The score was already relative to each profile, so the gap to SPL was not a scale problem. With 10 references
  spread over the session, real shots match SPL (r about 1.0); with the first 10 they do not (1.21-2.65).
- Main explanation: shooting spot and view. Keypoint noise, confidence, height alone and release timing were
  ruled out. The spot measure predicts r only weakly per shot, so there is no on-screen warning.
- The score now divides by the enrolment median + 1 robust SD (`--score-norm median` keeps the earlier score).
  SPL stays at clean 80, medium faults 46. Later real shots: 5 / 38 / 72 before, 6 / 45 / 82 after.
- **Open problem for `pose_03`:** the own-footage target "injected 2D faults still flagged" is not met.
  On later real shots the 2D faults drop the score by at most about 5 points (AUC 0.47-0.64), against 42-60
  points at the same sizes on SPL. Normal variation in multi-spot practice is about as large as the faults.
  Fixing this would reopen the modelling freeze, so it needs its own decision.

## Task 10d result (`pose_02` section 6.2, `data/pose/motionbert_generalisation.json`, `data/pose/motionbert_fault_retention.json`)

**Question.** Does a backbone pretrained on large-scale motion data give features that are less sensitive to viewing
angle while staying sensitive to form faults? The answer here is no: its 3D output is much better than our lifter's,
but the score is not less sensitive to view.

**Rule, fixed before any result.** MotionBERT becomes a selectable "Deep" scorer only if it is within 0.02 of B2 on SPL
random cameras, and either has a higher fault AUC than B2 at each of 20, 30 and 45 degrees or a higher fault AUC on own
footage. The app's default does not change either way.

**Result: it fails both parts, so it is an ablation.** There is no `--scorer motionbert` flag, and B2 stays the default.

| Check, best variant (frozen, B2 on its 3D output) | MotionBERT | B2 | Needs |
|---|---|---|---|
| SPL random cameras, mean AUC | 0.733 | 0.765 | at least 0.745 |
| SPL fixed camera, mean AUC | 0.839 | 0.830 | not in the rule |
| Fault AUC at 20 / 30 / 45 degrees | 0.811 / 0.772 / 0.721 | 0.828 / 0.791 / 0.740 | above B2 at each |
| Clean r at 20 / 30 / 45 degrees | 1.81 / 2.45 / 3.47 | 1.66 / 2.20 / 2.98 | not in the rule |
| Own-footage fault AUC | 0.523 | 0.535 | above B2 |

- **Fine-tuning did not help.** On random cameras the best fine-tuned variant is `mb-masked` pooled at 0.713, against 0.733
  for frozen, and it was the most view-sensitive MotionBERT variant tested. `mb-lift-canonical`, an addition aimed at the
  view question, reached 0.671 at best. One seed only, as no variant beat the best frozen one.
- **The 3D output beats our lifter.** On leave-one-fault-type-out queries, frozen scores 0.823 fixed and 0.721 random,
  against 0.728 and 0.657 for the lifter and 0.809 and 0.744 for B2.
- **The 47-72% quoted for the lifter in task 10b overstates what it keeps.** That measure averages over all joints, so
  jitter on every joint counts as kept fault. On the fault's own joints the lifter keeps 22-26% of arm faults and 67% of
  timing shift, and frozen MotionBERT keeps 73-83%. Reduced knee bend cannot be read this way, because root-relative
  coordinates remove most of it; on the all-joints measure frozen keeps 39% and the lifter 103%.
- **Own footage does not separate the models.** The difference from B2 is -0.012 (CI -0.037 to 0.003) on 66 later shots
  from 3 recordings, and both are close to chance. The open problem from task 11c stays open.
- **Localisation does not replace B5-kNN.** On random cameras frozen dense has a joint hit of 0.47, against 0.69 for B5-kNN.
- **Latency is not the obstacle.** One 48-frame window takes 6.3 ms on GPU and 38.3 ms on CPU, plus 0.1 ms for the adapter.

## Task 10e result (`pose_02` section 6.3, `data/pose/combined_models.json`)

**Rule, fixed before any result.** A combination counts as better than B2 only if the CI of its own-footage difference
from live B2 is not entirely below 0, and either it is at least 0.01 above B2 on SPL random cameras (leave-one-fault-type-
out) or at least 0.03 above B2's fault AUC at 30 and 45 degrees, in both directions of the turn.

**Result: no combination qualifies, so all are ablations.** There is no new app flag, and B2 stays the default.

| Model | LOFO random (needs 0.754) | +30 / +45 (needs 0.821 / 0.770) | -30 / -45 (needs 0.810 / 0.760) | Own AUC | CI of difference from B2 |
|---|---|---|---|---|---|
| B2 | 0.744 | 0.791 / 0.740 | 0.780 / 0.730 | 0.537 | |
| Block 1 alone | **0.766** | 0.816 / 0.765 | **0.825 / 0.776** | 0.520 | -0.038 to -0.007 |
| B2 + block 1, equal | **0.763** | 0.808 / 0.756 | 0.804 / 0.752 | 0.526 | -0.028 to -0.001 |
| B2 + block 1, validation weight | **0.760** | 0.804 / 0.753 | 0.800 / 0.749 | 0.525 | -0.027 to -0.003 |
| B2 + 3D output, equal | 0.734 | 0.787 / 0.739 | 0.780 / 0.734 | 0.531 | -0.022 to 0.008 |
| B2 + 3D output, validation weight | 0.743 | 0.793 / 0.744 | 0.785 / 0.738 | 0.530 | -0.023 to 0.002 |
| Views, best on SPL (`nearest`) | 0.722 | 0.797 / 0.748 | 0.785 / 0.732 | 0.541 | -0.013 to 0.022 |
| Views, `min` | 0.744 | 0.795 / 0.747 | 0.784 / 0.731 | 0.537 | -0.002 to 0.000 |

- **Known hand.** Offline own windows now use the player's hand. 11 of 100 shots get a new release (median -1 frame,
  once -25), none is lost, and B2's own-footage AUC moves from 0.535 to 0.537. The task 10d own-footage numbers above
  used the earlier windows. `data/pose/score_diagnosis.json` stays as the record of task 11c.
- **Block 1, the first MotionBERT layer, is the one real gain, on SPL view shift only.** All 5 players gain at 30 and 45
  degrees, both directions, with the CI above 0 even with players resampled. Its LOFO gain does not hold up the same
  way: P0003 gains 0.102, and without them the mean gain is 0.002. On own footage it is below B2.
- **A close call.** Against B2 fitted on the same 5 folds (own AUC 0.532), B2 + block 1 at equal weights has a CI of -0.013
  to 0.001, which would pass. The rule was fixed on live B2 before the result, so this does not change the decision.
- **MotionBERT flattens depth for a shooter seen from behind.** The shooting wrist is on average 0.72 torso lengths in
  front of the hips, and MotionBERT puts it at 0.06. Views rendered from it are barely closer to the true view than no
  rendering. Rendered from the true 3D, `min` reaches 0.808 / 0.770 and 0.805 / 0.763, so a better lifter would help,
  but not by a large margin. Views do not absorb faults.
- **The open problem from task 11c stays open.** Every model is near chance on own footage (0.52-0.54), so a gain on
  SPL's virtual cameras does not reach it. The recording-session test remains the final check.

## Task 10g result (`pose_02` section 6.4, `data/pose/upper_body.json`, `data/pose/score_calibration_upper.json`)

**Decision:** variant A (B2 on nose, shoulders, elbows and wrists, centred on the shoulders in every frame, 240 components) qualifies under the rule fixed before any result, and it is the app's default score, provisional until the session test. `--scorer b2` keeps the earlier score. B2 still serves identity and enrolment outlier flags. As the rule says, the app names the most different joint mainly among the upper-body joints, and A joins the session scorers. The rule also asked for a legs bar: it exists, but the owner hid it by default (`--show-legs`), as it reads 0 on normal multi-spot shots and has no evidence behind it.

| Variant | Own AUC, arm faults | Gain on live B2 (CI) | SPL random, non-knee | SPL random, knee bend | Qualifies |
|---|---|---|---|---|---|
| B2 | 0.537 | | 0.779 | 0.710 | |
| Block 1 | 0.521 | -0.017 (-0.038 to -0.007) | 0.775 | 0.738 | |
| **A: upper body** | **0.612** | **+0.075 (+0.049 to +0.099)** | 0.938 | 0.500 | **Yes** |
| B: 0.8 upper + 0.2 lower | 0.579 | +0.042 (+0.019 to +0.068) | 0.923 | 0.638 | No, gain below 0.05 |
| C: block 1, upper tokens | 0.542 | +0.005 (-0.015 to +0.021) | 0.791 | 0.689 | No |
| D: A + C | 0.575 | +0.038 (+0.022 to +0.060) | 0.907 | 0.619 | No, gain below 0.05 |

At 45 degrees of view shift, in the two directions, AUC is B2 0.740 and 0.730, block 1 0.765 and 0.776, A 0.841 and 0.829, B 0.869 and 0.848, C 0.745 and 0.754, D 0.840 and 0.835.

**What to keep in mind:**
- **SPL overstates A.** It keeps 240 components, 99.9998% of the variance, and the last ones magnify details of noiseless mocap. With keypoint noise of 0.01, non-knee AUC falls to 0.762 (B2 0.771); at 0.03, to 0.554 (B2 0.711). The view-shift numbers are on the same clean data.
- **Own footage points the other way.** Components chosen under noise (median 80, added before own footage was scored, not eligible) hold up on noisy SPL (0.815, 0.753) but reach only 0.565 on own footage. This isn't explained.
- **The own test favours these variants by construction:** both faults are synthetic arm changes in 2D. It says nothing about real faults. AUC 0.61 is still weak, on 66 later shots, with 4 eligible variants.
- **Lower r may not be a real gain:** 1.27, 1.32, 1.23 against B2's 3.14, 1.65, 1.25, but with 240 whitened components distances may be dominated by small details in every shot.
- **Centring every frame wasn't what helped:** centring once at release reaches 0.617 on own footage.
- **The legs bar often reads 0 on normal multi-spot shots** (median 0, 0, 12), as lower-body variation goes beyond enrolment. This matches task 11c, but a bar at 0 looks like a fault.
- **Knee bend is at exactly 0.5 for A.** Only the legs bar can show it.
- **The rule's own-footage faults, not the score's use,** decided this: scores on later own shots rise from medians of 6, 45, 78 to 74, 70, 78, which isn't by itself evidence of a better score.

## Task 10i result (`pose_02` section 6.5, `data/pose/deep_adapted.json` under `v3_aug`)

**Decision:** V3-aug passes the bar and joins the online test as a fifth candidate under "One rule for all candidates", so the report states that 5 were compared. It shows no gain over V3-early. No score was computed on the 6 Nov session or the online videos, and they weren't read.

A 2-player check: test players P0001 and P0002, one seed, with V3-early and frozen block 1 scored on the same players.

| Same 2 players | SPL random, non-knee | SPL random, all faults | 45 degrees, each way |
|---|---|---|---|
| Frozen block 1 | 0.805 | 0.782 | 0.780 / 0.833 |
| V3-early, block 1, upper tokens | 0.775 | 0.749 | 0.760 / 0.762 |
| **V3-aug, block 1, upper tokens** | **0.777** | 0.750 | 0.758 / 0.761 |

The bar is block 1 minus 0.03, so 0.775, and V3-aug clears it by 0.002. The 5-player bar of 0.745 is reported only. Through the 2-fold path, V3-early and block 1 reproduce their saved per-player AUC exactly (0.7541 and 0.7435, 0.7583 and 0.8052).

**What this does and doesn't show:**
- **Augmentation changed almost nothing:** +0.001 on non-knee AUC, level per fault and across views. It doesn't support overfitting as the reason V3-early lost to frozen block 1. Part of that loss may come from the PCA mix, as A-real suggests, and the two weren't separated.
- **V3-aug is nearly a duplicate of V3-early,** so the fifth comparison adds little new information.
- **The margin depends on the players.** P0002 carries most of block 1's lead, and P0001 is level.
- **Only rotation, time jitter and mirroring reached the model,** as stated before training, and mirroring shows an arm side that scoring never sees. One setting was tested, not augmentation in general.
- **Held-out loss shows no clear change:** best validation 0.0208, 0.0220 and 0.0223 on folds 0, 1 and final, against V3-early's 0.0196, 0.0236 and 0.0209.

**Its 0-100 mapping** (`data/pose/score_calibration_v3-aug.json`) rests on 2 players. Nested, each player's mapping comes from the other one alone: clean / medium faults 75.6 / 39.0 on a fixed camera and 69.9 / 33.8 on random cameras, where the procedure aims at 80 / 40. The mapping for the online test uses both players, but it's rougher than the other candidates', which matters for the 5-point rule.

**Final model:** runs through the whole scoring path on 3 old own recordings, 172 shots, and only the counts are saved. **Runs:** 3 trainings, 1.3 h; evaluation and mapping 0.7 h.

## Task 10h result, before the freeze (`pose_02` section 6.5, `data/pose/deep_last.json`, `data/pose/deep_adapted.json`)

**Decision:** no variant changes the default before the freeze, and A stays. V1's and V2's default rule needed an own-footage AUC of at least 0.642, and the best reached 0.601. The 4 candidates can still change the default, but only on the online test after the freeze, by "One rule for all candidates" above. No score was computed on the 6 Nov session or the online videos, and the online videos weren't read.

**Candidates, recorded before the freeze:**
- **Session and online tests:** V1 upper tokens (`v1-upper`) and V1 upper tokens + A (`fusion`).
- **Online test:** V3-early, block 1, upper tokens (`v3-early-b1-upper`), the only V3 candidate.
- **Online test, classical control:** A-real.
- **Out:** V1 all tokens, V2, V3-late, V3b, and every scoring not chosen on the SPL validation players.

V1, V2 and fusion. All are fitted on SPL only. "Noise 0.01" is SPL random, non-knee.

| Variant | Own AUC, arm faults | Difference from A (CI) | SPL random, non-knee | Noise 0.01 | 45 degrees, each way | Result |
|---|---|---|---|---|---|---|
| A | 0.612 | | 0.938 | 0.762 | 0.841 / 0.829 | Default |
| V1, all tokens | 0.572 | -0.040 (-0.063 to -0.011) | 0.864 | 0.791 | 0.780 / 0.758 | Out, more than 0.03 below A |
| **V1, upper tokens** | 0.583 | -0.029 (-0.052 to +0.001) | 0.867 | 0.798 | 0.780 / 0.761 | **Candidate** |
| V2: body frame | 0.545 | -0.067 (-0.095 to -0.043) | 0.789 | 0.776 | 0.730 / 0.725 | Out, more than 0.03 below A |
| **V1 upper tokens + A** | 0.601 | -0.011 (-0.024 to +0.009) | 0.915 | 0.805 | 0.823 / 0.810 | **Candidate** |

V3 and A-real, with the bar at 0.745 (block 1's 0.775 minus 0.03). They use all own footage, so they have no own-footage result.

| Variant | SPL random, non-knee | SPL random, all faults | 45 degrees, each way | Result |
|---|---|---|---|---|
| Block 1, frozen | 0.775 | 0.768 | 0.765 / 0.776 | Reference |
| Block 1 upper tokens, frozen (10g C) | 0.791 | 0.771 | 0.745 / 0.754 | Reference |
| **V3-early, block 1, upper tokens** | 0.748 | 0.737 | 0.748 / 0.730 | **Candidate, clears the bar by 0.003** |
| V3-late, all tokens | 0.683 | 0.689 | 0.692 / 0.679 | Out, below the bar |
| V3b | 0.552 | 0.589 | 0.530 / 0.482 | Out, below the bar |
| A-real | 0.831 | 0.765 | 0.758 / 0.753 | Control |

Scorings not chosen, and not eligible: V3-early block 1 all tokens 0.712, block 2 all tokens 0.652, block 2 upper tokens 0.689; V3-late upper tokens 0.730.

**Score mappings** (`data/pose/score_calibration_<key>.json`), from A's procedure on SPL, for the 5-point rule after the freeze: `v3-early-b1-upper`, `a-real`, `v1-upper` and `fusion`. Nested medians, clean / medium faults, fixed camera: A 79.5 / 38.2, V1 upper tokens 79.1 / 40.2, V1 upper tokens + A 80.1 / 42.9, V3-early 79.6 / 45.7, A-real 78.9 / 41.1. The fusion's distance is softplus(z), as "One rule for all candidates" explains.

**A-real under noise, report only.** On SPL random cameras, non-knee faults, at keypoint noise 0.01: A-real 0.751, A 0.762. A through the same code gave 0.9383 clean and 0.7622 at noise 0.01, as saved in task 10g. So A-real's lower clean figure isn't only A's inflation: it is slightly below A under noise too.

**V3-early's final model** runs through the whole scoring path: fitted on all 5 SPL players with the real + SPL mix, enrolled and scored to 0-100 through `live.FormScorer` with its mapping, on 3 old own recordings, 172 shots. Only the counts are saved. It trained on that footage, so no score from it means anything.

**Runs.** All 5 folds and a final model for each of the 3 trained models, plus one all-SPL v2 pre-training, so no variant dropped to 2 folds or was skipped. Training took 4.6 h (V3-early 2.6 h, V3-late 0.9 h, V3b 1.0 h), evaluation of V1, V2 and fusion 1.1 h, of V3 and A-real 4 h, and the mappings 0.5 h. The work finished about 11 h into the 36 h box. Data: 1,562 windows of 959 shots, with 603 A/B pairs (241 solo, 362 group).

**What this does and doesn't show:**
- Removing the legs helped: V1 upper tokens beats block 1 (0.520) and B2 (0.537, CI above 0). It wasn't enough. It ties A on elbow flare and loses on short follow-through (-0.059, CI below 0), and fusion shows no gain on A.
- The V1 and V2 SPL bar compares their clean AUC with A under noise, as the rule says. They also hold up better than A at noise 0.01.
- Fine-tuning lost ground on SPL, as in task 10d: V3-early is 0.043 below the same scoring frozen, and it isn't better across views. Passing the bar only shows it hasn't badly forgotten mocap. The online test is the first evidence on whether real footage helped.
- Part of that drop may come from the PCA and not the weights: A-real changes only its PCA and normal-variation model, and it falls from 0.938 to 0.831 on clean SPL. V3 used the same mix, and the two effects weren't separated. A's 0.938 is inflated (task 10g), and under noise 0.01 the two are close: A-real 0.751, A 0.762.
- One seed, 3 online shooters, synthetic faults, and unlabelled group pairs whose shooting hand is unconfirmed, as stated in the pre-registration.

## Post-M3 task result: M3 in the V1 upper chain (`pose_03` section 8, `data/pose/m3_chain.json`)

**Result: no evidence that M3 helps.** On the old own development shots, V1 upper's arm-fault AUC is 0.570 on M3's poses and 0.583 on stock
Accurate's. The difference, M3 minus stock, is -0.012, with a 95% paired CI of -0.034 to +0.008, so its lower bound isn't above 0. Scoring stays
stock Accurate, then V1 upper, as it would whatever the result. This is development data, not an independent test.

| Frozen scorer, raw distance | Stock Accurate chain | M3 chain | M3 minus stock (95% CI) | Role |
|---|---|---|---|---|
| **V1 upper** | 0.583 | 0.570 | -0.012 (-0.034 to +0.008) | **The rule: M3 doesn't help** |
| A | 0.612 | 0.626 | +0.014 (-0.015 to +0.041) | Reference |

**Shots.**
- Each pose model made 100 of the 102 labelled shots usable, the same 100, so no shot was dropped from either chain.
- Enrolment, after B2's outlier flags on the stock chain: 8, 9 and 9 shots for 01 navy, 01 red and 02 red.
- Later shots scored: 25, 15 and 26 (66 in all).

**Reported, not deciding:**
- V1 upper per group, stock against M3: 01 navy 0.605 and 0.572, 01 red 0.614 and 0.590, 02 red 0.530 and 0.549.
- V1 upper per fault: elbow flare 0.570 and 0.565, short follow-through 0.595 and 0.575.
- A per fault: elbow flare 0.569 and 0.610, short follow-through 0.655 and 0.641.
- **Reproduction:** the stock chain reproduces the recorded own-footage AUCs exactly, 0.583 for V1 upper and 0.612 for A. The stock windows
  rebuilt by the path M3's windows take differ from the stored ones by at most 1.2e-7.

**What to keep in mind:**
- M3's better court poses don't carry over to V1 upper's arm-fault detection on these shots. Why wasn't tested. Task 12c found that M3
  also shifts the scores.
- A's small gain on M3 has a CI that includes 0, and A isn't part of the rule.
- One run on development data with synthetic 2D faults. M3 trained on teacher labels of frames from some of these shots.

## Task 12c result, M3 (`pose_03` section 8, `data/pose/generality_results.json`, `data/pose/m3_agreement.json`)

**Decision:** M3 qualifies as "Accurate (fine-tuned)" under the primary rule: it passes COCO AP and Outdoor. It fails the secondary rule, so it
may be used for pose display and player finding only, with no enrolment and no score. The frozen scorers keep stock Accurate poses. Offering M3
in the app is a separate task, as pre-registered. This was the last pose fine-tune. M3's weights aren't committed: `generality-m3-960.pt`, sha256
`0e2023b92c579165dae99732629719eeb3f6797492dca9c74ded7fc6420c0155`.

| Check, fixed before any training | Stock Accurate, 1280 px | M2, 1280 px | M3, 1280 px | Needed | M3 passes |
|---|---|---|---|---|---|
| COCO val AP | 0.384 | 0.348 | 0.381 | at least 0.354 | Yes |
| Outdoor PCK at 0.1 | 0.792 | 0.936 | 0.940 | CI of difference above 0: +0.118 to +0.177 | Yes |
| Score agreement with stock Accurate, pooled Spearman, V1 upper (66 shots) | | | 0.793 | at least 0.9 | **No** |
| The same, V1 upper + A (66 shots) | | | 0.762 | at least 0.9 | **No** |

Other results, reported, not deciding. Stock Accurate, M2 and M3 at 1280 px:
- **TrackID:**
  - PCK at 0.1: Indoor 0.586, 0.910 and 0.910; Drone 0.608, 0.914 and 0.935.
  - M3's paired differences against stock have CIs above 0 on every subset, for PCK and found rate.
- **COCO:**
  - Keypoints only: 0.565, 0.511 and 0.560.
  - Box AP: 0.484, 0.602 and 0.627.
  - At 960 px, M3 reaches 0.411, against stock's 0.435 and M2's 0.376.
- **Agreement with the teacher:**
  - Own validation: 0.981, 0.982 and 0.985.
  - Indoor: 0.646, 0.793 and 0.787.
  - Outdoor: 0.890, 0.957 and 0.957.
  - Basketball-51's unseen games: 0.346, 0.564 and 0.571.
- **Jitter, on 16 still windows:** 0.0035, 0.0029 and 0.0031.
- **Score agreement per group, V1 upper / V1 upper + A:**
  - 01 navy: 0.714 / 0.552;
  - 01 red: 0.829 / 0.668;
  - 02 red: 0.968 / 0.951.
- **Score levels:** M3's scores sit below stock Accurate's, by 17.3 points on average for V1 upper and 12.3 for V1 upper + A. For 01 navy the
  gap is 31 points on average.
- **Shots in own validation blocks only (29):** pooled Spearman 0.834 and 0.825.
- **Max, for comparison (post-freeze task A):** 0.858 and 0.788.

**What to keep in mind:**
- **More replay and a lower learning rate removed M2's COCO loss and kept the court gain.** COCO AP is 0.381, against M2's 0.348 and 0.003 below
  stock. On TrackID, M3 is level with M2 on Indoor (0.910) and above it on Outdoor and Drone.
- **Better poses don't give the same scores.** The frozen fits and mappings were made on stock Accurate's keypoints. M3 places joints slightly
  differently, which lowers the scores and reorders the shots of two of the three groups. The secondary rule exists for exactly this.
  Scoring with M3 would need the scorers refitted on its keypoints, which the freeze doesn't allow.
- **Limits:**
  - One seed.
  - The agreement shots partly overlap M3's training frames (teacher labels). The validation-block subset gives the same answer.
  - Validation was still rising slowly at epoch 50: 0.687 at epoch 33 and 0.695 at epoch 50, pose mAP 50-95 on the 12b validation set.

**Runs.**
- **Training resumed once.** Training hung at epoch 34 while Windows' desktop compositor (dwm.exe) held about 10 GB of GPU memory. It was
  stopped, the PC restarted, and it resumed from `last.pt` at epoch 34 with the same settings. The epoch-keyed COCO draws give the resumed run
  the same images as an uninterrupted one.
- **Evaluation interrupted by a PC crash on 17 Nov, twice; re-run from the start, no results had been reported.**
  - The cause was PyTorch's cached GPU memory growing past the card's 16 GB in COCO validation at 1280 px.
  - The completed run made only speed and memory changes, which don't change results:
    - PyTorch capped at 13 GB of GPU memory, with memory freed between steps;
    - one model per process;
    - 2 data loader workers instead of 4;
    - video frames in batches of 4 instead of 16.
  - Validation kept batch 8 at 1280 px and 16 at 960 px, as stock and M2 were measured. Ultralytics pads each validation batch to its largest
    image, so a smaller batch would change the padding of 84 COCO images.
  - Every earlier entry in the results files is unchanged.

## Task 12b result, M2 (`pose_02` section 7.1, `data/pose/generality_results.json`)

**Decision:** M2 doesn't qualify, so stock Accurate stays, and isn't joined by an "Accurate (fine-tuned)" option. It passes Outdoor and fails COCO AP. The pre-registered scorer tests keep stock Accurate poses either way. M2's weights aren't committed: `generality-m2-960.pt`, sha256 `af21a117bd1243b67c8b1e81b624d51a62d19e1f024d0778536ab35545e04595`.

| Check, fixed before any training | Stock Accurate, 1280 px | M2, 1280 px | Needed | Passes |
|---|---|---|---|---|
| COCO val AP | 0.384 | 0.348 | at least 0.354 | **No** |
| Outdoor PCK at 0.1 | 0.792 | 0.936 | CI of difference above 0: +0.115 to +0.173 | Yes |

Other results, stock Accurate against M2 at 1280 px. TrackID PCK: Indoor 0.586 and 0.910, Drone 0.608 and 0.914, with the CI of every paired difference above 0. COCO keypoints only: 0.565 and 0.511. COCO box AP: 0.484 and 0.602. Agreement with the teacher: own validation 0.981 and 0.982, Outdoor 0.890 and 0.957, Basketball-51's unseen games 0.346 and 0.564. Jitter: 0.0035 and 0.0029, the steadiest of all models. Replay: 16 of 21 with a click and automatically, with no lost player; section 7's stock Accurate reached 18 on another day, so it isn't like for like, and replay isn't in M2's rule.

**What to keep in mind:**
- **On court scenes M2 is the best model so far,** and the cost is again on COCO's joints, not on finding people.
- **Input size matters on COCO,** where images are about 640 px: both Accurate models score better at 960 px (stock 0.435, M2 0.376) than at 1280 px. The rule compared them at 1280 px, the app's size.
- **It didn't stop early:** validation was still rising slowly at epoch 50. 50 epochs took 10.3 h. One seed.
- **A memory bug was fixed in `pose_eval.clip_detections`:** a cached clip's arrays were read from the file again for every frame, and each frame's slice kept that full copy alive. Larger detectors ran out of memory in the jitter step. Results of the models measured before are unchanged.

## Task 12b result, L2 (`pose_02` section 7.1, `data/pose/generality_results.json`, `data/pose/live_replay_12b.json`)

**Decision:** L2 doesn't qualify, so the task 12 Lite stays. It passes Outdoor and Drone by a wide margin and fails COCO AP and click recall. M2 is in "Task 12b result, M2" above. L2's weights aren't committed: `generality-l2-960.pt`, sha256 `d7a76ae67da62018c2fbf4f3c994ea35cad9591f336d87404d908328d3be416e`.

| Check, fixed before any training | Stock Lite | Task 12 Lite | L2 | Needed | Passes |
|---|---|---|---|---|---|
| COCO val AP, 960 px | 0.345 | 0.004 | 0.291 | at least 0.315 | **No** |
| Outdoor PCK at 0.1 | 0.117 | 0.344 | 0.890 | CI of difference not entirely below 0: +0.526 to +0.566 | Yes |
| Drone PCK at 0.1 | 0.018 | 0.002 | 0.717 | CI above 0: +0.653 to +0.776 | Yes |
| Drone found rate | 0.023 | 0.012 | 0.934 | CI above 0: +0.888 to +0.952 | Yes |
| Click recall, 1080p, median of 3 | | 13 of 21 | 2 of 21 | at least 13, at 25 FPS | **No** (30.0 FPS) |

Other results. Indoor PCK: Lite 0.865, L2 0.837. Agreement with the teacher on own validation: stock 0.803, Lite 0.953, L2 0.897; on Outdoor validation 0.387, 0.188, 0.816; on Basketball-51's unseen games 0.238, 0.001, 0.466. Jitter: stock 0.0069, Lite 0.0029, L2 0.0035, Accurate 0.0035, on 16 still windows. Automatic recall: Lite 13, L2 10. At 640 px, L2 reaches 10 with a click and 14 automatically.

**What to keep in mind:**
- **Replay fixed what it was meant to fix.** The Lite is at 0.004 on COCO and 0.002 on Drone, and L2 is at 0.291 and 0.717, above stock Accurate's 0.608 on Drone. Outdoor is flattered by same-setting training videos, and Drone and COCO are the fairer checks.
- **The rule's COCO number has a flaw, found after L2's result.** The labels keep people with no keypoints as boxes, which is right for training. Ultralytics' pose metric can't match them, so 2,997 of 9,349 labelled people count as missed, while COCO's own evaluation ignores them. That's why stock reads 0.345 and not its published 0.50. The rule stays on the number it fixed, and a sensitivity row, keypoints only, gives stock 0.508, reproducing the published figure. L2 is 0.429 there, a gap of 0.079, so the failure holds and is wider.
- **The click failure is a tracking loss.** In all 3 runs L2 catches 2 shots, loses the clicked player at 32.3 s and doesn't get them back. It loses nobody in automatic mode. The 640 px student of task 12 failed the same way. The cause in the engine wasn't investigated.
- **What fine-tuning cost on COCO is mostly joints:** box AP stays close to stock's.
- **Validation was still rising at epoch 50,** and a longer run wasn't tested. One seed.

**Data and runs.** 20,428 scene images and 13,619 COCO images each epoch, from 55,599. Own 8,916, Indoor 1,272, Outdoor 7,240, Basketball-51 3,000. Validation by video or game, and own footage by task 12's time blocks. 50 epochs took 3.5 h. COCO is kept outside the repository in `COURTVISION_COCO`, because the project folder is in a synced folder. One commit beyond the planned three records the rule before any training.

## Task 12 result (`pose_02` section 7, `data/pose/distill_results.json`, `data/pose/live_replay_12.json`)

**Decision:** `own+trackid` (960 px) is the app's Lite model, and stock yolo11n-pose stays behind `--model lite-stock`. `own` is an ablation. Weights are not committed: `distill-own-trackid-960.pt`, sha256 `2aff9b54a2db6395d6a26c51e9265cd0cb29f23d5b773e0ba7f07237044df856`. Without the file the app warns and uses stock.

| Check, fixed before any result | Stock | `own` | `own+trackid` |
|---|---|---|---|
| PCK at 0.1 on TrackID3x3 test, mean of Indoor and Outdoor | 0.162 | 0.158 | 0.605 |
| Paired CI of the difference, images (2 s blocks) | | -0.008 to +0.001 (-0.024 to +0.018): **fails** | +0.437 to +0.449 (+0.417 to +0.472) |
| Click recall, 960 px on the 1080p clip, 3 runs | 9, 9, 9 | 14, 14, 14 | 13, 13, 13 |
| FPS | 30.0 | 30.0 | 30.0 |

**Data:** own training 8,916 frames, validation 2,199 (time blocks, including the replay clip); TrackID Indoor S6 training 1,477. Test: 6 Indoor clips (S4, S5), Outdoor `IMG_0104` (all of it), Drone as extra. All replay runs are at 1080p, at the owner's instruction; task 11b's were at 4K, so they are not like for like.

**What to keep in mind:**
- **Indoor is inflated.** Test clips are the same setting as the S6 training clips, and the nano student beats the teacher there (0.865 against 0.642) only by finding more players: 98% against 70%, with the same joint accuracy as Accurate once found. Outdoor is the fairer test: 0.344 against stock's 0.117, finding 51% against 14%.
- **The gain is on small and middle players.** On Outdoor's largest third, stock is slightly better (0.347 against 0.304). Joints of people found are less exact than Accurate's (0.68 against 0.96).
- **The replay gain is not proven:** 5 shots gained and 1 lost, exact sign test p = 0.22 on 21 shots.
- **It generalises worse to a new view:** Drone 0.002, against 0.018 for stock and 0.154 for `own`.
- **Keypoints got steadier:** jitter 0.0029 against stock's 0.0069 and Accurate's 0.0035, on only 16 still windows.
- **B2 agreement with Accurate is mixed:** validation-block Spearman 1.00, 0.81, 0.99 against stock's 0.94, 0.92, 0.65, with 8-11 shots each.
- **Hip and knee confidence fell,** as expected from visibility 0 on TrackID frames: 0.85 and 0.81 against stock's 0.99 and 0.98 on Outdoor. All 96 own shots stayed usable.
- **The student trained at 640 px is not used (not in the rule).** On TrackID it beats the 960 weights run at 640 on Outdoor (0.224 against 0.077). In the replay it reaches 14/21 automatically, but only 2/21 with a click (one run), as it lost the player. The webcam stays on the 960 weights at 640 px (13/21 in both modes). sha256 of all three students are in `data/pose/distill_results.json`.
- **Validation labels come from the teacher,** so mAP measures agreement with it. Neither student stopped early (both ran 100 epochs), and validation was easy from epoch 1.
- **Indoor sessions may share players,** and the data doesn't say. `basket_S5T5_post` has noisier labels than the other clips.

## Recording-session test (pre-registered 5 Nov, before any session footage exists)

**Update, 6 Nov: written after filming and before any score exists, and revised the same day.** The 6 Nov recording has normal
shots from 2 phones and no acted faults, so the tests of 5 Nov can't run on it. When this was written, no form score, identity result or model
comparison existed on this footage, and no shot had been extracted from it. Two frames had gone through a pose model, only to
check orientation. Labelling will show the footage by eye, but no score.

The 6 Nov recording supports only:
1. **The angle test on normal shots**, below.
2. **Tracking checks** on the multi-player videos.

The angle test:
- **Scorers:** B2, block 1, the fusion and upper-body variant A of task 10g, frozen as described below, plus any variant adopted by 12 Nov.
  Task 10h adds its frozen candidates, V1 upper tokens and V1 upper tokens + A. A stays the app's default, provisional until this test is
  reported.
- **Shots:** labelled real shots, all normal. Recordings run in order of start time (`recorded_utc` in
  `data/pose/session_20261106_manifest.csv`), so enrolment comes from the individual recordings if a shooter has 10 labelled
  shots there.
- **Enrolment:** each shooter's first 10 usable labelled normal shots from phone A, with no outlier review.
- **Scored:** their later normal shots from phone A and phone B, clean, and with the 2D synthetic faults injected into those
  same later shots on both phones: elbow flare 15 and 20 degrees, short follow-through 0.6 and 0.8.
- **Clean-score drop:** for each shot, the increase in relative distance from phone A to phone B. Relative distance r is the
  scorer's distance divided by the median leave-one-out distance of the enrolment shots, as in the view-shift test of `pose_02`
  section 6.2. Only B2 has a 0-100 mapping, so r puts all scorers on one scale. B2's drop on the 0-100 score is reported as well.
- **Fault AUC:** on phone A and on phone B, clean later shots against the same shots with a fault, over the 2 faults at 2 sizes.
  Mean over shooters of each shooter's AUC.
- **Summary:** per scorer. The drop is the median per shooter, then the mean over shooters. CIs are 95% bootstrap, paired against
  B2, with shooters resampled and then shots within each shooter.
- **Rule, replaced 7 Nov before any scoring on this footage, as A is now the default.** The eligible deep candidates are V1 upper tokens,
  V1 upper tokens + A, and block 1. A candidate becomes a selectable "Deep" option in the app, not the default, if it is not worse than A on
  phone A and on phone B: the CI of the difference from A isn't entirely below 0. For this rule, CIs are paired against A. A and B2 are the
  references, and the B2 + block 1 fusion stays in the test as report-only. This replaces the "beats B2" wording of 6 Nov. Task 10g
  has its own, separate rule for the default score.
- **Knee check, added 6 Nov before any scoring on this footage. Report-only.** The same later shots on both phones, with a 2D lower-body
  fault: reduced knee bend at fractions 0.45 and 0.6, the two largest sizes of the SPL fault. In the load phase of `faults.PHASES`, with
  the same ramp, feet stay planted and, for each leg, the knee is blended by the fraction towards the straight line from hip to ankle,
  and the hip is blended away from the ankle towards a straight leg of thigh + shank length, both in image space. Fault AUC per phone and
  scorer, as above. Joints above the hips don't move, so upper-body variant A, which has no leg joints, is at exactly 0.5 by construction:
  the number that measures A's trade-off is what B2, block 1 and the fusion reach on the same shots.
- **Keypoints:** as below, `yolo11m-pose` at 1280 px. Lite poses are saved for this footage, but they aren't part of this test.
- **Needed first:** each shooter's shooting hand, for `release.own_shot_release`.

**The cross-day test, pre-registered 6 Nov before any scoring on this footage.** The owner linked two session shooters to the earlier
recordings: p1 is navy and p2 is red (`data/pose/session_20261106_players.csv`; both match the hands on record). The earlier footage
is from 26 Oct, 11 days before the session, so this asks whether a profile enrolled on one day still works on another. p3 and p4
have no earlier footage and aren't in this test.
- **Scorers:** the same as the angle test. Keypoints as below: `yolo11m-pose` at 1280 px, known hand, `release.own_shot_release`.
- **Enrolment on old footage:** the first 10 usable shots of each own group in `score_diagnosis.players`: 01 navy, 01 red and 02 red.
  Adaptation shots only: the reserved own test clips are never read. No outlier review, as in the angle test.
- **Comparison, same day:** the angle test's enrolment for that shooter, the first 10 usable labelled normal shots of 6 Nov on phone A.
- **Scored:** both enrolments score the same shots: that shooter's later labelled normal shots of 6 Nov on phone A, after those first
  10, clean and with the same 2D synthetic faults at the same sizes. Phone B is reported the same way once it is available.
- **Measures, per scorer:** the cross-day gap, the median r with the old enrolment minus the median r with the same-day enrolment,
  with r as defined for the angle test and each scored against its own enrolment; and the fault AUC with each enrolment. Red's two
  old groups are averaged, so each shooter counts once.
- **CIs:** 95% bootstrap over shots within a shooter, paired against the same-day enrolment. With 2 shooters, resampling shooters
  would mean little, so results are shown per shooter and no population claim is made.
- **It decides nothing.** The result is reported only. No scorer, default or rule changes because of it.
- **Limits, stated now:** the two days differ in more than the date. Camera position, spots, resolution (old footage is 4K, the session
  1080p) and clothes can't be separated from a change in how the player shoots, so a gap is an upper limit on drift. This is about
  the score, not an identity result. Only labelled shots count, including group-video shots if labelled before scoring starts. The
  old shots also informed task 10g, so any variant adopted there has seen them; none of the 6 Nov shots were used for that.

**The real-fault test.** There will be no faults-only recording with both phones. The real-fault test uses, in this order:
1. a short single-person recording with called-out faults (one spot, one phone, no hoop), if the owner records one;
2. otherwise the UI-PRMD rehab dataset;
3. if neither is available, it is reported as a limitation.

It is reported and decides nothing.

**The "Deep" scorer rule of 5 Nov is replaced by the rule above.** The old rule needed acted faults from a second angle, and no
recording provides them, so the new rule uses synthetic faults injected into normal shots. These are arm faults added in 2D, not
real faults, and a real-fault result can come only from the test above. When this rule was added, poses and a ball filter had been
run on phone A for labelling, and no form score, identity result or model comparison existed. Tests 1-3 and the rule below are
kept as the record of 5 Nov, and no longer apply. The scorers and analysis details below still apply.

The recording session is the locked final test. This section was written before any session footage existed, and it
fixes the scorers, tests and rule in advance.

**Scorers.** Three frozen scorers, with no further tuning: B2, MotionBERT block 1 (pooled) and B2 + block 1 (equal
weights). Any further model may be added to this list only until 12 Nov, before any score is computed on session footage.

**Enrolment.** Each shooter enrols on their first 10 block-1 shots from phone A.

**Tests.**
1. Acted faults vs normal shots at spot A, phone A.
2. The same shots seen from phone B (a real angle change).
3. Spot B shots on phone A.

Tests 2 and 3 are also compared with each other, to separate the effect of camera angle from the effect of shooting
position.

**Rule.** Block 1 or the fusion becomes the app's selectable "Deep" scorer only if both of these hold:
- its fault AUC on test 2 beats B2, with a bootstrap CI (resampling shooters and shots) above 0;
- it is not worse than B2 on test 1 (CI not entirely below 0).

Otherwise it is reported as an ablation. B2 stays the default either way.

**Analysis details, fixed at the same time.**
- Keypoints: `yolo11m-pose` at 1280 px, the shooter's known hand and `release.own_shot_release`. The Lite model of task 12
  is not used here, so that task cannot change this test.
- Frozen means fitted on all 5 SPL players, as live B2 is. B2 keeps 160 components. Fusion z-scores each model against the
  shooter's enrolment leave-one-out distances.
- Enrolment takes the first 10 usable block-1 shots, with no outlier review. Unusable shots are counted and reported.
- Fault AUC is the mean over shooters of each shooter's AUC, acted faults against normal shots. CIs are 95%, paired against
  B2, with shooters resampled and then shots within each shooter.

**Known before the session.**
- Block 1 and the fusion have no fit on all 5 SPL players yet: task 10e used 5 fold models. That small code change must
  come before any scoring and must not use session footage.
- With 2-3 shooters, resampling shooters gives very few distinct draws, so a CI above 0 will be hard to reach.

## Identity

Identity works for any player through **enrolment**: 5-10 shots make a player profile; a new shot
is assigned to the nearest profile; a shot too far from every profile is reported as
"unknown player". Red and navy are only the players in our own dataset; shirt colour was only a
labelling shortcut and is never a model input.

## Evidence that shapes the design (linear probe, 30 Oct, all 583 SPL trials)

- Pose identifies the shooter with 97-99.5% accuracy, even from 1-10 reference shots.
- Pose predicts make/miss within a player at roughly chance (AUC 0.40-0.66). Entry angle and
  landing are also weakly predicted (R² up to 0.18).
- Therefore "consistency" means **repeatability of the player's own motion**, not a make/miss
  predictor. Never claim that consistency predicts made shots unless a held-out test shows it.
  Make/miss from pose is reported only as an honest secondary result.

## Data

| Source | What | Use |
|---|---|---|
| SPL Open Data, commit `a3f9cffbde917b1e1747cedd6ec25dfab18c6051` | 5 shooters, 583 free throws, 3D joints (feet), ball xyz until just after release, `result`, `entry_angle`, `landing_x/y`. P0001: 2024-08-28 (125, 30 fps) and 2025-12-18 (88, 60 fps). P0002-P0005: 2025-12-18 (93/90/89/98, 60 fps) | Main training and leave-one-player-out evaluation |
| Own footage, about 35 min (`IMG_3110`, `IMG_3111`) | About 400-500 shots, 2 players: red (right-handed), navy (left-handed). 4K, 30 fps | Real 2D domain; adaptation; own-footage tests |
| Unlabelled own shots | Shots found by the pose-only shot detector in the full recordings (`IMG_3110.MOV`, `IMG_3111.MOV`), excluding the time ranges of labelled clips (± 2 s). Player from torso hue; no outcome. Listed in `data/pose/unlabelled_index.csv` | Self-supervised pre-training and adaptation only; **never** for outcome or make/miss analysis |
| Rehab-Pile (UI-PRMD first; one more dataset only if time allows) | Correct/incorrect repetitions, quality scores | Scalability evidence (Tier 2) |
| Basketball-51 (NBA broadcast, many players, jump shots) | Pose-extracted 2- and 3-point clips | Planned Tier 2 experiment after the Tier 1 transformer works: self-supervised pre-training only, run as an ablation (pre-training with vs without it) |

Rules:
- Raw data lives in `data/raw/` (git-ignored). Commit only small manifests, splits and
  provenance files under `data/pose/`.
- Always use the trial's real `time` values (frame rates differ between sessions).
- Splits are by **player** (leave-one-player-out), never random by trial. Fit normalisation on
  training players only.
- Own-footage split (`data/pose/splits_own.json`): **own test** = the training-eligible shots of
  `same_session_holdout_v1` and `practice_mlp_test_v1` (the clips the shooting side also uses as
  test; IMG_3111 1020-1200 s and IMG_3110 375-555 s). **Own adaptation** = all other
  training-eligible labelled shots plus the mined unlabelled shots, excluding anything inside the
  test clips' time ranges (± 2 s). The own test is used only for final own-footage results, never
  for decisions.
- Shot windows and outcomes for own footage come from the shooting pipeline via a shared CSV
  (`data/pose/shot_index.csv`: video, start/end frame, release frame, outcome, outcome source,
  shooter box). Pose code reads only that file.
- Shooter from ball: the `shooter_box` and `release_frame` columns of `shot_index.csv` are to be
  filled by the shooting pipeline's ball detection when available. Pose code uses them when
  present and falls back to pose-only shooter tracking and release detection otherwise (the live
  no-ball demo).

## Representation

- 17 COCO joints, 48 frames: 1.0 s before release to 0.3 s after (subject to EDA).
- Hip-centred, scaled by median torso length, mirrored so the shooting hand is always the
  same side.
- Release: maximum ball height among frames where the ball is within 1.5 ft of a wrist (SPL);
  wrist peak plus elbow extension when there is no ball (own video, live demo).
- 3D SPL is projected to 2D through random **virtual cameras** for training.

## Model

1. **Pose estimator:** YOLO11-pose, pretrained and frozen for Accurate. Lite is yolo11n-pose fine-tuned by us in task 12; nothing else is trained on it.
2. **Motion encoder (ours):** spatio-temporal transformer. Joint embedding + joint-id + frame
   embeddings, then 6 blocks of (spatial attention over joints → temporal attention over frames
   → feed-forward 128-256-128), pre-LayerNorm, residual connections, dropout 0.1. Attention
   pooling gives a 128-d "form fingerprint" plus 4 phase fingerprints. About 1.3M parameters.
3. **Comparator (ours, Tier 2):** 3 cross-attention blocks from query-shot tokens to 5-10
   reference-shot tokens. Outputs: deviation score, joint × phase deviation map, fault type,
   optional task head (make probability or rehab quality). About 0.6M parameters.

The progression in `pose_02` must be visible: baselines → simple deep model (1D CNN or GRU) →
transformer → pre-training → comparator → tuning.

## Dashboard models

The dashboard offers three pose options. Each has an info card showing parameters, model size,
measured speed (pose estimator + model, on the deployment hardware) and accuracy from the
leave-one-player-out evaluation. Cards are filled in only from measured results.

| Option | Pose estimator | Model | Use |
|---|---|---|---|
| **Baseline** | yolo11m-pose | DTW on joint angles (no deep learning) | Reference point; explains what learning adds |
| **Accurate** | yolo11m-pose | Transformer encoder + comparator (above) | Best accuracy; GPU |
| **Lite** | yolo11n-pose | Smaller transformer (2-3 blocks, width 64) trained by knowledge distillation from Accurate, exported to ONNX INT8 | CPU cloud deployment; phone if time allows |

Info card fields: parameters, size on disk, frames per second and latency after release,
fault-detection AUC, identity accuracy, and the evaluation split they come from.

After the task 10 decision the model column above is superseded: the score comes from B2 and the
deviation map from B5-kNN (both with no deep learning); the transformer and comparator rows describe
the original plan and are not deployed. Lite and Accurate now differ only in the pose estimator
(the distilled yolo11n-pose of task 12 vs yolo11m-pose). Both use the upper-body score of task 10g, with B2 for identity, and B5-kNN.

## Training

- Self-supervised pre-training: masked motion modelling (mask about 40% of joint-frames;
  2-layer decoder reconstructs) + multi-view contrastive (two virtual-camera views of one
  3D trial are positives, NT-Xent).
- Synthetic fault injection on 3D before projection: elbow flare, reduced knee bend, short
  follow-through, timing shift, guide-hand push. Each has a magnitude. **Bone lengths must stay
  within 2%** so the model cannot detect faults from artifacts. Timing-shift magnitudes are
  28 / 55 / 83 / 111 ms (early or late), multiples of the 48-frame grid step (27.7 ms), so the
  requested shift is exactly representable.
- Comparator losses: fault type (cross-entropy), deviation map (BCE), ranking loss (bigger fault
  → worse score), real labels where available (rehab).
- AdamW, lr 3e-4, warm-up + cosine, weight decay 0.05, early stopping on a held-out validation
  player, augmentation (rotation, scale, keypoint noise, joint dropout, time jitter). Fixed seeds.

## Evaluation (all leave-one-player-out, bootstrap 95% CIs)

| Test | Good looks like |
|---|---|
| Fault detection on unseen players | AUC > 0.9 large faults, > 0.75 medium; clearly beats DTW |
| Fault localisation (joint group, phase) | Well above chance; aim > 70% |
| Rehab, human-labelled | AUC > 0.7 without rehab training; close to published ~75% after fine-tuning |
| Enrolment with 5 shots (identity) | ≥ 97% |
| Unknown-player (open-set) detection, `pose_03`: a held-out player's shots vs the enrolled profiles | Report AUC of "unknown" vs "enrolled" |
| View invariance (same-trial retrieval across cameras) | > 90% top-1 |
| Own footage: first half reference vs second half | No large drift; injected 2D faults still flagged |
| Make/miss from pose | Report honestly (expected 0.5-0.6) |
| Live | ≥ 20 FPS; feedback < 0.5 s after release |

Baselines on identical splits: joint angles + DTW, PCA + logistic regression (linear probe),
the old conv autoencoder. Sanity checks: shuffled labels drop to chance; no player leakage.

Models trained without faults (v1, v2, pre-training) are evaluated on all faults. Any model trained
on injected faults (the comparator) is evaluated leave-one-fault-type-out: trained on 4 fault
types, tested on the held-out one.

Success framing: if no deep model beats B2 on the fixed camera, report that honestly and build the
case on random cameras, fault localisation, unknown-player detection, live use and rehab transfer.

## Tiers

1. **Tier 1 (must, by 13 Nov):** encoder + pre-training, consistency = distance to the
   player's references, fault injection used for evaluation, identity, live webcam overlay with
   per-shot score.
2. **Tier 2 (should):** comparator with joint/phase localisation; rehab evaluation (UI-PRMD).
3. **Tier 3 (if ahead):** phone camera, MotionBERT comparison, Penn Action pre-training,
   in-browser inference, makes-vs-misses insight.

## Where things go

| Path | Content |
|---|---|
| `notebooks/pose_01_data_and_eda.ipynb` | Data loading, EDA, preprocessing, fault injection |
| `notebooks/pose_02_modelling.ipynb` | Baselines → models → pre-training → comparator → tuning |
| `notebooks/pose_03_evaluation.ipynb` | Final results, own footage, rehab demo, failure cases |
| `courtvision/pose/` | Reusable pose code imported by notebooks and the app (loaders, projection, faults, models) |
| `data/pose/` | Small committed manifests, splits, provenance |
| `outputs/pose/` | Generated results, checkpoints (git-ignored) |
| `app/pose/` | Live demo / dashboard code (later) |
| `archive/notebooks/pose/` | Earlier pilot notebooks, kept as history |

## Working rules for Claude Code

- Notebooks show the student workflow. Every experiment section follows:
  **Why → code → plots/tables → Observed → Next**. Leave the **Observed** and **Next** text as
  `TODO (pose owner)` for the owner to write after running; never write findings for results
  that have not been run.
- Keep the code in notebooks readable. Move only reusable pieces (loaders, projection, faults,
  model classes) into `courtvision/pose/`, so the app can import them.
- Heavy steps (extraction, training) sit behind a flag such as `RUN_TRAINING = False`, and
  load saved results otherwise, so Run All is quick.
- Keep weaker attempts in the notebook with their results and the reason for moving on.
- Add unit tests in `tests/` for reusable code (shapes, bone-length preservation, split
  leakage). Run the full test suite before finishing a task.
- Do not edit shooting notebooks, `courtvision/video_classifier.py`, `README.md` or
  `requirements*.txt` shared by others without saying so first. Pose dependencies go in
  `requirements-pose.txt`.
- Commit at natural checkpoints with clear messages (`feat(pose): ...`, `data(pose): ...`,
  `docs(pose): ...`, `test(pose): ...`, `chore(pose): ...`). Never rewrite or force-push history.
- Never claim results that were not produced. Never report synthetic results as real-world
  performance.
