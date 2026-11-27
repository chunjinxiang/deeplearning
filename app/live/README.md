# Live shooting in the main dashboard

## Court calibration and shot finding fixes (27 November 2026)

Found with a 20-second uploaded clip (3 shots, only 1 found; court never placed). How to mark the corners for that clip, and why wrong corners put dots behind the board: [docs/COURT_CALIBRATION.md](../../docs/COURT_CALIBRATION.md). Tests: `tests/test_court_calibration.py`, `tests/test_shot_proposal_fixes.py`.

- **Court calibration at cloud speed.** The live court adapter dropped its calibration whenever processed frames were over 0.2 s apart, which is every frame on the ~2 fps cloud CPU. The floor tracker checks every step itself, so only gaps over 1 s now need recalibration. Shot location keeps the 30 fps stable-block rule but scales its timing to the stream's frame spacing (10–30 fps unchanged).
- **Preview checks only the corners.** On the upload page, *Preview paint calibration* no longer asks for the basket, shooting area, shooter or player name first. Both pages draw the calibrated key as a dashed grid through A–D before you confirm.
- **Fake ball on the rim.** The detector can report part of the rim as a ball in almost every frame (confidence 0.10–0.27). The tracker locked onto it whenever the real ball was briefly lost and then ignored the real flight. With the basket and shooting area selected, a low-confidence ball (< 0.5) that stays at the basket for 1 s is now ignored (`app/live/regions.py`, `StaticRimBall`).
- **Crossing hidden by the net.** If the ball vanished while dropping through the net, the attempt stayed open for its 3 s timeout and a quick follow-up shot was ignored. It now closes as soon as the ball is seen well below the rim (`courtvision/live_recovery.py`, `HiddenCrossingRimTop`). Made/missed still comes from the frozen model; attempts whose crossing is seen behave as before.
- **Court locations withheld on good shots.** Three detector hiccups blocked them: the same ball boxed twice (shooter matching saw "competing balls"), the shooter boxed twice for one frame (the walk back from release stopped there), and one 0.10 ankle-to-box distance that counted normal ankle height as error and failed side-on shooters. Duplicate ball boxes are now merged (`merge_duplicate_balls`), a frame with no clear shooter is skipped as a missing observation (a different person, lost calibration or a gap over the time limit still stop the walk), and the ankle check uses separate limits: 12% of box height sideways, up to 15% above the box bottom, at most 3% below it.
- Replaying the clip's recorded frames: **1 → 3 shot windows, 0 → 3 matched to the shooter, 0 → 3 court locations**. Court tracking stayed valid for 599 of 600 frames.
- **Full 66-second 4K clip (8 shots, 3 located).** Two more causes. (1) The court tracker marked the shooter's identity unreliable for two frames after a duplicate box, including the release frame; the location step now anchors on the latest clear frame of the same shooter within the gap limit (`locate_shot`). Replay: shot 1 placed at (0.43, 0.44), next to the same shot in the 20-second clip. (2) At 29 s the shooter ran out of the picture; after 1 s the selection was dropped for good, so shots 9–14 had no shooter. **Uploads only** now keep the shooter's shirt colour and re-select them when exactly one plausible person with that colour (and a similar height) returns for 3 frames in a row; two matching people, or a different shirt, are never selected, and each re-selection starts a new selection segment (`SelectedPersonPreview(reacquire=True)`, tests in `tests/test_shooter_reacquire.py`). Live sessions are unchanged: the person at the camera re-selects.
- **Re-run of the full clip (re-selection at 35.4 s): 4 → 6 of 8 located.** Shots 12 and 14 were matched to the re-selected shooter but withheld because the pinned court tracker (`courtvision/backend/temporal.py`) kept his position "suppressed" for 14.5 s: on re-entry an abrupt box change raised a possible-jump flag that only clears when the feet return to that floor level, and he walked elsewhere. The location step now accepts a frame's raw floor position once the suspicion is over 1 s old (`STALE_SUSPICION`); feet steadiness, ankle and identity checks still apply, and `temporal.py` is unchanged. Shot 9 (released while walking back in at the frame edge) and shot 10 (ball hidden in the head region at release, a 0.23 s gap over the 0.17 s limit) stay unmatched by the deliberate ball-to-hand rules.

## Posture cues and result timing (26 November 2026): front end only

**Posture feedback is now shown as a cue, not just a score.** When live form feedback is on, a **Posture feedback** card beside the video shows the latest matched shot:
- a plain sentence, e.g. *"During the release, your shooting elbow was further from your body's centre line than in your reference shots"*;
- chips for phase, joint and change;
- a body diagram with the flagged joint and its direction;
- the four phase scores.

If feedback is off, or the profile is still enrolling, the card says what to do. The table under **Pose feedback** keeps the full history, unchanged. The cue text comes from the frozen scorer (`courtvision/pose/live.py`); `app/recorded/static/form-cues.js` only parses and draws it.

**Made / missed results arrive a few seconds after the shot, and the page now says so.**
- The **Result timing** panel counts while a detected shot is pending, then shows the last delay and the session's median and slowest delay.
- **Shot results** has a **Result delay** column for each shot.

In the replay of this engine, a result is produced 3.5 s after the shot window opens: a median of 2.9 s after release, and 1.9 s after the ball's outcome is visible. Recovered shots wait about 3 s more. See [docs/LIVE_DEMO_LIMITATIONS.md](../../docs/LIVE_DEMO_LIMITATIONS.md).

`live-demo/camera.js` now passes the processed frame's timestamp to the dashboard callback. Nothing else changed: no backend code, model, threshold, sampler or result. Tests: `tests/test_form_cues.js`, `tests/test_live_latency.js`.


## Pose-only fallback, optional (25 November 2026): keep it OFF

**What it is:** a **Pose-only fallback (one person in view)** checkbox in the live form options and the upload settings, off by default.
- **When on:** if the ball-to-hand evidence fails, a shot is scored as a "pose-only estimate" only if the selected shooter is the only person
  in view for the whole -1.0/+0.3 s window and their pose shows a release in the shot window. Such shots are never reference shots.
- **When off:** behaviour is byte-identical to before.

**The pre-registered test failed** (`docs/data/one_person_fallback_v1`). With one player in view and the other removed from the detections,
the visible player's catches and rebounds were taken for releases: 1 and 2 wrong attributions, and only 45% and 50% of shots scored, against
the 2/3 needed. **Do not switch it on in the demo.** Shooting outputs are unchanged with the switch off or on.

## Form scorer choice (24 November 2026)

**Form scorer** (live: next to the form feedback options; upload: in the upload settings) is chosen before Start, like the outcome model.
- **The choices:** **V1 upper - deep, default**, **V1 upper + A - fusion** or **A - classical upper body**: the three frozen scorers of the
  final tests (`pose_03` section 4).
- **The code:** `app/live/form.py` (`SCORERS`, `FrozenFormRuntime(device, scorer)`) loads them through `app.pose.engine`. That is
  `frozen_scorer` for V1 upper and the fusion, and the pose app's own A logic for A. Each uses its own frozen 0-100 mapping, with no silent
  fallback.
- **What doesn't change:**
  - the pose model (stock Accurate at 1280 px), the reference windows and B2 (identity only);
  - saved profiles: they store the normalised windows, so one profile works with every scorer;
  - `sample_navy_v1`, which stays sample-only;
  - V1 upper cards, which are byte-identical to before (`tests/test_live_scorer_choice.py`).
- **Exact match:** every choice gives exactly the cards of `courtvision.pose`'s own scoring of the same windows.
- **Labels:** cards say "Scored by: …". Pose consultant shows the run's scorer, and upload runs store `pose_scorer` (key, label, file hashes)
  in `provenance.json`.
- **Missing files:** `GET /api/live/scorers` reports what this machine has. A missing or changed fit or mapping greys out only that choice,
  with the message; V1 upper keeps working.

| Choice (label) | Frozen fit | sha256 | Mapping | sha256 |
|---|---|---|---|---|
| V1 upper - deep, default | `outputs/pose/models/frozen/v1-upper.pkl` | `f494fd83…` | `data/pose/score_calibration_v1-upper.json` | `31189dcf…` |
| V1 upper + A - fusion | `outputs/pose/models/frozen/v1-upper-plus-a.pkl` | `d92db755…` | `data/pose/score_calibration_fusion.json` | `9ef0aee8…` |
| A - classical upper body | `outputs/pose/models/upper_final_a.pkl` (the frozen A fit) | `33b62b2b…` | `data/pose/score_calibration_upper.json` | `f0876adf…` |

## Shooter selection continuity (22 November 2026)

The selected shooter was dropped when they bent, retrieved the ball or changed posture. The cause, from the demo11 replay
(`docs/data/demo11_pose_review_v1`): the shooting detector gives duplicate, nested player boxes around one person, and any overlap counted as
two people. Now (`app/live/pose.py`, `courtvision/pose/live_assoc.py`):

- **Duplicate boxes merge only with pose evidence:** one skeleton must explain every box in the group, and the shirt colour must still match.
  Two skeletons, a box the skeleton doesn't explain, or another shirt colour keep them apart. You then see "Identity unclear: two people
  overlap. Select the shooter again when they separate." with no skeleton drawn.
- **Detector misses close to the camera:** when the detector loses the shooter, the pose model's skeleton keeps the selection, but only with
  the same shirt colour.
- **Short occlusion:** for up to 1 s the shooter is re-found only by a unique matching shirt colour. Out of view for longer gives "Selection
  lost: ..." and no automatic pick when they return. The 0.5 s frame-gap revoke stays.
- **Plain reasons:** each unmatched or unusable shot shows one of four reasons with a hint: selection lost, not enough pose coverage, release
  not found, or not enough ball-to-hand evidence. The original reason text is kept. The release is found at the stream's real frame rate.
- **Shooting is unchanged:** shooting detections, CNN/GRU inputs, predictions, court results and every frozen file are unchanged. A test feeds
  the same detections through pose off, the old code and the new code and gets byte-identical shooting outputs.

**Evidence and limits:** `docs/data/live_select_v1`. On old own footage the shooter stayed selected on 86% of frames (37% before) with one
player, and 72% (24%) with two, with 0 wrong switches. Case (a) not run; the one-person real-world check is the room rehearsal on the Mac. The iPhone, the miniature hoop and the Mac are still to be checked
there.

**Setup:** nothing new to install. The pose preview and enrolment work as before. For diagnostics, set `COURTVISION_LIVE_DIAGNOSTICS=1`; the
log now records the tracking state, merged duplicates and the reason category of each shot.

## Pose startup correction (21 November 2026)

Use `CourtVision-dashboard-Mac-20261121-pose-preflight-v1.zip`. The live requirements
now include `imageio-ffmpeg==0.6.0`, which the frozen pose import chain needs.
The launcher checks real pose imports, and a failed frozen-form load rejects a
requested reference session before accepting frames. Turn feedback off for a
shooting-only session. The video displays a warning if shooter selection is missing.
Pose readiness changes are logged without names or joint coordinates.

These changes do not alter shooting predictions or model weights. Demo10 used GRU;
its comparison with the existing CNN is in the integration notebook. Neither
model is established as reliable on every miniature-hoop rim interaction.

## Approach-only room head recovery (21 November 2026)

The secondary room tracker can disregard a player box with confidence below
0.5 when it covers the basket and its head region overlaps a detected ball
above the rim, within 1.5 hoop widths horizontally. The primary tracker, court
mode, UI detections and pose selection are unchanged. Existing trajectory
agreement, proposal guards and outcome-quality checks still apply. No ball
positions are invented and no outcome rule overrides CNN/GRU predictions.

The room-CNN profile name remains `miniature_observed_window_v4`; diagnostic
hashes of `room_tracking.py` and `live_recovery.py` identify this tracking fix.
Seven full room replays preserve every reviewed correct CNN/GRU prediction and
proposal count; 26 court cases retain exact event fingerprints. Demo8 CNN moves
from 16/22 to 18/22, recovering shots 7 and 9. Its false make 20 and unknowns
14, 16 and 18 remain. Results are development evidence, not a future guarantee.
See `docs/data/room_head_recovery_v1/README.md` and the notebook's corresponding
section for the rejected broader variant, confirmed labels and complete checks.

## Room selection at Start

The camera controller snapshots the checkbox and all options at the Start click,
before busy callbacks and asynchronous camera opening. A checked room control
must agree with the assembled request. Dashboard Start now requires an explicit
boolean `room_recovery` in JSON and matching `X-Room-Recovery: on` or `off`.
Missing or conflicting choices return HTTP 409 before loading models or replacing
an existing session. Updated transport rejects omitted room settings and verifies
the server's returned mode before sending frames. Old pages must reload; they can
no longer silently default to court mode through this endpoint. Standalone
transport without dashboard form options keeps its existing contract.

Static asset URLs include `v=room-settings-v1` and continue to use no-store
responses. This refreshes scripts after the updated HTML loads; it cannot replace
an already-open browser document automatically. See the notebook's **Room setting
delivery** section for the reproduced omission path and regression checks.
This changes setting delivery, not weights, thresholds or trajectory processing.

The Shooting page now offers **Recorded review** and **Live camera**. Live mode uses
exactly the existing YOLO11 detector, recovery pipeline, sampler and frozen CNN/GRU
ensembles. No training or saved-result replacement happens. Models load on the
first Start; sample playback waits for loading before starting at frame zero.

## Windows project

From the deeplearning project root:

```powershell
.\.venv-integration\Scripts\python.exe -m app.main --device cuda
```

Open **http://127.0.0.1:8766**, then **Shooting analysis > Live camera**.
Choose **Combined GRU** or **Trajectory 1D CNN**, then **Play practice sample** to
check inference without a camera. The model choice locks while running. Click
**Stop**, wait for final totals, then choose another model and start again.
Starting a session resets its history and totals. Recorded review stays unchanged.

## MacBook Pro M4 portable package

The current bundle is **CourtVision-dashboard-Mac-20261118.zip**. Extract to a
fresh folder and follow [the rehearsal guide](../../docs/mac_demo_rehearsal.md).
It includes live camera analysis, uploaded-video analysis, CNN/GRU choices,
frozen pose assets, active basket/area selection and the practice sample.
Historical Recorded review caches are not included; use Live camera or Upload video.

```bash
bash start-dashboard-mac.sh
```

Native Apple Silicon Python 3.12/3.13 is required. The launcher verifies packaged
bytes and installs requirements/requirements-upload.txt (including the live dependencies).
Use --device cpu for accelerator troubleshooting; actual Mac timing still needs
a rehearsal. See the guide for ten-shot enrolment and teammate testing.

## Camera and stopping

Use the laptop browser. Close QuickTime/FaceTime, connect the iPhone with the
existing working Continuity Camera setup, then choose **Find cameras**, allow
camera access, select the iPhone and choose **Start camera**. Keep one basket and
one active ball in view. The small source preview shows incoming camera frames;
the large view shows the most recently processed frame and detector overlays.

**Stop** releases the camera, waits for the outstanding frame and closes pending
attempts. Leaving Live mode for Recorded/Pose/Court also stops the session. Wait
for **Final results** before closing the browser; tab-close finalization is only
best effort. Use **Ctrl+C in Terminal** to stop the server itself.

## Select a shooter and show the skeleton

1. In **Shooting > Live camera**, tick **Enable skeleton preview next session** before starting.
2. Choose CNN/GRU and start the camera or practice sample. Model loading/warm-up happens before sample playback.
3. Click **Select shooter**. Processing pauses on a frame with numbered person boxes. Choose the matching **Person N** button; the feed resumes automatically.
4. Look for the mint **SELECTED** box and skeleton. **Clear selection** removes it. Selection is reset on every new session.
5. If the selected person leaves the view for over 1 s, overlaps another person, or there is a frame gap over 0.5 s, the selection is revoked and the status says why (for example "Identity unclear: two people overlap"). Click **Select shooter** again once they are clearly visible. Duplicate boxes around the same person no longer revoke it (see "Shooter selection continuity" above). Never shoot while selecting: shooting analysis is paused too. The camera itself is not recorded during the pause.

The app loads the existing hash-verified **YOLO11m-pose** weights, with no training,
weight replacement or automatic download. This is a **640-pixel inference preview**;
the recorded form extraction used 1280. Only joints with confidence at least 0.5
are drawn. Skeletons use the current processed frame, with no stale joint carryover.
A pose failure leaves the shooting pipeline usable. Untick the option and restart
to return to shooting-only processing. Time spent selecting is excluded from the
processed-fps display.

Selection is a conservative track with pose and shirt-colour checks, not verified person re-identification: it never picks or switches a person by itself.
Optional **Match shots and enable pose feedback** adds the association checks below. No live court coordinates are produced. The Pose Consultant page still reviews saved footage, and navigating there ends the live session.

An additional pose forward pass can reduce camera throughput. Same-frame replay
parity cannot guarantee identical camera outcomes when fewer frames are processed.
Test both modes on the actual Mac and keep the overlay off if tracking becomes too
sparse. Miniature-hoop and live pose quality still need an on-device rehearsal.

## Interpreting results

- Counts are the selected model's current-session predictions, not ground truth.
- Predicted shooting percentage excludes unknown outcomes; it is not accuracy.
- Recovery can add about three seconds. Incomplete endings remain unknown.
- Reconciled event lists replace the table, so counters do not accumulate duplicates.
- Optional live form feedback appears below the live shooting table. Live court mapping is optional and off by default. The five unmapped recorded shots stay withheld.
- Raw live video and replayable shot clips are not saved. Record separately when
  collecting evaluation data. Miniature-hoop performance still needs a rehearsal
  on the actual Mac, phone and hoop; Windows checks cannot establish that result.

## Verification and files

`service.py` adapts the existing `live-demo/engine.py`. `pose.py` adds the optional frozen detector and selected-person preview without editing the pose teammate's modules. `routes.py` supplies local
same-origin endpoints. `app/recorded/static/dashboard-live.js` handles the mode
and statistics; capture and finalization reuse `live-demo/camera.js` and `session.js`.

Run `python -m unittest discover -s tests -p test_dashboard_live.py -v` in the
integration environment and `node --test tests/test_dashboard_live.js`.
`scripts/validate_dashboard_live.py` sends actual sample JPEGs through both models.
Its saved proof is `outputs/live_dashboard_integration_v1/api_smoke.json`.
The notebook's final live-dashboard section shows the results and limitations.
Rebuild a new named archive with `scripts/build_live_dashboard_bundle.py --output PATH`;
exclusive creation protects existing handoff archives.

The live pose preview has additional checks in `tests/test_live_pose.py` and `tests/test_live_pose.js`. `scripts/validate_live_pose_preview.py` compares both shooting models with preview off/on using the same 600 frames. Its proof and figures are in the final section of `notebooks/integration/recorded_pipeline_evaluation.ipynb`.

## Match live shots and get form feedback

1. Tick **Match shots and enable pose feedback next session**. It also enables the skeleton, using the recorded pose extraction's 1280 inference size.
2. For the bundled sample, select **Practice sample: navy (provisional)**. Use **1× real time** for the normal playback check. **0.5× inspect pose** remains available for inspecting the action. Slow replay is not proof of real-time camera performance.
3. Start. The feed pauses at the first visible person boxes. Select the navy-shirted player in the sample, or the person whose profile you chose on camera. Let processing resume before shooting. Re-select after tracking loss.
4. Review **Pose feedback**, below **Shot results**. A row either shows the estimated matched shooter, consistency score and existing feedback, or explains why the evidence was insufficient. The shooting outcome is independent of this association.

For a real camera, choose **New reference profile**, enter the player name and known shooting hand, and record at least **ten usable, separate actions**. Stop, review which actions to keep, select 10–20 eligible rows, then **Save reviewed reference shots**. Start a new session with the saved profile to score later shots. Use the same player and camera setup. This stores motion references, not trained weights; reference actions are not scored against themselves. The sample-only profile is rejected for camera sessions. Reference windows are stored under `outputs/live_form_profiles_v1/`; no raw video/replay clips are saved, so watch the actions or record separately for review.

The joining checks require a release estimate from the selected person's shooting arm, at least two distinct observed ball detections near that hand, linked by a unique short chain to two accepted flight points at least one torso length from the hand, and one uninterrupted selected-person pose window from 1 s before to 0.3 s after release. Missing pose, a selection change, or gaps over 0.2 s withhold feedback. A later selected person cannot take ownership of an earlier shot. Association is an estimate, not face recognition. In particular, one ball observation repeated across several pose frames is not counted as independent evidence.

The existing **V1 upper** model, calibration, lower-body comparator and phase/joint feedback are loaded from hash-checked files. No fit or download fallback is used. Scores compare with the reference motion, not ideal technique, injury risk or chance of scoring. Missing form assets disable feedback without disabling CNN/GRU shooting.

### Evidence and limits

- `scripts/validate_live_form_feedback.py`: all 600 sample JPEGs through CNN and GRU, feedback off/on. Full shooting states match; one pose score is available, two are withheld. This is an integration check, not an accuracy estimate.
- `tests/test_live_form.py`: historical selection, left-hand normalisation, missing/sparse evidence, Stop, revised events and reference profile safety.
- Notebook `notebooks/integration/recorded_pipeline_evaluation.ipynb`, cells **42–44**: tables, coverage chart and actual skeleton/ball examples; cell 43 is standalone after a kernel restart.
- Both actual 1x and verified 0.5x browser replays withheld all three scores: the first accepted ball track started after hand separation, the second had one near-hand point, and the third lost selection. A visible skeleton does not establish sufficient ball/hand association. On-device Mac/iPhone and miniature-hoop coverage remain unverified. Keep feedback optional until that rehearsal succeeds.
- The portable bundle includes existing frozen pose assets and the sample profile. Its dependency file matches the integration environment. Windows CPU extraction/startup is checked; macOS installation and MPS performance must still be checked on the Mac.


### Normal-playback matching update

`matching.py` retains original YOLO ball boxes for association only. The shooting tracker still applies its existing head filter. Two clearly separated flight observations anchor a short backwards chain to two distinct near-hand detections. Every path point is measured; motion extrapolation only gates candidates. Competing plausible detections, an observation gap over 0.17 s, or missing selected-person coverage withhold feedback. No made/missed label is used for matching.

`live-demo/frame-buffer.js` keeps only the latest decoded image and its timestamp while the server processes the preceding request. It removes the extra wait for another compositor frame after each response. It never queues old frames, and the submitted image stays fixed while its result is drawn. The decoded-frame-count fallback remains for Continuity Camera; a moving clock alone never counts as a new image.

The notebook's **Normal browser playback: recovering observed release evidence** section (cells 45–47) includes the before/after table, weaker intermediate attempts, identical-input matcher comparison, measured ball/hand examples and final browser screenshot. `scripts/audit_live_matching_browser.py --label UNIQUE_NAME` captures observations on a separate local port; it is an opt-in development audit, not the normal app. `scripts/validate_live_shooter_matching.py` replays retained detections through frozen CNN/GRU with feedback off/on and checks protected model/result hashes. Local raw captures stay in `outputs/live_shooter_matching_v2`; the compact notebook proof is committed in `integration/results/live_shooter_matching_v2.json`.

Coverage can still vary with frame timing and occlusion. The same short practice clip is development evidence, not an independent matching-accuracy test. A correct outcome is not evidence of a correct shooter identity. Do a Mac/iPhone rehearsal before promising feedback on every live attempt.

Final Windows 1× checks: GRU and CNN each matched/scored 2 of 3 attempts; the third remained unmatched. The wrong-player check scored 0 of 2 detected attempts. Normal playback observed 27.3 fps (GRU) and 26.4 fps (CNN), versus 18.6 fps in the baseline. These rates are frames per video second, excluding the deliberate selection pause. A one-microsecond equality correction prevents rounded browser timestamps from falsely rejecting an exactly recorded pose-window endpoint; genuine missing endings remain withheld.


## Room demo and optional live court mapping

For a miniature hoop **in a room**, leave **Enable court mapping next session (real court only)** unchecked. This is the default on page load. The map and calibration controls stay hidden, and no court tracker or court calibration is loaded. CNN/GRU shooting and optional pose feedback work independently. A room does not need invented court lines. Miniature-ball/hoop detection and prediction still need rehearsal on the actual setup; the practice-sample profile belongs only to its navy player.

For a real marked court, tick the court option before Start. With form feedback off, choose the shooting hand in the court controls; with form feedback on, matching uses the form profile's hand. Court mode enables the existing pose detector for matching but does not require a saved form profile.

1. Start the feed. It pauses on the first submitted image for calibration.
2. Mark four visible **paint** corners on the paused image: A at either basket-baseline corner; B along the same lane boundary to the free-throw line; C across that line; D back at the other baseline corner. Undo or edit corner pixels if needed. These are not three-point-line points. If corners are hidden or this is a room, cancel, Stop, and leave court mode off.
3. Choose **Preview corners**, inspect A–D, then **Confirm visible paint corners**. The optional sample draft is tied to the bundled clip by SHA256 and still needs review; it is never automatically applied to a new camera.
4. Select the shooter. The feed resumes. Live shot locations update as accepted shooting events arrive. Locations without reliable release identity, accepted court tracking and a stable visible ground-contact block remain unavailable.
5. If court tracking fails or ongoing camera observations have a gap over 0.2 s, the map stops adding unsupported positions. Shooting continues. Pause with **Calibrate / recalibrate court**, review the current corners, and select the shooter again. Recalibration applies forward only; old unmapped attempts are not filled retrospectively. Stop closes pending shots and retains final accepted locations.

The adapter in `app/live/court.py` calls the teammate's unchanged `FrameProcessor`, `RegistrationTracker` and `TemporalPositions`. Consecutive indices describe **processed observations**, while original timestamps retain browser gaps. Calibration binds the current frame bytes, dimensions and session. The stable-block policy requires at least 0.17 s and three observations within the preceding 0.5 s, no identity/calibration breaks, accepted contact estimates, visible ankles and limited position variation. This remains a ground-contact estimate, not a trained contact detector or proof of floor contact.

The half-court drawing is schematic around unitless paint coordinates. It does not infer metres, distances or two/three-point scores. Court mode adds processing and can withhold locations on difficult footage. All five previously unmapped recorded shots stay unchanged. `scripts/validate_live_court.py`, `tests/test_live_court.py` and `tests/test_live_court.js` check the adapter; the integration notebook's optional-live-court section records actual results and limitations.

A calibration pause may exceed 0.2 s. Its first resumed image must pass the existing floor tracker against the confirmed image before mapping becomes usable; it does not reuse the old matrix blindly. Identity tracking warms up again across that pause. Subsequent observation gaps still invalidate tracking.


### Checked room mode and court limits

Notebook cells **48–50** contain the room/court checks; code cell **49** runs independently after a kernel restart. The Windows browser room-mode sample completed three shooting events (two missed, one unknown), produced two pose scores, and displayed no court map or calibration prompt. This verifies the workflow, not miniature-hoop accuracy.

The cached court replay retained valid floor registration for 545/545 observations but accepted **0/3 shot locations**: contact warnings, insufficient stable support, or unmatched release withheld them. A separate browser court diagnostic also withheld all locations after frame gaps. Court mode is connected but is not yet a reliable live showcase on this sample. Keep it off for the room demonstration. Identical retained detections/timestamps gave unchanged CNN/GRU shooting states; 61 protected model, result and shared court-code files matched their original hashes.


### Repairing the original v1 Mac launcher

The original v1 ZIP contained Windows CRLF line endings in `start-dashboard-mac.sh`, causing `set: invalid option` and syntax errors before Python started. In the extracted folder, repair it without reinstalling:

```bash
sed -i '' $'s/\r$//' start-dashboard-mac.sh
bash start-dashboard-mac.sh
```

Version v1.1 packages shell scripts with LF endings, and the manifest hashes those exact packaged bytes. Git also keeps `.sh` checkouts in LF format. Model files are unchanged.


## Select the active basket and shooting area

For the room demo, position and fix the camera first, keep court mapping off, and tick **Select active basket and shooting area next session** before Start. This is optional; leaving it unchecked preserves the original full-image path. The first image pauses before any shooting detections or histories are processed. Do not shoot during setup.

1. Click two opposite corners around the active rim and net with a small margin. Exclude support poles and other hoops. The orange rectangle selects eligible YOLO hoop boxes; it is not used as a fabricated hoop detection.
2. Click two opposite corners around the larger shooting area. Include release, the entire arc, the basket and the ending below/beside it, with margin for misses. The cyan rectangle must contain the orange rectangle.
3. Review both outlines, redraw if necessary, then **Confirm regions and resume**. Numeric fields under **Edit rectangle coordinates** are available for precise adjustments.
4. Shoot only after the feed resumes. The region status reports how many ball, hoop and player detections were filtered from the latest frame.
5. **Stop** and restart to change selections, camera position/zoom, orientation or basket location. Selections never carry into another session. **Cancel setup and stop** ends an unconfirmed setup with zero attempts.

The filter runs after the same frozen detector and before both shooting trackers and classifier sampling. Eligible balls must have their centre and at least half their box inside the shooting area. Player boxes with no overlap are excluded from the shooting input. Among eligible hoop boxes centred within the basket rectangle, one actual box is retained by best overlap, with confidence as a tie-breaker. No pixels are cropped or resized differently, no coordinates are moved, no outcome is forced, and all classifier/sampler/weight files stay unchanged. Pose detection remains independent; keep skeleton preview off for the initial shooting-only rehearsal.

**Limitations:** false balls inside the shooting area, including the nearby door handle in the user's room recording, can still pass. Too small an area can discard real shot evidence and increase unknowns; too large an area admits more distractions. Moving the camera without changing image dimensions cannot automatically invalidate these selections. Keep it fixed and restart after moving it. The miniature hoop's appearance and scale still need an actual rehearsal.

### Verification

Notebook cells **51–53**, code cell **52**, preserve the room-recording diagnosis, selection screenshot, filtering counts and before/after model table. In 545 cached practice frames, selection excluded 20 ball, 1 hoop and 547 player detection instances; these are region exclusions, not verified false positives. Both frozen CNN and GRU retained exactly the same events at every update and Stop. Separately, 1,635 deliberately injected outside-area distractors were rejected; this is a synthetic boundary test, not an accuracy score. Actual browser runs of each model finished with two missed predictions, one unknown ending, and zero pending proposals. Cancel/setup, bad/stale selections, locking, orientation changes, token isolation and session reset are tested.

The user's MOV is a screen recording with overlays, not the raw camera stream; we did not treat re-running a detector on those overlays as valid model evaluation. The next check is a fresh miniature-hoop session on the Mac/iPhone.


## Pose integration and enrolment update (17 November 2026)

`pose/dev` was merged normally, preserving both the Mac shell LF rule and the
pose metadata `-text` rules. Frozen JSON must keep its original bytes: do not
reformat it or change the expected hashes to bypass an asset error. Model weights,
shooting decisions, recorded snapshots and the five withheld court locations are unchanged.
The teammate's feedback sentence now agrees with phase scores; numerical scoring
is unchanged. Experimental `pose/live-assoc` and its pose-only fallback are not enabled.

The live panel displays a rounded whole-number consistency score `/100`, phases
on a separate line, the largest joint difference and `Accurate, 1280 px`. This is
consistency with the player's references, not form correctness or make probability.
The environment check appears on each feedback-enabled session start; its details
are expandable and are also printed in Terminal. A warning can include missing
optional tools from the full lock file, not only libraries used for scoring.

Enrolment requires **at least 10** usable, separate shots (maximum 20). The panel
shows usable and selected counts. Stop, review and select at least 10 before saving.
A matched enrolment row is a usable reference candidate, not a scoring error.
Older 5–9-shot profiles remain on disk but are refused for scoring; record a new
profile rather than duplicating shots. The existing 10-shot sample profile still works.

For a new Windows demo environment, follow `tools/setup_demo_machine.md`. Install
runtime requirements with the pose lock as constraints (constraints do not install
all optional packages):

```powershell
.\.venv-integration\Scripts\python.exe -m pip install -r requirements/requirements-live-dashboard.txt -c requirements/requirements-pose.lock.txt
.\.venv-integration\Scripts\python.exe -m app.main --device cuda
```

Restart the server and refresh the browser after updating. To check the panel,
choose Live camera, enable pose feedback, select the practice-sample profile and
play the sample. For a new camera profile, verify the count stays below the saving
threshold until 10 usable shots have been reviewed. Stop ends pending shooting
attempts even when pose feedback is unavailable.

Verification: 257 Python tests ran (256 passed; one teammate saved-data test skipped
because its own-keypoint fixture was unavailable), and all 39 JavaScript tests passed.
A real-browser check covered saved score rendering, the 9/10-selection boundary and
active-session save protection. Real frozen CNN and GRU each loaded with pose enabled,
processed a sample frame and stopped with zero pending shots. Three saved navy shot
windows had exactly unchanged overall scores, phase scores and flagged joints compared
with pre-merge code in the same environment. All 88 protected files matched their
pre-merge hashes. Recorded playback retains 44 shots, 33 available skeleton overlays
and 39 mapped court locations. A Windows `core.autocrlf=true` checkout preserved the
pinned JSON hashes and the Mac launcher LF bytes. These are regression/smoke checks,
not a full camera rehearsal or a new accuracy evaluation.


### Optional room-rehearsal diagnostic log (19 November 2026)

From the updated dashboard folder on Mac, launch with:

```bash
COURTVISION_LIVE_DIAGNOSTICS=1 bash start-dashboard-mac.sh
```

Then start a short live session, choose the basket and shooting area as usual,
and press Stop when finished. Terminal prints the log location. Share the new
`outputs/live_diagnostics/*.jsonl` file alongside a screen recording and the
real shot outcomes. This option is off by default; launching normally disables it.

The log records actual submitted timestamps, detector boxes/confidences, boxes
accepted by the region filter, selected ball trails, event revisions and final
Stop results. A header identifies the frozen model files and tracking config.
It saves no camera images, audio, session token or pose reference names. A log
cannot reveal visually which object a box covers, so keep the screen recording.
It can replay association and shot proposal decisions without re-running YOLO.
Logging adds file-writing overhead; it is for diagnosis, not speed benchmarking.
Writes stop with a Terminal warning if storage fails or a log reaches 100 MB;
shooting continues. No tracking thresholds or models are changed by enabling it.

The three experimental room filters were **not installed**: stationary filtering
showed no improvement and narrowing introduced a false extra court event.
The comparison and caveats are in the integration evaluation notebook.


### Room recovery

The start options accept `room_recovery: true` only together with
`regions_enabled: true`. Default is false. The UI enables the required region
setup automatically and locks both choices during a session. Room recovery
is now controlled above the video, alongside a server-confirmed active-mode
banner. The region control cannot silently uncheck room recovery. `/start`
returns `room_recovery` and `room_input_profile`; the shared browser transport
compares the requested boolean with the acknowledged value before allowing
frames. A mismatch or absent acknowledgement closes the session without sending
frames. Dashboard HTML/static assets use `Cache-Control: no-store`.
Room recovery
changes secondary ball association, proposal acceptance and the opt-in
input profiles. GRU retains `miniature_half_time_v1`. The original proposal anchor is retained.
The profile uses 0.375 s before / 0.625 s after the anchor on the 30 Hz time grid,
scales velocity channels by 0.5, and snaps sample timestamps by at most one tick
to a real measurement. It never interpolates an unseen ball. At least six agreeing
measurements are required before the secondary track can fill primary gaps near
the basket; existing primary coordinates are never overwritten. Three real
post-anchor observations within 10 ticks and three hoop widths are required;
otherwise the outcome is unknown. This quality gate does not label makes/misses.
CNN/GRU still choose the outcome with their unchanged weights and threshold.
CNN now uses `miniature_reflection_average_v3`: fewer than 16 distinct short-window
observations select the original two-second training span, with velocity scale
1.0. Otherwise the one-second span and scale 0.5 remain. An additional delayed
support check permits a run of three real observations, at most three ticks apart,
within 20 ticks after the anchor and 1.5 hoop widths of the basket. It stops at the
first observed departure, so a floor rebound/re-entry cannot supply delayed
evidence. This check only permits classification; it never assigns an outcome.
Diagnostics and snapshots report the profile for the selected model.
After the same quality checks, the room CNN averages its original and horizontally
reflected trajectory scores. Reflection negates only x and horizontal velocity
before the frozen training normalisation. Both orientations use the same frozen
CNN; the decision threshold remains 0.5. It is not a geometric made rule.
The demo5 make around 16.7 s changes from 0.467 (missed) to 0.515 (made).
All other 73 checked room outputs remain unchanged, including six unknowns;
18 demo5 outcomes are unlabelled, so this is not 74-shot accuracy.
The notebook's **Room CNN: reflection averaging** section records the complete
replay, unchanged court comparisons and alternatives that did not help.
The original 1.25 s ending-completion guard stays in force. End-of-recording
candidates bypass the proposal gate so a
missing ending remains unknown. No global court thresholds were changed.

Evaluation and caveats: the **Room recovery: tracking and proposal evidence**
section at the end of `notebooks/integration/recorded_pipeline_evaluation.ipynb`.
The subsequent **Miniature-hoop input profile** section contains the updated
outcome comparison, failed experiments, provisional labels and remaining failures.
CNN is recommended for this room setup: 47/54 correct, one wrong, six unknown
across three reused development recordings, preserving all 44 previously correct
room-CNN outcomes. Demo4 improved from 14/20 to 17/20; shots 8, 9 and 18 stay
unknown. The final **Room CNN: delayed exits and sparse inputs** notebook section
shows the comparison, rejected variants and limits. These are provisional visual
labels and development results. Court mode remains the default and
retains exact event/score-input behavior in 26 saved court replay configurations.
To build when local ignored assets are absent, pass the existing verified
extracted package root to `scripts/build_live_dashboard_bundle.py --asset-source`;
all frozen hashes are checked and current runtime helpers replace old copies in
the new ZIP. This does not restore or modify the source asset folder.
