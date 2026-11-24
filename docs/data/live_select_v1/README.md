# Live shooter selection: pass criteria (fixed 21 Nov, before any run)

Branch `pose/live-select`, for the live dashboard (`feature/live-pose-court`). Cause being fixed (`docs/data/demo11_pose_review_v1`): nested
duplicate player boxes around one person (pair IoU 0.67 and 0.48) trip the 0.2 overlap guard in `app/live/pose.py`, which clears the
selection; later shots are then Unmatched and enrolment can't reach 10 references.

**The fix must not change:** trained weights, shooting predictions, court results, the ball detections fed to the CNN/GRU, any frozen pose
file, mapping or score, or `sample_navy_v1` (stays `sample_only`).

## Pass criteria
1. **Wrong switches: 0 in every case.** A wrong switch is the selection, or its drawn skeleton, moving to a different person.
2. **Duplicates and posture:** a synthetic one-skeleton duplicate (a nested lower-body box) keeps the selection on every frame.
3. **Two people overlapping:**
   - Two crossing people (two skeletons, or a box the one skeleton doesn't explain, or a different shirt colour) are refused or cleared
     while they overlap.
   - No skeleton is ever drawn on the other person.
   - The message says identity is unclear and asks to reselect.
4. **Leaving the view and gaps:**
   - Out of view for more than 1 s: "Selection lost" and no automatic pick on re-entry.
   - Detection gaps of 1 s or less: kept, or re-found by a unique shirt colour.
   - A frame gap above 0.5 s: the selection is revoked (the existing guard).
5. **Slower processing and restarts:**
   - About 10 fps processing: criteria 1-4 hold.
   - Stop/restart: the new session starts with no selection.
6. **Enrolment flow:** usable attempts, Stop, review and select 10, save, reload, then later shots are scored.
7. **Shooting parity:** with the same input detections, the shooting session's outputs (ball and player boxes, events, predictions, court
   results) are byte-identical with the pose preview off, with the base selection code, and with this branch.
8. **Real footage:**
   - On a one-person clip, there are fewer selection losses than with the base code. Each remaining loss is explained (out of view for more
     than 1 s, or truly unclear).
   - Matched shots give at least as many complete pose windows as before.

## Cases
- **(a) The new one-person clip** (bending, retrieving, walking out and in, about 15 shooting motions, plus two people crossing if present).
  **Not yet run:** the clip is recorded on 22 Nov. The fix isn't called done until (a) has run.
- **(b) Old own footage:** adaptation clips only. Never the 6 Nov session, the online videos, the test or holdout clips, or the reserved own
  clips.
- **(c) Synthetic:**
  - duplicate boxes;
  - two people crossing;
  - a person leaving the frame;
  - detection gaps;
  - about 10 fps;
  - Stop/restart;
  - save and load.

Results are added below after the runs, with the cases that still need the real hoop and Mac setup.

**Update (23 Nov), after the runs:** case (a) was dropped, as there was no time to record the clip. The criteria above are unchanged.

## Results (22 Nov): cases (b) and (c)

**Case (a) not run; the one-person real-world check is the room rehearsal on the Mac.** Everything below is old own footage and synthetic cases.

| Criterion | Result | Evidence |
|---|---|---|
| 1. Wrong switches | **0** in every case | 8 real runs: labelled shooter boxes, plus every colour-flagged frame checked by eye. All synthetic scenes counted per frame. |
| 2. Duplicates and posture | Pass | Synthetic: a one-skeleton nested box keeps the selection on every frame. Real: 136 frames merged on the one-player clip at 30 fps. |
| 3. Two people overlapping | Pass | Synthetic: crossing people and a box the one skeleton doesn't explain are refused, with no skeleton drawn. Real two-player clip: 144 frames marked unclear, 0 switches. |
| 4. Leaving view and gaps | Pass | Synthetic: out for over 1 s gives "Selection lost" and no pick on re-entry; a short occlusion is re-found by shirt colour; a frame gap over 0.5 s revokes. |
| 5. 10 fps, Stop/restart | Pass | Real and synthetic runs at 10 fps give the same picture. A restarted session starts with no selection. |
| 6. Enrolment flow | Pass | 6 min of session 02 gave 28 attempts and 11 usable. Then Stop, save (11 references), reload in a new session, and 6 later shots on session 01 were scored. |
| 7. Shooting parity | Pass | 1,800 frames of recorded real detections (1,723 balls) give byte-identical shooting outputs with pose off, the base code and this branch. A committed synthetic test checks the same. |
| 8. Real footage | Pass on old footage; (a) not run | Shown in the table below. The one-person real-world check is the room rehearsal on the Mac. |

**Case (b): old own adaptation footage**

| Clip | Frames sent | Selected (base → new) | Picks needed (base → new) | Matched shooter's shots (base → new) | Usable windows (base → new) |
|---|---|---|---|---|---|
| Session 02, one player, 180 s | 30 fps | 37% → 86% | 31 → 5 | 3 → 4 of 7 | 2 → 4 |
| Session 02, one player, 180 s | 10 fps | 45% → 86% | 26 → 4 | 1 → 2 of 8 | 1 → 1 |
| Session 01, two players, 180 s | 30 fps | 24% → 72% | 12 → 5 | 7 → 7 of 11 | 5 → 5 |
| Session 01, two players, 180 s | 10 fps | 39% → 72% | 10 → 5 | 5 → 6 of 11 | 2 → 2 |

- "Picks needed" is how often a user would have had to select the shooter again. The harness picks 2 s before each labelled shot whenever
  the selection was dropped.
- Shots matched to the other player: 0 in every run.

**Every remaining drop was checked on the frames.** On the one-player clip, the shooter left the frame each time. On the two-player clip:
- one drop is out of view;
- two are the shooter hidden behind the other player, which is genuinely unclear;
- one is the shooter close to the camera at the frame edge, partly out of view.

**What still loses shots:** mostly the ball-to-hand evidence, which is the shooting side and unchanged. The shooting detector also found only
8 attempts in the first 3 min of session 02, against 21 labelled shots.

**Needs the real hoop and Mac setup**, not checked here:
- the live iPhone camera with the browser's frame scheduling;
- the miniature hoop's ball-to-hand evidence in the room;
- MPS speed and timing on the Mac;
- launching the rebuilt Mac package;
- the one-person real-world check, which is the room rehearsal on the Mac (case (a) was not run).

**Limits:**
- Old own footage at a full court, not the room.
- One run per setting.
- The harness picks the shooter from labels, and a user picks by eye.
- Colour re-finding depends on a distinct shirt; two players in similar shirts would be refused rather than re-found.
- The API test classes need `outputs/integration_full_recorded_v1`, which isn't on this PC, so they weren't run here.
