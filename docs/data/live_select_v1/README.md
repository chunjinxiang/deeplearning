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
