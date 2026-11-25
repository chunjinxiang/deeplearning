# One-person pose fallback: pass criteria (fixed 25 Nov, before any run)

Branch `pose/one-person-fallback`, stacked on `pose/scorer-choice` (PR #15), for the live dashboard (`feature/live-pose-court`).

**Problem:** with selection holding, live shots still fail the ball-to-hand evidence ("no release chain", "not enough flight observations",
"competing ball detections"), so 0 shots are scored.

**Switch:** an optional checkbox, **"Pose-only fallback (one person in view)"**, **off by default**, in the live form options and the upload
settings. When it is off, behaviour is byte-identical to today.

**Rule, when on:** if the ball-to-hand chain fails for a shot, the shot is scored anyway only if all of these hold:
- (a) exactly one plausible person is in frame for the whole -1.0 to +0.3 s window around the release;
- (b) that person is the selected shooter;
- (c) their pose shows a release (`live_assoc.pose_release_in_window`, real frame rate) inside the shot's time window.

**Labelling:** the card is labelled "pose-only estimate" in the live table, Pose consultant, upload runs and provenance. Pose-only shots are
scored only; they are never enrolment references. Otherwise today's behaviour and reasons stay.

**Not changed:** frozen models, mappings, thresholds and scores; ball and hoop detections; made/missed outputs to CNN/GRU.

## Pass criteria
1. **Two-player footage as is** (old own adaptation footage, `practice_session_01_camera_a_training_360_540`, both players in view), switch on:
   - 0 wrong matches;
   - the fallback fires only with one person in frame (every pose-only match listed with its per-frame person counts).
2. **Simulated one-person footage:** the same clip's recorded detector stream, replayed with the other player's person boxes and poses removed.
   - **What stays:** ball, hoop and frames are unchanged.
   - **Runs:** once keeping navy and once keeping red, switch on.
   - **Against the shot labels:**
     - at least 2/3 of the kept player's shots are scored;
     - the removed player's shots are not scored for the kept player (wrong attributions = 0);
     - every pose-only match is checked by eye on frames.
3. **Shooting parity:** shooting outputs are byte-identical with and without the change, and with the switch off or on.
4. **Switch off:** feedback is byte-identical to the code before this change (a test).
5. **Form scorers:** all three still work.
6. **Existing tests:** all pass.

**Never used:** the 6 Nov session, the online videos or the reserved own clips.

The real classroom (mini hoop, Mac and 4050 frame rates) isn't part of this test, and stays untested until the rehearsal.
