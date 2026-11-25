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

## Results (25 Nov, run once): the pre-registered test FAILS with the switch on

**Verdict: not safe to switch on in the demo.** Keep the switch off, which is the default. With it off, behaviour is byte-identical to before.

Clip: `practice_session_01_camera_a_training_360_540` (two players; 11 labelled red shots, 8 navy). The recorded real detector and pose streams
were replayed through the dashboard service with the shooter's profile, built from the other recording 01 clip. For each run, the selected
player's shots scored / total:

| Run | Switch off: scored | Switch on: scored | Pose-only matches (scored) | Wrong attributions (on) | Reasons for the rest (on) |
|---|---|---|---|---|---|
| Two players as is, red selected | 5/11 | 5/11 | 0 | 0 | ball-to-hand 4, pose coverage 2 |
| Two players as is, navy selected | 2/8 | 2/8 | 0 | 0 | selection lost 3, ball-to-hand 1, release not found 1 |
| One person (navy removed), red kept | 5/11 | 5/11 | 3 (1) | **1** | pose coverage 4, ball-to-hand 2 |
| One person (red removed), navy kept | 3/8 | 4/8 | 5 (3) | **2** | selection lost 2, ball-to-hand 1 |

| Criterion | Result |
|---|---|
| 1. Two players as is: 0 wrong matches, fires only with one person | **Pass:** it never fired with two people in view |
| 2. Simulated one person: at least 2/3 of the kept player's shots scored | **Fail:** 5/11 (45%) and 4/8 (50%) |
| 2. Simulated one person: wrong attributions = 0 | **Fail:** 1 and 2 |
| 3. Shooting outputs byte-identical | **Pass:** 5,400 frames, switch off vs on, identical sha256; the committed synthetic parity test passes |
| 4. Switch off byte-identical to before | **Pass** (`tests/test_live_one_person_fallback.py`) |
| 5. All three form scorers work | **Pass:** each scores a pose-only window |
| 6. Existing tests | **Pass:** only the 21 known environment-only errors (missing local outputs and packages); all JS tests pass |

**Why it fails, checked on the frames:**
- **Wrong attributions:** when the other, unseen player shoots, the visible player often moves their arms in a way that looks like a release:
  - at 40.1 s navy catches or rebounds with both arms up while red's ball is in flight;
  - at 58.1 s red, under the basket, raises an arm as navy's shot arrives;
  - the third, at 95.8 s, is ambiguous: navy seems to be setting up a shot.

  The rule "one person in view plus a pose release in the window" can't tell a catch, pass or rebound from a shot when the ball chain is
  missing.
- **Few extra shots scored:** most pose-only matches then fail the existing window rules (pose coverage), so few new shots are scored.

**Limits:**
- One clip and one run.
- The one-person footage is simulated (the other player removed from the detections). In a real room with nobody else in view, the
  "other player" error can't happen in this form, but a catch or pass by the shooter would still be taken for a shot.
- The real classroom (mini hoop, Mac and 4050 frame rates) is still untested.
