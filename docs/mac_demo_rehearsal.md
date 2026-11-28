# CourtVision Mac rehearsal - 21 November 2026

The package contains live camera analysis and video uploads, CNN/GRU selection,
active basket/shooting-area controls, optional skeleton/form feedback and optional
court mapping. The latest ending-window fix is included. Model weights are unchanged.
This is a new folder; do not extract over an older installation or copy its .venv.
Keep the old folder if it has your saved reference profiles or uploaded results.

The current package is `CourtVision-dashboard-Mac-20261121-pose-preflight-v1.zip`.
It adds the missing `imageio-ffmpeg` dependency and checks real pose imports at
startup. A requested pose-reference session now refuses to start if its frozen
scorer cannot load. Shooting-only sessions remain available. The video shows
an explicit warning when pose feedback needs a shooter selection. Diagnostic
logs now include pose readiness changes (no player names or joint coordinates).
The shooting runtime, CNN/GRU weights and court pipeline are unchanged from the
head-recovery package. This is a pose setup fix, not a shooting accuracy fix.

First perform two normal shots and Stop. Confirm both appear as usable reference
candidates before attempting a full enrolment. If not, keep the matching JSONL
and screen recording and resolve selection/coverage before recording ten shots.
For a full enrolment, start a fresh session and collect at least ten usable shots;
references from separate unsaved sessions are not automatically combined.

Its room CNN input profile remains `miniature_observed_window_v4`: the new fix is
in tracking, so a new input-profile name is not expected. A weak player box
covering the basket can no longer veto an approaching ball in the secondary
room recovery track. Confident player/head filtering and post-contact filtering
remain in force. Main tracking and court mode retain their existing behaviour.
The CNN/GRU weights and decision thresholds are unchanged; improved tracking can
change either model's room outcomes. Rehearse new makes **and deliberate misses**.
After Start, check the banner
confirms **Active session: Room recovery ON**; a next-session setting is not proof.
The new JSONL header should contain the profile above. Runtime hashes distinguish
this tracking fix from the previous v4 package. Save the JSONL and matching
screen recording after Stop. This does not guarantee future miniature-hoop accuracy.

## Form scorer choice (24 November)

Live camera and Upload video now have a **Form scorer** select, chosen before Start, like the GRU/CNN choice.
- **The choices:** V1 upper - deep (the default), V1 upper + A - fusion, or A - classical upper body.
- **What stays the same:** every choice uses the same pose model (stock Accurate at 1280 px), the same reference shots and saved profiles,
  and its own frozen fit with its own frozen 0-100 mapping. Scores from different scorers aren't comparable.
- **Labels:** each card says which scorer produced it, and upload runs record the scorer in `provenance.json`.
- **Package:** it now also carries the two extra fits. Hashes are checked from `app/live/form_assets.json` and listed in
  `release_info.json`.
- **Missing files:** if a fit or mapping is missing on a machine, that choice is greyed out with a message, and V1 upper keeps working.

| Choice (label) | Frozen fit | sha256 | Mapping | sha256 |
|---|---|---|---|---|
| V1 upper - deep, default | `outputs/pose/models/frozen/v1-upper.pkl` | `f494fd83…` | `data/pose/score_calibration_v1-upper.json` | `31189dcf…` |
| V1 upper + A - fusion | `outputs/pose/models/frozen/v1-upper-plus-a.pkl` | `d92db755…` | `data/pose/score_calibration_fusion.json` | `9ef0aee8…` |
| A - classical upper body | `outputs/pose/models/upper_final_a.pkl` (the frozen A fit) | `33b62b2b…` | `data/pose/score_calibration_upper.json` | `f0876adf…` |

## 1. Install and check before class

Extract the ZIP. Open Terminal in the extracted `CourtVision-dashboard` folder:

```bash
cd ~/Downloads/CourtVision-dashboard
COURTVISION_LIVE_DIAGNOSTICS=1 bash start-dashboard-mac.sh
```

Adjust the path if you extracted elsewhere. Use native Apple Silicon Python 3.12
or 3.13. The launcher checks package hashes and installs the live AND upload
dependencies on first launch, so internet is needed then. It does not download or
train models. Open http://127.0.0.1:8766/?mode=live in the Mac browser.
Close the previous dashboard tab and reload this address after starting the new
package. The room-setting fix captures the checkbox at Start and requires the
server to acknowledge the same explicit mode. Old/mixed pages that omit it now
stop with a reload message instead of silently running with recovery OFF.
If an old page persists, launch with `--port 8767` and open the corresponding
`http://127.0.0.1:8767/?mode=live` address. First do a short test: check room
recovery before Start, confirm the active ON banner, Stop, and check the JSONL
header says `room_recovery: true` and `miniature_reflection_average_v3`.
The logging environment setting above saves JSONL files, not video, and does
not itself select room recovery. Logs are in `outputs/live_diagnostics`.
If MPS errors occur, stop with Ctrl+C and try:

```bash
COURTVISION_LIVE_DIAGNOSTICS=1 bash start-dashboard-mac.sh --device cpu
```

CPU is a troubleshooting fallback, not a guarantee of live speed. A standalone
read-only integrity check is available after setup:

```bash
.venv/bin/python tools/check_dashboard_package.py
```

Try Live camera > Play practice sample with GRU, then Stop and repeat with CNN.
The reviewed sample is from recording 02: its first three labels are missed,
missed, missed, with the third action incomplete at the recording boundary. The
third may remain unknown; do not count an unknown as a correct classification.
The source and matching labels are documented in
`data/shooting_workflow_smoke_v1/source_lineage_v1.json` and
`docs/upload_validation/source_label_correction.md`.

For pose-panel testing, enable form feedback and choose the provisional practice
sample navy profile, then select the navy player. That profile is ONLY for the
sample. It does not apply to a different player and does not establish miniature-hoop accuracy.

Upload video can analyse a new MP4/MOV and reopen its results across all three
pages. The full project's historical Recorded review caches are not included;
an unavailable Recorded review message in this portable folder is expected.
Use Upload video or Live camera instead. Court locations need real visible court
markings and valid contact evidence; an indoor room should not display a fabricated map.

## 2. Connect the iPhone

Use your existing working Continuity Camera connection. Apple's requirements:
same Apple Account with two-factor authentication, Continuity Camera enabled, and
Trust this Mac accepted for USB. Mount the phone securely, preferably landscape,
with its rear camera facing the action. Follow Apple's current connection guide:
https://support.apple.com/en-us/102546

Check moving video in QuickTime first if connection is uncertain, then CLOSE
QuickTime/FaceTime/other camera users before starting CourtVision. In the Mac
browser, choose Find cameras, allow camera access, select the iPhone and Start
camera. If permissions were denied, allow the browser in macOS Camera privacy
settings and the site's camera permissions, then retry. A working QuickTime
feed confirms the phone connection, not browser permission or model performance.

Keep the camera fixed. Avoid auto-framing/video effects that move or obscure the
image. Move the camera farther back if necessary to include the shooter, release,
flight, hoop and space below/alongside it; do not crop away the ending. Use bright,
even lighting, one active ball and a clear background.

## 3. Test shooting before enabling pose

1. Choose GRU. Leave court mapping OFF and pose/skeleton OFF for this first pass.
2. Enable active basket/shooting-area selection before Start. On the paused setup
   image, mark the real hoop and a shooting rectangle covering the COMPLETE ball
   flight and ending. Keep the doorknob outside that rectangle where possible.
   If it overlaps the required flight area, change the camera angle/background;
   selecting a basket does not turn a false ball detection into a correct one.
3. Confirm the selections and let processing resume. The real hoop should have
   the hoop detection; a moving real ball should have ball detections. A coloured
   user rectangle by itself is not evidence the detector recognises that object.
4. Wait 20 seconds without shooting. Record any false attempts. Then make a short
   set of 10-20 attempts containing both makes and misses, including rim bounces.
   Give each attempt time to finish before the next; keep the ending visible and
   wait several seconds after the final shot before pressing Stop.
5. Write down actual outcome, displayed outcome, extra/missed attempts and visible
   delay. Record separately for review: this live view does not save raw video or
   replay clips. Do not open another application on the same Continuity stream
   while testing; use a second camera or a Mac screen recording if appropriate.
6. Press Stop and wait for Final results. Pending should reach zero and totals
   should settle without duplicate shots. A genuinely cut-off ending may be unknown.
7. Repeat with CNN after Stop. Different live attempts are a rehearsal, not a fair
   architecture comparison. Upload the same recorded clip twice to compare models
   on identical actions and settings.

The displayed predicted shooting percentage is not accuracy. Count unknowns,
missed attempts and extras separately. No fixed confidence threshold or model
weights have been changed for the miniature setup.

## 4. Enrol ten reference shots and test later actions

1. Stop. Enable Match shots and enable pose feedback next session; it enables the
   skeleton too. Select New reference profile, enter the player's name and actual
   shooting hand. Keep court mapping off.
2. Start and select the correct person when the feed pauses. Do not shoot while
   selection/setup is paused. Keep the entire shooting motion visible, with clear
   wrists, shoulders and hips. Reselect if identity is lost.
3. Perform at least ten distinct, usable shots; record more if some are withheld.
   Ten physical attempts need not yield ten eligible references. Ball/release
   association and uninterrupted pose coverage must pass before a shot is usable.
4. Stop, review the eligible reference rows, select 10-20 and choose Save reviewed
   reference shots. Use your normal repeatable motion; makes are not required.
   Do not select uncertain identities or incomplete actions merely to reach ten.
5. Start a NEW session with the saved profile, same player/hand/camera setup and
   separate later shots. Check feedback below the live shot table. In upload mode,
   review the saved skeleton/feedback on Pose consultant after analysis completes.
6. Compare camera throughput and detection with pose off/on. If evidence is too
   sparse, feedback should be withheld. Never interpret unavailable feedback as a
   score of zero. A consistency score measures similarity to those references,
   not ideal technique, injury risk or probability of a make.

## 5. What a teammate can test

No hoop is needed to test installation, navigation, model switching, sample
playback and the bundled sample pose panel. They can also upload a recorded clip
that includes ball, hoop and shooter. A webcam can test person selection/skeleton
preview without completing the ball-linked shot/form workflow.

For NEW live shot enrolment and made/missed predictions, they need a real ball
and hoop in view. It can be a full-size hoop for functional testing; it does not
need to be miniature. A full-size test cannot certify your miniature classroom
setup. Final rehearsal should use the actual mini ball/hoop, phone, Mac, lighting
and framing. Each player needs their own reviewed references. Do not borrow the
sample profile or another player's profile for scoring.

Windows teammates can use the SAME extracted package with native Python 3.12/3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/requirements-upload.txt
.\.venv\Scripts\python.exe tools/check_dashboard_package.py
.\.venv\Scripts\python.exe -m app.main --device cpu
```

Their webcam/recorded video works independently of Apple's Continuity Camera.

## 6. Save a rehearsal record

Record: package version, OS/device, model, camera resolution, pose on/off, observed
processed FPS, actual makes/misses, correct outcomes, unknowns, missed/extra attempts,
eligible references, feedback coverage and typical delay. Save the clip and exact
settings when reporting a problem. Do not infer accuracy from the made counter.

Stop releases the camera and finalises pending shots. Ctrl+C in Terminal stops
the server. Closing a browser tab is not a substitute for a clean Stop.

Checks here can establish portable file integrity and Windows inference behavior.
They cannot establish Mac MPS performance, physical iPhone capture or mini-hoop
accuracy. Complete those checks before relying on the live demonstration in class.


## Optional room recovery (updated 21 November)

For the miniature hoop, enable **Room / miniature hoop recovery next session**
before pressing Start. This also enables basket and shooting-area selection.
The room checkbox is above the video. After Start, verify the banner says
**Active session: Room recovery ON · miniature setup** before shooting. This is
the server-confirmed mode; a checked box or "Next session" label alone is not
confirmation. The app now stops before sending frames if the server does not
acknowledge the requested mode. Turning required area selection off can no longer
silently clear room recovery. Turn room recovery off explicitly for court mode.
Select the actual rim/net and the whole ball flight, including the ending below
the hoop. Keep court mapping off in a room. Choose **Trajectory 1D CNN** for this
miniature setup; it performed better than GRU in the three reviewed room recordings.
Both models remain selectable; their checkpoint files are unchanged.
The live status reports unsupported proposals rejected; these are not missed shots.
Stop before changing mode. Leave room recovery **off** for normal court footage.

The CNN room profile starts with a one-second input. Version
`miniature_observed_window_v4` uses a roughly 0.75-second basket window only when
all 32 slots contain real observations, with at least 16 distinct observations
and six on each side of the anchor. Otherwise it keeps the previous input.
Sparse tracks keep the original two-second training span. It can accept a delayed net exit while the
tracked ball stays near the basket, but cannot use a later floor rebound as that
evidence. Supported recovery points may fill gaps; primary measurements are not
replaced. Missing interaction evidence stays **unknown (ball lost at basket)**.
The model still chooses made/missed. GRU keeps its previous room input behavior.

Earlier room-profile outcome replay against provisional assistant visual labels
(the latest demo7/v4 comparison follows below):

| Recording | Previous room profile correct | Updated correct | Wrong | Unknown |
| --- | ---: | ---: | ---: | ---: |
| demo2 | 13/13 | 13/13 | 0 | 0 |
| demo3 | 17/21 | 17/21 | 1 | 3 |
| demo4 | 14/20 | 17/20 | 0 | 3 |

No previously correct room-CNN prediction was lost across these 54 attempts.
The five previously recognised misses stay correct; demo4's only miss remains
unknown, along with two makes. Shots 1, 19 and 20 in demo4 are recovered.
These provisional labels and reused recordings informed the change, so the
results are development evidence, not independent accuracy estimates. Only six
reviewed misses are available. Demo3 still has one false miss and three unknowns.
This is an improvement, not a claim that the physical demo is solved.

The earlier tracking test recovered 13/13 attempts with no unmatched proposals.
At about 10 fps it recovered 10/13; at about 5 fps it recovered none. Those counts
predate the new outcome input profile. Rehearse at a stable,
high received frame rate. Low light, occlusion and new miniature equipment still
need testing. Stop retains incomplete endings as unknown.

Use `COURTVISION_LIVE_DIAGNOSTICS=1 bash start-dashboard-mac.sh` to record a new
diagnostic log for comparison. The log records which recovery mode was used.
The log records the room input profile and per-shot recovery/quality information.
The installed detector and CNN/GRU/pose model files have not been trained or replaced.

### Demo7 follow-up: observed short window (21 November)

The v4 CNN room profile fixes three reviewed demo7 false makes (shots 9, 14, 18)
without losing any of its 15 previous correct outcomes: 18/22 are now correct,
with 3 wrong and 1 unknown. Made recall remains 12/14; missed recall improves
from 3/8 to 6/8. Balanced accuracy is 80.36%, with unknown included in the
miss denominator. Shots 5 and 12 remain false misses, shot 10 remains a false
make, and shot 21 remains unknown. This is a partial improvement, not a claim
that the miniature demonstration is solved.

The change was selected using these development recordings. Across 80 reviewed
room examples, correct outcomes increase from 64 to 69 with no previously
correct outcome lost; two additional reviewed demo5 makes also improve. Sixteen
other saved examples lack reviewed labels and are not counted in accuracy.
Court mode and the GRU room profile are unchanged. Frozen-model court events
were compared exactly across two court clips and 24 JX/JY frame-rate cases.

For the next rehearsal, use `CourtVision-dashboard-Mac-20261121-observed-window-v4.zip`,
enable room recovery before Start and confirm the active-room banner. After one
shot and Stop, the new JSONL header should contain `room_recovery: true` and
`room_input_profile: miniature_observed_window_v4`. Individual event metadata
contains `short_window_used`; false is expected when a track lacks the evidence
needed for the shorter window. It does not mean room recovery is disabled.
