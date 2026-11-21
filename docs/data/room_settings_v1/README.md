# Room setting delivery fix

Demo6's log records OFF although the user reports checking room recovery before
Start. Its recorded panel lacks the latest above-video controls. The exact
browser state cannot be reconstructed, but a compatibility gap was reproduced:
the previous real transport accepted a request containing `regions_enabled`
without `room_recovery`, and accepted the simulated server's OFF response because
its acknowledgement check only ran when the request already contained a boolean.
The API also defaulted omitted settings to OFF. This is a real silent fallback;
it is not evidence that the user forgot to check the box.

The fix:

- Capture and copy settings at the Start click, before busy callbacks or camera
  startup. Compare the assembled room value with the actual checkbox.
- Reject missing controls, missing room options and non-boolean room values.
- Send matching explicit JSON `room_recovery` and `X-Room-Recovery: on/off`.
- Validate both at the dashboard API before loading models or replacing a live
  session. Missing/mismatched requests receive HTTP 409 with a reload message.
- Retain server acknowledgement checking before frames can be sent.
- Version static asset URLs so newly loaded HTML requests matching scripts.
  An already-open old document must still be reloaded; it cannot silently start
  through the updated endpoint.

This changes only configuration delivery. The profile remains
`miniature_reflection_average_v3`; weights, threshold, trajectory inputs and
court inference are unchanged. It does not fix the separate demo6 85.6 s false
miss. The standalone no-form transport contract remains supported; the dashboard
HTTP start contract intentionally rejects legacy callers that omit the mode.

`report.json` records the before/after transport reproduction, 132 passing
Python checks, 25 passing JavaScript checks, 16 frozen asset hashes and six
unchanged inference source hashes. Checks cover ON/OFF, missing/conflicting
settings, stale HTML, actual camera-controller startup, cancelled startup,
acknowledgements, diagnostic headers, pose/court flows and Stop. Browser tests
use a simulated DOM; no remote Mac/Safari rehearsal is claimed.

Notebook `notebooks/integration/recorded_pipeline_evaluation.ipynb` cells
126–129 are executed; setup is 127. Earlier 125 cells are preserved. The diagram
is `docs/figures/room_setting_delivery.png`.

JavaScript regression command:

```text
node --test tests/test_live_regions.js tests/test_live_session.js tests/test_dashboard_live.js tests/test_room_startup.js
```

Python regressions use the dashboard/session/region/room/pose/form/court tests
with the existing verified packaged assets (local `live-demo/assets` is absent).
The test helper sends explicit court OFF unless a test requests ON; compatibility
tests deliberately bypass that helper and send the incomplete requests.

For Mac, extract the new room-settings ZIP into a fresh folder, stop the old
server, close its tab and run:

```bash
COURTVISION_LIVE_DIAGNOSTICS=1 bash start-dashboard-mac.sh --port 8767
```

Open `http://127.0.0.1:8767/?mode=live`. Choose CNN, check room recovery, then Start.
Confirm the active ON banner, do a short test and Stop. The new diagnostic header
must report `room_recovery: true` and the v3 profile. Logs are under
`outputs/live_diagnostics`; logging does not itself enable room recovery.
