# tests/

Software checks: they confirm behaviour and parity, not model accuracy.

```bash
node --test tests/*.js
```

```bash
python -m unittest discover -s tests
```

- **Node (`*.js`)** covers dashboard front-end logic: live statistics and **result timing**, **posture-cue parsing**, session transport, pose overlay, court and region helpers.
- **Python (`test_*.py`)** is grouped by file prefix:

| Prefix | Area |
|---|---|
| `test_courtvision`, `test_trajectory_*`, `test_video_classifier`, `test_hoop_recovery`, `test_room_*`, `test_shooting_workflow`, `test_candidate_window_completion` | Shooting models and pipeline |
| `test_pose_*` | Pose data, models, scoring, frozen loading, exports |
| `test_backend_*`, `test_*location*`, `test_*contact*`, `test_release_matching`, `test_batch_location_review` | Court backend and location evidence |
| `test_live_*`, `test_dashboard_*` | Live camera dashboard |
| `test_recorded_*`, `test_combined_results`, `test_integration_recorded` | Recorded review and integration |
| `test_upload_*` | Upload workflow |

Some tests need local model assets (`live-demo/assets/`, `outputs/`) or GUI libraries, and error or skip without them.

`fixtures/` holds small committed inputs for tests.
