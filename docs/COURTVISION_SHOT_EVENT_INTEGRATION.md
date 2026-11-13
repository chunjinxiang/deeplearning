# Shot events, statistics and standalone charts

CourtVision accepts shot predictions after a player-mapping segment finishes. The existing optional `LocalShotBaseline`, a trusted Python `ShotOutcomeProvider`, and data-only JSON imports feed the same normalization, release-time lookup, statistics and renderer. No change to the person detector, temporal tracker or homography is required.

## Notebook workflow

1. Open your video, select a reference frame, click the four corners, preview and explicitly confirm calibration. Process a short segment and collect its results as before.
2. In section 8, choose **Import shot events JSON**, or run the existing optional shot baseline and choose **Use / preview current events**. The preview shows statistics, source evidence and unresolved-location reasons.
3. Choose **Generate 2D Shot Chart**. The notebook displays the image and links to all seven exports. **Open saved chart PNG** opens the image separately. No combined-video regeneration is needed.
4. **Save model handoff template** creates an empty JSON envelope with the current source/session/run identity. Give this and the contract below to the model author. Do not change identities to force unrelated predictions to import.

The 12-section workflow, safe 151-frame default, long-run acknowledgment, four-corner confirmation and Mode A/B behavior are retained. No events means no invented shots; an analysis with no localized made/missed events can still generate statistics and a court without markers.

The collapsed **SYNTHETIC chart demo** creates a separate fixture video, service and output folder. It never imports into the selected video's session. Synthetic charts carry a visible warning. Its sample outcomes are test data, not inference evidence.

## Contract 1.1

The frame/player contract remains 1.0. Shot Event 1.1 extends the existing shot field names; there are no competing `court_xy`, `release_timestamp_sec` or `outcome_confidence` aliases. The original provider contract remains available at `GET /schemas/shot-event?version=1.0`. Current normalized schema: `GET /schemas/shot-event`; import schema: `GET /schemas/shot-import`. These same schemas appear in OpenAPI.

An import envelope requires `schema_version` (`1.1`, or legacy `1.0`), `source_sha256` (64 lowercase hex characters), `run_id` and `events`. Optional `session_id` must match. `data_kind` defaults to `model_predictions`; `synthetic_demo` is only accepted by a service explicitly configured for isolated synthetic fixtures. This is a provenance declaration, not automatic verification of a model's truthfulness. Existing collection metadata such as `frame_range`, `analysis_id`, `diagnostics` and `summary` can accompany a reimport; statistics are always recalculated.

| Event field | Input and normalized meaning |
|---|---|
| `schema_version` | Optional input `1.0`/`1.1`; normalized output `1.1` |
| `shot_id` | Required stable event ID, unique within the run; 1–160 ASCII letters/digits/`_.:-` |
| `outcome` | Required `made`, `missed`, `unknown`; case-insensitive input; legacy `miss` normalizes to `missed` |
| `outcome_source` | Required versioned provider identifier, same syntax as shot ID |
| `release_frame`, `release_timestamp` | Nullable absolute source frame and time in seconds; never inferred from the outcome time |
| `outcome_frame`, `outcome_timestamp` | Nullable absolute decision frame/time; at least one release or outcome time/frame is required |
| `confidence` | Nullable model outcome score in [0,1]; no invented confidence or calibrated-probability claim |
| `shot_attempt_confidence` | Separate nullable attempt score in [0,1] |
| `shooter_track_id` | Nullable persistent `association.id` from saved results; never `player_id=d0` or frame-local `Obs` labels |
| `release_court_xy` | Nullable `[u,v]` in unitless local paint coordinates, resolved at release only |
| `coordinate_system` | `local_paint_unit_v1`, `unitless`, with the existing origin/axes/support metadata; output includes the complete existing contract |
| `association_status` | Output `associated_estimate` or `unassociated`; backend verifies saved identity evidence |
| `mapping_status` | Output `mapped`, `mapped_extrapolated` or `unavailable`; explicit input `unavailable`/`rejected` preserves provider abstention |
| `source_sha256`, `session_id`, `run_id` | Added to every normalized event; any supplied value must match the current context |
| `player_label`, `player_color` | Derived nullable presentation fields; colors follow persistent identity, not outcome |
| `association_reasons`, `mapping_reasons` | Derived reason lists for identity/location acceptance or abstention |
| `position_provenance` | Requested identity, supplied coordinates/metadata, frame/time derivation, resolution basis and backend uncertainty |
| `evidence`, `uncertainty` | Optional JSON objects from the provider, retained separately from calculated totals |

Minimum event example, without an invented shooter or release:

```json
{
  "shot_id": "team_v1_attempt_001",
  "outcome": "unknown",
  "outcome_source": "team_model_v1",
  "outcome_frame": 140
}
```

The containing envelope must identify the real processed source/run. All event times must lie in that segment. Zero-based frames and seconds are absolute within the original video, **not** relative to the selected clip. For a segment beginning at frame 1000, model-relative frame 20 must explicitly become source frame 1020. A provided frame derives its missing timestamp as `frame / FPS`; a provided timestamp derives its nearest source frame, recorded in provenance. If both are given they must agree within half a frame. Release cannot follow outcome. The backend does not guess clip offsets or substitute later frames. Variable-frame-rate timing currently uses the admitted nominal FPS grid; adapters must align to this grid or abstain.

Invalid fields, unknown extra event keys, nonfinite numbers, bad ranges, incompatible coordinate systems or mismatched identities fail clearly. At most 5,000 unique events per run and 8 MiB JSON per import are supported. Schema validation does not establish shot accuracy or ground truth.

## Identity and location rules

For a supplied shooter ID, lookup uses the exact release frame when available. The saved association must have that ID and be reliable, and camera registration must be valid. Explicit provider `association_status=unassociated` preserves abstention even if an ID was supplied. If release is unknown, a reliable identity at the outcome frame may support player statistics, but **its outcome-time position is never used**. Unsupported IDs become null with the original request retained in provenance. No nearest-player assignment is made.

Location requires known release, supported identity and accepted raw mapping. A suppressed contact/position estimate keeps the shot unlocalized. Prefer a valid estimate; fall back to accepted raw coordinates only when an estimate is absent and not suppressed. Explicit provider `mapping_status=unavailable/rejected` remains null, retaining the optional baseline's stricter departure/contact checks. There is no interpolation or stale-position fallback across cuts, failures, gaps or identity switches.

Supplied coordinates are retained only when the coordinate system is compatible and they agree with the accepted raw/estimated release location (absolute tolerance `1e-8`). Otherwise finite unvalidated coordinates become null with a reason while the outcome still counts. Incompatible metric/axis metadata is rejected. Extrapolated positions retain their qualification. A point is never clamped to the paint or replaced by `(0,0)`. `measured_floor_contact` remains false.

## Counting and overlap

One `shot_id` contributes once. Identical normalized retries are no-ops, including reimporting the service's resolved JSON. Changed predictions for an existing ID return `409 shot_conflict`; the entire import is atomic. Use stable IDs for the same physical attempt. The backend cannot recognize that two **different** IDs describe one physical shot. Running `analyze_shots`/`POST .../shots` explicitly replaces the active analysis; immutable earlier files remain on disk.

Overall made/missed includes unassociated and unlocalized outcomes. Player totals require a reliable identity. Unknown contributes to neither makes nor misses; shooting percentage is `100 * made / (made + missed)`, rounded to one decimal, null/N/A when the denominator is zero. Confidence does not weight counts. Summaries also report unknown, unassociated, unlocalized, extrapolated and plotted-event counts. A located unknown is not a made/missed chart marker.

The chart reuses the existing tan/white half-court drawing. Made = hollow circle; missed = cross. Player 1 green, 2 blue, 3 orange, 4 purple; further IDs use deterministic colors. Per-player cards above the court double as the color legend. Unknown/unlocalized events remain in JSON/CSV and the notebook table. Nearby/coincident markers retain their exact coordinates; numbered callouts expose their event-table rows and multiplicity. No jitter alters release positions. Dense groups show the first eight row numbers plus a remaining count; full group membership is in chart data. Dense charts can still require the event table to distinguish individual marks.

The template transform is display-only: `x=5.05+4.9*u`, `y=5.8*v`. It is not a metric conversion, surveyed court or independently validated player location.

## Plug in the teammate model

Reuse `courtvision.backend.shots.ShotOutcomeProvider.analyze(context)`. `ShotContext` supplies the admitted video, inclusive processed range, saved `get_result(frame)`, detector, optional hoop reference, source/session/run identity and data kind. A trusted adapter returns `{"events": [...], "diagnostics": {...}}`. Keep framework/weights/loading decisions inside that adapter, after reviewing the actual model code. No executable plugin/model upload endpoint was added.

```python
from courtvision.backend.shot_events import JsonShotProvider

# document is the teammate's JSON envelope for this exact completed run.
collection = service.import_shots(sid, document)       # merge/idempotent
summary = service.get_shot_summary(sid)
manifest = service.render_shot_chart(sid)

# A data-only provider also fits the existing replacement interface:
provider = JsonShotProvider(document)
collection = service.analyze_shots(sid, provider=provider)  # explicitly replace

# Future reviewed Python adapter uses the same methods:
# service.analyze_shots(sid, provider=TeammateProvider(...))
# create_app(service, shot_provider=TeammateProvider(...))
```

Do not infer shooter identity from the teammate model's box index. Match its identity evidence to CourtVision's saved association IDs explicitly, or leave the ID null. A model that only returns an outcome and decision timestamp is fully supported. A model with a release estimate can supply it independently; no release is fabricated from the basket decision.

The existing `LocalShotBaseline` still reuses the original ball tracker, trajectory/attempt scorer, hoop tracking and shooter-association helpers without algorithm changes. Its conservative UNKNOWN and null-location semantics remain. Legacy baseline 1.0 output is validated before service normalization into 1.1.

## HTTP example

Routes follow the existing `/sessions/{sid}` conventions; these are synchronous post-processing operations. The session and mapping run must already exist. Example importer using `httpx`:

```python
import json
import httpx

sid = "s_your_current_session"
base = f"http://127.0.0.1:8000/sessions/{sid}/shots"
document = json.loads(open("teammate_result.json", encoding="utf-8").read())
with httpx.Client(timeout=120) as client:
    response = client.post(base + "/import", json=document)
    response.raise_for_status()
    print(response.json()["import_result"])  # added / duplicates / total
    summary = client.get(base + "/summary")
    summary.raise_for_status()
    print(summary.json()["overall"])
    response = client.post(base + "/render", json={
        "analysis_id": response.json()["analysis_id"]})
    response.raise_for_status()
    for item in response.json()["files"]:
        print(item["name"], "http://127.0.0.1:8000" + item["url"])
```

For one unassociated made event, summary `overall` contains `made:1`, `missed:0`, `classified_attempts:1`, `shooting_percentage:100.0`, `unknown:0`, `unassociated_events:1`, `unlocalized_events:1`, `plotted_events:0`; `players` is empty. This illustrates counting only, not measured performance.

`GET .../shots` retrieves normalized results. `GET .../shots/artifacts` retrieves the latest manifest. `POST .../shots/render` accepts an optional current `analysis_id`, rejecting stale requests with 409. Each manifest exposes seven relative URLs, MIME types, byte counts and hashes; `GET` those URLs for file bytes. The PNG is inline, others downloadable attachments. Paths are allowlisted and checked against session/run; clients cannot request arbitrary filesystem files. New imports invalidate the active chart; identical retries retain it. A calibration/run change clears current shots/charts. Earlier artifact sets are immutable, with downloads valid while their run remains current.

Exports are `shot_chart.png`, `shot_chart.svg`, `shot_chart_data.json`, `shot_events_resolved.json`, `shot_events.csv`, `shot_summary.json`, `shot_summary.csv`. CSV includes nulls as blanks and structured evidence as JSON strings. The server remains a local, unauthenticated, single-worker prototype; sessions are not restored after restart even though artifacts persist locally.

## Runnable synthetic importer/demo and tests

From the repository root, use a **new** output directory:

```powershell
.venv\Scripts\python.exe -m tools.demo_shot_event_integration --output outputs/SYNTHETIC_shot_demo_new
```

This creates a textured synthetic video with four fixture jerseys, runs existing calibration/registration/identity mapping with explicit synthetic boxes, imports fourteen labeled synthetic outcomes twice and renders all artifacts. It verifies unchanged raw player results. Expected fixture totals: 8 made, 4 missed, 2 unknown; one unassociated event; two unlocalized events; four player summaries; 14 duplicates on retry. It uses no model weights or real video. The JSON payload and demo result are saved beside the service artifacts. Never relabel this data as production inference.

Focused tests with the project's prepared optional HTTP runtime:

```powershell
outputs\backend_mvp_20261110\runtime\Scripts\python.exe -B -m unittest tests.test_backend_shot_integration tests.test_backend_multi_shots -v
```

All backend tests and research gates:

```powershell
$testModules = @(Get-ChildItem tests/test_backend*.py | ForEach-Object { 'tests.' + $_.BaseName })
outputs\backend_mvp_20261110\runtime\Scripts\python.exe -B -m unittest @testModules tests.court_registration_v2.test_research_registration -v
```

Without optional HTTP dependencies, HTTP tests explicitly skip. Validation for this implementation loaded already-installed HTTP dependencies from `outputs/backend_inference_validation_deps` and used the project `.venv`; no installation/download/training occurred. See [implementation report](../outputs/backend_shot_chart_20261113/IMPLEMENTATION_REPORT.md) for actual results, chart paths and the fresh Court A regression.

## Remaining limits

- No demonstrated real Made/Missed accuracy from synthetic fixtures. The existing permitted real baseline evidence contains one UNKNOWN event with null shooter/release/location; it is tested separately.
- Persistent IDs are conservative run-local continuity segments, not verified people or cross-camera identities. Contact and extrapolated geometry remain uncertain.
- External positions without matching accepted release evidence stay unlocalized; metric coordinates and independently calibrated court systems need an explicit future adapter.
- The FPS timeline is approximate for variable-frame-rate media. No automatic clip-offset or timestamp synchronization is inferred.
- Many players/dense overlapping shots can make a static chart large or crowded; JSON/CSV retain every event. The half court is illustrative.
- Data-kind/source metadata and schema checks do not prove a third-party provider's accuracy, authorship or legal rights. Existing media restrictions, source checks and research/training gates remain unchanged. Inference imports never add annotations, datasets or training permission.
