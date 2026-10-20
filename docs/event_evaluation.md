# Shot-event evaluation

## Scope and branch

This module extracts the Phase 6.19 event-matching convention into an in-memory
function. It does not change detections, tracking, scoring rules or notebooks.

- Base commit: `f6aa33f5a58b446113dfcdb8c1b755389ac46592`.
- Branch: `feature/event-evaluation`.
- The supplied checkout was clean on `eval`; local `eval`, `2.0`, and their
  remote-tracking refs all pointed to this base. No separate base commit was
  supplied, so the current shared snapshot was used.
- Owned files: `courtvision/event_evaluation.py`,
  `tests/test_event_evaluation.py`, and this document.
- Notebook integration remains with the teammate. Do not replace the saved
  baseline with the rim-top experiment to validate this evaluator.

## Review of the supplied changes

Relative to the Phase 5 commit `0f669de`, the groupmate's branch:

- reorganises work into local development, Colab YOLO training, and diagnostic
  notebooks, and adds custom detector data and manual shot annotations;
- adds Phase 6.19 matching by video and temporal overlap instead of aligned IDs;
- adds error-clip review, exact cached replay auditing in `courtvision/review.py`,
  a notebook-only rim-top scoring experiment, and detection-gap analysis;
- leaves `core.py`, `pipeline.py`, `evaluation.py`, `features.py`, `models.py`,
  `__init__.py`, and the existing test suite unchanged.

This branch diverges from `student-baseline-rebuild` at `0f669de`; it is not a
continuation of the earlier `00`/`01`/`02` notebook conversion. Its local notebook
imports the Python package again. No attempt was made to merge the two workflows.

The saved notebook output reports 32/37 correct for the baseline and 33/37 for
the rim-top experiment. The latter also changes two previously correct makes to
unknown and one previously unknown actual miss to a predicted make. It is an
experimental trade-off, not a replacement baseline or independent-test result.
These experimental results were read from saved notebook outputs, not rerun here.

Integration issues observed (outside this task's file ownership):

- Phase 6.17 checks for root `best_custom.pt` before checking
  `RUN_FULL_VIDEO_INFERENCE=False`, so a saved-results-only run still fails
  without weights. The evaluator itself requires no weights.
- Phase 6.19 uses DataFrame index labels in its matching tuples and `.loc`.
  The extracted API uses original positional order as specified, including
  non-default or duplicate index labels. This preserves CSV-loaded baseline
  behavior while supporting general DataFrames.
- The expected prediction folders are not extracted locally. Their CSVs are
  available inside `outputs/custom_yolo_full_video.zip`. Tests can read these
  directly without changing the notebook, archive or output folders.

## Public interface

```python
from courtvision.event_evaluation import evaluate_events

summary, comparison = evaluate_events(ground_truth, predictions)
```

Both arguments are pandas DataFrames. Required columns are `shot_id`, `video_id`,
`start_frame`, `end_frame`, and `outcome`. Extra columns are allowed. Predictions
may also have `reason`.

Validation rules:

- IDs must be nonmissing, nonempty, hashable scalars. Numeric IDs are accepted.
  Duplicate `shot_id` values are rejected within each whole input, including
  duplicates across videos. IDs need not agree between the two inputs.
- ID values/types are preserved. String IDs are not stripped or rewritten:
  `clip.mp4` and `clip` are different video identifiers.
- Outcomes ignore surrounding whitespace and case; `miss` becomes `missed`.
  Ground truth accepts `made`/`missed`; predictions additionally accept `unknown`.
- Frames must be finite, integer-valued and satisfy
  `0 <= start_frame <= end_frame`. Integer-valued numbers and numeric strings
  are accepted; fractional values, booleans and missing values are rejected.
  Parsing does not truncate fractions or round large integers through floats.
- Missing/duplicate column names and invalid rows raise `ValueError` with
  input/row context. Non-DataFrame inputs raise `TypeError`.
- Empty DataFrames are supported if their required columns exist.

The function performs no file I/O and does not mutate its inputs. Dependencies
are pandas and the Python standard library only. It does not import the scoring
pipeline, PyTorch, OpenCV or Ultralytics.

## Matching

For pairs in the same video, inclusive overlap is:

```python
max(0, min(gt_end, pred_end) - max(gt_start, pred_start) + 1)
```

Only positive overlaps are considered. Sort candidates descending by
`(overlap_frames, ground_truth_row_position, prediction_row_position)` and greedily
assign pairs whose rows have not yet been used. Thus ties prefer later truth
positions, then later prediction positions. The DataFrame index is irrelevant.

No IDs, outcomes, IoU thresholds or minimum-duration thresholds influence matching.
Greedy overlap can produce fewer matches than an optimal assignment; that is an
intentional compatibility limitation, not a bug to silently correct.

## Return values

`summary` has exactly these keys:

| Key | Meaning |
|---|---|
| `ground_truth_shots` | Number of manual attempts |
| `predictions` | Number of predicted events |
| `matched` | Assigned pairs |
| `correct` | Matched outcomes equal to ground truth |
| `incorrect` | Matched, resolved outcomes that disagree |
| `unknown` | Matched predictions labelled unknown |
| `not_detected` | Unmatched manual attempts |
| `extra_predictions` | All unmatched predictions, including unknowns |
| `correct_outcome_rate` | `correct / ground_truth_shots` |
| `resolved_accuracy` | `correct / (correct + incorrect)` |
| `shot_detection_precision` | `matched / predictions` |
| `shot_detection_recall` | `matched / ground_truth_shots` |

Rates are fractions from 0 to 1, or `None` for a zero denominator.

`comparison` has exactly these columns, in this order:

```text
shot_id, video_id, ground_truth, ground_truth_start, ground_truth_end,
prediction_id, prediction_start, prediction_end, predicted_outcome,
prediction_reason, overlap_frames, evaluation
```

Every manual attempt appears in its input order, followed by unmatched predictions
in their input order. Evaluation values are `correct`, `incorrect`, `unknown`,
`not_detected`, and `false_positive`.

Unmatched manual attempts have `predicted_outcome="not_detected"` and missing
prediction fields. Extra predictions retain their video/prediction fields and
have missing ground-truth fields, including `shot_id`. Unmatched overlap is zero.
If a matched/extra prediction lacks a `reason` column, its reason is `""`.
Explicitly supplied reasons are preserved, including missing values.

Comparison columns use object dtype so missing fields can coexist with original
numeric/string IDs and exact integer frames; pandas `isna()` detects missing fields.

## Notebook integration example (not applied)

Keep input loading and output saving in the notebook. Once it has constructed
the existing `gt` and concatenated `predictions` DataFrames:

```python
from courtvision.event_evaluation import evaluate_events

summary, shot_comparison = evaluate_events(gt, predictions)
display(pd.DataFrame([summary]))
display(shot_comparison[shot_comparison["evaluation"] != "correct"])

matched = shot_comparison[
    shot_comparison["evaluation"].isin(["correct", "incorrect", "unknown"])
]
display(pd.crosstab(matched["ground_truth"], matched["predicted_outcome"]).reindex(
    index=["made", "missed"], columns=["made", "missed", "unknown"], fill_value=0
))
```

Preserve CSV IDs with `dtype={"shot_id": str, "video_id": str}` when leading zeros
are meaningful. The evaluator cannot restore zeros lost before it is called.
Do not call the legacy ID-aligned `evaluate_shots` on these temporally matched inputs.

## Tests and baseline source

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_event_evaluation.py -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_*.py" -v
```

`-B` avoids generating bytecode files. Synthetic cases exercise matching, exact
tie rules, validation, missing data, empty inputs, ID preservation and immutability.
They are software checks, not basketball performance measurements.

The optional integration test uses:

1. `data/fixed_camera/shot_ground_truth.csv`.
2. `outputs/custom_yolo_full_video/my_basketball_video/shots.csv`.
3. `outputs/custom_yolo_full_video/3pthrows_indoors_ground_1/shots.csv`.

If both prediction files are extracted, they are used. Otherwise, both prediction
CSVs are read in memory from the supplied `outputs/custom_yolo_full_video.zip`,
with member paths beginning `custom_yolo_full_video/`. Sources are never mixed.
Missing baseline data produces an explicit skip; unexpected available data fails
the baseline assertions instead of substituting synthetic predictions.

A separate optional check compares matched prediction IDs against
`outputs/shot_evaluation/shot_by_shot_comparison.csv` if supplied. Absence is an
explicit skip and does not prevent checking the counts/rates/confusion matrix.

The fixed baseline to reproduce is:

| Actual | Predicted made | Predicted missed | Unknown |
|---|---:|---:|---:|
| Made | 27 | 3 | 0 |
| Missed | 1 | 5 | 1 |

37 manual attempts (30 made, seven missed), 37 predictions, 37 matches,
32 correct, four incorrect, one unknown, zero unmatched attempts and zero extra
predictions. Correct-outcome rate is `32/37` (86.49%); resolved accuracy is `32/36`
(88.89%); event-detection precision and recall are both 1.0.

These are development recordings used in detector/scoring development, not an
independent test set. One-frame overlap counts as a match, so matching rates
alone do not establish precise event boundaries. No new video inference,
training or scoring experiment is needed to run this evaluator.

## Verified handover results (20 October 2026)

The full test command above discovered **48 tests: 47 passed, one skipped**.
This includes all 22 existing Phase 5 tests, 24 new synthetic/API tests, a passing
real-CSV baseline integration test, and the skipped original-comparison ID check.
The original comparison CSV was absent; its ID cross-check was not claimed to pass.

The real integration test read the manual CSV and both prediction CSVs directly
from the supplied ZIP without extracting anything. All baseline counts, rates
and the confusion matrix above were reproduced. This verifies evaluation of the
saved predictions, not their reproduction by fresh YOLO inference or a new
assessment of manual-label quality. The rim-top experiment was not rerun.

Input SHA-256 fingerprints:

```text
data/fixed_camera/shot_ground_truth.csv
337ee732792f4def166f106d88d1d998862059c4886a3703679bbea0e9e63a7b

outputs/custom_yolo_full_video.zip
96abda1b7e24bb0f4fa77ff225c7fca9882e81b10ebb64e3ce6790a76ce00c0d

ZIP member: custom_yolo_full_video/my_basketball_video/shots.csv
227c6654653877c6898161c28b6d9f8d9159d5bf373478b92bf30df3e8f23628

ZIP member: custom_yolo_full_video/3pthrows_indoors_ground_1/shots.csv
cca414f8f7108280795028eade5d9faa350f055f225dc3eb0becad1526e64214
```

No existing source file, notebook, configuration, annotation, prediction or
dependency file was edited. Integration remains pending; the module is ready
for the teammate to import when updating Phase 6.19.
