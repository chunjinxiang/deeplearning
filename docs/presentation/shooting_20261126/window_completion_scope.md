# Bounded ending-window completion

New analyses wait for genuine ending context only when the original candidate is
incomplete. Complete windows retain exact inputs. Extension is bounded to one
existing post-anchor duration; missing observations are not filled. Actual EOF
with insufficient context stays unknown. Nonterminal bounded failures use the
reason insufficient_ending_context, distinct from incomplete_recording_end.

Frozen-model replay on the 21-shot clip: both GRU and CNN improve 17/21 -> 18/21,
69.12% -> 72.06% balanced accuracy; no correct predictions lost. The other 20
raw inputs are identical. Shot 18 waits one actual 30 Hz tick (~33 ms).
The 44-shot cached regression improves GRU 32 -> 33 and CNN 33 -> 34 correct,
with no lost correct predictions, missed proposals or extras in that replay.

There are 27 true recorded-prefix cases, each before/after with both models:
108 cut-off checks. The original 20-second samples remain unknown on shot 3.
No future timestamps/positions or synthetic ending frames enter those tests.
Synthetic unit fixtures additionally isolate anchor movement, bounded timeout,
missing samples, independent queued candidates and repeated Stop behaviour.

Reproduction (compatible frozen model environment):
    python scripts/compare_window_completion.py
    python scripts/check_window_regression_44.py
    python -m unittest discover -s tests -p test_candidate_window_completion.py -v
    python -m scripts.build_upload_evaluation

recovery_before.py preserves the previous implementation for the control.
report.json, inputs.npz and regression_44.json contain the compact comparison.
Outputs and historical results are separate. tests.json records targeted checks.
Both runtime copies are synchronized; ASSETS_MANIFEST.json updates only the
changed runtime helper entry. The 16 frozen model/sampler/pose asset hashes in
frozen_before.json remain unchanged.

Restart the app and run a new analysis. Existing saved runs and previously
exported Mac packages are not automatically updated. This is development replay
validation, not new-session accuracy, miniature-hoop validation or Mac timing.
