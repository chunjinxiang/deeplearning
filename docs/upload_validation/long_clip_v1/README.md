# Longer upload shooting comparison

Source-verified 180-second recording, 21 reviewed attempts (4 makes, 17 misses).
Frozen CNN/GRU; identical proposals and raw trajectory features. No model tuning.
See findings.md and the executed notebooks/integration/upload_workflow_evaluation.ipynb.

Primary result: 17/21 correct, 69.12% balanced accuracy, 1 unknown for each model.
Both detect all 21 labelled attempts with no unmatched extras. Shot 18 is unknown
because its nonterminal candidate window has 37 post-anchor ticks, one short of
38; the recording has not ended. This behaviour is documented, not changed.

Reproduce with the upload environment (av==19.0.2 and frozen model dependencies):

    python scripts/evaluate_long_upload.py --root . --out outputs/upload_long_clip_v1
    python scripts/render_long_upload_review.py --root . --out outputs/upload_long_clip_v1

The inference script verifies source/label hashes before processing and cache
hashes before reuse. It checks frozen assets and production code before/after.
Heavy detections and full-action review clips remain in ignored outputs/.
These compact evidence files support notebook review without re-running inference.
After deliberate evidence refresh, execute python -m scripts.build_upload_evaluation
with nbformat, nbclient and ipykernel available. Notebook reading never trains.

This is previously evaluated same-visit footage. Four made attempts are not enough
to claim generalisation or select a new default model. CPU component timings are
not end-to-end app performance; pose/court are disabled for this comparison.
