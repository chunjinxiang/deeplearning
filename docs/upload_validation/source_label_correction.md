# Upload sample evaluation correction — 17 November 2026

The earlier 0/2 classification result used the wrong video's labels and is withdrawn.
The portable sample derives from recording 02's 375–555 second segment (its first
20 seconds), not recording 01's first 330 seconds. Matching prior labels are in
data/practice_mlp_test_v1/shot_ground_truth_assistant_v1.csv. The first two actions
are reviewed misses. The third is a reviewed miss in the full source, but its
ending is outside this excerpt. No source label was changed to fit predictions.

Fresh CPU replay produced missed, missed, unknown for both frozen architectures.
Thus the two fully visible misses are correct; the third remains unscored. There
are no makes here, so made recall and balanced accuracy are not reported. This
is development evidence, not a new independent evaluation or model improvement.

On identical detections the upload adapter and existing direct live pipeline have
identical events, measured ball tracks, sampled frames, raw 32x6 inputs and
normalised inputs for both architectures. Removing regions, controlled JPEG90
encoding and replaying the retained historical browser cadence did not change
these three decisions. Pose/court inference was not rerun.

All 32 packaged assets are unchanged. The earlier reviewed_sample.json and its
saved model predictions are retained as historical evidence. The old notebook is
archived under archive/notebooks/integration/upload_workflow_evaluation_pre_lineage_audit.ipynb.
The current notebook has source comparisons, trajectory plots, exact input
differences, ending frames and a corrected count table, with executed outputs.

See input_diagnosis_v1/report.json for fresh replay evidence and
data/shooting_workflow_smoke_v1/source_lineage_v1.json for hashes and label identity.
The previous assets ZIP's README also contained the incorrect first-three-label
mapping. Its model files remain valid, but do not use that README's evaluation
labels; use this correction and the matching label CSV instead.
