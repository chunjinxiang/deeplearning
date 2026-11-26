# Shooting presentation — evidence update, 26 November 2026

The notebook has 44 cells, 19 plotted figures, and four embedded replay videos. Open saved outputs, or run setup and Run All. No training/model inference is performed by the notebook.

## Section locations

- Cell 3: 1. Problem, pipeline and data
- Cell 6: 2. Why YOLO11, and how I adapted it
- Cell 10: 2A. Evidence: did detector fine-tuning remove false ball detections?
- Cell 14: 3. Why I moved from image features to explicit trajectories
- Cell 18: 4. Why a GRU, and what improved it
- Cell 21: 4A. Evidence: what happened to the rim-bounce false makes?
- Cell 29: 5. Why also offer a trajectory 1D CNN?
- Cell 32: 6. Does performance transfer to another visit and camera?
- Cell 35: 7. From a classifier to the automatic application
- Cell 37: 8. Honest failure analysis: the miniature-hoop rehearsal
- Cell 40: 9. Demonstration and boundaries of the integrated product
- Cell 41: 10. Findings and next step — what I can defend
- Cell 42: Q&A backup — concise answers
- Cell 43: Evidence index and reproducibility

Section 2A adds reproduced detector counts and an actual matched-frame box comparison. Section 4A adds all 16 public prediction pairs, all four original false makes, sampled trajectories, model-input channels, reflection illustration, and four historical full-context video replays. The videos retain their original baseline prediction captions; the updated model results are in the adjacent table.

The trajectories and feature plots explain the input, not learned attention or causal reasoning. The three apparent rebound corrections are development evidence; shot 2 remains wrong. More evidence is needed on untouched, explicitly labelled rim-bounce attempts. The detector audit is not a direct comparison with an unidentified 0.68 metric.

The preparation script re-scored unchanged frozen GRU checkpoints, reproduced historical baseline scores, checked labels and track hashes, and reproduced all detector TP/FP/FN counts from cached boxes. Sources and hashes are recorded in provenance.json. Other research notebooks and models are unchanged.
