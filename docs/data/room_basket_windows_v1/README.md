# Basket windows and rim sensitivity — 21 November 2026

Decision: retain the current head-recovery package. No runtime, model, threshold or package changes were made. The three demo9 errors are not fixed by this commit.

We rescore 154 retained events from demo2–demo9, with 123 reviewed labels and 31 unlabelled events. The current CNN reproduces all saved outcomes and scores (tolerance 1e-6), including 105/123 reviewed correct and 12/15 demo9 correct. The labels are development reviews with mixed assistant/user provenance; this is not a held-out test. These are 154 physical events, not 154 × 22 independent examples. The GRU is not tuned in this experiment.

Twenty-two configurations include the baseline: four explicit time windows; two basket-neighbourhood exit windows; two controls masking points after exit while preserving the existing sample ticks and velocity scale; horizontal/vertical rim offsets of ±5% and ±10% hoop width; widths of 85% and 115%; and three averaging follow-ups. New window endpoints are sampled at 32 slots with at most one tick of snapping. Velocity scale follows physical span / 2 training seconds. The window alternatives fall back to the baseline only when fewer than 16 unique observed points or fewer than three on either side of the anchor remain. Existing unknowns are preserved. No class score selects a window. Rim trials preserve sample times and only perturb normalisation. They are sensitivity probes, not verified rim calibrations.

The first 17 configurations were inspected before adding symmetric averages and fixed-timing mask controls. This is exploratory development, not a preregistered benchmark. No further parameter search or score threshold fitting was used.

The 0.5 s before/after window fixes demo9 shot 3 (13/15) but loses 16 earlier reviewed correct predictions. Exit at 1.5 hoop widths fixes demo9 misses 3 and 7, but loses five demo9 makes and 45 reviewed correct predictions overall. The mask controls each gain one old example and lose another. Symmetric rim/width averaging leaves all outcomes unchanged. A -0.10-width horizontal shift fixes shot 3 with no reviewed correct loss, but also changes unlabelled demo5 shot 17; it is not adopted because choosing a direction from labelled outcomes is not evidence of a geometric error.

All 16 packaged frozen asset hashes match before and after the experiment. A fresh court replay checks 26 cases with both CNN and GRU (including 30/10/5 fps JX/JY cases) against the existing complete event fingerprints: all exact. The room scorer and room head-recovery helper are forbidden in that court check. No fresh raw-YOLO inference or Mac live performance claim is made.

Reproduce from the repository root with:

```powershell
.venv-integration/Scripts/python.exe scripts/experiments/evaluate_room_basket_windows.py --package outputs/room_head_recovery_v1/package_check/CourtVision-dashboard --output outputs/room_basket_windows_v1
```

This requires the local frozen package and saved input captures from the earlier head-recovery and demo9 reviews. The notebook uses the tracked report and needs no model loading or retraining to reproduce its charts. The existing court check is scripts/experiments/check_room_head_court.py; this run wrote its report into the new experiment folder to preserve prior results.
