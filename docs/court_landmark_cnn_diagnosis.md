# First Court Landmark CNN: failure diagnosis, 2026-11-03

**The primary issue is the data distribution and supervision, with model-design limitations contributing. No major coordinate-transform, landmark-order conversion, or loss-masking defect was found.** The model can memorize exact keypoints, but it does not reliably recognize them on different courts. Its visibility head behaves almost like a class-frequency predictor. Increasing model size is not supported by these results.

This diagnosis uses the frozen `first_experiment_20261102` release (54 train / 5 validation / 4 test images) and `outputs/court_landmark_cnn/first_20261102/best.pt` (epoch 15). The original test results are diagnostic evidence, not a new model-selection set. Only one new training probe was run: four **training** images, 130 optimizer steps, about 9.15 seconds on CPU. No replacement generalization model was trained or integrated.

Evidence is saved in [outputs/court_landmark_diagnostics/first_20261103](../outputs/court_landmark_diagnostics/first_20261103/). The original annotations, validated release, first experiment, integration notebook, teammate models and scoring code were preserved. SHA-256 checks cover **446 protected files; zero changed**. No commit or push was performed.

## 1. What the predictions actually do

I inspected the original [test comparison](../outputs/court_landmark_cnn/first_20261102/test_comparison.png), [unlabeled comparison](../outputs/court_landmark_cnn/first_20261102/unlabeled_comparison.png), all 63 labeled-image overlays in the contact sheets, and selected raw model heatmaps.

The coordinates **do not globally collapse to the training mean**. In normalized native-image coordinates, none of the 20 validation or eight coordinate-bearing test predictions is within Euclidean distance 0.05 of its landmark's training mean. This distance is measured in the unit image square, separately from diagonal-normalized PCK. The predictions vary substantially with the image; validation/test errors often fall at image boundaries, on other court markings, or near another predicted landmark. See [coordinate distributions](../outputs/court_landmark_diagnostics/first_20261103/coordinate_distributions.png) and [complete statistics](../outputs/court_landmark_diagnostics/first_20261103/collapse.json).

There is a substantial **B/C identity-confusion problem** at the selected checkpoint:

- C's prediction is closer to ground-truth B than ground-truth C on **34/53 training points**. The nearest-GT diagnostic is not an assertion that those predictions exactly match B; it measures confusion between nearby targets.
- **19/53 training images** with both B and C labeled have predicted B/C separation below 2% of the native-image diagonal while their true separation exceeds 3%. The corresponding counts are 1/5 validation and 0/2 coordinate-bearing test images. A near collision also occurs visually on the visibility-only test images; they have no GT pair separation and are excluded from this statistic.
- Training PCK@5% is A **100%**, B **85.19%**, C **35.85%**, D **100%**. The 80.37% aggregate hides C's failure.
- External [left-basket heatmaps](../outputs/court_landmark_diagnostics/first_20261103/heatmaps_03.png) and [right-basket heatmaps](../outputs/court_landmark_diagnostics/first_20261103/heatmaps_04.png) show broad, competing B/C responses. Separate heatmaps allow both channels to choose the same feature; there is no explicit relational or distinct-point constraint.

The test examples have different failures:

| Test image | Coordinate result | Observed failure |
|---|---:|---|
| candidate_146 | No coordinate supervision | All four not-visible targets predicted visible; B/C cluster in the distant background. |
| candidate_148 | No coordinate supervision | All four not-visible targets predicted visible; B/C nearly coincide on court markings. |
| candidate_149 | Mean 59.32 px; PCK@5% 1/4, PCK@10% 4/4 | The model finds the approximate paint region but mixes nearby corners; only D passes 5%. |
| video_test_5.mp4, frame 0 | Mean 414.13 px; PCK@5% and @10% 0/4 | Predictions concentrate near the lower image/padding boundary, far from the annotated paint corners. |

For video_test_5, raw predicted y coordinates are **524.46, 543.36, 555.46, 534.54** in a 540-pixel-high image. B/C are outside the native image. The API correctly returns `xy=None` and `visible=False` for those two despite positive visibility logits. The [actual heatmaps](../outputs/court_landmark_diagnostics/first_20261103/heatmaps_02.png) peak at or beyond the content boundary: this is a learned-response failure, not an incorrect inverse transformation. Raw candidates remain in coordinate error metrics; abstention does not erase errors.

In the unlabeled comparison, IMG_3110 frame 9000 and IMG_3111 frame 900 show B/C clustering; video_test_5 frame 300 again shows lower-edge predictions. These are new frames from existing courts, with no coordinate GT. They demonstrate repeated behavior, not independently measured generalization or accuracy.

## 2. Coordinate and masking audit

The full path was checked on **all 242 supervised points** in the release, including 640x640 photos, 3840x2160 video frames, and the 960x540 test frame.

| Stage | Actual implementation and finding |
|---|---|
| Native coordinates | Read pixel coordinates from the named annotation landmarks. Check native dimensions, image/label hashes and exact manifest targets. A/B/C/D ordering is validated. |
| Missing coordinates | Manifest normalized placeholders may contain `[0,0]`, but the trainer does **not** use these as positions. It reads only coordinate-masked native points and keeps the rest as NaN internally. |
| Resize | Aspect-preserving scale to 192x192; rounded resized width/height; centered padding with value 114. Exact rounded x/y scales are recorded. RGB conversion and normalization are consistent between training and inference. |
| Pixel centers | `canvas = (native + 0.5) * scale - 0.5 + pad`; inverse subtracts padding and divides by the same scale. Maximum native round-trip error: **0.000244 px**. |
| Independent image check | Resize real marker images with OpenCV and compare their intensity centroids with transformed coordinates, including landscape, portrait and odd dimensions. Maximum discrepancy: **0.007789 input pixels**. This checks image/label alignment independently of inverse formulas. |
| Heatmaps | `(canvas + 0.5) * 96/192 - 0.5`; unit-mass Gaussian, sigma 1.75 heatmap pixels, for each visible target. Missing channels contain exactly zero target mass. |
| Decode | Spatial softmax, argmax, local 3x3 weighted subcell position; then heatmap-to-canvas and canvas-to-native conversion. It does not average all distant modes into a global mean position. |
| Oracle decode | Feeding the exact Gaussian targets through the real decoder gives maximum error **1.080 input px**, **21.501 native px**, and **0.004880 diagonal NME**. Every oracle point passes 5% PCK. Local decoding introduces small quantization/subpixel bias, magnified on 4K images; it cannot explain the large held-out errors. |
| Coordinate loss | Masked spatial cross-entropy only on valid visible points; not-visible/uncertain points have zero coordinate gradient. |
| Visibility loss | Known visible and known not-visible points receive BCE. Uncertain/unlabeled points contribute neither loss. All-masked batches have zero finite loss and gradients. |

The release has **242 visible and 10 not-visible targets**, with no uncertain targets retained. Synthetic tests additionally cover uncertain labels. All **59 existing landmark tests passed**, including coordinate transforms, Gaussian generation, hidden/uncertain gradient masks, visibility-only batches, prediction decoding, source grouping and external conversion.

Evidence: [transform audit](../outputs/court_landmark_diagnostics/first_20261103/transforms.json), [per-point coordinate round trips](../outputs/court_landmark_diagnostics/first_20261103/coordinate_roundtrip.csv), and the actual letterboxed inputs beside the heatmaps.

A smaller design issue remains: the spatial softmax includes padding locations. Training provides no explicit valid-content mask, so a new-domain peak can fall in padding. Bounds checking correctly rejects it afterward, but does not recover the true point. The present run was not altered or postprocessed to hide this failure.

## 3. A/B/C/D identities and label review

The existing CourtVision convention is preserved: A-D is the baseline edge, B-C is the free-throw edge, and A-B / D-C are the two lane sides. “Left/right” means the court-template side, not simply the image's left/right screen position.

| CourtVision ID | Nominal template coordinate | External left basket | External right basket |
|---|---|---|---|
| A | (5.05, 0.0) | 04 | 38 |
| B | (5.05, 5.8) | 12 | 30 |
| C | (9.95, 5.8) | 14 | 28 |
| D | (9.95, 0.0) | 05 | 37 |

All **37/37 external records exactly match** the original selected numeric IDs, native coordinates and `v=2` visibility in their preserved raw source records. There are **17 left** and **20 right** basket examples. All **59 complete visible quads** are convex with the positive native-image winding used by the reviewed above-court convention; two partial and two visibility-only images are not forced into this check. All records retain A/B/C/D exactly once in the expected order.

The [original resolved skeleton](../data/court_landmark_training/first_experiment_20261102/mapping_evidence.json) connects left baseline 04-05, lane sides 04-12 / 05-14 and free-throw chain 12-13-14. On the right these are 37-38, 38-30 / 37-28 and 28-29-30. The validated right order **38/30/28/37** is already in use. Reverting to the historical **37/28/30/38** would reverse handedness. The raw export has numeric IDs/topology, not an author-provided named metric-coordinate legend; the interpretation is also checked visually.

The [local / left / right identity comparison](../outputs/court_landmark_diagnostics/first_20261103/identity_comparison.png) shows consistent physical roles. I found **no additional obvious systematic identity reversal** in this review. Convexity and winding alone are not proof of perfect point placement, and this is not a new independent annotation certification.

The full overlay review identified difficult inputs rather than a demonstrated conversion error:

| Images | Observation / remaining review concern |
|---|---|
| candidates_010-020 | Repeated views of one green residential-court group dominate local photo training. Existing upstream shear, black triangular borders, blur and salt-and-pepper noise are visible. They are not eleven independent courts. |
| candidates_030-032 | Validation views of a different grey court have similar parallel court lines, curved markings, noise and substantially different paint placement. Predictions select unrelated edges. The saved labels still follow the paint quad; no automatic relabeling is justified. |
| candidate_142 | Small, low-resolution 3x3/outdoor example; C is predicted near B. Unknown physical dimensions remain a limitation, not a reason to invent alternative targets. |
| candidates_146 / 148 | Saved as all not-visible, not as unknown. Low-resolution/multiple court features make the intended target-basket policy worth documenting before future dataset expansion. Current evaluation honors the reviewed states; none of the eight labels was changed. |
| IMG_3110 / IMG_3111 | Several overlapping floor-line systems and occasional player occlusion. Existing A-not-visible and C-not-visible labels are preserved; the network still predicts visible for both training negatives. |
| External arena images | Scoreboards, sponsorship logos, players, a free-throw circle and similar line junctions are competing features. B/C confusion appears on both basket orientations, not only one mapping. |
| video_test_5 | Different low camera viewpoint, wood floor, lighting, native aspect ratio and embedded black sidebars. GT remains at the paint corners; the predictions follow the lower boundary instead. |

All 63 labeled overlays are in [review_00.png](../outputs/court_landmark_diagnostics/first_20261103/review_00.png) through [review_15.png](../outputs/court_landmark_diagnostics/first_20261103/review_15.png); [the page index](../outputs/court_landmark_diagnostics/first_20261103/overlay_pages.json) lists them. Full-resolution overlays remain in the original run's `predictions/` folders. [identities.json](../outputs/court_landmark_diagnostics/first_20261103/identities.json) records each structural/source comparison.

Both imported photo collections were already **stretched to 640x640 upstream**; the local-photo metadata explicitly records stretching, flipping, cropping, shearing, blur and noise. Letterboxing now preserves those available pixels but cannot recover the lost camera aspect ratio or unaugmented images. The trainer itself does not stretch the videos. Video content occupies 192x108 of the 192x192 input; 4K fine lines are heavily reduced.

Every release annotation still has `geometry_review=unverified`. Pixel-role consistency does not establish that an outdoor, 3x3, arena or gym court actually has the template dimensions. No metric homography, court-distance error, or physical calibration accuracy was calculated.

## 4. Source-specific performance and overfitting

These are metrics for the frozen validation-selected checkpoint. PCK uses error <=5% of the original image diagonal. NME is mean error divided by that diagonal; native-pixel averages across different resolutions should not be compared alone.

| Split / source | Images | Visible points | Mean px error | NME | PCK@5% |
|---|---:|---:|---:|---:|---:|
| Train local | 17 | 66 | 45.44 | 0.03440 | 84.85% |
| Train external | 37 | 148 | 28.51 | 0.03150 | 78.38% |
| Train external, left | 17 | 68 | 31.50 | 0.03481 | 77.94% |
| Train external, right | 20 | 80 | 25.96 | 0.02868 | 78.75% |
| Validation local | 5 | 20 | 194.05 | 0.21440 | 10.00% |
| Test local | 4 | 8 | 236.72 | 0.22076 | 12.50% |
| Validation/test external | 0 / 0 | 0 / 0 | unavailable | unavailable | unavailable |

Within local training, the 11 green-court photos score **76.74%** PCK on 43 points; six local recording frames score **100%** on 23 points. Validation comprises three court groups, with candidates_030-032 supplying 12/20 points from one group. Test has just two coordinate-bearing images. The external examples come from 29 inferred recording groups, all deliberately confined to training because venue identity was unverified. This protects grouping but leaves **no measurement of external generalization**.

There is also a spatial distribution shift. Mean GT normalized y for A/B/C/D is approximately **0.612/0.659/0.660/0.615** in training, versus **0.399/0.377/0.432/0.442** in validation. Training uses only photometric augmentation, so it does not explicitly vary these court positions and scales. This supports a position/appearance shortcut hypothesis, without proving that a specific augmentation will solve it.

The already-existing final checkpoint (epoch 27) was evaluated on **training only**: **99.53% PCK**, NME **0.00532**, mean **6.49 px**, with C now **100%**. Its already-recorded validation score was **5% PCK / 0.26450 NME**, worse than epoch 15. It was not substituted for `best.pt`, and no new final-checkpoint test evaluation was performed. The model has enough capacity to fit the training examples; extending training alone already failed to improve validation. See [last checkpoint training metrics](../outputs/court_landmark_diagnostics/first_20261103/last_checkpoint_train_metrics.json), [original training curves](../outputs/court_landmark_cnn/first_20261102/training_curves.png), and [source breakdown](../outputs/court_landmark_diagnostics/first_20261103/source_performance.json).

## 5. Why visibility is always positive

| Landmark | Train visible / not-visible | Validation visible / not-visible | Test visible / not-visible |
|---|---:|---:|---:|
| A | 53 / 1 | 5 / 0 | 2 / 2 |
| B | 54 / 0 | 5 / 0 | 2 / 2 |
| C | 53 / 1 | 5 / 0 | 2 / 2 |
| D | 54 / 0 | 5 / 0 | 2 / 2 |

Training contains **214 positives and only two negatives** (0.93% negative), both partial local examples; all external targets are visible because of conservative dataset selection. There are no fully hidden training examples and no negative examples for B or D. Validation contains no negative visibility targets, so its 100% visibility accuracy cannot assess rejection of invisible landmarks.

The loss masks are correct. Known negatives receive BCE with weight 10, capped far below the raw 107:1 aggregate imbalance. Even the image-independent globally weighted optimum for A/C is `53/(53 + 10) = 0.8413`; B/D tend to 1. With the actual per-batch loss normalization and seeded batches through selected epoch 15, the corresponding A/C constant optimum is approximately **0.8730**. Actual training mean probabilities are **0.8722/0.9627/0.8727/0.9731**. This close agreement and their low across-image variation support a learned prior rather than meaningful visibility discrimination.

The global-average-pooling visibility head is not conditioned on each predicted location. It can learn scene-level frequency and still miss local occlusion/offscreen evidence. Simply increasing negative weight cannot supply the missing B/D negative examples. Raising a threshold based on the four test images would misuse the test set and is not justified: visible and hidden test scores overlap almost completely in [visibility_scores.png](../outputs/court_landmark_diagnostics/first_20261103/visibility_scores.png).

At the fixed 0.5 threshold the test head has **TP=8, FP=8, TN=0, FN=0**: accuracy 50%, recall 100%, specificity **0%**. The returned-visibility bounds gate loses two true positives on video_test_5, making final returned visibility **37.5%** accurate, while still rejecting none of the eight truly hidden points. Heatmap confidence/entropy are also uncalibrated and were not converted into a new acceptance threshold. Evidence: [visibility.json](../outputs/court_landmark_diagnostics/first_20261103/visibility.json).

## 6. Four-image overfitting sanity check

Four fully visible examples were selected from **train only**: candidate_010, IMG_3110 frame 0, external athens-panathinaikos-game-image-31 (left), and andorra-madrid-6 (right). The same 276,584-parameter model, 192px input, 96px Gaussian targets, masked losses and decoder were used, with fresh seed 20261103, no augmentation, batch size four, AdamW learning rate 0.003 and zero weight decay. Maximum allowed steps were 400. The probe stopped at **130 steps**, after three consecutive 10-step checks satisfied mean input error <=0.75px and maximum <=1.5px.

At step 130, all **16/16 points** pass PCK@5%. Mean input error is **0.6088 px**, maximum **0.9763 px**; mean native error is **4.6604 px**, NME **0.002377**. Native errors depend on original resolution:

| Training image | Mean original-image px error | Mean 192px-input error |
|---|---:|---:|
| candidate_010 | 1.445 | 0.434 |
| IMG_3110 frame 0 (4K) | 12.629 | 0.631 |
| External left | 2.167 | 0.650 |
| External right | 2.401 | 0.720 |

The four-image probe demonstrates that channel identities, target generation, backpropagation and decoding can learn the labeled locations to approximately input-pixel accuracy. It does **not** prove visibility learning (all 16 targets are visible), exact subpixel accuracy at 4K, or generalization.

[Visual sanity comparison](../outputs/court_landmark_diagnostics/first_20261103/sanity_comparison.png), [trace/configuration/results](../outputs/court_landmark_diagnostics/first_20261103/sanity.json), [per-point errors](../outputs/court_landmark_diagnostics/first_20261103/sanity_per_point.csv). The separate [sanity_only.pt](../outputs/court_landmark_diagnostics/first_20261103/sanity_only.pt) is a memorization probe and must not replace the first model or be treated as a calibration model.

## 7. Comparison with the mean-position baseline

The baseline was fitted only to normalized visible **training** coordinates; it does not inspect image pixels. Both methods are evaluated on the same GT-visible targets, including failed/outside CNN candidates.

| Split | CNN NME | Mean baseline NME | CNN mean px | Baseline mean px | CNN PCK@5% | Baseline PCK@5% |
|---|---:|---:|---:|---:|---:|---:|
| Train | 0.03239 | 0.14174 | 33.73 | 200.59 | 80.37% | 11.21% |
| Validation | 0.21440 | 0.25181 | 194.05 | 227.91 | 10.00% | 5.00% |
| Test | 0.22076 | 0.18485 | 236.72 | 185.03 | 12.50% | 0.00% |

The CNN beats the baseline strongly on training, slightly on validation, but **loses on test mean error/NME**. Its better test PCK does not contradict that: four moderately close points on candidate_149 coexist with four severe video_test_5 errors. Eight points on two images cannot establish a reliable ranking across future courts. The baseline also predicts visible for all eight hidden points; neither method has solved visibility. See [metric comparison](../outputs/court_landmark_diagnostics/first_20261103/baseline_metrics.png) and [GT/CNN/baseline test overlays](../outputs/court_landmark_diagnostics/first_20261103/baseline_test_comparison.png).

## 8. Ranked causes and smallest next experiment

1. **Data coverage and domain/spatial shift — strongest explanation for localization failure.** Most training images are broadcast arenas, one repeated outdoor-court group or one local recording venue. Validation/test introduce different colors, layouts, perspectives and fine line structures. Near-perfect final training performance alongside poor validation is direct evidence of overfitting.
2. **Visibility supervision imbalance — direct explanation for the visibility failure.** Only A/C have one negative example each; B/D have none, and validation has no negatives. The measured scores closely match constant-prior predictions.
3. **Weak landmark relationships and local feature ambiguity — contributing model-design issue.** Independent B/C heatmaps confuse similar free-throw corners, and the global visibility head does not test the predicted point's local evidence. This is visible on both basket orientations. It is not evidence that a larger backbone is needed.
4. **Input representation — plausible contributor, not a demonstrated transform bug.** Upstream square stretching/noise, severe 4K downsampling, different padding patterns, and no valid-content softmax mask make fine-line transfer harder. The gym heatmaps directly show boundary attraction. The small decoder bias matters for precision but is far too small to explain the observed errors.
5. **Very small, uneven validation/test support — limits selection and conclusions.** Five validation images cover three groups, three images from one group; two coordinate-labeled test images determine all coordinate test metrics. Epoch 15 is the best observed validation checkpoint even though C is not yet well fitted. Later training improves memorization, not validation.

**Smallest useful next experiment:** keep the same architecture, input resolution, original manifests and validation NME selection rule, and change **only training augmentation** to conservative coordinate-aware translation and isotropic scale variation in addition to current photometric changes. Start with modest translations (up to approximately 10% of canvas size) and scales around 0.85-1.10, rejecting transforms that move any originally visible target outside the valid image content. Transform image and keypoints together before Gaussian generation; visually check augmented overlays and rerun the four-image sanity test with augmentation disabled. Use no reflections initially, avoiding a new A/D and B/C identity-remapping issue. Treat these ranges as a proposed bounded experiment, not tuned or proven values. No such run was started here.

Report train/validation NME and per-landmark PCK separately for local/external training and each validation group. Do not select thresholds or hyperparameters from the already-inspected test failures. A future untouched holdout will be needed for an unbiased final claim. A valid-content heatmap mask, with matching target renormalization and decoding, is a separate small design ablation if edge attraction persists; it must not clamp or force uncertain landmarks into the court.

Keep visibility explicitly **unvalidated** in that next localization experiment. To make a visibility claim later, prepare a new versioned dataset with genuinely reviewed negative examples for all four IDs and negative validation examples, grouped by source/court. Review eligible existing data before collecting more; do not treat COCO `v=0` as a negative and do not move the current negative test images into training. Reweighting alone cannot create absent supervision.

No evidence supports using this model for automatic homography yet. Unknown real court dimensions, incomplete target-basket definitions on difficult images, domain shift and tiny test support remain independent limitations even after pixel accuracy improves.

## Reproduction and files added

From the project-root VS Code PowerShell terminal, the following creates a **new** diagnostic directory and runs only the bounded four-image probe:

```powershell
.\.venv\Scripts\python.exe tools/diagnose_court_landmark_cnn.py --output outputs/court_landmark_diagnostics/repeat_20261103
```

It refuses to overwrite an existing output directory. Supporting figures can be generated from the existing frozen predictions without training via the module's `supporting_figures` function. Interpretation in this report includes visual review and is not an automatic label certification.

Added source files for this task: [tools/diagnose_court_landmark_cnn.py](../tools/diagnose_court_landmark_cnn.py) and this report. Generated evidence/checkpoint files are under the diagnostic output directory and remain covered by the project's existing output ignore rules. Earlier untracked experiment files were left intact.

Validation command: `.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_landmark*.py' -v` — **59 passed**. [Preservation result](../outputs/court_landmark_diagnostics/first_20261103/preservation.json) records the protected-file check. The main notebook and original CNN implementation/trainer were not edited.
