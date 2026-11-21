# Demo11 shooting review and demo1_pose selection diagnosis

Review only. Model files and application behaviour are unchanged. report.json records source paths, hashes, provisional labels, matched logs, and the limits of the evidence.

demo11 matches 20261121T134216Z-006193e3.jsonl, approximately video time +90.6 seconds. Six visible made baskets: first unknown, remaining five made. This is 5/6 correct including the unknown, or 5/5 among classified attempts. It supplies no miss-recognition evidence. The first unknown says basket_interaction_not_observed; this is an evidence rejection, not a neural missed prediction. Original frame inputs have not been rescored.

demo1_pose matches 20261121T134656Z-50295f88.jsonl, approximately video time +55.1 seconds. The selection loss near screen time 5.5 seconds corresponds to log 60.603 seconds. The previous loss at 18.888 seconds is outside the supplied screen recording. Tracking-guard replay reproduces both using the actual logged player boxes: pair IoU 0.671 and 0.478 exceed the 0.2 ambiguity guard. Frame gaps 0.184 and 0.177 seconds are below the 0.5-second timeout. Matching top-box overlaps 0.966 and 0.700 exceed the 0.3 minimum. Thus the ambiguous-box guard, not a timeout or missing weights, clears the selection. Synthetic joints isolate this guard; no new reference windows are asserted. All ten subsequent events are unmatched, with zero usable references.

sample_navy_v1 JSON/NPZ checksum and shape are valid, but sample_only is true: these are the ten bundled recorded-court references, not personal room enrolment. Preserve this profile and do not relabel it as personal data.

Next proposed work: use current pose evidence to distinguish duplicate boxes around one person from genuinely overlapping people, keeping ambiguous identities unmatched. Test a short two-shot enrolment before collecting ten references. Do not change shooting detections or classifier weights as a side effect. Full camera-area clips are local outputs; dense basket sequences and a before/after selection figure are tracked for notebook review.
