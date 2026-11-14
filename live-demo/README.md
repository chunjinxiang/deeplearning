# CourtVision live shooting demo

**Main dashboard option:** the same engine and CNN/GRU models now also run inside
the main Shooting dashboard on port 8766. See [the live dashboard guide](../app/live/README.md)
and use `CourtVision-dashboard-live-form-Mac-v1.zip` for that interface with optional shooter selection, skeleton preview and evidence-gated pose feedback. See the guide for the current live coverage limits. This guide below
describes the standalone port-8765 interface. Both remain supported.

Use your iPhone as the camera and your MacBook Pro M4 for inference. The laptop browser displays YOLO11 ball, hoop and player detections, the observed ball trail, and the selected frozen trajectory model's made/missed decisions. Only the laptop's loopback address receives camera frames. Camera sessions are ephemeral.

## Before going to the court

1. Transfer **CourtVision-live-demo-Mac-model-options-v1.zip** to the Mac and extract it. It contains the model weights, the shared CourtVision code and a silent 20-second sample from an earlier practice visit.
2. Install a native Apple Silicon-compatible Python (Python 3.12 universal2 is a suitable choice). Open Terminal, type `cd ` with a trailing space, drag the extracted **live-demo** folder onto Terminal, and press Return. [Python for macOS](https://www.python.org/downloads/macos/)
3. Run `bash start-mac.sh`. The first launch downloads the dependencies. Do this on Wi-Fi before the demonstration. Subsequent launches reuse the local environment. Keep Terminal open while using the demo.
4. A browser opens at **http://127.0.0.1:8765**. Choose **Play practice sample**. Look for boxes, orange ball positions and a numbered shot result. This checks the model files, playback, and inference on your actual laptop. The speed line reports frames processed per second. On an MPS startup or inference error, stop the server with Ctrl+C and run `bash start-mac.sh --device cpu`.

## Connect the iPhone

1. Use an iPhone XR or newer on iOS 16 or later, signed into the same Apple Account with two-factor authentication as the Mac. Turn on Wi-Fi and Bluetooth on both devices. On iPhone, enable **Settings → General → AirPlay & Continuity → Continuity Camera**. A USB data cable is a practical choice at the court. Trust the Mac if prompted. [Apple's Continuity Camera guide](https://support.apple.com/en-au/102546)
2. Mount the phone in landscape, lock it, and point its rear camera at the court. Keep the shooter, ball arc, hoop and space below the net in view. Use one basket and one active ball. Disable Center Stage or other framing effects so the camera angle stays fixed.
3. On the **Mac browser page**, click **Find cameras**, allow camera access, select your iPhone by name, and click **Start camera**. If only the Mac camera appears, try the iPhone in FaceTime's Video menu, quit FaceTime, then click Find cameras again. Check camera access for the browser in **System Settings → Privacy & Security → Camera**, and allow access to this localhost site.
4. Take a few spaced-out warm-up shots. The white dashed box shows the selected hoop. After an attempt proposal the demo collects its ending before showing the result, usually a few seconds after release. The result shows how many of the GRU's 32 samples had tracked positions. **Insufficient track** means the attempt was detected but the observations were too sparse. If no proposal is detected, the shot count stays still.
5. **Stop** releases the camera, waits for the frame already being processed, and closes pending proposals. Wait for **Pending attempts closed; final totals shown** before restarting or closing the tab. The final shot history remains visible. A complete ending can be scored; a short ending is **unknown / Ending not recorded**. **Retry finalising** means the server has not confirmed final totals. Starting again resets the counters and shot history. Ctrl+C in Terminal stops the server. For a separate formal evaluation, stop the live demo and record a separate uninterrupted clip in the iPhone Camera app. This demo does not save your raw live video.

### If QuickTime shows the iPhone but CourtVision appears stuck

Quit QuickTime and FaceTime, keep the CourtVision tab in the foreground, and select the iPhone by name. The small **Source preview** shows the camera before inference. The large view shows the most recently processed frame. A paused source can recover in place. If the source preview moves while the page says **Waiting for model inference**, check Terminal; try the CPU launcher if it reports an MPS error. If the preview moves but the page keeps waiting for **new video frames**, try the same localhost address in a second browser after stopping the first session.

## How it works

- The browser sends one timestamped JPEG at a time. Old frames are skipped when inference is busy. Tracking and model sampling use a 30 Hz time grid based on video timestamps. The camera rate and processed rate can differ.
- The existing adapted **best_custom_v2.pt** detector supplies ball, hoop and player boxes. The existing head-aware tracker links measured ball positions across frames. For the portable demo it uses the whole image, with its movement limit scaled for image width. The existing attempt detector proposes windows. Its geometric outcome is discarded.
- The **combined GRU** uses the saved three-seed ensemble, its original normalisation and its own sampler: 32 positions/motion samples, up to 0.75 s before and 1.25 s after the basket anchor. Reflection was a training augmentation. Live inference uses the observed orientation. The decision comes from the model. A demo coverage gate requires six distinct observed sample frames and observations on both sides of the anchor.
- The live version uses inexpensive YOLO tracks, automatic attempt windows and skipped camera frames. The new-visit notebook evaluation uses SAM tracks and annotated attempt boundaries. Its **85.23% JX / 88.64% JY** Combined GRU scores are recorded-video classification results, **not measured live-demo accuracy**. A compatibility audit reproduced all 176 frozen GRU labels when the portable scorer received the same cached inputs; this checks model packaging, not the upstream live tracker. The demo's extra coverage gate can also abstain on otherwise resolved predictions. See the existing evaluation notebook section **Live-demo compatibility: same GRU, different input pipeline**.
- The evaluated recovery path runs a second independent ball tracker within six hoop widths of the basket. It can recover attempts missed when the original tracker follows a distant distractor. Cyan dots show this recovery track; orange dots show the original track. Neither track changes the trained model.
- Recovery proposals wait an additional three seconds for the original tracker. Shared measured trajectories are deduplicated, and a same-basket original proposal takes precedence over a substantially overlapping recovery proposal. The shot history and totals are replaced from the server's accepted event list, so a later correction cannot leave a duplicate row. Shot numbers can change during reconciliation; the final list is stable after Stop.
- Stop, sample-video ending and a camera-ended event all use the same finalisation path. The server uses the last **processed frame**, not wall-clock time, and never invents missing ball positions. Repeating Stop returns the same final result. Unknown attempts are counted separately from makes and misses.
- Retrieval activity, multiple balls, the wrong hoop, or very sparse tracking can still generate incorrect or absent proposals. Reframe and restart if needed. Closing a tab is only a best-effort finalisation; use Stop first. This demo does not persist live sessions or raw video to disk.

## Repository and transfer

Commit the launcher, source files, requirements, this guide and the folder's .gitignore. Generated assets, local environments, clips and transfer ZIPs stay outside Git. On the original project machine, run `python prepare_from_project.py` inside this directory with the project video environment to recreate the portable assets from the existing project checkpoints. The Mac ZIP already includes them.

## Run the updated app on Windows

From the `deeplearning` root, using the existing video environment:

```powershell
.\.venv-video\Scripts\python.exe live-demo/run.py --device cuda
```

Open **http://127.0.0.1:8765**. Use `--device cpu` if CUDA is unavailable. This is the live camera prototype; `python -m app.main` still launches the separate recorded dashboard.

On the Mac, extract the **new recovery ZIP** to a fresh folder and run `bash start-mac.sh` from its `live-demo` directory. The old ZIP does not contain this update. No new dependency was added.

## Check the lifecycle

1. Play the practice sample and let it finish. The final history should remain visible, with zero pending proposals and the controls enabled again. Predictions depend on the frames processed on your device.
2. Play it again, then press Stop while an attempt is pending. Wait for final totals. Incomplete endings must be unknown, not guessed.
3. Start again and verify the history resets. End a camera session using Stop before closing the tab or pressing Ctrl+C in Terminal.
4. Recovery can add about three seconds of latency. Review the `Tracking` and `Evidence` columns rather than treating each counter update as an immediate shot result.

Automated checks from the project root:

```powershell
.\.venv-video\Scripts\python.exe -m unittest discover -s tests -p test_live_session.py -v
node --test tests/test_live_session.js
.\.venv-video\Scripts\python.exe scripts/validate_live_recovery.py
```

The final command requires the previous local detector caches and experiment artifacts. It replays them through the application session and checks feature bytes, event windows, frozen predictions and Stop behaviour. It performs no training. To rebuild a transfer archive after preparing assets, run `python live-demo/build_bundle.py --output NEW_ZIP_PATH`; existing ZIPs are preserved.

## Current evaluation status

The evaluation notebook now includes a complete automatic development replay: **33/44 correct (75.00%)** with all available frames. The original sampler drops to 27/44 at approximately 10 processed fps and 0/44 at approximately 5 fps. These are controlled replays, not actual Mac/iPhone timing measurements.

A separate nearest-measured-sample experiment reached 31/44 and 26/44 at those lower rates while preserving the full-frame decisions. It also lost some previously correct sparse-input predictions and has **not** replaced the demo sampler. See `shot_03_evaluation.ipynb`, sections beginning at cells 90 and 99.

This prototype exposes the combined GRU and the trajectory 1D CNN as separate session choices. It is not the planned integrated pose/court dashboard or a finished classifier-selection interface. Miniature-hoop footage still needs detection, tracking and outcome validation.

### Recovery integration results

The deployed original-sampler GRU exactly reproduces **625 accepted events across 27 cached replay runs**: eight JX/JY clips plus the earlier development clip, each at full rate, approximately 10 fps and 5 fps. Every session finishes with zero pending proposals; repeated finalisation is identical. Feature bytes and model files were verified unchanged.

At full rate the evaluated recovery candidate improved JX from **66/88 to 68/88** correct and JY from **66/88 to 75/88**, retaining the earlier development result of **33/44**. These are reused development recordings, not an independent test or measured Mac/iPhone live accuracy. Retrieval events and low-frame-rate failures remain. The original sampler is still deployed; the separate nearest-measured sampler has not been enabled.

The Windows HTTP smoke test processed all 600 frames of the packaged 20-second sample through the real detector and GRU. Finalisation closed two pending proposals, produced a final list of two misses and one unknown, and was idempotent. This verifies the application path; browser playback may skip frames and produce different predictions. The Mac M4/iPhone connection still needs the device rehearsal above.


## Choose GRU or 1D CNN

Select **Outcome model** before pressing Start camera or Play practice sample. The GRU remains the default. The selector is locked while the session is active or finalising. Press Stop, wait for final totals, choose the other model, and start a new session. Changing the selector after Stop does not relabel existing results: **Results model** identifies the model that produced the displayed history; the description says **Next session**.

- **Combined GRU:** carries learned information through the trajectory sequence; three frozen seeds, 3,558 parameters total.
- **Trajectory 1D CNN:** applies temporal convolutions to local trajectory patterns, then pools observed positions; three frozen seeds, 3,366 parameters total. This is a learned trajectory classifier, not the earlier image CNN and not a geometric made/missed rule.

Both receive the same 32 × 6 trajectory input, saved training normalisation, original sampler and quality gate. YOLO11, tracking, proposal recovery, duplicate suppression and recording-end handling are shared. Only the selected outcome ensemble runs for each proposal. No fine-tuning, new thresholds or sparse-sampling change is introduced.

Full-rate automatic recovery results on the reused development footage:

| Model | JX camera | JY camera | Earlier development clip |
|---|---:|---:|---:|
| Combined GRU | 68/88 | 75/88 | 33/44 |
| Trajectory 1D CNN | 69/88 | 71/88 | 34/44 |

These are correct labelled attempts, including missed detections/unknowns in the denominator. The CNN is a useful architecture alternative, not uniformly better. They are not miniature-hoop or Mac/iPhone accuracy estimates. At very low processed frame rates, both remain unreliable.

Checks for the new model choice:

```powershell
.\.venv-video\Scripts\python.exe -m unittest discover -s tests -p test_trajectory_cnn.py -v
.\.venv-video\Scripts\python.exe -m unittest discover -s tests -p test_live_session.py -v
node --test tests/test_live_session.js
.\.venv-video\Scripts\python.exe scripts/validate_live_models.py
```

The current two-model validation uses a new output folder, `outputs/live_model_options_integration_v1`, preserving the earlier GRU-only report. Do not rerun historical notebook verification cells against changed app source; use the latest model-options section for current integration evidence.

## Final live-demonstration rehearsal

1. On the M4 Mac, play the packaged sample with **each** model. Check the Results model badge, visible shot history, automatic ending, and zero pending proposals. Confirm manual Stop and restart too.
2. Connect the iPhone and use the actual demonstration hoop, ball, lighting and camera position. Check whether the trained detector recognises the miniature ball and hoop consistently before judging classifier accuracy. Keep the camera fixed, one active ball, the ball arc and space below the net visible. Allow time between attempts for the ending and recovery delay.
3. Try known makes and misses with both models and note incorrect or unknown results. Watch the processed frame rate; the Windows replay does not establish M4 performance. Use the CPU launcher if MPS errors occur.
4. Keep a clearly labelled recorded sample as a fallback. The three-page pose/court dashboard is still the separate recorded review app; this live prototype does not provide live pose/court integration.
