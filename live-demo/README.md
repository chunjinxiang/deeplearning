# CourtVision live shooting demo

Use your iPhone as the camera and your MacBook Pro M4 for inference. The laptop browser displays YOLO11 ball, hoop and player detections, the observed ball trail, and the combined GRU's made/missed decisions. Only the laptop's loopback address receives camera frames. Camera sessions are ephemeral.

## Before going to the court

1. Transfer **CourtVision-live-demo-Mac.zip** to the Mac and extract it. It contains the model weights, the shared CourtVision code and a silent 20-second sample from an earlier practice visit.
2. Install a native Apple Silicon-compatible Python (Python 3.12 universal2 is a suitable choice). Open Terminal, type `cd ` with a trailing space, drag the extracted **live-demo** folder onto Terminal, and press Return. [Python for macOS](https://www.python.org/downloads/macos/)
3. Run `bash start-mac.sh`. The first launch downloads the dependencies. Do this on Wi-Fi before the demonstration. Subsequent launches reuse the local environment. Keep Terminal open while using the demo.
4. A browser opens at **http://127.0.0.1:8765**. Choose **Play practice sample**. Look for boxes, orange ball positions and a numbered shot result. This checks the model files, playback, and inference on your actual laptop. The speed line reports frames processed per second. On an MPS startup or inference error, stop the server with Ctrl+C and run `bash start-mac.sh --device cpu`.

## Connect the iPhone

1. Use an iPhone XR or newer on iOS 16 or later, signed into the same Apple Account with two-factor authentication as the Mac. Turn on Wi-Fi and Bluetooth on both devices. On iPhone, enable **Settings → General → AirPlay & Continuity → Continuity Camera**. A USB data cable is a practical choice at the court. Trust the Mac if prompted. [Apple's Continuity Camera guide](https://support.apple.com/en-au/102546)
2. Mount the phone in landscape, lock it, and point its rear camera at the court. Keep the shooter, ball arc, hoop and space below the net in view. Use one basket and one active ball. Disable Center Stage or other framing effects so the camera angle stays fixed.
3. On the **Mac browser page**, click **Find cameras**, allow camera access, select your iPhone by name, and click **Start camera**. If only the Mac camera appears, try the iPhone in FaceTime's Video menu, quit FaceTime, then click Find cameras again. Check camera access for the browser in **System Settings → Privacy & Security → Camera**, and allow access to this localhost site.
4. Take a few spaced-out warm-up shots. The white dashed box shows the selected hoop. After an attempt proposal the demo collects its ending before showing the result, usually a few seconds after release. The result shows how many of the GRU's 32 samples had tracked positions. **Insufficient track** means the attempt was detected but the observations were too sparse. If no proposal is detected, the shot count stays still.
5. **Stop** releases the camera. Starting again resets the counters. Ctrl+C in Terminal stops the server. For a separate formal evaluation, stop the live demo and record a separate uninterrupted clip in the iPhone Camera app. This demo does not save your raw live video.

### If QuickTime shows the iPhone but CourtVision appears stuck

Quit QuickTime and FaceTime, keep the CourtVision tab in the foreground, and select the iPhone by name. The small **Source preview** shows the camera before inference. The large view shows the most recently processed frame. A paused source can recover in place. If the source preview moves while the page says **Waiting for model inference**, check Terminal; try the CPU launcher if it reports an MPS error. If the preview moves but the page keeps waiting for **new video frames**, try the same localhost address in a second browser after stopping the first session.

## How it works

- The browser sends one timestamped JPEG at a time. Old frames are skipped when inference is busy. Tracking and model sampling use a 30 Hz time grid based on video timestamps. The camera rate and processed rate can differ.
- The existing adapted **best_custom_v2.pt** detector supplies ball, hoop and player boxes. The existing head-aware tracker links measured ball positions across frames. For the portable demo it uses the whole image, with its movement limit scaled for image width. The existing attempt detector proposes windows. Its geometric outcome is discarded.
- The **combined GRU** uses the saved three-seed ensemble, its original normalisation and its own sampler: 32 positions/motion samples, up to 0.75 s before and 1.25 s after the basket anchor. Reflection was a training augmentation. Live inference uses the observed orientation. The decision comes from the model. A demo coverage gate requires six distinct observed sample frames and observations on both sides of the anchor.
- The live version uses inexpensive YOLO tracks, automatic attempt windows and skipped camera frames. The new-visit notebook evaluation uses SAM tracks and annotated attempt boundaries. Its **85.23% JX / 88.64% JY** Combined GRU scores are recorded-video classification results, **not measured live-demo accuracy**. A compatibility audit reproduced all 176 frozen GRU labels when the portable scorer received the same cached inputs; this checks model packaging, not the upstream live tracker. The demo's extra coverage gate can also abstain on otherwise resolved predictions. See the existing evaluation notebook section **Live-demo compatibility: same GRU, different input pipeline**.
- If the tracker follows a second ball, the wrong hoop, or a head, reframe and restart. An attempt still pending when the stream stops is excluded from displayed totals. Evaluate proposal recall and made/missed accuracy separately before making live performance claims.

## Repository and transfer

Commit the launcher, source files, requirements, this guide and the folder's .gitignore. Generated assets, local environments, clips and transfer ZIPs stay outside Git. On the original project machine, run `python prepare_from_project.py` inside this directory with the project video environment to recreate the portable assets from the existing project checkpoints. The Mac ZIP already includes them.

## Current evaluation status

The evaluation notebook now includes a complete automatic development replay: **33/44 correct (75.00%)** with all available frames. The original sampler drops to 27/44 at approximately 10 processed fps and 0/44 at approximately 5 fps. These are controlled replays, not actual Mac/iPhone timing measurements.

A separate nearest-measured-sample experiment reached 31/44 and 26/44 at those lower rates while preserving the full-frame decisions. It also lost some previously correct sparse-input predictions and has **not** replaced the demo sampler. See `shot_03_evaluation.ipynb`, sections beginning at cells 90 and 99.

This prototype currently exposes the combined GRU. It is not the planned integrated pose/court dashboard or a finished classifier-selection interface. Miniature-hoop footage still needs detection, tracking and outcome validation.
