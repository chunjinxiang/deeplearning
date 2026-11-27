---
title: CourtVision
sdk: docker
app_port: 7860
---

# CourtVision

Open the [CourtVision dashboard](https://cretis-courtvision-practice.hf.space/) to review basketball shots, inspect pose feedback, or explore the court map. The opening recording has three attempts, two pose feedback cards and zero confidently mapped locations.

Choose **Upload video** to analyze your own recording. For a webcam, open the dashboard link directly, choose **Live camera**, click **Find cameras**, allow camera access, select the camera and click **Start camera**. During capture the browser sends video frames to the Space for CPU inference. Click **Stop** to finalize the session. Live frame rate depends on the connection, hardware and selected models.

Uploads, custom profiles and live sessions are scoped to your browser. The Space clears temporary work after an hour of inactivity or a restart. The fixed [20-second practice analysis](https://cretis-courtvision-practice.hf.space/practice) is shared. Its expected results are two missed shots and one unknown outcome.
