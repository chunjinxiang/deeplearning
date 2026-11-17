#!/usr/bin/env bash
# Task 12c (docs/pose_plan.md): train M3 in the background, resuming from last.pt if the PC restarted.
# Started by hand; while training runs, courtvision_m3_resume.cmd in the user's Startup folder starts it again at log-on after a restart
# (a scheduled task would need admin rights). The .cmd is deleted here when the weights are saved. Every epoch is in the run's results.csv;
# this script's log is the run's train.log.
cd "$(dirname "$0")/.." || exit 1
RUN=outputs/pose/runs/generality-m3-960
LOG=$RUN/train.log
DONE=.cache/models/generality-m3-960.pt
STARTUP_CMD="$APPDATA/Microsoft/Windows/Start Menu/Programs/Startup/courtvision_m3_resume.cmd"
PY=.venv-pose/Scripts/python
mkdir -p "$RUN"
stamp() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { rm -f "$STARTUP_CMD"; stamp "finished: $1; Startup launcher removed"; exit 0; }

[ -f "$DONE" ] && finish "weights already saved"
if powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'generality_train m3' }) { exit 0 } else { exit 1 }"; then
  stamp "already running; not started twice"; exit 0
fi
args=""
[ -f "$RUN/weights/last.pt" ] && args="--resume"
stamp "start ${args:-from the stock weights}"
PYTHONUNBUFFERED=1 "$PY" -m courtvision.pose.generality_train m3 $args >> "$LOG" 2>&1
code=$?
[ -f "$DONE" ] && finish "exit $code"
stamp "stopped with exit $code before the weights were saved"
exit $code
