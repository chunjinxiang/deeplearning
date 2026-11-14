#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "Open a native Terminal on your Apple Silicon Mac to use this launcher."; exit 1
fi
if [ ! -x .venv/bin/python ]; then
  interpreter=""
  for cmd in python3.12 python3.11 python3; do
    if command -v "$cmd" >/dev/null && "$cmd" -c 'import platform,sys; sys.exit(not ((3,11)<=sys.version_info[:2]<=(3,13) and platform.machine()=="arm64"))'; then
      interpreter="$cmd"; break
    fi
  done
  if [ -z "$interpreter" ]; then
    echo "Install the official macOS universal2 Python 3.12 from python.org, then rerun this command."; exit 1
  fi
  "$interpreter" -m venv .venv
fi
if ! .venv/bin/python -c 'import ultralytics, cv2, pandas, torch, torchvision, fastapi, uvicorn; assert ultralytics.__version__=="8.4.194"' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements-live-dashboard.txt
fi
exec .venv/bin/python -m app.main "$@"
