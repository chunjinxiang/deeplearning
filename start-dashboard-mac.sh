#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "Open a native Terminal on your Apple Silicon Mac to use this launcher."; exit 1
fi
if [ ! -x .venv/bin/python ]; then
  interpreter=""
  for cmd in python3.13 python3.12 python3; do
    if command -v "$cmd" >/dev/null && "$cmd" -c 'import platform,sys; sys.exit(not ((3,12)<=sys.version_info[:2]<=(3,13) and platform.machine()=="arm64"))'; then
      interpreter="$cmd"; break
    fi
  done
  if [ -z "$interpreter" ]; then
    echo "Install official macOS universal2 Python 3.12 or 3.13 from python.org, then rerun."; exit 1
  fi
  "$interpreter" -m venv .venv
fi
if ! .venv/bin/python -c 'import platform,sys; sys.exit(not ((3,12)<=sys.version_info[:2]<=(3,13) and platform.machine()=="arm64"))'; then
  echo "This folder has an incompatible .venv. Extract a fresh copy and use native Python 3.12/3.13."; exit 1
fi
if [ -f bundle_manifest.json ]; then
  .venv/bin/python tools/check_dashboard_package.py
fi
if ! .venv/bin/python tools/check_dashboard_package.py --dependencies-only; then
  .venv/bin/python -m pip install -r requirements-upload.txt
  .venv/bin/python tools/check_dashboard_package.py --dependencies-only
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec .venv/bin/python -m app.main "$@"
