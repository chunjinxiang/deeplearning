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
    echo "Install the official macOS universal2 Python 3.12 from python.org, then rerun this command."; exit 1
  fi
  "$interpreter" -m venv .venv
fi
if ! .venv/bin/python -c 'import importlib.metadata as m; from pathlib import Path; requirements=Path("requirements-live-dashboard.txt").read_text().splitlines(); assert all(m.version(line.split("==")[0])==line.split("==")[1] for line in requirements if "==" in line)' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements-live-dashboard.txt
fi
exec .venv/bin/python -m app.main "$@"
