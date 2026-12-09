#!/bin/bash
# Convenience launcher: creates a local virtual environment, installs ROOT Viewer into it and starts it.
set -e
command -v python3 >/dev/null || { echo "python3 could not be found. Please install it."; exit 1; }
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -e .
exec root-viewer "$@"
