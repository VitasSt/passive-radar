#!/bin/bash
# Double-click in Finder (or run ./field_day.command) to start the radar GUI
# with the conda interpreter -- the only Python here that has pyadi-iio. The
# system python3 runs the GUI too, but cannot talk to the board.
cd "$(dirname "$0")" || exit 1
PY=/opt/homebrew/Caskroom/miniforge/base/bin/python3
if [ ! -x "$PY" ]; then
    echo "conda interpreter not found at $PY -- falling back to python3 (no radio access)"
    PY=python3
fi
echo "== preflight (bring_up.py doctor) =="
"$PY" bring_up.py doctor
echo
echo "== starting radar_gui.py with $PY =="
exec "$PY" radar_gui.py
