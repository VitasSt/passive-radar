#!/bin/bash
# Double-click in Finder (or run ./field_day.command) to start the radar GUI
# with the conda env `gr`, which has UHD for the USRP B210. The system python3
# runs the GUI too (replay, guide), but cannot talk to the radio.
#
# The GUI runs under `caffeinate`, so the Mac does not sleep (or blank the
# display) in the middle of a recording session. That lasts only as long as
# the GUI is open.
cd "$(dirname "$0")" || exit 1
PY=/opt/homebrew/Caskroom/miniforge/base/envs/gr/bin/python3
if [ ! -x "$PY" ]; then
    echo "conda env gr not found -- falling back to python3 (no radio access)"
    PY=python3
fi

echo "== preflight (bring_up.py doctor) =="
"$PY" bring_up.py doctor

echo
echo "Board: USRP B210 over USB 3. If doctor could not find it: plug it into a"
echo "USB 3 port (Type-C cable), wait a few seconds, and check with uhd_find_devices."

echo
echo "== starting radar_gui.py with $PY (Mac kept awake while it runs) =="
exec caffeinate -dims "$PY" radar_gui.py
