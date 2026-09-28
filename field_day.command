#!/bin/bash
# Double-click in Finder (or run ./field_day.command) to start the radar GUI
# with the conda interpreter -- the only Python here that has pyadi-iio. The
# system python3 runs the GUI too, but cannot talk to the board.
#
# The GUI runs under `caffeinate`, so the Mac does not sleep (or blank the
# display) in the middle of a recording session. That lasts only as long as
# the GUI is open.
cd "$(dirname "$0")" || exit 1
PY=/opt/homebrew/Caskroom/miniforge/base/bin/python3
if [ ! -x "$PY" ]; then
    echo "conda interpreter not found at $PY -- falling back to python3 (no radio access)"
    PY=python3
fi

echo "== preflight (bring_up.py doctor) =="
"$PY" bring_up.py doctor

if ! ping -c 1 -t 2 192.168.3.1 >/dev/null 2>&1; then
    echo
    echo "!! Board not answering at 192.168.3.1. Power it, wait ~30 s for boot, and"
    echo "   give the Mac's USB-Ethernet adapter a static address:"
    echo "     networksetup -setmanual \"AX88179B\" 192.168.3.10 255.255.255.0"
    echo "   (networksetup -listallnetworkservices shows the adapter's name)."
    echo "   The GUI still opens: Replay and the Guide tab work without the board."
fi

echo
echo "== starting radar_gui.py with $PY (Mac kept awake while it runs) =="
exec caffeinate -dims "$PY" radar_gui.py
