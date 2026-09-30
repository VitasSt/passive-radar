#!/bin/bash
# Double-click in Finder (or run ./field_day.command) to start the radar GUI
# with a conda interpreter that has the radio drivers. The conda env `gr` has
# BOTH (UHD for the B210 Kintex-7, pyadi-iio for the LibreSDR), so it is
# preferred; the base env (pyadi-iio only, LibreSDR) is the fallback. The
# system python3 runs the GUI too, but cannot talk to either board.
#
# Which board is used comes from captures/session.json (set by the Configure
# tab's board selector or a CLI run with --uri); the LibreSDR by default.
#
# The GUI runs under `caffeinate`, so the Mac does not sleep (or blank the
# display) in the middle of a recording session. That lasts only as long as
# the GUI is open.
cd "$(dirname "$0")" || exit 1
PY=/opt/homebrew/Caskroom/miniforge/base/envs/gr/bin/python3
if [ ! -x "$PY" ]; then
    PY=/opt/homebrew/Caskroom/miniforge/base/bin/python3
    echo "conda env gr not found -- using the base env (LibreSDR only, no B210)"
fi
if [ ! -x "$PY" ]; then
    echo "conda interpreter not found -- falling back to python3 (no radio access)"
    PY=python3
fi

echo "== preflight (bring_up.py doctor) =="
"$PY" bring_up.py doctor

BOARD=$("$PY" -c "import bring_up as b; print(b.board_backend(b.load_session('captures').get('uri', 'ip:')))" 2>/dev/null)
if [ "$BOARD" = "uhd" ]; then
    echo
    echo "Board: B210 Kintex-7 over USB 3. If doctor could not find it: plug it into a"
    echo "USB 3 port (Type-C cable), wait a few seconds, and check with uhd_find_devices."
elif ! ping -c 1 -t 2 192.168.3.1 >/dev/null 2>&1; then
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
