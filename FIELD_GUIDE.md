FIELD GUIDE -- LibreSDR / B210 passive radar (short version)
=============================================================
Full reference: README.md, and the rest of this Guide tab below.

START
-----
1. Board: LibreSDR = power + Ethernet, wait ~30 s for it to boot.
   B210 Kintex-7 = one USB 3 cable (Type-C); reference antenna on RX1,
   surveillance on RX2. Pick it in Configure -> Board, then run the
   Calibration wizard: gains do not transfer between boards. The terminal
   must say "channel alignment aligned" or "... corrected" -- if it says
   UNVERIFIED, aim both antennas at the tower and restart.
2. Double-click `field_day.command`. It runs the preflight check (`doctor`),
   then opens this GUI with the right Python and keeps the Mac awake.
   Board not answering? The Terminal window prints the network fix.
   FIRST TIME WITH THE 2026-09-29 SOFTWARE (long frames are untested on
   the board): in Terminal, `python3 bring_up.py livecheck` (~1 minute).
   It shows which Integration presets read gap-free on this laptop. Use
   only those.
3. Calibration tab -> "Start guided calibration". Do what each prompt says,
   then click DONE. Take your time on aiming the reference antenna.
   Let it re-tune the gains: the new antennas are far hotter than the old.
4. Live Radar tab -> set a Session label (e.g. `baseline`, `car`) -> Start Live.
   Short range (car/drone) is on by default, with 200 ms integration
   (5 Hz Doppler cells). If the status line starts counting POSSIBLE-GAP
   frames, the laptop can't keep up: pick 100 ms under Integration.

READING THE SCREEN
------------------
Coherence meter   green >= 0.7 good | amber 0.5-0.7 | red < 0.5 = nothing
                  can be detected. Re-aim the reference, don't blame software.
TARGET row        the detector's verdict (the only thing that says TARGET),
                  plus the Kalman track. Visible from every view.
Range-Doppler     x = bistatic range (m), y = Doppler (Hz), right axis =
                  closing rate (km/h). Positive = getting closer.
                  grey = ignored bins, white ring = strongest peak,
                  cyan = Kalman track (an estimate, not a detection).
                  Colours = dB above each range bin's own background
                  ("Per-range floor", threshold 14.5 dB), so the busy
                  0-600 m clutter band no longer wins every frame.
Track (Kalman)    range / Doppler / SNR + coherence over time; your marks
                  are the green vertical lines.
Waterfall         is the LTE signal there, on both channels?

What a car looks like: a blob at non-zero Doppler whose sign flips with
direction. The right axis shows bistatic closing rate, up to 2x the car's
speed when it drives straight at or away from the rig with the tower behind
you: a 30 km/h car -> up to ~100 Hz. Slower than ~13 km/h is inside the
grey notch and cannot be seen.

RECORDING (automatic)
---------------------
Every Start writes captures/live_<time>_<label>/: raw I/Q of each frame,
a per-frame log, and your marks. Untick "Record raw I/Q" while just aiming.
It switches itself off below 5 GB free.

  Cmd+I  TARGET IN          Cmd+O  TARGET OUT
  Cmd+K  mark with the note text (or type a note and press Enter)
  Cmd+B  burst: N seconds of gap-free I/Q to captures/burst_<label>_<time>/
  Space  pause / play      Left/Right  step one frame back / forward
         (paused live: the radio and recording keep running; only the view stops)

Live frames have gaps between them. LibreSDR: a burst is gap-free for its
first ~1.5-2.7 s (the laptop reads ~7.5 of the radio's 10 MSPS), hence 5 s
bursts. B210: frames and bursts are gap-free (USB 3); any gap is counted.
The display pauses during a burst. A dropped link or a board reboot
reconnects by itself (6 tries over ~70 s, logged). If the B210 drops off
USB and takes the GUI process with it, the GUI relaunches into the same
live session once the board is back (a new session folder, which names the
one that died).

TODAY'S RUN ORDER
-----------------
The question today: does the radar see MY car, whose position the phone logs?

0. Power: a charger that keeps up with the laptop AND the B210. On 10-02 the
             battery fell to 2 % while "charging", the CPU throttled and the
             board dropped off USB.
1. Antennas: both VERTICAL, high; reference at the tower, surveillance at the
             lot/road. Coherence meter should sit near 0.9+ (V/V road: 0.99).
             Horizontal heard other cells there (0.4). Don't mix the two.
2. Write down the rig (phone GPS at the tripod) and the tower (from a map).
3. Phone: start a GPX logger at 1 s; check its clock against the laptop's.
4. Live Radar, label "lot". Drive straight passes at 25-30 km/h (>= 15) on
             a stretch 45-70 deg off the tower line, as seen from the rig --
             straight toward the tower is blind. Cmd+B during passes.
             Integration: 200 ms default; 400-800 ms (CPI menu) measured
             +1.5..2.5 dB on saved data -- worth a few passes each.
5. Home:     python3 gpx_truth.py drive.gpx --rig LAT,LON --tower LAT,LON \
               captures/live_<time>_lot captures/burst_lot_*
             MATCH = the radar saw the car beyond chance.

IF SOMETHING GOES WRONG
-----------------------
"pyadi-iio / UHD cannot be imported"  wrong Python; use field_day.command
B210 "BUSY" / "already open"    close uhd_fft, GNU Radio, other sessions
B210 "fx3 is in state 5"        stock FPGA image was tried: replug the USB cable
"Hardware busy"                 stop the Calibration/Diagnostics run first
waterfall solid yellow/clipping re-run calibration (gain step)
"capture failed" after retries  Stop, check the cable/power, Start again
very low frames/s               keep Frame at 500000; keep Short range on;
                                check the laptop is charging (it throttles)

AT HOME
-------
The recordings stay in captures/ on this drive (not in git -- the only copy).
  python3 radar_gui.py   -> Live Radar -> Replay capture...  (no board needed)
  python3 bring_up.py analyze captures/<dir> --short-range
  python3 bring_up.py static  captures/burst_static-3m_<time> --event-start S --event-end S
analyze prints your marks with their times; use them for --event-start/-end.
  python3 capture_metrics.py levels captures/capture_*     # leakage, coherence
  python3 capture_metrics.py inject -60 captures/capture_* # which setup sees more
