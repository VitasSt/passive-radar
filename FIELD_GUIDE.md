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
reconnects by itself (6 tries over ~70 s, logged).

TODAY'S RUN ORDER
-----------------
The question today: do the new antennas improve clutter cancellation?

0. B210 only: both antennas aimed at the tower together, then in Terminal
             bring_up.py coherence  -> must say VERDICT: PASS (the board's
             phase check, still open from 2026-09-30). Then aim for the test.
1. baseline  nothing moving. Note coherence and the "cancellation" line.
             Take 3 bursts (5 s each).
2. GO/NO-GO  in Terminal (takes about a minute, no radio needed):
               python3 bring_up.py analyze captures/burst_baseline_<time> --short-range
             Write down the MEASURED GO/NO-GO line (sensitivity lost per bin);
             the "predicted" one is pessimistic for a shielded antenna. Compare
             only at the default frame length. MULTI-TARGET CHAINS = candidate
             cars (several at once).
3. car       drive AWAY from the tower's direction (backscatter). Both
             directions, 20 / 30 / 50 km/h. Each pass: note = speed and
             direction, Cmd+I, Cmd+B, Cmd+O.
4. static    label static-3m / -6m / -10m: 30 s burst, person out -> in -> out,
             Cmd+I / Cmd+O at each change.
5. notes     site, tower bearing, antenna pointing, a photo.

A clear screen at red coherence is the expected result, not a failed day.
Record it anyway: it is the measurement.

IF SOMETHING GOES WRONG
-----------------------
"pyadi-iio / UHD cannot be imported"  wrong Python; use field_day.command
B210 "BUSY" / "already open"    close uhd_fft, GNU Radio, other sessions
B210 "fx3 is in state 5"        stock FPGA image was tried: replug the USB cable
"Hardware busy"                 stop the Calibration/Diagnostics run first
waterfall solid yellow/clipping re-run calibration (gain step)
"capture failed" after retries  Stop, check the cable/power, Start again
very low frames/s               keep Frame at 500000; keep Short range on

AT HOME
-------
The recordings stay in captures/ on this drive (not in git -- the only copy).
  python3 radar_gui.py   -> Live Radar -> Replay capture...  (no board needed)
  python3 bring_up.py analyze captures/<dir> --short-range
  python3 bring_up.py static  captures/burst_static-3m_<time> --event-start S --event-end S
analyze prints your marks with their times; use them for --event-start/-end.
