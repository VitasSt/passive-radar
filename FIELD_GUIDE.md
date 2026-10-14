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
   Optional (~1 minute, board connected, GUI closed): which Integration
   presets read gap-free on this laptop --
   /opt/homebrew/Caskroom/miniforge/base/envs/gr/bin/python3 bring_up.py livecheck
   (plain `python3` here has no UHD). On 2026-09-30 the B210 read every
   preset up to 400 ms with 0 overflows.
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
TARGET row        TARGET = track-before-detect on the single strongest peak;
                  TRACKS n (orange) = the multi-target track detector: echoes
                  that persist and move as their Doppler says. On 2026-10-07 it
                  followed a bus and a truck that TARGET never lit. Both are
                  visible from every view, plus the Kalman track.
Range-Doppler     x = bistatic range (m), y = Doppler (Hz), right axis =
                  closing rate (km/h). Positive = getting closer.
                  grey = ignored bins, white ring = strongest peak,
                  cyan = Kalman track (an estimate, not a detection),
                  orange squares T1..T4 = live tracks (TRACKS).
                  Colours = dB above each range bin's own background
                  ("Per-range floor", threshold 14.5 dB), so the busy
                  0-600 m clutter band no longer wins every frame.
Track (Kalman)    range / Doppler / SNR + coherence over time; your marks
                  are the green vertical lines.
Waterfall         is the LTE signal there, on both channels?

What a car looks like: a blob at non-zero Doppler whose sign flips with
direction. The right axis shows bistatic closing rate, up to 2x the car's
speed when it drives straight at or away from the rig with the tower behind
you: a 30 km/h car -> up to ~100 Hz, and below ~13 km/h it is inside the
grey +/-45 Hz notch. Crossing side-on it is far less (see the run order):
a passing car needs 40-50 km/h to clear the notch.

RECORDING (automatic)
---------------------
Webcam (ticked by default): the laptop camera films the scene into the
session's camera/ folder on the radar's own clock -- the ground truth that
confirmed the 2026-10-07 bus and truck. Point the laptop with the
surveillance antenna, keep people out of its view and away from the rig, and
do NOT open any other camera app while it records (that broke 10-07's video;
it now restarts itself and logs it). The line under the session line says
"camera: recording ...". QuickTime cannot play the .mkv files: remux with
  ffmpeg -i cam_X.mkv -c copy cam_X.mp4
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
4. Live Radar, label "lot". Drive straight passes at 40-50 km/h on a
             stretch 45-70 deg off the tower line, as seen from the rig --
             straight toward the tower is blind. Side-on, Doppler is only
             v*sin(angle)/lambda: 30 km/h gives 36-48 Hz, at or inside the
             45 Hz notch (25 km/h: always inside); 40 km/h gives 48-64 Hz,
             50 km/h 60-80 Hz. Plan the route at home with
             `gpx_truth.py route.gpx --rig .. --tower ..` (predictions only).
             Cmd+B during passes.
             Integration: 200 ms default; 400-800 ms (CPI menu) measured
             +1.5..2.5 dB on saved data -- worth a few passes each. The menu
             and the window fields are locked while streaming: Stop, change,
             Start.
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
"processing failed on 3 frames  note the message (also in the Terminal), Start
 in a row"                      again; single bad frames are skipped and logged
"Burst FAILED ... reconnecting" the link dropped mid-burst; it reconnects by
                                itself -- take the burst again
Calibration "Phase check did    the receiver is fine (coherence >= 0.9 proves it);
 not pass -- but the receiver   CONTINUE ANYWAY
 IS coherent"
very low frames/s               check the laptop is charging (it throttles);
                                keep Short range on; a shorter Integration
                                preset processes faster
Quitting                        window close, Cmd+Q and Ctrl+C in the Terminal
                                all close the live session cleanly

AT HOME
-------
The recordings stay in captures/ on this drive (not in git -- the only copy).
  python3 radar_gui.py   -> Live Radar -> Replay capture...  (no board needed)
  python3 bring_up.py analyze captures/<dir> --short-range
  python3 bring_up.py static  captures/burst_static-3m_<time> --event-start S --event-end S
analyze prints your marks with their times; use them for --event-start/-end.
  python3 capture_metrics.py levels captures/capture_*     # leakage, coherence
  python3 capture_metrics.py inject -60 captures/capture_* # which setup sees more
