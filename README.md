# Field test checklist -- LibreSDR / B210 Kintex-7 passive radar

The files that matter:

- `bring_up.py` -- the CLI. Ten subcommands; see the run order below.
- `radar_gui.py` -- an all-in-one GUI wrapping the same checks, plus a "Live
  Radar" tab (coherence meter, bistatic range-Doppler map, Kalman track
  plots, spectrum waterfall, field recording and replay):
  `./field_day.command`. It has an in-app Guide tab -- read it
  before presenting the Range-Doppler view to anyone.
- `pcr_dsp.py` -- the signal processing, shared by both. Hardware-free and
  self-testing: `python3 pcr_dsp.py` validates the whole chain in under a
  second, with no board and no conda env.
- `sim_board.py` -- a simulated LibreSDR. Presents the same interface as the
  real driver, so the actual `open_sdr`/`configure_rx`/`capture_samples` run
  against it unchanged. `python3 sim_board.py` self-checks it.
- `test_calibration.py` -- drives the whole GUI calibration wizard against
  the simulator, from deliberately wrong channel roles. Run it after
  touching the GUI or the DSP.
- `live_session.py` -- what the Live Radar tab records (raw I/Q frames, a
  per-frame log, your event marks) and the replay of it. Hardware-free.
- `test_live.py` -- drives the Live Radar tab against the simulator with a
  simulated car: tracking, recording, burst capture, replay.
- `uhd_radio.py` -- the B210 Kintex-7 backend: the LibreSDR driver's
  attribute surface over Ettus UHD, so every mode and tab runs on either
  board. Picked by the URI (`uhd:...`); see "Using the B210 Kintex-7" below.
- `sim_uhd.py` / `test_uhd_backend.py` -- a fake `uhd` module and the B210
  backend's test: adapter, CLI modes, and both GUI suites on this backend.
- `field_day.command` -- double-click launcher: runs `doctor`, then the GUI
  with the conda interpreter that has the drivers (env `gr`: both boards;
  base: LibreSDR only), keeping the Mac awake.
- `FIELD_GUIDE.md` -- **the one-page usage guide.** Also shown first in the
  GUI's Guide tab. Start there on a field day.

---

## THE ONE THING THAT IS NOT WHAT YOU'D GUESS

**chan0 = RX1 = SURVEILLANCE antenna. chan1 = RX2 = REFERENCE antenna.**

Confirmed by antenna-disconnect test at the 2026-09-19 site. This is the
*reverse* of the naming convention the tools originally used in their labels.
An earlier version of this README had it backwards in the setup checklist.

Get it wrong and it is not cosmetic: the cross-ambiguity function expects
`(reference, surveillance)`, and reversing them moves a real echo to
**negative delay**, outside the window anything searches. A target becomes
structurally invisible rather than merely mislabelled.

You should not have to remember any of this. The mapping now lives in
`captures/session.json`, is printed by every mode that touches the radio, and
is written into every capture sidecar. `mapping --disconnected` measures it
and saves it for you. If you recable, re-run that.

---

## Run order

Each step gates the next. Don't skip to capturing.

```
doctor -> sweep -> gains -> mapping -> coherence -> monitor -> capture -> analyze / static
```

For a **car or drone** trial, add `--short-range` to `analyze` and read
section 6b first -- the aircraft defaults erase short-range targets, and the
go/no-go there says whether the trial can succeed at all.

`sweep` and `gains` save what they find to `captures/session.json`; every
later command reads it. After those two, most commands need no arguments at
all. An explicit flag always overrides the saved value.

### Or: let the GUI do it

```bash
python3 radar_gui.py        # Calibration tab -> "Start guided calibration"
```

The Calibration tab runs `sweep`, `gains`, `mapping` and `coherence` for you
and stops only where something physical has to happen -- pointing the
antennas, pulling a cable, turning the surveillance antenna away. Each stop
says what to do and waits for a **DONE** button; failures offer RETRY /
CONTINUE ANYWAY / ABORT with an explanation of what the failure means.

It also does the parts that are pure tedium by hand:

- **Gain tuning iterates.** The CLI recommends values and you retype them;
  the wizard loops to the target window on its own, and backs off hard on a
  clipping channel rather than applying the under-shooting correction a
  clipped peak implies.
- **The disconnect test concludes for you** and verifies the reconnect, so
  the mapping that went wrong on this rig can't silently go wrong again.
- **Reference aiming is live.** It shows coherence several times a second
  while you move the antenna -- the step that matters most.

It writes the same `captures/session.json` the CLI reads, so calibrate in the
GUI and capture from the terminal if you like. Nothing is saved until the
final step, so aborting partway leaves your previous settings intact.

---

## Field day with the Live Radar tab (added 2026-09-28)

### Launch

Double-click `field_day.command` (or `./field_day.command`). It runs
`doctor`, prints the network fix if the board does not answer, then starts
the GUI **with the conda interpreter** under `caffeinate` (so the Mac does
not sleep mid-session). Plain `python3 radar_gui.py` also opens the GUI, but
it cannot reach the board; Start Live then says so instead of hanging.
`FIELD_GUIDE.md` (also the first thing in the Guide tab) is the short
version of this section.

### What the Live Radar tab shows

- **Range-Doppler** (default view): x = bistatic range (excess path, m),
  y = Doppler (Hz), right axis = bistatic closing rate (km/h, exact:
  `dR/dt = -lambda * f_d`). **Positive Doppler = excess path shrinking.**
  Grey = bins the mask excludes (direct path, zero-Doppler notch,
  illuminator structure). White ring = this frame's peak. Cyan cross + trail
  = Kalman track.
- **Track (Kalman)**: range, Doppler, and SNR + coherence against time.
  Dots are frame peaks (black above threshold), the line is the Kalman
  estimate (solid = confirmed, dotted = tentative) with a ±2σ band. Your
  marks are vertical lines.
- **Peak SNR is measured against each range bin's own background** (a
  per-range CFAR floor, default since 2026-09-28; threshold 14.5 dB). Before
  that, one floor for the whole map let the 0-600 m local-clutter band win
  every frame -- on empty sky 100 % of frames had a "peak". The Range-Doppler
  panel's *Per-range floor (CFAR)* box switches back for comparison, and
  `analyze --floor global` does the same offline.
- **TARGET box** = track-before-detect (TBD), the only detector. **The Kalman
  track is an estimate, not a detection.** On the real 2026-09-19 capture it
  briefly "confirms" through illuminator structure at delay 16, and TBD
  correctly does not.
- **Coherence meter**, as before: the go/no-go gate. Under it, a **TARGET
  row** shows the detector verdict and Kalman state from every view. Only
  the visible plot is redrawn, which keeps the buttons responsive.

**Short range (car/drone)** is on by default (untick for the aircraft
window). Besides the search window it caps ECA-B batches (1 for a 500 k frame, 2 for 1 M). With the old 8
batches, a car at +55 Hz lost 9 dB and showed a *mirror image at −101 Hz*,
i.e. closing looked like receding. Fewer batches cost only 0.1–0.35 dB of
cancellation on real data.

**Integration** (default **200 ms**, 5 Hz Doppler cells; also 50 / 100 /
400 ms) is the main resolution and sensitivity knob. Each doubling added
~2.5–3.5 dB of margin for a car over the noise peaks on the 2026-09-28
data: 50 → 400 ms took a car at 300 m from −2.5 to +4.5 dB, and at 780 m
from +3.8 to +12.6 dB. 200 ms is the car default, because a car accelerating
at 2 m/s² smears over ~1 Doppler cell there and ~4 at 400 ms. Range cells
stay 30 m: that is the LTE carrier's bandwidth, not a setting.

Long frames need a deeper radio buffer queue, which is sized automatically
(17 kernel buffers at 200 ms) and reset before each frame. **This is not
yet tested on the board**; if the reset fails it falls back to flushing.
Every frame's read is timed, and a frame the laptop may not have read fast
enough is flagged **POSSIBLE GAP** on the map, counted in the status line and
logged. Raw I/Q is recorded every Nth frame at long integration (every 4th at
200 ms): a 200 ms frame is 16 MB.

The map: **zoom/pan** with the toolbar (it holds across frames; the Home
button resets), **colour map** choice (viridis default), and **Hide panel**
for full width. Tested and not adopted: a 2-D CA-CFAR like blah2's (guard 2,
train 6). On this rig's small maps it found the injected cars far less often
(17–50 % vs 50–83 %) than the per-range floor.

### What gets recorded (automatically, on every Start)

`captures/live_YYYYMMDD_HHMMSS_<label>/`:

| file | what |
|---|---|
| `capture_NNNNN.npy` + `capture_meta.json` | raw I/Q of every processed frame (untick *Record raw I/Q* while just aiming). Frames have **gaps** between them. |
| `frames.jsonl` | per frame: coherence, cancellation, peak, top-5 eligible bins, TBD verdict, Kalman state |
| `events.jsonl` | your marks, bursts, start/stop |
| `session_meta.json` | settings, radio readback, channel roles, `git describe` |
| `maxhold.npz` | max-hold CAF over the session |

- **Mark / Target IN / Target OUT** (or type a note + Enter; shortcuts
  Cmd+K / Cmd+I / Cmd+O, burst Cmd+B) timestamps what is happening. Use them: the 2026-09-20 static result is still open because
  its event window had to be guessed.
- **Burst capture** pauses the display and streams N seconds **contiguous**
  to `captures/burst_<label>_<stamp>/`. Marks made during it go into its
  sidecar with capture-relative times, ready for `static --event-start`.
  Use a burst whenever you want analysable data, e.g. during every car pass.
- Budget: live recording ≈ 4 MB per frame (~20 GB/hour at ~1.5 frames/s,
  more if it runs faster); a 10 s burst is 800 MB. `doctor` prints free
  space and the status line shows it live. Raw I/Q recording switches itself
  off below 5 GB free; bursts refuse cleanly rather than half-writing.
- A capture error (a dropped link, as on 2026-09-19) **reconnects** up to 3
  times and is logged in `events.jsonl`, instead of ending the session.

### Run order for today

The hardware half of the reference upgrade is done. **The question today is
whether the new antennas improve cancellation outdoors.** Until measured,
the short-range NO-GO stands (48 dB short at the old antenna).

1. **Calibrate** (Calibration tab). Let the gain step run; don't reuse
   old gains. The new surveillance antenna is 30+ dB hotter at the LO than
   the old one was.
2. **Coherence in operating geometry.** Live Radar, Short range ticked,
   label `baseline`. Read the coherence meter and the *cancellation* line in
   the readout. Take **3 × 10 s bursts with nothing moving**. These are the
   empty-scene controls that false-alarm tuning at home needs.
3. **GO/NO-GO on site** (a minute, no radio needed):
   `python3 bring_up.py analyze captures/burst_baseline_<stamp> --short-range`.
   A GO, or a much smaller shortfall than 48 dB, is today's headline result
   either way.
4. **Car passes** (label `car`). Park and drive *away* from the illuminator
   direction (backscatter). Put the speed and direction in the note, press
   **Target IN** / **Target OUT**, and burst during the pass. Do both
   directions, since the Doppler sign should flip. Try 20 / 30 / 50 km/h;
   below ~13 km/h is inside the notch.
5. **Static** (label `static-3m`, `-6m`, `-10m`): burst ~25 s with the person
   out / in / out, pressing Target IN/OUT at each change. (B210: up to ~26.8 s
   is received gap-free into RAM; longer streams to disk while receiving,
   which overflowed to the external drive on 2026-09-30.)
6. Put the site, illuminator bearing and antenna pointing in a note. A photo
   helps.

### Bringing it home

`captures/` is gitignored and stays on this exFAT drive, the only copy of
the recordings. At home, no conda and no radio:

```bash
python3 radar_gui.py            # Live Radar -> "Replay capture..." -> pick live_* or burst_*
python3 bring_up.py analyze captures/live_<stamp>_car --short-range      # recorded frame length + times used automatically
python3 bring_up.py analyze captures/burst_car_<stamp> --short-range
python3 bring_up.py static  captures/burst_static-3m_<stamp> --event-start <s> --event-end <s>
```

**Transport bar** (live and replay, above the plots): |◀ first, ◀ step back,
Pause/Play, ▶ step forward, ▶| newest, a slider over the whole recording, and
replay speed (0.25×–4×, max). Keys: ←/→ step, space pause. In a replay,
pausing stops the worker, and stepping or scrubbing past what has been
processed processes exactly that far. Live, Pause freezes only the display:
the radio, recording and trackers keep running while you look back through
the last ~1500 frames. The Track tab draws a red cursor at the inspected frame.

Replay runs the recording through the same display and trackers at its
recorded pace, and writes its own log under `captures/replays/`. That lets
you compare a code change against the field result frame by frame.
`frames.jsonl` keeps the top 5 peaks per frame, so tracker and threshold
work can proceed from the log alone.

### Not yet verified on the board

The live path runs against the simulator only. It discards 4 libiio buffers
before each live frame so no frame straddles stale and fresh data. That is
reasoned from libiio's default buffer count and harmless if unneeded, but it
hasn't been observed on hardware. Note the frames/s the status line reports.

---

## Using the B210 Kintex-7 (added 2026-09-30)

A second board: an OpenSourceSDRLab USRP B210 with a Kintex-7 FPGA -- the
same AD9361 2x2 receiver, over USB 3 through Ettus UHD. Every CLI mode and
GUI tab works on it; the only difference is the URI:

| board | URI | interpreter |
|---|---|---|
| LibreSDR | `ip:192.168.3.1` (default) | conda `gr` or base |
| B210 Kintex-7 | `uhd:type=b200` (or `uhd:serial=30AA038`) | conda `gr` |

```bash
PY=/opt/homebrew/Caskroom/miniforge/base/envs/gr/bin/python3
$PY bring_up.py --uri uhd:type=b200 doctor      # UHD, Kintex image, USB 3
$PY bring_up.py --uri uhd:type=b200 gains       # later modes follow session.json
$PY radar_gui.py --uri uhd:type=b200 --live --label road
```

In the GUI: Configure tab -> **Board** -> B210 Kintex-7 -> Apply & Test.
The chosen board is saved in `captures/session.json`, and the CLI and
`field_day.command` follow it.

**Calibrate the B210 as a new board.** Gains do not transfer (UHD gain runs
0-76 dB in 1 dB steps, a different scale from the LibreSDR's). The tools warn
loudly when session.json's gains/roles were measured on the other board.

**Gains:** `gains` (and the wizard) now judge the worst-case peak over ~2.3 s,
not one 13 ms buffer -- the 2026-09-30 tower swung 10-18 dB within seconds.

**`analyze --short-range` prints two GO/NO-GOs:** the old one *predicted* from
the reference's skirt, and a *measured* one -- the sensitivity each delay bin
loses to the residual skirt in the cancelled surveillance. Trust the measured
one, especially for a shielded or separated surveillance antenna. It also
prints **MULTI-TARGET CHAINS**: cells that persist across consecutive frames
with car-like kinematics, which the single-peak tracker misses when several
cars are present.

**Antenna ports:** reference on the port labelled **RX1**, surveillance on
**RX2** (measured 2026-09-30: RX2 = chan0, RX1 = chan1 -- the same roles as
the LibreSDR). Not the TX/RX ports.

**Channel alignment.** On roughly half of all opens the B210 starts chan0
one sample early (a board quirk, measured). Every radio mode checks this
right after configuring and corrects it; watch for the line
`channel alignment aligned` or `... ONE-SAMPLE SLIP this open -- corrected`.
If it says **UNVERIFIED**, the two antennas shared too little signal to
measure it: aim both at the tower for a moment and restart, before taking
data. The result is fixed until the board is reopened, and it is recorded in
every capture sidecar and live session.

What is different underneath, all measured on the board:

- **Gap-free by construction.** Each live frame is one timed burst of
  exactly N samples on both channels -- no queue, no stale data, no flush.
  `capture` and bursts are one continuous stream. Gaps are **counted** by
  UHD (overflows, and samples lost from the packet time stamps) instead of
  estimated from the read rate; `livecheck` reports them per preset.
- `livecheck` on this Mac, 2026-09-30: 50/100/200/400 ms all **0 overflows
  in 15 frames**. A 5 s `capture` wrote 50 M samples with 0 overflows, and
  the live tab ran at 200 ms, 3.4 frames/s, 0 gap frames.
- Up to 20 MSPS is accepted (0 overruns measured with benchmark_rate);
  10 MSPS stays the default.
- The **vendor Kintex FPGA image** is added to the URI automatically. The
  stock `usrp_b210_fpga.bin` is rejected by this board ("fx3 is in state 5";
  unplug and replug USB to clear it), so the tools refuse to open the board
  rather than fall back to it when the vendor image is missing.
- Only one program can hold the board: close `uhd_fft`, GNU Radio, and
  any other GUI/CLI session first.

---

## 0. The night before

- [ ] Charge laptop, board, and whatever powers the board in the field.
- [ ] Run the preflight from the bench, with the board connected:

      ```bash
      python3 bring_up.py doctor
      ```

      It checks interpreter, numpy/scipy, the DSP self-tests, the saved
      session, disk space, the libiio dylib, pyadi-iio, whether the board
      answers a ping, and whether an IIO context opens -- and prints the
      README section for anything that fails. Everything green here means you
      are not debugging `DYLD_LIBRARY_PATH` in a field.
- [ ] Check capture space. At 10 MSPS x 2ch x 4 bytes = 80 MB/s; `doctor`
      prints how many minutes of capture will fit.
- [ ] Commit the code (`git status` clean). `captures/` is gitignored and
      stays on this drive -- it is the only copy of the field data.

---

## 1. Physical setup at the site

- [ ] Board powered on, Ethernet from board to Mac.
- [ ] **Surveillance** antenna on the port mapped to **chan0**, aimed at the
      search volume.
- [ ] **Reference** antenna on the port mapped to **chan1**, aimed at the
      illuminator with the cleanest line of sight you can get. This antenna
      is the highest-leverage part of the whole rig -- see step 5.
- [ ] Both antennas actually torqued down. A loose SMA reads as "weak signal",
      not as an obvious error, and will waste time in steps 3 and 4.

---

## 2. Network sanity check

The Mac's adapter (`en6`, hardware port `AX88179B`) is configured static at
`192.168.3.10/24`. If it's a different dongle, or macOS reset it:

```bash
networksetup -setmanual "AX88179B" 192.168.3.10 255.255.255.0
ping -c 3 192.168.3.1
```

(Swap `"AX88179B"` for whatever `networksetup -listallhardwareports` shows.)
If the ping fails: check the cable, check the board finished booting (~30 s
after power-on), check `ifconfig en6 | grep inet` shows `192.168.3.10`.

`bring_up.py doctor` runs this ping for you.

---

## 3. Python / driver sanity check

```bash
python3 bring_up.py doctor
```

- **`pyadi-iio import` FAILS** -- you're not in the right Python. Use conda
  base (`conda activate base`) or call the interpreter directly:
  ```bash
  /opt/homebrew/Caskroom/miniforge/base/bin/python3 bring_up.py doctor
  ```
  Use that full path for every radio command below.
- **`dlsym(RTLD_DEFAULT, iio_get_backends_count): symbol not found`** -- the
  libiio dylib-path issue. `bring_up.py` sets `DYLD_LIBRARY_PATH` internally
  before importing, so this should only appear with a raw `python3 -c "import
  adi"`. If you need it for ad-hoc commands too:
  ```bash
  export DYLD_LIBRARY_PATH=/opt/homebrew/lib
  ```

**`analyze` and `selftest` need none of this.** They never import pyadi-iio,
so you can re-process captures in any Python that has numpy and scipy.

---

## 4. The four bring-up checks

### 4a. `sweep` -- confirm you can see RF at all

```bash
python3 bring_up.py sweep
```

Look at the printed table and `captures/sweep_*/sweep.png`. You want at least
one flat-topped block clearly above the noise floor. The strongest candidate's
centre frequency is **saved to the session file automatically** -- you no
longer need to copy it anywhere.

If the whole band looks like flat noise with no structure: check antenna
connections before anything else.

> All frequency arguments are in **Hz**, not MHz. The sweep table prints MHz.
> Writing `--lo 1869.268` instead of `1869.268e6` is caught with a specific
> error, but the session file means you shouldn't need to type it at all.

### 4b. `gains` -- so neither channel clips or is buried

```bash
python3 bring_up.py gains
```

Read the recommendation, re-run with the suggested values, repeat until both
channels sit at -6..-3 dBFS with 0% clipping. At that point the settled gains
are **saved to the session file**.

Clipping is not a "tune it later" problem: it is a hard nonlinearity that
fabricates correlation *between* the channels, which is the exact quantity
every check downstream measures. On 2026-09-19 the reference channel clipped
15.7% of samples at the default 50 dB. The tool now calls that out explicitly.

### 4c. `mapping` -- which logical channel is which SMA port

```bash
python3 bring_up.py mapping --label baseline
```

Then **physically disconnect the reference antenna** and re-run, saying so:

```bash
python3 bring_up.py mapping --label ref-off --disconnected reference
```

The tool compares the two runs, works out the mapping, prints the conclusion,
and saves it to the session file. A drop under 6 dB is reported as
inconclusive rather than guessed at (a real disconnect dropped 35 dB).

Reconnect the antenna before moving on.

### 4d. `coherence` -- the go/no-go gate

```bash
python3 bring_up.py coherence --duration 1.0
```

This reports **two** things, and the difference between them is the single
most important lesson of the 2026-09-19 session:

**Phase coherence** -- do the two RX chains share an LO and sample clock?
On one AD9361 they always will. PASS here is necessary and means very little
on its own; it passed all day on 2026-09-19 while every moving-target trial
came back empty.

**Inter-channel coherence** -- how much of what the surveillance antenna
hears is explainable from what the reference antenna hears? This is what
governs whether clutter cancellation can achieve anything:

| Inter-channel coherence | Cancellation achieved | What worked |
|---|---|---|
| 0.20 - 0.35 | 1.6 - 1.9 dB | nothing |
| 0.63 | 5.6 - 5.9 dB | stationary target at 3 m only |
| 0.87 | 6.7 dB | best measured all session |
| (synthetic, perfect) | 32 dB | -- |

Below **0.5** the tool reports NO-GO. That isn't pessimism, it's the measured
relationship. A PASS on phase with a NO-GO on coherence is printed as exactly
that, rather than as a clean pass.

Failure modes on the phase check:

- **FAIL (drift)** -- a real frequency offset between channels. Should be
  impossible with a shared LO. Re-check both channels are on ONE `ad9361`
  context, not two separate contexts.
- **FAIL (wander)** -- almost always low SNR on one channel. Back to 4b.

---

## 5. `monitor` -- aim the reference antenna

**This is the highest-leverage thing in the toolchain.** The 2026-09-19
session's conclusion was that cancellation tracks raw coherence directly, and
that a more directive reference antenna with a cleaner line of sight to the
illuminator is the single biggest available improvement. Target: coherence
consistently **above 0.7-0.8 in operating geometry** -- not just in a special
calibration pointing where both antennas face the illuminator together.

```bash
python3 bring_up.py monitor
```

Prints coherence several times a second with a bar and a marked go/no-go line,
so you can move the antenna and watch the number respond. Ctrl-C prints a
summary. The GUI's Live Radar tab has the same meter.

If it notes a "stronger ridge at lag +N", a bigger correlation peak sits at a
delay too large to be a direct path -- that's the illuminator's own waveform
structure, and it is deliberately not counted as coherence. (Searching a wide
lag window instead of a physically bounded one reports 0.37 rather than the
true 0.24 on the 2026-09-19 aircraft capture -- the difference between NO-GO
and MARGINAL.)

---

## 6. `capture` -- record radar I/Q

```bash
python3 bring_up.py capture --duration 20 --label walk-3m --note "person walking L to R at 3 m"
```

- B210: up to ~26.8 s (2 GiB) is received into RAM in one timed burst and
  written afterwards -- 0 overflows on every field capture; Ctrl-C during it
  saves nothing. Longer captures (and the LibreSDR) stream as below, and on
  the B210 that overflowed to the external drive on 2026-09-30 (`capture`
  prints a NOTE). The default duration is 20 s since 2026-10-07 (was 30).
- Streams straight to disk. Peak memory is one rx buffer regardless of
  capture length, and Ctrl-C keeps whatever was captured rather than losing
  it. (The old path held everything in RAM: ~2 GB for 40 s, ~6 GB for 120 s.)
- Refuses durations over **40 s** without `--allow-long`. Two 120 s attempts
  failed on 2026-09-19 -- one broken pipe, one hard process kill -- while
  every capture at or under 40 s completed. Prefer several short captures.
- Takes a coherence reading first and refuses to start below the go/no-go
  line unless you pass `--force`. A stationary-target test at short range is
  still worth taking at low coherence; that is the one thing that worked.
- Warns if the effective sample rate falls more than 2% below the configured
  rate, because a partially dropped capture looks fine and silently corrupts
  every measurement made from it.
- `--note` is recorded in the sidecar. Use it. "What was I testing?" is not a
  question you want to answer from timestamps three weeks later.

Chunked under exFAT's 4 GB file limit automatically.

---

## 6b. Cars and drones: `--short-range` -- READ BEFORE A CAR TRIAL

The target class changed on 2026-09-21 from aircraft to short range (cars now,
drones later). That is a geometry change, not a preference, and the defaults do
not carry over:

- **One delay bin is 30 m** of excess bistatic path at 10 MSPS. The aircraft
  preset masks the first 3 bins (90 m), which erases a short-range target
  before detection runs.
- Cars are **not range-resolved** by this rig. They are **Doppler-resolved**:
  30 km/h is ~102 Hz, well clear of the clutter notch. Below **~13 km/h** a
  target is inside the notch and cannot be seen this way at all. Walking pace
  (5 km/h, 17 Hz) is unreachable.
- `--short-range` narrows the search from 300 bins / +/-2000 Hz to 32 bins
  (1 km) / +/-400 Hz. That is ~47x fewer bins for noise to out-peak the target,
  and it stays entirely below LTE's 1 kHz subframe harmonic.

```bash
python3 bring_up.py analyze captures/<capture> --short-range
```

In the GUI: **Live Radar tab → "Short range (car/drone)"**. It rewrites the
Max Doppler and Max delay fields so what is shown is what is applied, and
restores the aircraft values when unticked.

### Where to park the car

Both antennas are on one tripod, so the bistatic geometry depends only on
where the *target* is relative to the illuminator. Excess path is
`R*(1 - cos θ)` — zero at forward scatter, **2R at backscatter**:

| target at | θ=60° | θ=90° | θ=180° |
|---|---|---|---|
| 50 m | bin 0 | bin 1 | bin 3 |
| 100 m | bin 1 | bin 3 | bin 6 |
| 200 m | bin 3 | bin 6 | bin 13 |

Further out in delay is further **down** the illuminator's ambiguity skirt.
The same car at 100 m sits on +52.8 dB of skirt at θ=60° but +35.4 dB at
θ=180° — about 17 dB, free. **Drive the target away from the illuminator
direction**, with the receiver between the illuminator and the target.

### The go/no-go that matters, and it is not coherence

`analyze --short-range` prints a **SHORT-RANGE GO/NO-GO** before processing.
Read it and believe it.

The direct path's ambiguity skirt decays slowly in delay. An aircraft sits far
enough out that the skirt has fallen to the noise floor. **A car sits inside
it.** Measured on the real 2026-09-19 reference channel, the skirt runs +58 dB
at bin 0 down to only +17 dB at bin 31 (930 m) -- every bin in car range is
skirt-dominated. Masking cannot help, because masking the skirt means masking
the entire search window. The echo is visible only if **cancellation pushes the
skirt below it**.

At the 2026-09-19 site that check reads:

```
SHORT-RANGE NO-GO: the illuminator skirt covers the whole window
  worst bin 1 (30 m) needs 52.8 dB but cancellation is 4.6 dB -- short by 48.2 dB.
```

For reference, what different cancellation depths would buy:

| cancellation | cars visible from |
|---|---|
| ~4 dB (today) | nowhere in the window |
| 20 dB | 480 m outward |
| 40 dB | 120 m outward |

Cancellation tracks inter-channel coherence (report section 3), so this is the
**reference-antenna problem measured at the geometry that makes it worst**. A
car trial before that antenna is improved will produce a NO-GO and no
detections. Do not lower a threshold to make it pass.

## 7. `analyze` -- the processing chain, offline

```bash
python3 bring_up.py analyze captures/capture_walk-3m_20260921_141500
```

No radio needed, and no conda env. Runs everything the 2026-09-19 analysis
arrived at, by default:

1. **Self-ambiguity profile.** The reference channel correlated against
   itself, once. Delay bins where the illuminator correlates with its own
   waveform are printed and then masked. On 2026-09-19 this would have
   flagged the 15-18 and 222-sample bins -- chased across two separate
   trials -- before any cross-channel processing ran.
2. **Clutter cancellation**, ECA-B (`--cancel clean` for per-range-bin
   adaptive instead; on real captures so far it has not beaten ECA-B).
3. **Masking**: direct-signal/zero-delay band, zero-Doppler notch, LTE 1 kHz
   subframe harmonics, Doppler search-window edges, self-ambiguity.
   The mask reports what fraction of the surface survives, and warns when so
   little is left that a null result means little.
4. **Track-before-detect.** A peak must persist across frames *and* move
   smoothly. Every artifact from that session sat at a fixed delay/Doppler,
   so none of them can pass this.

`--no-self-ambiguity-mask` reproduces the old behaviour for comparison.

Note that `analyze` will never confirm a *stationary* target -- track-before-
detect requires movement by design. For a static target use `static`, below.

---

### New outputs from `analyze` (2026-09-21)

Every `analyze` run now also writes, into the capture directory:

- `maxhold.png` -- max-hold delay-Doppler. Transient noise flattens under an
  element-wise maximum; persistent structure accumulates. This is the picture
  of what the masks should be removing, and of whether they remove too much.
- `detections_over_time.png` -- per-frame peak vs time. **A real target draws
  a smooth curve; a fixed artifact draws a dead-flat horizontal line.** Bins
  that win a large fraction of frames are annotated in red.
- `detections.json` -- parallel arrays (delay/doppler/snr/time) for plotting
  elsewhere.

`--no-plots` skips the PNGs. These are the single most useful thing to look at
after a trial: check the flat lines before believing any detection.

## 8. `static` -- the stationary-target test

This is the one technique that produced a confirmed detection on 2026-09-19,
and it needs no Doppler processing at all, because a static target has no
Doppler to find.

```bash
python3 bring_up.py static captures/capture_3m_... --segment 2 --event-start 10 --event-end 20
```

The statistic is the **surveillance/reference power ratio**, not surveillance
power alone. A target in the beam raises the surveillance channel while
leaving the reference channel alone; anything affecting both chains in common
(gain drift, general propagation) cancels in the ratio. That channel
specificity is what made the original detection trustworthy.

Giving an event window asserts an A-B-A experiment -- quiet, target, quiet --
so the tool tests the event against the control periods **immediately either
side**, and detrends them first. Both matter:

- Pooling the whole capture as baseline inflates the scatter and buries a
  real step. On the 3 m capture the ratio climbs ~2 dB before the target ever
  appears, which alone takes a genuine +1.35 dB step from 2.8 sigma down.
- Without detrending, a steadily drifting ratio with **no target at all**
  reads as a +1.39 dB "rise". With it, the same data reads +0.00 dB. That is
  a false positive the naive method would hand you.

Significance is in units of control-period scatter rather than a fixed dB
threshold: the confirmed detection was only ~+1.3 dB, meaningless in
isolation and decisive only relative to how little that ratio otherwise
moved. A fixed threshold would either miss it or fire constantly.

If the adjacent-control and whole-capture readings disagree materially, the
tool says so -- that means the ratio is drifting and you should bracket the
target with more quiet time either side next run.

**For the 3/6/10 m range curve** (recommendation 6): take one continuous
capture, stand at each range for a clean, well-separated window with quiet
gaps between, note the times, then run `static` once per window. The
`rise_db` values against range are the sensitivity curve.

---

## Changing the code without a board attached

Everything here runs on a plain laptop Python with numpy+scipy -- no conda,
no radio:

```bash
python3 pcr_dsp.py           # DSP known-answer tests, ~1 s
python3 sim_board.py         # simulated-radio self-check
python3 test_calibration.py  # the whole GUI wizard against the simulator
python3 test_live.py         # the Live Radar tab with a simulated car
python3 test_uhd_backend.py  # the B210 backend: adapter, CLI, both GUI suites
python3 -m py_compile *.py
```

Run all of them after touching the DSP or the GUI. Then re-check against the
real 2026-09-19 data, which is the part synthetic tests miss:

```bash
python3 bring_up.py analyze captures/coherence_20260919_204550
python3 bring_up.py static  captures/coherence_20260919_205825 --segment 2
```

Calibrating the self-ambiguity masks on synthetic signals alone produced
defaults that masked 73% of the delay axis on real captures -- synthetic
tests prove the code does what it says, real captures tell you whether what
it says is the right thing.

---

## Quick troubleshooting reference

| Symptom | Likely cause | Fix |
|---|---|---|
| anything at all, before you start | -- | `python3 bring_up.py doctor` |
| `ping 192.168.3.1` fails | cable/power/subnet | check cable, wait for boot, re-run step 2 |
| `ModuleNotFoundError: No module named 'adi'` | wrong Python | `conda activate base`, or the full interpreter path. Not needed for `analyze`/`selftest` |
| `dlsym(RTLD_DEFAULT, ...) symbol not found` | `DYLD_LIBRARY_PATH` unset for a raw `python3 -c` | `export DYLD_LIBRARY_PATH=/opt/homebrew/lib` (bring_up.py handles this itself) |
| "Could not open IIO context" | board unreachable | `ping`, then `iio_info -u ip:192.168.3.1` |
| `gain_control_mode` refuses manual | driver/firmware oddity | rerun; if persistent, power-cycle the board |
| coherence FAILs at good SNR | possible real hardware issue | re-seat antennas, confirm both channels on ONE `ad9361` context, fresh `sweep`+`gains` at a stronger carrier |
| coherence PASSes but nothing detects | inter-channel coherence too low | this is the 2026-09-19 result. `monitor`, re-aim the reference antenna |
| "Not enough free space" | exFAT drive filling up | `df -h /Volumes/linux-gnu`, clear old captures |
| `--lo ... looks like it was given in MHz` | pasted MHz into an Hz field | append `e6`; or just let the session file supply it |
| long capture dies partway | known: >40 s is unreliable on this link | take several shorter captures; the partial one is still valid and analysable |
| Range-Doppler shows a bright static blob | illuminator structure or clutter | expected. It's masked from scoring and won't flag TARGET |
| `analyze` never confirms your stationary target | by design -- it requires movement | use `static` instead |
| GUI won't start, self-test assertion | DSP regression | `python3 pcr_dsp.py` to see which check failed. Don't trust the Range-Doppler tab until it passes |

---

## What's proven, and what isn't

**Proven:** hardware coherence (0.23 deg/s drift, 1.72 deg residual in
calibration geometry); stationary target detection at 3 m, clean and
repeatable via simple RMS/coherence with no Doppler processing.

**Not achieved:** moving-target detection (aircraft, walking pedestrian). The
cause is quantified, not guessed: clutter cancellation reaches only 1.6-6.7 dB
on real captures versus 32 dB synthetic, tracking raw inter-channel coherence
directly. More filter taps does not help -- tested to 800, which moved the
result 0.02 dB. The limit is that the two antennas see different multipath, so
the surveillance channel's clutter is only partly explainable from the
reference channel. That is an antenna-geometry problem, not a software one.

The software now makes that limit **visible before you spend an afternoon on
it**, and removes the artifact classes that made it hard to see. It does not
lift it. The reference antenna upgrade is still the top priority.

Full findings: the published field report linked from `CLAUDE.md`.
