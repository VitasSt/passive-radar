# Field test checklist -- LibreSDR passive radar bring-up

Two tools live in this directory:
- `bring_up.py` -- the CLI, four subcommands (`sweep`/`gains`/`mapping`/`coherence`).
- `radar_gui.py` -- an all-in-one GUI wrapping the same checks, plus a "Live
  Radar" tab (Doppler waterfall + a first-pass range-Doppler view) for
  demoing to other people: `python3 radar_gui.py`. It has its own in-app
  Guide tab -- read it, especially the Range-Doppler caveats, before
  presenting that tab to anyone (LTE's own signal structure can trigger a
  false "TARGET" flag; see the Guide tab for why and what to trust instead).

Do NOT skip straight to capturing radar data -- run the four checks in order,
whichever tool you use. Each one gates the next.

    sweep -> gains -> mapping -> coherence -> (only then) live radar / your radar capture

---

## 0. The night before

- [ ] Charge laptop, board, and whatever powers the board in the field (battery/inverter).
- [ ] Confirm `/Volumes/linux-gnu` has room: currently **220 GB free**. A full
      1-second `coherence` capture is ~80 MB; budget accordingly for however
      many radar captures you plan to take.
- [ ] From your desk, with the board on the bench, run through steps 2-6
      below once, end to end, so you're not debugging DYLD env vars or IP
      config for the first time in a field.
- [ ] `git status` / back up `bring_up.py` and this README somewhere off the
      exFAT drive too (exFAT + field conditions + no fsck = don't trust it
      as your only copy).

---

## 1. Physical setup at the site

- [ ] Board powered on, Ethernet cable from board to Mac.
- [ ] Reference antenna on the SMA port you've mapped to **chan0** (see
      `mapping` results from your last run -- don't re-guess this in the
      field, check the JSON).
- [ ] Surveillance antenna on the **chan1** port, aimed/sited per your plan.
- [ ] Both antennas actually torqued down -- a loose SMA reads as "weak
      signal," not as an obvious error, and will waste time in step 4/6.

---

## 2. Network sanity check

The Mac's adapter (`en6`, hardware port `AX88179B`) is already configured
static at `192.168.3.10/24`. If it's a different USB-Ethernet dongle in the
field (or macOS reset it), redo it:

```bash
networksetup -setmanual "AX88179B" 192.168.3.10 255.255.255.0
```

(Swap `"AX88179B"` for whatever `networksetup -listallhardwareports` shows
against the interface plugged into the board, if it's not the same dongle.)

Then confirm the board answers:

```bash
ping -c 3 192.168.3.1
```

If this fails: check the cable, check the board actually finished booting
(give it ~30s after power-on), check `ifconfig en6 | grep inet` shows
`192.168.3.10`.

---

## 3. Python / driver sanity check

```bash
cd /Volumes/linux-gnu/sdras
python3 -c "import adi; print('adi OK')"
```

- **If this prints `adi OK`** -- you're done, skip to step 4.
- **If you get `ModuleNotFoundError: No module named 'adi'`** -- you're not
  in the right Python. Activate conda base (`conda activate base`) or call
  the interpreter directly:
  ```bash
  /opt/homebrew/Caskroom/miniforge/base/bin/python3 -c "import adi; print('adi OK')"
  ```
  Use that same full path for every command below if `python3` on your PATH
  isn't the conda one.
- **If you get `AttributeError: dlsym(RTLD_DEFAULT, iio_get_backends_count): symbol not found`**
  -- this is the libiio dylib-path issue. `bring_up.py` sets
  `DYLD_LIBRARY_PATH` internally before importing, so this should only ever
  happen with the raw `python3 -c "import adi"` sanity check above, not with
  `bring_up.py` itself. If you truly need it fixed for ad-hoc `python3 -c`
  commands too:
  ```bash
  export DYLD_LIBRARY_PATH=/opt/homebrew/lib
  ```

---

## 4. Run the four checks, in order

All commands below assume you're in `/Volumes/linux-gnu/sdras`. If `python3`
isn't resolving to the conda env, prefix every command with the full path
from step 3.

### 4a. `sweep` -- confirm you can see RF at all

```bash
python3 bring_up.py sweep
```

Look at the printed table and `captures/sweep_*/sweep.png`. You want at
least one flat-topped block clearly above the noise floor. **Note the
strongest candidate's center frequency** -- use it as `--lo` for every step
below instead of the 1842.5 MHz default, since the actual strongest carrier
at your antenna's current siting/aim is what you actually want to test
coherence against.

If the whole band looks like flat noise with no structure: check antenna
connections before anything else.

> **All frequency arguments (`--lo`, `--sample-rate`, `--rf-bandwidth`) are in
> Hz, not MHz.** The sweep table above prints MHz. If you copy a value like
> `1869.268` straight from that table into `--lo`, the tool will now catch it
> and tell you to append `e6` -- but save yourself the round trip and just
> write `--lo 1869.268e6` the first time. Below, `<LO_HZ>` means "the
> strongest candidate's center freq from the sweep table, with `e6`
> appended" -- e.g. `1869.268e6`, not `1869.268`.

### 4b. `gains` -- set gain so neither channel clips or is buried in noise

```bash
python3 bring_up.py gains --lo <LO_HZ>
```

Read the recommended gain adjustment for each channel, then re-run with
`--gain0` / `--gain1` set to the recommended values:

```bash
python3 bring_up.py gains --lo <LO_HZ> --gain0 <REC0> --gain1 <REC1>
```

Repeat until both channels report peak in the -6..-3 dBFS range and 0%
clipping. **Write down the final `--gain0`/`--gain1` values** -- you'll pass
them to every command from here on, including your eventual radar capture.

### 4c. `mapping` -- confirm chan0/chan1 = the SMA ports you think they are

```bash
python3 bring_up.py mapping --lo <LO_HZ> --gain0 <G0> --gain1 <G1> --label baseline
```

Now **physically disconnect one antenna** and rerun with a new label:

```bash
python3 bring_up.py mapping --lo <LO_HZ> --gain0 <G0> --gain1 <G1> --label ref-disconnected
```

Whichever channel's dBFS dropped hard is the one you just disconnected.
Reconnect it, confirm it matches your physical labeling, and move on. If it
doesn't match what you expected, relabel your cables now -- not after
you've collected an afternoon of radar data with reference/surveillance
swapped.

### 4d. `coherence` -- THE GO/NO-GO GATE

```bash
python3 bring_up.py coherence --lo <LO_HZ> --gain0 <G0> --gain1 <G1> --duration 1.0
```

Read the printed verdict:

- **PASS** -- constant phase offset, negligible drift, low residual scatter.
  You're clear to run your radar chain.
- **FAIL (drift)** -- a real frequency offset between channels. Should be
  impossible with a shared LO/clock. Don't proceed -- something upstream of
  this tool (driver, context, wiring) is broken. Re-check you're using the
  `ad9361` class with both channels on ONE context, not two separate
  contexts/boards.
- **FAIL (wander)** -- almost always low SNR on one channel. Go back to 4b,
  bump that channel's gain, and re-run.

Check `captures/coherence_*/coherence.png` too -- a FAIL from drift looks
like a sloped line; a FAIL from wander looks like a noisy scatter with a
flat fit line (no real trend, just noise). The printed verdict already
tells you which, but the plot is the fast visual gut-check when you're
standing in a field trying to decide whether to keep debugging or start
capturing data.

**Do not proceed to your radar capture until this shows PASS.**

---

## 5. Once coherence PASSES

Write down the final validated settings (LO, gain0, gain1, sample rate) --
these are what your radar capture script should use. `bring_up.py` doesn't
do radar processing; it's confirmed the front end is ready for it.

Sanity-check free space one more time before a long capture session:

```bash
df -h /Volumes/linux-gnu
```

At 10 MSPS x 2ch x 4 bytes = 80 MB/s, budget disk accordingly for however
long you intend to record.

---

## Quick troubleshooting reference

| Symptom | Likely cause | Fix |
|---|---|---|
| `ping 192.168.3.1` fails | cable/power/subnet | check cable, wait for boot, re-run step 2 |
| `ModuleNotFoundError: No module named 'adi'` | wrong Python | `conda activate base` or use full interpreter path |
| `dlsym(RTLD_DEFAULT, ...) symbol not found` | DYLD_LIBRARY_PATH not set for a raw `python3 -c` call | `export DYLD_LIBRARY_PATH=/opt/homebrew/lib` (bring_up.py handles this itself) |
| "Could not open IIO context" from bring_up.py | board unreachable | `ping`, check `iio_info -u ip:192.168.3.1` |
| gain_control_mode refuses to assert manual | driver/firmware oddity | rerun; if persistent, power-cycle the board |
| `coherence` FAILs every time at good SNR | possible real hardware issue | re-seat antennas, re-check both channels are on ONE `ad9361` context, try a fresh `sweep`+`gains` at a different, stronger carrier |
| "Not enough free space" error | exFAT drive filling up | `df -h /Volumes/linux-gnu`, clear old captures |
| `--lo ... looks like it was given in MHz, not Hz` | pasted a value straight from the sweep table (MHz) into `--lo`/`--sample-rate`/`--rf-bandwidth` (Hz) | append `e6`, e.g. `--lo 1869.268e6` |
