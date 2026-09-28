# antenna_tests/ — RF front-end integrity checks (2026-09-22)

Bench scripts that answer **"is this antenna's cable actually good?"** against the
real board, using ambient cellular signals as the source. No signal generator, no
VNA. They produced every number in the CLAUDE.md section
*"New antennas on BOTH channels — cables verified good"*.

These bypass `bring_up.py` entirely and talk to the radio with Homebrew's libiio
**C tools** (`iio_attr`, `iio_readdev`). That was not a preference: the conda
interpreter's `iio` Python binding is v1.x against libiio 0.25 and dies on import
(`dlsym … iio_get_backends_count: symbol not found`), so `adi` — and therefore
every radio mode of `bring_up.py` — could not be used at all. If that pairing is
ever fixed, this folder is still useful as the method; only the transport changes.

Requirements: `iio_info`/`iio_attr`/`iio_readdev` on PATH, numpy, and the board at
`U = "ip:192.168.3.1"` (hardcoded at the top of each script — edit if it moves).

## Channel mapping, as wired
`voltage0/voltage1` = RX1 I/Q = **chan0 = surveillance**.
`voltage2/voltage3` = RX2 I/Q = **chan1 = reference**.
Scripts return `(a, b)` = `(RX1, RX2)` in that order. This matches
`pcr_dsp.ChannelRoles` defaults; see the CLAUDE.md wiring section before trusting
any sign or gain conclusion.

## The scripts, in the order worth running

| script | what it answers |
|---|---|
| `cable_test.py` | **Start here.** Band sweep at equal manual gain (50 dB), both channels: LTE800 / GSM900 / **1400 MHz quiet control** / LTE1800 / UMTS2100 / WiFi. Prints dBFS per channel, the delta, peak-to-floor and clipping. |
| `rx1check.py` | Gain sweep 10→70 dB at 796 / 1827.959 / 1400 MHz showing **both** channels' power and clipping, then an intermittent test on RX1. The most complete single script. |
| `gsweep.py` | Earlier, narrower version of the same idea (gain sweep + RX2-only stability). Superseded by `rx1check.py`; kept because the RX2-alone numbers in CLAUDE.md came from it. |
| `diffstab.py` | Tracks **one carrier on both ports simultaneously** for 30 captures. Shared LO + simultaneous capture means transmitter-side variation cancels in `RX1-RX2`. |
| `freqsel.py` | **The connector-vs-multipath discriminator.** Tracks 6 separated carriers at once and reports their pairwise correlation. |
| `stab.py` | Single-carrier stability on RX2 alone. Superseded by `diffstab.py`. |
| `confirm.py` | Low-gain re-measure with ASCII spectra. **Kept as a documented dead end** — see below. |

## How to read the results

**1. Frequency selectivity is the test; the quiet control is what makes it valid.**
A broken cable gives a *flat* floor at every frequency. A working antenna lifts
only where signals exist. 1400 MHz carries no service, so both ports should sit
together at the floor there while both are 40+ dB up in the cellular bands. Without
that control a per-channel gain asymmetry looks exactly like an antenna difference.

**2. Gain linearity.** A live antenna tracks 1:1 (30 dB of gain → ~30 dB of level)
then saturates. Amplified thermal noise from a dead port cannot do that.

**3. Clipping is proof.** You cannot saturate a 12-bit ADC through a broken cable.

**4. Deeper fading is NOT a bad cable.** A marginal connector is a *lumped*
impedance change, so it moves every frequency **together**. Multipath fades each
frequency **independently**. Run `freqsel.py`: mean pairwise correlation near
**+1.0** implicates the connector; near **0** (we measured **+0.125**) means
multipath, and the cable is fine. An antenna with no direct path — aimed at a wall
or ceiling — legitimately fades several dB. Judge the *shape* too: fading drifts
smoothly, a bad crimp steps.

## Two traps these scripts walk into if used carelessly

- **Do not "confirm" a result at low gain.** This is why `confirm.py` is kept but
  not recommended. Below ~gain 40 the ADC quantisation floor dominates, every
  channel converges to ≈−51 dBFS, and a perfectly good antenna looks dead. The
  informative regime is high gain, accepting clipping in the strong bands. The
  first run of `confirm.py` nearly inverted the verdict for exactly this reason.
- **Total band power is not carrier-to-noise.** A strong wideband signal raises the
  *median* of its own band, so peak-to-median understates a hot channel. Compare
  absolute dBFS across channels at equal gain, and use the quiet control as the
  reference floor.

## Housekeeping
Each script writes a scratch `cap.bin` (~1–4 MB) next to itself; `cable_test.py`
also writes `res.npy`/`res.json`. All are gitignored.

They leave the radio in **manual gain**. Restore afterwards, or the next
coherence run silently runs with AGC off:

```bash
U=ip:192.168.3.1
iio_attr -u $U -i -c ad9361-phy voltage0 sampling_frequency 30720000
for ch in voltage0 voltage1; do
  iio_attr -u $U -i -c ad9361-phy $ch rf_bandwidth 18000000
  iio_attr -u $U -i -c ad9361-phy $ch hardwaregain 71
  iio_attr -u $U -i -c ad9361-phy $ch gain_control_mode slow_attack
done
iio_attr -u $U -c ad9361-phy altvoltage0 frequency 2400000000
```

Kept verbatim as-run, deliberately not refactored into a shared module, so the
numbers recorded in CLAUDE.md stay exactly reproducible. Rebuilt from the session
transcript after the scratchpad was cleaned; all seven byte-compile, but only
`cable_test.py`, `rx1check.py`, `diffstab.py` and `freqsel.py` were re-verified
against hardware in their final form.
