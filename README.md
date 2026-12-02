# LTE Passive Radar

A passive radar that detects vehicles using the signal of an ordinary LTE cell tower. It transmits nothing. Two coherent receive channels on a USRP B210 listen to the tower, and Python finds the faint echoes of moving targets.

<p align="center">
  <img src="docs/images/bus_pass.gif" width="900" alt="A bus passing on camera while its echo moves on the range-Doppler map">
</p>
<p align="center"><sub>Field test, 7 October 2026 (2× speed). Left: webcam, same clock as the radar. Right: live range-Doppler map. The circled echo is the bus.</sub></p>

## How it works

The **reference antenna** points at the LTE tower and records a clean copy of what it transmits. The **surveillance antenna** points at the road and hears the same signal plus weak echoes. An echo is a copy of the reference that is **delayed** (it travelled further) and **Doppler-shifted** (its path is getting shorter or longer). Each 200 ms frame goes through four steps:

1. **Clutter cancellation (ECA-B).** Least-squares fit of the surveillance signal with delayed copies of the reference, then subtract it. This removes the direct signal and every echo from things that don't move.
2. **Cross-ambiguity function.** Correlate what is left against the reference at every delay and Doppler shift. The result is a range-Doppler map.

$$\chi(d, f) = \sum_{n} e[n]\, r^*[n-d]\, e^{-j 2\pi f n / f_s}$$

3. **CFAR detection.** Score each cell against the median of its own range bin, so the strong near-range bins don't swamp the far ones.
4. **Tracking.** Keep only targets whose range changes the way their Doppler says it must. Bistatic Doppler is the rate of change of the extra path, $f_D = -\tfrac{1}{\lambda}\tfrac{d\Delta R}{dt}$, so fixed artefacts can't fake it.

| | |
|---|---|
| Illuminator | LTE band 3 downlink, 1827.959 MHz (λ = 16.4 cm) |
| Sample rate | 10 MS/s → one delay bin = 30 m of extra path |
| Frame | 200 ms → 5 Hz Doppler cells |
| Search window | 0–960 m extra path, ±400 Hz |

## Results

<p align="center">
  <img src="docs/images/detections.jpg" width="900" alt="Bus and truck seen on camera and on the radar at the same moment">
</p>

Ground truth came from a webcam on the radar's own clock. In an 8.5-minute road session, a **bus**, a **long truck** and a **van** were confirmed: each echo matches the camera in time and direction, and the range rate measured from the range track agrees with the one from Doppler (bus: −9.5 vs −11.4 m/s). The confirmed vehicles were at 200–500 m of bistatic range. Most ordinary cars were too weak, and a small RC drone was not detected.

## GNU Radio flowgraph

<p align="center">
  <img src="docs/images/gnuradio_flowgraph.png" width="900" alt="GNU Radio Companion flowgraph">
</p>

[`gnuradio/passive_radar_b210.grc`](gnuradio/passive_radar_b210.grc) runs the same processing live in GNU Radio 3.10. A two-channel UHD source feeds an embedded Python block that calls `pcr_dsp.py`. The outputs are a range-Doppler raster, coherence, cancellation and track count, plus a spectrum view.

```bash
gnuradio-companion gnuradio/passive_radar_b210.grc
```

## Hardware

- **USRP B210 (Kintex-7 variant)**: AD9361 with two receive channels sharing one local oscillator, which is what makes them coherent. USB 3, driven through UHD.
- **2 × log-periodic LTE antennas** (1.7–2.7 GHz, 10 dBi), both vertically polarised. One is aimed at the tower, one at the road.
- **A laptop** running Python 3 with NumPy and SciPy for all the processing.

## Running

```bash
python3 pcr_dsp.py         # DSP self-tests, no radio needed
python3 radar_gui.py       # GUI: calibration wizard, live range-Doppler map, recording, replay
python3 bring_up.py -h     # CLI: doctor, sweep, gains, coherence, capture, analyze
./field_day.command        # macOS launcher: preflight check, then the GUI
```

The radio modes need UHD's Python bindings. Everything else, including replaying and analysing recordings, runs on plain NumPy and SciPy.

## Repository

| | |
|---|---|
| `pcr_dsp.py` | All signal processing: cancellation, CAF, masks, CFAR, tracking, Kalman filter |
| `radar_gui.py` | Tkinter GUI |
| `bring_up.py` | Command-line tools and the radio interface |
| `uhd_radio.py` | B210 backend (channel alignment, gain mapping, overflow handling) |
| `live_session.py` | Recording and replay |
| `webcam.py`, `gpx_truth.py` | Ground truth: video and GPS drives on the radar's clock |
| `sim_board.py`, `sim_uhd.py`, `test_*.py` | Simulated radio and end-to-end tests |
| `experiments/` | Evaluations behind design choices (integration time, whitening, track detector) |
| `gnuradio/` | GNU Radio Companion flowgraph |
| `FIELD_GUIDE.md` | One-page operating guide (also shown in the GUI) |

## References

1. M. Malanowski, *Signal Processing for Passive Bistatic Radar*, Artech House, 2019.
2. F. Colone, D. W. O'Hagan, P. Lombardo, C. J. Baker, "A multistage processing algorithm for disturbance removal and target detection in passive bistatic radar," *IEEE Trans. Aerospace and Electronic Systems*, vol. 45, no. 2, 2009.
