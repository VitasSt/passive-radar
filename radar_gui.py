#!/usr/bin/env python3
"""
radar_gui.py -- all-in-one GUI for LibreSDR (AD9361 2x2) passive coherent
radar bring-up, diagnostics, and a live demo view.

Run:
    python3 radar_gui.py

Tabs: Guide | Configure | Diagnostics | Live Radar

This reuses the verified hardware layer from bring_up.py (dylib bootstrap,
open_sdr, configure_rx, capture_samples, constants) so the GUI and the CLI
tool share one source of truth for how the board is talked to. Everything
in THIS file that's new is: the Tkinter/matplotlib UI, and the live-radar
signal processing (Doppler waterfall + a first-pass cross-ambiguity
range-Doppler map) needed to show a drone flyby to an audience.

============================== HONESTY NOTE ==============================
The Range-Doppler ("CAF") view is a first-pass implementation written the
night before a demo, verified against synthetic (not real recorded drone)
echoes -- see the in-app Guide tab and the caveats printed on that tab for
what it can and can't tell you. It is a useful "is something moving out
there" indicator, not a calibrated range/velocity instrument.
============================================================================
"""

import os
import sys
import json
import time
import queue
import threading
import datetime

import numpy as np
from scipy import signal

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

# NOTE: we deliberately never call matplotlib.use()/pyplot here. bring_up.py
# (imported below) sets the Agg backend as a side effect of its own import,
# which is irrelevant to us: we embed matplotlib in Tkinter via the
# Figure + FigureCanvasTkAgg classes directly, bypassing pyplot's global
# figure/backend machinery entirely. That's also just the recommended way
# to embed matplotlib in a GUI app.
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import bring_up as bu  # reuse the verified dylib bootstrap + hardware layer


# =============================================================================
# Shared config -- single source of truth for hardware settings, edited on
# the Configure tab, read by every other tab.
# =============================================================================

class SharedConfig:
    def __init__(self):
        self.uri = "ip:192.168.3.1"
        self.sample_rate = 10e6
        self.rf_bandwidth = 10e6
        self.lo = 1842.5e6
        self.gain0 = 30.0
        self.gain1 = 50.0
        self.buffer_size = 2 ** 17
        self.outdir = "./captures"
        self.last_applied = None  # dict from configure_rx's readback, once tested


class HwBusy:
    """Guards against two tabs trying to open the RX buffer at once (the
    board can't stream to two independent contexts simultaneously) -- and
    stops that from surfacing as a confusing device-busy exception in the
    middle of a demo. Any tab wanting hardware time must try_acquire() first."""

    def __init__(self):
        self._lock = threading.Lock()
        self.label = None

    def try_acquire(self, label):
        if self._lock.acquire(blocking=False):
            self.label = label
            return True
        return False

    def release(self):
        self.label = None
        self._lock.release()

    @property
    def busy(self):
        return self.label is not None


def run_async(root, hw_busy, label, task, on_success, on_error):
    """Run `task()` (blocking hardware/DSP work) on a background thread,
    then marshal the result back onto the Tk main thread via `root.after`.
    Every hardware-touching button in this app goes through this."""
    if not hw_busy.try_acquire(label):
        messagebox.showwarning(
            "Hardware busy",
            f"The board is busy with '{hw_busy.label}'. Stop that first "
            f"(e.g. Stop Live Radar) before starting '{label}'.",
        )
        return False

    def worker():
        try:
            result = task()
        except Exception as e:  # noqa: BLE001
            root.after(0, lambda: (hw_busy.release(), on_error(e)))
            return
        root.after(0, lambda: (hw_busy.release(), on_success(result)))

    threading.Thread(target=worker, daemon=True).start()
    return True


def parse_hz(text, field_name):
    """Parse a frequency field, catching the classic 'typed MHz not Hz' slip
    the CLI already guards against -- same heuristic, same message, here at
    the GUI's input boundary instead of inside configure_rx."""
    try:
        value = float(text)
    except ValueError as e:
        raise bu.BringUpError(f"{field_name}: {text!r} is not a number") from e
    if 0 < value < 1e6:
        raise bu.BringUpError(
            f"{field_name} = {value:g} looks like MHz, not Hz. All frequency "
            f"fields in this GUI are Hz -- did you mean {value * 1e6:.0f} "
            f"(i.e. type '{value:g}e6')?"
        )
    return value


# =============================================================================
# DSP: waterfall PSD row + cross-ambiguity function (CAF)
# =============================================================================

def welch_psd_db(chan, fs, nperseg=256):
    """One row of a Doppler/spectral waterfall: PSD in dBFS, DC-centered."""
    f, pxx = signal.welch(chan, fs=fs, nperseg=min(nperseg, len(chan)),
                           return_onesided=False, scaling="spectrum")
    f = np.fft.fftshift(f)
    pxx = np.fft.fftshift(pxx)
    return f, 10 * np.log10(pxx / (bu.FULL_SCALE ** 2) + 1e-20)


def compute_caf(ref, surv, fs, max_doppler_hz, n_doppler, max_delay_samples):
    """Cross-ambiguity function between a reference (direct-signal) channel
    and a surveillance channel: for each candidate Doppler shift, frequency-
    shift ("dechirp") the surveillance signal by that amount and correlate
    it against the reference across a window of delays. A moving reflector
    (a drone) shows up as a blob away from zero-Doppler, at a delay
    corresponding to the extra path length its echo travelled versus the
    direct path.

    Convention (verified against synthetic echoes with a known injected
    delay/Doppler before shipping -- see the DSP self-test at the bottom of
    this file): index [i, d] holds |correlation| for Doppler bin i and delay
    d samples, where positive d means the surveillance echo arrives d
    samples AFTER the reference signal -- the physically expected sign for
    a reflected path, which is always >= the direct path length.
    """
    n = len(ref)
    n_fft = 1
    while n_fft < 2 * n:
        n_fft *= 2
    # Hann window on both channels before FFT -- reduces spectral leakage,
    # i.e. keeps a strong nearby bin from smearing across the whole delay
    # axis and burying a weak target under its sidelobes.
    win = np.hanning(n)
    ref_fft = np.fft.fft(ref * win, n_fft)
    t = np.arange(n) / fs
    doppler_bins = np.linspace(-max_doppler_hz, max_doppler_hz, n_doppler)
    caf = np.empty((n_doppler, max_delay_samples))
    for i, fd in enumerate(doppler_bins):
        shifted = surv * win * np.exp(-2j * np.pi * fd * t)
        surv_fft = np.fft.fft(shifted, n_fft)
        cc = np.fft.ifft(surv_fft * np.conj(ref_fft))
        caf[i, :] = np.abs(cc[:max_delay_samples])
    return caf, doppler_bins


def _dsp_self_test():
    """Runs once at import: injects a known delay+Doppler echo and checks
    compute_caf() recovers it. If this ever fails (e.g. someone 'simplifies'
    the FFT ordering back to the wrong convention), fail loud at startup
    instead of quietly mislabeling echoes during a demo."""
    fs = 10e6
    n = 20000
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    true_delay, true_doppler = 37, 120.0
    t = np.arange(n) / fs
    surv = np.zeros(n, dtype=complex)
    surv[true_delay:] = 0.8 * ref[: n - true_delay] * np.exp(2j * np.pi * true_doppler * t[true_delay:])
    caf, doppler_bins = compute_caf(ref, surv, fs, 500.0, 41, 100)
    i, d = np.unravel_index(np.argmax(caf), caf.shape)
    if d != true_delay or abs(doppler_bins[i] - true_doppler) > 15:
        raise AssertionError(
            f"compute_caf() self-test failed: found delay={d} doppler={doppler_bins[i]:.1f} "
            f"Hz, expected delay={true_delay} doppler~{true_doppler} Hz. Do not trust the "
            "Range-Doppler tab until this is fixed."
        )


_dsp_self_test()


# =============================================================================
# Guide tab
# =============================================================================

GUIDE_TEXT = """\
LIBRESDR PASSIVE RADAR -- ALL-IN-ONE BRING-UP, DIAGNOSTICS & LIVE DEMO
========================================================================

WHAT THIS PROGRAM IS
This is the same bring-up/diagnostics logic as bring_up.py (the CLI tool),
plus a "Live Radar" tab that streams continuously and shows a first-pass
passive-radar view for demoing a moving target (e.g. a drone flyby) to an
audience. It does NOT replace a validated radar processing chain -- treat
the Live Radar tab as "does something appear to be moving out there," not
as a calibrated instrument.

RUN ORDER (don't skip steps, especially before a demo)
  1. Configure   -- set sample rate / gains / LO, apply, confirm readback.
  2. Diagnostics -- Sweep, Gains, Mapping, Coherence, IN THAT ORDER.
                    Coherence is the go/no-go gate: if it doesn't PASS,
                    nothing downstream (including Live Radar) means anything.
  3. Live Radar   -- only after Coherence PASSES. Start Live, watch the
                    Waterfall tab for signal presence, watch Range-Doppler
                    for a moving-target blob during a flyby.

TAB-BY-TAB
----------
CONFIGURE
  Sets sample rate, RF bandwidth, LO, and per-channel gain, and applies them
  to the board. All frequency fields are in Hz, not MHz -- e.g. for
  1842.5 MHz type 1842.5e6, not 1842.5. Manual gain mode is asserted after
  every apply (AGC would let the reference and surveillance channels drift
  in gain independently, which destroys the fixed amplitude/phase
  relationship the whole radar correlation depends on) -- if that assertion
  fails, you'll see it flagged in red, not silently ignored.

DIAGNOSTICS -> Sweep
  Surveys 1805-1880 MHz (LTE B3 downlink) looking for a carrier to test
  against. Use the strongest candidate's frequency as your LO everywhere
  else. Indoor / unaimed antennas => weak-but-visible is a normal, GOOD
  result here, not a failure.

DIAGNOSTICS -> Gains
  Histograms raw 12-bit ADC samples (full scale +/-2047 counts) for both
  channels and recommends a gain so peaks sit -6..-3 dBFS: enough headroom
  that a burst doesn't clip (clipping injects spurious correlation between
  channels -- exactly what poisons a coherence check), not so much headroom
  that you're throwing away dynamic range.

DIAGNOSTICS -> Mapping
  Captures RMS power on both channels, saves it under a label you choose.
  Physically disconnect one antenna, run again with a new label -- whichever
  channel's power drops is the one you just disconnected. That's how you
  learn which logical channel (chan0/chan1) is which SMA port.

DIAGNOSTICS -> Coherence  <-- THE GO/NO-GO GATE
  Captures ~1s on both channels, cross-correlates them, and fits a line to
  the phase of ch0*conj(ch1) over time. Both RX channels share ONE LO and
  ONE sample clock on this chip, so:
    - constant phase (flat line, any offset)  => PASS, channels are coherent
    - linear drift                            => FAIL, should be impossible
                                                  with a shared LO -- flag it
    - noisy wander, no clean trend             => FAIL, usually low SNR on
                                                  one channel -- go bump gain

LIVE RADAR -> Waterfall
  A scrolling spectrogram (power vs. frequency vs. time) for each channel.
  This is the same Welch-PSD math as the Sweep tab, just continuously
  updated. It's the fast, robust view -- if you only trust one live tab
  during a demo, trust this one.

LIVE RADAR -> Range-Doppler
  Computes a cross-ambiguity function (CAF) between the reference (chan0)
  and surveillance (chan1) channels: for each candidate Doppler shift, it
  "dechirps" the surveillance signal and correlates it against the
  reference across a window of time delays. A moving reflector shows up as
  a bright blob away from zero-Doppler/zero-delay.

  CAVEATS -- read these before you present this tab to anyone:
    - The big bright region at/near zero-Doppler, zero-delay is the DIRECT
      signal leakage (the illuminator's own transmission arriving directly
      at both antennas) -- it is always huge and is NOT a target. The
      color scale is deliberately clipped so this region doesn't wash out
      everything else, but it will still show as a solid bright patch in
      the middle of the plot. That's expected, not a bug. A full band
      around zero-delay (any Doppler) and around zero-Doppler (any delay)
      is excluded from the "TARGET" scoring for the same reason.
    - *** IMPORTANT: LTE ITSELF PRODUCES FALSE "TARGETS" ***
      LTE downlink signals contain strong periodic structure (cyclic
      prefixes, PSS/SSS/CRS synchronization signals) that is DESIGNED to
      autocorrelate well -- that's how phones find and lock onto a cell.
      That same property means the CAF can show a real, repeatable
      correlation peak away from zero-Doppler/zero-delay that has NOTHING
      to do with a moving target -- it's the illuminator's own waveform
      structure, or static multipath (walls, furniture, terrain)
      re-detected at its fixed range/Doppler. This is a well-known, hard
      problem in real LTE-based passive radar; the standard fix is
      direct-signal & clutter cancellation (e.g. ECA-type algorithms)
      BEFORE computing the CAF. That is NOT implemented in this version --
      this tool does the CAF on raw captured data only. Expect the
      "TARGET" indicator to light up on static structure sometimes, not
      only on genuinely moving things. If you see it light up and NOTHING
      is moving, that's this limitation, not a drone.
    - Practical takeaway: watch for a blob that MOVES/CHANGES across
      successive frames during an actual flyby -- that's much more
      trustworthy than any single frame's "TARGET" flag. A static peak
      that sits in the same place frame after frame, flyby or not, is
      LTE/clutter structure, not a target.
    - The Doppler axis assumes a roughly monostatic geometry to convert Hz
      to an approximate m/s; real bistatic Doppler also depends on the
      target's position relative to the illuminator and your receiver, so
      treat the velocity number as a rough order-of-magnitude estimate.
    - The delay/range axis is UNCALIBRATED excess path length (c * delay),
      not a true target range -- there's no known-position reference target
      used to calibrate out cable-length / system delay offsets yet.
    - This algorithm was written and synthetic-data-verified the night
      before first use, and its FFT/lag convention was checked against a
      synthetic known echo (see the self-test that runs at startup). It has
      NOT been validated against a real recorded drone echo, and it will
      show false "TARGET" flags from LTE's own structure and static
      multipath, per above. Use it as "does something appear to be
      changing/moving out there," not as a validated detector -- and say
      so plainly if you're demoing it to others. The Waterfall tab is the
      more trustworthy live view; lead with that.

FIELD-TEST QUICK REFERENCE
  - Board: ip:192.168.3.1 over Ethernet, Mac side static 192.168.3.10/24.
  - Throughput ceiling: 10 MSPS across both channels -- this GUI, like the
    CLI, won't let you configure above that.
  - exFAT capture drive: /Volumes/linux-gnu, 4 GB max file size -- handled
    automatically by the diagnostics/CLI capture writer, not yet wired into
    Live Radar (Live Radar doesn't save raw IQ in this version).
  - If "import adi" ever fails outside this GUI: see bring_up.py's own
    startup diagnostic, or README.md in this folder.
"""


class GuideTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        txt = scrolledtext.ScrolledText(self, wrap="word", font=("Menlo", 12),
                                         padx=12, pady=12)
        txt.pack(fill="both", expand=True)
        txt.insert("1.0", GUIDE_TEXT)
        txt.configure(state="disabled")


# =============================================================================
# Configure tab
# =============================================================================

class ConfigTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        cfg = app.cfg

        form = ttk.Frame(self, padding=12)
        form.pack(fill="x")

        self.vars = {}

        def row(r, key, label, default, width=18):
            ttk.Label(form, text=label).grid(row=r, column=0, sticky="w", pady=3)
            v = tk.StringVar(value=str(default))
            ttk.Entry(form, textvariable=v, width=width).grid(row=r, column=1, sticky="w", pady=3)
            self.vars[key] = v

        row(0, "uri", "IIO URI:", cfg.uri, width=28)
        row(1, "sample_rate", "Sample rate (Hz):", cfg.sample_rate)
        row(2, "rf_bandwidth", "RF bandwidth (Hz):", cfg.rf_bandwidth)
        row(3, "lo", "LO (Hz):", cfg.lo)
        row(4, "gain0", "chan0 gain, reference (dB):", cfg.gain0)
        row(5, "gain1", "chan1 gain, surveillance (dB):", cfg.gain1)
        row(6, "buffer_size", "Buffer size (power of 2):", cfg.buffer_size)

        ttk.Label(form, text="All frequency fields are Hz -- e.g. 1842.5 MHz = 1842.5e6",
                  foreground="#555").grid(row=7, column=0, columnspan=2, sticky="w", pady=(6, 0))

        btn = ttk.Button(self, text="Apply && Test Connection", command=self.on_apply)
        btn.pack(pady=8)
        self.btn = btn

        self.status_var = tk.StringVar(value="Not connected yet.")
        self.status_label = ttk.Label(self, textvariable=self.status_var, font=("Menlo", 13, "bold"))
        self.status_label.pack(pady=(0, 6))

        self.log = scrolledtext.ScrolledText(self, height=16, font=("Menlo", 11))
        self.log.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.log.configure(state="disabled")

    def _write_log(self, text):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("1.0", text)
        self.log.configure(state="disabled")

    def _read_form(self):
        cfg = self.app.cfg
        cfg.uri = self.vars["uri"].get().strip()
        cfg.sample_rate = parse_hz(self.vars["sample_rate"].get(), "sample_rate")
        cfg.rf_bandwidth = parse_hz(self.vars["rf_bandwidth"].get(), "rf_bandwidth")
        cfg.lo = parse_hz(self.vars["lo"].get(), "lo")
        cfg.gain0 = float(self.vars["gain0"].get())
        cfg.gain1 = float(self.vars["gain1"].get())
        cfg.buffer_size = int(self.vars["buffer_size"].get())
        return cfg

    def on_apply(self):
        try:
            cfg = self._read_form()
        except (bu.BringUpError, ValueError) as e:
            self.status_var.set("Input error")
            self.status_label.configure(foreground="#b00020")
            self._write_log(str(e))
            return

        self.btn.configure(state="disabled")
        self.status_var.set("Connecting...")
        self.status_label.configure(foreground="#555")

        def task():
            sdr = bu.open_sdr(cfg.uri, cfg.buffer_size)
            applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, cfg.lo, cfg.gain0, cfg.gain1)
            del sdr
            return applied

        def on_success(applied):
            self.btn.configure(state="normal")
            self.app.cfg.last_applied = applied
            self.status_var.set("Connected -- configuration applied and verified.")
            self.status_label.configure(foreground="#0a7a2f")
            lines = [f"{k:28s} = {v}" for k, v in applied.items()]
            self._write_log("\n".join(lines))

        def on_error(e):
            self.btn.configure(state="normal")
            self.status_var.set("FAILED")
            self.status_label.configure(foreground="#b00020")
            self._write_log(str(e))

        run_async(self.app, self.app.hw_busy, "Configure/Test Connection", task, on_success, on_error)


# =============================================================================
# Diagnostics tab -- Sweep / Gains / Mapping / Coherence sub-panels
# =============================================================================

class DiagPanelBase(ttk.Frame):
    """Common scaffolding: a param row, a Run button, a status line, an
    embedded matplotlib canvas, and a text log -- shared by all four modes."""

    MODE_NAME = "diag"

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.param_vars = {}

        self.param_frame = ttk.Frame(self, padding=8)
        self.param_frame.pack(fill="x")
        self.build_params(self.param_frame)

        run_row = ttk.Frame(self, padding=(8, 0))
        run_row.pack(fill="x")
        self.run_btn = ttk.Button(run_row, text=f"Run {self.MODE_NAME}", command=self.on_run)
        self.run_btn.pack(side="left")
        self.status_var = tk.StringVar(value="Idle.")
        ttk.Label(run_row, textvariable=self.status_var, font=("Menlo", 12, "bold")).pack(side="left", padx=12)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        self.fig = Figure(figsize=(6.5, 4.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

        self.log = scrolledtext.ScrolledText(body, width=44, font=("Menlo", 10))
        self.log.pack(side="left", fill="y")
        self.log.configure(state="disabled")

    def _write_log(self, text):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("1.0", text)
        self.log.configure(state="disabled")

    def param_row(self, parent, r, key, label, default, width=12):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=(0, 4), pady=2)
        v = tk.StringVar(value=str(default))
        ttk.Entry(parent, textvariable=v, width=width).grid(row=r, column=1, sticky="w", pady=2)
        self.param_vars[key] = v
        return v

    def build_params(self, parent):
        raise NotImplementedError

    def compute(self, cfg, params):
        """Returns (log_text, status_text, status_color). Must draw into self.fig."""
        raise NotImplementedError

    def on_run(self):
        try:
            params = self.read_params()
        except (bu.BringUpError, ValueError) as e:
            self.status_var.set("Input error")
            self._write_log(str(e))
            return

        self.run_btn.configure(state="disabled")
        self.status_var.set("Running...")
        cfg = self.app.cfg

        def task():
            return self.compute(cfg, params)

        def on_success(result):
            self.run_btn.configure(state="normal")
            log_text, status_text, color = result
            self.status_var.set(status_text)
            self._write_log(log_text)
            self.canvas.draw_idle()

        def on_error(e):
            self.run_btn.configure(state="normal")
            self.status_var.set("FAILED")
            self._write_log(str(e))

        run_async(self.app, self.app.hw_busy, self.MODE_NAME, task, on_success, on_error)

    def read_params(self):
        return {}


class SweepPanel(DiagPanelBase):
    MODE_NAME = "sweep"

    def build_params(self, p):
        self.param_row(p, 0, "lo_start", "LO start (Hz):", 1805e6)
        self.param_row(p, 1, "lo_stop", "LO stop (Hz):", 1880e6)
        self.param_row(p, 2, "step", "Step (Hz):", 5e6)
        self.param_row(p, 3, "n_samples", "Samples/step:", 65536)
        self.param_row(p, 4, "threshold_db", "Threshold above floor (dB):", 6.0)
        self.param_row(p, 5, "min_width_mhz", "Min candidate width (MHz):", 2.0)
        self.param_row(p, 6, "channel", "Channel (0 or 1):", 0)

    def read_params(self):
        g = self.param_vars
        return dict(
            lo_start=parse_hz(g["lo_start"].get(), "lo_start"),
            lo_stop=parse_hz(g["lo_stop"].get(), "lo_stop"),
            step=parse_hz(g["step"].get(), "step"),
            n_samples=int(g["n_samples"].get()),
            threshold_db=float(g["threshold_db"].get()),
            min_width_mhz=float(g["min_width_mhz"].get()),
            channel=int(g["channel"].get()),
        )

    def compute(self, cfg, p):
        sdr = bu.open_sdr(cfg.uri, cfg.buffer_size)
        applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, p["lo_start"], cfg.gain0, cfg.gain1)
        fs = applied["sample_rate_hz"]
        steps = np.arange(p["lo_start"], p["lo_stop"] + 1, p["step"])
        nperseg = min(1024, p["n_samples"])

        composite_freqs, composite_db = [], []
        for lo in steps:
            sdr.rx_lo = int(lo)
            actual_lo = sdr.rx_lo
            time.sleep(0.05)
            _ = sdr.rx()
            ch0, ch1 = bu.capture_samples(sdr, p["n_samples"])
            chan = ch0 if p["channel"] == 0 else ch1
            f, pxx = signal.welch(chan, fs=fs, nperseg=nperseg, return_onesided=False, scaling="spectrum")
            f = np.fft.fftshift(f)
            pxx = np.fft.fftshift(pxx)
            pxx_dbfs = 10 * np.log10(pxx / (bu.FULL_SCALE ** 2) + 1e-20)
            rf_freqs = actual_lo + f
            half_step = p["step"] / 2
            mask = np.abs(rf_freqs - actual_lo) <= half_step
            composite_freqs.append(rf_freqs[mask])
            composite_db.append(pxx_dbfs[mask])
        del sdr

        freqs = np.concatenate(composite_freqs)
        powers = np.concatenate(composite_db)
        order = np.argsort(freqs)
        freqs, powers = freqs[order], powers[order]

        noise_floor = float(np.median(powers))
        thresh = noise_floor + p["threshold_db"]
        above = powers > thresh
        idx = np.where(above)[0]
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(idx) else []

        candidates = []
        for run in runs:
            start, end = run[0], run[-1]
            width_hz = freqs[end] - freqs[start]
            if width_hz < p["min_width_mhz"] * 1e6:
                continue
            center = 0.5 * (freqs[start] + freqs[end])
            candidates.append((float(center), float(width_hz), float(powers[run].max())))
        candidates.sort(key=lambda c: -c[2])

        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.plot(freqs / 1e6, powers, lw=0.8)
        ax.axhline(noise_floor, color="gray", ls="--", lw=0.8)
        ax.axhline(thresh, color="red", ls="--", lw=0.8)
        for c, w, _ in candidates:
            ax.axvspan((c - w / 2) / 1e6, (c + w / 2) / 1e6, color="orange", alpha=0.2)
        ax.set_xlabel("Frequency (MHz)")
        ax.set_ylabel("Power (dBFS)")
        ax.set_title(f"Sweep {p['lo_start']/1e6:.0f}-{p['lo_stop']/1e6:.0f} MHz, chan{p['channel']}")
        self.fig.tight_layout()

        lines = [f"noise floor: {noise_floor:.1f} dBFS", f"threshold:   {thresh:.1f} dBFS", "", "candidates:"]
        for c, w, pw in candidates:
            lines.append(f"  {c/1e6:9.3f} MHz  {w/1e6:5.1f} MHz wide  {pw:6.1f} dBFS")
        if candidates:
            best = candidates[0]
            lines += ["", f"STRONGEST: {best[0]/1e6:.3f} MHz -- use this as LO elsewhere."]
            status = f"Found {len(candidates)} candidate(s), strongest {best[0]/1e6:.1f} MHz"
        else:
            lines += ["", "No candidates above threshold."]
            status = "No candidates found"

        self._save_outputs(applied, p, noise_floor, thresh, candidates)
        return "\n".join(lines), status, None

    def _save_outputs(self, applied, p, noise_floor, thresh, candidates):
        outdir = bu.make_run_dir(self.app.cfg.outdir, "sweep")
        self.fig.savefig(os.path.join(outdir, "sweep.png"), dpi=150)
        with open(os.path.join(outdir, "sweep_results.json"), "w") as f:
            json.dump({
                "config": applied, "params": p, "noise_floor_dbfs": noise_floor, "threshold_dbfs": thresh,
                "candidates": [{"center_hz": c, "width_hz": w, "power_dbfs": pw} for c, w, pw in candidates],
            }, f, indent=2)


class GainsPanel(DiagPanelBase):
    MODE_NAME = "gains"

    def build_params(self, p):
        self.param_row(p, 0, "lo", "LO (Hz):", 1842.5e6)

    def read_params(self):
        return dict(lo=parse_hz(self.param_vars["lo"].get(), "lo"))

    def compute(self, cfg, p):
        sdr = bu.open_sdr(cfg.uri, cfg.buffer_size)
        applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, p["lo"], cfg.gain0, cfg.gain1)
        ch0, ch1 = bu.capture_samples(sdr, cfg.buffer_size)
        del sdr

        def stats(chan, requested_gain_db):
            rails = np.concatenate([chan.real, chan.imag])
            peak = float(np.max(np.abs(rails)))
            rms = float(np.sqrt(np.mean(chan.real ** 2 + chan.imag ** 2)))
            clip_pct = float(np.mean(np.abs(rails) >= 0.99 * bu.FULL_SCALE) * 100)
            peak_dbfs = 20 * np.log10(max(peak, 1.0) / bu.FULL_SCALE)
            rec_delta = -4.5 - peak_dbfs
            return dict(peak=peak, peak_dbfs=peak_dbfs, rms=rms, clip_pct=clip_pct,
                        headroom_db=-peak_dbfs, recommended_gain_db=requested_gain_db + rec_delta)

        r0 = stats(ch0, applied["rx_hardwaregain_chan0_db"])
        r1 = stats(ch1, applied["rx_hardwaregain_chan1_db"])

        self.fig.clear()
        axes = self.fig.subplots(1, 2, sharey=True)
        for ax, chan, name in zip(axes, (ch0, ch1), ("chan0 (ref)", "chan1 (surv)")):
            ax.hist(chan.real, bins=100, alpha=0.6, label="I")
            ax.hist(chan.imag, bins=100, alpha=0.6, label="Q")
            ax.axvline(bu.FULL_SCALE, color="red", ls="--", lw=0.8)
            ax.axvline(-bu.FULL_SCALE, color="red", ls="--", lw=0.8)
            ax.set_title(name)
            ax.legend(fontsize=8)
        self.fig.tight_layout()

        lines = []
        for name, r in (("chan0 (reference)", r0), ("chan1 (surveillance)", r1)):
            lines.append(f"{name}:")
            lines.append(f"  peak      {r['peak']:.0f} cts ({r['peak_dbfs']:+.1f} dBFS)")
            lines.append(f"  rms       {r['rms']:.1f} cts")
            lines.append(f"  clip%     {r['clip_pct']:.3f}%")
            lines.append(f"  headroom  {r['headroom_db']:.1f} dB")
            lines.append(f"  recommend {r['recommended_gain_db']:.1f} dB")
            lines.append("")

        outdir = bu.make_run_dir(self.app.cfg.outdir, "gains")
        self.fig.savefig(os.path.join(outdir, "gains_histogram.png"), dpi=150)
        with open(os.path.join(outdir, "gains_results.json"), "w") as f:
            json.dump({"config": applied, "chan0": r0, "chan1": r1}, f, indent=2)

        status = f"chan0 {r0['peak_dbfs']:+.1f} dBFS, chan1 {r1['peak_dbfs']:+.1f} dBFS"
        return "\n".join(lines), status, None


class MappingPanel(DiagPanelBase):
    MODE_NAME = "mapping"

    def __init__(self, parent, app):
        self.history = []
        super().__init__(parent, app)
        self._load_history()

    def build_params(self, p):
        self.param_row(p, 0, "lo", "LO (Hz):", 1842.5e6, width=16)
        self.param_row(p, 1, "label", "Label:", "baseline", width=16)

    def read_params(self):
        return dict(lo=parse_hz(self.param_vars["lo"].get(), "lo"),
                    label=self.param_vars["label"].get().strip() or "run")

    def _load_history(self):
        outdir = os.path.join(self.app.cfg.outdir, "mapping")
        if not os.path.isdir(outdir):
            return
        for fn in sorted(os.listdir(outdir)):
            if fn.startswith("mapping_") and fn.endswith(".json"):
                try:
                    with open(os.path.join(outdir, fn)) as f:
                        self.history.append(json.load(f))
                except (OSError, json.JSONDecodeError):
                    pass

    def compute(self, cfg, p):
        sdr = bu.open_sdr(cfg.uri, cfg.buffer_size)
        applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, p["lo"], cfg.gain0, cfg.gain1)
        ch0, ch1 = bu.capture_samples(sdr, cfg.buffer_size)
        del sdr

        rms0 = float(np.sqrt(np.mean(ch0.real ** 2 + ch0.imag ** 2)))
        rms1 = float(np.sqrt(np.mean(ch1.real ** 2 + ch1.imag ** 2)))
        rms0_dbfs = 20 * np.log10(rms0 / bu.FULL_SCALE)
        rms1_dbfs = 20 * np.log10(rms1 / bu.FULL_SCALE)
        entry = {
            "label": p["label"], "timestamp": datetime.datetime.now().isoformat(),
            "chan0_rms_dbfs": rms0_dbfs, "chan1_rms_dbfs": rms1_dbfs,
        }

        outdir = bu.make_run_dir(self.app.cfg.outdir, "mapping", timestamped=False)
        out_json = os.path.join(outdir, f"mapping_{p['label']}.json")
        with open(out_json, "w") as f:
            json.dump({**entry, "config": applied}, f, indent=2)
        self.history.append(entry)

        self.fig.clear()
        ax = self.fig.add_subplot(111)
        labels = [h["label"] for h in self.history]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, [h["chan0_rms_dbfs"] for h in self.history], width=0.35, label="chan0")
        ax.bar(x + 0.18, [h["chan1_rms_dbfs"] for h in self.history], width=0.35, label="chan1")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("RMS (dBFS)")
        ax.set_title("Mapping runs -- disconnect one antenna between runs")
        ax.legend()
        self.fig.tight_layout()

        lines = [f"{'label':<20}{'chan0 dBFS':>12}{'chan1 dBFS':>12}"]
        for h in self.history:
            lines.append(f"{h['label']:<20}{h['chan0_rms_dbfs']:12.1f}{h['chan1_rms_dbfs']:12.1f}")
        if len(self.history) >= 2:
            prev = self.history[-2]
            d0 = rms0_dbfs - prev["chan0_rms_dbfs"]
            d1 = rms1_dbfs - prev["chan1_rms_dbfs"]
            lines += ["", f"delta vs previous run ({prev['label']}): chan0 {d0:+.1f} dB, chan1 {d1:+.1f} dB"]
        status = f"{p['label']}: chan0 {rms0_dbfs:+.1f} dBFS, chan1 {rms1_dbfs:+.1f} dBFS"
        return "\n".join(lines), status, None


class CoherencePanel(DiagPanelBase):
    MODE_NAME = "coherence"

    def build_params(self, p):
        self.param_row(p, 0, "lo", "LO (Hz):", 1842.5e6)
        self.param_row(p, 1, "duration", "Duration (s):", 1.0)
        self.param_row(p, 2, "block_size", "Block size:", 4096)
        self.param_row(p, 3, "drift_threshold", "Drift threshold (deg/s):", 1.0)
        self.param_row(p, 4, "std_threshold", "Wander threshold (deg):", 5.0)

    def read_params(self):
        g = self.param_vars
        return dict(
            lo=parse_hz(g["lo"].get(), "lo"),
            duration=float(g["duration"].get()),
            block_size=int(g["block_size"].get()),
            drift_threshold=float(g["drift_threshold"].get()),
            std_threshold=float(g["std_threshold"].get()),
        )

    def compute(self, cfg, p):
        sdr = bu.open_sdr(cfg.uri, cfg.buffer_size)
        applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, p["lo"], cfg.gain0, cfg.gain1)
        fs = applied["sample_rate_hz"]
        n_samples = int(round(p["duration"] * fs))
        ch0, ch1 = bu.capture_samples(sdr, n_samples)
        del sdr

        n_xc = min(200000, len(ch0))
        a, b = ch0[:n_xc], ch1[:n_xc]
        xc = signal.correlate(a, b, mode="full", method="fft")
        lags = signal.correlation_lags(len(a), len(b), mode="full")
        norm = np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
        xc_norm = np.abs(xc) / norm
        peak_idx = int(np.argmax(xc_norm))
        peak_lag = int(lags[peak_idx])
        peak_mag = float(xc_norm[peak_idx])

        block = p["block_size"]
        n_blocks = len(ch0) // block
        if n_blocks < 4:
            raise bu.BringUpError(f"Only {n_blocks} blocks -- increase duration or decrease block size.")
        ch0b = ch0[: n_blocks * block].reshape(n_blocks, block)
        ch1b = ch1[: n_blocks * block].reshape(n_blocks, block)
        cross_mean = np.mean(ch0b * np.conj(ch1b), axis=1)
        block_phase = np.angle(cross_mean)
        block_mag = np.abs(cross_mean)
        t_blocks = (np.arange(n_blocks) + 0.5) * block / fs

        # LTE's own scheduling causes brief real SNR dips even on a
        # perfectly coherent receiver; a low cross-magnitude block's phase
        # is noise, not signal, and drags the fit around if left in -- see
        # bring_up.py's cmd_coherence for the full rationale.
        mag_threshold = 0.4 * np.median(block_mag)
        confident = block_mag >= mag_threshold
        n_confident = int(np.sum(confident))
        if n_confident < 4:
            raise bu.BringUpError(
                f"Only {n_confident}/{n_blocks} blocks had a confident phase estimate -- "
                "SNR too low for this check to mean anything. Check Gains first."
            )

        unwrapped_all = np.unwrap(block_phase)
        t_conf = t_blocks[confident]
        unwrapped_conf = unwrapped_all[confident]
        slope, intercept = np.polyfit(t_conf, unwrapped_conf, 1)
        fit = slope * t_conf + intercept
        residual = unwrapped_conf - fit
        drift_deg_s = float(np.degrees(slope))
        residual_std_deg = float(np.degrees(np.std(residual)))
        mean_offset_deg = float(np.degrees(np.mean(unwrapped_conf)) % 360)
        if mean_offset_deg > 180:
            mean_offset_deg -= 360

        drift_ok = abs(drift_deg_s) < p["drift_threshold"]
        wander_ok = residual_std_deg < p["std_threshold"]
        verdict = drift_ok and wander_ok

        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.plot(t_blocks[confident], np.degrees(unwrapped_all[confident]), ".", ms=2, alpha=0.5,
                color="tab:blue", label="confident")
        ax.plot(t_blocks[~confident], np.degrees(unwrapped_all[~confident]), ".", ms=2, alpha=0.3,
                color="lightgray", label="low-SNR (excluded)")
        ax.plot(t_conf, np.degrees(fit), "r-", lw=1.5,
                label=f"fit {drift_deg_s:+.3f} deg/s, std {residual_std_deg:.2f} deg")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("phase (deg)")
        ax.set_title("PASS" if verdict else "FAIL")
        ax.legend(fontsize=8)
        self.fig.tight_layout()

        lines = [
            f"xcorr peak lag:   {peak_lag} samples",
            f"xcorr peak |r|:   {peak_mag:.4f}",
            f"phase drift:      {drift_deg_s:+.4f} deg/s (threshold {p['drift_threshold']:.2f})",
            f"phase residual:   {residual_std_deg:.3f} deg  (threshold {p['std_threshold']:.2f})",
            f"mean offset:      {mean_offset_deg:+.2f} deg (fixed, calibrates out)",
            "",
        ]
        if verdict:
            lines.append("VERDICT: PASS -- channels are phase-coherent.")
        else:
            lines.append("VERDICT: FAIL")
            if not drift_ok:
                lines.append("  Linear drift -- should be impossible with a shared LO.")
            if not wander_ok:
                lines.append("  Phase wander -- usually low SNR on one channel, check Gains.")

        outdir = bu.make_run_dir(self.app.cfg.outdir, "coherence")
        self.fig.savefig(os.path.join(outdir, "coherence.png"), dpi=150)
        with open(os.path.join(outdir, "coherence_results.json"), "w") as f:
            json.dump({
                "config": applied, "xcorr_peak_lag_samples": peak_lag, "xcorr_peak_magnitude": peak_mag,
                "drift_deg_per_s": drift_deg_s, "residual_std_deg": residual_std_deg,
                "verdict": "PASS" if verdict else "FAIL",
            }, f, indent=2)

        status = "PASS" if verdict else "FAIL"
        return "\n".join(lines), status, ("#0a7a2f" if verdict else "#b00020")


class DiagnosticsTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        nb.add(SweepPanel(nb, app), text="Sweep")
        nb.add(GainsPanel(nb, app), text="Gains")
        nb.add(MappingPanel(nb, app), text="Mapping")
        nb.add(CoherencePanel(nb, app), text="Coherence")


# =============================================================================
# Live Radar tab -- continuous streaming: Waterfall + Range-Doppler
# =============================================================================

class LiveStreamWorker(threading.Thread):
    """Owns the one persistent SDR connection used while streaming. Captures
    a frame, computes a waterfall row (cheap) and a CAF frame (expensive),
    and drops stale results rather than queuing a backlog -- so the GUI
    always shows the freshest data even if CAF compute falls behind the
    hardware's capture rate."""

    def __init__(self, cfg, params, waterfall_q, caf_q, status_q, stop_event):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.params = params
        self.waterfall_q = waterfall_q
        self.caf_q = caf_q
        self.status_q = status_q
        self.stop_event = stop_event

    @staticmethod
    def _put_latest(q, item):
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass

    def run(self):
        cfg, p = self.cfg, self.params
        try:
            # rx_buffer_size just needs to be A power of two -- it's the
            # chunk size libiio hands back per sdr.rx() call internally,
            # unrelated to p["frame_len"] (how many samples make up one CAF
            # frame, which the user may reasonably set to a non-power-of-2
            # like 200000 for a round CIT). capture_samples() loops rx()
            # calls until frame_len samples are collected regardless.
            sdr = bu.open_sdr(cfg.uri, cfg.buffer_size)
            applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, cfg.lo, cfg.gain0, cfg.gain1)
        except Exception as e:  # noqa: BLE001
            self.status_q.put(("error", str(e)))
            return
        fs = applied["sample_rate_hz"]
        self.status_q.put(("configured", applied))

        frame_count = 0
        t_last = time.time()
        while not self.stop_event.is_set():
            try:
                ch0, ch1 = bu.capture_samples(sdr, p["frame_len"])
            except Exception as e:  # noqa: BLE001
                self.status_q.put(("error", f"capture failed: {e}"))
                break

            f0, p0_db = welch_psd_db(ch0, fs, nperseg=p["wf_nperseg"])
            f1, p1_db = welch_psd_db(ch1, fs, nperseg=p["wf_nperseg"])
            self._put_latest(self.waterfall_q, (f0, p0_db, p1_db))

            caf, doppler_bins = compute_caf(
                ch0, ch1, fs, p["max_doppler_hz"], p["n_doppler"], p["max_delay_samples"],
            )
            self._put_latest(self.caf_q, (caf, doppler_bins, fs, applied["lo_hz"]))

            frame_count += 1
            now = time.time()
            if now - t_last > 1.0:
                self.status_q.put(("rate", frame_count / (now - t_last)))
                frame_count = 0
                t_last = now

        del sdr
        self.status_q.put(("stopped", None))


class WaterfallPanel(ttk.Frame):
    HISTORY_ROWS = 150

    def __init__(self, parent):
        super().__init__(parent)
        self.fig = Figure(figsize=(9, 6), dpi=100)
        self.ax0, self.ax1 = self.fig.subplots(2, 1, sharex=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.im0 = self.im1 = None
        self.buf0 = self.buf1 = None
        self.n_bins = None

    def reset(self, n_bins):
        self.n_bins = n_bins
        self.buf0 = np.full((self.HISTORY_ROWS, n_bins), -100.0)
        self.buf1 = np.full((self.HISTORY_ROWS, n_bins), -100.0)
        self.ax0.clear()
        self.ax1.clear()
        self.im0 = self.ax0.imshow(self.buf0, aspect="auto", vmin=-100, vmax=-20,
                                    cmap="viridis", extent=[-5, 5, 0, self.HISTORY_ROWS])
        self.im1 = self.ax1.imshow(self.buf1, aspect="auto", vmin=-100, vmax=-20,
                                    cmap="viridis", extent=[-5, 5, 0, self.HISTORY_ROWS])
        self.ax0.set_ylabel("chan0 (ref)\ntime ->")
        self.ax1.set_ylabel("chan1 (surv)\ntime ->")
        self.ax1.set_xlabel("frequency relative to LO (MHz)")
        self.fig.tight_layout()

    def push(self, f0, p0_db, p1_db):
        n_bins = len(p0_db)
        if self.n_bins != n_bins:
            self.reset(n_bins)
        self.buf0 = np.roll(self.buf0, -1, axis=0)
        self.buf1 = np.roll(self.buf1, -1, axis=0)
        self.buf0[-1, :] = p0_db
        self.buf1[-1, :] = p1_db
        half_span_mhz = (f0[-1] - f0[0]) / 2 / 1e6
        extent = [-half_span_mhz, half_span_mhz, 0, self.HISTORY_ROWS]
        self.im0.set_data(self.buf0)
        self.im0.set_extent(extent)
        self.im1.set_data(self.buf1)
        self.im1.set_extent(extent)
        self.canvas.draw_idle()


class RangeDopplerPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        self.im = None

        side = ttk.Frame(body, padding=12, width=220)
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Threshold (dB above floor):").pack(anchor="w")
        self.threshold_var = tk.StringVar(value="20.0")
        ttk.Entry(side, textvariable=self.threshold_var, width=8).pack(anchor="w", pady=(0, 10))

        self.target_var = tk.StringVar(value="clear")
        self.target_label = tk.Label(side, textvariable=self.target_var, font=("Menlo", 20, "bold"),
                                      fg="white", bg="#555", width=12)
        self.target_label.pack(pady=6)

        self.readout_var = tk.StringVar(value="")
        ttk.Label(side, textvariable=self.readout_var, justify="left", wraplength=200).pack(anchor="w", pady=8)

        ttk.Label(
            side,
            text="Direct-signal leakage always\nshows as a bright patch at\n"
                 "zero-Doppler / zero-delay --\nexpected, not a target.\n\n"
                 "LTE's own sync structure and\nstatic multipath can ALSO\n"
                 "trigger TARGET on nothing\nmoving (see Guide tab). Trust\n"
                 "a blob that MOVES across\nframes far more than any\nsingle frame's flag.",
            foreground="#b00020", justify="left",
        ).pack(anchor="w", pady=(20, 0))

    def push(self, caf, doppler_bins, fs, lo_hz):
        caf_db = 20 * np.log10(caf + 1e-9)
        n_doppler, n_delay = caf_db.shape

        # Exclude two full bands -- not just their small intersection --
        # from both the color-scale normalization and the detection score:
        #   - near-zero DELAY, at ANY Doppler: the direct signal always
        #     arrives at ~zero excess path length; leakage/windowing can
        #     smear that across nearby Doppler bins too, so masking only
        #     the (near-zero delay AND near-zero Doppler) rectangle let a
        #     direct-signal artifact at nonzero apparent Doppler slip
        #     through and get misreported as a moving target.
        #   - near-zero DOPPLER, at ANY delay: static/ground clutter at
        #     whatever range, standard "zero-Doppler notch" in PCR.
        mask = np.ones_like(caf_db, dtype=bool)
        i0 = np.argmin(np.abs(doppler_bins))
        excl_d = max(2, n_doppler // 12)
        excl_r = max(3, n_delay // 15)
        mask[:, 0:excl_r] = False
        mask[max(0, i0 - excl_d): i0 + excl_d + 1, :] = False

        vmax = float(caf_db[mask].max()) if mask.any() else float(caf_db.max())
        floor = float(np.median(caf_db[mask])) if mask.any() else float(np.median(caf_db))

        if self.im is None:
            self.im = self.ax.imshow(
                caf_db, aspect="auto", origin="lower", cmap="inferno",
                extent=[doppler_bins[0], doppler_bins[-1], 0, n_delay],
                vmin=vmax - 40, vmax=vmax,
            )
            self.ax.set_xlabel("Doppler (Hz)")
            self.ax.set_ylabel("delay (samples) -- uncalibrated excess path")
            self.fig.colorbar(self.im, ax=self.ax, label="dB (clipped near direct-signal leakage)")
        else:
            self.im.set_data(caf_db)
            self.im.set_extent([doppler_bins[0], doppler_bins[-1], 0, n_delay])
            self.im.set_clim(vmax - 40, vmax)

        peak_idx = np.unravel_index(np.argmax(np.where(mask, caf_db, -np.inf)), caf_db.shape)
        peak_db = float(caf_db[peak_idx])
        snr_db = peak_db - floor
        doppler_hz = float(doppler_bins[peak_idx[0]])
        delay_samples = int(peak_idx[1])
        excess_path_m = delay_samples * 3e8 / fs
        approx_velocity = doppler_hz * 3e8 / (2 * lo_hz) if lo_hz else 0.0

        try:
            threshold_db = float(self.threshold_var.get())
        except ValueError:
            threshold_db = 13.0

        if snr_db > threshold_db:
            self.target_var.set("TARGET")
            self.target_label.configure(bg="#0a7a2f")
        else:
            self.target_var.set("clear")
            self.target_label.configure(bg="#555")

        self.readout_var.set(
            f"peak SNR: {snr_db:.1f} dB\n"
            f"Doppler: {doppler_hz:+.0f} Hz\n"
            f"approx velocity: {approx_velocity:+.1f} m/s\n"
            f"delay: {delay_samples} samples\n"
            f"excess path: {excess_path_m:.0f} m"
        )
        self.canvas.draw_idle()


class LiveRadarTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.worker = None
        self.stop_event = None
        self.waterfall_q = queue.Queue(maxsize=1)
        self.caf_q = queue.Queue(maxsize=1)
        self.status_q = queue.Queue()

        controls = ttk.Frame(self, padding=8)
        controls.pack(fill="x")

        self.param_vars = {}

        def field(c, label, key, default, width=10):
            ttk.Label(controls, text=label).pack(side="left", padx=(10, 2))
            v = tk.StringVar(value=str(default))
            ttk.Entry(controls, textvariable=v, width=width).pack(side="left")
            self.param_vars[key] = v

        self.start_btn = ttk.Button(controls, text="Start Live", command=self.on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(controls, text="Stop Live", command=self.on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=(6, 0))

        field(controls, "Frame (samples):", "frame_len", 200000)
        field(controls, "Doppler bins:", "n_doppler", 61)
        field(controls, "Max Doppler (Hz):", "max_doppler_hz", 4000)
        field(controls, "Max delay (samples):", "max_delay_samples", 300)

        self.status_var = tk.StringVar(value="Not streaming.")
        ttk.Label(self, textvariable=self.status_var, font=("Menlo", 11)).pack(anchor="w", padx=12)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.waterfall_panel = WaterfallPanel(nb)
        self.rd_panel = RangeDopplerPanel(nb)
        nb.add(self.waterfall_panel, text="Waterfall")
        nb.add(self.rd_panel, text="Range-Doppler")

    def _read_params(self):
        g = self.param_vars
        return dict(
            frame_len=int(g["frame_len"].get()),
            n_doppler=int(g["n_doppler"].get()),
            max_doppler_hz=float(g["max_doppler_hz"].get()),
            max_delay_samples=int(g["max_delay_samples"].get()),
            wf_nperseg=256,
        )

    def on_start(self):
        try:
            params = self._read_params()
        except ValueError as e:
            messagebox.showerror("Input error", str(e))
            return
        if not self.app.hw_busy.try_acquire("Live Radar"):
            messagebox.showwarning("Hardware busy", f"Board is busy with '{self.app.hw_busy.label}'.")
            return

        self.stop_event = threading.Event()
        self.worker = LiveStreamWorker(self.app.cfg, params, self.waterfall_q, self.caf_q,
                                        self.status_q, self.stop_event)
        self.worker.start()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set("Starting...")
        self.after(100, self.poll)

    def on_stop(self):
        if self.stop_event is not None:
            self.stop_event.set()
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Stopping...")

    def poll(self):
        try:
            while True:
                kind, payload = self.status_q.get_nowait()
                if kind == "configured":
                    self.status_var.set(f"Streaming: LO {payload['lo_hz']/1e6:.3f} MHz, "
                                         f"fs {payload['sample_rate_hz']/1e6:.2f} MSPS")
                elif kind == "rate":
                    self.status_var.set(self.status_var.get().split(" | ")[0] + f" | {payload:.2f} frames/s")
                elif kind == "error":
                    messagebox.showerror("Live Radar error", payload)
                    self._finish()
                    return
                elif kind == "stopped":
                    self._finish()
                    return
        except queue.Empty:
            pass

        try:
            f0, p0_db, p1_db = self.waterfall_q.get_nowait()
            self.waterfall_panel.push(f0, p0_db, p1_db)
        except queue.Empty:
            pass

        try:
            caf, doppler_bins, fs, lo_hz = self.caf_q.get_nowait()
            self.rd_panel.push(caf, doppler_bins, fs, lo_hz)
        except queue.Empty:
            pass

        if self.stop_event is not None and not self.stop_event.is_set():
            self.after(150, self.poll)
        elif self.worker is not None and self.worker.is_alive():
            self.after(150, self.poll)

    def _finish(self):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Stopped.")
        self.app.hw_busy.release()

    def shutdown(self):
        if self.stop_event is not None:
            self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=3)


# =============================================================================
# App
# =============================================================================

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("LibreSDR Passive Radar -- Bring-up, Diagnostics & Live Demo")
        self.geometry("1250x850")

        self.cfg = SharedConfig()
        self.hw_busy = HwBusy()

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        nb.add(GuideTab(nb), text="Guide")
        nb.add(ConfigTab(nb, self), text="Configure")
        nb.add(DiagnosticsTab(nb, self), text="Diagnostics")
        self.live_tab = LiveRadarTab(nb, self)
        nb.add(self.live_tab, text="Live Radar")

        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        self.live_tab.shutdown()
        self.destroy()


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
