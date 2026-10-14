#!/usr/bin/env python3
"""
radar_gui.py -- all-in-one GUI for LibreSDR / B210 Kintex-7 (AD9361 2x2)
passive coherent radar bring-up, diagnostics, and a live demo view.

Run:
    python3 radar_gui.py

Tabs: Guide | Calibration | Configure | Diagnostics | Live Radar

This reuses the verified hardware layer from bring_up.py (dylib bootstrap,
open_sdr, configure_rx, capture_samples, constants) so the GUI and the CLI
tool share one source of truth for how the board is talked to. Which board is
the URI's business: `ip:` = LibreSDR, `uhd:` = B210 (the Configure tab's
board selector sets it); nothing in this file depends on which. Everything
in THIS file that's new is: the Tkinter/matplotlib UI, and the live-radar
signal processing (Doppler waterfall + a first-pass cross-ambiguity
range-Doppler map) needed to show a drone flyby to an audience.

============================== HONESTY NOTE ==============================
The Range-Doppler ("CAF") view is NOT a calibrated range/velocity instrument.
It now runs the same validated chain as the CLI (pcr_dsp.py): clutter
cancellation, self-ambiguity masking, the LTE subframe notch, Doppler-edge
exclusion and track-before-detect. That removes the artifact classes which
cost the 2026-09-19 session most of its time, but it does not lift the
physical limit found that day -- with inter-channel coherence at 0.2-0.6,
cancellation reaches only a few dB and a weak moving target stays buried.
Read the live coherence meter first; it tells you whether this tab can work
at all right now.
============================================================================

Changes after the 2026-09-19/20 field session:
  * Channel roles are explicit. This file used to pass (chan0, chan1) to the
    CAF as (reference, surveillance). On this rig chan0 is the SURVEILLANCE
    antenna, so the arguments were reversed -- which moves a real echo to
    NEGATIVE delay, while the code only ever looked at the first
    max_delay_samples of the positive axis. The live Range-Doppler view could
    not have shown a target no matter what flew past it.
  * The DSP moved to pcr_dsp.py, shared with bring_up.py and self-tested.
  * A live coherence meter (field report rec 2) sits on the Live Radar tab.
"""

import os
import sys
import json
import time
import queue
import threading
import traceback
import datetime
import shutil
import collections
import dataclasses

import numpy as np
from scipy import signal

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog

# NOTE: we deliberately never call matplotlib.use()/pyplot here. bring_up.py
# (imported below) sets the Agg backend as a side effect of its own import,
# which is irrelevant to us: we embed matplotlib in Tkinter via the
# Figure + FigureCanvasTkAgg classes directly, bypassing pyplot's global
# figure/backend machinery entirely. That's also just the recommended way
# to embed matplotlib in a GUI app.
import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import bring_up as bu  # reuse the verified dylib bootstrap + hardware layer
import pcr_dsp as dsp  # the validated, self-tested processing chain
import live_session    # what the Live tab records, and replaying it
import gui_supervisor  # relaunches a live session the process died under
import webcam          # films the scene on the radar's clock: ground truth


# =============================================================================
# Shared config -- single source of truth for hardware settings, edited on
# the Configure tab, read by every other tab.
# =============================================================================

class SharedConfig:
    def __init__(self):
        self.uri = "ip:192.168.3.1"
        self.sample_rate = 10e6
        self.rf_bandwidth = 10e6
        # Known-good 2026-09-19 site values, and the confirmed channel roles.
        # Site-specific: a new location needs a fresh sweep.
        self.lo = bu.DEFAULT_LO_HZ
        self.gain0 = bu.DEFAULT_GAIN0_DB
        self.gain1 = bu.DEFAULT_GAIN1_DB
        self.buffer_size = 2 ** 17
        self.outdir = "./captures"
        self.roles = dsp.DEFAULT_ROLES
        self.last_applied = None  # dict from configure_rx's readback, once tested
        self.load_session()

    def load_session(self):
        """Pick up whatever sweep/gains last settled on, same as the CLI does."""
        session = bu.load_session(self.outdir)
        for key in ("lo", "gain0", "gain1", "sample_rate", "rf_bandwidth"):
            if key in session:
                setattr(self, key, float(session[key]))
        if session.get("uri"):
            self.uri = str(session["uri"])
        if "channel_roles" in session:
            self.roles = dsp.ChannelRoles.from_dict(session["channel_roles"])
        return session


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
        except Exception as exc:  # noqa: BLE001
            # `exc` MUST be bound as a default argument. Python 3 deletes the
            # except-clause name when the block exits, and this lambda runs
            # later, on the Tk main thread -- so capturing it by closure gave
            # "NameError: cannot access free variable 'e'" instead of the real
            # error. Every hardware failure in this GUI reported that NameError
            # rather than the diagnostic it was trying to show.
            root.after(0, lambda exc=exc: (hw_busy.release(), on_error(exc)))
            return
        root.after(0, lambda result=result: (hw_busy.release(), on_success(result)))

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


# The cross-ambiguity function, clutter cancellation, masking and
# track-before-detect all live in pcr_dsp.py now, shared with bring_up.py.
# They used to be defined here, which meant the GUI and the CLI could disagree
# about what a "detection" is -- and in practice they did, because this file
# called the CAF with the reference and surveillance channels the wrong way
# round while the offline analysis did not.
#
# The self-test still runs at import, but it is now the whole suite rather
# than one CAF check: a failure here means do not trust the Range-Doppler tab.
dsp.run_self_tests(verbose=False)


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

THE SHORT VERSION
  Open the CALIBRATION tab and click "Start guided calibration". It does
  everything below for you, stops whenever an antenna or a cable needs
  moving, and applies the results at the end. The rest of this guide
  explains what it's doing, and how to do it by hand if you'd rather.

RUN ORDER (don't skip steps, especially before a demo)
  0. `python3 bring_up.py doctor` in a terminal -- interpreter, driver,
     board, disk and saved session, all checked in one pass.
  0b. CALIBRATION -- the guided version of steps 1 and 2 below.
  1. Configure   -- set sample rate / gains / LO, apply, confirm readback.
                    Defaults come from captures/session.json if sweep and
                    gains have already run, so this is usually just "Apply".
  2. Diagnostics -- Sweep, Gains, Mapping, Coherence, IN THAT ORDER.
                    Coherence is the go/no-go gate, and it has TWO parts:
                    phase coherence (does the receiver share a clock -- it
                    always will) and inter-channel coherence (can clutter
                    cancellation do anything -- often it cannot). A phase
                    PASS with a coherence NO-GO is shown as such, because
                    reading that combination as a clean pass is what made
                    the 2026-09-19 moving-target trials look worth running.
  3. Live Radar   -- watch the coherence meter FIRST. If it is red, fix the
                    reference antenna pointing before anything else; that
                    is the highest-leverage change available. Then the
                    Waterfall tab for signal presence, then Range-Doppler.

THE CHANNEL MAPPING, WHICH IS NOT WHAT YOU MIGHT ASSUME
  On this rig chan0 = RX1 = SURVEILLANCE and chan1 = RX2 = REFERENCE,
  confirmed by an antenna-disconnect test. That is the reverse of the
  naming convention this tool originally used in its labels, and the
  reversal was not cosmetic: passing the channels to the cross-ambiguity
  function the wrong way round moves a real echo to NEGATIVE delay, which
  is outside the window anything searches. Roles are now explicit
  everywhere, shown on the Configure tab, and written into every capture
  sidecar. Re-run Diagnostics -> Mapping with the "disconnected" setting if
  you ever recable.

TAB-BY-TAB
----------
CALIBRATION  <-- start here on arriving at a site
  Runs the whole bring-up and stops only for things you have to do
  physically. Every measurement is automatic; the gain tuning iterates to
  the right answer instead of making you read a recommendation and retype
  it. It will ask you to:

    1.  confirm both antennas are connected and aimed at the tower
    2.  DISCONNECT the reference antenna  (this is how it learns which SMA
        port is which logical channel -- genuinely not guessable, and
        everything downstream depends on it)
    3.  RECONNECT it  (verified: a partial reconnect reads as "weak
        signal", not as an error, so it checks the level came back)
    4.  aim BOTH antennas at the tower, for the hardware coherence check
    5.  turn the SURVEILLANCE antenna toward what you want to watch
    6.  aim the REFERENCE antenna against a live coherence reading

  Each stop shows what to do and waits for a DONE button. Where a step can
  fail usefully -- no carrier found, gain won't settle, the disconnect was
  ambiguous, hardware coherence failed -- you get RETRY / CONTINUE ANYWAY /
  ABORT with an explanation of what the failure means.

  At the end it writes LO, both gains, the measured channel roles and the
  coherence results to captures/session.json, updates the other tabs, and
  the CLI picks the same file up. Nothing is saved until that last step, so
  aborting partway leaves your previous settings alone.

  Step 6 is the one worth lingering on. Coherence is what decides whether
  any moving-target work can succeed, and antenna pointing is the only
  thing that moves it much.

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

LIVE RADAR -> Coherence meter (the strip above the plots)
  READ THIS FIRST, before either plot. It shows inter-channel coherence:
  how much of what the surveillance antenna hears is explainable from what
  the reference antenna hears. The 2026-09-19 session established that
  clutter cancellation tracks this number directly:

      coherence 0.20-0.35  ->  1.6-1.9 dB cancellation   (nothing works)
      coherence 0.63       ->  5.6-5.9 dB                (static target only)
      coherence 0.87       ->  6.7 dB                    (best measured)
      perfectly coherent   ->  32 dB                     (synthetic ceiling)

  Below 0.5 the meter turns red and a moving-target search is not worth
  running -- that is not pessimism, it is what that session measured. The
  meter exists so you can aim the reference antenna and watch the number
  respond, which is the single highest-leverage thing you can do in the
  field. `python3 bring_up.py monitor` is the same readout in the terminal.

  If the meter notes a "ridge ... = illuminator", a stronger correlation
  peak sits at a delay too large to be a direct path. That is the
  transmitter's own waveform, not coherence, and it is ignored.

LIVE RADAR -> Range-Doppler
  Cross-ambiguity function between the REFERENCE and SURVEILLANCE channels
  (which logical channel is which comes from the confirmed mapping, shown
  on the Configure tab -- on this rig chan0 is surveillance). A moving
  reflector appears as a blob away from zero-Doppler/zero-delay.

  What now runs before anything is scored:
    - direct-signal / zero-delay band excluded (any Doppler);
    - zero-Doppler band excluded (any delay) -- static clutter;
    - LTE 1 kHz subframe harmonics notched. A persistent symmetric pair at
      +/-2000 Hz survived both cancellation and 40-frame integration on
      2026-09-19; it was frame timing, not a target;
    - Doppler search-window edges excluded. A wide search used to pin its
      peak to the exact boundary and flip-flop between +4000 and -4000 Hz
      between consecutive seconds, which no aircraft can do;
    - self-ambiguity masking. The reference channel is correlated against
      ITSELF once per session; delay bins where the illuminator correlates
      with its own waveform are removed. On 2026-09-19 that would have
      killed the 15-18 and 222-sample bins -- chased across two separate
      trials -- before any cross-channel processing ran;
    - clutter cancellation (ECA-B or CLEAN, selectable above the plot).

  Axes: x = bistatic range (excess path), y = Doppler, right-hand axis =
  bistatic closing rate in km/h. That conversion is EXACT (dR/dt =
  -lambda * f_d) -- it is the rate the excess path changes, not the car's
  speed, which is at least half of it. Positive Doppler = closing.
  Grey = masked bins, white ring = frame peak, cyan = Kalman track.

  TARGET is decided by TRACK-BEFORE-DETECT, not by one frame. A peak must
  persist across frames AND move smoothly -- or, for a car too slow to
  cross a 30 m bin within the window, hold a steady Doppler that is
  KINEMATICALLY consistent with not having moved bins yet. A peak that
  stays in one bin long after its own Doppler says it should have left is
  rejected as fixed structure. The reason line under the indicator says
  why it is or is not flagging.

  PEAK SNR is measured against each range bin's own Doppler background
  (per-range CFAR floor, threshold 14.5 dB). This site's local clutter fills
  0-600 m about 10 dB above the rest; against one floor for the whole map it
  won the peak search in every empty-sky frame. Untick "Per-range floor" on
  the right to compare against the old behaviour.

  The cyan KALMAN track (and the Track tab) is an ESTIMATE through the
  frame peaks, not a detector. It integrates the fine Doppler into the
  coarse 30 m range, so its range is far better than one bin -- but fed
  noise it will still draw a tentative track through it.

  STILL TRUE, and no amount of processing fixes it:
    - The delay/range axis is UNCALIBRATED excess path length (c * delay),
      not true target range. No known-position reference target has been
      used to calibrate out cable and system delays yet.
    - If coherence is low, cancellation is weak and a genuinely weak moving
      target stays buried no matter what this tab draws. The honest read of
      a clear screen at coherence 0.3 is "this could not have worked",
      not "nothing was there".
    - The Waterfall tab remains the most trustworthy live view. Lead with
      it when showing this to anyone.

FIELD-TEST QUICK REFERENCE
  - Board: ip:192.168.3.1 over Ethernet, Mac side static 192.168.3.10/24.
  - Throughput ceiling: 10 MSPS across both channels -- this GUI, like the
    CLI, won't let you configure above that.
  - Run `python3 bring_up.py doctor` before leaving, and again on arrival:
    it checks interpreter, driver, board, disk and saved session in one go.
  - Settings found by sweep/gains are saved to captures/session.json and
    picked up automatically here and by the CLI -- no retyping.
  - exFAT capture drive: /Volumes/linux-gnu, 4 GB max file size -- handled
    by the CLI's `capture` mode, which streams to disk (so an interrupted
    capture keeps what it got). Live Radar records every session to
    captures/live_*/ (raw IQ frames, per-frame log, your marks); its Burst
    button takes contiguous captures. See README "Field day with the Live
    Radar tab" for the run order and how to replay it all at home.
  - Keep continuous captures to ~40 s. Two 120 s attempts failed on
    2026-09-19; every capture at or under 40 s completed.
  - If "import adi" ever fails outside this GUI: see bring_up.py's own
    startup diagnostic, or README.md in this folder. Note that `analyze`
    and `selftest` need no radio and no conda env.
"""


class GuideTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        txt = scrolledtext.ScrolledText(self, wrap="word", font=("Menlo", 12),
                                         padx=12, pady=12)
        txt.pack(fill="both", expand=True)
        # The short field guide comes first -- it is what you want in the
        # field -- followed by the full reference below it. Single-sourced
        # from FIELD_GUIDE.md so the file and the tab cannot drift apart.
        guide_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FIELD_GUIDE.md")
        body = GUIDE_TEXT
        if os.path.isfile(guide_path):
            with open(guide_path) as f:
                body = f.read() + "\n\n" + "=" * 78 + "\nFULL REFERENCE\n" + "=" * 78 + "\n\n" + GUIDE_TEXT
        txt.insert("1.0", body)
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

        self.row_labels = {}

        def row(r, key, label, default, width=18):
            lab = ttk.Label(form, text=label)
            lab.grid(row=r, column=0, sticky="w", pady=3)
            v = tk.StringVar(value=str(default))
            ttk.Entry(form, textvariable=v, width=width).grid(row=r, column=1, sticky="w", pady=3)
            self.vars[key] = v
            self.row_labels[key] = lab

        # Board selector: picks the URI, which picks the backend. The URI
        # stays editable (a specific serial=, another IP, an fpga= path).
        ttk.Label(form, text="Board:").grid(row=0, column=0, sticky="w", pady=3)
        self.board_var = tk.StringVar(value=self._board_for(cfg.uri))
        board_box = ttk.Combobox(form, textvariable=self.board_var, state="readonly", width=30,
                                 values=list(bu.BOARDS) + ["Custom URI"])
        board_box.grid(row=0, column=1, sticky="w", pady=3)
        board_box.bind("<<ComboboxSelected>>", self._on_board)
        row(1, "uri", "Radio URI:", cfg.uri, width=36)
        row(2, "sample_rate", "Sample rate (Hz):", cfg.sample_rate)
        row(3, "rf_bandwidth", "RF bandwidth (Hz):", cfg.rf_bandwidth)
        row(4, "lo", "LO (Hz):", cfg.lo)
        row(5, "gain0", f"chan0 gain, {cfg.roles.label(0)} (dB):", cfg.gain0)
        row(6, "gain1", f"chan1 gain, {cfg.roles.label(1)} (dB):", cfg.gain1)
        row(7, "buffer_size", "Buffer size (power of 2):", cfg.buffer_size)

        ttk.Label(form, text="All frequency fields are Hz -- e.g. 1827.959 MHz = 1827.959e6",
                  foreground="#555").grid(row=8, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(form, text="Gains and channel roles do not transfer between boards: after "
                             "switching, run the Calibration wizard.",
                  foreground="#555").grid(row=9, column=0, columnspan=2, sticky="w")

        btn = ttk.Button(self, text="Apply && Test Connection", command=self.on_apply)
        btn.pack(pady=8)
        self.btn = btn

        self.status_var = tk.StringVar(value="Not connected yet.")
        self.status_label = ttk.Label(self, textvariable=self.status_var, font=("Menlo", 13, "bold"))
        self.status_label.pack(pady=(0, 6))

        self.log = scrolledtext.ScrolledText(self, height=16, font=("Menlo", 11))
        self.log.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.log.configure(state="disabled")

    @staticmethod
    def _board_for(uri):
        for name, preset in bu.BOARDS.items():
            if bu.board_backend(uri) == bu.board_backend(preset):
                return name
        return "Custom URI"

    def _on_board(self, _event=None):
        preset = bu.BOARDS.get(self.board_var.get())
        if preset and bu.board_backend(self.vars["uri"].get()) != bu.board_backend(preset):
            self.vars["uri"].set(preset)

    def relabel_gain_rows(self):
        """Re-label the gain rows after calibration establishes the roles."""
        roles = self.app.cfg.roles
        for chan, key in ((0, "gain0"), (1, "gain1")):
            lab = self.row_labels.get(key)
            if lab is not None:
                lab.configure(text=f"chan{chan} gain, {roles.label(chan)} (dB):")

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
            try:
                applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, cfg.lo,
                                          cfg.gain0, cfg.gain1, roles=cfg.roles)
            finally:
                bu.close_sdr(sdr)
            return applied

        def on_success(applied):
            self.btn.configure(state="normal")
            self.app.cfg.last_applied = applied
            self.status_var.set("Connected -- configuration applied and verified.")
            self.status_label.configure(foreground="#0a7a2f")
            lines = [f"{k:28s} = {v}" for k, v in applied.items()]
            # The board goes into session.json, so the CLI follows it.
            session = bu.load_session(cfg.outdir)
            backend = bu.board_backend(cfg.uri)
            if (any(k in session for k in ("gain0", "gain1", "channel_roles"))
                    and bu.session_board(session) != backend):
                lines += ["", f"NOTE: the saved gains and channel roles were measured on the "
                              f"{bu.board_name(bu.session_board(session))}. Run the Calibration "
                              f"wizard for the {bu.board_name(backend)} before trusting results."]
            bu.save_session(cfg.outdir, {"uri": cfg.uri})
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
        # Kept as an attribute so compute()'s returned colour can actually be
        # applied -- it was being unpacked and dropped, so a FAIL looked
        # exactly like a PASS at a glance.
        self.status_label = tk.Label(run_row, textvariable=self.status_var,
                                      font=("Menlo", 12, "bold"))
        self.status_label.pack(side="left", padx=12)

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
            self.status_label.configure(fg=color or "black")
            self._write_log(log_text)
            self.canvas.draw_idle()

        def on_error(e):
            self.run_btn.configure(state="normal")
            self.status_var.set("FAILED")
            self.status_label.configure(fg="#b00020")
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
        with bu.opened_sdr(cfg.uri, cfg.buffer_size) as sdr:
            applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, p["lo_start"],
                                      cfg.gain0, cfg.gain1, roles=cfg.roles)
            fs = applied["sample_rate_hz"]
            # Shared with the CLI and the calibration wizard -- see bu.sweep_band.
            freqs, powers, candidates, noise_floor = bu.sweep_band(
                sdr, fs, p["lo_start"], p["lo_stop"], p["step"], p["n_samples"],
                threshold_db=p["threshold_db"], min_width_mhz=p["min_width_mhz"],
                channel=p["channel"],
            )
        thresh = noise_floor + p["threshold_db"]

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

        lines = [f"band median: {noise_floor:.1f} dBFS (detection reference)",
                 f"noise floor: {bu.spectrum_noise_floor(powers):.1f} dBFS (5th percentile)",
                 f"threshold:   {thresh:.1f} dBFS", "", "candidates:"]
        for c, w, pw in candidates:
            lines.append(f"  {c/1e6:9.3f} MHz  {w/1e6:5.1f} MHz wide  {pw:6.1f} dBFS  "
                         f"{bu.lte_band_name(c)}")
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
        self.param_row(p, 0, "lo", "LO (Hz):", self.app.cfg.lo)

    def read_params(self):
        return dict(lo=parse_hz(self.param_vars["lo"].get(), "lo"))

    def compute(self, cfg, p):
        with bu.opened_sdr(cfg.uri, cfg.buffer_size) as sdr:
            applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, p["lo"],
                                      cfg.gain0, cfg.gain1, roles=cfg.roles)
            # Worst case over a few seconds, not one 13 ms buffer (see
            # bu.level_survey: the 2026-09-30 tower swung 10-18 dB).
            levels, (ch0, ch1) = bu.level_survey(sdr, cfg.buffer_size)
        roles = cfg.roles
        r0, r1 = (dict(lv, peak=lv["peak_counts"], rms=lv["rms_counts"], headroom_db=-lv["peak_dbfs"],
                       recommended_gain_db=bu.recommend_gain(applied[key], lv))
                  for lv, key in zip(levels, ("rx_hardwaregain_chan0_db", "rx_hardwaregain_chan1_db")))

        self.fig.clear()
        axes = self.fig.subplots(1, 2, sharey=True)
        for ax, chan, name in zip(axes, (ch0, ch1), (f"chan0 ({roles.label(0)})", f"chan1 ({roles.label(1)})")):
            ax.hist(chan.real, bins=100, alpha=0.6, label="I")
            ax.hist(chan.imag, bins=100, alpha=0.6, label="Q")
            ax.axvline(bu.FULL_SCALE, color="red", ls="--", lw=0.8)
            ax.axvline(-bu.FULL_SCALE, color="red", ls="--", lw=0.8)
            ax.set_title(name)
            ax.legend(fontsize=8)
        self.fig.tight_layout()

        lines = []
        for name, r in ((f"chan0 ({roles.label(0)})", r0), (f"chan1 ({roles.label(1)})", r1)):
            lines.append(f"{name}:")
            lines.append(f"  peak      {r['peak']:.0f} cts ({r['peak_dbfs']:+.1f} dBFS), worst of "
                         f"{r['captures']} over {r['span_s']:.1f} s")
            lines.append(f"  rms       {r['rms']:.1f} cts; swing {r['swing_db']:.1f} dB "
                         f"({r['rms_dbfs_min']:+.1f}..{r['rms_dbfs_max']:+.1f} dBFS)")
            lines.append(f"  clip%     {r['clip_pct']:.3f}%")
            lines.append(f"  headroom  {r['headroom_db']:.1f} dB")
            lines.append(f"  recommend {r['recommended_gain_db']:.1f} dB")
            lines.append("")

        outdir = bu.make_run_dir(self.app.cfg.outdir, "gains")
        self.fig.savefig(os.path.join(outdir, "gains_histogram.png"), dpi=150)
        with open(os.path.join(outdir, "gains_results.json"), "w") as f:
            json.dump({"config": applied, "chan0": r0, "chan1": r1}, f, indent=2)

        # Clipping is not cosmetic: it is a hard nonlinearity that fabricates
        # correlation between the channels, which is the exact quantity every
        # downstream check measures. On 2026-09-19 chan1 clipped 15.7% of
        # samples at the default gain before anyone read the histogram.
        clipping = [n for n, r in ((f"chan0 ({roles.label(0)})", r0),
                                   (f"chan1 ({roles.label(1)})", r1)) if r["clip_pct"] > 0]
        if clipping:
            lines.insert(0, f"*** CLIPPING on {', '.join(clipping)} -- fix before anything else.")
            lines.insert(1, f"    try --gain0 {r0['recommended_gain_db']:.1f} "
                            f"--gain1 {r1['recommended_gain_db']:.1f}")
            lines.insert(2, "")
            status = f"CLIPPING: {', '.join(clipping)}"
            colour = "#b00020"
        else:
            status = f"chan0 {r0['peak_dbfs']:+.1f} dBFS, chan1 {r1['peak_dbfs']:+.1f} dBFS"
            in_window = all(bu.in_gain_window(r) for r in (r0, r1))
            colour = "#0a7a2f" if in_window else "#a86414"
        return "\n".join(lines), status, colour


class MappingPanel(DiagPanelBase):
    MODE_NAME = "mapping"

    def __init__(self, parent, app):
        self.history = []
        super().__init__(parent, app)
        self._load_history()

    def build_params(self, p):
        self.param_row(p, 0, "lo", "LO (Hz):", self.app.cfg.lo, width=16)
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
        with bu.opened_sdr(cfg.uri, cfg.buffer_size) as sdr:
            applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, p["lo"],
                                      cfg.gain0, cfg.gain1, roles=cfg.roles)
            ch0, ch1 = bu.capture_samples(sdr, cfg.buffer_size)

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
        self.param_row(p, 0, "lo", "LO (Hz):", self.app.cfg.lo)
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
        with bu.opened_sdr(cfg.uri, cfg.buffer_size) as sdr:
            applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, p["lo"],
                                      cfg.gain0, cfg.gain1, roles=cfg.roles)
            fs = applied["sample_rate_hz"]
            n_samples = int(round(p["duration"] * fs))
            ch0, ch1 = bu.capture_samples(sdr, n_samples)

        n_xc = min(200000, len(ch0))
        a, b = ch0[:n_xc], ch1[:n_xc]
        xc = signal.correlate(a, b, mode="full", method="fft")
        lags = signal.correlation_lags(len(a), len(b), mode="full")
        norm = np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
        xc_norm = np.abs(xc) / norm
        peak_idx = int(np.argmax(xc_norm))
        peak_lag = int(lags[peak_idx])
        peak_mag = float(xc_norm[peak_idx])

        # Shared with the CLI gate and the wizard: robust drift + scatter,
        # no unwrapping (see pcr_dsp.phase_stability for why).
        try:
            ps = dsp.phase_stability(ch0, ch1, fs, p["block_size"])
        except ValueError as e:
            raise bu.BringUpError(f"Phase check impossible: {e} -- increase duration, decrease "
                                  "block size, or check Gains (SNR too low).")
        drift_deg_s = ps.drift_deg_s
        residual_std_deg = ps.residual_deg
        mean_offset_deg = ps.mean_offset_deg
        verdict, drift_ok, wander_ok = ps.verdict(p["drift_threshold"], p["std_threshold"])

        self.fig.clear()
        ax = self.fig.add_subplot(111)
        c = ps.confident
        ax.plot(ps.t_s[c], ps.residual_all_deg[c], ".", ms=2, alpha=0.5, color="tab:blue",
                label="confident blocks, about the drift line")
        ax.axhline(0, color="r", lw=1.5,
                   label=f"drift {drift_deg_s:+.3f} deg/s, robust scatter {residual_std_deg:.2f} deg "
                         f"(std {ps.residual_std_deg:.2f})")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("phase (deg)")
        ax.set_title("PASS" if verdict else "FAIL")
        ax.legend(fontsize=8)
        self.fig.tight_layout()

        # The OTHER gate. Phase coherence says the two RX chains share a clock,
        # which they always will on one AD9361 -- it passed all day on
        # 2026-09-19 while every moving-target trial came back empty. What
        # decides whether cancellation can work is inter-channel coherence at
        # the direct-path lag. Both are reported, and a phase PASS with a
        # coherence NO-GO is called out rather than shown as a clean pass.
        ref, surv = cfg.roles.split(ch0, ch1)
        coh = dsp.coherence(ref, surv, fs=fs)
        go, headline, detail = dsp.coherence_verdict(coh.value)

        lines = [
            f"xcorr peak lag:   {peak_lag} samples",
            f"xcorr peak |r|:   {peak_mag:.4f}",
            f"phase drift:      {drift_deg_s:+.4f} deg/s (threshold {p['drift_threshold']:.2f})",
            f"phase residual:   {residual_std_deg:.3f} deg robust  (threshold {p['std_threshold']:.2f}; "
            f"plain std {ps.residual_std_deg:.2f})",
            f"mean offset:      {mean_offset_deg:+.2f} deg (fixed, calibrates out)",
            "",
            f"inter-channel coherence: {coh.value:.3f} at lag {coh.lag:+d}",
            f"expected cancellation:   ~{dsp.expected_cancellation_db(coh.value):.1f} dB",
            f"coherence verdict:       {headline}",
            "",
        ]
        if coh.inflated_by_self_structure:
            lines.append(f"note: stronger ridge {coh.outside_value:.3f} at lag {coh.outside_lag:+d} "
                         "-- illuminator self-structure, not coherence")
            lines.append("")
        if verdict and not go:
            lines.append("VERDICT: HARDWARE PASS, but NO-GO for a moving-target search.")
            lines.append("  The receiver is coherent; the two antennas are not correlated")
            lines.append("  enough for cancellation to open a margin. Re-aim the reference")
            lines.append("  antenna and watch the meter on the Live Radar tab.")
        elif verdict:
            lines.append("VERDICT: PASS -- channels are phase-coherent, coherence is workable.")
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
                "config": applied, "channel_roles": cfg.roles.to_dict(),
                "xcorr_peak_lag_samples": peak_lag, "xcorr_peak_magnitude": peak_mag,
                "drift_deg_per_s": drift_deg_s, "residual_std_deg": residual_std_deg,
                "residual_plain_std_deg": ps.residual_std_deg,
                "phase_estimator": "pcr_dsp.phase_stability (robust, 2026-10)",
                "inter_channel_coherence": coh.value, "coherence_verdict": headline,
                "coherence_go": bool(go),
                "verdict": "PASS" if verdict else "FAIL",
            }, f, indent=2)

        if not verdict:
            status, colour = "FAIL", "#b00020"
        elif not go:
            status, colour = f"PASS / {headline}", "#a86414"
        else:
            status, colour = "PASS", "#0a7a2f"
        return "\n".join(lines), status, colour


# =============================================================================
# Calibration tab -- guided, mostly-automatic bring-up
# =============================================================================
#
# The run order in the README is correct and nobody wants to follow it from a
# phone screen in a field. This runs it: every measurement is automatic, and
# the wizard stops only where something physical has to happen -- point the
# antennas, pull a cable, turn the surveillance antenna away -- shows what to
# do, and waits for a button. At the end it applies what it found.
#
# Written as a background thread running the sequence as ordinary linear code,
# with ask() blocking on a threading.Event until the UI reports a click. The
# alternative -- a callback state machine -- would scatter the procedure across
# a dozen handlers, and the whole value here is that the procedure reads top to
# bottom in the order you actually perform it.
# =============================================================================

CALIBRATION_STEPS = [
    ("connect",   "Connect to the board"),
    ("sweep",     "Find the strongest illuminator"),
    ("gains",     "Auto-tune per-channel gain"),
    ("mapping",   "Identify which channel is which antenna"),
    ("phase",     "Hardware coherence (calibration geometry)"),
    ("operate",   "Operating geometry + reference aiming"),
    ("selfamb",   "Characterise the illuminator"),
    ("apply",     "Apply and save settings"),
]

# AD9361 manual RX gain range. Clamped so an auto-tune iteration can't drive
# the hardware to a value the driver rejects mid-calibration.
GAIN_MIN_DB, GAIN_MAX_DB = 0.0, 70.0


class CalibrationAborted(Exception):
    """Raised inside the worker when the user aborts; unwinds the sequence."""


class CalibrationWorker(threading.Thread):
    def __init__(self, cfg, ui_q, stop_event):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.ui_q = ui_q
        self.stop_event = stop_event
        self._answered = threading.Event()
        self._choice = None
        self.sdr = None
        self.results = {}

    # ---- messaging -------------------------------------------------------
    def _emit(self, kind, **payload):
        self.ui_q.put((kind, payload))

    def log(self, text):
        self._emit("log", text=text)

    def step(self, key, status, detail=""):
        self._emit("step", key=key, status=status, detail=detail)

    def live(self, text):
        self._emit("live", text=text)

    def ask(self, text, buttons=("DONE",), title="Do this, then click:"):
        """Block until the user clicks one of `buttons`. Returns the label."""
        self._choice = None
        self._answered.clear()
        self._emit("prompt", text=text, buttons=list(buttons), title=title)
        while not self._answered.wait(0.1):
            if self.stop_event.is_set():
                raise CalibrationAborted()
        self._emit("prompt_clear")
        if self._choice == "ABORT":
            raise CalibrationAborted()
        return self._choice

    def answer(self, choice):
        """Called from the UI thread when a prompt button is clicked."""
        self._choice = choice
        self._answered.set()

    def arm(self, text, buttons, title="When you're happy, click:"):
        """Non-blocking prompt, for steps that keep measuring while it's up."""
        self._choice = None
        self._answered.clear()
        self._emit("prompt", text=text, buttons=list(buttons), title=title)

    def armed_answer(self):
        if not self._answered.is_set():
            return None
        self._emit("prompt_clear")
        if self._choice == "ABORT":
            raise CalibrationAborted()
        return self._choice

    def _check_abort(self):
        if self.stop_event.is_set():
            raise CalibrationAborted()

    # ---- hardware helpers ------------------------------------------------
    def _set_gains(self, g0, g1):
        g0 = float(np.clip(g0, GAIN_MIN_DB, GAIN_MAX_DB))
        g1 = float(np.clip(g1, GAIN_MIN_DB, GAIN_MAX_DB))
        self.sdr.rx_hardwaregain_chan0 = g0
        self.sdr.rx_hardwaregain_chan1 = g1
        return self.sdr.rx_hardwaregain_chan0, self.sdr.rx_hardwaregain_chan1

    def _rms_dbfs(self, n=None):
        ch0, ch1 = bu.capture_samples(self.sdr, n or self.cfg.buffer_size)
        r0 = float(np.sqrt(np.mean(np.abs(ch0) ** 2)))
        r1 = float(np.sqrt(np.mean(np.abs(ch1) ** 2)))
        return (20 * np.log10(max(r0, 1e-9) / bu.FULL_SCALE),
                20 * np.log10(max(r1, 1e-9) / bu.FULL_SCALE))

    # ---- the sequence ----------------------------------------------------
    def run(self):
        try:
            self._sequence()
            self._emit("done", results=self.results)
        except CalibrationAborted:
            self.log("\nCalibration aborted. Nothing was saved.")
            self._emit("aborted")
        except Exception as e:  # noqa: BLE001 -- surface anything as a clean failure
            self.log(f"\nFAILED: {type(e).__name__}: {e}")
            self._emit("failed", error=str(e))
        finally:
            if self.sdr is not None:
                bu.close_sdr(self.sdr)      # UHD: frees the USB device for the next tab
            self.sdr = None
            self._emit("finished")

    def _sequence(self):
        self._step_connect()
        fs = self.results["sample_rate_hz"]
        self._step_sweep(fs)
        self._step_gains()
        self._step_mapping()
        roles = self.results["roles"]
        self._step_phase(fs, roles)
        self._step_operating(fs, roles)
        self._step_selfamb(fs, roles)
        self._step_apply()

    # -- 1. connect ---------------------------------------------------------
    def _step_connect(self):
        self.step("connect", "running")
        self.ask(
            "Before we begin, check all of this:\n\n"
            "   1.  Board powered on and cabled to the laptop (Ethernet for\n"
            "        the LibreSDR, USB 3 for the B210).\n"
            "   2.  BOTH antennas connected, and finger-tight.\n"
            "        A loose SMA reads as 'weak signal', not as an error,\n"
            "        and will waste your time two steps from now.\n"
            "   3.  BOTH antennas pointed at the illuminator (the cell tower).\n\n"
            "The first few steps need both antennas seeing the tower. You'll be\n"
            "asked to move them later.",
            buttons=("DONE", "ABORT"), title="Set up, then click:")
        self.log(f"Opening {self.cfg.uri} ...")
        self.sdr = bu.open_sdr(self.cfg.uri, self.cfg.buffer_size)
        applied = bu.configure_rx(self.sdr, self.cfg.sample_rate, self.cfg.rf_bandwidth,
                                  self.cfg.lo, self.cfg.gain0, self.cfg.gain1,
                                  roles=self.cfg.roles)
        self.results["sample_rate_hz"] = applied["sample_rate_hz"]
        self.results["rf_bandwidth_hz"] = applied["rf_bandwidth_hz"]
        al = applied.get("channel_alignment")
        if al:
            self.log(f"B210 channel alignment: {al['verdict']}"
                     + (" (one-sample slip corrected)" if al["verdict"] == "corrected" else "")
                     + (" -- could not be measured; keep both antennas on the tower"
                        if al["verdict"] == "unverified" else ""))
        self.log(f"Connected. {applied['sample_rate_hz']/1e6:.3f} MSPS, "
                 f"both channels in manual gain mode.")
        self.step("connect", "done", f"{applied['sample_rate_hz']/1e6:.2f} MSPS")

    # -- 2. sweep -----------------------------------------------------------
    def _step_sweep(self, fs):
        # Retries loop rather than recurse: a step the user can retry from a
        # prompt has no bound on how many times they'll click it, and recursing
        # once per attempt grows the stack for no reason.
        while True:
            self.step("sweep", "running")
            self.log("\nSweeping 1805-1880 MHz for LTE downlink carriers ...")

            def progress(i, n, lo_hz, peak_db, _median):
                self.live(f"sweeping  {i}/{n}   LO {lo_hz/1e6:7.1f} MHz   "
                          f"peak {peak_db:6.1f} dBFS")

            _f, _p, candidates, noise_floor = bu.sweep_band(
                self.sdr, fs, 1805e6, 1880e6, 5e6, 65536,
                progress=progress, should_stop=self.stop_event.is_set)
            self._check_abort()
            self.live("")
            if candidates:
                break

            self.step("sweep", "failed", "no carrier found")
            self.ask(
                "No carrier found above the noise floor anywhere in 1805-1880 MHz.\n\n"
                "Almost always this means an antenna isn't actually connected, or\n"
                "you're somewhere with no LTE coverage in band 3.\n\n"
                "Check the antenna connections and try the sweep again.",
                buttons=("RETRY", "ABORT"), title="Nothing found:")

        best = candidates[0]
        self.results["lo"] = best[0]
        self.log(f"Found {len(candidates)} candidate(s). Strongest: "
                 f"{best[0]/1e6:.3f} MHz, {best[1]/1e6:.1f} MHz wide, "
                 f"{best[2]-noise_floor:.1f} dB above the band median "
                 f"({bu.classify_carrier_width(best[1])}, {bu.lte_band_name(best[0])}).")
        for c, w, p in candidates[1:4]:
            self.log(f"    also: {c/1e6:9.3f} MHz  {w/1e6:4.1f} MHz  "
                     f"{p-noise_floor:.1f} dB above the band median")
        self.sdr.rx_lo = int(best[0])
        self.log(f"Tuned to {self.sdr.rx_lo/1e6:.3f} MHz.")
        self.step("sweep", "done", f"{best[0]/1e6:.3f} MHz")

    # -- 3. gains -----------------------------------------------------------
    def _step_gains(self):
        """Iterate to the -6..-3 dBFS window instead of making the user re-run.

        The manual loop is: run gains, read two recommendations, retype them,
        run again. That is the same arithmetic every time, so it is done here.
        """
        while True:
            self.step("gains", "running")
            self.log("\nAuto-tuning gain on both channels (worst-case peak over ~2 s in -6..-3 dBFS, "
                     "no clipping)...")
            g0, g1 = self.cfg.gain0, self.cfg.gain1
            settled = False

            for attempt in range(1, 9):
                self._check_abort()
                g0, g1 = self._set_gains(g0, g1)
                # Worst case over a few seconds: the illuminator's power swings
                # (10-18 dB at the 2026-09-30 site), and a gain tuned in a quiet
                # 13 ms moment clips at the loud ones. Shared with `gains`.
                (l0, l1), _ = bu.level_survey(self.sdr, self.cfg.buffer_size)
                self.live(f"attempt {attempt}:  chan0 {g0:5.1f} dB -> {l0['peak_dbfs']:+6.1f} dBFS "
                          f"({l0['clip_pct']:.2f}% clip)   chan1 {g1:5.1f} dB -> "
                          f"{l1['peak_dbfs']:+6.1f} dBFS ({l1['clip_pct']:.2f}% clip)   "
                          f"swing {max(l0['swing_db'], l1['swing_db']):.0f} dB")

                if bu.in_gain_window(l0) and bu.in_gain_window(l1):
                    settled = True
                    break
                g0, g1 = bu.recommend_gain(g0, l0), bu.recommend_gain(g1, l1)

            self.live("")
            g0, g1 = self._set_gains(g0, g1)
            self.results["gain0"], self.results["gain1"] = g0, g1
            (l0, l1), _ = bu.level_survey(self.sdr, self.cfg.buffer_size)
            s0 = (l0["peak_dbfs"], l0["clip_pct"])
            s1 = (l1["peak_dbfs"], l1["clip_pct"])
            self.log(f"chan0: {g0:.1f} dB -> worst peak {s0[0]:+.1f} dBFS, {s0[1]:.2f}% clipping")
            self.log(f"chan1: {g1:.1f} dB -> worst peak {s1[0]:+.1f} dBFS, {s1[1]:.2f}% clipping "
                     f"(illuminator swing {max(l0['swing_db'], l1['swing_db']):.1f} dB)")

            if settled:
                self.step("gains", "done", f"{g0:.1f} / {g1:.1f} dB")
                return
            at_rail = any(g in (GAIN_MIN_DB, GAIN_MAX_DB) for g in (g0, g1))
            self.step("gains", "warn", f"{g0:.1f} / {g1:.1f} dB, not settled")
            msg = ("Gain didn't settle into the -6..-3 dBFS window after 8 attempts.\n\n"
                   f"   chan0  {g0:5.1f} dB -> peak {s0[0]:+.1f} dBFS, {s0[1]:.2f}% clipping\n"
                   f"   chan1  {g1:5.1f} dB -> peak {s1[0]:+.1f} dBFS, {s1[1]:.2f}% clipping\n\n")
            if at_rail:
                msg += ("One channel is at the end of its gain range. If it's pinned low, the\n"
                        "signal is very strong -- consider an attenuator. If pinned high, that\n"
                        "antenna may not be connected.\n\n")
            msg += ("You can continue -- but if a channel is CLIPPING, don't. Clipping\n"
                    "fabricates correlation between the channels, which is the exact thing\n"
                    "every check after this one measures.")
            if self.ask(msg, buttons=("CONTINUE ANYWAY", "RETRY", "ABORT"),
                        title="Gain didn't settle:") == "RETRY":
                continue
            return

    # -- 4. mapping ---------------------------------------------------------
    def _step_mapping(self):
        """Measure which logical channel carries which antenna, and save it.

        This is the step whose manual version went wrong on this rig: the tool's
        labels said one thing, the cable said another, and nothing wrote the
        answer down. Here it is measured, concluded, and stored.
        """
        while True:
            self.step("mapping", "running")
            self.log("\nChannel mapping: measuring baseline with both antennas connected ...")
            base0, base1 = self._rms_dbfs()
            self.log(f"    baseline   chan0 {base0:+6.1f} dBFS   chan1 {base1:+6.1f} dBFS")

            self.ask(
                "Now DISCONNECT THE REFERENCE ANTENNA from the board.\n\n"
                "   *  The reference antenna is the one aimed at the tower.\n"
                "   *  Unscrew it at the board end. Leave the other one connected.\n"
                "   *  Don't move either antenna's aim while you do this.\n\n"
                "This tells the software which SMA port is which logical channel --\n"
                "a thing that is genuinely not guessable, and that everything\n"
                "downstream depends on getting right.",
                buttons=("DONE", "ABORT"), title="Unplug the reference antenna, then click:")

            off0, off1 = self._rms_dbfs()
            d0, d1 = off0 - base0, off1 - base1
            self.log(f"    unplugged  chan0 {off0:+6.1f} dBFS ({d0:+.1f})   "
                     f"chan1 {off1:+6.1f} dBFS ({d1:+.1f})")

            dropped = 0 if d0 < d1 else 1
            margin = abs(d0 - d1)
            if margin < 6.0:
                self.step("mapping", "failed", f"inconclusive ({margin:.1f} dB)")
                choice = self.ask(
                    f"Inconclusive: the two channels moved within {margin:.1f} dB of each other.\n\n"
                    f"   chan0 {d0:+.1f} dB      chan1 {d1:+.1f} dB\n\n"
                    "A real disconnect drops one channel by tens of dB (35 dB on this rig).\n"
                    "Most likely the antenna wasn't fully unscrewed, or it was already loose.\n\n"
                    "Reconnect it, check both are finger-tight, and retry.",
                    buttons=("RETRY", "ABORT"), title="Couldn't tell the channels apart:")
                if choice == "RETRY":
                    continue
                raise CalibrationAborted()

            roles = dsp.ChannelRoles(
                ref_chan=dropped, surv_chan=1 - dropped,
                source=f"guided calibration, {datetime.date.today().isoformat()}")
            self.results["roles"] = roles
            self.log(f"    -> chan{dropped} dropped {min(d0, d1):+.1f} dB: that is the REFERENCE.")
            self.log(f"    {roles.describe()}")
            if (roles.ref_chan, roles.surv_chan) != (self.cfg.roles.ref_chan, self.cfg.roles.surv_chan):
                self.log("    NOTE: this differs from the mapping currently configured. "
                         "The measurement wins -- it is the physical wiring.")

            self.ask(
                "RECONNECT the reference antenna now.\n\n"
                "Screw it back on finger-tight, and put it back on the same aim it had.\n\n"
                "I'll verify it's really back before continuing.",
                buttons=("DONE", "ABORT"), title="Plug it back in, then click:")

            back0, back1 = self._rms_dbfs()
            recovered = (back0 if dropped == 0 else back1) - (off0 if dropped == 0 else off1)
            if recovered < margin * 0.5:
                self.step("mapping", "warn", "reconnect not detected")
                self.ask(
                    f"chan{dropped} only came back up by {recovered:+.1f} dB -- I expected around "
                    f"{margin:.1f} dB.\n\n"
                    "The antenna may not be fully screwed on. That reads as 'weak signal'\n"
                    "rather than as an error, and it will quietly ruin every measurement\n"
                    "from here on.\n\n"
                    "Check it, then continue.",
                    buttons=("DONE", "ABORT"), title="Reconnection looks incomplete:")
            else:
                self.log(f"    reconnected: chan{dropped} recovered {recovered:+.1f} dB.")
            self.step("mapping", "done", roles.describe().split("(")[0].strip())
            return          # without this, success falls through and re-runs the step

    # -- 5. phase coherence, calibration geometry ---------------------------
    def _step_phase(self, fs, roles):
        while True:
            self.step("phase", "running")
            self.ask(
                "Point BOTH antennas at the tower, side by side.\n\n"
                "This is the 'calibration geometry' check -- with both antennas seeing\n"
                "the same thing, the two receive chains should agree almost perfectly.\n"
                "It tests the RECEIVER, not your antenna placement, so it wants the\n"
                "easiest possible geometry.\n\n"
                "If this fails, something is wrong with the hardware and nothing\n"
                "further is worth doing.",
                buttons=("DONE", "ABORT"), title="Aim both at the tower, then click:")

            self.log("\nCapturing 1.0 s for the phase-coherence check ...")
            ch0, ch1 = bu.capture_samples(self.sdr, int(fs))
            ref, surv = roles.split(ch0, ch1)

            try:
                ps = dsp.phase_stability(ch0, ch1, fs, 4096)
            except ValueError:
                self.step("phase", "failed", "SNR too low")
                raise RuntimeError(
                    "Too few blocks had a confident phase estimate -- SNR is too low on one "
                    "or both channels for this check to mean anything. Re-run calibration; "
                    "if it repeats, one antenna is probably not receiving.")
            drift, resid = ps.drift_deg_s, ps.residual_deg     # robust scatter, see pcr_dsp

            coh = dsp.coherence(ref, surv, fs=fs)
            self.results["calibration_coherence"] = coh.value
            self.results["drift_deg_s"] = drift
            self.results["residual_deg"] = resid
            self.log(f"    drift {drift:+.4f} deg/s (limit 1.0), residual {resid:.2f} deg robust "
                     f"(limit 5.0; plain std {ps.residual_std_deg:.2f})")
            self.log(f"    inter-channel coherence in this geometry: {coh.value:.3f}")

            if ps.verdict()[0]:
                self.step("phase", "done", f"{drift:+.3f} deg/s, {resid:.1f} deg")
                self.log("    PASS -- the two RX chains share one LO and one sample clock.")
                return

            # Coherence >= 0.9 in this geometry already proves one shared LO and
            # aligned sampling: two receivers without that read ~0 over 1 s. The
            # 1 s fit is then biased by the tower's load swings, not the board --
            # 6 of 7 one-second windows of coherent (0.92-0.98) B210 captures from
            # 2026-09-30 failed it. Same thresholds; an honest explanation.
            hw_ok = coh.value >= 0.9
            self.step("phase", "warn" if hw_ok else "failed", f"{drift:+.3f} deg/s, {resid:.1f} deg")
            detail = []
            if abs(drift) >= 1.0:
                detail.append(f"   *  Linear drift {drift:+.3f} deg/s exceeds 1.0." + (
                              "" if hw_ok else
                              "\n      This should be impossible on a single AD9361 sharing one\n"
                              "      LO. Suspect a driver problem or an accidental second\n"
                              "      context -- not an antenna problem."))
            if resid >= 5.0:
                detail.append(f"   *  Phase wander {resid:.2f} deg exceeds 5.0." + (
                              "" if hw_ok else
                              "\n      Usually low SNR on one channel. Check that antenna is\n"
                              "      connected and aimed at the tower."))
            if hw_ok:
                head = "Phase check did not pass -- but the receiver IS coherent.\n\n"
                tail = (f"\n\nInter-channel coherence is {coh.value:.2f}. Two receivers without a\n"
                        "shared LO and clock read ~0 here, so the hardware is fine. Over 1 s\n"
                        "the tower's load swings bias this fit: most 1 s windows of coherent\n"
                        "B210 captures from 2026-09-30 failed it too.\n\n"
                        "CONTINUE ANYWAY is the normal choice; RETRY measures again.")
            else:
                head = "Hardware coherence FAILED.\n\n"
                tail = ("\n\nThis is a receiver-level problem. Continuing will produce numbers,\n"
                        "but they won't mean anything.")
            choice = self.ask(head + "\n".join(detail) + tail,
                              buttons=("RETRY", "CONTINUE ANYWAY", "ABORT"),
                              title="Phase check:" if hw_ok else "Hardware check failed:")
            if choice == "RETRY":
                continue
            return

    # -- 6. operating geometry + live reference aiming ----------------------
    def _step_operating(self, fs, roles):
        self.step("operate", "running")
        self.ask(
            "Now set up your REAL geometry:\n\n"
            "   *  Turn the SURVEILLANCE antenna away from the tower, to point at\n"
            "      whatever you actually want to watch.\n"
            "   *  Leave the REFERENCE antenna aimed at the tower.\n\n"
            "Coherence will drop when you do this. That is expected and normal --\n"
            "the two antennas now see different things, which is the entire point.\n"
            "The next screen lets you aim the reference antenna for the best\n"
            "coherence you can get in this real geometry.",
            buttons=("DONE", "ABORT"), title="Turn the surveillance antenna away, then click:")

        n = 400_000            # 40 ms per reading -- responsive enough to aim against
        self.log("\nLive coherence. Aim the REFERENCE antenna for the highest number "
                 "you can reach.")
        self.arm(
            "Aim the REFERENCE antenna at the tower for the highest coherence you can get.\n\n"
            "This is the single highest-leverage thing in the whole setup: clutter\n"
            "cancellation tracks this number almost exactly.\n\n"
            "   below 0.5   nothing will work -- a moving-target search from here\n"
            "               reproduces the 2026-09-19 null result\n"
            "   0.5 - 0.7   a stationary target at short range will work\n"
            "   0.7 - 0.8   the target for a good reference antenna\n\n"
            "Move it slowly and watch the reading. Clear line of sight to the tower\n"
            "matters more than anything else. Click FINISH when it stops improving.",
            buttons=("FINISH AIMING", "ABORT"), title="Aim for maximum coherence:")

        best, readings = 0.0, []
        while True:
            self._check_abort()
            ans = self.armed_answer()
            if ans is not None:
                break
            ch0, ch1 = bu.capture_samples(self.sdr, n)
            ref, surv = roles.split(ch0, ch1)
            coh = dsp.coherence(ref, surv, fs=fs)
            readings.append(coh.value)
            best = max(best, coh.value)
            _go, headline, _d = dsp.coherence_verdict(coh.value)
            bar_n = int(round(coh.value * 44))
            bar = ("#" * bar_n + "." * (44 - bar_n))
            gate = int(round(dsp.COHERENCE_GO_NOGO * 44))
            bar = bar[:gate] + "|" + bar[gate + 1:]
            extra = ""
            if coh.inflated_by_self_structure:
                extra = (f"   (ignoring a {coh.outside_value:.2f} ridge at lag "
                         f"{coh.outside_lag:+d} -- that's the illuminator, not coherence)")
            self.live(f"coherence {coh.value:.3f}   best {best:.3f}   {headline:<9}\n"
                      f"{bar}\nexpected cancellation ~"
                      f"{dsp.expected_cancellation_db(coh.value):.1f} dB{extra}")

        self.live("")
        final = float(np.median(readings[-10:])) if readings else 0.0
        self.results["operating_coherence"] = final
        self.results["best_coherence"] = best
        go, headline, detail = dsp.coherence_verdict(final)
        self.log(f"    settled at {final:.3f} (best seen {best:.3f}) -- {headline}")
        self.log("    " + detail)
        self.step("operate", "done" if go else "warn", f"coherence {final:.3f} ({headline})")

        if not go:
            self.ask(
                f"Coherence settled at {final:.3f}, below the {dsp.COHERENCE_GO_NOGO:.2f} "
                "go/no-go line.\n\n"
                "Calibration will finish and your settings will be saved -- this is not\n"
                "an error, and short-range stationary-target work is still worth doing.\n\n"
                "But a moving-target search at this coherence will not succeed. The fix\n"
                "is a more directive reference antenna with a cleaner line of sight to\n"
                "the tower, not more processing.",
                buttons=("UNDERSTOOD",), title="Below the go/no-go line:")

    # -- 7. self-ambiguity --------------------------------------------------
    def _step_selfamb(self, fs, roles):
        """Characterise the illuminator's own waveform structure, once per site.

        Delay bins where the transmitter correlates with itself are not clutter
        and not targets. Two of them cost the 2026-09-19 session most of a day.
        Knowing them up front is free; it is one frame of arithmetic.
        """
        self.step("selfamb", "running")
        self.log("\nCharacterising the illuminator (reference channel self-ambiguity) ...")
        ch0, ch1 = bu.capture_samples(self.sdr, 1_000_000)
        ref, _surv = roles.split(ch0, ch1)
        sa = dsp.self_ambiguity(ref, fs, max_delay_samples=300, max_doppler_hz=2000.0)
        prof, floor = dsp.self_ambiguity_profile(sa)
        hot = [int(d) for d in np.argsort(prof)[::-1][:10] if prof[d] > 10]
        self.results["self_ambiguity_hot_bins"] = {int(d): round(float(prof[d]), 1)
                                                   for d in sorted(hot)}
        if hot:
            self.log("    delay bins where this transmitter correlates with itself:")
            for d in sorted(hot):
                self.log(f"        delay {d:3d}  {prof[d]:+6.1f} dB   "
                         f"({d * dsp.C_M_S / fs:.0f} m excess path)")
            self.log("    These are masked automatically. They are not targets, and a")
            self.log("    strong peak at one of them means nothing.")
        else:
            self.log("    No strong self-structure found -- unusually clean illuminator.")
        self.step("selfamb", "done", f"{len(hot)} structured bin(s)")

    # -- 8. apply -----------------------------------------------------------
    def _step_apply(self):
        self.step("apply", "running")
        r = self.results
        self.log("\nApplying and saving ...")
        self._emit("apply", results=dict(r))
        self.log(f"    LO          {r['lo']/1e6:.3f} MHz")
        self.log(f"    gain0       {r['gain0']:.1f} dB  ({r['roles'].label(0)})")
        self.log(f"    gain1       {r['gain1']:.1f} dB  ({r['roles'].label(1)})")
        self.log(f"    roles       {r['roles'].describe()}")
        self.log(f"    coherence   {r.get('operating_coherence', 0):.3f} in operating geometry")
        self.log("\nSaved to captures/session.json. The CLI reads the same file, so")
        self.log("`python3 bring_up.py capture --duration 30 --label ...` will now use")
        self.log("these settings with no arguments.")
        self.step("apply", "done", "saved")


class CalibrationTab(ttk.Frame):
    """The wizard's UI. Owns no procedure logic -- it renders what the worker
    emits and reports button clicks back. Keeping the sequence entirely in the
    worker is what lets it read as linear code."""

    STATUS_GLYPH = {"pending": "  ", "running": "> ", "done": "OK", "warn": "! ", "failed": "X "}
    STATUS_COLOR = {"pending": "#888", "running": "#0b63ce", "done": "#0a7a2f",
                    "warn": "#a86414", "failed": "#b00020"}

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.worker = None
        self.stop_event = None
        self.ui_q = queue.Queue()
        self._buttons = []

        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")
        self.start_btn = ttk.Button(top, text="Start guided calibration", command=self.on_start)
        self.start_btn.pack(side="left")
        self.abort_btn = ttk.Button(top, text="Abort", command=self.on_abort, state="disabled")
        self.abort_btn.pack(side="left", padx=(6, 0))
        self.headline_var = tk.StringVar(
            value="Runs the whole bring-up for you and stops when something physical "
                  "needs doing.")
        ttk.Label(top, textvariable=self.headline_var, foreground="#555").pack(side="left", padx=14)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        # --- left: the checklist ---
        left = ttk.LabelFrame(body, text="Steps", padding=8)
        left.pack(side="left", fill="y", padx=(10, 6), pady=6)
        self.step_labels = {}
        for key, title in CALIBRATION_STEPS:
            v = tk.StringVar(value=f"   {title}")
            lab = tk.Label(left, textvariable=v, font=("Menlo", 11), anchor="w",
                           justify="left", fg=self.STATUS_COLOR["pending"])
            lab.pack(anchor="w", pady=1)
            self.step_labels[key] = (v, lab, title)

        # --- right: instruction, buttons, live readout, log ---
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(4, 10), pady=6)

        self.prompt_frame = ttk.LabelFrame(right, text="Action needed", padding=10)
        self.prompt_title = tk.StringVar(value="")
        tk.Label(self.prompt_frame, textvariable=self.prompt_title,
                 font=("Menlo", 12, "bold"), fg="#b06000", anchor="w").pack(anchor="w")
        self.prompt_text = tk.StringVar(value="")
        tk.Label(self.prompt_frame, textvariable=self.prompt_text, font=("Menlo", 12),
                 justify="left", anchor="w").pack(anchor="w", pady=(6, 10))
        self.button_row = ttk.Frame(self.prompt_frame)
        self.button_row.pack(anchor="w")
        # Not packed until there's actually a prompt -- an empty box that never
        # does anything trains you to stop looking at it.
        self.prompt_frame.pack_forget()

        self.live_var = tk.StringVar(value="")
        self.live_label = tk.Label(right, textvariable=self.live_var, font=("Menlo", 13),
                                    justify="left", anchor="w", fg="#0b63ce")
        self.live_label.pack(anchor="w", pady=(4, 2))

        self.log = scrolledtext.ScrolledText(right, font=("Menlo", 11), height=18)
        self.log.pack(fill="both", expand=True)
        self.log.configure(state="disabled")
        self._log("Guided calibration\n"
                  "==================\n\n"
                  "Click 'Start guided calibration' above. It will:\n"
                  "  * find the strongest illuminator and tune to it\n"
                  "  * set both channel gains automatically\n"
                  "  * work out which SMA port is which logical channel\n"
                  "  * check the receiver is coherent\n"
                  "  * let you aim the reference antenna against a live reading\n"
                  "  * characterise the illuminator's own waveform structure\n"
                  "  * save everything, so the CLI and the other tabs pick it up\n\n"
                  "It stops and tells you whenever an antenna or cable needs moving.\n"
                  "You can Abort at any point; nothing is saved until the last step.\n")

    # ---- logging / rendering --------------------------------------------
    def _log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _set_step(self, key, status, detail):
        if key not in self.step_labels:
            return
        var, lab, title = self.step_labels[key]
        glyph = self.STATUS_GLYPH.get(status, "  ")
        var.set(f"{glyph} {title}" + (f"\n     {detail}" if detail else ""))
        lab.configure(fg=self.STATUS_COLOR.get(status, "#888"))

    def _show_prompt(self, title, text, buttons):
        self.prompt_title.set(title)
        self.prompt_text.set(text)
        for b in self._buttons:
            b.destroy()
        self._buttons = []
        for label in buttons:
            b = tk.Button(self.button_row, text=label, font=("Menlo", 12, "bold"),
                          command=lambda lbl=label: self._answer(lbl),
                          fg="white", width=max(8, len(label) + 2),
                          bg={"ABORT": "#b00020"}.get(label, "#0a7a2f"))
            b.pack(side="left", padx=(0, 8))
            self._buttons.append(b)
        self.prompt_frame.pack(fill="x", pady=(0, 8), before=self.live_label)
        self.bell()

    def _clear_prompt(self):
        self.prompt_frame.pack_forget()
        for b in self._buttons:
            b.destroy()
        self._buttons = []

    def _answer(self, label):
        if self.worker is not None:
            self.worker.answer(label)
        self._clear_prompt()

    # ---- lifecycle -------------------------------------------------------
    def on_start(self):
        if not self.app.hw_busy.try_acquire("Guided calibration"):
            messagebox.showwarning("Hardware busy",
                                   f"The board is busy with '{self.app.hw_busy.label}'.")
            return
        for key, _t in CALIBRATION_STEPS:
            self._set_step(key, "pending", "")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.headline_var.set("Running...")
        self.start_btn.configure(state="disabled")
        self.abort_btn.configure(state="normal")
        self.stop_event = threading.Event()
        # A fresh queue per run: a "finished" left over from the previous run
        # must not end this one.
        self.ui_q = queue.Queue()
        self.worker = CalibrationWorker(self.app.cfg, self.ui_q, self.stop_event)
        self.worker.start()
        self.after(80, self.poll)

    def on_abort(self):
        if self.stop_event is not None:
            self.stop_event.set()
        if self.worker is not None:
            self.worker.answer("ABORT")
        self.abort_btn.configure(state="disabled")
        self.headline_var.set("Aborting...")

    def poll(self):
        try:
            while True:
                kind, p = self.ui_q.get_nowait()
                if kind == "log":
                    self._log(p["text"])
                elif kind == "step":
                    self._set_step(p["key"], p["status"], p["detail"])
                elif kind == "live":
                    self.live_var.set(p["text"])
                elif kind == "prompt":
                    self._show_prompt(p["title"], p["text"], p["buttons"])
                elif kind == "prompt_clear":
                    self._clear_prompt()
                elif kind == "apply":
                    self.app.apply_calibration(p["results"])
                elif kind == "done":
                    self.headline_var.set("Calibration complete -- settings applied.")
                elif kind == "aborted":
                    self.headline_var.set("Aborted. Nothing was saved.")
                elif kind == "failed":
                    self.headline_var.set("Calibration failed.")
                    messagebox.showerror("Calibration failed", p["error"])
                elif kind == "finished":
                    self._finish()
                    return
        except queue.Empty:
            pass
        if self.worker is not None and self.worker.is_alive():
            self.after(80, self.poll)
        else:
            self._finish()

    def _finish(self):
        self._clear_prompt()
        self.live_var.set("")
        self.start_btn.configure(state="normal")
        self.abort_btn.configure(state="disabled")
        if self.worker is not None:
            self.app.hw_busy.release()
            self.worker = None

    def shutdown(self):
        if self.stop_event is not None:
            self.stop_event.set()
        if self.worker is not None:
            self.worker.answer("ABORT")
            self.worker.join(timeout=3)


class DiagnosticsTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.panels = [SweepPanel(nb, app), GainsPanel(nb, app),
                       MappingPanel(nb, app), CoherencePanel(nb, app)]
        for panel, name in zip(self.panels, ("Sweep", "Gains", "Mapping", "Coherence")):
            nb.add(panel, text=name)


# =============================================================================
# Live Radar tab -- continuous streaming: Waterfall + Range-Doppler + Track,
# with every session recorded to disk (live_session.py) for work at home.
# =============================================================================

class _Prefetcher:
    """Runs a frame generator in its own thread, one frame ahead.

    Radio frames used to be read, then processed, strictly in turn: ~120 ms
    of flush + read sat idle before every ~160 ms of processing. Reading the
    next frame while this one is processed overlaps the two (libiio reads
    and numpy FFTs both release the GIL). Only this thread touches the radio
    while it runs -- bursts are taken inside the generator for that reason.
    Errors and the end of the generator are handed to the consumer in order.
    """

    def __init__(self, gen, stop_event):
        self.q = queue.Queue(maxsize=1)
        self.stop = stop_event
        threading.Thread(target=self._run, args=(gen,), daemon=True).start()

    def _put(self, msg):
        while not self.stop.is_set():
            try:
                self.q.put(msg, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def _run(self, gen):
        try:
            for item in gen:
                if not self._put(("item", item)):
                    return
            self._put(("end", None))
        except Exception as e:  # noqa: BLE001 -- re-raised in the consumer
            self._put(("error", e))

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            try:
                kind, value = self.q.get(timeout=0.2)
            except queue.Empty:
                if self.stop.is_set():
                    raise StopIteration
                continue
            if kind == "item":
                return value
            if kind == "end":
                raise StopIteration
            raise value


def _slim(frame):
    """A FrameResult for the scrub history, which only DRAWS it: no full-length
    cancelled signal (8 MB at 500 k samples), no full-length periodic reference
    (the opt-in conditioning: 16 MB at 2 M), and a float32 CAF. Until
    2026-10-07 only the residual was dropped, so a long-range window (2 MB a
    frame) or conditioning (16 MB) could grow the history to many GB."""
    kw = {"caf": dataclasses.replace(frame.caf,
                                     magnitude=frame.caf.magnitude.astype(np.float32))}
    if frame.cancellation is not None:
        kw["cancellation"] = dataclasses.replace(frame.cancellation, residual=None)
    if frame.conditioning is not None:
        kw["conditioning"] = dataclasses.replace(frame.conditioning, periodic=None)
    return dataclasses.replace(frame, **kw)


class LiveControl:
    """Settings the GUI changes while the worker runs.

    Plain attribute reads/writes, read once per frame by the worker: the GUI
    thread never touches the radio or the tracker directly.
    """

    def __init__(self, snr_threshold_db=dsp.CFAR_SNR_THRESHOLD_DB, record_iq=True):
        self.snr_threshold_db = float(snr_threshold_db)
        self.floor = "range"       # pcr_dsp.FLOOR_MODES: per-range CFAR, or "global"
        self.record_iq = bool(record_iq)
        self.burst = None          # (seconds, label) -- consumed by the worker
        self.reset_track = False
        # Replay transport (ignored for the radio): paused, frames to release
        # while paused (frame-by-frame stepping), and playback speed (0 = as
        # fast as processing allows).
        self.paused = False
        self.step = 0
        self.replay_speed = 1.0
        self.record_every = 1      # raw I/Q for every Nth frame (long frames are 16-32 MB)


@dataclasses.dataclass
class LiveFrame:
    """One processed frame plus everything the displays draw on top of it."""
    index: int
    t_rel: float
    frame: object              # dsp.FrameResult
    verdict: object            # dsp.TrackVerdict
    kf: object                 # dsp.KalmanState
    trail: list                # recent (range_m, doppler_hz) Kalman estimates
    lo_hz: float
    floor: str = "range"
    gap_risk: bool = False
    tracks: list = dataclasses.field(default_factory=list)   # ChainTracker: alive tracks


def _tracks_text(tracks):
    """Side-panel / detector-row text for the alive tracks, strongest echo first."""
    if not tracks:
        return "no tracks"
    lines = [f"TRACKS: {len(tracks)}"]
    for k, t in enumerate(tracks[:3]):
        lines.append(f"T{k + 1} {t['range_m']:.0f} m {t['doppler_hz']:+.0f} Hz, "
                     f"{t['hits']} frames")
    return "\n".join(lines)


def _track_summary(chain, fs, t_now):
    """One alive ChainTracker track as logged and drawn: where its latest cell
    is, how long it has been followed, and how many frames it was seen in."""
    d, f, snr = chain.cells[-1]
    return {"delay": int(d), "range_m": float(d * dsp.delay_bin_m(fs)), "doppler_hz": float(f),
            "snr_db": float(snr), "peak_db": float(chain.peak_snr_db), "hits": len(chain),
            "since_s": round(float(t_now - chain.times_s[0]), 2),
            "age_s": round(float(t_now - chain.times_s[-1]), 2)}


class LiveStreamWorker(threading.Thread):
    """Owns the one persistent SDR connection used while streaming (or a
    CaptureReplay, which quacks the same way). Per frame: capture, record,
    waterfall row, full processing chain, track-before-detect and Kalman.

    Tracking runs HERE, not in the GUI: the display drops stale frames when it
    falls behind (it always shows the freshest), and a tracker fed only the
    frames that happened to get drawn sees irregular gaps it cannot know
    about. Every frame reaches the trackers and the session log.
    """

    # libiio's default is 4 kernel buffers, and pyadi's ad9361 does not change
    # it. While the previous frame is being processed the DMA fills those four
    # and then stalls, so the next frame would begin with up to four STALE
    # buffers and then jump to fresh data -- a discontinuity inside the frame
    # once it is longer than four buffers (a 1 M-sample frame is eight), which
    # smears the Doppler axis. Reading and discarding them first costs ~50 ms
    # per frame and keeps every frame contiguous and correctly time-stamped.
    # (Reasoned from libiio's buffer model; not yet observed on the board.)
    FLUSH_BUFFERS = 4

    # A capture error (the 2026-09-19 broken pipe) reconnects instead of ending
    # the session; this many consecutive failures give up. Waits grow to 10 s,
    # ~70 s in all: enough to ride out a board reboot (seen 2026-09-28, when
    # 3 tries over ~26 s gave up while the board was still booting).
    MAX_RECONNECTS = 6

    # A frame whose processing raises is skipped (and logged); this many in a
    # row end the session with an error dialog instead of a silent "Stopped.".
    MAX_PROC_FAILS = 3

    # The max-hold is otherwise written only when the session closes.
    MAXHOLD_SAVE_S = 60.0

    # Raw I/Q recording switches itself off below this much free disk, so an
    # unattended session cannot fill the capture drive.
    MIN_FREE_BYTES = 5e9

    # One waterfall row does not need all 3900 Welch segments of a 500 k
    # frame: 64 k samples (512 segments) look the same and cost ~10x less --
    # the full-frame version took 91 ms of a ~250 ms frame.
    WATERFALL_SAMPLES = 1 << 16

    def __init__(self, cfg, params, queues, stop_event, control, replay=None):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.params = params
        self.q = queues
        self.stop_event = stop_event
        self.control = control
        self.replay = replay
        self.self_amb = None
        self.session = None
        self.queue_mode, self.kbufs, self.queue_s = "flush", self.FLUSH_BUFFERS, 0.052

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

    def _status(self, kind, payload=None):
        self.q["status"].put((kind, payload))

    def _free_bytes(self):
        try:
            return shutil.disk_usage(os.path.abspath(self.cfg.outdir)).free
        except OSError:
            return float("inf")

    def _start_webcam(self):
        """Film the scene into <session>/camera/ (webcam.py). Never blocks or
        stops the radar: an unavailable camera is logged and the session goes on."""
        session = self.session

        def event(text):
            try:
                session.mark(text, kind="system")
            except (OSError, ValueError):     # the session closed under a late event
                pass
            self._status("webcam", "camera: " + text)
        cam = webcam.WebcamRecorder(os.path.join(session.dir, "camera"), on_event=event)
        cam.start()
        if cam.state != "recording" and cam.reason:
            self._status("webcam", f"camera: {cam.state} -- {cam.reason}")
        return cam

    def _report_alignment(self, applied):
        """B210: log this open's channel-slip verdict, and warn on screen when
        it could not be measured (a slipped, uncorrected open puts the direct
        path at negative delay)."""
        al = applied.get("channel_alignment")
        if not al:
            return
        m = al["measured"]
        self.session.mark(f"channel alignment: {al['verdict']} (slip {al['slip_samples']}, "
                          f"{m['lo_hz'] / 1e6:.1f} MHz, |rho| {m['rho_peak']:.2f})", kind="system")
        if al["verdict"] == "unverified":
            self._status("warning", "WARNING: B210 channel alignment UNVERIFIED -- the one-sample "
                                  "slip could not be measured reliably (too little common signal, or "
                                  "a reflection dominating the surveillance channel). Aim both "
                                  "antennas at the tower and Stop/Start before taking data.")

    # -- frame sources ------------------------------------------------------
    def _setup_queue(self, sdr, fs):
        """Size libiio's kernel queue for this frame length (see
        bu.live_kernel_buffers). Deep queues are emptied before each frame by
        recreating the buffer ("reset") instead of reading out the stale data;
        if the board refuses a deeper queue, frames fall back to the 4-buffer
        flush and long ones get flagged as gap risks."""
        n = self.params["frame_len"]
        if bu.is_uhd(sdr):
            # B210: every frame is one timed burst -- no queue, nothing stale,
            # and gaps are counted by UHD rather than estimated from read time.
            self.queue_mode, self.kbufs, self.queue_s = "burst", self.FLUSH_BUFFERS, n / fs
            if self.session is not None:
                self.session.mark(f"radio: B210, one timed {n / fs * 1e3:.0f} ms burst per frame "
                                  "(no queue; UHD overflows flag gaps)", kind="system")
            return
        buf = int(getattr(sdr, "rx_buffer_size", self.cfg.buffer_size))
        want = bu.live_kernel_buffers(n, buf, fs)
        self.queue_mode, self.kbufs = "flush", self.FLUSH_BUFFERS
        if want > self.FLUSH_BUFFERS and bu.set_kernel_buffers(sdr, want):
            self.queue_mode, self.kbufs = "reset", want
        self.queue_s = self.kbufs * buf / fs
        if self.session is not None:
            self.session.mark(f"radio queue: {self.kbufs} kernel buffers ({self.queue_s * 1e3:.0f} ms), "
                              f"{self.queue_mode} before each {n / fs * 1e3:.0f} ms frame", kind="system")

    def _radio_frames(self, sdr, applied, roles):
        n = self.params["frame_len"]
        fs = applied["sample_rate_hz"]
        while True:
            if self.control.burst is not None:     # runs in the prefetch thread
                seconds, label = self.control.burst
                self.control.burst = None
                self._burst(sdr, applied, roles, seconds, label)
            if self.queue_mode == "reset":
                try:
                    bu.reset_rx(sdr)
                except Exception as e:  # noqa: BLE001 -- untested on the board as of 2026-09-29
                    self.session.mark(f"buffer reset failed ({e}); flushing instead", kind="system")
                    self.queue_mode = "flush"
            if self.queue_mode == "flush":
                bu.flush_rx(sdr, self.kbufs)
            t_start = time.time()
            ch0, ch1 = bu.capture_samples(sdr, n)
            t_read = max(time.time() - t_start, 1e-6)
            # Backlog at the end of the read is fs*t_read - n samples; past the
            # queue's capacity the DMA dropped data somewhere in this frame.
            lag = t_read - n / fs
            info = {"read_msps": round(n / t_read / 1e6, 2),
                    "gap_risk": bool(lag > 0.9 * self.queue_s)}
            measured = bu.rx_gap_report(sdr)
            if measured is not None:          # B210: counted, not estimated
                info.update(measured)
                info["gap_risk"] = bool(measured["overflows"] or measured["dropped_samples"])
            yield ch0, ch1, t_start + 0.5 * n / fs, info

    def _replay_frames(self):
        """Recorded frames, paced to their recorded times x replay_speed,
        honouring pause and single-frame steps from the transport controls."""
        ctl = self.control
        t_prev = wall_prev = None
        for k, (ch0, ch1, t_rel) in enumerate(self.replay):
            while ctl.paused and ctl.step <= 0 and not self.stop_event.is_set():
                self.stop_event.wait(0.05)
                t_prev = None                      # don't "catch up" after a pause
            if ctl.paused:
                ctl.step -= 1                      # a step: no pacing
            elif t_prev is not None and ctl.replay_speed > 0:
                wait = (t_rel - t_prev) / ctl.replay_speed - (time.time() - wall_prev)
                if wait > 0:
                    self.stop_event.wait(min(wait, 5.0))
            t_prev, wall_prev = t_rel, time.time()
            yield ch0, ch1, t_rel, {"gap_risk": bool(self.replay.gap_risk[k])}

    @staticmethod
    def _not_connected():
        raise RuntimeError("radio not connected")
        yield  # noqa: unreachable -- makes this a generator

    def _reconnect(self, err, fails):
        """Reopen and reconfigure the radio after a capture error.
        Returns (sdr, frames) or (None, None) if it could not."""
        cfg = self.cfg
        self.session.mark(f"capture error ({err}); reconnect {fails}/{self.MAX_RECONNECTS}",
                          kind="system")
        self._status("burst", f"Capture error: {err} -- reconnecting "
                              f"({fails}/{self.MAX_RECONNECTS}) ...")
        self.stop_event.wait(min(2.0 * fails, 10.0))
        try:
            sdr = bu.open_sdr(cfg.uri, cfg.buffer_size)
            applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, cfg.lo,
                                      cfg.gain0, cfg.gain1, roles=cfg.roles)
        except Exception as e:  # noqa: BLE001
            self.session.mark(f"reconnect failed: {e}", kind="system")
            return None, None
        self.session.mark("reconnected", kind="system")
        self._status("configured", applied)
        self._report_alignment(applied)
        self._setup_queue(sdr, applied["sample_rate_hz"])
        return sdr, _Prefetcher(self._radio_frames(sdr, applied, cfg.roles), self.stop_event)

    # -- burst: N seconds of CONTIGUOUS I/Q, processing paused ----------------
    def _burst(self, sdr, applied, roles, seconds, label):
        fs = applied["sample_rate_hz"]
        n = int(round(seconds * fs))
        tag = f"burst_{label}" if label else "burst"
        outdir = bu.make_run_dir(self.cfg.outdir, tag)
        t_start = time.time()
        self.session.mark(f"burst start {seconds:g} s -> {os.path.basename(outdir)}",
                          kind="burst", path=outdir)
        self._status("burst", f"BURST: capturing {seconds:g} s contiguous to "
                              f"{os.path.basename(outdir)} (display paused) ...")
        sidecar = {
            "timestamp": datetime.datetime.now().isoformat(),
            "t_start_unix": t_start,
            "label": label,
            "note": "burst capture from the Live Radar tab",
            "sample_rate_hz": fs,
            "rf_bandwidth_hz": applied["rf_bandwidth_hz"],
            "lo_hz": applied["lo_hz"],
            "gain_control_mode_chan0": applied["gain_control_mode_chan0"],
            "gain_control_mode_chan1": applied["gain_control_mode_chan1"],
            "rx_hardwaregain_chan0_db": applied["rx_hardwaregain_chan0_db"],
            "rx_hardwaregain_chan1_db": applied["rx_hardwaregain_chan1_db"],
            "duration_s": seconds,
            "channel_roles": roles.to_dict(),
            "channel_alignment": applied.get("channel_alignment"),
            "live_session": os.path.basename(self.session.dir),
        }
        bu.flush_rx(sdr, self.FLUSH_BUFFERS)
        try:
            written, files, _interrupted, elapsed = bu.stream_capture(
                sdr, outdir, n, fs, sidecar, bu.EXFAT_SAFE_MAX_FILE_BYTES,
                restore_kernel_buffers=self.kbufs)
        except bu.BringUpError as e:     # e.g. not enough disk: a refusal, not a link fault
            self.session.mark(f"burst refused: {e}", kind="burst")
            self._status("burst_done", f"Burst NOT taken: {e}")
            return
        except Exception as e:  # noqa: BLE001 -- a link fault: say so, then let reconnect run
            # Without this the Burst button stayed disabled for the rest of the
            # session (only burst_done re-enables it).
            self.session.mark(f"burst failed: {type(e).__name__}: {e}", kind="burst", path=outdir)
            self._status("burst_done", f"Burst FAILED: {type(e).__name__}: {e} -- reconnecting")
            raise
        t_end = time.time()
        # Marks made DURING the burst go into its sidecar with capture-relative
        # times -- the event window `static --event-start/--event-end` needs.
        evs = [dict(e, t_rel=round(e["t_unix"] - t_start, 3))
               for e in self.session.events if t_start <= e["t_unix"] <= t_end
               and e.get("kind") == "mark"]
        meta_path = os.path.join(outdir, "capture_meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["events"] = evs
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        msps = written / elapsed / 1e6 if elapsed > 0 else 0.0
        self.session.mark(f"burst end: {written / fs:.1f} s, {msps:.2f} MSPS effective",
                          kind="burst", path=outdir, samples=written)
        warn = ""
        if bu.is_uhd(sdr):
            st = sdr.stream_stats
            if st.get("overflows"):
                warn = (f"  WARNING: {st['overflows']} UHD overflow(s), {st['dropped_samples']:,} "
                        "samples dropped -- analyse only the gap-free prefix.")
        elif written and msps < 0.98 * fs / 1e6:
            warn = (f"  WARNING: {msps:.2f} MSPS effective, below {fs / 1e6:.2f} -- "
                    "the link may have dropped samples.")
        self._status("burst_done", f"Burst saved: {outdir} ({written / fs:.1f} s){warn}")

    # -- main loop ------------------------------------------------------------
    def run(self):
        cfg, p, ctl = self.cfg, self.params, self.control
        sdr = None
        try:
            if self.replay is not None:
                applied = self.replay.applied()
                roles = self.replay.roles
                frames = self._replay_frames()
            else:
                # rx_buffer_size just needs to be A power of two -- it's the
                # chunk size libiio hands back per sdr.rx() call internally,
                # unrelated to p["frame_len"], which capture_samples() loops to.
                sdr = bu.open_sdr(cfg.uri, cfg.buffer_size)
                applied = bu.configure_rx(sdr, cfg.sample_rate, cfg.rf_bandwidth, cfg.lo,
                                          cfg.gain0, cfg.gain1, roles=cfg.roles)
                roles = cfg.roles
                frames = None                  # started once the session exists
            base = (os.path.join(cfg.outdir, "replays") if self.replay is not None
                    else cfg.outdir)
            self.session = live_session.LiveSession(
                base, applied, p, roles,
                # A replay is named after the recording it plays, not after
                # whatever the label field holds now (it was, until 2026-10-07).
                label=(_safe_label(os.path.basename(os.path.normpath(self.replay.dir)))
                       if self.replay is not None else p.get("label") or None),
                source="replay" if self.replay is not None else "radio")
        except Exception as e:  # noqa: BLE001 -- incl. a missing driver (bu.BringUpError)
            self._status("error", str(e))
            return
        fs = applied["sample_rate_hz"]
        lo_hz = applied["lo_hz"]
        self._status("configured", applied)
        self._status("session", self.session)
        self._report_alignment(applied)
        cam = None
        if self.replay is None and p.get("webcam"):
            cam = self._start_webcam()
        if frames is None:
            self._setup_queue(sdr, fs)
            frames = _Prefetcher(self._radio_frames(sdr, applied, roles), self.stop_event)
        else:
            self._status("replay_total", len(self.replay))

        tbd = dsp.TrackBeforeDetect(n_frames=6, min_hits=4,
                                    snr_threshold_db=ctl.snr_threshold_db)
        tbd.set_kinematics(lo_hz, fs)
        # The multi-target track detector (pcr_dsp.TRACK_DETECTOR): follows every
        # top cell that persists with its own kinematics. TBD follows one peak a
        # frame and lost the 2026-10-07 bus and truck to background structure.
        chain_tracker = dsp.ChainTracker(lo_hz, fs)
        kf = None
        maxhold = dsp.MaxHold()
        trail = collections.deque(maxlen=40)
        frame_count, index = 0, 0
        fails = 0
        proc_fails = 0
        gaps = 0
        t_last = t_maxhold = time.time()
        t0 = self.session.t0
        cond_drift, cond_state = None, None       # reference conditioning (opt-in)
        try:
            while not self.stop_event.is_set():
                try:
                    ch0, ch1, t_frame, info = next(frames)
                except StopIteration:
                    if self.replay is not None and not self.stop_event.is_set():
                        self._status("replay_end", None)
                    break
                except Exception as e:  # noqa: BLE001
                    fails += 1
                    if self.replay is not None or fails > self.MAX_RECONNECTS:
                        self._status("error", f"capture failed: {e}")
                        break
                    if sdr is not None:
                        bu.close_sdr(sdr)   # UHD refuses a second handle on the board
                    sdr, frames = self._reconnect(e, fails)
                    if frames is None:
                        # A generator that raised is finished, and next() on it
                        # would read as "replay ended"; keep failing instead so
                        # the next pass tries to reconnect again.
                        frames = self._not_connected()
                    continue
                fails = 0
                try:
                    # Rounded as the recording stores it, so a replay feeds the
                    # trackers bit-identical times and reproduces the live track.
                    t_rel = round(t_frame if self.replay is not None else t_frame - t0, 4)
                    t_proc = time.time()

                    iq_file = None
                    if ctl.record_iq and self.replay is None and index % max(1, ctl.record_every) == 0:
                        if index % 20 == 0 and self._free_bytes() < self.MIN_FREE_BYTES:
                            ctl.record_iq = False
                            self.session.mark("raw I/Q recording OFF: under "
                                              f"{self.MIN_FREE_BYTES / 1e9:.0f} GB free", kind="system")
                            self._status("disk_low", self._free_bytes())
                        else:
                            iq_file = self.session.write_iq(index, t_frame, ch0, ch1,
                                                       gap_risk=info.get("gap_risk", False))

                    w = self.WATERFALL_SAMPLES
                    f0, p0_db = welch_psd_db(ch0[:w], fs, nperseg=p["wf_nperseg"])
                    _f1, p1_db = welch_psd_db(ch1[:w], fs, nperseg=p["wf_nperseg"])
                    self._put_latest(self.q["waterfall"], (f0, p0_db, p1_db))

                    # ref/surv come from the shared ChannelRoles: chan0 is the
                    # SURVEILLANCE antenna on this rig (see CLAUDE.md), and the old
                    # compute_caf(ch0, ch1) put every real echo at negative delay.
                    ref, surv = roles.split(ch0, ch1)

                    # The illuminator's self-ambiguity changes only with the
                    # illuminator, so it is computed once per session.
                    if self.self_amb is None:
                        ref_sa = ref
                        if p.get("condition_ref"):
                            # The mask must describe the reference the CAF uses.
                            pr = dsp.periodic_reference_part(ref, fs)
                            if pr.applied:
                                ref_sa = ref - pr.periodic
                                cond_drift = pr.drift_samples
                        self.self_amb = dsp.self_ambiguity(
                            ref_sa, fs, max_delay_samples=p["max_delay_samples"],
                            max_doppler_hz=p["max_doppler_hz"])

                    frame = dsp.process_frame(
                        ref, surv, fs, lo_hz,
                        cancel=p["cancel"], n_taps=p["taps"], n_batches=p["batches"],
                        floor=ctl.floor,
                        max_delay_samples=p["max_delay_samples"],
                        max_doppler_hz=p["max_doppler_hz"],
                        self_amb=self.self_amb,
                        mask_kwargs=(dict(dsp.SHORT_RANGE_MASK_KWARGS)
                                     if p.get("short_range") else None),
                        condition_reference=bool(p.get("condition_ref")),
                        conditioning_drift=cond_drift,
                    )
                    if frame.conditioning is not None:
                        if frame.conditioning.applied:
                            cond_drift = frame.conditioning.drift_samples   # the board's clock offset
                        if frame.conditioning.applied != cond_state:
                            cond_state = frame.conditioning.applied
                            self.session.mark(frame.conditioning.describe(), kind="system")
                    self._put_latest(self.q["coh"], frame.coherence)

                    tbd.snr_threshold_db = ctl.snr_threshold_db
                    tbd.scale_to(frame.caf)
                    verdict = tbd.update(frame.detection, t=t_rel)

                    if kf is None or ctl.reset_track:
                        kf = dsp.RangeDopplerKalman(
                            lo_hz, fs, doppler_res_hz=frame.caf.doppler_resolution_hz,
                            snr_threshold_db=ctl.snr_threshold_db,
                            sigma_accel_m_s2=p["kf_sigma_accel"],
                            confirm_hits=p["kf_confirm_hits"])
                        ctl.reset_track = False
                        trail.clear()
                        chain_tracker.reset()
                    kf.snr_threshold_db = ctl.snr_threshold_db
                    kst = kf.update(t_rel, frame.detection)
                    if kst.status != "none":
                        trail.append((kst.range_m, kst.doppler_hz))
                    else:
                        trail.clear()
                    maxhold.push(frame.caf)
                    if time.time() - t_maxhold > self.MAXHOLD_SAVE_S:
                        # A process that dies (2026-10-02: UHD aborted on a USB drop)
                        # never reaches close(): keep a recent max-hold on disk.
                        self.session.save_maxhold(maxhold)
                        t_maxhold = time.time()

                    det = frame.detection
                    top = live_session.top_peaks(frame, floor=ctl.floor)
                    alive = chain_tracker.update(
                        t_rel, [(c["delay"], c["doppler_hz"], c["snr_db"]) for c in top],
                        doppler_res_hz=frame.caf.doppler_resolution_hz)
                    tracks = [_track_summary(c, fs, t_rel) for c in alive]
                    rec = {
                        "i": index, "t_rel": round(t_rel, 4), "t_unix": t0 + t_rel,
                        "coherence": frame.coherence.value,
                        "coherence_lag": frame.coherence.lag,
                        "cancellation_db": (frame.cancellation.cancellation_db
                                            if frame.cancellation else None),
                        "eligible_fraction": frame.mask.eligible_fraction,
                        "det": ({"delay": det.delay_samples, "range_m": det.range_m,
                                 "doppler_hz": det.doppler_hz, "snr_db": det.snr_db}
                                if det else None),
                        "top": top,
                        "tracks": tracks,
                        "snr_threshold_db": ctl.snr_threshold_db,
                        "floor": ctl.floor,
                        "tbd": {"confirmed": verdict.confirmed, "reason": verdict.reason},
                        "kf": kst.to_dict(),
                        "iq_file": iq_file,
                        "gap_risk": info.get("gap_risk", False),
                        "read_msps": info.get("read_msps"),
                        "overflows": info.get("overflows"),
                        "proc_ms": round((time.time() - t_proc) * 1e3, 1),
                    }
                    self.session.log_frame(rec)
                    self.q["track"].put(rec)
                    self.q["hist"].put(LiveFrame(
                        index, t_rel, _slim(frame), verdict, kst, list(trail), lo_hz, ctl.floor,
                        info.get("gap_risk", False), tracks))
                    gaps += info.get("gap_risk", False)

                    index += 1
                    frame_count += 1
                    now = time.time()
                    if now - t_last > 1.0:
                        self._status("rate", {
                            "fps": frame_count / (now - t_last),
                            "frames": index,
                            "recorded_bytes": self.session.bytes_written,
                            "recorded_frames": len(self.session.frames),
                            "gap_frames": gaps})
                        frame_count = 0
                        t_last = now
                    proc_fails = 0
                except Exception as e:  # noqa: BLE001 -- one bad frame must not end a field session
                    # Skip it, say so in the session log, keep streaming. Its raw I/Q
                    # may already be stored under this index, so the index moves on.
                    proc_fails += 1
                    index += 1
                    traceback.print_exc()
                    self.session.mark(f"processing error, frame skipped: {type(e).__name__}: {e}",
                                      kind="system")
                    if proc_fails >= self.MAX_PROC_FAILS:
                        self._status("error", f"processing failed on {proc_fails} frames in a row "
                                              f"-- session stopped: {type(e).__name__}: {e}")
                        break
        finally:
            if cam is not None:
                cam.stop()                  # finalises the segment before the session closes
                self._status("webcam", f"camera: stopped ({len(cam.segments())} file(s))")
            out = self.session.close(maxhold)
            if sdr is not None:
                bu.close_sdr(sdr)           # waits for a read in flight, then frees the board
            self._status("stopped", out)


class WaterfallPanel(ttk.Frame):
    HISTORY_ROWS = 150

    def __init__(self, parent, roles=None):
        super().__init__(parent)
        self.roles = roles or dsp.DEFAULT_ROLES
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
        self.ax0.set_ylabel(f"chan0 ({self.roles.label(0)})\ntime ->")
        self.ax1.set_ylabel(f"chan1 ({self.roles.label(1)})\ntime ->")
        self.ax1.set_xlabel("frequency relative to LO (MHz)")
        self.fig.tight_layout()

    def push(self, f0, p0_db, p1_db, draw=True):
        """Append a row; redraw only if `draw` (the tab is visible)."""
        n_bins = len(p0_db)
        if self.n_bins != n_bins:
            self.reset(n_bins)
        self.buf0 = np.roll(self.buf0, -1, axis=0)
        self.buf1 = np.roll(self.buf1, -1, axis=0)
        self.buf0[-1, :] = p0_db
        self.buf1[-1, :] = p1_db
        self._f0 = f0
        if draw:
            self.draw()

    def draw(self):
        if self.buf0 is None:
            return
        f0 = self._f0
        half_span_mhz = (f0[-1] - f0[0]) / 2 / 1e6
        extent = [-half_span_mhz, half_span_mhz, 0, self.HISTORY_ROWS]
        self.im0.set_data(self.buf0)
        self.im0.set_extent(extent)
        self.im1.set_data(self.buf1)
        self.im1.set_extent(extent)
        self.canvas.draw_idle()


def _extent(centres):
    """imshow extent edges for evenly spaced bin centres."""
    c = np.asarray(centres, dtype=float)
    step = (c[-1] - c[0]) / max(len(c) - 1, 1) if len(c) > 1 else 1.0
    return c[0] - step / 2, c[-1] + step / 2


class RangeDopplerPanel(ttk.Frame):
    """Bistatic range / Doppler map, as passive radars conventionally show it
    (30hours/blah2's layout): excess bistatic path along x, Doppler up y, and a
    right-hand axis converting Doppler to bistatic closing rate in km/h -- an
    exact conversion (dR/dt = -lambda*f_d), no geometry assumed.

    Drawn on top: grey = bins the mask excludes from scoring (direct path,
    zero-Doppler notch, illuminator structure), white ring = this frame's
    peak, cyan = the Kalman track and its recent trail.
    """

    COLORMAPS = ("viridis", "inferno", "turbo", "magma")

    def __init__(self, parent, control):
        super().__init__(parent)
        self.control = control
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        # Zoom / pan / home / save -- matplotlib's own toolbar. The map keeps
        # the zoom across frames: limits are only reset when the geometry
        # (window, frame length) changes.
        self.toolbar = NavigationToolbar2Tk(self.canvas, bar, pack_toolbar=False)
        self.toolbar.pack(side="left")
        ttk.Label(bar, text="Colours:").pack(side="left", padx=(12, 2))
        self.cmap_var = tk.StringVar(value="viridis")
        cm = ttk.Combobox(bar, textvariable=self.cmap_var, width=8, state="readonly",
                          values=list(self.COLORMAPS))
        cm.pack(side="left")
        cm.bind("<<ComboboxSelected>>", lambda _e: self._on_cmap())
        self.panel_btn = ttk.Button(bar, text="Hide panel", command=self._toggle_panel)
        self.panel_btn.pack(side="left", padx=(12, 0))
        self.im = self.mask_im = self.sec = None
        self._geom = None
        # Blitting: after one full draw, frames redraw only the plot area
        # (image, mask veil, markers) -- axes, ticks and colour bar are
        # re-rendered only when they change. A full draw was ~85 ms a frame.
        self._blit_ready = False
        self._drawn_clim = None
        self._drawn_label = None
        self.canvas.mpl_connect("draw_event", self._on_full_draw)

        side = ttk.Frame(body, padding=12, width=240)
        side.pack(side="left", fill="y")
        self.side = side
        ttk.Label(side, text="Per-frame SNR threshold (dB):").pack(anchor="w")
        self.threshold_var = tk.StringVar(value=f"{control.snr_threshold_db:g}")
        ttk.Entry(side, textvariable=self.threshold_var, width=8).pack(anchor="w", pady=(0, 6))
        ttk.Label(side, text="Display span (dB):").pack(anchor="w")
        self.span_var = tk.StringVar(value="30")
        ttk.Entry(side, textvariable=self.span_var, width=8).pack(anchor="w", pady=(0, 6))
        self.show_mask_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Shade masked bins", variable=self.show_mask_var).pack(anchor="w")
        # Per-range floor (CFAR): each range bin judged against its own Doppler
        # background, so the 0-600 m clutter band stops winning every frame.
        # Unticking goes back to one floor for the whole map, and moves the
        # threshold to that mode's old value -- displayed == applied.
        self.cfar_var = tk.BooleanVar(value=(control.floor == "range"))
        ttk.Checkbutton(side, text="Per-range floor (CFAR)", variable=self.cfar_var,
                        command=self._on_floor_toggle).pack(anchor="w")

        # TARGET is driven by track-before-detect, not by a single frame, and
        # not by the Kalman filter either (which is an estimator, not a
        # detector). Every artifact chased on 2026-09-19 could light a
        # single-frame flag; none could persist AND move smoothly.
        self.target_var = tk.StringVar(value="clear")
        self.target_label = tk.Label(side, textvariable=self.target_var, font=("Menlo", 18, "bold"),
                                      fg="white", bg="#555", width=14)
        self.target_label.pack(pady=6)
        # The multi-target track detector: every echo that persists with its
        # own kinematics (bus and truck, 2026-10-07), not just the strongest.
        self.tracks_var = tk.StringVar(value="no tracks")
        self.tracks_label = tk.Label(side, textvariable=self.tracks_var, font=("Menlo", 11, "bold"),
                                     fg="white", bg="#555", width=27, justify="left", anchor="w")
        self.tracks_label.pack(pady=(0, 6))
        self.track_var = tk.StringVar(value="no track yet")
        ttk.Label(side, textvariable=self.track_var, justify="left", wraplength=210,
                  foreground="#555").pack(anchor="w", pady=(0, 8))
        self.readout_var = tk.StringVar(value="")
        ttk.Label(side, textvariable=self.readout_var, justify="left", wraplength=220,
                  font=("Menlo", 10)).pack(anchor="w", pady=4)
        ttk.Label(
            side,
            text="TARGET needs a peak that\npersists AND moves smoothly.\nThe cyan Kalman track is an\n"
                 "estimate, not a detection:\nit will draw a tentative\ntrack through noise.\n\n"
                 "Coherence below 0.5 means\ncancellation has nothing to\nwork with; a weak target\n"
                 "stays buried.",
            foreground="#b00020", justify="left",
        ).pack(anchor="w", pady=(10, 0))

    GLOBAL_FLOOR_THRESHOLD_DB = 12.0
    MAX_TRACK_LABELS = 4

    def _on_full_draw(self, _event):
        self._blit_ready = True

    def _cmap(self):
        cmap = matplotlib.colormaps[self.cmap_var.get()].copy()
        cmap.set_bad("black")
        return cmap

    def _on_cmap(self):
        if self.im is not None:
            self.im.set_cmap(self._cmap())
            self._blit_ready = False
            self.canvas.draw_idle()

    def _toggle_panel(self):
        """Give the map the full width, or bring the readout panel back."""
        if self.side.winfo_ismapped():
            self.side.pack_forget()
            self.panel_btn.configure(text="Show panel")
        else:
            self.side.pack(side="left", fill="y")
            self.panel_btn.configure(text="Hide panel")

    def _on_floor_toggle(self):
        rng = bool(self.cfar_var.get())
        self.control.floor = "range" if rng else "global"
        self.threshold_var.set(f"{dsp.CFAR_SNR_THRESHOLD_DB if rng else self.GLOBAL_FLOOR_THRESHOLD_DB:g}")
        self._read_threshold()

    def _read_threshold(self):
        try:
            self.control.snr_threshold_db = float(self.threshold_var.get())
        except ValueError:
            pass

    def _setup_axes(self, caf_res, lo_hz, scale, unit):
        self._blit_ready = False
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel(f"bistatic range -- excess path ({unit})")
        self.ax.set_ylabel("Doppler (Hz)")
        lam = dsp.C_M_S / lo_hz
        # Positive Doppler = approaching = excess path shrinking.
        self.sec = self.ax.secondary_yaxis(
            "right", functions=(lambda f: f * lam * 3.6, lambda v: v / (lam * 3.6)))
        self.sec.set_ylabel("bistatic closing rate (km/h)")
        self.im = None
        self.mask_im = None
        (self.peak_pt,) = self.ax.plot([], [], "o", ms=13, mfc="none", mec="white", mew=1.8)
        # Alive tracks from the multi-target track detector (orange squares).
        (self.track_pts,) = self.ax.plot([], [], "s", ms=16, mfc="none", mec="#ff9100", mew=2.2)
        self.track_txts = [self.ax.text(0, 0, "", color="#ff9100", fontsize=9, fontweight="bold",
                                        ha="left", va="bottom") for _ in range(self.MAX_TRACK_LABELS)]
        (self.trail_ln,) = self.ax.plot([], [], "-", color="#00e5ff", lw=1.5, alpha=0.8)
        (self.kf_pt,) = self.ax.plot([], [], "P", ms=11, color="#00e5ff", mec="black", mew=0.8)
        self.status_txt = self.ax.text(0.01, 0.99, "", transform=self.ax.transAxes, va="top",
                                       ha="left", color="white", fontsize=9, family="monospace",
                                       bbox=dict(facecolor="black", alpha=0.45, lw=0))

    def push(self, lf):
        """Render one LiveFrame. All processing and tracking happened in the
        worker; this only draws."""
        self._read_threshold()
        frame = lf.frame
        caf_res, mask_report, det, kst = frame.caf, frame.mask, frame.detection, lf.kf
        eligible = mask_report.mask
        cfar = lf.floor == "range"
        if cfar:
            # dB above each range bin's own floor -- the scale the detector
            # scores on. Scoring uses eligible cells only, but EVERY cell is
            # drawn: masked ones (direct path, zero-Doppler notch, edges) keep
            # their real values under the grey veil instead of going blank,
            # which is what made the first version look like data was cut.
            caf_db = 20 * np.log10(caf_res.magnitude + 1e-12)
            col_floor = np.median(caf_db, axis=0)
            ok = eligible.sum(axis=0) >= dsp.CFAR_MIN_CELLS
            for j in np.nonzero(ok)[0]:
                col_floor[j] = np.median(caf_db[eligible[:, j], j])
            caf_db = caf_db - col_floor[None, :]
            cbar_label = (f"dB above range-bin floor (threshold "
                          f"{self.control.snr_threshold_db:g} dB)")
        else:
            caf_db = 20 * np.log10(caf_res.magnitude + 1e-12)
            cbar_label = "dB (scaled to eligible bins)"
        dop = caf_res.doppler_hz
        rng_m = caf_res.range_m()
        scale, unit = (1e3, "km") if rng_m[-1] > 3000 else (1.0, "m")

        geom = (caf_db.shape, float(dop[0]), float(dop[-1]), float(rng_m[-1]), round(lf.lo_hz))
        new_axes = geom != self._geom
        if new_axes:
            self._setup_axes(caf_res, lf.lo_hz, scale, unit)
            self._geom = geom
        x0, x1 = _extent(rng_m / scale)
        y0, y1 = _extent(dop)
        extent = [x0, x1, y0, y1]

        try:
            span = max(5.0, float(self.span_var.get()))
        except ValueError:
            span = 30.0
        # Colour scale from ELIGIBLE bins only, so the direct-signal patch and
        # the illuminator's own structure cannot flatten everything else.
        if cfar:
            # Fixed scale: 0 = background, top = threshold + 10 dB. Noise stays
            # dark and only cells nearing the threshold light up, frame after
            # frame, instead of re-stretching 30 dB down from whatever peaked.
            vmax = self.control.snr_threshold_db + 10.0
            span = vmax
        else:
            vmax = float(np.nanmax(caf_db[eligible])) if eligible.any() else float(np.nanmax(caf_db))
        if self.im is None:
            self.im = self.ax.imshow(caf_db, aspect="auto", origin="lower", cmap=self._cmap(),
                                     extent=extent, vmin=vmax - span, vmax=vmax,
                                     interpolation="nearest")
            self.cbar = self.fig.colorbar(self.im, ax=self.ax, pad=0.12, label=cbar_label)
            rgba = np.zeros(caf_db.shape + (4,))
            self.mask_im = self.ax.imshow(rgba, aspect="auto", origin="lower", extent=extent,
                                          interpolation="nearest")
        else:
            self.im.set_data(caf_db)
            self.im.set_clim(vmax - span, vmax)
            self.cbar.set_label(cbar_label)
        rgba = np.zeros(caf_db.shape + (4,))
        if self.show_mask_var.get():
            rgba[~eligible] = (0.55, 0.55, 0.6, 0.55)
        self.mask_im.set_data(rgba)

        if det is not None:
            self.peak_pt.set_data([det.range_m / scale], [det.doppler_hz])
        else:
            self.peak_pt.set_data([], [])
        if kst.status != "none" and lf.trail:
            tr = np.array(lf.trail)
            self.trail_ln.set_data(tr[:, 0] / scale, tr[:, 1])
            self.kf_pt.set_data([kst.range_m / scale], [kst.doppler_hz])
            self.kf_pt.set_alpha(1.0 if kst.confirmed else 0.45)
        else:
            self.trail_ln.set_data([], [])
            self.kf_pt.set_data([], [])
        trk = lf.tracks or []
        self.track_pts.set_data([t["range_m"] / scale for t in trk], [t["doppler_hz"] for t in trk])
        for k, txt in enumerate(self.track_txts):
            if k < len(trk):
                t = trk[k]
                txt.set_position((t["range_m"] / scale, t["doppler_hz"] + 12))
                txt.set_text(f"T{k + 1} {t['snr_db']:.0f} dB")
            else:
                txt.set_text("")
        if new_axes:                   # keep the user's zoom otherwise
            self.ax.set_xlim(x0, x1)
            self.ax.set_ylim(y0, y1)
            self.toolbar.update()      # "Home" = this full view
        self.status_txt.set_text(f"frame {lf.index}  t={lf.t_rel:6.1f} s  "
                                 f"coh {frame.coherence.value:.2f}"
                                 + ("   POSSIBLE GAP: host fell behind the radio" if lf.gap_risk else ""))
        self.status_txt.set_color("#ff6b6b" if lf.gap_risk else "white")

        self.tracks_var.set(_tracks_text(trk))
        self.tracks_label.configure(bg="#c25e00" if trk else "#555")
        verdict = lf.verdict
        if verdict.confirmed:
            self.target_var.set("TARGET")
            self.target_label.configure(bg="#0a7a2f")
        else:
            self.target_var.set("clear")
            self.target_label.configure(bg="#555")
        self.track_var.set(verdict.reason)

        lines = [f"coherence: {frame.coherence.value:.3f}"]
        if frame.cancellation:
            lines.append(f"cancellation: {frame.cancellation.cancellation_db:.1f} dB")
        if det is not None:
            lines += [f"peak SNR: {det.snr_db:.1f} dB",
                      f"peak: {det.range_m:.0f} m, {det.doppler_hz:+.0f} Hz",
                      f"      {det.doppler_hz * dsp.C_M_S / lf.lo_hz * 3.6:+.0f} km/h closing"]
        else:
            lines.append("no eligible peak this frame")
        if kst.status != "none":
            lines += [f"Kalman ({kst.status}):",
                      f"  R  {kst.range_m:6.0f} +/- {kst.sigma_range_m:.0f} m",
                      f"  fd {kst.doppler_hz:+6.1f} +/- {kst.sigma_doppler_hz:.1f} Hz",
                      f"  {-kst.range_rate_m_s * 3.6:+.1f} km/h closing"]
        lines.append(f"eligible bins: {mask_report.eligible_fraction:.0%}")
        self.readout_var.set("\n".join(lines))
        self._render(cbar_label)

    def _render(self, cbar_label):
        """Blit the plot area when nothing outside it changed, else full draw."""
        clim = self.im.get_clim()
        stale = (not self._blit_ready or self._drawn_label != cbar_label
                 or self._drawn_clim is None
                 or max(abs(clim[0] - self._drawn_clim[0]), abs(clim[1] - self._drawn_clim[1])) > 3.0)
        if stale:
            self._drawn_clim, self._drawn_label = clim, cbar_label
            self.canvas.draw_idle()
            return
        self.im.set_clim(*self._drawn_clim)    # keep image and colour bar in agreement
        for artist in (self.im, self.mask_im, self.trail_ln, self.peak_pt, self.kf_pt,
                       self.track_pts, *self.track_txts, self.status_txt):
            self.ax.draw_artist(artist)
        self.canvas.blit(self.ax.bbox)


class TrackPanel(ttk.Frame):
    """Kalman track against time: range, Doppler, and SNR with coherence.

    Grey dots are every frame's raw peak, black dots the ones above the SNR
    threshold, the line the Kalman estimate (solid when confirmed, dotted
    while tentative) with a +/-2 sigma band. Vertical lines are your event
    marks -- which is what makes a pass readable afterwards: did the track
    appear when you pressed "target in", with the Doppler sign of the
    direction the car was going?
    """

    def __init__(self, parent, control):
        super().__init__(parent)
        self.control = control
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.fig = Figure(figsize=(8, 6.5), dpi=100)
        self.ax_r, self.ax_f, self.ax_s = self.fig.subplots(3, 1, sharex=True)
        self.fig.subplots_adjust(left=0.1, right=0.9, top=0.95, bottom=0.08, hspace=0.12)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

        side = ttk.Frame(body, padding=12)
        side.pack(side="left", fill="y")
        self.vars = {}
        for key, label, default in (("kf_sigma_accel", "Accel noise (m/s^2):", "4.0"),
                                    ("kf_confirm_hits", "Hits to confirm:", "3"),
                                    ("window_s", "Window (s):", "120")):
            ttk.Label(side, text=label).pack(anchor="w")
            v = tk.StringVar(value=default)
            ttk.Entry(side, textvariable=v, width=8).pack(anchor="w", pady=(0, 6))
            self.vars[key] = v
        ttk.Label(side, text="(first two apply on Start)", foreground="#555").pack(anchor="w")
        ttk.Button(side, text="Reset track", command=self.on_reset).pack(anchor="w", pady=10)
        self.readout_var = tk.StringVar(value="no track")
        ttk.Label(side, textvariable=self.readout_var, font=("Menlo", 10), justify="left",
                  wraplength=230).pack(anchor="w", pady=8)
        self.recs, self.events = [], []
        self._dirty = False
        self._last_draw = 0.0
        self.cursor = None          # t_rel of the frame being inspected, or None (following)

    def set_cursor(self, t):
        if t != self.cursor:
            self.cursor = t
            self._dirty = True

    def on_reset(self):
        self.control.reset_track = True

    def kalman_params(self):
        return dict(kf_sigma_accel=float(self.vars["kf_sigma_accel"].get()),
                    kf_confirm_hits=int(self.vars["kf_confirm_hits"].get()))

    def reset(self, events=()):
        self.recs, self.events = [], list(events)
        self._dirty = True

    def add(self, rec):
        self.recs.append(rec)
        if len(self.recs) > 20000:          # ~3 h at 2 frames/s; plots show a window
            del self.recs[:5000]
        self._dirty = True

    def add_event(self, ev):
        self.events.append(ev)
        self._dirty = True

    def redraw(self, force=False):
        if not self._dirty or (not force and time.time() - self._last_draw < 0.8):
            return
        self._dirty = False
        self._last_draw = time.time()
        try:
            window = float(self.vars["window_s"].get())
        except ValueError:
            window = 120.0
        recs = self.recs
        t_end = recs[-1]["t_rel"] if recs else 0.0
        if self.cursor is not None:          # inspecting: centre the window on it
            t_end = min(t_end, self.cursor + 0.25 * window)
        recs = [r for r in recs if t_end - window <= r["t_rel"] <= t_end]
        for ax in (self.ax_r, self.ax_f, self.ax_s):
            ax.clear()
            ax.grid(alpha=0.25)
        self.ax_r.set_ylabel("bistatic range (m)")
        self.ax_f.set_ylabel("Doppler (Hz)")
        self.ax_s.set_ylabel("peak SNR (dB)")
        self.ax_s.set_xlabel("time since Start (s)")
        if hasattr(self, "_ax_coh"):
            self._ax_coh.remove()
        self._ax_coh = self.ax_s.twinx()
        self._ax_coh.set_ylabel("coherence", color="#1f6feb")
        self._ax_coh.set_ylim(0, 1)

        if recs:
            t = np.array([r["t_rel"] for r in recs])
            thr = recs[-1]["snr_threshold_db"]
            has = np.array([r["det"] is not None for r in recs])
            dr = np.array([r["det"]["range_m"] if r["det"] else np.nan for r in recs])
            df = np.array([r["det"]["doppler_hz"] if r["det"] else np.nan for r in recs])
            ds = np.array([r["det"]["snr_db"] if r["det"] else np.nan for r in recs])
            above = has & (ds >= thr)
            for ax, y in ((self.ax_r, dr), (self.ax_f, df)):
                ax.plot(t[~above], y[~above], ".", color="#bbb", ms=4)
                ax.plot(t[above], y[above], ".", color="black", ms=5)
            self.ax_s.plot(t, ds, ".", color="#444", ms=4)
            self.ax_s.axhline(thr, color="#b00020", lw=1, ls="--")
            self._ax_coh.plot(t, [r["coherence"] for r in recs], "-", color="#1f6feb", lw=1)
            self._ax_coh.axhline(dsp.COHERENCE_GO_NOGO, color="#1f6feb", lw=0.8, ls=":")

            kf = [r["kf"] for r in recs]
            st = np.array([k["status"] for k in kf])
            kr = np.array([k["range_m"] if k["range_m"] is not None else np.nan for k in kf])
            kd = np.array([k["doppler_hz"] if k["doppler_hz"] is not None else np.nan for k in kf])
            sr = np.array([k["sigma_range_m"] if k["sigma_range_m"] is not None else np.nan for k in kf])
            sd = np.array([k["sigma_doppler_hz"] if k["sigma_doppler_hz"] is not None else np.nan
                           for k in kf])
            conf = np.isin(st, ("confirmed", "coasting"))
            tent = st == "tentative"
            for ax, y, s in ((self.ax_r, kr, sr), (self.ax_f, kd, sd)):
                ax.plot(t, np.where(conf, y, np.nan), "-", color="#00a3b5", lw=2)
                ax.plot(t, np.where(tent, y, np.nan), ":", color="#e08a00", lw=1.5)
                ax.fill_between(t, np.where(conf, y - 2 * s, np.nan),
                                np.where(conf, y + 2 * s, np.nan), color="#00a3b5", alpha=0.18)
            self.ax_s.set_xlim(max(0.0, t_end - window), max(t_end, 1.0))

            last = kf[-1]
            if last["status"] != "none":
                self.readout_var.set(
                    f"track #{last['track_id']} {last['status']}\n"
                    f"R   {last['range_m']:7.0f} +/- {last['sigma_range_m']:.0f} m\n"
                    f"fd  {last['doppler_hz']:+7.1f} +/- {last['sigma_doppler_hz']:.1f} Hz\n"
                    f"    {-last['range_rate_m_s'] * 3.6:+7.1f} km/h closing\n"
                    f"hits {last['hits']}  misses {last['misses']}")
            else:
                self.readout_var.set("no track")

        if self.cursor is not None:
            for ax in (self.ax_r, self.ax_f, self.ax_s):
                ax.axvline(self.cursor, color="#d62728", lw=1.5, ls="--")
        for ev in self.events:
            # Only marks inside the plotted window: drawing all of them cost
            # ~300 ms per redraw after 300 marks (measured 2026-10-06).
            if ev.get("kind") == "system" or not (t_end - window <= ev["t_rel"] <= t_end):
                continue
            tx = ev["t_rel"]
            colour = "#7a3cff" if ev.get("kind") == "burst" else "#0a7a2f"
            for ax in (self.ax_r, self.ax_f, self.ax_s):
                ax.axvline(tx, color=colour, lw=1, alpha=0.8)
            self.ax_r.annotate(ev["text"][:28], (tx, 1.0), xycoords=("data", "axes fraction"),
                               rotation=90, va="top", ha="right", fontsize=7, color=colour)
        self.canvas.draw_idle()


class CoherenceMeter(ttk.Frame):
    """Live inter-channel coherence -- field report rec 2, the go/no-go gate.

    This is the most useful thing on the Live Radar tab, and it is deliberately
    placed above the pretty plots. The 2026-09-19 session established that
    clutter cancellation tracks raw coherence directly, and that the highest-
    leverage fix available is aiming a more directive reference antenna. You
    cannot aim an antenna against a number that takes a capture-and-analyse
    cycle to see; you can aim it against this.
    """

    def __init__(self, parent):
        super().__init__(parent, padding=(10, 6))
        ttk.Label(self, text="Inter-channel coherence:",
                  font=("Menlo", 12, "bold")).pack(side="left")
        self.value_var = tk.StringVar(value="--")
        self.value_label = tk.Label(self, textvariable=self.value_var, font=("Menlo", 16, "bold"),
                                     fg="white", bg="#555", width=7)
        self.value_label.pack(side="left", padx=8)
        self.verdict_var = tk.StringVar(value="not streaming")
        tk.Label(self, textvariable=self.verdict_var, font=("Menlo", 11, "bold"),
                 width=10).pack(side="left")
        self.detail_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.detail_var, font=("Menlo", 10),
                  foreground="#555").pack(side="left", padx=8)
        self.history = []

    def reset(self):
        self.history.clear()
        self.value_var.set("--")
        self.verdict_var.set("starting...")
        self.detail_var.set("")

    def push(self, coh):
        go, headline, _detail = dsp.coherence_verdict(coh.value)
        self.history.append(coh.value)
        self.value_var.set(f"{coh.value:.3f}")
        # Colour by the same bands the CLI verdict uses, so the two agree.
        colour = ("#0a7a2f" if coh.value >= 0.7 else
                  "#a86414" if coh.value >= dsp.COHERENCE_GO_NOGO else "#b00020")
        self.value_label.configure(bg=colour)
        self.verdict_var.set(headline)
        detail = (f"best {max(self.history):.3f} | expect "
                  f"~{dsp.expected_cancellation_db(coh.value):.1f} dB cancellation")
        if coh.inflated_by_self_structure:
            detail += f" | ridge {coh.outside_value:.2f}@lag{coh.outside_lag:+d} = illuminator"
        self.detail_var.set(detail)


def _safe_label(text):
    return "".join(c if (c.isalnum() or c in "-_") else "-" for c in text.strip())[:40]


class LiveRadarTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.worker = None
        self.stop_event = None
        self.session = None
        self.control = LiveControl()
        self.queues = {"waterfall": queue.Queue(maxsize=1), "hist": queue.Queue(),
                       "coh": queue.Queue(maxsize=1), "status": queue.Queue(),
                       "track": queue.Queue()}

        controls = ttk.Frame(self, padding=8)
        controls.pack(fill="x")
        self.param_vars = {}
        # Settings read once at Start: disabled while a session or replay runs,
        # so the screen never shows a value that is not the one applied.
        self._start_only = []

        def field(parent_, label, key, default, width=10):
            ttk.Label(parent_, text=label).pack(side="left", padx=(10, 2))
            v = tk.StringVar(value=str(default))
            e = ttk.Entry(parent_, textvariable=v, width=width)
            e.pack(side="left")
            self._start_only.append(e)
            self.param_vars[key] = v

        self.start_btn = ttk.Button(controls, text="Start Live", command=self.on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(controls, text="Stop", command=self.on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=(6, 0))
        self.replay_btn = ttk.Button(controls, text="Replay capture...", command=self.on_replay)
        self.replay_btn.pack(side="left", padx=(6, 0))

        # Integration time (CPI) sets the Doppler resolution (1/CPI) and the
        # coherent gain. Measured 2026-09-29 on the gap-free parts of the
        # 09-28 captures with an injected car: each doubling added ~2.5-3.5 dB
        # of margin over the noise peaks (50 -> 400 ms: +7 to +9 dB). 200 ms is
        # the car default: a car accelerating at 2 m/s^2 smears over ~1
        # Doppler cell there, ~4 at 400 ms.
        ttk.Label(controls, text="Integration:").pack(side="left", padx=(10, 2))
        self.cpi_var = tk.StringVar(value="200 ms (5 Hz)")
        cpi = ttk.Combobox(controls, textvariable=self.cpi_var, width=13, state="readonly",
                           values=list(self.CPI_PRESETS))
        cpi.pack(side="left")
        cpi.bind("<<ComboboxSelected>>", lambda _e: self._on_cpi())
        self._start_only.append(cpi)
        field(controls, "= samples:", "frame_len", 2_000_000)
        field(controls, "Max Doppler (Hz):", "max_doppler_hz", 2000)
        field(controls, "Max delay (samples):", "max_delay_samples", 300)

        # Short range (cars, drones) is not a tuning preference -- it is a
        # different geometry. At 10 MSPS one delay bin is 30 m, so the aircraft
        # preset's 3-bin direct-path mask erases a short-range target outright,
        # and the 300-bin / +/-2000 Hz window searches 47x more bins than a car
        # can occupy. Ticking this rewrites the fields and switches the mask.
        self.short_range_var = tk.BooleanVar(value=False)
        sr = ttk.Checkbutton(controls, text="Short range (car/drone)",
                             variable=self.short_range_var,
                             command=self._on_short_range_toggle)
        sr.pack(side="left", padx=(12, 0))
        self._start_only.append(sr)

        self.short_range_note = ttk.Label(self, text="", foreground="#a8660d",
                                          wraplength=1100, justify="left",
                                          padding=(10, 2))
        self.short_range_note.pack(fill="x")

        cancel_row = ttk.Frame(self, padding=(8, 0))
        cancel_row.pack(fill="x")
        ttk.Label(cancel_row, text="Clutter cancellation:").pack(side="left")
        self.cancel_var = tk.StringVar(value="eca-b")
        w = ttk.Combobox(cancel_row, textvariable=self.cancel_var, width=8, state="readonly",
                         values=["eca-b", "clean", "none"])
        w.pack(side="left", padx=(4, 12))
        self._start_only.append(w)
        ttk.Label(cancel_row, text="Taps:").pack(side="left")
        self.param_vars["taps"] = tk.StringVar(value="64")
        w = ttk.Entry(cancel_row, textvariable=self.param_vars["taps"], width=6)
        w.pack(side="left")
        self._start_only.append(w)
        ttk.Label(cancel_row, text="Batches:").pack(side="left", padx=(10, 2))
        self.param_vars["batches"] = tk.StringVar(value="8")
        w = ttk.Entry(cancel_row, textvariable=self.param_vars["batches"], width=6)
        w.pack(side="left")
        self._start_only.append(w)
        # Opt-in: on 2026-09/10 recordings it never helped (0 to -3 dB on an
        # injected echo) -- the repeating part IS the illumination when the
        # cell is quiet, and absent when it is busy. Here to try on replays.
        self.condition_ref_var = tk.BooleanVar(value=False)
        w = ttk.Checkbutton(cancel_row, variable=self.condition_ref_var,
                            text="Remove repeating LTE signal from reference (test; cost 0-3 dB "
                                 "on 2026-10 data)")
        w.pack(side="left", padx=(12, 0))
        self._start_only.append(w)

        # --- field recording: everything needed to improve this at home -----
        rec_row = ttk.LabelFrame(self, text="Field recording", padding=(8, 4))
        rec_row.pack(fill="x", padx=8, pady=(6, 0))
        self.record_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(rec_row, text="Record raw I/Q", variable=self.record_var,
                        command=self._on_record_toggle).pack(side="left")
        ttk.Label(rec_row, text="every").pack(side="left", padx=(4, 2))
        self.record_every_var = tk.StringVar(value="4")
        w = ttk.Entry(rec_row, textvariable=self.record_every_var, width=3)
        w.pack(side="left")
        self._start_only.append(w)
        ttk.Label(rec_row, text="frames").pack(side="left", padx=(2, 0))
        # The webcam films the scene into <session>/camera/ on the radar's own
        # clock: on 2026-10-07 that video is what confirmed the bus and truck.
        self.webcam_var = tk.BooleanVar(
            value=os.environ.get("PCR_WEBCAM_SOURCE", "camera") != "off")
        w = ttk.Checkbutton(rec_row, text="Webcam", variable=self.webcam_var)
        w.pack(side="left", padx=(10, 0))
        self._start_only.append(w)
        ttk.Label(rec_row, text="Session label:").pack(side="left", padx=(10, 2))
        self.label_var = tk.StringVar(value="")
        ttk.Entry(rec_row, textvariable=self.label_var, width=12).pack(side="left")
        ttk.Label(rec_row, text="Note:").pack(side="left", padx=(12, 2))
        self.note_var = tk.StringVar(value="")
        note_entry = ttk.Entry(rec_row, textvariable=self.note_var, width=30)
        note_entry.pack(side="left")
        note_entry.bind("<Return>", lambda _e: self.on_mark())
        self.mark_btns = [ttk.Button(rec_row, text="Mark", command=self.on_mark),
                          ttk.Button(rec_row, text="Target IN",
                                     command=lambda: self.on_mark("TARGET IN")),
                          ttk.Button(rec_row, text="Target OUT",
                                     command=lambda: self.on_mark("TARGET OUT"))]
        for b in self.mark_btns:
            b.pack(side="left", padx=(4, 0))
        ttk.Label(rec_row, text="Burst (s):").pack(side="left", padx=(14, 2))
        # 5 s: at the ~8.5 MSPS this laptop reads (2026-09-28), a burst stays
        # gap-free for ~4.5 s even with the deep capture queue.
        self.burst_var = tk.StringVar(value="5")
        ttk.Entry(rec_row, textvariable=self.burst_var, width=5).pack(side="left")
        self.burst_btn = ttk.Button(rec_row, text="Burst capture", command=self.on_burst)
        self.burst_btn.pack(side="left", padx=(4, 0))
        self._set_session_buttons(False)

        self.status_var = tk.StringVar(value="Not streaming.")
        ttk.Label(self, textvariable=self.status_var, font=("Menlo", 11)).pack(anchor="w", padx=12)
        self.session_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.session_var, font=("Menlo", 10),
                  foreground="#555").pack(anchor="w", padx=12)
        self.camera_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.camera_var, font=("Menlo", 10),
                  foreground="#555").pack(anchor="w", padx=12)

        self.coherence_meter = CoherenceMeter(self)
        self.coherence_meter.pack(fill="x", padx=6, pady=(4, 0))

        # Detector + track state, visible from every view: only the visible
        # plot is redrawn, so the Range-Doppler side panel cannot be the only
        # place TARGET shows.
        det_row = ttk.Frame(self, padding=(10, 2))
        det_row.pack(fill="x")
        self.target_mini_var = tk.StringVar(value="--")
        self.target_mini = tk.Label(det_row, textvariable=self.target_mini_var, width=8,
                                    font=("Menlo", 13, "bold"), fg="white", bg="#555")
        self.target_mini.pack(side="left")
        self.tracks_mini_var = tk.StringVar(value="--")
        self.tracks_mini = tk.Label(det_row, textvariable=self.tracks_mini_var, width=10,
                                    font=("Menlo", 13, "bold"), fg="white", bg="#555")
        self.tracks_mini.pack(side="left", padx=(6, 0))
        self.det_line_var = tk.StringVar(value="")
        ttk.Label(det_row, textvariable=self.det_line_var, font=("Menlo", 10)).pack(
            side="left", padx=8)

        self._build_transport()

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.waterfall_panel = WaterfallPanel(nb, app.cfg.roles)
        self.rd_panel = RangeDopplerPanel(nb, self.control)
        self.track_panel = TrackPanel(nb, self.control)
        nb.add(self.rd_panel, text="Range-Doppler")
        nb.add(self.track_panel, text="Track (Kalman)")
        nb.add(self.waterfall_panel, text="Waterfall")
        self.view_nb = nb
        self._latest_lf = None
        nb.bind("<<NotebookTabChanged>>", lambda _e: self._draw_visible(force=True))

        # Hands-free marking during a pass: Cmd (or Ctrl) + I / O / K / B.
        for mod in ("Command", "Control"):
            try:                          # "Command" exists only on macOS Tk
                app.bind_all(f"<{mod}-i>", lambda _e: self.on_mark("TARGET IN"))
                app.bind_all(f"<{mod}-o>", lambda _e: self.on_mark("TARGET OUT"))
                app.bind_all(f"<{mod}-k>", lambda _e: self.on_mark())
                app.bind_all(f"<{mod}-b>", lambda _e: self.on_burst())
            except tk.TclError:
                pass

        # Cars are the target class now (CLAUDE.md, 2026-09-21), so the GUI
        # opens in short-range mode; untick it for the aircraft window.
        self.short_range_var.set(True)
        self._on_short_range_toggle()
        self._saved_search = ("2000", "300", "8")
        self._on_cpi()

    # -- transport: pause, step, scrub (live and replay) ------------------------
    HIST_MAX = 1500          # frames kept for scrubbing (~25-100 kB each at short range)
    HIST_MAX_BYTES = 1e9     # ...and at most ~1 GB of them (long-range CAFs are MBs)

    def _build_transport(self):
        """Video-style controls over the frames seen so far.

        Every processed frame goes into self.hist (slimmed: no raw signal).
        Following = showing the newest frame as it arrives. Pausing freezes
        the display at a frame; in a REPLAY it also pauses the worker, and
        stepping past the newest processed frame asks the worker for exactly
        that many more. In LIVE mode the radio, recording and trackers keep
        running while you look back -- only the display is frozen.
        """
        self.hist, self.hist_pos, self._pending = [], None, None
        self.replay_total = None
        self._scrub_guard = False
        tr = ttk.Frame(self, padding=(8, 2))
        tr.pack(fill="x")
        for text, cmd in (("|\u25c0", self.on_first), ("\u25c0", lambda: self.on_step(-1))):
            ttk.Button(tr, text=text, width=3, command=cmd).pack(side="left")
        self.play_btn = ttk.Button(tr, text="Pause", width=6, command=self.on_play_pause)
        self.play_btn.pack(side="left", padx=2)
        for text, cmd in (("\u25b6", lambda: self.on_step(+1)), ("\u25b6|", self.on_newest)):
            ttk.Button(tr, text=text, width=3, command=cmd).pack(side="left")
        self.scrub = ttk.Scale(tr, from_=0, to=1, orient="horizontal", command=self._on_scrub)
        self.scrub.pack(side="left", fill="x", expand=True, padx=8)
        self.pos_var = tk.StringVar(value="no frames yet")
        ttk.Label(tr, textvariable=self.pos_var, font=("Menlo", 10), width=26).pack(side="left")
        ttk.Label(tr, text="Replay speed:").pack(side="left", padx=(8, 2))
        self.speed_var = tk.StringVar(value="1x")
        sp = ttk.Combobox(tr, textvariable=self.speed_var, width=5, state="readonly",
                          values=["0.25x", "0.5x", "1x", "2x", "4x", "max"])
        sp.pack(side="left")
        sp.bind("<<ComboboxSelected>>", lambda _e: self._apply_speed())
        top = self.winfo_toplevel()
        top.bind("<Left>", lambda e: self._key(e, lambda: self.on_step(-1)), add="+")
        top.bind("<Right>", lambda e: self._key(e, lambda: self.on_step(+1)), add="+")
        top.bind("<space>", lambda e: self._key(e, self.on_play_pause), add="+")

    def _key(self, event, action):
        """Keyboard transport, except while typing in a field."""
        if isinstance(self.focus_get(), (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)):
            return None
        if not self.hist:
            return None
        action()
        return "break"

    def _apply_speed(self):
        v = self.speed_var.get()
        self.control.replay_speed = 0.0 if v == "max" else float(v.rstrip("x"))

    def _replaying(self):
        return self.worker is not None and self.worker.replay is not None

    def _worker_alive(self):
        return self.worker is not None and self.worker.is_alive()

    def _freeze(self):
        """Stop following; in a replay, also stop the worker advancing."""
        if self.hist_pos is None and self.hist:
            self.hist_pos = len(self.hist) - 1
        if self._replaying():
            self.control.paused = True
        self.play_btn.configure(text="Play")

    def on_play_pause(self):
        playing = self.hist_pos is None and not (self._replaying() and self.control.paused)
        if playing:
            self._freeze()
        else:
            self.hist_pos, self._pending = None, None
            self.control.step = 0
            self.control.paused = False
            self.play_btn.configure(text="Pause")
            if self.hist:
                self._show(len(self.hist) - 1)

    def on_step(self, delta):
        if not self.hist:
            return
        self._freeze()
        target = self.hist_pos + delta
        if target >= len(self.hist):
            if self._replaying() and self._worker_alive():
                self.control.step += target - len(self.hist) + 1
                self._pending = target               # shown when it arrives
            target = len(self.hist) - 1
        self.hist_pos = max(0, target)
        self._show(self.hist_pos)

    def on_first(self):
        if self.hist:
            self._freeze()
            self.hist_pos = 0
            self._show(0)

    def on_newest(self):
        """Jump to the newest frame and follow it (a paused replay stays paused)."""
        if self.hist:
            self.hist_pos = None
            self.play_btn.configure(text="Play" if (self._replaying() and self.control.paused)
                                    else "Pause")
            self._show(len(self.hist) - 1)

    def _on_scrub(self, value):
        if self._scrub_guard or not self.hist:
            return
        i = int(round(float(value)))
        self._freeze()
        if i >= len(self.hist) and self._replaying() and self._worker_alive():
            self.control.step += i - len(self.hist) + 1   # run forward to it
            self._pending = i
            i = len(self.hist) - 1
        self.hist_pos = min(max(0, i), len(self.hist) - 1)
        self._show(self.hist_pos)

    def _show(self, i):
        """Display history frame i everywhere it appears."""
        lf = self.hist[i]
        self._latest_lf = lf
        self._update_detect_row(lf)
        view = self.view_nb.index("current")
        if view == 0:
            self.rd_panel.push(lf)
        self.track_panel.set_cursor(None if self.hist_pos is None else lf.t_rel)
        if view == 1:
            self.track_panel.redraw(force=True)
        total = self.replay_total or len(self.hist)
        self._scrub_guard = True
        self.scrub.configure(to=max(1, total - 1))
        self.scrub.set(i)
        self._scrub_guard = False
        tag = "live" if self.hist_pos is None else "paused"
        self.pos_var.set(f"frame {i + 1}/{total}  t={lf.t_rel:7.2f} s  {tag}")

    def _hist_append(self, lf):
        self.hist.append(lf)
        # Capped by bytes as well as frames: a wide window's CAF is ~1-5 MB.
        per = lf.frame.caf.magnitude.nbytes + lf.frame.mask.mask.nbytes
        cap = max(100, min(self.HIST_MAX, int(self.HIST_MAX_BYTES // max(per, 1))))
        if len(self.hist) > cap:
            drop = max(1, min(100, cap // 10))
            del self.hist[:drop]
            if self.hist_pos is not None:
                self.hist_pos = max(0, self.hist_pos - drop)

    # -- settings -----------------------------------------------------------
    #: integration presets: label -> (seconds, raw I/Q recorded every Nth frame)
    #: 800 ms added 2026-10-04: on gap-free B210 data, 400-800 ms gave a real
    #: (Doppler-drifting) car +1.5..2.5 dB of margin over 200 ms; 1.6 s smears it.
    CPI_PRESETS = {"50 ms (20 Hz)": (0.05, 1), "100 ms (10 Hz)": (0.10, 1),
                   "200 ms (5 Hz)": (0.20, 4), "400 ms (2.5 Hz)": (0.40, 8),
                   "800 ms (1.25 Hz)": (0.80, 16)}

    def _on_cpi(self):
        """Apply an integration preset: frame length, raw-recording interval
        (a 200 ms frame is 16 MB -- every frame would be ~150 GB/hour), and the
        short-range ECA-B batch cap, which depends on the frame length."""
        secs, every = self.CPI_PRESETS[self.cpi_var.get()]
        self.param_vars["frame_len"].set(str(int(round(secs * self.app.cfg.sample_rate))))
        self.record_every_var.set(str(every))
        if self.short_range_var.get():
            self.param_vars["batches"].set(str(self._short_range_batches()))
            self._refresh_short_range_note()

    def _on_short_range_toggle(self):
        """Rewrite the search fields so what is applied is what is displayed.

        The fields stay editable -- this sets a starting point, it does not
        lock them -- but leaving the aircraft numbers visible while silently
        applying short-range ones would be the kind of mismatch between the
        printed and the actual settings this project keeps getting bitten by.
        """
        g = self.param_vars
        if self.short_range_var.get():
            self._saved_search = (g["max_doppler_hz"].get(), g["max_delay_samples"].get(),
                                  g["batches"].get())
            g["max_doppler_hz"].set(str(int(dsp.SHORT_RANGE_SEARCH["max_doppler_hz"])))
            g["max_delay_samples"].set(str(int(dsp.SHORT_RANGE_SEARCH["max_delay_samples"])))
            g["batches"].set(str(self._short_range_batches()))
        else:
            saved = getattr(self, "_saved_search", ("2000", "300", "8"))
            g["max_doppler_hz"].set(saved[0])
            g["max_delay_samples"].set(saved[1])
            g["batches"].set(saved[2])
        self._refresh_short_range_note()

    def _short_range_batches(self):
        """ECA-B batches that cannot cancel or mirror a car's Doppler."""
        try:
            n = int(self.param_vars["frame_len"].get())
        except ValueError:
            n = 500_000
        return dsp.eca_b_max_batches(n, self.app.cfg.sample_rate,
                                     dsp.SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"])

    def _refresh_short_range_note(self):
        """Say plainly what this geometry can and cannot see, in km/h."""
        if not hasattr(self, "short_range_note"):
            return
        if not self.short_range_var.get():
            self.short_range_note.config(text="")
            return
        cfg = self.app.cfg
        notch = dsp.SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"]
        floor_kmh = dsp.speed_for_doppler_m_s(notch, cfg.lo) * 3.6
        self.short_range_note.config(
            text=(f"Short range: 1 delay bin = {dsp.delay_bin_m(cfg.sample_rate):.0f} m; "
                  f"targets slower than {floor_kmh:.0f} km/h are inside the "
                  f"{notch:.0f} Hz clutter notch and cannot be seen. ECA-B batches "
                  f"capped at {self._short_range_batches()} so the canceller cannot eat or "
                  f"mirror a slow car's Doppler. Park the target AWAY from the illuminator "
                  f"direction: backscatter doubles excess path and drops it further down "
                  f"the ambiguity skirt."))

    def _read_params(self):
        g = self.param_vars
        # No n_doppler field: the CAF's Doppler grid is an FFT of the frame, so
        # its resolution is 1/CIT and its bin count follows from frame length.
        p = dict(
            frame_len=int(g["frame_len"].get()),
            max_doppler_hz=float(g["max_doppler_hz"].get()),
            max_delay_samples=int(g["max_delay_samples"].get()),
            cancel=None if self.cancel_var.get() == "none" else self.cancel_var.get(),
            taps=int(g["taps"].get()),
            batches=int(g["batches"].get()),
            wf_nperseg=256,
            short_range=bool(self.short_range_var.get()),
            condition_ref=bool(self.condition_ref_var.get()),
            label=_safe_label(self.label_var.get()),
            webcam=bool(self.webcam_var.get()),
        )
        if p["short_range"] and p["cancel"] == "eca-b":
            cap = self._short_range_batches()
            if p["batches"] > cap:
                p["batches"] = cap
                g["batches"].set(str(cap))     # displayed == applied
        p.update(self.track_panel.kalman_params())
        return p

    def _set_start_only(self, enabled):
        for w in self._start_only:
            w.state(["!disabled"] if enabled else ["disabled"])

    def _set_session_buttons(self, live):
        for b in self.mark_btns:
            b.configure(state="normal" if live else "disabled")
        self.burst_btn.configure(state="normal" if live and self.worker is not None
                                 and self.worker.replay is None else "disabled")

    def _on_record_toggle(self):
        self.control.record_iq = bool(self.record_var.get())
        if self.session is not None:
            self.session.mark("raw I/Q recording " +
                              ("ON" if self.control.record_iq else "OFF"), kind="system")

    # -- start / stop / replay -------------------------------------------------
    def _start(self, replay=None):
        try:
            params = self._read_params()
        except ValueError as e:
            messagebox.showerror("Input error", str(e))
            return
        if replay is None and not self.app.hw_busy.try_acquire("Live Radar"):
            messagebox.showwarning("Hardware busy", f"Board is busy with '{self.app.hw_busy.label}'.")
            return
        self.control.record_iq = bool(self.record_var.get())
        try:
            self.control.record_every = max(1, int(self.record_every_var.get()))
        except ValueError:
            self.control.record_every = 1
        self.control.burst = None
        self.control.reset_track = False
        self.control.paused, self.control.step = False, 0
        self._apply_speed()
        self.hist, self.hist_pos, self._pending = [], None, None
        self.replay_total = None
        self.play_btn.configure(text="Pause")
        self.stop_event = threading.Event()
        self.coherence_meter.reset()
        for q in self.queues.values():
            while not q.empty():
                q.get_nowait()
        self.track_panel.reset(replay.events() if replay is not None else ())
        self.camera_var.set("camera: starting..." if replay is None and params.get("webcam")
                            else "")
        self.worker = LiveStreamWorker(self.app.cfg, params, self.queues,
                                       self.stop_event, self.control, replay=replay)
        self.worker.start()
        self._set_start_only(False)
        self.start_btn.configure(state="disabled")
        self.replay_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set("Starting..." if replay is None
                            else f"Replaying {replay.dir} ({len(replay)} frames) ...")
        self.after(100, self.poll)

    def on_start(self):
        self._start()

    def on_replay(self, capture_dir=None):
        """Play a recorded capture through the same display and trackers."""
        if capture_dir is None:
            capture_dir = filedialog.askdirectory(
                title="Choose a capture directory (live_*, burst_*, capture_*)",
                initialdir=os.path.abspath(self.app.cfg.outdir))
        if not capture_dir:
            return
        try:
            n = int(self.param_vars["frame_len"].get())
            replay = live_session.CaptureReplay(capture_dir, frame_len=n)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Replay", f"Cannot replay {capture_dir}:\n{e}")
            return
        if replay.meta.get("frames"):
            self.param_vars["frame_len"].set(str(replay.frame_len))   # frames are fixed
        self._start(replay=replay)

    def on_stop(self):
        if self.stop_event is not None:
            self.stop_event.set()
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Stopping...")

    def on_mark(self, text=None):
        if self.session is None:
            return
        text = text or self.note_var.get().strip() or "mark"
        ev = self.session.mark(text)
        self.track_panel.add_event(ev)
        if text == self.note_var.get().strip():
            self.note_var.set("")
        self.session_var.set(f"marked at t={ev['t_rel']:.1f} s: {text}")

    def on_burst(self):
        if self.session is None or self.worker is None or self.worker.replay is not None:
            return                       # the keyboard shortcut bypasses the disabled button
        try:
            seconds = float(self.burst_var.get())
        except ValueError:
            messagebox.showerror("Burst", "Burst length must be a number of seconds.")
            return
        if seconds > bu.RELIABLE_CAPTURE_SECONDS:
            messagebox.showerror(
                "Burst", f"Keep bursts at or under {bu.RELIABLE_CAPTURE_SECONDS:g} s -- longer "
                         "captures failed twice on 2026-09-19. Take several instead.")
            return
        self.control.burst = (seconds, _safe_label(self.label_var.get()))
        self.burst_btn.configure(state="disabled")

    # -- GUI loop --------------------------------------------------------------
    def _free_gb(self):
        try:
            return shutil.disk_usage(os.path.abspath(self.app.cfg.outdir)).free / 1e9
        except OSError:
            return float("nan")

    def poll(self):
        q = self.queues
        try:
            while True:
                kind, payload = q["status"].get_nowait()
                if kind == "configured":
                    self.status_var.set(f"Streaming: LO {payload['lo_hz']/1e6:.3f} MHz, "
                                         f"fs {payload['sample_rate_hz']/1e6:.2f} MSPS")
                elif kind == "session":
                    self.session = payload
                    self._set_session_buttons(True)
                    self.session_var.set(f"Session: {payload.dir}")
                    if self.worker is not None and self.worker.replay is None:
                        self._supervisor_state(live=True)
                        note = gui_supervisor.restart_note()
                        if note:
                            self.session.mark(f"relaunched by the supervisor: {note}",
                                              kind="system")
                elif kind == "rate":
                    base = self.status_var.get().split(" | ")[0]
                    rec = ""
                    if self.worker is not None and self.worker.replay is None:
                        rec = (f" | recorded {payload['recorded_frames']} frames, "
                               f"{payload['recorded_bytes'] / 1e9:.2f} GB"
                               f" | {self._free_gb():.0f} GB free")
                    gaps = payload.get("gap_frames", 0)
                    gap = f" | {gaps} POSSIBLE-GAP frames" if gaps else ""
                    self.status_var.set(f"{base} | {payload['fps']:.2f} frames/s | "
                                        f"frame {payload['frames']}{rec}{gap}")
                elif kind == "burst":
                    self.status_var.set(payload)
                elif kind == "burst_done":
                    self.session_var.set(payload)
                    self._set_session_buttons(True)
                elif kind == "webcam":
                    self.camera_var.set(payload)
                elif kind == "warning":         # persistent: not overwritten by frames/s
                    self.session_var.set(payload)
                elif kind == "disk_low":
                    self.record_var.set(False)
                    self.session_var.set(f"RAW I/Q RECORDING STOPPED: only {payload / 1e9:.1f} GB "
                                         "free. Bursts and the per-frame log continue.")
                elif kind == "replay_total":
                    self.replay_total = int(payload)
                elif kind == "replay_end":
                    self.session_var.set("Replay finished.")
                elif kind == "error":
                    messagebox.showerror("Live Radar error", payload)
                    if self.session is None and not (self.worker and self.worker.is_alive()):
                        self._finish()
                        return
                elif kind == "stopped":
                    self._finish(payload)
                    return
        except queue.Empty:
            pass

        view = self.view_nb.index("current")
        try:
            f0, p0_db, p1_db = q["waterfall"].get_nowait()
            self.waterfall_panel.push(f0, p0_db, p1_db, draw=(view == 2))
        except queue.Empty:
            pass
        try:
            self.coherence_meter.push(q["coh"].get_nowait())
        except queue.Empty:
            pass
        try:
            while True:
                self.track_panel.add(q["track"].get_nowait())
        except queue.Empty:
            pass
        new = 0
        try:
            while True:
                self._hist_append(q["hist"].get_nowait())
                new += 1
        except queue.Empty:
            pass
        if new:
            if self.hist_pos is None:                       # following: newest only
                self._show(len(self.hist) - 1)
            elif self._pending is not None and self._pending < len(self.hist):
                self.hist_pos, self._pending = self._pending, None
                self._show(self.hist_pos)
            else:                                           # paused: just extend the bar
                self._scrub_guard = True
                self.scrub.configure(to=max(1, (self.replay_total or len(self.hist)) - 1))
                self._scrub_guard = False
        if view == 1 and self.hist_pos is None:
            self.track_panel.redraw()
        # 60 ms: frames now arrive several times a second; 150 ms capped it
        self.after(60, self.poll)

    def _draw_visible(self, force=False):
        """Bring the newly selected view up to date (hidden ones skip drawing:
        the Range-Doppler map and waterfall cost ~85 and ~36 ms a frame)."""
        view = self.view_nb.index("current")
        if view == 0 and self._latest_lf is not None:
            self.rd_panel.push(self._latest_lf)
        elif view == 1:
            self.track_panel.redraw(force=force)
        elif view == 2:
            self.waterfall_panel.draw()

    def _update_detect_row(self, lf):
        v, k = lf.verdict, lf.kf
        self.rd_panel._read_threshold()
        self.target_mini_var.set("TARGET" if v.confirmed else "clear")
        self.target_mini.configure(bg="#0a7a2f" if v.confirmed else "#555")
        trk = lf.tracks or []
        self.tracks_mini_var.set(f"TRACKS {len(trk)}" if trk else "no tracks")
        self.tracks_mini.configure(bg="#c25e00" if trk else "#555")
        kal = (f"Kalman {k.status}: {k.range_m:.0f} m, {k.doppler_hz:+.0f} Hz, "
               f"{-k.range_rate_m_s * 3.6:+.0f} km/h closing"
               if k.status != "none" else "Kalman: no track")
        tl = ("   |   " + _tracks_text(trk).replace("\n", "; ")) if trk else ""
        self.det_line_var.set(f"{kal}   |   {v.reason}{tl}")

    def _supervisor_state(self, live):
        """Tell the crash supervisor (gui_supervisor.py) whether a live radio
        session is running and how to resume it. A no-op when unsupervised."""
        if not live:
            gui_supervisor.write_state(live=False)
            return
        g = self.param_vars
        state = {"live": True, "label": _safe_label(self.label_var.get()) or None,
                 "webcam": bool(self.webcam_var.get()),
                 "uri": self.app.cfg.uri, "short_range": bool(self.short_range_var.get()),
                 "session_dir": self.session.dir if self.session is not None else None}
        try:
            state["max_delay"] = int(g["max_delay_samples"].get())
            state["max_doppler"] = float(g["max_doppler_hz"].get())
            ms = int(g["frame_len"].get()) / self.app.cfg.sample_rate * 1000
            if _cpi_preset(round(ms)) is not None:      # only a preset can be passed back
                state["cpi_ms"] = round(ms)
        except ValueError:
            pass
        gui_supervisor.write_state(**state)

    def _finish(self, session_dir=None):
        self._supervisor_state(live=False)
        was_replay = self.worker is not None and self.worker.replay is not None
        try:                                    # frames still queued at stop
            while True:
                self._hist_append(self.queues["hist"].get_nowait())
        except queue.Empty:
            pass
        if self.hist:
            self._show(len(self.hist) - 1 if self.hist_pos is None else self.hist_pos)
        self.track_panel.redraw(force=True)
        self._set_start_only(True)
        self.start_btn.configure(state="normal")
        self.replay_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.session = None
        self._set_session_buttons(False)
        self.status_var.set("Stopped.")
        if session_dir:
            self.session_var.set(f"Saved session: {session_dir}")
        if not was_replay:
            self.app.hw_busy.release()

    def shutdown(self):
        self._supervisor_state(live=False)
        if self.stop_event is not None:
            self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=5)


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
        self.calibration_tab = CalibrationTab(nb, self)
        nb.add(self.calibration_tab, text="Calibration")
        self.config_tab = ConfigTab(nb, self)
        nb.add(self.config_tab, text="Configure")
        self.diagnostics_tab = DiagnosticsTab(nb, self)
        nb.add(self.diagnostics_tab, text="Diagnostics")
        self.live_tab = LiveRadarTab(nb, self)
        nb.add(self.live_tab, text="Live Radar")
        self.notebook = nb
        # Calibration first: it's the thing to do on arriving at a site, and
        # it leaves every other tab correctly configured.
        nb.select(1)

        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def apply_calibration(self, results):
        """Write calibration results into the live config, the UI, and session.json.

        "The settings set themselves" means all three: the in-memory config the
        other tabs read, the entry boxes you can see, and the file the CLI
        reads -- otherwise you finish a calibration and still have to retype
        the numbers somewhere.
        """
        cfg = self.cfg
        cfg.lo = float(results["lo"])
        cfg.gain0 = float(results["gain0"])
        cfg.gain1 = float(results["gain1"])
        cfg.roles = results["roles"]

        session = {
            "lo": cfg.lo, "gain0": cfg.gain0, "gain1": cfg.gain1,
            "sample_rate": cfg.sample_rate, "rf_bandwidth": cfg.rf_bandwidth,
            "channel_roles": cfg.roles.to_dict(),
            "uri": cfg.uri, "board": bu.board_backend(cfg.uri),
            "calibrated": datetime.datetime.now().isoformat(),
            # replaces any hand-written note about earlier gains (save_session merges)
            "gains_note": f"guided calibration {datetime.date.today().isoformat()}",
        }
        for key in ("operating_coherence", "best_coherence", "calibration_coherence",
                    "drift_deg_s", "residual_deg", "self_ambiguity_hot_bins"):
            if key in results:
                session[key] = results[key]
        bu.save_session(cfg.outdir, session)
        self.refresh_from_config()

    def refresh_from_config(self):
        """Push cfg values into every entry box that mirrors them."""
        cfg = self.cfg
        for key, value in (("lo", cfg.lo), ("gain0", cfg.gain0), ("gain1", cfg.gain1),
                           ("sample_rate", cfg.sample_rate),
                           ("rf_bandwidth", cfg.rf_bandwidth), ("uri", cfg.uri)):
            var = self.config_tab.vars.get(key)
            if var is not None:
                var.set(str(value))
        self.config_tab.board_var.set(self.config_tab._board_for(cfg.uri))
        self.config_tab.relabel_gain_rows()
        for panel in self.diagnostics_tab.panels:
            var = panel.param_vars.get("lo")
            if var is not None:
                var.set(str(cfg.lo))
        self.live_tab.waterfall_panel.roles = cfg.roles

    def on_close(self):
        if getattr(self, "_closing", False):    # a second Quit / signal while closing
            return
        self._closing = True
        self.live_tab.shutdown()
        self.calibration_tab.shutdown()
        self.destroy()


def _cpi_preset(ms):
    """The Live tab's CPI preset label for `ms` milliseconds, or None."""
    for label, (secs, _every) in LiveRadarTab.CPI_PRESETS.items():
        if int(round(secs * 1000)) == int(ms):
            return label
    return None


def main():
    import argparse
    ap = argparse.ArgumentParser(description="LibreSDR / B210 passive radar GUI")
    ap.add_argument("--uri", help="radio URI for this run: ip:192.168.3.1 (LibreSDR) or "
                                  "uhd:type=b200 (B210 Kintex-7). Default: session.json's board")
    ap.add_argument("--live", action="store_true",
                    help="open the Live Radar tab and start streaming immediately")
    ap.add_argument("--max-delay", type=int, help="Live: max delay bins (30 m each)")
    ap.add_argument("--max-doppler", type=float, help="Live: Doppler half-span, Hz")
    ap.add_argument("--label", default="", help="Live: session label")
    ap.add_argument("--long-range", action="store_true",
                    help="Live: start in the long-range (aircraft) window instead of short "
                         "range -- 300 delay bins, +/-2000 Hz, 8 ECA-B batches; "
                         "--max-delay/--max-doppler still override")
    ap.add_argument("--cpi-ms", type=int,
                    help="Live: integration time per frame, one of the presets "
                         f"({', '.join(str(int(s * 1000)) for s, _ in LiveRadarTab.CPI_PRESETS.values())})")
    ap.add_argument("--no-webcam", action="store_true",
                    help="Live: do not film the scene with the webcam (on by default; "
                         "recorded into <session>/camera/, see webcam.py)")
    ap.add_argument("--no-supervise", action="store_true",
                    help="run the GUI in this process only (no crash supervisor). By default "
                         "a small parent process relaunches a live session that dies "
                         "with the process -- see gui_supervisor.py")
    args = ap.parse_args()
    if args.cpi_ms is not None and _cpi_preset(args.cpi_ms) is None:
        ap.error(f"--cpi-ms {args.cpi_ms}: not a preset")
    if not args.no_supervise and os.environ.get(gui_supervisor.CHILD_ENV) != "1":
        # UHD can abort the whole process from its own C++ thread when the
        # board drops off USB (2026-10-02) -- uncatchable in here. The parent
        # relaunches a live session that died that way.
        state = os.path.join(os.path.abspath(SharedConfig().outdir), "gui_state.json")
        sys.exit(gui_supervisor.supervise(
            [sys.executable, os.path.abspath(sys.argv[0])], sys.argv[1:], state))
    app = App()
    if args.uri:
        app.cfg.uri = args.uri
        app.refresh_from_config()
    # SIGTERM (pkill, logout, a script closing the GUI), SIGINT (Ctrl+C in the
    # Terminal) and SIGHUP (closing the Terminal window) shut down like the
    # window's close button, so the live session is closed and its sidecar
    # written -- instead of dying mid-session with the last seconds unlisted.
    # Until 2026-10-07 only SIGTERM was handled: Ctrl+C / SIGHUP exited at once.
    import signal

    def graceful(signum, _frame):
        if signum == signal.SIGHUP:
            # The Terminal is gone: a print anywhere in the shutdown path would
            # now fail with an I/O error. Nothing is lost -- no one can see it.
            try:
                sys.stdout = sys.stderr = open(os.devnull, "w")
            except OSError:
                pass
        try:
            app.after(0, app.on_close)
        except tk.TclError:        # the window is already gone
            pass
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, graceful)
    # macOS Cmd+Q / the app menu's Quit: without this Tk runs `exit`, which
    # leaves without on_close (the live session would not be closed).
    app.createcommand("::tk::mac::Quit", app.on_close)
    if args.no_webcam:
        app.live_tab.webcam_var.set(False)
    if args.live:
        tab = app.live_tab
        app.notebook.select(tab)
        if args.long_range:
            tab.short_range_var.set(False)
            tab._on_short_range_toggle()
        if args.max_delay is not None:
            tab.param_vars["max_delay_samples"].set(str(args.max_delay))
        if args.max_doppler is not None:
            tab.param_vars["max_doppler_hz"].set(str(int(args.max_doppler)))
        if args.cpi_ms is not None:
            tab.cpi_var.set(_cpi_preset(args.cpi_ms))
            tab._on_cpi()
        tab.label_var.set(args.label)
        app.after(800, tab.on_start)
    app.mainloop()


if __name__ == "__main__":
    main()
