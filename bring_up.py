#!/usr/bin/env python3
"""
bring_up.py -- LibreSDR (PlutoSDR-class, Zynq 7020 + AD9361, 2x2 MIMO) bring-up
and diagnostics tool for a passive coherent radar (PCR) front end.

THIS TOOL DOES NOT DO RADAR PROCESSING. It exists to answer one question before
you write a single line of correlation/ambiguity-function code: "is the hardware
actually configured and behaving the way the radar chain needs it to?"

=========================== RUN ORDER ===========================
    1. sweep      -- confirm you can see RF at all, find the LTE carrier.
    2. gains      -- set hardwaregain so neither channel clips / is starved.
    3. mapping    -- confirm which logical channel (0/1) is which SMA port.
    4. coherence  -- THE GO/NO-GO GATE. If this fails, nothing built on top
                     of this front end (correlation, Doppler, ambiguity
                     function) will produce a meaningful result, because
                     passive radar correlates a reference channel against a
                     surveillance channel and assumes their relative
                     amplitude/phase is stable. Do not skip this.
===================================================================

Environment this was built and verified against (see comments below for the
one gotcha that isn't obvious): Apple Silicon Mac, libiio v0.25 + libad9361-iio
built from source into /opt/homebrew as plain dylibs, board at ip:192.168.3.1
over Ethernet, 10 MSPS sustained throughput ceiling for 2x2 MIMO over this link.

Usage:
    python3 bring_up.py sweep
    python3 bring_up.py gains --lo 1842.5e6
    python3 bring_up.py mapping --label baseline
    python3 bring_up.py mapping --label chan0-disconnected
    python3 bring_up.py coherence --duration 1.0

Run `python3 bring_up.py <mode> --help` for mode-specific options. Every mode
also inherits the global options (--uri, --sample-rate, --gain0, --gain1, ...)
-- run `python3 bring_up.py --help` to see those before picking a subcommand.
"""

import os
import sys


# ---------------------------------------------------------------------------
# macOS libiio dylib bootstrap -- MUST run before `import iio` / `import adi`.
#
# The gotcha: pyadi-iio's iio.py loads libiio with
#     ctypes.CDLL(ctypes.util.find_library("iio"), ...)
# On macOS, ctypes.util.find_library() does NOT search Homebrew's
# /opt/homebrew/lib (it only knows about a handful of standard system
# locations), so it returns None. Handing CDLL(None) a library name of None
# does not raise ImportError -- it silently binds to RTLD_DEFAULT (the
# process's own already-loaded symbols), and only blows up later with a
# confusing:
#     AttributeError: dlsym(RTLD_DEFAULT, iio_get_backends_count): symbol not found
# This looks like a missing/broken library, but it's actually a *search path*
# problem. The fix is DYLD_LIBRARY_PATH pointing at the directory containing
# libiio.dylib, and it must be set BEFORE the dlopen() call that happens at
# `import iio` time -- setting it later in the process has no effect on
# already-loaded libraries. Setting it via os.environ here (before the import
# below) works because dlopen() reads DYLD_LIBRARY_PATH at call time, not at
# process-start time.
#
# (The other possible cause of this class of error is a bad install_name on
# the dylib itself -- e.g. it was built with an @rpath/id that doesn't match
# where it actually lives, which `otool -L /opt/homebrew/lib/libiio.dylib`
# and `install_name_tool -id` can fix. DYLD_LIBRARY_PATH is the right first
# thing to try, though, since it fixes the far more common case.)
# ---------------------------------------------------------------------------
def _bootstrap_macos_dylibs():
    if sys.platform != "darwin":
        return
    candidate_dirs = ["/opt/homebrew/lib", "/usr/local/lib"]
    found = [d for d in candidate_dirs if os.path.exists(os.path.join(d, "libiio.dylib"))]
    if not found:
        return
    current = os.environ.get("DYLD_LIBRARY_PATH", "")
    parts = [p for p in current.split(":") if p]
    for d in found:
        if d not in parts:
            parts.append(d)
    os.environ["DYLD_LIBRARY_PATH"] = ":".join(parts)


_bootstrap_macos_dylibs()

try:
    import adi
    import iio
except Exception as e:  # noqa: BLE001 -- deliberately broad, this is a startup diagnostic
    sys.stderr.write(
        "\n"
        "Could not import pyadi-iio / libiio.\n"
        f"  Underlying error: {type(e).__name__}: {e}\n\n"
        "This is almost always one of:\n"
        "  1. libiio.dylib isn't on the dynamic linker's search path.\n"
        "     Fix:  export DYLD_LIBRARY_PATH=/opt/homebrew/lib\n"
        "     (this script tries to set that automatically before importing,\n"
        "     so if you're seeing this, check the file actually exists there:\n"
        "     ls -la /opt/homebrew/lib/libiio*.dylib)\n"
        "  2. libiio / libad9361-iio / pyadi-iio aren't installed in THIS\n"
        "     Python's environment. Check: pip show pyadi-iio pylibiio\n"
        "  3. The dylib's install_name/id is broken (rare, only if you hand-\n"
        "     built it unusually). Check: otool -L /opt/homebrew/lib/libiio.dylib\n"
        "     and compare against: install_name_tool -id <path> <path>\n"
    )
    sys.exit(1)

import argparse
import datetime
import json
import shutil
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless: we only ever save PNGs, never pop a window
import matplotlib.pyplot as plt

from scipy import signal


# =============================================================================
# Constants
# =============================================================================

# AD9361 ADC is 12-bit signed -> full scale is +/-2047 counts. pyadi-iio hands
# back raw I/Q as complex128 with the real/imag parts already in these units
# (verified empirically: captured samples sit in the low hundreds, not +/-1.0),
# so all the dBFS math below is relative to this constant, not to 1.0.
FULL_SCALE = 2047.0

# Measured on this specific link (Mac <-en6-> board over Ethernet, 2x2 MIMO):
# 10 MSPS sustained across both channels for 30s with ~12% margin; 15.36 MSPS
# saturates it and drops samples. This is a hardware/link fact, not a driver
# limit, so we refuse to configure the radio above it rather than "trying and
# seeing" -- a partially-dropped capture looks superficially fine and would
# quietly corrupt every downstream coherence measurement.
MAX_SAFE_SAMPLE_RATE_HZ = 10e6

# One "row" of a chunked capture file = one time-sample across BOTH channels,
# stored as raw int16 I/Q pairs (this is what the ADC actually produced --
# no reason to inflate to complex128/float32 on disk). 4 bytes/channel x 2
# channels = 8 bytes/row, matching the 80 MB/s throughput figure the whole
# exFAT chunking budget below is built from.
CAPTURE_DTYPE = np.dtype([
    ("ch0_i", "<i2"), ("ch0_q", "<i2"),
    ("ch1_i", "<i2"), ("ch1_q", "<i2"),
])

# exFAT's real limit is 4 GiB - 1 byte per file. We chunk well under that so
# there's no risk of an off-by-one or a slightly-longer-than-planned capture
# tipping a file over the line.
EXFAT_SAFE_MAX_FILE_BYTES = 2 * (1024 ** 3)  # 2 GiB


class BringUpError(Exception):
    """Raised for any condition we want reported as a clean message, not a traceback."""


def print_header(title):
    print()
    print("=" * len(title))
    print(title)
    print("=" * len(title))


def is_power_of_two(n):
    return isinstance(n, int) and n > 0 and (n & (n - 1)) == 0


# =============================================================================
# Context / configuration helpers
# =============================================================================

def open_sdr(uri, buffer_size):
    """Open the ad9361 network context. Raises BringUpError with a clear
    diagnostic instead of letting a raw libiio exception surface, since 'no
    context found' from libiio itself is not a helpful message on its own."""
    if not is_power_of_two(buffer_size):
        raise BringUpError(f"--buffer-size must be a power of two, got {buffer_size}")

    print(f"Opening ad9361 context at {uri!r} ...")
    try:
        # NOTE: deliberately the ad9361 class, not the Pluto class -- Pluto
        # hardcodes rx_enabled_channels=[0] (single channel). This is a 2x2
        # MIMO front end and passive radar needs both channels simultaneously.
        sdr = adi.ad9361(uri=uri)
    except Exception as e:  # noqa: BLE001
        host = uri.split("ip:")[-1] if "ip:" in uri else uri
        raise BringUpError(
            f"Could not open IIO context at {uri!r}: {e}\n"
            "  Checklist:\n"
            f"    - ping {host}  (is the board powered on and booted?)\n"
            "    - is your host NIC on the same subnet as the board "
            "(e.g. en6 = 192.168.3.10/24, board = 192.168.3.1)?\n"
            f"    - from a shell: iio_info -u {uri}  (isolates driver vs. Python issues)\n"
        ) from e

    sdr.rx_enabled_channels = [0, 1]
    sdr.rx_buffer_size = int(buffer_size)
    print(f"  context OK: rx_enabled_channels={sdr.rx_enabled_channels}, "
          f"rx_buffer_size={sdr.rx_buffer_size}")
    return sdr


def configure_rx(sdr, sample_rate_hz, rf_bandwidth_hz, lo_hz, gain0_db, gain1_db):
    """Apply the standard RX configuration and read every setting back.

    The AD9361 quantizes sample rate, LO frequency, and gain to whatever
    steps its synthesizers/attenuators actually support, so "what I asked
    for" and "what's actually running" routinely differ by small amounts.
    For a coherent radar those small amounts matter (a few Hz of LO error
    is nothing for the receiver but matters a lot if you assumed you knew
    the exact center frequency), so we always print actual vs. requested.
    """
    if sample_rate_hz > MAX_SAFE_SAMPLE_RATE_HZ + 1000:
        raise BringUpError(
            f"Requested sample_rate {sample_rate_hz/1e6:.3f} MSPS exceeds the measured "
            f"sustained throughput ceiling of {MAX_SAFE_SAMPLE_RATE_HZ/1e6:.1f} MSPS for "
            "this link (2x2 MIMO over this network backend saturates around 15.36 MSPS; "
            "10 MSPS is the tested-safe sustained rate with ~12% margin over 30s). "
            "Refusing to configure -- this would silently drop samples."
        )

    # Every frequency-ish argument on this CLI is in Hz, but every printed
    # table (sweep results, this function's own readback) is in MHz -- an
    # easy copy/paste mistake in the field is `--lo 1869.268` (meant as MHz)
    # instead of `--lo 1869.268e6`. That lands far below anything the AD9361
    # supports and the driver rejects it with a bare "OSError: [Errno 22]
    # Invalid argument" that gives no hint what's wrong. Catch it up front
    # with a specific, actionable message instead.
    for value_hz, name in (
        (sample_rate_hz, "sample-rate"), (rf_bandwidth_hz, "rf-bandwidth"), (lo_hz, "lo"),
    ):
        if 0 < value_hz < 1e6:
            raise BringUpError(
                f"--{name} {value_hz:g} looks like it was given in MHz, not Hz. "
                f"Every frequency argument on this tool is in Hz -- did you mean "
                f"--{name} {value_hz * 1e6:.0f}  (equivalently, write {value_hz:g}e6 "
                f"on the command line)? Refusing to send {value_hz:g} Hz to the "
                "hardware -- that's below anything the AD9361 supports and will "
                "fail with a confusing OSError instead."
            )

    print("Applying RX configuration:")
    sdr.rx_enabled_channels = [0, 1]

    def _apply(attr_setter, value, label, unit_div=1e6, unit_name="MHz"):
        try:
            attr_setter(int(value))
        except OSError as e:
            raise BringUpError(
                f"AD9361 rejected {label} = {value:g} Hz ({value/unit_div:g} {unit_name}): "
                f"{e}. This usually means the value is outside the hardware's supported "
                "range for this attribute -- double check it's in Hz and within range "
                "(e.g. LO must land within the AD9361's tunable RF range, not just any "
                "positive number)."
            ) from e

    _apply(lambda v: setattr(sdr, "sample_rate", v), sample_rate_hz, "sample_rate")
    actual_fs = sdr.sample_rate
    print(f"  sample_rate       requested {sample_rate_hz/1e6:10.4f} MSPS -> actual {actual_fs/1e6:10.6f} MSPS")

    _apply(lambda v: setattr(sdr, "rx_rf_bandwidth", v), rf_bandwidth_hz, "rf_bandwidth")
    actual_bw = sdr.rx_rf_bandwidth
    print(f"  rf_bandwidth      requested {rf_bandwidth_hz/1e6:10.4f} MHz  -> actual {actual_bw/1e6:10.6f} MHz")

    _apply(lambda v: setattr(sdr, "rx_lo", v), lo_hz, "rx_lo")
    actual_lo = sdr.rx_lo
    print(f"  rx_lo             requested {lo_hz/1e6:10.4f} MHz  -> actual {actual_lo/1e6:10.6f} MHz "
          f"(delta {actual_lo - lo_hz:+.0f} Hz, NCO quantization)")

    # -------------------------------------------------------------------
    # CRITICAL, DO NOT REMOVE: manual gain on both channels.
    #
    # AGC (fast_attack / slow_attack / hybrid) re-optimizes each channel's
    # gain independently, in response to that channel's own instantaneous
    # signal level. The reference channel (strong direct signal from the
    # illuminator) and the surveillance channel (weak echoes) see very
    # different signal levels almost by design -- so independent AGC will
    # almost always converge to different gain trajectories over time on
    # the two channels.
    #
    # Passive coherent radar correlates reference x conj(surveillance) and
    # assumes the relative amplitude/phase between the two channels is
    # fixed (or at least known). If AGC is running, that relationship
    # drifts with whatever each channel's AGC loop is doing at that
    # instant -- and it does so *silently*, with no error, just a
    # correlation that mysteriously doesn't look right. So: set manual,
    # then READ BACK to confirm the driver actually took it, and refuse to
    # proceed otherwise.
    # -------------------------------------------------------------------
    sdr.gain_control_mode_chan0 = "manual"
    sdr.gain_control_mode_chan1 = "manual"
    mode0 = sdr.gain_control_mode_chan0
    mode1 = sdr.gain_control_mode_chan1
    print(f"  gain_control_mode chan0={mode0!r}  chan1={mode1!r}")
    if mode0 != "manual" or mode1 != "manual":
        raise BringUpError(
            f"gain_control_mode did not take: chan0={mode0!r} chan1={mode1!r} "
            "(both must be 'manual'). Refusing to capture -- AGC left on will "
            "independently vary channel gains and destroy coherence between "
            "the reference and surveillance channels."
        )

    sdr.rx_hardwaregain_chan0 = float(gain0_db)
    sdr.rx_hardwaregain_chan1 = float(gain1_db)
    actual_g0 = sdr.rx_hardwaregain_chan0
    actual_g1 = sdr.rx_hardwaregain_chan1
    print(f"  rx_hardwaregain   chan0 requested {gain0_db:6.2f} dB -> actual {actual_g0:6.2f} dB  (reference)")
    print(f"                    chan1 requested {gain1_db:6.2f} dB -> actual {actual_g1:6.2f} dB  (surveillance)")

    return {
        "sample_rate_hz": actual_fs,
        "rf_bandwidth_hz": actual_bw,
        "lo_hz": actual_lo,
        "gain_control_mode_chan0": mode0,
        "gain_control_mode_chan1": mode1,
        "rx_hardwaregain_chan0_db": actual_g0,
        "rx_hardwaregain_chan1_db": actual_g1,
    }


def capture_samples(sdr, n_samples):
    """Pull >= n_samples from both channels and trim to exactly n_samples.
    Loops sdr.rx() as needed since rx_buffer_size caps a single call."""
    ch0_parts, ch1_parts = [], []
    got = 0
    while got < n_samples:
        d = sdr.rx()
        ch0_parts.append(np.asarray(d[0]))
        ch1_parts.append(np.asarray(d[1]))
        got += len(d[0])
    ch0 = np.concatenate(ch0_parts)[:n_samples]
    ch1 = np.concatenate(ch1_parts)[:n_samples]
    return ch0, ch1


# =============================================================================
# exFAT-safe chunked capture writer
# =============================================================================

def check_free_space(path, needed_bytes, margin=1.1):
    """Fail loudly, before doing anything expensive, if there isn't enough
    free space for the capture we're about to take (plus a safety margin)."""
    os.makedirs(path, exist_ok=True)
    usage = shutil.disk_usage(path)
    needed_with_margin = int(needed_bytes * margin)
    if usage.free < needed_with_margin:
        raise BringUpError(
            f"Not enough free space at {path!r}: need ~{needed_with_margin/1e9:.2f} GB "
            f"(capture size + {int((margin-1)*100)}% margin), only "
            f"{usage.free/1e9:.2f} GB free. Refusing to start capture -- "
            "free up space or reduce --duration."
        )
    return usage.free


def to_capture_dtype(ch0, ch1):
    arr = np.zeros(len(ch0), dtype=CAPTURE_DTYPE)
    arr["ch0_i"] = np.round(ch0.real).astype(np.int16)
    arr["ch0_q"] = np.round(ch0.imag).astype(np.int16)
    arr["ch1_i"] = np.round(ch1.real).astype(np.int16)
    arr["ch1_q"] = np.round(ch1.imag).astype(np.int16)
    return arr


def write_chunked_capture(outdir, ch0, ch1, sidecar_meta, max_file_bytes=EXFAT_SAFE_MAX_FILE_BYTES):
    """Write a capture to numbered .npy chunks, each guaranteed under exFAT's
    4 GiB file-size limit, plus one JSON sidecar describing the whole set."""
    if max_file_bytes >= 4 * (1024 ** 3):
        raise BringUpError("--max-file-bytes must stay below exFAT's 4 GiB file-size limit")

    os.makedirs(outdir, exist_ok=True)
    total = len(ch0)
    needed_bytes = total * CAPTURE_DTYPE.itemsize
    check_free_space(outdir, needed_bytes)

    rows_per_file = max_file_bytes // CAPTURE_DTYPE.itemsize
    files = []
    idx = 0
    for start in range(0, total, rows_per_file):
        end = min(start + rows_per_file, total)
        chunk = to_capture_dtype(ch0[start:end], ch1[start:end])
        fname = f"capture_{idx:04d}.npy"
        fpath = os.path.join(outdir, fname)
        np.save(fpath, chunk)
        files.append({
            "file": fname,
            "samples": int(end - start),
            "bytes": os.path.getsize(fpath),
        })
        idx += 1

    sidecar = dict(sidecar_meta)
    sidecar.update({
        "dtype": "structured: [('ch0_i','<i2'),('ch0_q','<i2'),('ch1_i','<i2'),('ch1_q','<i2')]",
        "bytes_per_sample_row": CAPTURE_DTYPE.itemsize,
        "total_samples": int(total),
        "samples_per_file_max": int(rows_per_file),
        "n_files": len(files),
        "files": files,
    })
    sidecar_path = os.path.join(outdir, "capture_meta.json")
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2)

    return files, sidecar_path


def make_run_dir(base, mode, timestamped=True):
    if timestamped:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(base, f"{mode}_{stamp}")
    else:
        path = os.path.join(base, mode)
    os.makedirs(path, exist_ok=True)
    return path


# =============================================================================
# Mode 1: sweep
# =============================================================================

def cmd_sweep(args):
    print_header("SWEEP -- band survey, find LTE B3 downlink carriers")
    outdir = make_run_dir(args.outdir, "sweep")
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo_start, args.gain0, args.gain1)
    fs = cfg["sample_rate_hz"]

    steps = np.arange(args.lo_start, args.lo_stop + 1, args.step)
    nperseg = min(1024, args.n_samples)

    composite_freqs, composite_db = [], []
    print(f"\nStepping LO {args.lo_start/1e6:.1f} - {args.lo_stop/1e6:.1f} MHz "
          f"in {args.step/1e6:.1f} MHz steps, chan{args.channel}:")

    for lo in steps:
        sdr.rx_lo = int(lo)
        actual_lo = sdr.rx_lo
        time.sleep(0.05)  # let the synth / analog filters settle after retune
        _ = sdr.rx()      # discard one buffer captured mid-settle
        ch0, ch1 = capture_samples(sdr, args.n_samples)
        chan = ch0 if args.channel == 0 else ch1

        # Welch PSD of complex baseband -> two-sided spectrum, shifted so DC
        # sits in the middle and frequency runs low-to-high like a real RF plot.
        f, pxx = signal.welch(chan, fs=fs, nperseg=nperseg, return_onesided=False, scaling="spectrum")
        f = np.fft.fftshift(f)
        pxx = np.fft.fftshift(pxx)
        pxx_dbfs = 10 * np.log10(pxx / (FULL_SCALE ** 2) + 1e-20)
        rf_freqs = actual_lo + f

        # Keep only the central slice (+/- half a step) of each step's PSD
        # when stitching the full-band plot, since the edges of the receiver
        # passband roll off and would otherwise show fake dips/steps at the
        # seams between adjacent LO positions.
        half_step = args.step / 2
        mask = np.abs(rf_freqs - actual_lo) <= half_step
        composite_freqs.append(rf_freqs[mask])
        composite_db.append(pxx_dbfs[mask])

        print(f"  LO {actual_lo/1e6:8.3f} MHz : peak {pxx_dbfs.max():6.1f} dBFS, "
              f"median {np.median(pxx_dbfs):6.1f} dBFS")

    freqs = np.concatenate(composite_freqs)
    powers = np.concatenate(composite_db)
    order = np.argsort(freqs)
    freqs, powers = freqs[order], powers[order]

    # Candidate-carrier detection: contiguous runs of bins sitting
    # threshold_db above the band's median (our noise-floor estimate).
    noise_floor = float(np.median(powers))
    thresh = noise_floor + args.threshold_db
    above = powers > thresh
    idx = np.where(above)[0]
    if len(idx):
        splits = np.where(np.diff(idx) > 1)[0] + 1
        runs = np.split(idx, splits)
    else:
        runs = []

    def classify_width(w_hz):
        for bw in (5e6, 10e6, 15e6, 20e6):
            if abs(w_hz - bw) / bw < 0.35:
                return f"~{bw/1e6:.0f} MHz LTE-like"
        return "unclassified"

    # A handful of noise bins randomly poking above threshold produces lots of
    # sub-MHz "runs" that aren't real carriers -- the narrowest real LTE
    # channel is 1.4/3/5 MHz wide, so anything under --min-width-mhz is
    # almost certainly noise excursion, not signal, and just clutters the
    # table without being wrong per se.
    candidates = []
    for run in runs:
        start, end = run[0], run[-1]
        width_hz = freqs[end] - freqs[start]
        if width_hz < args.min_width_mhz * 1e6:
            continue
        center = 0.5 * (freqs[start] + freqs[end])
        peak_db = float(powers[run].max())
        candidates.append((float(center), float(width_hz), peak_db))
    candidates.sort(key=lambda c: -c[2])  # strongest first

    print()
    print(f"{'Center (MHz)':>14} {'Width (MHz)':>12} {'Power (dBFS)':>13}  Classification")
    for c, w, p in candidates:
        print(f"{c/1e6:14.3f} {w/1e6:12.3f} {p:13.1f}  {classify_width(w)}")

    print()
    if candidates:
        best = candidates[0]
        print(f"Strongest candidate: {best[0]/1e6:.3f} MHz, ~{best[1]/1e6:.1f} MHz wide, "
              f"{best[2]:.1f} dBFS ({best[2]-noise_floor:.1f} dB above noise floor).")
        print("Plain language: this is most likely the strongest LTE B3 downlink carrier "
              "visible right now. Antennas are indoors and unaimed, so 'weak but clearly "
              "above the noise floor' is a normal, GOOD result at this stage -- you're "
              "confirming the receive chain works end-to-end, not doing link-budget analysis. "
              "Use this center frequency as your --lo for the gains/mapping/coherence modes.")
    else:
        print("No candidates found above threshold. With indoor/unaimed antennas this alone "
              "isn't alarming, but if the WHOLE band looks like flat noise with zero structure, "
              "check: antenna actually connected to the RX port, rx_hardwaregain not too low "
              "(try 'gains' mode), and that rx_lo is really landing where you think (see the "
              "'actual' printout above -- NCO quantization is a few Hz, not tens of MHz, so a "
              "big discrepancy there means something else is wrong).")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(freqs / 1e6, powers, lw=0.8)
    ax.axhline(noise_floor, color="gray", ls="--", lw=0.8, label=f"noise floor {noise_floor:.1f} dBFS")
    ax.axhline(thresh, color="red", ls="--", lw=0.8, label=f"threshold {thresh:.1f} dBFS")
    for c, w, _p in candidates:
        ax.axvspan((c - w / 2) / 1e6, (c + w / 2) / 1e6, color="orange", alpha=0.2)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Power (dBFS)")
    ax.set_title(f"Band sweep {args.lo_start/1e6:.0f}-{args.lo_stop/1e6:.0f} MHz, chan{args.channel}")
    ax.legend()
    fig.tight_layout()
    png_path = os.path.join(outdir, "sweep.png")
    fig.savefig(png_path, dpi=150)
    print(f"\nSaved plot:    {png_path}")

    results_path = os.path.join(outdir, "sweep_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "config": cfg,
            "lo_start_hz": args.lo_start, "lo_stop_hz": args.lo_stop, "step_hz": args.step,
            "channel": args.channel,
            "noise_floor_dbfs": noise_floor, "threshold_dbfs": thresh,
            "candidates": [{"center_hz": c, "width_hz": w, "power_dbfs": p} for c, w, p in candidates],
        }, f, indent=2)
    print(f"Saved results: {results_path}")


# =============================================================================
# Mode 2: gains
# =============================================================================

def cmd_gains(args):
    print_header("GAINS -- ADC headroom / clipping check")
    outdir = make_run_dir(args.outdir, "gains")
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo, args.gain0, args.gain1)

    ch0, ch1 = capture_samples(sdr, args.buffer_size)

    def stats(chan, name, requested_gain_db):
        # I and Q are two independent 12-bit ADC rails; either one clipping
        # independently is a real clipping event, so we pool both rails
        # together for peak/clip statistics rather than looking at |I+jQ|.
        rails = np.concatenate([chan.real, chan.imag])
        peak = float(np.max(np.abs(rails)))
        rms = float(np.sqrt(np.mean(chan.real ** 2 + chan.imag ** 2)))
        clip_frac = float(np.mean(np.abs(rails) >= 0.99 * FULL_SCALE) * 100)
        peak_dbfs = 20 * np.log10(max(peak, 1.0) / FULL_SCALE)
        headroom_db = -peak_dbfs

        target_mid_dbfs = -4.5  # midpoint of the requested -6..-3 dBFS window
        rec_delta_db = target_mid_dbfs - peak_dbfs
        rec_gain_db = requested_gain_db + rec_delta_db

        print(f"  [{name:22s}] peak={peak:7.0f} cts ({peak_dbfs:+6.1f} dBFS)  "
              f"rms={rms:7.1f} cts  clip%={clip_frac:6.3f}%  headroom={headroom_db:5.1f} dB")
        direction = "reduce" if rec_delta_db < 0 else "increase"
        print(f"  [{name:22s}] recommend: {direction} rx_hardwaregain by "
              f"{abs(rec_delta_db):.1f} dB -> try {rec_gain_db:.1f} dB "
              "(target peak -6..-3 dBFS)")
        return {
            "peak_counts": peak, "peak_dbfs": peak_dbfs, "rms_counts": rms,
            "clip_pct": clip_frac, "headroom_db": headroom_db,
            "recommended_gain_db": rec_gain_db,
        }

    r0 = stats(ch0, "chan0 (reference)", cfg["rx_hardwaregain_chan0_db"])
    r1 = stats(ch1, "chan1 (surveillance)", cfg["rx_hardwaregain_chan1_db"])

    print()
    print("Plain language: full scale on this 12-bit ADC is +/-2047 counts. Target peaks "
          "-6 to -3 dBFS below that -- enough headroom that a stronger burst doesn't clip "
          "(clipping is a hard nonlinearity that injects spurious correlation between the "
          "channels, which is exactly what you don't want feeding a coherence check), but "
          "not so much headroom that you're throwing away effective ADC bits and SNR. Any "
          "clip% > 0 here means the front end is already distorting -- fix gain before doing "
          "anything else.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, chan, name in zip(axes, (ch0, ch1), ("chan0 (reference)", "chan1 (surveillance)")):
        ax.hist(chan.real, bins=100, alpha=0.6, label="I")
        ax.hist(chan.imag, bins=100, alpha=0.6, label="Q")
        ax.axvline(FULL_SCALE, color="red", ls="--", lw=0.8)
        ax.axvline(-FULL_SCALE, color="red", ls="--", lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("ADC counts")
        ax.legend()
    axes[0].set_ylabel("sample count")
    fig.suptitle("Raw ADC sample histograms (red dashed = full scale +/-2047)")
    fig.tight_layout()
    png_path = os.path.join(outdir, "gains_histogram.png")
    fig.savefig(png_path, dpi=150)
    print(f"\nSaved plot: {png_path}")

    results_path = os.path.join(outdir, "gains_results.json")
    with open(results_path, "w") as f:
        json.dump({"config": cfg, "chan0": r0, "chan1": r1}, f, indent=2)
    print(f"Saved results: {results_path}")


# =============================================================================
# Mode 3: mapping
# =============================================================================

def cmd_mapping(args):
    print_header("MAPPING -- identify which logical channel is which SMA port")
    # Not timestamped: runs accumulate in one directory so they can be diffed.
    outdir = make_run_dir(args.outdir, "mapping", timestamped=False)
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo, args.gain0, args.gain1)

    ch0, ch1 = capture_samples(sdr, args.buffer_size)
    rms0 = float(np.sqrt(np.mean(ch0.real ** 2 + ch0.imag ** 2)))
    rms1 = float(np.sqrt(np.mean(ch1.real ** 2 + ch1.imag ** 2)))
    rms0_dbfs = 20 * np.log10(rms0 / FULL_SCALE)
    rms1_dbfs = 20 * np.log10(rms1 / FULL_SCALE)

    label = args.label or datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out_json = os.path.join(outdir, f"mapping_{label}.json")
    if os.path.exists(out_json):
        raise BringUpError(
            f"{out_json} already exists -- pick a different --label so this run "
            "doesn't overwrite a previous one you need to diff against."
        )

    result = {
        "label": label,
        "timestamp": datetime.datetime.now().isoformat(),
        "config": cfg,
        "chan0_rms_counts": rms0, "chan0_rms_dbfs": rms0_dbfs,
        "chan1_rms_counts": rms1, "chan1_rms_dbfs": rms1_dbfs,
    }
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n  label: {label}")
    print(f"  chan0 RMS: {rms0:8.1f} counts ({rms0_dbfs:+6.1f} dBFS)")
    print(f"  chan1 RMS: {rms1:8.1f} counts ({rms1_dbfs:+6.1f} dBFS)")
    print(f"  Saved: {out_json}")

    prev_files = sorted(
        p for p in os.listdir(outdir)
        if p.startswith("mapping_") and p.endswith(".json") and p != os.path.basename(out_json)
    )
    if prev_files:
        print("\nComparison against previous runs in this directory:")
        print(f"  {'label':<28}{'chan0 dBFS':>12}{'chan1 dBFS':>12}")
        print(f"  {label:<28}{rms0_dbfs:12.1f}{rms1_dbfs:12.1f}   <- this run")
        for pf in prev_files:
            with open(os.path.join(outdir, pf)) as f:
                prev = json.load(f)
            d0 = rms0_dbfs - prev["chan0_rms_dbfs"]
            d1 = rms1_dbfs - prev["chan1_rms_dbfs"]
            print(f"  {prev['label']:<28}{prev['chan0_rms_dbfs']:12.1f}{prev['chan1_rms_dbfs']:12.1f}"
                  f"   (delta this-run: chan0 {d0:+.1f} dB, chan1 {d1:+.1f} dB)")
        print("\nPlain language: physically disconnect ONE antenna and rerun this mode with a "
              "new --label. Whichever logical channel's power drops sharply between the two "
              "runs is the one wired to the antenna you just pulled -- that's how you learn "
              "which SMA port is chan0 (RX1) and which is chan1 (RX2) in software.")
    else:
        print("\nNo previous runs found in this directory yet. Now physically disconnect one "
              "antenna, rerun this mode with a different --label, and the comparison above "
              "will show up next time.")


# =============================================================================
# Mode 4: coherence -- the go/no-go gate
# =============================================================================

def cmd_coherence(args):
    print_header("COHERENCE -- go/no-go gate for passive radar")
    outdir = make_run_dir(args.outdir, "coherence")
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo, args.gain0, args.gain1)
    fs = cfg["sample_rate_hz"]

    n_samples = int(round(args.duration * fs))
    est_bytes = n_samples * CAPTURE_DTYPE.itemsize
    print(f"\nCapturing {args.duration:.2f} s ({n_samples:,} samples/channel, "
          f"~{est_bytes/1e6:.1f} MB) on both channels simultaneously...")
    # Fail loudly BEFORE spending time on the capture itself, not just before
    # writing it out -- there's no point pulling a second of RF you can't save.
    check_free_space(outdir, est_bytes)

    t0 = time.time()
    ch0, ch1 = capture_samples(sdr, n_samples)
    elapsed = time.time() - t0
    print(f"Capture done in {elapsed:.2f} s wall clock "
          f"({n_samples/elapsed/1e6:.2f} MSPS effective, vs {fs/1e6:.2f} MSPS requested)")

    sidecar_meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "sample_rate_hz": cfg["sample_rate_hz"],
        "rf_bandwidth_hz": cfg["rf_bandwidth_hz"],
        "lo_hz": cfg["lo_hz"],
        "gain_control_mode_chan0": cfg["gain_control_mode_chan0"],
        "gain_control_mode_chan1": cfg["gain_control_mode_chan1"],
        "rx_hardwaregain_chan0_db": cfg["rx_hardwaregain_chan0_db"],
        "rx_hardwaregain_chan1_db": cfg["rx_hardwaregain_chan1_db"],
        "duration_s": args.duration,
    }
    files, sidecar_path = write_chunked_capture(
        outdir, ch0, ch1, sidecar_meta, max_file_bytes=args.max_file_bytes,
    )
    print(f"Saved {len(files)} chunk file(s) (max {args.max_file_bytes/1e9:.2f} GB each), "
          f"sidecar: {sidecar_path}")

    # -------------------------------------------------------------------
    # (a) Cross-correlation: both RX channels on a single AD9361 share the
    # SAME ADC sample clock and the SAME LO synthesizer -- there is no
    # independent timebase between them to drift or slip. A stable,
    # near-zero peak lag confirms the two data streams really are
    # simultaneous (no frame slip / FIFO desync in the FPGA fabric or the
    # network transport), which the radar correlation depends on exactly
    # as much as amplitude/phase stability does.
    # -------------------------------------------------------------------
    n_xc = min(args.xcorr_samples, len(ch0))
    a, b = ch0[:n_xc], ch1[:n_xc]
    xc = signal.correlate(a, b, mode="full", method="fft")
    lags = signal.correlation_lags(len(a), len(b), mode="full")
    norm = np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
    xc_norm = np.abs(xc) / norm
    peak_idx = int(np.argmax(xc_norm))
    peak_lag = int(lags[peak_idx])
    peak_mag = float(xc_norm[peak_idx])
    print(f"\n(a) Cross-correlation (first {n_xc:,} samples):")
    print(f"    peak lag = {peak_lag} samples, peak |corr| = {peak_mag:.4f}  (1.0 = perfectly correlated)")

    # -------------------------------------------------------------------
    # (b) Block phase vs. time: coherently average ch0*conj(ch1) within
    # each block (removes the modulation's own phase noise/randomness,
    # since we only care about the residual phase relationship between
    # channels, not the signal's own phase), then look at how that
    # residual phase evolves over the whole capture.
    # -------------------------------------------------------------------
    block = args.block_size
    n_blocks = len(ch0) // block
    if n_blocks < 4:
        raise BringUpError(
            f"Only {n_blocks} blocks of {block} samples fit in a "
            f"{args.duration}s capture -- increase --duration or decrease --block-size."
        )
    ch0b = ch0[: n_blocks * block].reshape(n_blocks, block)
    ch1b = ch1[: n_blocks * block].reshape(n_blocks, block)
    cross = ch0b * np.conj(ch1b)
    cross_mean = np.mean(cross, axis=1)
    block_phase = np.angle(cross_mean)  # radians, one value per block
    block_mag = np.abs(cross_mean)      # confidence of that phase estimate
    t_blocks = (np.arange(n_blocks) + 0.5) * block / fs

    # LTE's own scheduling (subframe gaps, low-power resource blocks, sync
    # bursts) means received SNR briefly dips within some blocks even with
    # a perfectly coherent receiver. When |mean(ch0*conj(ch1))| is small,
    # its angle is dominated by receiver noise, not the true channel-to-
    # channel phase relationship -- an essentially random number. Fitting a
    # line through those low-confidence blocks alongside the good ones
    # makes noise-driven outliers masquerade as "drift". So: drop blocks
    # whose cross magnitude sits well below the population's typical level
    # (i.e. clearly a low-SNR moment) before fitting, and report how many
    # were kept -- if most of the capture had to be dropped, that itself is
    # a signal something's wrong (not just LTE's normal duty cycle).
    mag_threshold = 0.4 * np.median(block_mag)
    confident = block_mag >= mag_threshold
    n_confident = int(np.sum(confident))
    if n_confident < 4:
        raise BringUpError(
            f"Only {n_confident}/{n_blocks} blocks had a confident phase estimate "
            "(cross magnitude too low almost everywhere) -- SNR is too low on one "
            "or both channels for this check to mean anything. Rerun 'gains' mode."
        )

    # (c) Fit a line to unwrapped phase vs. time, using only confident blocks.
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

    print(f"\n(b)+(c) Block phase of ch0*conj(ch1), {block}-sample blocks, "
          f"{n_confident}/{n_blocks} confident (rest dropped as low-SNR moments):")
    print(f"    fitted drift      = {drift_deg_s:+.4f} deg/s")
    print(f"    residual std      = {residual_std_deg:.3f} deg about the fit")
    print(f"    mean phase offset = {mean_offset_deg:+.2f} deg (a fixed offset is fine; calibrates out)")

    drift_ok = abs(drift_deg_s) < args.drift_threshold_deg_per_s
    wander_ok = residual_std_deg < args.phase_std_threshold_deg
    verdict = drift_ok and wander_ok

    print()
    print("=" * 70)
    if verdict:
        print("VERDICT: PASS -- channels are phase-coherent.")
        print(f"  Phase between ch0 and ch1 sits at a constant {mean_offset_deg:+.2f} deg offset "
              f"with only {residual_std_deg:.2f} deg of scatter and negligible drift "
              f"({drift_deg_s:+.4f} deg/s, threshold {args.drift_threshold_deg_per_s:.2f}). A fixed "
              "offset (cable length / filter phase-response differences between the two RX "
              "paths) is expected and calibrates out in your radar processing. This confirms "
              "the two RX chains genuinely share one LO and one sample clock, exactly as the "
              "correlation stage of a passive radar assumes -- you're clear to build on this.")
    else:
        print("VERDICT: FAIL -- do not proceed to radar processing until this is resolved.")
        if not drift_ok:
            print(f"  LINEAR DRIFT: {drift_deg_s:+.4f} deg/s exceeds the "
                  f"{args.drift_threshold_deg_per_s:.2f} deg/s threshold. A steady frequency "
                  "offset between the two channels should be IMPOSSIBLE on a single AD9361 "
                  "sharing one LO synthesizer for both RX paths. Suspect: a driver/firmware "
                  "bug, an accidental second LO/context somewhere upstream, or a channel-"
                  "mapping error in how these two streams were captured.")
        if not wander_ok:
            print(f"  PHASE WANDER: residual std {residual_std_deg:.2f} deg exceeds the "
                  f"{args.phase_std_threshold_deg:.2f} deg threshold even after dropping "
                  f"low-SNR blocks (already excluded {n_blocks - n_confident} of {n_blocks} as "
                  "low-confidence). Remaining wander among the confident blocks suggests: low "
                  "SNR on one channel generally (rerun 'gains' mode at this LO to check), "
                  "dropped/misaligned samples during capture, real multipath variability "
                  "between two separately-aimed antennas, or a genuine hardware clock problem.")
    print("=" * 70)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t_blocks[confident], np.degrees(block_phase[confident]), ".", ms=3, alpha=0.6, color="tab:blue", label="confident")
    axes[0].plot(t_blocks[~confident], np.degrees(block_phase[~confident]), ".", ms=3, alpha=0.3, color="lightgray", label="low-SNR (excluded)")
    axes[0].set_ylabel("phase (deg, wrapped)")
    axes[0].set_title("ch0 * conj(ch1) phase per block")
    axes[0].legend(fontsize=8)
    axes[1].plot(t_conf, np.degrees(unwrapped_conf), ".", ms=3, alpha=0.6, color="tab:blue", label="unwrapped phase (confident blocks)")
    axes[1].plot(t_conf, np.degrees(fit), "r-", lw=1.5,
                 label=f"fit: {drift_deg_s:+.4f} deg/s, std {residual_std_deg:.2f} deg")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("phase (deg, unwrapped)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Coherence check: " + ("PASS" if verdict else "FAIL"))
    fig.tight_layout()
    png_path = os.path.join(outdir, "coherence.png")
    fig.savefig(png_path, dpi=150)
    print(f"\nSaved plot: {png_path}")

    results_path = os.path.join(outdir, "coherence_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "config": cfg,
            "xcorr_peak_lag_samples": peak_lag,
            "xcorr_peak_magnitude": peak_mag,
            "block_size": block,
            "n_blocks": n_blocks,
            "n_confident_blocks": n_confident,
            "drift_deg_per_s": drift_deg_s,
            "residual_std_deg": residual_std_deg,
            "mean_offset_deg": mean_offset_deg,
            "drift_threshold_deg_per_s": args.drift_threshold_deg_per_s,
            "phase_std_threshold_deg": args.phase_std_threshold_deg,
            "verdict": "PASS" if verdict else "FAIL",
        }, f, indent=2)
    print(f"Saved results: {results_path}")


# =============================================================================
# CLI
# =============================================================================

def build_parser():
    p = argparse.ArgumentParser(
        prog="bring_up.py",
        description=(
            "LibreSDR (AD9361 2x2 MIMO) bring-up & diagnostics for a passive "
            "coherent radar front end. Run order: sweep -> gains -> mapping -> coherence."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--uri", default="ip:192.168.3.1", help="IIO context URI")
    p.add_argument("--sample-rate", type=float, default=10e6,
                    help="RX sample rate, Hz (hard-capped at the measured 10 MSPS link ceiling)")
    p.add_argument("--rf-bandwidth", type=float, default=10e6, help="RX analog filter bandwidth, Hz")
    p.add_argument("--gain0", type=float, default=30.0, help="chan0 (reference) rx_hardwaregain, dB")
    p.add_argument("--gain1", type=float, default=50.0, help="chan1 (surveillance) rx_hardwaregain, dB")
    p.add_argument("--buffer-size", type=int, default=2 ** 17, help="rx buffer size (must be power of 2)")
    p.add_argument("--outdir", default="./captures", help="base output directory")

    sub = p.add_subparsers(dest="mode", required=True)

    sp = sub.add_parser("sweep", help="Survey the band 1805-1880 MHz, find LTE carriers")
    sp.add_argument("--lo-start", type=float, default=1805e6)
    sp.add_argument("--lo-stop", type=float, default=1880e6)
    sp.add_argument("--step", type=float, default=5e6)
    sp.add_argument("--n-samples", type=int, default=65536, help="samples/step used for the PSD")
    sp.add_argument("--threshold-db", type=float, default=6.0, help="carrier-detect threshold above noise floor")
    sp.add_argument("--min-width-mhz", type=float, default=2.0,
                     help="discard candidate runs narrower than this (below the narrowest real LTE channel, 1.4 MHz) as noise")
    sp.add_argument("--channel", type=int, default=0, choices=[0, 1])

    gp = sub.add_parser("gains", help="ADC headroom / clipping check, per channel")
    gp.add_argument("--lo", type=float, default=1842.5e6)

    mp = sub.add_parser("mapping", help="Identify which logical channel = which SMA port")
    mp.add_argument("--lo", type=float, default=1842.5e6)
    mp.add_argument("--label", default=None, help="tag for this run, e.g. 'baseline' or 'chan0-disconnected'")

    cp = sub.add_parser("coherence", help="Go/no-go phase-coherence gate (THE important one)")
    cp.add_argument("--lo", type=float, default=1842.5e6)
    cp.add_argument("--duration", type=float, default=1.0, help="capture length, seconds")
    cp.add_argument("--block-size", type=int, default=4096, help="samples per phase-estimate block")
    cp.add_argument("--xcorr-samples", type=int, default=200000,
                     help="samples used for the cross-correlation lag search (kept small: it's O(n log n) via FFT but no need to burn time/memory correlating the whole capture)")
    cp.add_argument("--drift-threshold-deg-per-s", type=float, default=1.0)
    cp.add_argument("--phase-std-threshold-deg", type=float, default=5.0)
    cp.add_argument("--max-file-bytes", type=int, default=EXFAT_SAFE_MAX_FILE_BYTES,
                     help="max bytes per capture chunk file (must stay under exFAT's 4 GiB limit)")

    return p


def main():
    args = build_parser().parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    try:
        {
            "sweep": cmd_sweep,
            "gains": cmd_gains,
            "mapping": cmd_mapping,
            "coherence": cmd_coherence,
        }[args.mode](args)
    except BringUpError as e:
        sys.stderr.write(f"\nERROR: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
