#!/usr/bin/env python3
"""
bring_up.py -- LibreSDR (PlutoSDR-class, Zynq 7020 + AD9361, 2x2 MIMO) bring-up
and diagnostics tool for a passive coherent radar (PCR) front end.

=========================== RUN ORDER ===========================
    0. doctor     -- preflight: interpreter, driver, board, disk, session.
                     Run it the night before AND on arrival.
    1. sweep      -- confirm you can see RF at all, find the LTE carrier.
                     Saves the winning LO to the session file.
    2. gains      -- set hardwaregain so neither channel clips / is starved.
                     Saves the settled gains to the session file.
    3. mapping    -- confirm which logical channel (0/1) is which SMA port.
                     With --disconnected, concludes and saves the mapping.
    4. coherence  -- THE GO/NO-GO GATE, in two parts. Phase coherence says
                     the two RX chains share a clock. Inter-channel
                     coherence says whether clutter cancellation can do
                     anything -- and on 2026-09-19 the first passed while
                     the second sat at 0.2-0.6, which is why every
                     moving-target trial that day came back empty.
    5. monitor    -- live coherence while you aim the reference antenna.
                     This is the highest-leverage thing in the tool.
    6. capture    -- record radar I/Q, streamed to disk, duration-capped.
    7. analyze    -- run the validated processing chain over a capture.
                     Needs no radio, so it works on any laptop Python.
===================================================================

Modes 0-6 talk to the radio. `analyze`, `selftest` and `--help` do not, and
deliberately do not import pyadi-iio, so they run without the conda env.

Radar signal processing lives in pcr_dsp.py, not here -- that module is
hardware-free and carries its own self-test suite (`python3 pcr_dsp.py`).

Environment this was built and verified against (see comments below for the
one gotcha that isn't obvious): Apple Silicon Mac, libiio v0.25 + libad9361-iio
built from source into /opt/homebrew as plain dylibs, board at ip:192.168.3.1
over Ethernet, 10 MSPS sustained throughput ceiling for 2x2 MIMO over this link.

Usage:
    python3 bring_up.py doctor
    python3 bring_up.py sweep
    python3 bring_up.py gains                      # LO comes from the session file
    python3 bring_up.py mapping --label baseline
    python3 bring_up.py mapping --label ref-off --disconnected reference
    python3 bring_up.py coherence --duration 1.0
    python3 bring_up.py monitor                    # aim the antenna against this
    python3 bring_up.py capture --duration 30 --label walk-3m
    python3 bring_up.py analyze captures/capture_walk-3m_20260921_141500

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
    # An interpreter that ships its OWN libiio (the conda env `gr`: libiio
    # 0.26 + pylibiio 0.26, installed together) finds it already. Prepending
    # Homebrew's 0.25 there would pair the 0.26 binding with the 0.25 library
    # -- measured 2026-09-30 -- so leave that environment alone. The base env
    # has no libiio of its own and still needs the Homebrew path.
    if os.path.exists(os.path.join(sys.prefix, "lib", "libiio.dylib")):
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

# ---------------------------------------------------------------------------
# pyadi-iio is imported LAZILY, on the first mode that actually needs a radio.
#
# It used to be imported at module scope, which meant every mode -- including
# ones that only read files off disk -- died on a machine without the conda
# env that has pyadi-iio in it. That is the single most common friction in
# README step 3, and it bit hardest exactly when it was least welcome: sitting
# down to re-analyse a capture and getting a driver error from a tool that was
# never going to touch the radio.
#
# So: `analyze`, `selftest` and `--help` now run in any Python with
# numpy+scipy. Only sweep/gains/mapping/coherence/monitor/capture call
# require_hardware(), and they fail with the full diagnostic below.
# ---------------------------------------------------------------------------
adi = None
uhd = None


def try_import_hardware(backend="iio"):
    """Attempt the driver import for a backend ("iio" = pyadi-iio for the
    LibreSDR, "uhd" = Ettus UHD for the B210). Returns (ok, error_or_None),
    prints nothing.

    Separate from require_hardware() so `doctor` can report the driver state as
    one line among many rather than dumping a full diagnostic to stderr in the
    middle of a checklist.
    """
    global adi, uhd
    if backend == "uhd":
        if uhd is not None:
            return True, None
        try:
            import uhd as _uhd
        except Exception as e:  # noqa: BLE001 -- deliberately broad, a startup diagnostic
            return False, e
        uhd = _uhd
        return True, None
    if adi is not None:
        return True, None
    try:
        import adi as _adi
        import iio  # noqa: F401 -- imported to surface libiio problems here, not later
    except Exception as e:  # noqa: BLE001 -- deliberately broad, this is a startup diagnostic
        return False, e
    adi = _adi
    return True, None


def require_hardware(backend="iio"):
    """Import the backend's driver, or raise BringUpError with the full 'why did
    this fail' diagnostic. (Raises rather than sys.exit(): the GUI calls this
    from worker threads, where SystemExit silently ended the thread and left
    the hardware lock held. main() prints it and exits 1, as before.)"""
    ok, e = try_import_hardware(backend)
    if ok:
        return uhd if backend == "uhd" else adi
    if backend == "uhd":
        raise BringUpError(
            "Could not import UHD (the Ettus driver for the B210 Kintex-7).\n"
            f"  Underlying error: {type(e).__name__}: {e}\n\n"
            "UHD 4.10 with its Python bindings lives in the conda env `gr`:\n"
            "    /opt/homebrew/Caskroom/miniforge/base/envs/gr/bin/python3 bring_up.py ...\n"
            "(./field_day.command picks that interpreter automatically.)"
        )
    raise BringUpError(
        "Could not import pyadi-iio / libiio.\n"
        f"  Underlying error: {type(e).__name__}: {e}\n\n"
        "This mode needs the radio. (Modes that only read files -- analyze,\n"
        "selftest -- run fine without it, in any Python with numpy+scipy.)\n\n"
        "This is almost always one of:\n"
        "  1. libiio.dylib isn't on the dynamic linker's search path.\n"
        "     Fix:  export DYLD_LIBRARY_PATH=/opt/homebrew/lib\n"
        "     (this script tries to set that automatically before importing,\n"
        "     so if you're seeing this, check the file actually exists there:\n"
        "     ls -la /opt/homebrew/lib/libiio*.dylib)\n"
        "  2. libiio / libad9361-iio / pyadi-iio aren't installed in THIS\n"
        "     Python's environment. Check: pip show pyadi-iio pylibiio\n"
        "     Or use a conda interpreter that has them (`gr` or base):\n"
        "     /opt/homebrew/Caskroom/miniforge/base/envs/gr/bin/python3 bring_up.py ...\n"
        "  3. The dylib's install_name/id is broken (rare, only if you hand-\n"
        "     built it unusually). Check: otool -L /opt/homebrew/lib/libiio.dylib\n"
        "     and compare against: install_name_tool -id <path> <path>"
    )


import argparse
import contextlib
import dataclasses
import datetime
import json
import shutil
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless: we only ever save PNGs, never pop a window
import matplotlib.pyplot as plt

from scipy import signal

import pcr_dsp as dsp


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
# Defined in pcr_dsp so the loader and the writer cannot drift apart.
CAPTURE_DTYPE = dsp.CAPTURE_DTYPE

# exFAT's real limit is 4 GiB - 1 byte per file. We chunk well under that so
# there's no risk of an off-by-one or a slightly-longer-than-planned capture
# tipping a file over the line.
EXFAT_SAFE_MAX_FILE_BYTES = 2 * (1024 ** 3)  # 2 GiB

# -----------------------------------------------------------------------------
# Known-good configuration, 2026-09-19 site. These are the CLI defaults so that
# the common field case is "just run it" rather than "retype four numbers you
# wrote on your hand". They are SITE-SPECIFIC: a different location needs a new
# `sweep` to find its own illuminator, after which `--save-session` records the
# new values and every later mode picks them up automatically.
# -----------------------------------------------------------------------------
DEFAULT_LO_HZ = 1827.959e6      # LTE B3 downlink block found by sweep at this site (B3 is right here)
DEFAULT_GAIN0_DB = 40.5         # chan0 = surveillance: weak echoes, wants gain
DEFAULT_GAIN1_DB = 18.0         # chan1 = reference: strong direct signal, clipped at 50

# Two attempts at a 120 s continuous capture on 2026-09-19 died -- one with a
# broken-pipe network error, one with a hard process kill -- while every
# capture of 40 s or less completed. Longer runs are still allowed, but only
# past an explicit acknowledgement, because losing a capture you cannot repeat
# (an aircraft pass) costs far more than taking three shorter ones.
RELIABLE_CAPTURE_SECONDS = 40.0

SESSION_FILENAME = "session.json"


class BringUpError(Exception):
    """Raised for any condition we want reported as a clean message, not a traceback."""


# =============================================================================
# Session state -- carry validated settings between modes
# =============================================================================
#
# The 2026-09-19 run order was: sweep finds an LO, gains finds two gain values,
# and then every subsequent command needs all three retyped correctly, in Hz,
# from a note. That is three chances per command to mistype a number while
# standing outside, and one of them (--lo in MHz instead of Hz) was common
# enough to need its own error message.
#
# Instead: sweep and gains write what they found to captures/session.json, and
# every mode loads it as the default. An explicit flag on the command line
# still wins, so nothing here can silently override an intentional choice.
# =============================================================================

def session_path(outdir):
    return os.path.join(outdir, SESSION_FILENAME)


def load_session(outdir):
    path = session_path(outdir)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"  (ignoring unreadable {path}: {e})")
        return {}


def save_session(outdir, updates):
    """Merge `updates` into the session file and report what changed."""
    path = session_path(outdir)
    session = load_session(outdir)
    changed = {k: v for k, v in updates.items() if session.get(k) != v}
    session.update(updates)
    session["updated"] = datetime.datetime.now().isoformat()
    os.makedirs(outdir, exist_ok=True)
    # Atomically: power ended two of the last three field days, and a
    # half-written file reads as {} -- board, gains, LO and roles all lost.
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(session, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if changed:
        print(f"\nSaved to {path}:")
        for k, v in changed.items():
            print(f"    {k} = {v}")
        print("  Later modes will use these automatically -- no need to retype them.")
    return session


def apply_session_defaults(args, keys=("lo", "gain0", "gain1", "sample_rate", "rf_bandwidth")):
    """Fill any argument the user did not explicitly pass from the session file.

    Relies on `explicitly_set`, stamped by main() from the raw argv, rather
    than on comparing against the parser default -- otherwise passing a value
    that happens to equal the default would be indistinguishable from not
    passing it at all, and the session would silently win.
    """
    session = load_session(args.outdir)
    if not session:
        return {}
    used = {}
    for key in keys:
        if not hasattr(args, key) or key in args.explicitly_set:
            continue
        if key in session:
            setattr(args, key, session[key])
            used[key] = session[key]
    if used:
        stamp = session.get("updated", "unknown time")
        print(f"Using saved session values from {session_path(args.outdir)} ({stamp}):")
        for k, v in used.items():
            # Full precision, never %g: an LO shown as 1.82796e+09 has lost the
            # Hz digits, and this line is meant to be copy-pasteable.
            shown = int(v) if isinstance(v, float) and v.is_integer() else v
            print(f"    --{k.replace('_', '-')} {shown}")
        print("  (pass the flag explicitly to override any of these)")
    return used


RADIO_MODES = ("doctor", "sweep", "gains", "mapping", "coherence", "livecheck",
               "monitor", "capture")


def session_board(session):
    """Which board a session's gains/roles were measured on. Sessions written
    before the B210 existed (2026-09-30) carry no "board" and are the
    LibreSDR's."""
    return session.get("board", "iio")


def board_session_keys(args):
    """Recorded with every calibration value saved, so the CLI follows the
    board and a value measured on one board is never silently used on the other."""
    return {"uri": args.uri, "board": board_backend(args.uri)}


def resolve_board(args):
    """--uri: the command line, else the session file, else the LibreSDR.

    Then warn if the saved gains/roles came from the OTHER board: gains do not
    transfer between the LibreSDR and the B210, and the B210's channel roles
    are whatever its own disconnect test says -- a mirrored role assignment
    moves every echo to negative delay, where nothing searches."""
    session = load_session(args.outdir)
    if "uri" not in args.explicitly_set and session.get("uri"):
        args.uri = session["uri"]
        print(f"Using board from {session_path(args.outdir)}: --uri {args.uri}")
    calibrated = [k for k in ("gain0", "gain1", "channel_roles") if k in session]
    if calibrated and session_board(session) != board_backend(args.uri):
        print(f"WARNING: {', '.join(calibrated)} in {session_path(args.outdir)} were measured on "
              f"the {board_name(session_board(session))}, but this run uses the "
              f"{board_name(board_backend(args.uri))} ({args.uri}).")
        print("  Gains do not transfer between boards, and channel roles must be MEASURED on")
        print("  this one: run gains, then mapping --disconnected reference (or the GUI's")
        print("  Calibration wizard) before trusting any result.")


def session_roles(args):
    """ChannelRoles for this run: CLI flag, else session file, else confirmed wiring."""
    if getattr(args, "ref_chan", None) is not None:
        ref = int(args.ref_chan)
        return dsp.ChannelRoles(ref_chan=ref, surv_chan=1 - ref,
                                source="--ref-chan on the command line")
    session = load_session(args.outdir)
    if "channel_roles" in session:
        return dsp.ChannelRoles.from_dict(session["channel_roles"])
    return dsp.DEFAULT_ROLES


def print_header(title):
    print()
    print("=" * len(title))
    print(title)
    print("=" * len(title))


def _wrap(text, width=74):
    """Wrap a paragraph for terminal output. Used for the verdict prose, which
    is long on purpose -- these messages are read while standing in a field
    deciding whether to keep debugging or start capturing."""
    import textwrap
    return textwrap.wrap(text, width=width)


def is_power_of_two(n):
    return isinstance(n, int) and n > 0 and (n & (n - 1)) == 0


# =============================================================================
# Context / configuration helpers
# =============================================================================

# The two boards this tool drives. The URI picks the backend: `ip:` is the
# LibreSDR over libiio/pyadi, `uhd:` the B210 Kintex-7 over Ettus UHD
# (uhd_radio.UhdRadio presents pyadi's attribute surface, so nothing above
# this layer knows which one it has).
BOARDS = {
    "LibreSDR (Ethernet, libiio)": "ip:192.168.3.1",
    "B210 Kintex-7 (USB 3, UHD)": "uhd:type=b200",
}


def board_backend(uri):
    """"uhd" for a `uhd:` URI, else "iio" (the LibreSDR)."""
    return "uhd" if str(uri).strip().lower().startswith("uhd:") else "iio"


def board_name(backend):
    return {"uhd": "B210 Kintex-7", "iio": "LibreSDR"}.get(backend, backend)


def open_sdr(uri, buffer_size):
    """Open the radio named by `uri` with both RX channels enabled. Raises
    BringUpError with a clear diagnostic instead of letting a raw driver
    exception surface, since 'no context found' from libiio (or a UHD
    LookupError) is not a helpful message on its own."""
    if not is_power_of_two(buffer_size):
        raise BringUpError(f"--buffer-size must be a power of two, got {buffer_size}")

    if board_backend(uri) == "uhd":
        return _open_uhd(uri, buffer_size)

    require_hardware()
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


def _open_uhd(uri, buffer_size):
    require_hardware("uhd")
    import uhd_radio
    try:
        dev_args = uhd_radio.device_args_from_uri(uri)
    except FileNotFoundError as e:
        raise BringUpError(str(e)) from e
    print(f"Opening UHD device {dev_args!r} ...")
    try:
        sdr = uhd_radio.UhdRadio(dev_args)
    except Exception as e:  # noqa: BLE001
        raise BringUpError(
            f"Could not open UHD device {dev_args!r}: {type(e).__name__}: {e}\n"
            "  Checklist:\n"
            "    - uhd_find_devices  (is the board on USB at all? It shows as\n"
            "      WestBridge/Cypress until firmware loads, then Ettus Research)\n"
            "    - a USB 3 port and cable (Type-C); the board wants SuperSpeed\n"
            "    - 'fx3 is in state 5' means the STOCK image was tried: replug USB,\n"
            "      and keep fpga=<...kintex7_opensourcesdrlab.bin> in the URI\n"
            "    - only one program can hold the board: close uhd_fft, GNU Radio,\n"
            "      and any other bring_up/GUI session\n"
        ) from e
    sdr.rx_enabled_channels = [0, 1]
    sdr.rx_buffer_size = int(buffer_size)
    print(f"  device OK: {sdr.describe()}")
    print(f"  rx_enabled_channels={sdr.rx_enabled_channels}, rx_buffer_size={sdr.rx_buffer_size}")
    return sdr


def is_uhd(sdr):
    return getattr(sdr, "backend", None) == "uhd"


def close_sdr(sdr):
    """Release the radio. A no-op for a libiio context (dropping the reference
    is enough); for UHD it frees the USB device so it can be reopened --
    UHD will not open a second handle on a board that still has one."""
    close = getattr(sdr, "close", None)
    if callable(close):
        close()


@contextlib.contextmanager
def opened_sdr(uri, buffer_size):
    """open_sdr() that always releases the radio, even when the work fails --
    otherwise the traceback keeps a UHD handle alive and the next open finds
    the board busy."""
    sdr = open_sdr(uri, buffer_size)
    try:
        yield sdr
    finally:
        close_sdr(sdr)


def rx_gap_report(sdr):
    """Measured gaps in the most recent capture_samples(): None where the
    backend cannot measure them (libiio, sim_board) and callers fall back to
    the read-rate estimate; else {"overflows", "dropped_samples"}."""
    if not is_uhd(sdr):
        return None
    return {"overflows": int(sdr.last_overflows),
            "dropped_samples": int(sdr.last_dropped_samples)}


def configure_rx(sdr, sample_rate_hz, rf_bandwidth_hz, lo_hz, gain0_db, gain1_db, roles=None):
    """Apply the standard RX configuration and read every setting back.

    The AD9361 quantizes sample rate, LO frequency, and gain to whatever
    steps its synthesizers/attenuators actually support, so "what I asked
    for" and "what's actually running" routinely differ by small amounts.
    For a coherent radar those small amounts matter (a few Hz of LO error
    is nothing for the receiver but matters a lot if you assumed you knew
    the exact center frequency), so we always print actual vs. requested.
    """
    # Per board: the LibreSDR's Ethernet link, or the B210's USB 3 (measured
    # gap-free to 20 MSPS with benchmark_rate), each from its own measurement.
    max_fs = getattr(sdr, "MAX_SAFE_SAMPLE_RATE_HZ", MAX_SAFE_SAMPLE_RATE_HZ)
    if sample_rate_hz > max_fs + 1000:
        link = ("USB 3 link (2x2 streaming measured 0 overruns at 20 MSPS, 2.2% dropped "
                "at 30.72 MSPS)" if is_uhd(sdr) else
                "link (2x2 MIMO over this network backend saturates around 15.36 MSPS; "
                "10 MSPS is the tested-safe sustained rate with ~12% margin over 30s)")
        raise BringUpError(
            f"Requested sample_rate {sample_rate_hz/1e6:.3f} MSPS exceeds the measured "
            f"sustained throughput ceiling of {max_fs/1e6:.1f} MSPS for this {link}. "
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
    # Roles are printed from the ChannelRoles object, never hard-coded. The old
    # hard-coded labels said chan0 = "reference"; the antenna-disconnect test
    # says chan0 = RX1 = surveillance, and every gain and Doppler-sign
    # conclusion downstream depends on getting this the right way round.
    roles = roles or dsp.DEFAULT_ROLES
    print(f"  rx_hardwaregain   chan0 requested {gain0_db:6.2f} dB -> actual {actual_g0:6.2f} dB  "
          f"({roles.label(0)})")
    print(f"                    chan1 requested {gain1_db:6.2f} dB -> actual {actual_g1:6.2f} dB  "
          f"({roles.label(1)})")
    print(f"  channel roles     {roles.describe()}")

    backend = "uhd" if is_uhd(sdr) else "iio"
    print(f"  board             {board_name(backend)}")
    alignment = None
    if backend == "uhd":
        # The B210 sometimes starts chan0 one sample early (per open, measured
        # 2026-09-30); a surveillance channel ahead of the reference puts the
        # direct path at negative delay, where ECA-B cannot cancel it.
        alignment = sdr.align_channels()
        m = alignment["measured"]
        where = (f"at {m['lo_hz'] / 1e6:.1f} MHz, |rho| {m['rho_peak']:.2f}, "
                 f"lag {m['frac_lag']:+.2f} samples")
        if alignment["verdict"] == "aligned":
            print(f"  channel alignment aligned ({where})")
        elif alignment["verdict"] == "corrected":
            print(f"  channel alignment ONE-SAMPLE SLIP this open -- corrected ({where})")
        else:
            print(f"  channel alignment UNVERIFIED: the B210's per-open one-sample slip could not "
                  f"be measured reliably -- too little common signal, or the bands disagree ({where}).")
            print("                    Point both antennas at the tower for a moment and re-run, "
                  "or trust nothing at lag -1.")
    return {
        "backend": backend,
        "channel_alignment": alignment,
        "sample_rate_hz": actual_fs,
        "rf_bandwidth_hz": actual_bw,
        "lo_hz": actual_lo,
        "gain_control_mode_chan0": mode0,
        "gain_control_mode_chan1": mode1,
        "rx_hardwaregain_chan0_db": actual_g0,
        "rx_hardwaregain_chan1_db": actual_g1,
        "channel_roles": roles.to_dict(),
    }


def raw_rx_rows(sdr):
    """One libiio buffer as CAPTURE_DTYPE rows, bypassing pyadi's conversion.

    Measured in the field 2026-09-28 (1 Gb/s link, 131 k buffers): the bare
    libiio refill keeps up with 10 MSPS, but pyadi's rx() -- per-channel
    demux plus complex128 construction in Python -- only managed ~7 MSPS,
    and `capture` with its per-sample rounding ~5 MSPS. Anything slower than
    real time overflows libiio's kernel queue, so a "10 s" capture was about
    half data and half GAPS between buffers.

    The raw buffer is already the capture format: interleaved int16 words
    voltage0..3 = ch0 I, ch0 Q, ch1 I, ch1 Q, each a 12-bit signed sample in
    16 bits. Sign-extending from bit 11 reproduces pyadi's per-channel decode
    bit for bit (verified on the board against chan.read() of the same
    buffer). Returns None when there is no raw libiio buffer (sim_board), so
    callers fall back to sdr.rx().

    On the B210 (UhdRadio) the rows come from the radio's own rx_rows(): the
    running continuous stream inside stream_capture, else one fresh burst.
    """
    uhd_rows = getattr(sdr, "rx_rows", None)
    if is_uhd(sdr) and callable(uhd_rows):
        return uhd_rows()
    buf = getattr(sdr, "_rxbuf", None)
    if buf is None and hasattr(sdr, "_rx_init_channels") and hasattr(sdr, "_rxadc"):
        sdr._rx_init_channels()
        buf = getattr(sdr, "_rxbuf", None)
    if buf is None or not hasattr(buf, "refill"):
        return None
    if list(getattr(sdr, "_rx_channel_names", [])) != ["voltage0", "voltage1", "voltage2", "voltage3"] \
            or list(sdr.rx_enabled_channels) != [0, 1]:
        return None                       # not the 2x2 layout this decode assumes
    buf.refill()
    words = np.frombuffer(buf.read(), dtype="<i2")
    words = (words << 4) >> 4             # sign-extend 12 -> 16 bits
    return words.view(CAPTURE_DTYPE)


def set_kernel_buffers(sdr, n):
    """Set libiio's kernel buffer queue depth (recreates the RX buffer).
    Returns False when the device has no such control (sim_board)."""
    adc = getattr(sdr, "_rxadc", None)
    if adc is None or not hasattr(adc, "set_kernel_buffers_count"):
        return False
    try:
        sdr.rx_destroy_buffer()
        adc.set_kernel_buffers_count(int(n))
        sdr._rx_init_channels()
        return True
    except Exception:  # noqa: BLE001 -- leave the default queue rather than fail a capture
        return False


# Capture/burst queue depth. On 2026-09-28 the host read only ~8.4-8.7 MSPS
# against the radio's 10, so libiio's default 4-buffer queue (52 ms) overflowed
# ~0.35 s into every capture and the rest was data with gaps. 64 x 131 k
# buffers (0.84 s, 67 MB of board RAM -- accepted by the board) holds ~4.5 s
# gap-free at that rate. Live frames keep 4, so each frame is fresh.
CAPTURE_KERNEL_BUFFERS = 64


def gapfree_samples_estimate(effective_msps, fs, queue_samples):
    """Samples at the start of a capture that fit before the queue overflows."""
    r = effective_msps * 1e6
    if r <= 0:
        return 0
    if r >= 0.995 * fs:
        return None                       # kept up: the whole capture is gap-free
    return int(queue_samples / (fs / r - 1.0))


# Worst host read rate seen on the board (2026-09-28: 6.47 MSPS during a
# capture with disk writes; 8.4-8.7 bare). Live queue depth is sized for it.
WORST_READ_MSPS = 6.0


def live_kernel_buffers(frame_len, buffer_size, fs, read_msps=WORST_READ_MSPS, margin=1.5):
    """Kernel buffers needed so one live frame is read gap-free.

    Reading `frame_len` samples at `read_msps` against a radio producing
    `fs` builds a backlog of frame_len * (fs/read - 1) samples; the queue must
    hold it with margin, or the DMA overflows mid-frame and the frame has a
    gap. Never below libiio's default 4.
    """
    lag = frame_len * (fs / (read_msps * 1e6) - 1.0)
    return max(4, int(np.ceil(margin * max(lag, 0.0) / buffer_size)) + 1)


def reset_rx(sdr):
    """Drop everything queued by recreating the RX buffer, so the next read is
    fresh data. The cheap alternative to reading out a deep stale queue.
    Returns False where there is no libiio buffer to recreate (sim_board)."""
    if getattr(sdr, "_rxadc", None) is None or not hasattr(sdr, "rx_destroy_buffer"):
        return False
    sdr.rx_destroy_buffer()
    sdr._rx_init_channels()
    return True


def flush_rx(sdr, n_buffers):
    """Read and discard n buffers (stale kernel-queue data after a pause).
    Nothing to do on the B210: every frame is its own timed burst, so no
    stale data queues up between frames."""
    if is_uhd(sdr):
        return
    for _ in range(n_buffers):
        if raw_rx_rows(sdr) is None:
            sdr.rx()


def capture_samples(sdr, n_samples):
    """Pull >= n_samples from both channels and trim to exactly n_samples.
    Loops buffer reads as needed since rx_buffer_size caps a single call.
    Uses the raw libiio path when available (see raw_rx_rows) -- it is the
    only way this laptop keeps up with 10 MSPS -- else sdr.rx().
    On the B210 it is one timed burst of exactly n_samples (contiguous by
    construction); rx_gap_report() then says whether it overflowed."""
    if is_uhd(sdr):
        return sdr.capture(n_samples)
    parts, got = [], 0
    rows = raw_rx_rows(sdr)
    if rows is not None:
        while True:
            parts.append(rows)
            got += len(rows)
            if got >= n_samples:
                break
            rows = raw_rx_rows(sdr)
        r = np.concatenate(parts)[:n_samples]
        ch0 = r["ch0_i"].astype(np.float32) + 1j * r["ch0_q"].astype(np.float32)
        ch1 = r["ch1_i"].astype(np.float32) + 1j * r["ch1_q"].astype(np.float32)
        return ch0, ch1
    ch0_parts, ch1_parts = [], []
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
# Band sweep -- shared by the CLI, the GUI panel, and the calibration wizard
# =============================================================================

#: LTE downlink bands in use in Europe (band, low MHz, high MHz). Band 28's
#: downlink nominally reaches 803 MHz, but 791-821 is band 20 here.
LTE_DL_BANDS = (("B28", 758.0, 791.0), ("B20", 791.0, 821.0), ("B8", 925.0, 960.0),
                ("B3", 1805.0, 1880.0), ("B1", 2110.0, 2170.0), ("B7", 2620.0, 2690.0))


def lte_band_name(f_hz):
    """"LTE B20 (791-821 MHz)" for a frequency inside a downlink band, else a
    plain "not in an LTE downlink band". The sweep used to call every carrier
    "LTE B3" -- including band 20 at 796 MHz on 2026-10-02."""
    f = float(f_hz) / 1e6
    for name, lo, hi in LTE_DL_BANDS:
        if lo <= f < hi:
            return f"LTE {name} ({lo:.0f}-{hi:.0f} MHz)"
    return "not in an LTE downlink band"


def spectrum_noise_floor(powers_dbfs, pct=5.0):
    """Noise floor of a stitched sweep: a LOW percentile, not the median. With
    the band mostly occupied (791-821 MHz on 2026-10-02) the median sits on
    signal -- it read -68.5 dBFS where the empty spectrum above 821 MHz was
    ~-94. The sweep's carrier detector still thresholds against the median
    (the "band median"); this is only the number reported as the floor."""
    p = np.asarray(powers_dbfs, dtype=float)
    return float(np.percentile(p, pct)) if p.size else 0.0


def classify_carrier_width(w_hz):
    for bw in (5e6, 10e6, 15e6, 20e6):
        if abs(w_hz - bw) / bw < 0.35:
            return f"~{bw/1e6:.0f} MHz LTE-like"
    return "unclassified"


def sweep_band(sdr, fs, lo_start, lo_stop, step, n_samples, threshold_db=6.0,
               min_width_mhz=2.0, channel=0, progress=None, should_stop=None):
    """Step the LO across a band, stitch a composite PSD, return carrier candidates.

    Returns (freqs, powers_dbfs, candidates, noise_floor_dbfs) where candidates
    is a strongest-first list of (center_hz, width_hz, peak_dbfs).

    `progress(i, n, lo_hz, peak_db, median_db)` is called after each LO step so
    a caller with a UI can show it happening; `should_stop()` lets one abort
    partway. Both optional -- the CLI passes neither.

    Factored out because three callers needed it (CLI `sweep`, the GUI's Sweep
    panel, and the calibration wizard) and two copies had already drifted.
    """
    steps = np.arange(lo_start, lo_stop + 1, step)
    nperseg = min(1024, n_samples)
    composite_freqs, composite_db = [], []

    for i, lo in enumerate(steps):
        if should_stop is not None and should_stop():
            break
        sdr.rx_lo = int(lo)
        actual_lo = sdr.rx_lo
        time.sleep(0.05)  # let the synth / analog filters settle after retune
        _ = sdr.rx()      # discard one buffer captured mid-settle
        ch0, ch1 = capture_samples(sdr, n_samples)
        chan = ch0 if channel == 0 else ch1

        # Welch PSD of complex baseband -> two-sided spectrum, shifted so DC
        # sits in the middle and frequency runs low-to-high like a real RF plot.
        f, pxx = signal.welch(chan, fs=fs, nperseg=nperseg, return_onesided=False,
                              scaling="spectrum")
        f = np.fft.fftshift(f)
        pxx = np.fft.fftshift(pxx)
        pxx_dbfs = 10 * np.log10(pxx / (FULL_SCALE ** 2) + 1e-20)
        rf_freqs = actual_lo + f

        # Keep only the central slice (+/- half a step) of each step's PSD when
        # stitching, since the edges of the receiver passband roll off and would
        # otherwise show fake dips at the seams between adjacent LO positions.
        mask = np.abs(rf_freqs - actual_lo) <= step / 2
        composite_freqs.append(rf_freqs[mask])
        composite_db.append(pxx_dbfs[mask])
        if progress is not None:
            progress(i + 1, len(steps), actual_lo, float(pxx_dbfs.max()),
                     float(np.median(pxx_dbfs)))

    if not composite_freqs:
        return np.array([]), np.array([]), [], 0.0

    freqs = np.concatenate(composite_freqs)
    powers = np.concatenate(composite_db)
    order = np.argsort(freqs)
    freqs, powers = freqs[order], powers[order]

    # Candidate detection: contiguous runs of bins sitting threshold_db above
    # the band's median. (Returned as `noise_floor` for the callers' sake, but
    # it is the BAND MEDIAN: on an occupied band it sits on signal -- see
    # spectrum_noise_floor for the real floor.)
    noise_floor = float(np.median(powers))
    idx = np.where(powers > noise_floor + threshold_db)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(idx) else []

    # A handful of noise bins poking above threshold produces sub-MHz "runs"
    # that aren't carriers -- the narrowest real LTE channel is 1.4 MHz.
    candidates = []
    for run in runs:
        width_hz = freqs[run[-1]] - freqs[run[0]]
        if width_hz < min_width_mhz * 1e6:
            continue
        candidates.append((float(0.5 * (freqs[run[0]] + freqs[run[-1]])),
                           float(width_hz), float(powers[run].max())))
    candidates.sort(key=lambda c: -c[2])
    return freqs, powers, candidates, noise_floor


# =============================================================================
# Mode 1: sweep
# =============================================================================

def cmd_sweep(args):
    print_header("SWEEP -- band survey, find LTE downlink carriers")
    apply_session_defaults(args, keys=("gain0", "gain1", "sample_rate", "rf_bandwidth"))
    roles = session_roles(args)
    outdir = make_run_dir(args.outdir, "sweep")
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo_start,
                       args.gain0, args.gain1, roles=roles)
    fs = cfg["sample_rate_hz"]

    print(f"\nStepping LO {args.lo_start/1e6:.1f} - {args.lo_stop/1e6:.1f} MHz "
          f"in {args.step/1e6:.1f} MHz steps, chan{args.channel}:")

    def _progress(_i, _n, lo_hz, peak_db, median_db):
        print(f"  LO {lo_hz/1e6:8.3f} MHz : peak {peak_db:6.1f} dBFS, "
              f"median {median_db:6.1f} dBFS")

    freqs, powers, candidates, noise_floor = sweep_band(
        sdr, fs, args.lo_start, args.lo_stop, args.step, args.n_samples,
        threshold_db=args.threshold_db, min_width_mhz=args.min_width_mhz,
        channel=args.channel, progress=_progress,
    )
    band_median = noise_floor                  # what sweep_band thresholds against
    true_floor = spectrum_noise_floor(powers)
    thresh = band_median + args.threshold_db

    print()
    print(f"{'Center (MHz)':>14} {'Width (MHz)':>12} {'Power (dBFS)':>13}  Classification")
    for c, w, p in candidates:
        print(f"{c/1e6:14.3f} {w/1e6:12.3f} {p:13.1f}  {classify_carrier_width(w)}, "
              f"{lte_band_name(c)}")

    print()
    print(f"Band median {band_median:.1f} dBFS (the detection reference); noise floor "
          f"{true_floor:.1f} dBFS (5th percentile of the sweep).")
    if candidates:
        best = candidates[0]
        print(f"Strongest candidate: {best[0]/1e6:.3f} MHz, ~{best[1]/1e6:.1f} MHz wide, "
              f"{best[2]:.1f} dBFS ({best[2]-true_floor:.1f} dB above the noise floor, "
              f"{best[2]-band_median:.1f} dB above the band median).")
        print(f"Plain language: this is most likely the strongest {lte_band_name(best[0])} "
              "downlink carrier visible right now. Antennas are indoors and unaimed, so 'weak "
              "but clearly above the noise floor' is a normal, GOOD result at this stage -- "
              "you're confirming the receive chain works end-to-end, not doing link-budget "
              "analysis.")
        # Saved rather than printed-and-retyped: this value is in Hz, the table
        # above is in MHz, and copying between the two is the exact slip that
        # needed its own error message in configure_rx.
        save_session(args.outdir, {"lo": float(best[0]), "channel_roles": roles.to_dict(),
                                   **board_session_keys(args)})
    else:
        print("No candidates found above threshold. With indoor/unaimed antennas this alone "
              "isn't alarming, but if the WHOLE band looks like flat noise with zero structure, "
              "check: antenna actually connected to the RX port, rx_hardwaregain not too low "
              "(try 'gains' mode), and that rx_lo is really landing where you think (see the "
              "'actual' printout above -- NCO quantization is a few Hz, not tens of MHz, so a "
              "big discrepancy there means something else is wrong).")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(freqs / 1e6, powers, lw=0.8)
    ax.axhline(band_median, color="gray", ls="--", lw=0.8,
               label=f"band median {band_median:.1f} dBFS")
    ax.axhline(true_floor, color="black", ls=":", lw=0.8,
               label=f"noise floor (5th pct) {true_floor:.1f} dBFS")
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
            # noise_floor_dbfs kept for old readers: it is the band median.
            "noise_floor_dbfs": band_median, "band_median_dbfs": band_median,
            "noise_floor_p5_dbfs": true_floor, "threshold_dbfs": thresh,
            "candidates": [{"center_hz": c, "width_hz": w, "power_dbfs": p,
                            "band": lte_band_name(c)} for c, w, p in candidates],
        }, f, indent=2)
    print(f"Saved results: {results_path}")


# =============================================================================
# Level survey -- shared by `gains`, the GUI Gains panel and the wizard
# =============================================================================
#
# One buffer is 13 ms. On 2026-09-30 the site's tower swung 10-18 dB in RMS
# within seconds (LTE load), so gains judged on one buffer landed in a quiet
# moment and clipped at the loud ones -- `gains` recommended +12.7 dB on a
# channel whose worst-case peak was already -5 dBFS. The survey spreads
# captures over a few seconds and judges the WORST-CASE peak and ANY clipping.

LEVEL_SURVEY_CAPTURES = 10
LEVEL_SURVEY_SPACING_S = 0.25
GAIN_TARGET_PEAK_DBFS = -4.5          # middle of the -6..-3 dBFS window


def channel_levels(chan):
    """(peak_counts, clip_pct, rms_counts) of one capture. I and Q are two
    independent ADC rails, so peak and clipping pool both."""
    rails = np.abs(np.concatenate([np.asarray(chan).real, np.asarray(chan).imag]))
    return (float(rails.max()), float(np.mean(rails >= 0.99 * FULL_SCALE) * 100),
            float(np.sqrt(np.mean(np.abs(chan) ** 2))))


def level_survey(sdr, n_samples, captures=LEVEL_SURVEY_CAPTURES, spacing_s=LEVEL_SURVEY_SPACING_S):
    """Levels over ~captures x spacing_s seconds, per channel.

    Returns (levels, last) -- levels: two dicts (chan0, chan1) with the
    worst-case peak, the largest clip %, and the RMS range (the illuminator's
    swing); last: the final (ch0, ch1) capture, for histograms.
    """
    per = ([], [])
    last = None
    for k in range(captures):
        if k and spacing_s > 0:
            time.sleep(spacing_s)
        last = capture_samples(sdr, n_samples)
        for i in (0, 1):
            per[i].append(channel_levels(last[i]))
    out = []
    for i in (0, 1):
        peaks, clips, rmss = zip(*per[i])
        peak = max(peaks)
        rms_db = [20 * np.log10(max(r, 1e-3) / FULL_SCALE) for r in rmss]
        out.append({
            "peak_counts": peak,
            "peak_dbfs": 20 * np.log10(max(peak, 1.0) / FULL_SCALE),
            "clip_pct": max(clips),
            "rms_counts": float(np.median(rmss)),
            "rms_dbfs_min": float(min(rms_db)), "rms_dbfs_max": float(max(rms_db)),
            "swing_db": float(max(rms_db) - min(rms_db)),
            "captures": captures, "span_s": (captures - 1) * spacing_s,
        })
    return out, last


def recommend_gain(gain_db, lv):
    """Gain that puts the WORST-CASE peak at GAIN_TARGET_PEAK_DBFS. A clipped
    channel's peak reads ~0 dBFS whatever the overload, so it backs off
    decisively instead (15.7 % clipping on 2026-09-19 would otherwise have
    asked for only -4.5 dB)."""
    if lv["clip_pct"] > 0:
        return gain_db - max(6.0, 2.0 * lv["clip_pct"])
    return gain_db + (GAIN_TARGET_PEAK_DBFS - lv["peak_dbfs"])


def in_gain_window(lv):
    return -6.5 <= lv["peak_dbfs"] <= -2.5 and lv["clip_pct"] == 0


# =============================================================================
# Mode 2: gains
# =============================================================================

def cmd_gains(args):
    print_header("GAINS -- ADC headroom / clipping check")
    apply_session_defaults(args)
    roles = session_roles(args)
    outdir = make_run_dir(args.outdir, "gains")
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo,
                       args.gain0, args.gain1, roles=roles)

    print(f"\nSurveying levels over ~{(LEVEL_SURVEY_CAPTURES - 1) * LEVEL_SURVEY_SPACING_S:.1f} s "
          f"({LEVEL_SURVEY_CAPTURES} captures) -- the illuminator's power varies, and the gain "
          "must hold at its LOUDEST moment:")
    levels, (ch0, ch1) = level_survey(sdr, args.buffer_size)

    def report(lv, name, requested_gain_db):
        rec_gain_db = recommend_gain(requested_gain_db, lv)
        rec_delta_db = rec_gain_db - requested_gain_db
        print(f"  [{name:22s}] worst peak={lv['peak_counts']:7.0f} cts ({lv['peak_dbfs']:+6.1f} dBFS)  "
              f"rms {lv['rms_dbfs_min']:+.1f}..{lv['rms_dbfs_max']:+.1f} dBFS (swing "
              f"{lv['swing_db']:.1f} dB)  clip%={lv['clip_pct']:6.3f}%")
        direction = "reduce" if rec_delta_db < 0 else "increase"
        print(f"  [{name:22s}] recommend: {direction} rx_hardwaregain by "
              f"{abs(rec_delta_db):.1f} dB -> try {rec_gain_db:.1f} dB "
              "(worst-case peak -6..-3 dBFS)")
        return dict(lv, headroom_db=-lv["peak_dbfs"], recommended_gain_db=rec_gain_db)

    name0 = f"chan0 ({roles.label(0)})"
    name1 = f"chan1 ({roles.label(1)})"
    r0 = report(levels[0], name0, cfg["rx_hardwaregain_chan0_db"])
    r1 = report(levels[1], name1, cfg["rx_hardwaregain_chan1_db"])

    # Clipping is not a "tune it later" problem: it is a hard nonlinearity that
    # injects spurious correlation BETWEEN the channels, which is precisely the
    # quantity the coherence gate and the whole radar chain measure. On
    # 2026-09-19 the reference channel clipped 15.7% of samples at the default
    # 50 dB before anyone looked at the histogram.
    for nm, r in ((name0, r0), (name1, r1)):
        if r["clip_pct"] > 0:
            print(f"\n  *** {nm} IS CLIPPING ({r['clip_pct']:.2f}% of samples) -- fix this before "
                  f"anything else. Re-run with that channel at {r['recommended_gain_db']:.1f} dB. "
                  "Clipping fabricates correlation between the channels, so every number the "
                  "coherence gate reports downstream of it is meaningless.")

    rec = {"gain0": round(float(r0["recommended_gain_db"]), 1),
           "gain1": round(float(r1["recommended_gain_db"]), 1)}
    in_window = all(in_gain_window(r) for r in (r0, r1))
    if in_window:
        print("\n  Both channels are in the target window with no clipping, at the loudest moment.")
        save_session(args.outdir, {"gain0": float(args.gain0), "gain1": float(args.gain1),
                                   "lo": float(cfg["lo_hz"]),
                                   "channel_roles": roles.to_dict(),
                                   **board_session_keys(args)})
    else:
        print("\n  Not yet in the target window. Re-run with:")
        print(f"    python3 bring_up.py gains --gain0 {rec['gain0']} --gain1 {rec['gain1']}")
        print("  (repeat until both channels' worst-case peaks read -6..-3 dBFS with 0% clipping; "
              "the settings are saved to the session file automatically once they are.)")

    print()
    print("Plain language: full scale on this 12-bit ADC is +/-2047 counts. Target peaks "
          "-6 to -3 dBFS below that -- enough headroom that a stronger burst doesn't clip "
          "(clipping is a hard nonlinearity that injects spurious correlation between the "
          "channels, which is exactly what you don't want feeding a coherence check), but "
          "not so much headroom that you're throwing away effective ADC bits and SNR. Any "
          "clip% > 0 here means the front end is already distorting -- fix gain before doing "
          "anything else.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, chan, name in zip(axes, (ch0, ch1), (name0, name1)):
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
        json.dump({"config": cfg, "channel_roles": roles.to_dict(),
                   "chan0": r0, "chan1": r1, "recommended": rec}, f, indent=2)
    print(f"Saved results: {results_path}")


# =============================================================================
# Mode 3: mapping
# =============================================================================

def cmd_mapping(args):
    print_header("MAPPING -- identify which logical channel is which SMA port")
    apply_session_defaults(args)
    roles = session_roles(args)
    # Not timestamped: runs accumulate in one directory so they can be diffed.
    outdir = make_run_dir(args.outdir, "mapping", timestamped=False)
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo,
                       args.gain0, args.gain1, roles=roles)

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
        "disconnected": args.disconnected,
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
        best_prev, best_drop = None, 0.0
        for pf in prev_files:
            with open(os.path.join(outdir, pf)) as f:
                prev = json.load(f)
            d0 = rms0_dbfs - prev["chan0_rms_dbfs"]
            d1 = rms1_dbfs - prev["chan1_rms_dbfs"]
            print(f"  {prev['label']:<28}{prev['chan0_rms_dbfs']:12.1f}{prev['chan1_rms_dbfs']:12.1f}"
                  f"   (delta this-run: chan0 {d0:+.1f} dB, chan1 {d1:+.1f} dB)")
            if not prev.get("disconnected") and max(-d0, -d1) > best_drop:
                best_prev, best_drop = prev, max(-d0, -d1)

        # -----------------------------------------------------------------
        # Draw the conclusion here rather than leaving it to be eyeballed and
        # remembered. This inference -- "whichever channel dropped is the one
        # I just unplugged" -- is the step that went wrong on this rig: the
        # tool's labels said chan0 was the reference, the disconnect test said
        # otherwise, and the mismatch survived into the field because nothing
        # ever wrote the answer down. Now it writes it to the session file,
        # every later mode reads it from there, and every capture sidecar
        # records which way round it was.
        # -----------------------------------------------------------------
        if args.disconnected and best_prev is not None:
            d0 = rms0_dbfs - best_prev["chan0_rms_dbfs"]
            d1 = rms1_dbfs - best_prev["chan1_rms_dbfs"]
            dropped = 0 if d0 < d1 else 1
            margin = abs(d0 - d1)
            print(f"\n  You told me the {args.disconnected.upper()} antenna is disconnected "
                  f"for this run.")
            print(f"  chan{dropped} dropped the most ({min(d0, d1):+.1f} dB vs "
                  f"{max(d0, d1):+.1f} dB on chan{1 - dropped}).")
            if margin < 6.0:
                print(f"\n  INCONCLUSIVE: the two channels moved within {margin:.1f} dB of each "
                      "other, which is not a clean disconnect signature (a real one dropped "
                      "35 dB on 2026-09-19). Check the antenna is actually unplugged and that "
                      "the baseline run used the same gains, then re-run. NOT saving a mapping "
                      "from this.")
            else:
                if args.disconnected == "reference":
                    concluded = dsp.ChannelRoles(
                        ref_chan=dropped, surv_chan=1 - dropped,
                        source=f"antenna-disconnect test, {datetime.date.today().isoformat()}")
                else:
                    concluded = dsp.ChannelRoles(
                        ref_chan=1 - dropped, surv_chan=dropped,
                        source=f"antenna-disconnect test, {datetime.date.today().isoformat()}")
                print(f"\n  CONCLUSION: {concluded.describe()}")
                if (concluded.ref_chan, concluded.surv_chan) != (roles.ref_chan, roles.surv_chan):
                    print(f"  *** This DIFFERS from what was configured for this run "
                          f"({roles.describe()}). The measurement wins -- it is the physical "
                          "wiring. Saving the measured mapping; re-run coherence before "
                          "capturing anything.")
                save_session(args.outdir, {"channel_roles": concluded.to_dict(),
                                           **board_session_keys(args)})
        else:
            print("\nPlain language: physically disconnect ONE antenna and rerun this mode with "
                  "a new --label AND --disconnected reference|surveillance. Whichever logical "
                  "channel's power drops sharply is the one wired to the antenna you just "
                  "pulled -- and with --disconnected set, this tool works out the mapping for "
                  "you and saves it, instead of leaving you to remember it correctly.")
    else:
        print("\nNo previous runs found in this directory yet. Now physically disconnect one "
              "antenna and rerun as:")
        print("    python3 bring_up.py mapping --label ref-disconnected "
              "--disconnected reference")
        print("  and the comparison -- and the concluded channel mapping -- will appear.")


# =============================================================================
# Mode 4: coherence -- the go/no-go gate
# =============================================================================

def cmd_coherence(args):
    print_header("COHERENCE -- go/no-go gate for passive radar")
    apply_session_defaults(args)
    roles = session_roles(args)
    outdir = make_run_dir(args.outdir, "coherence")
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo,
                       args.gain0, args.gain1, roles=roles)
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
    gaps = rx_gap_report(sdr)            # B210: measured; None on the LibreSDR
    print(f"Capture done in {elapsed:.2f} s wall clock "
          f"({n_samples/elapsed/1e6:.2f} MSPS effective, vs {fs/1e6:.2f} MSPS requested)")
    gap_meta = {}
    if gaps is not None:
        first_gap = getattr(sdr, "last_first_gap", None)
        gapfree = n_samples if first_gap is None else min(int(first_gap), n_samples)
        gap_meta = {"backend": "uhd", "overflows": gaps["overflows"],
                    "dropped_samples": gaps["dropped_samples"],
                    "gapfree_samples_estimate": int(gapfree), "gapfree_measured": True}
        if gaps["overflows"] or gaps["dropped_samples"]:
            print(f"  WARNING: {gaps['overflows']} overflow(s), {gaps['dropped_samples']:,} "
                  f"samples dropped (measured by UHD); gap-free for the first "
                  f"{gapfree / fs:.2f} s. The phase check is unaffected (shared LO), but "
                  "`analyze` stays inside the gap-free prefix.")

    sidecar_meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "sample_rate_hz": cfg["sample_rate_hz"],
        "rf_bandwidth_hz": cfg["rf_bandwidth_hz"],
        "lo_hz": cfg["lo_hz"],
        "gain_control_mode_chan0": cfg["gain_control_mode_chan0"],
        "gain_control_mode_chan1": cfg["gain_control_mode_chan1"],
        "rx_hardwaregain_chan0_db": cfg["rx_hardwaregain_chan0_db"],
        "rx_hardwaregain_chan1_db": cfg["rx_hardwaregain_chan1_db"],
        "channel_alignment": cfg.get("channel_alignment"),
        "duration_s": args.duration,
        # Recorded so a capture can never again be ambiguous about which
        # stream was the reference and which the surveillance channel.
        "channel_roles": roles.to_dict(),
        **gap_meta,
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
    # (a2) The OTHER go/no-go gate -- field report section 4 recommendation 2.
    #
    # The phase check below answers "is the receiver coherent?", and on
    # 2026-09-19 it answered PASS while moving-target detection still failed
    # completely. It is a necessary condition, not a sufficient one: it only
    # says the two RX chains share a clock, which they always will on one
    # AD9361. What actually governs whether clutter cancellation can work is
    # how much of the surveillance channel's signal is explainable from the
    # reference channel -- their raw correlation at the direct-path lag.
    #
    # Measured at a physically bounded lag, because a wide search locks onto
    # the illuminator's own self-ambiguity ridge instead (on the 2026-09-19
    # aircraft capture that reads 0.37 rather than the true 0.24).
    # -------------------------------------------------------------------
    ref, surv = roles.split(ch0, ch1)
    coh = dsp.coherence(ref, surv, fs=fs)
    go, headline, detail = dsp.coherence_verdict(coh.value)
    print(f"\n(a2) Inter-channel coherence at the direct-path lag "
          f"({roles.describe()}):")
    print(f"    {coh.describe()}")
    print(f"    expected clutter cancellation: ~{dsp.expected_cancellation_db(coh.value):.1f} dB "
          f"(2026-09-19 measured relation)")
    print(f"    COHERENCE VERDICT: {headline}")
    for line in _wrap(detail, 74):
        print(f"      {line}")

    # -------------------------------------------------------------------
    # (b)+(c) Block phase of ch0*conj(ch1) vs time: drift and wander.
    # pcr_dsp.phase_stability (shared with the GUI panel and the wizard):
    # coherent drift estimate + least squares on WRAPPED residuals (no
    # unwrap, which a single noisy block used to break), low-SNR blocks
    # dropped as before, and the wander judged on a ROBUST (MAD) scatter --
    # on 2026-09-30 eight weak blocks of 159 turned a 1.98 deg board into a
    # 7.9 deg "FAIL". The plain std is still printed beside it.
    # -------------------------------------------------------------------
    block = args.block_size
    try:
        ps = dsp.phase_stability(ch0, ch1, fs, block)
    except ValueError as e:
        raise BringUpError(
            f"Phase-stability check impossible: {e} -- increase --duration / decrease "
            "--block-size, or the SNR is too low on one or both channels (rerun 'gains').")
    n_blocks, n_confident = ps.n_blocks, ps.n_confident
    drift_deg_s = ps.drift_deg_s
    residual_std_deg = ps.residual_deg          # the verdict uses the robust scatter
    mean_offset_deg = ps.mean_offset_deg

    print(f"\n(b)+(c) Block phase of ch0*conj(ch1), {block}-sample blocks, "
          f"{n_confident}/{n_blocks} confident (rest dropped as low-SNR moments):")
    print(f"    fitted drift      = {drift_deg_s:+.4f} deg/s")
    print(f"    residual (robust) = {ps.residual_deg:.3f} deg about the fit  "
          f"(plain std {ps.residual_std_deg:.2f} deg; {100 * ps.outlier_fraction:.1f}% of blocks "
          "> 3 sigma)")
    print(f"    mean phase offset = {mean_offset_deg:+.2f} deg (a fixed offset is fine; calibrates out)")

    drift_ok = abs(drift_deg_s) < args.drift_threshold_deg_per_s
    wander_ok = residual_std_deg < args.phase_std_threshold_deg
    verdict = drift_ok and wander_ok

    print()
    print("=" * 70)
    if verdict and not go:
        # This exact combination is what 2026-09-19 looked like all afternoon,
        # and reading it as a clean PASS is what made the moving-target trials
        # look worth running. Say so explicitly rather than printing PASS and
        # leaving the coherence number to be noticed further up the scrollback.
        print("VERDICT: HARDWARE PASS, but NO-GO for a moving-target search.")
        print(f"  The receiver is genuinely coherent (drift {drift_deg_s:+.4f} deg/s, residual "
              f"{residual_std_deg:.2f} deg) -- that part is fine and is not the problem.")
        print(f"  But inter-channel coherence is {coh.value:.3f}, below the "
              f"{dsp.COHERENCE_GO_NOGO:.2f} line, so clutter cancellation has nothing to work")
        print("  with. A stationary-target test at short range will still work; a walking")
        print("  pedestrian or an aircraft will not. Re-aim the reference antenna first --")
        print("  `python3 bring_up.py monitor` shows this number live while you do it.")
    elif verdict:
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
            print(f"  PHASE WANDER: robust residual {residual_std_deg:.2f} deg exceeds the "
                  f"{args.phase_std_threshold_deg:.2f} deg threshold even after dropping "
                  f"low-SNR blocks (already excluded {n_blocks - n_confident} of {n_blocks} as "
                  "low-confidence). Remaining wander among the confident blocks suggests: low "
                  "SNR on one channel generally (rerun 'gains' mode at this LO to check), "
                  "dropped/misaligned samples during capture, real multipath variability "
                  "between two separately-aimed antennas, or a genuine hardware clock problem.")
    print("=" * 70)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    c = ps.confident
    axes[0].plot(ps.t_s[c], ps.phase_deg[c], ".", ms=3, alpha=0.6, color="tab:blue", label="confident")
    axes[0].plot(ps.t_s[~c], ps.phase_deg[~c], ".", ms=3, alpha=0.3, color="lightgray", label="low-SNR (excluded)")
    axes[0].set_ylabel("phase (deg, wrapped)")
    axes[0].set_title("ch0 * conj(ch1) phase per block")
    axes[0].legend(fontsize=8)
    axes[1].plot(ps.t_s[c], ps.residual_all_deg[c], ".", ms=3, alpha=0.6, color="tab:blue",
                 label="residual about the drift line (confident blocks)")
    axes[1].axhline(0, color="r", lw=1.5,
                    label=f"drift {drift_deg_s:+.4f} deg/s; robust scatter {ps.residual_deg:.2f} deg "
                          f"(std {ps.residual_std_deg:.2f})")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("residual phase (deg)")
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
            "channel_roles": roles.to_dict(),
            "inter_channel_coherence": coh.value,
            "inter_channel_coherence_lag": coh.lag,
            "coherence_self_structure_ridge": coh.outside_value,
            "coherence_self_structure_lag": coh.outside_lag,
            "coherence_verdict": headline,
            "coherence_go": bool(go),
            "expected_cancellation_db": dsp.expected_cancellation_db(coh.value),
            "xcorr_peak_lag_samples": peak_lag,
            "xcorr_peak_magnitude": peak_mag,
            "block_size": block,
            "n_blocks": n_blocks,
            "n_confident_blocks": n_confident,
            "drift_deg_per_s": drift_deg_s,
            "residual_std_deg": residual_std_deg,
            "residual_robust_deg": ps.residual_deg,
            "residual_plain_std_deg": ps.residual_std_deg,
            "residual_outlier_fraction": ps.outlier_fraction,
            "phase_estimator": "pcr_dsp.phase_stability (robust, 2026-10)",
            "mean_offset_deg": mean_offset_deg,
            "drift_threshold_deg_per_s": args.drift_threshold_deg_per_s,
            "phase_std_threshold_deg": args.phase_std_threshold_deg,
            "verdict": "PASS" if verdict else "FAIL",
        }, f, indent=2)
    print(f"Saved results: {results_path}")


# =============================================================================
# Mode 5: doctor -- preflight, before you leave the house
# =============================================================================

def cmd_doctor(args):
    """Check everything that has ever gone wrong at the start of a session.

    Deliberately runs the cheap, boring checks in the order they actually
    fail, and keeps going after a failure so you get the whole picture in one
    pass rather than fixing one thing at a time. Meant to be run the night
    before from the bench, and again on arrival.
    """
    print_header("DOCTOR -- preflight checks")
    checks = []

    def check(name, fn, fatal=False):
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001 -- a failing check must not stop the rest
            ok, detail = False, f"{type(e).__name__}: {e}"
        checks.append((name, ok, detail, fatal))
        print(f"  [{'OK  ' if ok else 'FAIL'}] {name:<34} {detail}")
        return ok

    def _python():
        return True, f"{sys.version.split()[0]} at {sys.executable}"

    def _numpy():
        import scipy
        return True, f"numpy {np.__version__}, scipy {scipy.__version__}"

    def _dsp_tests():
        dsp.run_self_tests(verbose=False)
        return True, "all DSP self-tests pass"

    def _adi():
        ok, err = try_import_hardware()
        if not ok:
            return False, (f"{type(err).__name__} -- not importable in THIS Python; use the "
                           "conda interpreter (README step 3)")
        return True, "pyadi-iio imports"

    def _dylib():
        if sys.platform != "darwin":
            return True, "not macOS, not applicable"
        found = [d for d in ("/opt/homebrew/lib", "/usr/local/lib")
                 if os.path.exists(os.path.join(d, "libiio.dylib"))]
        return bool(found), (f"libiio.dylib in {found[0]}" if found
                             else "libiio.dylib not found in /opt/homebrew/lib or /usr/local/lib")

    def _ping():
        host = args.uri.split("ip:")[-1] if "ip:" in args.uri else args.uri
        import subprocess
        r = subprocess.run(["ping", "-c", "2", "-W", "2000", host],
                           capture_output=True, text=True, timeout=15)
        return r.returncode == 0, (f"{host} responds" if r.returncode == 0
                                   else f"{host} unreachable -- check cable, power, and that "
                                        "the board finished booting (~30 s)")

    def _context():
        sdr = open_sdr(args.uri, args.buffer_size)
        if is_uhd(sdr):
            detail = f"opens, FPGA loaded: {sdr.describe()}"
            close_sdr(sdr)
            return True, detail
        del sdr
        return True, "IIO context opens, both RX channels enabled"

    def _uhd_import():
        ok, err = try_import_hardware("uhd")
        if not ok:
            return False, (f"{type(err).__name__} -- not importable in THIS Python; use the "
                           "`gr` conda interpreter")
        return True, f"UHD {uhd.get_version_string()}"

    def _fpga_image():
        import uhd_radio
        try:
            dev_args = uhd_radio.device_args_from_uri(args.uri)
        except FileNotFoundError as e:
            return False, str(e)
        img = dict(kv.split("=", 1) for kv in dev_args.split(",") if "=" in kv).get("fpga", "")
        if not os.path.isfile(img):
            return False, f"fpga={img} does not exist"
        return True, os.path.basename(img)

    def _uhd_find():
        find_args = ",".join(kv for kv in args.uri[4:].split(",")
                             if kv.strip() and not kv.strip().startswith("fpga="))
        found = uhd.find(find_args)
        if not found:
            return False, (f"no UHD device matches {find_args!r} -- USB cable, power, "
                           "`uhd_find_devices`")
        return True, "; ".join(d.to_string() for d in found)

    def _usb3():
        if sys.platform != "darwin":
            return True, "not checked on this OS (uhd_usrp_probe says 'Operating over USB 3')"
        import subprocess
        out = subprocess.run(["system_profiler", "SPUSBDataType"], capture_output=True,
                             text=True, timeout=30).stdout
        i = out.find("Ettus Research")
        if i < 0:
            return False, "no Ettus Research device in system_profiler (firmware not loaded?)"
        speeds = [ln.split(":", 1)[1].strip() for ln in out[max(0, i - 800):i].splitlines()
                  if ln.strip().startswith("Speed:")]
        speed = speeds[-1] if speeds else "unknown"
        ok = "Gb/s" in speed
        return ok, (f"{speed}" + ("" if ok else " -- USB 2: use a USB 3 port and cable"))

    def _disk():
        usage = shutil.disk_usage(args.outdir if os.path.isdir(args.outdir) else ".")
        free_gb = usage.free / 1e9
        minutes = free_gb * 1e9 / (80e6 * 60)
        ok = free_gb > 5
        return ok, (f"{free_gb:.1f} GB free (~{minutes:.0f} min of capture at 80 MB/s)"
                    + ("" if ok else " -- clear old captures"))

    def _session():
        s = load_session(args.outdir)
        if not s:
            return True, "no saved session yet (run sweep + gains to create one)"
        bits = ([f"lo={float(s['lo']) / 1e6:.6f} MHz"] if "lo" in s else []) + \
               [f"{k}={s[k]:g}" for k in ("gain0", "gain1") if k in s]
        roles = dsp.ChannelRoles.from_dict(s.get("channel_roles"))
        return True, f"{', '.join(bits)}; {roles.describe()}"

    print("\nHost environment (no radio needed):")
    check("python interpreter", _python)
    check("numpy / scipy", _numpy)
    check("DSP chain self-tests", _dsp_tests)
    check("saved session", _session)
    check("capture disk space", _disk)

    backend = board_backend(args.uri)
    print(f"\nRadio: {board_name(backend)} at {args.uri} (needs the board powered and cabled):")
    dylib_ok = adi_ok = ping_ok = uhd_ok = True
    if backend == "uhd":
        uhd_ok = check("UHD import", _uhd_import)
        img_ok = check("vendor FPGA image (Kintex)", _fpga_image)
        found_ok = uhd_ok and check("B210 found on USB", _uhd_find)
        if uhd_ok and img_ok and found_ok:
            if check("UHD device opens (FPGA loads)", _context):
                check("USB 3 SuperSpeed", _usb3)
        else:
            print("  [skip] UHD device opens                  "
                  "(needs UHD, the Kintex image and a board on USB)")
    else:
        dylib_ok = check("libiio dylib present", _dylib)
        adi_ok = check("pyadi-iio import", _adi)
        ping_ok = check("board responds to ping", _ping)
        if adi_ok and ping_ok:
            check("IIO context opens", _context)
        else:
            print("  [skip] IIO context opens                 "
                  "(needs pyadi-iio and a reachable board)")

    failed = [name for name, ok, _d, _f in checks if not ok]
    print()
    print("=" * 70)
    if not failed:
        print("ALL CHECKS PASS -- you are clear to run:  sweep -> gains -> mapping -> coherence")
    else:
        print(f"{len(failed)} CHECK(S) FAILED: {', '.join(failed)}")
        if not dylib_ok or not adi_ok:
            print("\n  For the driver problems, README section 3 has the full fix. Short version:")
            print("    export DYLD_LIBRARY_PATH=/opt/homebrew/lib")
            print("    /opt/homebrew/Caskroom/miniforge/base/bin/python3 bring_up.py doctor")
        if not uhd_ok:
            print("\n  UHD lives in the `gr` conda env:")
            print("    /opt/homebrew/Caskroom/miniforge/base/envs/gr/bin/python3 bring_up.py doctor")
        if not ping_ok:
            print("\n  For the network problem, README section 2. Short version:")
            print('    networksetup -setmanual "AX88179B" 192.168.3.10 255.255.255.0')
            print("    ping -c 3 192.168.3.1")
        print("\n  Offline modes (analyze, selftest) work regardless of the radio checks.")
    print("=" * 70)
    if failed:
        sys.exit(1)


# =============================================================================
# Mode 6: monitor -- live coherence readout while you aim the antenna
# =============================================================================

def cmd_monitor(args):
    """Field report section 4 recommendation 2, made into a tool.

    The single highest-leverage fix identified on 2026-09-19 is a more
    directive reference antenna, because cancellation performance tracked raw
    inter-channel coherence directly. Aiming an antenna against a number you
    can only see by running a full capture-and-analyse cycle is hopeless; this
    prints that number a few times a second, with a bar, so you can point the
    antenna and watch it respond.

    Cheap frames on purpose -- this is a live instrument, not a measurement.
    """
    print_header("MONITOR -- live inter-channel coherence")
    apply_session_defaults(args)
    roles = session_roles(args)
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo,
                       args.gain0, args.gain1, roles=roles)
    fs = cfg["sample_rate_hz"]
    n = int(args.frame_samples)

    print(f"\n{roles.describe()}")
    print(f"Frame: {n:,} samples ({n / fs * 1e3:.1f} ms).  Ctrl-C to stop.\n")
    print(f"  {'coherence':>10}  {'lag':>4}  {'cancel':>8}  verdict")
    print(f"  {'-' * 10}  {'-' * 4}  {'-' * 8}  {'-' * 40}")

    history = []
    best = 0.0
    try:
        while True:
            ch0, ch1 = capture_samples(sdr, n)
            ref, surv = roles.split(ch0, ch1)
            coh = dsp.coherence(ref, surv, fs=fs)
            go, headline, _detail = dsp.coherence_verdict(coh.value)
            history.append(coh.value)
            best = max(best, coh.value)

            bar_len = int(round(coh.value * 40))
            bar = "#" * bar_len + "." * (40 - bar_len)
            gate = int(round(dsp.COHERENCE_GO_NOGO * 40))
            bar = bar[:gate] + "|" + bar[gate + 1:]      # go/no-go line marked in the bar
            print(f"  {coh.value:10.3f}  {coh.lag:+4d}  "
                  f"{dsp.expected_cancellation_db(coh.value):7.1f}dB  "
                  f"{headline:<9} {bar}")
            if coh.inflated_by_self_structure:
                print(f"    note: stronger ridge {coh.outside_value:.3f} at lag "
                      f"{coh.outside_lag:+d} -- illuminator self-structure, not coherence")
            if args.interval > 0:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n\nStopped.")

    if history:
        arr = np.array(history)
        print(f"  {len(arr)} frames: median {np.median(arr):.3f}, best {best:.3f}, "
              f"worst {arr.min():.3f}")
        go, headline, detail = dsp.coherence_verdict(float(np.median(arr)))
        print(f"  Median verdict: {headline}")
        for line in _wrap(detail, 74):
            print(f"    {line}")
        if best > np.median(arr) + 0.08:
            print(f"\n  Coherence varied by {best - arr.min():.2f} across the session -- the "
                  "pointing that produced the best number is worth going back to.")


# =============================================================================
# Mode 7: capture -- radar data, streamed to disk
# =============================================================================

# B210 captures up to this size are received into RAM in one burst and written
# afterwards. Measured in the field 2026-09-30: a 5 s capture streamed to the
# external USB exFAT drive (captures/) overflowed twice and lost 0.43 s, the
# first gap 55 ms in; the same capture to the internal disk had 0 overflows.
# 2 GiB = ~27 s at 10 MSPS (peak RAM ~2x that with a slip correction).
UHD_RAM_CAPTURE_BYTES = 2 * 1024 ** 3


def _ram_capture(sdr, outdir, n_samples, fs, sidecar_meta, max_file_bytes):
    """B210: receive the whole capture in one timed burst, THEN write it."""
    check_free_space(outdir, n_samples * CAPTURE_DTYPE.itemsize)
    print(f"    receiving {n_samples / fs:.1f} s into RAM (no disk writes while the radio "
          "streams), then writing ...")
    t0 = time.time()
    rows = sdr.read_rows(n_samples)
    t_rx = time.time() - t0
    ovf, dropped, first_gap = sdr.last_overflows, sdr.last_dropped_samples, sdr.last_first_gap
    rows_per_file = int(max_file_bytes // CAPTURE_DTYPE.itemsize)
    files = []
    for idx, start in enumerate(range(0, n_samples, rows_per_file)):
        fname = f"capture_{idx:04d}.npy"
        fpath = os.path.join(outdir, fname)
        np.save(fpath, rows[start:start + rows_per_file])
        files.append({"file": fname, "samples": int(min(rows_per_file, n_samples - start)),
                      "bytes": os.path.getsize(fpath)})
    elapsed = time.time() - t0
    if ovf:
        print(f"    GAPS: {ovf} overflow(s), {dropped:,} samples dropped; gap-free for the "
              f"first {min(first_gap or 0, n_samples) / fs:.1f} s (measured, not estimated)")
    sidecar = dict(sidecar_meta)
    sidecar.update({
        "backend": "uhd",
        "capture_path": "ram",
        "overflows": int(ovf),
        "dropped_samples": int(dropped),
        "gapfree_samples_estimate": int(n_samples if first_gap is None else min(first_gap, n_samples)),
        "gapfree_measured": True,
        "dtype": "structured: [('ch0_i','<i2'),('ch0_q','<i2'),('ch1_i','<i2'),('ch1_q','<i2')]",
        "bytes_per_sample_row": CAPTURE_DTYPE.itemsize,
        "total_samples": int(n_samples),
        "samples_per_file_max": rows_per_file,
        "n_files": len(files),
        "files": files,
        "interrupted": False,
        "wall_clock_s": elapsed,
        "receive_s": t_rx,
        "effective_msps": n_samples / t_rx / 1e6 if t_rx > 0 else 0.0,
    })
    with open(os.path.join(outdir, "capture_meta.json"), "w") as f:
        json.dump(sidecar, f, indent=2)
    # stream_stats is what cmd_capture / the live burst report from
    sdr.stream_stats = {"overflows": int(ovf), "dropped_samples": int(dropped),
                        "first_gap_row": first_gap, "rows": int(n_samples)}
    return n_samples, files, False, t_rx


def stream_capture(sdr, outdir, n_samples, fs, sidecar_meta, max_file_bytes,
                   progress_every=2.0, restore_kernel_buffers=4,
                   ram_limit_bytes=UHD_RAM_CAPTURE_BYTES):
    """Capture straight to disk, one buffer at a time, never holding it all in RAM.

    The old path accumulated every sample as complex128 in a list, concatenated
    it, converted it, and only then wrote it out -- roughly 40 bytes per sample
    of peak memory, so a 40 s capture at 10 MSPS needed ~2 GB of RAM and a 120 s
    one needed ~6 GB. Both 120 s attempts on 2026-09-19 died (a broken pipe and
    a hard process kill).

    Writing incrementally through a memory-mapped .npy holds peak memory at one
    rx buffer regardless of capture length, and the file stays a plain .npy that
    np.load reads normally. It also means a capture interrupted at 38 s leaves
    38 s of valid data on disk instead of nothing.

    On the B210 the capture is one continuous UHD stream, and gaps are
    MEASURED: overflows and time-stamp jumps are counted, and the sidecar's
    gap-free prefix is the row where the first one happened.
    """
    os.makedirs(outdir, exist_ok=True)
    if is_uhd(sdr) and n_samples * CAPTURE_DTYPE.itemsize <= ram_limit_bytes:
        return _ram_capture(sdr, outdir, n_samples, fs, sidecar_meta, max_file_bytes)
    check_free_space(outdir, n_samples * CAPTURE_DTYPE.itemsize)

    rows_per_file = int(max_file_bytes // CAPTURE_DTYPE.itemsize)
    files = []
    written = 0
    uhd_stream = is_uhd(sdr)
    deep = False if uhd_stream else set_kernel_buffers(sdr, CAPTURE_KERNEL_BUFFERS)
    queue_samples = CAPTURE_KERNEL_BUFFERS * int(getattr(sdr, "rx_buffer_size", 1 << 17)) if deep \
        else 4 * int(getattr(sdr, "rx_buffer_size", 1 << 17))
    t0 = time.time()
    t_report = t0
    interrupted = False
    carry = None      # rows read past the end of one chunk file, for the next

    try:
        if uhd_stream:
            sdr.start_stream()
        while written < n_samples:
            this_file = min(rows_per_file, n_samples - written)
            fname = f"capture_{len(files):04d}.npy"
            fpath = os.path.join(outdir, fname)
            arr = np.lib.format.open_memmap(fpath, mode="w+",
                                            dtype=CAPTURE_DTYPE, shape=(this_file,))
            filled = 0
            try:
                while filled < this_file:
                    rows, carry = (carry, None) if carry is not None else (raw_rx_rows(sdr), None)
                    if rows is not None:      # fast path: straight copy, no conversion
                        got = min(len(rows), this_file - filled)
                        arr[filled:filled + got] = rows[:got]
                        if got < len(rows):
                            # A buffer straddling the chunk-file boundary: keep
                            # the rest for the next file. Dropping it left an
                            # unrecorded one-buffer gap every 2 GiB.
                            carry = rows[got:]
                    else:
                        d = sdr.rx()
                        got = min(len(d[0]), this_file - filled)
                        c0 = np.asarray(d[0][:got])
                        c1 = np.asarray(d[1][:got])
                        sl = arr[filled:filled + got]
                        sl["ch0_i"] = np.round(c0.real).astype(np.int16)
                        sl["ch0_q"] = np.round(c0.imag).astype(np.int16)
                        sl["ch1_i"] = np.round(c1.real).astype(np.int16)
                        sl["ch1_q"] = np.round(c1.imag).astype(np.int16)
                    filled += got
                    now = time.time()
                    if now - t_report >= progress_every:
                        done = written + filled
                        print(f"    {done / fs:6.1f} s / {n_samples / fs:.1f} s "
                              f"({100 * done / n_samples:5.1f}%), "
                              f"{done / (now - t0) / 1e6:.2f} MSPS effective")
                        t_report = now
            except KeyboardInterrupt:
                interrupted = True
            finally:
                arr.flush()
                del arr
                if filled < this_file:
                    # Truncate the memmap down to what was actually captured, so
                    # the file stays a valid .npy of the right length rather than
                    # a full-size one padded with zeros that look like real data.
                    part = np.load(fpath, mmap_mode="r")[:filled].copy()
                    np.save(fpath, part)
            written += filled
            if filled > 0:
                files.append({"file": fname, "samples": int(filled),
                              "bytes": os.path.getsize(fpath)})
            elif os.path.exists(fpath):
                os.remove(fpath)
            if interrupted:
                break
    finally:
        if uhd_stream:
            sdr.stop_stream()
        elapsed = time.time() - t0
        if deep:
            set_kernel_buffers(sdr, restore_kernel_buffers)
        eff = (written / elapsed / 1e6) if elapsed > 0 else 0.0
        sidecar = dict(sidecar_meta)
        if uhd_stream:
            st = dict(sdr.stream_stats)
            first_gap = st.get("first_gap_row")
            if first_gap is not None and written:
                print(f"    GAPS: {st['overflows']} overflow(s), "
                      f"{st['dropped_samples']:,} samples dropped; gap-free for the first "
                      f"{min(first_gap, written) / fs:.1f} s (measured, not estimated)")
            sidecar.update({
                "backend": "uhd",
                "overflows": int(st["overflows"]),
                "dropped_samples": int(st["dropped_samples"]),
                "gapfree_samples_estimate": int(written if first_gap is None
                                                else min(first_gap, written)),
                "gapfree_measured": True,
            })
        else:
            gapfree = gapfree_samples_estimate(eff, fs, queue_samples)
            if gapfree is not None and written:
                print(f"    gap-free estimate: first {min(gapfree, written) / fs:.1f} s "
                      f"({CAPTURE_KERNEL_BUFFERS if deep else 4}-buffer queue at "
                      f"{eff:.2f} MSPS read rate); after that, buffers were dropped")
            sidecar.update({
                "kernel_buffers": CAPTURE_KERNEL_BUFFERS if deep else 4,
                "gapfree_samples_estimate": (int(written) if gapfree is None
                                             else int(min(gapfree, written))),
            })
        sidecar.update({
            "dtype": "structured: [('ch0_i','<i2'),('ch0_q','<i2'),('ch1_i','<i2'),('ch1_q','<i2')]",
            "bytes_per_sample_row": CAPTURE_DTYPE.itemsize,
            "total_samples": int(written),
            "samples_per_file_max": rows_per_file,
            "n_files": len(files),
            "files": files,
            "interrupted": interrupted,
            "wall_clock_s": elapsed,
            "effective_msps": (written / elapsed / 1e6) if elapsed > 0 else 0.0,
        })
        with open(os.path.join(outdir, "capture_meta.json"), "w") as f:
            json.dump(sidecar, f, indent=2)

    return written, files, interrupted, elapsed


def cmd_capture(args):
    print_header("CAPTURE -- radar I/Q to disk")
    apply_session_defaults(args)
    roles = session_roles(args)

    if args.duration > RELIABLE_CAPTURE_SECONDS and not args.allow_long:
        raise BringUpError(
            f"--duration {args.duration:g} s exceeds the {RELIABLE_CAPTURE_SECONDS:g} s that "
            "proved reliable on 2026-09-19. Two 120 s attempts failed that day (a broken-pipe "
            "network error and a hard process kill) while every capture at or under 40 s "
            "completed.\n"
            "  Prefer several shorter captures -- they are also easier to analyse, since the "
            "processing chain works one frame at a time anyway.\n"
            f"  If you really want one long run: re-run with --allow-long. Captures now stream "
            "to disk, so an interrupted long capture keeps whatever it got rather than losing "
            "everything."
        )

    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo,
                       args.gain0, args.gain1, roles=roles)
    fs = cfg["sample_rate_hz"]
    n_samples = int(round(args.duration * fs))
    if is_uhd(sdr) and n_samples * CAPTURE_DTYPE.itemsize > UHD_RAM_CAPTURE_BYTES:
        print(f"\nNOTE: {args.duration:g} s is longer than the "
              f"{UHD_RAM_CAPTURE_BYTES / CAPTURE_DTYPE.itemsize / fs:.1f} s the B210 receives "
              "into RAM, so it streams to disk while receiving -- which overflowed to the "
              "external drive on 2026-09-30 (0.43 s lost in 5 s). Shorter captures avoid it.")

    # A quick coherence reading before committing. This is the check that would
    # have reframed the whole 2026-09-19 afternoon: it takes a fraction of a
    # second and tells you whether the capture you are about to take can
    # support the conclusion you want from it.
    ch0, ch1, = capture_samples(sdr, min(2_000_000, n_samples))
    ref, surv = roles.split(ch0, ch1)
    coh = dsp.coherence(ref, surv, fs=fs)
    go, headline, detail = dsp.coherence_verdict(coh.value)
    print(f"\nPre-capture coherence: {coh.describe()}")
    print(f"  verdict: {headline} -- expected cancellation "
          f"~{dsp.expected_cancellation_db(coh.value):.1f} dB")
    for line in _wrap(detail, 74):
        print(f"    {line}")
    if not go and not args.force:
        raise BringUpError(
            f"Coherence {coh.value:.3f} is below the {dsp.COHERENCE_GO_NOGO:.2f} go/no-go line. "
            "A moving-target capture from here will reproduce the 2026-09-19 null result.\n"
            "  Re-aim the reference antenna -- `python3 bring_up.py monitor` shows this number "
            "live while you do.\n"
            "  A stationary-target test at short range IS still worth taking at this coherence "
            "(that is the one thing that worked that day). To take it, re-run with --force, or "
            "use --label to record what you are testing."
        )

    print(f"\nCapturing {args.duration:.1f} s ({n_samples:,} samples/channel, "
          f"~{n_samples * CAPTURE_DTYPE.itemsize / 1e9:.2f} GB) -- streaming to disk. Ctrl-C "
          "stops early and keeps what was captured.")
    outdir = make_run_dir(args.outdir, f"capture_{args.label}" if args.label else "capture")

    sidecar_meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        # Absolute start (unix s), as bursts record it: lines the capture up
        # with an external clock -- e.g. a phone's GPX track (gpx_truth.py).
        "t_start_unix": time.time(),
        "label": args.label,
        "note": args.note,
        "sample_rate_hz": fs,
        "rf_bandwidth_hz": cfg["rf_bandwidth_hz"],
        "lo_hz": cfg["lo_hz"],
        "gain_control_mode_chan0": cfg["gain_control_mode_chan0"],
        "gain_control_mode_chan1": cfg["gain_control_mode_chan1"],
        "rx_hardwaregain_chan0_db": cfg["rx_hardwaregain_chan0_db"],
        "rx_hardwaregain_chan1_db": cfg["rx_hardwaregain_chan1_db"],
        "channel_alignment": cfg.get("channel_alignment"),
        "duration_s": args.duration,
        "channel_roles": roles.to_dict(),
        "pre_capture_coherence": coh.value,
        "pre_capture_coherence_verdict": headline,
    }
    written, files, interrupted, elapsed = stream_capture(
        sdr, outdir, n_samples, fs, sidecar_meta, args.max_file_bytes)

    print(f"\n  wrote {written:,} samples ({written / fs:.2f} s) in {len(files)} file(s), "
          f"{elapsed:.1f} s wall clock, {written / elapsed / 1e6:.2f} MSPS effective")
    if interrupted:
        print("  (interrupted -- the sidecar records the true length, so this capture is "
              "still fully usable)")
    dropped = 1.0 - (written / elapsed) / fs if elapsed > 0 else 0
    if is_uhd(sdr):
        st = sdr.stream_stats
        if st.get("overflows"):
            print(f"  WARNING: {st['overflows']} overflow(s), {st['dropped_samples']:,} samples "
                  "dropped (measured by UHD). The sidecar's gap-free prefix stops at the first; "
                  "`analyze` stays inside it. Check the disk keeps up with 80 MB/s.")
        else:
            print("  0 overflows -- the whole capture is contiguous (measured by UHD).")
    elif not interrupted and dropped > 0.02:
        print(f"  WARNING: effective rate is {dropped * 100:.1f}% below the configured "
              f"{fs / 1e6:.2f} MSPS -- the link may be dropping samples. A partially dropped "
              "capture looks fine but corrupts every coherence measurement made from it.")
    close_sdr(sdr)
    print(f"  {outdir}")
    print(f"\nNext:  python3 bring_up.py analyze {outdir}")


# =============================================================================
# Mode 8: analyze -- the validated processing chain, offline
# =============================================================================

def write_analysis_plots(capture_dir, maxhold, history, lo_hz):
    """The two session-level views: max-hold surface, and detections over time.

    Modelled on the displays 30hours/blah2 puts on its web front end, which
    are the two that make a whole capture legible at a glance:

      max-hold        -- transient noise flattens under an element-wise
                         maximum while anything persistent accumulates, so the
                         direct-path ridge, the zero-Doppler clutter line and
                         the illuminator's self-ambiguity bins all light up.
                         This is the picture of what the masks should be
                         removing -- and of whether they are removing too much.
      detections/time -- a real target draws a smooth continuous curve out of
                         a field of uncorrelated false alarms; a fixed
                         artifact draws a dead-flat horizontal line. It is the
                         eyeball version of the TrackBeforeDetect test, and it
                         shows the frames TBD rejected as well as the ones it
                         kept.

    Returns the list of paths written.
    """
    written = []

    if maxhold.n_frames:
        db = maxhold.db()
        fig, ax = plt.subplots(figsize=(11, 6))
        im = ax.pcolormesh(maxhold.range_m() / 1000.0, maxhold.doppler_hz, db,
                           shading="nearest", cmap="viridis")
        fig.colorbar(im, ax=ax, label="dB above median")
        ax.set_xlabel("Bistatic excess path (km)")
        ax.set_ylabel("Bistatic Doppler (Hz)")
        ax.set_title(f"Max-hold delay-Doppler -- {maxhold.n_frames} frames "
                     f"({os.path.basename(os.path.normpath(capture_dir))})")
        secax = ax.secondary_yaxis(
            "right",
            functions=(lambda f: dsp.speed_for_doppler_m_s(f, lo_hz),
                       lambda v: dsp.doppler_for_speed_hz(v, lo_hz)))
        secax.set_ylabel("Radial speed (m/s, monostatic-equivalent)")
        fig.tight_layout()
        path = os.path.join(capture_dir, "maxhold.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)

    a = history.arrays()
    if len(a["t_s"]):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
        sc = ax1.scatter(a["t_s"], a["range_m"] / 1000.0, c=a["snr_db"],
                         s=18, cmap="viridis")
        fig.colorbar(sc, ax=ax1, label="SNR (dB)")
        ax1.set_ylabel("Bistatic excess path (km)")
        ax1.set_title("Detections over time -- a target curves, an artifact sits flat")
        for d, frac in history.persistent_delay_bins():
            ax1.axhline(d * dsp.C_M_S / maxhold.fs / 1000.0, color="crimson",
                        lw=0.8, ls="--", alpha=0.7)
            ax1.annotate(f"delay {d} ({frac*100:.0f}% of frames)",
                         xy=(a["t_s"][0], d * dsp.C_M_S / maxhold.fs / 1000.0),
                         fontsize=7, color="crimson", va="bottom")
        ax2.scatter(a["t_s"], a["doppler_hz"], c=a["snr_db"], s=18, cmap="viridis")
        ax2.axhline(0.0, color="0.4", lw=0.8)
        ax2.set_ylabel("Bistatic Doppler (Hz)")
        ax2.set_xlabel("Time into capture (s)")
        fig.tight_layout()
        path = os.path.join(capture_dir, "detections_over_time.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)

    return written


def cmd_analyze(args):
    """Run the full chain over a recorded capture. No radio needed.

    This is where the 2026-09-19 analysis stops being throwaway scripts. Every
    countermeasure the field report arrived at -- self-ambiguity masking, the
    subframe notch, Doppler-edge exclusion, track-before-detect -- is applied
    by default, so a result here is already filtered for the artifact classes
    that cost that session most of its time.
    """
    print_header(f"ANALYZE -- {args.capture}")
    meta_path = os.path.join(args.capture, "capture_meta.json")
    if not os.path.isfile(meta_path):
        raise BringUpError(
            f"No capture_meta.json in {args.capture!r}.\n"
            "  Point this at one capture run directory, e.g.\n"
            "    python3 bring_up.py analyze captures/coherence_20260919_205825"
        )
    with open(meta_path) as f:
        meta = json.load(f)

    fs = float(meta["sample_rate_hz"])
    lo_hz = float(meta.get("lo_hz", DEFAULT_LO_HZ))
    total = int(meta["total_samples"])
    roles = dsp.capture_roles(meta, args.ref_chan)

    # Resolve the search window. An explicit flag always wins; otherwise
    # --short-range narrows it, because searching the 9 km / +/-590 km/h
    # aircraft window for a car costs detections rather than just time.
    if args.max_delay is None:
        args.max_delay = (dsp.SHORT_RANGE_SEARCH["max_delay_samples"]
                          if args.short_range else 300)
    if args.max_doppler is None:
        args.max_doppler = (dsp.SHORT_RANGE_SEARCH["max_doppler_hz"]
                            if args.short_range else 2000.0)

    if args.snr_threshold is None:
        args.snr_threshold = dsp.CFAR_SNR_THRESHOLD_DB if args.floor == "range" else 10.0
    frame = int(args.frame_samples)
    explicit = getattr(args, "explicitly_set", set())
    # A Live-tab recording is contiguous FRAMES with GAPS between them. A CAF
    # frame that straddled a gap would correlate across a time jump, so the
    # frame length is the recorded one, and frame times are the recorded ones.
    frame_times = None
    frame_offsets = None                 # live recordings: the recorded frames' own offsets
    if meta.get("contiguous") is False:
        rec_len = meta.get("frame_len")
        if not rec_len:
            raise BringUpError(f"{args.capture!r} is a live recording with mixed frame "
                               "lengths; replay it in the GUI instead.")
        if "frame_samples" in explicit and frame != int(rec_len):
            raise BringUpError(
                f"{args.capture!r} was recorded live as separate {rec_len:,}-sample frames "
                f"with gaps between them; --frame-samples {frame:,} would straddle a gap. "
                "Drop the flag (the recorded length is used automatically).")
        frame = int(rec_len)
        recorded = meta["frames"]
        print(f"  LIVE recording: {len(recorded)} separate {frame:,}-sample frames with "
              "gaps between them; using the recorded frame length and times")
        # A frame the live view flagged (B210 overflow inside it / LibreSDR read
        # behind the queue) is two pieces spliced together: 14 of road-V's 87.
        import live_session
        flags = live_session.live_gap_flags(args.capture, meta)
        keep = [fr for fr, bad in zip(recorded, flags) if args.include_gaps or not bad]
        if len(keep) < len(recorded):
            print(f"  {len(recorded) - len(keep)} of them were flagged live with a receive gap "
                  "INSIDE the frame -- skipped (--include-gaps to analyse them anyway)")
        if not keep:
            raise BringUpError(f"Every recorded frame of {args.capture!r} was flagged with a "
                               "receive gap (--include-gaps to analyse them anyway).")
        frame_times = [float(fr["t_rel"]) for fr in keep]
        frame_offsets = [int(fr["offset"]) for fr in keep]
    # Every frame by default: --frames 20 used to cover only the first 2 s of a
    # 5 s burst, or the first ~minute of a live session -- passes after that
    # were never looked at.
    available = len(frame_offsets) if frame_offsets else max(1, total // frame)
    n_frames = available if args.frames is None else min(int(args.frames), available)
    # Captures from the fast reader record how much of their start is
    # gap-free (the host reads ~6.5-8.7 of the radio's 10 MSPS). Frames past
    # that may contain dropped buffers -- a Doppler-smeared CAF that looks
    # like data. Stay inside it unless told otherwise.
    gapfree = meta.get("gapfree_samples_estimate")
    if gapfree is not None and frame_times is None and int(gapfree) < total:
        clean = int(gapfree) // frame
        if not args.include_gaps:
            if clean < 1:
                raise BringUpError(
                    f"Only the first {int(gapfree) / fs:.2f} s of this capture is gap-free, "
                    f"shorter than one {frame / fs * 1e3:.0f} ms frame. Use a shorter "
                    "--frame-samples, or --include-gaps to analyse anyway.")
            if n_frames > clean:
                print(f"  gap-free prefix: {int(gapfree) / fs:.2f} s -> analysing {clean} of "
                      f"{n_frames} frame(s); later frames may contain dropped buffers "
                      "(--include-gaps to analyse them anyway)")
                n_frames = clean
    print(f"  {total:,} samples ({total / fs:.1f} s) at {fs / 1e6:.3f} MSPS, LO {lo_hz / 1e6:.3f} MHz")
    print(f"  {roles.describe()}")
    if "channel_roles" not in meta and args.ref_chan is None:
        print("  (this capture predates role recording; reading it under the confirmed "
              "wiring for this rig -- pass --ref-chan to override)")
    print(f"  analysing {n_frames} frame(s) of {frame:,} samples "
          f"({frame / fs * 1e3:.1f} ms each)")
    for ev in meta.get("events", []):
        if ev.get("kind") != "system":
            print(f"  event mark  t={ev['t_rel']:7.2f} s  {ev['text']}")
    # ECA-B batches that would cancel or mirror a slow car's Doppler (see
    # pcr_dsp.eca_b_max_batches) are capped in short-range mode unless asked for.
    if args.short_range and args.cancel == "eca-b" and "batches" not in explicit:
        cap = dsp.eca_b_max_batches(frame, fs, dsp.SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"])
        if args.batches > cap:
            print(f"  ECA-B batches {args.batches} -> {cap}: shorter batches cancel a slow "
                  "target's Doppler and leave a mirror image (pass --batches to override)")
            args.batches = cap

    # --- self-ambiguity, once per capture ---------------------------------
    ch0, ch1, _ = dsp.load_capture(args.capture, max_samples=frame,
                                   offset=frame_offsets[0] if frame_offsets else 0)
    ref, surv = roles.split(ch0, ch1)
    cond_drift = None
    if args.condition_ref:
        # The self-ambiguity must describe the reference the CAF actually uses.
        pr = dsp.periodic_reference_part(ref, fs)
        print(f"\n{pr.describe()}")
        if pr.applied:
            ref = ref - pr.periodic
            cond_drift = pr.drift_samples       # the board's clock offset: constant, reuse it
    print("\nReference-channel self-ambiguity (the illuminator correlating with itself):")
    self_amb = dsp.self_ambiguity(ref, fs, max_delay_samples=args.max_delay,
                                  max_doppler_hz=args.max_doppler)
    prof, floor = dsp.self_ambiguity_profile(self_amb)
    # The masking profile must match the CAF geometry, but a NARROW search
    # window makes the robust floor useless: inside 32 bins everything is
    # skirt, so "median + N sigma" finds no outlier and masks nothing. Profile
    # the skirt separately over a wide span for the feasibility verdict.
    wide_prof = prof
    if args.max_delay < 300:
        _wide = dsp.self_ambiguity(ref, fs, max_delay_samples=300,
                                   max_doppler_hz=args.max_doppler)
        wide_prof, _ = dsp.self_ambiguity_profile(_wide)
    hot = np.argsort(prof)[::-1][:8]
    print("  Any bin flagged ILLUMINATOR SELF-STRUCTURE is the transmitter's own waveform:")
    print("  not clutter and not a target. Whether it is actually MASKED is a separate")
    print("  question and is reported per-bin in the 'masked' column -- this table's")
    print("  verdict is a fixed >10 dB level, while the mask uses a robust sigma test")
    print("  over the measured distribution, and the two do not always agree. A bin")
    print("  that reads ILLUMINATOR but masked=no still competes for the frame peak.")

    # --- per-frame chain ---------------------------------------------------
    # The Live tab's window (6 frames, 4 hits), not one that grows with the
    # number of frames analysed: over a whole 50-frame burst that needed 25
    # hits, so a car present for 2 s could never confirm.
    tbd = dsp.TrackBeforeDetect(n_frames=6, min_hits=4, snr_threshold_db=args.snr_threshold)
    tbd.set_kinematics(lo_hz, fs)
    tbd_scaled = False
    kf = None
    kf_confirmed = 0
    maxhold = dsp.MaxHold()
    _probe = dsp.process_frame(
        ref, surv, fs, lo_hz,
        cancel=None if args.cancel == "none" else args.cancel,
        n_taps=args.taps, n_batches=args.batches,
        max_delay_samples=args.max_delay, max_doppler_hz=args.max_doppler,
        self_amb=None if args.no_self_ambiguity_mask else self_amb,
        mask_kwargs=dict(dsp.SHORT_RANGE_MASK_KWARGS) if args.short_range else None,
        floor=args.floor,
    )
    _pm, _pd = _probe.mask.mask, _probe.caf.delay_samples
    print(f"  {'delay':>7} {'level':>9}   {'masked':<8} verdict")
    for d in sorted(hot):
        verdict = "ILLUMINATOR SELF-STRUCTURE" if prof[d] > 10 else \
                  ("elevated" if prof[d] > 6 else "ordinary")
        _idx = np.where(_pd == d)[0]
        if len(_idx):
            _left = int(_pm[:, int(_idx[0])].sum())
            _masked = "yes" if _left == 0 else f"no ({_left} left)"
        else:
            _masked = "n/a"
        print(f"  {d:7d} {prof[d]:+8.1f} dB   {_masked:<8} {verdict}")
    # Scan EVERY delay bin, not just the eight printed above: the leak that
    # matters is precisely the bin strong enough to keep winning frames but not
    # strong enough to reach the top of the table, so a top-N check cannot see
    # it. Found this way on the 2026-09-19 capture: delay 29 reads +13.6 dB
    # (illuminator by this table's >10 dB rule) yet keeps all 130 of its
    # Doppler bins, and went on to take the peak in 38% of 150 frames.
    _leaky = []
    for _d in range(len(prof)):
        if prof[_d] <= 10:
            continue
        _idx = np.where(_pd == _d)[0]
        if len(_idx) and int(_pm[:, int(_idx[0])].sum()) > 0:
            _leaky.append((int(_d), float(prof[_d])))
    if _leaky:
        _shown = ", ".join(f"{d} ({lvl:+.1f} dB)" for d, lvl in _leaky[:8])
        _frac = len(_leaky) / max(1, len(prof))
        print(f"  NOTE: {len(_leaky)} of {len(prof)} delay bins ({_frac*100:.0f}%) sit above this")
        print(f"  table's fixed >10 dB verdict yet are not masked: {_shown}"
              f"{' ...' if len(_leaky) > 8 else ''}")
        if _frac > 0.2:
            print("  At this fraction the >10 dB LABEL is the miscalibrated one, not the mask.")
            print("  A broad elevated shoulder near low delay is the direct path's ambiguity")
            print("  skirt: real illuminator structure, but spread over many bins rather than")
            print("  spiking, so a robust OUTLIER test correctly declines to call it a spike.")
            print("  Masking it all would cost a large slice of the delay axis for little")
            print("  gain -- this is how the 73%-masked defaults happened. Read it as: peaks")
            print("  landing in this shoulder are low-confidence, not that the mask is broken.")
        else:
            print("  These compete for the frame peak. Check them on the detections-over-time")
            print("  plot: a bin winning a large fraction of frames is structure, not a target.")
    history = dsp.DetectionHistory()
    mask_kwargs = dict(dsp.SHORT_RANGE_MASK_KWARGS) if args.short_range else None
    if args.short_range:
        print("\nSHORT-RANGE mode (cars / drones, not aircraft):")
        print(dsp.short_range_report(fs, lo_hz))
        print("  Detection here rests on the Doppler axis, not range -- at this sample")
        print("  rate a car is inside the first delay bin or two.")
        print(f"  search window     = {args.max_delay} delay bins "
              f"({args.max_delay * dsp.delay_bin_m(fs) / 1000:.1f} km), "
              f"+/-{args.max_doppler:.0f} Hz "
              f"(+/-{dsp.speed_for_doppler_m_s(args.max_doppler, lo_hz) * 3.6:.0f} km/h)")
        print("  Narrower than the aircraft window on purpose: every extra eligible bin is")
        print("  another chance for noise to out-peak the target at the same threshold.")
        _canc0 = _probe.cancellation.cancellation_db if _probe.cancellation else 0.0
        _feas = dsp.short_range_feasibility(wide_prof, _canc0, fs=fs,
                                            last_bin=args.max_delay - 1)
        print()
        print(f"  SHORT-RANGE GO/NO-GO (predicted from the reference's skirt): {_feas.headline}")
        print(f"    {_feas.detail}")
        if not _feas.go:
            print("    A short-range target sits INSIDE the direct path's ambiguity skirt.")
            print("    Masking cannot help -- masking the skirt means masking the search --")
            print("    so the echo is visible only if cancellation pushes the skirt below")
            print("    it. Cancellation tracks inter-channel coherence (report section 3),")
            print("    so this is the reference-antenna problem, measured at the geometry")
            print("    that makes it worst. Fix the antenna before spending a field day.")
    print(f"\nPer-frame chain (cancellation: {args.cancel}; SNR floor: {args.floor}, "
          f"threshold {args.snr_threshold:g} dB"
          + (f"; residual weighted 1/power per {args.weight_ms:g} ms" if args.weight_ms else "")
          + ("; reference conditioned (10 ms-periodic part removed)" if args.condition_ref else "")
          + "):")
    print(f"  {'#':>3} {'t (s)':>7} {'coh':>6} {'cancel':>8} {'delay':>7} {'doppler':>9} "
          f"{'snr':>7}  track  kalman")
    rows = []
    cells_per_frame, cell_times, dop_res = [], [], None
    skirt_losses = []
    verdict = None
    for i in range(n_frames):
        ch0, ch1, _ = dsp.load_capture(args.capture, max_samples=frame,
                                       offset=frame_offsets[i] if frame_offsets else i * frame)
        ref, surv = roles.split(ch0, ch1)
        fr = dsp.process_frame(
            ref, surv, fs, lo_hz,
            cancel=None if args.cancel == "none" else args.cancel,
            n_taps=args.taps, n_batches=args.batches,
            max_delay_samples=args.max_delay, max_doppler_hz=args.max_doppler,
            self_amb=None if args.no_self_ambiguity_mask else self_amb,
            mask_kwargs=mask_kwargs,
            floor=args.floor,
            weight_segment=int(round(args.weight_ms * 1e-3 * fs)),
            condition_reference=args.condition_ref, conditioning_drift=cond_drift,
        )
        if fr.conditioning is not None and fr.conditioning.applied:
            ref = ref - fr.conditioning.periodic   # the skirt measurement uses the CAF's reference
            cond_drift = fr.conditioning.drift_samples
        t_i = frame_times[i] if frame_times else i * frame / fs
        if not tbd_scaled:
            tbd.scale_to(fr.caf)          # smoothness limits from the real search span
            tbd_scaled = True
        verdict = tbd.update(fr.detection, t=t_i)
        if kf is None:
            kf = dsp.RangeDopplerKalman(lo_hz, fs, doppler_res_hz=fr.caf.doppler_resolution_hz,
                                        snr_threshold_db=args.snr_threshold)
        kst = kf.update(t_i, fr.detection)
        kf_confirmed += kst.confirmed
        kcol = (f"{kst.status[0].upper()} {kst.range_m:5.0f} m {kst.doppler_hz:+6.1f} Hz"
                if kst.status != "none" else "-")
        canc = f"{fr.cancellation.cancellation_db:7.2f}" if fr.cancellation else "      -"
        if fr.detection:
            print(f"  {i:3d} {t_i:7.2f} {fr.coherence.value:6.3f} {canc} "
                  f"{fr.detection.delay_samples:7d} {fr.detection.doppler_hz:+9.0f} "
                  f"{fr.detection.snr_db:6.1f}  {'HIT' if verdict.confirmed else '-':<5}  {kcol}")
        else:
            print(f"  {i:3d} {t_i:7.2f} {fr.coherence.value:6.3f} {canc} "
                  f"{'-':>7} {'-':>9} {'-':>7}  {'-':<5}  {kcol}")
        maxhold.push(fr.caf)
        history.push(t_i, fr.detection)
        if args.short_range:
            try:
                skirt_losses.append(dsp.skirt_loss_db(
                    ref, fr.cancellation.residual if fr.cancellation else surv, fs,
                    max_delay_samples=args.max_delay, max_doppler_hz=args.max_doppler,
                    notch_hz=dsp.SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"]))
            except ValueError:
                pass                          # frame too short for the measurement
        cells = dsp.top_cells(fr.caf, fr.mask.mask, n=5, floor=args.floor)
        cells_per_frame.append(cells)
        cell_times.append(t_i)
        dop_res = fr.caf.doppler_resolution_hz
        rows.append({
            "frame": i, "t_s": t_i, "coherence": fr.coherence.value,
            "cancellation_db": fr.cancellation.cancellation_db if fr.cancellation else None,
            "detection": dataclasses.asdict(fr.detection) if fr.detection else None,
            "tbd_confirmed": verdict.confirmed,
            "kalman": kst.to_dict(),
            "top_cells": cells,
        })
        if i == 0:
            print(f"      mask: {fr.mask.summary()}")

    print()
    print("=" * 70)
    hit_t = [r["t_s"] for r in rows if r["tbd_confirmed"]]
    if hit_t:
        print(f"TBD TARGET in {len(hit_t)} of {len(rows)} frames (t = {hit_t[0]:.2f} .. "
              f"{hit_t[-1]:.2f} s, the 'HIT' rows) -- the Live tab's TARGET test (6 frames, 4 hits).")
        if verdict and verdict.confirmed:
            print(f"  last frame: {verdict.reason}")
        if tbd.max_doppler_step > 150.0:
            # The target-free 2026-09-19 capture lights 96 of 300 frames here.
            print(f"  CAUTION: in this +/-{args.max_doppler:g} Hz window TBD lets the Doppler jump "
                  f"{tbd.max_doppler_step:.0f} Hz between")
            print("  frames (15 % of the span) -- too loose to tell a target from clutter (open")
            print("  item since 2026-09-28). Judge by the MULTI-TARGET CHAINS below, or rerun with")
            print("  --short-range for cars.")
        else:
            print("  A peak that persists AND moves smoothly across frames: the pattern the")
            print("  2026-09-19 artifacts could not produce. A pointer, not yet a detection -- TARGET")
            print("  lit 1.6-8.5 % of empty-sky frames on 2026-09-28. Check the chains below, the")
            print("  empty-scene controls and, with a GPS log, gpx_truth.py.")
    else:
        print(f"NO CONFIRMED TRACK: {verdict.reason if verdict else 'no frames analysed'}")
        print("  Single-frame peaks above threshold are expected and are not detections --")
        print("  LTE's own structure and static multipath both produce them. A detection")
        print("  requires persistence AND smooth movement across frames.")
    print("=" * 70)

    print(f"  Kalman: confirmed track in {kf_confirmed}/{n_frames} frames "
          "(an estimate through the frame peaks -- not a detection by itself)")

    measured = None
    if skirt_losses:
        measured = dsp.measured_skirt(skirt_losses, fs)
        print()
        print(f"SHORT-RANGE GO/NO-GO (MEASURED in the cancelled surveillance, {measured.n_frames} "
              f"frames): {measured.headline()}")
        print(f"  sensitivity lost to the residual skirt, dB, by delay bin: {measured.table()}")
        print("  (floor of each delay column vs the same with the surveillance decorrelated;")
        print("  0 dB = the bin is noise-limited. This is the figure of merit for a shielded")
        print("  surveillance antenna, where the prediction above assumes a skirt it lacks.)")
        if measured.n_frames < dsp.SKIRT_MIN_FRAMES:
            print(f"  NOTE: only {measured.n_frames} frame(s) -- the per-bin figure wanders by up to "
                  "~3 dB; use more frames.")

    # Several targets at once: TBD and the Kalman filter follow ONE peak per
    # frame, which hops between cars on a busy road. The chains keep the top
    # five cells per frame and follow each one that persists with its own
    # kinematics (see pcr_dsp.link_chains).
    chains = dsp.link_chains(cells_per_frame, cell_times, fs=fs, lo_hz=lo_hz,
                             doppler_tol_hz=max(15.0, 2 * (dop_res or 0.0)),
                             doppler_res_hz=dop_res)
    target_chains, lte_chains = dsp.split_lte_chains(chains)
    print()
    print(f"MULTI-TARGET CHAINS (top 5 cells per frame, >= 4 consecutive frames holding the "
          f"delay its own Doppler predicts, +/-1 bin, and Doppler within "
          f"{max(15.0, 2 * (dop_res or 0.0)):.0f} Hz): {len(target_chains)}")
    for c in target_chains[:8]:
        print(f"    {c.describe(fs)}")
    if lte_chains:
        print(f"  set aside as fixed structure, {len(lte_chains)}: their range does not migrate as "
              "their Doppler implies (on an LTE 10 ms frame line, k x 100 Hz, or held for long):")
        for c in lte_chains[:4]:
            print(f"    {c.describe(fs)}")
    if target_chains:
        print("  Noise does not repeat like this (0 chains in 200 synthetic noise bursts; 0 on")
        print("  the 2026-09-30 sky bursts). Fixed structure can: a chain parked in one bin at")
        print("  a Doppler that implies motion is suspect -- compare with the self-ambiguity")
        print("  table and the empty-scene controls before calling it a target.")
    # The track detector the Live tab runs (pcr_dsp.TRACK_DETECTOR, frozen
    # 2026-10-14): the same chains, allowed to skip 1-2 frames a vehicle's echo
    # drops out of, minus the notch edge, bin 1 and cells under 12 dB.
    tracks = dsp.detect_tracks(cells_per_frame, cell_times, fs=fs, lo_hz=lo_hz,
                               doppler_res_hz=dop_res)
    print()
    print(f"TRACK DETECTOR (as on the Live tab; |Doppler| >= "
          f"{dsp.TRACK_DETECTOR['min_doppler_hz']:.0f} Hz, delay >= "
          f"{dsp.TRACK_DETECTOR['min_delay_bins']} bins, >= {dsp.TRACK_DETECTOR['min_snr_db']:.0f} dB, "
          f"seen in >= {dsp.TRACK_DETECTOR['min_hits']} frames, gaps <= "
          f"{dsp.TRACK_DETECTOR['max_miss']}): {len(tracks)}")
    for c in tracks[:8]:
        print(f"    {c.describe(fs)}")
    print()
    print(f"  {maxhold.summary()}")
    print(f"  {history.summary()}")
    stuck = history.persistent_delay_bins()
    if stuck:
        print("  A peak that never leaves one delay bin is fixed structure, not a target.")
        print("  Cross-check these against the self-ambiguity table above; a bin that is")
        print("  hot there is the illuminator, and one that is not is still unexplained.")

    if not args.no_plots:
        try:
            paths = write_analysis_plots(args.capture, maxhold, history, lo_hz)
            for pth in paths:
                print(f"Saved: {pth}")
        except Exception as e:  # noqa: BLE001
            print(f"  (plots skipped: {type(e).__name__}: {e})")

    det_out = os.path.join(args.capture, "detections.json")
    with open(det_out, "w") as f:
        json.dump({"capture": args.capture, "lo_hz": lo_hz, "fs": fs,
                   **history.to_dict()}, f, indent=2)
    print(f"Saved: {det_out}")

    out = os.path.join(args.capture, "analysis_results.json")
    with open(out, "w") as f:
        json.dump({
            "capture": args.capture,
            "channel_roles": roles.to_dict(),
            "params": {"frame_samples": frame, "frames": n_frames, "cancel": args.cancel,
                       "taps": args.taps, "batches": args.batches,
                       "max_delay": args.max_delay, "max_doppler": args.max_doppler,
                       "self_ambiguity_mask": not args.no_self_ambiguity_mask,
                       "floor": args.floor, "snr_threshold_db": args.snr_threshold},
            "self_ambiguity_floor_db": floor,
            "self_ambiguity_hot_bins": {int(d): float(prof[d]) for d in sorted(hot)},
            "frames": rows,
            "track_confirmed": bool(verdict.confirmed) if verdict else False,
            "tbd_target_frames": len(hit_t),
            "track_reason": verdict.reason if verdict else None,
            "chains": [c.to_dict() for c in chains],
            "tracks": [c.to_dict() for c in tracks],
            "track_detector": dict(dsp.TRACK_DETECTOR),
            "measured_skirt": ({"loss_db": [float(x) for x in measured.loss_db],
                                "clear_from_bin": measured.clear_from,
                                "clear_db": measured.clear_db, "frames": measured.n_frames}
                               if measured else None),
        }, f, indent=2)
    print(f"Saved: {out}")


def cmd_static(args):
    """Stationary-target test -- field report Trial A, made repeatable.

    This is the one technique that produced a clean, confirmed detection on
    2026-09-19, and it needs no Doppler processing because a static target has
    no Doppler. It was done by hand that day; recommendation 6 asks for it at
    3/6/10 m in one continuous capture, to turn it into a sensitivity-vs-range
    curve. That is a lot of arithmetic to do by hand three times, so: here.
    """
    print_header(f"STATIC -- stationary-target test on {args.capture}")
    meta_path = os.path.join(args.capture, "capture_meta.json")
    if not os.path.isfile(meta_path):
        raise BringUpError(f"No capture_meta.json in {args.capture!r}.")
    with open(meta_path) as f:
        meta = json.load(f)

    if meta.get("contiguous") is False:
        raise BringUpError(
            f"{args.capture!r} is a Live Radar recording: separate frames with GAPS between "
            "them, so its sample count is not a time axis and --event-start/--event-end "
            "would land on the wrong data. Run static on a burst (Cmd+B) or a capture.")
    fs = float(meta["sample_rate_hz"])
    total = int(meta["total_samples"])
    roles = dsp.capture_roles(meta, args.ref_chan)
    seg_samples = int(round(args.segment * fs))
    n_segments = max(1, total // seg_samples)

    print(f"  {total / fs:.1f} s at {fs / 1e6:.3f} MSPS, {roles.describe()}")
    if meta.get("note"):
        print(f"  note: {meta['note']}")
    print(f"  {n_segments} segments of {args.segment:g} s\n")

    # One segment at a time: a 30 s capture is 300 M samples, which as
    # complex64 across two channels would be ~5 GB held at once.
    segs = []
    for i in range(n_segments):
        ch0, ch1, _ = dsp.load_capture(args.capture, max_samples=seg_samples,
                                       offset=i * seg_samples)
        ref, surv = roles.split(ch0, ch1)
        segs.append(dsp.segment_stats(ref, surv, fs, index=i, t_start=i * args.segment))

    res = dsp.static_target_verdict(segs, args.event_start, args.event_end,
                                    min_significance=args.min_significance)

    ratios = np.array([s.ratio_db for s in segs])
    lo_r, hi_r = ratios.min(), ratios.max()
    span = max(hi_r - lo_r, 1e-6)
    print(f"  {'t (s)':>9} {'surv RMS':>9} {'ref RMS':>9} {'ratio dB':>9} {'coh':>6}  "
          f"surv/ref ratio")
    for s in segs:
        inside = (args.event_start is not None and args.event_end is not None
                  and s.t_start >= args.event_start and s.t_end <= args.event_end)
        bar = "#" * int(round((s.ratio_db - lo_r) / span * 34))
        print(f"  {s.t_start:5.1f}-{s.t_end:3.0f} {s.surv_rms:9.1f} {s.ref_rms:9.1f} "
              f"{s.ratio_db:9.2f} {s.coherence:6.3f}  {bar:<34}"
              f"{' <- event' if inside else ''}")

    print()
    print("=" * 70)
    if res.detected:
        print("STATIONARY TARGET DETECTED")
    elif res.rise_db is None:
        print("TIME SERIES ONLY")
    else:
        print("NO STATIONARY TARGET CONFIRMED")
    for line in _wrap(res.reason, 68):
        print(f"  {line}")
    if res.rise_db is not None:
        print(f"\n  control periods {res.baseline_ratio_db:+.2f} dB "
              f"(scatter {res.baseline_sigma_db:.2f} dB), "
              f"event {res.event_ratio_db:+.2f} dB")
    if res.drift_warning:
        print()
        for line in _wrap("DRIFT: " + res.drift_warning, 68):
            print(f"  {line}")
    print("=" * 70)

    out = os.path.join(args.capture, "static_test_results.json")
    with open(out, "w") as f:
        json.dump({
            "capture": args.capture, "channel_roles": roles.to_dict(),
            "segment_s": args.segment,
            "event_start_s": args.event_start, "event_end_s": args.event_end,
            "segments": [dataclasses.asdict(s) for s in segs],
            "baseline_ratio_db": res.baseline_ratio_db,
            "baseline_sigma_db": res.baseline_sigma_db,
            "event_ratio_db": res.event_ratio_db,
            "rise_db": res.rise_db, "significance": res.significance,
            "global_rise_db": res.global_rise_db,
            "global_significance": res.global_significance,
            "drift_warning": res.drift_warning,
            "detected": res.detected, "reason": res.reason,
        }, f, indent=2)
    print(f"Saved: {out}")


#: The Live Radar tab's integration presets (radar_gui.LiveRadarTab.CPI_PRESETS),
#: which livecheck must cover -- it missed 800 ms when that preset was added.
LIVE_CPI_PRESETS_MS = (50, 100, 200, 400, 800)


def cmd_livecheck(args):
    """Bench check of the live long-frame path -- run first with the board.

    Written 2026-09-29 without a board: the 200 ms default integration relies
    on a deeper libiio queue that is emptied by recreating the RX buffer
    before each frame. None of that has run on hardware. For each preset this
    does exactly what the Live Radar worker does and reports what it costs
    and whether frames could have gaps, so the field day starts from facts.
    """
    print_header("LIVECHECK -- live long-frame path on the real board")
    apply_session_defaults(args)
    sdr = open_sdr(args.uri, args.buffer_size)
    cfg = configure_rx(sdr, args.sample_rate, args.rf_bandwidth, args.lo,
                       args.gain0, args.gain1, roles=session_roles(args))
    fs = cfg["sample_rate_hz"]
    if is_uhd(sdr):
        _livecheck_uhd(sdr, fs, args.frames)
        return
    buf = int(getattr(sdr, "rx_buffer_size", args.buffer_size))
    print(f"\n  {'preset':>8} {'queue':>12} {'mode':>6} {'reset ms':>9} {'read MSPS':>10} "
          f"{'gap-risk':>9} {'frame ms':>9}  verdict")
    safe = []
    for ms in LIVE_CPI_PRESETS_MS:
        n = int(round(ms * 1e-3 * fs))
        kb = live_kernel_buffers(n, buf, fs)
        mode = "reset" if kb > 4 and set_kernel_buffers(sdr, kb) else "flush"
        if mode == "flush":
            kb = 4
        queue_s = kb * buf / fs
        resets, reads, gaps, totals = [], [], 0, []
        for _ in range(args.frames):
            t0 = time.time()
            if mode == "reset":
                reset_rx(sdr)
            else:
                flush_rx(sdr, kb)
            t1 = time.time()
            capture_samples(sdr, n)
            t2 = time.time()
            resets.append(t1 - t0)
            reads.append(n / (t2 - t1) / 1e6)
            gaps += (t2 - t1) - n / fs > 0.9 * queue_s
            totals.append(t2 - t0)
        ok = gaps == 0
        if ok:
            safe.append(ms)
        print(f"  {ms:6d}ms {kb:4d} ({queue_s * 1e3:4.0f}ms) {mode:>6} "
              f"{np.median(resets) * 1e3:9.1f} {np.median(reads):10.2f} "
              f"{gaps:4d}/{args.frames:<4d} {np.median(totals) * 1e3:9.0f}  "
              f"{'OK' if ok else 'GAPS -- do not use live'}")
    set_kernel_buffers(sdr, 4)
    print()
    if safe:
        print(f"  Gap-free integration presets on this laptop/link: "
              f"{', '.join(f'{m} ms' for m in safe)}.")
    else:
        print("  No preset was gap-free. Check the link (1 Gb/s?), close other apps, and")
        print("  consider a lower sample rate. Record the table above in CLAUDE.md.")


def _livecheck_uhd(sdr, fs, n_frames):
    """livecheck on the B210: no kernel queue to size. Each live frame is one
    timed burst, so what matters is whether the host keeps up WITHIN a burst
    -- counted as UHD overflows, per preset."""
    print(f"\n  {'preset':>8} {'read ms':>8} {'read MSPS':>10} {'overflows':>10} "
          f"{'dropped':>9} {'gap frames':>11}  verdict")
    safe = []
    for ms in LIVE_CPI_PRESETS_MS:
        n = int(round(ms * 1e-3 * fs))
        reads, ovf, dropped, gap_frames = [], 0, 0, 0
        for _ in range(n_frames):
            t0 = time.time()
            capture_samples(sdr, n)
            reads.append(time.time() - t0)
            rep = rx_gap_report(sdr)
            ovf += rep["overflows"]
            dropped += rep["dropped_samples"]
            gap_frames += bool(rep["overflows"] or rep["dropped_samples"])
        ok = gap_frames == 0
        if ok:
            safe.append(ms)
        print(f"  {ms:6d}ms {np.median(reads) * 1e3:8.0f} {n / np.median(reads) / 1e6:10.2f} "
              f"{ovf:10d} {dropped:9d} {gap_frames:5d}/{n_frames:<5d}  "
              f"{'OK' if ok else 'GAPS -- do not use live'}")
    close_sdr(sdr)
    print()
    print("  B210: each frame is one timed burst, contiguous by construction; the read")
    print("  time includes the ~10 ms timed-start lead. Overflows are counted by UHD.")
    if safe:
        print(f"  Gap-free integration presets on this laptop: {', '.join(f'{m} ms' for m in safe)}.")
    else:
        print("  No preset was gap-free. Check the USB 3 link (doctor) and close other apps.")


def cmd_selftest(args):
    print_header("SELFTEST -- DSP chain validation (no hardware needed)")
    dsp.run_self_tests()
    print("\nThe processing chain matches its known-answer tests. This covers the two")
    print("analysis bugs that cost most of the 2026-09-19 session -- a Doppler search")
    print("pinned to its own window boundary, and a correlation convention that put")
    print("echoes at negative lag -- plus the channel-role swap that hides them entirely.")


# =============================================================================
# CLI
# =============================================================================

def build_parser():
    p = argparse.ArgumentParser(
        prog="bring_up.py",
        description=(
            "LibreSDR / B210 Kintex-7 (AD9361 2x2 MIMO) bring-up & diagnostics for a passive "
            "coherent radar front end. Run order: sweep -> gains -> mapping -> coherence."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        # main() reads the typed flag names from argv so session.json cannot
        # override them; an abbreviation (--samp) slipped past that silently.
        allow_abbrev=False,
    )
    p.add_argument("--uri", default=BOARDS["LibreSDR (Ethernet, libiio)"],
                    help="radio: ip:<addr> = LibreSDR over libiio; uhd:<device args> = B210 "
                         "Kintex-7 over UHD, e.g. uhd:type=b200 or uhd:serial=30AA038 (the "
                         "vendor Kintex FPGA image is added unless fpga= is given). Default: "
                         "the board saved in the session file, else the LibreSDR")
    p.add_argument("--sample-rate", type=float, default=10e6,
                    help="RX sample rate, Hz (hard-capped at the board's measured link ceiling: "
                         "10 MSPS LibreSDR, 20 MSPS B210)")
    p.add_argument("--rf-bandwidth", type=float, default=10e6, help="RX analog filter bandwidth, Hz")
    p.add_argument("--gain0", type=float, default=DEFAULT_GAIN0_DB,
                    help="chan0 (surveillance on this rig) rx_hardwaregain, dB")
    p.add_argument("--gain1", type=float, default=DEFAULT_GAIN1_DB,
                    help="chan1 (reference on this rig) rx_hardwaregain, dB")
    p.add_argument("--ref-chan", type=int, default=None, choices=[0, 1],
                    help="which logical channel carries the REFERENCE antenna. Default: from "
                         "the session file, else chan1 (confirmed by disconnect test on this rig)")
    p.add_argument("--buffer-size", type=int, default=2 ** 17, help="rx buffer size (must be power of 2)")
    p.add_argument("--outdir", default="./captures", help="base output directory")

    sub = p.add_subparsers(dest="mode", required=True)
    _add_parser = sub.add_parser          # every mode refuses abbreviations too
    sub.add_parser = lambda *a, **kw: _add_parser(*a, allow_abbrev=False, **kw)

    sub.add_parser("doctor", help="Preflight: environment, driver, board, disk, session")

    sub.add_parser("selftest", help="Validate the DSP chain (no hardware needed)")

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
    gp.add_argument("--lo", type=float, default=DEFAULT_LO_HZ)

    mp = sub.add_parser("mapping", help="Identify which logical channel = which SMA port")
    mp.add_argument("--lo", type=float, default=DEFAULT_LO_HZ)
    mp.add_argument("--label", default=None, help="tag for this run, e.g. 'baseline' or 'ref-disconnected'")
    mp.add_argument("--disconnected", choices=["reference", "surveillance"], default=None,
                     help="which antenna is unplugged for THIS run. Set it and the tool works "
                          "out the channel mapping for you and saves it to the session file, "
                          "instead of leaving you to infer and remember it")

    cp = sub.add_parser("coherence", help="Go/no-go phase-coherence gate (THE important one)")
    cp.add_argument("--lo", type=float, default=DEFAULT_LO_HZ)
    cp.add_argument("--duration", type=float, default=1.0, help="capture length, seconds")
    cp.add_argument("--block-size", type=int, default=4096, help="samples per phase-estimate block")
    cp.add_argument("--xcorr-samples", type=int, default=200000,
                     help="samples used for the cross-correlation lag search (kept small: it's O(n log n) via FFT but no need to burn time/memory correlating the whole capture)")
    cp.add_argument("--drift-threshold-deg-per-s", type=float, default=1.0)
    cp.add_argument("--phase-std-threshold-deg", type=float, default=5.0)
    cp.add_argument("--max-file-bytes", type=int, default=EXFAT_SAFE_MAX_FILE_BYTES,
                     help="max bytes per capture chunk file (must stay under exFAT's 4 GiB limit)")

    lc = sub.add_parser("livecheck",
                        help="Bench check of live long frames on the board: buffer reset "
                             "cost, read rate and gap risk per integration preset")
    lc.add_argument("--lo", type=float, default=DEFAULT_LO_HZ)
    lc.add_argument("--frames", type=int, default=15, help="frames per preset")

    mo = sub.add_parser("monitor",
                        help="Live inter-channel coherence readout -- use while aiming the "
                             "reference antenna (field report rec 2)")
    mo.add_argument("--lo", type=float, default=DEFAULT_LO_HZ)
    mo.add_argument("--frame-samples", type=int, default=400_000,
                     help="samples per coherence estimate (40 ms at 10 MSPS)")
    mo.add_argument("--interval", type=float, default=0.3, help="seconds between readings")

    cap = sub.add_parser("capture", help="Record radar I/Q to disk (streamed, duration-capped)")
    cap.add_argument("--lo", type=float, default=DEFAULT_LO_HZ)
    cap.add_argument("--duration", type=float, default=20.0,
                     help="capture length, seconds (B210: up to ~26.8 s is received into "
                          "RAM; longer streams to disk, which overflowed to the external "
                          "drive on 2026-09-30)")
    cap.add_argument("--label", default=None,
                      help="short tag for the run directory, e.g. 'walk-3m' or 'aircraft'")
    cap.add_argument("--note", default=None,
                      help="free text recorded in the sidecar -- what you were testing, "
                           "where the target was, what you expected")
    cap.add_argument("--allow-long", action="store_true",
                      help=f"permit --duration above {RELIABLE_CAPTURE_SECONDS:g} s "
                           "(two 120 s attempts failed on 2026-09-19)")
    cap.add_argument("--force", action="store_true",
                      help="capture even if pre-capture coherence is below the go/no-go line")
    cap.add_argument("--max-file-bytes", type=int, default=EXFAT_SAFE_MAX_FILE_BYTES,
                      help="max bytes per capture chunk file (must stay under exFAT's 4 GiB limit)")

    an = sub.add_parser("analyze", help="Run the full processing chain over a capture (no radio)")
    an.add_argument("capture", help="capture run directory, e.g. captures/capture_walk-3m_...")
    an.add_argument("--frames", type=int, default=None,
                    help="how many frames to process (default: all -- inside the gap-free "
                         "prefix, and the unflagged frames of a live recording)")
    an.add_argument("--frame-samples", type=int, default=1_000_000,
                     help="samples per frame (100 ms at 10 MSPS -> 10 Hz Doppler resolution)")
    an.add_argument("--cancel", choices=["eca-b", "clean", "none"], default="eca-b",
                     help="clutter cancellation method")
    an.add_argument("--taps", type=int, default=64, help="ECA-B delay taps")
    an.add_argument("--batches", type=int, default=8, help="ECA-B batches")
    an.add_argument("--max-delay", type=int, default=None,
                     help="delay bins to search (default: 300, or 32 with --short-range)")
    an.add_argument("--max-doppler", type=float, default=None,
                     help="Doppler half-span, Hz (default: 2000, or 400 with --short-range)")
    an.add_argument("--include-gaps", action="store_true",
                     help="analyse frames beyond the capture's recorded gap-free prefix too")
    an.add_argument("--floor", choices=list(dsp.FLOOR_MODES), default="range",
                     help="noise floor for peak SNR: 'range' = per delay bin (CFAR, default "
                          "since 2026-09-28), 'global' = one median for the whole map (old)")
    an.add_argument("--snr-threshold", type=float, default=None,
                     help="per-frame SNR a peak must exceed to count toward a track")
    an.add_argument("--condition-ref", action="store_true",
                     help="remove the reference's 10 ms-periodic LTE signal from the copy the CAF "
                          "uses (ECA-B still models the full reference; pcr_dsp."
                          "periodic_reference_part). Opt-in -- see CLAUDE.md for what it does "
                          "and does not change on real captures")
    an.add_argument("--weight-ms", type=float, default=0.0,
                     help="weight the cancelled surveillance by 1/(its power) per this many ms "
                          "(0 = off, the default). Opt-in for POOR geometry: +1.5..3 dB where "
                          "coherence was low on 2026-10-02, but up to -2 dB at coherence 0.99 "
                          "(pcr_dsp.residual_power_weight)")
    stt = sub.add_parser("static",
                         help="Stationary-target test: per-segment surveillance/reference "
                              "power ratio (field report Trial A, rec 6)")
    stt.add_argument("capture", help="capture run directory")
    stt.add_argument("--segment", type=float, default=1.0, help="segment length, seconds")
    stt.add_argument("--event-start", type=float, default=None,
                     help="seconds into the capture when the target appeared")
    stt.add_argument("--event-end", type=float, default=None,
                     help="seconds into the capture when the target left")
    stt.add_argument("--min-significance", type=float, default=3.0,
                     help="how many baseline sigmas the ratio must rise to count")

    an.add_argument("--no-self-ambiguity-mask", action="store_true",
                     help="disable self-ambiguity masking (field report rec 3) -- for "
                          "comparison against how the 2026-09-19 analysis was run")
    an.add_argument("--short-range", action="store_true",
                     help="target cars/drones, not aircraft. At 10 MSPS one delay bin is "
                          "30 m, so a short-range target sits inside the default 3-bin "
                          "direct-path mask and is erased before detection runs. This "
                          "keeps only the true direct-path bin and widens the "
                          "zero-Doppler notch instead -- detection then rests on the "
                          "Doppler axis, where 30 km/h sits at ~102 Hz against a 45 Hz notch")
    an.add_argument("--no-plots", action="store_true",
                     help="skip writing maxhold.png / detections_over_time.png")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Which options the user actually typed, so apply_session_defaults() can
    # tell "not passed" from "passed a value equal to the default". Comparing
    # against parser defaults cannot distinguish those, and getting it wrong
    # would let a stale session file silently override an explicit flag.
    typed = set()
    for token in sys.argv[1:]:
        if token.startswith("--"):
            typed.add(token[2:].split("=")[0].replace("-", "_"))
    args.explicitly_set = typed

    os.makedirs(args.outdir, exist_ok=True)
    if args.mode in RADIO_MODES:
        resolve_board(args)
    try:
        {
            "doctor": cmd_doctor,
            "selftest": cmd_selftest,
            "livecheck": cmd_livecheck,
            "sweep": cmd_sweep,
            "gains": cmd_gains,
            "mapping": cmd_mapping,
            "coherence": cmd_coherence,
            "monitor": cmd_monitor,
            "capture": cmd_capture,
            "analyze": cmd_analyze,
            "static": cmd_static,
        }[args.mode](args)
    except BringUpError as e:
        sys.stderr.write(f"\nERROR: {e}\n")
        sys.exit(1)
    except dsp.CaptureError as e:
        sys.stderr.write(f"\nERROR reading capture: {e}\n")
        sys.exit(1)
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted.\n")
        sys.exit(130)


if __name__ == "__main__":
    main()
