#!/usr/bin/env python3
"""
uhd_radio.py -- the USRP B210 Kintex-7 (OpenSourceSDRLab) behind the SAME
attribute surface as pyadi-iio's adi.ad9361.

WHY AN ADAPTER. Everything above bring_up.py's hardware layer -- every CLI
mode, the calibration wizard, the diagnostics panels, the live view -- talks
to the radio through pyadi-style attributes (sdr.rx_lo, sdr.sample_rate,
sdr.rx_hardwaregain_chan0, ...) and a handful of bring_up helpers. sim_board
already proved that surface is enough to run all of it. So the B210 gets the
same surface over uhd.usrp.MultiUSRP, and `bring_up.open_sdr` hands one back
for a `uhd:` URI. Nothing above the hardware layer knows which board it is.

Facts this relies on, measured on the board (serial 30AA038, 2026-09-30):

  * SAMPLE SCALE. UHD's sc16 delivers the AD9361's 12-bit samples on a 16-bit
    scale: the ADC noise floor reads ~14-17 counts (one 12-bit LSB x 16) and
    gain 76 reaches ~2500 without clipping. Everything in bring_up -- dBFS,
    the -6..-3 dBFS gain targets, clip detection at 0.99 x 2047, the int16
    capture format -- is in 12-bit counts, so samples are scaled by 1/16
    (rounded, clipped to the 12-bit range) on the way in. Skipping that would
    make every channel look 24 dB hot and clip detection meaningless.
  * CONTIGUOUS FRAMES. A frame is ONE timed STREAM_MODE_NUM_SAMPS_AND_DONE
    burst of exactly N samples on both channels. There is no free-running
    queue behind it, so there is no stale data to flush and nothing to
    reset -- the libiio queue machinery (flush_rx, reset_rx, kernel buffers)
    is a no-op here.
  * OVERFLOWS END A BURST. When the host falls behind mid-burst, UHD reports
    ERROR_CODE_OVERFLOW and the rest of that burst never arrives (recv times
    out). A new burst is issued for the remainder, and the gap is COUNTED --
    overflows and dropped samples (from the packet time stamps) -- so gap
    flags are measured, not the LibreSDR's read-rate estimate.
  * AGC STATE IS READABLE from the property tree
    (/mboards/0/dboards/A/rx_frontends/{A,B}/gain/agc/enable), so the
    gain_control_mode readback in configure_rx is a real check here, not the
    tautology it is against sim_board.
  * CHANNELS. chan0 = front end A ("FE-RX2") = the port labelled RX2;
    chan1 = front end B ("FE-RX1") = the port labelled RX1 (reference-
    disconnect test 2026-09-30: unplugging the antenna on RX1 dropped chan1
    by 33.6 dB, chan0 by 0.9 dB).
  * GAIN CONTROLS ARE CROSSED WITH THE DATA CHANNELS on this board (field,
    2026-09-30 evening, 10/10 opens): UHD's set_rx_gain(g, 0) moves the samples that
    arrive as chan1, and set_rx_gain(g, 1) those of chan0 -- consistently,
    independent of the slip below. The per-channel front-end CONTROL (gain,
    AGC) is therefore mapped through CONTROL_CHANNEL, so rx_hardwaregain_chanN
    / gain_control_mode_chanN always mean "the samples that come out as chanN",
    as they do on the LibreSDR. Everything else is set identically on both
    channels, so only these two needed mapping. A different B210 or FPGA
    image must re-measure it (raise one gain, see which channel moves).
  * ONE-TICK CHANNEL SLIP. At some device opens (4 of 8 at a 10 MHz master
    clock, 2 of 8 at 20 MHz) chan0 comes out exactly ONE MASTER-CLOCK TICK
    EARLY relative to chan1, and stays that way until the next open --
    stable across retunes, streamer re-creation and time resets. It is an
    init-time property of the board/FPGA (it did not follow the antennas when
    the cables were swapped). A surveillance channel one sample early puts
    the direct path at NEGATIVE delay, which ECA-B's causal taps cannot
    cancel. align_channels() measures it once per open on a common signal and
    corrects it exactly by delaying the early channel; see there.
  * FPGA IMAGE. The stock usrp_b210_fpga.bin (Spartan-6) is REJECTED by this
    board and leaves the FX3 in "state 5" until the USB cable is replugged.
    A `uhd:` URI without `fpga=` therefore gets the vendor Kintex image
    appended, and opening REFUSES rather than letting UHD fall back to the
    stock image when the vendor image cannot be found.

Hardware-free to import: `uhd` is imported when a radio is opened, so
sim_uhd.py can stand a fake module in for it.
"""

import functools
import os
import sys
import threading
import traceback

import numpy as np

import pcr_dsp as dsp

VENDOR_FPGA_IMAGE = "usrp_b210_fpga_kintex7_opensourcesdrlab.bin"
URI_PREFIX = "uhd:"

# Measured with benchmark_rate, both RX channels, 10 s: 0 overruns at 10 and
# 20 MSPS, 2.2 % dropped at 30.72. USB 3, not Ethernet, so the LibreSDR's
# 10 MSPS link ceiling does not apply.
MAX_SAFE_SAMPLE_RATE_HZ = 20e6

SC16_SHIFT = 4                     # 16-bit sc16 -> 12-bit ADC counts
ADC_MIN, ADC_MAX = -2048, 2047
MAX_BURST_SAMPLES = (1 << 28) - 1  # num_samps is a 28-bit field in the FPGA
RECV_CHUNK = 1 << 18               # samples per recv() call, per channel
START_LEAD_S = 0.01                # timed start: 3 ms measured OK, 10 ms margin
RECV_TIMEOUT_S = 0.5
MAX_BURST_RETRIES = 8

# Data channel -> the UHD channel index whose front-end control (gain, AGC)
# acts on it. Crossed on this board; see the module docstring.
CONTROL_CHANNEL = {0: 1, 1: 0}

# Host-side USB receive buffering, added to the device args unless the URI
# sets it. Measured 2026-09-30, 10 bursts per case at 10 MSPS x 2 ch: with
# UHD's default (16 frames, a few ms of data) 500 k and 2 M bursts overflowed
# 1/10 even with nothing between recv() calls, and `livecheck` saw overflows
# on 2-7 of 10 frames per preset; with 512 frames (~8 MB) 0 of 60 overflowed.
DEFAULT_DEVICE_ARGS = {"num_recv_frames": "512"}


def fpga_image_dirs():
    """Where UHD images live: $UHD_IMAGES_DIR, this interpreter's prefix,
    then the `gr` conda env that has UHD 4.10 on this Mac."""
    dirs = []
    env = os.environ.get("UHD_IMAGES_DIR")
    if env:
        dirs.extend(p for p in env.split(os.pathsep) if p)
    dirs.append(os.path.join(sys.prefix, "share", "uhd", "images"))
    dirs.append("/opt/homebrew/Caskroom/miniforge/base/envs/gr/share/uhd/images")
    return dirs


def find_vendor_image():
    for d in fpga_image_dirs():
        path = os.path.join(d, VENDOR_FPGA_IMAGE)
        if os.path.isfile(path):
            return path
    return None


def is_uhd_uri(uri):
    return str(uri).strip().lower().startswith(URI_PREFIX)


def device_args_from_uri(uri):
    """`uhd:serial=30AA038` -> UHD device args, with the vendor Kintex image
    added when no `fpga=` is given and DEFAULT_DEVICE_ARGS for any key not set. Raises FileNotFoundError if that image
    cannot be found (see the module docstring for why that is a refusal)."""
    args = str(uri).strip()[len(URI_PREFIX):].strip().strip(",")
    keys = {kv.split("=", 1)[0].strip() for kv in args.split(",") if kv.strip()}
    if "fpga" not in keys:
        img = find_vendor_image()
        if img is None:
            raise FileNotFoundError(
                f"vendor FPGA image {VENDOR_FPGA_IMAGE} not found in "
                f"{', '.join(fpga_image_dirs())}. Refusing to open: without it UHD loads "
                "the stock Spartan-6 image, which this Kintex board rejects (and then "
                "needs a USB replug). Pass fpga=<path> in the URI or set UHD_IMAGES_DIR.")
        args = ",".join(a for a in (args, f"fpga={img}") if a)
    for key, value in DEFAULT_DEVICE_ARGS.items():
        if key not in keys:
            args = ",".join(a for a in (args, f"{key}={value}") if a)
    return args


def sc16_to_counts(x):
    """Left-justified sc16 -> 12-bit counts: rounded, clipped to the ADC range."""
    return np.clip((x.astype(np.int32) + (1 << (SC16_SHIFT - 1))) >> SC16_SHIFT,
                   ADC_MIN, ADC_MAX)


# Channel-slip check. Frequencies tried when the configured LO has too little
# common signal to decide (strong LTE/GSM downlinks; 796 and 942 MHz were
# 40+ dB up indoors on 2026-09-22 and 2026-09-30).
ALIGN_FALLBACK_LOS = (796e6, 806e6, 942e6, 1842.5e6)
ALIGN_SAMPLES = 1 << 18
ALIGN_MIN_RHO = 0.3                # correlation needed to trust the lag
ALIGN_FRAC_TOL = 0.35              # |fractional lag - integer lag| allowed
ALIGN_EARLY_RATIO = 2.0            # "chan0 early" evidence: rho(-1) >= this x rho(0)


def channel_lag(ch0, ch1, fs, max_lag=2):
    """Relative delay of ch0 against ch1, integer and fractional.

    Returns (peak_lag, frac, rho_peak, rho0): rho(lag) = normalised
    |sum ch0[n] conj(ch1[n - lag])|; peak_lag = -1 means ch0 is one sample
    EARLY. frac is the same delay from the phase slope of the averaged cross
    spectrum -- robust to multipath's frequency selectivity, which is what
    tells a whole-sample slip from a fraction-of-a-sample geometric delay.
    """
    a = np.asarray(ch0, dtype=np.complex128)
    b = np.asarray(ch1, dtype=np.complex128)
    m = max_lag + 1
    rho = {}
    for lag in range(-max_lag, max_lag + 1):
        x = a[m:-m]
        y = np.roll(b, lag)[m:-m]
        den = np.sqrt(np.vdot(x, x).real * np.vdot(y, y).real)
        rho[lag] = float(abs(np.vdot(y, x)) / den) if den > 0 else 0.0
    peak = max(rho, key=rho.get)
    N = 4096
    nb = len(a) // N
    if nb < 2:
        return peak, float("nan"), rho[peak], rho[0]
    C = (np.fft.fft(a[:nb * N].reshape(nb, N), axis=1)
         * np.conj(np.fft.fft(b[:nb * N].reshape(nb, N), axis=1))).sum(0)
    f = np.fft.fftfreq(N, 1 / fs)
    band = np.abs(f) < 0.4 * fs
    w = np.abs(C)
    sel = band & (w > np.percentile(w[band], 30))
    if sel.sum() < 16:                   # no usable cross spectrum: can't tell
        return peak, float("nan"), rho[peak], rho[0]
    order = np.argsort(f[sel])
    ph = np.unwrap(np.angle(C[sel])[order])
    slope = np.polyfit(f[sel][order], ph, 1)[0]
    return peak, float(-slope / (2 * np.pi) * fs), rho[peak], rho[0]


def rows_to_complex(rows):
    ch0 = rows["ch0_i"].astype(np.float32) + 1j * rows["ch0_q"].astype(np.float32)
    ch1 = rows["ch1_i"].astype(np.float32) + 1j * rows["ch1_q"].astype(np.float32)
    return ch0, ch1


def _releases_on_error(fn):
    """On an exception, clear the locals of the finished frames under this
    call before it propagates.

    Found by test_live on this backend: after a link error, the traceback's
    frames still held the rx streamer (a `st` local), which keeps the USB
    device open -- so every reconnect found the board busy and the session
    died. A caller keeping an exception (the GUI hands it to the Tk thread;
    the live worker reconnects inside its except block) must not thereby keep
    the board. Clearing only frames BELOW this call leaves the caller's own
    frames, and the traceback text, intact.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except BaseException as e:
            seen = set()
            exc = e
            while exc is not None and id(exc) not in seen:
                seen.add(id(exc))
                tb = exc.__traceback__
                if tb is not None:
                    traceback.clear_frames(tb.tb_next if exc is e else tb)
                exc = exc.__cause__ or exc.__context__
            raise
    return wrapper


class UhdRadio:
    """adi.ad9361's attribute surface over uhd.usrp.MultiUSRP, 2x2 RX.

    Every public method and setter is wrapped by _releases_on_error, so a
    failed call can never pin the USB device through its traceback."""

    backend = "uhd"
    MAX_SAFE_SAMPLE_RATE_HZ = MAX_SAFE_SAMPLE_RATE_HZ

    @_releases_on_error
    def __init__(self, device_args, antenna="RX2"):
        import uhd
        self._uhd = uhd
        self.device_args = device_args
        self.usrp = uhd.usrp.MultiUSRP(device_args)
        # One lock around every device access: the live view reads frames in a
        # prefetch thread, and close() must wait for a read in flight.
        self._lock = threading.RLock()
        self._channels = [0, 1]
        self.rx_buffer_size = 1 << 17
        self.start_lead_s = START_LEAD_S
        self._streamer = None
        self._streaming = False
        self._fs = None
        # Channel-slip correction for THIS open: out_c[m] = raw_c[m + delay[c]]
        self._delay = (0, 0)
        self._tail = None                  # raw rows carried between stream blocks
        self.alignment = None              # align_channels() result, once per open
        self._scratch = None
        # Gap accounting: totals, the most recent read_rows() call, and the
        # current continuous stream (stream_capture).
        self.overflows_total = 0
        self.last_overflows = 0
        self.last_dropped_samples = 0
        self.last_first_gap = None
        self.stream_stats = {}

        if self.usrp.get_rx_num_channels() < 2:
            n = self.usrp.get_rx_num_channels()
            self.usrp = None
            raise RuntimeError(f"UHD device has {n} RX channel(s); passive radar needs 2 "
                               "(a B210, not a B200)")
        # RX2 on both: the TX/RX port's switch is never involved.
        for ch in self._channels:
            self.usrp.set_rx_antenna(antenna, ch)
        self._fe = self._frontend_paths()

    # -- identity -------------------------------------------------------------
    def _frontend_paths(self):
        spec = self._dev().get_rx_subdev_spec(0)
        text = spec.to_string() if hasattr(spec, "to_string") else str(spec)
        paths = {}
        for ch, part in enumerate(text.split()[:2]):
            db, fe = part.split(":")
            paths[ch] = f"/mboards/0/dboards/{db}/rx_frontends/{fe}"
        # Keyed by DATA channel: the front end that controls it.
        return {data: paths[CONTROL_CHANNEL[data]] for data in paths}

    @_releases_on_error
    def describe(self):
        dev = self._dev()
        names = [dev.get_rx_subdev_name(ch) for ch in self._channels]
        return (f"{dev.get_mboard_name()}  chan0={names[0]}  chan1={names[1]}  "
                f"antenna {dev.get_rx_antenna(0)}/{dev.get_rx_antenna(1)}  "
                f"master clock {self.master_clock_rate / 1e6:.3f} MHz")

    @property
    def master_clock_rate(self):
        return float(self._dev().get_master_clock_rate())

    @_releases_on_error
    def close(self):
        """Release the USB device. Unlike a libiio network context, UHD will
        not open a second handle on the same board, so the reconnect path
        must drop this one first."""
        with self._lock:
            if self._streaming:
                try:
                    self.stop_stream()
                except Exception:  # noqa: BLE001 -- closing anyway
                    pass
            self._streamer = None
            self.usrp = None

    def _dev(self):
        if self.usrp is None:
            raise RuntimeError("UHD radio is closed")
        return self.usrp

    # -- pyadi attribute surface -----------------------------------------------
    @property
    def rx_enabled_channels(self):
        return list(self._channels)

    @rx_enabled_channels.setter
    def rx_enabled_channels(self, chans):
        chans = [int(c) for c in chans]
        if chans != [0, 1]:
            raise ValueError(f"UhdRadio streams both RX channels as [0, 1]; got {chans}")
        self._channels = chans

    @property
    def sample_rate(self):
        with self._lock:
            return float(self._dev().get_rx_rate(0))

    @sample_rate.setter
    @_releases_on_error
    def sample_rate(self, v):
        with self._lock:
            dev = self._dev()
            for ch in self._channels:
                dev.set_rx_rate(float(v), ch)
            # The B210 picks its master clock when a 2-channel streamer is
            # made (40 MHz before, 10 MHz after, measured at 10 MSPS), so make
            # it now and let the readback reflect what will actually run.
            self._streamer = None
            self._ensure_streamer()
            fs = float(dev.get_rx_rate(0))
            if self._fs is not None and fs != self._fs:
                # A new rate can mean a new master clock -- and the slip is
                # one master-clock TICK -- so measure it again.
                self.alignment, self._delay = None, (0, 0)
            self._fs = fs

    @property
    def rx_rf_bandwidth(self):
        with self._lock:
            return float(self._dev().get_rx_bandwidth(0))

    @rx_rf_bandwidth.setter
    @_releases_on_error
    def rx_rf_bandwidth(self, v):
        with self._lock:
            for ch in self._channels:
                self._dev().set_rx_bandwidth(float(v), ch)

    @property
    def rx_lo(self):
        with self._lock:
            return int(round(self._dev().get_rx_freq(0)))

    @rx_lo.setter
    @_releases_on_error
    def rx_lo(self, v):
        # The AD9361 has ONE RX LO for both channels; tune both so UHD's
        # per-channel DSP (CORDIC) state agrees with it.
        with self._lock:
            req = self._uhd.types.TuneRequest(float(v))
            for ch in self._channels:
                self._dev().set_rx_freq(req, ch)

    def _get_gain(self, ch):
        """Gain of the path whose samples arrive as data channel ch."""
        with self._lock:
            return float(self._dev().get_rx_gain(CONTROL_CHANNEL[ch]))

    @_releases_on_error
    def _set_gain(self, ch, v):
        with self._lock:
            self._dev().set_rx_gain(float(v), CONTROL_CHANNEL[ch])

    rx_hardwaregain_chan0 = property(lambda self: self._get_gain(0),
                                     lambda self, v: self._set_gain(0, v))
    rx_hardwaregain_chan1 = property(lambda self: self._get_gain(1),
                                     lambda self, v: self._set_gain(1, v))

    @_releases_on_error
    def _get_gain_mode(self, ch):
        """READ BACK from the device: 'manual' only if AGC is really off."""
        with self._lock:
            tree = self._dev().get_tree()
            path = self._fe[ch] + "/gain/agc/enable"
            if not tree.exists(path):
                return f"unknown (no {path})"
            if not tree.access_bool(path).get():
                return "manual"
            mode_path = self._fe[ch] + "/gain/agc/mode/value"
            mode = tree.access_str(mode_path).get() if tree.exists(mode_path) else "slow"
            return {"fast": "fast_attack"}.get(mode, "slow_attack")

    @_releases_on_error
    def _set_gain_mode(self, ch, mode):
        with self._lock:
            dev = self._dev()
            uch = CONTROL_CHANNEL[ch]
            if mode == "manual":
                dev.set_rx_agc(False, uch)
                return
            dev.set_rx_agc(True, uch)
            mode_path = self._fe[ch] + "/gain/agc/mode/value"
            tree = dev.get_tree()
            if tree.exists(mode_path):
                tree.access_str(mode_path).set("fast" if mode == "fast_attack" else "slow")

    gain_control_mode_chan0 = property(lambda self: self._get_gain_mode(0),
                                       lambda self, v: self._set_gain_mode(0, v))
    gain_control_mode_chan1 = property(lambda self: self._get_gain_mode(1),
                                       lambda self, v: self._set_gain_mode(1, v))

    # -- streaming ------------------------------------------------------------
    def _ensure_streamer(self):
        if self._streamer is None:
            sa = self._uhd.usrp.StreamArgs("sc16", "sc16")
            sa.channels = list(self._channels)
            self._streamer = self._dev().get_rx_stream(sa)
            self._scratch = np.empty((len(self._channels), RECV_CHUNK), dtype=np.uint32)
        return self._streamer

    def _rate(self):
        if self._fs is None:
            self._fs = float(self._dev().get_rx_rate(0))
        return self._fs

    def _issue(self, mode, n=0, now=False):
        uhd = self._uhd
        cmd = uhd.types.StreamCMD(mode)
        if n:
            cmd.num_samps = int(n)
        cmd.stream_now = bool(now)
        if not now:
            # Timed start, so both channels begin on the same sample.
            cmd.time_spec = uhd.types.TimeSpec(
                self._dev().get_time_now().get_real_secs() + self.start_lead_s)
        self._ensure_streamer().issue_stream_cmd(cmd)

    def _recv_chunk(self, out, at, want, md, acct):
        """One recv() into the scratch buffer, converted into out[at:at+k].

        The scratch buffer exists because UHD's Python recv() wants a
        C-contiguous (channels, n) array; a column slice of a bigger one is
        not, and would be silently copied and discarded. Returns k and the
        metadata error code. `acct` tracks time-stamp continuity: a jump in
        the packet time stamps is samples the radio produced and we never got.
        """
        st = self._ensure_streamer()
        want = min(want, RECV_CHUNK)
        buf = self._scratch[:, :want] if want < RECV_CHUNK else self._scratch
        if not buf.flags["C_CONTIGUOUS"]:
            buf = np.empty((len(self._channels), want), dtype=np.uint32)
        k = int(st.recv(buf, md, RECV_TIMEOUT_S))
        if k:
            if md.has_time_spec:
                ticks = int(md.time_spec.to_ticks(self._rate()))
                if acct["next_tick"] is not None and ticks > acct["next_tick"]:
                    acct["dropped"] += ticks - acct["next_tick"]
                    if acct["first_gap"] is None:
                        acct["first_gap"] = acct["base"] + at
                acct["next_tick"] = ticks + k
            v = buf[:, :k].view(np.int16).reshape(len(self._channels), k, 2)
            dst = out[at:at + k].view(np.int16).reshape(k, 4)
            dst[:, 0:2] = sc16_to_counts(v[0])
            dst[:, 2:4] = sc16_to_counts(v[1])
        return k, md.error_code

    @staticmethod
    def _shift(raw, delay, n):
        """n aligned rows from raw rows: out_c[m] = raw_c[m + delay[c]]."""
        d0, d1 = delay
        out = np.empty(n, dtype=dsp.CAPTURE_DTYPE)
        out["ch0_i"], out["ch0_q"] = raw["ch0_i"][d0:d0 + n], raw["ch0_q"][d0:d0 + n]
        out["ch1_i"], out["ch1_q"] = raw["ch1_i"][d1:d1 + n], raw["ch1_q"][d1:d1 + n]
        return out

    @_releases_on_error
    def read_rows(self, n):
        """Exactly n CONTIGUOUS samples on both channels as CAPTURE_DTYPE rows
        (12-bit counts), channel slip corrected: one timed num-samps-and-done
        burst, re-issued for the remainder if an overflow cuts it short. Sets
        last_overflows / last_dropped_samples / last_first_gap for the
        caller's gap flag."""
        n = int(n)
        extra = max(self._delay)
        raw = self._read_raw(n + extra)
        return self._shift(raw, self._delay, n) if extra else raw

    def _read_raw(self, n):
        n = int(n)
        E = self._uhd.types.RXMetadataErrorCode
        with self._lock:
            self._dev()
            if self._streaming:
                raise RuntimeError("read_rows() during a continuous stream")
            out = np.empty(n, dtype=dsp.CAPTURE_DTYPE)
            md = self._uhd.types.RXMetadata()
            acct = {"next_tick": None, "dropped": 0, "first_gap": None, "base": 0}
            got, ovf, retries = 0, 0, 0
            while got < n:
                burst = min(n - got, MAX_BURST_SAMPLES)
                self._issue(self._uhd.types.StreamMode.num_done, burst)
                in_burst = 0
                while in_burst < burst:
                    k, err = self._recv_chunk(out, got, burst - in_burst, md, acct)
                    got += k
                    in_burst += k
                    if err == E.none:
                        continue
                    if err == E.overflow:
                        # The host fell behind. Measured: the burst ends here
                        # and nothing more of it arrives -- drain briefly to be
                        # sure, then re-issue for the remainder at once rather
                        # than sitting out a receive timeout.
                        ovf += 1
                        if acct["first_gap"] is None:
                            acct["first_gap"] = got
                        self._drain(0.02)
                        break
                    if err == E.late:
                        # at least 10 ms: doubling a zero lead would retry forever
                        self.start_lead_s = min(0.2, max(START_LEAD_S, 2 * self.start_lead_s))
                        break
                    if err == E.timeout:
                        break
                    raise RuntimeError(f"UHD receive error: {md.strerror()}")
                if in_burst < burst:
                    retries += 1
                    if retries > MAX_BURST_RETRIES:
                        raise RuntimeError(
                            f"UHD receive stalled: {got:,} of {n:,} samples after "
                            f"{retries - 1} re-issued bursts ({ovf} overflows)")
            self.last_overflows = ovf
            self.last_dropped_samples = int(acct["dropped"])
            self.last_first_gap = acct["first_gap"]
            self.overflows_total += ovf
            return out

    @_releases_on_error
    def capture(self, n):
        """(ch0, ch1) complex64 in 12-bit counts, n contiguous samples."""
        return rows_to_complex(self.read_rows(n))

    @_releases_on_error
    def rx(self):
        """One buffer as [ch0, ch1] complex arrays, like pyadi's rx()."""
        return list(self.capture(self.rx_buffer_size))

    # -- channel slip ------------------------------------------------------------
    @_releases_on_error
    def align_channels(self, fallback_los=ALIGN_FALLBACK_LOS):
        """Measure this open's channel slip on a common signal and correct it.

        Once per open (the slip is fixed until the next one). Tries the
        configured LO first, then the fallback LOs until two bands give the
        same trusted answer, then retunes back; trusted bands that disagree,
        or none, give "unverified". Only a WHOLE one-sample slip with chan0
        EARLY (lag -1, fractional estimate within 0.35 of it) is corrected: a
        geometric delay on one tripod or a few metres of cable is a fraction
        of a sample and must never be "corrected" away, and a +1 lag is a late
        reflection, not a slip (none was ever measured in that direction).
        Returns a dict; verdict is "aligned", "corrected" or "unverified".
        """
        if self.alignment is not None:
            return self.alignment
        with self._lock:
            fs = self._rate()
            lo0 = self.rx_lo
            tried, trusted = [], []
            for lo in (lo0,) + tuple(f for f in fallback_los if abs(f - lo0) > 1e6):
                if lo != lo0:
                    self.rx_lo = lo
                    self._read_raw(ALIGN_SAMPLES // 4)          # settle after retune
                c0, c1 = rows_to_complex(self._read_raw(ALIGN_SAMPLES))
                peak, frac, rho_pk, rho0 = channel_lag(c0, c1, fs)
                m = {"lo_hz": float(lo), "peak_lag": int(peak), "frac_lag": round(frac, 3),
                     "rho_peak": round(rho_pk, 3), "rho_lag0": round(rho0, 3)}
                # Trusted = enough common signal AND the whole-sample peak and
                # the phase-slope delay agree. On the board indoors at
                # 1.8 GHz, |rho| 0.3-0.5 came with a phase slope that was
                # noise (-1.14 on an open that was aligned): |rho| alone
                # would have mis-corrected it.
                # Only lags -1 (the slip: chan0 early, the only kind ever
                # measured on this board) and 0 can be trusted. A clean +1 is
                # what a surveillance channel dominated by a LATE reflection
                # looks like on an aligned open (09-30's sky aim peaked at +3);
                # "correcting" it would put the direct path at lag -1, which
                # ECA-B cannot cancel. Until 2026-10-07 +1 was trusted too.
                m["trusted"] = bool(rho_pk >= ALIGN_MIN_RHO and np.isfinite(frac)
                                    and abs(frac - peak) <= ALIGN_FRAC_TOL and peak in (-1, 0))
                # Earliest-arrival evidence of the slip. On one tripod nothing
                # reaches the surveillance antenna EARLIER than the direct path
                # reaches the reference -- reflections only arrive later -- so
                # a peak at lag -1 well above lag 0 can only be the board's
                # slip. This still works when the surveillance antenna faces
                # away (field 2026-09-30: all 5 bands peaked at -1, e.g. 0.54
                # vs 0.05, while reflections spoiled the phase-slope delay).
                m["early"] = bool(peak == -1 and rho_pk >= ALIGN_MIN_RHO
                                  and rho_pk >= ALIGN_EARLY_RATIO * rho0)
                tried.append(m)
                if m["trusted"]:
                    trusted.append(m)
                    if sum(t["peak_lag"] == peak for t in trusted) >= 2:
                        break                           # two bands agree
                early = [t for t in tried if t["early"]]
                if len(early) >= 2 and not any(t["peak_lag"] == 0 for t in trusted):
                    break
            if self.rx_lo != lo0:
                self.rx_lo = lo0
                self._read_raw(ALIGN_SAMPLES // 4)
            peaks = {t["peak_lag"] for t in trusted}
            early = [t for t in tried if t["early"]]
            best = (max(trusted, key=lambda t: t["rho_peak"]) if trusted
                    else max(tried, key=lambda t: t["rho_peak"]))
            method = "phase-slope agreement"
            if len(early) >= 2 and 0 not in peaks and peaks <= {-1}:
                # Earliest-arrival rule: needs two bands, and no clean band
                # saying "aligned" (a reflection can make a SLIPPED channel
                # look aligned, never an aligned one look slipped).
                verdict, delay, slip = "corrected", (0, 1), 1
                best = max(early, key=lambda t: t["rho_peak"])
                method = "earliest arrival (surveillance cannot lead the direct path)"
            elif len(peaks) != 1:               # none trusted, or trusted bands disagree
                verdict, delay, slip = "unverified", (0, 0), None
            else:
                peak = peaks.pop()
                slip = -peak
                verdict = "aligned" if peak == 0 else "corrected"
                delay = {0: (0, 0), -1: (0, 1), 1: (1, 0)}[peak]   # delay the early channel
            self._delay = delay
            self.alignment = {"verdict": verdict, "slip_samples": slip, "method": method,
                              "delay": list(delay), "measured": best, "tried": tried}
            return self.alignment

    # -- continuous stream: long captures (stream_capture) ----------------------
    @_releases_on_error
    def start_stream(self):
        with self._lock:
            self._dev()
            self._ensure_streamer()
            self.stream_stats = {"overflows": 0, "dropped_samples": 0,
                                 "first_gap_row": None, "rows": 0}
            self._acct = {"next_tick": None, "dropped": 0, "first_gap": None, "base": 0}
            self._tail = None
            self._issue(self._uhd.types.StreamMode.start_cont)
            self._streaming = True

    @_releases_on_error
    def rx_rows(self):
        """Next block of rows: from the running continuous stream if one is
        open, else a fresh burst of rx_buffer_size. bring_up.raw_rx_rows()
        calls this."""
        if not self._streaming:
            return self.read_rows(self.rx_buffer_size)
        E = self._uhd.types.RXMetadataErrorCode
        with self._lock:
            n = int(self.rx_buffer_size)
            out = np.empty(n, dtype=dsp.CAPTURE_DTYPE)
            md = self._uhd.types.RXMetadata()
            acct, stats = self._acct, self.stream_stats
            acct["base"] = stats["rows"]
            got, timeouts = 0, 0
            while got < n:
                k, err = self._recv_chunk(out, got, n - got, md, acct)
                got += k
                if err == E.none:
                    continue
                if err == E.overflow:
                    # Continuous mode: UHD restarts the stream by itself; the
                    # time-stamp jump on the next packet measures the gap.
                    stats["overflows"] += 1
                    self.overflows_total += 1
                    if stats["first_gap_row"] is None:
                        stats["first_gap_row"] = stats["rows"] + got
                    continue
                if err == E.timeout:
                    timeouts += 1
                    if timeouts >= 2:
                        raise RuntimeError("UHD continuous stream timed out")
                    continue
                raise RuntimeError(f"UHD receive error: {md.strerror()}")
            stats["rows"] += got
            stats["dropped_samples"] = int(acct["dropped"])
            if acct["first_gap"] is not None and (stats["first_gap_row"] is None
                                                  or acct["first_gap"] < stats["first_gap_row"]):
                stats["first_gap_row"] = int(acct["first_gap"])
            extra = max(self._delay)
            if not extra:
                return out[:got]
            # Slip correction across block boundaries: keep the last `extra`
            # raw rows, so each channel's shifted stream stays contiguous.
            full = out[:got] if self._tail is None else np.concatenate([self._tail, out[:got]])
            count = len(full) - extra
            self._tail = full[count:].copy()
            return self._shift(full, self._delay, count)

    def _drain(self, timeout):
        """Read and discard whatever is still in flight."""
        md = self._uhd.types.RXMetadata()
        st = self._ensure_streamer()
        for _ in range(256):
            if not st.recv(self._scratch, md, timeout):
                break

    @_releases_on_error
    def stop_stream(self):
        with self._lock:
            if not self._streaming:
                return
            self._streaming = False
            try:
                self._issue(self._uhd.types.StreamMode.stop_cont, now=True)
                self._drain(0.1)
            except Exception:  # noqa: BLE001 -- device may already be gone
                pass
