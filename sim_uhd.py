#!/usr/bin/env python3
"""
sim_uhd.py -- a fake `uhd` Python module, so the B210 backend (uhd_radio.py)
and everything above it can be tested with no board attached.

Unlike sim_board, which REPLACES bring_up.open_sdr, this stands in for the
driver one layer lower: sys.modules["uhd"] is swapped for a fake, so the real
open_sdr -> _open_uhd -> UhdRadio -> MultiUSRP path runs. The signal comes
from sim_board.SimRadio (same carrier, gains, clipping, unpluggable reference,
turn-away decoherence and moving target), so the calibration wizard and the
live tests behave the same on both backends.

It is deliberately STRICTER than sim_board where the real hardware is:
  * samples are sc16 LEFT-JUSTIFIED (12-bit counts x 16), as measured on the
    board -- a missing >>4 shows up as a 24 dB error and clip detection dying
  * gain is quantised to 1 dB (40.5 -> 40), LO readback has a sub-Hz
    residue, so configure_rx's requested-vs-actual readback is not a tautology
  * AGC state is read back from the property tree; STATE.agc_sticks makes
    set_rx_agc(False) not take, so the "gain_control_mode did not take" guard
    can actually be seen to fire (it never can against sim_board)
  * ONE open handle per board: a second MultiUSRP while one is alive raises,
    as UHD does -- the reconnect path must release the old radio first
  * recv() demands a C-contiguous buffer (UHD silently copies otherwise)
  * the stock Spartan-6 image is rejected with "fx3 is in state 5"
  * injectable faults: overflows (a num_done burst then ENDS, as measured),
    late commands, the SimRadio.fail_rx link errors test_live uses, and the
    board's per-open ONE-SAMPLE CHANNEL SLIP (STATE.slip: chan0 comes out one
    sample early for devices opened while it is set)
  * the board's CROSSED GAIN CONTROLS (STATE.gain_swap, on by default like
    the real board): set_rx_gain(g, 0) sets the gain of data chan1

Usage:
    import sim_uhd
    radio = sim_uhd.install()          # fake `uhd` in sys.modules; returns the SimRadio
    sdr = bring_up.open_sdr(sim_uhd.SIM_URI, 1 << 17)
    sim_uhd.STATE.inject_overflow(drop=50_000)
    sim_uhd.uninstall()
"""

import os
import sys
import tempfile
import time
import types
import weakref

import numpy as np

import sim_board

SIM_SERIAL = "SIM0B210"
SIM_URI = "uhd:type=b200"          # no fpga=: exercises the vendor-image lookup
VENDOR_IMAGE = "usrp_b210_fpga_kintex7_opensourcesdrlab.bin"
STOCK_IMAGE = "usrp_b210_fpga.bin"


class _Sym:
    """An enum member: compares by identity, prints like pybind's."""

    def __init__(self, kind, name):
        self.name, self._kind = name, kind

    def __repr__(self):
        return f"{self._kind}.{self.name}"

    __str__ = __repr__


class State:
    """Knobs a test turns, and what the fake saw."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.agc_sticks = False        # set_rx_agc(False) silently does nothing
        self.late_next = 0             # next N timed commands arrive late
        self.overflows = []            # pending [good recvs to wait, samples to drop]
        self.ramp = False              # emit a sample-index ramp (contiguity tests)
        self.slip = 0                  # chan0 this many samples early, per open
        self.gain_swap = True          # UHD gain chan c acts on data chan 1-c (measured)
        self.open_handles = 0
        self.opens = 0
        self.last_args = None
        self.commands = []             # (mode name, num_samps) of every stream command
        self._device = None            # weak: the test must not keep the board open

    @property
    def device(self):
        """The most recently opened fake MultiUSRP, if still alive."""
        return self._device() if self._device is not None else None

    def inject_overflow(self, drop=50_000, after_recvs=0):
        """After `after_recvs` more good recv() calls, one reports an overflow
        and `drop` samples are lost."""
        self.overflows.append([int(after_recvs), int(drop)])


STATE = State()


def _build(radio):
    uhd = types.ModuleType("uhd")
    usrp_mod = types.ModuleType("uhd.usrp")
    types_mod = types.ModuleType("uhd.types")
    uhd.usrp, uhd.types = usrp_mod, types_mod

    class StreamMode:
        num_done = _Sym("StreamMode", "num_done")
        num_more = _Sym("StreamMode", "num_more")
        start_cont = _Sym("StreamMode", "start_cont")
        stop_cont = _Sym("StreamMode", "stop_cont")

    class RXMetadataErrorCode:
        none = _Sym("rx_metadata_error_code", "none")
        timeout = _Sym("rx_metadata_error_code", "timeout")
        late = _Sym("rx_metadata_error_code", "late")
        overflow = _Sym("rx_metadata_error_code", "overflow")
        broken_chain = _Sym("rx_metadata_error_code", "broken_chain")
        alignment = _Sym("rx_metadata_error_code", "alignment")
        bad_packet = _Sym("rx_metadata_error_code", "bad_packet")

    class TimeSpec:
        def __init__(self, secs=0.0):
            self.secs = float(secs)

        def get_real_secs(self):
            return self.secs

        def to_ticks(self, rate):
            return int(round(self.secs * rate))

    class TuneRequest:
        def __init__(self, target_freq):
            self.target_freq = float(target_freq)

    class RXMetadata:
        def __init__(self):
            self.error_code = RXMetadataErrorCode.none
            self.has_time_spec = False
            self.time_spec = TimeSpec(0.0)
            self.end_of_burst = False

        def strerror(self):
            return f"ERROR_CODE_{self.error_code.name.upper()}"

    class StreamCMD:
        def __init__(self, mode):
            self.stream_mode = mode
            self.num_samps = 0
            self.stream_now = True
            self.time_spec = TimeSpec(0.0)

    class StreamArgs:
        def __init__(self, cpu, otw):
            if (cpu, otw) != ("sc16", "sc16"):
                raise ValueError(f"sim_uhd models sc16/sc16 only, got {cpu}/{otw}")
            self.cpu_format, self.otw_format, self.channels = cpu, otw, [0]

    class DeviceAddr:
        def __init__(self, text):
            self._text = text

        def to_string(self):
            return self._text

    class _Prop:
        def __init__(self, tree, path):
            self.tree, self.path = tree, path

        def get(self):
            return self.tree.values[self.path]

        def set(self, v):
            self.tree.values[self.path] = v

    class _Tree:
        def __init__(self):
            # No back-reference to the device: a cycle would keep the fake
            # "open" until the garbage collector ran, unlike real UHD.
            self.values = {}
            for fe in ("A", "B"):
                base = f"/mboards/0/dboards/A/rx_frontends/{fe}/gain/agc"
                self.values[base + "/enable"] = False
                self.values[base + "/mode/value"] = "slow"

        def exists(self, path):
            return path in self.values

        def access_bool(self, path):
            return _Prop(self, path)

        access_str = access_bool

    class RXStreamer:
        def __init__(self, dev, channels):
            self.dev, self.channels = dev, list(channels)
            self.mode = None
            self.remaining = 0
            self.late = False

        def get_max_num_samps(self):
            return 2040

        def issue_stream_cmd(self, cmd):
            dev = self.dev
            STATE.commands.append((cmd.stream_mode.name, int(cmd.num_samps)))
            if cmd.stream_mode is StreamMode.stop_cont:
                self.mode = None
                return
            if not cmd.stream_now and STATE.late_next > 0:
                STATE.late_next -= 1
                self.mode, self.late = None, True
                return
            if not cmd.stream_now:
                # Samples between "now" and the timed start are never captured.
                start = cmd.time_spec.to_ticks(dev.rate[0])
                dev.skip(max(0, start - dev.ticks))
            self.mode = cmd.stream_mode
            self.remaining = int(cmd.num_samps)

        def recv(self, buf, md, timeout=0.1):
            dev = self.dev
            if not isinstance(buf, np.ndarray) or not buf.flags["C_CONTIGUOUS"]:
                raise ValueError("recv() buffer must be a C-contiguous numpy array "
                                 "(real UHD would silently copy it and lose the data)")
            md.end_of_burst = False
            md.has_time_spec = False
            if radio.fail_rx > 0:                 # the knob test_live already uses
                radio.fail_rx -= 1
                raise RuntimeError("simulated USB error (LIBUSB_ERROR_IO)")
            if self.late:
                self.late = False
                md.error_code = RXMetadataErrorCode.late
                return 0
            if self.mode is None:
                md.error_code = RXMetadataErrorCode.timeout
                time.sleep(min(float(timeout), 0.002))
                return 0
            if STATE.overflows and STATE.overflows[0][0] <= 0:
                dev.skip(STATE.overflows.pop(0)[1])
                md.error_code = RXMetadataErrorCode.overflow
                if self.mode is StreamMode.num_done:
                    self.mode = None              # measured: the burst ends here
                return 0
            cap = buf.shape[-1] if buf.ndim > 1 else buf.shape[0]
            k = cap if self.mode is StreamMode.start_cont else min(cap, self.remaining)
            md.has_time_spec = True
            md.time_spec = TimeSpec(dev.ticks / dev.rate[0])
            chans = dev.samples(k)
            v = buf.view(np.int16).reshape(len(self.channels), cap, 2)
            for i, ch in enumerate(self.channels):
                x = chans[ch]
                v[i, :k, 0] = np.clip(np.round(x.real * 16), -32768, 32767)
                v[i, :k, 1] = np.clip(np.round(x.imag * 16), -32768, 32767)
            md.error_code = RXMetadataErrorCode.none
            if STATE.overflows:
                STATE.overflows[0][0] -= 1
            if self.mode is StreamMode.num_done:
                self.remaining -= k
                if self.remaining <= 0:
                    self.mode = None
                    md.end_of_burst = True
            return k

    class _SubdevSpec:
        def to_string(self):
            return "A:A A:B"

    class MultiUSRP:
        def __init__(self, args=""):
            kv = dict(p.split("=", 1) for p in str(args).split(",") if "=" in p)
            STATE.last_args = str(args)
            if kv.get("type", "b200") != "b200" or kv.get("serial", SIM_SERIAL) != SIM_SERIAL:
                raise LookupError(f"KeyError: No devices found for ----->\n{args}")
            img = kv.get("fpga")
            if img and os.path.basename(img) == STOCK_IMAGE:
                raise RuntimeError("RuntimeError: fx3 is in state 5")
            if img and not os.path.isfile(img):
                raise RuntimeError(f"could not find the FPGA image {img}")
            if STATE.open_handles:
                raise RuntimeError("LIBUSB_ERROR_BUSY: the device is already open "
                                   "(another MultiUSRP holds it)")
            STATE.open_handles += 1
            STATE.opens += 1
            STATE._device = weakref.ref(self)
            self._held = True
            self.rate = {0: 1e6, 1: 1e6}
            self.bw = {0: 56e6, 1: 56e6}
            self.freq = {0: 1.0e9, 1: 1.0e9}
            self.gain = {0: 0.0, 1: 0.0}
            self.antenna = {0: "TX/RX", 1: "TX/RX"}
            self.tree = _Tree()
            self.ticks = 0            # device sample clock: produced + skipped samples
            self.slip = int(STATE.slip)   # decided at open, like the real board
            self._late1 = np.zeros(self.slip, dtype=np.complex128)

        def __del__(self):
            if getattr(self, "_held", False):
                self._held = False
                STATE.open_handles -= 1

        # -- the signal: SimRadio, kept in step with this device's settings --
        def _sync(self):
            radio._sample_rate = float(self.rate[0])
            radio._rx_lo = int(round(self.freq[0]))
            g = (self.gain[1], self.gain[0]) if STATE.gain_swap else (self.gain[0], self.gain[1])
            radio._g0, radio._g1 = float(g[0]), float(g[1])     # data chan0, chan1

        def samples(self, k):
            self._sync()
            if STATE.ramp:
                idx = self.ticks + np.arange(k)
                x = ((idx % 4000) - 2000).astype(np.float64) + 0j
                out = (x, x)
            else:
                out = radio.frame(k)
            if self.slip:
                # chan0 early by `slip` == chan1 late by it: delay chan1.
                c1 = np.concatenate([self._late1, out[1]])
                self._late1 = c1[k:].copy()
                out = (out[0], c1[:k])
            self.ticks += k
            return out

        def skip(self, n):
            """Samples that went by uncaptured (overflow, timed-start lead)."""
            n = int(n)
            radio._abs += n
            radio._pos = (radio._pos + n) % sim_board.BASE_N
            self.ticks += n

        # -- the MultiUSRP surface uhd_radio uses --------------------------
        def get_rx_num_channels(self):
            return 2

        def get_mboard_name(self):
            return "B210"

        def get_rx_subdev_spec(self, _mboard=0):
            return _SubdevSpec()

        def get_rx_subdev_name(self, ch):
            return ("FE-RX2", "FE-RX1")[ch]

        def set_rx_antenna(self, name, ch):
            if name not in ("TX/RX", "RX2"):
                raise ValueError(name)
            self.antenna[ch] = name

        def get_rx_antenna(self, ch):
            return self.antenna[ch]

        def get_master_clock_rate(self):
            return 16e6

        def set_rx_rate(self, v, ch):
            self.rate[ch] = float(v)

        def get_rx_rate(self, ch):
            return self.rate[ch]

        def set_rx_bandwidth(self, v, ch):
            self.bw[ch] = float(v)

        def get_rx_bandwidth(self, ch):
            return self.bw[ch]

        def set_rx_freq(self, req, ch):
            self.freq[ch] = float(req.target_freq) + 0.0037868   # CORDIC residue

        def get_rx_freq(self, ch):
            return self.freq[ch]

        def set_rx_gain(self, v, ch):
            self.gain[ch] = float(min(76, max(0, round(float(v)))))   # 1 dB steps

        def get_rx_gain(self, ch):
            return self.gain[ch]

        def set_rx_agc(self, enable, ch):
            if not enable and STATE.agc_sticks:
                return
            fe = "AB"[ch]
            self.tree.values[f"/mboards/0/dboards/A/rx_frontends/{fe}/gain/agc/enable"] = \
                bool(enable)

        def get_tree(self):
            return self.tree

        def get_time_now(self):
            return TimeSpec(self.ticks / self.rate[0])

        def get_rx_stream(self, stream_args):
            return RXStreamer(self, stream_args.channels)

    def find(args=""):
        kv = dict(p.split("=", 1) for p in str(args).split(",") if "=" in p)
        if kv.get("type", "b200") != "b200" or kv.get("serial", SIM_SERIAL) != SIM_SERIAL:
            return []
        return [DeviceAddr(f"type=b200,name=Sim_B210,serial={SIM_SERIAL},product=B210")]

    for name, obj in (("StreamMode", StreamMode), ("RXMetadataErrorCode", RXMetadataErrorCode),
                      ("TimeSpec", TimeSpec), ("TuneRequest", TuneRequest),
                      ("RXMetadata", RXMetadata), ("StreamCMD", StreamCMD)):
        setattr(types_mod, name, obj)
    usrp_mod.MultiUSRP = MultiUSRP
    usrp_mod.StreamArgs = StreamArgs
    uhd.find = find
    uhd.get_version_string = lambda: "4.10.0.0-sim_uhd"
    return uhd


_saved = None


def install(**kwargs):
    """Put a fake `uhd` in sys.modules, backed by a new SimRadio (returned).
    Also points UHD_IMAGES_DIR at a temp dir holding a stand-in vendor image,
    so the default `fpga=` lookup in uhd_radio runs for real."""
    global _saved
    import bring_up as bu
    radio = sim_board.SimRadio(**kwargs)
    STATE.reset()
    fake = _build(radio)
    if _saved is None:
        _saved = {k: sys.modules.get(k) for k in ("uhd", "uhd.usrp", "uhd.types")}
        _saved["UHD_IMAGES_DIR"] = os.environ.get("UHD_IMAGES_DIR")
    sys.modules.update({"uhd": fake, "uhd.usrp": fake.usrp, "uhd.types": fake.types})
    images = tempfile.mkdtemp(prefix="sim-uhd-images-")
    with open(os.path.join(images, VENDOR_IMAGE), "wb") as f:
        f.write(b"sim_uhd stand-in for the vendor Kintex-7 image")
    os.environ["UHD_IMAGES_DIR"] = images
    bu.uhd = None                         # re-import through the fake
    return radio


def uninstall():
    global _saved
    import bring_up as bu
    if _saved is None:
        return
    for k in ("uhd", "uhd.usrp", "uhd.types"):
        if _saved[k] is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = _saved[k]
    if _saved["UHD_IMAGES_DIR"] is None:
        os.environ.pop("UHD_IMAGES_DIR", None)
    else:
        os.environ["UHD_IMAGES_DIR"] = _saved["UHD_IMAGES_DIR"]
    bu.uhd = None
    _saved = None
