#!/usr/bin/env python3
"""
live_session.py -- what the Live Radar tab leaves on disk, and how to play it
back. Hardware-free (numpy only), so it is testable and usable at home.

A field day produces two kinds of data, and both are needed to improve the
software afterwards:

  1. RAW I/Q, so any processing change can be re-run on the real signal.
     Live streaming cannot keep up with the radio -- each frame is captured,
     then processed, then the next is captured -- so the live recording is a
     sequence of CONTIGUOUS FRAMES WITH GAPS between them. It is stored in the
     ordinary chunked capture format (one .npy per frame) with a `frames` list
     in capture_meta.json giving each frame's wall-clock time, so
     `bring_up.py analyze`, `static`, and pcr_dsp.load_capture all read it
     unchanged -- as long as a frame is never split, which analyze now
     enforces by using the recorded frame length.
     For gap-free data (Doppler across seconds, the stationary A-B-A test)
     use the Live tab's BURST button, which pauses processing and streams N
     contiguous seconds with bring_up.stream_capture.

  2. WHAT HAPPENED, from the person standing there: event marks ("car passes
     left to right, 30 km/h", "target in", "target out") with timestamps. The
     2026-09-20 static test is still open because its event window had to be
     guessed; this is what stops that happening again.

Per session directory  captures/live_YYYYMMDD_HHMMSS[_label]/ :
    session_meta.json    settings, radio readback, channel roles, git version
    frames.jsonl         one line per processed frame: coherence, cancellation,
                         peak, top-5 eligible bins, TBD verdict, Kalman state
    events.jsonl         one line per mark, burst capture, start/stop
    capture_meta.json    + capture_NNNNN.npy -- raw I/Q of recorded frames
    maxhold.npz          element-wise max CAF over the session (every minute, and on stop)
"""

import datetime
import json
import os
import subprocess
import threading
import time

import numpy as np

import pcr_dsp as dsp

HERE = os.path.dirname(os.path.abspath(__file__))


def git_version():
    """`git describe --always --dirty` of this checkout, or None.

    Recorded in every session so that, at home, a result can be tied to the
    exact code that produced it -- the field laptop's working tree is rarely
    committed on the day.
    """
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=HERE,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001 -- purely informational
        return None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, dsp.ChannelRoles):
        return x.to_dict()
    return x


def top_peaks(frame, n=5, floor="range"):
    """The n strongest ELIGIBLE CAF bins of a processed frame, strongest first.

    The single frame peak is all the live display acts on, but it is one
    sample of the surface. Keeping the next few lets multi-target tracking and
    threshold tuning be developed at home from the log alone, without having
    recorded the I/Q.
    """
    # dsp.top_cells (same floor as the detector) keeps a guard window around
    # each pick. Until 2026-10-04 this took the n highest cells outright, so
    # one strong target could fill the whole list with its own neighbours.
    bin_m = dsp.delay_bin_m(frame.caf.fs)
    return [{"delay": d, "range_m": d * bin_m, "doppler_hz": f, "snr_db": s}
            for d, f, s in dsp.top_cells(frame.caf, frame.mask.mask, n=n, floor=floor)]


class LiveSession:
    """One Start..Stop of the Live Radar tab, on disk.

    Thread-safe: the streaming worker calls write_iq/log_frame while the GUI
    thread calls mark(). Every file is appended and flushed as it goes, so a
    crash or a flat laptop battery loses at most the frame in flight.
    """

    SIDECAR_EVERY_S = 5.0

    def __init__(self, base_dir, applied, params, roles, *, label=None, source="radio"):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"live_{stamp}" + (f"_{label}" if label else "")
        self.dir = os.path.join(base_dir, name)
        os.makedirs(self.dir, exist_ok=True)
        self.t0 = time.time()
        self.applied = dict(applied)
        self.params = dict(params)
        self.roles = roles
        self._lock = threading.Lock()
        self.files, self.frames, self.events = [], [], []
        self.total_samples = 0
        self.bytes_written = 0
        self.frames_logged = 0
        self._last_sidecar = 0.0
        self.meta = {
            "timestamp": datetime.datetime.now().isoformat(),
            "t0_unix": self.t0,
            "source": source,
            "label": label,
            "git": git_version(),
            "params": _jsonable(self.params),
            "applied": _jsonable(self.applied),
            "channel_roles": roles.to_dict(),
        }
        self._write_json("session_meta.json", self.meta)
        self._frames_f = open(os.path.join(self.dir, "frames.jsonl"), "a")
        self._events_f = open(os.path.join(self.dir, "events.jsonl"), "a")
        self.mark("session start", kind="system")

    # -- helpers ------------------------------------------------------------
    def _write_json(self, name, obj):
        tmp = os.path.join(self.dir, name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(_jsonable(obj), f, indent=2)
        os.replace(tmp, os.path.join(self.dir, name))

    def t_rel(self, t_unix=None):
        return (time.time() if t_unix is None else t_unix) - self.t0

    # -- events (GUI thread) --------------------------------------------------
    def mark(self, text, kind="mark", t_unix=None, **extra):
        t_unix = time.time() if t_unix is None else t_unix
        ev = {"t_unix": t_unix, "t_rel": round(t_unix - self.t0, 3), "kind": kind,
              "text": str(text), **extra}
        with self._lock:
            self.events.append(ev)
            self._events_f.write(json.dumps(_jsonable(ev)) + "\n")
            self._events_f.flush()
        return ev

    # -- raw I/Q (worker thread) ---------------------------------------------
    def write_iq(self, index, t_unix, ch0, ch1, gap_risk=False):
        """Store one frame's raw samples. Returns the file name. `gap_risk`:
        the live view flagged this frame (B210: an overflow cut its burst;
        LibreSDR: the read fell behind the queue) -- kept for replay/analyze."""
        fname = f"capture_{len(self.files):05d}.npy"
        arr = np.zeros(len(ch0), dtype=dsp.CAPTURE_DTYPE)
        arr["ch0_i"] = np.round(np.real(ch0)).astype(np.int16)
        arr["ch0_q"] = np.round(np.imag(ch0)).astype(np.int16)
        arr["ch1_i"] = np.round(np.real(ch1)).astype(np.int16)
        arr["ch1_q"] = np.round(np.imag(ch1)).astype(np.int16)
        path = os.path.join(self.dir, fname)
        np.save(path, arr)
        with self._lock:
            n = len(arr)
            self.files.append({"file": fname, "samples": n,
                               "bytes": os.path.getsize(path)})
            self.frames.append({"index": int(index), "t_unix": t_unix,
                                "t_rel": round(t_unix - self.t0, 4),
                                "offset": self.total_samples, "samples": n,
                                "file": fname, "gap_risk": bool(gap_risk)})
            self.total_samples += n
            self.bytes_written += arr.nbytes
            if time.time() - self._last_sidecar > self.SIDECAR_EVERY_S:
                self._write_sidecar()
        return fname

    def _write_sidecar(self):
        """capture_meta.json in the format load_capture/analyze expect."""
        if not self.files:
            return
        a = self.applied
        lens = {f["samples"] for f in self.frames}
        sidecar = {
            "timestamp": self.meta["timestamp"],
            "label": self.meta["label"],
            "note": "Live Radar recording: contiguous frames with GAPS between them",
            "kind": "live",
            "contiguous": False,
            "frame_len": int(lens.pop()) if len(lens) == 1 else None,
            "sample_rate_hz": a.get("sample_rate_hz"),
            "rf_bandwidth_hz": a.get("rf_bandwidth_hz"),
            "lo_hz": a.get("lo_hz"),
            "gain_control_mode_chan0": a.get("gain_control_mode_chan0"),
            "gain_control_mode_chan1": a.get("gain_control_mode_chan1"),
            "rx_hardwaregain_chan0_db": a.get("rx_hardwaregain_chan0_db"),
            "rx_hardwaregain_chan1_db": a.get("rx_hardwaregain_chan1_db"),
            "channel_roles": self.roles.to_dict(),
            "dtype": "structured: [('ch0_i','<i2'),('ch0_q','<i2'),('ch1_i','<i2'),('ch1_q','<i2')]",
            "bytes_per_sample_row": dsp.CAPTURE_DTYPE.itemsize,
            "total_samples": int(self.total_samples),
            "n_files": len(self.files),
            "files": self.files,
            "frames": self.frames,
            "events": self.events,
            "git": self.meta["git"],
        }
        self._write_json("capture_meta.json", sidecar)
        self._last_sidecar = time.time()

    # -- per-frame log (worker thread) ---------------------------------------
    def log_frame(self, rec):
        with self._lock:
            self._frames_f.write(json.dumps(_jsonable(rec)) + "\n")
            self.frames_logged += 1
            # Every frame: at ~2 frames/s it is free, and on 2026-09-28 a
            # killed session lost the timestamps of its last 6 frames to the
            # old every-10th-frame flush.
            self._frames_f.flush()

    def save_maxhold(self, maxhold):
        """Write maxhold.npz (atomically: a crash mid-write leaves the last one)."""
        if maxhold is None or not maxhold.n_frames:
            return
        path = os.path.join(self.dir, "maxhold.npz")
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, magnitude=maxhold.magnitude,
                                doppler_hz=maxhold.doppler_hz,
                                delay_samples=maxhold.delay_samples,
                                fs=maxhold.fs, frames=maxhold.n_frames)
        os.replace(tmp, path)

    def close(self, maxhold=None):
        self.mark("session stop", kind="system")
        with self._lock:
            self._write_sidecar()
            self._frames_f.close()
            self._events_f.close()
        self.save_maxhold(maxhold)
        summary = dict(self.meta)
        summary.update({"duration_s": round(time.time() - self.t0, 2),
                        "frames_logged": self.frames_logged,
                        "frames_recorded": len(self.frames),
                        "bytes_recorded": self.bytes_written,
                        "events": len(self.events)})
        self._write_json("session_meta.json", summary)
        return self.dir


# =============================================================================
# Playback -- the home half: run field data back through the live display
# =============================================================================

class CaptureReplay:
    """Frames from a capture directory, as the Live tab's worker consumes them.

    Accepts both a live recording (frames with gaps; played at their recorded
    times) and an ordinary contiguous capture from `bring_up.py capture` or a
    burst (cut into `frame_len` frames, timed by sample offset).
    """

    def __init__(self, capture_dir, frame_len=500_000):
        path = os.path.join(capture_dir, "capture_meta.json")
        if not os.path.isfile(path):
            raise dsp.CaptureError(f"No capture_meta.json in {capture_dir!r}")
        with open(path) as f:
            self.meta = json.load(f)
        self.dir = capture_dir
        self.fs = float(self.meta["sample_rate_hz"])
        self.roles = dsp.capture_roles(self.meta)
        if self.meta.get("frames"):
            frames = self.meta["frames"]
            self.frame_list = [(fr["offset"], fr["samples"], float(fr["t_rel"]))
                               for fr in frames]
            self.frame_len = int(self.frame_list[0][1])
            # The live view's per-frame gap flag (a frame cut by a receive gap
            # is two pieces spliced together). Recordings made before the
            # sidecar carried it (until 2026-10-07) have it in frames.jsonl.
            self.gap_risk = live_gap_flags(capture_dir, self.meta)
        else:
            self.frame_len = int(frame_len)
            total = int(self.meta["total_samples"])
            self.frame_list = [(o, self.frame_len, o / self.fs)
                               for o in range(0, total - self.frame_len + 1, self.frame_len)]
            # Frames reaching past a capture's gap-free prefix (bring_up.stream_capture
            # records an estimate) may contain dropped buffers: flag, don't hide.
            gapfree = self.meta.get("gapfree_samples_estimate")
            self.gap_risk = [gapfree is not None and off + n > int(gapfree)
                             for off, n, _t in self.frame_list]

    def applied(self):
        m = self.meta
        return {
            "sample_rate_hz": self.fs,
            "rf_bandwidth_hz": m.get("rf_bandwidth_hz"),
            "lo_hz": float(m.get("lo_hz") or 1827.959e6),
            "gain_control_mode_chan0": m.get("gain_control_mode_chan0"),
            "gain_control_mode_chan1": m.get("gain_control_mode_chan1"),
            "rx_hardwaregain_chan0_db": m.get("rx_hardwaregain_chan0_db"),
            "rx_hardwaregain_chan1_db": m.get("rx_hardwaregain_chan1_db"),
            "channel_roles": self.roles.to_dict(),
            "replay_of": self.dir,
        }

    def events(self):
        """Marks recorded with the capture, for drawing on the track plots."""
        if self.meta.get("events"):
            return list(self.meta["events"])
        ev_path = os.path.join(self.dir, "events.jsonl")
        if os.path.isfile(ev_path):
            with open(ev_path) as f:
                return [json.loads(line) for line in f if line.strip()]
        return []

    def __len__(self):
        return len(self.frame_list)

    def __iter__(self):
        for offset, n, t_rel in self.frame_list:
            ch0, ch1, _ = dsp.load_capture(self.dir, max_samples=n, offset=offset)
            yield ch0, ch1, t_rel


def live_gap_flags(capture_dir, meta):
    """Per recorded frame of a live session (in meta["frames"] order): did the
    live view flag it as possibly containing a receive gap? From the sidecar,
    or -- for recordings made before it carried the flag -- from frames.jsonl,
    matched by I/Q file name (lines cut short by a crash are skipped)."""
    frames = meta.get("frames") or []
    if any("gap_risk" in fr for fr in frames):
        return [bool(fr.get("gap_risk")) for fr in frames]
    logged = {}
    path = os.path.join(capture_dir, "frames.jsonl")
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("iq_file"):
                    logged[rec["iq_file"]] = bool(rec.get("gap_risk"))
    return [logged.get(fr["file"], False) for fr in frames]
