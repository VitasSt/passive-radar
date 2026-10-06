"""gpx_truth.py -- did the radar see a car whose position is KNOWN?

Ground truth for the drive tests (CLAUDE.md "DIRECTION"): log your own car's
track with a phone (GPX, 1 s points), note the rig's and the tower's
coordinates, and this predicts, second by second, where that car must appear
on the radar -- excess bistatic path (delay bin) and bistatic Doppler -- and
checks the radar's per-frame strongest cells against it.

    python3 gpx_truth.py drive.gpx --rig 54.6812,25.2871 --tower 54.7020,25.3105 \\
        captures/live_20261009_*_lot captures/burst_lot_*

    python3 gpx_truth.py drive.gpx --rig ... --tower ...      # predictions only

Geometry (positions in a local flat frame around the rig; fine over km):
    excess  = |P - T| + |P - R| - |T - R|
    Doppler = -(1/lambda) d(excess)/dt = -(v . (u_TP + u_RP)) / lambda
with u the unit vectors from tower T and rig R to the car P. Positive Doppler
= excess path shrinking = closing, the convention of pcr_dsp
(range_rate_for_doppler_m_s).

A match must beat chance, so every hit rate is printed beside the SAME test
against the truth shifted in time by 10-120 s (the rate at which noise and
fixed structure land on a car-shaped prediction by accident). Frames are not
independent, so the verdict is empirical: MATCH only when the true alignment
beats every admissible shift by >= 4 standard deviations. Phone and laptop clocks can disagree by a second or two: the offset
scan reports which radar-time shift (`--time-offset`) fits best.

What can and cannot be seen is printed per frame: inside the zero-Doppler
notch (|f| < 45 Hz: below ~13 km/h at 1828 MHz, or a car crossing the line of
sight) or at delay bin 0 the radar is blind by design, and those frames do
not count against it.

`python3 gpx_truth.py --selftest` runs a synthetic drive end to end (~2 s).
"""
import argparse
import datetime
import glob
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

import pcr_dsp as dsp

EARTH_R_M = 6371008.8
DEFAULT_LO_HZ = 1827.959e6   # the 2026-09/10 site's LTE B3 carrier (bring_up.DEFAULT_LO_HZ)
NOTCH_HZ = dsp.SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"]
# The null: the same test against the truth shifted by every NULL_STEP_S in
# +/-NULL_SPAN_S (|shift| >= NULL_MIN_S), skipping shifts where the track looks
# like itself (laps). Radar frames are NOT independent -- fixed structure
# repeats frame after frame -- so a binomial test over frames overstates
# significance: a made-up track against the real 2026-10-02 road-V session
# read p = 0.0011 that way. A match must beat EVERY admissible shift, by
# MATCH_Z standard deviations of the shifted rates.
NULL_SPAN_S, NULL_STEP_S, NULL_MIN_S = 120.0, 2.0, 10.0
MATCH_Z = 4.0
MIN_NULL_FRAMES = 20


# -- inputs -----------------------------------------------------------------------

def parse_latlon(text):
    lat, lon = (float(v) for v in str(text).replace(" ", "").split(","))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"not a lat,lon pair: {text!r}")
    return lat, lon


def _iso_to_unix(text):
    text = text.strip().upper().replace("Z", "+00:00")
    t = datetime.datetime.fromisoformat(text)
    if t.tzinfo is None:                       # GPX times are UTC by the standard
        t = t.replace(tzinfo=datetime.timezone.utc)
    return t.timestamp()


def parse_gpx(path):
    """(t_unix, lat, lon) arrays of every timed track point, time-sorted.
    Namespace-agnostic (GPX 1.0 / 1.1, any exporter)."""
    t, lat, lon = [], [], []
    for el in ET.parse(path).getroot().iter():
        if not el.tag.endswith("trkpt"):
            continue
        tm = next((c.text for c in el if c.tag.endswith("time") and c.text), None)
        la, lo = el.get("lat"), el.get("lon")
        if tm is None or la is None or lo is None:
            continue
        t.append(_iso_to_unix(tm))
        lat.append(float(la))
        lon.append(float(lo))
    if len(t) < 2:
        raise ValueError(f"{path}: fewer than two timed track points")
    o = np.argsort(t)
    return np.asarray(t)[o], np.asarray(lat)[o], np.asarray(lon)[o]


def to_local_m(lat, lon, lat0, lon0):
    """East/north metres from (lat0, lon0), equirectangular."""
    x = np.radians(np.asarray(lon) - lon0) * EARTH_R_M * math.cos(math.radians(lat0))
    y = np.radians(np.asarray(lat) - lat0) * EARTH_R_M
    return x, y


# -- truth ---------------------------------------------------------------------------

class Truth:
    """Predicted excess path and Doppler of the GPS-logged car, vs time."""

    def __init__(self, t, lat, lon, rig, tower, lo_hz, smooth_s=2.0):
        self.t = np.asarray(t, dtype=float)
        x, y = to_local_m(lat, lon, *rig)
        tx, ty = to_local_m(tower[0], tower[1], *rig)
        self.tower_xy = (float(tx), float(ty))
        self.baseline_m = math.hypot(tx, ty)
        vx, vy = _smoothed_velocity(self.t, x, y, smooth_s)
        d_t = np.hypot(x - tx, y - ty)
        d_r = np.maximum(np.hypot(x, y), 1e-6)
        self.excess_m = d_t + d_r - self.baseline_m
        rdot = (vx * (x - tx) + vy * (y - ty)) / np.maximum(d_t, 1e-6) + (vx * x + vy * y) / d_r
        self.doppler_hz = np.asarray(dsp.doppler_for_range_rate_hz(rdot, lo_hz))
        self.speed_m_s = np.hypot(vx, vy)
        self.dist_rig_m = d_r
        self.lo_hz = float(lo_hz)

    def at(self, times):
        """(excess_m, doppler_hz) at `times`; NaN outside the track."""
        times = np.asarray(times, dtype=float)
        inside = (times >= self.t[0]) & (times <= self.t[-1])
        ex = np.where(inside, np.interp(times, self.t, self.excess_m), np.nan)
        fd = np.where(inside, np.interp(times, self.t, self.doppler_hz), np.nan)
        return ex, fd


def _smoothed_velocity(t, x, y, smooth_s):
    """Velocity by a local linear fit over +/- smooth_s (GPS points are noisy)."""
    vx = np.zeros(len(t))
    vy = np.zeros(len(t))
    for i, ti in enumerate(t):
        sel = np.abs(t - ti) <= smooth_s
        if sel.sum() < 2:
            sel = np.abs(t - ti) <= np.sort(np.abs(t - ti))[1]
        tt = t[sel] - ti
        if np.ptp(tt) <= 0:
            continue
        vx[i] = np.polyfit(tt, x[sel], 1)[0]
        vy[i] = np.polyfit(tt, y[sel], 1)[0]
    return vx, vy


# -- radar frames -------------------------------------------------------------------

class RadarFrames:
    """Per-frame strongest cells with absolute times, from one radar directory."""

    def __init__(self, name, t_unix, rows, fs, lo_hz, doppler_res_hz, max_delay_bin):
        self.name = name
        self.t = np.asarray(t_unix, dtype=float)
        self.rows = rows                       # [(delay, doppler_hz, snr_db), ...] per frame
        self.fs = float(fs)
        self.lo_hz = float(lo_hz)
        self.doppler_res_hz = float(doppler_res_hz or 5.0)
        self.max_delay_bin = int(max_delay_bin)


def _capture_start_unix(meta):
    if meta.get("t_start_unix"):
        return float(meta["t_start_unix"]), "t_start_unix"
    # Older captures: the ISO timestamp the CLI wrote just before streaming,
    # in the laptop's local time.
    return datetime.datetime.fromisoformat(meta["timestamp"]).timestamp(), "timestamp (local)"


def load_radar(path):
    path = path.rstrip("/")
    name = os.path.basename(path)
    if os.path.isfile(os.path.join(path, "frames.jsonl")):
        meta = json.load(open(os.path.join(path, "session_meta.json")))
        ap, pp = meta["applied"], meta["params"]
        t, rows, bad = [], [], 0
        for line in open(os.path.join(path, "frames.jsonl")):
            if not line.strip():
                continue
            try:
                fr = json.loads(line)
            except ValueError:
                bad += 1                     # a line cut short by a crash / full disk
                continue
            t.append(fr["t_unix"])
            rows.append([(int(c["delay"]), float(c["doppler_hz"]), float(c["snr_db"]))
                         for c in (fr.get("top") or [])])
        if bad:
            print(f"  {name}: skipped {bad} unreadable line(s) of frames.jsonl")
        return RadarFrames(name, t, rows, ap["sample_rate_hz"], ap["lo_hz"],
                           ap["sample_rate_hz"] / pp["frame_len"], pp["max_delay_samples"])
    if os.path.isfile(os.path.join(path, "capture_meta.json")):
        import burst_chains as bc               # the shared 200 ms short-range frame chain
        meta = json.load(open(os.path.join(path, "capture_meta.json")))
        t0, src = _capture_start_unix(meta)
        rows, _coh, _canc, fs, lo, res = bc.frame_peaks(path)
        t = [t0 + (k + 0.5) * bc.FRAME / fs for k in range(len(rows))]
        print(f"  {name}: start time from {src}")
        return RadarFrames(name, t, rows, fs, lo, res,
                           dsp.SHORT_RANGE_SEARCH["max_delay_samples"])
    raise ValueError(f"{path}: neither a live session (frames.jsonl) nor a capture")


# -- matching -------------------------------------------------------------------------

def match(radar, truth, offset_s=0.0, delay_tol=1.5, doppler_tol_hz=None, sign=1):
    """Per frame: observable (bool), hit (bool), predicted bin and Doppler.

    Observable = the truth exists at that time, is outside the zero-Doppler
    notch, past delay bin 0 and inside the searched window. Hit = any of the
    frame's cells within delay_tol bins and doppler_tol_hz of the prediction.
    sign=-1 mirrors the predicted Doppler (a test for a flipped I/Q convention).
    """
    tol_f = doppler_tol_hz if doppler_tol_hz is not None else max(15.0, 2 * radar.doppler_res_hz)
    ex, fd = truth.at(radar.t + offset_s)
    fd = sign * fd
    pbin = ex / dsp.delay_bin_m(radar.fs)
    obs = (np.isfinite(pbin) & (np.abs(fd) > NOTCH_HZ) & (pbin >= 1.0)
           & (pbin <= radar.max_delay_bin - 1))
    hit = np.zeros(len(radar.t), dtype=bool)
    for i in np.nonzero(obs)[0]:
        hit[i] = any(abs(d - pbin[i]) <= delay_tol and abs(f - fd[i]) <= tol_f
                     for d, f, _s in radar.rows[i])
    return obs, hit, pbin, fd


def _self_similar(truth, shift_s, delay_tol_bins, doppler_tol_hz, fs):
    """Fraction of the track where the truth shifted by shift_s lands within
    tolerance of itself (laps, there-and-back drives): such shifts are no null."""
    tt = truth.t
    ex0, fd0 = truth.at(tt)
    ex1, fd1 = truth.at(tt + shift_s)
    ok = np.isfinite(ex1)
    if not ok.any():
        return 0.0
    bin_m = dsp.delay_bin_m(fs)
    same = (np.abs(ex1 - ex0) / bin_m <= delay_tol_bins) & (np.abs(fd1 - fd0) <= doppler_tol_hz)
    return float(np.mean(same[ok]))


def evaluate(radar, truth, offset_s=0.0, scan_s=0.0, scan_step_s=0.5, sign=1):
    obs, hit, pbin, fd = match(radar, truth, offset_s, sign=sign)
    n, h = int(obs.sum()), int(hit.sum())
    rate = h / n if n else float("nan")
    tol_f = max(15.0, 2 * radar.doppler_res_hz)
    null, null_shift = [], []
    for sh in np.arange(-NULL_SPAN_S, NULL_SPAN_S + 1e-9, NULL_STEP_S):
        if abs(sh) < NULL_MIN_S or _self_similar(truth, sh, 1.5, tol_f, radar.fs) > 0.2:
            continue
        o2, h2, _p, _f = match(radar, truth, offset_s + sh, sign=sign)
        if o2.sum() >= MIN_NULL_FRAMES:
            null.append(h2.sum() / o2.sum())
            null_shift.append(float(sh))
    null = np.asarray(null)
    if len(null) >= 5 and n:
        mu, sd = float(null.mean()), float(max(null.std(), 0.01))
        z = (rate - mu) / sd
        beats_all = bool(rate > null.max())
    else:
        mu, sd, z, beats_all = float("nan"), float("nan"), float("nan"), False
    scan = []
    if scan_s > 0:
        for off in np.arange(-scan_s, scan_s + 1e-9, scan_step_s):
            o3, h3, _p, _f = match(radar, truth, offset_s + off, sign=sign)
            scan.append((float(offset_s + off), int(o3.sum()), int(h3.sum())))
    chains = dsp.link_chains(radar.rows, radar.t, fs=radar.fs, lo_hz=radar.lo_hz,
                             doppler_tol_hz=tol_f, doppler_res_hz=radar.doppler_res_hz)
    on_truth = []
    for c in chains:
        k = np.searchsorted(radar.t, c.times_s)
        ok = [bool(obs[j]) and abs(cell[0] - pbin[j]) <= 1.5 and abs(cell[1] - fd[j]) <= tol_f
              for j, cell in zip(k, c.cells) if j < len(obs)]
        if ok and np.mean(ok) >= 0.5:
            on_truth.append(c)
    return {"observable": n, "hits": h, "rate": rate, "null_mean": mu, "null_sd": sd,
            "null_max": float(null.max()) if len(null) else float("nan"),
            # A clock or timezone error shows up as one control shift that
            # beats the others (and, often, the true alignment).
            "null_max_shift": null_shift[int(null.argmax())] if len(null) else None,
            "null_n": int(len(null)), "z": z, "beats_all": beats_all, "scan": scan,
            "chains": chains, "chains_on_truth": on_truth, "obs": obs, "hit": hit,
            "pbin": pbin, "fd": fd}


def verdict(res, min_hits=5):
    if not res["observable"]:
        return "NO OVERLAP -- no radar frame where the car was observable (time span, notch, window)"
    if res["null_n"] < 5:
        return (f"UNDECIDED -- {res['hits']}/{res['observable']} frames on the truth track, but too "
                "few time-shifted controls to judge chance (record longer around the drive)")
    detail = (f"{res['hits']}/{res['observable']} observable frames on the truth track "
              f"({res['rate']:.0%}; time-shifted controls {res['null_mean']:.0%} mean, "
              f"{res['null_max']:.0%} max (at {res['null_max_shift']:+.0f} s) over "
              f"{res['null_n']}; z = {res['z']:.1f})")
    if res["hits"] >= min_hits and res["beats_all"] and res["z"] >= MATCH_Z:
        return "MATCH -- " + detail
    return "NO EVIDENCE -- " + detail


# -- output -----------------------------------------------------------------------------

def plot(radar, truth, res, offset_s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = radar.t[0]
    tr = radar.t - t0
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    pts = [(tr[i], d, f) for i, cells in enumerate(radar.rows) for d, f, _s in cells]
    if pts:
        px, pd, pf = (np.asarray(v) for v in zip(*pts))
        a1.scatter(px, pd, s=4, color="0.75")
        a2.scatter(px, pf, s=4, color="0.75")
    tt = np.linspace(radar.t[0], radar.t[-1], 2000)
    ex, fd = truth.at(tt + offset_s)
    a1.plot(tt - t0, ex / dsp.delay_bin_m(radar.fs), "b-", lw=1.2, label="GPS truth")
    a2.plot(tt - t0, fd, "b-", lw=1.2, label="GPS truth")
    hi = np.nonzero(res["hit"])[0]
    a1.plot(tr[hi], res["pbin"][hi], "o", mfc="none", mec="r", ms=7, label="hit")
    a2.plot(tr[hi], res["fd"][hi], "o", mfc="none", mec="r", ms=7, label="hit")
    a2.axhspan(-NOTCH_HZ, NOTCH_HZ, color="orange", alpha=0.15, label="zero-Doppler notch (blind)")
    a1.set_ylabel("delay bin (30 m excess path)")
    a1.set_ylim(-0.5, radar.max_delay_bin + 0.5)
    a2.set_ylabel("Doppler, Hz (+ = closing)")
    a2.set_xlabel(f"s since {datetime.datetime.fromtimestamp(t0).strftime('%H:%M:%S')}")
    a1.legend(loc="upper right")
    a2.legend(loc="upper right")
    fig.suptitle(f"{radar.name}: {verdict(res)}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def print_predictions(truth, fs, step_s=5.0):
    bin_m = dsp.delay_bin_m(fs)
    print(f"{'time (UTC)':>10} {'speed':>8} {'to rig':>7} {'excess':>8} {'bin':>5} {'Doppler':>9}  visible?")
    for ti in np.arange(truth.t[0], truth.t[-1] + 1e-9, step_s):
        ex, fd = (float(v[0]) for v in truth.at([ti]))
        i = int(np.argmin(np.abs(truth.t - ti)))
        why = ("inside the notch" if abs(fd) <= NOTCH_HZ else
               "bin 0 (masked)" if ex / bin_m < 1 else
               "beyond the 32-bin window" if ex / bin_m > 31 else "yes")
        print(f"{datetime.datetime.fromtimestamp(ti, datetime.timezone.utc).strftime('%H:%M:%S'):>10} "
              f"{truth.speed_m_s[i] * 3.6:5.0f}kmh {truth.dist_rig_m[i]:6.0f}m {ex:7.0f}m "
              f"{ex / bin_m:5.1f} {fd:+8.0f}Hz  {why}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="GPS ground truth vs radar (see module docstring)")
    ap.add_argument("gpx", nargs="?")
    ap.add_argument("radar", nargs="*", help="live_* session, capture_* or burst_* directories")
    ap.add_argument("--rig", help="rig position lat,lon (decimal degrees)")
    ap.add_argument("--tower", help="illuminator (tower) position lat,lon")
    ap.add_argument("--lo", type=float, default=None, help="LO, Hz (default: from the radar data, "
                                                           "else 1827.959e6)")
    ap.add_argument("--time-offset", type=float, default=0.0,
                    help="seconds ADDED to radar times before comparing (laptop clock behind "
                         "the phone = positive)")
    ap.add_argument("--scan", type=float, default=5.0,
                    help="also try offsets within +/- this many seconds and report the best")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return 0 if selftest() else 1
    if not (args.gpx and args.rig and args.tower):
        ap.error("need GPX, --rig and --tower (or --selftest)")
    rig, tower = parse_latlon(args.rig), parse_latlon(args.tower)
    t, lat, lon = parse_gpx(args.gpx)
    radars = []                                  # (directory, RadarFrames)
    for pattern in args.radar:
        for p in sorted(glob.glob(pattern)) or [pattern]:
            radars.append((p.rstrip("/"), load_radar(p)))
    lo = args.lo or (radars[0][1].lo_hz if radars else DEFAULT_LO_HZ)
    truth = Truth(t, lat, lon, rig, tower, lo)
    span = datetime.timedelta(seconds=float(t[-1] - t[0]))
    print(f"GPX: {len(t)} points over {span}, {_span(t[0], t[-1])}; tower "
          f"{truth.baseline_m:.0f} m from the rig; LO {lo / 1e6:.3f} MHz")
    if not radars:
        print_predictions(truth, 10e6)
        return 0
    for src_dir, r in radars:
        _report(r, truth, args, png=os.path.join(src_dir, "gpx_truth.png"))
    # One 5 s burst holds ~25 frames: too few for the time-shifted controls to
    # call anything (fork-E test, 2026-10-06: a real echo read 9-12/25 per
    # burst, "NO EVIDENCE"; the same three bursts pooled separated cleanly).
    caps = [r for d, r in radars if not os.path.isfile(os.path.join(d, "frames.jsonl"))]
    if len(caps) > 1:
        same = {(r.fs, r.lo_hz, r.doppler_res_hz, r.max_delay_bin) for r in caps}
        if len(same) == 1:
            t_all = np.concatenate([r.t for r in caps])
            rows = [row for r in caps for row in r.rows]
            o = np.argsort(t_all, kind="stable")
            pooled = RadarFrames(f"ALL {len(caps)} BURSTS/CAPTURES POOLED", t_all[o],
                                 [rows[i] for i in o], caps[0].fs, caps[0].lo_hz,
                                 caps[0].doppler_res_hz, caps[0].max_delay_bin)
            _report(pooled, truth, args, png=None)
        else:
            print(f"\n(the {len(caps)} bursts/captures differ in rate/LO/window: not pooled)")
    return 0


def _span(t0, t1):
    """'2026-10-07 14:03:05-14:21:40 local (11:03:05-11:21:40 UTC)'."""
    a, b = (datetime.datetime.fromtimestamp(x) for x in (t0, t1))
    ua, ub = (datetime.datetime.fromtimestamp(x, datetime.timezone.utc) for x in (t0, t1))
    return f"{a:%Y-%m-%d %H:%M:%S}-{b:%H:%M:%S} local ({ua:%H:%M:%S}-{ub:%H:%M:%S} UTC)"


def _report(r, truth, args, png):
    """Judge one radar data set against the truth and print the verdict."""
    res = evaluate(r, truth, args.time_offset, args.scan)
    print(f"\n{r.name}: {len(r.t)} frames, {_span(r.t[0], r.t[-1])}")
    print(f"  {verdict(res)}")
    lo_t, hi_t = r.t[0] + args.time_offset, r.t[-1] + args.time_offset
    if hi_t < truth.t[0] or lo_t > truth.t[-1]:
        d0 = truth.t[0] - lo_t
        print(f"  the GPX and the radar do not overlap in time: the GPX starts {d0:+.0f} s "
              f"({d0 / 3600:+.2f} h) from the radar's first frame. Close to a whole number of "
              "hours = GPX times in local time but marked UTC (pass --time-offset).")
    if res["scan"] and res["observable"]:
        # Most hits first: ranking by hit RATE favoured offsets that merely
        # had fewer observable frames (-2.5 s 10/19 over the true 0 s 12/25).
        best = max(res["scan"], key=lambda s: (s[2], s[2] / s[1] if s[1] else 0))
        print(f"  clock-offset scan: best {best[0]:+.1f} s ({best[2]}/{best[1]} hits); "
              f"at {args.time_offset:+.1f} s: {res['hits']}/{res['observable']}")
    if not verdict(res).startswith("MATCH"):
        # The software sign convention is verified end to end; the HARDWARE's
        # (I/Q order, channel roles) has never met ground truth before.
        mirrored = evaluate(r, truth, args.time_offset, 0.0, sign=-1)
        if verdict(mirrored).startswith("MATCH"):
            print("  !! MIRRORED-DOPPLER MATCH: the car is there with the Doppler SIGN flipped --")
            print("     check the I/Q / channel-role convention before anything else.")
            print(f"     ({verdict(mirrored)})")
    if res["chains_on_truth"]:
        print(f"  chains on the truth track ({len(res['chains_on_truth'])} of {len(res['chains'])}):")
        for c in res["chains_on_truth"][:5]:
            print(f"    {c.describe(r.fs)}")
    if png:
        plot(r, truth, res, args.time_offset, png)
        print(f"  saved {png}")
    return res


# -- self-test --------------------------------------------------------------------------------

def _write_gpx(path, t, lat, lon):
    pts = "\n".join(
        f'<trkpt lat="{la:.7f}" lon="{lo:.7f}"><ele>120</ele><time>'
        f'{datetime.datetime.fromtimestamp(ti, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}'
        f"</time></trkpt>" for ti, la, lo in zip(t, lat, lon))
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?><gpx version="1.1" creator="selftest" '
                'xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
                f"{pts}</trkseg></trk></gpx>")


def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
        ok &= bool(cond)

    print("gpx_truth self-test")
    import project_tmp
    project_tmp.use("gpx_truth")          # never the internal disk
    rng = np.random.default_rng(3)
    rig = (54.0, 25.0)
    lo, fs = 1827.959e6, 10e6
    m_lat = 1 / (EARTH_R_M * math.pi / 180)
    m_lon = m_lat / math.cos(math.radians(rig[0]))
    tower = (rig[0] + 2500 * m_lat, rig[1] + 1500 * m_lon)       # ~2.9 km NNE
    # The car drives a straight road 250 m east-south-east of the rig, at 30 km/h.
    t0 = 1_790_000_000.0
    t = t0 + np.arange(0, 90.0, 1.0)
    v = 30 / 3.6
    x = 250.0 + 0 * t
    y = -350.0 + v * (t - t0)
    lat = rig[0] + y * m_lat + rng.normal(0, 2, len(t)) * m_lat  # 2 m GPS noise
    lon = rig[1] + x * m_lon + rng.normal(0, 2, len(t)) * m_lon
    with tempfile.TemporaryDirectory() as tmp:
        gpx = os.path.join(tmp, "drive.gpx")
        _write_gpx(gpx, t, lat, lon)
        tp, la, lo_ = parse_gpx(gpx)
        check("GPX parsed (namespace, Z times)", len(tp) == len(t) and abs(tp[0] - t0) < 1e-6)
    truth = Truth(tp, la, lo_, rig, tower, lo)
    # Doppler against the definition, on a noise-free copy of the same drive:
    # -(1/lambda) d(excess)/dt, so shrinking excess (closing) reads positive.
    clean = Truth(t, rig[0] + y * m_lat, rig[1] + x * m_lon, rig, tower, lo)
    d_ex = np.gradient(clean.excess_m, clean.t)
    err = np.abs(clean.doppler_hz[3:-3] + d_ex[3:-3] * lo / dsp.C_M_S)
    check("Doppler = -(1/lambda) d(excess)/dt (sign and size, noise-free track)",
          err.max() < 1.0, f"max error {err.max():.2f} Hz")
    gps_err = np.abs(truth.doppler_hz[3:-3] - clean.doppler_hz[3:-3])
    check("2 m GPS noise moves the predicted Doppler only a few Hz (smoothed velocity)",
          np.median(gps_err) < 4.0 and np.percentile(gps_err, 95) < 10.0,
          f"median {np.median(gps_err):.1f} Hz, 95th pct {np.percentile(gps_err, 95):.1f} Hz")

    # Radar frames every 0.2 s on a laptop clock 2.0 s BEHIND the phone: the car's
    # true cell (when observable) among four noise cells per frame.
    clock_lag = 2.0
    ft = t0 + 5 + np.arange(0, 75.0, 0.2)
    ex, fd = truth.at(ft)
    bin_m = dsp.delay_bin_m(fs)
    rows = []
    for e, f in zip(ex, fd):
        cells = [(int(rng.integers(0, 32)), float(rng.uniform(-400, 400)), 12.0) for _ in range(4)]
        if abs(f) > NOTCH_HZ and 1 <= e / bin_m <= 31 and rng.random() < 0.8:
            cells.append((int(round(e / bin_m)), float(f + rng.normal(0, 3)), 20.0))
        rows.append(cells)
    radar = RadarFrames("synthetic", ft - clock_lag, rows, fs, lo, 5.0, 32)
    res = evaluate(radar, truth, offset_s=clock_lag, scan_s=4.0)
    check("the logged car is found: MATCH with the right clock offset",
          verdict(res).startswith("MATCH") and res["rate"] > 0.6 and res["null_mean"] < 0.15,
          verdict(res))
    best = max(res["scan"], key=lambda s: (s[2] / s[1] if s[1] else 0))
    check("the clock-offset scan recovers the laptop's lag", abs(best[0] - clock_lag) <= 1.0,
          f"best {best[0]:+.1f} s (true {clock_lag:+.1f})")
    check("chains form on the truth track", len(res["chains_on_truth"]) >= 1,
          f"{len(res['chains_on_truth'])} of {len(res['chains'])}")
    wrong = evaluate(radar, truth, offset_s=clock_lag + 25.0)
    check("a misaligned truth (25 s off) is NOT a match", not verdict(wrong).startswith("MATCH"),
          verdict(wrong))
    noise = RadarFrames("noise", ft - clock_lag,
                        [[(int(rng.integers(0, 32)), float(rng.uniform(-400, 400)), 12.0)
                          for _ in range(5)] for _ in ft], fs, lo, 5.0, 32)
    nres = evaluate(noise, truth, offset_s=clock_lag)
    check("noise-only frames are NOT a match", not verdict(nres).startswith("MATCH"),
          verdict(nres))
    blind = int(np.sum(np.isfinite(ex) & (np.abs(fd) <= NOTCH_HZ)))
    check("frames inside the zero-Doppler notch are excluded, not counted as misses",
          res["observable"] + blind <= len(ft) and blind > 0,
          f"{blind} notch frames, {res['observable']} observable")
    print("ALL OK" if ok else "FAILURES")
    if ok:
        project_tmp.cleanup()
    return ok


if __name__ == "__main__":
    sys.exit(main())
