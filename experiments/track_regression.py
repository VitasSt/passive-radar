#!/usr/bin/env python3
"""Real-data regression for the multi-target track detector (pcr_dsp.TRACK_DETECTOR).

Replays the detector over the 2026-10-07 sessions, frame by frame exactly as the
Live tab runs it (pcr_dsp.ChainTracker on each frame's logged top cells), and
scores it against the webcam ground truth saved beside the road session
(camera_vehicles.json: every vehicle's pass, found in the video on the same
laptop clock; see CLAUDE.md "FIELD RESULTS 2026-10-07").

PASS means, with the frozen settings:
  - road session: the bus and the truck are each followed by a track with the
    right Doppler sign, and most tracks coincide with a vehicle in view;
  - the empty-sky control and both drone flights: no track at all.

The settings were CHOSEN on the road session, so this guards against
regressions; it does not validate them. The next camera session does that.

Needs captures/ (the field data stays on the external drive); skips if absent.
    python3 experiments/track_regression.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import project_tmp  # noqa: E402

project_tmp.use()
import pcr_dsp as dsp  # noqa: E402

CAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures")
ROAD = "live_20261007_105913_road-V-solo"
CONTROLS = ["live_20261007_115325_sky-control", "live_20261007_121354_drone2-flight",
            "live_20261007_121945_drone3-flight"]
LO, FS = 1827.959e6, 10e6
# The vehicles that matter, by their camera line's t_cross (video seconds).
NAMED = {164.2: "bus", 573.8: "truck", 413.6: "red van"}
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


def session(name):
    d = os.path.join(CAP, name)
    with open(os.path.join(d, "frames.jsonl")) as f:
        frames = [json.loads(line) for line in f]
    with open(os.path.join(d, "session_meta.json")) as f:
        meta = json.load(f)
    return d, frames, meta


def live_replay(frames):
    """Run the tracker frame by frame; return every distinct track seen alive
    (keyed by its first frame) with its last state."""
    tr = dsp.ChainTracker(LO, FS)
    seen = {}
    for f in frames:
        cells = [(c["delay"], c["doppler_hz"], c["snr_db"]) for c in f["top"]]
        for c in tr.update(f["t_rel"], cells, doppler_res_hz=5.0):
            seen[round(c.times_s[0], 3)] = c
    return list(seen.values())


def main():
    if not os.path.isdir(os.path.join(CAP, ROAD)):
        print("captures/ not available -- skipped")
        return 0
    d, frames, meta = session(ROAD)
    with open(os.path.join(d, "camera_vehicles.json")) as f:
        cam = json.load(f)
    t0_video = cam["video_t0_unix"]
    off = meta["t0_unix"] - t0_video                 # session t_rel -> video seconds
    vehicles = []
    for v in cam["vehicles"]:
        if v["z"] < 12:
            continue
        a = v["t_cross"] + (900 - 1280) / v["v_px_s"]
        b = v["t_cross"] + (900 - 540) / v["v_px_s"]
        vehicles.append((min(a, b), max(a, b), 1 if v["v_px_s"] > 0 else -1, v["t_cross"]))

    def matches(c, shift=0.0):
        a, b = c.times_s[0] + off + shift, c.times_s[-1] + off + shift
        sign = np.sign(np.median([x[1] for x in c.cells]))
        return [v for v in vehicles if v[0] - 1 <= b and a <= v[1] + 1 and v[2] == sign]

    tracks = dsp.detect_tracks([[(c["delay"], c["doppler_hz"], c["snr_db"]) for c in f["top"]]
                                for f in frames], [f["t_rel"] for f in frames],
                               fs=FS, lo_hz=LO, doppler_res_hz=5.0)
    live = live_replay(frames)
    print(f"{ROAD}: {len(tracks)} tracks offline, {len(live)} seen alive frame by frame")
    for c in sorted(tracks, key=lambda c: c.times_s[0]):
        names = sorted({NAMED.get(v[3], "vehicle") for v in matches(c)}) or ["-"]
        print(f"    video t={c.times_s[0] + off:6.1f} s  {c.describe(FS)}  camera: {', '.join(names)}")
    hit = {NAMED[v[3]] for c in tracks for v in matches(c) if v[3] in NAMED}
    check("the bus is tracked (right Doppler sign, while in view)", "bus" in hit)
    check("the truck is tracked (right Doppler sign, while in view)", "truck" in hit)
    frac = np.mean([bool(matches(c)) for c in tracks]) if tracks else 0.0
    null = [np.mean([bool(matches(c, s)) for c in tracks])
            for s in np.arange(-120, 121, 3) if abs(s) >= 15]
    check(">= 60 % of tracks coincide with a vehicle in view (chance level shown)",
          frac >= 0.6, f"{frac:.0%} vs {np.mean(null):.0%} +/- {np.std(null):.0%} time-shifted")
    check("frame-by-frame (Live tab) and offline detection find the same tracks",
          {round(c.times_s[0], 3) for c in tracks} <= {round(c.times_s[0], 3) for c in live},
          f"{len(tracks)} offline, {len(live)} live")
    for name in CONTROLS:
        if not os.path.isdir(os.path.join(CAP, name)):
            print(f"  (skip {name}: absent)")
            continue
        _, fr, _ = session(name)
        tr = live_replay(fr)
        check(f"{name}: no track (empty sky / drone not detectable)", not tr,
              "; ".join(c.describe(FS) for c in tr[:3]))
    n_fail = results.count(False)
    print(f"track_regression: {'all checks passed' if not n_fail else f'{n_fail} FAILED'}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
