#!/usr/bin/env python3
"""
burst_chains.py -- multi-target moving-target search over contiguous bursts.

    python3 burst_chains.py captures/burst_road_*          # one line per burst
    python3 burst_chains.py                                  # every captures/burst_road*

WHY. `analyze` tracks ONE peak per frame. With several cars on a road that
peak hops between them, and track-before-detect reports "peak jumps between
unrelated bins" -- on 2026-09-30 it said NO CONFIRMED TRACK on the one burst
that holds four car-like tracks. This keeps the top five peaks per 200 ms
frame (outside the +/-45 Hz clutter notch, short-range window) and links
them across CONSECUTIVE frames: a chain is >= 4 frames whose peak holds its
delay (+/-1 bin) and Doppler (+/-15 Hz). A car moves well under one 30 m bin
per frame at a steady Doppler; noise does not repeat like that.

Evidence it discriminates (2026-09-30, B210, same site): sky/plane bursts
(no car in the beam) 0 chains in 3 bursts; road bursts at 7-10 dB
cancellation 0 in 8; road bursts at >= 11 dB cancellation 5 chains in 2
(bin 12 +95 Hz drifting to bin 11 as it closes; four receding at bins 8-14,
-55..-110 Hz, up to 31 dB). Candidates, not confirmed detections: no mark
ties a chain to a specific car. Hardware-free; reads captures only.
"""

import glob
import json
import sys

import numpy as np

import pcr_dsp as dsp

FRAME = 2_000_000          # 200 ms at 10 MSPS: the live default
TOP_N = 5
MIN_CHAIN = 4
MAX_DDELAY = 1             # bins between consecutive frames
MAX_DDOPPLER_HZ = 15.0


def frame_peaks(burst_dir):
    """Per 200 ms frame: the TOP_N strongest cells outside the clutter notch,
    plus the frame's coherence and cancellation."""
    meta = json.load(open(burst_dir + "/capture_meta.json"))
    roles = dsp.ChannelRoles.from_dict(meta["channel_roles"])
    fs, lo = meta["sample_rate_hz"], meta["lo_hz"]
    notch = dsp.SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"]
    n_batches = dsp.eca_b_max_batches(FRAME, fs, notch)
    usable = min(meta["total_samples"], meta.get("gapfree_samples_estimate") or meta["total_samples"])
    self_amb, rows, coh, canc = None, [], [], []
    for k in range(usable // FRAME):
        c0, c1, _ = dsp.load_capture(burst_dir, max_samples=FRAME, offset=k * FRAME)
        ref, surv = roles.split(c0, c1)
        if self_amb is None:
            self_amb = dsp.self_ambiguity(ref, fs, max_delay_samples=32, max_doppler_hz=400)
        fr = dsp.process_frame(ref, surv, fs, lo, cancel="eca-b", n_taps=64, n_batches=n_batches,
                               floor="range", max_delay_samples=32, max_doppler_hz=400,
                               self_amb=self_amb, mask_kwargs=dict(dsp.SHORT_RANGE_MASK_KWARGS))
        coh.append(fr.coherence.value)
        canc.append(fr.cancellation.cancellation_db)
        m = dsp.snr_map_db(fr.caf, fr.mask.mask, "range")
        m = np.where(np.isfinite(m), m, -99.0)
        d, fd = fr.caf.delay_samples, fr.caf.doppler_hz
        m[np.abs(fd) <= notch, :] = -99.0
        top = []
        for _ in range(TOP_N):
            i, j = np.unravel_index(np.argmax(m), m.shape)
            if m[i, j] <= -99.0:
                break
            top.append((int(d[j]), float(fd[i]), float(m[i, j])))
            m[max(0, i - 2):i + 3, max(0, j - 1):j + 2] = -99.0
        rows.append(top)
    return rows, float(np.median(coh)), float(np.median(canc))


def chains(rows):
    """Maximal chains of >= MIN_CHAIN consecutive frames, longest first."""
    found = {}
    for k0 in range(len(rows)):
        for p in rows[k0]:
            ch, k = [p], k0
            while k + 1 < len(rows):
                nxt = [q for q in rows[k + 1] if abs(q[0] - ch[-1][0]) <= MAX_DDELAY
                       and abs(q[1] - ch[-1][1]) <= MAX_DDOPPLER_HZ]
                if not nxt:
                    break
                ch.append(max(nxt, key=lambda q: q[2]))
                k += 1
            if len(ch) >= MIN_CHAIN:
                key = (k0 + len(ch), ch[-1][0], round(ch[-1][1]))
                if key not in found or len(ch) > len(found[key][1]):
                    found[key] = (k0, ch)
    return sorted(found.values(), key=lambda x: -len(x[1]))


def main():
    bursts = sys.argv[1:] or sorted(glob.glob("captures/burst_road*"))
    for b in bursts:
        rows, coh, canc = frame_peaks(b.rstrip("/"))
        cs = chains(rows)
        print(f"{b.rstrip('/').split('/')[-1]}  coherence {coh:.2f}  cancellation {canc:4.1f} dB  "
              f"| chains >= {MIN_CHAIN} frames: {len(cs)}")
        for k0, ch in cs[:6]:
            t0, t1 = k0 * FRAME / 10e6, (k0 + len(ch) - 1) * FRAME / 10e6
            print(f"    t={t0:.1f}-{t1:.1f}s x{len(ch)}: "
                  + " ".join(f"d{a}/{f:+.0f}Hz/{s:.0f}dB" for a, f, s in ch[:8])
                  + (" ..." if len(ch) > 8 else ""))


if __name__ == "__main__":
    main()
