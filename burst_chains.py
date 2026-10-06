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
them across CONSECUTIVE frames with pcr_dsp.link_chains (shared with
`analyze`, which now reports the same chains): a chain is >= 4 frames whose
cell holds the delay its own Doppler predicts (+/-1 bin) and its Doppler
(+/-15 Hz). A car moves well under one 30 m bin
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
    gf = meta.get("gapfree_samples_estimate")       # a measured 0 means "gap at once", not unknown
    usable = meta["total_samples"] if gf is None else min(meta["total_samples"], int(gf))
    self_amb, rows, coh, canc, dop_res = None, [], [], [], None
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
        top = [c for c in dsp.top_cells(fr.caf, fr.mask.mask, n=TOP_N, floor="range")
               if abs(c[1]) > notch]
        rows.append(top)
        dop_res = fr.caf.doppler_resolution_hz
    return rows, float(np.median(coh)), float(np.median(canc)), fs, lo, dop_res


def chains(rows, fs=10e6, lo_hz=None, doppler_res_hz=None):
    """Maximal chains, longest first (pcr_dsp.link_chains, shared with analyze).
    With doppler_res_hz, chains parked on LTE frame lines are flagged."""
    times = [k * FRAME / fs for k in range(len(rows))]
    return dsp.link_chains(rows, times, fs=fs, lo_hz=lo_hz, min_len=MIN_CHAIN,
                           delay_tol=MAX_DDELAY, doppler_tol_hz=MAX_DDOPPLER_HZ,
                           doppler_res_hz=doppler_res_hz)


def main():
    bursts = sys.argv[1:] or sorted(glob.glob("captures/burst_road*"))
    for b in bursts:
        rows, coh, canc, fs, lo, dop_res = frame_peaks(b.rstrip("/"))
        cs, lte = dsp.split_lte_chains(chains(rows, fs, lo, dop_res))
        print(f"{b.rstrip('/').split('/')[-1]}  coherence {coh:.2f}  cancellation {canc:4.1f} dB  "
              f"| chains >= {MIN_CHAIN} frames: {len(cs)}"
              + (f"  (+{len(lte)} set aside as fixed structure)" if lte else ""))
        for c in cs[:6]:
            print(f"    {c.describe(fs)}")
        for c in lte[:3]:
            print(f"    {c.describe(fs)}")


if __name__ == "__main__":
    main()
