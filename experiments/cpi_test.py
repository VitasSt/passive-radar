"""Longer coherent integration on saved gap-free captures.
For each capture and CPI: frames of that length, synthetic echoes REL dB below the
direct signal (constant Doppler, and Doppler drifting FDOT Hz/s), the real short-range
chain, echo SNR vs the strongest false peak per frame.
Usage: cpi_test.py REL_DB capture...
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pcr_dsp as P

REL = float(sys.argv[1])
CPIS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
FDOT = 4.0                                   # Hz/s: car at ~250 m, ~50 km/h
# (delay bin, Doppler Hz, Doppler rate Hz/s) -- off the k x 100 Hz lines
ECHOES = ((3, 113.0, 0.0), (6, -150.0, 0.0), (10, 163.0, 0.0), (20, 237.0, 0.0),
          (4, 127.0, FDOT), (8, -137.0, -FDOT), (14, 173.0, FDOT), (24, -213.0, -FDOT))


def inject(ref, surv, d, f0, fdot, rel_db, fs, gd):
    n = len(ref)
    t = np.arange(d, n) / fs
    tc = t - n / (2 * fs)                    # Doppler f0 at the frame centre
    amp = 10 ** ((rel_db + gd) / 20)
    out = surv.copy()
    out[d:] += amp * ref[:n - d] * np.exp(2j * np.pi * (f0 * tc + 0.5 * fdot * tc ** 2))
    return out


results = {c: {"const": [], "drift": []} for c in CPIS}
for cap in sys.argv[2:]:
    c0, c1, meta = P.load_capture(cap)
    roles = P.capture_roles(meta)
    fs, lo = meta["sample_rate_hz"], meta["lo_hz"]
    usable = min(meta["total_samples"], meta.get("gapfree_samples_estimate") or meta["total_samples"])
    gd = meta[f"rx_hardwaregain_chan{roles.surv_chan}_db"] - meta[f"rx_hardwaregain_chan{roles.ref_chan}_db"]
    ref_all, surv_all = roles.split(c0[:usable], c1[:usable])
    line = [cap.split("/")[-1][:34].ljust(34)]
    for cpi in CPIS:
        n = int(round(cpi * fs))
        nfr = usable // n
        if nfr < 2:
            line.append("   -  ")
            continue
        nb = P.eca_b_max_batches(n, fs, 45.0)
        m_const, m_drift = [], []
        for k in range(nfr):
            ref = ref_all[k * n:(k + 1) * n].astype(np.complex128)
            surv = surv_all[k * n:(k + 1) * n].astype(np.complex128)
            for d, f0, fd in ECHOES:
                surv = inject(ref, surv, d, f0, fd, REL, fs, gd)
            fr = P.process_frame(ref, surv, fs, lo, n_batches=nb,
                                 mask_kwargs=P.SHORT_RANGE_MASK_KWARGS, **P.SHORT_RANGE_SEARCH)
            snr = P.snr_map_db(fr.caf, fr.mask.mask, "range")
            res = fr.caf.doppler_resolution_hz
            other = np.isfinite(snr)
            e_c, e_d = [], []
            for d, f0, fd in ECHOES:
                half = max(2 * res, 0.5 * abs(fd) * cpi + res)
                rows = np.nonzero(np.abs(fr.caf.doppler_hz - f0) <= half)[0]
                win = snr[rows][:, max(0, d - 1):d + 2]
                v = float(np.max(win)) if win.size and np.isfinite(win).any() else -np.inf
                (e_d if fd else e_c).append(v)
                g = max(4, int(np.ceil(half / res)) + 2)
                j = int(np.argmin(np.abs(fr.caf.doppler_hz - f0)))
                other[max(0, j - g):j + g + 1, max(0, d - 2):d + 3] = False
            fpk = float(np.max(snr[other]))
            m_const.append(np.mean(e_c) - fpk)
            m_drift.append(np.mean(e_d) - fpk)
        results[cpi]["const"].append(np.median(m_const))
        results[cpi]["drift"].append(np.median(m_drift))
        line.append(f"{np.median(m_const):+5.1f}/{np.median(m_drift):+5.1f}")
    print("  ".join(line), flush=True)

print(f"\nmargin (echo SNR - strongest false peak, dB), constant / drifting ({FDOT:g} Hz/s), "
      f"echoes {REL:+.0f} dB; columns = CPI " + " ".join(f"{c * 1e3:.0f}ms" for c in CPIS))
print("MEAN over captures:  " + "  ".join(
    f"{c * 1e3:5.0f}ms {np.mean(results[c]['const']):+5.1f}/{np.mean(results[c]['drift']):+5.1f}"
    for c in CPIS if results[c]["const"]))
