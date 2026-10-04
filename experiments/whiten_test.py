"""Whitening (reciprocal filter) test on saved captures.
For each capture, 100 ms frames:
  skirt   : CAF(ref_w, ref) per-delay peak vs plain CAF(ref, ref)  (the reference's own skirt
            as the processing sees it), dB above floor
  measured: pcr_dsp.skirt_loss_db with ref vs ref_w (sensitivity lost to residual skirt)
  echo    : injected echoes -60 dB, margin over strongest false peak
Usage: whiten_test.py MODE capture...   MODE = smoothing in kHz (e.g. 20) or 'raw'
"""
import os
import sys
import numpy as np
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pcr_dsp as P

FRAME = 1_000_000
NFR = 10
ECHOES = ((1, 87.0), (2, -113.0), (3, 113.0), (6, -150.0), (10, 163.0), (20, 237.0))
REL_DB = -60.0


BLOCK = int(os.environ.get("BLOCK", "0"))      # 0 = whole frame


def whiten(ref, fs, smooth_hz, eps=float(os.environ.get("EPS", "1e-3"))):
    n = len(ref)
    L = BLOCK or n
    k = n // L
    X = np.fft.fft(ref[:k * L].reshape(k, L), axis=1)
    p = np.abs(X) ** 2
    if smooth_hz:
        nb = max(1, int(round(smooth_hz / (fs / L))))
        p = uniform_filter1d(p, nb, axis=1, mode="wrap")
    if os.environ.get("KEEP_POWER") == "1":
        # flatten each block's spectral SHAPE, keep its power (the matched
        # filter's own weighting of loud vs quiet stretches)
        pm = p.mean(axis=1, keepdims=True)
        W = X * pm / (p + eps * pm)
    else:
        W = X / (p + eps * p.mean(axis=1, keepdims=True))
    w = np.zeros(n, dtype=complex)
    w[:k * L] = np.fft.ifft(W, axis=1).reshape(-1)
    return w * np.sqrt(np.mean(np.abs(ref) ** 2) / np.mean(np.abs(w) ** 2))


def profile(c):
    db = 20 * np.log10(c.magnitude + 1e-12)
    keep = np.abs(c.doppler_hz) > 45
    floor = np.median(db[keep])
    return db[keep].max(axis=0) - floor


mode = sys.argv[1]
smooth = None if mode == "raw" else float(mode) * 1e3
for cap in sys.argv[2:]:
    ch0, ch1, meta = P.load_capture(cap, max_samples=FRAME * NFR)
    roles = P.capture_roles(meta)
    fs, lo = meta["sample_rate_hz"], meta["lo_hz"]
    gd = meta[f"rx_hardwaregain_chan{roles.surv_chan}_db"] - meta[f"rx_hardwaregain_chan{roles.ref_chan}_db"]
    nb = P.eca_b_max_batches(FRAME, fs, 45.0)
    sk = {"plain": [], "white": []}
    ms = {"plain": [], "white": []}
    ech = {"plain": [[] for _ in ECHOES], "white": [[] for _ in ECHOES]}
    fp = {"plain": [], "white": []}
    for k in range(len(ch0) // FRAME):
        ref, surv = roles.split(ch0[k * FRAME:(k + 1) * FRAME].astype(complex),
                                ch1[k * FRAME:(k + 1) * FRAME].astype(complex))
        rw = whiten(ref, fs, smooth)
        res = P.eca_b(ref, surv, n_taps=64, n_batches=nb).residual
        res_e = res.copy()
        for d, f in ECHOES:
            res_e = P.inject_echo(ref, res_e, d, f, REL_DB, fs, gd)
        for name, rr in (("plain", ref), ("white", rw)):
            sk[name].append(profile(P.caf(rr, ref, fs, 32, 400.0)))
            ms[name].append(P.skirt_loss_db(rr, res, fs, max_delay_samples=32, max_doppler_hz=400.0))
            c = P.caf(rr, res_e, fs, 32, 400.0)
            m = P.build_detection_mask(c, **P.SHORT_RANGE_MASK_KWARGS)
            snr = P.snr_map_db(c, m.mask, "range")
            other = np.isfinite(snr)
            for i, (d, f) in enumerate(ECHOES):
                j = int(np.argmin(np.abs(c.doppler_hz - f)))
                win = snr[max(0, j - 2):j + 3, max(0, d - 1):d + 2]
                ech[name][i].append(float(np.max(win)) if np.isfinite(win).any() else -np.inf)
                other[max(0, j - 4):j + 5, max(0, d - 2):d + 3] = False
            fp[name].append(float(np.max(snr[other])))
    print(f"== {cap.split('/')[-1]}  (smoothing {mode} kHz)")
    bins = (1, 2, 3, 5, 8, 12, 16, 20, 25, 31)
    for name in ("plain", "white"):
        s = np.median(sk[name], axis=0)
        mm = np.median(ms[name], axis=0)
        e = [np.median(x) for x in ech[name]]
        print(f"  {name:5s} own skirt dB  " + " ".join(f"{b}:{s[b]:4.1f}" for b in bins))
        print(f"        lost to skirt " + " ".join(f"{b}:{mm[b]:4.1f}" for b in bins))
        print(f"        echo SNR @ bins 1/2/3/6/10/20: " + " ".join(f"{x:5.1f}" for x in e)
              + f"  false pk {np.median(fp[name]):5.1f}  margin {np.mean(e) - np.median(fp[name]):+5.1f}")
