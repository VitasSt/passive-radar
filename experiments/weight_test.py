"""Does weighting the cancelled surveillance by inverse residual power per
segment help? Injected echoes, real chain otherwise. Usage: weight_test.py REL_DB dirs..."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pcr_dsp as P

REL = float(sys.argv[1])
ECHOES = [(5, 100.0 + 13), (10, -150.0), (20, 200.0 + 37)]   # off the LTE lines
N, NFR, SEG = 1_000_000, 20, 10_000
THR = P.CFAR_SNR_THRESHOLD_DB
MODES = ("none", "1/sqrtN", "1/N")


def weighted(res, mode):
    if mode == "none":
        return res
    p = np.mean(np.abs(res[: len(res) // SEG * SEG].reshape(-1, SEG)) ** 2, axis=1)
    p = np.repeat(p, SEG)
    if len(p) < len(res):
        p = np.concatenate([p, np.full(len(res) - len(p), p[-1])])
    w = 1 / np.sqrt(p) if mode == "1/sqrtN" else 1 / p
    return res * w


print(f"echo {REL:+.0f} dB; {NFR} x 100 ms; detections /20 at 3 delays, median SNR; false pk median")
for d in sys.argv[2:]:
    ch0, ch1, meta = P.load_capture(d, max_samples=N * NFR)
    roles = P.capture_roles(meta)
    fs = meta["sample_rate_hz"]
    surv_all, ref_all = (ch0, ch1)[roles.surv_chan], (ch0, ch1)[roles.ref_chan]
    gd = meta[f"rx_hardwaregain_chan{roles.surv_chan}_db"] - meta[f"rx_hardwaregain_chan{roles.ref_chan}_db"]
    amp = 10 ** ((REL + gd) / 20)
    nb = P.eca_b_max_batches(N, fs, 45.0)
    t = np.arange(N) / fs
    stats = {m: ([[] for _ in ECHOES], []) for m in MODES}
    for k in range(NFR):
        ref = ref_all[k * N:(k + 1) * N].astype(np.complex128)
        surv = surv_all[k * N:(k + 1) * N].astype(np.complex128)
        for dl, fd in ECHOES:
            surv[dl:] += amp * ref[:N - dl] * np.exp(2j * np.pi * fd * t[dl:])
        res = P.eca_b(ref, surv, n_taps=64, n_batches=nb).residual
        for m in MODES:
            c = P.caf(ref, weighted(res, m), fs, 32, 400.0)
            mask = P.build_detection_mask(c, **P.SHORT_RANGE_MASK_KWARGS)
            snr = P.snr_map_db(c, mask.mask, "range")
            other = np.isfinite(snr)
            for i, (dl, fd) in enumerate(ECHOES):
                j = int(np.argmin(np.abs(c.doppler_hz - fd)))
                win = snr[max(0, j - 2):j + 3, max(0, dl - 1):dl + 2]
                stats[m][0][i].append(float(np.max(win)) if np.isfinite(win).any() else -99)
                other[max(0, j - 4):j + 5, max(0, dl - 2):dl + 3] = False
            stats[m][1].append(float(np.max(snr[other])))
    name = d.rstrip("/").split("/")[-1][:38]
    for m in MODES:
        s, fp = stats[m]
        cells = " ".join(f"{sum(np.array(x) >= THR):2d}/{np.median(x):5.1f}" for x in s)
        print(f"{name:38s} {m:8s} {cells}   false {np.median(fp):5.1f}")
