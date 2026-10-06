"""capture_metrics.py -- compare antenna setups from saved captures (no radio).

The two measurements that carried the 2026-10-02 field day, formerly ad-hoc
scripts:

  levels  CAPTURE...           leakage (surveillance vs reference power from the
                               SAME capture, gains taken out), absolute levels,
                               peaks, clipping, zero-lag coherence -- 100 ms frames
  inject  REL_DB CAPTURE...    synthetic echoes REL_DB below the direct signal,
                               pushed through the real chain (ECA-B -> CAF ->
                               mask -> per-range CFAR); counts the frames that
                               find each echo and the median strongest false peak

Why these and not coherence/cancellation alone: the tower's power swings
10-18 dB in seconds, so absolute levels mislead between captures, while the
leakage ratio holds to ~1 dB. And the injected echo is set relative to the
illuminator, so it compares setups fairly whatever the load was -- it is how
2026-10-02 found that surveillance gain (23 vs 36 dB) changed nothing and that
796 MHz was ~10 dB worse than 1828. Its echo is ideal (no fading or
acceleration): it measures the processing floor, not a real car.

  python3 capture_metrics.py levels captures/capture_high-sky-*
  python3 capture_metrics.py inject -60 captures/capture_b3-1828-* captures/capture_b20-796-*
  python3 capture_metrics.py inject -65 --long-range captures/capture_b3-1828-1_*

Echo Dopplers are kept OFF the LTE frame lines (k x 100 Hz), which carry
illuminator structure in poor geometry (pcr_dsp.lte_frame_line).
"""
import argparse
import sys

import numpy as np

import pcr_dsp as dsp

# (delay bin, Doppler Hz): ~150/300/600 m and ~1.8/4.5/7.8 km of excess path
SHORT_ECHOES = ((5, 113.0), (10, -150.0), (20, 237.0))
LONG_ECHOES = ((60, 613.0), (150, -887.0), (260, 1313.0))
FRAME = 1_000_000            # 100 ms at 10 MSPS: analyze's default frame


def _load(capture, max_samples=None):
    ch0, ch1, meta = dsp.load_capture(capture, max_samples=max_samples)
    roles = dsp.capture_roles(meta)
    ref, surv = roles.split(ch0, ch1)
    g_ref = meta[f"rx_hardwaregain_chan{roles.ref_chan}_db"]
    g_surv = meta[f"rx_hardwaregain_chan{roles.surv_chan}_db"]
    return ref, surv, meta, g_ref, g_surv


def _name(capture, width=44):
    return capture.rstrip("/").split("/")[-1][:width]


def cmd_levels(args):
    print(f"{'capture':44s} {'leakage':>8s} {'IQR':>5s} {'surv':>7s} {'ref':>7s} "
          f"{'peak s/r dBFS':>14s} {'clip% s/r':>12s} {'coh':>5s} {'IQR':>5s}")
    for c in args.captures:
        ref, surv, meta, g_ref, g_surv = _load(c)
        s = dsp.channel_levels(ref, surv, meta["sample_rate_hz"], g_ref, g_surv,
                               frame_s=args.frame_ms / 1e3).summary()
        print(f"{_name(c):44s} {s['leakage_db']:+8.1f} {s['leakage_iqr_db']:5.1f} "
              f"{s['surv_dbfs']:7.1f} {s['ref_dbfs']:7.1f} "
              f"{s['surv_peak_dbfs']:6.1f}/{s['ref_peak_dbfs']:6.1f} "
              f"{s['surv_clip_pct']:5.3f}/{s['ref_clip_pct']:5.3f} "
              f"{s['coherence']:5.2f} {s['coherence_iqr']:5.2f}")
    print("\nleakage = surveillance minus reference power, dB, with the two gains taken out "
          "(lower = less tower in the surveillance antenna); dBFS columns are medians; "
          "coherence is zero-lag, per frame.")


def _detectability(capture, rel_db, echoes, frames, long_range, condition_ref=False):
    ref_all, surv_all, meta, g_ref, g_surv = _load(capture, max_samples=FRAME * frames)
    fs, lo = meta["sample_rate_hz"], meta["lo_hz"]
    if long_range:
        search = {"max_delay_samples": 300, "max_doppler_hz": 2000.0}
        mask_kwargs, nb = None, 8
    else:
        search = dict(dsp.SHORT_RANGE_SEARCH)
        mask_kwargs = dict(dsp.SHORT_RANGE_MASK_KWARGS)
        nb = dsp.eca_b_max_batches(FRAME, fs, dsp.SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"])
    n_fr = len(ref_all) // FRAME
    gf = meta.get("gapfree_samples_estimate")     # stay inside the gap-free prefix (as analyze does)
    if gf is not None:
        n_fr = min(n_fr, int(gf) // FRAME)
    snrs = [[] for _ in echoes]
    false_pk = []
    drift = None
    for k in range(n_fr):
        ref = ref_all[k * FRAME:(k + 1) * FRAME].astype(np.complex128)
        surv = surv_all[k * FRAME:(k + 1) * FRAME].astype(np.complex128)
        for d, f in echoes:
            surv = dsp.inject_echo(ref, surv, d, f, rel_db, fs, gain_diff_db=g_surv - g_ref)
        fr = dsp.process_frame(ref, surv, fs, lo, n_batches=nb, mask_kwargs=mask_kwargs,
                               condition_reference=condition_ref, conditioning_drift=drift,
                               **search)
        if fr.conditioning is not None and fr.conditioning.applied:
            drift = fr.conditioning.drift_samples
        snr = dsp.snr_map_db(fr.caf, fr.mask.mask, "range")
        other = np.isfinite(snr)
        for i, (d, f) in enumerate(echoes):
            j = int(np.argmin(np.abs(fr.caf.doppler_hz - f)))
            win = snr[max(0, j - 2):j + 3, max(0, d - 1):d + 2]
            snrs[i].append(float(np.max(win)) if np.isfinite(win).any() else -np.inf)
            other[max(0, j - 4):j + 5, max(0, d - 2):d + 3] = False
        false_pk.append(float(np.max(snr[other])) if other.any() else -np.inf)
    return snrs, false_pk, n_fr


def cmd_inject(args):
    echoes = LONG_ECHOES if args.long_range else SHORT_ECHOES
    thr = dsp.CFAR_SNR_THRESHOLD_DB
    bin_m = dsp.delay_bin_m(10e6)
    heads = [f"{d * bin_m / 1e3:.1f}km {f:+.0f}Hz" if d * bin_m >= 1000 else
             f"{d * bin_m:.0f}m {f:+.0f}Hz" for d, f in echoes]
    print(f"echoes {args.rel_db:+.0f} dB below the direct signal; up to {args.frames} x 100 ms "
          f"frames; 'found' = SNR >= {thr} dB at the echo's cell; margin = median echo SNR - "
          "median strongest false peak")
    print(f"{'capture':44s} " + " ".join(f"{h:>16s}" for h in heads) + f" {'false pk':>9s} {'margin':>7s}")
    for c in args.captures:
        snrs, false_pk, n = _detectability(c, args.rel_db, echoes, args.frames, args.long_range,
                                           args.condition_ref)
        cells = [f"{sum(np.array(s) >= thr):2d}/{n} {np.median(s):5.1f}dB" for s in snrs]
        margin = float(np.mean([np.median(s) for s in snrs]) - np.median(false_pk))
        print(f"{_name(c):44s} " + " ".join(f"{x:>16s}" for x in cells)
              + f" {np.median(false_pk):8.1f} {margin:+7.1f}")
    print("\nDifferences under ~2 dB between single captures are within run-to-run spread; "
          "alternate setups (A-B-A) and compare the same frame count.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("levels", help="leakage, levels, peaks, clipping, coherence")
    lv.add_argument("captures", nargs="+")
    lv.add_argument("--frame-ms", type=float, default=100.0)
    ij = sub.add_parser("inject", help="synthetic-echo detectability through the real chain")
    ij.add_argument("rel_db", type=float, help="echo level vs the direct signal, dB (e.g. -60)")
    ij.add_argument("captures", nargs="+")
    ij.add_argument("--frames", type=int, default=20, help="100 ms frames per capture (default 20)")
    ij.add_argument("--condition-ref", action="store_true",
                    help="remove the reference's 10 ms-periodic part before the CAF "
                         "(pcr_dsp.periodic_reference_part)")
    ij.add_argument("--long-range", action="store_true",
                    help="300 delay bins / +/-2000 Hz, echoes at 1.8-7.8 km (aircraft window)")
    args = ap.parse_args(argv)
    {"levels": cmd_levels, "inject": cmd_inject}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
