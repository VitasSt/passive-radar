#!/usr/bin/env python3
"""
pcr_dsp.py -- passive-coherent-radar signal processing for the LibreSDR front end.

HARDWARE-FREE BY DESIGN. This module imports only numpy/scipy -- never `adi` or
`iio`. That is deliberate and load-bearing:

  * it runs in any Python that has numpy+scipy, so you can re-analyse captures
    on the laptop without activating the conda env that has pyadi-iio in it
    (the "ModuleNotFoundError: No module named 'adi'" trap in README step 3);
  * every function in here is testable against synthetic data with no board
    attached -- `python3 pcr_dsp.py` runs the whole self-test suite.

WHAT THIS IS. The 2026-09-19/20 field session produced a set of processing
results (ECA-B clutter cancellation, the self-ambiguity finding, the LTE
subframe notch, the Doppler-edge artifact) that lived only in throwaway
analysis scripts. Everything the field report relies on is implemented here
instead, so the next session starts from the validated chain rather than
re-deriving it.

THE ONE FACT TO GET RIGHT (see ChannelRoles below):
    chan0 = RX1 = SURVEILLANCE      chan1 = RX2 = REFERENCE
Confirmed by antenna-disconnect test on 2026-09-19. Reversed, every gain
decision and every Doppler sign in the output is mirrored, and -- worse -- the
cross-ambiguity peak moves to NEGATIVE delay, where nothing looks for it.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import linalg as _linalg
import scipy.fft as _sfft

# All hot FFTs go through scipy.fft on every core (numpy's FFT is single
# threaded). Same pocketfft algorithm, results equal to rounding (~1e-16).
_FFT_WORKERS = -1


def _fft(x, n=None, axis=-1):
    return _sfft.fft(x, n, axis=axis, workers=_FFT_WORKERS)


def _ifft(x, n=None, axis=-1):
    return _sfft.ifft(x, n, axis=axis, workers=_FFT_WORKERS)


# =============================================================================
# Physical constants / session-measured constants
# =============================================================================

C_M_S = 299_792_458.0

# LTE frames are 10 ms, subframes 1 ms. The 1 kHz subframe rate (and its
# harmonics) showed up in the 2026-09-19 aircraft capture as a strong,
# symmetric, perfectly persistent pair of peaks at +/-2000 Hz that survived
# both clutter cancellation and 40-frame non-coherent integration. It is the
# illuminator's frame timing, not a target. Notched by default everywhere.
LTE_SUBFRAME_RATE_HZ = 1000.0

# The 10 ms radio frame does the same at k x 100 Hz (the 5 ms sync signals at
# k x 200 Hz). Found 2026-10-02 on the road with low coherence: 6 of 8
# multi-frame chains sat at exactly +/-201 Hz, sometimes both signs at one
# delay, parked in range; 16-18 % of frame peaks lay on these lines against
# 7.5 % by chance (at chance in the high-coherence sessions). Too dense to
# notch (one cell per 100 Hz is 5 % of the axis at 200 ms CPI, and a car at
# 100 Hz is 30 km/h), so they are not masked: a chain or TBD track ON a line
# is accepted only when its range migrates as its own Doppler says it must --
# fixed structure cannot, a real car has to. See lte_frame_line().
LTE_FRAME_RATE_HZ = 100.0
LTE_LINE_TOL_CELLS = 0.75     # Doppler cells: the line is narrow, but scalloping

# Measured on real captures, 2026-09-19 session: achieved ECA-B cancellation
# against raw inter-channel coherence. Reproduced here so the field tool can
# turn a live coherence number into a realistic expectation *before* you spend
# an afternoon capturing data that cannot work. See field report section 3.
#
# The relationship is empirical and specific to this site/antenna pair -- it is
# a sanity guide, not a law. Synthetic (perfectly coherent) data reached
# 32.3 dB, so the ceiling here is the antenna geometry, not the algorithm.
COHERENCE_VS_CANCELLATION_DB = (
    (0.203, 1.9),   # 40 s aircraft window
    (0.351, 1.6),   # empty-sky baseline, operational geometry
    (0.632, 5.6),   # 30 s stationary 3 m test
    (0.635, 5.9),   # 30 s walk-through
    (0.869, 6.7),   # person in path, close range
)

# Below this, section 3 of the field report says current processing cannot open
# a usable cancellation margin -- don't commit to a long search, fix the
# antenna pointing first.
COHERENCE_GO_NOGO = 0.5


# =============================================================================
# Channel roles -- which logical channel carries which antenna
# =============================================================================

@dataclasses.dataclass(frozen=True)
class ChannelRoles:
    """Which logical AD9361 channel is the reference and which is surveillance.

    This exists as an explicit, serialisable object rather than a naming
    convention in comments because the 2026-09-19 session proved the
    convention was wrong: bring_up.py's labels said chan0 = "reference", the
    antenna-disconnect test said chan0 = RX1 = surveillance. Anything that
    depends on the distinction now takes a ChannelRoles and writes it into its
    output JSON, so a capture can never again be ambiguous about which stream
    was which.
    """

    ref_chan: int = 1
    surv_chan: int = 0
    source: str = "antenna-disconnect test, 2026-09-19 site"

    def __post_init__(self):
        if {self.ref_chan, self.surv_chan} != {0, 1}:
            raise ValueError(
                f"ref_chan/surv_chan must be 0 and 1 in some order, "
                f"got ref={self.ref_chan} surv={self.surv_chan}"
            )

    def split(self, ch0, ch1):
        """Map raw (chan0, chan1) streams to (reference, surveillance)."""
        chans = (ch0, ch1)
        return chans[self.ref_chan], chans[self.surv_chan]

    def label(self, chan):
        return "reference" if chan == self.ref_chan else "surveillance"

    def describe(self):
        return (f"chan{self.surv_chan} = surveillance, "
                f"chan{self.ref_chan} = reference  ({self.source})")

    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d):
        if not d:
            return DEFAULT_ROLES
        return cls(ref_chan=int(d["ref_chan"]), surv_chan=int(d["surv_chan"]),
                   source=d.get("source", "loaded from sidecar"))


#: The confirmed wiring of this rig. Override only with a fresh disconnect test.
DEFAULT_ROLES = ChannelRoles()

#: What bring_up.py's labels *used* to assume, kept so `analyze` can re-read
#: pre-2026-09-21 captures under the assumption they were recorded with.
LEGACY_ROLES = ChannelRoles(ref_chan=0, surv_chan=1, source="legacy cosmetic default (WRONG for this rig)")


# =============================================================================
# Capture file format + loader
# =============================================================================

# One row = one time-sample across BOTH channels, raw int16 I/Q as the ADC
# produced it. 8 bytes/row at 10 MSPS = 80 MB/s.
CAPTURE_DTYPE = np.dtype([
    ("ch0_i", "<i2"), ("ch0_q", "<i2"),
    ("ch1_i", "<i2"), ("ch1_q", "<i2"),
])


class CaptureError(Exception):
    """Raised when a capture directory can't be read as expected."""


def load_capture(capture_dir, max_samples=None, offset=0, dtype=np.complex64):
    """Load a chunked capture directory written by bring_up.py.

    Returns (ch0, ch1, meta). Channels come back as RAW logical channels --
    deliberately not as (ref, surv), so the caller has to go through
    ChannelRoles and can't silently inherit the wrong assumption.

    complex64 by default: 8 bytes/sample instead of complex128's 16, which
    halves peak memory on a 40 s capture (400 M samples -> 3.2 GB vs 6.4 GB)
    at a precision far finer than a 12-bit ADC ever produced.
    """
    meta_path = os.path.join(capture_dir, "capture_meta.json")
    if not os.path.isfile(meta_path):
        raise CaptureError(
            f"No capture_meta.json in {capture_dir!r}. Point this at a capture "
            "run directory (e.g. captures/coherence_20260919_205825/), not at "
            "captures/ itself."
        )
    with open(meta_path) as f:
        meta = json.load(f)

    files = meta.get("files")
    if not files:
        raise CaptureError(f"{meta_path} lists no chunk files.")

    want = meta["total_samples"] - offset if max_samples is None else max_samples
    want = max(0, min(want, meta["total_samples"] - offset))
    if want == 0:
        raise CaptureError(
            f"Requested 0 samples from {capture_dir!r} "
            f"(offset {offset} into {meta['total_samples']} samples)."
        )

    ch0 = np.empty(want, dtype=dtype)
    ch1 = np.empty(want, dtype=dtype)

    filled = 0
    skipped = 0
    for entry in files:
        n_in_file = entry["samples"]
        if skipped + n_in_file <= offset:      # entire chunk is before our window
            skipped += n_in_file
            continue
        chunk = np.load(os.path.join(capture_dir, entry["file"]), mmap_mode="r")
        start = max(0, offset - skipped)
        take = min(n_in_file - start, want - filled)
        sl = chunk[start:start + take]
        ch0[filled:filled + take] = sl["ch0_i"].astype(dtype) + 1j * sl["ch0_q"].astype(dtype)
        ch1[filled:filled + take] = sl["ch1_i"].astype(dtype) + 1j * sl["ch1_q"].astype(dtype)
        filled += take
        skipped += n_in_file
        if filled >= want:
            break

    if filled < want:
        raise CaptureError(
            f"{capture_dir!r} sidecar claims {meta['total_samples']} samples but only "
            f"{filled + offset} could be read -- a chunk file is missing or truncated."
        )
    return ch0, ch1, meta


def capture_roles(meta, ref_chan=None):
    """Recover the ChannelRoles a capture was recorded under.

    Captures written before roles were recorded have no entry; those all come
    from the 2026-09-19/20 session on this rig, whose true wiring the
    disconnect test established, so DEFAULT_ROLES is the correct reading of
    them -- what changed on 2026-09-21 was the labelling, not the cabling.

    `ref_chan` is the --ref-chan override and must be tested against None, not
    for truthiness: chan0 is a legitimate reference channel and `--ref-chan 0`
    is precisely the flag you type to re-read a capture under the mirrored
    (LEGACY_ROLES) hypothesis. Every read-side caller funnels through here
    rather than inlining the branch, because the inlined copies drifted --
    analyze used `if not args.ref_chan` and silently dropped `--ref-chan 0`
    while static used `is None` and honoured it.
    """
    if ref_chan is not None:
        ref = int(ref_chan)
        return ChannelRoles(ref_chan=ref, surv_chan=1 - ref,
                            source="--ref-chan override")
    return ChannelRoles.from_dict(meta.get("channel_roles"))


# =============================================================================
# Core correlation primitive
# =============================================================================

def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def xcorr_lags(a, b, max_lag):
    """Linear cross-correlation at non-negative lags 0..max_lag-1.

    Returns r where  r[k] = sum_n a[n] * conj(b[n - k]).

    So r peaks at k = (delay of `a` relative to `b`). With a=surveillance and
    b=reference, a reflected path -- always longer than the direct path --
    gives a POSITIVE k. That sign convention is the whole reason ChannelRoles
    exists: swap the arguments and every echo moves to negative lag, outside
    the window anything here searches.

    Zero-padded to a linear (not circular) correlation, so no energy from the
    end of the record wraps around and appears as a short-delay "target".
    """
    a = np.asarray(a)
    b = np.asarray(b)
    n = min(len(a), len(b))
    n_fft = _next_pow2(n + max_lag)
    A = _fft(a[:n], n_fft)
    B = _fft(b[:n], n_fft)
    return _ifft(A * np.conj(B))[:max_lag]


@dataclasses.dataclass
class CoherenceResult:
    value: float          # normalised |xcorr| at the best physically-plausible lag
    lag: int              # that lag, in samples
    lags_searched: int    # half-width of the physical search window
    outside_value: float  # best |xcorr| ANYWHERE outside that window
    outside_lag: int

    @property
    def inflated_by_self_structure(self):
        """True when a stronger correlation ridge sits outside the physically
        plausible window -- i.e. the illuminator's own waveform correlating
        with itself, not the direct path. Worth surfacing: searching a wide
        lag window on the 2026-09-19 aircraft capture locks onto the +16
        sample ridge and reports 0.37 instead of the true 0.24, which is the
        difference between a NO-GO and a MARGINAL verdict."""
        return self.outside_value > 1.3 * self.value

    def describe(self):
        s = f"coherence {self.value:.3f} at lag {self.lag:+d}"
        if self.inflated_by_self_structure:
            s += (f"  [note: a stronger ridge of {self.outside_value:.3f} sits at lag "
                  f"{self.outside_lag:+d}, too far out to be a direct path -- that is the "
                  "illuminator's own waveform structure, not channel coherence]")
        return s


def coherence(ref, surv, fs=None, max_baseline_m=150.0, max_lag=None, probe_lag=256):
    """Normalised cross-correlation between the channels at the direct-path lag.

    This is the number the field report's coherence-vs-cancellation table is
    built from: 0.95-0.97 with both antennas aimed at the illuminator together
    (calibration geometry), 0.2-0.6 in normal operating geometry. It is the
    single best predictor of whether clutter cancellation will achieve
    anything, which is why `bring_up.py monitor` puts it on screen live while
    you aim the reference antenna.

    THE LAG SEARCH MUST BE BOUNDED BY PHYSICS. The direct signal reaches both
    antennas by paths that differ by at most the antenna separation plus cable
    mismatch -- tens of metres, so a couple of samples at 10 MSPS. Searching
    wider does not find a "better" alignment, it finds the illuminator's own
    self-ambiguity: on the 2026-09-19 aircraft capture the true lag-0 value is
    0.241 (matching the 0.203 in the field report) while an unbounded search
    locks onto a 0.367 ridge at lag +16 -- one of the very delay bins section
    3.1 proved to be the illuminator correlating with itself. Reporting that
    as coherence would overstate the go/no-go gate by 50%.

    `max_baseline_m` is that physical bound, converted to samples via `fs`.
    The default 150 m is already generous for two antennas on one rooftop.
    """
    ref = np.asarray(ref)
    surv = np.asarray(surv)
    n = min(len(ref), len(surv))
    if n < 2:
        return CoherenceResult(0.0, 0, 0, 0.0, 0)
    if max_lag is None:
        max_lag = int(np.ceil(max_baseline_m * fs / C_M_S)) + 1 if fs else 8
    max_lag = max(1, min(int(max_lag), n - 1))
    probe = max(max_lag, min(int(probe_lag), n - 1))

    # Both signs of lag: which channel leads depends on antenna placement.
    # One zero-padded correlation holds both: its tail is the negative lags,
    # and |xcorr(ref, surv)[j]| == |xcorr(surv, ref)[-j]| -- half the FFTs of
    # correlating each way separately, identical magnitudes.
    n_fft = _next_pow2(n + probe)
    full = _ifft(_fft(surv[:n], n_fft) * np.conj(_fft(ref[:n], n_fft)))
    fwd = full[:probe]
    rev_mag = np.abs(full[(n_fft - np.arange(probe)) % n_fft])
    norm = np.sqrt(np.sum(np.abs(ref[:n]) ** 2) * np.sum(np.abs(surv[:n]) ** 2))
    if norm <= 0:
        return CoherenceResult(0.0, 0, max_lag, 0.0, 0)
    mags = np.concatenate([rev_mag[:0:-1], np.abs(fwd)]) / norm
    lags = np.concatenate([-np.arange(probe - 1, 0, -1), np.arange(probe)])

    inside = np.abs(lags) <= max_lag
    k = int(np.argmax(np.where(inside, mags, -np.inf)))
    if inside.all():
        return CoherenceResult(float(mags[k]), int(lags[k]), max_lag, 0.0, 0)
    o = int(np.argmax(np.where(inside, -np.inf, mags)))
    return CoherenceResult(float(mags[k]), int(lags[k]), max_lag,
                           float(mags[o]), int(lags[o]))


def expected_cancellation_db(coh):
    """Interpolate the session's measured coherence -> cancellation relation.

    Deliberately an interpolation over measured points, not a fitted model:
    five real data points do not justify a functional form, and pretending
    otherwise would invite over-reading the extrapolation.
    """
    xs = np.array([c for c, _ in COHERENCE_VS_CANCELLATION_DB])
    ys = np.array([d for _, d in COHERENCE_VS_CANCELLATION_DB])
    order = np.argsort(xs)
    return float(np.interp(coh, xs[order], ys[order]))


def coherence_verdict(coh):
    """(go, headline, detail) for a measured coherence -- the section 4 rec 2 gate."""
    predicted = expected_cancellation_db(coh)
    if coh >= 0.8:
        return True, "EXCELLENT", (
            f"coherence {coh:.3f} -- at or above the 0.7-0.8 target the field report set for "
            "an upgraded reference antenna. This is better than anything measured on "
            "2026-09-19 in operating geometry; cancellation should exceed the ~6.7 dB "
            "best case from that session. Go."
        )
    if coh >= 0.7:
        return True, "GOOD", (
            f"coherence {coh:.3f} -- inside the 0.7-0.8 target band. Expect roughly "
            f"{predicted:.1f} dB of cancellation or better. Go."
        )
    if coh >= COHERENCE_GO_NOGO:
        return True, "MARGINAL", (
            f"coherence {coh:.3f} -- workable but below the 0.7-0.8 target. Expect around "
            f"{predicted:.1f} dB of cancellation, which on 2026-09-19 was enough for a "
            "stationary target at 3 m and NOT enough for anything moving. Worth spending "
            "a few more minutes on reference-antenna pointing before committing."
        )
    return False, "NO-GO", (
        f"coherence {coh:.3f} is below the {COHERENCE_GO_NOGO:.2f} go/no-go line. Predicted "
        f"cancellation ~{predicted:.1f} dB, versus the ~32 dB the same algorithm reaches on "
        "coherent data. A moving-target search from here will reproduce the 2026-09-19 null "
        "result. Re-aim the reference antenna for a cleaner line of sight to the illuminator "
        "and watch this number rise before capturing."
    )


# =============================================================================
# Receiver phase stability -- the hardware half of the coherence gate
# =============================================================================

PHASE_DRIFT_LIMIT_DEG_S = 1.0
PHASE_WANDER_LIMIT_DEG = 5.0


@dataclasses.dataclass
class PhaseStability:
    """Block phase of ch0*conj(ch1) over a capture: does the pair share a clock?"""
    block: int
    n_blocks: int
    n_confident: int
    drift_deg_s: float          # robust: weighted phase increments, no unwrapping
    residual_deg: float         # ROBUST scatter (1.4826 x MAD) -- what the verdict uses
    residual_std_deg: float     # plain std of the same residuals, for comparison
    outlier_fraction: float     # confident blocks > 3 robust sigmas from the fit
    mean_offset_deg: float      # fixed inter-channel phase (calibrates out)
    t_s: np.ndarray             # block centre times, all blocks
    phase_deg: np.ndarray       # wrapped block phase, all blocks
    confident: np.ndarray       # bool, blocks used
    residual_all_deg: np.ndarray  # residual about the drift line, all blocks

    def verdict(self, drift_limit=PHASE_DRIFT_LIMIT_DEG_S, wander_limit=PHASE_WANDER_LIMIT_DEG):
        """(ok, drift_ok, wander_ok)."""
        drift_ok = abs(self.drift_deg_s) < drift_limit
        wander_ok = self.residual_deg < wander_limit
        return drift_ok and wander_ok, drift_ok, wander_ok

    def fit_deg(self, t):
        """The fitted phase line, wrapped, at times t -- for plotting."""
        return self.mean_offset_deg + self.drift_deg_s * (np.asarray(t) - self._t0)

    _t0: float = 0.0


def phase_stability(ch0, ch1, fs, block=4096, min_rel_mag=0.4):
    """Drift and wander of the inter-channel phase, robust to weak blocks.

    Replaces three copies of an older estimator (the CLI gate, the GUI panel,
    the wizard) that unwrapped the phase across ALL blocks and fitted a line
    by least squares. Measured on 2026-09-30 (B210, both antennas at a tower
    whose power swings 10-18 dB): one noisy block between two good ones makes
    np.unwrap insert a false 2*pi jump, and a handful of weak blocks dominate a
    plain std -- the gate printed -19.8 deg/s / 12.7 deg on a receiver whose
    phase held +0.1 deg/s over 20 s.

    Here instead:
      * drift = the frequency at which the confident block phasors add up
        most coherently (FFT peak + fine search) -- strong blocks count most,
        noise spreads out, and nothing is unwrapped
      * de-rotate by it, take the weighted mean phase, and measure each
        block's residual as a WRAPPED angle about that line (no unwrap)
      * residual_deg = 1.4826 x MAD (robust), residual_std_deg = plain std,
        both reported; the drift is refined by least squares over all
        confident blocks (on wrapped residuals, so no unwrap errors)
    Blocks below min_rel_mag x the median magnitude are dropped as before
    (LTE's own low-power moments).
    """
    ch0 = np.asarray(ch0)
    ch1 = np.asarray(ch1)
    n_blocks = min(len(ch0), len(ch1)) // block
    if n_blocks < 4:
        raise ValueError(f"only {n_blocks} blocks of {block} samples")
    m = np.mean(ch0[:n_blocks * block].reshape(n_blocks, block).astype(np.complex128)
                * np.conj(ch1[:n_blocks * block].reshape(n_blocks, block)), axis=1)
    mag = np.abs(m)
    confident = mag >= min_rel_mag * np.median(mag)
    n_conf = int(confident.sum())
    t = (np.arange(n_blocks) + 0.5) * block / fs
    if n_conf < 4:
        raise ValueError(f"only {n_conf}/{n_blocks} blocks had a confident phase estimate")
    dt = block / fs
    t0 = float(np.mean(t[confident]))
    # Drift = the frequency at which the confident block phasors add up most
    # coherently (ML estimate of a tone in noise): an FFT peak, then a fine
    # search. The uncorrelated part of the cross product spreads across all
    # frequencies and cannot bias it. (A phase-INCREMENT estimator, tried
    # first, was pulled to -1500..-3800 deg/s at coherence ~0.6 by
    # block-to-block correlated noise; real indoor B210 captures, 2026-09-30.)
    mc = np.where(confident, m, 0.0)
    nfft = _next_pow2(8 * n_blocks)
    spec = np.abs(np.fft.fft(mc, nfft))
    freqs = np.fft.fftfreq(nfft, dt)
    f0 = float(freqs[int(np.argmax(spec))])
    step = 1.0 / (nfft * dt)
    grid = f0 + np.linspace(-step, step, 201)
    tt = t - t0
    power = np.abs(np.exp(-2j * np.pi * np.outer(grid, tt)) @ mc)
    omega = 2 * np.pi * float(grid[int(np.argmax(power))])      # rad/s
    rot = m * np.exp(-1j * omega * (t - t0))
    phi0 = float(np.angle(np.sum(rot[confident])))
    r = np.angle(rot * np.exp(-1j * phi0))               # wrapped residual, rad
    rc = r[confident]
    mad = 1.4826 * float(np.median(np.abs(rc - np.median(rc))))
    # Refine the drift over ALL confident blocks on the wrapped residuals
    # (small after the coherent estimate, so nothing to mis-unwrap), by Huber
    # regression: every block counts, but one far off the line pulls with
    # capped force. Plain least squares let 5 % transient blocks tilt the line
    # past 1 deg/s (self-test); cutting "outliers" outright shifted a 0.5 s
    # 09-19 LibreSDR capture's drift by ~1 deg/s. Huber sits between the two.
    tc = t[confident] - t0
    for _ in range(4):
        k = 1.345 * max(mad, 1e-6)
        w = np.minimum(1.0, k / np.maximum(np.abs(rc), 1e-12))
        corr, off = np.polyfit(tc, rc, 1, w=np.sqrt(w))
        omega += float(corr)
        phi0 += float(off)
        r = np.angle(m * np.exp(-1j * (omega * (t - t0) + phi0)))
        rc = r[confident]
        mad = 1.4826 * float(np.median(np.abs(rc - np.median(rc))))
    off_deg = float(np.degrees(phi0))
    off_deg = (off_deg + 180.0) % 360.0 - 180.0
    res = PhaseStability(
        block=block, n_blocks=n_blocks, n_confident=n_conf,
        drift_deg_s=float(np.degrees(omega)),
        residual_deg=float(np.degrees(mad)),
        residual_std_deg=float(np.degrees(np.std(rc))),
        outlier_fraction=float(np.mean(np.abs(rc) > 3 * max(mad, 1e-9))),
        mean_offset_deg=off_deg,
        t_s=t, phase_deg=np.degrees(np.angle(m)), confident=confident,
        residual_all_deg=np.degrees(r))
    res._t0 = t0
    return res


# =============================================================================
# Direct-signal / clutter cancellation
# =============================================================================

@dataclasses.dataclass
class CancellationResult:
    residual: np.ndarray
    cancellation_db: float
    n_taps: int
    n_batches: int
    method: str
    taps_used: np.ndarray | None = None   # CLEAN only: which delay bins were fitted

    def summary(self):
        s = (f"{self.method}: {self.cancellation_db:.2f} dB "
             f"({self.n_taps} taps, {self.n_batches} batch(es))")
        if self.taps_used is not None:
            s += f", fitted bins {sorted(self.taps_used.tolist())[:12]}"
        return s


def _gram_and_rhs(ref, surv, n_taps, n_fft=None):
    """Normal-equation pieces for least-squares fitting surv ~ sum_k w[k]*ref[n-k].

    The clutter basis X (column k = ref delayed by k) is never built: X^H X is
    Hermitian Toeplitz built from ref's autocorrelation, and X^H s is the
    ref/surv cross-correlation. At 800 taps on a 25 k-sample batch that is a
    800x800 matrix instead of a 25000x800 one -- the difference between 10 MB
    and 320 MB, which is what makes the 800-tap sweep in field report 3.1
    cheap enough to re-run in the field rather than only in post.

    This is the classical "autocorrelation method": the reference is treated as
    zero outside the batch, which makes the Gram exactly Toeplitz and
    guaranteed positive-semidefinite. The alternative ("covariance method",
    summing only over fully-overlapping samples) is exact but not Toeplitz,
    and its O(K/N) difference -- 0.3% at 64 taps on a 25 k batch -- is far
    below the ~1 dB run-to-run spread of the cancellation figure itself.
    """
    n = min(len(ref), len(surv))
    if n_fft is None:
        n_fft = _next_pow2(n + n_taps)
    R = _fft(ref[:n], n_fft)
    S = _fft(surv[:n], n_fft)
    c = _ifft(R * np.conj(R))[:n_taps]     # c[m] = sum_k ref[k] conj(ref[k-m])
    d = _ifft(S * np.conj(R))[:n_taps]     # d[m] = sum_k surv[k] conj(ref[k-m])
    gram = _linalg.toeplitz(c, np.conj(c))
    return gram, d


def _solve_regularised(gram, rhs, reg):
    """Solve (G + reg*trace/N * I) w = rhs, falling back to lstsq if singular.

    Diagonal loading proportional to the Gram trace rather than an absolute
    epsilon: input amplitudes here are raw ADC counts in the hundreds, so an
    absolute ridge term would be meaningless at one gain setting and dominant
    at another.
    """
    k = gram.shape[0]
    load = reg * (np.trace(gram).real / max(k, 1))
    a = gram + load * np.eye(k)
    try:
        return np.linalg.solve(a, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(a, rhs, rcond=None)[0]


#: ECA-B batches are independent fits, and scipy.fft and np.convolve release
#: the GIL, so up to this many run side by side. Each batch does exactly the
#: arithmetic it did in the sequential loop, so the residual is bit-identical
#: (checked on real B210 and LibreSDR frames, 2026-10-06). Kept below the core
#: count: the radio reader, Tk and the prefetcher need cores too.
ECA_B_THREADS = 4


def eca_b(ref, surv, n_taps=64, n_batches=8, reg=1e-6):
    """Extensive Cancellation Algorithm, Batch version.

    Models the surveillance channel's clutter as a linear combination of
    delayed copies of the reference channel, and subtracts the best fit. Split
    into batches so a slowly-varying channel is tracked rather than averaged.

    Reaches 32.3 dB on synthetic data (see self-tests). On 2026-09-19 field
    captures it reached 1.6-6.7 dB, tracking raw inter-channel coherence
    directly -- because the two antennas see different multipath, so the
    surveillance channel's clutter is only partly explainable as delayed
    copies of the reference. More taps does NOT fix that (50->800 taps moved
    the result 0.02 dB). The fix is antenna geometry, not this function.
    """
    ref = np.asarray(ref, dtype=np.complex128)
    surv = np.asarray(surv, dtype=np.complex128)
    n = min(len(ref), len(surv))
    ref, surv = ref[:n], surv[:n]
    n_batches = max(1, int(n_batches))
    n_taps = max(1, int(n_taps))
    if n_taps >= n // n_batches:
        raise ValueError(
            f"n_taps={n_taps} is too large for {n_batches} batches of "
            f"{n // n_batches} samples -- the fit would be underdetermined "
            "(more unknowns than data). Reduce taps or batches."
        )

    residual = np.empty(n, dtype=np.complex128)
    edges = np.linspace(0, n, n_batches + 1).astype(int)

    def fit(b):
        lo, hi = edges[b], edges[b + 1]
        r, s = ref[lo:hi], surv[lo:hi]
        gram, rhs = _gram_and_rhs(r, s, n_taps)
        w = _solve_regularised(gram, rhs, reg)
        residual[lo:hi] = s - np.convolve(r, w)[: hi - lo]

    if n_batches == 1 or ECA_B_THREADS <= 1:
        for b in range(n_batches):
            fit(b)
    else:
        with ThreadPoolExecutor(min(n_batches, ECA_B_THREADS)) as ex:
            list(ex.map(fit, range(n_batches)))      # list(): re-raises a batch's error

    before = float(np.sum(np.abs(surv) ** 2))
    after = float(np.sum(np.abs(residual) ** 2))
    canc_db = 10 * np.log10(before / after) if after > 0 else np.inf
    return CancellationResult(residual, float(canc_db), n_taps, n_batches, "ECA-B")


def cancel_clean(ref, surv, max_delay=300, n_iter=32, n_batches=1, reg=1e-6):
    """Per-range-bin adaptive cancellation (CLEAN / matching-pursuit style).

    Field report section 4 recommendation 4. Where eca_b() fits every delay tap
    from 0..K-1 at once -- one global fit across the whole delay window --
    this picks the single strongest clutter bin, subtracts it, re-measures,
    and repeats. Each bin's weight is therefore estimated against a residual
    that already has the stronger bins removed, which is the standard answer
    to exactly the low-coherence regime this site is in: a global fit spends
    its degrees of freedom modelling noise across bins that hold no clutter,
    while this spends them only where there is something to cancel.

    Also returns WHICH delay bins it chose (`taps_used`), which is diagnostic
    in its own right -- those are where the clutter actually lives.
    """
    ref = np.asarray(ref, dtype=np.complex128)
    surv = np.asarray(surv, dtype=np.complex128)
    n = min(len(ref), len(surv))
    ref, surv = ref[:n], surv[:n]
    n_batches = max(1, int(n_batches))
    max_delay = max(1, int(max_delay))

    residual_full = np.empty(n, dtype=np.complex128)
    chosen_all = set()
    edges = np.linspace(0, n, n_batches + 1).astype(int)

    for b in range(n_batches):
        lo, hi = edges[b], edges[b + 1]
        r, s = ref[lo:hi], surv[lo:hi]
        n_fft = _next_pow2(len(r) + max_delay)
        R = _fft(r, n_fft)
        c = _ifft(R * np.conj(R))[:max_delay]   # autocorrelation, all candidate lags

        active = []
        w = np.zeros(0, dtype=np.complex128)
        residual = s.copy()
        for _ in range(int(n_iter)):
            score = np.abs(_ifft(_fft(residual, n_fft) * np.conj(R))[:max_delay])
            score[active] = -np.inf          # never re-pick a bin already in the model
            k = int(np.argmax(score))
            if not np.isfinite(score[k]):
                break
            active.append(k)
            # Gram over the active set only: G[i,j] = c[|d_i - d_j|], conjugated
            # when d_i < d_j (c[-m] = conj(c[m]) for an autocorrelation).
            idx = np.array(active)
            diff = idx[:, None] - idx[None, :]
            gram = np.where(diff >= 0, c[np.abs(diff)], np.conj(c[np.abs(diff)]))
            rhs = _ifft(_fft(s, n_fft) * np.conj(R))[idx]
            w = _solve_regularised(gram, rhs, reg)
            model = np.zeros(len(s), dtype=np.complex128)
            for wi, di in zip(w, active):
                model[di:] += wi * r[: len(s) - di]
            residual = s - model

        residual_full[lo:hi] = residual
        chosen_all.update(active)

    before = float(np.sum(np.abs(surv) ** 2))
    after = float(np.sum(np.abs(residual_full) ** 2))
    canc_db = 10 * np.log10(before / after) if after > 0 else np.inf
    return CancellationResult(residual_full, float(canc_db), int(n_iter), n_batches,
                              "CLEAN (per-bin adaptive)", np.array(sorted(chosen_all)))


# =============================================================================
# Cross-ambiguity function
# =============================================================================

@dataclasses.dataclass
class CafResult:
    magnitude: np.ndarray      # shape (n_doppler, n_delay)
    doppler_hz: np.ndarray     # length n_doppler, ascending
    delay_samples: np.ndarray  # length n_delay, 0..n_delay-1
    fs: float
    cit_s: float               # coherent integration time actually used

    @property
    def doppler_resolution_hz(self):
        return 1.0 / self.cit_s

    def range_m(self):
        """Excess bistatic path length for each delay bin, metres."""
        return self.delay_samples * C_M_S / self.fs

    def velocity_m_s(self, lo_hz):
        """Rough monostatic-equivalent radial velocity per Doppler bin.

        True bistatic Doppler also depends on target position relative to both
        the illuminator and the receiver; this is an order-of-magnitude figure.
        """
        return self.doppler_hz * C_M_S / (2.0 * lo_hz)


def caf(ref, surv, fs, max_delay_samples=300, max_doppler_hz=4000.0,
        doppler_oversample=4, min_doppler_bins=32):
    """Cross-ambiguity function, decimation method.

    For each delay d, the Doppler spectrum of surv[n]*conj(ref[n-d]) is the
    CAF slice at that delay. Rather than one full-length FFT per Doppler bin
    (the naive approach: 61 x 512k-point FFTs for a 200 k-sample frame), the
    product is boxcar-decimated to just above Nyquist for the requested
    Doppler span and then FFT'd once per delay. The decimated products for all
    delays come from short per-block FFT cross-correlations (batch method). That is ~30x less arithmetic
    for the same answer and gives a uniform FFT Doppler grid whose resolution
    is honestly 1/CIT, rather than an arbitrary linspace that can imply finer
    resolution than the integration time supports.

    The decimating boxcar has a Dirichlet-kernel rolloff across the Doppler
    band; it is divided back out so bin amplitudes stay comparable across the
    band instead of quietly attenuating fast targets at the edges.

    Arguments are (ref, surv) in that order and the distinction matters -- see
    ChannelRoles. A real echo appears at POSITIVE delay.
    """
    ref = np.asarray(ref, dtype=np.complex128)
    surv = np.asarray(surv, dtype=np.complex128)
    n = min(len(ref), len(surv))
    ref, surv = ref[:n], surv[:n]
    d_max = max(1, int(max_delay_samples))
    if d_max >= n:
        raise ValueError(f"max_delay_samples={d_max} must be well under the frame length {n}")

    m = n - d_max + 1                       # samples valid for every delay in range

    # Decimation factor: keep the requested Doppler span inside the central
    # portion of the decimated band, where the boxcar rolloff is mild.
    decim = max(1, int(fs / (doppler_oversample * max(max_doppler_hz, 1.0))))
    while m // decim < min_doppler_bins and decim > 1:
        decim //= 2
    n_blocks = m // decim
    if n_blocks < 4:
        raise ValueError(
            f"Frame too short for a CAF: {n} samples gives only {n_blocks} Doppler "
            f"bins at decimation {decim}. Use a longer frame or a larger max_doppler_hz."
        )
    used = n_blocks * decim

    # acc[d, b] = sum over block b of surv[n] * conj(ref[n - d]) -- the
    # decimated product for every delay at once. Computed per block as a short
    # FFT cross-correlation (the "batch" CAF) instead of one full-length
    # multiply per delay: identical to machine precision (verified 2026-09-29,
    # max relative difference ~3e-16 on real frames) and 3x faster at 32
    # delays, 10x at 100, 25x at 300 -- the loop cost scaled with the delay
    # count, this barely does.
    seg = decim + d_max - 1                 # ref samples each block needs
    nfft = 1 << int(np.ceil(np.log2(seg)))
    s_blk = surv[d_max - 1: d_max - 1 + used].reshape(n_blocks, decim)
    # Block b needs ref[b*decim : b*decim + seg]: a strided view over the
    # overlapping windows instead of an index array plus a gathered copy
    # (~190 MB at 800 ms frames). Same values, bit-identical result.
    r_blk = np.lib.stride_tricks.sliding_window_view(
        ref[:(n_blocks - 1) * decim + seg], seg)[::decim]
    xc = _ifft(_fft(s_blk, nfft, axis=1)
                     * np.conj(_fft(r_blk, nfft, axis=1)), axis=1)
    # circular lag k of xc pairs s[i] with r[i - k]; delay d is lag d - (d_max-1)
    acc = xc[:, (np.arange(d_max) - (d_max - 1)) % nfft].T      # (d_max, n_blocks)

    spec = np.fft.fftshift(_fft(acc, axis=1), axes=1)
    dop = np.fft.fftshift(np.fft.fftfreq(n_blocks, d=decim / fs))

    # Undo the decimating boxcar's frequency response, |Dirichlet(f)| / decim.
    if decim > 1:
        num = np.sin(np.pi * dop * decim / fs)
        den = np.sin(np.pi * dop / fs)
        resp = np.where(np.abs(den) < 1e-12, decim, num / np.where(den == 0, 1, den))
        spec = spec / (np.abs(resp)[None, :] / decim)

    keep = np.abs(dop) <= max_doppler_hz
    if keep.sum() < 4:                       # requested span narrower than one bin
        keep = np.ones_like(dop, dtype=bool)

    mag = np.abs(spec[:, keep]).T            # -> (n_doppler, n_delay)
    return CafResult(mag, dop[keep], np.arange(d_max), float(fs), used / fs)


def caf_reference(ref, surv, fs, max_delay_samples, doppler_hz_list):
    """Deliberately naive CAF, used only to validate caf() in the self-tests.

    Direct evaluation: shift the surveillance channel by each Doppler in turn
    and linearly correlate. Slow and obviously correct -- which is the point.
    """
    ref = np.asarray(ref, dtype=np.complex128)
    surv = np.asarray(surv, dtype=np.complex128)
    n = min(len(ref), len(surv))
    t = np.arange(n) / fs
    out = np.empty((len(doppler_hz_list), max_delay_samples))
    for i, fd in enumerate(doppler_hz_list):
        shifted = surv[:n] * np.exp(-2j * np.pi * fd * t)
        out[i] = np.abs(xcorr_lags(shifted, ref[:n], max_delay_samples))
    return out


# =============================================================================
# Masks -- what must be excluded from scoring before anything is called a target
# =============================================================================

@dataclasses.dataclass
class MaskReport:
    mask: np.ndarray                  # True = eligible for detection scoring
    excluded: dict                    # name -> count of bins removed

    @property
    def eligible_fraction(self):
        return float(self.mask.sum()) / self.mask.size if self.mask.size else 0.0

    @property
    def warning(self):
        """Non-None when so little of the surface survives that a 'no detection'
        result says more about the masking than about the sky. Worth surfacing:
        an over-masked search that silently finds nothing is indistinguishable
        from a clean empty sky, and on a field day that difference matters."""
        frac = self.eligible_fraction
        if frac <= 0.0:
            return "every bin was masked -- nothing could be detected. Widen the Doppler span or relax the masks."
        if frac < 0.2:
            return (f"only {frac:.0%} of the surface is eligible for scoring -- a null result here is "
                    "weak evidence. Consider a longer frame (finer Doppler resolution narrows the "
                    "subframe notch) or a wider Doppler span.")
        return None

    def summary(self):
        parts = [f"{k} {v}" for k, v in self.excluded.items() if v]
        total = self.mask.size - int(self.mask.sum())
        s = (f"{total}/{self.mask.size} bins excluded from scoring, "
             f"{self.eligible_fraction:.0%} eligible "
             f"({', '.join(parts) if parts else 'none'})")
        if self.warning:
            s += f"\n  WARNING: {self.warning}"
        return s


def self_ambiguity(ref, fs, max_delay_samples=300, max_doppler_hz=4000.0):
    """The reference channel correlated against ITSELF.

    Field report section 3.1: the 15-18 and 222-sample delay bins chased across
    two separate trials on 2026-09-19 are +12.8..+13.4 dB and +25.0 dB in this
    function -- the illuminator's own waveform correlating with itself, with no
    surveillance channel, no target and no environment involved. They were
    never clutter or a target. Computing this once per session and masking
    what it flags would have removed two thirds of that session's false leads
    before any cross-channel processing ran.
    """
    return caf(ref, ref, fs, max_delay_samples, max_doppler_hz)


def self_ambiguity_profile(self_amb, zero_delay_bins=3):
    """Per-delay-bin peak self-ambiguity level, in dB above the surface floor.

    This is the section 3.1 table, recomputed for whatever illuminator you are
    actually standing in front of. On the 2026-09-19 site it read:

        delay 15-18   +12.8..+13.4 dB   illuminator self-structure
        delay 222     +25.0 dB          illuminator self-structure (strong)
        delay 111-112 +0.6..+1.0 dB     not explained
        delay 206-207 -0.4..+0.9 dB     not explained

    Run it at the start of a session and you know, before any cross-channel
    processing, which delay bins are going to lie to you.
    """
    db = 20 * np.log10(self_amb.magnitude + 1e-12)
    body = db[:, max(1, int(zero_delay_bins)):]
    floor = float(np.median(body))
    return db.max(axis=0) - floor, floor


def _robust_threshold(values, sigmas):
    """median + sigmas * a median-absolute-deviation scale estimate.

    Used instead of a fixed dB offset because the right threshold depends on
    the illuminator, and a constant calibrated on synthetic data does not
    transfer. On the 2026-09-19 reference channel, delay-column peaks sit at a
    median of 10.8 dB above the surface floor with an MAD of 1.3 dB, so a
    fixed "10 dB above floor" rule masks 73% of all delay columns -- while the
    structure actually worth masking (delays 0-13 and 221-223, the latter being
    the 222-sample bin from field report 3.1) stands at 28-60 dB, many
    deviations clear of that population.
    """
    values = np.asarray(values, dtype=float)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    scale = 1.4826 * mad
    if scale <= 0:
        scale = float(np.std(values)) or 1.0
    return med + sigmas * scale


def _close_and_dilate(flags, gap=4, guard=2):
    """Fill short gaps between flagged bins, then grow by a guard band.

    A per-bin threshold on a noisy profile leaves holes in a contiguous
    contaminated region, and the cross-ambiguity peak then lands in one. On
    the 2026-09-19 walk-through capture, delays 12-23 form one elevated
    illuminator ridge, but an 8-sigma cut flags only 12, 13, 15 and 19 --
    leaving 16-18 eligible, which is exactly the bin field report 3.1
    identified as illuminator self-structure, and exactly where the detector
    then put its strongest peak.

    Closing the gaps restores the ridge as one region; the guard band accounts
    for correlation skirts, since a candidate one bin away from a +28 dB
    artifact was never credibly separable from it anyway.
    """
    out = np.asarray(flags).copy()
    idx = np.where(out)[0]
    if not len(idx):
        return out
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= gap + 1:
            out[a:b + 1] = True
    if guard > 0:
        grown = out.copy()
        for s in range(1, int(guard) + 1):
            grown[s:] |= out[:-s]
            grown[:-s] |= out[s:]
        out = grown
    return out


def build_detection_mask(caf_res, *, self_amb=None, self_amb_bin_sigmas=6.0,
                         self_amb_column_sigmas=8.0, self_amb_max_column_fraction=0.25,
                         self_amb_gap_bins=4, self_amb_guard_bins=2,
                         zero_delay_bins=3, zero_doppler_hz=25.0,
                         subframe_rate_hz=LTE_SUBFRAME_RATE_HZ, subframe_width_hz=None,
                         doppler_edge_bins=2):
    """Combine every exclusion the 2026-09-19 session showed to be necessary.

    Each of these corresponds to a specific, diagnosed false-lead class:

      zero-delay band (any Doppler)  -- direct-signal leakage; always huge,
          and windowing smears it across nearby Doppler, so masking only the
          zero-delay AND zero-Doppler rectangle let direct signal at apparent
          nonzero Doppler through as a "moving target".
      zero-Doppler band (any delay)  -- static/ground clutter; the standard
          PCR zero-Doppler notch.
      subframe notch                 -- multiples of LTE's 1 kHz subframe
          rate. Trial C's persistent symmetric +/-2000 Hz pair survived both
          cancellation and 40-frame integration; it was frame timing.
      Doppler edge bins              -- Trial C's other artifact: a wide
          search pinned to the exact window boundary, flip-flopping between
          +4000 and -4000 Hz between consecutive seconds, which no real
          aircraft can do.
      self-ambiguity                 -- section 3.1, above. Pass `self_amb`
          from self_ambiguity() to enable; skipped if not supplied. Applied at
          two levels: individual outlier bins go, and a delay bin whose PEAK
          self-ambiguity is an outlier loses its whole Doppler column, because
          a range sidelobe that strong contaminates every Doppler bin at that
          delay. Both thresholds are robust (median + N sigma over the
          measured distribution) rather than fixed dB offsets, so they adapt
          to whatever illuminator you are standing in front of -- and the
          column stage is additionally capped at
          `self_amb_max_column_fraction` of the delay axis, so it can never
          mask away the search itself.
    """
    mag = caf_res.magnitude
    dop = caf_res.doppler_hz
    mask = np.ones_like(mag, dtype=bool)
    excluded = {}

    def _apply(name, kill):
        nonlocal mask
        newly = int(np.sum(mask & kill))
        mask = mask & ~kill
        excluded[name] = newly

    kill = np.zeros_like(mask)
    kill[:, :max(0, int(zero_delay_bins))] = True
    _apply("direct-signal/zero-delay", kill)

    kill = np.zeros_like(mask)
    kill[np.abs(dop) <= zero_doppler_hz, :] = True
    _apply("zero-Doppler clutter", kill)

    if subframe_rate_hz and subframe_rate_hz > 0:
        # A notch must stay narrow relative to the spacing of the lines it
        # removes. Scaling it purely off Doppler resolution degenerates on a
        # short frame: at 0.004 s CIT the resolution is 261 Hz, so a
        # 2-resolution-wide notch spans +/-522 Hz and a 1 kHz comb swallows
        # almost the entire searched band. Capped at 15% of the subframe rate;
        # when resolution is coarser than that cap, the line still gets
        # removed, but only via its single nearest bin.
        hard_cap = 0.15 * subframe_rate_hz
        natural = max(2.0 * caf_res.doppler_resolution_hz, 20.0)
        if subframe_width_hz is not None:
            width, per_bin_only = float(subframe_width_hz), False
        else:
            width, per_bin_only = min(natural, hard_cap), natural > hard_cap
        # Every harmonic whose notch reaches into the window, not only those
        # inside it: at 200 ms a +/-2000 Hz search ends at 1996 Hz, so the
        # 2 kHz line itself lies outside while its skirt (1981-1996 Hz) does
        # not -- 11 % of the 2026-09-30 long-range frame peaks sat there.
        reach = np.abs(dop).max() + (0.0 if per_bin_only else width)
        harmonics = np.arange(1, int(reach / subframe_rate_hz) + 1) * subframe_rate_hz
        kill = np.zeros_like(mask)
        for h in harmonics:
            for signed in (h, -h):
                if per_bin_only:
                    kill[int(np.argmin(np.abs(dop - signed))), :] = True
                else:
                    kill[np.abs(dop - signed) <= width, :] = True
        label = f"LTE {subframe_rate_hz:.0f} Hz subframe notch"
        _apply(label + (" (nearest bin: coarse resolution)" if per_bin_only else ""), kill)

    if doppler_edge_bins and doppler_edge_bins > 0:
        # Edge exclusion answers Trial C's artifact, where a WIDE search pinned
        # its peak to the exact window boundary. On a narrow Doppler axis the
        # same fixed bin count would remove most of the search, so it is capped
        # to leave at least five rows and three quarters of the axis intact.
        n_dop = mag.shape[0]
        e = int(min(int(doppler_edge_bins), max(0, (n_dop - 5) // 4)))
        if e > 0:
            kill = np.zeros_like(mask)
            kill[:e, :] = True
            kill[-e:, :] = True
            _apply("Doppler search-window edges", kill)

    if self_amb is not None:
        sa = self_amb.magnitude
        if sa.shape != mag.shape:
            raise ValueError(
                f"self-ambiguity shape {sa.shape} does not match CAF shape {mag.shape} -- "
                "compute both with the same max_delay_samples/max_doppler_hz/frame length."
            )
        sa_db = 20 * np.log10(sa + 1e-12)
        # Statistics taken away from the self-ambiguity's own zero-delay peak,
        # so that peak doesn't set a threshold nothing else can reach.
        body = sa_db[:, max(1, int(zero_delay_bins)):]

        bin_thr = _robust_threshold(body.ravel(), self_amb_bin_sigmas)
        kill = sa_db > bin_thr
        _apply(f"self-ambiguity bins (>{self_amb_bin_sigmas:.0f} sigma)", kill)

        col_peaks = sa_db.max(axis=0)
        body_peaks = col_peaks[max(1, int(zero_delay_bins)):]
        max_cols = int(self_amb_max_column_fraction * len(col_peaks))

        # Raise the threshold until the closed-and-dilated region fits the cap,
        # so the guard band can never turn into a mask over the whole search.
        sigmas = float(self_amb_column_sigmas)
        for _ in range(12):
            hot = _close_and_dilate(col_peaks > _robust_threshold(body_peaks, sigmas),
                                    gap=self_amb_gap_bins, guard=self_amb_guard_bins)
            if max_cols <= 0 or hot.sum() <= max_cols:
                break
            sigmas += 1.0
        else:
            hot = np.zeros(len(col_peaks), dtype=bool)
            hot[np.argsort(col_peaks)[::-1][:max_cols]] = True

        kill = np.zeros_like(mask)
        kill[:, hot] = True
        _apply(f"self-ambiguity delay columns (>{sigmas:.0f} sigma +/-{self_amb_guard_bins} guard, "
               f"{int(hot.sum())} of {len(col_peaks)})", kill)

    return MaskReport(mask, excluded)


# =============================================================================
# Detection + track-before-detect
# =============================================================================

@dataclasses.dataclass
class Detection:
    delay_samples: int
    doppler_hz: float
    snr_db: float
    range_m: float
    velocity_m_s: float

    def describe(self):
        return (f"delay {self.delay_samples} samples ({self.range_m:.0f} m excess path), "
                f"Doppler {self.doppler_hz:+.0f} Hz ({self.velocity_m_s:+.1f} m/s), "
                f"SNR {self.snr_db:.1f} dB")


#: How the noise floor under each CAF cell is estimated.
#:
#: "range" (default since 2026-09-28): each delay bin is judged against the
#: median of its own eligible Doppler column -- a CFAR along Doppler. Found on
#: the 2026-09-28 empty-sky data: the surveillance channel's local clutter
#: fills delay bins 0-20 (0-600 m) ~10 dB above the rest, and although ECA-B
#: removes its zero-Doppler part, ~40 % of its energy is spread noise-like over
#: 45-400 Hz. Against ONE median for the whole map that band won the peak
#: search every frame (70/70 empty frames had a peak >= 12 dB). Per range:
#: an injected car at 780 m went from 1 % to 93 % found, at 300 m (inside the
#: band) from 1 % to 40 %, at <= 5 % false frames.
#: "global": the original single eligible-bin median, kept for comparison.
FLOOR_MODES = ("range", "global")

#: Per-frame SNR threshold that goes with the per-range floor. Empty-sky peak
#: SNR is ~11 dB there (vs ~18 dB against the global floor); 13.9 dB gave 5 %
#: false frames on the tuning session and 8.6 % / 0 % on two held-out ones,
#: so 14.5 dB leaves some margin. The global floor's old threshold was 10-12.
CFAR_SNR_THRESHOLD_DB = 14.5

#: A delay column needs this many eligible cells for its median to be a
#: floor; columns with fewer (masked self-ambiguity columns, the direct-path
#: bin) are not scored at all rather than scored against a guess.
CFAR_MIN_CELLS = 8


def snr_map_db(caf_res, mask, floor="range", min_cells=CFAR_MIN_CELLS):
    """SNR of every CAF cell in dB above its noise floor; -inf where not scored.

    The single place the floor is computed: peak detection, the live display,
    and the per-frame log all call this, so they cannot disagree about what a
    cell's SNR is.
    """
    if floor not in FLOOR_MODES:
        raise ValueError(f"floor must be one of {FLOOR_MODES}, not {floor!r}")
    db = 20 * np.log10(caf_res.magnitude + 1e-12)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.full(db.shape, -np.inf)
    if floor == "global":
        col_floor = np.full(db.shape[1], float(np.median(db[mask])))
    else:
        counts = mask.sum(axis=0)
        col_floor = np.full(db.shape[1], np.inf)
        for j in np.nonzero(counts >= min_cells)[0]:
            col_floor[j] = np.median(db[mask[:, j], j])
    return np.where(mask, db - col_floor[None, :], -np.inf)


def peak_detection(caf_res, mask_report, lo_hz, floor="range"):
    """Strongest eligible cell by SNR above its floor (see FLOOR_MODES)."""
    snr = snr_map_db(caf_res, mask_report.mask, floor)
    if not np.isfinite(snr).any():
        return None
    i, j = np.unravel_index(int(np.argmax(snr)), snr.shape)
    vel = caf_res.velocity_m_s(lo_hz) if lo_hz else np.zeros_like(caf_res.doppler_hz)
    return Detection(
        delay_samples=int(caf_res.delay_samples[j]),
        doppler_hz=float(caf_res.doppler_hz[i]),
        snr_db=float(snr[i, j]),
        range_m=float(caf_res.delay_samples[j] * C_M_S / caf_res.fs),
        velocity_m_s=float(vel[i]),
    )


# =============================================================================
# Multi-target chains -- persistent cells across consecutive frames
# =============================================================================
#
# peak_detection keeps ONE cell per frame, and track-before-detect and the
# Kalman filter follow it. With several cars on a road that single peak hops
# between them, and TBD reports "peak jumps between unrelated bins". On the
# 2026-09-30 road burst that holds four car-like tracks, analyze said NO
# CONFIRMED TRACK. These keep the N strongest cells per frame and link them.

def lte_frame_line(doppler_hz, doppler_res_hz, rate_hz=LTE_FRAME_RATE_HZ,
                   tol_cells=LTE_LINE_TOL_CELLS):
    """k (non-zero) when `doppler_hz` sits on the k-th LTE frame line
    (k x 100 Hz, within tol_cells Doppler cells), else 0. Zero Doppler is the
    clutter notch's business, not a frame line."""
    if not doppler_res_hz or not rate_hz:
        return 0
    k = int(round(float(doppler_hz) / rate_hz))
    if k == 0 or abs(float(doppler_hz) - k * rate_hz) > tol_cells * float(doppler_res_hz):
        return 0
    return k


def migration_consistent(delays, times_s, doppler_hz, lo_hz, fs, tol_bins=1.0, min_bins=1.0):
    """Does this delay track move the way its own Doppler says it must?

    Bistatic Doppler IS the range rate (exact), so over the track's duration
    it predicts a delay change. True only when that prediction is at least
    `min_bins` (otherwise nothing can be proven either way) and the observed
    change -- a least-squares fit, so single-bin jitter does not decide it --
    has the same sign, lies within `tol_bins` of it, AND covers at least half
    of it. (Without the last condition a peak that held one bin for 1.2 s at
    -200 Hz, predicted +1.3 bins, passed on one jittered frame: +0.3 bins.)
    """
    t = np.asarray(times_s, dtype=float)
    d = np.asarray(delays, dtype=float)
    if lo_hz is None or len(t) < 2 or not np.all(np.isfinite(t)) or t[-1] <= t[0]:
        return False
    dur = t[-1] - t[0]
    pred = float(range_rate_for_doppler_m_s(doppler_hz, lo_hz)) * dur / delay_bin_m(fs)
    if abs(pred) < min_bins:
        return False
    obs = float(np.polyfit(t, d, 1)[0]) * dur
    return bool(np.sign(obs) == np.sign(pred) and abs(obs - pred) <= tol_bins
                and abs(obs) >= 0.5 * abs(pred))


@dataclasses.dataclass
class Chain:
    """One cell followed across consecutive frames."""
    frames: list                # frame indices
    times_s: list
    cells: list                 # (delay_samples, doppler_hz, snr_db) per frame
    lte_line: int = 0           # k: parked on the k x 100 Hz LTE frame line (not a target)
    parked: bool = False        # held its range bin while its Doppler implies >= 2 bins of motion

    def __len__(self):
        return len(self.cells)

    @property
    def peak_snr_db(self):
        return max(c[2] for c in self.cells)

    def describe(self, fs):
        d0, d1 = self.cells[0][0], self.cells[-1][0]
        f = np.median([c[1] for c in self.cells])
        line = (f"  [LTE frame line {self.lte_line * LTE_FRAME_RATE_HZ:+.0f} Hz, no range "
                "migration: frame structure]" if self.lte_line else
                "  [range does not follow its Doppler: fixed structure]" if self.parked else "")
        return (f"t={self.times_s[0]:.2f}-{self.times_s[-1]:.2f} s x{len(self)}: delay {d0}->{d1} "
                f"({d0 * delay_bin_m(fs):.0f}->{d1 * delay_bin_m(fs):.0f} m), "
                f"{f:+.0f} Hz, peak {self.peak_snr_db:.1f} dB{line}")

    def to_dict(self):
        return {"frames": list(self.frames), "times_s": [float(t) for t in self.times_s],
                "cells": [[int(d), float(f), float(s)] for d, f, s in self.cells],
                "lte_line": int(self.lte_line), "parked": bool(self.parked)}


def top_cells(caf_res, mask, n=5, floor="range", guard=(2, 1), guard_hz=10.0):
    """The n strongest eligible cells, (delay, doppler_hz, snr_db), strongest
    first. A (doppler, delay) guard window around each pick is excluded from
    the next, so one target's spread does not fill the list. The Doppler guard
    is at least `guard_hz` either side: at 800 ms frames (1.25 Hz cells) a
    fixed 2-cell guard let one simulated car take two of the five places, and
    the chain linker then reported it twice (2026-10-04)."""
    snr = snr_map_db(caf_res, mask, floor)
    m = np.where(np.isfinite(snr), snr, -np.inf)
    gi = max(int(guard[0]), int(np.ceil(guard_hz / caf_res.doppler_resolution_hz)))
    out = []
    for _ in range(n):
        k = int(np.argmax(m))
        i, j = np.unravel_index(k, m.shape)
        if not np.isfinite(m[i, j]):
            break
        out.append((int(caf_res.delay_samples[j]), float(caf_res.doppler_hz[i]), float(m[i, j])))
        m[max(0, i - gi):i + gi + 1, max(0, j - guard[1]):j + guard[1] + 1] = -np.inf
    return out


def link_chains(rows, times_s, *, fs, lo_hz=None, min_len=4, delay_tol=1,
                doppler_tol_hz=15.0, max_gap_factor=1.5, doppler_res_hz=None, max_miss=0):
    """Chains of >= min_len consecutive frames through per-frame top cells.

    A cell links to the strongest cell of the NEXT frame within doppler_tol_hz
    and within delay_tol bins of where its own Doppler says it should be
    (range rate -lambda*f_d over the frame interval; lo_hz=None: same bin).
    Frames further apart than max_gap_factor x the median spacing are not
    linked -- live recordings have gaps between their frames. Returns maximal
    chains, longest first.

    Why it discriminates: a car moves well under one 30 m bin per 100-200 ms
    frame at a steady Doppler; noise cells land independently. On 2026-09-30
    sky/plane bursts held 0 chains and road bursts at 7-10 dB cancellation 0,
    while the two road bursts at >= 11 dB held 5 with car kinematics.

    With `doppler_res_hz` (and lo_hz), a chain whose median Doppler sits on
    an LTE frame line (k x 100 Hz) and whose range does not migrate as that
    Doppler requires gets `lte_line = k`: still returned, so it can be shown,
    but it is frame structure, not a target (see split_lte_chains).

    `max_miss` > 0 lets a chain skip up to that many frames in which its
    target has no cell (never across a time gap); min_len then counts the
    frames it WAS seen in. On the 2026-10-07 road session a bus and a truck
    came out as 2 and 4 short pieces at max_miss=0: a vehicle's echo drops
    out of the top cells for a frame or two (see TRACK_DETECTOR).
    """
    n = len(rows)
    if n < min_len:
        return []
    t = np.asarray(times_s, dtype=float)
    spacing = np.median(np.diff(t)) if n > 1 else 0.0
    bin_m = delay_bin_m(fs)

    def links(i, j, cell):
        if any(t[k + 1] - t[k] > max_gap_factor * spacing for k in range(i, j)):
            return []
        expect = cell[0]
        if lo_hz:
            expect += float(range_rate_for_doppler_m_s(cell[1], lo_hz)) * (t[j] - t[i]) / bin_m
        return [c for c in rows[j] if abs(c[0] - expect) <= delay_tol + 0.5
                and abs(c[1] - cell[1]) <= doppler_tol_hz]

    chains = []
    for i0 in range(n - min_len + 1):
        for cell in rows[i0]:
            frames, cells, i = [i0], [cell], i0
            while i + 1 < n:
                nxt = []
                for j in range(i + 1, min(n, i + 2 + max_miss)):
                    nxt = links(i, j, cells[-1])
                    if nxt:
                        break
                if not nxt:
                    break
                cells.append(max(nxt, key=lambda c: c[2]))
                i = j
                frames.append(i)
            if len(cells) >= min_len:
                chains.append(Chain(frames, [float(t[f]) for f in frames], cells))
    chains.sort(key=lambda c: (-len(c), -c.peak_snr_db))
    kept, used = [], {}                     # frame index -> cells of kept chains
    for c in chains:
        # Drop tails and near-copies of longer chains: a chain that sits within
        # the linking tolerances of an already-kept chain on at least half its
        # frames is the same target (at 800 ms frames a car's peak straddling
        # two delay bins produced a 12-frame copy of its 15-frame chain).
        shared = sum(1 for f, cell in zip(c.frames, c.cells)
                     if any(abs(cell[0] - u[0]) <= delay_tol + 0.5
                            and abs(cell[1] - u[1]) <= doppler_tol_hz
                            for u in used.get(f, ())))
        if shared >= 0.5 * len(c):
            continue
        kept.append(c)
        for f, cell in zip(c.frames, c.cells):
            used.setdefault(f, []).append(cell)
    if lo_hz:
        for c in kept:
            f = float(np.median([x[1] for x in c.cells]))
            delays = [x[0] for x in c.cells]
            moves = migration_consistent(delays, c.times_s, f, lo_hz, fs)
            k = lte_frame_line(f, doppler_res_hz) if doppler_res_hz else 0
            if k and not moves:
                c.lte_line = k
            # Any Doppler: frame to frame the linker only asks for +/-1 bin of
            # the predicted step, so a long chain can hold one bin while its
            # own Doppler says it should have crossed several. At 800 ms frames
            # a simulator artefact did that for 13 s at +81 Hz (6 bins implied).
            pred = (float(range_rate_for_doppler_m_s(f, lo_hz))
                    * (c.times_s[-1] - c.times_s[0]) / delay_bin_m(fs))
            if abs(pred) >= 2.0 and not moves:
                # Parked = did NOT follow its Doppler: the wrong way, or under
                # half of it. Further than predicted, the right way, is a
                # target whose Doppler grew along the chain -- a car
                # accelerating out of a turn moved +4.8 bins against +3.4
                # predicted from its median Doppler (fork E, 2026-10-06) and
                # was set aside as "fixed structure" until 2026-10-07.
                t = np.asarray(c.times_s, dtype=float)
                obs = float(np.polyfit(t, np.asarray(delays, dtype=float), 1)[0]) * (t[-1] - t[0])
                if not (np.sign(obs) == np.sign(pred) and abs(obs) >= 0.5 * abs(pred)):
                    c.parked = True
    return kept


def split_lte_chains(chains):
    """(target-like chains, chains set aside as fixed structure: parked on an
    LTE frame line, or not migrating in range as their Doppler requires)."""
    return ([c for c in chains if not (c.lte_line or c.parked)],
            [c for c in chains if c.lte_line or c.parked])


# The multi-target track detector, FROZEN 2026-10-14. Chosen on the
# 2026-10-07 road session, where a webcam on the same clock gave every
# vehicle's pass: with these settings a bus and a truck each came out as one
# track, 75 % of the session's tracks coincided with a vehicle in view with
# the right Doppler sign (27 % by chance), and the empty-sky control and the
# drone flights of the same day gave none outside the LTE lines. Because they
# were chosen on that session, the next camera session is the real test --
# change them only with new ground-truthed data, and say so.
TRACK_DETECTOR = {
    "min_doppler_hz": 55.0,    # 10 Hz clear of the 45 Hz short-range notch: the notch-edge
                               # cells held most false chains on 2026-10-07
    "min_delay_bins": 2,       # bin 1 (30 m) is the residual direct-path skirt
    "min_snr_db": 12.0,
    "min_hits": 5,             # frames a track must be SEEN in
    "max_miss": 2,             # frames it may vanish for in between
    "delay_tol": 1,
    "doppler_tol_hz": 20.0,
}


def track_cells(cells, *, min_doppler_hz, min_delay_bins, min_snr_db, **_):
    """The (delay, doppler_hz, snr_db) cells the track detector may use."""
    return [c for c in cells if abs(c[1]) >= min_doppler_hz and c[0] >= min_delay_bins
            and c[2] >= min_snr_db]


def detect_tracks(rows, times_s, *, fs, lo_hz, doppler_res_hz=None, settings=None):
    """Target-like tracks through per-frame top cells (TRACK_DETECTOR settings):
    link_chains with frame-skipping, minus chains parked on an LTE line or not
    following their own Doppler. Longest first. analyze and the Live tab both
    call this, so a replay and a live run report the same tracks."""
    s = dict(TRACK_DETECTOR, **(settings or {}))
    kept = [track_cells(r, **s) for r in rows]
    chains = link_chains(kept, times_s, fs=fs, lo_hz=lo_hz, min_len=s["min_hits"],
                         delay_tol=s["delay_tol"], doppler_tol_hz=s["doppler_tol_hz"],
                         doppler_res_hz=doppler_res_hz, max_miss=s["max_miss"])
    return split_lte_chains(chains)[0]


class ChainTracker:
    """The track detector, frame by frame: keeps the last `window_s` seconds of
    top cells and reports the tracks still alive at the newest frame (seen in
    it or within max_miss frames before it). Unlike TrackBeforeDetect, which
    follows ONE peak per frame and lost every vehicle on 2026-10-07 to the
    background structure it kept hopping to, this follows every cell that
    persists with its own kinematics."""

    def __init__(self, lo_hz, fs, doppler_res_hz=None, window_s=15.0, settings=None):
        self.lo_hz, self.fs = lo_hz, fs
        self.doppler_res_hz = doppler_res_hz
        self.window_s = window_s
        self.settings = dict(TRACK_DETECTOR, **(settings or {}))
        self._t = deque()
        self._rows = deque()

    def reset(self):
        self._t.clear()
        self._rows.clear()

    def update(self, t, cells, doppler_res_hz=None):
        """Add one frame's top cells; return the tracks alive at this frame."""
        if doppler_res_hz:
            self.doppler_res_hz = doppler_res_hz
        self._t.append(float(t))
        self._rows.append(track_cells(cells, **self.settings))
        while self._t and self._t[0] < t - self.window_s:
            self._t.popleft()
            self._rows.popleft()
        if not any(self._rows):
            return []
        tracks = detect_tracks(list(self._rows), list(self._t), fs=self.fs, lo_hz=self.lo_hz,
                               doppler_res_hz=self.doppler_res_hz, settings=self.settings)
        newest = len(self._rows) - 1
        return [c for c in tracks if c.frames[-1] >= newest - self.settings["max_miss"]]


# =============================================================================
# Bistatic geometry helpers -- what this rig can actually resolve
# =============================================================================


def delay_bin_m(fs):
    """Excess bistatic path length represented by one delay bin, metres."""
    return C_M_S / float(fs)


def bistatic_excess_path_m(target_range_m, theta_deg):
    """Excess bistatic path for a target at `target_range_m` from the receiver.

    `theta_deg` is the angle AT THE TARGET between the direction to the
    illuminator and the direction to the receiver: 0 deg means the target sits
    on the line from the illuminator to the receiver (forward scatter), 180 deg
    means the receiver is between the illuminator and the target (backscatter).

    For a distant illuminator the transmitter-receiver baseline cancels and the
    excess path is R * (1 - cos(theta)), from 0 at forward scatter to 2R at
    backscatter. This matters a lot at short range: it is the one free lever on
    where a target lands in delay. The same car at 100 m sits in delay bin 1 at
    theta=60 deg but bin 6 at theta=180 deg -- and on this rig's measured
    ambiguity skirt that is the difference between +52.8 dB and +35.4 dB of
    structure to cancel through.

    Both antennas being on one tripod is what makes this clean: the
    transmitter-receiver baseline is shared, so the geometry depends only on
    where the target is relative to the illuminator direction, not on any
    separation between the two antennas.
    """
    r = np.asarray(target_range_m, dtype=float)
    return r * (1.0 - np.cos(np.radians(np.asarray(theta_deg, dtype=float))))


def best_target_placement(target_range_m, fs=10e6):
    """Delay bin a short-range target lands in, across placement angles.

    Returns [(theta_deg, excess_m, delay_bin), ...]. Use it to choose where to
    drive the car: further out in delay is further down the illuminator's
    ambiguity skirt, which is the thing that has to be cancelled through.
    """
    out = []
    for theta in (30.0, 60.0, 90.0, 135.0, 180.0):
        ex = float(bistatic_excess_path_m(target_range_m, theta))
        out.append((theta, ex, int(ex / delay_bin_m(fs))))
    return out


def doppler_for_speed_hz(v_m_s, lo_hz):
    """Maximum bistatic Doppler for a target closing at `v_m_s`, Hz.

    The 2*v/lambda monostatic bound. True bistatic Doppler is this scaled by
    cos(beta/2)*cos(delta) for the actual geometry, so read it as a ceiling,
    not a prediction.
    """
    return 2.0 * np.asarray(v_m_s, dtype=float) * float(lo_hz) / C_M_S


def speed_for_doppler_m_s(f_d_hz, lo_hz):
    """Inverse of doppler_for_speed_hz: the slowest target that could produce it."""
    return np.asarray(f_d_hz, dtype=float) * C_M_S / (2.0 * float(lo_hz))


#: Mask settings for SHORT-RANGE targets (cars, and later drones) rather than
#: aircraft. This is not a tuning preference, it is geometry:
#:
#: At 10 MSPS one delay bin is 30 m of excess bistatic path, so a car a few
#: hundred metres away sits in the first one or two delay bins -- inside the
#: `zero_delay_bins=3` direct-path band the aircraft defaults throw away. Cars
#: are not range-resolved by this rig at all; they are resolved in DOPPLER,
#: where they are comfortably clear of the clutter notch (30 km/h is ~102 Hz
#: at 1827.959 MHz, against a +/-25 Hz notch).
#:
#: So the short-range preset trades range exclusion for Doppler exclusion:
#: keep only the single true direct-path bin, and widen the zero-Doppler notch
#: to kill more static clutter, since anything slower than ~12 km/h is not the
#: target class anyway. Detection then rests entirely on the Doppler axis --
#: which means the CIT must be long enough to resolve it (see
#: min_cit_for_speed_s) and the zero-Doppler notch is now load-bearing.
SHORT_RANGE_MASK_KWARGS = {
    "zero_delay_bins": 1,
    "zero_doppler_hz": 45.0,
}


def eca_b_max_batches(frame_len, fs, min_doppler_hz, cycles=2.0):
    """Most ECA-B batches that leave a target at `min_doppler_hz` intact.

    ECA-B fits its clutter model separately per batch, so anything whose
    phase barely turns within one batch looks like clutter to it. A batch of
    length T_b therefore does two things to an echo at f_d when f_d*T_b is
    small: it CANCELS part of it, and the batch-boundary discontinuities leave
    an IMAGE at f_d - k/T_b. Found 2026-09-28 on the simulated car: with the
    Live tab's old defaults (500 k samples, 8 batches -> 6.25 ms, 160 Hz batch
    rate) a +55 Hz echo lost 9 dB and its -101 Hz image took the frame peak --
    a closing car displayed as a receding one. Aircraft Doppler is far above
    the batch rate, which is why it never showed before.

    Requiring `cycles` full Doppler cycles per batch at the slowest target
    Doppler keeps both effects negligible. It costs little: on the 2026-09-19
    capture 8 batches bought only 0.1-0.35 dB more cancellation than 1-2.
    """
    t_frame = float(frame_len) / float(fs)
    return max(1, int(t_frame * float(min_doppler_hz) / float(cycles)))

#: Search window for the same short-range target class. Searching the aircraft
#: window for a car is not merely wasteful, it actively costs detections: every
#: extra eligible bin is another chance for noise to out-peak the target at the
#: same threshold. The aircraft defaults (300 delay bins, +/-2000 Hz) span 9 km
#: and +/-590 km/h; a car at 300 m is in delay bin 10 and 90 km/h is 305 Hz.
#: Narrowing to 32 bins (~1 km) and +/-400 Hz (~+/-118 km/h) cuts the search
#: from ~120,000 bins to ~2,560 -- about 47x fewer chances for a false alarm --
#: and has the second benefit of staying entirely below LTE's 1 kHz subframe
#: harmonic, so the notch that eats a chunk of the aircraft Doppler axis never
#: applies here at all.
SHORT_RANGE_SEARCH = {
    "max_delay_samples": 32,
    "max_doppler_hz": 400.0,
}


@dataclasses.dataclass
class SkirtVerdict:
    go: bool
    headline: str
    detail: str
    worst_bin: int
    margin_db: float


def short_range_feasibility(prof, cancellation_db, *, fs=10e6, first_bin=1,
                            last_bin=None, required_margin_db=0.0):
    """Can this rig see a SHORT-RANGE target, given the illuminator's skirt?

    Section 3 established that cancellation depth tracks inter-channel
    coherence. This turns that into a go/no-go for the short-range geometry
    specifically, because short range is where it bites hardest:

    The direct path's ambiguity skirt decays slowly in delay. At long range an
    aircraft sits far out where the skirt has fallen to the noise floor, so a
    few dB of cancellation is enough. A car sits INSIDE the skirt -- at 300 m
    it is delay bin 10, where the reference channel's own self-ambiguity is
    still tens of dB above the profile floor. Masking cannot help (masking the
    skirt means masking the whole search window), so the echo is only visible
    if cancellation pushes the skirt below it.

    So the question is not "is coherence good" in the abstract, it is: does the
    measured cancellation exceed the skirt level at the delay bin the target
    will occupy? Returns the worst (largest) shortfall across the window, since
    the near bins are the hardest and a car will cross them.

    `prof` is self_ambiguity_profile()'s per-bin level in dB above its floor;
    compute it over a WIDE delay span, not the narrow short-range search, or
    the robust floor is estimated from skirt alone and reads far too low.
    """
    prof = np.asarray(prof, dtype=float)
    last = len(prof) - 1 if last_bin is None else int(last_bin)
    first = max(0, int(first_bin))
    if first > last:
        raise ValueError(f"empty bin range: first_bin={first} > last_bin={last}")
    window = prof[first:last + 1]
    shortfall = window - float(cancellation_db)
    k = int(np.argmax(shortfall))
    worst_bin = first + k
    margin = float(-shortfall[k])            # positive = cancellation wins
    clear = np.flatnonzero(shortfall < -required_margin_db)
    go = bool(len(clear) > 0)
    if go:
        first_clear = first + int(clear[0])
        headline = (f"short-range GO from delay bin {first_clear} "
                    f"({first_clear * delay_bin_m(fs):.0f} m) outward")
        detail = (f"{len(clear)} of {len(window)} bins clear the skirt at "
                  f"{cancellation_db:.1f} dB cancellation; bins below "
                  f"{first_clear} are still skirt-dominated")
    else:
        headline = "short-range NO-GO: the illuminator skirt covers the whole window"
        detail = (f"worst bin {worst_bin} ({worst_bin * delay_bin_m(fs):.0f} m) needs "
                  f"{window[k]:.1f} dB but cancellation is {cancellation_db:.1f} dB "
                  f"-- short by {-margin:.1f} dB. This is the reference-antenna "
                  f"coherence limit, not a threshold to lower.")
    return SkirtVerdict(go, headline, detail, worst_bin, margin)


@dataclasses.dataclass
class MeasuredSkirt:
    """The illuminator's residual skirt measured IN the cancelled surveillance."""
    loss_db: np.ndarray        # per delay bin: floor above the decorrelated floor, dB
    clear_from: int | None     # first bin from which every bin loses <= clear_db
    clear_db: float
    fs: float
    n_frames: int

    @property
    def go(self):
        return self.clear_from is not None

    def headline(self):
        if self.go:
            return (f"GO from delay bin {self.clear_from} "
                    f"({self.clear_from * delay_bin_m(self.fs):.0f} m) outward")
        return ("NO-GO: the residual skirt costs more than "
                f"{self.clear_db:.0f} dB of sensitivity out to the edge of the window")

    def table(self, bins=(1, 2, 3, 5, 8, 12, 16, 20, 25, 31)):
        return "  ".join(f"{b}:{self.loss_db[b]:.1f}" for b in bins if b < len(self.loss_db))


# Decorrelating shifts for the noise reference: NOT multiples of LTE's 0.5 ms
# slot, 5 ms sync period, 10 ms frame or 66.7 us symbol, so no periodic
# structure re-aligns. Three, averaged: one alone leaves the reference noisy.
SKIRT_DECORRELATE_S = (12.345e-3, 23.456e-3, 34.567e-3)
SKIRT_MIN_FRAMES = 5        # below this the per-bin statistic wanders ~+/-3 dB


def skirt_loss_db(ref, surv_clean, fs, *, max_delay_samples=32, max_doppler_hz=400.0,
                  notch_hz=45.0):
    """One frame's per-delay-bin sensitivity loss to the residual skirt, dB.

    The CAF of (ref, cancelled surveillance): per delay column, the median
    level over Doppler outside the notch -- the floor a target competes with
    under the per-range (CFAR) floor -- against the same with the surveillance
    circularly shifted by SKIRT_DECORRELATE_S (averaged), which destroys every
    coherent component and keeps the power and spectrum. Combine frames with
    measured_skirt(); one frame alone wanders by up to ~3 dB per bin (noise-
    only test, 1 M samples).
    """
    surv_clean = np.asarray(surv_clean)
    n = len(surv_clean)
    shifts = [int(round(s * fs)) % n for s in SKIRT_DECORRELATE_S]
    guard = max(int(1e-3 * fs), 4 * max_delay_samples)     # a circular shift must stay far from 0
    if any(min(sh, n - sh) < guard for sh in shifts):
        raise ValueError("frame too short for the decorrelating shifts")
    a = caf(ref, surv_clean, fs, max_delay_samples, max_doppler_hz)
    keep = np.abs(a.doppler_hz) > notch_hz
    la = np.median(a.magnitude[keep, :] ** 2, axis=0)
    lb = np.mean([np.median(caf(ref, np.roll(surv_clean, sh), fs, max_delay_samples,
                                    max_doppler_hz).magnitude[keep, :] ** 2, axis=0)
                  for sh in shifts], axis=0)
    return 10 * np.log10(la / np.maximum(lb, 1e-30))


def measured_skirt(frame_losses, fs, *, first_bin=1, clear_db=3.0):
    """How many dB of sensitivity the illuminator's leftover skirt costs a
    target in each delay bin -- measured, not predicted.

    short_range_feasibility() predicts from the REFERENCE's self-ambiguity
    minus the achieved cancellation. That assumes the surveillance carries the
    reference's full skirt. On 2026-09-30 it was wrong both ways: for a
    shielded surveillance antenna (18 dB below the reference) it read "short
    by 42-45 dB" where the measured loss is 7-24 dB; with both antennas at the
    tower it read "GO from 510 m" where the skirt still costs 8-12 dB there.

    frame_losses: skirt_loss_db() of several frames (median-combined). Clear
    = every bin from clear_from to the window edge loses <= clear_db; a
    noise-only surveillance stays within ~1.6 dB with >= SKIRT_MIN_FRAMES.
    """
    L = np.atleast_2d(np.asarray(frame_losses, dtype=float))
    loss = np.median(L, axis=0)
    bad = np.flatnonzero(loss[first_bin:] > clear_db)
    if len(bad) == 0:
        clear_from = first_bin
    elif bad[-1] + first_bin + 1 < len(loss):
        clear_from = int(bad[-1] + first_bin + 1)
    else:
        clear_from = None
    return MeasuredSkirt(loss, clear_from, clear_db, fs, L.shape[0])


def min_cit_for_speed_s(v_m_s, lo_hz, bins=3.0):
    """Coherent integration time needed to put `v_m_s` `bins` clear of DC.

    Doppler resolution is 1/CIT, so separating a slow target from the clutter
    notch is an integration-time question before it is a threshold question.
    """
    fd = float(doppler_for_speed_hz(v_m_s, lo_hz))
    if fd <= 0:
        return float("inf")
    return float(bins) / fd


def short_range_report(fs, lo_hz, speeds_kmh=(10, 20, 30, 50, 90)):
    """Plain-language check that this rig can see the target class you want.

    Prints what one delay bin means, what each speed looks like in Doppler,
    and whether the short-range mask preset would pass it.
    """
    lines = [f"bistatic geometry at fs={fs/1e6:.3f} MSPS, LO={lo_hz/1e6:.3f} MHz",
             f"  one delay bin      = {delay_bin_m(fs):.0f} m of excess path",
             f"  zero-Doppler notch = +/-{SHORT_RANGE_MASK_KWARGS['zero_doppler_hz']:.0f} Hz "
             f"(passes > {speed_for_doppler_m_s(SHORT_RANGE_MASK_KWARGS['zero_doppler_hz'], lo_hz)*3.6:.1f} km/h)",
             f"  direct-path mask   = {SHORT_RANGE_MASK_KWARGS['zero_delay_bins']} bin "
             f"({SHORT_RANGE_MASK_KWARGS['zero_delay_bins']*delay_bin_m(fs):.0f} m)"]
    notch = SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"]
    for kmh in speeds_kmh:
        fd = doppler_for_speed_hz(kmh / 3.6, lo_hz)
        ok = "passes notch" if fd > notch else "INSIDE NOTCH -- invisible"
        lines.append(f"  {kmh:3d} km/h -> {fd:6.1f} Hz max Doppler, CIT >= "
                     f"{min_cit_for_speed_s(kmh/3.6, lo_hz)*1e3:5.1f} ms   {ok}")
    lines.append("  where to put the target (excess path = R*(1-cos theta), "
                 "theta measured at the target")
    lines.append("  between the illuminator direction and the receiver):")
    for R in (50, 100, 200):
        cells = "  ".join(f"{int(t):3d}deg:bin{b:<3d}"
                          for t, _ex, b in best_target_placement(R, fs=fs))
        lines.append(f"    R={R:3d} m   {cells}")
    lines.append("  Further out in delay is further DOWN the illuminator's ambiguity")
    lines.append("  skirt, so drive the target AWAY from the illuminator direction:")
    lines.append("  backscatter doubles excess path for the same physical range.")
    return "\n".join(lines)


# =============================================================================
# Session-level views -- max-hold and detection history
# =============================================================================
#
# Both exist because a single frame cannot distinguish a target from an
# artifact, and the 2026-09-19 session had no way to look at a whole capture
# at once. They are deliberately plain accumulators holding no plotting code:
# pcr_dsp stays numpy/scipy only, and bring_up.py renders them.


class MaxHold:
    """Element-wise maximum of every CAF surface pushed through it.

    Transient noise averages to a flat floor under a maximum while anything
    persistent -- the direct-path ridge, the zero-Doppler clutter line, the
    illuminator's own self-ambiguity bins -- accumulates and stands out. It is
    the picture-shaped counterpart of self_ambiguity_profile(): that function
    scores structure per delay bin, this shows where the structure actually
    sits on the delay/Doppler plane, including which of it the masks remove.

    Surfaces must share a shape; mixing CAF geometries is a bug, not something
    to silently reconcile by cropping.
    """

    def __init__(self):
        self.magnitude = None
        self.doppler_hz = None
        self.delay_samples = None
        self.n_frames = 0
        self.fs = None
        self.cit_s = None

    def push(self, caf_res):
        mag = np.asarray(caf_res.magnitude, dtype=float)
        if self.magnitude is None:
            self.magnitude = mag.copy()
            self.doppler_hz = np.asarray(caf_res.doppler_hz, dtype=float).copy()
            self.delay_samples = np.asarray(caf_res.delay_samples).copy()
            self.fs = caf_res.fs
            self.cit_s = caf_res.cit_s
        else:
            if mag.shape != self.magnitude.shape:
                raise ValueError(
                    f"max-hold shape mismatch: got {mag.shape}, holding {self.magnitude.shape} "
                    "-- every frame must use the same CAF geometry"
                )
            np.maximum(self.magnitude, mag, out=self.magnitude)
        self.n_frames += 1
        return self

    def db(self, floor_percentile=50.0):
        """Max-held surface in dB relative to its own percentile floor."""
        if self.magnitude is None:
            raise ValueError("max-hold is empty -- push at least one CAF surface first")
        db = 20 * np.log10(self.magnitude + 1e-12)
        return db - float(np.percentile(db, floor_percentile))

    def range_m(self):
        return self.delay_samples * C_M_S / self.fs

    def summary(self):
        if self.magnitude is None:
            return "max-hold: empty"
        db = self.db()
        i, j = np.unravel_index(int(np.argmax(db)), db.shape)
        return (f"max-hold over {self.n_frames} frame(s): peak {db[i, j]:.1f} dB at "
                f"delay {int(self.delay_samples[j])} samples "
                f"({self.delay_samples[j] * C_M_S / self.fs:.0f} m), "
                f"Doppler {self.doppler_hz[i]:+.0f} Hz")


class DetectionHistory:
    """Every frame's peak detection against wall-clock, kept for plotting.

    The single most useful passive-radar display is not any one frame -- it is
    the scatter of per-frame detections over time, where a real target draws a
    smooth continuous curve out of a field of uncorrelated false alarms and a
    fixed artifact draws a dead-flat horizontal line. TrackBeforeDetect already
    applies that test numerically over a short window; this keeps the raw
    series so the whole capture can be looked at, including the frames that
    were rejected.

    Frames with no detection are recorded as gaps (push None) rather than
    dropped, so the time axis stays honest about how often nothing was found.
    """

    def __init__(self):
        self.t_s = []
        self.delay_samples = []
        self.doppler_hz = []
        self.snr_db = []
        self.range_m = []
        self.velocity_m_s = []
        self.n_frames = 0
        self.n_empty = 0

    def push(self, t_s, detection):
        self.n_frames += 1
        if detection is None:
            self.n_empty += 1
            return self
        self.t_s.append(float(t_s))
        self.delay_samples.append(int(detection.delay_samples))
        self.doppler_hz.append(float(detection.doppler_hz))
        self.snr_db.append(float(detection.snr_db))
        self.range_m.append(float(detection.range_m))
        self.velocity_m_s.append(float(detection.velocity_m_s))
        return self

    def arrays(self):
        """Parallel numpy arrays, the shape every plot and export wants."""
        return {
            "t_s": np.asarray(self.t_s, dtype=float),
            "delay_samples": np.asarray(self.delay_samples, dtype=int),
            "doppler_hz": np.asarray(self.doppler_hz, dtype=float),
            "snr_db": np.asarray(self.snr_db, dtype=float),
            "range_m": np.asarray(self.range_m, dtype=float),
            "velocity_m_s": np.asarray(self.velocity_m_s, dtype=float),
        }

    def to_dict(self):
        a = self.arrays()
        return {
            "n_frames": self.n_frames,
            "n_detections": len(self.t_s),
            "n_empty_frames": self.n_empty,
            **{k: v.tolist() for k, v in a.items()},
        }

    def persistent_delay_bins(self, min_fraction=0.25):
        """Delay bins that hold the peak in at least `min_fraction` of frames.

        A bin that keeps winning is the signature of a fixed artifact, not a
        target -- it is what a flat horizontal line on the delay-over-time
        plot looks like in numbers. Returns [(delay_samples, fraction), ...]
        worst first, so an unattributed recurring bin can be named rather
        than rediscovered by eye every session.
        """
        if not self.delay_samples:
            return []
        bins, counts = np.unique(np.asarray(self.delay_samples), return_counts=True)
        frac = counts / float(self.n_frames)
        keep = frac >= min_fraction
        order = np.argsort(-frac[keep])
        return [(int(b), float(f)) for b, f in
                zip(bins[keep][order], frac[keep][order])]

    def summary(self):
        if not self.t_s:
            return f"no detections in {self.n_frames} frame(s)"
        a = self.arrays()
        out = (f"{len(self.t_s)} detection(s) in {self.n_frames} frame(s) "
               f"({self.n_empty} empty); delay {a['delay_samples'].min()}-"
               f"{a['delay_samples'].max()} samples, Doppler "
               f"{a['doppler_hz'].min():+.0f}..{a['doppler_hz'].max():+.0f} Hz")
        stuck = self.persistent_delay_bins()
        if stuck:
            worst = ", ".join(f"{b} ({f*100:.0f}%)" for b, f in stuck[:3])
            out += f"; peak stuck at delay {worst} -- suspect fixed structure"
        return out


@dataclasses.dataclass
class TrackVerdict:
    confirmed: bool
    reason: str
    n_hits: int
    n_frames: int
    delay_span: float
    doppler_span: float


class TrackBeforeDetect:
    """Multi-frame trajectory test -- field report section 4 recommendation 8.

    Single-frame peak search cannot separate a target from clutter, because
    every artifact chased on 2026-09-19 shared one property: it sat at a fixed
    delay/Doppler, frame after frame. This confirms a detection only when the
    peak both PERSISTS and MOVES SMOOTHLY:

      persistence -- at least `min_hits` of the last `n_frames` frames had a
          peak above `snr_threshold_db`;
      smoothness  -- consecutive peaks never jump more than `max_delay_step` /
          `max_doppler_step`, which rejects a detector hopping between
          unrelated bins;
      motion      -- the track spans more than `min_delay_span` samples or
          `min_doppler_span` Hz across the window. A peak parked in one bin is
          the illuminator's structure or static multipath, not a target.

    This does not fix the coherence ceiling in section 3 -- it is the correct
    discriminant regardless of it, and it is what stops the demo view calling
    "TARGET" on an LTE sync peak in front of an audience.
    """

    def __init__(self, n_frames=6, min_hits=4, snr_threshold_db=10.0,
                 max_delay_step=24, max_doppler_step=500.0,
                 min_delay_span=2.0, min_doppler_span=40.0,
                 kinematic_drift_bins=4.0, long_frames=60):
        self.n_frames = int(n_frames)
        self.min_hits = int(min_hits)
        self.snr_threshold_db = float(snr_threshold_db)
        self.max_delay_step = float(max_delay_step)
        self.max_doppler_step = float(max_doppler_step)
        self.min_delay_span = float(min_delay_span)
        self.min_doppler_span = float(min_doppler_span)
        self.kinematic_drift_bins = float(kinematic_drift_bins)
        self.min_moving_doppler_hz = 20.0
        self.doppler_res_hz = None        # set by scale_to(): enables the LTE-line test
        self.lo_hz = None
        self.fs = None
        self.history = deque(maxlen=self.n_frames)
        self.long = deque(maxlen=int(long_frames))

    def set_kinematics(self, lo_hz, fs):
        """Enable the kinematic-consistency test (needs frame times in update).

        The motion test below was written for aircraft, which cross delay bins
        every frame. A car does not: at 30 m per bin, 32 km/h moves ~36 m in
        six live frames, so a real car's peak sits in one bin at a steady
        Doppler and used to be rejected as "stationary" -- the simulated car
        of 2026-09-28 never lit TARGET once. What separates a slow target from
        fixed structure is physics: bistatic Doppler IS the range rate, so a
        peak held in one range bin for long enough that its own Doppler
        implies several bins of motion cannot be a real reflector.
        """
        self.lo_hz, self.fs = float(lo_hz), float(fs)
        return self

    def scale_to(self, caf_res, doppler_fraction=0.15, delay_fraction=0.10):
        """Set the smoothness limits from the actual search geometry.

        An absolute "no more than N Hz between frames" cannot be right for
        every configuration: the same 150 Hz that is generously loose on a
        +/-300 Hz search is tight enough on a +/-2000 Hz search to reject a
        genuinely accelerating target, which is how a correctly-tracked
        synthetic target (delay 45->65, Doppler 302->855 Hz) came back as
        "jumps between unrelated bins".

        Expressed as a fraction of the searched span, the test keeps its
        meaning -- "this moved a sensible amount, not across the whole
        display" -- at any setting, while still rejecting the +/-4000 Hz
        edge flip-flop, which traverses the entire span every frame.
        """
        span_hz = float(caf_res.doppler_hz[-1] - caf_res.doppler_hz[0])
        span_delay = float(len(caf_res.delay_samples))
        self.max_doppler_step = max(doppler_fraction * span_hz,
                                    4.0 * caf_res.doppler_resolution_hz)
        self.max_delay_step = max(delay_fraction * span_delay, 4.0)
        self.min_moving_doppler_hz = 2.0 * caf_res.doppler_resolution_hz
        self.doppler_res_hz = float(caf_res.doppler_resolution_hz)
        return self

    def reset(self):
        self.history.clear()
        self.long.clear()

    def _held_for_s(self, t, last, f_ref):
        """How long the peak has sat within one bin of `last`, looking back
        over the long history. Misses do not break the run; a hit elsewhere
        does."""
        t_first = t
        for tt, d in reversed(self.long):
            if tt is None or d is None or d.snr_db < self.snr_threshold_db:
                continue
            if (abs(d.delay_samples - last.delay_samples) > 1
                    or abs(d.doppler_hz - f_ref) > self.min_doppler_span):
                break
            t_first = tt
        return t - t_first

    def update(self, detection, t=None):
        """Feed one frame's peak (or None if there wasn't one) and re-evaluate.

        `t` (seconds, any consistent clock) enables the kinematic test once
        set_kinematics() has been called; without it the behaviour is the
        original persistence + smoothness + motion test.
        """
        self.history.append(detection)
        self.long.append((t, detection))
        hits = [d for d in self.history if d is not None and d.snr_db >= self.snr_threshold_db]
        n_frames = len(self.history)

        if len(hits) < self.min_hits:
            return TrackVerdict(False, f"only {len(hits)}/{n_frames} frames above "
                                       f"{self.snr_threshold_db:.0f} dB",
                                len(hits), n_frames, 0.0, 0.0)

        delays = np.array([d.delay_samples for d in hits], dtype=float)
        dopps = np.array([d.doppler_hz for d in hits], dtype=float)
        delay_span = float(delays.max() - delays.min())
        doppler_span = float(dopps.max() - dopps.min())

        # Every hit on one LTE frame line (k x 100 Hz): only a range track that
        # migrates as that Doppler requires is a target; parked or hopping
        # between delays at a constant line Doppler is the frame structure.
        lines = {lte_frame_line(f, self.doppler_res_hz) for f in dopps}
        if len(lines) == 1 and 0 not in lines:
            k = lines.pop()
            recent = list(self.long)[-len(self.history):]
            times = [tt for tt, d in recent
                     if d is not None and d.snr_db >= self.snr_threshold_db]
            moves = (self.lo_hz is not None and len(times) == len(hits)
                     and all(tt is not None for tt in times)
                     and migration_consistent(delays, times, float(np.mean(dopps)),
                                              self.lo_hz, self.fs))
            if not moves:
                return TrackVerdict(False, f"on the LTE 10 ms frame line ({k * LTE_FRAME_RATE_HZ:+.0f} Hz) "
                                           "without the range migration its Doppler implies -- "
                                           "illuminator frame structure, not a target",
                                    len(hits), n_frames, delay_span, doppler_span)

        d_step = np.abs(np.diff(delays)).max() if len(delays) > 1 else 0.0
        f_step = np.abs(np.diff(dopps)).max() if len(dopps) > 1 else 0.0
        if d_step > self.max_delay_step or f_step > self.max_doppler_step:
            return TrackVerdict(False, f"peak jumps between unrelated bins "
                                       f"({d_step:.0f} samples, {f_step:.0f} Hz between frames)",
                                len(hits), n_frames, delay_span, doppler_span)

        if delay_span < self.min_delay_span and doppler_span < self.min_doppler_span:
            f_ref = float(np.mean(dopps))
            steady = (abs(f_ref) >= self.min_moving_doppler_hz
                      and bool(np.all(np.sign(dopps) == np.sign(f_ref))))
            if self.lo_hz is not None and t is not None and steady:
                held = self._held_for_s(t, hits[-1], f_ref)
                drift = (abs(float(range_rate_for_doppler_m_s(f_ref, self.lo_hz))) * held
                         / delay_bin_m(self.fs))
                kmh = f_ref * C_M_S / self.lo_hz * 3.6
                if drift < self.kinematic_drift_bins:
                    return TrackVerdict(True, f"steady {f_ref:+.0f} Hz ({kmh:+.0f} km/h closing) "
                                              f"for {held:.1f} s -- a target too slow to cross "
                                              f"range bins yet ({drift:.1f} bins implied)",
                                        len(hits), n_frames, delay_span, doppler_span)
                return TrackVerdict(False, f"held one range bin for {held:.1f} s at {f_ref:+.0f} Hz, "
                                           f"which implies {drift:.1f} bins of motion -- "
                                           "kinematically impossible, fixed structure",
                                    len(hits), n_frames, delay_span, doppler_span)
            return TrackVerdict(False, f"peak is stationary ({delay_span:.0f} samples, "
                                       f"{doppler_span:.0f} Hz of movement) -- illuminator "
                                       "structure or static clutter, not a target",
                                len(hits), n_frames, delay_span, doppler_span)

        return TrackVerdict(True, f"{len(hits)}/{n_frames} frames, moving smoothly "
                                  f"({delay_span:.0f} samples, {doppler_span:.0f} Hz)",
                            len(hits), n_frames, delay_span, doppler_span)


# =============================================================================
# Kalman tracker in bistatic range / range-rate
# =============================================================================
#
# Why a Kalman filter suits THIS rig specifically: range is coarse (30 m delay
# bins at 10 MSPS -- a car moves one bin every ~3.6 s at 30 km/h) but Doppler is
# fine (~10 Hz per bin at 100 ms CIT, ~0.6 m/s of range rate). Bistatic Doppler
# is an exact measurement of the bistatic RANGE RATE, with no geometry
# assumption at all:
#
#     dR/dt = -lambda * f_d        (R = excess bistatic path, lambda = c / LO)
#
# so a constant-velocity filter on [R, dR/dt] integrates the fine Doppler into
# the coarse range, and the range estimate ends up far better than one bin.
# Sign: a positive Doppler is an approaching target, i.e. excess path SHRINKING.
#
# What it is NOT: a detector. TrackBeforeDetect still owns the "TARGET" call.
# Gating keeps unrelated noise peaks out of a track, and a track is only
# `confirmed` after `confirm_hits` gated measurements, but a filter fed
# nothing but noise will still happily draw a tentative track through it.
# =============================================================================

def range_rate_for_doppler_m_s(f_d_hz, lo_hz):
    """Bistatic range rate implied by a bistatic Doppler shift, m/s. Exact."""
    return -np.asarray(f_d_hz, dtype=float) * C_M_S / float(lo_hz)


def doppler_for_range_rate_hz(rdot_m_s, lo_hz):
    """Inverse of range_rate_for_doppler_m_s."""
    return -np.asarray(rdot_m_s, dtype=float) * float(lo_hz) / C_M_S


#: 99 % point of chi-square with 2 degrees of freedom: the measurement gate.
KALMAN_GATE_CHI2_2DOF = 9.21


@dataclasses.dataclass
class KalmanState:
    t: float                   # frame time, seconds (any consistent clock)
    status: str                # "none" | "tentative" | "confirmed" | "coasting"
    range_m: float = float("nan")
    range_rate_m_s: float = float("nan")
    doppler_hz: float = float("nan")
    sigma_range_m: float = float("nan")
    sigma_doppler_hz: float = float("nan")
    hits: int = 0
    misses: int = 0
    associated: bool = False   # this frame's measurement went into the filter
    gated_out: bool = False    # a measurement existed above threshold but failed the gate
    nis: float = float("nan")  # normalised innovation squared of the associated measurement
    track_id: int = 0

    @property
    def confirmed(self):
        return self.status in ("confirmed", "coasting")

    def to_dict(self):
        d = dataclasses.asdict(self)
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                for k, v in d.items()}

    def describe(self):
        if self.status == "none":
            return "no track"
        return (f"track #{self.track_id} {self.status}: R {self.range_m:.0f} "
                f"+/- {self.sigma_range_m:.0f} m, {self.doppler_hz:+.1f} Hz "
                f"(dR/dt {self.range_rate_m_s * 3.6:+.1f} km/h), "
                f"{self.hits} hits / {self.misses} misses")


class RangeDopplerKalman:
    """Single-target constant-velocity Kalman filter on [R, dR/dt].

    Measurements are one frame's peak `Detection`: z = [range_m, doppler_hz],
    H = [[1, 0], [0, -1/lambda]]. Feed every frame, with None or a
    below-threshold peak counting as a miss -- the frame times drive the
    prediction, so dropping frames (a slow GUI) must not drop updates.

    Track life: the first above-threshold peak starts a TENTATIVE track. A
    tentative track that the next peak does not fall inside the gate of is
    simply replaced -- noise peaks scattered across the search window restart
    tentative tracks forever and never string `confirm_hits` gated hits
    together. After `confirm_hits` it is CONFIRMED; misses then make it
    COASTING (prediction only, sigma growing), and `max_misses` consecutive
    misses end it.
    """

    def __init__(self, lo_hz, fs=10e6, *, doppler_res_hz=10.0, snr_threshold_db=10.0,
                 sigma_accel_m_s2=4.0, sigma_range_m=None, sigma_doppler_hz=None,
                 gate_chi2=KALMAN_GATE_CHI2_2DOF, confirm_hits=3, max_misses=5):
        self.lo_hz = float(lo_hz)
        self.lam = C_M_S / self.lo_hz
        self.fs = float(fs)
        self.snr_threshold_db = float(snr_threshold_db)
        self.sigma_accel = float(sigma_accel_m_s2)
        # A peak picked from a 30 m bin is uniformly spread over it (30/sqrt(12)
        # = 8.7 m); half a bin also absorbs the peak landing one bin off.
        self.sigma_range = float(sigma_range_m if sigma_range_m is not None
                                 else 0.5 * delay_bin_m(self.fs))
        self.sigma_doppler = float(sigma_doppler_hz if sigma_doppler_hz is not None
                                   else max(0.5 * float(doppler_res_hz), 1.0))
        self.gate_chi2 = float(gate_chi2)
        self.confirm_hits = int(confirm_hits)
        self.max_misses = int(max_misses)
        self.H = np.array([[1.0, 0.0], [0.0, -1.0 / self.lam]])
        self.R = np.diag([self.sigma_range ** 2, self.sigma_doppler ** 2])
        self._next_id = 1
        self.reset()

    def reset(self):
        self.x = None
        self.P = None
        self.t = None
        self.hits = 0
        self.misses = 0
        self.track_id = 0

    # --- filter primitives ----------------------------------------------
    def _start(self, t, det):
        rdot = float(range_rate_for_doppler_m_s(det.doppler_hz, self.lo_hz))
        self.x = np.array([det.range_m, rdot])
        self.P = np.diag([self.sigma_range ** 2, (self.lam * self.sigma_doppler) ** 2])
        self.t = float(t)
        self.hits, self.misses = 1, 0
        self.track_id = self._next_id
        self._next_id += 1

    def _predict(self, t):
        dt = max(float(t) - self.t, 0.0)
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.sigma_accel ** 2
        Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        return F @ self.x, F @ self.P @ F.T + Q

    def _innovation(self, x, P, det):
        z = np.array([det.range_m, det.doppler_hz])
        y = z - self.H @ x
        S = self.H @ P @ self.H.T + self.R
        return y, S, float(y @ np.linalg.solve(S, y))

    def _state(self, t, status, associated=False, gated_out=False, nis=float("nan")):
        if self.x is None:
            return KalmanState(t=float(t), status="none", gated_out=gated_out)
        sig_r = float(np.sqrt(self.P[0, 0]))
        sig_f = float(np.sqrt(self.P[1, 1]) / self.lam)
        return KalmanState(
            t=float(t), status=status, range_m=float(self.x[0]),
            range_rate_m_s=float(self.x[1]),
            doppler_hz=float(doppler_for_range_rate_hz(self.x[1], self.lo_hz)),
            sigma_range_m=sig_r, sigma_doppler_hz=sig_f, hits=self.hits,
            misses=self.misses, associated=associated, gated_out=gated_out,
            nis=nis, track_id=self.track_id)

    def predicted(self, t):
        """(range_m, doppler_hz) the current track expects at time t, or None."""
        if self.x is None:
            return None
        x, _ = self._predict(t)
        return float(x[0]), float(doppler_for_range_rate_hz(x[1], self.lo_hz))

    # --- the one call per frame ------------------------------------------
    def update(self, t, detection):
        """Advance to frame time `t` with this frame's peak (or None)."""
        det = detection
        usable = det is not None and det.snr_db >= self.snr_threshold_db

        if self.x is None:
            if usable:
                self._start(t, det)
                return self._state(t, "tentative", associated=True)
            return self._state(t, "none")

        x_pred, P_pred = self._predict(t)
        gated_out = False
        if usable:
            y, S, nis = self._innovation(x_pred, P_pred, det)
            if nis <= self.gate_chi2:
                K = P_pred @ self.H.T @ np.linalg.inv(S)
                self.x = x_pred + K @ y
                self.P = (np.eye(2) - K @ self.H) @ P_pred
                self.P = 0.5 * (self.P + self.P.T)
                self.t = float(t)
                self.hits += 1
                self.misses = 0
                status = "confirmed" if self.hits >= self.confirm_hits else "tentative"
                return self._state(t, status, associated=True, nis=nis)
            gated_out = True
            if self.hits < self.confirm_hits:
                # An unconfirmed track that the very next peak disagrees with was
                # most likely noise; the new peak is as good a start as any.
                self._start(t, det)
                return self._state(t, "tentative", associated=True, gated_out=True)

        # Miss (nothing usable, or a confirmed track rejecting an outlier). A
        # tentative track may skip one frame -- a real peak near threshold
        # flickers -- a confirmed one coasts for up to max_misses.
        self.x, self.P, self.t = x_pred, P_pred, float(t)
        self.misses += 1
        confirmed = self.hits >= self.confirm_hits
        if self.misses > (self.max_misses if confirmed else 1):
            self.reset()
            return self._state(t, "none", gated_out=gated_out)
        return self._state(t, "coasting" if confirmed else "tentative", gated_out=gated_out)


# =============================================================================
# Stationary-target test -- the one technique that demonstrably worked
# =============================================================================
#
# Field report Trial A: a person standing at 3 m for a known window inside a
# 30 s capture produced a clean, sustained, repeatable response -- with no
# Doppler processing at all, because a static target has no Doppler to find.
# It is the only confirmed detection of the session, and until now it existed
# only as throwaway analysis.
#
# The discriminant is not "the surveillance channel got louder" -- that could
# be any gain or propagation fluctuation. It is that the surveillance channel
# rose while the reference channel did not. So the statistic below is their
# RATIO, which cancels anything affecting both chains in common.
# =============================================================================

@dataclasses.dataclass
class SegmentStats:
    index: int
    t_start: float
    t_end: float
    ref_rms: float
    surv_rms: float
    ratio_db: float        # surveillance / reference, dB -- the discriminant
    coherence: float


@dataclasses.dataclass
class StaticTestResult:
    segments: list
    baseline_ratio_db: float
    baseline_sigma_db: float
    event_ratio_db: float | None
    rise_db: float | None
    significance: float | None     # rise in units of baseline segment-to-segment sigma
    detected: bool
    reason: str
    # Cross-check against the whole capture rather than the adjacent control
    # periods. Divergence between the two means the ratio is drifting.
    global_rise_db: float | None = None
    global_significance: float | None = None
    drift_warning: str | None = None


def segment_stats(ref, surv, fs, index=0, t_start=0.0, coherence_samples=2_000_000):
    """Per-segment power and coherence -- one row of the Trial A table.

    RMS uses the whole segment; coherence uses only the first
    `coherence_samples`. Coherence is an FFT correlation, so measuring it over
    a full 2 s segment (20 M samples) costs ~6 s per segment and turns a
    15-segment capture into a 90-second wait -- while the answer barely moves:
    on the 2026-09-19 aircraft capture it reads 0.467 over 0.01 s and 0.389
    over 4 s. Not worth 15x the runtime in a field.
    """
    ref_rms = float(np.sqrt(np.mean(np.abs(ref) ** 2)))
    surv_rms = float(np.sqrt(np.mean(np.abs(surv) ** 2)))
    ratio_db = 20 * np.log10(surv_rms / ref_rms) if ref_rms > 0 else float("nan")
    n_coh = min(int(coherence_samples), len(ref))
    coh = coherence(ref[:n_coh], surv[:n_coh], fs=fs).value
    return SegmentStats(index, t_start, t_start + len(ref) / fs, ref_rms, surv_rms,
                        ratio_db, coh)


def static_target_verdict(segments, event_start_s=None, event_end_s=None,
                          min_significance=3.0, adjacent_segments=4):
    """Test a known target-present window against its ADJACENT control periods.

    Giving an event window asserts an A-B-A experiment: nothing there, target
    there, nothing there again. The correct control for an A-B-A design is its
    own before-and-after periods, not the whole record -- and on the
    2026-09-19 stationary capture the difference decides the result. The
    surveillance/reference ratio drifts upward by ~2 dB across that capture
    before the target ever appears, so pooling the entire record as a baseline
    inflates its scatter to 0.62 dB and buries a real +1.45 dB step. Measured
    against the segments immediately either side, the same step stands out.

    The whole-capture comparison is still computed and reported, because
    disagreement between the two is itself the diagnostic: it means the ratio
    is drifting and the capture needs a tighter before/after bracket.

    Significance is in units of control-period scatter rather than a fixed dB
    threshold. The confirmed 2026-09-19 detection was ~+1.3 dB, which is
    meaningless in isolation and decisive only relative to how little that
    ratio otherwise moved. A fixed threshold would either miss it or fire
    constantly, depending on the site.
    """
    ratios = np.array([s.ratio_db for s in segments], dtype=float)
    if event_start_s is None or event_end_s is None:
        base_sigma = float(np.std(ratios)) if len(ratios) > 1 else 0.0
        return StaticTestResult(segments, float(np.median(ratios)), base_sigma,
                                None, None, None, False,
                                "no event window given -- showing the time series only. "
                                "Re-run with --event-start/--event-end to test a known "
                                "target-present window against its control periods.")

    in_event = np.array([s.t_start >= event_start_s and s.t_end <= event_end_s
                         for s in segments])
    if in_event.sum() < 1 or (~in_event).sum() < 2:
        return StaticTestResult(segments, float(np.median(ratios)), 0.0, None, None, None,
                                False,
                                f"event window {event_start_s}-{event_end_s}s selects "
                                f"{int(in_event.sum())} segment(s) with {int((~in_event).sum())} "
                                "outside -- need at least 1 inside and 2 outside. Adjust the "
                                "window or use a shorter --segment.")

    idx = np.where(in_event)[0]
    first, last = idx[0], idx[-1]
    adj = np.zeros_like(in_event)
    adj[max(0, first - adjacent_segments):first] = True          # the "before" control
    adj[last + 1:last + 1 + adjacent_segments] = True            # the "after" control
    adj &= ~in_event
    if adj.sum() < 2:                    # event butts against the capture edges
        adj = ~in_event

    t_mid = np.array([0.5 * (s.t_start + s.t_end) for s in segments])
    event_med = float(np.median(ratios[in_event]))

    # Detrend against the control periods. A flat median control cannot
    # separate a real step from a baseline that is simply climbing, and it
    # charges the drift to the scatter, which dilutes the significance of a
    # genuine step riding on top of one. Fitting the trend through the
    # controls and extrapolating it across the event window removes both
    # problems: with no drift the fit is flat and this reduces to the plain
    # before/after comparison.
    if adj.sum() >= 4:
        trend = np.polyfit(t_mid[adj], ratios[adj], 1)
        base_pred = np.polyval(trend, t_mid[adj])
        base_sigma = float(np.std(ratios[adj] - base_pred))
        base_med = float(np.median(base_pred))
        rise = event_med - float(np.median(np.polyval(trend, t_mid[in_event])))
    else:
        base_med = float(np.median(ratios[adj]))
        base_sigma = float(np.std(ratios[adj]))
        rise = event_med - base_med

    # Floor the scatter: a perfectly straight control period gives exactly
    # zero residual and an infinite significance, which is an artefact of the
    # fit, not evidence. 0.05 dB is well below anything this measurement can
    # resolve anyway.
    base_sigma = max(base_sigma, 0.05)
    sig = rise / base_sigma

    g_base = ratios[~in_event]
    g_med, g_sigma = float(np.median(g_base)), float(np.std(g_base))
    g_rise = event_med - g_med
    g_sig = g_rise / g_sigma if g_sigma > 0 else float("inf")

    detected = bool(sig >= min_significance and rise > 0)
    if detected:
        reason = (f"surveillance/reference ratio rose {rise:+.2f} dB during the event window, "
                  f"{sig:.1f}x the scatter of the control periods either side ({base_sigma:.2f} dB). "
                  "The rise is specific to the channel aimed at the target, which rules out a "
                  "common-mode gain or propagation fluctuation.")
    elif rise > 0:
        reason = (f"ratio rose {rise:+.2f} dB, but that is only {sig:.1f}x the control-period "
                  f"scatter ({base_sigma:.2f} dB) -- below the {min_significance:.0f}x bar. Not "
                  "distinguishable from ordinary fading.")
    else:
        reason = (f"no rise during the event window ({rise:+.2f} dB). Either the target was not "
                  "in the surveillance beam, or the event window does not line up with when it "
                  "was actually there.")

    drift = None
    if abs(g_rise - rise) > max(0.3, 0.35 * abs(rise)):
        drift = (f"against the WHOLE capture the rise reads {g_rise:+.2f} dB at {g_sig:.1f}x "
                 f"(scatter {g_sigma:.2f} dB) -- materially different from the adjacent-control "
                 f"result above. The ratio is drifting across this capture, so the two baselines "
                 "disagree. Trust the adjacent-control number, and bracket the target more "
                 "tightly with quiet time either side next run.")
    return StaticTestResult(segments, base_med, base_sigma, event_med, rise, sig,
                            detected, reason, g_rise, g_sig, drift)


# =============================================================================
# Full processing chain -- what `bring_up.py analyze` and the GUI both call
# =============================================================================

@dataclasses.dataclass
class FrameResult:
    coherence: CoherenceResult
    cancellation: CancellationResult | None
    caf: CafResult
    mask: MaskReport
    detection: Detection | None
    conditioning: "PeriodicReference | None" = None


# =============================================================================
# Reference conditioning: remove the LTE signal that repeats every 10 ms
# =============================================================================
#
# An LTE downlink repeats much of itself every 10 ms radio frame (reference
# signals, sync signals, broadcast channels -- most of the signal at low
# load). Measured 2026-10-02 on the B210: consecutive 10 ms periods of the
# reference correlate 0.3-0.8 once the clock offset is removed, and the
# periodic part is 4-9 dB below the reference's total power. That offset is
# itself a finding: each period lands -0.433 samples early, i.e. the B210's
# clock runs ~4.3 ppm off the tower's, identically across captures (a 10 MHz
# or GPSDO reference would remove it).
#
# Subtracting the periodic part from the reference used for the CAF removes
# what the periodic part alone correlates with. Opt-in (process_frame
# condition_reference=True) -- measured on 2026-09-30/10-02 captures with the
# drift-aligned fold it moved the k x 100 Hz lines and the self-ambiguity
# (skirt, bins 14-18) by about 0-1 dB, cut bin 222 by 12 dB on one capture,
# and cost an injected echo 0.5-1.3 dB (that version also subtracted each
# period's own data; this one estimates leave-one-out).

LTE_FRAME_S = 0.010


@dataclasses.dataclass
class PeriodicReference:
    periodic: np.ndarray        # estimated 10 ms-periodic part (zeros if not applied)
    applied: bool
    drift_samples: float        # per period: + = each period arrives late
    rho: float                  # median leave-one-out correlation, period vs the rest
    n_periods: int
    reason: str

    def describe(self):
        if not self.applied:
            return f"reference conditioning skipped: {self.reason}"
        return (f"reference conditioning: {self.n_periods} x 10 ms periods, drift "
                f"{self.drift_samples:+.3f} samples/period, periodic correlation {self.rho:.2f}, "
                f"periodic part {self.reason}")


def _frac_shift(x, d):
    """Delay x by d samples (fractional, circular, via FFT)."""
    f = _sfft.fftfreq(len(x))
    return _ifft(_fft(x) * np.exp(-2j * np.pi * f * d))


def lte_period_drift(ref, period, span=5, max_lag=12):
    """Samples by which each `period` lands late relative to the previous one
    (the receiver's clock against the transmitter's), from the correlation
    peak between ref and ref shifted by `span` periods, parabolically
    interpolated, divided by span. Returns (drift, peak correlation)."""
    ref = np.asarray(ref)
    span = int(max(1, min(span, len(ref) // period - 1)))
    x = ref[:len(ref) - span * period]
    n = len(x)
    g = max_lag + 1
    if n <= 2 * g:
        return 0.0, 0.0
    a = x[g:n - g]
    na = np.linalg.norm(a)
    lags = np.arange(-max_lag, max_lag + 1)
    c = np.array([abs(np.vdot(a, ref[span * period + g + lag:span * period + n - g + lag]))
                  for lag in lags])
    k = int(np.clip(np.argmax(c), 1, len(c) - 2))
    y0, y1, y2 = c[k - 1], c[k], c[k + 1]
    den = y0 - 2 * y1 + y2
    frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    seg = ref[span * period + g + lags[k]:span * period + n - g + lags[k]]
    rho = float(y1 / max(na * np.linalg.norm(seg), np.finfo(float).tiny))
    return float((lags[k] + frac) / span), rho


@functools.lru_cache(maxsize=4)
def _drift_ramps(per, k, drift):
    """exp(2 pi i f j drift) for every period j: the phase ramps that undo the
    clock drift. Constant for a session, so cached (they are 2 M complex
    exponentials per 200 ms frame)."""
    f = _sfft.fftfreq(per)
    return np.exp(2j * np.pi * f[None, :] * (np.arange(k)[:, None] * drift)).astype(np.complex64)


def periodic_reference_part(ref, fs, min_periods=4, min_rho=0.15, drift=None):
    """The reference's 10 ms-periodic part, estimated per period from the
    OTHER periods of the frame (leave-one-out, so a period's own data is never
    subtracted from itself), aligned for the clock drift and fitted with a
    complex gain per period. Skipped (zeros) when the frame holds fewer than
    `min_periods` periods or the periods do not actually repeat (median
    leave-one-out correlation < min_rho -- e.g. a capture with gaps).

    `drift` (samples per period) can be passed in: it is the board's clock
    offset, constant for a session, and measuring it is half the cost. All the
    work is done on one batched FFT of the periods (shifts are phase ramps,
    inner products are Parseval) -- ~4x cheaper than per-period shifts.
    """
    ref = np.asarray(ref)
    per = int(round(LTE_FRAME_S * fs))
    k = len(ref) // per if per > 0 else 0
    zeros = np.zeros_like(ref)
    if k < min_periods:
        return PeriodicReference(zeros, False, 0.0, 0.0, k,
                                 f"frame holds {k} x 10 ms periods, needs {min_periods}")
    if drift is None:
        drift, _ = lte_period_drift(ref, per)
    blocks = ref[:k * per].reshape(k, per)
    B = _fft(blocks, axis=1)                                   # (k, per)
    ramp = _drift_ramps(per, k, round(float(drift), 4))       # advances block j by j*drift
    A = B * ramp                                              # aligned to block 0
    ph = np.exp(-1j * np.angle(A @ np.conj(A[0])))            # per-block phase vs block 0
    R = A * ph[:, None]
    total = R.sum(axis=0)
    T = (total[None, :] - R) * (np.conj(ph)[:, None] / (k - 1)) * np.conj(ramp)   # leave-one-out
    e = np.sum(np.abs(T) ** 2, axis=1)
    c = np.sum(np.conj(T) * B, axis=1)
    eb = np.sum(np.abs(B) ** 2, axis=1)
    ok = e > 0
    gain = np.where(ok, c / np.where(ok, e, 1.0), 0.0)
    rhos = np.abs(c[ok]) / np.sqrt(e[ok] * eb[ok] + 1e-300)
    rho = float(np.median(rhos)) if rhos.size else 0.0
    if rho < min_rho:
        return PeriodicReference(zeros, False, float(drift), rho, k,
                                 f"periods do not repeat (correlation {rho:.2f} < {min_rho})")
    out = np.zeros(len(ref), dtype=np.result_type(ref, np.complex64))
    out[:k * per] = _ifft(T * gain[:, None], axis=1).reshape(-1)
    frac_db = 10 * np.log10(max(np.mean(np.abs(out[:k * per]) ** 2), 1e-300)
                            / max(np.mean(np.abs(ref[:k * per]) ** 2), 1e-300))
    return PeriodicReference(out, True, float(drift), rho, k, f"{frac_db:+.1f} dB of the reference")


# =============================================================================
# Capture metrics -- the two numbers that carried the 2026-10-02 field day
# =============================================================================

#: AD9361 12-bit full scale in raw counts (same convention as bring_up.FULL_SCALE).
ADC_FULL_SCALE_COUNTS = 2047.0


@dataclasses.dataclass
class LevelStats:
    """Per-frame channel levels of one capture (see channel_levels)."""
    rel_db: np.ndarray          # surveillance vs reference power, gain-corrected, dB
    surv_dbfs: np.ndarray       # mean power per frame, dBFS
    ref_dbfs: np.ndarray
    coherence: np.ndarray       # |normalised zero-lag correlation| per frame
    surv_peak_dbfs: float       # largest |I| or |Q| over the capture
    ref_peak_dbfs: float
    surv_clip_pct: float        # % of samples with |I| or |Q| at full scale
    ref_clip_pct: float

    @staticmethod
    def _iqr(x):
        return float(np.percentile(x, 75) - np.percentile(x, 25))

    def summary(self):
        return {"leakage_db": float(np.median(self.rel_db)), "leakage_iqr_db": self._iqr(self.rel_db),
                "surv_dbfs": float(np.median(self.surv_dbfs)), "ref_dbfs": float(np.median(self.ref_dbfs)),
                "surv_peak_dbfs": self.surv_peak_dbfs, "ref_peak_dbfs": self.ref_peak_dbfs,
                "surv_clip_pct": self.surv_clip_pct, "ref_clip_pct": self.ref_clip_pct,
                "coherence": float(np.median(self.coherence)), "coherence_iqr": self._iqr(self.coherence),
                "frames": int(len(self.rel_db))}


def channel_levels(ref, surv, fs, gain_ref_db, gain_surv_db, frame_s=0.1):
    """Surveillance-vs-reference power ("leakage"), absolute levels, peaks,
    clipping and zero-lag coherence, per `frame_s` frame, from ONE capture.

    The leakage number is the 2026-09-30/10-02 figure of merit for antenna
    placement, polarisation and shielding: the tower's power swings 10-18 dB
    within seconds, but both channels see the same swing, so the ratio (with
    the two gains taken out) holds to ~1 dB. It reproduced the 09-30 mesh
    A-B-A (-17.3 / -18.5 / -5.7 dB) to 0.2 dB. Raw counts in, as load_capture
    returns them.
    """
    ref = np.asarray(ref)
    surv = np.asarray(surv)
    n = max(1, int(round(frame_s * fs)))
    k = len(ref) // n
    if k == 0:
        raise ValueError(f"capture shorter than one {frame_s * 1e3:.0f} ms frame")
    fs2 = ADC_FULL_SCALE_COUNTS ** 2
    r = ref[:k * n].reshape(k, n)
    s = surv[:k * n].reshape(k, n)
    er = np.mean(np.abs(r) ** 2, axis=1)
    es = np.mean(np.abs(s) ** 2, axis=1)
    tiny = np.finfo(float).tiny
    coh = np.abs(np.sum(np.conj(r) * s, axis=1)) / np.sqrt(np.maximum(es * er, tiny)) / n

    def peak_clip(x):
        m = np.maximum(np.abs(x.real), np.abs(x.imag))
        return (20 * np.log10(max(float(m.max()), 1.0) / ADC_FULL_SCALE_COUNTS),
                float(np.mean(m >= ADC_FULL_SCALE_COUNTS) * 100))

    sp, sc = peak_clip(surv)
    rp, rc = peak_clip(ref)
    return LevelStats(
        rel_db=10 * np.log10(np.maximum(es, tiny) / np.maximum(er, tiny)) - (gain_surv_db - gain_ref_db),
        surv_dbfs=10 * np.log10(np.maximum(es, tiny) / fs2),
        ref_dbfs=10 * np.log10(np.maximum(er, tiny) / fs2),
        coherence=coh, surv_peak_dbfs=sp, ref_peak_dbfs=rp, surv_clip_pct=sc, ref_clip_pct=rc)


def inject_echo(ref, surv, delay_samples, doppler_hz, rel_db, fs, gain_diff_db=0.0):
    """surv + a synthetic point-target echo: the reference delayed by
    `delay_samples` and shifted by `doppler_hz`, `rel_db` below the direct
    signal AT THE ANTENNA (`gain_diff_db` = surveillance gain - reference gain
    puts it on the surveillance channel's scale).

    Ideal (no fading, no acceleration, a clean copy of what the reference
    sees), so it measures the processing floor, not a real car's echo. But it
    is set relative to the illuminator, so it compares setups fairly whatever
    the tower's load was: the method behind the 2026-10-02 results.
    """
    ref = np.asarray(ref)
    out = np.array(surv, dtype=np.result_type(surv, np.complex128), copy=True)
    d = int(delay_samples)
    n = len(ref)
    amp = 10 ** ((float(rel_db) + float(gain_diff_db)) / 20)
    t = np.arange(d, n) / float(fs)
    out[d:] += amp * ref[:n - d] * np.exp(2j * np.pi * float(doppler_hz) * t)
    return out


def residual_power_weight(residual, segment):
    """Weight the cancelled surveillance by 1 / (its own power) per `segment`
    samples -- inverse-variance weighting of the matched filter when the
    leftover interference power changes within the frame.

    Measured 2026-10-02 with injected echoes (-60 dB), margin of the echo over
    the strongest false peak vs no weighting: +1.5..+3 dB where coherence was
    low (H/H road 0.27, H/H sky 0.78; there our sector's load swings and
    foreign-cell signal dominates the residual), but 0 to -2.3 dB on the 09-30
    road burst at coherence 0.99 (the time-varying gain spreads the leftover
    clutter in Doppler and raises the false peaks). Segment length 0.25-1 ms
    behaves alike; 5 ms loses most of the gain. Hence opt-in, for poor
    geometry only, and not the default anywhere.
    """
    r = np.asarray(residual)
    seg = int(segment)
    if seg <= 0 or len(r) < seg:
        return r
    n = len(r) // seg * seg
    p = np.mean(np.abs(r[:n].reshape(-1, seg)) ** 2, axis=1)
    p = np.repeat(np.maximum(p, np.finfo(float).tiny), seg)
    if n < len(r):
        p = np.concatenate([p, np.full(len(r) - n, p[-1])])
    return r / p


def process_frame(ref, surv, fs, lo_hz, *, cancel="eca-b", n_taps=64, n_batches=8,
                  clean_iters=32, max_delay_samples=300, max_doppler_hz=4000.0,
                  self_amb=None, mask_kwargs=None, floor="range", weight_segment=0,
                  condition_reference=False, conditioning_drift=None):
    """One frame, start to finish: coherence -> cancellation -> CAF -> mask -> peak.

    `cancel` is "eca-b", "clean", or None. Cancellation runs on the
    surveillance channel only; the reference channel is left alone because it
    is the model, not the thing being cleaned. `weight_segment` > 0 applies
    residual_power_weight (opt-in; see there for when it helps and hurts).
    `condition_reference` removes the reference's 10 ms-periodic part from the
    copy the CAF correlates against (ECA-B still models the full reference);
    opt-in, see periodic_reference_part. Pass the previous frame's
    `conditioning.drift_samples` as conditioning_drift to skip re-measuring it.
    """
    coh = coherence(ref, surv, fs=fs)

    canc = None
    surv_clean = surv
    if cancel == "eca-b":
        canc = eca_b(ref, surv, n_taps=n_taps, n_batches=n_batches)
        surv_clean = canc.residual
    elif cancel == "clean":
        canc = cancel_clean(ref, surv, max_delay=max_delay_samples,
                            n_iter=clean_iters, n_batches=max(1, n_batches // 4))
        surv_clean = canc.residual
    elif cancel is not None:
        raise ValueError(f"unknown cancel method {cancel!r} (use 'eca-b', 'clean' or None)")

    if weight_segment:
        surv_clean = residual_power_weight(surv_clean, weight_segment)
    cond = None
    ref_caf = ref
    if condition_reference:
        cond = periodic_reference_part(ref, fs, drift=conditioning_drift)
        if cond.applied:
            ref_caf = ref - cond.periodic
    caf_res = caf(ref_caf, surv_clean, fs, max_delay_samples, max_doppler_hz)
    mask = build_detection_mask(caf_res, self_amb=self_amb, **(mask_kwargs or {}))
    det = peak_detection(caf_res, mask, lo_hz, floor=floor)
    return FrameResult(coh, canc, caf_res, mask, det, cond)


# =============================================================================
# Self-tests -- run with: python3 pcr_dsp.py
# =============================================================================

def _synth_pcr(n=60000, fs=10e6, delay=37, doppler=120.0, echo_amp=0.02,
               clutter_taps=((0, 1.0), (5, 0.4), (19, 0.25)), coherent=True, seed=0):
    """Synthesise a reference and surveillance pair with a known echo.

    `coherent=False` adds independent multipath to the surveillance channel,
    reproducing the real-world failure mode from field report section 3: the
    two antennas see different environments, so the surveillance channel's
    clutter is not fully explainable from the reference.
    """
    rng = np.random.default_rng(seed)
    ref = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    t = np.arange(n) / fs
    surv = np.zeros(n, dtype=complex)
    for d, a in clutter_taps:
        surv[d:] += a * ref[: n - d]
    if not coherent:
        extra = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
        surv += 0.9 * extra
    surv[delay:] += echo_amp * ref[: n - delay] * np.exp(2j * np.pi * doppler * t[delay:])
    return ref, surv, fs


_VERBOSE = True


def _check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"SELF-TEST FAILED -- {name}: {detail}")
    if _VERBOSE:
        print(f"  ok   {name}" + (f"  ({detail})" if detail else ""))


def run_self_tests(verbose=True):
    """Validate every claim this module makes, on synthetic data, no hardware.

    These are not decorative. The two analysis bugs that cost most of the
    2026-09-19 session (a Doppler search pinned to its own window boundary, and
    a correlation convention that put echoes at negative lag) are both exactly
    the kind of thing a synthetic known-answer test catches instantly.
    """
    global _VERBOSE
    _VERBOSE = verbose
    if verbose:
        print("pcr_dsp self-tests")

    # --- receiver phase stability (the hardware half of the coherence gate) ---
    rng_ps = np.random.default_rng(11)
    fs_ps, n_ps, blk = 1e6, 1_000_000, 1024
    t_ps = np.arange(n_ps) / fs_ps
    x = (rng_ps.standard_normal(n_ps) + 1j * rng_ps.standard_normal(n_ps)) / np.sqrt(2)

    def noise(scale):
        return scale * (rng_ps.standard_normal(n_ps) + 1j * rng_ps.standard_normal(n_ps)) / np.sqrt(2)

    ch1 = x + noise(0.1)
    ch0 = x * np.exp(1j * (np.radians(40.0) + np.radians(0.3) * t_ps)) + noise(0.1)
    ps = phase_stability(ch0, ch1, fs_ps, blk)
    _check("phase_stability: coherent pair, 0.3 deg/s drift recovered and PASSes",
           abs(ps.drift_deg_s - 0.3) < 0.15 and ps.residual_deg < 1.0 and ps.verdict()[0]
           and abs(ps.mean_offset_deg - 40.0) < 2.0,
           f"{ps.drift_deg_s:+.3f} deg/s, {ps.residual_deg:.2f} deg, offset {ps.mean_offset_deg:+.1f}")
    # The 2026-09-30 field case: a few blocks (5 %) carry a transient that the
    # two antennas see with a different relative phase. They pass the
    # confidence cut, and they inflate a plain std past 5 deg on a receiver
    # whose phase is steady; the robust scatter is not moved.
    nb = n_ps // blk
    weak = rng_ps.choice(nb, size=nb // 20, replace=False)
    ch0w, ch1w = ch0.copy(), ch1.copy()
    for b in weak:
        sl = slice(b * blk, (b + 1) * blk)
        y = noise(1.0)[:blk]
        ch0w[sl] += y * np.exp(1j * rng_ps.uniform(-np.pi, np.pi))
        ch1w[sl] += y
    ps = phase_stability(ch0w, ch1w, fs_ps, blk)
    _check("phase_stability: weak blocks inflate the plain std, not the robust scatter (PASS)",
           ps.residual_std_deg > 5.0 and ps.residual_deg < 2.0 and ps.verdict()[0],
           f"std {ps.residual_std_deg:.1f} deg vs robust {ps.residual_deg:.2f} deg")
    # The unwrap trap: pure-noise blocks between good ones. The old estimator
    # unwrapped across them and could book a false 360 deg jump as drift.
    ch0u, ch1u = ch0.copy(), ch1.copy()
    for b in range(5, nb, 37):
        sl = slice(b * blk, (b + 1) * blk)
        ch0u[sl], ch1u[sl] = noise(0.05)[:blk], noise(0.05)[:blk]
    ps = phase_stability(ch0u, ch1u, fs_ps, blk)
    _check("phase_stability: noise-only blocks between good ones do not create drift",
           abs(ps.drift_deg_s - 0.3) < 0.15 and ps.verdict()[0],
           f"{ps.drift_deg_s:+.3f} deg/s ({ps.n_confident}/{ps.n_blocks} confident)")
    ch0d = x * np.exp(1j * np.radians(30.0) * t_ps) + noise(0.1)
    ps = phase_stability(ch0d, ch1, fs_ps, blk)
    _check("phase_stability: a real 30 deg/s inter-channel drift FAILs, measured right",
           abs(ps.drift_deg_s - 30.0) < 0.5 and not ps.verdict()[0], f"{ps.drift_deg_s:+.2f} deg/s")
    ps = phase_stability(noise(1.0), noise(1.0), fs_ps, blk)
    _check("phase_stability: uncorrelated channels FAIL on wander",
           ps.residual_deg > 20.0 and not ps.verdict()[0], f"{ps.residual_deg:.1f} deg")

    # --- measured residual skirt (the GO/NO-GO for shielded geometry) -----------
    rng_sk = np.random.default_rng(3)
    n_sk, fs_sk = 400_000, 10e6

    def cn(n):
        return (rng_sk.standard_normal(n) + 1j * rng_sk.standard_normal(n)) / np.sqrt(2)

    ms = measured_skirt([skirt_loss_db(cn(n_sk), cn(n_sk), fs_sk) for _ in range(SKIRT_MIN_FRAMES)],
                        fs_sk)
    _check("measured_skirt: pure noise in the surveillance reads ~0 dB loss in every bin",
           np.all(np.abs(ms.loss_db[1:]) < 2.5) and ms.clear_from == 1,
           f"max |loss| {np.max(np.abs(ms.loss_db[1:])):.2f} dB over {ms.n_frames} frames")
    # A direct path only competes with a moving target because the tower's
    # power envelope fluctuates (2026-09-28: lines at 6, 31, 61, ~100 Hz),
    # spreading its skirt out of the zero-Doppler notch. Model exactly that.
    t_sk = np.arange(n_sk) / fs_sk
    losses = []
    for _ in range(SKIRT_MIN_FRAMES):
        xs = cn(n_sk)
        lp = np.fft.ifft(np.fft.fft(xs) * (np.abs(np.fft.fftfreq(n_sk)) < 0.2))   # a skirt
        env = 1 + 0.5 * np.cos(2 * np.pi * 61 * t_sk) + 0.3 * np.cos(2 * np.pi * 100 * t_sk + 1.0)
        il = lp * env
        losses.append(skirt_loss_db(il, 30 * il + 3 * np.roll(il, 6) + cn(n_sk), fs_sk))
    ms = measured_skirt(losses, fs_sk)
    _check("measured_skirt: an uncancelled direct path costs sensitivity near it, less far out",
           ms.loss_db[1] > 10 and ms.loss_db[1] > ms.loss_db[25] + 5,
           f"bin1 {ms.loss_db[1]:.1f} dB, bin25 {ms.loss_db[25]:.1f} dB, clear from {ms.clear_from}")

    # --- capture metrics: leakage and injected echoes -----------------------------
    rng_m = np.random.default_rng(13)
    ref_m = 300 * (rng_m.standard_normal(200_000) + 1j * rng_m.standard_normal(200_000))
    surv_m = (0.1 * 10 ** (5 / 20)) * ref_m + 3 * (rng_m.standard_normal(200_000)
                                                   + 1j * rng_m.standard_normal(200_000))
    lv = channel_levels(ref_m, surv_m, 1e6, gain_ref_db=18.0, gain_surv_db=23.0, frame_s=0.02)
    sm = lv.summary()
    _check("channel_levels: gain-corrected leakage, coherence and clipping on a known pair",
           abs(sm["leakage_db"] + 20.0) < 0.3 and sm["coherence"] > 0.95 and sm["frames"] == 10
           and sm["ref_clip_pct"] == 0.0,
           f"leakage {sm['leakage_db']:+.2f} dB (true -20.00), coherence {sm['coherence']:.3f}")
    clipped = channel_levels(np.clip(ref_m.real, -400, 400) + 0j, surv_m, 1e6, 18.0, 23.0, 0.02)
    _check("channel_levels counts samples at full scale",
           clipped.ref_clip_pct == 0.0 and clipped.ref_peak_dbfs < 0
           and channel_levels(ref_m * 8, surv_m, 1e6, 18.0, 23.0, 0.02).ref_clip_pct > 1.0)
    rng_e = np.random.default_rng(14)
    ref_e = rng_e.standard_normal(200_000) + 1j * rng_e.standard_normal(200_000)
    surv_e = 0.3 * (rng_e.standard_normal(200_000) + 1j * rng_e.standard_normal(200_000))
    surv_e = inject_echo(ref_e, surv_e, 7, 120.0, -20.0, 1e6)
    ce = caf(ref_e, surv_e, 1e6, max_delay_samples=16, max_doppler_hz=400.0)
    ie, je = np.unravel_index(int(np.argmax(ce.magnitude)), ce.magnitude.shape)
    _check("inject_echo puts the echo at its delay and Doppler",
           ce.delay_samples[je] == 7 and abs(ce.doppler_hz[ie] - 120.0) <= ce.doppler_resolution_hz,
           f"peak at delay {ce.delay_samples[je]}, {ce.doppler_hz[ie]:+.1f} Hz")

    # --- reference conditioning: the 10 ms-periodic part ---------------------------
    rng_p = np.random.default_rng(21)
    fs_p, per_p, k_p, drift_p = 1e6, 10_000, 12, 0.3
    # Bursty, like LTE's sync/broadcast symbols: 1 ms of every 10 ms frame. A
    # flat random template has no 100 Hz power pattern and so makes no line.
    tmpl_p = (rng_p.standard_normal(per_p) + 1j * rng_p.standard_normal(per_p)) * np.where(
        np.arange(per_p) < per_p // 10, 3.0, 0.0)
    periodic_true = np.concatenate([_frac_shift(tmpl_p, j * drift_p) * np.exp(0.7j * j)
                                    for j in range(k_p)])
    data_p = 2.0 * (rng_p.standard_normal(per_p * k_p) + 1j * rng_p.standard_normal(per_p * k_p))
    ref_p = periodic_true + data_p                       # periodic part ~6 dB under the data
    pr = periodic_reference_part(ref_p, fs_p)
    left = ref_p - pr.periodic
    leak_db = 10 * np.log10(abs(np.vdot(periodic_true, left)) ** 2
                            / (np.vdot(periodic_true, periodic_true).real * np.vdot(left, left).real))
    keep_db = 10 * np.log10(abs(np.vdot(data_p, left)) ** 2
                            / (np.vdot(data_p, data_p).real * np.vdot(left, left).real))
    _check("periodic_reference_part: finds the clock drift and removes the periodic part, "
           "keeps the data", pr.applied and abs(pr.drift_samples - drift_p) < 0.05
           and leak_db < -15 and keep_db > -0.5,
           f"drift {pr.drift_samples:+.3f} (true {drift_p:+.3f}), periodic left {leak_db:.1f} dB, "
           f"data kept {keep_db:+.2f} dB, {pr.describe()}")
    # The k x 100 Hz line made by a surveillance channel that carries only the
    # periodic part, and an echo of the data: the line goes, the echo stays.
    surv_p = 0.3 * np.roll(periodic_true, 7) + inject_echo(data_p, np.zeros_like(data_p), 5, 130.0,
                                                          -10.0, fs_p)
    surv_p = surv_p + 0.5 * (rng_p.standard_normal(len(surv_p)) + 1j * rng_p.standard_normal(len(surv_p)))
    c_plain = caf(ref_p, surv_p, fs_p, 16, 400.0)
    c_cond = caf(left, surv_p, fs_p, 16, 400.0)
    i100 = int(np.argmin(np.abs(c_plain.doppler_hz - 100.0)))
    i130 = int(np.argmin(np.abs(c_plain.doppler_hz - 130.0)))
    line_drop = 20 * np.log10(c_plain.magnitude[i100, 7] / c_cond.magnitude[i100, 7])
    echo_change = 20 * np.log10(c_cond.magnitude[i130, 5] / c_plain.magnitude[i130, 5])
    _check("conditioning removes a periodic-only line (100 Hz) and keeps a data echo",
           line_drop > 10 and abs(echo_change) < 1.0,
           f"line -{line_drop:.1f} dB, echo {echo_change:+.2f} dB")
    pn = periodic_reference_part(data_p, fs_p)
    _check("conditioning skips itself when nothing repeats (no false subtraction)",
           not pn.applied and not pn.periodic.any(), pn.describe())

    # --- residual power weighting (opt-in) ---------------------------------------
    rng_w = np.random.default_rng(9)
    x_w = rng_w.standard_normal(40_000) + 1j * rng_w.standard_normal(40_000)
    seg_pow = lambda v: np.mean(np.abs(v.reshape(-1, 1000)) ** 2, axis=1)   # noqa: E731
    flat = seg_pow(residual_power_weight(3.0 * x_w, 1000))
    loud = np.arange(40_000) % 8000 < 2000                 # 25 % of the time 20 dB louder
    pw = seg_pow(residual_power_weight(x_w * np.where(loud, 10.0, 1.0), 1000))
    loud_seg = loud[::1000]
    ratio = np.mean(pw[loud_seg]) / np.mean(pw[~loud_seg])
    _check("residual_power_weight: steady power -> uniform rescale; a 20 dB louder stretch "
           "is weighted ~20 dB DOWN (1/N); segment 0 = off",
           flat.std() / flat.mean() < 0.1 and 0.005 < ratio < 0.02
           and residual_power_weight(x_w, 0) is x_w,
           f"loud/quiet power after weighting {10 * np.log10(ratio):+.1f} dB")

    # --- top_cells: one target, one place in the list, at any resolution -------------
    dop_t = np.arange(-400, 400, 1.25)
    mag_t = np.ones((len(dop_t), 32)) * (1 + 0.01 * np.random.default_rng(31).random((len(dop_t), 32)))
    mag_t[np.abs(dop_t - 55) <= 5, 21] = 50.0          # a car spread over ~9 cells
    mag_t[np.abs(dop_t + 120) <= 1, 9] = 20.0          # and a weaker second target
    caf_t = CafResult(mag_t, dop_t, np.arange(32), 10e6, 0.8)
    tc = top_cells(caf_t, np.ones_like(mag_t, dtype=bool), n=5)
    _check("top_cells: a car spread over 9 fine Doppler cells takes ONE place; the 2nd target is next",
           tc[0][0] == 21 and tc[1][0] == 9 and abs(tc[1][1] + 120) <= 1.5
           and sum(1 for c in tc if c[0] == 21 and abs(c[1] - 55) <= 6) == 1,
           f"{[(c[0], round(c[1], 1)) for c in tc[:3]]}")

    # --- multi-target chains -----------------------------------------------------
    rng_ch = np.random.default_rng(5)
    fs_c, lo_c = 10e6, 1827.959e6
    tt = np.arange(25) * 0.2
    lam = C_M_S / lo_c

    def noise_cells(k):
        return [(int(rng_ch.integers(0, 32)), float(rng_ch.uniform(-400, 400)),
                 float(rng_ch.uniform(10, 15))) for _ in range(k)]

    def car(r0, rdot, t):
        return (int(round((r0 + rdot * t) / delay_bin_m(fs_c))),
                float(-rdot / lam + rng_ch.normal(0, 2)), float(rng_ch.uniform(15, 22)))

    rows = [noise_cells(3) + [car(300.0, -15.0, x), car(600.0, 10.0, x)] for x in tt]
    for r_ in rows:
        rng_ch.shuffle(r_)
    ch = link_chains(rows, tt, fs=fs_c, lo_hz=lo_c)
    closing = [c for c in ch if np.median([x[1] for x in c.cells]) > 0]
    receding = [c for c in ch if np.median([x[1] for x in c.cells]) < 0]
    _check("link_chains follows two cars (closing and receding) through noise cells",
           closing and receding and len(closing[0]) >= 22 and len(receding[0]) >= 22,
           f"{[len(c) for c in ch]} frames; closing {closing[0].describe(fs_c) if closing else None}")
    false = sum(len(link_chains([noise_cells(5) for _ in tt], tt, fs=fs_c, lo_hz=lo_c))
                for _ in range(200))
    _check("link_chains: 200 noise-only bursts give (almost) no chains", false <= 2, f"{false} chains")
    tg = tt.copy()
    tg[12:] += 2.0                                   # a gap, as between live frames
    ch = link_chains(rows, tg, fs=fs_c, lo_hz=lo_c)
    dup_rows = []
    for x in np.arange(15) * 0.8:                   # 9 m/s closing = +55 Hz, on a bin boundary
        d0 = int(round((750.0 - 9.0 * x) / delay_bin_m(fs_c)))
        dup_rows.append([(d0, 9.0 / lam, 30.0), (d0 - 1, 9.0 / lam, 25.0)] + noise_cells(2))
    ch_d = link_chains(dup_rows, np.arange(15) * 0.8, fs=fs_c, lo_hz=lo_c, doppler_res_hz=1.25)
    _check("link_chains reports a target straddling two delay bins ONCE (no near-copy chain)",
           sum(1 for c in ch_d if abs(np.median([x[1] for x in c.cells]) - 9.0 / lam) < 3) == 1
           and not ch_d[0].parked,
           f"{[c.describe(fs_c) for c in ch_d[:3]]}")
    _check("link_chains does not bridge a time gap",
           all(len(c) <= 13 for c in ch) and len(ch) >= 2, f"{[len(c) for c in ch]}")
    # LTE frame line: a peak parked at +200 Hz (the 2026-10-02 road chains) is
    # set aside; the two cars and a fast car ON the +300 Hz line are not.
    rows_l = [r_ + [(23, 200.6, 18.0), car(900.0, -49.4, x)] for r_, x in zip(rows, tt)]
    ch = link_chains(rows_l, tt, fs=fs_c, lo_hz=lo_c, doppler_res_hz=5.0)
    targ, lte = split_lte_chains(ch)
    on300 = [c for c in targ if abs(np.median([x[1] for x in c.cells]) - 300.0) < 10]
    t_h = np.arange(25) * 0.8                                 # 800 ms frames, 19 s
    rows_h = [noise_cells(3) + [(26, 81.0 + rng_ch.normal(0, 1), 18.0), car(700.0, -9.0, x)]
              for x in t_h]
    ch_h = link_chains(rows_h, t_h, fs=fs_c, lo_hz=lo_c, doppler_res_hz=1.25)
    targ_h, aside_h = split_lte_chains(ch_h)
    f_car = 9.0 / lam
    _check("link_chains sets aside a chain that holds one bin for 19 s at +81 Hz (11 bins implied); "
           "a slow car crossing bins stays",
           any(c.parked and abs(np.median([x[1] for x in c.cells]) - 81) < 3 for c in aside_h)
           and any(abs(np.median([x[1] for x in c.cells]) - f_car) < 4 and len(c) >= 20
                   and not c.parked for c in targ_h),
           f"targets {[c.describe(fs_c) for c in targ_h[:2]]}; aside {[c.describe(fs_c) for c in aside_h[:2]]}")
    _check("link_chains sets aside a chain parked on an LTE frame line, keeps the cars",
           len(lte) >= 1 and all(c.lte_line == 2 for c in lte)
           and sum(len(c) >= 22 for c in targ) >= 3 and on300,
           f"targets {[c.describe(fs_c) for c in targ[:3]]}; set aside "
           f"{[c.describe(fs_c) for c in lte[:1]]}")
    # A car accelerating away: -60 Hz for 5 s, then its Doppler grows 14 Hz a
    # frame to -256 Hz. It moves ~7.1 bins; its MEDIAN Doppler (-88 Hz) predicts
    # 5.8. Until 2026-10-07 that 1.3-bin excess set it aside as "fixed structure".
    lam_a = 299_792_458.0 / 1827.959e6
    t_a = np.arange(25) * 0.5
    f_a = np.array([-60.0] * 11 + [-74.0 - 14 * k for k in range(14)])
    rng_a = 300.0 + np.concatenate([[0.0], np.cumsum(-lam_a * f_a[:-1] * 0.5)])
    rows_a = [[(int(round(r / delay_bin_m(10e6))), float(f), 22.0)] for r, f in zip(rng_a, f_a)]
    ch_a = link_chains(rows_a, list(t_a), fs=10e6, lo_hz=1827.959e6, doppler_res_hz=2.0)
    targ_a, aside_a = split_lte_chains(ch_a)
    _check("link_chains keeps a car that migrates FURTHER than its median Doppler predicts "
           "(accelerating), parked = did not follow",
           len(targ_a) == 1 and len(targ_a[0]) == 25 and not aside_a,
           f"targets {[c.describe(10e6) for c in targ_a]}; aside {[c.describe(10e6) for c in aside_a]}")

    # --- the track detector (TRACK_DETECTOR, detect_tracks, ChainTracker) ----
    # A car whose echo drops out of the top cells for 1-2 frames at a time:
    # max_miss=0 breaks it into pieces, the detector's max_miss=2 keeps one.
    t_m = np.arange(30) * 0.24
    drop = {4, 9, 10, 16, 21, 22}
    rows_m = [noise_cells(2) + ([] if k in drop else [car(420.0, -11.0, x)])
              for k, x in enumerate(t_m)]
    pieces = [c for c in link_chains(rows_m, t_m, fs=fs_c, lo_hz=lo_c)
              if np.median([x[1] for x in c.cells]) > 40]
    bridged = [c for c in link_chains(rows_m, t_m, fs=fs_c, lo_hz=lo_c, max_miss=2)
               if np.median([x[1] for x in c.cells]) > 40]
    _check("link_chains(max_miss=2) keeps a car through 1-2 frame drop-outs as ONE chain; "
           "max_miss=0 (the default) still breaks it",
           len(bridged) == 1 and len(bridged[0]) == 24 and len(pieces) >= 2
           and max(len(c) for c in pieces) < 24,
           f"max_miss=0: {[len(c) for c in pieces]}; max_miss=2: {[len(c) for c in bridged]}")
    tg_m = t_m.copy()
    tg_m[15:] += 3.0
    _check("link_chains(max_miss=2) still does not bridge a time gap",
           all(len(c) <= 13 for c in link_chains(rows_m, tg_m, fs=fs_c, lo_hz=lo_c, max_miss=2)))
    # What the 2026-10-07 road session showed as false chains: cells held at the
    # notch edge (+/-45-50 Hz) and in bin 1 (30 m). The detector ignores both,
    # and cells under 12 dB; a +80 Hz car at 13 dB is kept.
    t_e = np.arange(20) * 0.24
    rows_e = [[(11, 47.0, 22.0), (1, 70.0, 20.0), (8, -90.0, 11.0),
               car(500.0, -lam * 80.0, x)[:2] + (13.0,)] for x in t_e]
    det_e = detect_tracks(rows_e, t_e, fs=fs_c, lo_hz=lo_c, doppler_res_hz=5.0)
    _check("detect_tracks ignores notch-edge (47 Hz), bin-1 and sub-12 dB cells, keeps a +80 Hz car",
           len(det_e) == 1 and abs(np.median([x[1] for x in det_e[0].cells]) - 80) < 8,
           f"{[c.describe(fs_c) for c in det_e]}")
    # Frame by frame: nothing before 5 sightings, alive while seen (or within
    # 2 frames), gone after; and noise alone almost never makes a track.
    trk = ChainTracker(lo_c, fs_c, doppler_res_hz=5.0)
    alive = []
    for k in range(40):
        cells = noise_cells(3) + ([car(450.0, -12.0, (k - 10) * 0.24)] if 10 <= k < 25 else [])
        alive.append(bool(trk.update(k * 0.24, cells)))
    first = alive.index(True) if any(alive) else None
    _check("ChainTracker: a car seen from frame 10 is reported from its 5th sighting (frame 14), "
           "while it lasts, and not 3 frames after it is gone",
           first == 14 and all(alive[14:25]) and not any(alive[28:]),
           f"alive at frames {[k for k, a in enumerate(alive) if a]}")
    false_frames = 0
    for _ in range(10):
        trk = ChainTracker(lo_c, fs_c, doppler_res_hz=5.0)
        false_frames += sum(bool(trk.update(k * 0.24, noise_cells(5))) for k in range(300))
    _check("ChainTracker: 3000 frames of 5 random cells (10-15 dB) light a track on < 1 % of frames",
           false_frames < 30, f"{false_frames} frames")

    # --- channel roles -------------------------------------------------------
    r = ChannelRoles(ref_chan=1, surv_chan=0)
    a, b = np.array([1, 2]), np.array([3, 4])
    ref, surv = r.split(a, b)
    _check("ChannelRoles.split maps chan1->reference", ref[0] == 3 and surv[0] == 1,
           r.describe())
    try:
        ChannelRoles(ref_chan=0, surv_chan=0)
        _check("ChannelRoles rejects duplicate channels", False)
    except ValueError:
        _check("ChannelRoles rejects duplicate channels", True)

    # capture_roles: the read side of the sidecar contract. Regression for a
    # real divergence -- cmd_analyze guarded its override with `if not
    # args.ref_chan` while cmd_static used `is None`, so `--ref-chan 0` was
    # silently dropped by analyze and honoured by static. chan0 is a valid
    # reference channel, so the override MUST be tested against None; 0 is the
    # exact value you pass to re-read a capture under the mirrored wiring.
    sidecar = {"channel_roles": DEFAULT_ROLES.to_dict()}
    _check("capture_roles reads the roles a capture was recorded under",
           capture_roles(sidecar) == DEFAULT_ROLES, capture_roles(sidecar).describe())
    _check("capture_roles falls back to the confirmed wiring for legacy captures",
           capture_roles({}) == DEFAULT_ROLES, capture_roles({}).describe())
    for override in (0, 1):
        got = capture_roles(sidecar, override)
        _check(f"capture_roles honours --ref-chan {override} over the sidecar",
               got.ref_chan == override and got.surv_chan == 1 - override
               and got.source == "--ref-chan override",
               got.describe())
    _check("capture_roles treats --ref-chan 0 as an override, not as absent",
           capture_roles(sidecar, 0) != capture_roles(sidecar, None),
           f"with 0: {capture_roles(sidecar, 0).describe()}")
    _check("capture_roles override of chan0 reproduces the legacy wiring",
           capture_roles(sidecar, 0).split(np.array([1]), np.array([3]))[0][0] ==
           LEGACY_ROLES.split(np.array([1]), np.array([3]))[0][0],
           "chan0 as reference mirrors LEGACY_ROLES.split")

    # --- bistatic geometry for SHORT-RANGE targets (cars, later drones) ------
    # Regression for the geometry trap: at 10 MSPS one delay bin is 30 m, so a
    # car at a few hundred metres sits inside the aircraft preset's 3-bin
    # direct-path mask and is erased before detection ever runs. Cars are a
    # Doppler-resolved target class on this rig, not a range-resolved one.
    _fs, _lo = 10e6, 1827.959e6
    _check("one delay bin is 30 m of excess path at 10 MSPS",
           abs(delay_bin_m(_fs) - 29.979) < 0.01, f"{delay_bin_m(_fs):.3f} m")
    # zero_delay_bins=3 kills bins 0,1,2 -- everything under 3*30 = 90 m.
    _mask_reach_m = 3 * delay_bin_m(_fs)
    _check("the aircraft preset's zero-delay mask reaches out to ~90 m",
           89.0 < _mask_reach_m < 91.0, f"{_mask_reach_m:.1f} m")
    _check("a 60 m target falls inside that mask and is erased before detection",
           int(60.0 / delay_bin_m(_fs)) < 3,
           f"60 m = bin {int(60.0/delay_bin_m(_fs))}, masked by zero_delay_bins=3")
    _check("the short-range preset leaves that same 60 m target eligible",
           int(60.0 / delay_bin_m(_fs)) >= SHORT_RANGE_MASK_KWARGS["zero_delay_bins"],
           f"bin {int(60.0/delay_bin_m(_fs))} vs mask of "
           f"{SHORT_RANGE_MASK_KWARGS['zero_delay_bins']} bin")
    _check("short-range preset keeps only the true direct-path bin",
           SHORT_RANGE_MASK_KWARGS["zero_delay_bins"] == 1)
    _fd30 = doppler_for_speed_hz(30 / 3.6, _lo)
    _check("30 km/h clears the short-range Doppler notch",
           _fd30 > SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"],
           f"{_fd30:.1f} Hz vs notch {SHORT_RANGE_MASK_KWARGS['zero_doppler_hz']:.0f} Hz")
    _check("walking pace does NOT clear it (and the tools must not pretend otherwise)",
           doppler_for_speed_hz(5 / 3.6, _lo) < SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"],
           f"{doppler_for_speed_hz(5/3.6, _lo):.1f} Hz")
    _check("doppler_for_speed_hz and speed_for_doppler_m_s invert",
           abs(speed_for_doppler_m_s(doppler_for_speed_hz(13.9, _lo), _lo) - 13.9) < 1e-9)
    _check("min CIT to resolve 30 km/h is a few tens of ms",
           0.02 < min_cit_for_speed_s(30 / 3.6, _lo) < 0.05,
           f"{min_cit_for_speed_s(30/3.6, _lo)*1e3:.1f} ms")

    # --- bistatic placement geometry (both antennas on one tripod) -----------
    # The one free lever at short range: excess path is R*(1-cos(theta)), so
    # WHERE the target is relative to the illuminator decides which delay bin
    # it lands in, and therefore how much ambiguity skirt has to be cancelled.
    _check("forward scatter gives ~zero excess path (target on the TX-RX line)",
           abs(float(bistatic_excess_path_m(100.0, 0.0))) < 1e-9)
    _check("backscatter gives twice the target range",
           abs(float(bistatic_excess_path_m(100.0, 180.0)) - 200.0) < 1e-9,
           f"{float(bistatic_excess_path_m(100.0, 180.0)):.1f} m")
    _check("broadside (90 deg) gives exactly the target range",
           abs(float(bistatic_excess_path_m(100.0, 90.0)) - 100.0) < 1e-9)
    _check("excess path increases monotonically with theta",
           all(float(bistatic_excess_path_m(100.0, a)) <
               float(bistatic_excess_path_m(100.0, b))
               for a, b in zip((0, 30, 60, 90, 135), (30, 60, 90, 135, 180))))
    _place = best_target_placement(100.0, fs=_fs)
    _check("placement table moves a 100 m car from delay bin 0 to bin 6",
           _place[0][2] == 0 and _place[-1][2] == 6,
           f"theta 30 -> bin {_place[0][2]}, theta 180 -> bin {_place[-1][2]}")
    _check("placement is array-safe for plotting",
           bistatic_excess_path_m(np.array([50.0, 100.0]), 180.0).shape == (2,))

    # --- short-range feasibility against the illuminator skirt ---------------
    # Measured on the real 2026-09-19 capture: the direct path's ambiguity
    # skirt runs +58 dB at bin 0 down to only +17 dB at bin 31 (930 m), so the
    # whole car-range window sits inside it. Detection there is a CANCELLATION
    # question, not a masking one -- masking the skirt means masking the search.
    _skirt = np.array([58.0, 52.8, 40.4, 42.3, 37.0, 32.2, 35.4, 24.4, 32.3, 27.4,
                       29.2, 28.0, 24.9, 26.5, 21.9, 25.4, 19.6, 23.2, 23.8, 22.9])
    _v_field = short_range_feasibility(_skirt, 4.0, last_bin=19)
    _check("field-level cancellation (4 dB) is NO-GO against the measured skirt",
           not _v_field.go and _v_field.worst_bin == 1, _v_field.detail)
    _check("the no-go names the shortfall in dB rather than a vague verdict",
           "short by" in _v_field.detail and _v_field.margin_db < -40,
           f"margin {_v_field.margin_db:.1f} dB")
    _v_good = short_range_feasibility(_skirt, 40.0, last_bin=19)
    _check("40 dB cancellation opens the window from a few hundred metres out",
           _v_good.go and "GO" in _v_good.headline, _v_good.detail)
    _check("more cancellation never closes bins that were already open",
           sum(_skirt[1:20] < 40.0) >= sum(_skirt[1:20] < 20.0))
    _check("feasibility skips bin 0 by default (that IS the direct path)",
           short_range_feasibility(_skirt, 100.0, last_bin=19).go)
    try:
        short_range_feasibility(_skirt, 10.0, first_bin=9, last_bin=3)
        _check("feasibility rejects an empty bin range", False)
    except ValueError:
        _check("feasibility rejects an empty bin range", True)

    # --- max-hold ------------------------------------------------------------
    class _FakeCaf:
        def __init__(self, mag):
            self.magnitude = np.asarray(mag, dtype=float)
            self.doppler_hz = np.array([-100.0, 0.0, 100.0])
            self.delay_samples = np.arange(4)
            self.fs = 10e6
            self.cit_s = 0.02

    mh = MaxHold()
    mh.push(_FakeCaf(np.zeros((3, 4))))
    a = np.zeros((3, 4)); a[0, 1] = 5.0            # transient, frame 2 only
    mh.push(_FakeCaf(a))
    b = np.zeros((3, 4)); b[2, 3] = 3.0            # transient, frame 3 only
    mh.push(_FakeCaf(b))
    _check("max-hold keeps the maximum of every frame, not the last",
           mh.magnitude[0, 1] == 5.0 and mh.magnitude[2, 3] == 3.0,
           f"held {mh.magnitude.max()} over {mh.n_frames} frames")
    _check("max-hold counts frames", mh.n_frames == 3)
    try:
        mh.push(_FakeCaf(np.zeros((3, 5))))
        _check("max-hold rejects a shape change", False)
    except ValueError:
        _check("max-hold rejects a shape change", True)
    try:
        MaxHold().db()
        _check("empty max-hold refuses to produce dB", False)
    except ValueError:
        _check("empty max-hold refuses to produce dB", True)

    # --- detection history ---------------------------------------------------
    # The flat-line signature: a peak stuck in one delay bin frame after frame
    # is fixed structure, which is exactly what the 2026-09-19 recurring bins
    # looked like. A real target moves through bins instead.
    hist = DetectionHistory()
    for k in range(10):
        hist.push(k * 0.1, Detection(delay_samples=222, doppler_hz=0.0, snr_db=9.0,
                                     range_m=222 * delay_bin_m(_fs), velocity_m_s=0.0))
    hist.push(1.0, None)
    _check("detection history records empty frames as gaps, not drops",
           hist.n_frames == 11 and hist.n_empty == 1 and len(hist.t_s) == 10,
           hist.summary())
    stuck = hist.persistent_delay_bins()
    _check("a peak stuck in one delay bin is flagged as fixed structure",
           stuck and stuck[0][0] == 222 and stuck[0][1] > 0.8,
           f"{stuck}")

    moving = DetectionHistory()
    for k in range(10):
        moving.push(k * 0.1, Detection(delay_samples=40 + k, doppler_hz=120.0 + 5 * k,
                                       snr_db=8.0, range_m=(40 + k) * delay_bin_m(_fs),
                                       velocity_m_s=10.0))
    _check("a peak that walks through delay bins is NOT flagged",
           moving.persistent_delay_bins() == [], f"{moving.persistent_delay_bins()}")
    _arr = moving.arrays()
    _check("detection history exports parallel arrays for plotting",
           _arr["t_s"].shape == _arr["delay_samples"].shape == _arr["doppler_hz"].shape
           and len(_arr["t_s"]) == 10)
    _check("detection history round-trips to a JSON-safe dict",
           json.loads(json.dumps(moving.to_dict()))["n_detections"] == 10)

    # --- correlation sign convention ----------------------------------------
    n, fs, d_true = 20000, 10e6, 41
    rng = np.random.default_rng(1)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    y = np.zeros(n, dtype=complex)
    y[d_true:] = x[: n - d_true]                      # y is x delayed
    lag = int(np.argmax(np.abs(xcorr_lags(y, x, 200))))
    _check("xcorr_lags puts a delayed signal at POSITIVE lag", lag == d_true,
           f"found {lag}, expected {d_true}")

    # --- coherence ------------------------------------------------------------
    coh_same = coherence(x, x, fs=fs)
    noise = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    coh_indep = coherence(x, noise, fs=fs)
    _check("coherence ~1 for identical channels", coh_same.value > 0.99, f"{coh_same.value:.4f}")
    _check("coherence ~0 for independent channels", coh_indep.value < 0.1,
           f"{coh_indep.value:.4f}")
    _check("coherence go/no-go gate fires below 0.5",
           coherence_verdict(0.35)[0] is False and coherence_verdict(0.75)[0] is True)

    # Regression for the trap found on the real 2026-09-19 aircraft capture: a
    # weak direct-path correlation at lag 0 plus a STRONGER illuminator
    # self-structure ridge far outside any plausible baseline. An unbounded
    # lag search reports the ridge and overstates the go/no-go gate.
    direct_lag, ridge_lag = 0, 16
    ref_t = x                                            # reference channel
    surv_t = 0.25 * x.copy()                             # weak true direct path at lag 0
    surv_t[ridge_lag:] += 0.9 * x[: n - ridge_lag]       # illuminator self-structure
    ct = coherence(ref_t, surv_t, fs=fs, max_baseline_m=150.0)
    _check("coherence ignores a self-structure ridge outside the physical window",
           ct.lag == direct_lag, f"locked to lag {ct.lag:+d}, searched +/-{ct.lags_searched}")
    _check("coherence flags that the ridge is there", ct.inflated_by_self_structure,
           f"ridge {ct.outside_value:.3f} at lag {ct.outside_lag:+d} vs {ct.value:.3f} at lag 0")
    wide = coherence(ref_t, surv_t, max_lag=256)
    _check("an unbounded search would have been fooled by it",
           wide.lag == ridge_lag and wide.value > ct.value,
           f"unbounded reports {wide.value:.3f} at lag {wide.lag:+d} vs the true {ct.value:.3f} at lag 0")

    # --- Gram/RHS shortcut equals the explicit least-squares basis -----------
    nn, kk = 2000, 12
    rr = rng.standard_normal(nn) + 1j * rng.standard_normal(nn)
    ss = rng.standard_normal(nn) + 1j * rng.standard_normal(nn)
    # Zero-extended basis: the autocorrelation-method convention _gram_and_rhs
    # implements, for which the Toeplitz identity is exact rather than
    # asymptotic. A basis truncated at nn instead differs by its O(K) edge
    # terms, which is a different (covariance-method) estimator, not a bug.
    X = np.zeros((nn + kk, kk), dtype=complex)
    for k in range(kk):
        X[k:k + nn, k] = rr
    ss_ext = np.zeros(nn + kk, dtype=complex)
    ss_ext[:nn] = ss
    gram, rhs = _gram_and_rhs(rr, ss, kk)
    _check("Toeplitz Gram matches explicit X^H X",
           np.allclose(gram, X.conj().T @ X, rtol=1e-8, atol=1e-6))
    _check("cross-correlation RHS matches explicit X^H s",
           np.allclose(rhs, X.conj().T @ ss_ext, rtol=1e-8, atol=1e-6))

    # --- ECA-B on coherent synthetic data ------------------------------------
    ref, surv, fs = _synth_pcr(coherent=True)
    res = eca_b(ref, surv, n_taps=64, n_batches=8)
    _check("ECA-B reaches >25 dB on coherent synthetic data",
           res.cancellation_db > 25, f"{res.cancellation_db:.1f} dB")

    # --- ECA-B on incoherent data reproduces the field ceiling ---------------
    ref_i, surv_i, _ = _synth_pcr(coherent=False)
    res_i = eca_b(ref_i, surv_i, n_taps=64, n_batches=8)
    coh_i = coherence(ref_i, surv_i, fs=fs).value
    _check("ECA-B collapses on low-coherence data, as in the field",
           res_i.cancellation_db < 10,
           f"coherence {coh_i:.2f} -> {res_i.cancellation_db:.1f} dB")
    res_i_deep = eca_b(ref_i, surv_i, n_taps=512, n_batches=4)
    _check("more taps does not rescue low coherence (field report 3.1)",
           abs(res_i_deep.cancellation_db - res_i.cancellation_db) < 6,
           f"64 taps {res_i.cancellation_db:.1f} dB vs 512 taps {res_i_deep.cancellation_db:.1f} dB")

    # --- CLEAN finds the actual clutter bins ---------------------------------
    clean = cancel_clean(ref, surv, max_delay=64, n_iter=6)
    found = set(clean.taps_used.tolist())
    _check("CLEAN identifies the injected clutter delays",
           {0, 5, 19}.issubset(found), f"chose {sorted(found)}")
    _check("CLEAN cancels substantially", clean.cancellation_db > 20,
           f"{clean.cancellation_db:.1f} dB")

    # --- fast CAF agrees with the naive reference implementation -------------
    ref_s, surv_s, fs_s = _synth_pcr(n=40000, delay=23, doppler=300.0, echo_amp=1.0,
                                     clutter_taps=(), seed=3)
    fast = caf(ref_s, surv_s, fs_s, max_delay_samples=64, max_doppler_hz=1500.0)
    i, j = np.unravel_index(int(np.argmax(fast.magnitude)), fast.magnitude.shape)
    _check("CAF recovers injected delay", int(fast.delay_samples[j]) == 23,
           f"found {int(fast.delay_samples[j])}")
    _check("CAF recovers injected Doppler",
           abs(fast.doppler_hz[i] - 300.0) <= 2 * fast.doppler_resolution_hz,
           f"found {fast.doppler_hz[i]:+.0f} Hz, resolution {fast.doppler_resolution_hz:.0f} Hz")
    slow = caf_reference(ref_s, surv_s, fs_s, 64, fast.doppler_hz[::8])
    si, sj = np.unravel_index(int(np.argmax(slow)), slow.shape)
    _check("fast CAF and naive reference CAF agree on the peak",
           int(sj) == int(fast.delay_samples[j]),
           f"naive delay {sj}, fast delay {int(fast.delay_samples[j])}")

    def _caf_longhand(ref, surv, fs, d_max, max_dop, oversample=4, min_bins=32):
        # The pre-2026-09-29 per-delay loop, written out: surv[k] * conj(ref[k - d]),
        # boxcar-decimated, FFT over blocks, decimation response undone.
        ref = np.asarray(ref, dtype=np.complex128)
        surv = np.asarray(surv, dtype=np.complex128)
        m = min(len(ref), len(surv)) - d_max + 1
        dec = max(1, int(fs / (oversample * max(max_dop, 1.0))))
        while m // dec < min_bins and dec > 1:
            dec //= 2
        nb = m // dec
        acc = np.empty((d_max, nb), dtype=np.complex128)
        for d in range(d_max):
            prod = (surv[d_max - 1:d_max - 1 + nb * dec]
                    * np.conj(ref[d_max - 1 - d:d_max - 1 - d + nb * dec]))
            acc[d] = prod.reshape(nb, dec).sum(axis=1)
        spec = np.fft.fftshift(np.fft.fft(acc, axis=1), axes=1)
        dop = np.fft.fftshift(np.fft.fftfreq(nb, d=dec / fs))
        if dec > 1:
            den = np.where(dop == 0, 1.0, np.sin(np.pi * dop / fs))
            resp = np.where(np.abs(np.sin(np.pi * dop / fs)) < 1e-12, dec,
                            np.sin(np.pi * dop * dec / fs) / den)
            spec = spec / (np.abs(resp)[None, :] / dec)
        keep = np.abs(dop) <= max_dop
        if keep.sum() < 4:
            keep = np.ones_like(dop, dtype=bool)
        return np.abs(spec[:, keep]).T, dop[keep]

    worst = 0.0
    axes_ok = True
    for d_max, dmax_hz in ((64, 1500.0), (7, 400.0), (300, 2000.0)):
        fast_k = caf(ref_s, surv_s, fs_s, max_delay_samples=d_max, max_doppler_hz=dmax_hz)
        slow_k, dop_k = _caf_longhand(ref_s, surv_s, fs_s, d_max, dmax_hz)
        axes_ok &= bool(np.array_equal(fast_k.doppler_hz, dop_k))
        worst = max(worst, float(np.max(np.abs(fast_k.magnitude - slow_k)) / np.max(slow_k)))
    _check("fast CAF MAGNITUDES equal a longhand per-delay CAF (not just the peak)",
           axes_ok and worst < 1e-10, f"max relative difference {worst:.1e}")

    # The 2 kHz LTE line sits just OUTSIDE a +/-2000 Hz search at 200 ms (the axis
    # ends at 1996.3 Hz); its notch must still reach in. Until 2026-10-07 it did
    # not, and 11.5 % of a long-range session's frame peaks sat at +/-1986 Hz.
    edge = caf(np.ones(2_000_000, np.complex64), np.ones(2_000_000, np.complex64), 10e6,
               max_delay_samples=300, max_doppler_hz=2000.0)
    em = build_detection_mask(edge)
    near = np.abs(edge.doppler_hz) >= 1980.0
    _check("the 2 kHz LTE line is notched although the window ends just short of it",
           near.any() and not em.mask[near, :].any(),
           f"axis ends at {np.abs(edge.doppler_hz).max():.1f} Hz; "
           f"{int(em.mask[near, :].any(axis=1).sum())} of {int(near.sum())} rows >= 1980 Hz eligible")

    # --- Doppler sign convention ---------------------------------------------
    ref_n, surv_n, fs_n = _synth_pcr(n=40000, delay=23, doppler=-300.0, echo_amp=1.0,
                                     clutter_taps=(), seed=4)
    neg = caf(ref_n, surv_n, fs_n, max_delay_samples=64, max_doppler_hz=1500.0)
    ni, _ = np.unravel_index(int(np.argmax(neg.magnitude)), neg.magnitude.shape)
    _check("CAF preserves Doppler SIGN (a receding target stays negative)",
           neg.doppler_hz[ni] < 0, f"found {neg.doppler_hz[ni]:+.0f} Hz")

    # --- swapping the channel roles hides the echo ---------------------------
    swapped = caf(surv_s, ref_s, fs_s, max_delay_samples=64, max_doppler_hz=1500.0)
    _check("swapping ref/surv moves the echo out of the searched window "
           "(this is the bug ChannelRoles prevents)",
           swapped.magnitude.max() < 0.5 * fast.magnitude.max(),
           f"correct {fast.magnitude.max():.3g} vs swapped {swapped.magnitude.max():.3g}")

    # --- masks ----------------------------------------------------------------
    mr = build_detection_mask(fast, zero_delay_bins=3, zero_doppler_hz=25.0)
    _check("zero-delay band excluded", not mr.mask[:, :3].any())
    zd = np.abs(fast.doppler_hz) <= 25.0
    _check("zero-Doppler band excluded", not mr.mask[zd, :].any())
    _check("Doppler edge bins excluded (Trial C boundary artifact)",
           not mr.mask[:2, :].any() and not mr.mask[-2:, :].any())
    near_1k = np.abs(np.abs(fast.doppler_hz) - 1000.0) <= 60
    if near_1k.any():
        _check("LTE 1 kHz subframe harmonic notched", not mr.mask[near_1k, :].any())

    # --- self-ambiguity mask flags the illuminator's own structure -----------
    #  A reference signal with a repeat at lag 77 must flag bin 77 and nothing else.
    nrep, rep_lag = 40000, 77
    base = rng.standard_normal(nrep) + 1j * rng.standard_normal(nrep)
    rep = base.copy()
    rep[rep_lag:] += 0.7 * base[: nrep - rep_lag]
    sa = self_ambiguity(rep, fs_s, max_delay_samples=128, max_doppler_hz=1500.0)
    probe = caf(rep, rep, fs_s, max_delay_samples=128, max_doppler_hz=1500.0)
    # Compared against the same mask WITHOUT self-ambiguity, so this measures
    # the self-ambiguity stage alone rather than the other exclusions with it.
    mr_base = build_detection_mask(probe)
    mr2 = build_detection_mask(probe, self_amb=sa)
    _check("self-ambiguity mask flags the illuminator's repeat lag",
           not mr2.mask[:, rep_lag].any(),
           f"lag {rep_lag} excluded, as delay 222 would have been on 2026-09-19")
    quiet = slice(50, 70)
    kept = mr2.mask[:, quiet].sum() / max(mr_base.mask[:, quiet].sum(), 1)
    _check("self-ambiguity mask leaves ordinary delay bins alone", kept > 0.8,
           f"{kept:.0%} of otherwise-eligible bins in a quiet delay range survive it")

    prof, _floor = self_ambiguity_profile(sa)
    _check("self-ambiguity profile separates illuminator structure from noise",
           prof[rep_lag] > 20 and np.median(prof) < 10,
           f"repeat lag {prof[rep_lag]:.0f} dB vs median {np.median(prof):.0f} dB")

    # Regression: the subframe notch must not eat the search space on a short
    # frame. At 261 Hz resolution an uncapped 2x-resolution notch spanned
    # +/-522 Hz and removed 8 of 11 Doppler bins.
    _check("subframe notch stays bounded at coarse Doppler resolution",
           mr_base.eligible_fraction > 0.3,
           f"{mr_base.eligible_fraction:.0%} of a {probe.magnitude.shape[0]}-bin "
           f"Doppler axis still eligible at {probe.doppler_resolution_hz:.0f} Hz resolution")
    _check("mask reports a warning when over-masked",
           MaskReport(np.zeros((4, 4), dtype=bool), {}).warning is not None)

    # --- track-before-detect --------------------------------------------------
    tbd = TrackBeforeDetect(n_frames=6, min_hits=4, snr_threshold_db=10.0)
    for _ in range(6):                      # a strong peak parked in one bin
        v = tbd.update(Detection(100, 250.0, 25.0, 3000.0, 20.0))
    _check("track-before-detect REJECTS a stationary peak", not v.confirmed, v.reason)

    # Kinematic consistency (needs frame times): a car too slow to cross 30 m
    # bins within the window is a target; a peak that HOLDS a bin long after
    # its own Doppler says it should have left is not.
    lo_t, bin_t = 1827.959e6, delay_bin_m(10e6)
    tbd_k = TrackBeforeDetect(n_frames=6, min_hits=4, snr_threshold_db=10.0)
    tbd_k.set_kinematics(lo_t, 10e6)
    for k in range(6):                      # 32 km/h car, one bin, 0.7 s frames
        v = tbd_k.update(Detection(25, 55.0, 25.0, 25 * bin_t, 4.5), t=0.7 * k)
    _check("TBD CONFIRMS a steady car that has not crossed a range bin yet", v.confirmed,
           v.reason)
    for k in range(6, 30):                  # ...but the same peak held for 20 s
        v = tbd_k.update(Detection(25, 55.0, 25.0, 25 * bin_t, 4.5), t=0.7 * k)
    _check("TBD REJECTS a peak held in one bin far longer than its Doppler allows",
           not v.confirmed, v.reason)
    tbd_k.reset()
    for k in range(6):                      # the parked 250 Hz peak, now with times
        v = tbd_k.update(Detection(100, 250.0, 25.0, 3000.0, 20.0), t=0.7 * k)
    _check("TBD with times still REJECTS a parked fast-Doppler peak", not v.confirmed,
           v.reason)
    tbd_k.reset()
    rng_t = np.random.default_rng(5)
    conf = []
    for k in range(60):                     # a real car crossing bins for 42 s
        t = 0.7 * k
        d = int(round((750.0 - 9.0 * t) / bin_t))
        v = tbd_k.update(Detection(d, 55.0 + rng_t.normal(0, 3), 25.0, d * bin_t, 4.5), t=t)
        if k >= 6:
            conf.append(v.confirmed)
    _check("TBD keeps a real car crossing bins confirmed", np.mean(conf) >= 0.9,
           f"{np.mean(conf):.0%} of frames")

    # LTE 10 ms frame lines (2026-10-02): on k x 100 Hz, only a range track
    # that migrates as its Doppler requires is a target.
    _check("migration_consistent: a held bin with one jittered frame does not 'migrate'",
           not migration_consistent([21, 20, 21, 21, 21, 21, 21], np.arange(7) * 0.2, -200.6,
                                    lo_t, 10e6)
           and migration_consistent([20, 20, 21, 21, 21, 22, 22], np.arange(7) * 0.2, -200.6,
                                    lo_t, 10e6))
    _check("lte_frame_line: on/off the k x 100 Hz lines",
           lte_frame_line(200.6, 5.0) == 2 and lte_frame_line(-301.0, 5.0) == -3
           and lte_frame_line(230.0, 5.0) == 0 and lte_frame_line(95.0, 5.0) == 0
           and lte_frame_line(3.0, 5.0) == 0 and lte_frame_line(200.6, None) == 0)
    tbd_l = TrackBeforeDetect(n_frames=6, min_hits=4, snr_threshold_db=10.0)
    tbd_l.set_kinematics(lo_t, 10e6)
    tbd_l.doppler_res_hz = 5.0
    for k in range(6):                      # parked on the +200 Hz line (the 5 ms sync)
        v = tbd_l.update(Detection(23, 200.6, 25.0, 23 * bin_t, 33.0), t=0.2 * k)
    _check("TBD REJECTS a peak parked on an LTE frame line (+200 Hz)",
           not v.confirmed and "LTE" in v.reason, v.reason)
    tbd_l.reset()
    for k, d in enumerate((20, 21, 23, 27, 20, 23)):   # hopping delays at one line Doppler
        v = tbd_l.update(Detection(d, -200.6, 25.0, d * bin_t, -33.0), t=0.2 * k)
    _check("TBD REJECTS delay-hopping peaks on one LTE frame line (used to read 'moving')",
           not v.confirmed and "LTE" in v.reason, v.reason)
    tbd_l.reset()
    for k in range(6):                      # the same steady peak OFF the line: unchanged
        v = tbd_l.update(Detection(23, 230.0, 25.0, 23 * bin_t, 38.0), t=0.2 * k)
    _check("...a steady peak OFF the lines (230 Hz) is still a slow target", v.confirmed,
           v.reason)
    tbd_l.reset()
    for k in range(6):                      # a fast car ON the +300 Hz line, migrating
        t = 0.2 * k
        d = int(round((600.0 - 49.4 * t) / bin_t))
        v = tbd_l.update(Detection(d, 300.9, 25.0, d * bin_t, 49.4), t=t)
    _check("...and a car ON a line whose range migrates as its Doppler says is confirmed",
           v.confirmed, v.reason)

    tbd.reset()
    for k in range(6):                      # a peak walking smoothly in delay+Doppler
        v = tbd.update(Detection(100 + 3 * k, 250.0 + 30 * k, 25.0, 3000.0, 20.0))
    _check("track-before-detect CONFIRMS a smoothly moving peak", v.confirmed, v.reason)

    tbd.reset()
    for k in range(6):                      # detector hopping between unrelated bins
        v = tbd.update(Detection(100 + 80 * (k % 2), 250.0, 25.0, 3000.0, 20.0))
    _check("track-before-detect REJECTS a peak jumping between bins",
           not v.confirmed, v.reason)

    tbd.reset()
    for k in range(6):                      # the +/-4000 Hz flip-flop from Trial C
        v = tbd.update(Detection(111, 4000.0 * (1 if k % 2 else -1), 25.0, 3300.0, 300.0))
    _check("track-before-detect REJECTS the Trial C +/-4000 Hz flip-flop",
           not v.confirmed, v.reason)

    # Regression: a correctly-tracked but briskly accelerating target used to
    # be rejected as "jumps between unrelated bins" because the smoothness
    # limit was an absolute 150 Hz regardless of how wide the search was.
    probe_caf = caf(ref_s, surv_s, fs_s, max_delay_samples=300, max_doppler_hz=2000.0)
    tbd_scaled = TrackBeforeDetect(n_frames=6, min_hits=4, snr_threshold_db=12.0)
    tbd_scaled.scale_to(probe_caf)
    for k in range(6):
        v = tbd_scaled.update(Detection(45 + 4 * k, 300.0 + 120 * k, 50.0, 1350.0, 25.0))
    _check("track-before-detect CONFIRMS an accelerating target on a wide search",
           v.confirmed,
           f"{v.reason}; limits scaled to {tbd_scaled.max_doppler_step:.0f} Hz / "
           f"{tbd_scaled.max_delay_step:.0f} samples per frame")
    tbd_scaled.reset()
    for k in range(6):                      # the flip-flop must STILL be rejected
        v = tbd_scaled.update(Detection(111, 2000.0 * (1 if k % 2 else -1), 50.0, 3300.0, 160.0))
    _check("...while still rejecting a full-span Doppler flip-flop", not v.confirmed, v.reason)

    # --- stationary-target test (Trial A) -------------------------------------
    def _segs(ratios, seg_s=2.0):
        return [SegmentStats(i, i * seg_s, (i + 1) * seg_s, 160.0,
                             160.0 * 10 ** (r / 20), r, 0.6)
                for i, r in enumerate(ratios)]

    quiet = [0.05, -0.04, 0.02, -0.03, 0.01, 0.00, -0.02, 0.03]
    with_target = quiet[:3] + [1.30, 1.26, 1.33] + quiet[3:]
    v = static_target_verdict(_segs(with_target), event_start_s=6.0, event_end_s=12.0)
    _check("static test CONFIRMS a clean A-B-A step", v.detected,
           f"rise {v.rise_db:+.2f} dB at {v.significance:.1f}x control scatter")
    v = static_target_verdict(_segs(quiet + quiet[:3]), event_start_s=6.0, event_end_s=12.0)
    _check("static test REJECTS a quiet capture", not v.detected, v.reason)

    # A ratio that drifts steadily with no target must not read as a detection,
    # and the drift must be called out rather than silently averaged in.
    drifting = list(np.linspace(0.0, 3.0, 15))
    v = static_target_verdict(_segs(drifting), event_start_s=16.0, event_end_s=28.0)
    _check("static test flags a drifting baseline", v.drift_warning is not None,
           f"adjacent {v.rise_db:+.2f} dB vs whole-capture {v.global_rise_db:+.2f} dB")

    # The A-B-A control is the point: a real step riding on top of a drift is
    # recovered against adjacent controls and lost against the whole record.
    riding = [d + (1.3 if 8 <= i <= 12 else 0.0) for i, d in enumerate(drifting)]
    v = static_target_verdict(_segs(riding), event_start_s=16.0, event_end_s=26.0)
    _check("static test recovers a step riding on a drift", v.detected,
           f"adjacent {v.rise_db:+.2f} dB at {v.significance:.1f}x, "
           f"whole-capture would read {v.global_rise_db:+.2f} dB at {v.global_significance:.1f}x")

    # --- Kalman tracker in bistatic range / range-rate -----------------------
    lo_k = 1827.959e6
    lam_k = C_M_S / lo_k
    _check("Doppler -> range rate: +100 Hz is excess path SHRINKING",
           abs(float(range_rate_for_doppler_m_s(100.0, lo_k)) + 100.0 * lam_k) < 1e-9
           and float(range_rate_for_doppler_m_s(100.0, lo_k)) < 0,
           f"{float(range_rate_for_doppler_m_s(100.0, lo_k)):+.2f} m/s")
    _check("range rate <-> Doppler round-trips",
           abs(float(doppler_for_range_rate_hz(range_rate_for_doppler_m_s(-73.0, lo_k), lo_k))
               + 73.0) < 1e-9)

    # A car closing at 15 m/s of bistatic range rate, seen through 30 m range
    # bins and 2 Hz of Doppler jitter, frames every 0.3 s.
    rng_k = np.random.default_rng(3)
    bin_k = delay_bin_m(10e6)
    kf = RangeDopplerKalman(lo_k, 10e6, doppler_res_hz=10.0, snr_threshold_db=10.0)
    r0, rdot = 900.0, -15.0
    raw_err, kf_err, states = [], [], []
    for k in range(60):
        t = 0.3 * k
        r_true = r0 + rdot * t
        d_bin = int(round(r_true / bin_k))
        det = Detection(d_bin, float(doppler_for_range_rate_hz(rdot, lo_k))
                        + rng_k.normal(0, 2.0), 20.0, d_bin * bin_k, 0.0)
        s = kf.update(t, det)
        states.append(s)
        if k >= 15:
            raw_err.append(det.range_m - r_true)
            kf_err.append(s.range_m - r_true)
    raw_rms = float(np.sqrt(np.mean(np.square(raw_err))))
    kf_rms = float(np.sqrt(np.mean(np.square(kf_err))))
    _check("Kalman confirms a steady target within confirm_hits frames",
           states[kf.confirm_hits - 1].status == "confirmed" and states[-1].confirmed,
           states[-1].describe())
    _check("Kalman range beats the 30 m bin quantisation by integrating Doppler",
           kf_rms < 0.5 * raw_rms, f"{kf_rms:.1f} m RMS vs {raw_rms:.1f} m raw")
    _check("Kalman range rate matches truth",
           abs(states[-1].range_rate_m_s - rdot) < 0.3,
           f"{states[-1].range_rate_m_s:+.2f} m/s vs {rdot:+.2f}")

    # One wild peak mid-track (a sync-structure bin winning a frame) must be
    # gated out, not dragged into the estimate.
    tid = states[-1].track_id
    t_next = 0.3 * 60
    wild = Detection(3, -380.0, 25.0, 3 * bin_k, 0.0)
    s = kf.update(t_next, wild)
    _check("Kalman gates out an unrelated peak on a confirmed track",
           s.gated_out and not s.associated and s.status == "coasting"
           and s.track_id == tid, f"{s.status}, NIS gate {kf.gate_chi2}")

    # Coasting ends after max_misses consecutive empty frames.
    for j in range(kf.max_misses + 1):
        s = kf.update(t_next + 0.3 * (j + 1), None)
    _check("Kalman drops a track after max_misses empty frames", s.status == "none",
           f"after {kf.max_misses + 2} consecutive misses")

    # Noise alone -- the frame peak landing anywhere in a short-range window --
    # must restart tentative tracks, never string together a confirmed one.
    kf_n = RangeDopplerKalman(lo_k, 10e6, doppler_res_hz=10.0, snr_threshold_db=10.0)
    confirmed_frames = 0
    for k in range(300):
        d = int(rng_k.integers(1, 32))
        det = Detection(d, float(rng_k.uniform(-400, 400)), 12.0, d * bin_k, 0.0)
        confirmed_frames += kf_n.update(0.3 * k, det).confirmed
    _check("Kalman never confirms a track on scattered noise peaks",
           confirmed_frames == 0, f"{confirmed_frames}/300 frames confirmed")

    # --- per-range (CFAR) floor vs the single global floor ---------------------
    # The 2026-09-28 finding in miniature: delay bins 0-10 carry a clutter
    # residual 10 dB above the rest (Doppler-spread, so no notch removes it),
    # and a real target sits at delay 20, 15 dB above ITS local background.
    rng_c = np.random.default_rng(11)
    nd, nf = 32, 40
    mag = np.abs(rng_c.standard_normal((nf, nd)) + 1j * rng_c.standard_normal((nf, nd)))
    mag[:, :11] *= 10 ** (10 / 20)
    mag[17, 20] = np.median(mag[:, 20]) * 10 ** (15 / 20)
    hot = CafResult(mag, np.linspace(-400, 400, nf), np.arange(nd), 10e6, 0.05)
    all_ok = MaskReport(np.ones((nf, nd), dtype=bool), {})
    d_glob = peak_detection(hot, all_ok, 1827.959e6, floor="global")
    d_rng = peak_detection(hot, all_ok, 1827.959e6, floor="range")
    _check("global floor: a hot clutter band out-peaks the real target",
           d_glob.delay_samples <= 10, d_glob.describe())
    _check("per-range floor: the target wins, at its local SNR",
           d_rng.delay_samples == 20 and 12 < d_rng.snr_db < 18, d_rng.describe())
    thin = np.ones((nf, nd), dtype=bool); thin[:, 5] = False; thin[:5, 5] = True
    mag_t = mag.copy(); mag_t[2, 5] = mag.max() * 100          # huge, but only 5 eligible cells
    d_thin = peak_detection(CafResult(mag_t, hot.doppler_hz, hot.delay_samples, 10e6, 0.05),
                            MaskReport(thin, {}), 1827.959e6, floor="range")
    _check("per-range floor: a column with too few eligible cells is not scored",
           d_thin.delay_samples != 5, f"peak went to delay {d_thin.delay_samples}")
    ref_g, surv_g, fs_g = _synth_pcr(n=80000, delay=61, doppler=450.0, echo_amp=0.01)
    fr_g = process_frame(ref_g, surv_g, fs_g, 1827.959e6, max_delay_samples=128,
                         max_doppler_hz=2000.0, floor="global")
    dbg = 20 * np.log10(fr_g.caf.magnitude + 1e-12)
    ig, jg = np.unravel_index(int(np.argmax(np.where(fr_g.mask.mask, dbg, -np.inf))), dbg.shape)
    legacy_snr = dbg[ig, jg] - np.median(dbg[fr_g.mask.mask])
    _check("floor='global' reproduces the original detector exactly",
           fr_g.detection.delay_samples == int(fr_g.caf.delay_samples[jg])
           and abs(fr_g.detection.snr_db - legacy_snr) < 1e-9,
           f"{fr_g.detection.snr_db:.2f} dB")

    # --- ECA-B batch length vs slow short-range targets ----------------------
    ref_b, surv_b, fs_b = _synth_pcr(n=500_000, delay=7, doppler=55.0, echo_amp=0.02)
    sr_kw = dict(max_delay_samples=32, max_doppler_hz=400.0,
                 mask_kwargs=dict(SHORT_RANGE_MASK_KWARGS))
    nb_ok = eca_b_max_batches(500_000, fs_b, SHORT_RANGE_MASK_KWARGS["zero_doppler_hz"])
    bad = process_frame(ref_b, surv_b, fs_b, 1827.959e6, n_batches=8, **sr_kw).detection
    good = process_frame(ref_b, surv_b, fs_b, 1827.959e6, n_batches=nb_ok, **sr_kw).detection
    _check("8 ECA-B batches on a 50 ms frame put a slow echo's IMAGE on top (wrong sign)",
           bad is not None and bad.doppler_hz < 0, bad.describe() if bad else "no peak")
    _check("eca_b_max_batches keeps the slow echo at its true Doppler",
           nb_ok <= 2 and good is not None and abs(good.doppler_hz - 55.0) < 15
           and good.delay_samples == 7,
           f"{nb_ok} batch(es): " + (good.describe() if good else "no peak"))
    _check("eca_b_max_batches: 1 M samples at 45 Hz -> 2 batches",
           eca_b_max_batches(1_000_000, 10e6, 45.0) == 2)

    # --- end-to-end chain -----------------------------------------------------
    ref_e, surv_e, fs_e = _synth_pcr(n=80000, delay=61, doppler=450.0, echo_amp=0.01)
    fr = process_frame(ref_e, surv_e, fs_e, lo_hz=1827.959e6, cancel="eca-b",
                       n_taps=64, n_batches=8, max_delay_samples=128, max_doppler_hz=2000.0)
    _check("end-to-end chain cancels clutter", fr.cancellation.cancellation_db > 20,
           f"{fr.cancellation.cancellation_db:.1f} dB")
    _check("end-to-end chain finds the buried echo",
           fr.detection is not None and abs(fr.detection.delay_samples - 61) <= 2,
           fr.detection.describe() if fr.detection else "no detection")

    if verbose:
        print("all pcr_dsp self-tests passed")
    return True


if __name__ == "__main__":
    run_self_tests()
