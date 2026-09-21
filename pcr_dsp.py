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
import json
import os
from collections import deque

import numpy as np
from scipy import linalg as _linalg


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
    A = np.fft.fft(a[:n], n_fft)
    B = np.fft.fft(b[:n], n_fft)
    return np.fft.ifft(A * np.conj(B))[:max_lag]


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
    fwd = xcorr_lags(surv[:n], ref[:n], probe)
    rev = xcorr_lags(ref[:n], surv[:n], probe)
    norm = np.sqrt(np.sum(np.abs(ref[:n]) ** 2) * np.sum(np.abs(surv[:n]) ** 2))
    if norm <= 0:
        return CoherenceResult(0.0, 0, max_lag, 0.0, 0)
    mags = np.concatenate([np.abs(rev[:0:-1]), np.abs(fwd)]) / norm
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
    R = np.fft.fft(ref[:n], n_fft)
    S = np.fft.fft(surv[:n], n_fft)
    c = np.fft.ifft(R * np.conj(R))[:n_taps]     # c[m] = sum_k ref[k] conj(ref[k-m])
    d = np.fft.ifft(S * np.conj(R))[:n_taps]     # d[m] = sum_k surv[k] conj(ref[k-m])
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
    for b in range(n_batches):
        lo, hi = edges[b], edges[b + 1]
        r, s = ref[lo:hi], surv[lo:hi]
        gram, rhs = _gram_and_rhs(r, s, n_taps)
        w = _solve_regularised(gram, rhs, reg)
        residual[lo:hi] = s - np.convolve(r, w)[: hi - lo]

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
        R = np.fft.fft(r, n_fft)
        c = np.fft.ifft(R * np.conj(R))[:max_delay]   # autocorrelation, all candidate lags

        active = []
        w = np.zeros(0, dtype=np.complex128)
        residual = s.copy()
        for _ in range(int(n_iter)):
            score = np.abs(np.fft.ifft(np.fft.fft(residual, n_fft) * np.conj(R))[:max_delay])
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
            rhs = np.fft.ifft(np.fft.fft(s, n_fft) * np.conj(R))[idx]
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
    Doppler span and then FFT'd once per delay. That is ~30x less arithmetic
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

    # x[d, block] = decimated surv[n]*conj(ref[n-d]); looped over d to keep peak
    # memory at one frame rather than (n_delay x frame), which for 300 delays on
    # a 200 k frame would be ~1 GB.
    acc = np.empty((d_max, n_blocks), dtype=np.complex128)
    s_win = surv[d_max - 1: d_max - 1 + used]
    for d in range(d_max):
        start = d_max - 1 - d
        prod = s_win * np.conj(ref[start:start + used])
        acc[d] = prod.reshape(n_blocks, decim).sum(axis=1)

    spec = np.fft.fftshift(np.fft.fft(acc, axis=1), axes=1)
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
        harmonics = np.arange(1, int(np.abs(dop).max() / subframe_rate_hz) + 1) * subframe_rate_hz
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


def peak_detection(caf_res, mask_report, lo_hz):
    """Strongest eligible bin plus its SNR above the eligible-bin median floor."""
    mag = caf_res.magnitude
    mask = mask_report.mask
    if not mask.any():
        return None
    db = 20 * np.log10(mag + 1e-12)
    eligible = np.where(mask, db, -np.inf)
    i, j = np.unravel_index(int(np.argmax(eligible)), db.shape)
    floor = float(np.median(db[mask]))
    vel = caf_res.velocity_m_s(lo_hz) if lo_hz else np.zeros_like(caf_res.doppler_hz)
    return Detection(
        delay_samples=int(caf_res.delay_samples[j]),
        doppler_hz=float(caf_res.doppler_hz[i]),
        snr_db=float(db[i, j] - floor),
        range_m=float(caf_res.delay_samples[j] * C_M_S / caf_res.fs),
        velocity_m_s=float(vel[i]),
    )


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
                 min_delay_span=2.0, min_doppler_span=40.0):
        self.n_frames = int(n_frames)
        self.min_hits = int(min_hits)
        self.snr_threshold_db = float(snr_threshold_db)
        self.max_delay_step = float(max_delay_step)
        self.max_doppler_step = float(max_doppler_step)
        self.min_delay_span = float(min_delay_span)
        self.min_doppler_span = float(min_doppler_span)
        self.history = deque(maxlen=self.n_frames)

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
        return self

    def reset(self):
        self.history.clear()

    def update(self, detection):
        """Feed one frame's peak (or None if there wasn't one) and re-evaluate."""
        self.history.append(detection)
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

        d_step = np.abs(np.diff(delays)).max() if len(delays) > 1 else 0.0
        f_step = np.abs(np.diff(dopps)).max() if len(dopps) > 1 else 0.0
        if d_step > self.max_delay_step or f_step > self.max_doppler_step:
            return TrackVerdict(False, f"peak jumps between unrelated bins "
                                       f"({d_step:.0f} samples, {f_step:.0f} Hz between frames)",
                                len(hits), n_frames, delay_span, doppler_span)

        if delay_span < self.min_delay_span and doppler_span < self.min_doppler_span:
            return TrackVerdict(False, f"peak is stationary ({delay_span:.0f} samples, "
                                       f"{doppler_span:.0f} Hz of movement) -- illuminator "
                                       "structure or static clutter, not a target",
                                len(hits), n_frames, delay_span, doppler_span)

        return TrackVerdict(True, f"{len(hits)}/{n_frames} frames, moving smoothly "
                                  f"({delay_span:.0f} samples, {doppler_span:.0f} Hz)",
                            len(hits), n_frames, delay_span, doppler_span)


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


def process_frame(ref, surv, fs, lo_hz, *, cancel="eca-b", n_taps=64, n_batches=8,
                  clean_iters=32, max_delay_samples=300, max_doppler_hz=4000.0,
                  self_amb=None, mask_kwargs=None):
    """One frame, start to finish: coherence -> cancellation -> CAF -> mask -> peak.

    `cancel` is "eca-b", "clean", or None. Cancellation runs on the
    surveillance channel only; the reference channel is left alone because it
    is the model, not the thing being cleaned.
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

    caf_res = caf(ref, surv_clean, fs, max_delay_samples, max_doppler_hz)
    mask = build_detection_mask(caf_res, self_amb=self_amb, **(mask_kwargs or {}))
    det = peak_detection(caf_res, mask, lo_hz)
    return FrameResult(coh, canc, caf_res, mask, det)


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
