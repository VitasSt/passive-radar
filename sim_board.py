#!/usr/bin/env python3
"""
sim_board.py -- a simulated LibreSDR, so the hardware-facing code can be
tested with no board attached.

WHY THIS EXISTS. pcr_dsp.py is hardware-free and self-tests thoroughly, but
everything that talks to the radio -- bring_up.py's modes, the GUI's
diagnostics panels, and especially the guided calibration wizard -- could
previously only be exercised in the field. That is the worst possible place
to discover a bug, and two of the bugs found on 2026-09-20 (the calibration
wizard looping forever on the mapping step, and retry being implemented as
unbounded recursion) would have cost a field session each.

This presents the same attribute surface as `adi.ad9361`, so the REAL
open_sdr/configure_rx/capture_samples run against it unmodified -- including
the manual-gain assertion and the readback checks. Only `open_sdr` is
patched, to hand back a SimRadio instead of a network context.

WHAT IT MODELS (matching the 2026-09-19 rig):
  * chan0 = surveillance, chan1 = reference -- the confirmed wiring
  * a wideband LTE-like block at a configurable carrier, noise elsewhere
  * per-channel gain, integer ADC counts, and hard clipping at +/-2047
  * a reference antenna that can be "unplugged"
  * optionally, an illuminator whose power SWINGS from capture to capture
    (power_swing_db), as the 2026-09-30 tower did by 10-18 dB -- off by
    default, so every existing test sees the same signal as before
  * inter-channel coherence that drops when the surveillance antenna is
    turned away from the illuminator, as it does in reality
  * optionally, one moving target (add_target): an echo of the reference at
    the target's bistatic delay and Doppler, whose range follows WALL-CLOCK
    time -- as a real car's does -- so the live display's tracker sees the
    same range-vs-Doppler consistency it will in the field

Usage:
    import sim_board
    radio = sim_board.install()          # patches bring_up.open_sdr
    ...                                   # run the code under test
    radio.ref_connected = False           # simulate pulling a cable
    sim_board.uninstall()

Run directly for a self-check:  python3 sim_board.py
"""

import time

import numpy as np

import bring_up as bu

DEFAULT_CARRIER_HZ = 1828.0e6
DEFAULT_FS = 10e6
BASE_N = 1 << 21          # synthesise once, slice sequentially: keeps big
                          # captures cheap without regenerating an FFT per call


class SimRadio:
    """Quacks like adi.ad9361 for everything bring_up.py touches."""

    def __init__(self, carrier_hz=DEFAULT_CARRIER_HZ, fs=DEFAULT_FS,
                 carrier_halfwidth_hz=5e6, seed=7):
        self.carrier_hz = carrier_hz
        self.carrier_halfwidth_hz = carrier_halfwidth_hz
        self.rng = np.random.default_rng(seed)

        # --- adi.ad9361 attribute surface ---
        self.rx_enabled_channels = [0, 1]
        self.rx_buffer_size = 1 << 17
        self._sample_rate = fs
        self._rf_bandwidth = fs
        self._rx_lo = 1_842_500_000
        self._g0, self._g1 = 30.0, 50.0
        self.gain_control_mode_chan0 = "manual"
        self.gain_control_mode_chan1 = "manual"

        # --- knobs a test drives to simulate the physical world ---
        self.ref_connected = True
        self.coherent = True      # False once the surveillance antenna is turned away
        self.surv_extra_noise = 0.85   # how decorrelated it gets when turned away
        self.surv_noise = 0.0          # independent receiver noise on surveillance
        self.target = None             # set by add_target()
        self.fail_rx = 0               # next N rx() calls raise, like a dropped link
        self.power_swing_db = 0.0      # illuminator power drawn per call in [-swing, 0] dB

        self._cache_key = None
        self._cache = None
        self._pos = 0
        self._abs = 0                  # absolute sample counter: continuous Doppler phase

    def add_target(self, range_m=750.0, range_rate_m_s=-9.0, amp=0.03, t0=None):
        """A target at `range_m` of excess bistatic path, changing at
        `range_rate_m_s` (negative = approaching) from wall-clock time t0."""
        self.target = dict(range_m=float(range_m), range_rate_m_s=float(range_rate_m_s),
                           amp=float(amp), t0=time.time() if t0 is None else float(t0))
        return self.target

    def target_truth(self, t=None):
        """(range_m, doppler_hz) of the simulated target at wall time t."""
        tg = self.target
        t = time.time() if t is None else t
        r = tg["range_m"] + tg["range_rate_m_s"] * (t - tg["t0"])
        lam = 299_792_458.0 / float(self._rx_lo)
        return r, -tg["range_rate_m_s"] / lam

    # -- properties with readback, as the driver presents them ----------
    @property
    def sample_rate(self): return self._sample_rate
    @sample_rate.setter
    def sample_rate(self, v): self._sample_rate = float(v)

    @property
    def rx_rf_bandwidth(self): return self._rf_bandwidth
    @rx_rf_bandwidth.setter
    def rx_rf_bandwidth(self, v): self._rf_bandwidth = float(v)

    @property
    def rx_lo(self): return self._rx_lo
    @rx_lo.setter
    def rx_lo(self, v): self._rx_lo = int(v)

    @property
    def rx_hardwaregain_chan0(self): return self._g0
    @rx_hardwaregain_chan0.setter
    def rx_hardwaregain_chan0(self, v): self._g0 = float(v)

    @property
    def rx_hardwaregain_chan1(self): return self._g1
    @rx_hardwaregain_chan1.setter
    def rx_hardwaregain_chan1(self, v): self._g1 = float(v)

    # -- signal generation ----------------------------------------------
    def _base(self):
        """Band-limited noise: strong inside the carrier block, weak outside.

        Scaled by a FIXED constant, never per-frame RMS. Normalising each LO
        step to unit RMS would erase exactly the in-band/out-of-band contrast
        `sweep` looks for, and every LO would look identical -- a mistake that
        made the first version of this simulator report "no carrier found".
        """
        if self._cache_key != self._rx_lo:
            f = np.fft.fftfreq(BASE_N, d=1 / self._sample_rate) + self._rx_lo
            spec = (self.rng.standard_normal(BASE_N)
                    + 1j * self.rng.standard_normal(BASE_N))
            spec[np.abs(f - self.carrier_hz) < self.carrier_halfwidth_hz] *= 40
            x = np.fft.ifft(spec) * np.sqrt(BASE_N) / 40.0
            noise = (self.rng.standard_normal(BASE_N)
                     + 1j * self.rng.standard_normal(BASE_N)) / np.sqrt(2)
            self._cache_key, self._cache = self._rx_lo, (x, noise)
            self._pos = 0
        return self._cache

    def frame(self, n):
        """n samples on each channel, as (chan0, chan1) = (surveillance, reference)."""
        n = int(n)
        base, indep = self._base()
        if n > BASE_N:
            reps = int(np.ceil(n / BASE_N))
            base, indep = np.tile(base, reps), np.tile(indep, reps)
            sl = slice(0, n)
            idx = np.arange(n) % BASE_N
        else:
            # Sequential, wrapping: consecutive rx() calls return a continuous
            # stream, so a phase-coherence fit across buffers is meaningful.
            if self._pos + n > BASE_N:
                self._pos = 0
            sl = slice(self._pos, self._pos + n)
            idx = np.arange(self._pos, self._pos + n)
            self._pos += n
        n0 = self._abs
        self._abs += n

        ref = base[sl]
        if self.power_swing_db > 0:          # the tower's load-driven power swing
            ref = ref * 10 ** (self.rng.uniform(-self.power_swing_db, 0.0) / 20)
        surv = ref if self.coherent else (
            np.sqrt(max(0.0, 1 - self.surv_extra_noise ** 2)) * ref
            + self.surv_extra_noise * indep[sl])
        if self.surv_noise:
            surv = surv + self.surv_noise * np.roll(indep[sl], 7919)
        if self.target is not None:
            r_m, fd = self.target_truth()
            d = int(round(r_m / (299_792_458.0 / self._sample_rate)))
            if d >= 0:
                ph = np.exp(2j * np.pi * fd * (n0 + np.arange(n)) / self._sample_rate)
                surv = surv + self.target["amp"] * base[(idx - d) % BASE_N] * ph
        if not self.ref_connected:
            # Antenna off: just receiver noise, ~1 count RMS at gain 18 (the
            # B210 read -61 dBFS with RX1 unplugged) -- never exact zeros.
            ref = indep[sl] * 0.03

        def to_counts(x, gain_db):
            # Integers, like a real ADC (and complex64, like the B210 and
            # LibreSDR read paths), so an int16 recording holds exactly the
            # samples the live path processed. Unrounded floats let replay
            # differ from live by ~1e-4 in coherence and flip near-tie peaks.
            scale = 10 ** ((gain_db - 40.0) / 20) * 300
            y = x * scale
            out = np.empty(len(y), dtype=np.complex64)
            out.real = np.clip(np.round(y.real), -bu.FULL_SCALE, bu.FULL_SCALE)
            out.imag = np.clip(np.round(y.imag), -bu.FULL_SCALE, bu.FULL_SCALE)
            return out

        # chan0 = surveillance, chan1 = reference -- the confirmed wiring
        return to_counts(surv, self._g0), to_counts(ref, self._g1)

    def rx(self):
        """One buffer, so the real bring_up.capture_samples loop drives this."""
        if self.fail_rx > 0:
            self.fail_rx -= 1
            raise OSError("simulated broken pipe")
        return list(self.frame(self.rx_buffer_size))


_saved_open_sdr = None


def install(**kwargs):
    """Patch bring_up.open_sdr to return a SimRadio. Returns the radio."""
    global _saved_open_sdr
    radio = SimRadio(**kwargs)
    if _saved_open_sdr is None:
        _saved_open_sdr = bu.open_sdr
    bu.open_sdr = lambda uri, buffer_size: (
        setattr(radio, "rx_buffer_size", int(buffer_size)) or radio)
    return radio


def uninstall():
    global _saved_open_sdr
    if _saved_open_sdr is not None:
        bu.open_sdr = _saved_open_sdr
        _saved_open_sdr = None


def _self_check():
    import pcr_dsp as dsp
    print("sim_board self-check")
    radio = install()
    try:
        sdr = bu.open_sdr("ip:sim", 1 << 17)
        cfg = bu.configure_rx(sdr, DEFAULT_FS, DEFAULT_FS, DEFAULT_CARRIER_HZ,
                              40.5, 18.0, roles=dsp.DEFAULT_ROLES)
        assert cfg["gain_control_mode_chan0"] == "manual"
        print("  ok   the real configure_rx drives it, manual gain asserted")

        # carrier is visible only near the injected frequency
        levels = {}
        for lo in (1810e6, DEFAULT_CARRIER_HZ, 1870e6):
            sdr.rx_lo = int(lo)
            c0, _ = bu.capture_samples(sdr, 65536)
            levels[lo] = float(np.sqrt(np.mean(np.abs(c0) ** 2)))
        assert levels[DEFAULT_CARRIER_HZ] > 10 * levels[1810e6]
        print(f"  ok   carrier visible only in band "
              f"({levels[DEFAULT_CARRIER_HZ]:.0f} vs {levels[1810e6]:.0f} counts)")

        sdr.rx_lo = int(DEFAULT_CARRIER_HZ)
        ch0, ch1 = bu.capture_samples(sdr, 200000)
        ref, surv = dsp.DEFAULT_ROLES.split(ch0, ch1)
        coh_hi = dsp.coherence(ref, surv, fs=DEFAULT_FS).value
        radio.coherent = False
        ch0, ch1 = bu.capture_samples(sdr, 200000)
        ref, surv = dsp.DEFAULT_ROLES.split(ch0, ch1)
        coh_lo = dsp.coherence(ref, surv, fs=DEFAULT_FS).value
        assert coh_hi > 0.9 and coh_lo < coh_hi
        print(f"  ok   coherence drops when the surveillance antenna turns away "
              f"({coh_hi:.3f} -> {coh_lo:.3f})")

        radio.coherent = True
        radio.ref_connected = False
        ch0, ch1 = bu.capture_samples(sdr, 65536)
        r0 = 20 * np.log10(np.sqrt(np.mean(np.abs(ch0) ** 2)) / bu.FULL_SCALE)
        r1 = 20 * np.log10(np.sqrt(np.mean(np.abs(ch1) ** 2)) / bu.FULL_SCALE)
        assert r1 < r0 - 20
        print(f"  ok   unplugging the reference drops chan1 ({r1:.0f} vs {r0:.0f} dBFS)")

        radio.ref_connected = True
        sdr.rx_hardwaregain_chan1 = 70.0
        _c0, c1 = bu.capture_samples(sdr, 65536)
        clip = np.mean(np.abs(np.concatenate([c1.real, c1.imag])) >= 0.99 * bu.FULL_SCALE)
        assert clip > 0
        print(f"  ok   high gain clips the ADC ({clip*100:.1f}% of samples)")
        # The 2026-09-30 trap: a tower whose power swings. A gain tuned on one
        # quiet 13 ms buffer clips at the loud moments; tuned on the level
        # survey's worst case, it does not.
        sdr.rx_hardwaregain_chan1 = 30.0
        radio.power_swing_db = 15.0
        singles = [bu.level_survey(sdr, 65536, captures=1, spacing_s=0)[0][1] for _ in range(12)]
        quiet = min(singles, key=lambda lv: lv["peak_dbfs"])
        sdr.rx_hardwaregain_chan1 = bu.recommend_gain(30.0, quiet)
        clip_single = bu.level_survey(sdr, 65536, captures=12, spacing_s=0)[0][1]["clip_pct"]
        sdr.rx_hardwaregain_chan1 = 30.0
        survey = bu.level_survey(sdr, 65536, captures=12, spacing_s=0)[0][1]
        sdr.rx_hardwaregain_chan1 = bu.recommend_gain(30.0, survey)
        after = bu.level_survey(sdr, 65536, captures=12, spacing_s=0)[0][1]
        radio.power_swing_db = 0.0
        assert survey["swing_db"] > 8 and clip_single > 0 and after["clip_pct"] == 0, \
            (survey["swing_db"], clip_single, after)
        print(f"  ok   swinging tower ({survey['swing_db']:.0f} dB): gain from one quiet buffer "
              f"clips ({clip_single:.2f}%), from the level survey it does not "
              f"(worst peak {after['peak_dbfs']:+.1f} dBFS)")
        print("sim_board self-check passed")
    finally:
        uninstall()


if __name__ == "__main__":
    _self_check()
