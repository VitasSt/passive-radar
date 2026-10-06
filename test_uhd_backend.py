#!/usr/bin/env python3
"""
test_uhd_backend.py -- the B210 Kintex-7 backend (uhd_radio.py) against
sim_uhd's fake `uhd` module, with no board attached.

    python3 test_uhd_backend.py            # ~2-3 min: unit checks, CLI, both GUI suites
    python3 test_uhd_backend.py --quick    # unit checks + CLI only, ~20 s

What it proves, in the order the plan asks for (CLAUDE.md, "IMPLEMENTATION
PLAN: B210 Kintex-7 support"):
  1. open_sdr("uhd:...") goes through the REAL dispatch: vendor Kintex image
     added, stock image refused, one handle per board, close() releases it.
  2. UhdRadio maps every pyadi attribute configure_rx touches, and the
     readbacks are real: 1 dB gain steps, LO residue, AGC read from the tree
     -- including the "gain_control_mode did not take" guard FIRING.
  3. Samples are scaled from left-justified sc16 to 12-bit counts, so dBFS,
     the gain targets and clip detection mean the same as on the LibreSDR.
  4. Frames are contiguous (one timed burst, checked on a sample-index ramp),
     flush/reset are no-ops, and overflows are COUNTED into the gap flags --
     per frame, and as the measured gap-free prefix of a streamed capture,
     including across chunk-file boundaries.
  5. The CLI modes run on it: doctor, sweep, gains, mapping (+ disconnect),
     coherence, livecheck, capture -> analyze; session.json records the
     board and later runs follow it.
  6. The GUI calibration wizard and the Live Radar suite run end to end on
     this backend (test_calibration.py / test_live.py with PCR_TEST_BACKEND=uhd).
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

import project_tmp
project_tmp.use("test_uhd_backend")   # temp files on the project drive, never the internal disk

import numpy as np

import bring_up as bu
import pcr_dsp as dsp
import sim_board
import sim_uhd
import uhd_radio

failures = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def quiet(fn, *a, **kw):
    """Run fn with stdout captured; returns (result, text)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **kw)
    return r, buf.getvalue()


def run_cli(argv):
    """bring_up.main() in-process (so it sees the fake uhd). Returns (exit, text)."""
    buf = io.StringIO()
    saved = sys.argv
    sys.argv = ["bring_up.py"] + argv
    code = 0
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            bu.main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    finally:
        sys.argv = saved
    return code, buf.getvalue()


def open_radio():
    return quiet(bu.open_sdr, sim_uhd.SIM_URI, 1 << 17)[0]


def unit_checks():
    S = sim_uhd.STATE
    print("\n1. Opening through the real dispatch")
    sdr = open_radio()
    check("open_sdr('uhd:...') returns a UhdRadio", isinstance(sdr, uhd_radio.UhdRadio)
          and bu.is_uhd(sdr))
    check("vendor Kintex image appended to the device args",
          f"fpga={os.environ['UHD_IMAGES_DIR']}/{uhd_radio.VENDOR_FPGA_IMAGE}" in S.last_args,
          S.last_args)
    check("host receive buffering added (num_recv_frames=512, measured fix)",
          "num_recv_frames=512" in S.last_args)
    try:
        quiet(bu.open_sdr, sim_uhd.SIM_URI, 1 << 17)
        busy = False
    except bu.BringUpError as e:
        busy = "BUSY" in str(e)
    check("a second open while one is held is refused, as UHD does", busy)
    bu.close_sdr(sdr)
    check("close_sdr releases the board", S.open_handles == 0)
    sdr = open_radio()
    check("... and it reopens", S.open_handles == 1)
    bu.close_sdr(sdr)

    try:
        quiet(bu.open_sdr, "uhd:type=b200,fpga=/x/usrp_b210_fpga.bin", 1 << 17)
        refused = False
    except bu.BringUpError as e:
        refused = "state 5" in str(e) and "replug" in str(e)
    check("the stock Spartan-6 image fails with the replug hint", refused)
    saved = os.environ["UHD_IMAGES_DIR"]
    os.environ["UHD_IMAGES_DIR"] = tempfile.mkdtemp()
    real_dirs = uhd_radio.fpga_image_dirs
    uhd_radio.fpga_image_dirs = lambda: [os.environ["UHD_IMAGES_DIR"]]
    try:
        uhd_radio.device_args_from_uri("uhd:type=b200")
        refused = False
    except FileNotFoundError:
        refused = True
    uhd_radio.fpga_image_dirs = real_dirs
    os.environ["UHD_IMAGES_DIR"] = saved
    check("no vendor image found -> refuse to open (never fall back to stock)", refused)
    check("an explicit fpga= and num_recv_frames= are kept as given",
          uhd_radio.device_args_from_uri("uhd:serial=X,fpga=/a/b.bin,num_recv_frames=64")
          == "serial=X,fpga=/a/b.bin,num_recv_frames=64")

    print("\n2. Attribute surface and real readbacks")
    sdr = open_radio()
    cfg, text = quiet(bu.configure_rx, sdr, 10e6, 10e6, 1827.959e6, 40.5, 18.0,
                      roles=dsp.DEFAULT_ROLES)
    dev = S.device
    check("sample rate / bandwidth set on both channels",
          dev.rate == {0: 10e6, 1: 10e6} and dev.bw == {0: 10e6, 1: 10e6})
    check("LO tuned on both channels, read back as int Hz",
          cfg["lo_hz"] == 1827959000 and abs(dev.freq[1] - 1827.959e6) < 1)
    check("gain readback shows the 1 dB quantisation (40.5 -> 40)",
          cfg["rx_hardwaregain_chan0_db"] == 40.0 and cfg["rx_hardwaregain_chan1_db"] == 18.0)
    check("manual gain read back from the AGC tree",
          cfg["gain_control_mode_chan0"] == "manual" and cfg["gain_control_mode_chan1"] == "manual")
    check("both channels on the RX2 port", dev.antenna == {0: "RX2", 1: "RX2"})
    check("configure_rx reports the board", cfg["backend"] == "uhd" and "B210" in text)
    check("gain controls are crossed like the board: data chan0's gain is UHD channel 1's",
          dev.gain == {0: 18.0, 1: 40.0} and sdr.rx_hardwaregain_chan0 == 40.0)
    check("an aligned open is measured and reported as aligned",
          cfg["channel_alignment"]["verdict"] == "aligned" and "channel alignment aligned" in text,
          str(cfg["channel_alignment"]["measured"]))
    sdr.gain_control_mode_chan1 = "fast_attack"
    check("an AGC mode reads back as AGC", sdr.gain_control_mode_chan1 == "fast_attack")
    S.agc_sticks = True
    try:
        quiet(bu.configure_rx, sdr, 10e6, 10e6, 1827.959e6, 40, 18, roles=dsp.DEFAULT_ROLES)
        fired = False
    except bu.BringUpError as e:
        fired = "did not take" in str(e)
    S.agc_sticks = False
    check("AGC left on -> the 'did not take' guard FIRES (impossible on sim_board)", fired)
    try:
        quiet(bu.configure_rx, sdr, 25e6, 10e6, 1827.959e6, 40, 18)
        capped = False
    except bu.BringUpError as e:
        capped = "20.0 MSPS" in str(e) and "USB 3" in str(e)
    check("B210 rate ceiling is its own measured 20 MSPS", capped)
    _, t20 = quiet(bu.configure_rx, sdr, 20e6, 20e6, 1827.959e6, 40, 18)
    check("... and 20 MSPS is accepted on it", "20.0000 MSPS" in t20)
    try:
        quiet(bu.configure_rx, sim_board.SimRadio(), 20e6, 10e6, 1827.959e6, 40, 18)
        lib_capped = False
    except bu.BringUpError as e:
        lib_capped = "10.0 MSPS" in str(e)
    check("the LibreSDR path keeps its 10 MSPS ceiling", lib_capped)
    quiet(bu.configure_rx, sdr, 10e6, 10e6, 1828.0e6, 40, 18, roles=dsp.DEFAULT_ROLES)
    del dev                       # the test must not hold the board open itself

    print("\n3. Scaling: sc16 -> 12-bit counts")
    x = np.array([32752, 32767, -32768, 16, 8, 7, -8, -9], dtype=np.int16)
    check("sc16_to_counts rounds and clips to the ADC range",
          list(uhd_radio.sc16_to_counts(x)) == [2047, 2047, -2048, 1, 1, 0, 0, -1])
    radio = sim_uhd._radio_for_test
    sdr.rx_hardwaregain_chan0, sdr.rx_hardwaregain_chan1 = 20, 20
    a0, a1 = bu.capture_samples(sdr, 200_000)
    sdr.rx_hardwaregain_chan0 = 30
    b0, b1 = bu.capture_samples(sdr, 200_000)
    lvl = lambda c: 20 * np.log10(np.sqrt(np.mean(np.abs(c) ** 2)))
    check("raising rx_hardwaregain_chan0 moves data chan0 (+10 dB), not chan1",
          abs(lvl(b0) - lvl(a0) - 10) < 0.5 and abs(lvl(b1) - lvl(a1)) < 0.5,
          f"chan0 {lvl(b0) - lvl(a0):+.1f} dB, chan1 {lvl(b1) - lvl(a1):+.1f} dB")
    sdr.rx_hardwaregain_chan0 = 40
    sdr.rx_hardwaregain_chan1 = 18
    ch0, ch1 = bu.capture_samples(sdr, 65536)
    rms_uhd = float(np.sqrt(np.mean(np.abs(ch1) ** 2)))
    ref0, ref1 = radio.frame(65536)
    rms_sim = float(np.sqrt(np.mean(np.abs(ref1) ** 2)))
    check("levels match the signal model in 12-bit counts (no x16 error)",
          abs(20 * np.log10(rms_uhd / rms_sim)) < 0.5, f"{rms_uhd:.0f} vs {rms_sim:.0f} counts")
    sdr.rx_hardwaregain_chan1 = 70
    _c0, c1 = bu.capture_samples(sdr, 65536)
    rails = np.concatenate([c1.real, c1.imag])
    clip = float(np.mean(np.abs(rails) >= 0.99 * bu.FULL_SCALE))
    check("clipping at high gain reads full scale 2047 and is detected",
          np.abs(rails).max() <= 2048 and clip > 0.01, f"{clip * 100:.1f}% clipped")
    sdr.rx_hardwaregain_chan1 = 18

    print("\n4. Contiguous frames, measured gaps")
    S.ramp = True
    n0 = len(S.commands)
    ch0, ch1 = bu.capture_samples(sdr, 2_000_000)
    cmds = S.commands[n0:]
    check("a frame is ONE timed num_done burst of exactly N",
          cmds == [("num_done", 2_000_000)], str(cmds))
    d = np.diff(ch0.real.astype(np.int64)) % 4000
    check("frame samples are contiguous (sample-index ramp has no jumps)",
          len(ch0) == 2_000_000 and np.all(d == 1))
    check("no overflow -> no gap flag", bu.rx_gap_report(sdr) == {"overflows": 0,
                                                                  "dropped_samples": 0})
    S.inject_overflow(drop=50_000, after_recvs=1)      # mid-frame
    n0 = len(S.commands)
    ch0, _ = bu.capture_samples(sdr, 1_000_000)
    rep = bu.rx_gap_report(sdr)
    check("an overflow ends the burst; the remainder is re-issued and delivered",
          len(ch0) == 1_000_000 and [c[0] for c in S.commands[n0:]] == ["num_done", "num_done"],
          str(S.commands[n0:]))
    check("... and it is COUNTED: 1 overflow, the lost samples measured from time stamps",
          rep["overflows"] == 1 and rep["dropped_samples"] >= 50_000, str(rep))
    S.late_next = 1
    lead = sdr.start_lead_s
    ch0, _ = bu.capture_samples(sdr, 100_000)
    check("a late timed command is retried with a longer lead",
          len(ch0) == 100_000 and sdr.start_lead_s == 2 * lead)
    sdr.start_lead_s = 0.0
    S.late_next = 1
    ch0, _ = bu.capture_samples(sdr, 100_000)
    check("... even from a zero lead (doubling 0 used to retry forever)",
          len(ch0) == 100_000 and sdr.start_lead_s >= uhd_radio.START_LEAD_S)
    sdr.start_lead_s = lead
    n0 = len(S.commands)
    bu.flush_rx(sdr, 17)
    check("flush_rx / reset_rx / set_kernel_buffers are no-ops (no queue to empty)",
          len(S.commands) == n0 and bu.reset_rx(sdr) is False
          and bu.set_kernel_buffers(sdr, 64) is False)
    rows = bu.raw_rx_rows(sdr)
    check("raw_rx_rows returns one buffer of capture-format rows",
          rows.dtype == bu.CAPTURE_DTYPE and len(rows) == sdr.rx_buffer_size)

    out = tempfile.mkdtemp(prefix="uhd-stream-")
    n = 3_000_000
    # 1,000,003 rows per chunk file: buffers straddle every file boundary.
    written, files, _intr, _el = quiet(bu.stream_capture, sdr, out, n, 10e6, {"x": 1},
                                       1_000_003 * bu.CAPTURE_DTYPE.itemsize,
                                       ram_limit_bytes=0)[0]
    meta = json.load(open(os.path.join(out, "capture_meta.json")))
    r = np.concatenate([np.load(os.path.join(out, f["file"]))["ch0_i"] for f in files])
    check("stream_capture: continuous stream, exact length, 3 chunk files",
          written == n and len(files) == 3 and S.commands[-2][0] == "start_cont"
          and S.commands[-1][0] == "stop_cont")
    check("contiguous ACROSS chunk-file boundaries (the dropped-carry bug is fixed)",
          np.all(np.diff(r.astype(np.int64)) % 4000 == 1))
    check("sidecar: 0 overflows, gap-free prefix = whole capture, marked measured",
          meta["overflows"] == 0 and meta["gapfree_samples_estimate"] == n
          and meta["gapfree_measured"] is True and meta["backend"] == "uhd")
    out = tempfile.mkdtemp(prefix="uhd-stream-")
    sdr.rx_buffer_size = 1 << 17
    orig = sdr.rx_rows
    calls = {"n": 0}

    def rows_with_overflow():
        calls["n"] += 1
        if calls["n"] == 6:
            S.inject_overflow(drop=123_456)
        return orig()
    sdr.rx_rows = rows_with_overflow
    quiet(bu.stream_capture, sdr, out, n, 10e6, {}, bu.EXFAT_SAFE_MAX_FILE_BYTES,
          ram_limit_bytes=0)
    sdr.rx_rows = orig
    meta = json.load(open(os.path.join(out, "capture_meta.json")))
    check("an overflow mid-capture: counted, samples lost measured, prefix ends there",
          meta["overflows"] == 1 and meta["dropped_samples"] == 123_456
          and 5 * (1 << 17) <= meta["gapfree_samples_estimate"] <= 6 * (1 << 17),
          f"{meta['overflows']} overflow, {meta['dropped_samples']} dropped, "
          f"prefix {meta['gapfree_samples_estimate']:,}")
    out = tempfile.mkdtemp(prefix="uhd-ram-")
    S.inject_overflow(drop=77_000, after_recvs=3)
    n0 = len(S.commands)
    quiet(bu.stream_capture, sdr, out, n, 10e6, {}, 1_000_003 * bu.CAPTURE_DTYPE.itemsize)
    meta = json.load(open(os.path.join(out, "capture_meta.json")))
    r = np.concatenate([np.load(os.path.join(out, f["file"]))["ch0_i"] for f in meta["files"]])
    check("RAM path (external-drive fix): one burst, no streaming, then chunk files",
          meta["capture_path"] == "ram" and meta["total_samples"] == n and len(meta["files"]) == 3
          and len(r) == n and S.commands[n0][0] == "num_done"
          and not any(c[0] == "start_cont" for c in S.commands[n0:]))
    check("RAM path counts an overflow and measures the gap-free prefix",
          meta["overflows"] == 1 and meta["dropped_samples"] >= 77_000
          and meta["gapfree_samples_estimate"] == 3 * uhd_radio.RECV_CHUNK,
          f"{meta['overflows']} ovf, {meta['dropped_samples']} dropped, prefix {meta['gapfree_samples_estimate']}")
    check("... and reports it where capture / the live burst look (stream_stats)",
          sdr.stream_stats["overflows"] == 1)
    rep_meta = dsp.load_capture(out, max_samples=1000)
    check("the capture loads through pcr_dsp.load_capture", len(rep_meta[0]) == 1000)
    S.ramp = False
    bu.close_sdr(sdr)
    check("closing mid-session leaves no handle", S.open_handles == 0)

    print("\n4b. The per-open one-sample channel slip (measured on the board)")
    radio = sim_uhd._radio_for_test
    S.slip = 1
    sdr = open_radio()
    S.slip = 0
    raw0, raw1 = uhd_radio.rows_to_complex(quiet(bu.configure_rx, sdr, 10e6, 10e6, 1828e6, 40, 40)[0]
                                           and sdr._read_raw(200_000))
    peak, frac, _r, _r0 = uhd_radio.channel_lag(raw0, raw1, 10e6)
    check("the fake reproduces the slip: raw chan0 one sample early",
          peak == -1 and abs(frac + 1) < 0.2, f"lag {peak}, {frac:+.2f}")
    al = sdr.alignment
    check("configure_rx detects it and corrects it",
          al["verdict"] == "corrected" and al["slip_samples"] == 1 and al["delay"] == [0, 1], str(al))
    c0, c1 = bu.capture_samples(sdr, 500_000)
    peak, frac, rho, _ = uhd_radio.channel_lag(c0, c1, 10e6)
    check("captured frames come out aligned (lag 0)", peak == 0 and abs(frac) < 0.2 and len(c0) == 500_000,
          f"lag {peak}, {frac:+.2f}, |rho| {rho:.2f}")
    S.ramp = True
    c0, c1 = bu.capture_samples(sdr, 300_000)
    check("... sample-exact on the ramp: chan0 == chan1 after correction",
          np.array_equal(c0, c1) and np.all(np.diff(c0.real.astype(np.int64)) % 4000 == 1))
    out = tempfile.mkdtemp(prefix="uhd-slip-")
    quiet(bu.stream_capture, sdr, out, 1_000_000, 10e6, {}, 400_003 * bu.CAPTURE_DTYPE.itemsize,
          ram_limit_bytes=0)
    meta = json.load(open(os.path.join(out, "capture_meta.json")))
    r = np.concatenate([np.load(os.path.join(out, f["file"])) for f in meta["files"]])
    check("streamed capture: aligned and contiguous across blocks and chunk files",
          len(r) == 1_000_000 and np.array_equal(r["ch0_i"], r["ch1_i"])
          and np.all(np.diff(r["ch0_i"].astype(np.int64)) % 4000 == 1))
    S.ramp = False
    _, text = quiet(bu.configure_rx, sdr, 10e6, 10e6, 1828e6, 40, 40)
    check("measured once per open, not on every configure_rx",
          sdr.alignment is al and "SLIP this open -- corrected" in text)
    bu.close_sdr(sdr)
    sdr = open_radio()
    radio.ref_connected = False
    radio.carrier_hz = 3e9                       # no common signal anywhere
    radio._cache_key = None
    cfg, text = quiet(bu.configure_rx, sdr, 10e6, 10e6, 1828e6, 40, 40)
    radio.ref_connected, radio.carrier_hz, radio._cache_key = True, sim_board.DEFAULT_CARRIER_HZ, None
    al = cfg["channel_alignment"]
    check("no common signal -> UNVERIFIED (never guessed), fallback bands tried, LO restored",
          al["verdict"] == "unverified" and len(al["tried"]) == 1 + len(uhd_radio.ALIGN_FALLBACK_LOS)
          and "UNVERIFIED" in text and sdr.rx_lo == 1828000000 and al["delay"] == [0, 0],
          f"{al['verdict']}, {len(al['tried'])} tried, LO {sdr.rx_lo}")
    bu.close_sdr(sdr)

    # A clean +1 lag is a LATE reflection on an aligned open (only chan0-early
    # slips were ever measured): never "corrected" by advancing the surveillance,
    # which would put the direct path at lag -1. Scripted per-band answers of
    # channel_lag: (peak_lag, frac_lag, rho_peak, rho_lag0).
    def aligned_with(answers):
        it, real = iter(answers), uhd_radio.channel_lag
        uhd_radio.channel_lag = lambda a, b, fs, max_lag=2: next(it)
        try:
            s_ = open_radio()
            cfg_, _ = quiet(bu.configure_rx, s_, 10e6, 10e6, 1828e6, 40, 40)
        finally:
            uhd_radio.channel_lag = real
        bu.close_sdr(s_)
        return cfg_["channel_alignment"]
    al = aligned_with([(1, 0.97, 0.55, 0.30), (1, 1.05, 0.5, 0.25)] + [(0, 0.0, 0.1, 0.1)] * 3)
    check("a clean +1 lag on two bands -> UNVERIFIED, no correction (was 'corrected' [1, 0])",
          al["verdict"] == "unverified" and al["delay"] == [0, 0], f"{al['verdict']} {al['delay']}")
    al = aligned_with([(1, 0.95, 0.5, 0.2), (-1, 2.5, 0.6, 0.1), (-1, 3.0, 0.6, 0.1),
                       (0, 0.0, 0.1, 0.1), (0, 0.0, 0.1, 0.1)])
    check("one +1 band cannot override two bands of earliest-arrival evidence (-1)",
          al["verdict"] == "corrected" and al["delay"] == [0, 1], f"{al['verdict']} {al['delay']}")
    # Shielded geometry: slipped open, surveillance mostly a reflection.
    S.slip = 1
    sdr = open_radio()
    S.slip = 0
    real_lag = uhd_radio.channel_lag
    uhd_radio.channel_lag = lambda a, b, fs, max_lag=2: (-1, 3.1, 0.55, 0.12)   # as measured
    try:
        cfg, text = quiet(bu.configure_rx, sdr, 10e6, 10e6, 1828e6, 40, 40)
    finally:
        uhd_radio.channel_lag = real_lag
    al = cfg["channel_alignment"]
    check("shielded surveillance: peak at -1 on 2 bands, phase slope spoiled -> slip still corrected",
          al["verdict"] == "corrected" and al["delay"] == [0, 1] and "earliest" in al["method"]
          and len(al["tried"]) == 2, f"{al['verdict']} via {al.get('method')}, {len(al['tried'])} bands")
    bu.close_sdr(sdr)
    sdr = open_radio()
    answers = iter([(0, 0.02, 0.8, 0.8), (-1, 2.5, 0.6, 0.1), (-1, 2.9, 0.6, 0.1), (-1, 3.0, 0.6, 0.1),
                    (-1, 3.0, 0.6, 0.1)])
    uhd_radio.channel_lag = lambda a, b, fs, max_lag=2: next(answers)
    try:
        cfg, _ = quiet(bu.configure_rx, sdr, 10e6, 10e6, 1828e6, 40, 40)
    finally:
        uhd_radio.channel_lag = real_lag
    check("... but a clean band saying 'aligned' vetoes the earliest-arrival rule",
          cfg["channel_alignment"]["verdict"] != "corrected", cfg["channel_alignment"]["verdict"])
    bu.close_sdr(sdr)
    x = np.exp(2j * np.pi * np.random.default_rng(1).random(400_000))
    geo = np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * np.fft.fftfreq(len(x)) * 0.3))
    peak, frac, _r, _r0 = uhd_radio.channel_lag(geo, x, 10e6)
    check("a 0.3-sample geometric delay reads as lag 0, i.e. is never 'corrected'",
          peak == 0 and abs(frac - 0.3) < 0.05, f"lag {peak}, frac {frac:+.2f}")


def cli_checks():
    print("\n5. CLI modes on the B210 backend (fake uhd)")
    out = tempfile.mkdtemp(prefix="uhd-cli-")
    base = ["--outdir", out]
    code, text = run_cli(["--uri", sim_uhd.SIM_URI] + base + ["doctor"])
    check("doctor: UHD import, Kintex image, device found, device opens",
          all(s in text for s in ("[OK  ] UHD import", "[OK  ] vendor FPGA image",
                                  "[OK  ] B210 found on USB", "[OK  ] UHD device opens")),
          text[-300:] if "UHD device opens" not in text else "")
    code, text = run_cli(["--uri", sim_uhd.SIM_URI] + base + ["sweep", "--lo-start", "1815e6",
                                                               "--lo-stop", "1840e6"])
    session = bu.load_session(out)
    check("sweep finds the carrier and saves the board with it",
          code == 0 and abs(session.get("lo", 0) - sim_board.DEFAULT_CARRIER_HZ) < 3e6
          and session.get("board") == "uhd" and session.get("uri") == sim_uhd.SIM_URI,
          f"exit {code}, lo {session.get('lo')}, board {session.get('board')}")
    code, text = run_cli(base + ["gains"])
    check("later modes follow the saved board without --uri",
          code == 0 and "Using board from" in text and "B210" in text)
    check("no board-mismatch warning when the session is this board's",
          "WARNING: gain0" not in text and "were measured on" not in text)
    code, text = run_cli(base + ["mapping", "--label", "base"])
    check("mapping baseline", code == 0 and "chan0 RMS" in text)
    sim_uhd._radio_for_test.ref_connected = False
    code, text = run_cli(base + ["mapping", "--label", "refoff", "--disconnected", "reference"])
    sim_uhd._radio_for_test.ref_connected = True
    session = bu.load_session(out)
    check("mapping --disconnected reference concludes and saves roles for this board",
          "CONCLUSION" in text and session.get("channel_roles", {}).get("ref_chan") == 1
          and session.get("board") == "uhd")
    code, text = run_cli(base + ["coherence", "--duration", "0.5"])
    check("coherence runs (phase PASS on the simulated coherent pair)",
          code == 0 and "VERDICT: PASS" in text, text[-200:] if code else "")
    code, text = run_cli(base + ["livecheck", "--frames", "2"])
    check("livecheck reports UHD overflows per preset, all OK",
          code == 0 and "overflows" in text
          and sum(ln.rstrip().endswith(" OK") for ln in text.splitlines()) == 5
          and "Gap-free integration presets" in text, text[-400:] if code else "")
    code, text = run_cli(base + ["capture", "--duration", "0.6", "--label", "uhd", "--force"])
    caps = [d for d in os.listdir(out) if d.startswith("capture_uhd")]
    check("capture streams to disk with 0 overflows (measured)",
          code == 0 and "0 overflows" in text and len(caps) == 1, text[-300:] if code else "")
    if caps:
        meta = json.load(open(os.path.join(out, caps[0], "capture_meta.json")))
        check("capture sidecar records the board and its roles",
              meta.get("backend") == "uhd" and meta["channel_roles"]["ref_chan"] == 1)
        code, text = run_cli(base + ["analyze", os.path.join(out, caps[0]), "--frames", "3",
                                     "--short-range", "--no-plots"])
        check("analyze reads a B210 capture", code == 0 and "frame" in text.lower(),
              text[-300:] if code else "")
    check("every CLI run released the board", sim_uhd.STATE.open_handles == 0,
          f"{sim_uhd.STATE.open_handles} handle(s) still open")
    # A session measured on the LibreSDR, used on the B210: loud warning.
    lib = tempfile.mkdtemp(prefix="uhd-cli-lib-")
    with open(os.path.join(lib, "session.json"), "w") as f:
        json.dump({"gain0": 40.5, "gain1": 18.0,
                   "channel_roles": dsp.DEFAULT_ROLES.to_dict()}, f)
    code, text = run_cli(["--uri", sim_uhd.SIM_URI, "--outdir", lib, "gains"])
    check("LibreSDR-era session used on the B210 -> warns gains/roles do not transfer",
          "were measured on the LibreSDR" in text and "MEASURED on" in text)


def gui_suites():
    print("\n6. GUI suites through the B210 backend")
    env = dict(os.environ, PCR_TEST_BACKEND="uhd")
    here = os.path.dirname(os.path.abspath(__file__))
    for script in ("test_calibration.py", "test_live.py"):
        r = subprocess.run([sys.executable, os.path.join(here, script)], env=env,
                           capture_output=True, text=True, timeout=900)
        tail = "\n".join(r.stdout.strip().splitlines()[-4:])
        check(f"{script} passes on the UHD backend", r.returncode == 0,
              "" if r.returncode == 0 else tail + r.stderr[-800:])


def main():
    radio = sim_uhd.install()
    sim_uhd._radio_for_test = radio
    try:
        unit_checks()
        cli_checks()
    finally:
        sim_uhd.uninstall()
    if "--quick" not in sys.argv:
        gui_suites()
    print()
    if failures:
        print(f"{len(failures)} FAILURE(S): " + "; ".join(failures))
        return 1
    print("test_uhd_backend: all checks passed")
    project_tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
