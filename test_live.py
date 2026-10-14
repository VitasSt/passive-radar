#!/usr/bin/env python3
"""
test_live.py -- drive the Live Radar tab end to end against sim_board, with a
simulated car, no radio attached.

    python3 test_live.py

What it proves, in the order a field day uses it:
  1. Short range mode applies the ECA-B batch cap (the old 8 batches turned a
     closing car's Doppler into a receding one).
  2. Streaming with a moving target: the frame peak lands on the car, and
     the Kalman track confirms at the true bistatic range and Doppler SIGN.
  3. Field recording: raw I/Q frames, frames.jsonl, event marks, and a
     contiguous burst capture with the marks made during it in its sidecar.
  4. The recording is readable by pcr_dsp.load_capture (so by `analyze`),
     and REPLAYS through the same tab, reproducing the track.

Drives the UI from the Tk main thread via after(), like test_calibration.py.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import project_tmp
project_tmp.use("test_live")          # temp files on the project drive, never the internal disk
os.environ.setdefault("PCR_WEBCAM_SOURCE", "testsrc")   # the webcam records ffmpeg's test pattern, never the real camera

import numpy as np

import pcr_dsp as dsp
import sim_board

# PCR_TEST_BACKEND=uhd runs the same test through the B210 backend: the real
# open_sdr -> uhd_radio.UhdRadio path over sim_uhd's fake `uhd` module
# (test_uhd_backend.py does this). Default: sim_board, as before.
if os.environ.get("PCR_TEST_BACKEND") == "uhd":
    import sim_uhd as SIM
    URI = SIM.SIM_URI
else:
    SIM, URI = sim_board, None
RADIO = SIM.install()
RADIO.surv_noise = 0.3

import radar_gui as gui   # noqa: E402 -- must follow install(); it reads bu at import

HERE = os.path.dirname(os.path.abspath(__file__))

# The real radar_gui.main() on sim_board, writing into argv[1]: signalled from
# outside by section 7 (Ctrl+C in the Terminal = SIGINT, closing it = SIGHUP).
SIG_CHILD = r"""
import os, sys
outdir, here = sys.argv[1], sys.argv[2]
sys.path.insert(0, here)
os.chdir(here)
import sim_board
sim_board.install()
import radar_gui as gui
_init = gui.App.__init__
def init(self):
    _init(self)
    self.cfg.outdir = outdir          # never captures/
    self.cfg.lo = 1828.0e6
    self.withdraw()
gui.App.__init__ = init
sys.argv = ["radar_gui.py", "--no-supervise", "--live", "--label", "sig", "--cpi-ms", "50"]
gui.main()
"""

TARGET_RANGE_M = 750.0
TARGET_RDOT = -9.0        # closing at 32 km/h of bistatic range rate -> +55 Hz
RUN_S = 16.0

failures = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_live(app, tab, script, timeout):
    """Run the tab until it stops, firing `script` actions at their times."""
    t0 = time.time()
    fired = set()
    state = {"done": False}

    def tick():
        el = time.time() - t0
        for i, (at, action) in enumerate(script):
            if i not in fired and el >= at:
                fired.add(i)
                action()
        running = tab.worker is not None and tab.worker.is_alive()
        if el > 2 and not running and tab.session is None:
            state["done"] = True
            app.quit()
            return
        if el > timeout:
            print("TIMEOUT")
            app.quit()
            return
        app.after(100, tick)

    app.after(100, tick)
    app.mainloop()
    return state["done"]


def main():
    outdir = tempfile.mkdtemp(prefix="pcr-livetest-")
    app = gui.App()
    app.withdraw()
    app.cfg.outdir = outdir
    if URI:
        app.cfg.uri = URI
    app.cfg.lo = 1828.0e6          # the simulator's carrier
    tab = app.live_tab
    print(f"outdir {outdir}")

    # --- 1. short range mode ------------------------------------------------
    print("\nShort range mode")
    check("GUI opens in short-range mode (cars are the target class)",
          tab.short_range_var.get() and tab.param_vars["max_delay_samples"].get() == "32")
    check("default integration is 200 ms: 2 M samples, raw I/Q every 4th frame, 4 batches",
          tab.param_vars["frame_len"].get() == "2000000" and tab.record_every_var.get() == "4"
          and tab.param_vars["batches"].get() == "4")
    # The checks below were written for 50 ms frames; section 2c covers 200 ms.
    tab.cpi_var.set("50 ms (20 Hz)")
    tab._on_cpi()
    tab.on_burst()
    check("burst shortcut does nothing with no session running", tab.control.burst is None)
    tab.short_range_var.set(True)
    tab._on_short_range_toggle()
    g = tab.param_vars
    check("toggle rewrites the search window",
          g["max_doppler_hz"].get() == "400" and g["max_delay_samples"].get() == "32")
    check("toggle caps ECA-B batches for a 500 k frame at 1", g["batches"].get() == "1",
          f"batches = {g['batches'].get()}")
    check("toggle shows the geometry note (was an AttributeError)",
          "clutter notch" in tab.short_range_note.cget("text"))
    g["batches"].set("8")
    p = tab._read_params()
    check("Start re-applies the cap if the field was edited back up",
          p["batches"] == 1 and g["batches"].get() == "1")

    # --- 2+3. live with a car, marks and a burst -----------------------------
    print(f"\nStreaming {RUN_S:.0f} s with a simulated car "
          f"({TARGET_RANGE_M:.0f} m, {TARGET_RDOT:+.0f} m/s of range rate)")
    tab.label_var.set("simcar")
    RADIO.add_target(TARGET_RANGE_M, TARGET_RDOT, amp=0.03)
    tab.burst_var.set("1")
    # The max-hold is saved during the session, not only on stop: a process
    # that dies (2026-10-02, UHD abort on a USB drop) never reaches close().
    gui.LiveStreamWorker.MAXHOLD_SAVE_S = 0.5
    mid = {}
    script = [
        (0.0, tab.on_start),
        (3.0, lambda: tab.on_mark("TARGET IN")),
        (4.5, lambda: mid.update(maxhold=tab.session is not None and os.path.exists(
            os.path.join(tab.session.dir, "maxhold.npz")))),
        (5.0, tab.on_burst),
        (5.3, lambda: (tab.note_var.set("during burst"), tab.on_mark())),
        (6.0, lambda: setattr(RADIO, "fail_rx", 2)),      # the link drops, twice
        (RUN_S, tab.on_stop),
    ]
    ok = run_live(app, tab, script, timeout=RUN_S + 60)
    check("live session ran and stopped cleanly", ok)
    check("max-hold already on disk mid-session (survives a crash)", mid.get("maxhold"))

    sessions = [d for d in os.listdir(outdir) if d.startswith("live_")]
    check("one live session directory, named with the label",
          len(sessions) == 1 and sessions[0].endswith("_simcar"), str(sessions))
    sdir = os.path.join(outdir, sessions[0])
    frames = read_jsonl(os.path.join(sdir, "frames.jsonl"))
    events = read_jsonl(os.path.join(sdir, "events.jsonl"))
    cam_dir = os.path.join(sdir, "camera")
    cam_files = sorted(f for f in os.listdir(cam_dir) if f.endswith(".mkv")) \
        if os.path.isdir(cam_dir) else []
    cam_meta = (json.load(open(os.path.join(cam_dir, "camera_meta.json")))
                if os.path.exists(os.path.join(cam_dir, "camera_meta.json")) else {})
    run0 = (cam_meta.get("runs") or [{}])[0]
    check("webcam recorded into <session>/camera/ and was stopped with the session",
          cam_files and run0.get("stopped") == "stopped with the session"
          and run0["t_stop_unix"] - run0["t_start_unix"] > RUN_S - 4,
          f"{cam_files}; {run0}")
    cev = [e["text"] for e in events if e["text"].startswith("webcam")]
    check("the session log says when the webcam started and stopped",
          any(t.startswith("webcam recording started") for t in cev)
          and any(t.startswith("webcam stopped") for t in cev), str(cev))
    print(f"  {len(frames)} frames processed; median {np.median([f['proc_ms'] for f in frames]):.0f} ms "
          "processing per frame")
    check("frames processed", len(frames) >= 8, f"{len(frames)}")

    truth_r, truth_fd = RADIO.target_truth(RADIO.target["t0"] + 0.0)
    late = [f for f in frames if f["t_rel"] > 4.0 and f["det"]]
    on_target = [f for f in late if f["det"]["doppler_hz"] > 0
                 and abs(f["det"]["doppler_hz"] - truth_fd) < 20]
    check("frame peak sits on the car's Doppler with the correct SIGN",
          len(on_target) >= 0.8 * len(late), f"{len(on_target)}/{len(late)} frames")

    kf_last = frames[-1]["kf"]
    r_true_end = TARGET_RANGE_M + TARGET_RDOT * (frames[-1]["t_unix"] - RADIO.target["t0"])
    check("Kalman track confirmed", kf_last["status"] in ("confirmed", "coasting"),
          kf_last["status"])
    check("Kalman range within one delay bin of truth",
          kf_last["range_m"] is not None and abs(kf_last["range_m"] - r_true_end) < 30,
          f"{kf_last['range_m']:.0f} m vs {r_true_end:.0f} m true")
    check("Kalman range rate matches truth (closing)",
          abs(kf_last["range_rate_m_s"] - TARGET_RDOT) < 1.0,
          f"{kf_last['range_rate_m_s']:+.2f} m/s vs {TARGET_RDOT:+.2f}")
    tbd_hits = sum(f["tbd"]["confirmed"] for f in late)
    check("track-before-detect lights TARGET on the car", tbd_hits >= 0.5 * len(late),
          f"{tbd_hits}/{len(late)} frames; last: {frames[-1]['tbd']['reason']}")

    check("always-visible TARGET row shows the detector state",
          tab.target_mini_var.get() in ("TARGET", "clear")
          and "Kalman" in tab.det_line_var.get(), tab.det_line_var.get()[:70])

    errs = [e for e in events if e["text"].startswith("capture error")]
    recon = [e for e in events if e["text"] == "reconnected"]
    after = [f for f in frames if errs and f["t_rel"] > errs[-1]["t_rel"]]
    if URI:
        # On the B210 configure_rx itself reads the radio (the channel-slip
        # check), so an injected error can also hit a reconnect attempt, which
        # then retries: require recovery, not one reconnect per error.
        last_err = errs[-1]["t_rel"] if errs else None
        check("a dropped link reconnects instead of ending the session",
              len(errs) >= 1 and recon and recon[-1]["t_rel"] >= last_err and len(after) >= 3,
              f"{len(errs)} errors, {len(recon)} reconnects, {len(after)} frames after")
    else:
        check("a dropped link reconnects instead of ending the session",
              len(errs) >= 1 and len(recon) == len(errs) and len(after) >= 3,
              f"{len(errs)} errors, {len(recon)} reconnects, {len(after)} frames after")

    texts = [e["text"] for e in events]
    check("event marks logged", "TARGET IN" in texts and "during burst" in texts, str(texts))
    check("burst start/end logged", sum(e["kind"] == "burst" for e in events) == 2)

    # the raw I/Q recording reads back through the standard loader
    meta = json.load(open(os.path.join(sdir, "capture_meta.json")))
    rec_frames = meta["frames"]
    check("raw I/Q recorded for every live frame", len(rec_frames) == len(frames),
          f"{len(rec_frames)} recorded / {len(frames)} processed")
    check("sidecar marks the recording non-contiguous with its frame length",
          meta["contiguous"] is False and meta["frame_len"] == 500_000)
    k = len(rec_frames) // 2
    ch0, ch1, _ = dsp.load_capture(sdir, max_samples=meta["frame_len"],
                                   offset=rec_frames[k]["offset"])
    check("load_capture reads a recorded frame back", len(ch0) == meta["frame_len"]
          and float(np.abs(ch0).mean()) > 1.0)

    bursts = [d for d in os.listdir(outdir) if d.startswith("burst_")]
    check("burst capture directory written", len(bursts) == 1, str(bursts))
    if bursts:
        bdir = os.path.join(outdir, bursts[0])
        bmeta = json.load(open(os.path.join(bdir, "capture_meta.json")))
        check("burst is 1 s contiguous", bmeta["total_samples"] == 10_000_000,
              f"{bmeta['total_samples']:,} samples")
        check("mark made during the burst is in its sidecar, capture-relative",
              any(e["text"] == "during burst" and 0 <= e["t_rel"] <= 1.5
                  for e in bmeta.get("events", [])), str(bmeta.get("events")))
        check("burst sidecar links back to the live session",
              bmeta.get("live_session") == sessions[0])

    # --- 4. replay the live recording through the same tab -------------------
    print("\nReplaying the recording")
    RADIO.target = None               # proves replay reads disk, not the radio
    tab.param_vars["frame_len"].set("123")          # replay must override this
    ok = run_live(app, tab, [(0.0, lambda: tab.on_replay(sdir))], timeout=RUN_S + 60)
    check("replay ran to the end and stopped", ok)
    check("replay restored the recorded frame length",
          tab.param_vars["frame_len"].get() == "500000")
    rdirs = os.listdir(os.path.join(outdir, "replays"))
    rframes = read_jsonl(os.path.join(outdir, "replays", rdirs[0], "frames.jsonl"))
    check("replay processed every recorded frame", len(rframes) == len(rec_frames),
          f"{len(rframes)} / {len(rec_frames)}")
    same = sum(1 for a, b in zip(frames, rframes)
               if a["det"] and b["det"] and a["det"]["delay"] == b["det"]["delay"]
               and abs(a["det"]["doppler_hz"] - b["det"]["doppler_hz"]) < 1e-6)
    check("replay reproduces the live peaks exactly", same == len(frames),
          f"{same}/{len(frames)}")
    check("replay reproduces the track detector exactly",
          all(a.get("tracks", []) == b.get("tracks", []) for a, b in zip(frames, rframes)),
          f"{sum(bool(a.get('tracks')) for a in frames)} live frames with tracks")
    check("replay reproduces the Kalman track",
          rframes[-1]["kf"]["status"] == frames[-1]["kf"]["status"]
          and abs(rframes[-1]["kf"]["range_m"] - frames[-1]["kf"]["range_m"]) < 1e-6)
    check("a replay does not film anything",
          not os.path.exists(os.path.join(outdir, "replays", rdirs[0], "camera")))
    check("replay did not write raw I/Q again",
          not os.path.exists(os.path.join(outdir, "replays", rdirs[0], "capture_meta.json")))

    # --- 2c. the 200 ms default with the simulated car --------------------------
    print("\n200 ms integration (the default) with the simulated car")
    tab.cpi_var.set("200 ms (5 Hz)")
    tab._on_cpi()
    tab.label_var.set("cpi200")
    # 14 m/s closing = +85 Hz: clear of the track detector's 55 Hz floor (the
    # 9 m/s car of the other sections sits exactly on it).
    RADIO.add_target(TARGET_RANGE_M, -14.0, amp=0.03)
    seen = {}
    ok = run_live(app, tab, [(0.0, tab.on_start),
                             (8.5, lambda: seen.update(mini=tab.tracks_mini_var.get(),
                                                       line=tab.det_line_var.get())),
                             (9.0, tab.on_stop)], timeout=60)
    cdir = os.path.join(outdir, [d for d in os.listdir(outdir) if d.endswith("_cpi200")][0])
    cfr = read_jsonl(os.path.join(cdir, "frames.jsonl"))
    cev = [e["text"] for e in read_jsonl(os.path.join(cdir, "events.jsonl"))]
    late = [f for f in cfr if f["t_rel"] > 3 and f["det"]]
    fd_true = RADIO.target_truth()[1]
    check("200 ms frames run and are logged", ok and len(cfr) >= 5, f"{len(cfr)} frames")
    check("raw I/Q recorded for every 4th frame only",
          [f["i"] for f in cfr if f["iq_file"]] == [f["i"] for f in cfr if f["i"] % 4 == 0])
    if URI:
        check("B210 frame set-up is logged (one timed burst per frame, no queue)",
              any(t.startswith("radio: B210") and "burst" in t for t in cev),
              str([t for t in cev if t.startswith("radio")]))
        check("B210 channel-alignment verdict is logged in the session",
              any(t.startswith("channel alignment: aligned") for t in cev),
              str([t for t in cev if "alignment" in t]))
        check("B210 frames carry UHD's measured overflow count, and none overflowed",
              all(f.get("overflows") == 0 and not f["gap_risk"] for f in cfr))
    else:
        check("radio queue set-up is logged (sim has no libiio buffer: flush mode)",
              any(t.startswith("radio queue:") and "flush" in t for t in cev),
              str([t for t in cev if "queue" in t]))
    check("every frame carries a gap-risk flag and read rate",
          all("gap_risk" in f and f["read_msps"] for f in cfr))
    check("5 Hz Doppler cells put the car within one cell of its true Doppler",
          len(late) > 0 and all(abs(f["det"]["doppler_hz"] - fd_true) <= 5.5 for f in late),
          f"{[round(f['det']['doppler_hz'], 1) for f in late]} vs {fd_true:.1f} Hz")
    late_c = [f for f in cfr if f["t_rel"] > 4.0]
    on_car = [f for f in late_c
              if any(abs(t["doppler_hz"] - fd_true) <= 15 for t in f.get("tracks", []))]
    check("track detector (Live tab) follows the car at 200 ms frames, correct Doppler sign",
          late_c and len(on_car) >= 0.7 * len(late_c) and fd_true > 0,
          f"{len(on_car)}/{len(late_c)} frames, car at {fd_true:+.0f} Hz")
    t_end = [t for t in cfr[-1].get("tracks", []) if abs(t["doppler_hz"] - fd_true) <= 15]
    r_true = TARGET_RANGE_M - 14.0 * (cfr[-1]["t_unix"] - RADIO.target["t0"])
    check("...its logged range within 2 delay bins of truth",
          t_end and abs(t_end[0]["range_m"] - r_true) <= 60,
          f"{t_end[0]['range_m'] if t_end else None} m vs {r_true:.0f} m true")
    stray = [t for f in late_c for t in f.get("tracks", []) if abs(t["doppler_hz"] - fd_true) > 15]
    check("...and no track anywhere else", not stray, f"{stray[:3]}")
    check("always-visible row shows TRACKS while the car is followed",
          seen.get("mini", "").startswith("TRACKS") and "T1" in seen.get("line", ""),
          f"{seen.get('mini')!r}; {seen.get('line', '')[-60:]!r}")
    tab.cpi_var.set("50 ms (20 Hz)")
    tab._on_cpi()

    # --- 2d. 800 ms integration: the trackers at 1.25 frames/s ------------------
    print("\n800 ms integration with the simulated car")
    tab.cpi_var.set("800 ms (1.25 Hz)")
    tab._on_cpi()
    check("800 ms preset: 8 M samples, raw I/Q every 16th frame, ECA-B capped at 18 batches",
          tab.param_vars["frame_len"].get() == "8000000" and tab.record_every_var.get() == "16"
          and tab.param_vars["batches"].get() == "18",
          f"{tab.param_vars['frame_len'].get()}, every {tab.record_every_var.get()}, "
          f"{tab.param_vars['batches'].get()} batches")
    tab.label_var.set("cpi800")
    RADIO.add_target(TARGET_RANGE_M, TARGET_RDOT, amp=0.03)
    ok = run_live(app, tab, [(0.0, tab.on_start), (16.0, tab.on_stop)], timeout=90)
    edir = os.path.join(outdir, [d for d in os.listdir(outdir) if d.endswith("_cpi800")][0])
    efr = read_jsonl(os.path.join(edir, "frames.jsonl"))
    late = [f for f in efr if f["t_rel"] > 4 and f["det"]]
    fd_true = RADIO.target_truth()[1]
    print(f"  {len(efr)} frames; median {np.median([f['proc_ms'] for f in efr]):.0f} ms processing")
    check("800 ms frames run and are logged", ok and len(efr) >= 6, f"{len(efr)} frames")
    check("1.25 Hz Doppler cells put the car within ~1.5 cells of its true Doppler",
          len(late) > 0 and all(abs(f["det"]["doppler_hz"] - fd_true) <= 2.0 for f in late),
          f"{[round(f['det']['doppler_hz'], 2) for f in late]} vs {fd_true:.2f} Hz")
    kl = efr[-1]["kf"]
    check("Kalman confirms the car at 0.8 s frame spacing, range rate within 0.5 m/s",
          kl["status"] in ("confirmed", "coasting") and kl["range_rate_m_s"] is not None
          and abs(kl["range_rate_m_s"] - TARGET_RDOT) < 0.5,
          f"{kl['status']}, {kl['range_rate_m_s']}")
    tbd_late = [f["tbd"]["confirmed"] for f in efr if f["t_rel"] > 5]
    check("TBD lights TARGET on the car at 800 ms frames",
          tbd_late and np.mean(tbd_late) >= 0.5,
          f"{sum(tbd_late)}/{len(tbd_late)}; last: {efr[-1]['tbd']['reason']}")
    rows = [[(c["delay"], c["doppler_hz"], c["snr_db"]) for c in (f.get("top") or [])]
            for f in efr]
    ch = dsp.link_chains(rows, [f["t_rel"] for f in efr], fs=10e6, lo_hz=app.cfg.lo,
                         doppler_tol_hz=15.0, doppler_res_hz=1.25)
    targ, aside = dsp.split_lte_chains(ch)
    check("the multi-target chain linker follows the car at 800 ms frames, once",
          sum(1 for c in targ if abs(np.median([x[1] for x in c.cells]) - fd_true) < 3) == 1,
          f"{[c.describe(10e6) for c in ch[:3]]}")
    # Short chains (4-5 frames, ~4 s) at low Doppler predict < 2 bins of motion,
    # so nothing can prove them fixed; the simulator's repeating noise block
    # occasionally makes one. Long ones it must set aside.
    check("...and no other LONG chain survives as a target (simulator structure is set aside)",
          all(abs(np.median([x[1] for x in c.cells]) - fd_true) < 3 or len(c) < len(efr) / 2
              for c in targ),
          f"targets {[c.describe(10e6) for c in targ]}")
    tab.cpi_var.set("50 ms (20 Hz)")
    tab._on_cpi()

    # --- 4b. replay transport: pause, step, scrub, resume ----------------------
    print("\nReplay transport controls")
    tab.speed_var.set("max")
    log = {}
    def later(sec, fn):
        app.after(int(sec * 1000), fn)
    script = [
        (0.0, lambda: tab.on_replay(sdir)),
        (3.0, tab.on_play_pause),
        (3.8, lambda: log.update(n_a=len(tab.hist), pos=tab.hist_pos)),
        (4.8, lambda: log.update(n_b=len(tab.hist))),
        (5.0, lambda: [tab.on_step(-1) for _ in range(3)]),
        (5.2, lambda: log.update(back=tab.hist_pos, shown_back=tab._latest_lf.index)),
        (5.4, lambda: tab.on_step(+5)),
        (7.0, lambda: log.update(n_c=len(tab.hist), fwd=tab.hist_pos, shown_fwd=tab._latest_lf.index)),
        (7.2, lambda: tab._on_scrub(1)),
        (7.4, lambda: log.update(scrub=tab.hist_pos, shown_scrub=tab._latest_lf.index)),
        (7.6, tab.on_play_pause),
    ]
    ok = run_live(app, tab, script, timeout=90)
    check("transport replay ran to the end after pause/step/scrub", ok and log.get("n_a") is not None)
    check("Pause holds the replay worker", log["n_a"] == log["n_b"], f"{log['n_a']} -> {log['n_b']} frames")
    check("step back 3 shows exactly that frame",
          log["back"] == log["pos"] - 3 and log["shown_back"] == log["back"],
          f"{log['pos']} -> {log['back']}, shown #{log['shown_back']}")
    need = log["back"] + 5 - (log["n_b"] - 1)
    check("stepping past the processed frames processes exactly the missing ones",
          log["fwd"] == log["back"] + 5 and log["shown_fwd"] == log["fwd"]
          and log["n_c"] == log["n_b"] + max(0, need),
          f"position {log['fwd']}, {log['n_b']} -> {log['n_c']} frames")
    check("scrubbing jumps to the frame", log["scrub"] == 1 and log["shown_scrub"] == 1)
    check("resumed replay reaches the end with every frame in history",
          len(tab.hist) == len(rec_frames), f"{len(tab.hist)} / {len(rec_frames)}")
    tdirs = sorted(os.listdir(os.path.join(outdir, "replays")))
    tframes = read_jsonl(os.path.join(outdir, "replays", tdirs[-1], "frames.jsonl"))
    same = sum(1 for a_, b_ in zip(frames, tframes)
               if a_["det"] and b_["det"] and a_["det"]["delay"] == b_["det"]["delay"]
               and abs(a_["det"]["doppler_hz"] - b_["det"]["doppler_hz"]) < 1e-6)
    check("pausing and stepping do not change the processing (peaks identical)",
          same == len(frames), f"{same}/{len(frames)}")

    # --- 5. disk guard -------------------------------------------------------
    print("\nDisk guard")
    saved = gui.LiveStreamWorker.MIN_FREE_BYTES
    gui.LiveStreamWorker.MIN_FREE_BYTES = 1e18      # "the disk is full"
    tab.label_var.set("diskfull")
    tab.record_var.set(True)
    ok = run_live(app, tab, [(0.0, tab.on_start), (4.0, tab.on_stop)], timeout=40)
    gui.LiveStreamWorker.MIN_FREE_BYTES = saved
    ddir = [d for d in os.listdir(outdir) if d.endswith("_diskfull")][0]
    dev = read_jsonl(os.path.join(outdir, ddir, "events.jsonl"))
    check("raw I/Q recording switches itself off when the disk is nearly full",
          ok and any("recording OFF" in e["text"] for e in dev)
          and not os.path.exists(os.path.join(outdir, ddir, "capture_00000.npy"))
          and not tab.record_var.get())

    # Opt-in reference conditioning: runs live, and the session says whether
    # it applied or skipped itself (the simulator's signal does not repeat).
    tab.label_var.set("condref")
    tab.condition_ref_var.set(True)
    ok = run_live(app, tab, [(0.0, tab.on_start), (4.0, tab.on_stop)], timeout=40)
    tab.condition_ref_var.set(False)
    cdir = [d for d in os.listdir(outdir) if d.endswith("_condref")][0]
    cev = read_jsonl(os.path.join(outdir, cdir, "events.jsonl"))
    cfr = read_jsonl(os.path.join(outdir, cdir, "frames.jsonl"))
    cmeta = json.load(open(os.path.join(outdir, cdir, "session_meta.json")))
    check("reference conditioning (opt-in) runs live and logs whether it applied",
          ok and len(cfr) >= 2 and cmeta["params"].get("condition_ref") is True
          and any("reference conditioning" in e["text"] for e in cev),
          next((e["text"] for e in cev if "reference conditioning" in e["text"]), "no event"))

    # --- 6. robustness: a bad frame, locked settings, gap flags on disk ---------
    print("\nRobustness")
    tab.label_var.set("robust")
    tab.record_var.set(True)          # the disk-guard section above switched recording off
    real_pf = dsp.process_frame
    calls = {"n": 0}

    def flaky_process_frame(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 3:
            raise FloatingPointError("injected processing failure")
        return real_pf(*a, **kw)
    seen = {}
    dsp.process_frame = flaky_process_frame          # radar_gui calls it through dsp
    try:
        ok = run_live(app, tab, [(0.0, tab.on_start),
                                 (2.5, lambda: seen.update(
                                     locked=sorted({str(w.state()) for w in tab._start_only}))),
                                 (5.0, tab.on_stop)], timeout=40)
    finally:
        dsp.process_frame = real_pf
    seen["unlocked"] = sorted({str(w.state()) for w in tab._start_only})
    rdir = os.path.join(outdir, [d for d in os.listdir(outdir) if d.endswith("_robust")][0])
    rev = [e["text"] for e in read_jsonl(os.path.join(rdir, "events.jsonl"))]
    rfr = read_jsonl(os.path.join(rdir, "frames.jsonl"))
    check("a frame whose processing raises is skipped and logged; the session goes on",
          ok and any(t.startswith("processing error, frame skipped: FloatingPointError") for t in rev)
          and len(rfr) >= 5 and calls["n"] >= 6,
          f"{len(rfr)} frames logged; {[t[:50] for t in rev if 'error' in t]}")
    check("settings read at Start are locked while streaming and unlocked after",
          seen.get("locked") and all("disabled" in x for x in seen["locked"])
          and not any("disabled" in x for x in seen["unlocked"]), str(seen))
    rmeta = json.load(open(os.path.join(rdir, "capture_meta.json")))
    check("the recording's sidecar carries each frame's gap flag, and replay reads it",
          rmeta["frames"] and all("gap_risk" in fr for fr in rmeta["frames"])
          and gui.live_session.CaptureReplay(rdir).gap_risk
          == [fr["gap_risk"] for fr in rmeta["frames"]])

    # --- 7. Ctrl+C / closing the Terminal close the live session cleanly --------
    print("\nQuitting by signal (the real main(), in a subprocess)")
    child = os.path.join(outdir, "sig_child.py")
    with open(child, "w") as f:
        f.write(SIG_CHILD)
    for sig in (signal.SIGINT, signal.SIGHUP):
        sdir_ = os.path.join(outdir, f"sig_{sig.name}")
        os.makedirs(sdir_)
        with open(os.path.join(sdir_, "child.log"), "w") as child_log:
            proc = subprocess.Popen([sys.executable, child, sdir_, HERE], stdout=child_log,
                                    stderr=subprocess.STDOUT)
            started = False
            for _ in range(300):                        # up to 30 s for frames to flow
                live = [d for d in os.listdir(sdir_) if d.startswith("live_")]
                fj = os.path.join(sdir_, live[0], "frames.jsonl") if live else None
                if fj and os.path.exists(fj) and len(read_jsonl(fj)) >= 3:
                    started = True
                    break
                time.sleep(0.1)
            proc.send_signal(sig)
            try:
                rc = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = "hung"
        live = [d for d in os.listdir(sdir_) if d.startswith("live_")]
        closed = False
        if live:
            smeta = json.load(open(os.path.join(sdir_, live[0], "session_meta.json")))
            sev = [e["text"] for e in read_jsonl(os.path.join(sdir_, live[0], "events.jsonl"))]
            closed = "duration_s" in smeta and "session stop" in sev
        check(f"{sig.name} mid-session exits cleanly with the session closed",
              started and rc == 0 and closed, f"started {started}, exit {rc}, closed {closed}")

    app.destroy()
    SIM.uninstall()
    print()
    if failures:
        print(f"{len(failures)} FAILURE(S): " + "; ".join(failures))
        return 1
    print("test_live: all checks passed")
    # ~600 MB of simulated I/Q per run: kept for inspection on failure only.
    project_tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
