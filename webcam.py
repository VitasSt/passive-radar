#!/usr/bin/env python3
"""Webcam recording beside a live radar session -- ground truth on the radar's clock.

Built 2026-10-14 from the 2026-10-07 field day, where an ad-hoc ffmpeg filming
the road from the laptop gave the first confirmed detections (a bus, a truck, a
van): the video and the radar share the laptop's clock, so every vehicle in the
video is a time to check the radar against (CLAUDE.md "FIELD RESULTS 2026-10-07").

`WebcamRecorder(out_dir).start()` records the camera into out_dir (the Live tab
uses <session>/camera/): H.264 in 5-minute .mkv segments named by their local
wall-clock start (cam_YYYYmmdd_HHMMSS.mkv), a segment list per ffmpeg run, and
camera_meta.json (device, settings, each run's start/stop time and why it
stopped). .mkv survives a hard stop; QuickTime cannot play it -- remux with
`ffmpeg -i in.mkv -c copy out.mp4`.

What 2026-10-07 taught, and what this does about it:
- Another app opening the camera (a camera test) switched it to 640x480
  mid-recording; ffmpeg kept decoding at 1280x720 and wrote garbage for the
  rest of the run. -> stderr is watched; on that error ffmpeg is restarted
  (a new segment), and the session log says so.
- Ctrl+C in the Terminal reaches every process in its group. -> ffmpeg runs in
  its own session, under a small guard (this file, --guard) that stops it
  cleanly if the GUI process dies (as UHD made it on 2026-10-02): no camera
  left recording on its own, and the last segment is finalised.
- If ffmpeg exits by itself (camera unplugged, permission withdrawn) it is
  restarted a few times, then given up with a logged reason. The radar never
  waits for the camera.

Hardware-free self-test (ffmpeg's built-in test pattern, no camera needed):
    python3 webcam.py --selftest
Sources: "camera" (default; env PCR_WEBCAM_DEVICE picks a device by name),
"testsrc" (synthetic; what the tests use), "off". Env PCR_WEBCAM_SOURCE sets it.
"""
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

SEGMENT_S = 300
FPS = 10
SIZE = "1280x720"
BITRATE = "2500k"
MIN_FREE_BYTES = 1e9               # ~1 GB/h at these settings; never fill the drive
MAX_RESTARTS = 5
# The 2026-10-07 failure: the camera changed mode under ffmpeg.
MODE_ERROR_RE = re.compile(r"Invalid buffer size|Error submitting packet to decoder")
MODE_ERRORS_TO_RESTART = 3
GUARD_POLL_S = 0.5

_FFMPEG_CANDIDATES = ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg")


def find_ffmpeg():
    """ffmpeg's path, or None. Also looks where Homebrew installs it: the GUI
    started from Finder/field_day.command may not have Homebrew on PATH."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    for p in _FFMPEG_CANDIDATES:
        if os.access(p, os.X_OK):
            return p
    return None


def list_cameras(ffmpeg):
    """[(index, name)] of AVFoundation video devices, screens excluded."""
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices",
                              "true", "-i", ""], capture_output=True, text=True, timeout=15).stderr
    except (OSError, subprocess.TimeoutExpired):
        return []
    devs, in_video = [], False
    for line in out.splitlines():
        if "AVFoundation video devices" in line:
            in_video = True
            continue
        if "AVFoundation audio devices" in line:
            break
        m = re.search(r"\]\s\[(\d+)\]\s(.+)$", line)
        if in_video and m and "capture screen" not in m.group(2).lower():
            devs.append((int(m.group(1)), m.group(2).strip()))
    return devs


def _encoder(ffmpeg):
    try:
        enc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True,
                             text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        enc = ""
    if "h264_videotoolbox" in enc:      # Apple's hardware encoder: no CPU taken from the radar
        return ["-c:v", "h264_videotoolbox", "-b:v", BITRATE]
    return ["-c:v", "libx264", "-preset", "ultrafast", "-b:v", BITRATE]


class WebcamRecorder:
    """Records one camera into `out_dir` until stop(). Thread-safe enough for
    one owner (the Live tab's worker); events go to on_event(text)."""

    def __init__(self, out_dir, on_event=None, source=None, device=None, command=None):
        self.out_dir = out_dir
        self.on_event = on_event or (lambda text: None)
        self.source = source or os.environ.get("PCR_WEBCAM_SOURCE", "camera")
        self.device = device if device is not None else os.environ.get("PCR_WEBCAM_DEVICE")
        self._command = command               # tests: replaces the ffmpeg command line
        self.state = "off"
        self.reason = ""
        self.restarts = 0
        self._proc = None
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self._runs = []
        self._meta = {}
        self._fallback_size = False

    # -- set-up ----------------------------------------------------------------
    def _input_args(self):
        if self.source == "testsrc":
            return ["-re", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30"], "ffmpeg test pattern"
        devs = list_cameras(self.ffmpeg)
        if not devs:
            raise RuntimeError("no camera found (AVFoundation lists no video device)")
        pick = devs[0]
        if self.device:
            named = [d for d in devs if self.device.lower() in d[1].lower()]
            if not named:
                raise RuntimeError(f"no camera matching {self.device!r} (have: "
                                   f"{', '.join(n for _, n in devs)})")
            pick = named[0]
        size = [] if self._fallback_size else ["-framerate", "30", "-video_size", SIZE]
        return ["-f", "avfoundation", *size, "-i", f"{pick[0]}:none"], pick[1]

    def _ffmpeg_cmd(self, run_stamp):
        if self._command is not None:
            return list(self._command)
        inp, name = self._input_args()
        self._meta["device"] = name
        lst = os.path.join(self.out_dir, f"segments_{run_stamp}.csv")
        return [self.ffmpeg, "-hide_banner", "-loglevel", "warning", "-nostdin", *inp,
                "-vf", f"fps={FPS}", *self._enc, "-pix_fmt", "yuv420p",
                "-f", "segment", "-segment_time", str(SEGMENT_S), "-reset_timestamps", "1",
                "-strftime", "1", "-segment_list", lst, "-segment_list_type", "csv",
                os.path.join(self.out_dir, "cam_%Y%m%d_%H%M%S.mkv")]

    def start(self):
        """Begin recording. Returns True if a recording is running; otherwise
        state is "off"/"unavailable"/"failed" and reason says why. Never raises."""
        if self.source == "off":
            self.state, self.reason = "off", "webcam off (PCR_WEBCAM_SOURCE=off)"
            return False
        self.ffmpeg = find_ffmpeg() if self._command is None else "ffmpeg"
        if self.ffmpeg is None:
            self.state, self.reason = "unavailable", "ffmpeg not found (brew install ffmpeg)"
            self.on_event(f"webcam unavailable: {self.reason}")
            return False
        try:
            os.makedirs(self.out_dir, exist_ok=True)
            free = shutil.disk_usage(self.out_dir).free
        except OSError as e:
            self.state, self.reason = "unavailable", f"cannot write {self.out_dir}: {e}"
            self.on_event(f"webcam unavailable: {self.reason}")
            return False
        if free < MIN_FREE_BYTES:
            self.state, self.reason = "unavailable", f"only {free / 1e9:.1f} GB free"
            self.on_event(f"webcam not started: {self.reason}")
            return False
        self._enc = _encoder(self.ffmpeg) if self._command is None else []
        self._meta.update({
            "note": "Webcam recorded beside the radar session on the SAME laptop clock. "
                    "Segment file names = local wall-clock start of each segment; "
                    "runs[] = each ffmpeg run (a restart starts a new segment).",
            "source": self.source, "fps": FPS, "requested_size": SIZE,
            "segment_s": SEGMENT_S, "runs": self._runs})
        self._stopping.clear()
        return self._launch("started")

    def _launch(self, why):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            cmd = self._ffmpeg_cmd(stamp)
        except RuntimeError as e:
            self.state, self.reason = "unavailable", str(e)
            self.on_event(f"webcam unavailable: {e}")
            return False
        guard = [sys.executable, os.path.abspath(__file__), "--guard", str(os.getpid()), "--", *cmd]
        try:
            proc = subprocess.Popen(guard, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, text=True, errors="replace",
                                    start_new_session=True)
        except OSError as e:
            self.state, self.reason = "failed", f"cannot run ffmpeg: {e}"
            self.on_event(f"webcam failed: {self.reason}")
            return False
        run = {"t_start_unix": time.time(), "why": why, "pid": proc.pid,
               "segment_list": f"segments_{stamp}.csv"}
        with self._lock:
            self._proc = proc
            self._runs.append(run)
        self._write_meta()
        self.state, self.reason = "recording", self._meta.get("device", self.source)
        self.on_event(f"webcam recording {why}: {self.reason} -> {self.out_dir}")
        threading.Thread(target=self._watch, args=(proc, run), daemon=True).start()
        return True

    # -- running -----------------------------------------------------------------
    def _watch(self, proc, run):
        """Read ffmpeg's stderr; restart on the camera-mode error or an
        unexpected exit."""
        errors, last, started = 0, "", time.time()
        for line in proc.stderr:
            line = line.strip()
            if line:
                last = line
            if MODE_ERROR_RE.search(line):
                errors += 1
                if errors == MODE_ERRORS_TO_RESTART and not self._stopping.is_set():
                    self._end_run(proc, run, "camera changed mode (another app opened it?)")
                    self._relaunch("again after the camera changed mode -- another app "
                                   "may have opened it; close camera apps while recording")
                    return
        proc.wait()
        if self._stopping.is_set() or run.get("t_stop_unix"):
            return
        quick = time.time() - started < 3.0
        self._end_run(proc, run, f"ffmpeg exited by itself (rc {proc.returncode}): {last}")
        if quick and not self._fallback_size and self.source == "camera" and self._command is None:
            # 1280x720@30 not offered by this camera: let it pick its own mode.
            self._fallback_size = True
            self._relaunch("at the camera's default size (1280x720 not supported)")
            return
        self._relaunch(f"after ffmpeg stopped: {last[:120]}")

    def _relaunch(self, why):
        if self._stopping.is_set():
            return
        if self.restarts >= MAX_RESTARTS:
            self.state, self.reason = "failed", f"gave up after {MAX_RESTARTS} restarts"
            self.on_event(f"webcam FAILED: {self.reason}")
            self._write_meta()
            return
        self.restarts += 1
        time.sleep(min(2.0 * self.restarts, 6.0))
        if not self._stopping.is_set():
            self._launch(why)

    def _end_run(self, proc, run, reason):
        if proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)    # the guard passes ONE SIGINT to ffmpeg
            except OSError:
                pass
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                proc.wait()
        run["t_stop_unix"] = time.time()
        run["stopped"] = reason
        self._write_meta()

    def stop(self):
        """Stop and finalise the recording (ffmpeg closes the segment)."""
        self._stopping.set()
        with self._lock:
            proc = self._proc
        if proc is not None and self._runs and not self._runs[-1].get("t_stop_unix"):
            self._end_run(proc, self._runs[-1], "stopped with the session")
            self.on_event(f"webcam stopped: {len(self.segments())} segment file(s) in "
                          f"{self.out_dir}")
        if self.state == "recording":
            self.state = "off"

    def segments(self):
        try:
            return sorted(f for f in os.listdir(self.out_dir) if f.endswith(".mkv"))
        except OSError:
            return []

    def _write_meta(self):
        try:
            path = os.path.join(self.out_dir, "camera_meta.json")
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self._meta, f, indent=1)
            os.replace(tmp, path)
        except OSError:
            pass


def _guard(parent_pid, cmd):
    """Run `cmd` (ffmpeg); stop it cleanly if our parent dies or on SIGINT/TERM."""
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    stop = threading.Event()

    def forward(_sig, _frame):
        stop.set()
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, forward)
    while child.poll() is None:
        if stop.is_set() or os.getppid() != parent_pid:
            child.send_signal(signal.SIGINT)        # ffmpeg finalises the segment
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
            break
        time.sleep(GUARD_POLL_S)
    return child.wait()


# -- self-test ---------------------------------------------------------------------
def _selftest():
    import tempfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import project_tmp
    project_tmp.use()
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))

    ff = find_ffmpeg()
    if ff is None:
        print("ffmpeg not installed: webcam self-test skipped")
        return 0
    base = tempfile.mkdtemp(prefix="webcam_")
    # 1. a real ffmpeg run on the test pattern: start, record, stop, files
    ev = []
    rec = WebcamRecorder(os.path.join(base, "a"), on_event=ev.append, source="testsrc")
    started = rec.start()
    time.sleep(4.0)
    rec.stop()
    segs = rec.segments()
    dur = 0.0
    if segs:
        probe = os.path.join(os.path.dirname(ff), "ffprobe")
        p = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of",
                            "csv=p=0", os.path.join(base, "a", segs[0])],
                           capture_output=True, text=True)
        try:
            dur = float(p.stdout.strip())
        except ValueError:
            dur = 0.0
    check("records the test pattern and finalises a playable segment on stop",
          started and len(segs) == 1 and dur >= 2.5, f"{segs}, {dur:.1f} s")
    meta = json.load(open(os.path.join(base, "a", "camera_meta.json")))
    check("camera_meta.json: one run with start/stop times and the stop reason",
          len(meta["runs"]) == 1 and meta["runs"][0]["t_stop_unix"] > meta["runs"][0]["t_start_unix"]
          and meta["runs"][0]["stopped"] == "stopped with the session", str(meta["runs"]))
    check("segment named by local wall-clock start",
          segs and abs(datetime.datetime.strptime(segs[0][4:19], "%Y%m%d_%H%M%S").timestamp()
                       - meta["runs"][0]["t_start_unix"]) < 3.0, segs[0] if segs else "")
    check("events tell the session log what happened",
          any(e.startswith("webcam recording started") for e in ev)
          and any(e.startswith("webcam stopped") for e in ev), str(ev))
    # 2. the 2026-10-07 failure: the camera changes mode -> restart, logged
    noisy = [sys.executable, "-c",
             "import sys,time\n"
             "for _ in range(4):\n"
             "    print('[rawvideo @ 0x1] Invalid buffer size, packet size 614400 < expected "
             "frame_size 1843200', file=sys.stderr, flush=True); time.sleep(0.05)\n"
             "time.sleep(60)"]
    ev2 = []
    rec2 = WebcamRecorder(os.path.join(base, "b"), on_event=ev2.append, command=noisy)
    rec2.start()
    t0 = time.time()
    while time.time() - t0 < 10 and rec2.restarts == 0:
        time.sleep(0.1)
    time.sleep(3.0)
    rec2.stop()
    meta2 = json.load(open(os.path.join(base, "b", "camera_meta.json")))
    check("camera-mode error -> ffmpeg restarted, the reason logged and in camera_meta",
          rec2.restarts >= 1 and any("changed mode" in e for e in ev2)
          and meta2["runs"][0]["stopped"].startswith("camera changed mode"),
          f"{rec2.restarts} restarts; {ev2[:3]}")
    # 3. ffmpeg that keeps dying -> a few restarts, then FAILED (the radar goes on)
    ev3 = []
    rec3 = WebcamRecorder(os.path.join(base, "c"), on_event=ev3.append,
                          command=[sys.executable, "-c", "import sys; sys.exit(1)"])
    globals()["MAX_RESTARTS"], keep = 2, MAX_RESTARTS
    rec3.start()
    t0 = time.time()
    while time.time() - t0 < 20 and rec3.state != "failed":
        time.sleep(0.2)
    globals()["MAX_RESTARTS"] = keep
    rec3.stop()
    check("an ffmpeg that keeps exiting is restarted a few times, then given up (logged)",
          rec3.state == "failed" and rec3.restarts == 2 and any("FAILED" in e for e in ev3),
          f"{rec3.state}, {rec3.restarts} restarts")
    # 4. the guard stops ffmpeg when its parent dies (the GUI aborted)
    marker = os.path.join(base, "d_alive")
    ready = os.path.join(base, "d_ready")
    # The fake ffmpeg says when its SIGINT handler is in place; the fake GUI
    # waits for that, then dies. (A fixed 1 s wait raced a slow cold start.)
    child_py = (f"import subprocess,sys,time,os\n"
                f"p=subprocess.Popen([sys.executable,{os.path.abspath(__file__)!r},'--guard',"
                f"str(os.getpid()),'--',sys.executable,'-c',"
                f"\"import time,signal,sys\\nsignal.signal(signal.SIGINT,lambda *a: "
                f"(open({marker!r},'w').write('finalised'),sys.exit(0)))\\n"
                f"open({ready!r},'w').write('1')\\ntime.sleep(60)\"],"
                f"start_new_session=True)\n"
                f"t0=time.time()\n"
                f"while not os.path.exists({ready!r}) and time.time()-t0<15: time.sleep(0.05)\n")
    subprocess.run([sys.executable, "-c", child_py], timeout=20)
    t0 = time.time()
    def finalised():          # the file appears a moment before its text does
        try:
            return open(marker).read() == "finalised"
        except OSError:
            return False
    while time.time() - t0 < 6 and not finalised():
        time.sleep(0.1)
    diag = ""
    if not os.path.exists(marker):
        ps = subprocess.run(["ps", "-axo", "pid,ppid,stat,command"], capture_output=True, text=True)
        diag = (f"ready={os.path.exists(ready)}; alive: "
                + " | ".join(ln.strip()[:160] for ln in ps.stdout.splitlines() if base in ln))
    check("the guard SIGINTs ffmpeg when the GUI process dies (no orphan camera)",
          finalised(), diag)
    # 5. off / unavailable never raise and never block
    rec5 = WebcamRecorder(os.path.join(base, "e"), source="off")
    check("source 'off' does nothing", rec5.start() is False and rec5.state == "off")
    print(f"webcam self-test: {'all checks passed' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "--guard" and sys.argv[3] == "--":
        sys.exit(_guard(int(sys.argv[2]), sys.argv[4:]))
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print(__doc__)
