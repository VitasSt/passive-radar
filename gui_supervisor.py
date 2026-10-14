"""Keep a live radar session alive across a hard crash of the GUI process.

Why this exists (2026-10-02 field day): the laptop's battery ran flat, the
B210 fell off USB, and UHD threw `uhd::usb_error` ("LIBUSB_ERROR_NO_DEVICE")
from one of ITS OWN C++ threads. An exception escaping a C++ thread is
`std::terminate` -> abort: no Python `except` anywhere can catch it, so the
GUI's reconnect logic never ran and the whole process died (exit 134).

So the guard has to live outside the process. `radar_gui.py` now runs itself
as a CHILD of a small supervisor (this module). The child records, in a state
file, whether it is in the middle of a live radio session and with which
settings. If the child dies abnormally WHILE LIVE, the supervisor waits for
the board to reappear on USB and relaunches straight into `--live` with the
same label/window/CPI; the new session's event log names the one that died.
A normal exit, a closed window, a stopped session, a replay or a deliberate
SIGTERM/SIGINT/SIGKILL never restart anything.

Hardware-free; `python3 gui_supervisor.py` runs its self-test (~1 s).
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

CHILD_ENV = "PCR_GUI_CHILD"        # "1" in the child: do not supervise again
STATE_ENV = "PCR_GUI_STATE"        # path of the state file the child writes
RESTART_ENV = "PCR_GUI_RESTARTED"  # set in a relaunched child: why it was relaunched

#: Signals that mean "the process crashed", as opposed to "someone stopped it".
CRASH_SIGNALS = {signal.SIGABRT, signal.SIGSEGV, signal.SIGBUS, signal.SIGILL,
                 signal.SIGFPE}

MAX_RESTARTS = 5            # within RESTART_WINDOW_S: beyond that, give up
RESTART_WINDOW_S = 600.0
BOARD_WAIT_S = 120.0        # how long to wait for the board to come back
BOARD_POLL_S = 3.0


# -- child side ----------------------------------------------------------------

def write_state(**fields):
    """Record the child's live-session state (no-op unless supervised).

    Written atomically (temp file + rename), so the supervisor never reads a
    half-written file from a process that died mid-write.
    """
    path = os.environ.get(STATE_ENV)
    if not path:
        return
    fields.setdefault("pid", os.getpid())
    fields["t_unix"] = time.time()
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(fields, f, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass                     # never let bookkeeping break the radar


def restart_note():
    """The reason this child was relaunched, or None (read once, then cleared)."""
    return os.environ.pop(RESTART_ENV, None)


# -- supervisor side -----------------------------------------------------------

def read_state(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def relaunch_args(state):
    """GUI command-line arguments that resume `state`'s live session."""
    args = ["--live"]
    if state.get("label"):
        args += ["--label", str(state["label"])]
    if state.get("uri"):
        args += ["--uri", str(state["uri"])]
    if state.get("short_range") is False:
        args.append("--long-range")
    if state.get("max_delay") is not None:
        args += ["--max-delay", str(int(state["max_delay"]))]
    if state.get("max_doppler") is not None:
        args += ["--max-doppler", str(float(state["max_doppler"]))]
    if state.get("cpi_ms") is not None:
        args += ["--cpi-ms", str(int(round(float(state["cpi_ms"]))))]
    if state.get("webcam") is False:
        args.append("--no-webcam")
    return args


def describe_exit(rc):
    if rc < 0:
        try:
            return f"killed by {signal.Signals(-rc).name}"
        except ValueError:
            return f"killed by signal {-rc}"
    return f"exit code {rc}"


def is_crash(rc):
    """Did the child die on its own (crash), rather than finish or get stopped?"""
    if rc == 0:
        return False
    if rc < 0:
        return -rc in {int(s) for s in CRASH_SIGNALS}
    # A shell reports a signal death as 128 + signo (134 = SIGABRT).
    if rc > 128 and (rc - 128) in {int(s) for s in CRASH_SIGNALS}:
        return True
    return rc != 0             # an uncaught Python error: rc 1


def uhd_board_present(uri, python=sys.executable):
    """True when a UHD device matching `uri` is on USB. Runs in a SEPARATE
    interpreter, so the supervisor never loads the driver (or holds a handle)."""
    find_args = ",".join(kv for kv in str(uri)[4:].split(",")
                         if kv.strip() and not kv.strip().startswith("fpga="))
    code = f"import uhd, sys; sys.exit(0 if uhd.find({find_args!r}) else 1)"
    try:
        return subprocess.run([python, "-c", code], capture_output=True,
                              timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def default_probe(uri):
    """Board-presence probe for `uri`; None means 'cannot check, just retry'."""
    if str(uri or "").lower().startswith("uhd:"):
        return lambda: uhd_board_present(uri)
    return None


def supervise(cmd, argv, state_path, *, max_restarts=MAX_RESTARTS,
              window_s=RESTART_WINDOW_S, board_wait_s=BOARD_WAIT_S,
              board_poll_s=BOARD_POLL_S, probe_for=default_probe,
              log=lambda msg: print(msg, flush=True), sleep=time.sleep):
    """Run `cmd + argv` as the child; relaunch it into its live session after
    a crash. Returns the exit code to leave with."""
    stopping = {"sig": None}
    child: dict = {"p": None}

    def forward(signum, _frame):
        stopping["sig"] = signum
        p = child["p"]
        if p is not None and p.poll() is None:
            try:
                p.send_signal(signum)
            except OSError:
                pass

    old = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    restarts = []
    env_extra = {}
    try:
        while True:
            try:
                os.remove(state_path)
            except OSError:
                pass
            env = dict(os.environ, **{CHILD_ENV: "1", STATE_ENV: state_path}, **env_extra)
            p = subprocess.Popen(list(cmd) + list(argv), env=env)
            child["p"] = p
            while True:
                try:
                    rc = p.wait()
                    break
                except InterruptedError:
                    continue
            if stopping["sig"] is not None or not is_crash(rc):
                return rc if rc >= 0 else 128 - rc
            state = read_state(state_path)
            if not state or not state.get("live") or state.get("pid") != p.pid:
                log(f"[supervisor] GUI {describe_exit(rc)} -- not in a live session, "
                    "not restarting.")
                return rc if rc >= 0 else 128 - rc
            now = time.time()
            restarts = [t for t in restarts if now - t < window_s] + [now]
            if len(restarts) > max_restarts:
                log(f"[supervisor] GUI {describe_exit(rc)} again -- {len(restarts) - 1} restarts "
                    f"in {window_s / 60:.0f} min, giving up.")
                return rc if rc >= 0 else 128 - rc
            why = (f"previous GUI process {describe_exit(rc)} during live session "
                   f"{state.get('session_dir') or '?'} (restart {len(restarts)})")
            log(f"[supervisor] {why}")
            probe = probe_for(state.get("uri"))
            if probe is not None:
                waited = 0.0
                while not probe():
                    if stopping["sig"] is not None:
                        return 0
                    if waited >= board_wait_s:
                        log(f"[supervisor] board not back after {board_wait_s:.0f} s -- "
                            "relaunching anyway (the GUI keeps retrying and says so).")
                        break
                    if waited == 0:
                        log("[supervisor] waiting for the board to reappear on USB "
                            "(replug it / check power) ...")
                    sleep(board_poll_s)
                    waited += board_poll_s
            else:
                sleep(2.0)
            if stopping["sig"] is not None:
                return 0
            argv = relaunch_args(state)
            env_extra = {RESTART_ENV: why}
            log(f"[supervisor] relaunching: {' '.join(argv)}")
    finally:
        for s, h in old.items():
            signal.signal(s, h)


# -- self-test -------------------------------------------------------------------

_FAKE_GUI = r"""
import json, os, sys
log, mode = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
with open(log, "a") as f:
    f.write(json.dumps({"args": args, "restarted": os.environ.get("PCR_GUI_RESTARTED"),
                        "child": os.environ.get("PCR_GUI_CHILD")}) + "\n")
n = sum(1 for _ in open(log))
sys.path.insert(0, os.environ["SUPERVISOR_DIR"])
import gui_supervisor as g
if mode == "crash-live-once":
    if n == 1:
        g.write_state(live=True, label="road-V", uri="uhd:type=b200", short_range=True,
                      max_delay=32, max_doppler=400.0, cpi_ms=200, session_dir="captures/live_x")
        os.abort()
    sys.exit(0)
if mode == "crash-not-live":
    g.write_state(live=False)
    os.abort()
if mode == "crash-always":
    g.write_state(live=True, label="loop")
    os.abort()
if mode == "stopped-session-then-error":
    g.write_state(live=False, label="x")
    sys.exit(1)
if mode == "sigterm-wait":
    g.write_state(live=True, label="x")
    import time
    open(log + ".ready", "w").close()
    time.sleep(30)
"""


def _selftest():
    here = os.path.dirname(os.path.abspath(__file__))
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
        ok &= bool(cond)

    print("gui_supervisor self-test")
    import project_tmp
    project_tmp.use("gui_supervisor")     # never the internal disk
    with tempfile.TemporaryDirectory() as tmp:
        fake = os.path.join(tmp, "fake_gui.py")
        with open(fake, "w") as f:
            f.write(_FAKE_GUI)
        os.environ["SUPERVISOR_DIR"] = here
        quiet = []

        def run(mode, **kw):
            log = os.path.join(tmp, f"{mode}.log")
            state = os.path.join(tmp, f"{mode}.state.json")
            probes = []
            rc = supervise([sys.executable, fake, log, mode], ["--first"], state,
                           log=quiet.append, sleep=lambda s: None,
                           probe_for=lambda uri: (lambda: probes.append(uri) or len(probes) > 1),
                           **kw)
            runs = [json.loads(line) for line in open(log)] if os.path.exists(log) else []
            return rc, runs, probes

        rc, runs, probes = run("crash-live-once")
        check("crash while live -> relaunched once, then a clean exit is returned",
              rc == 0 and len(runs) == 2, f"rc {rc}, {len(runs)} runs")
        if len(runs) == 2:
            a = runs[1]["args"]
            check("relaunch resumes the session's settings",
                  a == ["--live", "--label", "road-V", "--uri", "uhd:type=b200",
                        "--max-delay", "32", "--max-doppler", "400.0", "--cpi-ms", "200"], str(a))
            check("relaunch keeps the webcam off when it was off, on otherwise",
                  relaunch_args({"webcam": False})[-1] == "--no-webcam"
                  and "--no-webcam" not in relaunch_args({"webcam": True})
                  and "--no-webcam" not in relaunch_args({}))
            check("relaunched child is told why (for its event log)",
                  "SIGABRT" in (runs[1]["restarted"] or "") and "live_x" in runs[1]["restarted"],
                  runs[1]["restarted"])
            check("first child is not told it was restarted", runs[0]["restarted"] is None)
            check("children run with the no-supervise marker", runs[0]["child"] == "1")
        check("waited for the board (probe polled until present)",
              probes == ["uhd:type=b200", "uhd:type=b200"], str(probes))

        rc, runs, _ = run("crash-not-live")
        check("crash outside a live session -> no restart", len(runs) == 1 and rc == 134,
              f"rc {rc}, {len(runs)} runs")

        rc, runs, _ = run("stopped-session-then-error")
        check("error exit after the session was stopped -> no restart", len(runs) == 1 and rc == 1,
              f"rc {rc}, {len(runs)} runs")

        rc, runs, _ = run("crash-always", max_restarts=3)
        check("crash loop -> gives up after max_restarts", len(runs) == 4 and rc == 134,
              f"rc {rc}, {len(runs)} runs")

        # A deliberate SIGTERM to the supervisor reaches the child and never restarts.
        log = os.path.join(tmp, "sigterm.log")
        state = os.path.join(tmp, "sigterm.state.json")
        code = (f"import sys; sys.path.insert(0, {here!r}); import gui_supervisor as g; "
                f"sys.exit(g.supervise([sys.executable, {fake!r}, {log!r}, 'sigterm-wait'], [], "
                f"{state!r}, log=lambda *a: None))")
        sup = subprocess.Popen([sys.executable, "-c", code], env=dict(os.environ))
        for _ in range(100):
            if os.path.exists(log + ".ready"):
                break
            time.sleep(0.05)
        sup.send_signal(signal.SIGTERM)
        try:
            src = sup.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sup.kill()
            src = None
        runs = [json.loads(line) for line in open(log)] if os.path.exists(log) else []
        check("SIGTERM is forwarded to the child and never restarts it",
              src is not None and len(runs) == 1, f"supervisor rc {src}, {len(runs)} runs")

    check("is_crash: shell-style 134 counts, SIGTERM/SIGKILL/0 do not",
          is_crash(134) and is_crash(-6) and not is_crash(-15) and not is_crash(-9)
          and not is_crash(0))
    print("ALL OK" if ok else "FAILURES")
    if ok:
        project_tmp.cleanup()
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
