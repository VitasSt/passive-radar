#!/usr/bin/env python3
"""
test_calibration.py -- drive the GUI's guided calibration wizard end to end
against sim_board, with no radio attached.

    python3 test_calibration.py

Starts the wizard from DELIBERATELY WRONG channel roles and asserts that the
measurement corrects them -- the exact failure that cost the 2026-09-19
session, and the thing most worth having a regression test for.

It clicks the prompts from the Tk main thread via after(). Tk is not
thread-safe, and the calibration worker is the only other thread by design;
driving the UI from a third thread produced "main thread is not in main loop"
rather than a test result.

Two real bugs were caught by this the first time it ran: the mapping step's
success path fell out of its retry loop and re-ran forever, and retry was
implemented as recursion rather than a loop. The stuck-step detector below
exists because the first of those wrote 1600 lines of log before anyone
noticed.
"""

import os
import sys
import time
import tempfile

import project_tmp
project_tmp.use("test_calibration")   # temp files on the project drive, never the internal disk
os.environ.setdefault("PCR_WEBCAM_SOURCE", "off")   # never film anything from a test


import bring_up as bu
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

import radar_gui as gui   # noqa: E402 -- must follow install(); it reads bu at import


def main():
    outdir = tempfile.mkdtemp(prefix="pcr-caltest-")
    app = gui.App()
    app.withdraw()
    app.cfg.outdir = outdir
    if URI:
        app.cfg.uri = URI
    app.cfg.roles = dsp.LEGACY_ROLES        # WRONG on purpose; must be corrected
    app.cfg.gain1 = 55.0                    # high enough to clip; must be tuned down
    print(f"start:  roles {app.cfg.roles.describe()}")
    print(f"        LO {app.cfg.lo/1e6:.3f} MHz, gains "
          f"{app.cfg.gain0:.1f}/{app.cfg.gain1:.1f} dB\n")

    tab = app.calibration_tab
    seen = []
    t0 = time.time()

    def tick():
        if time.time() - t0 > 420:
            print("TIMEOUT"); app.quit(); return
        if tab._buttons:
            title = tab.prompt_title.get()
            labels = [b["text"] for b in tab._buttons]
            body = (title + " " + tab.prompt_text.get()).lower()
            seen.append(title)

            # Perform the physical action the prompt is asking for.
            if "disconnect the reference" in body or "unplug the reference" in body:
                RADIO.ref_connected = False
                print("   [physical] unplugged the reference antenna")
            elif "reconnect" in body or "plug it back" in body:
                RADIO.ref_connected = True
                print("   [physical] reconnected the reference antenna")
            elif "turn the surveillance antenna away" in body:
                RADIO.coherent = False
                print("   [physical] turned the surveillance antenna away")

            recent = seen[-12:]
            if len(seen) > 12 and len(set(recent)) <= 2:
                print(f"\nSTUCK: '{title}' repeated {recent.count(title)}x in the last "
                      "12 prompts -- a wizard step is looping.")
                app.quit(); return

            choice = ("DONE" if "DONE" in labels else
                      "FINISH AIMING" if "FINISH AIMING" in labels else
                      "UNDERSTOOD" if "UNDERSTOOD" in labels else labels[0])
            print(f"   [click] {choice:<14} <- {title}")
            tab._answer(choice)
        if tab.worker is None and seen:
            app.quit(); return
        app.after(150, tick)

    app.after(100, tab.on_start)
    app.after(600, tick)
    app.mainloop()

    session = bu.load_session(outdir)
    print("\nfinal:  LO      %.3f MHz   (simulator carrier %.3f)"
          % (app.cfg.lo / 1e6, sim_board.DEFAULT_CARRIER_HZ / 1e6))
    print(f"        gains   {app.cfg.gain0:.1f} / {app.cfg.gain1:.1f} dB")
    print(f"        roles   {app.cfg.roles.describe()}")

    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS  " if cond else "  FAIL  ") + msg)
        ok = ok and bool(cond)

    print("\nassertions:")
    check(abs(app.cfg.lo - sim_board.DEFAULT_CARRIER_HZ) < 3e6,
          "sweep tuned the LO to the simulated carrier")
    check(app.cfg.roles.ref_chan == 1,
          "the deliberately wrong channel roles were corrected by measurement")
    check(RADIO.rx_hardwaregain_chan1 < 45,
          f"auto-gain turned the clipping reference channel down "
          f"({RADIO.rx_hardwaregain_chan1:.1f} dB from 55.0)")
    check("operating_coherence" in session,
          "operating-geometry coherence recorded in session.json")
    check(abs(session.get("lo", 0) - app.cfg.lo) < 1,
          "session.json LO matches the applied LO")
    check(session.get("channel_roles", {}).get("ref_chan") == 1,
          "session.json carries the measured channel roles")
    check(abs(float(app.config_tab.vars["lo"].get()) - app.cfg.lo) < 1,
          "Configure tab entry box was updated")
    check("reference" in app.config_tab.row_labels["gain1"].cget("text"),
          "Configure tab gain rows relabelled to the measured roles")
    check(all(abs(float(p.param_vars["lo"].get()) - app.cfg.lo) < 1
              for p in app.diagnostics_tab.panels if "lo" in p.param_vars),
          "Diagnostics panels' LO fields were updated")
    check(len(seen) >= 5, f"wizard paused for the physical steps ({len(seen)} prompts)")

    print("\nRESULT:", "PASS" if ok else "FAIL")
    app.destroy()
    SIM.uninstall()
    if ok:
        project_tmp.cleanup()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
