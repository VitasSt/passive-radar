# experiments/

Evaluation harnesses behind decisions recorded in CLAUDE.md. Hardware-free;
run from the repo root on saved captures. Each injects synthetic echoes a
fixed dB below the direct signal and pushes them through the real chain, so
setups compare fairly whatever the tower's load was.

- `cpi_test.py REL_DB CAPTURE...` -- integration time 50 ms..1.6 s, constant and
  drifting-Doppler echoes (2026-10-02/04: ~+1 dB per doubling above 200 ms,
  sweet spot 400-800 ms; the 800 ms GUI preset came from this).
- `whiten_test.py SMOOTH_KHZ CAPTURE...` -- reciprocal-filter whitening of the CAF
  reference; env BLOCK (samples per block, 0 = whole frame), KEEP_POWER=1, EPS
  (2026-10-02: flattens the skirt, no detection gain -- not adopted).
- `weight_test.py REL_DB CAPTURE...` -- 1/power weighting of the cancelled
  surveillance (2026-10-02: helps only at low coherence; opt-in `analyze --weight-ms`).

For setup comparisons use `capture_metrics.py` (levels / inject) instead.
