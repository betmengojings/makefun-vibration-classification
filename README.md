# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty *Vibration Trend Classification and Onset
Estimation* (Python, standard library only — no third-party packages).

## Contract (from the bounty kit)

- `main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default
  `/input`). Each file is one UTF-8 JSON line:
  `{"timestamps": [...], "values": [...]}` — equal-length arrays of 4 to
  30000 elements; timestamps are finite, strictly increasing elapsed
  days in [0, 3650]; values are finite positive amplitudes ≤ 1e6.
- For each case it writes the matching `.out` file in
  `MAKEFUN_OUTPUT_DIR` (default `/output`), one JSON line with exactly
  the keys `label` and `onset_time`:
  `{"label": "step_stable", "onset_time": 74.088}`.
  `onset_time` is a finite number inside the input time range for a
  change, otherwise `null`.
- Labels: `sustained_rise`, `step_stable`, `spike_recovery`,
  `no_change`, `insufficient_data`.
- A case passes when the label is right and, for a change, the onset is
  within 4 days of the interval between the readings bracketing the
  true onset. Time cap: 1.2 s per case (this entry runs a 30000-point
  case in ~0.3 s locally).
- Single-file mode for local testing: `python3 main.py in.in out.out`.

## Method

All genuine changes in this task are upward departures of the baseline,
so the classifier works on log-values (scale-free):

1. **Inactive floor split.** Inactive periods log a near-constant low
   amplitude. When the sorted values show a multiplicative gap (≥ 1.5×)
   whose low side sits far below the rest (median ≤ 0.35×) and is
   either interleaved in time with the rest or separated by ≥ 5×, the
   low cluster is treated as inactive floor readings and excluded.
   A genuine pre-change baseline is not interleaved, so it is kept.
2. **insufficient_data rules A/B** on the active readings, before
   glitch removal: fewer than 15 active readings, or an active time
   span under 14 days.
3. **Glitch removal**: a rolling-median (window 5) filter drops
   isolated points more than ~2.2× from their neighbours.
4. **Detection**: an O(n) scan for the best standardised level shift;
   a scan for an elevated run that returns near the pre baseline
   (spike); a robust slope-change scan. A shift must exceed both
   ~15 % and a noise-scaled threshold, so negligible drift and
   recurring operating levels stay `no_change`.
5. **Step vs. rise**: from the post-onset behaviour — a persistent
   plateau is `step_stable`; a post segment that keeps gaining is
   `sustained_rise`.
6. **Onset**: midpoint at the split for a step (walking back over a
   finite ramp to where the transition begins); for a rise, a
   continuous hinge fit `y ~ a + b·max(0, t − τ)` scanned in O(n),
   fitted in log scale (exponential rise) and in raw scale with
   1/v² weights (linear rise), picking the scale whose post-onset
   log slope behaviour matches; for a spike, the first elevated
   reading. The record also brackets its own onset: the readings
   around it are written in full float precision while ordinary
   readings sit on a ≤ 4-decimal grid, so a detected change's onset
   is snapped to that bracket's midpoint when one is nearby, and the
   bracket anchors a second pre/post detection path.
7. **insufficient_data rule C**: a clear departure confined to the
   very end — 2–5 elevated active readings and under 7 days from the
   departure midpoint to the last active reading — is
   `insufficient_data`, not a change.

## Files

- `main.py` — the entry (plain Python source, stdlib only).
- `LICENSE` — MIT (OSI-approved).
- `BUILD_LOG.md` — how the kit was obtained and the entry tested.

## Local results

- Kit's own checker (`examples/reference/checker/main.ts`) on the 8
  public dev cases: **8/8 pass**.
- Synthetic series with known ground truth (step, ramped step, step
  across an inactive gap, exponential and linear rises, spike,
  cycles+floor+glitch no-change, insufficient rules A/B/C, and a
  30000-point case): **11/11 pass**. See `BUILD_LOG.md`.
