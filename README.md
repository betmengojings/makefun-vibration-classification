# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) — Python 3, standard library only.

`main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`): one JSON line `{"timestamps": [...], "values": [...]}`. For each it writes the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`): one JSON line `{"label": <label>, "onset_time": <number|null>}`. Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`. Single-file mode: `python3 main.py in.in out.out`.

Method: work on log-values (scale-free) — split off the inactive floor cluster, apply the insufficient-data rules, drop isolated glitches with a rolling median, then scan for the best level shift and slope change, check for an elevated segment that recovers (spike), and refine the onset from the split / hinge fit.
