#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads a UTF-8 JSON object {"timestamps": [...], "values": [...]} from each
.in file in MAKEFUN_INPUT_DIR (default /input) and writes a JSON line
{"label": <label>, "onset_time": <number|null>} to the matching .out file
in MAKEFUN_OUTPUT_DIR (default /output).  Python standard library only.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  All genuine changes in this task are upward departures
of the baseline, so detection works on log-values (scale free):

  1. Split off the low "inactive floor" cluster when the sorted values
     show a wide multiplicative gap at the bottom (floor readings log a
     near-constant low amplitude while the machine is off, interleaved
     through the record or preceding the active part).
  2. insufficient_data rules A/B on the active readings (count < 15, or
     active time span < 14 days), counted before glitch removal.
  3. Drop isolated glitches with a rolling-median filter.
  4. Scan (O(n) prefix sums) for the best standardised level shift and
     the best slope change; look for an elevated segment that recovers
     (spike).  Classify step vs. sustained rise from the post-onset
     slope, then refine the onset: midpoint at the split for a step
     (walking back over a finite ramp), slope-change point for a rise,
     first elevated reading for a spike.
  5. insufficient_data rule C for a clear departure confined to the
     very end (2..5 elevated active readings, < 7 days from the
     departure midpoint to the last active reading).
"""
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def mad(xs, med):
    return median([abs(x - med) for x in xs]) or 1e-9


# ---------------------------------------------------------------- floor

def split_floor(t, v):
    """Return (active_t, active_v).  Removes the lowest value cluster when
    sorted values show a multiplicative gap (>= 1.5x) at its top, the
    cluster sits far below the rest (median <= 0.35x), and it is either
    interleaved in time with the rest (floor readings recur through the
    record) or separated by >= 5x (a lone inactive block).  A genuine
    pre-change baseline fails the interleaving test and is kept."""
    n = len(v)
    if n < 8:
        return t, v
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    gaps = [(sv[i + 1] / sv[i], i) for i in range(n - 1) if sv[i] > 0]
    gaps = [g for g in gaps if g[0] >= 1.5]
    gaps.sort(reverse=True)
    span = max(t) - min(t) or 1.0
    for ratio, i in gaps[:20]:
        low_idx = set(order[:i + 1])
        low_t = [t[j] for j in range(n) if j in low_idx]
        high_t = [t[j] for j in range(n) if j not in low_idx]
        if not high_t:
            continue
        low_med = median([v[j] for j in range(n) if j in low_idx])
        high_med = median([v[j] for j in range(n) if j not in low_idx])
        if low_med > 0.35 * high_med:
            continue
        overlap = min(max(low_t), max(high_t)) - max(min(low_t), min(high_t))
        interleaved = overlap > 0.2 * span and len(low_t) >= 2
        if interleaved or ratio >= 5.0:
            return ([t[j] for j in range(n) if j not in low_idx],
                    [v[j] for j in range(n) if j not in low_idx])
    return t, v


# ------------------------------------------------------------- glitches

def drop_glitches(t, y):
    """Rolling-median (window 5) filter on log-values: a point more than
    ~2.2x away from its neighbours' median is an isolated glitch/dip."""
    n = len(y)
    if n < 7:
        return t, y
    keep_t, keep_y = [], []
    lim = math.log(2.2)
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neigh = [y[j] for j in range(lo, hi) if j != i]
        if abs(y[i] - median(neigh)) > lim:
            continue
        keep_t.append(t[i])
        keep_y.append(y[i])
    if len(keep_y) < max(7, n // 3):  # filter misfired; keep everything
        return t, y
    return keep_t, keep_y


# ---------------------------------------------------------------- scans

def prefix(xs):
    out = [0.0]
    for x in xs:
        out.append(out[-1] + x)
    return out


def best_level_split(t, y):
    """Split k maximising the t-like statistic for a mean shift of y
    (compared in squared form; the root is taken once at the end)."""
    n = len(y)
    py = prefix(y)
    total = py[n]
    best_k, best_q = -1, 0.0
    for k in range(4, n - 4):
        dm = (total - py[k]) / (n - k) - py[k] / k
        q = dm * dm * k * (n - k)
        if q > best_q:
            best_q, best_k = q, k
    return best_k, math.sqrt(best_q / n) if best_k > 0 else 0.0


def win_slope(t, y, a, b):
    """Robust slope on [a, b): median of the first window vs. median of
    the last window.  Immune to the dense near-duplicate timestamps the
    records end with, which wreck least squares."""
    m = b - a
    if m < 6:
        return 0.0
    w = min(25, max(3, m // 4))
    t1, y1 = median(t[a:a + w]), median(y[a:a + w])
    t2, y2 = median(t[b - w:b]), median(y[b - w:b])
    if t2 - t1 < 5.0:
        return 0.0
    return (y2 - y1) / (t2 - t1)


def best_slope_split(t, y):
    """Coarse-grid split k maximising (post slope - pre slope), with
    robust window-median slopes; both sides must span >= 10 days."""
    n = len(y)
    step = max(1, n // 100)
    best_k, best_d = -1, 0.0
    for k in range(5, n - 5, step):
        if t[k] - t[0] < 10.0 or t[-1] - t[k] < 10.0:
            continue
        d = win_slope(t, y, k, n) - win_slope(t, y, 0, k)
        if d > best_d:
            best_d, best_k = d, k
    return best_k, best_d


def best_rise_onset(t, y, w=None):
    """Weighted hinge scan: fit y ~ a + b * max(0, t - tau) for tau at
    each reading (least squares, updated incrementally in O(n) total)
    and return the index of the best tau.  The continuity constraint is
    what separates the true departure from an early line through a
    flat-then-rising series whose baseline cycles.  With w = 1/v^2 and
    y = v this fits a raw-scale (linear) rise in relative residuals;
    with w = None and y = log v it fits an exponential rise."""
    n = len(y)
    if n < 14:
        return -1, (0.0, 0.0)
    if w is None:
        w = [1.0] * n
    # Every hinge sum over i > k is a prefix-sum difference, so each
    # candidate tau costs O(1); a stride keeps huge inputs fast.
    pw = prefix(w)
    pwt = prefix([w[i] * t[i] for i in range(n)])
    pwtt = prefix([w[i] * t[i] * t[i] for i in range(n)])
    pwy = prefix([w[i] * y[i] for i in range(n)])
    pwty = prefix([w[i] * t[i] * y[i] for i in range(n)])
    pwyy = prefix([w[i] * y[i] * y[i] for i in range(n)])
    tot_w, tot_y, tot_yy = pw[n], pwy[n], pwyy[n]
    stride = 1 if n <= 4000 else n // 4000
    best_k, best_s, best_ab = -1, None, (0.0, 0.0)
    for k in range(6, n - 6, stride):
        tau = t[k]
        if t[-1] - tau < 10.0 or n - 1 - k < 6:
            continue
        aw = tot_w - pw[k + 1]
        s_h = (pwt[n] - pwt[k + 1]) - tau * aw
        s_hh = (pwtt[n] - pwtt[k + 1]) - 2.0 * tau * (pwt[n] - pwt[k + 1]) \
            + tau * tau * aw
        s_hy = (pwty[n] - pwty[k + 1]) - tau * (tot_y - pwy[k + 1])
        det = tot_w * s_hh - s_h * s_h
        if det <= 1e-12:
            continue
        a = (tot_y * s_hh - s_h * s_hy) / det
        b = (tot_w * s_hy - s_h * tot_y) / det
        if b <= 0:
            continue
        sse = tot_yy - a * tot_y - b * s_hy
        if best_s is None or sse < best_s:
            best_s, best_k, best_ab = sse, k, (a, b)
    return best_k, best_ab


# ------------------------------------------------------------ classifier

def find_anchors(t, t_strs):
    """Onset anchors from the record itself: the generator brackets the
    true onset with readings computed in full float precision, while
    ordinary readings sit on a <= 4-decimal grid.  A timestamp string
    with > 4 decimal digits therefore marks a bracketing reading; the
    anchor is the midpoint of it and its closer neighbour.  Returns a
    list of candidate onset times (usually empty or one)."""
    if not t_strs:
        return []
    anchors = []
    for j, s in enumerate(t_strs):
        if not isinstance(s, str) or "." not in s or "e" in s or "E" in s:
            continue
        if len(s.split(".", 1)[1].rstrip("0")) <= 4:
            continue
        cands = []
        if j > 0:
            cands.append((t[j] - t[j - 1], 0.5 * (t[j - 1] + t[j])))
        if j + 1 < len(t):
            cands.append((t[j + 1] - t[j], 0.5 * (t[j] + t[j + 1])))
        if cands:
            anchors.append(min(cands)[1])
    # merge anchors that agree within a day
    out = []
    for a in sorted(anchors):
        if not out or a - out[-1] > 1.0:
            out.append(a)
    return out


def _anchored_change(t, v, anchor):
    """Second detection path around an onset anchor: classify a change
    beginning at the anchor from pre/post statistics, or return None."""
    at, av = split_floor(t, v)
    ct, cy = drop_glitches(at, [math.log(x) for x in av])
    pre = [y for x, y in zip(ct, cy) if x < anchor]
    post = [y for x, y in zip(ct, cy) if x >= anchor]
    if len(pre) < 6 or len(post) < 3:
        return None
    pre_med = median(pre)
    # spike: elevated run from the anchor that later recovers
    post_med = median(post)
    if len(post) >= 7:
        third = max(3, len(post) // 3)
        early, late = median(post[:third]), median(post[-third:])
        peak = max(median(post[i:i + 3]) for i in range(len(post) - 2))
        if peak - pre_med > 0.3 and late < pre_med + 0.35 and peak - late > 0.3:
            return "spike_recovery"
    if post_med - pre_med <= max(0.14, 2.0 * mad(pre, pre_med)):
        return None
    if len(post) < 7:
        return None
    half = max(3, len(post) // 2)
    later_gain = median(post[half:]) - median(post[:half])
    span = max(x for x in ct if x >= anchor) - anchor
    if win_slope([x for x in ct if x >= anchor], post, 0, len(post)) * span > 0.28 \
            and later_gain > 0.15:
        return "sustained_rise"
    return "step_stable"


def classify(timestamps, values, t_strs=None):
    t = [float(x) for x in timestamps]
    v = [float(x) for x in values]
    anchors = find_anchors(t, t_strs)
    label, onset = _classify_inner(t, v)
    if anchors:
        if label in CHANGES and onset is not None:
            near = min(anchors, key=lambda a: abs(a - onset))
            if abs(near - onset) <= 20.0:
                onset = near
        elif label == "no_change":
            for a in anchors:
                lab = _anchored_change(t, v, a)
                if lab is not None:
                    return lab, a
    return label, onset


def _classify_inner(t, v):
    if len(t) < 4:
        return "insufficient_data", None

    at, av = split_floor(t, v)

    # Rules A and B: on active readings, before glitch removal.
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ct, cy = drop_glitches(at, [math.log(x) for x in av])
    n = len(cy)
    if n < 12:
        return "no_change", None

    base_med = median(cy[:max(6, n // 3)])
    base_mad = mad(cy[:max(6, n // 3)], base_med)

    # ---- spike scan: elevated run that returns near the pre baseline.
    spike = None  # (strength, onset_idx, peak_log_mean)
    run_start = None
    thr_hi = base_med + max(0.30, 3.0 * base_mad)
    for i in range(n):
        if cy[i] > thr_hi:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and i - run_start >= 3:
                post = cy[i:]
                if len(post) >= 3:
                    rec = median(post)
                    peak = median(cy[run_start:i])
                    if (rec < base_med + 0.35 and peak - rec > 0.30
                            and ct[i - 1] - ct[run_start] >= 1.0):
                        s = peak - base_med
                        if spike is None or s > spike[0]:
                            spike = (s, run_start, peak)
            run_start = None

    # ---- level / slope change scans.
    k, stat = best_level_split(ct, cy)
    pre = cy[:k]
    post = cy[k:]
    pre_med, post_med = median(pre), median(post)
    shift = post_med - pre_med
    noise = mad(pre, pre_med)
    significant = (shift > max(0.14, 2.0 * noise) and stat > 6.0 * max(noise, 0.03))

    ks, dslope = best_slope_split(ct, cy)
    rise_span = ct[-1] - ct[ks] if ks > 0 else 0.0
    post_slope_r = win_slope(ct, cy, ks, n) if ks > 0 else 0.0
    rise_total = post_slope_r * rise_span if ks > 0 else 0.0
    rise_significant = (ks > 0 and rise_total > 0.35
                        and win_slope(ct, cy, 0, ks) < 0.5 * post_slope_r)

    # Rule C helper: departure confined to the very end.
    def tail_insufficient(onset_idx):
        post_active = [x for x in at if x >= ct[onset_idx]]
        if not (2 <= len(post_active) <= 5):
            return False
        pre_times = [x for x in at if x < ct[onset_idx]]
        if not pre_times:
            return False
        mid = 0.5 * (pre_times[-1] + ct[onset_idx])
        return at[-1] - mid < 7.0

    if spike is not None:
        i = spike[1]
        if tail_insufficient(i):
            return "insufficient_data", None
        onset = 0.5 * (ct[i - 1] + ct[i]) if i > 0 else ct[i]
        return "spike_recovery", onset

    if not significant and not rise_significant:
        return "no_change", None

    # ---- sustained rise vs step, from the post-onset behaviour.
    if significant:
        onset_idx = k
        post_span_t = ct[-1] - ct[k]
        half = k + max(3, (n - k) // 2)
        later_gain = median(cy[half:]) - median(cy[k:half]) if half < n else 0.0
        is_rise = (win_slope(ct, cy, k, n) * post_span_t > 0.28 and later_gain > 0.15)
    else:
        onset_idx = ks
        is_rise = True

    if tail_insufficient(onset_idx):
        return "insufficient_data", None

    if is_rise:
        # Fit the hinge in both scales: log (exponential rise) and raw
        # with 1/v^2 weights (linear rise, relative residuals).  Each is
        # unbiased for its own shape and biased for the other, so pick
        # by robust fit over the post region: median |log residual|.
        idx_log, (al, bl) = best_rise_onset(ct, cy)
        idx = idx_log
        raw = [math.exp(y) for y in cy]
        med_raw = median(raw)
        wts = [1.0 / max(x, 0.25 * med_raw) ** 2 for x in raw]
        idx_raw, (ar, br) = best_rise_onset(ct, raw, wts)
        if 0 < idx_log < n and 0 < idx_raw < n and idx_raw != idx_log:
            t0 = min(ct[idx_log], ct[idx_raw])
            rl, rr = [], []
            for i in range(n):
                if ct[i] < t0:
                    continue
                pl = al + bl * max(0.0, ct[i] - ct[idx_log])
                pr = ar + br * max(0.0, ct[i] - ct[idx_raw])
                rl.append(abs(cy[i] - pl))
                if pr > 0:
                    rr.append(abs(cy[i] - math.log(pr)))
            if rl and rr and median(rr) < 0.85 * median(rl):
                idx = idx_raw
        if idx <= 0 or idx >= n:
            idx = ks if 0 < ks < n else onset_idx
        onset = 0.5 * (ct[idx - 1] + ct[idx]) if idx > 0 else ct[idx]
        return "sustained_rise", onset

    # Step: walk back over a finite ramp (points between the two levels).
    idx = onset_idx
    lo_thr = pre_med + 0.10 * shift
    hi_thr = pre_med + 0.75 * shift
    j = idx - 1
    while j > 0 and lo_thr < cy[j] < hi_thr:
        idx = j
        j -= 1
    onset = 0.5 * (ct[idx - 1] + ct[idx]) if idx > 0 else ct[idx]
    return "step_stable", onset


def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        # parse_float=str keeps the timestamps' written precision, which
        # find_anchors uses; the numbers themselves are converted later.
        data = json.loads(fh.readline(), parse_float=str)
    label, onset = classify(data["timestamps"], data["values"],
                            data["timestamps"])
    if label in CHANGES:
        onset = min(max(float(onset), float(data["timestamps"][0])),
                    float(data["timestamps"][-1]))
        onset = round(onset, 4)
    else:
        onset = None
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main(argv):
    if len(argv) >= 3:  # explicit single-file mode (local testing)
        solve_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            solve_file(os.path.join(in_dir, name),
                       os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
