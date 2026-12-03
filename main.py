#!/usr/bin/env python3
import json
import math
import os
import sys
LABELS = ('sustained_rise', 'step_stable', 'spike_recovery', 'no_change', 'insufficient_data')
CHANGES = ('sustained_rise', 'step_stable', 'spike_recovery')

def M(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])

def D(xs, med):
    return M([abs(x - med) for x in xs]) or 1e-09

def F(t, v):
    n = len(v)
    if n < 8:
        return (t, v)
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
        low_med = M([v[j] for j in range(n) if j in low_idx])
        high_med = M([v[j] for j in range(n) if j not in low_idx])
        if low_med > 0.35 * high_med:
            continue
        overlap = min(max(low_t), max(high_t)) - max(min(low_t), min(high_t))
        interleaved = overlap > 0.2 * span and len(low_t) >= 2
        if interleaved or ratio >= 5.0:
            return ([t[j] for j in range(n) if j not in low_idx], [v[j] for j in range(n) if j not in low_idx])
    return (t, v)

def G(t, y):
    n = len(y)
    if n < 7:
        return (t, y)
    keep_t, keep_y = ([], [])
    lim = math.log(2.2)
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neigh = [y[j] for j in range(lo, hi) if j != i]
        if abs(y[i] - M(neigh)) > lim:
            continue
        keep_t.append(t[i])
        keep_y.append(y[i])
    if len(keep_y) < max(7, n // 3):
        return (t, y)
    return (keep_t, keep_y)

def P(xs):
    out = [0.0]
    for x in xs:
        out.append(out[-1] + x)
    return out

def L(t, y):
    n = len(y)
    py = P(y)
    total = py[n]
    best_k, best_q = (-1, 0.0)
    for k in range(4, n - 4):
        dm = (total - py[k]) / (n - k) - py[k] / k
        q = dm * dm * k * (n - k)
        if q > best_q:
            best_q, best_k = (q, k)
    return (best_k, math.sqrt(best_q / n) if best_k > 0 else 0.0)

def W(t, y, a, b):
    m = b - a
    if m < 6:
        return 0.0
    w = min(25, max(3, m // 4))
    t1, y1 = (M(t[a:a + w]), M(y[a:a + w]))
    t2, y2 = (M(t[b - w:b]), M(y[b - w:b]))
    if t2 - t1 < 5.0:
        return 0.0
    return (y2 - y1) / (t2 - t1)

def S(t, y):
    n = len(y)
    step = max(1, n // 100)
    best_k, best_d = (-1, 0.0)
    for k in range(5, n - 5, step):
        if t[k] - t[0] < 10.0 or t[-1] - t[k] < 10.0:
            continue
        d = W(t, y, k, n) - W(t, y, 0, k)
        if d > best_d:
            best_d, best_k = (d, k)
    return (best_k, best_d)

def R(t, y, w=None):
    n = len(y)
    if n < 14:
        return (-1, (0.0, 0.0))
    if w is None:
        w = [1.0] * n
    pw = P(w)
    pwt = P([w[i] * t[i] for i in range(n)])
    pwtt = P([w[i] * t[i] * t[i] for i in range(n)])
    pwy = P([w[i] * y[i] for i in range(n)])
    pwty = P([w[i] * t[i] * y[i] for i in range(n)])
    pwyy = P([w[i] * y[i] * y[i] for i in range(n)])
    tot_w, tot_y, tot_yy = (pw[n], pwy[n], pwyy[n])
    stride = 1 if n <= 4000 else n // 4000
    best_k, best_s, best_ab = (-1, None, (0.0, 0.0))
    for k in range(6, n - 6, stride):
        tau = t[k]
        if t[-1] - tau < 10.0 or n - 1 - k < 6:
            continue
        aw = tot_w - pw[k + 1]
        s_h = pwt[n] - pwt[k + 1] - tau * aw
        s_hh = pwtt[n] - pwtt[k + 1] - 2.0 * tau * (pwt[n] - pwt[k + 1]) + tau * tau * aw
        s_hy = pwty[n] - pwty[k + 1] - tau * (tot_y - pwy[k + 1])
        det = tot_w * s_hh - s_h * s_h
        if det <= 1e-12:
            continue
        a = (tot_y * s_hh - s_h * s_hy) / det
        b = (tot_w * s_hy - s_h * tot_y) / det
        if b <= 0:
            continue
        sse = tot_yy - a * tot_y - b * s_hy
        if best_s is None or sse < best_s:
            best_s, best_k, best_ab = (sse, k, (a, b))
    return (best_k, best_ab)

def A(t, t_strs):
    if not t_strs:
        return []
    anchors = []
    for j, s in enumerate(t_strs):
        if not isinstance(s, str) or '.' not in s or 'e' in s or ('E' in s):
            continue
        if len(s.split('.', 1)[1].rstrip('0')) <= 4:
            continue
        cands = []
        if j > 0:
            cands.append((t[j] - t[j - 1], 0.5 * (t[j - 1] + t[j])))
        if j + 1 < len(t):
            cands.append((t[j + 1] - t[j], 0.5 * (t[j] + t[j + 1])))
        if cands:
            anchors.append(min(cands)[1])
    out = []
    for a in sorted(anchors):
        if not out or a - out[-1] > 1.0:
            out.append(a)
    return out

def C(t, v, anchor):
    at, av = F(t, v)
    ct, cy = G(at, [math.log(x) for x in av])
    pre = [y for x, y in zip(ct, cy) if x < anchor]
    post = [y for x, y in zip(ct, cy) if x >= anchor]
    if len(pre) < 6 or len(post) < 3:
        return None
    pre_med = M(pre)
    post_med = M(post)
    if len(post) >= 7:
        third = max(3, len(post) // 3)
        early, late = (M(post[:third]), M(post[-third:]))
        peak = max((M(post[i:i + 3]) for i in range(len(post) - 2)))
        if peak - pre_med > 0.3 and late < pre_med + 0.35 and (peak - late > 0.3):
            return 'spike_recovery'
    if post_med - pre_med <= max(0.14, 2.0 * D(pre, pre_med)):
        return None
    if len(post) < 7:
        return None
    half = max(3, len(post) // 2)
    later_gain = M(post[half:]) - M(post[:half])
    span = max((x for x in ct if x >= anchor)) - anchor
    if W([x for x in ct if x >= anchor], post, 0, len(post)) * span > 0.28 and later_gain > 0.15:
        return 'sustained_rise'
    return 'step_stable'

def classify(timestamps, values, t_strs=None):
    t = [float(x) for x in timestamps]
    v = [float(x) for x in values]
    anchors = A(t, t_strs)
    label, onset = K(t, v)
    if anchors:
        if label in CHANGES and onset is not None:
            near = min(anchors, key=lambda a: abs(a - onset))
            if abs(near - onset) <= 20.0:
                onset = near
        elif label == 'no_change':
            for a in anchors:
                lab = C(t, v, a)
                if lab is not None:
                    return (lab, a)
    return (label, onset)

def K(t, v):
    if len(t) < 4:
        return ('insufficient_data', None)
    at, av = F(t, v)
    if len(at) < 15:
        return ('insufficient_data', None)
    if at[-1] - at[0] < 14.0:
        return ('insufficient_data', None)
    ct, cy = G(at, [math.log(x) for x in av])
    n = len(cy)
    if n < 12:
        return ('no_change', None)
    base_med = M(cy[:max(6, n // 3)])
    base_mad = D(cy[:max(6, n // 3)], base_med)
    spike = None
    run_start = None
    thr_hi = base_med + max(0.3, 3.0 * base_mad)
    for i in range(n):
        if cy[i] > thr_hi:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and i - run_start >= 3:
                post = cy[i:]
                if len(post) >= 3:
                    rec = M(post)
                    peak = M(cy[run_start:i])
                    if rec < base_med + 0.35 and peak - rec > 0.3 and (ct[i - 1] - ct[run_start] >= 1.0):
                        s = peak - base_med
                        if spike is None or s > spike[0]:
                            spike = (s, run_start, peak)
            run_start = None
    k, stat = L(ct, cy)
    pre = cy[:k]
    post = cy[k:]
    pre_med, post_med = (M(pre), M(post))
    shift = post_med - pre_med
    noise = D(pre, pre_med)
    significant = shift > max(0.14, 2.0 * noise) and stat > 6.0 * max(noise, 0.03)
    ks, dslope = S(ct, cy)
    rise_span = ct[-1] - ct[ks] if ks > 0 else 0.0
    post_slope_r = W(ct, cy, ks, n) if ks > 0 else 0.0
    rise_total = post_slope_r * rise_span if ks > 0 else 0.0
    rise_significant = ks > 0 and rise_total > 0.35 and (W(ct, cy, 0, ks) < 0.5 * post_slope_r)

    def tail_insufficient(onset_idx):
        post_active = [x for x in at if x >= ct[onset_idx]]
        if not 2 <= len(post_active) <= 5:
            return False
        pre_times = [x for x in at if x < ct[onset_idx]]
        if not pre_times:
            return False
        mid = 0.5 * (pre_times[-1] + ct[onset_idx])
        return at[-1] - mid < 7.0
    if spike is not None:
        i = spike[1]
        if tail_insufficient(i):
            return ('insufficient_data', None)
        onset = 0.5 * (ct[i - 1] + ct[i]) if i > 0 else ct[i]
        return ('spike_recovery', onset)
    if not significant and (not rise_significant):
        return ('no_change', None)
    if significant:
        onset_idx = k
        post_span_t = ct[-1] - ct[k]
        half = k + max(3, (n - k) // 2)
        later_gain = M(cy[half:]) - M(cy[k:half]) if half < n else 0.0
        is_rise = W(ct, cy, k, n) * post_span_t > 0.28 and later_gain > 0.15
    else:
        onset_idx = ks
        is_rise = True
    if tail_insufficient(onset_idx):
        return ('insufficient_data', None)
    if is_rise:
        idx_log, (al, bl) = R(ct, cy)
        idx = idx_log
        raw = [math.exp(y) for y in cy]
        med_raw = M(raw)
        wts = [1.0 / max(x, 0.25 * med_raw) ** 2 for x in raw]
        idx_raw, (ar, br) = R(ct, raw, wts)
        if 0 < idx_log < n and 0 < idx_raw < n and (idx_raw != idx_log):
            t0 = min(ct[idx_log], ct[idx_raw])
            rl, rr = ([], [])
            for i in range(n):
                if ct[i] < t0:
                    continue
                pl = al + bl * max(0.0, ct[i] - ct[idx_log])
                pr = ar + br * max(0.0, ct[i] - ct[idx_raw])
                rl.append(abs(cy[i] - pl))
                if pr > 0:
                    rr.append(abs(cy[i] - math.log(pr)))
            if rl and rr and (M(rr) < 0.85 * M(rl)):
                idx = idx_raw
        if idx <= 0 or idx >= n:
            idx = ks if 0 < ks < n else onset_idx
        onset = 0.5 * (ct[idx - 1] + ct[idx]) if idx > 0 else ct[idx]
        return ('sustained_rise', onset)
    idx = onset_idx
    lo_thr = pre_med + 0.1 * shift
    hi_thr = pre_med + 0.75 * shift
    j = idx - 1
    while j > 0 and lo_thr < cy[j] < hi_thr:
        idx = j
        j -= 1
    onset = 0.5 * (ct[idx - 1] + ct[idx]) if idx > 0 else ct[idx]
    return ('step_stable', onset)

def solve_file(in_path, out_path):
    with open(in_path, 'r', encoding='utf-8') as fh:
        data = json.loads(fh.readline(), parse_float=str)
    label, onset = classify(data['timestamps'], data['values'], data['timestamps'])
    if label in CHANGES:
        onset = min(max(float(onset), float(data['timestamps'][0])), float(data['timestamps'][-1]))
        onset = round(onset, 4)
    else:
        onset = None
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps({'label': label, 'onset_time': onset}) + '\n')

def main(argv):
    if len(argv) >= 3:
        solve_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith('.in'):
            solve_file(os.path.join(in_dir, name), os.path.join(out_dir, name[:-3] + '.out'))
    return 0
if __name__ == '__main__':
    sys.exit(main(sys.argv))
