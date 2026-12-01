#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun program/v1).

Reads each .in file (one JSON object with "timestamps" and "values") from
MAKEFUN_INPUT_DIR (default /input) and writes the matching .out file to
MAKEFUN_OUTPUT_DIR (default /output) with one JSON line:
{"label": <label>, "onset_time": <number or null>}.

Pure standard library, fully deterministic.
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right

LABELS_CHANGE = ("sustained_rise", "step_stable", "spike_recovery")


# ---------------------------------------------------------------- utilities

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def running_median(ys, half=2):
    """Median filter with window 2*half+1 (shrunk at the edges)."""
    out = []
    for i in range(len(ys)):
        out.append(median(ys[max(0, i - half): i + half + 1]))
    return out


# ------------------------------------------------------- floor / active split

def split_floor(ts, vs):
    """Return (active_ts, active_vs). Low inactive 'floor' readings are dropped
    when a clearly separated low cluster exists in log10 space."""
    n = len(vs)
    if n < 8:
        return ts, vs
    logs = [math.log10(v) for v in vs]
    # deterministic 1-D 2-means on log values
    srt = sorted(logs)
    c0 = srt[0]
    c1 = srt[-1]
    if c1 - c0 < 1e-12:
        return ts, vs
    assign = None
    for _ in range(100):
        new = [0 if abs(x - c0) <= abs(x - c1) else 1 for x in logs]
        if new == assign:
            break
        assign = new
        g0 = [x for x, a in zip(logs, assign) if a == 0]
        g1 = [x for x, a in zip(logs, assign) if a == 1]
        if not g0 or not g1:
            return ts, vs
        c0 = sum(g0) / len(g0)
        c1 = sum(g1) / len(g1)
    if c0 > c1:  # keep cluster 0 the low one
        assign = [1 - a for a in assign]
        c0, c1 = c1, c0
    g0 = [x for x, a in zip(logs, assign) if a == 0]
    g1 = [x for x, a in zip(logs, assign) if a == 1]
    sep = c1 - c0
    med0 = median(g0)
    g1s = sorted(g1)
    p5_1 = g1s[max(0, int(0.05 * len(g1s)))]
    # floor cluster: much lower than the active cluster and clearly detached
    if sep >= 0.58 and (p5_1 - med0) >= 0.42:
        low_idx = [i for i, a in enumerate(assign) if a == 0]
        high_idx = [i for i, a in enumerate(assign) if a == 1]
        # A low cluster that is a pure time prefix may be a pre-step baseline
        # rather than a floor: when the separation is under 10x and the high
        # cluster alone is a viable active series (15+ readings over 14+
        # days), keep the series whole so the step stays visible. (A high
        # cluster that fails those gates on its own is exactly the rule A/B
        # territory where the prefix really is inactive floor.)
        if max(ts[i] for i in low_idx) < min(ts[i] for i in high_idx):
            if sep < 1.0 and len(high_idx) >= 15 and (
                    max(ts[i] for i in high_idx) - min(ts[i] for i in high_idx) >= 14.0):
                return ts, vs
            t0 = min(ts[i] for i in low_idx)
            t1 = max(ts[i] for i in low_idx)
            head = [(ts[i], logs[i]) for i in low_idx
                    if ts[i] <= t0 + 0.7 * (t1 - t0)]
            if len(head) >= 3:
                mt = sum(p[0] for p in head) / len(head)
                mv = sum(p[1] for p in head) / len(head)
                den = sum((p[0] - mt) ** 2 for p in head)
                slope = (sum((p[0] - mt) * (p[1] - mv) for p in head) / den
                         if den > 1e-12 else 0.0)
                if slope >= 0.004:
                    return ts, vs
        if len(high_idx) >= 1:
            return [ts[i] for i in high_idx], [vs[i] for i in high_idx]
    return ts, vs


# ------------------------------------------------------------------ glitches

def glitch_flags(ys):
    """Isolated readings far from their neighbours (log space)."""
    n = len(ys)
    flags = [False] * n
    for i in range(n):
        neigh = [ys[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
        if not neigh:
            continue
        m = median(neigh)
        if abs(ys[i] - m) > 0.32:
            flags[i] = True
    return flags


# ------------------------------------------------------------- model fitting
# Prefix sums so a split's SSE is O(1): constant segments and constant->linear.

class Prefix:
    def __init__(self, ts, ys):
        n = len(ys)
        self.n = n
        self.sy = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        self.st = [0.0] * (n + 1)
        self.stt = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        for i in range(n):
            y = ys[i]
            t = ts[i]
            self.sy[i + 1] = self.sy[i] + y
            self.syy[i + 1] = self.syy[i] + y * y
            self.st[i + 1] = self.st[i] + t
            self.stt[i + 1] = self.stt[i] + t * t
            self.sty[i + 1] = self.sty[i] + t * y

    def const_sse(self, a, b):
        """SSE of ys[a:b] around its mean."""
        m = b - a
        if m <= 0:
            return 0.0
        s = self.sy[b] - self.sy[a]
        return (self.syy[b] - self.syy[a]) - s * s / m

    def mean(self, a, b):
        return (self.sy[b] - self.sy[a]) / max(1, b - a)

    def hinge_sse(self, i, tau):
        """SSE of the continuous kink model: constant level a up to time tau,
        then a + b*(t - tau) for indices >= i (b free, may be negative).
        Returns (sse, a, b). O(1) from the prefix sums."""
        n = self.n
        sy = self.sy[n]
        syy = self.syy[n]
        m = n - i
        if m <= 0:
            return self.const_sse(0, n), sy / n, 0.0
        st = self.st[n] - self.st[i]
        stt = self.stt[n] - self.stt[i]
        sy_post = self.sy[n] - self.sy[i]
        sty = self.sty[n] - self.sty[i]
        sx = st - m * tau
        sxx = stt - 2.0 * tau * st + m * tau * tau
        sxy = sty - tau * sy_post
        det = n * sxx - sx * sx
        if det <= 1e-12:
            return self.const_sse(0, n), sy / n, 0.0
        a = (sy * sxx - sx * sxy) / det
        b = (n * sxy - sx * sy) / det
        sse = syy - a * sy - b * sxy
        return (sse if sse > 0.0 else 0.0), a, b


# -------------------------------------------------------------- classification

def classify(ts, vs):
    """Return (label, onset_time or None). ts/vs are the raw series."""
    ats, avs = split_floor(ts, vs)
    n = len(avs)
    # Rule A: fewer than 15 active readings
    if n < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None

    ys = [math.log10(v) for v in avs]
    gl = glitch_flags(ys)
    sm = running_median(ys, 2)
    pf = Prefix(ats, sm)

    # noise scale from successive diffs of the raw log series (robust)
    diffs = [abs(ys[i + 1] - ys[i]) for i in range(n - 1) if not gl[i] and not gl[i + 1]]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.02
    delta = max(0.055, 4.0 * sigma)          # minimum real level shift (log10)
    base_n = min(n, max(8, n // 4))
    base = median(sm[:base_n])

    # ---- scan step (const->const) splits and rise (continuous kink) splits
    best_step = None   # (sse, i)
    best_rise = None   # (sse, i, tau, slope)
    for i in range(4, n - 3):
        s_step = pf.const_sse(0, i) + pf.const_sse(i, n)
        if best_step is None or s_step < best_step[0]:
            best_step = (s_step, i)
        tau = 0.5 * (ats[i - 1] + ats[i])
        s_hinge, _a, slope = pf.hinge_sse(i, tau)
        if slope > 0.0 and (best_rise is None or s_hinge < best_rise[0]):
            best_rise = (s_hinge, i, tau, slope)

    def gates(i):
        """Confirmation gates for a change starting at index i."""
        pre_ok = i >= 6 and (ats[i - 1] - ats[0]) >= 10.0
        post_ok = (n - i) >= 7 and (ats[-1] - ats[i]) >= 14.0
        return pre_ok and post_ok

    def shift_at(i):
        return pf.mean(i, n) - pf.mean(0, i)

    step_cand = None
    if best_step is not None:
        i = best_step[1]
        if gates(i) and shift_at(i) >= delta:
            step_cand = (best_step[0], i)
    rise_cand = None
    if best_rise is not None:
        _, i, tau, slope = best_rise
        # rise: the kink's line must climb appreciably by the end, and the
        # data's final level must actually sit at least delta above base
        # (a hinge line can otherwise "climb" through a sub-threshold step)
        final_level = median(sm[-max(6, n // 5):])
        if (gates(i) and slope * (ats[-1] - tau) >= delta
                and final_level - base >= delta):
            rise_cand = (best_rise[0], i, tau)

    # ---- spike: elevated run on the smoothed series that later recovers
    spike = find_spike(ats, sm, base, delta, n)
    if spike is not None and gates(spike[0]):
        i = spike[0]
        return "spike_recovery", 0.5 * (ats[i - 1] + ats[i])

    if step_cand and rise_cand:
        # a genuine rise fits the kink model much better than a single step;
        # a genuine step fits the step model at least as well as the kink
        if rise_cand[0] < 0.92 * step_cand[0]:
            return "sustained_rise", rise_onset(ats, ys, pf, rise_cand, sigma, delta)
        i = step_cand[1]
        return "step_stable", 0.5 * (ats[i - 1] + ats[i])
    if rise_cand:
        return "sustained_rise", rise_onset(ats, ys, pf, rise_cand, sigma, delta)
    if step_cand:
        i = step_cand[1]
        # a step winner whose post segment itself climbs strongly in a second
        # stage is a two-stage rise
        if post_keeps_rising(pf, ats, i, delta):
            return "sustained_rise", 0.5 * (ats[i - 1] + ats[i])
        return "step_stable", 0.5 * (ats[i - 1] + ats[i])

    # ---- no confirmed change: rule C (tail departure) or no_change
    if tail_rule_c(ats, sm, gl, base, delta):
        return "insufficient_data", None
    return "no_change", None


def _win_slope(pf, a, b):
    mm = b - a
    if mm < 2:
        return 0.0
    st = pf.st[b] - pf.st[a]
    stt = pf.stt[b] - pf.stt[a]
    sy = pf.sy[b] - pf.sy[a]
    sty = pf.sty[b] - pf.sty[a]
    den = mm * stt - st * st
    return (mm * sty - st * sy) / den if den > 1e-12 else 0.0


def rise_onset(ats, ys, pf, rise_cand, sigma, delta):
    """Onset of a confirmed rise. Primary: the candidate point maximising the
    slope change between the 16-day windows before and after it (least-squares
    slopes of the smoothed log series). Fallbacks: the first median-3 crossing
    of baseline + max(0.07, 2.5*sigma) that never falls back, then the kink
    time. Returns a time (midpoint of the bracketing readings)."""
    _sse, i_h, tau = rise_cand
    n = len(ats)
    sm = running_median(ys, 2)
    # Earliest local-step departure: a jump of at least delta between the
    # medians of the 5 readings before and after i, with the series never
    # falling back near base afterwards. This catches a step-like first
    # stage of a two-stage rise, which windowed slopes cannot see.
    base_r = median(sm[:i_h]) if i_h >= 4 else median(sm[:max(4, n // 4)])
    suf = [0.0] * (n + 1)
    suf[n] = float("inf")
    for i in range(n - 1, -1, -1):
        suf[i] = sm[i] if sm[i] < suf[i + 1] else suf[i + 1]
    step_onset = None
    for i in range(6, n - 6):
        if ats[i - 1] - ats[0] < 10.0 or ats[-1] - ats[i] < 14.0:
            continue
        prev_med = median(sm[max(0, i - 5):i])
        jump = median(sm[i:i + 5]) - prev_med
        # the pre-window must sit at base (a jump out of a cycle trough is
        # not a step) and the new level must persist
        if (jump >= delta and prev_med >= base_r - 0.3 * delta
                and suf[i] >= base_r + 0.2 * delta):
            step_onset = 0.5 * (ats[i - 1] + ats[i])
            break
    W = 16.0
    best = None  # (score, i)
    for i in range(6, n - 6):
        if ats[i - 1] - ats[0] < 10.0 or ats[-1] - ats[i] < 14.0:
            continue
        a0 = bisect_left(ats, ats[i] - W)
        b1 = bisect_right(ats, ats[i] + W)
        if i - a0 < 4 or b1 - i < 4:
            continue
        s_after = _win_slope(pf, i, b1)
        if s_after <= 0.002:
            continue
        # the departure must actually start here, not merely lie inside the
        # forward window (a step a few days ahead otherwise wins early)
        if sm[min(n - 1, i + 2)] - sm[max(0, i - 2)] < 0.45 * delta:
            continue
        score = s_after - _win_slope(pf, a0, i)
        if best is None or score > best[0]:
            best = (score, i)
    if best is not None:
        i = best[1]
        slope_onset = 0.5 * (ats[i - 1] + ats[i])
        # Rescue a step-like first stage: if by the slope-change onset the
        # series has already climbed a good share of its total climb and a
        # much earlier local-step departure exists, the rise began there.
        if step_onset is not None and step_onset < slope_onset - 10.0:
            total_climb = median(sm[-max(6, n // 5):]) - base_r
            if total_climb > 0 and (sm[i] - base_r) >= 0.30 * total_climb:
                return step_onset
        return slope_onset
    if step_onset is not None:
        return step_onset
    med3 = running_median(ys, 1)
    base = median(sm[:i_h]) if i_h >= 4 else median(sm[:max(4, n // 4)])
    thr = base + max(0.07, 2.5 * sigma)
    floor_line = base + 0.015
    suf = [0.0] * (n + 1)
    suf[n] = float("inf")
    for i in range(n - 1, -1, -1):
        suf[i] = med3[i] if med3[i] < suf[i + 1] else suf[i + 1]
    for i in range(6, n - 6):
        if ats[i - 1] - ats[0] < 10.0:
            continue
        if (n - i) < 7 or (ats[-1] - ats[i]) < 14.0:
            break
        if med3[i] >= thr and sm[i] >= base + 0.045 and suf[i] >= floor_line:
            return 0.5 * (ats[i - 1] + ats[i])
    return tau


def post_keeps_rising(pf, ats, i, delta):
    n = pf.n
    if n - i < 8:
        return False
    mid = i + (n - i) // 2
    first = pf.mean(i, mid)
    second = pf.mean(mid, n)
    return (second - first) >= 0.6 * delta and ats[-1] - ats[i] >= 14.0


def find_spike(ats, sm, base, delta, n):
    """Find an elevated run (smoothed log above base+delta) of >=4 readings
    spanning >=1.5 days, followed by >=3 readings back near base.
    Return (start_idx, end_idx, pseudo_sse) or None."""
    hi = base + max(delta, 0.07)
    best = None
    i = 0
    while i < n:
        if sm[i] > hi:
            j = i
            while j < n and sm[j] > hi:
                j += 1
            peak = max(sm[i:j])
            a, b = i, j
            if b == n:
                # The run reaches the end of the series. If the tail level
                # has in fact recovered most of the way down (a spike whose
                # recovery plateau still sits above hi), re-cut the segment
                # where readings drop out of the spike's upper band.
                tail_med = median(sm[-8:]) if n >= 8 else median(sm)
                if tail_med <= base + 0.55 * (peak - base):
                    band = base + 0.6 * (peak - base)
                    k = i
                    while k < n and sm[k] > band:
                        k += 1
                    if k < n:
                        b = k
            cnt = b - a
            span = ats[b - 1] - ats[a]
            after = n - b
            if cnt >= 4 and span >= 1.5 and after >= 3:
                post = sm[b:]
                rec = median(post[:min(len(post), 8)])
                if rec <= base + 0.55 * (peak - base) and peak - base >= max(delta, 0.07):
                    # pseudo-SSE: reward tall, long spikes a little
                    pseudo = -(peak - base) * 10.0 - cnt * 0.01
                    if best is None or pseudo < best[2]:
                        best = (a, b, pseudo)
            i = max(b, i + 1)
        else:
            i += 1
    return best


def tail_rule_c(ats, sm, gl, base, delta):
    """Rule C: a clear upward departure only at the very end with 2..5 elevated
    active readings (glitches excluded) and tail span < 7 days."""
    n = len(ats)
    hi = base + max(delta, 0.06)
    # last index that is not elevated
    k = n - 1
    while k >= 0 and sm[k] > hi:
        k -= 1
    if k < 0 or k == n - 1:
        return False
    tail = list(range(k + 1, n))
    elev = [i for i in tail if not gl[i]]
    if not (2 <= len(elev) <= 5):
        return False
    # elevated tail must be clearly above base at its end (not decaying back)
    if sm[-1] <= hi:
        return False
    midpoint = 0.5 * (ats[k] + ats[k + 1])
    return (ats[-1] - midpoint) < 7.0


# ---------------------------------------------------------------------- main

def solve_one(path_in, path_out):
    with open(path_in, "r", encoding="utf-8") as f:
        data = json.loads(f.readline())
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = round(float(onset), 4)
        onset = min(max(onset, ts[0]), ts[-1])
    obj = {"label": label, "onset_time": onset}
    with open(path_out, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            stem = name[:-3]
            solve_one(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    sys.exit(main())
