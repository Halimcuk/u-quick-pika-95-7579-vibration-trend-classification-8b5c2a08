#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series (a JSON line with
``timestamps`` and ``values``) from each ``.in`` file in
``MAKEFUN_INPUT_DIR`` (default ``/input``) and writes one JSON line with
``label`` and ``onset_time`` to the matching ``.out`` file in
``MAKEFUN_OUTPUT_DIR`` (default ``/output``).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.

Method (standard library only, fully deterministic):
  1. Separate the low inactive-floor readings from the working level by
     the largest multiplicative gap in the sorted values, guarded so a
     step or spike jump is never mistaken for a floor.
  2. Drop isolated sensor glitches, then compress the active readings
     into short time-ordered bins of median log-amplitude.
  3. Fit three change shapes on the binned profile by least squares
     (a step, a continuous rise, a spike that returns to base) and pick
     the best by BIC, subject to effect-size floors.
  4. Apply the brief's confirmation rules (enough readings and span on
     both sides of onset) and its tail-departure rule, then refine the
     onset from the fitted kink, the same fit in value space, and the
     first sustained crossing of the fitted levels.
"""

import json
import math
import os
import statistics
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


# ---------------------------------------------------------------- floor split

def _floor_threshold(pairs, use_median_ref=False):
    """Threshold separating inactive floor readings from the working level.

    ``pairs`` is a list of (time, value) sorted by value.  Candidate gaps
    are multiplicative jumps over 1.5x, tried largest first.  A gap counts
    only when the lower group is genuinely low (its max is under half the
    upper group's median and under 0.4x a top reference value, which keeps
    a spike's or a step's jump gap from being mistaken for a floor) and
    the two groups interleave in time (a step or rise jump separates
    cleanly in time, a floor does not).  On the second pass the reference
    is the median of the survivors instead, so a second split must
    separate something far below the survivors' own working level rather
    than a pre-step baseline from its step.
    """
    s = [p[1] for p in pairs]
    n = len(s)
    # Reference level: the 90th percentile on the first pass (a top value,
    # robust even when the floor is the majority of readings); the median
    # of the survivors on the second pass.
    ref = s[n // 2] if use_median_ref else s[int(0.9 * (n - 1))]
    gaps = [(s[i + 1] / s[i], i) for i in range(n - 1)
            if s[i] > 0 and s[i + 1] / s[i] > 1.5]
    gaps.sort(reverse=True)
    for _gap, i in gaps:
        if i + 1 < 2:
            continue
        upper = pairs[i + 1:]
        lower = pairs[:i + 1]
        if len(upper) < 5:
            # A split that leaves only a handful of readings above it is
            # splitting off glitches, not a floor.
            continue
        umed = sorted(p[1] for p in upper)[len(upper) // 2]
        if s[i] >= 0.5 * umed or s[i] >= 0.4 * ref:
            continue
        lt = [p[0] for p in lower]
        ut = [p[0] for p in upper]
        if min(ut) > max(lt) or max(ut) < min(lt):
            continue
        return math.sqrt(s[i] * s[i + 1])
    return None


def active_split(t, v):
    """Active readings as (time, log value), with the inactive floor out.

    The floor sits at the bottom, separated by a gap from the working
    level.  The split is found twice: a sparse floor cluster can itself
    contain a big internal gap, so the survivors are re-checked once.
    """
    pairs = sorted(zip(t, v), key=lambda p: p[1])
    thr = _floor_threshold(pairs)
    if thr is None:
        return [(ti, math.log(vi)) for ti, vi in zip(t, v)]
    rest = [p for p in pairs if p[1] >= thr]
    thr2 = _floor_threshold(rest, use_median_ref=True)
    if thr2 is not None:
        thr = thr2
    return [(ti, math.log(vi)) for ti, vi in zip(t, v) if vi >= thr]


# ------------------------------------------------------------------ cleaning

def deglitch(act):
    """Drop isolated readings far from the median of their neighbours."""
    out = []
    n = len(act)
    for i, (ti, yi) in enumerate(act):
        nb = [act[j][1] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if len(nb) >= 4 and abs(yi - statistics.median(nb)) > 0.9:
            continue
        out.append((ti, yi))
    return out if len(out) >= 10 else act


def make_bins(act, per=None, maxbins=120):
    """Time-ordered bins of median log-amplitude (``per`` readings each)."""
    if per is None:
        per = 5 if len(act) >= 40 else (3 if len(act) >= 24 else 2)
    bins = []
    for i in range(0, len(act), per):
        seg = act[i:i + per]
        bins.append({
            "t0": seg[0][0],
            "t1": seg[-1][0],
            "tm": statistics.median([a[0] for a in seg]),
            "y": statistics.median([a[1] for a in seg]),
            "n": len(seg),
        })
    while len(bins) > maxbins:
        merged = []
        for i in range(0, len(bins) - 1, 2):
            a, b = bins[i], bins[i + 1]
            merged.append({
                "t0": a["t0"], "t1": b["t1"],
                "tm": (a["tm"] * a["n"] + b["tm"] * b["n"]) / (a["n"] + b["n"]),
                "y": statistics.median([a["y"], b["y"]]),
                "n": a["n"] + b["n"],
            })
        if len(bins) % 2:
            merged.append(bins[-1])
        bins = merged
    return bins


# -------------------------------------------------------------- model fits

def fit_models(bins, values):
    """Least-squares fits of step / rise / spike on the binned profile.

    ``values`` selects value space instead of log space.  Returns the
    total constant-fit SSE plus the best (sse, kink bin, ...) per model.
    Prefix sums make every candidate fit O(1).
    """
    n = len(bins)
    ys = [math.exp(b["y"]) if values else b["y"] for b in bins]
    ts = [b["tm"] for b in bins]

    def prefix(arr):
        out = [0.0]
        for x in arr:
            out.append(out[-1] + x)
        return out

    sy = prefix(ys)
    syy = prefix([y * y for y in ys])

    def sse_const(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = sy[b] - sy[a]
        ss = syy[b] - syy[a]
        return max(0.0, ss - s * s / m)

    def mean(a, b):
        return (sy[b] - sy[a]) / max(1, b - a)

    tot = sse_const(0, n)
    # Step: two independent levels, jump allowed.
    best1 = (float("inf"), None)
    for s in range(2, n - 1):
        e = sse_const(0, s) + sse_const(s, n)
        if e < best1[0]:
            best1 = (e, s)
    # Rise: flat, then a line starting at the pre-level (continuous kink).
    best2 = (float("inf"), None, 0.0, 0.0)
    for s in range(2, n - 1):
        sdt = sdt2 = sdty = 0.0
        sytot = sy[n]
        for j in range(s, n):
            dt = ts[j] - ts[s]
            sdt += dt
            sdt2 += dt * dt
            sdty += dt * ys[j]
        det = n * sdt2 - sdt * sdt
        if abs(det) < 1e-12:
            continue
        a = (sytot * sdt2 - sdt * sdty) / det
        b = (n * sdty - sdt * sytot) / det
        e = 0.0
        for j in range(n):
            pred = a if j < s else a + b * (ts[j] - ts[s])
            e += (ys[j] - pred) ** 2
        if e < best2[0]:
            best2 = (e, s, b, a)
    # Spike: base level, one elevated plateau, back to a (possibly
    # different) base level.
    best3 = (float("inf"), None, None)
    for s in range(2, n - 2):
        for r in range(s + 1, n):
            e = sse_const(0, s) + sse_const(s, r) + sse_const(r, n)
            if e < best3[0]:
                best3 = (e, s, r)
    return tot, best1, best2, best3, mean


def bic(n, sse, k):
    return n * math.log(max(sse, 1e-9) / n) + k * math.log(n)


def kink_time(bins, s):
    """Onset estimate for a kink at bin ``s``: the gap between bins."""
    if s is None or s <= 0 or s >= len(bins):
        return None
    return (bins[s - 1]["t1"] + bins[s]["t0"]) / 2


def t_stat_step(n, sse, s, d):
    if n <= 3 or s is None or s < 1 or s >= n:
        return 0.0
    sig2 = sse / max(1, n - 2)
    var = sig2 * (1.0 / s + 1.0 / (n - s))
    return abs(d) / math.sqrt(var) if var > 0 else 0.0


def t_stat_rise(n, sse, s, slope, ts):
    if n <= 3 or s is None:
        return 0.0
    sdt = sum(ts[j] - ts[s] for j in range(s, n))
    sdt2 = sum((ts[j] - ts[s]) ** 2 for j in range(s, n))
    det = n * sdt2 - sdt * sdt
    if det <= 1e-12:
        return 0.0
    sig2 = sse / max(1, n - 2)
    return abs(slope) / math.sqrt(sig2 * n / det) if sig2 > 0 else 0.0


def t_stat_spike(n, sse, s, r, elev):
    if n <= 4 or s is None or r is None:
        return 0.0
    n_base = s + (n - r)
    n_mid = r - s
    if n_base < 1 or n_mid < 1:
        return 0.0
    sig2 = sse / max(1, n - 3)
    var = sig2 * (1.0 / n_base + 1.0 / n_mid)
    return abs(elev) / math.sqrt(var) if var > 0 else 0.0


def post_slope_rise(bins, s):
    """Slope and total rise of the binned profile after bin ``s``."""
    ys = [b["y"] for b in bins]
    ts = [b["tm"] for b in bins]
    m = len(bins) - s
    if m < 3:
        return 0.0, 0.0
    mt = sum(ts[s:]) / m
    my = sum(ys[s:]) / m
    sxx = sum((x - mt) ** 2 for x in ts[s:])
    sxy = sum((x - mt) * (y - my) for x, y in zip(ts[s:], ys[s:]))
    if sxx <= 1e-12:
        return 0.0, 0.0
    slope = sxy / sxx
    return slope, slope * (ts[-1] - ts[s])


# ------------------------------------------------------------ onset refining

def crossing_onset(label, info, act, bins):
    """First sustained crossing of the fitted levels on raw readings.

    A trailing 5-reading median must cross the threshold and the next
    five readings must stay above it.  Steps cross the midpoint between
    the pre and post levels; spikes cross part-way up to the peak.
    """
    ys = [a[1] for a in act]
    ts = [a[0] for a in act]
    if len(act) < 10:
        return None
    sm = [statistics.median(ys[max(0, i - 4):i + 1]) for i in range(len(act))]
    if label == "spike_recovery":
        base = info["base"]
        peak = info["mid"]
        thr = base + 0.30 * (peak - base)
        for i in range(len(act)):
            if sm[i] > thr and (i + 5 >= len(act)
                                or statistics.median(ys[i + 1:i + 6])
                                > base + 0.15 * (peak - base)):
                return (ts[i - 1] + ts[i]) / 2 if i > 0 else ts[i]
        return None
    if label == "step_stable":
        thr = (info["pre"] + info["post"]) / 2
    else:
        thr = info["pre"] + 0.15 * info["total"]
    for i in range(len(act)):
        if sm[i] > thr and (i + 5 >= len(act)
                            or statistics.median(ys[i + 1:i + 6]) > thr):
            return (ts[i - 1] + ts[i]) / 2 if i > 0 else ts[i]
    return None


def suffix_min_onset(label, info, bins):
    """Earliest bin after which the profile never dips back to baseline."""
    ys = [b["y"] for b in bins]
    if label == "spike_recovery":
        base = info["base"]
        peak = info["mid"]
        thr = base + 0.30 * (peak - base)
        for s in range(len(bins)):
            if ys[s] > thr and (s + 1 >= len(bins)
                                or ys[s + 1] > base + 0.15 * (peak - base)):
                return (bins[s - 1]["t1"] + bins[s]["t0"]) / 2 if s > 0 else bins[s]["t0"]
        return (bins[info["s"] - 1]["t1"] + bins[info["s"]]["t0"]) / 2
    l0 = info["pre"]
    d = (info["post"] - info["pre"]) if label == "step_stable" else info["total"]
    thr = l0 + 0.10 * d
    for s in range(len(bins)):
        if min(ys[s:]) > thr:
            return (bins[s - 1]["t1"] + bins[s]["t0"]) / 2 if s > 0 else bins[s]["t0"]
    return (bins[info["s"] - 1]["t1"] + bins[info["s"]]["t0"]) / 2


def rule_c_or_nochange(act):
    """A clear upward departure only at the very end is not a change.

    Rule C: 2 to 5 elevated readings at the tail, with the last active
    timestamp less than 7 days after the midpoint between the last
    pre-departure reading and the first elevated tail reading.  A restart
    transient, a return to an earlier high regime, or a lone glitch does
    not trigger it.
    """
    if len(act) < 20:
        return "no_change", None
    base = statistics.median([a[1] for a in act[:-8]])
    tail = act[-8:]
    run = 0
    for a in reversed(tail):
        if a[1] > base + 0.15:
            run += 1
        else:
            break
    if 2 <= run <= 5:
        first_elev = tail[len(tail) - run]
        pre_dep = [a for a in act if a[0] < first_elev[0]]
        if pre_dep:
            mid = (pre_dep[-1][0] + first_elev[0]) / 2
            if act[-1][0] - mid < 7:
                early = statistics.median([a[1] for a in act[:max(8, len(act) // 4)]])
                tail_med = statistics.median([a[1] for a in tail[len(tail) - run:]])
                if abs(tail_med - early) < 0.15:
                    return "no_change", None
                if tail[-1][1] < base + 0.15 and run >= 3:
                    return "no_change", None
                return "insufficient_data", None
    return "no_change", None


# -------------------------------------------------------------------- solver

def solve(timestamps, values):
    """Classify one series; returns (label, onset_time or None)."""
    # Keep only finite, positive, time-ordered readings.
    pairs = sorted(
        (t, v) for t, v in zip(timestamps, values)
        if isinstance(t, (int, float)) and isinstance(v, (int, float))
        and math.isfinite(t) and math.isfinite(v) and v > 0
    )
    if len(pairs) < 4:
        return "insufficient_data", None
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]

    act = active_split(ts, vs)
    # Rules A and B: too few active readings, or too short an active span.
    if len(act) < 15:
        return "insufficient_data", None
    if act[-1][0] - act[0][0] < 14:
        return "insufficient_data", None

    clean = deglitch(act)
    bins = make_bins(clean)
    n = len(bins)
    _tot, b1, b2, b3, mean = fit_models(bins, False)
    _t2, vb1, vb2, vb3, _m2 = fit_models(bins, True)

    cands = []
    s1 = b1[1]
    if s1 is not None:
        d1 = mean(s1, n) - mean(0, s1)
        cands.append(("step", bic(n, b1[0], 3), {
            "s": s1, "d": d1, "pre": mean(0, s1), "post": mean(s1, n),
            "t": t_stat_step(n, b1[0], s1, d1)}))
    s2 = b2[1]
    if s2 is not None:
        slope = b2[2]
        total2 = slope * (bins[-1]["tm"] - bins[s2]["tm"])
        cands.append(("rise", bic(n, b2[0], 3), {
            "s": s2, "slope": slope, "total": total2, "pre": mean(0, s2),
            "t": t_stat_rise(n, b2[0], s2, slope, [b["tm"] for b in bins])}))
    s3, r3 = b3[1], b3[2]
    if s3 is not None:
        base = mean(0, s3)
        mid = mean(s3, r3)
        post = mean(r3, n)
        cands.append(("spike", bic(n, b3[0], 4), {
            "s": s3, "r": r3, "base": base, "mid": mid, "post": post,
            "t": t_stat_spike(n, b3[0], s3, r3, mid - base)}))
    cands.sort(key=lambda c: c[1])

    label = None
    info = None
    unconfirmed = False
    for name, _bc, inf in cands:
        if name == "spike":
            elev = inf["mid"] - inf["base"]
            rec = inf["post"] - inf["base"]
            drop = inf["mid"] - inf["post"]
            kt = kink_time(bins, inf["s"])
            rt = kink_time(bins, inf["r"])
            raw_elev = [a for a in act
                        if kt is not None and rt is not None
                        and kt <= a[0] < rt and a[1] > inf["base"] + 0.2]
            pre = [a for a in act if a[0] < kt] if kt is not None else []
            pre_ok = (len(pre) >= 6 and (pre[-1][0] - pre[0][0]) >= 10
                      if pre else False)
            span = (raw_elev[-1][0] - raw_elev[0][0]) if len(raw_elev) >= 2 else 0.0
            # A spike must actually fall back: a drop over 0.30 keeps a
            # step's overshoot from being read as a spike recovery.
            if (elev > 0.30 and rec < 0.45 and drop > 0.30 and inf["t"] > 2.5
                    and ((len(raw_elev) >= 4 and span >= 1.4)
                         or (len(raw_elev) >= 3 and span >= 2.5))
                    and pre_ok):
                label = "spike_recovery"
                info = inf
                break
            if elev > 0.30 and rec < 0.45 and drop > 0.25:
                unconfirmed = True
        elif name == "rise":
            if inf["total"] > 0.30 and inf["slope"] > 0 and inf["t"] > 2.5:
                label = "sustained_rise"
                info = inf
                break
        elif name == "step":
            if inf["d"] > 0.16 and inf["t"] > 2.5:
                label = "step_stable"
                info = inf
                break
    if label is None:
        if unconfirmed:
            return "insufficient_data", None
        return rule_c_or_nochange(act)

    # A step whose post-onset level keeps rising is a rise, not a step.
    if label == "step_stable" and b2[1] is not None:
        _ps, ptotal = post_slope_rise(bins, info["s"])
        if ptotal > 0.20 and _ps > 0:
            label = "sustained_rise"
            info = {"s": b2[1], "slope": b2[2],
                    "total": b2[2] * (bins[-1]["tm"] - bins[b2[1]]["tm"]),
                    "pre": mean(0, b2[1])}

    # Onset: median of the log-space kink, the value-space kink, and a
    # crossing/suffix estimator.  When the two kinks disagree widely the
    # log-space one is the unreliable one for a gradual rise, so drop it.
    if label == "step_stable":
        vk = kink_time(bins, vb1[1])
    elif label == "sustained_rise":
        vk = kink_time(bins, vb2[1])
    else:
        vk = kink_time(bins, vb3[1])
    lk = kink_time(bins, info["s"])
    if label == "sustained_rise":
        cr = suffix_min_onset(label, info, bins)
    else:
        cr = crossing_onset(label, info, act, bins)
    ests = [x for x in (lk, vk, cr) if x is not None]
    if lk is not None and vk is not None and abs(lk - vk) > 7:
        ests = [x for x in (vk, cr) if x is not None]
    onset = statistics.median(ests) if ests else lk
    if onset is None:
        return "insufficient_data", None

    # Confirmation rules: enough readings and span on both sides of onset.
    pre = [a for a in act if a[0] < onset]
    post = [a for a in act if a[0] >= onset]
    if (len(pre) < 6 or (pre[-1][0] - pre[0][0]) < 10
            or len(post) < 7 or (post[-1][0] - post[0][0]) < 14):
        return "insufficient_data", None

    onset = min(max(onset, ts[0]), ts[-1])
    return label, round(onset, 4)


# ------------------------------------------------------------------------ io

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    # Create the output directory if missing; never remove it (the grader
    # mounts it), only write files inside it, one entry at a time.
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    except OSError:
        names = []
    for name in names:
        stem = name[:-3]
        label, onset = "no_change", None
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            label, onset = "no_change", None
        if label not in LABELS:
            label, onset = "no_change", None
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if not isinstance(onset, (int, float)) or not math.isfinite(onset):
                label, onset = "no_change", None
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
