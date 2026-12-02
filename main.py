"""Vibration trend classification and onset estimation.

Reads one JSON case per .in file ({timestamps, values}) from
MAKEFUN_INPUT_DIR and writes {label, onset_time} to the matching .out
file in MAKEFUN_OUTPUT_DIR.

Method (all in log-amplitude space, standard library only):
  1. Split off low inactive (floor) readings via the largest gap in the
     sorted log-values, then reclassify isolated low runs as glitches.
  2. Apply the insufficient-data rules A (active count) and B (active span).
  3. Remove isolated glitches against a local rolling median.
  4. Bin the cleaned active series in time; each bin's level is a high
     quantile, which tracks the upper operating level and resists low
     operating modes, glitches and heavy-tailed noise.
  5. Compare null / step / hinge-rise / spike-bump models on the binned
     levels with effect-size, significance and confirmation gates
     (pre/post counts and spans), plus restart-transient guards.
  6. Apply the tail-departure rule C when no change is confirmed.
  7. Refine the onset on raw points with abrupt/ramp (step, spike) or
     hinge (rise) fits under a Huber loss.
"""

import json
import math
import os
from bisect import bisect_left


# ------------------------------------------------------------------ utils

def median(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile_sorted(s, q):
    n = len(s)
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def quantile(a, q):
    return quantile_sorted(sorted(a), q)


def mad_sigma(a):
    if len(a) < 3:
        return 0.05
    med = median(a)
    return 1.4826 * median([abs(x - med) for x in a])


def huber(r, delta):
    a = abs(r)
    if a <= delta:
        return 0.5 * r * r
    return delta * (a - 0.5 * delta)


# ------------------------------------------------------- inactive / floor

def detect_active(t, y):
    """Return a boolean mask: True = active reading (floor excluded)."""
    n = len(t)
    active = [True] * n
    if n < 8:
        return active
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    # Candidate floor splits by descending gap. A split is accepted
    # only when the high side contains a run of at least 3 consecutive
    # readings (an active period); a split that isolates a few high
    # glitches above the main body is rejected.
    cands = []
    for k in range(n - 1):
        if k + 1 < 2 or n - (k + 1) < 3:
            continue
        gap = ys[k + 1] - ys[k]
        if gap >= 0.65:
            cands.append((gap, k))
    cands.sort(reverse=True)
    best_gap = 0.0
    best_k = -1
    for gap, k in cands:
        thresh_k = 0.5 * (ys[k] + ys[k + 1])
        run = 0
        max_run = 0
        for i in range(n):
            if y[i] > thresh_k:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        if max_run >= 3:
            best_gap = gap
            best_k = k
            break
    if best_k < 0:
        return active
    thresh = 0.5 * (ys[best_k] + ys[best_k + 1])
    low = [y[i] <= thresh for i in range(n)]
    # Temporal runs of low readings. A lone low reading close in time to
    # high readings is a glitch during an active period, not inactivity.
    i = 0
    while i < n:
        if not low[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and low[j + 1]:
            j += 1
        run_len = j - i + 1
        if run_len == 1:
            d_prev = t[i] - t[i - 1] if i > 0 else 1e9
            d_next = t[i + 1] - t[i] if i + 1 < n else 1e9
            if min(d_prev, d_next) <= 3.0:
                active[i] = True  # isolated glitch: counts as active
            else:
                active[i] = False
        else:
            for r in range(i, j + 1):
                active[r] = False
        i = j + 1
    # Guard: a single initial low segment whose level is only modestly
    # below the later level is more likely a low pre-change baseline
    # than a sensor floor (floor levels sit far below any baseline).
    first_high = next((i for i in range(n) if not low[i]), n)
    lows_after = any(low[i] for i in range(first_high, n))
    if first_high > 0 and not lows_after:
        med_low = median(ys[: best_k + 1])
        med_high = median(ys[best_k + 1:])
        if med_high - med_low < 1.9:
            for i in range(n):
                active[i] = True
    return active


# ---------------------------------------------------------------- glitches

def remove_glitches(t, y, sigma=0.05):
    """Indices of points that are not isolated glitches.

    A point at a recurring level (several other readings within a small
    log band) is an operating level, never a glitch. Otherwise a point
    is a glitch only when it deviates strongly from the medians on both
    sides of it (an isolated excursion with a return).
    """
    n = len(t)
    keep = [True] * n
    if n < 7:
        return keep
    # recurring-level protection via sorted log-values
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    protected = [False] * n
    lo = 0
    diff = [0] * (n + 1)
    for hi in range(n):
        while ys[hi] - ys[lo] > 0.15:
            lo += 1
        if hi - lo + 1 >= 4:
            diff[lo] += 1
            diff[hi + 1] -= 1
    cover = 0
    for r in range(n):
        cover += diff[r]
        if cover > 0:
            protected[order[r]] = True
    for _ in range(2):
        idx = [i for i in range(n) if keep[i]]
        if len(idx) < 7:
            break
        changed = False
        for pos, i in enumerate(idx):
            if protected[i]:
                continue
            # glitches are isolated: a reading with a close-valued
            # neighbour on either side belongs to a real excursion
            # (spike, step edge, transient), never a glitch
            sig = max(sigma, 0.02)
            nn_thr = max(0.45, 6.0 * sig)
            has_close = False
            if pos > 0 and t[i] - t[idx[pos - 1]] <= 7.0:
                has_close = abs(y[i] - y[idx[pos - 1]]) <= nn_thr
            if not has_close and pos + 1 < len(idx) and t[idx[pos + 1]] - t[i] <= 7.0:
                has_close = abs(y[i] - y[idx[pos + 1]]) <= nn_thr
            if has_close:
                continue
            left = []
            p = pos - 1
            while p >= 0 and len(left) < 4 and t[i] - t[idx[p]] <= 7.0:
                left.append(y[idx[p]])
                p -= 1
            right = []
            p = pos + 1
            while p < len(idx) and len(right) < 4 and t[idx[p]] - t[i] <= 7.0:
                right.append(y[idx[p]])
                p += 1
            if len(left) >= 2 and len(right) >= 2:
                med_l = median(left)
                med_r = median(right)
                # global calm scale: a local MAD is inflated by
                # operating-level bimodality and masks glitches
                thr = nn_thr
                if abs(y[i] - med_l) > thr and abs(y[i] - med_r) > thr:
                    keep[i] = False
                    changed = True
            elif len(left) + len(right) >= 4:
                med = median(left + right)
                sig = max(sigma, 0.02)
                if abs(y[i] - med) > max(0.7, 8.0 * sig):
                    keep[i] = False
                    changed = True
        if not changed:
            break
    return keep


# ------------------------------------------------------------------- bins

def _bin_level(ys):
    """Baseline level of a point set from its sorted log-values.

    Recurring operating levels make the set bimodal. A 1-D 2-means
    split finds the two operating clusters; when they are well
    separated the level is the upper cluster's median (the operating
    high level), which isolated glitches inside a cluster cannot
    move. Otherwise a high quantile is used.
    Returns (level, effective count behind the level).
    """
    n = len(ys)
    if n == 1:
        return ys[0], 1
    if n >= 4:
        c_lo = quantile_sorted(ys, 0.25)
        c_hi = quantile_sorted(ys, 0.75)
        if c_hi > c_lo:
            # sorted input: the 2-means assignment is a single cut;
            # iterate the cut with prefix sums instead of rescanning
            pref = [0.0]
            for v in ys:
                pref.append(pref[-1] + v)
            cut = None
            for _ in range(12):
                mid = 0.5 * (c_lo + c_hi)
                lo_i, hi_i = 0, n
                while lo_i < hi_i:
                    m_i = (lo_i + hi_i) // 2
                    if ys[m_i] <= mid:
                        lo_i = m_i + 1
                    else:
                        hi_i = m_i
                if lo_i == 0 or lo_i == n or lo_i == cut:
                    cut = lo_i
                    break
                cut = lo_i
                c_lo = pref[cut] / cut
                c_hi = (pref[n] - pref[cut]) / (n - cut)
            if cut is not None and 0 < cut < n:
                c_lo = pref[cut] / cut
                c_hi = (pref[n] - pref[cut]) / (n - cut)
                if c_hi - c_lo > 0.55:
                    if n - cut == 1:
                        # a lone far-high reading is a glitch, not an
                        # operating level
                        return quantile_sorted(ys, 0.7), n
                    return median(ys[cut:]), n - cut
    return quantile_sorted(ys, 0.7), n


def _upper_threshold(ys_sorted):
    """Cut separating the upper operating cluster, or None."""
    n = len(ys_sorted)
    if n < 4:
        return None
    c_lo = quantile_sorted(ys_sorted, 0.25)
    c_hi = quantile_sorted(ys_sorted, 0.75)
    if c_hi <= c_lo:
        return None
    pref = [0.0]
    for v in ys_sorted:
        pref.append(pref[-1] + v)
    cut = None
    for _ in range(12):
        mid = 0.5 * (c_lo + c_hi)
        lo_i, hi_i = 0, n
        while lo_i < hi_i:
            m_i = (lo_i + hi_i) // 2
            if ys_sorted[m_i] <= mid:
                lo_i = m_i + 1
            else:
                hi_i = m_i
        if lo_i == 0 or lo_i == n:
            return None
        if lo_i == cut:
            break
        cut = lo_i
        c_lo = pref[cut] / cut
        c_hi = (pref[n] - pref[cut]) / (n - cut)
    if c_hi - c_lo > 0.55:
        return 0.5 * (c_lo + c_hi)
    return None


class Bins:
    def __init__(self, ct, cy):
        self._level_cache = {}
        self.t0 = ct[0]
        span = ct[-1] - ct[0]
        n = len(ct)
        # Time bins merged until each holds enough points for a stable
        # high quantile; a long sampling gap always closes a bin.
        target = max(14, min(110, n // 5))
        w = span / target if span > 0 else 1.0
        self.w = w
        max_width = max(3.0 * w, 3.0)
        gap_break = max(3.0 * w, 5.0)
        groups = []
        cur = [(ct[0], cy[0])]
        for i in range(1, n):
            width = ct[i] - cur[0][0]
            gap = ct[i] - cur[-1][0] > gap_break
            full = len(cur) >= 5 and width >= w
            if full or width > max_width or gap:
                groups.append(cur)
                cur = []
            cur.append((ct[i], cy[i]))
        groups.append(cur)
        # merge a tiny trailing group into its predecessor
        if len(groups) >= 2 and len(groups[-1]) < 3:
            groups[-2].extend(groups[-1])
            groups.pop()
        self.tb = []
        self.lb = []
        self.wb = []
        self.cb = []
        raw_levels = []
        for pts in groups:
            ys = sorted(p[1] for p in pts)
            ts = sorted(p[0] for p in pts)
            level, eff_cnt = _bin_level(ys)
            raw_levels.append((level, eff_cnt, ys))
            self.tb.append(median(ts))
            self.cb.append(len(pts))
        # A bin whose only upper-cluster reading sits far from the
        # neighbouring bins' levels is a glitch bin; one whose lone
        # high reading matches the neighbours is an operating bin
        # that happened to sample mostly low readings.
        for idx, (level, eff_cnt, ys) in enumerate(raw_levels):
            neigh = [raw_levels[j][0] for j in range(max(0, idx - 5),
                                                      min(len(raw_levels), idx + 6))
                     if j != idx]
            wgt = math.sqrt(min(eff_cnt, 10))
            if neigh:
                ref = quantile_sorted(sorted(neigh), 0.7)
                thr = _upper_threshold(ys)
                if thr is not None:
                    hi = [v for v in ys if v >= thr]
                    if len(hi) == 1 and abs(hi[0] - ref) < 0.4:
                        level, eff_cnt = hi[0], 1
                        wgt = 1.0
                if level < ref - 0.5:
                    # bin sampled almost only low operating readings:
                    # its level does not estimate the upper level
                    wgt = 0.15
            self.lb.append(level)
            self.wb.append(wgt)
        self.m = len(groups)
        # prefix sums for weighted constant / linear segment fits
        self.pw = [0.0]
        self.pwy = [0.0]
        self.pwyy = [0.0]
        self.pwt = [0.0]
        self.pwtt = [0.0]
        self.pwty = [0.0]
        for i in range(self.m):
            wgt = self.wb[i]
            tv = self.tb[i]
            yv = self.lb[i]
            self.pw.append(self.pw[-1] + wgt)
            self.pwy.append(self.pwy[-1] + wgt * yv)
            self.pwyy.append(self.pwyy[-1] + wgt * yv * yv)
            self.pwt.append(self.pwt[-1] + wgt * tv)
            self.pwtt.append(self.pwtt[-1] + wgt * tv * tv)
            self.pwty.append(self.pwty[-1] + wgt * tv * yv)

    def seg_mean(self, i, j):
        w = self.pw[j] - self.pw[i]
        if w <= 0:
            return 0.0
        return (self.pwy[j] - self.pwy[i]) / w

    def seg_level(self, i, j):
        """Weighted median of bin levels on [i, j): robust to a few
        transient or otherwise aberrant bins inside the segment."""
        key = (i, j)
        cached = self._level_cache.get(key)
        if cached is not None:
            return cached
        pairs = sorted((self.lb[k], self.wb[k]) for k in range(i, j))
        if not pairs:
            self._level_cache[key] = 0.0
            return 0.0
        total = sum(w for _, w in pairs)
        acc = 0.0
        out = pairs[-1][0]
        for val, w in pairs:
            acc += w
            if acc >= 0.5 * total:
                out = val
                break
        self._level_cache[key] = out
        return out

    def seg_sse(self, i, j):
        w = self.pw[j] - self.pw[i]
        if w <= 0:
            return 0.0
        sy = self.pwy[j] - self.pwy[i]
        syy = self.pwyy[j] - self.pwyy[i]
        return max(syy - sy * sy / w, 0.0)

    def seg_line(self, i, j):
        """Weighted linear fit on bins [i, j): (intercept_at_ti, slope, sse)."""
        w = self.pw[j] - self.pw[i]
        if w <= 0 or j - i < 2:
            return self.seg_mean(i, j), 0.0, self.seg_sse(i, j)
        st = self.pwt[j] - self.pwt[i]
        sy = self.pwy[j] - self.pwy[i]
        stt = self.pwtt[j] - self.pwtt[i]
        sty = self.pwty[j] - self.pwty[i]
        syy = self.pwyy[j] - self.pwyy[i]
        det = w * stt - st * st
        if det <= 1e-12:
            return sy / w, 0.0, max(syy - sy * sy / w, 0.0)
        slope = (w * sty - st * sy) / det
        inter = (sy - slope * st) / w
        sse = syy - inter * sy - slope * sty
        return inter, slope, max(sse, 0.0)


# ------------------------------------------------------------ model search

def gates_ok(at, onset):
    pre = [x for x in at if x < onset]
    post = [x for x in at if x >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0:
        return False
    if post[-1] - post[0] < 14.0:
        return False
    return True


def onset_gate_range(at):
    """(lo, hi) onset values satisfying the confirmation gates, or None."""
    lo = None
    hi = None
    for i in range(5, len(at)):
        if at[i] - at[0] >= 10.0:
            lo = at[i]  # onset must be > at[i]; use at[i] + tiny via caller
            lo_idx = i
            break
    else:
        return None
    for j in range(len(at) - 7, -1, -1):
        if at[-1] - at[j] >= 14.0:
            hi = at[j]
            break
    else:
        return None
    if lo is None or hi is None or lo >= hi:
        # onset strictly greater than at[lo_idx] and at most at[hi_idx]
        if lo is None or hi is None:
            return None
    return (lo, hi)


def classify(bins, at, ct, cy, floor_gap_ends=()):
    """Return (label, approx_onset or None)."""
    m = bins.m
    if m < 6:
        return "no_change", None
    null_sse = bins.seg_sse(0, m)
    if null_sse <= 1e-12:
        return "no_change", None
    # Improvement is measured against the constant null; a separate
    # guard requires each change model to fit at least as well as a
    # single drift line, so plain drift is not read as a change.
    _, _, drift_sse = bins.seg_line(0, m)
    base_sse = null_sse

    best = {}

    # step: best upward level shift
    bs = None
    for k in range(2, m - 1):
        if bins.seg_level(k, m) - bins.seg_level(0, k) <= 0.03:
            continue
        sse = bins.seg_sse(0, k) + bins.seg_sse(k, m)
        if bs is None or sse < bs[0]:
            bs = (sse, k)
    if bs:
        sse, k = bs
        mu0 = bins.seg_level(0, k)
        mu1 = bins.seg_level(k, m)
        best["step_stable"] = (sse, k, mu1 - mu0, (mu0, mu1))

    # rise: flat then line
    br = None
    for k in range(2, m - 2):
        inter, slope, sse_post = bins.seg_line(k, m)
        if slope <= 0:
            continue
        sse = bins.seg_sse(0, k) + sse_post
        if br is None or sse < br[0]:
            br = (sse, k, inter, slope)
    if br:
        sse, k, inter, slope = br
        mu0 = bins.seg_level(0, k)
        end_level = bins.seg_level(max(k, m - 2), m)
        best["sustained_rise"] = (sse, k, end_level - mu0, (mu0, inter, slope))

    # spike: flat, elevated, recovered (shape-constrained search);
    # keep several candidate placements, since the single best fit
    # can sit on an aberrant bin while a genuine bump fits slightly
    # worse
    spike_pairs = []
    for k in range(2, m - 1):
        mu0k = bins.seg_level(0, k)
        sse_pre = bins.seg_sse(0, k)
        for j in range(k + 1, m):
            mup = bins.seg_level(k, j)
            mu2 = bins.seg_level(j, m)
            if mup - mu0k <= 0.04 or mup - mu2 <= 0.02:
                continue
            sse = sse_pre + bins.seg_sse(k, j) + bins.seg_sse(j, m)
            spike_pairs.append((sse, k, j))
    spike_pairs.sort(key=lambda x: x[0])
    spike_pairs = spike_pairs[:12]
    if spike_pairs:
        sse, k, j = spike_pairs[0]
        mu0 = bins.seg_level(0, k)
        mup = bins.seg_level(k, j)
        mu2 = bins.seg_level(j, m)
        best["spike_recovery"] = (sse, k, mup - mu0, (mu0, mup, mu2, j))

    # Bin-level noise scale: MAD of residuals under the best-fitting
    # change model (cycles and trends are absorbed by the fit, and
    # the MAD ignores a few aberrant bins), floored by half the
    # first-difference scale so an overfit cannot shrink it away.
    fitted = None
    sse_min = None
    for label_b, cand in best.items():
        sse_b, k_b = cand[0], cand[1]
        if sse_min is not None and sse_b >= sse_min:
            continue
        if label_b == "step_stable":
            mu0b = bins.seg_mean(0, k_b)
            mu1b = bins.seg_mean(k_b, m)
            fitted = [mu0b] * k_b + [mu1b] * (m - k_b)
        elif label_b == "sustained_rise":
            _, inter_b, slope_b = cand[3]
            mu0b = bins.seg_mean(0, k_b)
            fitted = [mu0b] * k_b + [inter_b + slope_b * bins.tb[i]
                                     for i in range(k_b, m)]
        else:
            j_b = cand[3][3]
            fitted = ([bins.seg_mean(0, k_b)] * k_b
                      + [bins.seg_mean(k_b, j_b)] * (j_b - k_b)
                      + [bins.seg_mean(j_b, m)] * (m - j_b))
        sse_min = sse_b
    if fitted is not None:
        resid = [bins.lb[i] - fitted[i] for i in range(m)]
        s_model = mad_sigma(resid)
    else:
        s_model = 0.05
    diffs = [bins.lb[i + 1] - bins.lb[i] for i in range(m - 1)]
    s_diff = mad_sigma(diffs) / math.sqrt(2.0) if len(diffs) >= 4 else 0.05
    # each scale estimate is inflated by a different nuisance (cycle
    # aliasing inflates differences; a wrong-shaped best fit inflates
    # residuals), so take the smaller of the two
    s_bin = min(max(s_model, 0.02), max(s_diff, 0.02))
    s_bin = min(s_bin, 0.35)

    def se_diff(k):
        return s_bin * math.sqrt(1.0 / max(k, 1) + 1.0 / max(m - k, 1)) * 1.25

    def approx_onset(k):
        return 0.5 * (bins.tb[k - 1] + bins.tb[k])

    def sustained_after(k, mu0):
        """Post level excluding the first post bin stays elevated."""
        if k + 1 >= m:
            return False
        lvl = bins.seg_level(k + 1, m)
        return lvl - mu0 > 0.06

    def restart_guard(k, mu0):
        """Reject elevations that vanish once restart transients pass.

        A restart transient decays within ~2 days of the restart, so
        the level 2.5-9 days after the gap ends separates a transient
        (back at baseline) from a genuine step or spike (still up).
        """
        t_on = approx_onset(k)
        # only restart-scale gaps (floor blocks or long sampling
        # gaps) can carry a transient; a short sampling gap near a
        # bin-midpoint onset estimate must not veto a real change
        gap_ends = list(floor_gap_ends) + [
            at[i + 1] for i in range(len(at) - 1) if at[i + 1] - at[i] >= 7.0]
        gap_end = None
        for g in gap_ends:
            if abs(g - t_on) <= 6.0:
                gap_end = g
        if gap_end is None:
            return True
        post = [y for _, y in _slice_pts(ct, cy, gap_end + 2.5, gap_end + 9.0)]
        if len(post) < 3:
            post = cy[bisect_left(ct, gap_end + 2.5):]
        if len(post) < 3:
            return True
        lvl = _bin_level(sorted(post))[0]
        return lvl - mu0 > 0.07

    _raw_cache = {}

    def raw_level(t_lo, t_hi):
        """Upper operating level of raw clean points in [t_lo, t_hi)."""
        key = (t_lo, t_hi)
        if key in _raw_cache:
            return _raw_cache[key]
        lo_i = bisect_left(ct, t_lo)
        hi_i = bisect_left(ct, t_hi)
        ys = sorted(cy[lo_i:hi_i])
        out = _bin_level(ys)[0] if ys else None
        _raw_cache[key] = out
        return out

    cands = []

    if "step_stable" in best:
        sse, k, eff, (mu0, mu1) = best["step_stable"]
        t_on = approx_onset(k)
        r0 = raw_level(ct[0] - 1.0, t_on)
        r1 = raw_level(t_on, ct[-1] + 1.0)
        if r0 is not None and r1 is not None:
            mu0, eff = r0, r1 - r0
        tstat = eff / se_diff(k) if se_diff(k) > 0 else 0.0
        improve = (base_sse - sse) / base_sse
        if (eff > 0.10 and tstat > 4.5 and improve > 0.12 and sse <= drift_sse * 1.05
                and sustained_after(k, mu0) and restart_guard(k, mu0)
                and gates_ok(at, approx_onset(k))):
            bic = m * math.log(max(sse, 1e-9) / m) + 3 * math.log(m)
            cands.append((bic, "step_stable", k, eff))

    def thirds_rising(k):
        """Post-change thirds test for "keeps rising through the end"."""
        npost = m - k
        if npost < 3:
            return False
        t1 = k + max(npost // 3, 1)
        t2 = k + max(2 * npost // 3, 2)
        t2 = min(max(t2, t1 + 1), m - 1)
        l1 = bins.seg_level(k, t1)
        l2 = bins.seg_level(t1, t2)
        l3 = bins.seg_level(t2, m)
        se13 = s_bin * math.sqrt(1.0 / max(t1 - k, 1) + 1.0 / max(m - t2, 1)) * 1.25
        e0 = min(t2, m - 3) if m - 3 > k else t2
        _, end_slope, _ = bins.seg_line(e0, m)
        return ((l3 - l1) > max(0.11, 2.6 * se13)
                and l3 >= l2 - 0.03
                and (end_slope > 0.004
                     or end_slope * (bins.tb[m - 1] - bins.tb[e0]) > 0.08))

    if "sustained_rise" in best:
        sse, k, eff, (mu0, inter, slope) = best["sustained_rise"]
        rising = thirds_rising(k)
        tstat = eff / se_diff(k) if se_diff(k) > 0 else 0.0
        improve = (base_sse - sse) / base_sse
        if (eff > 0.12 and tstat > 4.5 and improve > 0.10 and rising and sse <= drift_sse * 1.05
                and sustained_after(k, mu0) and restart_guard(k, mu0)
                and gates_ok(at, approx_onset(k))):
            bic = m * math.log(max(sse, 1e-9) / m) + 4 * math.log(m)
            cands.append((bic, "sustained_rise", k, eff))

    for sse, k, j in spike_pairs:
        # levels and recovery from raw points (bins only locate k, j);
        # the bump level is a high quantile of the upper-level
        # readings in the window, since a triangular bump's median
        # reading sits well below its peak
        t_lo = approx_onset(k)
        t_hi = 0.5 * (bins.tb[j - 1] + bins.tb[j]) if j < m else ct[-1]
        r0 = raw_level(ct[0] - 1.0, t_lo)
        r2 = raw_level(t_hi, ct[-1] + 1.0)
        win = _slice_pts(ct, cy, t_lo, t_hi - 1e-9)
        rp = None
        if win:
            up = _upper_pts(win)
            rp = max(quantile_sorted(sorted(y for _, y in up), 0.8),
                     bins.seg_level(k, j))
        if r0 is None or rp is None or r2 is None:
            continue
        # recovery level: the bin-mean estimate averages out cycle
        # phase that biases a raw high quantile upward
        r2 = min(r2, max(bins.seg_mean(j, min(j + 2, m)),
                         bins.seg_mean(j, m) - 0.08) + 0.04)
        mu0, mup, mu2 = r0, rp, r2
        eff = mup - mu0
        recovery = (mup - mu2) / eff if eff > 1e-9 else 0.0
        # bin-level recovery must corroborate the raw recovery, so a
        # one-bin operating dip at the end cannot fake a recovery
        b0 = bins.seg_mean(0, k)
        bp_ = bins.seg_mean(k, j)
        b2 = bins.seg_mean(j, m)
        bin_recovery = (bp_ - b2) / (bp_ - b0) if bp_ - b0 > 1e-9 else 0.0
        tstat = eff / se_diff(k) if se_diff(k) > 0 else 0.0
        improve = (base_sse - sse) / base_sse
        # elevation must be multi-reading and multi-day on raw points
        elev_pts = [(t, y) for t, y in _slice_pts(ct, cy, t_lo - 3.0, t_hi + 3.0)
                    if y > mu0 + 0.2 * eff]
        elev = [t for t, _ in elev_pts]
        # elevated readings must form one cluster, not stray highs
        # scattered across the window; sparse sampling can leave
        # only two elevated readings, allowed when the bin-level
        # effect is strong. The cluster span is measured on core
        # readings (above 40% of the effect) so noise-tail readings
        # at dense sampling cannot stretch the cluster
        core = [t for t, y in elev_pts if y > mu0 + 0.4 * eff]
        if len(core) >= 2:
            cluster_ok = (1.5 <= core[-1] - core[0] <= 22.0
                          and all(core[i + 1] - core[i] <= 15.0
                                  for i in range(len(core) - 1)))
        elif len(core) == 1 and bp_ - b0 > 0.18:
            # sparse sampling: a single core reading with a second
            # elevated reading beside it
            cluster_ok = (1.5 <= elev[-1] - elev[0] <= 22.0
                          and all(elev[i + 1] - elev[i] <= 15.0
                                  for i in range(len(elev) - 1)))
        else:
            cluster_ok = False
        elev_ok = (len(elev) >= 2 and cluster_ok
                   and (len(elev) >= 3 or bp_ - b0 > 0.18))
        # a bump whose elevated readings decay from the start is an
        # overshoot or restart transient, not a spike (a spike rises
        # to its peak or holds it before recovering)
        # a bump at least as high shortly before is a cycle or
        # operating pattern, not a spike
        pre_bump = [bins.lb[i] for i in range(m)
                    if t_lo - 25.0 <= bins.tb[i] <= t_lo - 3.0]
        if pre_bump and max(pre_bump) >= rp + 0.02:
            elev_ok = False
        # a bump that recurs after the supposed recovery is a
        # cycle, not a spike: look for another elevated cluster
        # near the peak level after the recovery point
        post_pts = _slice_pts(ct, cy, t_hi + 5.0, t_hi + 30.0)
        if post_pts and eff > 0:
            up_post = _upper_pts(post_pts)
            post_q = quantile_sorted(sorted(y for _, y in up_post), 0.7)
            post_elev = [t for t, y in post_pts if y > mu0 + 0.8 * eff]
            post_bins = [bins.lb[i] for i in range(m)
                         if t_hi + 3.0 <= bins.tb[i] <= t_hi + 30.0]
            recurs = (post_q >= rp - 0.03
                      or (post_bins and max(post_bins) >= bp_ - 0.05))
            if (recurs and len(post_elev) >= 3
                    and post_elev[-1] - post_elev[0] >= 2.0):
                elev_ok = False
        rec_ok = (len(ct) - bisect_left(ct, t_hi)) >= 4 and ((m - j) >= 2 or ct[-1] - t_hi >= 10.0)
        # a bump whose elevated readings cluster right at a restart
        # is a restart transient, not a spike (genuine onsets have
        # no floor block nearby); long sampling gaps count too,
        # since inactivity can also mean no readings at all
        at_restart = False
        gap_ends = list(floor_gap_ends) + [
            at[i + 1] for i in range(len(at) - 1) if at[i + 1] - at[i] >= 7.0]
        for g in gap_ends:
            near_pts = [(t, y) for t, y in elev_pts if g - 1.0 <= t <= g + 8.0]
            if len(near_pts) < 2 or elev[0] > g + 8.0:
                continue
            # a restart transient starts at its peak and decays at
            # once; a genuine spike after a gap rises first or
            # holds its peak for days
            later = [y for t, y in near_pts if t >= g + 3.0]
            if (near_pts[0][1] >= rp - 0.15 * eff and later
                    and median(later) < near_pts[0][1] - 0.35 * eff):
                at_restart = True
                break
            if len(near_pts) >= max(2, 0.6 * len(elev)) and g in floor_gap_ends:
                at_restart = True
                break
        if (eff > 0.16 and (bp_ - b0) > 0.11 and tstat > 3.5 and improve > 0.04 and sse <= drift_sse * 1.05
                and recovery >= 0.45 and bin_recovery >= 0.3
                and bins.seg_mean(j, min(j + 2, m)) - mu0 <= 0.5 * eff
                and elev_ok and rec_ok
                and not at_restart
                and gates_ok(at, t_lo)):
            bic = m * math.log(max(sse, 1e-9) / m) + 5 * math.log(m)
            cands.append((bic, "spike_recovery", k, eff))
            break

    if not any(c[1] == "spike_recovery" for c in cands):
        # coarse bins can merge a short bump into a single mixed bin
        # (e.g. a spike followed by a long gap); retry on fine bins
        ftb, flb, fwb = _grouped_bins(list(zip(ct, cy)))
        fm = len(ftb)
        if fm >= 7:
            _f_pw = [0.0]
            _f_pwy = [0.0]
            _f_pwyy = [0.0]
            for _i in range(fm):
                _f_pw.append(_f_pw[-1] + fwb[_i])
                _f_pwy.append(_f_pwy[-1] + fwb[_i] * flb[_i])
                _f_pwyy.append(_f_pwyy[-1] + fwb[_i] * flb[_i] * flb[_i])
            _f_lvl_cache = {}

            def f_level(a, b):
                key = (a, b)
                out = _f_lvl_cache.get(key)
                if out is not None:
                    return out
                seg = sorted(zip(flb[a:b], fwb[a:b]))
                tot = sum(w for _, w in seg)
                acc = 0.0
                out = seg[-1][0]
                for v, w in seg:
                    acc += w
                    if acc >= 0.5 * tot:
                        out = v
                        break
                _f_lvl_cache[key] = out
                return out

            def f_mean(a, b):
                return (_f_pwy[b] - _f_pwy[a]) / (_f_pw[b] - _f_pw[a])

            def f_sse(a, b):
                w = _f_pw[b] - _f_pw[a]
                sy = _f_pwy[b] - _f_pwy[a]
                return (_f_pwyy[b] - _f_pwyy[a]) - sy * sy / w

            fpairs = []
            for k in range(2, fm - 1):
                mu0k = f_level(0, k)
                for j in range(k + 1, fm):
                    if f_level(k, j) - mu0k <= 0.05 or f_level(k, j) - f_level(j, fm) <= 0.03:
                        continue
                    fpairs.append((f_sse(0, k) + f_sse(k, j) + f_sse(j, fm), k, j))
            fpairs.sort(key=lambda x: x[0])
            fnull = f_sse(0, fm)
            for sse, k, j in fpairs[:20]:
                t_lo = 0.5 * (ftb[k - 1] + ftb[k])
                t_hi = 0.5 * (ftb[j - 1] + ftb[j]) if j < fm else ct[-1]
                r0 = raw_level(ct[0] - 1.0, t_lo)
                r2 = raw_level(t_hi, ct[-1] + 1.0)
                win = _slice_pts(ct, cy, t_lo, t_hi - 1e-9)
                if r0 is None or r2 is None or not win:
                    continue
                up = _upper_pts(win)
                rp = max(quantile_sorted(sorted(y for _, y in up), 0.8),
                         f_level(k, j))
                r2 = min(r2, max(f_mean(j, min(j + 2, fm)),
                             f_mean(j, fm) - 0.08) + 0.04)
                eff = rp - r0
                if eff <= 0.16:
                    continue
                recovery = (rp - r2) / eff
                b0, bp_, b2 = f_mean(0, k), f_mean(k, j), f_mean(j, fm)
                bin_recovery = (bp_ - b2) / (bp_ - b0) if bp_ - b0 > 1e-9 else 0.0
                elev_pts = [(t, y) for t, y in _slice_pts(ct, cy, t_lo - 3.0, t_hi + 3.0)
                            if y > r0 + 0.2 * eff]
                elev = [t for t, _ in elev_pts]
                # on fine bins a single noisy bin can mimic a bump:
                # require a multi-day elevated cluster (span on core
                # readings above 40% of the effect)
                core = [t for t, y in elev_pts if y > r0 + 0.4 * eff]
                if len(core) >= 2:
                    cluster_ok = (1.0 <= core[-1] - core[0] <= 22.0
                                  and all(core[i + 1] - core[i] <= 15.0
                                          for i in range(len(core) - 1)))
                elif len(core) == 1 and bp_ - b0 > 0.18:
                    cluster_ok = (1.0 <= elev[-1] - elev[0] <= 22.0
                                  and all(elev[i + 1] - elev[i] <= 15.0
                                          for i in range(len(elev) - 1)))
                else:
                    cluster_ok = False
                elev_ok = (len(elev) >= 2 and cluster_ok
                           and (len(elev) >= 3 or bp_ - b0 > 0.18)
                           and t_hi - t_lo >= 3.5)
                pre_bump = [flb[i] for i in range(fm)
                            if t_lo - 25.0 <= ftb[i] <= t_lo - 3.0]
                if pre_bump and max(pre_bump) >= rp + 0.02:
                    elev_ok = False
                post_pts = _slice_pts(ct, cy, t_hi + 5.0, t_hi + 30.0)
                if post_pts and eff > 0:
                    up_post = _upper_pts(post_pts)
                    post_q = quantile_sorted(sorted(y for _, y in up_post), 0.7)
                    post_elev = [t for t, y in post_pts if y > r0 + 0.8 * eff]
                    post_bins = [flb[i] for i in range(fm)
                                 if t_hi + 3.0 <= ftb[i] <= t_hi + 30.0]
                    recurs = (post_q >= rp - 0.03
                              or (post_bins and max(post_bins) >= bp_ - 0.05))
                    if (recurs and len(post_elev) >= 3
                            and post_elev[-1] - post_elev[0] >= 2.0):
                        elev_ok = False
                rec_ok = (len(ct) - bisect_left(ct, t_hi)) >= 4 and ((fm - j) >= 2 or ct[-1] - t_hi >= 10.0)
                at_restart = False
                gap_ends = list(floor_gap_ends) + [
                    at[i + 1] for i in range(len(at) - 1)
                    if at[i + 1] - at[i] >= 7.0]
                for g in gap_ends:
                    near_pts = [(t, y) for t, y in elev_pts
                                if g - 1.0 <= t <= g + 8.0]
                    if len(near_pts) < 2 or elev[0] > g + 8.0:
                        continue
                    later = [y for t, y in near_pts if t >= g + 3.0]
                    if (near_pts[0][1] >= rp - 0.15 * eff and later
                            and median(later) < near_pts[0][1] - 0.35 * eff):
                        at_restart = True
                        break
                    if len(near_pts) >= max(2, 0.6 * len(elev)) and g in floor_gap_ends:
                        at_restart = True
                        break
                improve = (fnull - sse) / fnull if fnull > 0 else 0.0
                s_f = min(max(mad_sigma([flb[i + 1] - flb[i]
                                         for i in range(fm - 1)]) / math.sqrt(2.0),
                              0.02), 0.35)
                tstat_f = eff / (s_f * math.sqrt(1.0 / k + 1.0 / (fm - k)) * 1.25)
                if (eff > 0.2 and tstat_f > 3.0
                        and recovery >= 0.4 and bin_recovery >= 0.3 and (bp_ - b0) > 0.11
                        and f_mean(j, min(j + 2, fm)) - r0 <= 0.5 * eff
                        and elev_ok and rec_ok and not at_restart
                        and improve > 0.2 and gates_ok(at, t_lo)):
                    # report the coarse bin index nearest the bump;
                    # the fine fit's BIC is not comparable to coarse
                    # fits, so this candidate wins only through the
                    # recovery-priority rule, never on BIC alone
                    kk = min(range(m), key=lambda i: abs(bins.tb[i] - t_lo))
                    cands.append((1e18, "spike_recovery", kk, eff))
                    break

    if not cands:
        return "no_change", None
    cands.sort(key=lambda x: x[0])
    _, label, k, _ = cands[0]
    labels = {c[1] for c in cands}
    # A validated recovery (raw and bin level) separates a spike from
    # a step with overshoot more reliably than the fit penalty does,
    # unless the bump is small next to the step it would replace
    # (plateau wander can mimic a small bump).
    spike_c = None
    if "spike_recovery" in labels:
        spike_c = [c for c in cands if c[1] == "spike_recovery"][0]
        if spike_c[0] >= 1e17 and len(cands) > 1:
            # fine-fallback spike: only wins as the sole candidate
            spike_c = None
    if spike_c is not None:
        step_c = [c for c in cands if c[1] == "step_stable"]
        # the bump must be the same event as the step it replaces:
        # comparable size and placed at the same time (a late plateau
        # wander bump is measured against a different baseline)
        same_event = (not step_c or (spike_c[3] >= 0.6 * step_c[0][3]
                and abs(approx_onset(spike_c[2])
                        - approx_onset(step_c[0][2])) <= 15.0))
        if "sustained_rise" not in labels:
            if same_event:
                return "spike_recovery", approx_onset(spike_c[2])
        elif same_event:
            # with a rise candidate present, the spike must also
            # fit clearly better than the lasting-change models
            others = [c[0] for c in cands if c[1] != "spike_recovery"]
            if spike_c[0] <= min(others) - 2.0:
                return "spike_recovery", approx_onset(spike_c[2])
    # step vs rise arbitration: a clear plateau after the step
    # point settles it for step; otherwise the rise placement's own
    # thirds test decides (the step placement of a convex rise sits
    # late, where its thirds look flat)
    if "step_stable" in labels and "sustained_rise" in labels:
        ks = [c[2] for c in cands if c[1] == "step_stable"][0]
        kr = [c[2] for c in cands if c[1] == "sustained_rise"][0]
        npost = m - ks
        t1 = ks + max(npost // 3, 1)
        t2 = min(ks + max(2 * npost // 3, 2), m - 1)
        t2 = max(t2, t1 + 1)
        l1 = bins.seg_level(ks, t1)
        l3 = bins.seg_level(t2, m)
        se13 = s_bin * math.sqrt(1.0 / max(t1 - ks, 1) + 1.0 / max(m - t2, 1)) * 1.25
        plateau = (l3 - l1) < max(0.05, 1.5 * se13)
        if not plateau and thirds_rising(kr):
            label, k = "sustained_rise", kr
        else:
            label, k = "step_stable", ks
    return label, approx_onset(k)


# --------------------------------------------------------------- rule C

def rule_c(at, ct, cy, sigma):
    """(hit, first_elevated_t) for a clear tail-only departure."""
    n = len(ct)
    if n < 10:
        return False, None
    thr = max(0.18, 4.5 * sigma)
    last_t = at[-1]
    # local pre-level (upper operating level) for points near the end
    def pre_level(tq):
        lo_i = bisect_left(ct, tq - 25.0)
        hi_i = bisect_left(ct, tq - 0.3)
        vals = cy[lo_i:hi_i]
        if len(vals) < 4:
            vals = cy[:hi_i]
        if len(vals) < 4:
            return None
        return _bin_level(sorted(vals))[0]

    elev_idx = []
    for i in range(n):
        if ct[i] < last_t - 12.0:
            continue
        base = pre_level(ct[i])
        if base is None:
            continue
        if cy[i] > base + thr:
            elev_idx.append(i)
    if not (2 <= len(elev_idx) <= 5):
        return False, None
    e0 = elev_idx[0]
    # departure only at the very end: nothing elevated just before e0
    if e0 > 0:
        base0 = pre_level(ct[e0])
        if base0 is not None and cy[e0 - 1] > base0 + thr:
            return False, None
    first_elev_t = ct[e0]
    base = pre_level(first_elev_t)
    if base is None:
        return False, None
    # the elevated readings form the suffix: most non-low readings
    # from the first elevated one onward are elevated
    suffix = [(ct[i], cy[i]) for i in range(e0, n) if cy[i] > base - 0.5]
    if suffix:
        frac = sum(1 for _, y in suffix if y > base + thr) / len(suffix)
        if frac < 0.6:
            return False, None
    pre_active = [x for x in at if x < first_elev_t]
    if not pre_active:
        return False, None
    last_pre_t = pre_active[-1]
    if last_t - 0.5 * (last_pre_t + first_elev_t) >= 7.0:
        return False, None
    tail_level = median([cy[i] for i in elev_idx])
    if tail_level - base <= thr:
        return False, None
    # exception: return to an earlier high regime
    earlier = [y for t, y in zip(ct, cy) if t < first_elev_t - 14.0]
    if len(earlier) >= 6 and quantile(earlier, 0.8) >= tail_level - 0.08:
        return False, None
    # exception: restart transient that decays toward baseline
    prev_t = ct[e0 - 1] if e0 > 0 else None
    raw_gap = prev_t is not None and (first_elev_t - prev_t) >= 3.0
    if raw_gap:
        ys = [cy[i] for i in elev_idx]
        if ys[-1] <= base + 0.4 * (ys[0] - base):
            return False, None
    return True, first_elev_t


# ---------------------------------------------------------- onset refine

def _slice_pts(ct, cy, lo, hi):
    """Points with lo <= t <= hi from the sorted clean series."""
    a = bisect_left(ct, lo)
    b = bisect_left(ct, hi)
    if b < len(ct) and ct[b] == hi:
        b += 1
    return list(zip(ct[a:b], cy[a:b]))


def _window_pts(ct, cy, lo, hi, cap=700):
    pts = _slice_pts(ct, cy, lo, hi)
    if len(pts) > cap:
        stride = int(math.ceil(len(pts) / cap))
        pts = pts[::stride]
    return pts


def _acost(r, delta):
    """Huber cost with a capped penalty far below the baseline.

    Near the baseline the cost is symmetric, so readings at the old
    level still penalise a misplaced onset. Far below (the low
    operating level, ~1 log unit down) the penalty saturates, so
    those readings cannot drag the fit.
    """
    if r >= -0.5:
        return huber(r, delta)
    return huber(-0.5, delta) + 0.02 * (-r - 0.5)


def _upper_pts(pts):
    """Points belonging to the upper operating level of a point set."""
    if not pts:
        return pts
    ys = sorted(y for _, y in pts)
    thr = _upper_threshold(ys)
    if thr is not None:
        up = [(t, y) for t, y in pts if y >= thr]
        return up if up else pts
    lvl, _ = _bin_level(ys)
    up = [(t, y) for t, y in pts if y >= lvl - 0.4]
    return up if len(up) >= 3 else pts


def _pre_line(pre, s):
    """Robust level (flat or gently sloped) through pre points.

    A sloped line is used only when it fits the upper pre points
    clearly better than a flat level, so cycle wiggles cannot tilt
    the baseline while genuine pre-change drift is still tracked.
    """
    up = _upper_pts(pre)
    if len(up) < 4:
        mu = median([y for _, y in up]) if up else 0.0
        return mu, (lambda t: mu)
    flat = median([y for _, y in up])
    sub = up[:: max(1, len(up) // 25)][:25]
    slopes = []
    for a in range(len(sub)):
        for b in range(a + 1, len(sub)):
            dt = sub[b][0] - sub[a][0]
            if dt > 0.5:
                slopes.append((sub[b][1] - sub[a][1]) / dt)
    slope = median(slopes) if slopes else 0.0
    slope = min(max(slope, -0.015), 0.015)
    inter = median([y - slope * t for t, y in up])
    flat_cost = sum(huber(y - flat, 0.08) for _, y in up)
    line_cost = sum(huber(y - (inter + slope * t), 0.08) for t, y in up)
    if line_cost < 0.65 * flat_cost:
        return inter + slope * s, (lambda t: inter + slope * t)
    return flat, (lambda t: flat)


def refine_step(ct, cy, t0, sigma, post_window=16.0):
    delta = max(2.0 * sigma, 0.05)
    pts = _window_pts(ct, cy, t0 - 16.0, t0 + post_window + 10.0)
    if len(pts) < 6:
        return t0
    best = None  # (cost, onset)

    _pre_cache = {}
    _mu1_cache = {}

    def cost_of(s, d):
        # levels from local windows; cost over the fixed point set so
        # candidates are comparable
        pre = [(t, y) for t, y in pts if s - 14.0 <= t < s]
        post = [(t, y) for t, y in pts if s + d <= t <= s + d + post_window]
        if len(pre) < 3 or len(post) < 3:
            return None
        if s in _pre_cache:
            mu0, pre_at = _pre_cache[s]
        else:
            mu0, pre_at = _pre_line(pre, s)
            _pre_cache[s] = (mu0, pre_at)
        if s + d in _mu1_cache:
            mu1 = _mu1_cache[s + d]
        else:
            mu1 = _bin_level(sorted(y for _, y in post))[0]
            _mu1_cache[s + d] = mu1
        if mu1 <= mu0 + 0.02:
            return None
        cost = 0.0
        for t, y in pts:
            if t < s:
                cost += _acost(y - pre_at(t), delta)
            elif t < s + d:
                mu = mu0 + (mu1 - mu0) * (t - s) / d
                cost += _acost(y - mu, delta)
            else:
                cost += _acost(y - mu1, delta)
        return cost

    # abrupt splits between consecutive points (strided when the
    # sampling is dense: neighbouring splits are indistinguishable)
    cand_idx = [idx for idx in range(1, len(pts))
                if t0 - 13.0 <= pts[idx][0] <= t0 + 13.0]
    stride = max(1, len(cand_idx) // 140)
    for idx in cand_idx[::stride]:
        s = pts[idx][0]
        c = cost_of(s, 0.0)
        if c is None:
            continue
        onset = 0.5 * (pts[idx - 1][0] + pts[idx][0])
        if best is None or c < best[0]:
            best = (c, onset, s, 0.0)
    # ramp starts on a grid; a ramp variant needs readings spread
    # over its interval, otherwise the abrupt split at the first
    # post-gap reading is the honest description
    s = t0 - 13.0
    while s <= t0 + 13.0:
        for d in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
            inside = [t for t, _ in pts if s <= t < s + d]
            if inside and (len(inside) < 2 or inside[-1] < s + 0.5 * d):
                continue
            c = cost_of(s, d)
            if c is not None:
                # a long ramp must earn its keep: without a penalty
                # it absorbs pre-change noise highs as a slow start
                c += 0.005 * d
                if best is None or c < best[0]:
                    best = (c, s, s, d)
        s += 0.5
    if best is None:
        return t0
    _, onset, s, d = best
    if d > 0:
        # A ramp interval holding no readings (a step across a data
        # gap) cannot locate its own start: report the midpoint of
        # the bracketing readings instead.
        inside = [t for t in ct if s <= t < s + d]
        if not inside:
            pre_t = max([t for t in ct if t < s], default=s)
            post_t = min([t for t in ct if t >= s + d], default=s + d)
            onset = 0.5 * (pre_t + post_t)
    return onset


def _fit_hinge(pts, s, mu0, delta, quad):
    """Robust hinge fit y = mu0 + b*(t-s) [+ c*(t-s)^2]; returns cost.

    The slope is fitted on the first 22 days after s (the early rise),
    so later acceleration cannot drag the knot away from the first
    departure; the cost still covers every point from s onward.
    """
    post_all = [(t - s, y - mu0) for t, y in pts if t >= s]
    post = [(x, yv) for x, yv in post_all if x <= 22.0]
    if len(post) < 3:
        return None
    # weighted LS with two Huber reweighting passes
    wts = [1.0] * len(post)
    coef = None
    for _ in range(3):
        if quad:
            # normal equations for [b, c]
            sxx = sxxx = sxxxx = sxy = sxxy = 0.0
            for (x, yv), w in zip(post, wts):
                sxx += w * x * x
                sxxx += w * x ** 3
                sxxxx += w * x ** 4
                sxy += w * x * yv
                sxxy += w * x * x * yv
            det = sxx * sxxxx - sxxx * sxxx
            if abs(det) < 1e-12:
                return None
            b = (sxy * sxxxx - sxxy * sxxx) / det
            c = (sxx * sxxy - sxxx * sxy) / det
            coef = (b, c)
            resid = [yv - (b * x + c * x * x) for x, yv in post]
        else:
            sxx = sxy = 0.0
            for (x, yv), w in zip(post, wts):
                sxx += w * x * x
                sxy += w * x * yv
            if sxx < 1e-12:
                return None
            b = sxy / sxx
            coef = (b, 0.0)
            resid = [yv - b * x for x, yv in post]
        def _w(r):
            if r >= -0.5:
                a = abs(r)
                return 1.0 if a <= delta else delta / a
            return 0.02 / (-r)
        wts = [_w(r) for r in resid]
    b, c = coef
    if b <= 0 and c <= 0:
        return None
    cost = sum(_acost(yv - (b * x + c * x * x), delta) for x, yv in post_all)
    return cost


def _grouped_bins(pts):
    """Upper-level bins of at least 4 readings over a point list."""
    if not pts:
        return [], [], []
    groups = []
    cur = [pts[0]]
    for t, y in pts[1:]:
        width = t - cur[0][0]
        gap = t - cur[-1][0] > 6.0
        if (len(cur) >= 4 and width >= 2.0) or width > 7.0 or gap:
            groups.append(cur)
            cur = []
        cur.append((t, y))
    groups.append(cur)
    if len(groups) >= 2 and len(groups[-1]) < 3:
        groups[-2].extend(groups[-1])
        groups.pop()
    # dense series would otherwise yield thousands of fine bins;
    # merge neighbours until the count is manageable
    while len(groups) > 220:
        merged = []
        for gi in range(0, len(groups) - 1, 2):
            merged.append(groups[gi] + groups[gi + 1])
        if len(groups) % 2:
            merged.append(groups[-1])
        groups = merged
    tb, lb, wb = [], [], []
    raw_levels = []
    for gp in groups:
        ys = sorted(y for _, y in gp)
        lvl, eff_cnt = _bin_level(ys)
        raw_levels.append((lvl, eff_cnt, ys))
        tb.append(median([t for t, _ in gp]))
    for idx, (lvl, eff_cnt, ys) in enumerate(raw_levels):
        neigh = [raw_levels[j][0] for j in range(max(0, idx - 5),
                                                  min(len(raw_levels), idx + 6))
                 if j != idx]
        wgt = math.sqrt(min(eff_cnt, 10))
        if neigh:
            ref = quantile_sorted(sorted(neigh), 0.7)
            thr = _upper_threshold(ys)
            if thr is not None:
                hi = [v for v in ys if v >= thr]
                if len(hi) == 1 and abs(hi[0] - ref) < 0.4:
                    lvl, eff_cnt = hi[0], 1
                    wgt = 1.0
            if lvl < ref - 0.5:
                wgt = 0.15
        lb.append(lvl)
        wb.append(wgt)
    return tb, lb, wb


def refine_quad_hinge(ct, cy, t0, sigma, post_span=45.0):
    """Onset as the knot of a flat-then-quadratic hinge on fine bins.

    The quadratic post segment follows accelerating, linear,
    decelerating and two-stage rises (and the rising flank of a
    triangular spike) without the late-knot bias of a linear hinge
    or the extrapolation variance of a line through a few bins.
    """
    lo = t0 - 38.0
    hi = t0 + post_span + 12.0
    pts = [(t, y) for t, y in zip(ct, cy) if lo <= t <= hi]
    if len(pts) < 10:
        return None
    base_pts = [(t, y) for t, y in zip(ct, cy) if t <= t0 - 8.0]
    if len(base_pts) < 6 or base_pts[-1][0] - base_pts[0][0] < 8.0:
        base_pts = [(t, y) for t, y in zip(ct, cy) if t0 - 25.0 <= t <= t0 + 8.0]
    if len(base_pts) < 4:
        return None
    mu0 = _bin_level(sorted(y for _, y in base_pts))[0]
    tb, lb, wb = _grouped_bins(pts)
    m = len(tb)
    if m < 7:
        return None
    resid = []
    for i in range(m):
        neigh = [lb[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < m]
        if neigh:
            resid.append(lb[i] - median(neigh))
    s_b = mad_sigma(resid) if len(resid) >= 4 else sigma
    s_b = min(max(s_b, 0.03), 0.3)

    def cost_of(s):
        post = [i for i in range(m) if s < tb[i] <= s + post_span]
        if len(post) < 4:
            return None
        # local baseline from the bins just before the knot, so slow
        # level wander cannot be absorbed as an early rise start
        pre_idx = [i for i in range(m) if s - 22.0 <= tb[i] <= s and wb[i] >= 0.5]
        if len(pre_idx) >= 2:
            seg = sorted((lb[i], wb[i]) for i in pre_idx)
            tot = sum(w for _, w in seg)
            acc = 0.0
            mu0_s = seg[-1][0]
            for v, w in seg:
                acc += w
                if acc >= 0.5 * tot:
                    mu0_s = v
                    break
        else:
            mu0_s = mu0
        # weighted least squares y - mu0_s = a x + b x^2
        S = [0.0] * 5
        T = [0.0, 0.0]
        for i in post:
            x = tb[i] - s
            w = wb[i]
            dy = lb[i] - mu0_s
            xp = 1.0
            for p in range(5):
                S[p] += w * xp
                xp *= x
            T[0] += w * x * dy
            T[1] += w * x * x * dy
        det = S[2] * S[4] - S[3] * S[3]
        if abs(det) < 1e-12:
            return None
        a = (T[0] * S[4] - T[1] * S[3]) / det
        b = (S[2] * T[1] - S[3] * T[0]) / det
        if a < 0.0:
            if S[4] <= 0:
                return None
            a = 0.0
            b = T[1] / S[4]
            if b <= 0.0:
                return None
        xmax = tb[post[-1]] - s
        fit_end = a * xmax + b * xmax * xmax
        fit_mid = a * (0.5 * xmax) + b * (0.5 * xmax) ** 2
        if max(fit_end, fit_mid) < 0.1:
            return None
        # cost over a fixed bin set so knots are comparable
        cost = 0.0
        for i in range(m):
            if tb[i] < t0 - 30.0 or tb[i] > t0 + post_span:
                continue
            if tb[i] <= s:
                model = mu0_s
            else:
                x = tb[i] - s
                model = mu0_s + a * x + b * x * x
            cost += wb[i] * huber((lb[i] - model) / s_b, 1.5)
        return cost

    cands = []
    for i in range(m):
        if t0 - 30.0 <= tb[i] <= t0 + 25.0:
            cands.append(tb[i])
            if i + 1 < m:
                cands.append(0.5 * (tb[i] + tb[i + 1]))
    best = None
    for s in sorted(set(cands)):
        c = cost_of(s)
        if c is not None and (best is None or c < best[0]):
            best = (c, s)
    if best is None:
        return None
    # local refinement around the best knot
    s_best = best[1]
    for ds in (-1.0, -0.5, 0.5, 1.0):
        c = cost_of(s_best + ds)
        if c is not None and c < best[0]:
            best = (c, s_best + ds)
    return best[1]


def refine_spike_onset(ct, cy, t0, sigma):
    """Spike onset as the first sustained raw reading above baseline.

    The baseline and bump peak come from raw upper-level readings;
    the foot is the first reading well above baseline that is
    followed by another elevated reading within a few days.
    """
    base_pts = [(t, y) for t, y in zip(ct, cy) if t <= t0 - 8.0]
    if len(base_pts) < 6 or base_pts[-1][0] - base_pts[0][0] < 8.0:
        base_pts = [(t, y) for t, y in zip(ct, cy) if t0 - 25.0 <= t <= t0 + 8.0]
    if len(base_pts) < 4:
        return None
    mu0 = _bin_level(sorted(y for _, y in base_pts))[0]
    peak_pts = [(t, y) for t, y in zip(ct, cy) if t0 - 2.0 <= t <= t0 + 16.0]
    if len(peak_pts) < 3:
        return None
    up = _upper_pts(peak_pts)
    # a high quantile: with sparse sampling the bump readings are a
    # minority of the window and a median-like quantile would
    # underestimate the peak, dragging the foot threshold to noise
    peak = quantile_sorted(sorted(y for _, y in up), 0.85)
    excess = peak - mu0
    if excess < 0.1:
        return None
    prev_t = None
    for idx, (t, y) in enumerate(zip(ct, cy)):
        if t < t0 - 6.0:
            prev_t = t
            continue
        if t > t0 + 12.0:
            break
        if y > mu0 + 0.45 * excess:
            nxt = [yy for tt, yy in zip(ct, cy)
                   if t < tt <= t + 6.0 and yy > mu0 + 0.3 * excess]
            if nxt or idx == len(ct) - 1:
                return 0.5 * (prev_t + t) if prev_t is not None else t
        prev_t = t
    return None


def refine_departure(ct, cy, t0, sigma, spike=False):
    """Onset as the first sustained departure from the baseline.

    Fine (2-day) upper-level bins are scanned for the first bin that
    rises clearly above the pre-change baseline and stays up; a line
    through the rising bins is extrapolated back to the baseline.
    This locates the foot of gradual, accelerating, two-stage and
    triangular departures alike. Returns None when no clear
    departure is found (caller falls back).
    """
    lo = t0 - 38.0
    hi = t0 + 32.0
    pts = [(t, y) for t, y in zip(ct, cy) if lo <= t <= hi]
    if len(pts) < 8:
        return None
    # Baseline from the early segment, well before the candidate
    # onset, so rise points cannot inflate it.
    base_pts = [(t, y) for t, y in zip(ct, cy) if t <= t0 - 8.0]
    if len(base_pts) < 6 or base_pts[-1][0] - base_pts[0][0] < 8.0:
        base_pts = [(t, y) for t, y in zip(ct, cy) if t0 - 25.0 <= t <= t0 + 8.0]
    if len(base_pts) < 4:
        base_pts = pts
    mu0 = _bin_level(sorted(y for _, y in base_pts))[0]
    # grouped bins: at least 4 readings each so the upper-level
    # estimate is stable under operating levels
    groups = []
    cur = [pts[0]]
    for t, y in pts[1:]:
        width = t - cur[0][0]
        gap = t - cur[-1][0] > 6.0
        if (len(cur) >= 4 and width >= 2.0) or width > 7.0 or gap:
            groups.append(cur)
            cur = []
        cur.append((t, y))
    groups.append(cur)
    if len(groups) >= 2 and len(groups[-1]) < 3:
        groups[-2].extend(groups[-1])
        groups.pop()
    # dense series would otherwise yield thousands of fine bins;
    # merge neighbours until the count is manageable
    while len(groups) > 220:
        merged = []
        for gi in range(0, len(groups) - 1, 2):
            merged.append(groups[gi] + groups[gi + 1])
        if len(groups) % 2:
            merged.append(groups[-1])
        groups = merged
    tb = []
    lb = []
    wb = []
    for gp in groups:
        lvl, eff_cnt = _bin_level(sorted(y for _, y in gp))
        tb.append(median([t for t, _ in gp]))
        lb.append(lvl)
        wb.append(math.sqrt(min(eff_cnt, 10)))
    m = len(tb)
    if m < 5:
        return None
    resid = []
    for i in range(m):
        neigh = [lb[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < m]
        if neigh:
            resid.append(lb[i] - median(neigh))
    s_b = mad_sigma(resid) if len(resid) >= 4 else sigma
    s_b = min(max(s_b, 0.015), 0.3)
    thr_hi = mu0 + max(0.05, 1.6 * s_b)
    thr_lo = mu0 + max(0.03, 1.0 * s_b)
    i0 = None
    for i in range(m):
        if tb[i] < t0 - 32.0:
            continue
        if lb[i] <= thr_hi:
            continue
        nxt_ok = i + 1 >= m or lb[i + 1] > thr_lo
        seg = lb[i:i + 3]
        seg_ok = (sum(seg) / len(seg)) > mu0 + max(0.06, 1.9 * s_b)
        if nxt_ok and seg_ok:
            i0 = i
            break
    if i0 is None:
        return None
    if spike:
        # locate the foot of the bump on raw readings: first reading
        # well above baseline (relative to the bump peak, so cycle
        # and operating-level highs cannot trigger it) whose
        # successors stay up
        excess = max(lb[i0:i0 + 5]) - mu0
        t_from = tb[i0] - 6.0
        pts_win = [(t, y) for t, y in zip(ct, cy) if t_from <= t <= tb[i0] + 3.0]
        prev_t = None
        for idx, (t, y) in enumerate(pts_win):
            if y > mu0 + 0.45 * excess:
                nxt = [yy for tt, yy in pts_win[idx + 1:idx + 4] if tt <= t + 3.0]
                if sum(1 for yy in nxt if yy > mu0 + 0.3 * excess) >= min(2, len(nxt)):
                    return 0.5 * (prev_t + t) if prev_t is not None else t
            prev_t = t
    lo_c = (tb[i0 - 1] - 8.0) if i0 > 0 else tb[i0] - 10.0
    hi_c = tb[i0] + 1.0
    # A quadratic through the bins from the departure onward
    # captures the curvature of slow-start (accelerating) and
    # fast-start (decelerating) rises; fall back to a line through
    # the bins after the triggering bin, then to the triggering bin
    # itself for near-abrupt departures.
    sel = [i for i in range(i0, min(m, i0 + 5))]
    tc = _quad_cross(sel, tb, lb, wb, mu0)
    if tc is None:
        sel2 = [i for i in range(i0 + 1, min(m, i0 + 5))]
        if len(sel2) < 2:
            sel2 = [i for i in range(i0, min(m, i0 + 4))]
        sw = sx = sy = sxx = sxy = 0.0
        for i in sel2:
            w = wb[i]
            sw += w
            sx += w * tb[i]
            sy += w * lb[i]
            sxx += w * tb[i] * tb[i]
            sxy += w * tb[i] * lb[i]
        det = sw * sxx - sx * sx
        if det <= 1e-12:
            return tb[i0]
        slope = (sw * sxy - sx * sy) / det
        inter = (sy - slope * sx) / sw
        if slope <= 0.004:
            # abrupt departure: locate it on raw readings between
            # the last baseline bin and the triggering bin
            excess = lb[i0] - mu0
            t_from = (tb[i0 - 1] - 2.0) if i0 > 0 else tb[i0] - 6.0
            prev_t = None
            for t, y in zip(ct, cy):
                if t < t_from:
                    prev_t = t
                    continue
                if t > tb[i0] + 2.0:
                    break
                if y > mu0 + 0.4 * excess:
                    return 0.5 * (prev_t + t) if prev_t is not None else t
                prev_t = t
            return tb[i0]
        tc = (mu0 - inter) / slope
    return min(max(tc, lo_c), hi_c)


def _quad_cross(sel, tb, lb, wb, mu0):
    """Root at mu0 of a weighted quadratic through selected bins."""
    if len(sel) < 4:
        return None
    x0 = tb[sel[0]]
    S = [0.0] * 5
    T = [0.0] * 3
    for i in sel:
        x = tb[i] - x0
        w = wb[i]
        xp = 1.0
        for p in range(5):
            S[p] += w * xp
            xp *= x
        xp = 1.0
        for p in range(3):
            T[p] += w * xp * lb[i]
            xp *= x
    A = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]]

    def det3(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))

    D = det3(A)
    if abs(D) < 1e-12:
        return None
    a = det3([[T[0], A[0][1], A[0][2]], [T[1], A[1][1], A[1][2]],
              [T[2], A[2][1], A[2][2]]]) / D
    b = det3([[A[0][0], T[0], A[0][2]], [A[1][0], T[1], A[1][2]],
              [A[2][0], T[2], A[2][2]]]) / D
    c = det3([[A[0][0], A[0][1], T[0]], [A[1][0], A[1][1], T[1]],
              [A[2][0], A[2][1], T[2]]]) / D
    if abs(c) < 1e-9:
        if b <= 0.004:
            return None
        return x0 + (mu0 - a) / b
    disc = b * b - 4.0 * c * (a - mu0)
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    roots = [x0 + (-b - sq) / (2.0 * c), x0 + (-b + sq) / (2.0 * c)]
    valid = [r for r in roots
             if r >= x0 - 10.0 and (2.0 * c * (r - x0) + b) > 0]
    if not valid:
        return None
    return min(valid)


def refine_rise(ct, cy, t0, sigma):
    delta = max(2.0 * sigma, 0.05)
    pts = _window_pts(ct, cy, t0 - 22.0, t0 + 28.0)
    if len(pts) < 6:
        return t0
    # One global pre-change baseline for every candidate knot, so a
    # temporary dip before the onset costs the same at every knot and
    # cannot pull the knot to the dip's recovery.
    base_pts = [(t, y) for t, y in zip(ct, cy) if t0 - 25.0 <= t <= t0 + 8.0]
    if len(base_pts) < 4:
        base_pts = pts
    mu0 = _bin_level(sorted(y for _, y in base_pts))[0]
    best = None
    s = t0 - 14.0
    while s <= t0 + 14.0:
        n_pre = sum(1 for t, _ in pts if t < s)
        n_post = sum(1 for t, _ in pts if t >= s)
        if n_pre >= 3 and n_post >= 3:
            pre_cost = sum(_acost(y - mu0, delta) for t, y in pts if t < s)
            # Linear hinge only: a quadratic hinge fits an accelerating
            # rise from a much earlier knot, which misplaces the onset.
            c = _fit_hinge(pts, s, mu0, delta, False)
            if c is not None:
                total = pre_cost + c
                if best is None or total < best[0]:
                    best = (total, s)
        s += 0.25
    return best[1] if best else t0


# ------------------------------------------------------------------- solve

def solve(timestamps, values):
    t = [float(x) for x in timestamps]
    v = [float(x) for x in values]
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log(max(x, 1e-12)) for x in v]

    active = detect_active(t, y)
    at = [t[i] for i in range(n) if active[i]]
    ay = [y[i] for i in range(n) if active[i]]
    # Short low runs are operating-level readings, not inactivity:
    # they still count as active for the insufficient-data rules and
    # the confirmation gates. Long low blocks are floor inactivity;
    # their ends are restart points.
    at_rules = []
    floor_gap_ends = []
    i = 0
    while i < n:
        if active[i]:
            at_rules.append(t[i])
            i += 1
        else:
            j = i
            while j < n and not active[j]:
                j += 1
            span = t[j - 1] - t[i]
            if span < 3.0:
                at_rules.extend(t[k] for k in range(i, j))
            elif j < n:
                floor_gap_ends.append(t[j])
            i = j
    if len(at_rules) < 15:
        return "insufficient_data", None
    if at_rules[-1] - at_rules[0] < 14.0:
        return "insufficient_data", None

    # noise scale from calm consecutive differences of active points
    # (operating-level switches excluded by the |diff| cap)
    calm = [ay[i + 1] - ay[i] for i in range(len(ay) - 1)
            if at[i + 1] - at[i] < 2.0 and abs(ay[i + 1] - ay[i]) < 0.5]
    sigma = min(max(mad_sigma(calm) / math.sqrt(2.0), 0.02), 0.4) if calm else 0.05

    keep = remove_glitches(at, ay, sigma)
    ct = [at[i] for i in range(len(at)) if keep[i]]
    cy = [ay[i] for i in range(len(at)) if keep[i]]
    if len(ct) < 8:
        return "no_change", None
    if len(calm) >= 5:
        base = calm
    else:
        base = [ay[i + 1] - ay[i] for i in range(len(ay) - 1)
                if abs(ay[i + 1] - ay[i]) < 0.5]
    sigma = mad_sigma(base) / math.sqrt(2.0) if len(base) >= 5 else 0.05
    sigma = min(max(sigma, 0.02), 0.4)

    bins = Bins(ct, cy)
    label, t0 = classify(bins, at_rules, ct, cy, floor_gap_ends)

    c_hit, first_elev = rule_c(at, ct, cy, sigma)
    if label == "no_change":
        if c_hit:
            return "insufficient_data", None
        return "no_change", None
    # A tail-only departure (rule C) vetoes a change candidate whose
    # onset sits at that same tail departure; an earlier confirmed
    # change keeps its label.
    if c_hit and first_elev is not None and t0 >= first_elev - 7.0:
        return "insufficient_data", None

    if label == "sustained_rise":
        onset = refine_quad_hinge(ct, cy, t0, sigma, post_span=45.0)
        dep = refine_departure(ct, cy, t0, sigma)
        if onset is not None and dep is not None and abs(onset - dep) <= 12.0:
            # the hinge knot and the departure crossing bracket the
            # foot from opposite sides; average them
            onset = 0.5 * (onset + dep)
        elif onset is None:
            onset = dep
        if onset is None:
            onset = refine_rise(ct, cy, t0, sigma)
    elif label == "spike_recovery":
        onset = refine_spike_onset(ct, cy, t0, sigma)
        if onset is None:
            onset = refine_departure(ct, cy, t0, sigma, spike=True)
        if onset is None:
            onset = refine_step(ct, cy, t0, sigma, post_window=10.0)
    else:
        onset = refine_step(ct, cy, t0, sigma, post_window=16.0)

    rng = onset_gate_range(at)
    if rng is not None:
        lo, hi = rng
        onset = min(max(onset, lo + 1e-6), hi)
    onset = min(max(onset, t[0]), t[-1])
    if not gates_ok(at, onset):
        onset = min(max(t0, t[0]), t[-1])
    return label, round(float(onset), 4)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        label, onset = "no_change", None
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
