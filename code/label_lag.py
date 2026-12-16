"""Label timing and footprint of every labelled event (GRITA meeting, 2 Oct 2026).

A label marks when an anomaly was *made* (an attack injected, a valve closed, a value imputed); the sensors
may answer later - a pump that is stopped moves pressure and flow with a lag - and may stay away from normal
after the label ends. For every event of the labelled pool and the evaluation period this script measures,
on the 5-s bins (1-min bins on GECCO 2018) in units of the normal reference, against the event's own
pre-event level (the mean of the clean bins of the 120 bins before it: ten minutes, two hours on GECCO):

    footprint     the points whose mean level during the event departs from the pre-event level by more than
                  normal operation moves it over the same duration -> none / single / multi-point. The
                  threshold is a max-statistic over points calibrated on pseudo-events (below): a point is in
                  the footprint if its shift, in units of its median pseudo-event shift, exceeds the 95th
                  percentile of the largest such ratio over the points of a pseudo-event, so that a
                  pseudo-event has a non-empty footprint in about 5 % of cases.
    onset lag     on the most step-like footprint point, the change point of a two-level least-squares fit over
                  the pre-event bins and the event, searched from one window (12 bins) before the label to its
                  end, minus the label start (negative: the data move before the label); used only where the
                  step explains at least half of the point's variance.
    decay lag     on the same point, the change point of a second two-level fit over the event and up to 360
                  bins after it (30 min; GECCO 2018: 6 h; never past the next event), minus the label end;
                  censored when the level after it is not back within half of the event's shift.
    placebo       400 pseudo-events of the same duration as the event, placed at random in label-clean
                  stretches of the normal pool (the labelled pool where a dataset has no normal record).

    python label_lag.py hai skab smartfarm wdsevent gecco
Writes results/analyses/label_lag_events.csv and results/analyses/label_lag_summary.csv.
"""
import csv
import json
import sys
import numpy as np


def _r(row):
    """Round floats for the CSV files."""
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
from config import WORK, RESULTS

PRE = 120          # bins of pre-event reference
EARLY = 12         # bins before the label in which an onset is searched (one window)
HORIZON = 360      # bins searched after the label end
N_PLACEBO = 400    # pseudo-events per real event (same duration)
FLOOR = 0.05       # normal-period standard deviations: smallest placebo scale of a point
MIN_R2 = 0.5       # a step must explain at least half of the variance of the point for its timing to be used
RUN_AFTER = 12     # bins needed after a change point to estimate the post-event level


def step_fit(x, c_lo, c_hi):
    """Best single change point c (x[:c] | x[c:]) in [c_lo, c_hi] of a two-level least-squares fit, and the share
    of the variance of x that the step explains."""
    x = np.asarray(x, float); n = len(x)
    S = np.concatenate([[0], np.cumsum(x)]); Q = np.concatenate([[0], np.cumsum(x * x)])
    tot = Q[n] - S[n] ** 2 / n
    c = np.arange(max(1, c_lo), min(n - 1, c_hi) + 1)
    if tot <= 1e-12 or len(c) == 0:
        return int(min(max(1, c_lo), n - 1)), 0.0
    sse = (Q[c] - S[c] ** 2 / c) + (Q[n] - Q[c] - (S[n] - S[c]) ** 2 / (n - c))
    k = int(np.argmin(sse))
    return int(c[k]), float(1 - sse[k] / tot)


def baseline(b, fr, b0, b1, T):
    """Mean of the clean bins of the PRE bins before the event (after it if there are too few)."""
    pre = np.arange(max(0, b0 - PRE), b0)
    pre = pre[fr[pre] == 0]
    if len(pre) < 24:
        post = np.arange(b1 + 1 + EARLY, min(T, b1 + 1 + EARLY + PRE))
        post = post[fr[post] == 0] if len(post) else post
        pre = post if len(post) >= 24 else pre
    if len(pre) < 12:
        return None
    return b[pre].mean(0)


class Placebo:
    """Pseudo-events in label-clean stretches of the normal pool (the labelled pool without a normal record)."""

    def __init__(self, segs, rng):
        self.segs = [(np.vstack([np.zeros((1, b.shape[1])), np.cumsum(b, 0)]),
                      np.concatenate([[0], np.cumsum(fr != 0)]), len(b)) for b, fr in segs]
        self.w = np.array([T for _, _, T in self.segs], float); self.w /= self.w.sum()
        self.rng = rng

    def shifts(self, d, M):
        """|mean over d bins - mean over the PRE bins before| for M pseudo-events -> (M, N)."""
        out = []
        for _ in range(M * 20):
            C, U, T = self.segs[self.rng.choice(len(self.segs), p=self.w)]
            if T < PRE + d + 1:
                continue
            p0 = self.rng.randint(PRE, T - d + 1); p1 = p0 + d
            if U[p1] - U[p0 - PRE] != 0:
                continue
            out.append(np.abs((C[p1] - C[p0]) / d - (C[p0] - C[p0 - PRE]) / PRE))
            if len(out) == M:
                break
        return np.array(out)


def analyse(name, rng):
    W = np.load(WORK / f"{name}_windows.npz", allow_pickle=True)
    bins = np.load(WORK / f"{name}_bins.npz")
    ev = json.load(open(WORK / f"{name}_events.json"))
    cols = [str(c) for c in W["cols"]]
    bin_s = int(ev["time"]["bin_s"])
    roles = ["normal"] if any(s["role"] == "normal" for s in ev["segments"]) else ["pool"]
    placebo = Placebo([(bins[s["name"]].astype(np.float64), bins[s["name"] + "__frac"]) for s in ev["segments"]
                       if s["role"] in roles and s["name"] in bins.files], rng)
    rows, false_any = [], []
    for s in ev["segments"]:
        if s["role"] not in ("pool", "eval"):
            continue
        m = W["seg"] == s["idx"]
        if not m.any():
            continue
        ts0 = int(W["t0"][m][0] - W["sbin"][m][0] * bin_s)
        b = bins[s["name"]].astype(np.float64); fr = bins[s["name"] + "__frac"]
        T = len(b)
        evs = sorted(ev["events"][s["name"]], key=lambda e: e[1])
        for j, (eid, es, ee) in enumerate(evs):
            b0, b1 = (es - ts0) // bin_s, min((ee - ts0) // bin_s, T - 1)
            if b0 >= T:
                continue
            d = b1 - b0 + 1
            nxt = (evs[j + 1][1] - ts0) // bin_s if j + 1 < len(evs) else T
            row = dict(dataset=name, role=s["role"], segment=s["name"], event=eid, duration_s=ee - es + 1,
                       n_points=np.nan, footprint="undetermined", top_point="", top_shift=np.nan, top_ratio=np.nan,
                       step_point="", step_r2=np.nan, onset_lag_s=np.nan, decay_lag_s=np.nan, decay_censored=False)
            mu = baseline(b, fr, b0, b1, T)
            P = placebo.shifts(d, N_PLACEBO)
            if mu is None or len(P) < N_PLACEBO // 2:
                rows.append(row); continue
            # max-statistic over points: a point is in the footprint if its shift, in units of its own placebo
            # median shift, exceeds the 95th percentile of the largest such ratio over the points of a pseudo-event
            scale = np.maximum(np.median(P, 0), FLOOR)
            tau = float(np.percentile((P / scale).max(1), 95))
            half = len(P) // 2                                  # out-of-sample check of the false-footprint rate
            tau_a = float(np.percentile((P[:half] / scale).max(1), 95))
            false_any.append(float(((P[half:] / scale).max(1) > tau_a).mean()))
            shift = np.abs(b[b0:b1 + 1].mean(0) - mu)
            ratio = shift / scale
            R = np.where(ratio > tau)[0]
            top = int(np.argmax(ratio))
            row.update(n_points=len(R), footprint="none" if len(R) == 0 else ("single" if len(R) == 1 else "multi"),
                       top_point=cols[top], top_shift=float(shift[top]), top_ratio=float(ratio[top] / tau))
            if len(R):
                # timing: single change-point (two-level least-squares fit) on the most step-like footprint point
                a = max(0, b0 - PRE)
                best = None
                for n in R:
                    c, r2 = step_fit(b[a:b1 + 1, n], max(1, b0 - EARLY - a), b1 - a)
                    if best is None or r2 > best[2]:
                        best = (n, c, r2)
                n, c, r2 = best
                row.update(step_point=cols[n], step_r2=r2)
                if r2 >= MIN_R2:
                    row["onset_lag_s"] = (a + c - b0) * bin_s
                    hi = min(T, nxt, b1 + 1 + HORIZON)
                    x2 = b[b0:hi, n]
                    if len(x2) - (b1 + 1 - b0) >= RUN_AFTER:
                        c2, _ = step_fit(x2, max(1, b1 + 1 - EARLY - b0), len(x2) - RUN_AFTER)
                        ev_lvl, post_lvl = x2[:c2].mean() - mu[n], x2[c2:].mean() - mu[n]
                        if abs(post_lvl) < 0.5 * abs(ev_lvl):
                            row["decay_lag_s"] = (c2 - (b1 + 1 - b0)) * bin_s
                        else:
                            row["decay_censored"] = True
                    else:
                        row["decay_censored"] = True
            rows.append(row)
    return rows, false_any, 12 * bin_s, len(cols)


def q(x, p):
    x = np.asarray([v for v in x if v == v], float)
    return float(np.percentile(x, p)) if len(x) else np.nan


def main(names):
    out = RESULTS / "analyses"; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    allrows, summ = [], []
    for name in names:
        rows, false_any, win_s, n_cols = analyse(name, rng)
        allrows += rows
        for role in ("all", "eval"):
            rr = [r for r in rows if role == "all" or r["role"] == role]
            det = [r for r in rr if r["footprint"] != "undetermined"]
            on = [r["onset_lag_s"] for r in rr if r["onset_lag_s"] == r["onset_lag_s"]]
            dc = [r["decay_lag_s"] for r in rr if r["decay_lag_s"] == r["decay_lag_s"]]
            summ.append(dict(
                dataset=name, events=role, n=len(rr),
                none=sum(r["footprint"] == "none" for r in rr), single=sum(r["footprint"] == "single" for r in rr),
                multi=sum(r["footprint"] == "multi" for r in rr), undetermined=len(rr) - len(det),
                median_points=q([r["n_points"] for r in det], 50), n_points_total=n_cols,
                placebo_false_footprint=float(np.mean(false_any)) if false_any else np.nan,
                timed=len(on), onset_median_s=q(on, 50), onset_q25_s=q(on, 25), onset_q75_s=q(on, 75),
                onset_before_label=sum(1 for v in on if v < 0), onset_after_1win=sum(1 for v in on if v > win_s),
                decay_median_s=q(dc, 50), decay_q25_s=q(dc, 25), decay_q75_s=q(dc, 75),
                decay_beyond_1win=sum(1 for v in dc if v > win_s), decay_beyond_5win=sum(1 for v in dc if v > 5 * win_s),
                decay_censored=sum(1 for r in rr if r["decay_censored"]), window_s=win_s))
    sfx = "" if len(names) != 1 else f"_{names[0]}"
    with open(out / f"label_lag_events{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(map(_r, allrows))
    with open(out / f"label_lag_summary{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(map(_r, summ))
    for r in summ:
        print(f"{r['dataset']:10s} {r['events']:4s} n={r['n']:3d} none/single/multi={r['none']}/{r['single']}/{r['multi']}"
              f" (median {r['median_points']:.0f} of {r['n_points_total']} points; placebo false footprint {r['placebo_false_footprint']:.2f})"
              f" | timed {r['timed']}: onset {r['onset_median_s']:.0f}s"
              f" [{r['onset_q25_s']:.0f},{r['onset_q75_s']:.0f}] before {r['onset_before_label']} >1win {r['onset_after_1win']}"
              f" | decay {r['decay_median_s']:.0f}s [{r['decay_q25_s']:.0f},{r['decay_q75_s']:.0f}] >1win {r['decay_beyond_1win']}"
              f" >5win {r['decay_beyond_5win']} censored {r['decay_censored']}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["hai", "skab", "smartfarm", "wdsevent", "gecco"])
