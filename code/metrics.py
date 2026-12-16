"""Window-level and event-level evaluation for the HAI experiments.

Window level uses only unambiguous windows (y in {0, 1}); ambiguous windows (0 < attack
fraction < 0.5) are excluded from window metrics but still count for event detection.
No point-adjustment is applied anywhere.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve


def best_f1_threshold(y, s):
    """Threshold maximising F1 on (y, s); returns (thr, f1)."""
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(t) else 0
    return float(t[i]), float(f1[i])


def window_metrics(y, s, thr):
    m = y >= 0
    yy, ss = y[m], s[m]
    pred = (ss >= thr).astype(int)
    tp = int(((pred == 1) & (yy == 1)).sum()); fp = int(((pred == 1) & (yy == 0)).sum())
    fn = int(((pred == 0) & (yy == 1)).sum()); tn = int(((pred == 0) & (yy == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    _, f1_best = best_f1_threshold(yy, ss)      # oracle threshold on the test set: upper bound only
    out = dict(auc_pr=float(average_precision_score(yy, ss)), auroc=float(roc_auc_score(yy, ss)),
               precision=prec, recall=rec, f1=f1, f1_oracle=f1_best, tp=tp, fp=fp, fn=fn, tn=tn,
               far=fp / max(fp + tn, 1), prevalence=float((yy == 1).mean()))
    return out


def alarm_episodes(flag):
    """Maximal runs of consecutive flagged windows -> list of (start_idx, end_idx)."""
    d = np.diff(np.concatenate([[0], flag.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def event_metrics(s, thr, t0, frac, events, win_s=60, hop_s=30, tol_s=60):
    """Event-level scoring on one contiguous file.

    events: list of (id, start_ts, end_ts). A window is *credited* to an event if it overlaps
    [start, end + tol_s]; an event is detected if a credited window is flagged. Alarm episodes are
    runs of flagged windows; an episode is a false alarm if none of its windows is credited to an
    event (v0.5: the same tolerance as for detection; v0.4 judged false alarms against the labelled
    interval only, so that one alarm could count both as a detection and as a false alarm).
    Delay = end time of the first flagged window credited to the event minus the event start.
    """
    flag = s >= thr
    t1 = t0 + win_s
    detected, delays = 0, []
    per_event = []
    credited = np.zeros(len(s), bool)
    for (eid, es, ee) in events:
        ov = (t1 > es) & (t0 <= ee + tol_s)
        credited |= ov
        hit = flag & ov
        if hit.any():
            detected += 1
            first = int(np.where(hit)[0][0])
            delays.append(max(0.0, float(t1[first] - es)))
            per_event.append((eid, True, delays[-1]))
        else:
            per_event.append((eid, False, np.nan))
    episodes = alarm_episodes(flag)
    fa_eps = 0
    for a, b in episodes:
        if not credited[a:b + 1].any():
            fa_eps += 1
    true_eps = len(episodes) - fa_eps
    ev_rec = detected / max(len(events), 1)
    # precision at window level (flagged windows that touch an attack); an alarm that never
    # switches off therefore scores the prevalence, not 1.0
    n_flag = int(flag.sum()); ev_prec = float((flag & credited).sum()) / max(n_flag, 1)
    ev_f1 = 2 * ev_prec * ev_rec / max(ev_prec + ev_rec, 1e-12)
    episode_precision = true_eps / max(len(episodes), 1)
    normal_hours = float((frac == 0).sum()) * hop_s / 3600.0
    return dict(event_recall=ev_rec, event_precision=ev_prec, event_f1=ev_f1, episode_precision=episode_precision,
                n_events=len(events), n_flagged=n_flag,
                n_detected=detected, n_episodes=len(episodes), false_alarm_episodes=fa_eps,
                fa_per_hour=fa_eps / max(normal_hours, 1e-9),
                mean_delay_s=float(np.mean(delays)) if delays else np.nan,
                median_delay_s=float(np.median(delays)) if delays else np.nan), per_event


def vus_pr(labels, scores, sliding=2):
    """VUS-PR and VUS-ROC of TSB-AD (range-based PR/ROC curves averaged over buffer lengths 0..sliding)
    on a time-ordered series; labels are 0/1 per step. sliding = 2 steps of the window series = one window."""
    from tsbad_basic_metrics import generate_curve
    labels = np.asarray(labels).astype(int); scores = np.asarray(scores, dtype=np.float64)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan"), float("nan")
    out = generate_curve(labels, scores, sliding, "opt", 250)
    return float(out[-1]), float(out[-2])
