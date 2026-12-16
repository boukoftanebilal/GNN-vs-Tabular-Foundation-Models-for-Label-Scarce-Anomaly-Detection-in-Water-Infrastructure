"""Per-event characteristics and threshold-free per-event detectability of every model (full budget / no labels).

Characteristics of an evaluation event
  n_points / footprint : number of points whose level moves beyond normal variability (v0.5 footprint analysis)
  relational           : the event changes the residual of a *coupled* point (a point that its process-graph neighbours
                         predict with R2 >= 0.5 in held-out normal data) by more than the 95th percentile of the same
                         statistic on 400 pseudo-events of the same length placed in held-out normal data
  seen                 : its affected channel is also the affected channel of some labelled-pool event
Detectability of an event for a model: share of the unambiguous normal evaluation windows whose score is below the highest
score of the windows credited to the event (= 1 - the false-alarm rate at which the event is first detected)."""
import json, sys
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from common import *

sys.path.insert(0, AGG05)
import aggregate_v05 as A          # event classes of v0.5 (HAI process, SKAB valve, WDS family, Smart-Farm/GECCO classes)

BINS_NAME = {'hai': 'hai_t2', 'skab': 'skab', 'smartfarm': 'smartfarm', 'wdsevent': 'wdsevent', 'gecco': 'gecco'}
PRE_S = {'hai': 600, 'skab': 600, 'smartfarm': 600, 'wdsevent': 600, 'gecco': 7200}
PREFIX_BINS = 80
N_PSEUDO = 400
import os
R2_COUPLED = float(os.environ.get('R2C', '0.5'))
rng = np.random.default_rng(0)


def detectability(D, s):
    neg = np.sort(s[D['neg']]); n = len(neg)
    t1 = D['t0'] + D['win_s']; out = {}
    for si in np.unique(D['seg']):
        k = np.where(D['seg'] == si)[0]
        for (eid, es, ee) in D['events'][D['segname'][int(si)]]:
            ov = k[(t1[k] > es) & (D['t0'][k] <= ee + D['tol_s'])]
            if len(ov) == 0:
                continue
            mx = s[ov].max()
            lo = np.searchsorted(neg, mx, 'left'); hi = np.searchsorted(neg, mx, 'right')
            out[int(eid)] = ((lo + 0.5 * (hi - lo)) / n, len(ov))
    return out


def relational(ds):
    name = BINS_NAME[ds]
    bins = np.load(WORK / f'{name}_bins.npz')
    w = np.load(WORK / f'{name}_windows.npz', allow_pickle=True)
    ev = json.load(open(WORK / f'{name}_events.json'))
    cols = [str(c) for c in w['cols']]
    g = np.load(B / 'meta' / f'{ds}_graphs.npz', allow_pickle=True)
    assert [str(c) for c in g['cols']] == cols
    A_ = g['process'] > 0
    bin_s = int(ev['time']['bin_s'])
    ts0 = {}
    for si, t0, sb in zip(w['seg'], w['t0'], w['sbin']):
        ts0.setdefault(int(si), int(t0) - int(sb) * bin_s)
    segs = ev['segments']
    roles = {s['role'] for s in segs}
    fit_role = 'normal' if 'normal' in roles else 'pool'
    norm_runs = []
    for s in segs:
        if s['role'] != fit_role:
            continue
        X = bins[s['name']]; fr = bins[s['name'] + '__frac']
        clean = (fr == 0); clean[:PREFIX_BINS] = False
        d = np.diff(np.concatenate([[0], clean.astype(int), [0]]))
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if b - a > 20:
                norm_runs.append(X[a:b].astype(np.float64))
    fit = np.concatenate([r[:len(r) // 2] for r in norm_runs]); cal_runs = [r[len(r) // 2:] for r in norm_runs]
    cal = np.concatenate(cal_runs)
    live = fit.std(0) > 1e-6
    models, r2 = {}, {}
    for n in range(len(cols)):
        nb = [m for m in np.where(A_[n])[0] if m != n and live[m]]
        if not live[n] or not nb:
            continue
        rg = Ridge(alpha=1.0).fit(fit[:, nb], fit[:, n])
        res = cal[:, n] - rg.predict(cal[:, nb])
        var = cal[:, n].var()
        r2[n] = 1.0 - res.var() / var if var > 1e-12 else 0.0
        if r2[n] >= R2_COUPLED:
            models[n] = (nb, rg, res.std() if res.std() > 1e-9 else 1.0)
    targets = sorted(models)
    info = dict(n_points=len(cols), n_live=int(live.sum()), n_modelled=len(r2), n_coupled=len(targets),
                median_r2=float(np.median(list(r2.values()))) if r2 else np.nan,
                coupled=[cols[n] for n in targets])

    def resid(X):
        R = np.full((len(X), len(targets)), np.nan)
        for j, n in enumerate(targets):
            nb, rg, sdr = models[n]
            R[:, j] = (X[:, n] - rg.predict(X[:, nb])) / sdr
        return R

    rows = []
    if not targets:
        for s in segs:
            if s['role'] == 'eval':
                for (eid, es, ee) in ev['events'][s['name']]:
                    rows.append(dict(start=es, end=ee, rel_stat=np.nan, rel_thr=np.nan, rel_point=''))
        return pd.DataFrame(rows).assign(relational=False, rel_ratio=np.nan), info
    cal_R = [resid(r) for r in cal_runs]
    pre_b = PRE_S[ds] // bin_s
    tol_b = int(ev['time']['tol_s']) // bin_s
    for s in segs:
        if s['role'] != 'eval':
            continue
        X = bins[s['name']].astype(np.float64); fr = bins[s['name'] + '__frac']
        R = resid(X); si = [x['idx'] for x in segs if x['name'] == s['name']][0]
        for (eid, es, ee) in ev['events'][s['name']]:
            a = max(0, (es - ts0[si]) // bin_s); b = min(len(X), (ee - ts0[si]) // bin_s + 1)
            L = max(1, b - a)
            pre = [j for j in range(max(0, a - pre_b), a) if fr[j] == 0 and j >= PREFIX_BINS]
            if len(pre) < 6:                          # too close to the start of the record: use the stretch after it
                pre = [j for j in range(b + tol_b, min(len(X), b + tol_b + pre_b)) if fr[j] == 0]
            if len(pre) < 6:
                rows.append(dict(start=es, end=ee, rel_stat=np.nan, rel_thr=np.nan, rel_point='')); continue
            dlt = np.abs(np.nanmean(R[a:b], 0) - np.nanmean(R[pre], 0))
            T = float(np.nanmax(dlt)); P = len(pre)
            ok = [r for r in cal_R if len(r) > L + P + 1]
            ps = []
            for _ in range(N_PSEUDO):
                r = ok[rng.integers(len(ok))]
                st = rng.integers(P, len(r) - L)
                ps.append(float(np.nanmax(np.abs(np.nanmean(r[st:st + L], 0) - np.nanmean(r[st - P:st], 0)))))
            thr = float(np.quantile(ps, 0.95))
            rows.append(dict(start=es, end=ee, rel_stat=T, rel_thr=thr, rel_point=cols[targets[int(np.nanargmax(dlt))]]))
    out = pd.DataFrame(rows)
    out['relational'] = out.rel_stat > out.rel_thr
    out['rel_ratio'] = out.rel_stat / out.rel_thr
    return out, info


all_rows, draw_rows, infos = [], [], {}
lag_all = pd.read_csv(AGG / 'label_lag_events.csv')
for ds in DATASETS:
    D = load_D(ds)
    meta, cls = A.event_classes(B, ds)
    lag = lag_all[(lag_all.dataset == ds) & (lag_all.role == 'eval')].set_index('event')
    pool_channels = {m['top_channel'] for e, m in meta.items() if m['role'] == 'pool'}
    rel, info = relational(ds); infos[ds] = info
    print(ds, {k: v for k, v in info.items() if k != 'coupled'}, flush=True)
    det, nwin = {}, {}
    for r, s, v in runs(ds):
        for e, (d, nw) in detectability(D, s).items():
            det.setdefault((r['model'], e), []).append(d); nwin[e] = nw
            draw_rows.append(dict(dataset=ds, model=r['model'], seed=r['seed'], event=e, d=d))
    for (eid, es, ee) in D['eval_events']:
        m = meta[eid]
        rr = rel[(rel.start == es) & (rel.end == ee)].iloc[0]
        row = dict(dataset=ds, event=eid, cls=cls[eid], duration_s=m['duration_s'], top_channel=m['top_channel'],
                   top_dev=m['top_dev'], footprint=lag.loc[eid, 'footprint'], n_points=int(lag.loc[eid, 'n_points']),
                   relational=bool(rr.relational), rel_ratio=float(rr.rel_ratio), rel_point=rr.rel_point,
                   seen=m['top_channel'] in pool_channels, n_windows=nwin[eid], chance=nwin[eid] / (nwin[eid] + 1.0))
        for mod in MODELS:
            row['d_' + mod] = float(np.mean(det[(mod, eid)]))
        all_rows.append(row)
T = pd.DataFrame(all_rows)
T.to_csv(OUT / ('events_table.csv' if R2_COUPLED == 0.5 else 'events_table_r2_%s.csv' % R2_COUPLED), index=False)
pd.DataFrame(draw_rows).to_csv(OUT / 'events_draws.csv', index=False) if R2_COUPLED == 0.5 else None
json.dump(infos, open(OUT / ('coupling.json' if R2_COUPLED == 0.5 else 'coupling_r2_%s.json' % R2_COUPLED), 'w'), indent=1)
pd.set_option('display.width', 250)
print(pd.crosstab([T.dataset], [T.footprint, T.relational]))
print(T.groupby('dataset').agg(n=('event', 'size'), relational=('relational', 'sum'), seen=('seen', 'sum')))
