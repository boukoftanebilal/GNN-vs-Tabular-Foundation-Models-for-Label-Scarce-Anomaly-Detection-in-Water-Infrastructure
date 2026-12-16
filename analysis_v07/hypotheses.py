"""Event-level tests of the hypotheses on why detectors differ. Units: the 118 evaluation events.
Two paired measures per event and detector (full budget, mean over the label draws or seeds):
  D  = detectability, 1 - the false-alarm rate at which the event is first detected (threshold-free);
  R1 = share of draws in which the event is detected at a matched false-alarm rate of 1 % (R5: 5 %)."""
import json
import numpy as np, pandas as pd
from scipy import stats
from common import *

T = pd.read_csv(OUT / 'events_table.csv')
Dr = pd.read_csv(OUT / 'events_draws.csv')
for a, nm in [(0.01, 'r1_'), (0.05, 'r5_')]:
    Dr['det'] = (1 - Dr.d) <= a
    P = Dr.groupby(['dataset', 'event', 'model']).det.mean().unstack()
    P.columns = [nm + c for c in P.columns]
    T = T.merge(P.reset_index(), on=['dataset', 'event'])
T.to_csv(OUT / 'events_table_full.csv', index=False)
rng = np.random.default_rng(0)
ds = T.dataset.to_numpy()


def fam(prefix, members):
    return T[[prefix + m for m in members]].mean(axis=1).to_numpy()


def contrast(y, a, b):
    """Difference between categories a and b (boolean masks) of the within-dataset-centred paired quantity y, pooled over
    the datasets that contain both categories; stratified permutation p-value and bootstrap 95 % interval."""
    use = np.zeros(len(y), bool)
    for d in np.unique(ds):
        k = ds == d
        if (a & k).sum() >= 2 and (b & k).sum() >= 2:
            use |= k & (a | b)
    if use.sum() == 0:
        return None
    yc = y.copy()
    for d in np.unique(ds[use]):
        k = use & (ds == d); yc[k] = y[k] - y[k].mean()
    stat = lambda aa, bb: yc[aa & use].mean() - yc[bb & use].mean()
    obs = stat(a, b)
    null = []
    for _ in range(10000):
        pa = a.copy()
        for d in np.unique(ds[use]):
            k = np.where(use & (ds == d))[0]; pa[k] = a[rng.permutation(k)]
        null.append(yc[pa & use].mean() - yc[~pa & use].mean())
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (len(null) + 1)
    boots = []
    for _ in range(4000):
        idx = []
        for d in np.unique(ds[use]):
            for m in (a, b):
                k = np.where(use & (ds == d) & m)[0]; idx.append(rng.choice(k, len(k)))
        idx = np.concatenate(idx); yy = y[idx].copy(); dd = ds[idx]; aa = a[idx]
        for d in np.unique(dd):
            yy[dd == d] -= yy[dd == d].mean()
        boots.append(yy[aa].mean() - yy[~aa].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(diff=float(obs), lo=float(lo), hi=float(hi), p=float(p), n_a=int((a & use).sum()), n_b=int((b & use).sum()),
                datasets=[DNAME[d] for d in DATASETS if d in set(ds[use])],
                mean_a=float(y[a & use].mean()), mean_b=float(y[b & use].mean()))


multi = (T.footprint == 'multi').to_numpy(); single = (T.footprint == 'single').to_numpy(); none = (T.footprint == 'none').to_numpy()
rel = T.relational.to_numpy(bool); seen = T.seen.to_numpy(bool)
res = {}
for pre in ['d_', 'r1_', 'r5_']:
    tfm = fam(pre, ['tabpfn_v1', 'tabicl']); gnn = T[pre + 'gnn_process'].to_numpy()
    sup = fam(pre, ['tabpfn_v1', 'tabicl', 'hgb', 'devnet', 'deepsad', 'gnn_process'])
    zero = fam(pre, ZERO); hgb = T[pre + 'hgb'].to_numpy()
    othersup = fam(pre, ['tabpfn_v1', 'tabicl', 'devnet', 'deepsad', 'gnn_process'])
    mp = gnn - T[pre + 'gnn_none'].to_numpy()
    r = {}
    r['H1 GNN - TFM: several sensors vs one'] = contrast(gnn - tfm, multi, single)
    r['H1b GNN - TFM: several sensors vs none or one'] = contrast(gnn - tfm, multi, ~multi)
    r['H3 message passing: relation disrupted vs not'] = contrast(mp, rel, ~rel)
    r['H3b message passing: several sensors vs one'] = contrast(mp, multi, single)
    r['H3c GNN - TFM: relation disrupted vs not'] = contrast(gnn - tfm, rel, ~rel)
    r['H4 supervised - zero-label: seen vs unseen channel'] = contrast(sup - zero, seen, ~seen)
    r['H4b trees - other supervised: seen vs unseen channel'] = contrast(hgb - othersup, seen, ~seen)
    r['H5 supervised - zero-label: footprint vs none'] = contrast(sup - zero, ~none, none)
    # trend with the number of sensors moved (0, 1, >= 2), stratified Spearman via within-dataset ranks
    k3 = np.where(none, 0, np.where(single, 1, 2)).astype(float)
    y = gnn - tfm
    rs, ns = [], []
    for d in np.unique(ds):
        k = ds == d
        if len(np.unique(k3[k])) > 1:
            rs.append(stats.spearmanr(k3[k], y[k]).statistic); ns.append(k.sum())
    r['trend'] = dict(per_dataset={DNAME[d]: float(x) for d, x in zip(np.unique(ds), rs)}, weighted=float(np.average(rs, weights=ns)))
    # absolute paired differences by number of sensors (per dataset and pooled)
    tab = []
    for nm, m in [('none', none), ('one', single), ('several', multi)]:
        row = dict(cat=nm, n=int(m.sum()), tfm=float(tfm[m].mean()), gnn=float(gnn[m].mean()), hgb=float(hgb[m].mean()),
                   deep=float(fam(pre, ['devnet', 'deepsad'])[m].mean()), zero=float(zero[m].mean()),
                   gnn_none=float(T[pre + 'gnn_none'].to_numpy()[m].mean()), diff=float((gnn - tfm)[m].mean()))
        b = [np.mean(rng.choice((gnn - tfm)[m], m.sum())) for _ in range(4000)]
        row['lo'], row['hi'] = [float(x) for x in np.percentile(b, [2.5, 97.5])]
        tab.append(row)
    for nm, m in [('relation disrupted', rel), ('relation not disrupted', ~rel), ('seen channel', seen), ('unseen channel', ~seen)]:
        tab.append(dict(cat=nm, n=int(m.sum()), tfm=float(tfm[m].mean()), gnn=float(gnn[m].mean()), hgb=float(hgb[m].mean()),
                        deep=float(fam(pre, ['devnet', 'deepsad'])[m].mean()), zero=float(zero[m].mean()),
                        gnn_none=float(T[pre + 'gnn_none'].to_numpy()[m].mean()), diff=float((gnn - tfm)[m].mean())))
    r['by_category'] = tab
    res[pre] = r
    print('=====', pre)
    for k, v in r.items():
        if k in ('trend', 'by_category'):
            continue
        if v is None:
            print(f'{k}: not testable'); continue
        print(f"{k}: diff {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] p={v['p']:.3f}  (n {v['n_a']} vs {v['n_b']}; {', '.join(v['datasets'])})")
    print('trend', r['trend'])
    print(pd.DataFrame(tab).round(3).to_string())
json.dump(res, open(OUT / 'hypotheses.json', 'w'), indent=1)
