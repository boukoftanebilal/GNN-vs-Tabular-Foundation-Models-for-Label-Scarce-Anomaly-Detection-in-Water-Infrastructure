"""What makes an event hard for every detector: contrasts of the mean recall of the 13 detectors (matched 1 % and 5 % rates)
and of their mean detectability between categories of events, centred within datasets (same test as hypotheses.py),
and the same recall by dataset, category and group of detectors."""
import json
import numpy as np, pandas as pd
from common import *

T = pd.read_csv(OUT / 'events_table_full.csv')
ds = T.dataset.to_numpy()
MEAS = measurable_datasets()
rng = np.random.default_rng(0)


def contrast(y, a, b):
    use = np.zeros(len(y), bool)
    for d in np.unique(ds):
        k = ds == d
        if (a & k).sum() >= 2 and (b & k).sum() >= 2:
            use |= k & (a | b)
    yc = y.copy()
    for d in np.unique(ds[use]):
        k = use & (ds == d); yc[k] = y[k] - y[k].mean()
    obs = yc[a & use].mean() - yc[b & use].mean()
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
                datasets=[DNAME[d] for d in DATASETS if d in set(ds[use])])


multi = (T.footprint == 'multi').to_numpy(); single = (T.footprint == 'single').to_numpy(); none = (T.footprint == 'none').to_numpy()
rel = T.relational.to_numpy(bool); seen = T.seen.to_numpy(bool)
GROUPS = {'TFM': ['tabpfn_v1', 'tabicl'], 'GNN, process graph': ['gnn_process'], 'GNN, no graph': ['gnn_none'], 'Gradient boosting': ['hgb'],
          'DevNet, Deep SAD': ['devnet', 'deepsad'], 'Zero-label': ZERO, 'All 13': MODELS}
CONTRASTS = [('several sensors vs none or one', multi, ~multi), ('at least one sensor vs none', ~none, none),
             ('relation disrupted vs not', rel, ~rel), ('seen vs unseen channel', seen, ~seen)]
res = {}
for pre in ['r1_', 'r5_', 'd_']:
    r = {}
    for g, ms in GROUPS.items():
        y = T[[pre + m for m in ms]].mean(axis=1).to_numpy()
        for cn, a, b in CONTRASTS:
            r[f'{cn} | {g}'] = contrast(y, a, b)
    res[pre] = r
    print('=====', pre)
    for k, v in r.items():
        print(f"{k}: {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] p={v['p']:.4f} (n {v['n_a']} vs {v['n_b']}; {', '.join(v['datasets'])})")
# Holm over the four contrasts on the mean of the 13 detectors at the matched 1 % rate
ps = [res['r1_'][f'{cn} | All 13']['p'] for cn, _, _ in CONTRASTS]
order = np.argsort(ps); holm = np.zeros(len(ps)); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, ps[i] * (len(ps) - rank))); holm[i] = run
res['holm_r1_all13'] = {cn: float(h) for (cn, _, _), h in zip(CONTRASTS, holm)}
print('Holm (all 13, matched 1 %):', res['holm_r1_all13'])
# LaTeX rows of the supplementary table: one row per group of detectors, one pair of columns per contrast (matched 1 % rate)
pm = lambda x, d=2: ('+' if x >= 0 else '$-$') + f'{abs(x):.{d}f}'
pv = lambda p: ('< 0.001' if p < 0.001 else f'{p:.3f}' if p < 0.01 else f'{p:.2f}')
LAB = {'TFM': 'TabPFN, TabICL', 'GNN, process graph': 'GNN, process graph', 'GNN, no graph': 'GNN, no graph', 'Gradient boosting': 'Gradient boosting',
       'DevNet, Deep SAD': 'DevNet, Deep SAD', 'Zero-label': 'Zero-label references$^{\\dagger}$', 'All 13': 'All 13 detectors'}
rows = []
for g in GROUPS:
    cells = []
    for cn, _, _ in CONTRASTS:
        v = res['r1_'][f'{cn} | {g}']
        cells += [f"{pm(v['diff'])} [{pm(v['lo'])}, {pm(v['hi'])}]", pv(v['p'])]
    if g == 'All 13':
        rows.append('\\midrule')
    rows.append(LAB[g] + ' & ' + ' & '.join(cells) + ' \\\\')
for pre, lab in [('r5_', 'All 13 detectors, matched 5\\% rate'), ('d_', 'All 13 detectors, detectability')]:
    cells = []
    for cn, _, _ in CONTRASTS:
        v = res[pre][f'{cn} | All 13']
        d = 2 if pre == 'r5_' else 3
        cells += [f"{pm(v['diff'], d)} [{pm(v['lo'], d)}, {pm(v['hi'], d)}]", pv(v['p'])]
    rows.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
(TEX / 'tab_S_difficulty.tex').write_text('\n'.join(rows) + '\n')
print('\n'.join(rows))
# recall at the matched 1 % rate by dataset, category and group
rows = []
for d in DATASETS:
    k = T.dataset == d
    for cn, m in [('relation disrupted', T.relational), ('relation not disrupted', ~T.relational), ('no sensor moved', T.footprint == 'none'),
                  ('one sensor moved', T.footprint == 'single'), ('several sensors moved', T.footprint == 'multi'),
                  ('no sensor moved, relation not disrupted', (T.footprint == 'none') & ~T.relational),
                  ('no sensor moved, relation disrupted', (T.footprint == 'none') & T.relational)]:
        mm = k & m
        if mm.sum() == 0 or ('relation' in cn and d not in MEAS):
            continue
        row = dict(dataset=d, category=cn, n=int(mm.sum()))
        for g, ms in GROUPS.items():
            row[g] = float(T.loc[mm, ['r1_' + x for x in ms]].mean(axis=1).mean())
        rows.append(row)
R = pd.DataFrame(rows); R.to_csv(OUT / 'recall_by_dataset_category.csv', index=False)
pd.set_option('display.width', 250)
print(R.round(2).to_string())
json.dump(res, open(OUT / 'difficulty.json', 'w'), indent=1)

# LaTeX rows: recall at the matched 1 % rate by dataset, category of event and group of detectors
CAT_LAB = {'no sensor moved': 'No sensor moved', 'one sensor moved': 'One sensor moved', 'several sensors moved': 'Several sensors moved',
           'relation disrupted': 'Relation disrupted', 'relation not disrupted': 'Relation not disrupted',
           'no sensor moved, relation disrupted': 'No sensor moved, relation disrupted',
           'no sensor moved, relation not disrupted': 'No sensor moved, relation not disrupted'}
ORDER = list(CAT_LAB)
rows = []
for d in DATASETS:
    x = R[R.dataset == d].set_index('category')
    first = True
    for c in ORDER:
        if c not in x.index:
            continue
        r = x.loc[c]
        cells = [f'{r[g]:.2f}' for g in GROUPS]
        rows.append(f"{DNAME[d] if first else ''} & {CAT_LAB[c]} & {int(r['n'])} & " + ' & '.join(cells) + ' \\\\')
        first = False
    if d != DATASETS[-1]:
        rows.append('\\midrule')
(TEX / 'tab_S_dataset_category.tex').write_text('\n'.join(rows) + '\n')
print('\n'.join(rows))
