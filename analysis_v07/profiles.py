"""Agreement between detectors on which events are easy (event profiles), variance decomposition, difficulty by category."""
import json
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from common import *

T = pd.read_csv(OUT / 'events_table_full.csv')
ds = T.dataset.to_numpy()
rng = np.random.default_rng(0)
res = {}


def ranks(pre):
    X = T[[pre + m for m in MODELS]].copy()
    for d in np.unique(ds):
        k = ds == d
        X.loc[k] = X.loc[k].rank(axis=0) - X.loc[k].rank(axis=0).mean()
    return X.to_numpy()


def corr(X):
    return np.corrcoef(X.T)


ROW = ['tabpfn_v1', 'tabicl', 'hgb', 'devnet', 'deepsad']                 # supervised models on the window table
NODE = ['gnn_process', 'gnn_corr', 'gnn_none']                             # graph classifier, per-sensor logits pooled by a max
ix = lambda names: [MODELS.index(m) for m in names]


def groups(C):
    a, b = ix(ROW), ix(NODE)
    return (np.mean([C[i, j] for i in a for j in a if i < j]), np.mean([C[i, j] for i in b for j in b if i < j]),
            np.mean([C[i, j] for i in a for j in b]))


for pre in ['d_', 'r1_']:
    X = ranks(pre); C = corr(X)
    obs = groups(C)
    boots = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(np.where(ds == d)[0], (ds == d).sum()) for d in np.unique(ds)])
        Xb = T.iloc[idx][[pre + m for m in MODELS]].copy(); db = ds[idx]
        for d in np.unique(db):
            k = db == d
            Xb.loc[k] = Xb.loc[k].rank(axis=0) - Xb.loc[k].rank(axis=0).mean()
        boots.append(groups(corr(Xb.to_numpy())))
    boots = np.array(boots)
    ci = np.percentile(boots, [2.5, 97.5], axis=0)
    gap = np.percentile(np.minimum(boots[:, 0], boots[:, 1]) - boots[:, 2], [2.5, 97.5])
    res[pre + 'groups'] = dict(row_row=float(obs[0]), node_node=float(obs[1]), row_node=float(obs[2]),
                               ci=dict(row_row=ci[:, 0].tolist(), node_node=ci[:, 1].tolist(), row_node=ci[:, 2].tolist()),
                               gap_ci=gap.tolist())
    res[pre + 'corr'] = pd.DataFrame(C, index=MODELS, columns=MODELS).round(3).to_dict()
    print(pre, 'row-row %.2f [%.2f, %.2f]  node-node %.2f [%.2f, %.2f]  row-node %.2f [%.2f, %.2f]; gap CI %s' % (
        obs[0], ci[0, 0], ci[1, 0], obs[1], ci[0, 1], ci[1, 1], obs[2], ci[0, 2], ci[1, 2], np.round(gap, 2)))
    print(pd.DataFrame(C, index=MODELS, columns=MODELS).round(2).loc[['pca_spe', 'gdn', 'iforest', 'chronos', 'usad'], ROW + NODE])
C = corr(ranks('d_'))
order = leaves_list(linkage(ranks('d_').T, 'average', metric='correlation'))
res['order'] = [MODELS[i] for i in order]
print('cluster order:', res['order'])
pd.DataFrame(C, index=MODELS, columns=MODELS).to_csv(OUT / 'profile_corr.csv')

# ---- variance decomposition of detectability (events x detectors, balanced)
X = T[['d_' + m for m in MODELS]].to_numpy()
gm = X.mean(); ev = X.mean(1, keepdims=True); mo = X.mean(0, keepdims=True)
SSt = ((X - gm) ** 2).sum(); SSe = X.shape[1] * ((ev - gm) ** 2).sum(); SSm = X.shape[0] * ((mo - gm) ** 2).sum()
I = X - ev - mo + gm; Id = np.zeros_like(I)
for d in np.unique(ds):
    k = ds == d; Id[k] = I[k].mean(0, keepdims=True)
SSmd = (Id ** 2).sum(); W = I - Id
# family part of the detector x dataset term and of the within-dataset detector x event term
fams = sorted(set(FAMILY.values())); F = np.array([FAMILY[m] for m in MODELS])
def fam_part(M):
    P = np.zeros_like(M)
    for f in fams:
        c = F == f; P[:, c] = M[:, c].mean(1, keepdims=True)
    return (P ** 2).sum()
res['variance'] = dict(event=SSe / SSt, detector=SSm / SSt, detector_x_dataset=SSmd / SSt, within=(W ** 2).sum() / SSt,
                       family_share_of_detector_x_dataset=fam_part(Id) / SSmd, family_share_of_within=fam_part(W) / (W ** 2).sum())
# noise floor: draw-to-draw variance of the mean over draws
Dr = pd.read_csv(OUT / 'events_draws.csv')
v = Dr.groupby(['dataset', 'event', 'model']).d.agg(['var', 'size']).reset_index()
noise = float((v['var'].fillna(0) / v['size']).sum())
res['variance']['noise_of_draw_means'] = noise / SSt
def cat_share(labels):
    Ic = np.zeros_like(W)
    for d in np.unique(ds):
        for c in np.unique(labels[ds == d]):
            k = (ds == d) & (labels == c); Ic[k] = W[k].mean(0, keepdims=True)
    return (Ic ** 2).sum() / (W ** 2).sum()
T['k3'] = T.footprint
cats = {'number of sensors moved': T.footprint.to_numpy(), 'relation disrupted': T.relational.astype(str).to_numpy(),
        'channel seen in the labels': T.seen.astype(str).to_numpy(), 'class of the dataset': T.cls.to_numpy()}
res['variance']['characteristics'] = {}
for name, lab in cats.items():
    obs = cat_share(lab); null = []
    for _ in range(2000):
        p = lab.copy()
        for d in np.unique(ds):
            k = np.where(ds == d)[0]; p[k] = lab[rng.permutation(k)]
        null.append(cat_share(p))
    res['variance']['characteristics'][name] = dict(share=float(obs), null_mean=float(np.mean(null)),
                                                    p=float((np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)))
print(json.dumps(res['variance'], indent=1))

# ---- difficulty by category at a matched 1 % false-alarm rate (mean of the 13 detectors, and per family)
T['all13'] = T[['r1_' + m for m in MODELS]].mean(axis=1)
fam_cols = {'TFM': ['tabpfn_v1', 'tabicl'], 'GNN (process graph)': ['gnn_process'], 'GNN (no graph)': ['gnn_none'], 'Gradient boosting': ['hgb'],
            'Few-label deep': ['devnet', 'deepsad'], 'Zero-label': ZERO}
tab = []
for cat, mask in [('No sensor moved', T.footprint == 'none'), ('One sensor moved', T.footprint == 'single'), ('Several sensors moved', T.footprint == 'multi'),
                  ('Relation disrupted', T.relational), ('Relation not disrupted', ~T.relational),
                  ('Seen channel', T.seen), ('Unseen channel', ~T.seen), ('All events', T.footprint != '')]:
    row = dict(category=cat, n=int(mask.sum()), all13=float(T.all13[mask].mean()))
    for f, ms in fam_cols.items():
        row[f] = float(T.loc[mask, ['r1_' + m for m in ms]].mean(axis=1).mean())
        row[f + '_r5'] = float(T.loc[mask, ['r5_' + m for m in ms]].mean(axis=1).mean())
    tab.append(row)
tab = pd.DataFrame(tab); tab.to_csv(OUT / 'recall_by_category.csv', index=False)
pd.set_option('display.width', 250)
print(tab[['category', 'n', 'all13'] + list(fam_cols)].round(2).to_string())
# per dataset x family at matched 1 % (for the dataset profile)
pd_rows = []
for d in DATASETS:
    k = T.dataset == d
    row = dict(dataset=d, n=int(k.sum()), none=int((T.footprint[k] == 'none').sum()), one=int((T.footprint[k] == 'single').sum()),
               several=int((T.footprint[k] == 'multi').sum()), relational=int(T.relational[k].sum()), seen=int(T.seen[k].sum()))
    for f, ms in fam_cols.items():
        row[f] = float(T.loc[k, ['r1_' + m for m in ms]].mean(axis=1).mean())
    for m in MODELS:
        row['r1_' + m] = float(T.loc[k, 'r1_' + m].mean())
    pd_rows.append(row)
P = pd.DataFrame(pd_rows); P.to_csv(OUT / 'recall_by_dataset.csv', index=False)
print(P[['dataset', 'n', 'none', 'one', 'several', 'relational', 'seen'] + list(fam_cols)].round(2).to_string())
print(P[['dataset'] + ['r1_' + m for m in MODELS]].round(2).to_string())
json.dump(res, open(OUT / 'profiles.json', 'w'), indent=1)
