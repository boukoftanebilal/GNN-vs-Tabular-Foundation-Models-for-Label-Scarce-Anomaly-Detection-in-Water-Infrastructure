"""Summary of all detectors across the experiments: mean over the five datasets and mean rank among the 13 detectors."""
import json
import numpy as np, pandas as pd
from common import *

main = pd.read_csv(AGG / 'main_table.csv'); bud = pd.read_csv(AGG / 'budget_table.csv'); tim = pd.read_csv(AGG / 'timing.csv')
thr = pd.read_csv(OUT / 'threshold_summary.csv'); rec = pd.read_csv(OUT / 'recall_by_dataset.csv')
cols = {}
full = main[main.model.isin(MODELS)].copy()
full = full[[(r.k == (0 if r.model in ZERO else FULL[r.dataset])) for r in full.itertuples()]]
cols['auroc_full'] = full.pivot(index='model', columns='dataset', values='w_auroc')[DATASETS]
k1 = bud[(bud.k == 1) & bud.model.isin(SUPERVISED)].pivot(index='model', columns='dataset', values='w_auroc')[DATASETS]
cols['auroc_k1'] = pd.concat([k1, cols['auroc_full'].loc[ZERO]])
cols['recall_1pct'] = rec.set_index('dataset')[['r1_' + m for m in MODELS]].T.rename(index=lambda s: s[3:])[DATASETS]
t = thr.set_index(['model', 'dataset'])
cols['f1_val'] = t.f1_sel.unstack()[DATASETS].loc[SUPERVISED]
cols['f1_rule1'] = t.f1_rule1.unstack()[DATASETS]
cols['f1_best'] = t.f1_best.unstack()[DATASETS]
cols['regret'] = (t.f1_best - t.f1_sel).unstack()[DATASETS]
ms = tim[tim.model.isin(MODELS)].pivot_table(index='model', columns='dataset', values='lat_batch_ms')[DATASETS]
out = pd.DataFrame(index=MODELS)
ranks = {}
for name, P in cols.items():
    P = P.reindex([m for m in MODELS if m in P.index])
    out[name] = P.mean(axis=1)
    asc = name == 'regret'
    R = P.rank(axis=0, ascending=asc, method='average')
    out[name + '_rank'] = R.mean(axis=1); ranks[name] = R
    out[name + '_first'] = (R == 1).sum(axis=1)
out['ms_median'] = ms.median(axis=1); out['ms_max'] = ms.max(axis=1)
out['family'] = [FAMILY[m] for m in out.index]
out.to_csv(OUT / 'scorecard.csv')
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 40)
print(out[[c for c in out.columns if not c.endswith('_first')]].round(2).to_string())
print(out[[c for c in out.columns if c.endswith('_first')]].to_string())
# within 0.02 of the best AUROC per dataset
A = cols['auroc_full']; print(((A.max(axis=0) - A) <= 0.02).sum(axis=1))
for name in ['auroc_full', 'recall_1pct', 'f1_best']:
    print(name); print(cols[name].round(2).to_string())
