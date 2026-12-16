"""Statistics on the threshold sweep: dataset and family dependence, comparison of the two rules, stability over draws."""
import json
import numpy as np, pandas as pd
from scipy import stats
from common import *

g = pd.read_csv(OUT / 'threshold_summary.csv')
res = {}
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)


def shares(metric):
    P = g.pivot(index='model', columns='dataset', values=metric)[DATASETS]
    X = P.to_numpy(); gm = X.mean(); SSt = ((X - gm) ** 2).sum()
    SSd = X.shape[0] * ((X.mean(0) - gm) ** 2).sum(); SSm = X.shape[1] * ((X.mean(1) - gm) ** 2).sum()
    fam = pd.Series({m: FAMILY[m] for m in P.index})
    mm = pd.Series(X.mean(1), index=P.index)
    SSf = sum(len(v) * X.shape[1] * (v.mean() - gm) ** 2 for _, v in mm.groupby(fam))
    fr = stats.friedmanchisquare(*[P.loc[m].values for m in P.index])
    F = g.groupby(['family', 'dataset'])[metric].mean().unstack()[DATASETS]
    frf = stats.friedmanchisquare(*[F.loc[f].values for f in F.index])
    return dict(dataset=SSd / SSt, detector=SSm / SSt, family=SSf / SSt, interaction=(SSt - SSd - SSm) / SSt,
                friedman_detectors_p=float(fr.pvalue), friedman_families_p=float(frf.pvalue),
                family_means=F.mean(axis=1).round(4).to_dict(), family_by_dataset=F.round(4).to_dict('index'),
                dataset_means=P.mean(axis=0).round(4).to_dict())


for metric in ['regret_sel', 'regret_rule1', 'span']:
    res[metric] = shares(metric)
    r = res[metric]
    print(f"{metric}: variance dataset {r['dataset']:.2f}, detector {r['detector']:.2f} (family {r['family']:.2f}), dataset x detector "
          f"{r['interaction']:.2f}; Friedman detectors p={r['friedman_detectors_p']:.2f}, families p={r['friedman_families_p']:.2f}")
    print('   family means', r['family_means']); print('   dataset means', r['dataset_means'])

# the two rules on the supervised models
s = g[g.model.isin(SUPERVISED)].copy(); s['d'] = s.f1_rule1 - s.f1_sel
res['rules'] = dict(n=len(s), better=int((s.d > 0).sum()), mean=float(s.d.mean()), median=float(s.d.median()),
                    by_dataset={d: dict(mean=float(x.d.mean()), better=int((x.d > 0).sum()), n=len(x)) for d, x in s.groupby('dataset')},
                    by_family={d: dict(mean=float(x.d.mean()), better=int((x.d > 0).sum()), n=len(x)) for d, x in s.groupby('family')})
print('1 % rule minus validation-F1 rule:', json.dumps(res['rules']))
# realised budgets
res['realised'] = {}
for d in DATASETS:
    x = g[g.dataset == d]; xs = x[x.model.isin(SUPERVISED)]
    res['realised'][d] = dict(rule1_median=float(x.a_rule1.median()), rule1_min=float(x.a_rule1.min()), rule1_max=float(x.a_rule1.max()),
                              sel_median=float(xs.a_sel.median()), sel_min=float(xs.a_sel.min()), sel_max=float(xs.a_sel.max()),
                              best_median=float(x.a_best.median()))
print(pd.DataFrame(res['realised']).T.round(4))
# stability over draws (supervised): s.d. of event F1 and of log10(realised budget), per rule
st = s.groupby('dataset')[['sd_f1_sel', 'sd_f1_rule1', 'sd_la_sel', 'sd_la_rule1']].mean().loc[DATASETS]
print(st.round(3)); print(s[['sd_f1_sel', 'sd_f1_rule1', 'sd_la_sel', 'sd_la_rule1']].mean().round(3))
print(s.groupby('family')[['sd_f1_sel', 'sd_f1_rule1', 'sd_la_sel', 'sd_la_rule1']].mean().round(3))
res['stability'] = dict(by_dataset=st.round(4).to_dict('index'), overall=s[['sd_f1_sel', 'sd_f1_rule1', 'sd_la_sel', 'sd_la_rule1']].mean().round(4).to_dict(),
                        by_family=s.groupby('family')[['sd_f1_sel', 'sd_f1_rule1', 'sd_la_sel', 'sd_la_rule1']].mean().round(4).to_dict('index'),
                        f1_more_stable_rule1=int((s.sd_f1_rule1 < s.sd_f1_sel).sum()), n=len(s))
# trade-off between recall and precision along the budget, mean over the 13 detectors
tr = g.groupby('dataset')[[f'{k}_{a}' for k in ('f1', 'rec', 'prec') for a in (0.005, 0.01, 0.02, 0.05, 0.1)]].mean().loc[DATASETS]
print(tr.round(2).T)
res['tradeoff'] = tr.round(4).to_dict('index')
# per dataset x family table for the article
tab = g.groupby(['dataset', 'family'])[['f1_sel', 'f1_rule1', 'f1_0.01', 'f1_best', 'regret_sel', 'regret_rule1', 'span', 'a_sel', 'a_rule1', 'a_best']].mean().reset_index()
tab.to_csv(OUT / 'threshold_family_table.csv', index=False)
alld = g.groupby('dataset')[['f1_sel', 'f1_rule1', 'f1_0.01', 'f1_best', 'regret_sel', 'regret_rule1', 'span', 'a_sel', 'a_rule1', 'a_best']].mean().loc[DATASETS]
res['dataset_table'] = alld.round(4).to_dict('index')
json.dump(res, open(OUT / 'threshold_stats.json', 'w'), indent=1)
print(tab.pivot(index='family', columns='dataset', values='f1_best')[DATASETS].round(2))
print(tab.pivot(index='family', columns='dataset', values='regret_sel')[DATASETS].round(2))
print(tab.pivot(index='family', columns='dataset', values='regret_rule1')[DATASETS].round(2))
print(g.pivot(index='model', columns='dataset', values='regret_sel')[DATASETS].round(2))
print(g.pivot(index='model', columns='dataset', values='regret_rule1')[DATASETS].round(2))
print(g.pivot(index='model', columns='dataset', values='f1_best')[DATASETS].round(2))

# ---- clean definitions used in the article: loss of the validation-F1 rule (8 supervised detectors) and of the 1 % rule (13)
def decomp(P, fam):
    X = P.to_numpy(); gm = X.mean(); SSt = ((X - gm) ** 2).sum()
    SSd = X.shape[0] * ((X.mean(0) - gm) ** 2).sum(); SSm = X.shape[1] * ((X.mean(1) - gm) ** 2).sum()
    mm = pd.Series(X.mean(1), index=P.index)
    SSf = sum(len(v) * X.shape[1] * (v.mean() - gm) ** 2 for _, v in mm.groupby(fam.reindex(P.index)))
    F = P.groupby(fam.reindex(P.index)).mean()
    return dict(dataset=SSd / SSt, detector=SSm / SSt, family=SSf / SSt, interaction=(SSt - SSd - SSm) / SSt,
                friedman_detectors_p=float(stats.friedmanchisquare(*[P.loc[m].values for m in P.index]).pvalue),
                friedman_families_p=float(stats.friedmanchisquare(*[F.loc[f].values for f in F.index]).pvalue),
                dataset_means=P.mean(axis=0).round(4).to_dict(), family_means=F.mean(axis=1).round(4).to_dict())


fam = pd.Series(FAMILY)
g['loss_val'] = g.f1_best - g.f1_sel; g['loss_1'] = g.f1_best - g.f1_rule1
PA = g.pivot(index='model', columns='dataset', values='loss_1')[DATASETS]
PB = g[g.model.isin(SUPERVISED)].pivot(index='model', columns='dataset', values='loss_val')[DATASETS]
PS = g.pivot(index='model', columns='dataset', values='span')[DATASETS]
clean = dict(loss_1pct_rule_13=decomp(PA, fam), loss_val_rule_8=decomp(PB, fam), span_13=decomp(PS, fam))
for k, v in clean.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
res['clean'] = clean
json.dump(res, open(OUT / 'threshold_stats.json', 'w'), indent=1)
print('max loss per rule:', PA.max().max().round(3), PB.max().max().round(3), '; min', PA.min().min().round(3), PB.min().min().round(3))
