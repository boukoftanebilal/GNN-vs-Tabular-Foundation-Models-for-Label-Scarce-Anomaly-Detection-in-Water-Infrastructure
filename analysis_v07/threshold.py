"""Threshold sensitivity of every full-budget run (supervised models, five label draws) and zero-label reference (seeds).

Every candidate threshold is expressed as a false-alarm budget: the share alpha of the unambiguous normal evaluation
windows that it flags. The sweep covers every budget from one flagged normal window to all of them, so all detectors are
compared on one axis whatever the scale of their scores. The two rules of the protocol (validation F1; 99th percentile of
held-out normal scores) are evaluated at their own thresholds and located on the same axis by their realised alpha."""
import json
import numpy as np, pandas as pd
from common import *

BUDGETS = [0.005, 0.01, 0.02, 0.05, 0.10]
GRID = np.logspace(-3, 0, 61)                       # 0.1 % ... 100 % (plotting grid)


def sweep(D, s):
    """Evaluate at thresholds equal to every k-th largest normal score (k log-spaced) and above all normal scores."""
    neg = np.sort(s[D['neg']])[::-1]; n = len(neg)
    ks = np.unique(np.round(np.logspace(0, np.log10(n), 70)).astype(int))
    rows = []
    em, _ = evaluate(D, s, neg[0] + 1e-12 * max(1.0, abs(neg[0])) + 1e-300)       # flags no normal window
    rows.append((0.0, em['event_f1'], em['event_recall'], em['window_precision'], em['fa_per_hour']))
    for k in ks:
        t = neg[k - 1]
        em, _ = evaluate(D, s, t)
        rows.append((float((neg >= t).mean()), em['event_f1'], em['event_recall'], em['window_precision'], em['fa_per_hour']))
    c = np.array(rows)
    return c[np.argsort(c[:, 0])], n


def at_budget(c, a):
    """Operating point with the largest realised alpha not above a (the most permissive threshold within the budget)."""
    ok = c[c[:, 0] <= a + 1e-12]
    return ok[-1]


rows, curves = [], {}
for ds in DATASETS:
    D = load_D(ds)
    for r, s, v in runs(ds):
        m = r['model']
        c, n = sweep(D, s)
        neg = s[D['neg']]
        sel = r['thr']; bud = r.get('thr_normal_budget')
        if m in ZERO:                      # the zero-label rule is the 1 % budget on held-out normal windows
            bud = sel
        e_sel, _ = evaluate(D, s, sel); a_sel = float((neg >= sel).mean())
        row = dict(dataset=ds, model=m, family=FAMILY[m], seed=r['seed'], n_neg=n,
                   f1_sel=e_sel['event_f1'], rec_sel=e_sel['event_recall'], prec_sel=e_sel['window_precision'],
                   fah_sel=e_sel['fa_per_hour'], a_sel=a_sel)
        if bud is not None and np.isfinite(bud):
            e_b, _ = evaluate(D, s, bud)
            row.update(f1_rule1=e_b['event_f1'], rec_rule1=e_b['event_recall'], prec_rule1=e_b['window_precision'],
                       fah_rule1=e_b['fa_per_hour'], a_rule1=float((neg >= bud).mean()))
        best = c[np.argmax(c[:, 1])]
        row.update(f1_best=max(best[1], row['f1_sel'], row.get('f1_rule1', 0.0)), a_best=best[0], rec_best=best[2], prec_best=best[3])
        for a in BUDGETS:
            p = at_budget(c, a)
            row[f'f1_{a}'] = p[1]; row[f'rec_{a}'] = p[2]; row[f'prec_{a}'] = p[3]; row[f'fah_{a}'] = p[4]
        f = [row[f'f1_{a}'] for a in BUDGETS]
        row['span'] = max(f) - min(f)
        rows.append(row)
        g = [at_budget(c, a)[1:4] if a >= c[1, 0] - 1e-12 else (np.nan,) * 3 for a in GRID]
        curves[f"{ds}|{m}|{r['seed']}"] = np.array(g).tolist()
    print(ds, 'done', flush=True)
df = pd.DataFrame(rows)
df['regret_sel'] = df.f1_best - df.f1_sel
df['regret_rule1'] = df.f1_best - df.f1_rule1
df.to_csv(OUT / 'threshold_runs.csv', index=False)
json.dump(dict(grid=GRID.tolist(), curves=curves), open(OUT / 'threshold_curves.json', 'w'))
g = df.groupby(['dataset', 'model', 'family']).mean(numeric_only=True).reset_index()
# stability across the label draws / seeds: spread of the realised budget and of event F1
st = df.groupby(['dataset', 'model']).agg(sd_f1_sel=('f1_sel', 'std'), sd_f1_rule1=('f1_rule1', 'std'),
                                         sd_la_sel=('a_sel', lambda x: np.log10(np.clip(x, 1e-4, 1)).std()),
                                         sd_la_rule1=('a_rule1', lambda x: np.log10(np.clip(x, 1e-4, 1)).std())).reset_index()
g = g.merge(st, on=['dataset', 'model'])
g.to_csv(OUT / 'threshold_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(g.groupby('dataset')[['f1_sel', 'f1_rule1', 'f1_0.01', 'f1_best', 'regret_sel', 'regret_rule1', 'span', 'a_sel', 'a_rule1', 'a_best']].mean().loc[DATASETS].round(3))
