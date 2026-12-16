"""LaTeX tables of v0.7 generated from the analysis outputs (no number is typed by hand)."""
import json
import numpy as np, pandas as pd
from common import *

thr = pd.read_csv(OUT / 'threshold_summary.csv'); S = json.load(open(OUT / 'threshold_stats.json'))
H = json.load(open(OUT / 'hypotheses.json')); sc = pd.read_csv(OUT / 'scorecard.csv', index_col=0)
T = pd.read_csv(OUT / 'events_table_full.csv'); coup = json.load(open(OUT / 'coupling.json'))
MEAS = measurable_datasets()
FAMS = [('TFM', 'Tabular foundation models'), ('GNN', 'GNN classifier (three graphs)'), ('Trees', 'Gradient boosting'),
        ('Few-label deep', 'DevNet, Deep SAD'), ('Zero-label', 'Zero-label references$^{\\dagger}$')]
f2 = lambda x: '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.2f}'
pm = lambda x, d=2: ('+' if x >= 0 else '$-$') + f'{abs(x):.{d}f}'
ci = lambda v, d=2, flip=False: (f"{pm(-v['diff'] if flip else v['diff'], d)} [{pm(-v['hi'] if flip else v['lo'], d)}, {pm(-v['lo'] if flip else v['hi'], d)}]")
pv = lambda p: ('< 0.001' if p < 0.001 else f'{p:.3f}' if p < 0.01 else f'{p:.2f}')
HEAD = ' & '.join(f'\\multicolumn{{3}}{{c}}{{\\textbf{{{DNAME[d]}}}}}' for d in DATASETS)

# ------------------------------------------------------------------ Table: threshold (main text)
rows = []
for fam, lab in FAMS:
    cells = []
    for d in DATASETS:
        x = thr[(thr.dataset == d) & (thr.family == fam)]
        cells += ['--' if fam == 'Zero-label' else f2(x.f1_sel.mean()), f2(x.f1_rule1.mean()), f2(x.f1_best.mean())]
    rows.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
cells = []
for d in DATASETS:
    x = thr[thr.dataset == d]; xs = x[x.model.isin(SUPERVISED)]
    cells += [f2(xs.f1_sel.mean()), f2(x.f1_rule1.mean()), f2(x.f1_best.mean())]
rows.append('\\midrule\nAll detectors & ' + ' & '.join(cells) + ' \\\\')
mc = lambda v: f'\\multicolumn{{3}}{{c}}{{{v}}}'
r = S['realised']
rows.append('\\midrule\nRealised budget of the 1\\% rule (\\%) & ' + ' & '.join(mc(f"{100 * r[d]['rule1_median']:.1f}") for d in DATASETS) + ' \\\\')
rows.append('Budget of the best threshold (\\%) & ' + ' & '.join(mc(f"{100 * r[d]['best_median']:.1f}") for d in DATASETS) + ' \\\\')
rows.append('Span of event F1, budgets of 0.5--10\\% & ' + ' & '.join(mc(f2(S['dataset_table'][d]['span'])) for d in DATASETS) + ' \\\\')
(TEX / 'tab_threshold.tex').write_text('\n'.join(rows) + '\n')

# ------------------------------------------------------------------ Table: hypotheses (main text and supplement)
HY = [('H1', 'Number of sensors: the GNN gains on the TFMs as an anomaly moves more sensors', 'GNN $-$ TFMs', 'several sensors vs. one',
       'H1 GNN - TFM: several sensors vs one', False),
      ('H2', 'Relations: message passing helps more when a relation between coupled sensors is disrupted', 'process graph $-$ no graph', 'relation disrupted vs. not',
       'H3 message passing: relation disrupted vs not', False),
      ('H3', 'Aggregation: message passing helps more when several sensors move', 'process graph $-$ no graph', 'several sensors vs. one',
       'H3b message passing: several sensors vs one', False),
      ('H4', 'Novelty: labels help more on channels that a labelled event also affected', 'supervised $-$ zero-label', 'seen vs. unseen channel',
       'H4 supervised - zero-label: seen vs unseen channel', False),
      ('H5', 'Visibility: labels help more when the anomaly moves no sensor beyond its normal variability', 'supervised $-$ zero-label', 'no sensor moved vs. at least one',
       'H5 supervised - zero-label: footprint vs none', True)]
ps = [H['r1_'][k]['p'] for *_, k, _ in HY]
order = np.argsort(ps); holm = np.zeros(len(ps)); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, ps[i] * (len(ps) - rank))); holm[i] = run
rows, rows_s = [], []
facts = {}
for i, (h, text, diff, cats, key, flip) in enumerate(HY):
    a, b = H['r1_'][key], H['d_'][key]; c = H['r5_'][key]
    n = f"{a['n_b']} / {a['n_a']}" if flip else f"{a['n_a']} / {a['n_b']}"
    verdict = 'supported' if holm[i] < 0.05 else 'not supported'
    rows.append(f"{h} & {text} & {diff}; {cats} & {n} & {ci(a, 2, flip)} & {pv(a['p'])} & {ci(b, 3, flip)} & {pv(b['p'])} & {verdict} \\\\")
    rows_s.append(f"{h} & {diff}; {cats} & {n} & {', '.join(a['datasets'])} & {ci(a, 3, flip)} & {pv(a['p'])} & {pv(holm[i])} & {ci(c, 3, flip)} & {pv(c['p'])} & {ci(b, 3, flip)} & {pv(b['p'])} \\\\")
    facts[h] = dict(r1=ci(a, 2, flip), p=a['p'], holm=float(holm[i]), d=ci(b, 3, flip), pd=b['p'], r5=ci(c, 2, flip), p5=c['p'], n=n, datasets=a['datasets'])
(TEX / 'tab_hyp.tex').write_text('\n'.join(rows) + '\n'); (TEX / 'tab_hyp_supp.tex').write_text('\n'.join(rows_s) + '\n')

# ------------------------------------------------------------------ Table: summary scorecard (main text)
cols = ['auroc_full', 'auroc_k1', 'recall_1pct', 'f1_val', 'f1_rule1', 'f1_best']
best = {c: sc[c + '_rank'].min() for c in cols}
rows = []
for m in MODELS:
    cells = []
    for c in cols:
        v, rk = sc.loc[m, c], sc.loc[m, c + '_rank']
        if np.isnan(v):
            cells.append('--'); continue
        s = f'{v:.2f} ({rk:.1f})'
        cells.append(f'\\textbf{{{s}}}' if abs(rk - best[c]) < 1e-9 else s)
    ms = sc.loc[m, 'ms_median']
    cells.append('--' if np.isnan(ms) else ('< 0.01' if ms < 0.005 else f'{ms:.2f}' if ms < 1 else f'{ms:.1f}'))
    name = MNAME[m] + ('$^{\\dagger}$' if m in ZERO else '')
    if m == 'iforest':
        rows.append('\\midrule')
    rows.append(name + ' & ' + ' & '.join(cells) + ' \\\\')
(TEX / 'tab_summary.tex').write_text('\n'.join(rows) + '\n')

# ------------------------------------------------------------------ Supplement: threshold per detector and dataset
rows = []
for d in DATASETS:
    first = True
    for m in MODELS:
        x = thr[(thr.dataset == d) & (thr.model == m)].iloc[0]
        sup = m in SUPERVISED
        cells = [f2(x.f1_sel) if sup else '--', f2(x.f1_rule1), f2(x['f1_0.01']), f2(x.f1_best), f2(x.regret_sel) if sup else '--', f2(x.regret_rule1),
                 f2(x.span), f'{100 * x.a_sel:.1f}' if sup else '--', f'{100 * x.a_rule1:.1f}', f'{100 * x.a_best:.1f}',
                 f2(x.sd_f1_sel) if sup else '--', f2(x.sd_f1_rule1)]
        lead = f'\\multirow{{13}}{{*}}{{{DNAME[d]}}}' if first else ''
        if m == 'iforest':
            rows.append('\\cmidrule{2-14}')
        rows.append(f"{lead} & {MNAME[m]}{'$^{\\dagger}$' if m in ZERO else ''} & " + ' & '.join(cells) + ' \\\\'); first = False
    rows.append('\\midrule' if d != DATASETS[-1] else '')
(TEX / 'tab_S_threshold.tex').write_text('\n'.join(r for r in rows if r) + '\n')

# ------------------------------------------------------------------ Supplement: recall at matched rates per detector and dataset
rows = []
for m in MODELS:
    cells = []
    for pre in ['r1_', 'r5_', 'd_']:
        for d in DATASETS + ['all']:
            k = (T.dataset == d) if d != 'all' else (T.dataset != '')
            cells.append(f'{T.loc[k, pre + m].mean():.2f}')
    if m == 'iforest':
        rows.append('\\midrule')
    rows.append(f"{MNAME[m]}{'$^{\\dagger}$' if m in ZERO else ''} & " + ' & '.join(cells) + ' \\\\')
(TEX / 'tab_S_recall.tex').write_text('\n'.join(rows) + '\n')

# ------------------------------------------------------------------ Supplement: events by characteristic and coupling
rows = []
for d in DATASETS + ['all']:
    k = (T.dataset == d) if d != 'all' else (T.dataset != '')
    x = T[k]
    c = coup.get(d)
    cp = (f"{c['n_coupled']} of {c['n_points']}" if c else f"{sum(v['n_coupled'] for v in coup.values())} of {sum(v['n_points'] for v in coup.values())}")
    r2 = f"{c['median_r2']:.2f}" if c else '--'
    xm = x[x.dataset.isin(MEAS)]                      # relation disruption is defined only where some point is coupled
    relc = (['--'] * 3 if len(xm) == 0 else
            [f"{int(xm.relational.sum())} of {len(xm)}", str(int((xm.relational & (xm.footprint == 'none')).sum())),
             f"{int((~xm.relational & (xm.footprint == 'multi')).sum())} of {int((xm.footprint == 'multi').sum())}"])
    rows.append(f"{DNAME.get(d, 'All five datasets')} & {cp} & {r2} & {len(x)} & {(x.footprint == 'none').sum()} & {(x.footprint == 'single').sum()} & {(x.footprint == 'multi').sum()} & {x.n_points.mean():.1f} ({int(x.n_points.max())}) & "
                + ' & '.join(relc) + f" & {int(x.seen.sum())} \\\\")
    if d == DATASETS[-1]:
        rows.append('\\midrule')
(TEX / 'tab_S_events.tex').write_text('\n'.join(rows) + '\n')

# ------------------------------------------------------------------ Supplement: recall at a matched 1 % rate by category and family (with intervals)
rng = np.random.default_rng(0)
groups = [('TabPFN, TabICL', ['tabpfn_v1', 'tabicl']), ('GNN, process graph', ['gnn_process']), ('GNN, no graph', ['gnn_none']), ('Gradient boosting', ['hgb']),
          ('DevNet, Deep SAD', ['devnet', 'deepsad']), ('Zero-label references$^{\\dagger}$', ZERO), ('All 13 detectors', MODELS)]
cats = [('No sensor moved', T.footprint == 'none'), ('One sensor moved', T.footprint == 'single'), ('Several sensors moved', T.footprint == 'multi'),
        ('Relation disrupted', T.relational), ('Relation not disrupted', ~T.relational & T.dataset.isin(MEAS)), ('Seen channel', T.seen), ('Unseen channel', ~T.seen), ('All events', T.dataset != '')]
rows = []; catfacts = {}
for cn, mask in cats:
    cells = [str(int(mask.sum()))]
    for gn, ms in groups:
        v = T.loc[mask, ['r1_' + m for m in ms]].mean(axis=1).to_numpy()
        b = [rng.choice(v, len(v)).mean() for _ in range(4000)]; lo, hi = np.percentile(b, [2.5, 97.5])
        cells.append(f'{v.mean():.2f} [{lo:.2f}, {hi:.2f}]'); catfacts[f'{cn}|{gn}'] = round(float(v.mean()), 4)
    rows.append(cn + ' & ' + ' & '.join(cells) + ' \\\\')
    if cn in ('Several sensors moved', 'Relation not disrupted', 'Unseen channel'):
        rows.append('\\midrule')
(TEX / 'tab_S_category.tex').write_text('\n'.join(rows) + '\n')
json.dump(dict(hyp=facts, cat=catfacts, holm=holm.tolist()), open(OUT / 'table_facts.json', 'w'), indent=1)
for f in sorted(TEX.glob('*.tex')):
    print('=====', f.name); print(f.read_text())
