"""Figure: event recall at a matched 1 % false-alarm rate (a) by the number of sensors an event moves and (b) by whether
it disrupts a relation between coupled sensors, per group of detectors; (c) agreement between detectors on which events
are easy to detect."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888', 'legend.frameon': False, 'axes.titlesize': 8.5})
FCOL = {'TFM': '#2a78d6', 'GNN': '#eda100', 'Trees': '#1baf7a', 'Few-label deep': '#c2549d', 'Zero-label': '#6b6b66'}
T = pd.read_csv(OUT / 'events_table_full.csv')
MEAS = measurable_datasets()
rng = np.random.default_rng(0)
groups = [('TabPFN,\nTabICL', ['tabpfn_v1', 'tabicl'], FCOL['TFM'], None), ('GNN,\nprocess graph', ['gnn_process'], FCOL['GNN'], None),
          ('GNN,\nno graph', ['gnn_none'], FCOL['GNN'], '////'), ('Gradient\nboosting', ['hgb'], FCOL['Trees'], None),
          ('DevNet,\nDeep SAD', ['devnet', 'deepsad'], FCOL['Few-label deep'], None), ('Zero-label\nreferences', ZERO, FCOL['Zero-label'], None)]
out = {}
W, H = 7.3, 4.35
fig = plt.figure(figsize=(W, H))


def bars(ax, cats, shades, w, labels):
    k = len(cats)
    for gi, (name, ms, col, hatch) in enumerate(groups):
        for ci, (cn, mask) in enumerate(cats):
            v = T.loc[mask, ['r1_' + m for m in ms]].mean(axis=1).to_numpy()
            b = [rng.choice(v, len(v)).mean() for _ in range(4000)]; lo, hi = np.percentile(b, [2.5, 97.5])
            x = gi + (ci - (k - 1) / 2) * w
            ax.bar(x, v.mean(), w * 0.92, color=col, alpha=shades[ci], edgecolor='white', lw=0.4, hatch=hatch)
            ax.plot([x, x], [lo, hi], color='#333', lw=0.7)
            out[f'{name}|{cn}'.replace('\n', ' ')] = (float(v.mean()), float(lo), float(hi), int(mask.sum()))
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups] if labels else [''] * len(groups), fontsize=6.5)
    ax.set_ylim(0, 1); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.tick_params(axis='y', labelsize=6.5)
    ax.set_ylabel('event recall at a matched\n1 % false-alarm rate', fontsize=7)
    ax.yaxis.grid(True, color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    hs = [Rectangle((0, 0), 1, 1, fc='#555', alpha=a) for a in shades]
    ax.legend(hs, [f'{c[0]} ({int(c[1].sum())} events)' for c in cats], loc='upper left', bbox_to_anchor=(0.0, 1.04), fontsize=6.3,
              ncol=len(cats), handlelength=1.1, borderpad=0.1, columnspacing=1.0, handletextpad=0.4)


# ---- (a) number of sensors moved, all 118 events
ax = fig.add_axes([0.085, 0.585, 0.475, 0.335])
bars(ax, [('no sensor moved', T.footprint == 'none'), ('one sensor', T.footprint == 'single'), ('several sensors', T.footprint == 'multi')],
     [0.38, 0.68, 1.0], 0.26, labels=False)
fig.text(0.012, 0.965, '(a) Detection by the number of sensors that an event moves', ha='left', va='center', fontsize=8, fontweight='bold')
# ---- (b) relation disrupted or not, on the datasets where a relation can be measured
ax = fig.add_axes([0.085, 0.125, 0.475, 0.335])
meas = T.dataset.isin(MEAS)
bars(ax, [('relation not disrupted', ~T.relational & meas), ('relation disrupted', T.relational & meas)], [0.45, 1.0], 0.36, labels=True)
fig.text(0.012, 0.505, '(b) Detection by relation disruption (98 events, four datasets)', ha='left', va='center', fontsize=8, fontweight='bold')
json.dump(out, open(OUT / 'fig_why_values.json', 'w'), indent=1)
# ---- (c) agreement heatmap
C = pd.read_csv(OUT / 'profile_corr.csv', index_col=0)
order = ['tabpfn_v1', 'tabicl', 'hgb', 'devnet', 'deepsad', 'pca_spe', 'gdn', 'usad', 'iforest', 'chronos', 'gnn_process', 'gnn_corr', 'gnn_none']
short = {'tabpfn_v1': 'TabPFN (v1)', 'tabicl': 'TabICL', 'hgb': 'Grad. boosting', 'devnet': 'DevNet', 'deepsad': 'Deep SAD', 'pca_spe': 'PCA-SPE',
         'gdn': 'GDN', 'usad': 'USAD', 'iforest': 'Isolation Forest', 'chronos': 'Chronos-Bolt', 'gnn_process': 'GNN, process', 'gnn_corr': 'GNN, correlation',
         'gnn_none': 'GNN, no graph'}
M = C.loc[order, order].to_numpy()
side = 0.292
ax2 = fig.add_axes([0.700, 0.335, side, side * W / H])
im = ax2.imshow(M, vmin=0, vmax=1, cmap='Blues')
ax2.set_xticks(range(13)); ax2.set_yticks(range(13))
ax2.set_yticklabels([short[m] for m in order], fontsize=6.0); ax2.set_xticklabels([short[m] for m in order], fontsize=6.0, rotation=90)
for sp in ax2.spines.values():
    sp.set_visible(False)
ax2.tick_params(length=0)
for i in range(13):
    for j in range(13):
        if i != j:
            ax2.text(j, i, ('%.1f' % M[i, j]).replace('0.', '.'), ha='center', va='center', fontsize=5.0, color='white' if M[i, j] > 0.6 else '#333')
for a, b in [(0, 4), (10, 12)]:
    ax2.add_patch(Rectangle((a - 0.5, a - 0.5), b - a + 1, b - a + 1, fill=False, ec='#c8553d', lw=1.1))
fig.text(0.992, 0.965, '(c) Agreement on which events are easy', ha='right', va='center', fontsize=8, fontweight='bold')
fig.text(0.846, 0.875, 'correlation of detectability ranks\nover the 118 events', ha='center', va='center', fontsize=6.3, color='#555')
fig.savefig(FIGS / 'fig_why.png', dpi=300)
print(json.dumps(out, indent=0))
