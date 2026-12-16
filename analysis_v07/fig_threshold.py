"""Figure: event F1, event recall and window precision as a function of the false-alarm budget, per dataset."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.edgecolor': '#888',
                     'legend.frameon': False, 'axes.titlesize': 8.5})
FCOL = {'TFM': '#2a78d6', 'GNN': '#eda100', 'Trees': '#1baf7a', 'Few-label deep': '#c2549d', 'Zero-label': '#6b6b66'}
FLAB = {'TFM': 'Tabular foundation models', 'GNN': 'GNN classifier (three graphs)', 'Trees': 'Gradient boosting',
        'Few-label deep': 'DevNet, Deep SAD', 'Zero-label': 'Zero-label references'}
J = json.load(open(OUT / 'threshold_curves.json')); grid = np.array(J['grid']); C = J['curves']
runs_df = pd.read_csv(OUT / 'threshold_runs.csv')
fig, axes = plt.subplots(2, 5, figsize=(7.3, 3.75), sharex=True, sharey='row')
for j, ds in enumerate(DATASETS):
    ax = axes[0, j]; allc = []
    for m in MODELS:
        cur = np.array([np.array(C[k], float) for k in C if k.startswith(f'{ds}|{m}|')])   # draws x grid x (f1, rec, prec)
        mean = np.nanmean(cur, axis=0); allc.append(mean)
        ax.plot(grid * 100, mean[:, 0], lw=0.9, color=FCOL[FAMILY[m]], alpha=0.85, zorder=2)
        d = runs_df[(runs_df.dataset == ds) & (runs_df.model == m)]
        if m in SUPERVISED:
            ax.scatter(10 ** np.log10(np.clip(d.a_sel, 1e-3, 1)).mean() * 100, d.f1_sel.mean(), s=13, marker='o', color=FCOL[FAMILY[m]],
                       edgecolor='white', lw=0.4, zorder=4)
        ax.scatter(10 ** np.log10(np.clip(d.a_rule1, 1e-3, 1)).mean() * 100, d.f1_rule1.mean(), s=15, marker='^', color=FCOL[FAMILY[m]],
                   edgecolor='black', lw=0.4, zorder=5)
    ax.axvline(1, color='#333', lw=0.7, ls=':')
    ax.set_xscale('log'); ax.set_xlim(0.1, 100); ax.set_ylim(0, 1.02); ax.set_title(DNAME[ds])
    allc = np.array(allc)                                   # detectors x grid x 3
    ax = axes[1, j]
    for q, col, ls, lab in [(1, '#1f2933', '-', 'event recall'), (2, '#c8553d', '--', 'window precision')]:
        med = np.nanmean(allc[:, :, q], axis=0); lo = np.nanpercentile(allc[:, :, q], 25, axis=0); hi = np.nanpercentile(allc[:, :, q], 75, axis=0)
        ax.fill_between(grid * 100, lo, hi, color=col, alpha=0.13, lw=0)
        ax.plot(grid * 100, med, color=col, lw=1.2, ls=ls, label=lab)
    ax.axvline(1, color='#333', lw=0.7, ls=':'); ax.set_ylim(0, 1.02)
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(['0.1', '1', '10', '100'])
    tl = ax.get_xticklabels(); tl[0].set_ha('left'); tl[-1].set_ha('right')
    ax.tick_params(labelsize=6.5); axes[0, j].tick_params(labelsize=6.5)
axes[0, 0].set_ylabel('event F1'); axes[1, 0].set_ylabel('mean of the 13 detectors')
fig.text(0.5, 0.185, 'false-alarm budget: share of the normal evaluation windows that the threshold flags (%)', ha='center', fontsize=7.5)
h1 = [Line2D([], [], color=FCOL[f], lw=1.4, label=FLAB[f]) for f in FCOL]
h2 = [Line2D([], [], marker='o', color='#555', mec='white', ls='', ms=4.5, label='threshold that maximises F1 on the validation split'),
      Line2D([], [], marker='^', color='#555', mec='black', ls='', ms=4.5, label='threshold at a 1 % budget on held-out normal windows'),
      Line2D([], [], color='#1f2933', lw=1.2, label='event recall'), Line2D([], [], color='#c8553d', lw=1.2, ls='--', label='window precision')]
fig.legend(handles=h1, loc='lower center', bbox_to_anchor=(0.5, 0.075), ncol=5, fontsize=6.5, columnspacing=1.2, handlelength=1.6)
fig.legend(handles=h2, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.5, columnspacing=1.6, handlelength=1.8, labelspacing=0.3)
fig.subplots_adjust(left=0.075, right=0.995, top=0.94, bottom=0.26, wspace=0.09, hspace=0.16)
fig.savefig(FIGS / 'fig_threshold.png', dpi=300)
print('ok')
