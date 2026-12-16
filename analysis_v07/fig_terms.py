"""Figure: from labels to alarms on two real stretches of the HAI evaluation record (TabICL, k = 14, first label draw,
threshold at the 1 % false-alarm budget on held-out normal windows)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *
from metrics import alarm_episodes

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666', 'axes.linewidth': 0.6})
INK = '#1f2933'; RED = '#c8553d'; LRED = '#f3d4c8'; BLUE = '#2a78d6'; GREY = '#9aa5b1'; GREEN = '#1b8a5a'
D = load_D('hai')
r, s = next((r, s) for r, s, v in runs('hai', ['tabicl']) if r['seed'] == 0)
thr = r['thr_normal_budget']
t0 = D['t0']; t1 = t0 + 60; y = D['y']; base = int(t0[0])
raw = pd.read_csv(RAW_HAI / 'hai-test2.csv', usecols=['timestamp', 'P1_PCV02D', 'P4_ST_PO'])
ts = pd.to_datetime(raw['timestamp']).to_numpy().astype('datetime64[s]').astype(np.int64)
lab = pd.read_csv(RAW_HAI / 'label-test2.csv')['label'].to_numpy()
events = D['eval_events']
flag = s >= thr
cred = np.zeros(len(s), bool); owner = np.full(len(s), -1)
for (eid, es, ee) in events:
    k = (t1 > es) & (t0 <= ee + 60); cred |= k; owner[k] = eid
PANELS = [dict(a=49.0, b=92.0, ch='P1_PCV02D', title='(a) A false alarm, then a detected event'),
          dict(a=332.0, b=348.0, ch='P4_ST_PO', title='(b) A missed event')]
fig = plt.figure(figsize=(7.3, 4.5))
gs = fig.add_gridspec(5, 3, width_ratios=[12.5] + [p['b'] - p['a'] for p in PANELS], height_ratios=[1.2, 0.5, 0.62, 1.25, 0.95],
                      left=0.004, right=0.992, top=0.945, bottom=0.165, hspace=0.2, wspace=0.13)
ROWS = [('Sensor', 'value of one point,\none sample per second'), ('Label and event', 'event = one maximal\nlabelled interval;\nδ = one window'),
        ('Windows', '60 s every 30 s, labelled\nfrom their samples'),
        ('Score', 'one anomaly score\nper window\n(log scale)'), ('Alarms', 'windows whose score\nreaches the\nthreshold θ')]
for i, (h, t) in enumerate(ROWS):
    ax = fig.add_subplot(gs[i, 0]); ax.axis('off')
    yh = {0: 0.95, 1: 1.12, 2: 1.0, 3: 0.95, 4: 0.92}[i]; dy = {0: 0.2, 1: 0.48, 2: 0.36, 3: 0.2, 4: 0.26}[i]
    ax.text(0.03, yh, h, fontsize=7.6, fontweight='bold', color=INK, va='top', transform=ax.transAxes)
    ax.text(0.03, yh - dy, t, fontsize=6.3, color='#52606d', va='top', transform=ax.transAxes, linespacing=1.2)
tm = lambda t: (np.asarray(t, float) - base) / 60.0
for j, P in enumerate(PANELS):
    lo, hi = base + P['a'] * 60, base + P['b'] * 60
    axs = [fig.add_subplot(gs[i, j + 1]) for i in range(5)]
    for ax in axs:
        ax.set_xlim(P['a'], P['b'])
    evs = [(e, es, ee) for (e, es, ee) in events if ee >= lo and es <= hi]
    e, es, ee = evs[0]
    # 1 sensor
    k = (ts >= lo) & (ts <= hi)
    ax = axs[0]; ax.plot(tm(ts[k]), raw[P['ch']].to_numpy()[k], lw=0.7, color=INK)
    ax.set_title(P['title'], fontsize=8, loc='left', pad=3, fontweight='bold')
    ax.text(0.5 if j == 0 else 0.03, 0.93, P['ch'], transform=ax.transAxes, ha='center' if j == 0 else 'left', va='top', fontsize=6.5, color='#52606d')
    ax.tick_params(labelsize=6, length=2, labelbottom=False, bottom=False)
    # 2 labels and event
    ax = axs[1]; ax.set_ylim(0, 2)
    ax.fill_between(tm(ts[k]), 1.15, 1.85, where=lab[k] == 1, color=LRED, lw=0, step='post')
    ax.add_patch(Rectangle((tm(es), 0.15), tm(ee + 1) - tm(es), 0.7, fc=RED, ec='none'))
    ax.add_patch(Rectangle((tm(ee + 1), 0.15), 1.0, 0.7, fc='none', ec=RED, lw=0.7, hatch='/////'))
    ax.text(tm(es) - 0.35, 1.5, 'samples labelled as anomalous', ha='right', va='center', fontsize=6.3, color=RED)
    ax.text(tm(es) - 0.35, 0.5, 'event', ha='right', va='center', fontsize=6.3, color=RED)
    ax.text(tm(ee + 1) + 1.3, 0.5, 'tolerance δ', ha='left', va='center', fontsize=6.3, color=RED)
    if j == 0:
        ax.text(54.0, 1.5, 'the same excursion, not labelled', ha='center', va='center', fontsize=6.3, color='#52606d')
    # 3 windows
    ax = axs[2]; ax.set_ylim(0, 2)
    kw = np.where((t1 > lo) & (t0 < hi))[0]
    for i in kw:
        c = RED if y[i] == 1 else ('#d9dee4' if y[i] == -1 else 'white')
        ax.add_patch(Rectangle((tm(t0[i]), 1.05 - (i % 2) * 0.95), 1.0, 0.8, fc=c, ec=INK if cred[i] else '#b8c0c9',
                               lw=0.9 if cred[i] else 0.4, hatch='....' if y[i] == -1 else None, zorder=3 if cred[i] else 2))
    # 4 scores
    ax = axs[3]
    sc = np.clip(s[kw], 1.2e-4, None); col = [BLUE if f else GREY for f in flag[kw]]
    ax.vlines(tm(t0[kw]) + 1.0, 1e-4, sc, color=col, lw=1.0); ax.scatter(tm(t0[kw]) + 1.0, sc, s=5, color=col, zorder=3)
    ax.set_yscale('log'); ax.set_ylim(1e-4, 2); ax.axhline(thr, color=INK, lw=0.8, ls='--')
    ax.tick_params(labelsize=6, length=2, labelbottom=False, labelleft=(j == 0))
    if j == 0:
        ax.text(63.5, thr * 1.5, 'threshold θ = %.3f' % thr, fontsize=6.5, va='bottom', ha='center', color=INK)
    # 5 alarms
    ax = axs[4]; ax.set_ylim(0, 2.3)
    for i in kw:
        if flag[i]:
            ax.add_patch(Rectangle((tm(t0[i]), 0.62 - (i % 2) * 0.55), 1.0, 0.45, fc=BLUE, ec='white', lw=0.3))
    for a, b in alarm_episodes(flag):
        if t1[b] < lo or t0[a] > hi:
            continue
        x0, x1 = tm(t0[a]), tm(t1[b])
        ax.plot([x0, x0, x1, x1], [1.22, 1.34, 1.34, 1.22], color=INK, lw=0.7)
        if cred[a:b + 1].any():
            ev_id = owner[a:b + 1][cred[a:b + 1]][0]; e_s = [x for x in events if x[0] == ev_id][0][1]
            first = a + int(np.where(cred[a:b + 1])[0][0])
            ax.text(x0 - 0.5, 1.02, 'alarm episode that contains\na credited window:\nthe event is detected,\n%d s after its start' % (t1[first] - e_s),
                    ha='right', va='center', fontsize=6.2, color=GREEN, linespacing=1.15)
        else:
            ax.text(x1 + 0.4, 1.02, 'alarm episode with\nno credited window:\none false alarm', ha='left', va='center', fontsize=6.2, color=RED, linespacing=1.15)
    if j == 1:
        ax.text((P['a'] + P['b']) / 2, 1.0, 'no credited window\nis flagged:\nthe event is missed', ha='center', va='center', fontsize=6.2, color=RED, linespacing=1.15)
    for i in (1, 2, 4):
        axs[i].set_yticks([]); axs[i].spines['left'].set_visible(False)
        axs[i].tick_params(labelbottom=(i == 4), bottom=(i == 4), labelsize=6.2, length=2)
        if i != 4:
            axs[i].spines['bottom'].set_visible(False)
    axs[4].set_xticks(np.arange(50, 91, 5) if j == 0 else np.arange(335, 348, 5))
    axs[4].set_xlabel('time since the start of the evaluation record (min)' if j == 0 else 'time (min)', fontsize=7)
hx = [Rectangle((0, 0), 1, 1, fc=RED, ec='#b8c0c9', lw=0.4), Rectangle((0, 0), 1, 1, fc='#d9dee4', ec='#b8c0c9', lw=0.4, hatch='....'),
      Rectangle((0, 0), 1, 1, fc='white', ec='#b8c0c9', lw=0.4), Rectangle((0, 0), 1, 1, fc='white', ec=INK, lw=0.9),
      Rectangle((0, 0), 1, 1, fc=BLUE, ec='white', lw=0.3)]
fig.legend(hx, ['positive window (at least half of its samples are labelled)', 'ambiguous window (excluded from the window-level metrics)',
                'negative window', 'window credited to the event (overlaps the event or its tolerance)', 'flagged window (alarm)'],
           loc='lower center', bbox_to_anchor=(0.5, 0.0), fontsize=6.3, ncol=2, frameon=False, handlelength=1.2, handleheight=0.8,
           columnspacing=1.6, labelspacing=0.3)
fig.savefig(FIGS / 'fig_terms.png', dpi=300)
print('thr', thr)
