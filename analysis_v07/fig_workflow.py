"""Figure 1 of v0.7: the complete experimental workflow, laid out on the time axis of one dataset."""
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

FIGS = Path(os.environ.get('A2_FIGS', Path(__file__).resolve().parent.parent / 'article_results' / 'figures')); FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
UNIT = 0.073                                   # inches per layout unit (100 units = 7.3 in)
INK, LINE, MUTED = '#1f2933', '#52606d', '#52606d'
C_NORM, C_LAB, C_EVAL = '#b8d4ef', '#f6c89f', '#cfd3d8'
F_PREP, F_TRAIN, F_EVAL = '#eef6ee', '#fdf3e7', '#f1f2f4'
TS, BS = 7.4, 6.35
# vertical layout (top -> bottom), in units
top = 78.6
y_strip = top - 8.3            # bottom of the coloured strip
y_prep = y_strip - 3.3 - 12.6
y_head = y_prep - 2.6          # column headers
h_row = 10.4; gap = 2.7
y_r1 = y_head - 1.6 - h_row
y_r2 = y_r1 - gap - h_row
y_r3 = y_r2 - gap - h_row
h_last = 13.0
y_r4 = y_r3 - gap - h_last
H = top / 100 * 7.3 + 0.0
fig = plt.figure(figsize=(7.3, top * UNIT)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(y_r4 - 1.0, top); ax.axis('off')
fig.set_size_inches(7.3, (top - (y_r4 - 1.0)) * UNIT)


def box(x, y, w, h, title, body, fc, num=None, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.9', fc=fc, ec=LINE, lw=0.8, ls=ls))
    tx = x + 1.0
    if num is not None:
        ax.text(x + 1.9, y + h - 2.05, str(num), fontsize=7.0, fontweight='bold', color='white', ha='center', va='center',
                bbox=dict(boxstyle='circle,pad=0.22', fc=INK, ec='none'))
        tx = x + 4.3
    ax.text(tx, y + h - 2.05, title, fontsize=TS, fontweight='bold', color=INK, va='center')
    ax.text(x + 1.0, y + h - 4.05, body, fontsize=BS, color=INK, va='top', linespacing=1.3)


def arrow(x0, y0, x1, y1, label=None, lx=0.0, ly=0.0, ha='center'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, lw=0.9, color=LINE, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, fontsize=6.1, color=MUTED, ha=ha, va='center', style='italic')


# ---- time strip of one dataset
ax.text(1.0, top - 1.4, 'One dataset in time', fontsize=TS, fontweight='bold', color=INK, va='center')
ax.add_patch(FancyArrowPatch((22.5, top - 1.4), (98.8, top - 1.4), arrowstyle='-|>', mutation_scale=8, lw=0.7, color=LINE))
for x0, w, c, t1, t2 in [(1.0, 25.0, C_NORM, 'Normal pool', 'normal operation only'),
                         (26.6, 26.0, C_LAB, 'Labelled pool', 'the only source of labelled events'),
                         (57.6, 41.4, C_EVAL, 'Evaluation period', 'recorded later, scored once')]:
    ax.add_patch(Rectangle((x0, y_strip), w, 5.2, fc=c, ec='white', lw=0.8))
    ax.text(x0 + w / 2, y_strip + 3.45, t1, fontsize=TS, fontweight='bold', color=INK, ha='center', va='center')
    ax.text(x0 + w / 2, y_strip + 1.25, t2, fontsize=6.1, color=INK, ha='center', va='center')
ax.plot([55.1, 55.1], [y_strip - 0.6, y_strip + 5.9], color=INK, lw=1.0, ls=(0, (3, 2)))
ax.text(55.1, y_strip - 1.6, 'chronological split', fontsize=5.9, color=MUTED, ha='center', va='center', style='italic')

# ---- 1 preparation (all data)
box(1.0, y_prep, 98.0, 12.6, 'Preparation, identical for every detector and applied to the three parts', '', F_PREP, 1)
for x0, w, t, b in [(2.3, 30.2, 'Causal normal reference', 'each point minus its own recent level\n(trailing median, or the first 400 s of a\nshort record), in s.d. of the normal pool'),
                    (35.0, 22.5, 'Bins and windows', '5-s bins (1 min on GECCO 2018);\na window = 12 bins, a new\nwindow every 6 bins'),
                    (60.0, 37.7, 'Window labels and events', 'positive if at least half of its samples are labelled,\nambiguous if fewer, negative if none;\nan event = one maximal labelled interval')]:
    ax.add_patch(FancyBboxPatch((x0, y_prep + 0.9), w, 8.0, boxstyle='round,pad=0.15,rounding_size=0.6', fc='white', ec='#9fb3a2', lw=0.6))
    ax.text(x0 + 0.8, y_prep + 7.7, t, fontsize=6.6, fontweight='bold', color=INK, va='center')
    ax.text(x0 + 0.8, y_prep + 6.5, b, fontsize=6.0, color=INK, va='top', linespacing=1.25)
arrow(32.7, y_prep + 4.9, 34.8, y_prep + 4.9); arrow(57.7, y_prep + 4.9, 59.8, y_prep + 4.9)
arrow(26.5, y_strip - 0.1, 26.5, y_prep + 13.0); arrow(78.3, y_strip - 0.1, 78.3, y_prep + 13.0)

# ---- column headers
LX, LW, RX, RW = 1.0, 51.0, 60.0, 39.0
ax.text(LX + 6.0, y_head, 'TRAINING AND CALIBRATION', fontsize=6.6, fontweight='bold', color='#9a5b13', va='center')
ax.text(LX + 6.0 + 26.3, y_head, 'windows of the two pools', fontsize=6.1, color=MUTED, va='center', style='italic')
ax.text(RX + 6.0, y_head, 'EVALUATION', fontsize=6.6, fontweight='bold', color='#3e4c59', va='center')
ax.text(RX + 6.0 + 12.4, y_head, 'windows of the evaluation period', fontsize=6.1, color=MUTED, va='center', style='italic')
arrow(LX + 3.2, y_prep - 0.4, LX + 3.2, y_r1 + h_row + 0.4)

# ---- left column
box(LX, y_r1, LW, h_row, 'Label budget and split', 'k = 1 to 14 labelled events are drawn, five times; their positive windows and\nnormal windows form the table, and the other labelled events are left out;\nwhole events and blocks of normal windows go to training or to validation', F_TRAIN, 2)
box(LX, y_r2, LW, h_row, 'Fit the detector on the training split', 'window as a table row: TabPFN, TabICL, gradient boosting, DevNet, Deep SAD\nwindow as nodes on a sensor graph: GNN classifier\nno labels (normal pool): Isolation Forest, PCA-SPE, USAD, GDN, Chronos-Bolt', F_TRAIN, 3)
box(LX, y_r3, LW, h_row, 'Calibrate the alarm threshold θ on held-out data', 'rule A: θ maximises F1 on the validation windows (needs labelled events)\nrule B: θ = 99th percentile of the scores of held-out normal windows,\na 1 % false-alarm budget (needs no labels)', F_TRAIN, 4)
box(LX, y_r4, LW, h_last, 'Repeated, then analysed', 'for the five datasets, 13 detectors, every label budget and five label draws\nranking against the label budget  ·  what the graph contributes  ·  sensitivity to θ\nevents grouped by the sensors they move and the relations they break\nfixed instead of causal reference  ·  window length  ·  cost', '#ffffff', None, ls=(0, (4, 2)))
arrow(LX + 3.2, y_r1 - 0.4, LX + 3.2, y_r2 + h_row + 0.4); arrow(LX + 3.2, y_r2 - 0.4, LX + 3.2, y_r3 + h_row + 0.4)

# ---- right column
arrow(RX + 3.2, y_prep - 0.4, RX + 3.2, y_r2 + h_row + 0.4)
ax.text(RX + 5.4, y_r1 + h_row / 2 - 0.3, 'Nothing recorded in the evaluation period\nis used to fit a detector, to validate it\nor to set its threshold.', fontsize=6.3, color=MUTED, ha='left', va='center', style='italic', linespacing=1.3)
box(RX, y_r2, RW, h_row, 'Score', 'the fitted detector gives one anomaly score to\nevery window of the evaluation period', F_EVAL, 5)
box(RX, y_r3, RW, h_row, 'Alarm', 'a window is flagged when its score reaches θ;\nconsecutive flagged windows form one\nalarm episode', F_EVAL, 6)
box(RX, y_r4, RW, h_last, 'Match alarms to events, and measure', 'event detected if a flagged window overlaps it or the\ntolerance δ after it; episode that touches no event =\nfalse alarm  ·  without θ: AUROC, AUC-PR, VUS-PR\nat θ: event recall, window precision, event F1,\nfalse alarms per hour, delay', F_EVAL, 7)
arrow(RX + 3.2, y_r2 - 0.4, RX + 3.2, y_r3 + h_row + 0.4); arrow(RX + 3.2, y_r3 - 0.4, RX + 3.2, y_r4 + h_last + 0.4)
arrow(LX + LW + 0.5, y_r2 + h_row / 2, RX - 0.5, y_r2 + h_row / 2, 'detector', ly=1.3)
arrow(LX + LW + 0.5, y_r3 + h_row / 2, RX - 0.5, y_r3 + h_row / 2, 'threshold θ', ly=1.3)
arrow(RX - 0.5, y_r4 + h_last / 2, LX + LW + 0.5, y_r4 + h_last / 2, 'results', ly=1.3)
fig.savefig(FIGS / 'fig_workflow.png', dpi=300)
print('size in', fig.get_size_inches())
