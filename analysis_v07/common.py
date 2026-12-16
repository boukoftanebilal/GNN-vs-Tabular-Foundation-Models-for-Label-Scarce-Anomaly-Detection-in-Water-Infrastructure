"""Shared loaders for the threshold and event-level analyses (Sections 3.3, 3.5 and 3.9 of the article).

Every path has a default inside this repository and can be changed through an environment variable:
  A2_CODE    code of the experiments (metrics.py, datasets_prep.py)                       default  code/
  A2_AGG05   analysis code of the main results (aggregate_v05.py: classes of the events)  default  analysis_v05/
  A2_BUNDLE  stored runs: main/<dataset>_<group>/runs.jsonl and scores/, meta/            default  article_results/runs/
  A2_AGG     aggregated tables (main_table.csv, budget_table.csv, timing.csv,
             label_lag_events.csv), written by analysis_v05/aggregate_v05.py              default  article_results/aggregated/
  A2_WORK    prepared bins and windows of the datasets (<name>_bins.npz,
             <name>_windows.npz, <name>_events.json), written by code/datasets_prep.py    default  work/
  A2_RAW_HAI raw HAI 23.05 files (for the figure of the terms only)                       default  data/hai2305/
  A2_OUT     outputs of these analyses (csv, json)                                        default  article_results/threshold_events/
  A2_TEX     generated LaTeX table rows                                                   default  analysis_v07/tex/
  A2_FIGS    figures                                                                      default  article_results/figures/"""
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent          # the repository
CODE = os.environ.get('A2_CODE', str(ROOT / 'code'))
AGG05 = os.environ.get('A2_AGG05', str(ROOT / 'analysis_v05'))
sys.path.insert(0, CODE)
from metrics import event_metrics  # the event scoring of the experiments

B = Path(os.environ.get('A2_BUNDLE', ROOT / 'article_results' / 'runs'))
AGG = Path(os.environ.get('A2_AGG', ROOT / 'article_results' / 'aggregated'))
WORK = Path(os.environ.get('A2_WORK', ROOT / 'work'))
RAW_HAI = Path(os.environ.get('A2_RAW_HAI', ROOT / 'data' / 'hai2305'))
OUT = Path(os.environ.get('A2_OUT', ROOT / 'article_results' / 'threshold_events')); OUT.mkdir(parents=True, exist_ok=True)
TEX = Path(os.environ.get('A2_TEX', ROOT / 'analysis_v07' / 'tex')); TEX.mkdir(parents=True, exist_ok=True)
FIGS = Path(os.environ.get('A2_FIGS', ROOT / 'article_results' / 'figures')); FIGS.mkdir(parents=True, exist_ok=True)
DATASETS = ['hai', 'skab', 'smartfarm', 'wdsevent', 'gecco']
DNAME = {'hai': 'HAI 23.05', 'skab': 'SKAB', 'smartfarm': 'Smart-Farm-IDS', 'wdsevent': 'WDSEventDB', 'gecco': 'GECCO 2018'}
FULL = {'hai': 14, 'skab': 14, 'smartfarm': 10, 'wdsevent': 4, 'gecco': 14}
SUPERVISED = ['tabpfn_v1', 'tabicl', 'hgb', 'devnet', 'deepsad', 'gnn_process', 'gnn_corr', 'gnn_none']
ZERO = ['iforest', 'pca_spe', 'usad', 'gdn', 'chronos']
MODELS = SUPERVISED + ZERO
MNAME = {'tabpfn_v1': 'TabPFN (v1)', 'tabicl': 'TabICL', 'hgb': 'Gradient boosting', 'devnet': 'DevNet',
         'deepsad': 'Deep SAD', 'gnn_process': 'GNN, process graph', 'gnn_corr': 'GNN, correlation graph',
         'gnn_none': 'GNN, no graph', 'iforest': 'Isolation Forest', 'pca_spe': 'PCA-SPE', 'usad': 'USAD',
         'gdn': 'GDN', 'chronos': 'Chronos-Bolt', 'always_on': 'Always-on alarm'}
FAMILY = {'tabpfn_v1': 'TFM', 'tabicl': 'TFM', 'hgb': 'Trees', 'devnet': 'Few-label deep', 'deepsad': 'Few-label deep',
          'gnn_process': 'GNN', 'gnn_corr': 'GNN', 'gnn_none': 'GNN', 'iforest': 'Zero-label', 'pca_spe': 'Zero-label',
          'usad': 'Zero-label', 'gdn': 'Zero-label', 'chronos': 'Zero-label'}
EVAL = 2


def load_D(ds):
    m = np.load(B / 'meta' / f'{ds}_windows_meta.npz', allow_pickle=True)
    ev = json.load(open(B / 'meta' / f'{ds}_events.json'))
    idx = np.where(m['split'] == EVAL)[0]
    segs = ev['segments']
    events = {s['name']: [tuple(e) for e in ev['events'][s['name']]] for s in segs}
    tm = ev['time']
    D = dict(ds=ds, y=m['y'][idx], frac=m['frac'][idx], t0=m['t0'][idx], seg=m['seg'][idx], event=m['event'][idx],
             cols=[str(c) for c in m['cols']], segments=segs, events=events, win_s=int(tm['win_s']),
             hop_s=int(tm['hop_s']), tol_s=int(tm['tol_s']), time=tm)
    D['segname'] = {s['idx']: s['name'] for s in segs}
    D['eval_events'] = [e for s in segs if s['role'] == 'eval' for e in events[s['name']]]
    D['neg'] = (D['y'] == 0)                # unambiguous negative evaluation windows
    return D


def evaluate(D, s, thr):
    """Replicates run_generic.evaluate (event recall pooled over segments, window precision on unambiguous windows)."""
    y, t0, frac, seg = D['y'], D['t0'], D['frac'], D['seg']
    m = y >= 0
    pred = s[m] >= thr
    tp = int((pred & (y[m] == 1)).sum()); fp = int((pred & (y[m] == 0)).sum()); fn = int((~pred & (y[m] == 1)).sum())
    prec = tp / max(tp + fp, 1); wrec = tp / max(tp + fn, 1)
    det = nev = fa = 0; normal_h = 0.0; per_event = []
    for si in np.unique(seg):
        k = seg == si
        em, pe = event_metrics(s[k], thr, t0[k], frac[k], D['events'][D['segname'][int(si)]],
                               win_s=D['win_s'], hop_s=D['hop_s'], tol_s=D['tol_s'])
        det += em['n_detected']; nev += em['n_events']; fa += em['false_alarm_episodes']
        normal_h += float((frac[k] == 0).sum()) * D['hop_s'] / 3600.0
        per_event += pe
    rec = det / max(nev, 1)
    f1e = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(event_recall=rec, window_precision=prec, window_recall=wrec, event_f1=f1e,
                fa_per_hour=fa / max(normal_h, 1e-9), n_flagged=int((s >= thr).sum())), per_event


def runs(ds, models=MODELS, k=None):
    """Yield (record, eval_scores, val_scores or None) for the runs of the given models at budget k (full budget if None;
    zero-label models at k = 0)."""
    kk = FULL[ds] if k is None else k
    for d in sorted((B / 'main').glob(f'{ds}_*')):
        for line in open(d / 'runs.jsonl'):
            r = json.loads(line)
            if r['model'] not in models:
                continue
            want = 0 if r['model'] in ZERO or r['model'] == 'always_on' else kk
            if r['k'] != want:
                continue
            f = d / 'scores' / f"{r['model']}_k{r['k']}_s{r['seed']}.npy"
            if not f.exists():
                continue
            v = d / 'scores' / f"{r['model']}_k{r['k']}_s{r['seed']}_val.npz"
            yield r, np.load(f).astype(np.float64), (np.load(v) if v.exists() else None)


def measurable_datasets():
    """Datasets with at least one coupled point, on which relation disruption can be measured (coupling.json of events.py)."""
    c = json.load(open(OUT / 'coupling.json'))
    return [d for d in DATASETS if c[d]['n_coupled'] > 0]
