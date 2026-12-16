"""How much the alarm threshold weighs against the choice of detector, within each dataset (added in v0.8).
The mean event F1 of the 13 detectors at false-alarm budgets of 0.5, 1, 2, 5 and 10 % (threshold_summary.csv, written by
threshold.py) forms a table of 13 by five; its variance is divided into the part between budgets, the part between
detectors and the remainder (their combination). Needs only threshold_summary.csv."""
import json, os
from pathlib import Path
import pandas as pd

OUT = Path(os.environ.get('A2_OUT', Path(__file__).resolve().parent.parent / 'article_results' / 'threshold_events'))
DATASETS = ['hai', 'skab', 'smartfarm', 'wdsevent', 'gecco']
DNAME = {'hai': 'HAI 23.05', 'skab': 'SKAB', 'smartfarm': 'Smart-Farm-IDS', 'wdsevent': 'WDSEventDB', 'gecco': 'GECCO 2018'}
g = pd.read_csv(OUT / 'threshold_summary.csv')
cols = ['f1_0.005', 'f1_0.01', 'f1_0.02', 'f1_0.05', 'f1_0.1']
res = {}
for d in DATASETS:
    X = g[g.dataset == d].sort_values('model')[cols].to_numpy()
    assert X.shape == (13, 5), X.shape
    gm = X.mean(); sst = ((X - gm) ** 2).sum()
    ss_det = X.shape[1] * ((X.mean(1) - gm) ** 2).sum(); ss_bud = X.shape[0] * ((X.mean(0) - gm) ** 2).sum()
    res[d] = dict(budget=ss_bud / sst, detector=ss_det / sst, combination=(sst - ss_det - ss_bud) / sst)
    print(f"{DNAME[d]:15s} budget {100 * res[d]['budget']:3.0f}%  detector {100 * res[d]['detector']:3.0f}%  combination {100 * res[d]['combination']:3.0f}%")
json.dump(res, open(OUT / 'threshold_vs_detector.json', 'w'), indent=1)
