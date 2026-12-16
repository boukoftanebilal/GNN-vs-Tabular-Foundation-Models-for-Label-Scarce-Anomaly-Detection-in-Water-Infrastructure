"""Aggregate the v0.5 bundle (artifact v05-bundle of the 'v0.5 revision' workflow) into the numbers, tables and
figure data of Article 2 v0.5.

    python aggregate_v05.py <bundle dir> <out dir>

The bundle holds, per job, results/<name>/runs.jsonl (+ scores/) and meta/<name>_windows_meta.npz, _events.json,
_graphs.npz. Everything is recomputed from the per-run records and per-window scores; the evaluation code is that of
the pipeline (code/metrics.py), imported from CODE.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

CODE = Path(os.environ.get("A2_CODE", Path(__file__).resolve().parent.parent / "code"))   # the repository's code/ folder
if not (CODE / "metrics.py").exists():
    sys.exit(f"code/metrics.py not found under {CODE}; set A2_CODE to the repository's code/ folder")
sys.path.insert(0, str(CODE))
from metrics import window_metrics, event_metrics, alarm_episodes, best_f1_threshold  # noqa: E402

DS = ["hai", "skab", "smartfarm", "wdsevent", "gecco"]
DS_LABEL = {"hai": "HAI 23.05", "skab": "SKAB", "smartfarm": "Smart-Farm-IDS", "wdsevent": "WDSEventDB", "gecco": "GECCO 2018"}
FULL = {"hai": 14, "skab": 14, "smartfarm": 10, "wdsevent": 4, "gecco": 14}
SUP = ["tabpfn_v1", "tabicl", "hgb", "devnet", "deepsad", "gnn_process", "gnn_corr", "gnn_none"]
ZERO = ["iforest", "pca_spe", "usad", "gdn", "chronos", "always_on"]
VARIANTS = ["tabpfn_v1_node", "hgb_node", "gnn_process5"]
LABEL = {"tabpfn_v1": "TabPFN (v1)", "tabicl": "TabICL", "hgb": "Gradient boosting", "devnet": "DevNet", "deepsad": "Deep SAD",
         "gnn_process": "GNN, process graph", "gnn_corr": "GNN, correlation graph", "gnn_none": "GNN, no graph",
         "gnn_process5": "GNN, process graph (5 statistics)", "tabpfn_v1_node": "TabPFN (v1), node features",
         "hgb_node": "Gradient boosting, node features", "iforest": "Isolation Forest", "pca_spe": "PCA-SPE", "usad": "USAD",
         "gdn": "GDN", "chronos": "Chronos-Bolt", "always_on": "Always-on alarm", "gnn_phys": "GNN, physical links",
         "gnn_ctrl": "GNN, control links", "tabpfn_v2-p100-c1000-e4": "TabPFN (v2)"}
METRICS = ["w_auroc", "w_auc_pr", "w_vus_pr", "w_f1", "w_f1_oracle", "w_precision", "w_recall", "e_event_recall",
           "e_window_precision", "e_event_f1", "e_fa_per_hour", "e_false_alarm_episodes", "e_mean_delay_s", "e_normal_hours"]


# ------------------------------------------------------------------ loading
def variant_of(name):
    ds = name.split("_")[0]
    rest = name[len(ds) + 1:] if "_" in name else ""
    if rest in ("tfm", "tabicl", "gnn", "light", "zero", "") or (rest.startswith("tabicl_k") and rest[8:].isdigit()):
        return ds, "main"                       # <ds>_tabicl_k<k>: TabICL on HAI / GECCO 2018, one job per budget
    if rest.startswith("w") and rest[1:].isdigit():
        return ds, rest
    if rest == "fixed":
        return ds, "fixed"
    if rest == "extra":
        return ds, "extra"
    if rest == "graphtype":
        return ds, "graphtype"
    if rest.startswith("tabpfn2"):
        return ds, "tabpfn2"
    return ds, rest


def load_runs(B):
    rows = []
    for f in sorted(Path(B).glob("*/*/runs.jsonl")):
        name = f.parent.name; ds, var = variant_of(name)
        for line in open(f):
            r = json.loads(line)
            flat = {k: v for k, v in r.items() if k not in ("window", "event", "per_event", "chosen_events", "at_normal_budget")}
            flat.update({f"w_{k}": v for k, v in r["window"].items()})
            flat.update({f"e_{k}": v for k, v in r["event"].items()})
            nb = r.get("at_normal_budget") or {}
            flat.update({f"n_{k}": v for k, v in nb.items() if k != "per_event"})
            flat["n_per_event"] = nb.get("per_event")
            flat.update(per_event=r["per_event"], chosen_events=r.get("chosen_events", []), dataset=ds, variant=var,
                        resname=name, resdir=str(f.parent))
            rows.append(flat)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["resname", "model", "k", "seed"], keep="last").reset_index(drop=True)
    return df


def load_meta(B, name):
    m = Path(B) / "meta"
    d = np.load(m / f"{name}_windows_meta.npz", allow_pickle=True)
    ev = json.load(open(m / f"{name}_events.json"))
    tm = ev["time"]
    segs = ev["segments"]
    D = dict(name=name, y=d["y"], frac=d["frac"], split=d["split"], t0=d["t0"], event=d["event"], seg=d["seg"],
             sbin=d["sbin"], cols=[str(c) for c in d["cols"]], segments=segs,
             events={s["name"]: [tuple(e) for e in ev["events"][s["name"]]] for s in segs},
             win_s=int(tm["win_s"]), hop_s=int(tm["hop_s"]), bin_s=int(tm["bin_s"]), tol_s=int(tm.get("tol_s", tm["win_s"])))
    D["test_idx"] = np.where(D["split"] == 2)[0]
    D["segname"] = {s["idx"]: s["name"] for s in segs}
    g = np.load(m / f"{name}_graphs.npz", allow_pickle=True)
    D["graphs"] = {k: g[k] for k in g.files if k != "cols"}
    return D


def score_events(D, s, thr, tol_s=None, label_fa=False):
    """Pooled event scoring on the evaluation period (the pipeline's rule; tol_s overrides the tolerance)."""
    tol_s = D["tol_s"] if tol_s is None else tol_s
    ti = D["test_idx"]; t0 = D["t0"][ti]; frac = D["frac"][ti]; seg = D["seg"][ti]
    det = n = fa = 0; nh = 0.0; delays = []; per = []
    for si in np.unique(seg):
        mk = seg == si
        em, pe = event_metrics(s[mk], thr, t0[mk], frac[mk], D["events"][D["segname"][int(si)]], win_s=D["win_s"],
                               hop_s=D["hop_s"], tol_s=tol_s)
        det += em["n_detected"]; n += em["n_events"]; fa += em["false_alarm_episodes"]; nh += float((frac[mk] == 0).sum()) * D["hop_s"] / 3600
        delays += [d for _, h, d in pe if h and not np.isnan(d)]; per += pe
    return dict(event_recall=det / max(n, 1), fa_per_hour=fa / max(nh, 1e-9), fa=fa, normal_h=nh,
                mean_delay_s=float(np.mean(delays)) if delays else np.nan, per_event=per)


def scores_of(row, k=None, kind=""):
    k = row["k"] if k is None else k
    return np.load(Path(row["resdir"]) / "scores" / f"{row['model']}_k{k}_s{row['seed']}{kind}.npy")


# ------------------------------------------------------------------ summaries
def msd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def summarise(df, keys, metrics=METRICS):
    out = []
    for kv, g in df.groupby(keys):
        row = dict(zip(keys, kv if isinstance(kv, tuple) else (kv,)))
        row["n"] = len(g)
        for m in metrics:
            if m in g:
                row[m], row[m + "_sd"] = msd(g[m])
        out.append(row)
    return pd.DataFrame(out)


def main_table(df):
    """Full budget (supervised) and zero-label runs, main variant, every dataset."""
    rows = []
    for ds in DS:
        d = df[(df.dataset == ds) & (df.variant == "main")]
        for m in SUP + VARIANTS + ZERO:
            g = d[(d.model == m) & (d.k == (0 if m in ZERO else FULL[ds]))]
            if g.empty:
                continue
            r = dict(dataset=ds, model=m, k=int(g.k.iloc[0]), n=len(g), prevalence=float(g.w_prevalence.iloc[0]))
            for mt in METRICS + ["n_precision", "n_recall", "n_f1", "n_event_recall", "n_event_f1", "n_fa_per_hour",
                                 "train_s", "lat_batch_ms"]:
                if mt in g:
                    r[mt], r[mt + "_sd"] = msd(g[mt])
            rows.append(r)
    return pd.DataFrame(rows)


def budget_table(df):
    d = df[(df.variant == "main") & (df.k > 0)]
    return summarise(d, ["dataset", "model", "k"])


def tolerance_table(df, B):
    rows = []
    for ds in DS:
        D = load_meta(B, ds)
        d = df[(df.dataset == ds) & (df.variant == "main") & (df.k.isin([0, FULL[ds]])) & (df.model.isin(SUP + ZERO))]
        for _, r in d.iterrows():
            s = scores_of(r).astype(np.float64)
            for tau in (0, 1, 2, 5):
                e = score_events(D, s, r["thr"], tol_s=tau * D["win_s"])
                rows.append(dict(dataset=ds, model=r.model, seed=r.seed, tau=tau, event_recall=e["event_recall"],
                                 fa_per_hour=e["fa_per_hour"], check=(tau == 1)))
                if tau == 1:   # the stored metrics must be reproduced exactly with the article's tolerance
                    assert abs(e["event_recall"] - r["e_event_recall"]) < 1e-9 and abs(e["fa_per_hour"] - r["e_fa_per_hour"]) < 1e-6, (ds, r.model, r.seed)
    t = pd.DataFrame(rows)
    s = t.groupby(["dataset", "model", "tau"])[["event_recall", "fa_per_hour"]].mean().reset_index()
    # Kendall tau between the model orderings by event F1 is computed from recall and window precision (unchanged by tau)
    return s


def event_classes(B, ds):
    """Class of every event: HAI process, SKAB valve type, Smart-Farm-IDS / GECCO 2018 classes of v0.4 (by event id,
    checked against the durations), WDSEventDB family."""
    meta = None
    for f in Path(B).glob(f"*/{ds}_light/event_meta.json"):
        meta = {int(k): v for k, v in json.load(open(f)).items()}
    cls = {}
    old = {}
    p = CODE.parent / "results" / f"{ds}_event_classes.json"
    if p.exists():
        old = {int(k): v for k, v in json.load(open(p)).items()}
    for e, m in meta.items():
        if ds == "hai":
            c = m["process"]
        elif ds in ("smartfarm", "gecco") and e in old:
            assert abs(old[e]["duration_s"] - m["duration_s"]) <= 60, (ds, e, old[e]["duration_s"], m["duration_s"])
            c = old[e]["cls"]
        else:
            c = m.get("type") or "eval"
        cls[e] = c
    return meta, cls


def per_event_tables(df, B, lag):
    """Recall by class, by footprint, seen/unseen channel; events never detected."""
    out_cls, out_seen, out_fp, hard = [], [], [], {}
    for ds in DS:
        meta, cls = event_classes(B, ds)
        fp = {}
        if lag is not None:
            l = lag[(lag.dataset == ds)]
            fp = dict(zip(l.event.astype(int), l.footprint))
        d = df[(df.dataset == ds) & (df.variant == "main") & (df.k.isin([0, FULL[ds]])) & (df.model.isin(SUP + ZERO + VARIANTS))]
        hits = {}
        for _, r in d.iterrows():
            seen_ch = {meta[e]["top_channel"] for e in r.chosen_events} if r.k > 0 else set()
            for e, h, _ in r.per_event:
                out_cls.append(dict(dataset=ds, model=r.model, seed=r.seed, event=e, hit=int(h), cls=cls[e],
                                    footprint=fp.get(e, "undetermined"), top_dev=meta[e]["top_dev"],
                                    seen=(meta[e]["top_channel"] in seen_ch) if r.k > 0 else np.nan))
                hits.setdefault(e, []).append(int(h))
        hard[ds] = sorted(e for e, h in hits.items() if max(h) == 0)
    t = pd.DataFrame(out_cls)
    by_cls = t.groupby(["dataset", "model", "cls"])["hit"].mean().reset_index()
    ue = t.drop_duplicates(["dataset", "event"])                    # every evaluation event once
    n_cls = ue.groupby(["dataset", "cls"]).size().rename("n_events").reset_index()
    by_fp = t.groupby(["dataset", "model", "footprint"])["hit"].mean().reset_index()
    pooled_fp = t.groupby(["model", "footprint"])["hit"].mean().reset_index()
    n_fp = ue.groupby(["dataset", "footprint"]).size().rename("n_events").reset_index()
    su = t[t.seen.notna()].groupby(["dataset", "model", "seen"])["hit"].mean().reset_index()
    seen_share = t[(t.seen.notna()) & (t.model == "tabpfn_v1")].groupby("dataset")["seen"].mean()
    return dict(by_cls=by_cls, n_cls=n_cls, by_fp=by_fp, pooled_fp=pooled_fp, n_fp=n_fp, seen_unseen=su,
                seen_share=seen_share, hard=hard, raw=t)


def fusion(df, B):
    """TabPFN (v1) and the process-graph GNN at the full budget: OR, AND and MEAN of validation-calibrated ranks, every
    rule's threshold chosen on the validation split, and the rule chosen on the validation split by F1."""
    rows = []
    for ds in DS:
        D = load_meta(B, ds); ti = D["test_idx"]; y = D["y"][ti]
        k = FULL[ds]
        dt = df[(df.dataset == ds) & (df.variant == "main") & (df.model == "tabpfn_v1") & (df.k == k)]
        dg = df[(df.dataset == ds) & (df.variant == "main") & (df.model == "gnn_process") & (df.k == k)]
        for seed in sorted(set(dt.seed) & set(dg.seed)):
            rt = dt[dt.seed == seed].iloc[0]; rg = dg[dg.seed == seed].iloc[0]
            vt = np.load(Path(rt.resdir) / "scores" / f"tabpfn_v1_k{k}_s{seed}_val.npz")
            vg = np.load(Path(rg.resdir) / "scores" / f"gnn_process_k{k}_s{seed}_val.npz")
            assert np.array_equal(vt["y"], vg["y"]), "TabPFN and GNN must share the validation split"
            yv = vt["y"].astype(int)
            st, sg = scores_of(rt), scores_of(rg)
            # ranks relative to the validation negatives of each model (empirical CDF): no evaluation data involved
            negt, negg = np.sort(vt["s"][yv == 0]), np.sort(vg["s"][yv == 0])
            cdf = lambda neg, x: np.searchsorted(neg, x, side="right") / max(len(neg), 1)
            mean_v = (cdf(negt, vt["s"]) + cdf(negg, vg["s"])) / 2
            mean_e = (cdf(negt, st) + cdf(negg, sg)) / 2
            thr_m, _ = best_f1_threshold(yv, mean_v)
            ft_v, fg_v = vt["s"] >= rt.thr, vg["s"] >= rg.thr
            ft_e, fg_e = st >= rt.thr, sg >= rg.thr
            cands = {"TabPFN alone": (ft_v, ft_e), "GNN alone": (fg_v, fg_e), "OR": (ft_v | fg_v, ft_e | fg_e),
                     "AND": (ft_v & fg_v, ft_e & fg_e), "MEAN": (mean_v >= thr_m, mean_e >= thr_m)}
            val_f1 = {}
            for name, (fv, fe) in cands.items():
                tp = int((fv & (yv == 1)).sum()); fp_ = int((fv & (yv == 0)).sum()); fn = int((~fv & (yv == 1)).sum())
                val_f1[name] = 2 * tp / max(2 * tp + fp_ + fn, 1)
            chosen = max(["OR", "AND", "MEAN"], key=lambda n: val_f1[n])
            for name, (fv, fe) in list(cands.items()) + [("Rule chosen on validation", cands[chosen])]:
                s = fe.astype(float)
                wm = window_metrics(y, s, 0.5)
                ev = score_events(D, s, 0.5)
                auc = window_metrics(y, mean_e, thr_m)["auc_pr"] if name == "MEAN" else (rt.w_auc_pr if name == "TabPFN alone" else (rg.w_auc_pr if name == "GNN alone" else np.nan))
                rows.append(dict(dataset=ds, seed=seed, config=name, chosen=chosen if name.startswith("Rule") else "",
                                 val_f1=val_f1.get(name, val_f1[chosen]), auc_pr=auc, f1=wm["f1"], precision=wm["precision"],
                                 event_recall=ev["event_recall"],
                                 event_f1=2 * wm["precision"] * ev["event_recall"] / max(wm["precision"] + ev["event_recall"], 1e-12),
                                 fa_per_hour=ev["fa_per_hour"], delay_s=ev["mean_delay_s"]))
    f = pd.DataFrame(rows)
    s = f.groupby(["dataset", "config"])[["auc_pr", "f1", "precision", "event_recall", "event_f1", "fa_per_hour", "delay_s"]].mean().reset_index()
    ch = f[f.config.str.startswith("Rule")].groupby("dataset")["chosen"].agg(lambda x: ", ".join(f"{v}×{c}" for v, c in x.value_counts().items()))
    return s, ch, f


GROUPS = {"skab": {"motor": ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Voltage", "Temperature"],
                   "loop": ["Pressure", "Thermocouple", "Volume Flow RateRMS"]},
          "smartfarm": {"water": ["WaterLevel", "WaterPumpToTank", "WaterPumpFromTank", "WaterTemperature", "Ec", "Tds"],
                        "environment": ["LightIntensity", "Humidity", "Temperature", "HeatIndex", "AirQuality", "Light"],
                        "soil": ["SoilHumidity1", "SoilHumidity2"]},
          "wdsevent": {"line 1": ["Pressure 1 Out", "Water Flow 1", "VFD 1"], "line 2": ["Pressure 2 Out", "Water Flow 2", "VFD 2"],
                       "line 3": ["Pressure 3 In", "Water Flow 3", "VFD 3"], "line 4": ["Pressure 4 In", "Water Flow 4", "VFD 4-1", "VFD 4-2"],
                       "valves": ["Analog Valve 1", "Analog Valve 2"]},
          "gecco": {"quality": ["Cl", "pH", "Redox", "Leit", "Trueb", "Cl_2"], "operational": ["Tp", "Fm", "Fm_2"]}}


def group_of(ds, col):
    if ds == "hai":
        return "P1" if col.startswith("x10") else col.split("_")[0]
    return next((g for g, cs in GROUPS[ds].items() if col in cs), None)


def localisation(df, B):
    rows = []
    for ds in DS:
        D = load_meta(B, ds); ti = D["test_idx"]; t0 = D["t0"][ti]; t1 = t0 + D["win_s"]
        meta, _ = event_classes(B, ds)
        cols = D["cols"]; N = len(cols); cidx = {c: i for i, c in enumerate(cols)}
        groups = [group_of(ds, c) for c in cols]
        d = df[(df.dataset == ds) & (df.variant == "main") & (df.model == "gnn_process") & (df.k == FULL[ds])]
        for _, r in d.iterrows():
            s = scores_of(r); nodes = scores_of(r, kind="_nodes").astype(np.float32)
            for e, h, _ in r.per_event:
                if not h:
                    continue
                m = meta[e]; ov = (t1 > m["start"]) & (t0 <= m["end"] + D["tol_s"])
                if not ov.any():
                    continue
                w = np.where(ov)[0][np.argmax(s[ov])]
                order = np.argsort(-nodes[w]); rank = int(np.where(order == cidx[m["top_channel"]])[0][0]) + 1
                g_aff = group_of(ds, m["top_channel"])
                rows.append(dict(dataset=ds, seed=r.seed, event=e, rank=rank, top_group=groups[order[0]], aff_group=g_aff,
                                 same_group=groups[order[0]] == g_aff, random_same_group=float(np.mean([g == g_aff for g in groups]))))
    t = pd.DataFrame(rows)
    out = []
    for ds, g in t.groupby("dataset"):
        N = len(load_meta(B, ds)["cols"])
        maj = g.aff_group.value_counts(normalize=True).iloc[0]          # always naming the most frequent affected group
        out.append(dict(dataset=ds, n_pairs=len(g), N=N, n_groups=len(set(group_of(ds, c) for c in load_meta(B, ds)["cols"])),
                        hit1=(g["rank"] <= 1).mean(), hit3=(g["rank"] <= 3).mean(), hit5=(g["rank"] <= 5).mean(),
                        median_rank=float(g["rank"].median()), random_hit1=1 / N, random_hit3=min(3 / N, 1), random_hit5=min(5 / N, 1),
                        same_group=g.same_group.mean(), random_same_group=g.random_same_group.mean(), majority_same_group=maj))
    return pd.DataFrame(out), t


def bootstrap(df, B, pairs, ks=("full", 1), n_boot=1000, block_h=1.0, seed=0):
    """Paired difference of AUROC (A - B), averaged over the label draws, with a 95 % interval from a block bootstrap
    over the evaluation windows (blocks of block_h hours of one record), the same resample for both models and every
    draw; plus the number of draws in which A beats B. `pairs` is a list of (A, B) or a function dataset -> list."""
    def roc_auc_score(yy, ss):                       # Mann-Whitney AUROC with average ranks for ties (fast)
        r = rankdata(ss); n1 = int(yy.sum()); n0 = len(yy) - n1
        return (r[yy == 1].sum() - n1 * (n1 + 1) / 2.0) / max(n1 * n0, 1)
    rng = np.random.RandomState(seed); rows = []
    for ds in DS:
        D = load_meta(B, ds); ti = D["test_idx"]; y = D["y"][ti]; ok = y >= 0
        blk = (D["seg"][ti].astype(np.int64) * 10_000_000 + (D["t0"][ti] - D["t0"][ti].min()) // int(block_h * 3600))
        ub = np.unique(blk[ok]); members = {b: np.where(ok & (blk == b))[0] for b in ub}
        boots = [np.concatenate([members[b] for b in rng.choice(ub, len(ub), replace=True)]) for _ in range(n_boot)]
        for kk in ks:
            k = FULL[ds] if kk == "full" else kk
            for a, b_ in (pairs(ds) if callable(pairs) else pairs):
                da = df[(df.dataset == ds) & (df.variant == "main") & (df.model == a) & (df.k == (0 if a in ZERO else k))]
                db = df[(df.dataset == ds) & (df.variant == "main") & (df.model == b_) & (df.k == (0 if b_ in ZERO else k))]
                if da.empty or db.empty:
                    continue
                Sa = [scores_of(r) for _, r in da.iterrows()]; Sb = [scores_of(r) for _, r in db.iterrows()]
                diff0 = np.mean([roc_auc_score(y[ok], s[ok]) for s in Sa]) - np.mean([roc_auc_score(y[ok], s[ok]) for s in Sb])
                wins = int(sum(1 for (_, ra) in da.iterrows() for (_, rb) in db.iterrows() if ra.seed == rb.seed and ra.w_auroc > rb.w_auroc))
                bd = []
                for idx in boots:
                    yy = y[idx]
                    if yy.min() == yy.max():
                        continue
                    bd.append(np.mean([roc_auc_score(yy, s[idx]) for s in Sa]) - np.mean([roc_auc_score(yy, s[idx]) for s in Sb]))
                lo, hi = np.percentile(bd, [2.5, 97.5])
                rows.append(dict(dataset=ds, k=k, a=a, b=b_, diff=diff0, lo=lo, hi=hi, wins=wins,
                                 n_paired=int(len(set(da.seed) & set(db.seed)))))
    return pd.DataFrame(rows)


def random_reference(B, rate=0.01, n=1000, seed=0):
    """Random alarm at a fixed rate (the limit of an uninformative score under the 1 % false-alarm budget):
    every evaluation window is flagged independently with probability `rate`; means over n draws."""
    rng = np.random.RandomState(seed); rows = []
    for ds in DS:
        D = load_meta(B, ds); ti = D["test_idx"]; y = D["y"][ti]
        acc = []
        for _ in range(n):
            s = (rng.random_sample(len(ti)) < rate).astype(float)
            wm = window_metrics(y, s, 0.5); ev = score_events(D, s, 0.5)
            p = wm["precision"]; r = ev["event_recall"]
            acc.append((p, wm["recall"], wm["f1"], r, 2 * p * r / max(p + r, 1e-12), ev["fa_per_hour"]))
        a = np.asarray(acc, float)
        m = a.mean(0); sd = a.std(0, ddof=1)
        rows.append(dict(dataset=ds, model="random_1pct", rate=rate, n_draws=n, w_precision=m[0], w_recall=m[1], w_f1=m[2],
                         e_event_recall=m[3], e_event_f1=m[4], e_fa_per_hour=m[5], e_event_recall_sd=sd[3],
                         e_event_f1_sd=sd[4], e_fa_per_hour_sd=sd[5], prevalence=float((y == 1).sum() / max((y >= 0).sum(), 1))))
    return pd.DataFrame(rows)


def windows_table(B):
    rows = []
    for ds in DS:
        D = load_meta(B, ds)
        ev = json.load(open(Path(B) / "meta" / f"{ds}_events.json"))
        for role, sid in (("normal", 0), ("pool", 1), ("eval", 2)):
            mk = D["split"] == sid
            if not mk.any():
                continue
            n_ev = sum(len(ev["events"][s["name"]]) for s in ev["segments"] if s["role"] == role)
            rows.append(dict(dataset=ds, role=role, windows=int(mk.sum()), positive=int((D["y"][mk] == 1).sum()),
                             ambiguous=int((D["y"][mk] == -1).sum()), negative=int((D["y"][mk] == 0).sum()), events=n_ev))
    return pd.DataFrame(rows)


def label_lag(B):
    fs = sorted(Path(B).glob("main/*_light/analyses/label_lag_events_*.csv"))
    ev = pd.concat([pd.read_csv(f) for f in fs]) if fs else None
    fs2 = sorted(Path(B).glob("main/*_light/analyses/label_lag_summary_*.csv"))
    su = pd.concat([pd.read_csv(f) for f in fs2]) if fs2 else None
    return ev, su


def timing(B):
    rows = []
    for f in Path(B).glob("timing/*/timing_v05.jsonl"):
        for line in open(f):
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def sensitivity(df):
    out = {}
    # fixed vs causal reference (full budget / zero-label), AUROC
    fx = df[df.variant == "fixed"]; mn = df[df.variant == "main"]
    rows = []
    for ds in DS:
        for m in ["tabpfn_v1", "hgb", "gnn_process", "gnn_corr", "gnn_none", "iforest", "gdn"]:
            k = 0 if m in ZERO else FULL[ds]
            a = fx[(fx.dataset == ds) & (fx.model == m) & (fx.k == k)]; c = mn[(mn.dataset == ds) & (mn.model == m) & (mn.k == k)]
            if a.empty or c.empty:
                continue
            rows.append(dict(dataset=ds, model=m, fixed=a.w_auroc.mean(), fixed_sd=a.w_auroc.std(ddof=1), causal=c.w_auroc.mean(),
                             causal_sd=c.w_auroc.std(ddof=1), fixed_aucpr=a.w_auc_pr.mean(), causal_aucpr=c.w_auc_pr.mean()))
    out["fixed"] = pd.DataFrame(rows)
    # window length
    rows = []
    for ds in DS:
        for var in ("w6", "main", "w24"):
            d = df[(df.dataset == ds) & (df.variant == var)]
            for m in ["tabpfn_v1", "gnn_process", "hgb", "iforest"]:
                g = d[(d.model == m) & (d.k == (0 if m in ZERO else FULL[ds] if var == "main" else d.k.max()))]
                if m not in ZERO:
                    g = d[(d.model == m) & (d.k > 0)]
                    g = g[g.k == g.k.max()] if not g.empty else g
                if g.empty:
                    continue
                rows.append(dict(dataset=ds, win={"w6": 6, "main": 12, "w24": 24}[var], model=m, k=int(g.k.iloc[0]),
                                 auroc=g.w_auroc.mean(), auc_pr=g.w_auc_pr.mean(), event_f1=g.e_event_f1.mean(),
                                 event_recall=g.e_event_recall.mean(), fa_per_hour=g.e_fa_per_hour.mean()))
    out["window"] = pd.DataFrame(rows)
    # TabPFN generation
    v2 = df[df.variant == "tabpfn2"]
    rows = []
    for ds in DS:
        for kk in sorted({1, 4, FULL[ds]}):
            for lab, d in (("v1", mn[(mn.dataset == ds) & (mn.model == "tabpfn_v1")]), ("v2", v2[v2.dataset == ds]),
                           ("tabicl", mn[(mn.dataset == ds) & (mn.model == "tabicl")])):
                g = d[d.k == kk]
                if g.empty:
                    continue
                rows.append(dict(dataset=ds, k=kk, ckpt=lab, auroc=g.w_auroc.mean(), auroc_sd=g.w_auroc.std(ddof=1),
                                 auc_pr=g.w_auc_pr.mean(), vus_pr=g.w_vus_pr.mean(), event_recall=g.e_event_recall.mean(),
                                 event_f1=g.e_event_f1.mean(), fa_per_hour=g.e_fa_per_hour.mean(),
                                 lat_batch_ms=g.lat_batch_ms.mean()))
    out["tabpfn_gen"] = pd.DataFrame(rows)
    # graph types (HAI)
    gt = pd.concat([df[df.variant == "graphtype"], mn[(mn.dataset == "hai") & (mn.model.isin(["gnn_process", "gnn_corr", "gnn_none"]))]])
    out["graphtype"] = summarise(gt[gt.k.isin([1, 4, 14])], ["model", "k"], ["w_auroc", "w_auc_pr", "w_vus_pr", "e_event_recall", "e_event_f1", "e_fa_per_hour"])
    # extra: density and hyper-parameters
    ex = df[df.variant == "extra"]
    out["density"] = summarise(pd.concat([ex[ex.model.str.startswith("tabpfn_v1-pi")], mn[(mn.model == "tabpfn_v1") & (mn.k.isin([4] + list(FULL.values())))]]),
                               ["dataset", "model", "k"], ["w_auroc", "w_auc_pr", "ctx_pos_share", "e_event_f1"])
    hyp = ex[~ex.model.str.startswith("tabpfn_v1-pi")]
    base = mn[mn.model.isin(["gnn_process", "gnn_corr", "hgb", "tabpfn_v1"])]
    base = base[base.apply(lambda r: r.k == FULL[r.dataset], axis=1)]
    out["hyper"] = summarise(pd.concat([hyp, base]), ["dataset", "model"], ["w_auroc", "w_auc_pr", "e_event_f1", "e_fa_per_hour", "w_f1", "w_f1_oracle"])
    # equal features
    eq = mn[mn.model.isin(["tabpfn_v1", "tabpfn_v1_node", "hgb", "hgb_node", "gnn_process", "gnn_process5"])]
    out["features"] = summarise(eq[eq.k > 0], ["dataset", "model", "k"], ["w_auroc", "w_auc_pr", "e_event_f1"])
    return out


def main(B, O):
    global DS
    O = Path(O); O.mkdir(parents=True, exist_ok=True)
    DS = [d for d in DS if (Path(B) / "meta" / f"{d}_windows_meta.npz").exists()]
    print("datasets:", DS)
    df = load_runs(B)
    df.drop(columns=["per_event", "chosen_events", "n_per_event"]).to_csv(O / "all_runs.csv", index=False)
    print("runs:", len(df), "| by variant:", df.groupby("variant").size().to_dict())
    res = {}
    res["main"] = main_table(df); res["main"].to_csv(O / "main_table.csv", index=False)
    res["budget"] = budget_table(df); res["budget"].to_csv(O / "budget_table.csv", index=False)
    lag_ev, lag_su = label_lag(B)
    if lag_su is not None:
        lag_su.to_csv(O / "label_lag_summary.csv", index=False); lag_ev.to_csv(O / "label_lag_events.csv", index=False)
    res["windows"] = windows_table(B); res["windows"].to_csv(O / "windows_table.csv", index=False)
    res["random"] = random_reference(B); res["random"].to_csv(O / "random_reference.csv", index=False)
    pe = per_event_tables(df, B, lag_ev)
    for k in ("by_cls", "n_cls", "by_fp", "pooled_fp", "n_fp", "seen_unseen"):
        pe[k].to_csv(O / f"events_{k}.csv", index=False)
    pe["seen_share"].to_csv(O / "events_seen_share.csv")
    json.dump({k: [int(e) for e in v] for k, v in pe["hard"].items()}, open(O / "events_never_detected.json", "w"))
    res["tol"] = tolerance_table(df, B); res["tol"].to_csv(O / "tolerance.csv", index=False)
    fs, ch, fr = fusion(df, B); fs.to_csv(O / "fusion.csv", index=False); ch.to_csv(O / "fusion_chosen.csv"); fr.to_csv(O / "fusion_runs.csv", index=False)
    lo, lt = localisation(df, B); lo.to_csv(O / "localisation.csv", index=False); lt.to_csv(O / "localisation_runs.csv", index=False)
    # the zero-label reference with the highest full-period AUROC on each dataset
    refs = res["main"][res["main"].model.isin(["iforest", "pca_spe", "usad", "gdn", "chronos"])]
    best_ref = {ds: g.sort_values("w_auroc").model.iloc[-1] for ds, g in refs.groupby("dataset")}
    print("best zero-label reference:", best_ref)
    # and the supervised model with the highest AUROC at the full budget
    sup = res["main"][res["main"].model.isin(["tabpfn_v1", "tabicl", "hgb", "devnet", "deepsad", "gnn_process", "gnn_corr", "gnn_none"])]
    sup = sup[sup.apply(lambda r: r.k == FULL[r.dataset], axis=1)]
    best_sup = {ds: g.sort_values("w_auroc").model.iloc[-1] for ds, g in sup.groupby("dataset")}
    print("best supervised model:", best_sup)
    base_pairs = [("tabpfn_v1", "gnn_process"), ("tabpfn_v1", "hgb"), ("gnn_process", "gnn_none"),
                  ("gnn_process", "gnn_corr"), ("tabpfn_v1", "tabicl")]

    def pairs_of(ds):
        if ds not in best_ref:
            return base_pairs
        a_ = ["tabpfn_v1", "tabicl"] + ([best_sup[ds]] if best_sup.get(ds) not in (None, "tabpfn_v1", "tabicl") else [])
        return base_pairs + [(a, best_ref[ds]) for a in a_]
    bs = bootstrap(df, B, pairs=pairs_of)
    bs.to_csv(O / "bootstrap.csv", index=False)
    tm = timing(B); tm.to_csv(O / "timing.csv", index=False)
    sens = sensitivity(df)
    for k, v in sens.items():
        v.to_csv(O / f"sens_{k}.csv", index=False)
    print("written to", O)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
