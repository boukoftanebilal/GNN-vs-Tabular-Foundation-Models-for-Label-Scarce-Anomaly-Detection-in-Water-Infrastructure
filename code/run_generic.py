"""Label-budget sweep on any dataset prepared by datasets_prep.py (v0.5 protocol).

    python run_generic.py --dataset skab --event_meta --zero iforest,pca_spe,usad,gdn,always_on --seeds 0,1,2 --models ""
    python run_generic.py --dataset skab --models hgb,devnet,deepsad,gnn_process,gnn_corr,gnn_none
    ../v1env/bin/python run_generic.py --dataset skab --models tabpfn_v1,tabpfn_v1_node
    python run_generic.py --dataset skab --models tabicl            (needs: pip install tabicl)
    python run_generic.py --dataset skab --zero chronos --models "" (needs: pip install chronos-forecasting)

Results go to results/<dataset>/runs.jsonl and results/<dataset>/scores/ (or results/<out>/ with --out).

v0.5 changes (review of 5 Nov 2026)
* Validation split: event-grouped and time-blocked with a purge. With k >= 2 labelled events, about 20 % of the events
  (at least one) go to validation with all their windows; with k = 1 the last 20 % of the event's positive windows do.
  Negative windows are grouped in blocks of 20 consecutive windows of one record and about 20 % of the blocks go to
  validation. A training window that shares samples with a validation window of the same record is dropped (purge).
  v0.4 split windows at random, so that overlapping windows of one event could fall on both sides.
* Every run also records the operating point at a 1 % false-alarm budget on held-out normal data (the 99th percentile
  of the validation negatives), the rule of the zero-label references, and saves its validation scores.
* Event F1 is the harmonic mean of event recall and window precision (Section 3 of the article) in every record;
  false alarms are judged with the same tolerance as detections (metrics.event_metrics). VUS-PR is recorded.
* New models: tabicl, devnet, deepsad (supervised); pca_spe, usad, gdn, chronos, always_on (zero-label); feature
  variants tabpfn_v1_node / hgb_node (the 17 node features of every point, flattened) and gnn_process5 (the GNN with
  the 5 window statistics only); hyper-parameter variants given as suffixes (gnn_process-b1, -b20, -h16, -h64,
  gnn_corr-kx0.5, -kx2, hgb-lr0.1-l15, hgb-nocw, tabpfn_v1-e16, tabpfn_v1-p50) and context-composition variants
  of TabPFN v1 (tabpfn_v1-pi0.02 ...: share of positive rows in the 1,000-row context).
"""
import argparse
import json
import os
import time
import warnings
import numpy as np
import torch
from config import WORK, RESULTS, SEEDS, N_NORMAL_TRAIN
from metrics import best_f1_threshold, window_metrics, event_metrics, vus_pr
from models import (GNNClassifier, train_classifier, score_classifier, n_params, make_forecast_samples, make_hgb,
                    make_iforest, Timer, train_devnet, score_devnet, train_deepsad, score_deepsad, PCASPE, train_usad, GDN,
                    train_forecaster, forecast_errors)

CLIP = 10.0
NORMAL, POOL, EVAL = 0, 1, 2
VAL_FRAC = 0.2
BLOCK_WINDOWS = 20            # negative windows: blocks of 20 consecutive windows (10 min at 1 Hz, 2 h at 1 min)
K_CORR = {"hai": 8, "skab": 3, "smartfarm": 4, "wdsevent": 3, "gecco": 3}
warnings.filterwarnings("ignore")


def load(name, out=None):
    d = np.load(WORK / f"{name}_windows.npz", allow_pickle=True)
    g = np.load(WORK / f"{name}_graphs.npz", allow_pickle=True)
    ev = json.load(open(WORK / f"{name}_events.json"))
    segs = ev["segments"]
    events = {s["name"]: [tuple(e) for e in ev["events"][s["name"]]] for s in segs}
    eval_events = [e for s in segs if s["role"] == "eval" for e in events[s["name"]]]
    tm = ev.get("time", dict(dt_s=1, bin_s=5, win_s=60, hop_s=30))
    out = out or name
    bin_s = int(tm.get("bin_s", int(tm["win_s"]) // 12))
    return dict(name=name, base=name.split("_")[0], tab=np.clip(d["tab"], -CLIP, CLIP), node=np.clip(d["node"], -CLIP, CLIP),
                y=d["y"], frac=d["frac"], split=d["split"], t0=d["t0"], event=d["event"], seg=d["seg"], sbin=d["sbin"],
                cols=[str(c) for c in d["cols"]], graphs={k: g[k] for k in g.files if k not in ("cols", "absC")},
                events=events, eval_events=eval_events, segments=segs, win_s=int(tm["win_s"]), hop_s=int(tm["hop_s"]),
                bin_s=bin_s, win_bins=int(tm["win_s"]) // bin_s, hop_bins=int(tm["hop_s"]) // bin_s,
                # event tolerance: the window length of the main protocol (12 bins); the window-length variants
                # of datasets_prep.py --win keep it, so that only the window changes
                tol_s=int(tm.get("tol_s", tm["win_s"])),
                resdir=RESULTS / out, scores=RESULTS / out / "scores")


def normal_pool(D):
    """Normal windows for training: the normal-only records if the dataset has them, otherwise
    the label-clean windows of the labelled pool."""
    idx = np.where(D["split"] == NORMAL)[0]
    if len(idx) == 0:
        idx = np.where((D["split"] == POOL) & (D["y"] == 0))[0]
    return idx


# ------------------------------------------------------------------ labelled table and validation split
def _overlaps(D, a_idx, b_idx):
    """Boolean mask over a_idx: window shares samples with some window of b_idx in the same record."""
    out = np.zeros(len(a_idx), bool)
    if len(b_idx) == 0:
        return out
    for s in np.unique(D["seg"][a_idx]):
        ma = D["seg"][a_idx] == s
        vb = np.sort(D["sbin"][b_idx][D["seg"][b_idx] == s])
        if len(vb) == 0:
            continue
        sa = D["sbin"][a_idx][ma]
        j = np.clip(np.searchsorted(vb, sa), 1, len(vb) - 1) if len(vb) > 1 else np.zeros(len(sa), int)
        near = np.minimum(np.abs(vb[j] - sa), np.abs(vb[np.maximum(j - 1, 0)] - sa))
        out[np.where(ma)[0]] = near < D["win_bins"]
    return out


def make_table(D, k, seed):
    rng = np.random.RandomState(1000 + seed)
    pool = np.where(D["split"] == POOL)[0]
    normal = np.where(D["split"] == NORMAL)[0]
    pool_events = sorted(set(D["event"][pool][D["y"][pool] == 1].tolist()))
    chosen = rng.choice(pool_events, size=k, replace=False)
    pos = pool[(D["y"][pool] == 1) & np.isin(D["event"][pool], chosen)]
    for _ in range(100):
        # a draw whose positives cannot be split into training and validation is replaced by the next draw of the
        # same seed (never happens with 12-bin windows; a short event can be left with one positive window otherwise)
        if len(pos) >= 2:
            break
        chosen = rng.choice(pool_events, size=k, replace=False)
        pos = pool[(D["y"][pool] == 1) & np.isin(D["event"][pool], chosen)]
    neg_pool = pool[D["y"][pool] == 0]
    neg_train = rng.choice(normal, size=min(N_NORMAL_TRAIN, len(normal)), replace=False) if len(normal) else np.array([], int)
    idx = np.concatenate([pos, neg_pool, neg_train])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg_pool) + len(neg_train))]).astype(int)
    # ---- event-grouped, time-blocked split with a purge (v0.5)
    rs = np.random.RandomState(2000 + seed)
    val = np.zeros(len(idx), bool)
    ev = D["event"][idx]
    if k >= 2:
        n_val_ev = max(1, int(round(VAL_FRAC * k)))
        val_events = rs.choice(np.asarray(chosen), size=n_val_ev, replace=False)
        val[:len(pos)] = np.isin(ev[:len(pos)], val_events)
    else:
        order = np.argsort(D["t0"][pos], kind="stable")
        n_val = max(1, int(round(VAL_FRAC * len(pos))))
        val[order[-n_val:]] = True
    neg = np.arange(len(pos), len(idx))
    blk = D["seg"][idx[neg]].astype(np.int64) * 10_000_000 + D["sbin"][idx[neg]] // (BLOCK_WINDOWS * D["hop_bins"])
    ublk = np.unique(blk)
    vb = rs.choice(ublk, size=max(1, int(round(VAL_FRAC * len(ublk)))), replace=False)
    val[neg] = np.isin(blk, vb)
    tr = np.where(~val)[0]; va = np.where(val)[0]
    # purge: training windows that share samples with validation windows of the same record
    drop = _overlaps(D, idx[tr], idx[va])
    relaxed = False
    if y[tr][~drop].sum() == 0:            # never leave the training split without a positive window
        drop &= y[tr] == 0; relaxed = True
    n_purged = int(drop.sum()); tr = tr[~drop]
    return dict(idx=idx, y=y, tr=tr, va=va, chosen=[int(c) for c in chosen], n_pos=int(len(pos)),
                n_pool_events=len(pool_events), n_val_events=int(len(set(ev[va][y[va] == 1].tolist()))),
                n_purged=n_purged, purge_relaxed=relaxed)


def features(D, kind, idx):
    if kind == "tab":
        return D["tab"][idx]
    if kind == "node":
        return D["node"][idx].reshape(len(idx), -1)
    raise ValueError(kind)


def latency(fn, x_single, x_batch, n_single=30):
    ts = []
    for _ in range(n_single):
        t = time.perf_counter(); fn(x_single); ts.append(time.perf_counter() - t)
    t = time.perf_counter(); fn(x_batch); tb = (time.perf_counter() - t) / len(x_batch)
    return float(np.median(ts) * 1000), float(tb * 1000)


# ------------------------------------------------------------------ evaluation
def evaluate(D, s_test, thr, test_idx, vus=True):
    """Window metrics on the unambiguous evaluation windows (and VUS-PR on the whole time-ordered evaluation series);
    event metrics per evaluation segment, pooled. Event F1 = harmonic mean of event recall and window precision."""
    y = D["y"][test_idx]; t0 = D["t0"][test_idx]; frac = D["frac"][test_idx]; seg = D["seg"][test_idx]
    wm = window_metrics(y, s_test, thr)
    if vus:
        try:
            wm["vus_pr"], wm["vus_roc"] = vus_pr((frac > 0).astype(int), s_test, sliding=2)
        except Exception as e:                       # constant scores (always-on reference)
            wm["vus_pr"], wm["vus_roc"] = float("nan"), float("nan")
    tot = dict(detected=0, n_events=0, flagged=0, flagged_true=0, fa_eps=0, normal_h=0.0); delays = []; per_event = []
    for si in np.unique(seg):
        m = seg == si
        sname = D["segments"][[s["idx"] for s in D["segments"]].index(int(si))]["name"]
        em, pe = event_metrics(s_test[m], thr, t0[m], frac[m], D["events"][sname], win_s=D["win_s"], hop_s=D["hop_s"], tol_s=D["tol_s"])
        tot["detected"] += em["n_detected"]; tot["n_events"] += em["n_events"]; tot["flagged"] += em["n_flagged"]
        tot["flagged_true"] += int(round(em["event_precision"] * em["n_flagged"])); tot["fa_eps"] += em["false_alarm_episodes"]
        tot["normal_h"] += float((frac[m] == 0).sum()) * D["hop_s"] / 3600.0
        delays += [d for _, h, d in pe if h and not np.isnan(d)]; per_event += pe
    rec = tot["detected"] / max(tot["n_events"], 1); prec_ov = tot["flagged_true"] / max(tot["flagged"], 1)
    prec_w = wm["precision"]
    em = dict(event_recall=rec, window_precision=prec_w, event_f1=2 * prec_w * rec / max(prec_w + rec, 1e-12),
              credited_precision=prec_ov, event_f1_credited=2 * prec_ov * rec / max(prec_ov + rec, 1e-12),
              n_events=tot["n_events"], n_detected=tot["detected"], false_alarm_episodes=tot["fa_eps"],
              normal_hours=tot["normal_h"], fa_per_hour=tot["fa_eps"] / max(tot["normal_h"], 1e-9), n_flagged=tot["flagged"],
              mean_delay_s=float(np.mean(delays)) if delays else np.nan,
              median_delay_s=float(np.median(delays)) if delays else np.nan)
    return wm, em, per_event


def compact(wm, em):
    return dict(precision=wm["precision"], recall=wm["recall"], f1=wm["f1"], event_recall=em["event_recall"],
                event_f1=em["event_f1"], fa_per_hour=em["fa_per_hour"], false_alarm_episodes=em["false_alarm_episodes"],
                mean_delay_s=em["mean_delay_s"])


def record(D, rec):
    D["resdir"].mkdir(parents=True, exist_ok=True)
    with open(D["resdir"] / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def _pe(per_event):
    return [(int(e), bool(h), None if np.isnan(dl) else float(dl)) for e, h, dl in per_event]


def finish(D, rec, m, k, seed, s_va, yva, s_te, test_idx):
    thr, f1_va = best_f1_threshold(yva, s_va)
    wm, em, per_event = evaluate(D, s_te, thr, test_idx)
    # second operating point: 1 % false-alarm budget on held-out normal data (the validation negatives)
    neg = s_va[yva == 0]
    thr_n = float(np.percentile(neg, 99.0)) if len(neg) >= 20 else float("nan")
    alt = None
    if np.isfinite(thr_n):
        wm2, em2, pe2 = evaluate(D, s_te, thr_n, test_idx, vus=False)
        alt = compact(wm2, em2); alt["per_event"] = _pe(pe2)
    rec.update(thr=thr, val_f1=f1_va, thr_normal_budget=thr_n, window=wm, event=em, at_normal_budget=alt,
               per_event=_pe(per_event))
    D["scores"].mkdir(parents=True, exist_ok=True)
    np.save(D["scores"] / f"{m}_k{k}_s{seed}.npy", s_te.astype(np.float32))
    np.savez_compressed(D["scores"] / f"{m}_k{k}_s{seed}_val.npz", s=s_va.astype(np.float32), y=yva.astype(np.int8))
    record(D, rec)
    print(f"[{D['name']} {m} k={k} seed={seed}] AUROC {wm['auroc']:.3f} AUC-PR {wm['auc_pr']:.3f} VUS-PR {wm.get('vus_pr', np.nan):.3f} "
          f"F1 {wm['f1']:.3f} evR {em['event_recall']:.2f} evF1 {em['event_f1']:.2f} FA/h {em['fa_per_hour']:.2f} "
          f"train {rec.get('train_s', 0):.0f}s", flush=True)


# ------------------------------------------------------------------ supervised models
def _parse(m):
    """'gnn_process-b20-h64' -> ('gnn_process', {'b': '20', 'h': '64'}); 'gnn_corr-kx0.5' -> {'k': '0.5'};
    'hgb-lr0.1-l15' -> {'lr': '0.1', 'l': '15'}; 'hgb-nocw' -> {'nocw': ''}; 'tabpfn_v1-pi0.02' -> {'pi': '0.02'}"""
    parts = m.split("-")
    opts = {}
    for p in parts[1:]:
        i = 0
        while i < len(p) and p[i].isalpha():
            i += 1
        key, val = p[:i], p[i:]
        opts["k" if key == "kx" else key] = val
    return parts[0], opts


def fit_tabpfn_v1(D, Xtr, ytr, Xva, Xte, seed, opts):
    from sklearn.decomposition import PCA
    from tabpfn import TabPFNClassifier
    rng = np.random.RandomState(seed)
    max_pca = int(opts.get("p", 100)); n_ens = int(opts.get("e", 4))
    n_comp = min(max_pca, Xtr.shape[1], len(Xtr) - 1)
    pca = PCA(n_components=n_comp, random_state=seed).fit(Xtr)
    Xtr_p, Xva_p, Xte_p = pca.transform(Xtr), pca.transform(Xva), pca.transform(Xte)
    posi = np.where(ytr == 1)[0]; negi = np.where(ytr == 0)[0]
    if "pi" in opts:                       # context with a given share of positive rows (density test of Section 8.1)
        pi = float(opts["pi"]); n_ctx = min(1000, len(posi) + len(negi))
        n_pos = min(len(posi), max(1, int(round(pi * n_ctx))))
        n_neg = min(len(negi), int(round(n_pos * (1 - pi) / pi)), 1000 - n_pos)
        keep = np.concatenate([rng.choice(posi, n_pos, replace=False), rng.choice(negi, n_neg, replace=False)])
    else:
        keep = np.concatenate([posi, rng.choice(negi, size=min(max(0, 1000 - len(posi)), len(negi)), replace=False)])
    rng.shuffle(keep)
    clf = TabPFNClassifier(device="cpu", N_ensemble_configurations=n_ens, seed=seed, batch_size_inference=64)
    with Timer() as tt:
        clf.fit(Xtr_p[keep], ytr[keep])
    with Timer() as tp:
        s_te = clf.predict_proba(Xte_p)[:, 1]
    s_va = clf.predict_proba(Xva_p)[:, 1]
    info = dict(train_s=tt.dt, params=None, n_ctx=int(len(keep)), n_pca=int(n_comp), n_ens=n_ens,
                ctx_pos_share=float(ytr[keep].mean()), lat_single_ms=float("nan"), lat_batch_ms=tp.dt / len(Xte_p) * 1000)
    return s_va, s_te, info


def fit_tabpfn_current(D, m, Xtr, ytr, Xva, Xte, seed):
    # current TabPFN package (separate venv made by ../setup_tabpfn_current.sh): m = tabpfn_v2 | tabpfn_v2.5 | ...
    import tabpfn
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    from sklearn.decomposition import PCA
    version = m.split("_", 1)[1]
    max_feat = int(os.environ.get("TABPFN_MAX_FEATURES", "500"))
    max_ctx = int(os.environ.get("TABPFN_MAX_CONTEXT", "10000"))
    n_est = os.environ.get("TABPFN_N_ESTIMATORS", "auto")
    n_est = n_est if n_est == "auto" else int(n_est)
    rng = np.random.RandomState(seed)
    Xtr_c, Xva_c, Xte_c, n_comp = Xtr, Xva, Xte, None
    if Xtr.shape[1] > max_feat:
        n_comp = min(max_feat, len(Xtr) - 1)
        pca = PCA(n_components=n_comp, random_state=seed).fit(Xtr)
        Xtr_c, Xva_c, Xte_c = pca.transform(Xtr), pca.transform(Xva), pca.transform(Xte)
    posi = np.where(ytr == 1)[0]; negi = np.where(ytr == 0)[0]
    keep = np.concatenate([posi, rng.choice(negi, size=min(max(0, max_ctx - len(posi)), len(negi)), replace=False)])
    rng.shuffle(keep)
    kw = dict(device="cpu", ignore_pretraining_limits=True, random_state=seed)
    if n_est != "auto":
        kw["n_estimators"] = n_est
    clf = TabPFNClassifier.create_default_for_version(ModelVersion(version), **kw)
    with Timer() as tt:
        clf.fit(Xtr_c[keep], ytr[keep])
    with Timer() as tp:
        s_te = clf.predict_proba(Xte_c)[:, 1]
    s_va = clf.predict_proba(Xva_c)[:, 1]
    info = dict(train_s=tt.dt, params=None, n_ctx=int(len(keep)), n_feat=int(Xtr_c.shape[1]),
                n_pca=None if n_comp is None else int(n_comp), tabpfn_version=version, tabpfn_package=tabpfn.__version__,
                n_estimators=str(n_est), predict_s=tp.dt, lat_single_ms=float("nan"), lat_batch_ms=tp.dt / len(Xte_c) * 1000)
    if (max_feat, max_ctx, str(n_est)) != (500, 10000, "auto"):
        info["model"] = f"{m}-p{max_feat}-c{max_ctx}-e{n_est}"
    return s_va, s_te, info


def fit_tabicl(D, Xtr, ytr, Xva, Xte, seed):
    import inspect
    import tabicl
    from tabicl import TabICLClassifier
    n_est = int(os.environ.get("TABICL_N_ESTIMATORS", "4"))
    max_ctx = int(os.environ.get("TABICL_MAX_CONTEXT", "10000"))
    rng = np.random.RandomState(seed)
    posi = np.where(ytr == 1)[0]; negi = np.where(ytr == 0)[0]
    keep = np.concatenate([posi, rng.choice(negi, size=min(max(0, max_ctx - len(posi)), len(negi)), replace=False)])
    rng.shuffle(keep)
    sig = inspect.signature(TabICLClassifier.__init__).parameters
    # batch_size: ensemble members processed together; the column-embedding tensor (members x rows x columns x 128)
    # is the memory bottleneck, so HAI (430 columns) runs one member at a time (ci/run_task.sh sets TABICL_BATCH=1)
    # kv_cache: the context (training split) is encoded once at fit time instead of once per call; TabICL's queries attend
    # only to training rows (inducing points and in-context learning), so the predictions do not change. Used on the two
    # largest tables (HAI, GECCO 2018; ci/run_task.sh sets TABICL_KV_CACHE=kv).
    kvc = os.environ.get("TABICL_KV_CACHE", "")
    kw = {k: v for k, v in dict(n_estimators=n_est, random_state=seed, device="cpu", verbose=False,
                                batch_size=int(os.environ.get("TABICL_BATCH", "8")),
                                kv_cache=(kvc if kvc else False)).items() if k in sig}
    clf = TabICLClassifier(**kw)
    chunk = int(os.environ.get("TABICL_CHUNK", "1000"))
    pred = lambda X: np.concatenate([clf.predict_proba(X[j:j + chunk])[:, 1] for j in range(0, len(X), chunk)])
    with Timer() as tt:
        clf.fit(Xtr[keep], ytr[keep])
    with Timer() as tp:
        s_te = pred(Xte)                                             # queries in chunks: bounded memory
    s_va = pred(Xva)
    return s_va, s_te, dict(train_s=tt.dt, params=None, n_ctx=int(len(keep)), n_estimators=n_est, kv_cache=kvc or None,
                            tabicl_package=getattr(tabicl, "__version__", "?"), lat_single_ms=float("nan"),
                            lat_batch_ms=tp.dt / len(Xte) * 1000)


def fit_hgb(D, Xtr, ytr, Xva, Xte, seed, opts):
    from sklearn.ensemble import HistGradientBoostingClassifier
    if not opts:
        clf = make_hgb(seed)
    else:
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=float(opts.get("lr", 0.05)),
                                             max_leaf_nodes=int(opts.get("l", 31)), l2_regularization=1.0,
                                             class_weight=None if "nocw" in opts else "balanced",
                                             early_stopping=False, random_state=seed)
    with Timer() as tt:
        clf.fit(Xtr, ytr)
    s_va = clf.predict_proba(Xva)[:, 1]; s_te = clf.predict_proba(Xte)[:, 1]
    lat1, latb = latency(lambda x: clf.predict_proba(x), Xte[:1], Xte)
    return s_va, s_te, dict(train_s=tt.dt, params=int(sum(t.nodes.shape[0] for it in clf._predictors for t in it)),
                            lat_single_ms=lat1, lat_batch_ms=latb)


def fit_deep_tab(D, kind, Xtr, ytr, Xva, Xte, seed):
    with Timer() as tt:
        net = train_devnet(Xtr, ytr, seed=seed) if kind == "devnet" else train_deepsad(Xtr, ytr, seed=seed)
    sc = score_devnet if kind == "devnet" else score_deepsad
    s_va, s_te = sc(net, Xva), sc(net, Xte)
    lat1, latb = latency(lambda x: sc(net, x), Xte[:1], Xte)
    return s_va, s_te, dict(train_s=tt.dt, params=n_params(net), lat_single_ms=lat1, lat_batch_ms=latb)


def fit_gnn(D, m, base, opts, Xn_tr, ytr, Xn_va, yva, Xn_te, seed):
    gname = base.split("_", 1)[1]
    n_feat = 17
    if gname.endswith("5"):                      # 5 window statistics per point only (no bin means)
        gname = gname[:-1]; n_feat = 5
    if gname == "corr" and "k" in opts:          # correlation graph with another degree
        from datasets_prep import corr_graph
        kk = max(1, int(round(K_CORR[D["base"]] * float(opts["k"]))))
        A = corr_graph(D["name"], D["cols"], kk)
    else:
        A = D["graphs"][gname]
    hidden = int(opts.get("h", 32)); tau = float(opts.get("b", 5.0))
    Xtr_, Xva_, Xte_ = Xn_tr[:, :, :n_feat], Xn_va[:, :, :n_feat], Xn_te[:, :, :n_feat]
    torch.manual_seed(seed)                      # initialise from the draw's seed
    model = GNNClassifier(Xtr_.shape[1], Xtr_.shape[2], A, hidden=hidden, tau=tau)
    with Timer() as tt:
        model, hist = train_classifier(model, Xtr_, ytr, Xva_, yva, seed=seed)
    s_va, _ = score_classifier(model, Xva_)
    s_te, node_te = score_classifier(model, Xte_)
    with torch.no_grad():
        lat1, latb = latency(lambda x: model(torch.as_tensor(x)), Xte_[:1], Xte_)
    info = dict(train_s=tt.dt, params=n_params(model), epochs=len(hist), lat_single_ms=lat1, lat_batch_ms=latb,
                n_edges=int(np.asarray(A).sum() // 2))
    return s_va, s_te, info, node_te


def run_supervised(D, models, budgets, seeds):
    test_idx = np.where(D["split"] == EVAL)[0]
    for k in budgets:
        for seed in seeds:
            T = make_table(D, k, seed)
            idx, y, tr, va = T["idx"], T["y"], T["tr"], T["va"]
            ytr, yva = y[tr], y[va]
            base_rec = dict(k=k, seed=seed, n_train=int(len(tr)), n_train_pos=int(ytr.sum()), n_val=int(len(va)),
                            n_val_pos=int(yva.sum()), n_val_events=T["n_val_events"], n_purged=T["n_purged"],
                            purge_relaxed=T["purge_relaxed"], chosen_events=T["chosen"])
            for m in models:
                base, opts = _parse(m)
                rec = dict(model=m, **base_rec)
                kind = "node" if base.endswith("_node") else "tab"
                if base.startswith("gnn_"):
                    s_va, s_te, info, node_te = fit_gnn(D, m, base, opts, D["node"][idx[tr]], ytr, D["node"][idx[va]], yva,
                                                        D["node"][test_idx], seed)
                    if m == "gnn_process":
                        D["scores"].mkdir(parents=True, exist_ok=True)
                        np.save(D["scores"] / f"{m}_k{k}_s{seed}_nodes.npy", node_te.astype(np.float16))
                else:
                    Xtr, Xva, Xte = features(D, kind, idx[tr]), features(D, kind, idx[va]), features(D, kind, test_idx)
                    if base in ("tabpfn_v1", "tabpfn_v1_node"):
                        s_va, s_te, info = fit_tabpfn_v1(D, Xtr, ytr, Xva, Xte, seed, opts)
                    elif base.startswith("tabpfn_"):
                        s_va, s_te, info = fit_tabpfn_current(D, m, Xtr, ytr, Xva, Xte, seed)
                    elif base == "tabicl":
                        s_va, s_te, info = fit_tabicl(D, Xtr, ytr, Xva, Xte, seed)
                    elif base in ("hgb", "hgb_node"):
                        s_va, s_te, info = fit_hgb(D, Xtr, ytr, Xva, Xte, seed, opts)
                    elif base in ("devnet", "deepsad"):
                        s_va, s_te, info = fit_deep_tab(D, base, Xtr, ytr, Xva, Xte, seed)
                    else:
                        raise ValueError(m)
                name = info.pop("model", m)
                rec["model"] = name
                rec.update(info)
                finish(D, rec, name, k, seed, s_va, yva, s_te, test_idx)


# ------------------------------------------------------------------ zero-label references
def _segname(D, i):
    return D["segments"][[s["idx"] for s in D["segments"]].index(int(D["seg"][i]))]["name"]


def run_zero_label(D, models, seeds):
    test_idx = np.where(D["split"] == EVAL)[0]
    normal = normal_pool(D)
    n_cal = max(1, int(0.2 * len(normal))); fit_idx, cal_idx = normal[:-n_cal], normal[-n_cal:]
    bins = np.load(WORK / f"{D['name']}_bins.npz")
    has_normal = (D["split"] == NORMAL).any()
    train_segs = [s for s in D["segments"] if s["role"] == ("normal" if has_normal else "pool")]
    WB = D["win_bins"]
    for seed in seeds:
        for m in models:
            if m in ("chronos", "always_on") and seed != seeds[0]:
                continue                                         # deterministic: one run
            rec = dict(model=m, k=0, seed=seed)
            thr = None
            if m == "iforest":
                clf = make_iforest(seed)
                with Timer() as tt:
                    clf.fit(D["tab"][fit_idx])
                s_cal = -clf.score_samples(D["tab"][cal_idx]); s_te = -clf.score_samples(D["tab"][test_idx])
                lat1, latb = latency(lambda x: clf.score_samples(x), D["tab"][test_idx][:1], D["tab"][test_idx])
                rec.update(train_s=tt.dt, params=None)
            elif m == "pca_spe":
                pc = PCASPE()
                with Timer() as tt:
                    pc.fit(D["tab"][fit_idx])
                s_cal = pc.score(D["tab"][cal_idx]); s_te = pc.score(D["tab"][test_idx])
                lat1, latb = latency(lambda x: pc.score(x), D["tab"][test_idx][:1], D["tab"][test_idx])
                rec.update(train_s=tt.dt, params=int(pc.pca.components_.size), n_components=int(pc.pca.n_components_))
            elif m == "usad":
                Xw = lambda ii: D["node"][ii][:, :, 5:].reshape(len(ii), -1)
                rng = np.random.RandomState(seed)
                fi = fit_idx if len(fit_idx) <= 20000 else rng.choice(fit_idx, 20000, replace=False)
                with Timer() as tt:
                    net = train_usad(Xw(fi), seed=seed, epochs=30 if len(fi) <= 5000 else 10)
                s_cal = net.score(Xw(cal_idx)); s_te = net.score(Xw(test_idx))
                lat1, latb = latency(lambda x: net.score(x), Xw(test_idx[:1]), Xw(test_idx))
                rec.update(train_s=tt.dt, params=n_params(net))
            elif m == "gdn":
                W = 12
                Xs, Ys = [], []
                for s in train_segs:                     # forecasting samples from the training records,
                    b = np.clip(bins[s["name"]], -CLIP, CLIP); fr = bins[s["name"] + "__frac"]
                    X, Y = make_forecast_samples(b, W)   # dropping any sample that touches an anomalous or unscored bin
                    ok = np.array([fr[i:i + W + 1].max() == 0 and fr[i:i + W + 1].min() == 0 for i in range(len(X))])
                    Xs.append(X[ok]); Ys.append(Y[ok])
                Xf, Yf = np.concatenate(Xs), np.concatenate(Ys)
                n_calf = max(50, int(0.2 * len(Xf))); Xtr, Ytr, Xc, Yc = Xf[:-n_calf], Yf[:-n_calf], Xf[-n_calf:], Yf[-n_calf:]
                N = Xf.shape[1]
                torch.manual_seed(seed)
                model = GDN(N, W=W, topk=15 if N > 50 else max(3, N // 4))
                with Timer() as tt:
                    model = train_forecaster(model, Xtr, Ytr, seed=seed, epochs=8 if len(Xtr) > 20000 else 25)
                Ec = forecast_errors(model, Xc, Yc); med = np.median(Ec, 0); iqr = np.subtract(*np.percentile(Ec, [75, 25], 0)) + 1e-3
                cache = {}

                def bin_scores(sname):
                    if sname not in cache:
                        b = np.clip(bins[sname], -CLIP, CLIP); Xb, Yb = make_forecast_samples(b, W)
                        E = (np.abs(forecast_errors(model, Xb, Yb) - med) / iqr).max(1)
                        E = np.convolve(E, np.ones(3) / 3, mode="same")          # GDN's moving-average smoothing
                        cache[sname] = np.concatenate([np.zeros(W), E])
                    return cache[sname]

                def window_scores(idx):
                    return np.array([bin_scores(_segname(D, i))[int(D["sbin"][i]):int(D["sbin"][i]) + WB].max() for i in idx])

                s_te = window_scores(test_idx); s_cal = window_scores(cal_idx)
                x1 = torch.as_tensor(Xf[:1]); xb = torch.as_tensor(Xf[:min(len(Xf), len(test_idx))])
                with torch.no_grad():
                    lat1, latb = latency(lambda x: model(x), x1, xb)
                rec.update(train_s=tt.dt, params=n_params(model), topk=int(model.topk))
            elif m == "chronos":
                s_te, s_cal, info = chronos_scores(D, bins, test_idx, cal_idx)
                lat1, latb = info.pop("lat_single_ms"), info.pop("lat_batch_ms")
                rec.update(info)
            elif m == "always_on":
                s_te = np.ones(len(test_idx)); s_cal = np.ones(len(cal_idx)); thr = 0.5
                lat1, latb = 0.0, 0.0
                rec.update(train_s=0.0, params=0)
            else:
                raise ValueError(m)
            if thr is None:
                thr = float(np.percentile(s_cal, 99.0))
            rec.update(lat_single_ms=lat1, lat_batch_ms=latb)
            wm, em, per_event = evaluate(D, s_te, thr, test_idx)
            rec.update(thr=thr, window=wm, event=em, per_event=_pe(per_event))
            D["scores"].mkdir(parents=True, exist_ok=True)
            np.save(D["scores"] / f"{m}_k0_s{seed}.npy", np.asarray(s_te, np.float32))
            record(D, rec)
            print(f"[{D['name']} {m} zero-label seed={seed}] AUROC {wm['auroc']:.3f} AUC-PR {wm['auc_pr']:.3f} "
                  f"VUS-PR {wm.get('vus_pr', np.nan):.3f} F1 {wm['f1']:.3f} evR {em['event_recall']:.2f} evF1 {em['event_f1']:.2f} "
                  f"FA/h {em['fa_per_hour']:.2f} train {rec.get('train_s', 0):.0f}s", flush=True)


def chronos_scores(D, bins, test_idx, cal_idx, ctx_bins=64, max_cal=2000, batch=2048):
    """Zero-shot forecasting with Chronos-Bolt (Ansari et al., 2024; amazon/chronos-bolt-small): every point of every
    window is forecast from the ctx_bins bins that precede the window (univariate, per point); the error of each forecast
    step is normalised per point and step by the median and IQR of the errors on held-out normal windows; the window
    score is the maximum over points of the mean normalised error over the window."""
    from chronos import BaseChronosPipeline
    model_id = os.environ.get("CHRONOS_MODEL", "amazon/chronos-bolt-small")
    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu", torch_dtype=torch.float32)
    WB = D["win_bins"]
    rng = np.random.RandomState(0)
    cal = cal_idx if len(cal_idx) <= max_cal else np.sort(rng.choice(cal_idx, max_cal, replace=False))

    seg_bins = {}

    def seg_b(i):
        n = _segname(D, i)
        if n not in seg_bins:                                         # one clipped copy per record (not per window)
            seg_bins[n] = np.clip(bins[n], -CLIP, CLIP).astype(np.float32)
        return seg_bins[n]

    def errors(idx, chunk=256):
        out = []
        for a in range(0, len(idx), chunk):                           # windows in chunks: bounded memory
            ctxs, tgts = [], []
            for i in idx[a:a + chunk]:
                b = seg_b(i); st = int(D["sbin"][i])
                c = b[max(0, st - ctx_bins):st]
                if len(c) < 2:
                    c = b[st:st + 2]
                if len(c) < ctx_bins:                                 # left-pad with the first value
                    c = np.concatenate([np.repeat(c[:1], ctx_bins - len(c), 0), c], 0)
                ctxs.append(np.array(c.T)); tgts.append(np.array(b[st:st + WB].T))   # copies, [N, ctx], [N, WB]
            C = np.stack(ctxs).reshape(-1, ctx_bins).astype(np.float32); Y = np.stack(tgts).reshape(-1, WB)
            preds = []
            for j in range(0, len(C), batch):
                with torch.no_grad():
                    q, mean = pipe.predict_quantiles(torch.as_tensor(C[j:j + batch]), prediction_length=WB, quantile_levels=[0.5])
                preds.append(q[..., 0].numpy())
            P = np.concatenate(preds)
            out.append(np.abs(P - Y).reshape(len(ctxs), -1, WB))     # [n, N, WB]
        return np.concatenate(out)

    with Timer() as tc:
        Ec = errors(cal)
    med = np.median(Ec, 0); iqr = np.subtract(*np.percentile(Ec, [75, 25], 0)) + 1e-3
    s_cal = (np.abs(Ec - med) / iqr).mean(2).max(1)
    with Timer() as tp:
        Et = errors(test_idx)
    s_te = (np.abs(Et - med) / iqr).mean(2).max(1)
    t = time.perf_counter(); errors(test_idx[:1]); lat1 = (time.perf_counter() - t) * 1000
    n_par = sum(p.numel() for p in pipe.model.parameters()) if hasattr(pipe, "model") else None
    return s_te, s_cal, dict(train_s=0.0, calib_s=tc.dt, params=n_par, chronos_model=model_id, ctx_bins=ctx_bins,
                             lat_single_ms=lat1, lat_batch_ms=tp.dt / len(test_idx) * 1000)


def write_event_meta(D):
    """Affected channel (largest shift from the ten minutes before the event) and duration per event."""
    from collections import Counter
    bins = np.load(WORK / f"{D['name']}_bins.npz")
    meta = {}
    for s in D["segments"]:
        if s["role"] not in ("pool", "eval"):
            continue
        b = bins[s["name"]]; first_t = int(D["t0"][np.where(D["seg"] == s["idx"])[0][0]]) if (D["seg"] == s["idx"]).any() else None
        bs = D["bin_s"]                                             # bin length in seconds
        for (eid, es, ee) in D["events"][s["name"]]:
            b0, b1 = (es - first_t) // bs, (ee - first_t) // bs + 1
            pre = b[max(0, b0 - 120):b0]
            if len(pre) < 6:
                pre = b[max(0, b1):b1 + 120] if b1 + 6 < len(b) else b[:max(6, b0)]
            dev = np.abs(b[b0:b1].mean(0) - pre.mean(0))
            top = int(np.argmax(dev)); col = D["cols"][top]
            proc = ("P1" if col.startswith("x10") else col.split("_")[0]) if D["base"] == "hai" else s.get("type", "")
            meta[int(eid)] = dict(segment=s["name"], role=s["role"], start=int(es), end=int(ee), duration_s=int(ee - es + 1),
                                  top_channel=col, top_dev=float(dev[top]), process=proc, type=s.get("type", ""))
    D["resdir"].mkdir(parents=True, exist_ok=True)
    json.dump(meta, open(D["resdir"] / "event_meta.json", "w"), indent=1)
    print(D["name"], "events:", len(meta), "| eval affected:", Counter(m["top_channel"] for m in meta.values() if m["role"] == "eval").most_common(6))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", default="hgb,gnn_process,gnn_corr,gnn_none")
    ap.add_argument("--budgets", default="1,2,4,7,14")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--zero", default="")
    ap.add_argument("--event_meta", action="store_true")
    ap.add_argument("--out", default=None, help="results folder name (default: the dataset name)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    D = load(a.dataset, a.out)
    if a.event_meta:
        write_event_meta(D)
    seeds = [int(s) for s in a.seeds.split(",") if s]
    if a.zero:
        run_zero_label(D, a.zero.split(","), seeds)
    if a.models:
        pool = np.where(D["split"] == POOL)[0]
        n_pool = len(set(D["event"][pool][D["y"][pool] == 1].tolist()))      # labelled events with >= 1 positive window
        budgets = sorted({min(int(b), n_pool) for b in a.budgets.split(",") if b})   # the full budget is all of them
        run_supervised(D, [m for m in a.models.split(",") if m], budgets, seeds)
