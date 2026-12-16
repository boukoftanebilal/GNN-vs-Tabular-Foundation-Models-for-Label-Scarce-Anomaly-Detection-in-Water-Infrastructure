"""Clean cost pass (v0.5): every model is fitted and timed in its own process, alone on the runner, at the full budget
(first label draw) or on the normal pool (zero-label references). Records the fitting time, the median latency of
scoring one window (30 calls; 5 calls for the foundation models, whose single call takes seconds), the per-window cost
of scoring the evaluation period in one batch (at most 2,000 windows for the foundation models), the peak resident
memory of the process and the model size. All models are timed on the same runner type.

    python timing_v05.py <dataset> <model> [<python of the venv>]      # one model, one process  -> results/<ds>/timing_v05.jsonl
    python timing_v05.py <dataset> --all                               # every model of the article, one process each
"""
import json
import os
import resource
import subprocess
import sys
import time
import numpy as np

FOUNDATION = ("tabpfn_v1", "tabpfn_v2", "tabicl", "chronos")
MODELS = [("tabpfn_v1", "../v1env/bin/python"), ("tabpfn_v2", "../curenv/bin/python"), ("tabicl", sys.executable),
          ("hgb", sys.executable), ("devnet", sys.executable), ("deepsad", sys.executable), ("gnn_process", sys.executable),
          ("iforest", sys.executable), ("pca_spe", sys.executable), ("usad", sys.executable), ("gdn", sys.executable),
          ("chronos", sys.executable)]


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def one(ds, m):
    import torch
    torch.set_num_threads(2)
    import run_generic as R
    D = R.load(ds)
    test_idx = np.where(D["split"] == R.EVAL)[0]
    n_single = 5 if m.startswith(FOUNDATION) else 30
    nb = min(len(test_idx), 2000) if m.startswith(FOUNDATION) else len(test_idx)
    out = dict(dataset=ds, model=m, rss_before_mb=rss_mb())
    if m in ("iforest", "pca_spe", "usad", "gdn", "chronos"):
        # zero-label: fit on the normal pool exactly as in the sweep, then time window scoring
        t = time.perf_counter()
        D2 = dict(D); D2["resdir"] = R.RESULTS / "_timing" / ds; D2["scores"] = D2["resdir"] / "scores"
        R.run_zero_label(D2, [m], [0])
        out["fit_and_score_s"] = time.perf_counter() - t
        rec = [json.loads(l) for l in open(D2["resdir"] / "runs.jsonl")][-1]
        out.update(lat_single_ms=rec["lat_single_ms"], lat_batch_ms=rec["lat_batch_ms"], params=rec.get("params"),
                   train_s=rec.get("train_s"))
    else:
        pool = np.where(D["split"] == R.POOL)[0]
        k = len(set(D["event"][pool][D["y"][pool] == 1].tolist()))
        T = R.make_table(D, k, 0); idx, y, tr, va = T["idx"], T["y"], T["tr"], T["va"]
        ytr = y[tr]
        if m.startswith("gnn_"):
            import torch
            from models import GNNClassifier, train_classifier, n_params
            Xtr, Xva, Xte = D["node"][idx[tr]], D["node"][idx[va]], D["node"][test_idx]
            torch.manual_seed(0)
            model = GNNClassifier(Xtr.shape[1], Xtr.shape[2], D["graphs"]["process"])
            t = time.perf_counter(); model, hist = train_classifier(model, Xtr, ytr, Xva, y[va], seed=0); fit_s = time.perf_counter() - t
            model.eval()
            fn = lambda x: model(torch.as_tensor(x))
            size = dict(params=n_params(model))
        else:
            Xtr, Xva, Xte = D["tab"][idx[tr]], D["tab"][idx[va]], D["tab"][test_idx]
            if m == "hgb":
                from models import make_hgb
                clf = make_hgb(0); t = time.perf_counter(); clf.fit(Xtr, ytr); fit_s = time.perf_counter() - t
                fn = lambda x: clf.predict_proba(x)
                size = dict(params=int(sum(tt.nodes.shape[0] for it in clf._predictors for tt in it)))
            elif m in ("devnet", "deepsad"):
                from models import train_devnet, train_deepsad, score_devnet, score_deepsad, n_params
                t = time.perf_counter()
                net = train_devnet(Xtr, ytr, seed=0) if m == "devnet" else train_deepsad(Xtr, ytr, seed=0)
                fit_s = time.perf_counter() - t
                sc = score_devnet if m == "devnet" else score_deepsad
                fn = lambda x: sc(net, x); size = dict(params=n_params(net))
            elif m == "tabpfn_v1":
                from sklearn.decomposition import PCA
                from tabpfn import TabPFNClassifier
                rng = np.random.RandomState(0)
                n_comp = min(100, Xtr.shape[1], len(Xtr) - 1); pca = PCA(n_components=n_comp, random_state=0).fit(Xtr)
                posi = np.where(ytr == 1)[0]; negi = np.where(ytr == 0)[0]
                keep = np.concatenate([posi, rng.choice(negi, size=min(max(0, 1000 - len(posi)), len(negi)), replace=False)])
                clf = TabPFNClassifier(device="cpu", N_ensemble_configurations=4, seed=0, batch_size_inference=64)
                t = time.perf_counter(); clf.fit(pca.transform(Xtr)[keep], ytr[keep]); fit_s = time.perf_counter() - t
                fn = lambda x: clf.predict_proba(pca.transform(x))
                try:
                    size = dict(params=int(sum(p.numel() for p in clf.model[2].parameters())))
                except Exception:
                    size = dict(params=None)
            elif m == "tabpfn_v2":
                from sklearn.decomposition import PCA
                from tabpfn import TabPFNClassifier
                from tabpfn.constants import ModelVersion
                rng = np.random.RandomState(0)
                n_comp = min(100, Xtr.shape[1], len(Xtr) - 1)
                pca = PCA(n_components=n_comp, random_state=0).fit(Xtr) if Xtr.shape[1] > 100 else None
                tf = (lambda x: pca.transform(x)) if pca is not None else (lambda x: x)
                posi = np.where(ytr == 1)[0]; negi = np.where(ytr == 0)[0]
                keep = np.concatenate([posi, rng.choice(negi, size=min(max(0, 1000 - len(posi)), len(negi)), replace=False)])
                clf = TabPFNClassifier.create_default_for_version(ModelVersion("v2"), device="cpu", n_estimators=4,
                                                                   ignore_pretraining_limits=True, random_state=0)
                t = time.perf_counter(); clf.fit(tf(Xtr)[keep], ytr[keep]); fit_s = time.perf_counter() - t
                fn = lambda x: clf.predict_proba(tf(x))
                size = dict(params=None)
            elif m == "tabicl":
                import inspect
                from tabicl import TabICLClassifier
                sig = inspect.signature(TabICLClassifier.__init__).parameters
                clf = TabICLClassifier(**{k: v for k, v in dict(n_estimators=4, random_state=0, device="cpu", verbose=False,
                                                                 batch_size=int(os.environ.get("TABICL_BATCH", "8"))).items() if k in sig})
                t = time.perf_counter(); clf.fit(Xtr, ytr); fit_s = time.perf_counter() - t
                ch = int(os.environ.get("TABICL_CHUNK", "1000"))
                fn = lambda x: np.concatenate([clf.predict_proba(x[j:j + ch]) for j in range(0, len(x), ch)]); size = dict(params=None)
            else:
                raise ValueError(m)
        fn(Xte[:1])                                                  # warm-up
        ts = []
        for _ in range(n_single):
            t = time.perf_counter(); fn(Xte[:1]); ts.append(time.perf_counter() - t)
        t = time.perf_counter(); fn(Xte[:nb]); lat_b = (time.perf_counter() - t) / nb * 1000
        out.update(train_s=fit_s, lat_single_ms=float(np.median(ts) * 1000), lat_batch_ms=lat_b, n_batch=int(nb),
                   n_single_calls=n_single, **size)
    out["peak_rss_mb"] = rss_mb()
    try:
        import torch, platform
        out.update(torch=torch.__version__, cpu=platform.processor() or platform.machine(), n_cpu=os.cpu_count())
    except Exception:
        pass
    R_dir = os.path.join(os.path.dirname(__file__), "..", "results", ds); os.makedirs(R_dir, exist_ok=True)
    with open(os.path.join(R_dir, "timing_v05.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    ds = sys.argv[1]
    if sys.argv[2] == "--all":
        for m, py in MODELS:
            if not os.path.exists(py):
                print("skip", m, "(no", py, ")"); continue
            subprocess.run([py, __file__, ds, m], check=False)
    else:
        one(ds, sys.argv[2])
