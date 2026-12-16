"""Figures of Article 2 v0.5 from the aggregated v0.5 results.

    python make_figures_v05.py <bundle dir> <aggregate out dir> <figure dir>

Colours: one fixed colour per supervised model (categorical palette, fixed order); zero-label references in greys with
distinct dash styles and markers; every figure has a legend.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

DS = ["hai", "skab", "smartfarm", "wdsevent", "gecco"]
DS_LABEL = {"hai": "HAI 23.05", "skab": "SKAB", "smartfarm": "Smart-Farm-IDS", "wdsevent": "WDSEventDB", "gecco": "GECCO 2018"}
FULL = {"hai": 14, "skab": 14, "smartfarm": 10, "wdsevent": 4, "gecco": 14}
SUP = ["tabpfn_v1", "tabicl", "hgb", "devnet", "deepsad", "gnn_process", "gnn_corr", "gnn_none"]
ZERO = ["iforest", "pca_spe", "usad", "gdn", "chronos"]
COL = {"tabpfn_v1": "#2a78d6", "tabicl": "#eb6834", "hgb": "#1baf7a", "gnn_process": "#eda100", "devnet": "#e87ba4",
       "deepsad": "#008300", "gnn_corr": "#6250d6", "gnn_none": "#e34948", "gnn_process5": "#eda100",
       "iforest": "#3d3d3a", "pca_spe": "#6b6b66", "usad": "#8f8f89", "gdn": "#55554f", "chronos": "#a3a39c",
       "always_on": "#000000", "random_1pct": "#777777"}
LS = {"iforest": (0, (5, 2)), "pca_spe": (0, (1, 1.5)), "usad": (0, (3, 1, 1, 1)), "gdn": (0, (8, 2, 2, 2)),
      "chronos": (0, (2, 2))}
MK = {"tabpfn_v1": "o", "tabicl": "D", "hgb": "^", "gnn_process": "s", "devnet": "v", "deepsad": "P", "gnn_corr": "X",
      "gnn_none": "*", "gnn_process5": "s", "iforest": "o", "pca_spe": "s", "usad": "^", "gdn": "D", "chronos": "v"}
LABEL = {"tabpfn_v1": "TabPFN (v1)", "tabicl": "TabICL", "hgb": "Gradient boosting", "devnet": "DevNet", "deepsad": "Deep SAD",
         "gnn_process": "GNN, process graph", "gnn_corr": "GNN, correlation graph", "gnn_none": "GNN, no graph",
         "gnn_process5": "GNN, process graph, 5 statistics", "iforest": "Isolation Forest", "pca_spe": "PCA-SPE",
         "usad": "USAD", "gdn": "GDN", "chronos": "Chronos-Bolt", "always_on": "Always-on alarm",
         "random_1pct": "Random alarm (1%)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888",
                     "legend.frameon": False, "axes.titlesize": 9})


def savefig(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load(B, O):
    df = pd.read_csv(O / "all_runs.csv")
    mt = pd.read_csv(O / "main_table.csv")
    rr = pd.read_csv(O / "random_reference.csv") if (O / "random_reference.csv").exists() else None
    return df, mt, rr


def prevalence(df, ds):
    g = df[(df.dataset == ds) & (df.variant == "main") & df.w_prevalence.notna()]
    return float(g.w_prevalence.iloc[0]) if len(g) else np.nan


# ------------------------------------------------------------------ overview: forest plot per dataset
def overview(df, mt, rr, out, name="fig_overview"):
    rows = [("w_auroc", "AUROC"), ("e_event_f1", "event F1")]
    models = SUP + ZERO
    dss = [d for d in DS if d in set(mt.dataset)]
    fig, axes = plt.subplots(len(rows), len(dss), figsize=(2.05 * len(dss) + 1.6, 3.5 * len(rows)), sharey=True)
    axes = np.atleast_2d(axes)
    y = np.arange(len(models))[::-1]
    for j, ds in enumerate(dss):
        for i, (met, lab) in enumerate(rows):
            ax = axes[i, j]
            for yy, m in zip(y, models):
                g = mt[(mt.dataset == ds) & (mt.model == m)]
                if g.empty or not np.isfinite(g[met].iloc[0]):
                    continue
                mu, sd = float(g[met].iloc[0]), float(g[met + "_sd"].iloc[0]) if np.isfinite(g[met + "_sd"].iloc[0]) else 0.0
                c = COL[m]
                ax.errorbar(mu, yy, xerr=sd, fmt=MK[m], ms=4.2, color=c, mfc=c if m in SUP else "white", mew=1.0,
                            elinewidth=0.9, capsize=1.5)
            if met == "w_auroc":
                ax.axvline(0.5, ls=":", lw=1.0, color="#999")
                ax.set_xlim(0.2, 1.0)
            else:
                ao = mt[(mt.dataset == ds) & (mt.model == "always_on")]
                if len(ao):
                    ax.axvline(float(ao[met].iloc[0]), ls="--", lw=1.0, color=COL["always_on"])
                if rr is not None and len(rr[rr.dataset == ds]):
                    ax.axvline(float(rr[rr.dataset == ds][met].iloc[0]), ls="-.", lw=1.0, color=COL["random_1pct"])
                ax.set_xlim(0, 1.0)
            ax.axhline(len(ZERO) - 0.5, color="#bbb", lw=0.6)
            ax.set_yticks(y); ax.set_yticklabels([LABEL[m] for m in models], fontsize=7.5)
            ax.grid(axis="y", visible=False)
            if i == 0:
                ax.set_title(DS_LABEL[ds])
            ax.set_xlabel(lab + (" (zero-label: no labels)" if False else ""), fontsize=8)
    handles = [Line2D([], [], ls="--", color=COL["always_on"], label=LABEL["always_on"]),
               Line2D([], [], ls="-.", color=COL["random_1pct"], label=LABEL["random_1pct"]),
               Line2D([], [], ls=":", color="#999", label="random ranking (AUROC 0.5)"),
               Line2D([], [], marker="o", color="#444", mfc="#444", ls="", label="supervised, full budget"),
               Line2D([], [], marker="o", color="#444", mfc="white", ls="", label="zero-label reference")]
    fig.legend(handles=handles, fontsize=7.5, ncol=5, loc="lower center", bbox_to_anchor=(0.55, -0.03))
    fig.tight_layout(w_pad=0.6, h_pad=1.2, rect=(0, 0.03, 1, 1))
    savefig(fig, out, name)


# ------------------------------------------------------------------ label budget
def budget_grid(df, out, name="fig_budget", models=("tabpfn_v1", "tabicl", "hgb", "gnn_process", "devnet"),
                refs=("iforest", "gdn", "chronos"),
                metrics=(("w_auc_pr", "AUC-PR"), ("w_auroc", "AUROC"), ("e_event_recall", "event recall"))):
    dss = [d for d in DS if d in set(df.dataset)]
    fig, axes = plt.subplots(len(metrics), len(dss), figsize=(2.15 * len(dss) + 0.6, 2.2 * len(metrics)), sharey="row")
    axes = np.atleast_2d(axes)
    d0 = df[df.variant == "main"]
    for j, ds in enumerate(dss):
        d = d0[d0.dataset == ds]
        for i, (met, lab) in enumerate(metrics):
            ax = axes[i, j]
            for m in models:
                g = d[(d.model == m) & (d.k > 0)].groupby("k")[met].agg(["mean", "std"]).reset_index()
                if g.empty:
                    continue
                lo = np.clip(g["mean"] - g["std"].fillna(0), 0, 1); hi = np.clip(g["mean"] + g["std"].fillna(0), 0, 1)
                variant = m in ("gnn_process5", "tabpfn_v1_node", "hgb_node")     # same colour as the base model, dashed
                ax.plot(g.k, g["mean"], marker=MK[m], ms=3.8, lw=1.4, color=COL[m], label=LABEL[m],
                        ls="--" if variant else "-", mfc="white" if variant else COL[m])
                if met != "e_event_recall":                  # recall at a validation threshold: bands too wide to read
                    ax.fill_between(g.k, lo, hi, color=COL[m], alpha=0.12, lw=0)
            for r in refs:
                g = d[(d.model == r) & (d.k == 0)]
                if len(g):
                    ax.axhline(g[met].mean(), ls=LS[r], lw=1.1, color=COL[r], label=LABEL[r] + " (no labels)")
            if met == "w_auc_pr":
                ax.axhline(prevalence(df, ds), ls="-", lw=0.9, color="#b5b5b5", label="random ranking")
            elif met == "w_auroc":
                ax.axhline(0.5, ls="-", lw=0.9, color="#b5b5b5", label="random ranking")
            ks = sorted(set(d[d.k > 0].k.astype(int)))
            ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels(ks, fontsize=7.5)
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_ylim(0.3 if met == "w_auroc" else 0, 1.0)
            if i == 0:
                ax.set_title(DS_LABEL[ds])
            if i == len(metrics) - 1:
                ax.set_xlabel("labelled events (k)")
            if j == 0:
                ax.set_ylabel(lab)
    hl = {}
    for ax in axes.ravel():                              # union of the legend entries of every panel
        for h, l in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l, h)
    keys = sorted(hl, key=lambda l: (l == "random ranking", "(no labels)" in l))   # models, references, random ranking
    fig.legend([hl[k] for k in keys], keys, fontsize=7.3, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.07 if len(metrics) > 2 else -0.12))
    fig.tight_layout(w_pad=0.6, h_pad=0.5)
    savefig(fig, out, name)


# ------------------------------------------------------------------ graph ablation
def graph_grid(df, out, name="fig_graph"):
    budget_grid(df, out, name, models=("gnn_process", "gnn_corr", "gnn_none", "gnn_process5"), refs=("gdn",),
                metrics=(("w_auc_pr", "AUC-PR"), ("w_auroc", "AUROC")))


# ------------------------------------------------------------------ recall by class
CLASS_ORDER = {"hai": ["P1", "P2", "P3", "P4"], "skab": ["valve closing (inlet)", "valve closing (outlet)"],
               "smartfarm": ["actuator switching", "injected value", "no measurable shift"],
               "wdsevent": ["cyberattack", "leak", "sensor failure"],
               "gecco": ["subtle (< 2 SD)", "moderate (2-20 SD)", "large (> 20 SD)"]}
CLASS_SHORT = {"valve closing (inlet)": "inlet\nvalve", "valve closing (outlet)": "outlet\nvalve",
               "actuator switching": "actuator\nswitching", "injected value": "injected\nvalue",
               "no measurable shift": "no measur-\nable shift", "sensor failure": "sensor\nfailure",
               "subtle (< 2 SD)": "subtle\n(< 2 SD)", "moderate (2-20 SD)": "moderate\n(2-20 SD)", "large (> 20 SD)": "large\n(> 20 SD)"}
CLASS_TITLE = {"hai": "by affected process", "skab": "by valve", "smartfarm": "by anomaly class", "wdsevent": "by event type",
               "gecco": "by event magnitude"}


def class_grid(O, out, name="fig_classes", models=("tabpfn_v1", "tabicl", "hgb", "gnn_process", "devnet", "iforest", "gdn")):
    bc = pd.read_csv(O / "events_by_cls.csv"); nc = pd.read_csv(O / "events_n_cls.csv")
    dss = [d for d in DS if d in set(bc.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(2.3 * len(dss) + 0.6, 2.8), sharey=True,
                             gridspec_kw={"width_ratios": [len(CLASS_ORDER[d]) + 1 for d in dss]})
    for ax, ds in zip(np.atleast_1d(axes), dss):
        cs = [c for c in CLASS_ORDER[ds] if c in set(bc[bc.dataset == ds].cls)]
        x = np.arange(len(cs)); w = 0.8 / len(models)
        for i, m in enumerate(models):
            v = [bc[(bc.dataset == ds) & (bc.model == m) & (bc.cls == c)].hit.mean() for c in cs]
            kw = dict(color=COL[m], lw=0) if m in SUP else dict(color="white", edgecolor=COL[m], lw=0.8, hatch="////" if m == "iforest" else "....")
            ax.bar(x + i * w - 0.4 + w / 2, v, w, label=LABEL[m] + ("" if m in SUP else " (no labels)"), **kw)
        n = {r.cls: int(r.n_events) for r in nc[nc.dataset == ds].itertuples()}
        ax.set_xticks(x); ax.set_xticklabels([f"{CLASS_SHORT.get(c, c)}\n(n={n.get(c, 0)})" for c in cs], fontsize=6.8)
        ax.set_ylim(0, 1); ax.set_title(DS_LABEL[ds] + "\n" + CLASS_TITLE[ds], fontsize=8.2)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("event recall (full budget)")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.3, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(w_pad=0.6)
    savefig(fig, out, name)


# ------------------------------------------------------------------ score timelines
def timeline(B, df, ds, out, name, models=("tabpfn_v1", "hgb", "gnn_process", "iforest"), seed=0, hours=None,
             x_is_index=False, xlabel=None):
    m_ = np.load(Path(B) / "meta" / f"{ds}_windows_meta.npz", allow_pickle=True)
    te = np.where(m_["split"] == 2)[0]; t0 = m_["t0"][te]; frac = m_["frac"][te]; seg = m_["seg"][te]
    x = np.arange(len(te)) if x_is_index else (t0 - t0[0]) / 3600.0
    sel = np.ones(len(te), bool) if hours is None else (x >= hours[0]) & (x < hours[1])
    d = df[(df.dataset == ds) & (df.variant == "main") & (df.seed == seed)]
    models = [m for m in models if len(d[(d.model == m) & (d.k == (0 if m in ZERO else FULL[ds]))])]
    fig, axes = plt.subplots(len(models), 1, figsize=(7.0, 1.4 * len(models)), sharex=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        k = 0 if m in ZERO else FULL[ds]
        r = d[(d.model == m) & (d.k == k)].iloc[0]
        s = np.load(Path(r.resdir) / "scores" / f"{m}_k{k}_s{seed}.npy").astype(float)
        thr = float(r.thr)
        if m in ("hgb", "tabpfn_v1", "tabicl"):
            ss = s
        elif m in ZERO:
            lo, hi = np.percentile(s, 1), np.percentile(s, 99.5)
            ss = np.clip((s - lo) / max(hi - lo, 1e-9), 0, 1.0); thr = float(np.clip((thr - lo) / max(hi - lo, 1e-9), 0, 1.0))
        else:
            ss = 1 / (1 + np.exp(-s)); thr = 1 / (1 + np.exp(-thr))
        ax.fill_between(x[sel], 0, 1, where=frac[sel] > 0, color="#f3d4c8", step="mid", lw=0, label="labelled anomaly")
        if x_is_index:
            for b in np.where(np.diff(seg[sel]) != 0)[0]:
                ax.axvline(x[sel][b] + 0.5, color="#bbb", lw=0.6)
        ax.plot(x[sel], ss[sel], lw=0.8, color=COL[m], label="score")
        ax.axhline(thr, ls=":", lw=1, color="#333", label="threshold")
        ax.set_ylim(0, 1.02); ax.set_ylabel("score", fontsize=7.5)
        ax.text(0.01, 1.02, LABEL[m] + (" (no labels)" if k == 0 else f" (k = {k})"), transform=ax.transAxes, fontsize=7.8, va="bottom")
    np.atleast_1d(axes)[-1].set_xlabel(xlabel or "hours since the start of the evaluation period")
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    fig.subplots_adjust(hspace=0.5)
    savefig(fig, out, name)


if __name__ == "__main__":
    B, O, F = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    df, mt, rr = load(B, O)
    overview(df, mt, rr, F)
    budget_grid(df, F)
    graph_grid(df, F)
    class_grid(O, F)
    if "skab" in set(df.dataset):
        timeline(B, df, "skab", F, "fig_timeline_skab", x_is_index=True,
                 xlabel="evaluation windows of SKAB in record order (vertical lines: record boundaries)")
    if "smartfarm" in set(df.dataset):
        timeline(B, df, "smartfarm", F, "fig_timeline_smartfarm",
                 xlabel="hours since the start of the evaluation period (Smart-Farm-IDS, hours 22-48 of the record)")
    if "gecco" in set(df.dataset):
        timeline(B, df, "gecco", F, "fig_timeline_gecco", hours=(9 * 24, 12 * 24),
                 xlabel="hours since the start of the evaluation period (GECCO 2018, days 9-12 of the period)")
    print("figures written to", F)
