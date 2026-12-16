"""LaTeX tables of Article 2 v0.5 from the aggregated results (aggregate_v05.py).

    python make_tables_v05.py <aggregate out dir> <tables dir>

Every table body is written to <tables dir>/<name>.tex; the article inputs them. Means with the standard deviation over
label draws (supervised) or seeds (zero-label) in brackets, \\sd{} being defined in the preamble.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

DS = ["hai", "skab", "smartfarm", "wdsevent", "gecco"]
DS_LABEL = {"hai": "HAI 23.05", "skab": "SKAB", "smartfarm": "Smart-Farm-IDS", "wdsevent": "WDSEventDB", "gecco": "GECCO 2018"}
FULL = {"hai": 14, "skab": 14, "smartfarm": 10, "wdsevent": 4, "gecco": 14}
SUP = ["tabpfn_v1", "tabicl", "hgb", "devnet", "deepsad", "gnn_process", "gnn_corr", "gnn_none"]
ZERO = ["iforest", "pca_spe", "usad", "gdn", "chronos"]
TRIV = ["always_on", "random_1pct"]
LABEL = {"tabpfn_v1": "TabPFN (v1)", "tabicl": "TabICL", "hgb": "Gradient boosting", "devnet": "DevNet", "deepsad": "Deep SAD",
         "gnn_process": "GNN, process graph", "gnn_corr": "GNN, correlation graph", "gnn_none": "GNN, no graph",
         "gnn_process5": "GNN, process graph, 5 statistics", "tabpfn_v1_node": "TabPFN (v1), 17 node features",
         "hgb_node": "Gradient boosting, 17 node features", "iforest": "Isolation Forest", "pca_spe": "PCA-SPE", "usad": "USAD",
         "gdn": "GDN", "chronos": "Chronos-Bolt", "always_on": "Always-on alarm", "random_1pct": "Random alarm (1\\%)",
         "gnn_phys": "GNN, physical links", "gnn_ctrl": "GNN, control-loop links", "tabpfn_v2-p100-c1000-e4": "TabPFN (v2)"}


def f(x, nd=2):
    if x is None or not np.isfinite(x):
        return "--"
    if nd == "fa":                                   # false alarms per hour: two decimals, three below 0.1
        return f"{x:.3f}" if 0 < abs(x) < 0.1 else f"{x:.2f}"
    if nd == "s":
        return f"{x:.0f}"
    return f"{x:.{nd}f}"


def cell(mu, sd=None, nd=2, bold=False, show_sd=True):
    s = f(mu, nd)
    if bold and s != "--":
        s = "\\textbf{" + s + "}"
    if show_sd and sd is not None and np.isfinite(sd) and s != "--":
        s += "\\sd{" + f(sd, nd) + "}"
    return s


def write(T, name, body):
    T.mkdir(parents=True, exist_ok=True)
    (T / f"{name}.tex").write_text(body)
    print("wrote", name)


# ------------------------------------------------------------------ main table
MAIN_COLS = [("w_auroc", 2, "max"), ("w_auc_pr", 2, "max"), ("w_vus_pr", 2, "max"), ("w_f1", 2, "max"),
             ("e_event_recall", 2, None), ("e_event_f1", 2, "max"), ("e_fa_per_hour", "fa", None)]
FULL_COLS = [("w_auroc", 2, "max"), ("w_auc_pr", 2, "max"), ("w_vus_pr", 2, "max"), ("w_f1", 2, "max"), ("w_f1_oracle", 2, None),
             ("e_event_recall", 2, None), ("e_window_precision", 2, None), ("e_event_f1", 2, "max"),
             ("e_fa_per_hour", "fa", None), ("e_mean_delay_s", "s", None)]


def main_table(mt, rr, T, cols=MAIN_COLS, name="tab_main", models=SUP + ZERO + TRIV):
    lines = []
    for ds in DS:
        d = mt[mt.dataset == ds]
        if d.empty:
            continue
        rows = []
        for m in models:
            if m == "random_1pct":
                g = rr[rr.dataset == ds] if rr is not None else pd.DataFrame()
                if g.empty:
                    continue
                r = g.iloc[0].to_dict(); r["model"] = m
            else:
                g = d[d.model == m]
                if g.empty:
                    continue
                r = g.iloc[0].to_dict()
            rows.append(r)
        best = {}
        for c, nd, how in cols:
            if how == "max":
                vals = [f(r.get(c), nd) for r in rows if r["model"] not in TRIV and np.isfinite(r.get(c, np.nan))]
                best[c] = max((float(v) for v in vals if v != "--"), default=None)
        first = True
        for r in rows:
            m = r["model"]
            pre = ("\\multirow{" + str(len(rows)) + "}{*}{\\begin{tabular}[c]{@{}l@{}}" + DS_LABEL[ds] + "\\\\{\\scriptsize positive rate " +
                   f(float(d.prevalence.iloc[0]), 3) + "}\\end{tabular}}") if first else ""
            first = False
            cs = []
            for c, nd, how in cols:
                mu = r.get(c, np.nan); sd = r.get(c + "_sd", np.nan)
                if m in TRIV or m in ("chronos",) or (isinstance(r.get("n"), (int, float)) and r.get("n") == 1):
                    sd = np.nan
                b = how == "max" and best.get(c) is not None and f(mu, nd) != "--" and float(f(mu, nd)) == best[c] and m not in TRIV
                cs.append(cell(mu, sd, nd, b))
            lab = LABEL[m] + ("$^{\\dagger}$" if m in ZERO else "")
            if m == ZERO[0] or m == TRIV[0]:
                lines.append("\\cmidrule{2-" + str(len(cols) + 2) + "}")
            lines.append(pre + " & " + lab + " & " + " & ".join(cs) + " \\\\")
        lines.append("\\midrule")
    if lines and lines[-1] == "\\midrule":
        lines = lines[:-1]
    write(T, name, "\n".join(lines) + "\n")


def main_compact(mt, rr, T, name="tab_main", models=SUP + ZERO + TRIV, mets=(("w_auroc", 2), ("e_event_f1", 2))):
    """Rows: models; columns: AUROC and event F1 per dataset (full budget / no labels). Bold: best detector per column."""
    best = {}
    for ds in DS:
        for c, nd in mets:
            v = [float(f(x, nd)) for x in mt[(mt.dataset == ds) & (mt.model.isin(SUP + ZERO))][c] if np.isfinite(x)]
            best[(ds, c)] = max(v) if v else None
    lines = []
    for m in models:
        cs = []
        for ds in DS:
            for c, nd in mets:
                if m == "random_1pct":
                    g = rr[rr.dataset == ds] if rr is not None else pd.DataFrame()
                    cs.append(f(g[c].iloc[0], nd) if (len(g) and c in g) else "--")
                    continue
                g = mt[(mt.dataset == ds) & (mt.model == m)]
                if g.empty:
                    cs.append("--"); continue
                mu = g[c].iloc[0]; sd = g[c + "_sd"].iloc[0]
                if m in TRIV or m in ("chronos", "pca_spe"):
                    sd = np.nan
                b = m not in TRIV and best[(ds, c)] is not None and f(mu, nd) != "--" and float(f(mu, nd)) == best[(ds, c)]
                cs.append(cell(mu, sd, nd, b))
        if m == ZERO[0] or m == TRIV[0]:
            lines.append("\\midrule")
        lines.append(LABEL[m] + ("$^{\\dagger}$" if m in ZERO else "") + " & " + " & ".join(cs) + " \\\\")
    write(T, name, "\n".join(lines) + "\n")


# ------------------------------------------------------------------ budget tables (supplement)
def budget_table(bt, mt, T, metric="w_auroc", name="tab_budget_auroc", models=SUP):
    lines = []
    for ds in DS:
        d = bt[(bt.dataset == ds)]
        if d.empty:
            continue
        ks = [k for k in (1, 2, 4, 7, 14) if k <= FULL[ds]] if ds != "smartfarm" else [1, 2, 4, 7, 10]
        first = True
        n_rows = sum(1 for m in models if len(d[d.model == m])) + sum(1 for m in ZERO if len(mt[(mt.dataset == ds) & (mt.model == m)]))
        for m in models:
            g = d[d.model == m]
            if g.empty:
                continue
            cs = []
            for k in (1, 2, 4, 7, "full"):
                kk = FULL[ds] if k == "full" else k
                if k != "full" and kk >= FULL[ds]:
                    cs.append("")
                    continue
                gg = g[g.k == kk]
                cs.append(cell(gg[metric].iloc[0], gg[metric + "_sd"].iloc[0]) if len(gg) else "--")
            pre = ("\\multirow{" + str(n_rows) + "}{*}{" + DS_LABEL[ds] + "}") if first else ""
            first = False
            lines.append(pre + " & " + LABEL[m] + " & " + " & ".join(cs) + " & \\\\")
        for m in ZERO:
            g = mt[(mt.dataset == ds) & (mt.model == m)]
            if g.empty:
                continue
            sd = g[metric + "_sd"].iloc[0] if m != "chronos" else np.nan
            lines.append(" & " + LABEL[m] + "$^{\\dagger}$ & & & & & & " + cell(g[metric].iloc[0], sd) + " \\\\")
        lines.append("\\midrule")
    write(T, name, "\n".join(lines[:-1]) + "\n")


# ------------------------------------------------------------------ operating point at a 1 % false-alarm budget
def budget_op_table(mt, rr, T, name="tab_budgetop", models=("tabpfn_v1", "tabicl", "hgb", "devnet", "deepsad", "gnn_process")):
    lines = []
    for m in list(models) + ZERO + ["random_1pct"]:
        cs = []
        for ds in DS:
            if m == "random_1pct":
                g = rr[rr.dataset == ds]
                if g.empty:
                    cs += ["--", "--"]; continue
                r = g.iloc[0]
                cs += [f(r.e_event_recall), f(r.e_fa_per_hour, "fa")]
                continue
            g = mt[(mt.dataset == ds) & (mt.model == m)]
            if g.empty:
                cs += ["--", "--"]; continue
            r = g.iloc[0]
            if m in ZERO:
                cs += [f(r.e_event_recall), f(r.e_fa_per_hour, "fa")]
            else:
                cs += [f(r.n_event_recall), f(r.n_fa_per_hour, "fa")]
        if m == ZERO[0] or m == "random_1pct":
            lines.append("\\midrule")
        lines.append(LABEL[m] + ("$^{\\dagger}$" if m in ZERO else "") + " & " + " & ".join(cs) + " \\\\")
    write(T, name, "\n".join(lines) + "\n")


# ------------------------------------------------------------------ bootstrap
PAIR_LABEL = {("tabpfn_v1", "gnn_process"): "TabPFN (v1) $-$ GNN (process)", ("tabpfn_v1", "hgb"): "TabPFN (v1) $-$ gradient boosting",
              ("gnn_process", "gnn_none"): "GNN: process graph $-$ no graph", ("gnn_process", "gnn_corr"): "GNN: process $-$ correlation graph",
              ("tabpfn_v1", "tabicl"): "TabPFN (v1) $-$ TabICL"}
def pair_rows(bs, ds):
    """Fixed pairs first, then the comparisons with the dataset's best zero-label reference (TabPFN, TabICL and the
    best supervised model at the full budget), in the order of the bootstrap output."""
    out = list(PAIR_LABEL.items())
    g = bs[(bs.dataset == ds) & bs.b.isin(ZERO)]
    for a, b in dict.fromkeys(zip(g.a, g.b)):
        out.append(((a, b), LABEL[a] + " $-$ " + LABEL[b] + "$^{\\dagger}$"))
    return out


def bootstrap_table(bs, T, name="tab_bootstrap"):
    """Rows: dataset x pair; columns: difference [95% interval] and wins at the full budget and at k = 1."""
    lines = []
    for ds in DS:
        rows = []
        for (a, b), lab in pair_rows(bs, ds):
            cs = []
            for kind in ("full", 1):
                k = FULL[ds] if kind == "full" else 1
                g = bs[(bs.dataset == ds) & (bs.a == a) & (bs.b == b) & (bs.k == k)]
                if g.empty:
                    cs += ["--", "--"]; continue
                r = g.iloc[0]
                sig = (r.lo > 0) or (r.hi < 0)
                def mm(x):                    # a bound that rounds to zero gets one more digit, so its sign stays visible
                    t = f"{x:+.3f}"
                    if t in ("+0.000", "-0.000"):
                        t = f"{x:+.4f}" if abs(x) >= 0.00005 else "0.000"
                    return t.replace("-", "$-$")
                s_ = mm(r["diff"])
                s_ = ("\\textbf{" + s_ + "}" if sig else s_) + " [" + mm(r.lo) + ", " + mm(r.hi) + "]"
                cs += [s_, f"{int(r.wins)}/{int(r.n_paired)}"]
            if all(c == "--" for c in cs):
                continue
            rows.append((lab, cs))
        for i, (lab, cs) in enumerate(rows):
            pre = ("\\multirow{" + str(len(rows)) + "}{*}{" + DS_LABEL[ds] + "}") if i == 0 else ""
            lines.append(pre + " & " + lab + " & " + " & ".join(cs) + " \\\\")
        lines.append("\\midrule")
    write(T, name, "\n".join(lines[:-1]) + "\n")


# ------------------------------------------------------------------ seen / unseen
def seen_table(su, share, T, name="tab_seen", models=("tabpfn_v1", "tabicl", "hgb", "devnet", "deepsad", "gnn_process", "gnn_corr", "gnn_none")):
    lines = []
    dss = ["hai", "smartfarm", "wdsevent", "gecco"]
    for m in models:
        cs = []
        for ds in dss:
            for seen in (True, False):
                g = su[(su.dataset == ds) & (su.model == m) & (su.seen == seen)]
                cs.append(f(g.hit.iloc[0]) if len(g) else "--")
        lines.append(LABEL[m] + " & " + " & ".join(cs) + " \\\\")
    write(T, name, "\n".join(lines) + "\n")


# ------------------------------------------------------------------ fusion
def fusion_table(fu, ch, T, name="tab_fusion"):
    order = ["TabPFN alone", "GNN alone", "OR", "AND", "MEAN", "Rule chosen on validation"]
    lab = {"TabPFN alone": "TabPFN (v1) alone", "GNN alone": "GNN (process) alone", "OR": "OR", "AND": "AND",
           "MEAN": "Mean of calibrated ranks", "Rule chosen on validation": "Rule chosen on validation"}
    lines = []
    for ds in DS:
        d = fu[fu.dataset == ds]
        if d.empty:
            continue
        first = True
        for c in order:
            g = d[d.config == c]
            if g.empty:
                continue
            r = g.iloc[0]
            pre = ("\\multirow{6}{*}{" + DS_LABEL[ds] + "}") if first else ""
            first = False
            extra = ""
            if c.startswith("Rule"):
                cc = ch[ch.dataset == ds]
                extra = "{\\scriptsize\\ (" + (cc.chosen.iloc[0].replace("×", "$\\times$") if len(cc) else "") + ")}"
            lines.append(pre + " & " + lab[c] + extra + " & " + " & ".join([f(r.auc_pr), f(r.f1), f(r.event_recall), f(r.event_f1),
                                                                            f(r.fa_per_hour, "fa")]) + " \\\\")
        lines.append("\\midrule")
    write(T, name, "\n".join(lines[:-1]) + "\n")


# ------------------------------------------------------------------ cost
def cost_table(tm, T, name="tab_cost",
               models=("tabpfn_v1", "tabpfn_v2", "tabicl", "hgb", "devnet", "deepsad", "gnn_process", "iforest", "pca_spe", "usad", "gdn", "chronos")):
    """Ranges over the five datasets: fitting time, single-window latency, batched per-window cost, peak memory; parameters."""
    lab = dict(LABEL); lab["tabpfn_v2"] = "TabPFN (v2)"

    def rng(v, fmt):
        v = [x for x in v if x is not None and np.isfinite(x)]
        if not v:
            return "--"
        lo, hi = min(v), max(v)
        a, b = fmt(lo), fmt(hi)
        return a if a == b else a + "--" + b

    def ms(x):
        return f"{x:.2f}" if x < 1 else (f"{x:.1f}" if x < 10 else f"{x:,.0f}")

    def sec(x):
        return f"{x:.2f}" if x < 1 else (f"{x:.1f}" if x < 100 else f"{x:,.0f}")

    def par(x):
        if x is None or not np.isfinite(x):
            return "--"
        return f"{x / 1e6:.1f} M" if x >= 1e6 else (f"{x / 1e3:.1f} k" if x >= 1e3 else f"{x:.0f}")
    lines = []
    for m in models:
        g = tm[tm.model == m].drop_duplicates("dataset", keep="last")
        if g.empty:
            continue
        fit = [r.train_s if np.isfinite(r.train_s) else r.get("fit_and_score_s", np.nan) for r in g.itertuples()] if "train_s" in g else []
        pars = [p for p in g.params if p is not None and np.isfinite(p)] if "params" in g else []
        cs = [rng(fit, sec), rng(list(g.lat_single_ms), ms), rng(list(g.lat_batch_ms), ms), rng(list(g.peak_rss_mb), lambda x: f"{x:,.0f}"),
              (par(min(pars)) + ("" if par(min(pars)) == par(max(pars)) else "--" + par(max(pars)))) if pars else "--"]
        if m == ZERO[0]:
            lines.append("\\midrule")
        lines.append(lab[m] + ("$^{\\dagger}$" if m in ZERO else "") + " & " + " & ".join(cs) + " \\\\")
    write(T, name, "\n".join(lines) + "\n")


if __name__ == "__main__":
    O, T = Path(sys.argv[1]), Path(sys.argv[2])
    mt = pd.read_csv(O / "main_table.csv")
    rr = pd.read_csv(O / "random_reference.csv") if (O / "random_reference.csv").exists() else None
    main_compact(mt, rr, T)
    main_table(mt, rr, T, cols=FULL_COLS, name="tab_main_full", models=SUP + ["tabpfn_v1_node", "hgb_node", "gnn_process5"] + ZERO + TRIV)
    bt = pd.read_csv(O / "budget_table.csv")
    budget_table(bt, mt, T)
    budget_table(bt, mt, T, metric="w_auc_pr", name="tab_budget_aucpr")
    budget_op_table(mt, rr, T)
    if (O / "bootstrap.csv").exists():
        bootstrap_table(pd.read_csv(O / "bootstrap.csv"), T)
    seen_table(pd.read_csv(O / "events_seen_unseen.csv"), pd.read_csv(O / "events_seen_share.csv"), T)
    fusion_table(pd.read_csv(O / "fusion.csv"), pd.read_csv(O / "fusion_chosen.csv"), T)
    if (O / "timing.csv").exists():
        cost_table(pd.read_csv(O / "timing.csv"), T)
