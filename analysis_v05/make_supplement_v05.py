"""Supplementary Materials of Article 2 v0.5 (Tables S1-S13) from the aggregated results.

    python make_supplement_v05.py <aggregate out dir> <tables dir (from make_tables_v05.py)> <out .tex>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from make_tables_v05 import DS, DS_LABEL, FULL, SUP, ZERO, LABEL, f, cell

HEAD = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.8cm,landscape]{geometry}
\usepackage[T1]{fontenc}
\usepackage{booktabs,multirow,array,caption,longtable}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\newcommand{\sd}[1]{\,{\scriptsize(#1)}}
\renewcommand{\thetable}{S\arabic{table}}
\title{Supplementary Materials\\[4pt]\large Graph Neural Networks versus Tabular Foundation Models for Label-Scarce Anomaly Detection in Water Infrastructure: A Comparison on Five Datasets}
\author{Bilal Boukoftane, Juan Miguel Navarro Ruiz and Antonio Pita Lozano}
\date{}
\begin{document}
\maketitle
\noindent All tables are produced from the per-run records and per-window scores released with the article. Supervised models: mean (standard deviation) over five label draws; zero-label references ($\dagger$): over three seeds (PCA-SPE is deterministic; Chronos-Bolt was run once). Window-level metrics exclude ambiguous windows; event-level metrics use a tolerance of one window after the label end unless stated otherwise.
"""


def table(caption, label, colspec, header, body, size="\\scriptsize"):
    return (f"\\begin{{table}}[p]\n\\centering\n\\caption{{{caption}}}\\label{{{label}}}\n{size}\n\\setlength{{\\tabcolsep}}{{4pt}}\n"
            f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header}\n\\midrule\n{body}\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n\\clearpage\n")


def longtable(caption, label, colspec, header, body, ncol):
    return (f"{{\\scriptsize\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{longtable}}{{{colspec}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{header}\n\\midrule\n\\endfirsthead\n"
            f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{(continued)}}}}\\\\\n\\toprule\n{header}\n\\midrule\n\\endhead\n{body}\\bottomrule\n\\end{{longtable}}}}\n\\clearpage\n")


def s4_tolerance(O):
    t = pd.read_csv(O / "tolerance.csv")
    lines = []
    for ds in DS:
        d = t[t.dataset == ds]
        if d.empty:
            continue
        first = True
        ms = [m for m in SUP + ZERO if len(d[d.model == m])]
        for m in ms:
            cs = []
            for tau in (0, 1, 2, 5):
                g = d[(d.model == m) & (d.tau == tau)]
                cs += [f(g.event_recall.iloc[0]), f(g.fa_per_hour.iloc[0], "fa")] if len(g) else ["--", "--"]
            pre = f"\\multirow{{{len(ms)}}}{{*}}{{{DS_LABEL[ds]}}}" if first else ""
            first = False
            lines.append(pre + " & " + LABEL[m] + ("$^{\\dagger}$" if m in ZERO else "") + " & " + " & ".join(cs) + " \\\\")
        lines.append("\\midrule")
    body = "\n".join(lines[:-1]) + "\n"
    header = ("\\textbf{Dataset} & \\textbf{Model} & \\multicolumn{2}{c}{$\\delta$ = 0} & \\multicolumn{2}{c}{$\\delta$ = 1} & "
              "\\multicolumn{2}{c}{$\\delta$ = 2} & \\multicolumn{2}{c}{$\\delta$ = 5} \\\\\n & & Ev. rec. & FA/h & Ev. rec. & FA/h & Ev. rec. & FA/h & Ev. rec. & FA/h \\\\")
    return longtable("Event recall (Ev. rec.) and false-alarm episodes per hour of normal operation (FA/h) at four tolerances after the label end ($\\delta$ = 0, 1, 2 and 5 windows), re-scored from the saved scores of the full-budget and zero-label runs with their thresholds unchanged (mean over draws or seeds). A window is credited to an event if it overlaps $[e_s, e_e + \\delta]$; an alarm episode is false if none of its windows is credited. $\\delta$ = 1 reproduces the main table.",
                     "tab:S4", "llrrrrrrrr", header, body, 10)


def s5_graphtype(O):
    g = pd.read_csv(O / "sens_graphtype.csv")
    order = ["gnn_process", "gnn_phys", "gnn_ctrl", "gnn_corr", "gnn_none"]
    lines = []
    for k in (1, 4, 14):
        first = True
        for m in order:
            r = g[(g.model == m) & (g.k == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            pre = f"\\multirow{{5}}{{*}}{{$k$ = {k}}}" if first else ""
            first = False
            lines.append(pre + " & " + LABEL[m] + " & " + " & ".join([cell(r.w_auroc, r.w_auroc_sd), cell(r.w_auc_pr, r.w_auc_pr_sd),
                                                                       cell(r.w_vus_pr, r.w_vus_pr_sd), cell(r.e_event_recall, r.e_event_recall_sd),
                                                                       cell(r.e_event_f1, r.e_event_f1_sd), cell(r.e_fa_per_hour, r.e_fa_per_hour_sd, "fa")]) + " \\\\")
        lines.append("\\midrule")
    header = "\\textbf{Budget} & \\textbf{Graph} & AUROC & AUC-PR & VUS-PR & Ev. recall & Ev. F1 & FA/h \\\\"
    return table("HAI 23.05: the graph classifier with the process graph (physical links plus the DCS set-point outputs attached to the loops they drive; 286 edges), with the physical links only (212 edges), with the control-loop links only (443 edges), with the correlation graph and with no graph. Mean (s.d.) over five draws; the initialisation is seeded with the draw in every variant.",
                 "tab:S5", "llrrrrrr", header, "\n".join(lines[:-1]) + "\n")


def s6_features(O):
    t = pd.read_csv(O / "sens_features.csv")
    pairs = [("tabpfn_v1", "tabpfn_v1_node"), ("hgb", "hgb_node"), ("gnn_process", "gnn_process5")]
    lines = []
    for ds in DS:
        d = t[t.dataset == ds]
        if d.empty:
            continue
        first = True
        n = sum(1 for p in pairs for m in p if len(d[d.model == m]))
        for p in pairs:
            for m in p:
                cs = []
                for k in (1, FULL[ds]):
                    r = d[(d.model == m) & (d.k == k)]
                    cs += [cell(r.w_auroc.iloc[0], r.w_auroc_sd.iloc[0]), cell(r.w_auc_pr.iloc[0], r.w_auc_pr_sd.iloc[0]),
                           cell(r.e_event_f1.iloc[0], r.e_event_f1_sd.iloc[0])] if len(r) else ["--"] * 3
                if not len(d[d.model == m]):
                    continue
                pre = f"\\multirow{{{n}}}{{*}}{{{DS_LABEL[ds]}}}" if first else ""
                first = False
                lines.append(pre + " & " + LABEL[m] + " & " + " & ".join(cs) + " \\\\")
        lines.append("\\midrule")
    header = ("\\textbf{Dataset} & \\textbf{Model (input)} & \\multicolumn{3}{c}{$k$ = 1} & \\multicolumn{3}{c}{full budget} \\\\\n"
              " & & AUROC & AUC-PR & Ev. F1 & AUROC & AUC-PR & Ev. F1 \\\\")
    return longtable("Equal input features. The tabular models with their five window statistics per point (as in the main table) and with the 17 node features of the graph classifier (the five statistics and the twelve bin means of every point, flattened; TabPFN reduces them to at most 100 principal components); the graph classifier with its 17 node features (as in the main table) and with the five statistics only. Mean (s.d.) over five draws.",
                     "tab:S6", "llrrrrrr", header, "\n".join(lines[:-1]) + "\n", 8)


def s7_localisation(O):
    t = pd.read_csv(O / "localisation.csv")
    lines = []
    for ds in DS:
        r = t[t.dataset == ds]
        if r.empty:
            continue
        r = r.iloc[0]
        lines.append(" & ".join([DS_LABEL[ds], str(int(r.n_pairs)), str(int(r.N)), f(r.hit1), f(r.random_hit1), f(r.hit3), f(r.random_hit3),
                                 f(r.hit5), f(r.random_hit5), f(r.median_rank, 1), str(int(r.n_groups)), f(r.same_group),
                                 f(r.random_same_group), f(r.majority_same_group)]) + " \\\\")
    header = ("\\textbf{Dataset} & Detections & $N$ & Top-1 & random & Top-3 & random & Top-5 & random & Median rank & Groups & Same group & random & majority \\\\")
    return table("Localisation from the node logits of the process-graph GNN at the full budget: rank of the data-derived affected channel among the node logits of the highest-scoring window of each detected event (pairs of draw and detected event). ``Same group'' is the fraction of detections whose top-ranked node belongs to the affected channel's process (HAI: P1--P4), subsystem (SKAB: motor or loop; Smart-Farm-IDS: water, environment or soil; WDSEventDB: pump line or valves) or sensor group (GECCO 2018: quality or operational). Baselines: a node drawn at random (random), and always naming the group most often affected in the evaluation period (majority).",
                 "tab:S7", "lrrrrrrrrrrrrr", header, "\n".join(lines) + "\n")


def s8_fixed(O):
    t = pd.read_csv(O / "sens_fixed.csv")
    lines = []
    for ds in DS:
        d = t[t.dataset == ds]
        if d.empty:
            continue
        first = True
        for _, r in d.iterrows():
            pre = f"\\multirow{{{len(d)}}}{{*}}{{{DS_LABEL[ds]}}}" if first else ""
            first = False
            lines.append(pre + " & " + LABEL[r.model] + ("$^{\\dagger}$" if r.model in ZERO else "") + " & " +
                         " & ".join([cell(r.fixed, r.fixed_sd), cell(r.causal, r.causal_sd), f(r.fixed_aucpr), f(r.causal_aucpr)]) + " \\\\")
        lines.append("\\midrule")
    header = "\\textbf{Dataset} & \\textbf{Model} & AUROC, fixed & AUROC, causal & AUC-PR, fixed & AUC-PR, causal \\\\"
    return longtable("The counterfactual: every point relative to the mean and standard deviation of the normal pool (fixed reference) instead of the causal reference of Section 4.8, on the same windows, events and label draws, at the full budget (supervised) or with no labels ($\\dagger$). Mean (s.d.) over draws or seeds.",
                     "tab:S8", "llrrrr", header, "\n".join(lines[:-1]) + "\n", 6)


def s9_window(O):
    t = pd.read_csv(O / "sens_window.csv")
    lines = []
    for ds in DS:
        d = t[t.dataset == ds]
        if d.empty:
            continue
        first = True
        ms = [m for m in ["tabpfn_v1", "gnn_process", "hgb", "iforest"] if len(d[d.model == m])]
        for m in ms:
            cs = []
            for w in (6, 12, 24):
                r = d[(d.model == m) & (d.win == w)]
                cs += [f(r.auroc.iloc[0]), f(r.event_f1.iloc[0]), f(r.fa_per_hour.iloc[0], "fa")] if len(r) else ["--"] * 3
            pre = f"\\multirow{{{len(ms)}}}{{*}}{{{DS_LABEL[ds]}}}" if first else ""
            first = False
            lines.append(pre + " & " + LABEL[m] + ("$^{\\dagger}$" if m in ZERO else "") + " & " + " & ".join(cs) + " \\\\")
        lines.append("\\midrule")
    header = ("\\textbf{Dataset} & \\textbf{Model} & \\multicolumn{3}{c}{6 bins} & \\multicolumn{3}{c}{12 bins (main)} & \\multicolumn{3}{c}{24 bins} \\\\\n"
              " & & AUROC & Ev. F1 & FA/h & AUROC & Ev. F1 & FA/h & AUROC & Ev. F1 & FA/h \\\\")
    return table("Window length: the protocol with windows of 6 bins (3-bin hop), 12 bins (main protocol) and 24 bins (12-bin hop) at the full budget, with the bins, the reference, the events and the event tolerance (12 bins) unchanged. One bin is 5~s (1~min on GECCO 2018). With 24-bin windows the full budget is 13 events on HAI and 3 on WDSEventDB (one event has no positive window). Mean over five draws or three seeds.",
                 "tab:S9", "llrrrrrrrrr", header, "\n".join(lines[:-1]) + "\n")


def s10_tabpfn_gen(O):
    t = pd.read_csv(O / "sens_tabpfn_gen.csv")
    lab = {"v1": "TabPFN (v1)", "v2": "TabPFN (v2)", "tabicl": "TabICL"}
    lines = []
    for ds in DS:
        d = t[t.dataset == ds]
        if d.empty:
            continue
        first = True
        for _, r in d.iterrows():
            pre = f"\\multirow{{{len(d)}}}{{*}}{{{DS_LABEL[ds]}}}" if first else ""
            first = False
            lines.append(pre + f" & {int(r.k)} & {lab[r.ckpt]} & " + " & ".join([cell(r.auroc, r.auroc_sd), f(r.auc_pr), f(r.vus_pr), f(r.event_recall),
                                                                             f(r.event_f1), f(r.fa_per_hour, "fa"), f(r.lat_batch_ms, 1)]) + " \\\\")
        lines.append("\\midrule")
    header = "\\textbf{Dataset} & $k$ & \\textbf{Model} & AUROC & AUC-PR & VUS-PR & Ev. recall & Ev. F1 & FA/h & ms/window \\\\"
    return longtable("TabPFN generations and TabICL. TabPFN (v2) is the second-generation checkpoint run through tabpfn 9.1.0 with the input limits of the first generation (at most 100 principal components, a 1,000-row context, four estimators), at $k$ = 1, 4 and the full budget; TabICL receives all features and the whole training split. ms/window: per-window cost of scoring the evaluation period in the sweep (not the clean timing pass of the cost table; TabICL on HAI and GECCO 2018 with its context cache). Mean (s.d.) over five draws.",
                     "tab:S10", "lrlrrrrrrr", header, "\n".join(lines[:-1]) + "\n", 10)


def s11_density(O):
    t = pd.read_csv(O / "sens_density.csv")
    lab = {"tabpfn_v1": "default (subsampled negatives)", "tabpfn_v1-pi0.02": "2\\% positive rows", "tabpfn_v1-pi0.10": "10\\% positive rows",
           "tabpfn_v1-pi0.50": "50\\% positive rows"}
    lines = []
    for ds in DS:
        d = t[t.dataset == ds]
        if d.empty:
            continue
        first = True
        rows = d.sort_values(["k", "model"])
        for _, r in rows.iterrows():
            pre = f"\\multirow{{{len(rows)}}}{{*}}{{{DS_LABEL[ds]}}}" if first else ""
            first = False
            lines.append(pre + f" & {int(r.k)} & {lab[r.model]} & {f(r.ctx_pos_share, 3)} & " +
                         " & ".join([cell(r.w_auroc, r.w_auroc_sd), cell(r.w_auc_pr, r.w_auc_pr_sd), cell(r.e_event_f1, r.e_event_f1_sd)]) + " \\\\")
        lines.append("\\midrule")
    header = "\\textbf{Dataset} & $k$ & \\textbf{Context} & Positive share & AUROC & AUC-PR & Ev. F1 \\\\"
    return longtable("Composition of the TabPFN (v1) context: the default context (all positive training rows and a random subsample of negative rows up to 1,000 rows) and contexts with a fixed share of positive rows, at $k$ = 4 and the full budget. Default: five draws; fixed shares: three draws.",
                     "tab:S11", "lrlrrrr", header, "\n".join(lines[:-1]) + "\n", 7)


def s12_hyper(O):
    t = pd.read_csv(O / "sens_hyper.csv")
    lab = {"gnn_process": "GNN, process graph (default: $\\beta$ = 5, width 32)", "gnn_process-b1": "GNN, process graph, $\\beta$ = 1",
           "gnn_process-b20": "GNN, process graph, $\\beta$ = 20", "gnn_process-h16": "GNN, process graph, width 16",
           "gnn_process-h64": "GNN, process graph, width 64", "gnn_corr": "GNN, correlation graph (default degree $d$)",
           "gnn_corr-kx0.5": "GNN, correlation graph, degree $d/2$", "gnn_corr-kx2": "GNN, correlation graph, degree $2d$",
           "hgb": "Gradient boosting (default)", "hgb-lr0.1-l15": "Gradient boosting, learning rate 0.1, 15 leaves",
           "hgb-nocw": "Gradient boosting, no class weights", "tabpfn_v1": "TabPFN (v1) (default: 4 members, 100 components)",
           "tabpfn_v1-e16": "TabPFN (v1), 16 ensemble members", "tabpfn_v1-p50": "TabPFN (v1), 50 principal components"}
    order = list(lab)
    lines = []
    for ds in DS:
        d = t[t.dataset == ds]
        if d.empty:
            continue
        ms = [m for m in order if len(d[d.model == m])]
        first = True
        for m in ms:
            r = d[d.model == m].iloc[0]
            pre = f"\\multirow{{{len(ms)}}}{{*}}{{{DS_LABEL[ds]}}}" if first else ""
            first = False
            lines.append(pre + " & " + lab[m] + " & " + " & ".join([cell(r.w_auroc, r.w_auroc_sd), cell(r.w_auc_pr, r.w_auc_pr_sd),
                                                                     cell(r.e_event_f1, r.e_event_f1_sd), cell(r.e_fa_per_hour, r.e_fa_per_hour_sd, "fa")]) + " \\\\")
        lines.append("\\midrule")
    header = "\\textbf{Dataset} & \\textbf{Setting} & AUROC & AUC-PR & Ev. F1 & FA/h \\\\"
    return longtable("Hyper-parameters varied one at a time at the full budget (five draws). The defaults are those of Section 5; $\\beta$ is the sharpness of the multiple-instance pooling (Equation (1)), $d$ the degree of the correlation graph.",
                     "tab:S12", "llrrrr", header, "\n".join(lines[:-1]) + "\n", 6)


def s13_footprint(O):
    t = pd.read_csv(O / "events_by_fp.csv"); n = pd.read_csv(O / "events_n_fp.csv")
    ms = ["tabpfn_v1", "tabicl", "hgb", "devnet", "deepsad", "gnn_process", "gnn_corr", "gnn_none", "iforest", "gdn"]
    lines = []
    for ds in DS:
        d = t[t.dataset == ds]
        if d.empty:
            continue
        fps = [x for x in ("none", "single", "multi") if len(d[d.footprint == x])]
        first = True
        for fp in fps:
            nn = n[(n.dataset == ds) & (n.footprint == fp)]
            cs = []
            for m in ms:
                g = d[(d.footprint == fp) & (d.model == m)]
                cs.append(f(g.hit.iloc[0]) if len(g) else "--")
            pre = f"\\multirow{{{len(fps)}}}{{*}}{{{DS_LABEL[ds]}}}" if first else ""
            first = False
            lines.append(pre + f" & {fp} ({int(nn.n_events.iloc[0]) if len(nn) else 0}) & " + " & ".join(cs) + " \\\\")
        lines.append("\\midrule")
    header = ("\\textbf{Dataset} & \\textbf{Footprint ($n$)} & " + " & ".join(["TabPFN (v1)", "TabICL", "GB", "DevNet", "Deep SAD", "GNN proc.",
                                                                               "GNN corr.", "GNN none", "IF$^{\\dagger}$", "GDN$^{\\dagger}$"]) + " \\\\")
    return table("Event recall at the full budget (zero-label references: no labels) by the footprint class of Table 3 of the article: events that move no point beyond its normal fluctuation over the event's duration (none), one point (single) or several (multi). Mean over draws or seeds; $n$: evaluation events in the class.",
                 "tab:S13", "ll" + "r" * len(ms), header, "\n".join(lines[:-1]) + "\n")


def from_tables(T, name, caption, label, colspec, header, ncol):
    body = (T / f"{name}.tex").read_text()
    return longtable(caption, label, colspec, header, body, ncol)


if __name__ == "__main__":
    O, T, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    parts = [HEAD]
    parts.append(from_tables(T, "tab_main_full",
                             "All metrics of all models at the full budget (supervised) or with no labels ($\\dagger$), including the variants with equal input features. F1$^{*}$: F1 at the best threshold on the evaluation period (an upper bound). Prec.: window precision. Delay in seconds. Bold: best of the column per dataset among the detectors (AUROC, AUC-PR, VUS-PR, F1 and event F1).",
                             "tab:S1", "llrrrrrrrrrr",
                             "\\textbf{Dataset} & \\textbf{Model} & AUROC & AUC-PR & VUS-PR & F1 & F1$^{*}$ & Ev. recall & Prec. & Ev. F1 & FA/h & Delay (s) \\\\", 12))
    hdr_b = "\\textbf{Dataset} & \\textbf{Model} & $k$ = 1 & $k$ = 2 & $k$ = 4 & $k$ = 7 & full & no labels \\\\"
    parts.append(from_tables(T, "tab_budget_auroc", "Window-level AUROC by label budget (mean (s.d.) over five draws); the full budget is $k$ = 14 on HAI, SKAB and GECCO 2018, $k$ = 10 on Smart-Farm-IDS and $k$ = 4 on WDSEventDB. Zero-label references ($\\dagger$) in their own column.",
                             "tab:S2", "llrrrrrr", hdr_b, 8))
    parts.append(from_tables(T, "tab_budget_aucpr", "Window-level AUC-PR by label budget (mean (s.d.) over five draws); the positive rate of the evaluation windows is 0.037, 0.617, 0.122, 0.297 and 0.014 on HAI 23.05, SKAB, Smart-Farm-IDS, WDSEventDB and GECCO 2018.",
                             "tab:S3", "llrrrrrr", hdr_b, 8))
    for fn in (s4_tolerance, s5_graphtype, s6_features, s7_localisation, s8_fixed, s9_window, s10_tabpfn_gen, s11_density, s12_hyper, s13_footprint):
        try:
            parts.append(fn(O))
        except Exception as e:                       # partial bundles: keep going
            parts.append(f"% {fn.__name__} skipped: {e}\n")
            print("skipped", fn.__name__, e)
    parts.append("\\end{document}\n")
    out.write_text("".join(parts))
    print("wrote", out)
