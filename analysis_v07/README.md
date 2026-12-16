# Threshold sensitivity and event-level analysis

These scripts produce the numbers, table rows and figures of Sections 3.3, 3.5 and 3.9 of the article and of
Supplementary Sections S6 and S7. They use the stored scores of the runs in `article_results/runs/`; no model is trained.

| Script | Content |
|---|---|
| `common.py` | Paths, loaders and the event scoring shared by all scripts |
| `threshold.py` | Sweep of every full-budget run and every zero-label run over all false-alarm budgets |
| `threshold_stats.py` | Loss of each calibration rule, variance shares, Friedman tests, stability |
| `threshold_vs_detector.py` | Within each dataset, share of the variance of the event F1 due to the false-alarm budget, to the detector and to their combination |
| `events.py` | Characteristics of the 118 evaluation events (sensors moved, relation disruption, seen channel) and their detectability for every detector |
| `hypotheses.py` | The five hypotheses H1 to H5 (permutation tests within datasets, bootstrap intervals) |
| `profiles.py` | Agreement between detectors, variance decomposition of detectability |
| `scorecard.py` | Summary of the 13 detectors across the experiments (Table 7) |
| `difficulty.py` | What makes an event hard for every detector (Tables S24 and S25) |
| `gen_tables.py` | LaTeX rows of Tables 5, 6, 7 and S20 to S23, S26 |
| `fig_workflow.py`, `fig_terms.py`, `fig_threshold.py`, `fig_why.py` | Figures 1, 2, 4 and 6 |

## Run order

Extract the scores once (`python article_results/unpack_scores.py` from the repository root), then:

```
cd analysis_v07
python threshold.py && python threshold_stats.py && python threshold_vs_detector.py
python events.py                 # needs the prepared datasets; R2C=0.3 python events.py gives the check of the coupling criterion
python hypotheses.py && python profiles.py && python scorecard.py
python gen_tables.py && python difficulty.py
python fig_workflow.py && python fig_terms.py && python fig_threshold.py && python fig_why.py
```

The chain takes about three minutes on two cores. All random draws are seeded.

`events.py` reads the prepared bins and windows of the five datasets (`work/`, written by `code/datasets_prep.py` after
`bash get_data.sh`), and `fig_terms.py` reads two raw HAI files (`data/hai2305/`). Their outputs are stored in
`article_results/`, so every other script runs without the datasets.

Outputs go to `article_results/threshold_events/` (CSV and JSON), `article_results/figures/` (figures) and
`analysis_v07/tex/` (table rows, not kept in Git). The scripts overwrite the stored files, so `git status` shows whether a
run changed anything: on 16 December 2026, a run of every script except `events.py` and `fig_terms.py` reproduced all
files byte for byte.

## Paths

Every path has a default inside the repository (top of `common.py`) and can be changed with an environment variable:

| Variable | Points to | Default |
|---|---|---|
| `A2_CODE` | Code of the experiments (`metrics.py`, `datasets_prep.py`) | `code/` |
| `A2_AGG05` | Analysis code of the main results (`aggregate_v05.py`) | `analysis_v05/` |
| `A2_BUNDLE` | Stored runs: `main/<dataset>_<group>/runs.jsonl`, `scores/`, `meta/` | `article_results/runs/` |
| `A2_AGG` | Aggregated tables (`main_table.csv`, `budget_table.csv`, `timing.csv`, `label_lag_events.csv`) | `article_results/aggregated/` |
| `A2_WORK` | Prepared bins and windows (`<name>_bins.npz`, `<name>_windows.npz`, `<name>_events.json`) | `work/` |
| `A2_RAW_HAI` | Raw HAI 23.05 files (only `fig_terms.py` needs them) | `data/hai2305/` |
| `A2_OUT`, `A2_TEX`, `A2_FIGS` | Where outputs, table rows and figures are written | see above |
