# Main results: aggregation, tables and figures

These scripts turn the outputs of the `v0.5 revision` workflow (`.github/workflows/v05.yml`) into the numbers, tables and
figures of the main results of the article and of its Supplementary Materials. They read only the per-run records and the
per-window scores; the evaluation code is that of the pipeline (`code/metrics.py`).

The outputs of the runs reported in the article are stored in `article_results/runs/`. From the repository root:

```
python article_results/unpack_scores.py                                                  # once: extract the scores
python analysis_v05/aggregate_v05.py article_results/runs article_results/aggregated     # all_runs.csv, main_table.csv, budget, events, tolerance,
                                                                                         # fusion, localisation, bootstrap, timing, sensitivity tables (CSV)
python analysis_v05/make_tables_v05.py article_results/aggregated tables                 # LaTeX table bodies
python analysis_v05/make_supplement_v05.py article_results/aggregated tables supplementary_tables.tex    # Tables S1 to S13
python analysis_v05/make_figures_v05.py article_results/runs article_results/aggregated article_results/figures
```

`aggregate_v05.py` imports `code/metrics.py` from this repository (set `A2_CODE` to point elsewhere). It takes about ten
minutes on two cores, most of it for the block bootstrap. `all_runs.csv` stores the folder of every run as it was given on
the command line, so the figure script must be started from the same place as the aggregation.

To analyse new runs instead of the stored ones:

1. Run the `v0.5 revision` workflow (input `tasks`: `all`, `smoke`: false). Reruns of failed jobs can be started with a
   comma-separated list of job names (for example `tabicl-hai-k14,timing-hai`). TabICL on HAI and GECCO 2018 runs as
   one job per label budget (`tabicl-hai-k1` ... `tabicl-gecco-k14`), with its context cache.
2. Run the `Collect v0.5 artifacts` workflow with the run ids, oldest first (later runs replace earlier attempts of the
   same job), and download its artifact `v05-collected` (a zip that contains `v05_collected.zip`). Artifacts are kept
   for 30 days.
3. Unzip `v05_collected.zip` into a folder and give that folder to the scripts in place of `article_results/runs`.
