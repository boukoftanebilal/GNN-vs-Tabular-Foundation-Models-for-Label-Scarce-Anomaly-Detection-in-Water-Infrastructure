# Results behind the article

Everything the article reports is computed from the files in `runs/`. The other three folders hold what the analysis
scripts write, so that a table or a figure can be traced without running anything.

Dataset keys: `hai` (HAI 23.05), `skab` (SKAB), `smartfarm` (Smart-Farm-IDS), `wdsevent` (WDSEventDB), `gecco` (GECCO 2018).

## `runs/`: the stored runs

Output of the workflow `.github/workflows/v05.yml` (runs of 5 November 2026), merged by `collect.yml`: 2,101 runs.
A run is one detector fitted and scored once (one label budget and one label draw, or one seed of a zero-label reference).

| Folder | Jobs | Content |
|---|---|---|
| `main/<dataset>_<group>/` | `tfm` (TabPFN), `tabicl`, `gnn`, `light` (gradient boosting, DevNet, Deep SAD), `zero` (zero-label references) | The main sweep: 1,335 runs. On HAI and GECCO 2018, TabICL ran as one job per label budget (`<dataset>_tabicl_k<k>`) |
| `extra/<dataset>_extra/` | | Context composition of TabPFN and hyper-parameters varied one at a time: 331 runs |
| `fixed/<dataset>_fixed/` | | The counterfactual with a fixed normal reference: 155 runs |
| `window/<dataset>_w6/`, `_w24/` | | Windows of 6 and of 24 bins: 180 runs |
| `tabpfn2/<dataset>_tabpfn2_k<k>/` | | Second-generation TabPFN at budgets of 1, 4 and 14 events: 70 runs |
| `graphtype/hai_graphtype/` | | HAI with physical links only or control links only: 30 runs |
| `timing/<dataset>/timing_v05.jsonl` | | The cost pass: fitting time, latency, peak memory and size of every model |
| `meta/` | | For the main protocol and for each variant (`_fixed`, `_w6`, `_w24`): `<name>_windows_meta.npz` (label, split, start time, event and record of every window), `<name>_events.json` (records, events, time base, reference policy) and `<name>_graphs.npz` (the sensor graphs: `process`, `corr`, `none`, and for HAI also `phys` and `ctrl`) |

In every job folder:

- `runs.jsonl`: one record per run, with the settings, the thresholds and every window-level and event-level metric;
- `scores.zip`: the per-window scores. `<model>_k<k>_s<seed>.npy` holds the scores of the evaluation windows in the order
  of `meta/<name>_windows_meta.npz`, and `<model>_k<k>_s<seed>_val.npz` (supervised models) the scores and labels of
  the validation split. Zero-label references have `k0` in the name.
  `python article_results/unpack_scores.py` extracts all archives into `scores/` folders, which the scripts read;
- in `main/<dataset>_light/` also `event_meta.json` and `analyses/label_lag_*.csv` (label timing and footprint of every
  labelled event).

`runs/SHA256SUMS` lists the checksum of every `scores.zip`.

## `aggregated/`: written by `analysis_v05/aggregate_v05.py`

| File | Content | Used for |
|---|---|---|
| `all_runs.csv` | Every run on one line, all metrics | Figures 3 and 5, Figures S1 to S4 |
| `main_table.csv` | Mean and standard deviation per dataset and model at the full budget and for the zero-label references | Table 4, Tables S1 and S18 |
| `budget_table.csv` | The same per label budget | Tables S2 and S3 |
| `windows_table.csv` | Windows and events per dataset and role | Table 3 |
| `random_reference.csv` | A random alarm at a rate of 1 % | Tables 4 and S1 |
| `bootstrap.csv` | Paired differences in AUROC with block-bootstrap intervals | Table S15 |
| `tolerance.csv` | Event recall and false alarms at four event tolerances | Table S4 |
| `label_lag_events.csv`, `label_lag_summary.csv` | Label timing and footprint of the labelled events | Table S14 |
| `events_by_fp.csv`, `events_n_fp.csv`, `events_pooled_fp.csv` | Event recall by footprint class | Table S13 |
| `events_by_cls.csv`, `events_n_cls.csv` | Event recall by class of event | Figure S5 |
| `events_seen_unseen.csv`, `events_seen_share.csv` | Event recall on affected channels seen or not seen in the labels | Table S16 |
| `events_never_detected.json` | Evaluation events that no model detected | Results text |
| `fusion.csv`, `fusion_chosen.csv`, `fusion_runs.csv` | Two-stage combination of TabPFN with the process-graph GNN | Table S17 |
| `localisation.csv`, `localisation_runs.csv` | Localisation from the node logits of the GNN | Table S7 |
| `timing.csv` | The cost pass | Table S19 |
| `sens_graphtype.csv` | HAI: physical or control links | Table S5 |
| `sens_features.csv` | Equal input features | Table S6 |
| `sens_fixed.csv` | Fixed against causal normal reference | Table S8 |
| `sens_window.csv` | Window length | Table S9 |
| `sens_tabpfn_gen.csv` | TabPFN generations and TabICL | Table S10 |
| `sens_density.csv` | Composition of the TabPFN context | Table S11 |
| `sens_hyper.csv` | Hyper-parameters | Table S12 |

The column `resdir` of `all_runs.csv` is the folder of the run relative to the repository root.

The classes of the events of Smart-Farm-IDS and GECCO 2018 are read from `results/smartfarm_event_classes.json` and
`results/gecco_event_classes.json` (class, largest shift in standard deviations, channel and duration of every labelled
event); the classes of the other datasets come from the records of the runs.

## `threshold_events/`: written by the scripts of `analysis_v07/`

| File | Written by | Content | Used for |
|---|---|---|---|
| `threshold_runs.csv`, `threshold_summary.csv`, `threshold_curves.json` | `threshold.py` | Every full-budget run and every zero-label run re-scored at every false-alarm budget | Figure 4, Table S20 |
| `threshold_stats.json`, `threshold_family_table.csv` | `threshold_stats.py` | Loss of each calibration rule, variance shares, Friedman tests, stability | Table 5, Section 3.3 |
| `threshold_vs_detector.json` | `threshold_vs_detector.py` | Share of the variance of the event F1 due to the budget, to the detector and to their combination | Section 3.3 |
| `events_table.csv`, `events_draws.csv`, `coupling.json` | `events.py` | The 118 evaluation events: sensors moved, relation disruption, seen channel, and their detection by every detector | Input of the scripts below |
| `events_table_r2_0.3.csv`, `coupling_r2_0.3.json` | `R2C=0.3 python events.py` | The same with a looser coupling criterion | Section S7 |
| `events_table_full.csv`, `hypotheses.json` | `hypotheses.py` | The events with their detectability at matched false-alarm rates; the five hypotheses (permutation tests within datasets, bootstrap intervals) | Table 6, Tables S21 to S23 and S26 |
| `profile_corr.csv`, `profiles.json`, `recall_by_category.csv`, `recall_by_dataset.csv` | `profiles.py` | Agreement between detectors, event recall by category and by dataset | Figure 6, Table 7 |
| `scorecard.csv` | `scorecard.py` | Summary of the 13 detectors across the experiments | Table 7 |
| `difficulty.json`, `recall_by_dataset_category.csv` | `difficulty.py` | What makes an event hard, by group of detectors | Tables S24 and S25 |
| `fig_why_values.json` | `fig_why.py` | Values plotted in Figure 6 | Figure 6 |
| `table_facts.json` | `gen_tables.py` | Numbers quoted in the text | Sections 3.5 and 3.9 |

## `figures/`

| File | Figure | Written by |
|---|---|---|
| `fig_workflow.png` | 1 | `analysis_v07/fig_workflow.py` |
| `fig_terms.png` | 2 | `analysis_v07/fig_terms.py` (needs the raw HAI files) |
| `fig_budget.png` | 3 | `analysis_v05/make_figures_v05.py` |
| `fig_threshold.png` | 4 | `analysis_v07/fig_threshold.py` |
| `fig_graph.png` | 5 | `analysis_v05/make_figures_v05.py` |
| `fig_why.png` | 6 | `analysis_v07/fig_why.py` |
| `fig_overview.png` | S1 | `analysis_v05/make_figures_v05.py` |
| `fig_timeline_skab.png`, `fig_timeline_smartfarm.png`, `fig_timeline_gecco.png` | S2 to S4 | `analysis_v05/make_figures_v05.py` |
| `fig_classes.png` | S5 | `analysis_v05/make_figures_v05.py` |

## Licence of the result files

Files derived from HAI 23.05 (the `hai_*` folders, the `hai` rows of the tables and the HAI panels of the figures) are
released under CC BY-SA 4.0, as the licence of that dataset requires.
