# Graph Neural Networks versus Tabular Foundation Models for Label-Scarce Anomaly Detection in Water Infrastructure: A Comparison on Five Datasets

Code, stored runs and analysis scripts of the article by Bilal Boukoftane, Juan Miguel Navarro Ruiz and Antonio Pita Lozano
(Research Group in Advanced Telecommunications, Universidad Católica San Antonio de Murcia, Spain), submitted for publication.

The study compares 13 detectors on five public datasets of water infrastructure, with 1 to 14 labelled events and one
chronological protocol: graph neural networks, tabular foundation models (TabPFN, TabICL), few-label deep detectors,
gradient boosting and zero-label references.

An interactive companion, the [Water Digital Twin](https://boukoftanebilal.github.io/water-digital-twin/), replays the
evaluation period of each dataset with the recorded sensor values and the stored scores of the detectors, and lets you
inject faults into the replay.

The article can be checked at two levels:

1. **From the stored runs, without training.** Every table and figure is recomputed from the per-run records and the
   per-window scores kept in `article_results/runs/`. This takes about a quarter of an hour on two CPU cores.
2. **From the raw datasets.** The workflow `.github/workflows/v05.yml` runs every experiment on GitHub Actions; the same
   jobs can be run by hand.

**On Windows**, keep the repository in a folder with a short path, for example `git clone <address> C:\gnn-tfm`, or
extract the ZIP file to such a folder. The repository name is long and the stored runs sit several folders deep, while
Windows limits a file path to 260 characters by default.

## Contents

| Path | Content |
|---|---|
| `code/` | The pipeline: preparation of the datasets with the causal normal reference (`datasets_prep.py`), sensor graphs (`graphs.py`), models (`models.py`), label-budget sweep and scoring (`run_generic.py`), evaluation (`metrics.py`), label timing (`label_lag.py`), cost pass (`timing_v05.py`) |
| `ci/` | Plan of the jobs (`plan.py`), environment of a job (`setup.sh`) and the job itself (`run_task.sh`) |
| `.github/workflows/` | `v05.yml` ran every experiment, one job per task and dataset; `collect.yml` merges the outputs of several runs |
| `article_results/runs/` | Outputs of the 2,101 runs behind the article (main sweep and sensitivity runs, 5 November 2026): per-run records, per-window scores, window metadata, event lists, sensor graphs and the cost pass |
| `article_results/aggregated/` | Tables computed from the stored runs by `analysis_v05/aggregate_v05.py` (CSV) |
| `article_results/threshold_events/` | Outputs of the threshold and event-level analyses of `analysis_v07/` (CSV, JSON) |
| `article_results/figures/` | The figures of the article and of its Supplementary Materials, as written by the scripts (PNG) |
| `analysis_v05/` | Scripts for the main results: aggregation, tables, figures |
| `analysis_v07/` | Scripts for the threshold sensitivity and for the event-level analysis |
| `docs/V05_REVISION.md` | Notes on the protocol as implemented, the models and the sensitivity runs |
| `results/` | Output folder of new runs. It holds two input files of the analysis: the class of every labelled event of Smart-Farm-IDS and of GECCO 2018 (`*_event_classes.json`), as described in the Supplementary Materials |
| `get_data.sh` | Downloads the five datasets into `data/` |
| `setup_tabpfn_v1.sh`, `setup_tabpfn_current.sh` | Separate environments for the two generations of TabPFN |

The names `v05` and `v07` are the numbers of the manuscript drafts in which the material was introduced: the experiments
and the main tables date from draft 0.5, the threshold and event-level analyses from draft 0.7. The submitted article is
draft 0.8, which revised the wording and added one descriptive analysis (`analysis_v07/threshold_vs_detector.py`).

`article_results/README.md` lists every result file and the table or figure it feeds.

## Datasets

The datasets are public and are not redistributed here; `get_data.sh` fetches them (about 750 MB, no login needed).

| Key | Dataset | Source | Licence |
|---|---|---|---|
| `hai` | HAI 23.05 (industrial control testbed, attacks) | https://github.com/icsdataset/hai | CC BY-SA 4.0 |
| `skab` | SKAB (water-circulation testbed, faults) | https://github.com/waico/SKAB, doi:10.34740/KAGGLE/DSV/1693952 | GPL-3.0 (repository) |
| `smartfarm` | Smart-Farm-IDS (irrigation, tampering) | https://github.com/kadirileri/Smart-Farm-IDS | CC BY 4.0 |
| `wdsevent` | WDSEventDB (water-distribution testbed, leaks, sensor failures, attacks) | doi:10.5281/zenodo.17547955 | CC BY 4.0 |
| `gecco` | GECCO 2018 Industrial Challenge (drinking-water quality) | doi:10.5281/zenodo.3884398 | CC BY 4.0 |

## Detectors

| Key | Detector | Needs labels |
|---|---|---|
| `tabpfn_v1` | TabPFN, first-generation checkpoint | yes |
| `tabicl` | TabICL | yes |
| `hgb` | Gradient boosting | yes |
| `devnet` | DevNet | yes |
| `deepsad` | Deep SAD | yes |
| `gnn_process` | Graph attention classifier on the process graph | yes |
| `gnn_corr` | The same classifier on the correlation graph | yes |
| `gnn_none` | The same classifier without a graph | yes |
| `iforest` | Isolation Forest | no |
| `pca_spe` | PCA-SPE | no |
| `usad` | USAD | no |
| `gdn` | GDN | no |
| `chronos` | Chronos-Bolt | no |

`always_on` is the trivial reference that raises an alarm on every window. The sensitivity runs add variants of these
detectors (`docs/V05_REVISION.md`).

## Protocol in brief

- Every dataset is divided in time into a normal pool, a labelled pool (the only source of labelled anomalies) and an
  evaluation period that is used once, to score.
- Every measurement is expressed relative to a causal normal reference that uses no labels and no later data.
- Windows have twelve bins with a six-bin hop (60 s and 30 s at 1 Hz; 12 min and 6 min on GECCO 2018).
- For a label budget of 1, 2, 4, 7 or 14 events (at most 10 on Smart-Farm-IDS and 4 on WDSEventDB) and five label draws,
  the labelled events are drawn from the labelled pool. The zero-label references use three seeds.
- The validation split is grouped by event and blocked in time, with a purge of the training windows that overlap it.
- Two rules set the alarm threshold before the evaluation period is scored: the threshold that maximises F1 on the
  validation split, and a false-alarm budget of 1 % on held-out normal windows.
- Metrics: window-level AUROC, AUC-PR, VUS-PR and F1; event recall, window precision, event F1, false-alarm episodes per
  hour of normal operation and delay.

The article gives the full description; `docs/V05_REVISION.md` gives the implementation notes.

## Reproducing the tables and figures from the stored runs

Python 3.11 or later with `numpy`, `pandas`, `scipy`, `scikit-learn` and `matplotlib`. Run from the repository root.

```bash
python article_results/unpack_scores.py          # extracts the per-window scores (120 MB) next to the run records

# Main results: Tables 3 and 4, Figures 3 and 5, Supplementary Tables S1 to S19 and Figures S1 to S5
python analysis_v05/aggregate_v05.py article_results/runs article_results/aggregated      # about ten minutes
python analysis_v05/make_tables_v05.py article_results/aggregated tables
python analysis_v05/make_supplement_v05.py article_results/aggregated tables supplementary_tables.tex
python analysis_v05/make_figures_v05.py article_results/runs article_results/aggregated article_results/figures

# Threshold sensitivity and event-level analysis: Tables 5 to 7, Figures 1, 4 and 6, Supplementary Tables S20 to S26
cd analysis_v07
python threshold.py && python threshold_stats.py && python threshold_vs_detector.py
python hypotheses.py && python profiles.py && python scorecard.py
python gen_tables.py && python difficulty.py
python fig_workflow.py && python fig_threshold.py && python fig_why.py
```

The scripts overwrite the files of `article_results/`, so `git status` shows whether a run changed anything. On
16 December 2026 this chain reproduced, from the stored runs, every row of the tables of the article and of its
Supplementary Materials and every output file of `article_results/threshold_events/` byte for byte.

Two scripts also need the prepared datasets and are therefore not part of the chain above:
`analysis_v07/events.py` (characteristics of the 118 evaluation events) and `analysis_v07/fig_terms.py` (Figure 2).

```bash
bash get_data.sh
(cd code && for ds in hai skab smartfarm wdsevent gecco; do python datasets_prep.py $ds; done)
(cd analysis_v07 && python events.py && R2C=0.3 python events.py && python fig_terms.py)
```

## Running the experiments again

On GitHub: *Actions → v0.5 revision → Run workflow*. With `smoke` ticked the workflow runs a short check (SKAB and one
HAI job, two label budgets, one seed); with `tasks` = `all` and `smoke` unticked it runs every job of `ci/plan.py`. Each job uploads its output as an artifact;
`collect.yml` merges the artifacts of one or more runs into one archive with the layout of `article_results/runs/`.

By hand, for one job (here the gradient-boosting and few-label deep detectors on SKAB):

```bash
bash ci/setup.sh skab ""                       # environment and data of the job
cd code && bash ../ci/run_task.sh main_light skab ""
```

`ci/plan.py` lists the jobs with their task, dataset, argument and environments. Fixed choices are in
`code/config.py` and at the top of `code/datasets_prep.py`. Package versions are pinned where a result depends on them:
`tabicl==2.2.0`, `chronos-forecasting==2.3.2`, `tabpfn==0.1.10` for the first-generation TabPFN (patched by
`setup_tabpfn_v1.sh`) and `tabpfn==9.1.0` for the second generation.

## Licence

The code is released under the MIT licence (`LICENSE`). `code/tsbad_basic_metrics.py` is taken unmodified from TSB-AD
(https://github.com/TheDatumOrg/TSB-AD) and keeps its Apache 2.0 licence. The datasets keep their own licences (table
above). Result files derived from HAI 23.05 are released under CC BY-SA 4.0, as the licence of that dataset requires.

## Citation

Please cite the article; `CITATION.cff` holds the reference, which will be completed when the article is published.
