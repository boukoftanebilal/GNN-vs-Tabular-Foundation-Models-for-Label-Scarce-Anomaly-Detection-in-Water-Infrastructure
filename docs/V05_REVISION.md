# Protocol as implemented (manuscript draft 0.5, the runs of the article)

Workflow: `.github/workflows/v05.yml` (*Actions → v0.5 revision → Run workflow*; `smoke` = SKAB, budgets 1 and 14, one
seed). The plan of jobs is `ci/plan.py`, the environment of a job `ci/setup.sh`, the job itself `ci/run_task.sh`. The
bundle job merges every job's output into the artifact `v05-bundle` (per-run records, per-window scores, validation
scores, window metadata, label timing, timing pass), from which the tables and figures are built. The outputs of the
runs reported in the article are stored in `article_results/runs/`.

The notes below describe the protocol of these runs. Where they say "v0.4", they refer to an earlier draft whose runs
are not part of this repository.

## Protocol changes
* **Validation split** (`run_generic.make_table`): event-grouped and time-blocked with a purge. With k >= 2 labelled
  events about 20 % of the events (at least one) are validation events; with k = 1 the last 20 % of the event's
  positive windows are. Negatives are split in blocks of 20 consecutive windows of one record (about 20 % of the
  blocks to validation). Training windows that share samples with a validation window of the same record are dropped.
  v0.4 split windows at random, so that overlapping windows of one event fell on both sides.
* **HAI scale**: the normal pool only (train1, train2). v0.4 also used train3/train4, recorded after the evaluation period.
* **Reference of short labelled-pool records**: the causal 400-s prefix, like every other short record (v0.4: the mean
  of the record's label-clean samples, which includes samples after the event).
* **SKAB**: forward-filled stretches of at least one bin (586 s in 9 gaps) are unscored; single missing seconds are
  filled silently. Runs of anomalous samples separated only by unscored samples remain one event.
* **Event metrics**: false alarms use the same tolerance as detections (one window after the label end); event F1 is
  the harmonic mean of event recall and window precision in every record. VUS-PR (TSB-AD, vendored) is recorded.
* **Second operating point** of every supervised run: a 1 % false-alarm budget on held-out normal data (the 99th
  percentile of the validation negatives).
* **GNN initialisation** is seeded from the label draw in every run.

## New models
TabICL (tabular foundation model, `tabicl==2.2.0`, 4 estimators); DevNet and Deep SAD (few-label deep detectors);
PCA-SPE (Q statistic), USAD, GDN with a learned top-k graph (replaces the GDN-style forecaster with a fixed correlation
graph), Chronos-Bolt-small (zero-shot forecasting, `chronos-forecasting==2.3.2`) and an always-on reference (zero-label).
Feature variants: TabPFN v1 and gradient boosting on the 17 node features of every point (`*_node`); the GNN with the 5
window statistics only (`gnn_process5`).

## Sensitivity runs
Window length (6 and 24 bins), fixed normal reference on all five datasets, HAI physical vs control links, TabPFN v2 with
the v1 input limits (k = 1, 4, full), context composition of TabPFN v1 (`tabpfn_v1-pi*`), hyper-parameters
(`gnn_process-b1/-b20/-h16/-h64`, `gnn_corr-kx0.5/-kx2`, `hgb-lr0.1-l15`, `hgb-nocw`, `tabpfn_v1-e16/-p50`), and a clean
timing pass (`timing_v05.py`: one process per model, peak memory, same runner type for every model).
