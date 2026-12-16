#!/usr/bin/env bash
# One v0.5 job (run from code/):  bash ../ci/run_task.sh <task> <dataset> <arg>
# Every job writes what it produced into ../out/<task>/<results-name>/ (uploaded as an artifact, merged by the bundle job).
set -e
task="$1"; ds="$2"; arg="$3"
SEEDS="0,1,2,3,4"; ZSEEDS="0,1,2"; BUDGETS="1,2,4,7,14"
if [ "${SMOKE:-false}" = "true" ]; then SEEDS="0"; ZSEEDS="0"; BUDGETS="1,14"; fi
V1=../v1env/bin/python; CUR=../curenv/bin/python
fresh() { rm -rf "../results/$1"; }   # runs.jsonl is append-only: every job starts from an empty results folder
save() {  # save <task> <results name>
  mkdir -p "../out/$1"; cp -r "../results/$2" "../out/$1/$2"; echo "saved ../results/$2 -> ../out/$1/$2"
}
meta() {  # window metadata without the features, events and graphs of a prepared dataset
  python - "$1" <<'PY'
import sys, numpy as np, shutil, os
n = sys.argv[1]; os.makedirs("../out/meta", exist_ok=True)
d = np.load(f"../work/{n}_windows.npz", allow_pickle=True)
np.savez_compressed(f"../out/meta/{n}_windows_meta.npz", **{k: d[k] for k in d.files if k not in ("tab", "node")})
for f in (f"{n}_events.json", f"{n}_graphs.npz"):
    shutil.copy(f"../work/{f}", f"../out/meta/{f}")
PY
}
case "$task" in
  main_tfm)
    python datasets_prep.py "$ds"; fresh "${ds}_tfm"
    $V1 run_generic.py --dataset "$ds" --out "${ds}_tfm" --models tabpfn_v1,tabpfn_v1_node --budgets "$BUDGETS" --seeds "$SEEDS"
    save main "${ds}_tfm" ;;
  main_tabicl)
    # HAI has 430 tabular columns: one ensemble member and 250 queries at a time keep TabICL within the runner's memory
    if [ "$ds" = "hai" ]; then export TABICL_BATCH=1 TABICL_CHUNK=250; fi
    python datasets_prep.py "$ds"; fresh "${ds}_tabicl"
    python run_generic.py --dataset "$ds" --out "${ds}_tabicl" --models tabicl --budgets "$BUDGETS" --seeds "$SEEDS"
    save main "${ds}_tabicl" ;;
  tabicl_k)
    # TabICL on the two largest tables, one job per label budget, with the context encoded once (kv cache) and one
    # ensemble member at a time; the results go with the main sweep (aggregate_v05.py treats <ds>_tabicl_k<k> as main)
    export TABICL_KV_CACHE=kv TABICL_BATCH=1 TABICL_CHUNK=1000
    python datasets_prep.py "$ds"; n="${ds}_tabicl_k${arg}"; fresh "$n"
    python run_generic.py --dataset "$ds" --out "$n" --models tabicl --budgets "$arg" --seeds "$SEEDS"
    save main "$n" ;;
  main_gnn)
    python datasets_prep.py "$ds"; fresh "${ds}_gnn"
    python run_generic.py --dataset "$ds" --out "${ds}_gnn" --models gnn_process,gnn_corr,gnn_none,gnn_process5 --budgets "$BUDGETS" --seeds "$SEEDS"
    save main "${ds}_gnn" ;;
  main_light)
    python datasets_prep.py "$ds"; fresh "${ds}_light"
    python run_generic.py --dataset "$ds" --out "${ds}_light" --event_meta --models hgb,hgb_node,devnet,deepsad --budgets "$BUDGETS" --seeds "$SEEDS"
    python label_lag.py "$ds"
    mkdir -p "../results/${ds}_light/analyses" && cp ../results/analyses/label_lag_*_"$ds".csv "../results/${ds}_light/analyses/"
    save main "${ds}_light"; meta "$ds" ;;
  main_zero)
    python datasets_prep.py "$ds"; fresh "${ds}_zero"
    python run_generic.py --dataset "$ds" --out "${ds}_zero" --zero iforest,pca_spe,usad,gdn,always_on --seeds "$ZSEEDS" --models ""
    python run_generic.py --dataset "$ds" --out "${ds}_zero" --zero chronos --seeds 0 --models "" || echo "WARNING: Chronos failed"
    save main "${ds}_zero" ;;
  window)
    python datasets_prep.py "$ds" --win "$arg"; n="${ds}_w${arg}"; fresh "$n"
    python run_generic.py --dataset "$n" --zero iforest --seeds "$ZSEEDS" --models ""
    python run_generic.py --dataset "$n" --models hgb,gnn_process --budgets 14 --seeds "$SEEDS"
    $V1 run_generic.py --dataset "$n" --models tabpfn_v1 --budgets 14 --seeds "$SEEDS"
    save window "$n"; meta "$n" ;;
  fixed)
    python datasets_prep.py "$ds" --fixed; n="${ds}_fixed"; fresh "$n"
    python run_generic.py --dataset "$n" --zero iforest,gdn --seeds "$ZSEEDS" --models ""
    python run_generic.py --dataset "$n" --models hgb,gnn_process,gnn_corr,gnn_none --budgets 14 --seeds "$SEEDS"
    $V1 run_generic.py --dataset "$n" --models tabpfn_v1 --budgets 14 --seeds "$SEEDS"
    save fixed "$n"; meta "$n" ;;
  extra)
    python datasets_prep.py "$ds"; n="${ds}_extra"; fresh "$n"
    $V1 run_generic.py --dataset "$ds" --out "$n" --models tabpfn_v1-pi0.02,tabpfn_v1-pi0.10,tabpfn_v1-pi0.50 --budgets 4,14 --seeds "$ZSEEDS"
    python run_generic.py --dataset "$ds" --out "$n" --models gnn_process-b1,gnn_process-b20,gnn_process-h16,gnn_process-h64,gnn_corr-kx0.5,gnn_corr-kx2,hgb-lr0.1-l15,hgb-nocw --budgets 14 --seeds "$SEEDS"
    $V1 run_generic.py --dataset "$ds" --out "$n" --models tabpfn_v1-e16,tabpfn_v1-p50 --budgets 14 --seeds "$SEEDS"
    save extra "$n" ;;
  graphtype)
    python datasets_prep.py hai; fresh hai_graphtype
    python run_generic.py --dataset hai --out hai_graphtype --models gnn_phys,gnn_ctrl --budgets 1,4,14 --seeds "$SEEDS"
    save graphtype hai_graphtype ;;
  tabpfn2)
    python datasets_prep.py "$ds"; n="${ds}_tabpfn2_k${arg}"; fresh "$n"
    TABPFN_MAX_FEATURES=100 TABPFN_MAX_CONTEXT=1000 TABPFN_N_ESTIMATORS=4 \
      $CUR run_generic.py --dataset "$ds" --out "$n" --models tabpfn_v2 --budgets "$arg" --seeds "$SEEDS"
    save tabpfn2 "$n" ;;
  timing)
    if [ "$ds" = "hai" ]; then export TABICL_BATCH=1 TABICL_CHUNK=250; fi
    python datasets_prep.py "$ds"
    python timing_v05.py "$ds" --all
    mkdir -p "../out/timing/$ds" && cp "../results/$ds/timing_v05.jsonl" "../out/timing/$ds/" ;;
  *) echo "unknown task $task"; exit 1 ;;
esac
echo "DONE $task $ds $arg"
