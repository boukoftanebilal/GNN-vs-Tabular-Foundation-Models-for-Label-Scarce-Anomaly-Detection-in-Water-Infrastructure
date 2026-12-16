"""Shared configuration for the Article 2 experiments (HAI 23.05, GNN vs TabPFN)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "hai2305"
GRAPH_DIR = ROOT / "data" / "hai" / "graph" / "boiler"
WORK = ROOT / "work"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
for d in (WORK, RESULTS, FIGS):
    d.mkdir(parents=True, exist_ok=True)

# Windowing (all at the native 1 Hz sampling of HAI)
BIN_S = 5           # seconds per sub-bin
WIN_BINS = 12       # 12 bins = 60 s window
HOP_BINS = 6        # 6 bins = 30 s hop
POS_FRAC = 0.5      # window is positive if >= 50 % of its seconds are under attack
                    # 0 < frac < 0.5 -> ambiguous (excluded from window-level metrics)

TRAIN_FILES = ["hai-train1", "hai-train2", "hai-train3", "hai-train4"]
LABEL_POOL_FILE = "hai-test1"   # labelled pool (15 h, 14 attacks) - budgets are drawn from here
TEST_FILE = "hai-test2"         # held-out evaluation (64 h, 38 attacks) - never touched for selection

SEEDS = [0, 1, 2, 3, 4]
EVENT_BUDGETS = [1, 2, 4, 7, 14]   # number of labelled attack events available for training
N_NORMAL_TRAIN = 1000              # normal windows drawn from the training files for the labelled table
