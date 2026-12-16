"""Build the sensor graphs for HAI 23.05.

Three adjacency matrices over the 86 channels are written to work/hai_graphs.npz:
    process : structural prior built from the physical boiler graph shipped with HAI
              (graph/boiler/phy_boiler.json) plus the control-loop structure of P2-P4
              described in the HAI technical report.  No data are used.
    corr    : k-nearest-neighbour graph (k=8) on |Pearson correlation| of the 5-s bin
              means of the two training files that precede the evaluation period.
    none    : identity (no message passing) - the ablation control.
"""
import re
import numpy as np
from config import WORK, GRAPH_DIR

K_CORR = 8

# --- P1: HAI channel -> equipment node of the shipped physical boiler graph -------------
P1_MAP = {
    "P1_FCV01D": "FCV01", "P1_FCV01Z": "FCV01", "P1_FCV02D": "FCV02", "P1_FCV02Z": "FCV02",
    "P1_FCV03D": "FCV03", "P1_FCV03Z": "FCV03", "P1_FT01": "FT01", "P1_FT01Z": "FT01",
    "P1_FT02": "FT02", "P1_FT02Z": "FT02", "P1_FT03": "FT03", "P1_FT03Z": "FT03",
    "P1_LCV01D": "LCV01", "P1_LCV01Z": "LCV01", "P1_LIT01": "LIT01",
    "P1_PCV01D": "PCV01", "P1_PCV01Z": "PCV01", "P1_PCV02D": "PCV02", "P1_PCV02Z": "PCV02",
    "P1_PIT01": "PIT01", "P1_PIT01_HH": "PIT01", "P1_PIT02": "PIT02",
    "P1_PP01AD": "PP01A", "P1_PP01AR": "PP01A", "P1_PP01BD": "PP01B", "P1_PP01BR": "PP01B",
    "P1_PP02D": "PP02", "P1_PP02R": "PP02", "P1_PP04": "PP04", "P1_PP04D": "PP04", "P1_PP04SP": "PP04",
    "P1_SOL01D": "SOL01", "P1_SOL03D": "SOL03", "P1_TIT01": "TIT01", "P1_TIT02": "TIT02",
    "P1_TIT03": "TWIT03",
}
# DCS set-point channels of the boiler: attach to the loop they drive (1001 pressure, 1002 level,
# 1003 temperature - see the edge labels of graph/boiler/dcs_100xh.json)
DCS_MAP = {
    "x1001_05_SETPOINT_OUT": ["PCV01", "PIT01"], "x1001_15_ASSIGN_OUT": ["PCV01", "PIT01"],
    "x1002_07_SETPOINT_OUT": ["LCV01", "LIT01"], "x1002_08_SETPOINT_OUT": ["LCV01", "LIT01"],
    "x1003_10_SETPOINT_OUT": ["TIT01", "FCV01"], "x1003_18_SETPOINT_OUT": ["TIT01", "FCV01"],
    "x1003_24_SUM_OUT": ["TIT01", "FCV01"],
    "P1_STSP": ["PP01A", "PP01B", "PP02"],
}
# --- P2 / P3 / P4 groups (complete subgraphs) and cross-group links ------------------------
GROUPS = {
    "P2_speed": ["P2_AutoSD", "P2_ManualSD", "P2_SCO", "P2_SCST", "P2_SIT01", "P2_RTR", "P2_VT01"],
    "P2_vib": ["P2_VIBTR01", "P2_VIBTR02", "P2_VIBTR03", "P2_VIBTR04",
               "P2_VTR01", "P2_VTR02", "P2_VTR03", "P2_VTR04"],
    "P2_status": ["P2_24Vdc", "P2_ATSW_Lamp", "P2_AutoGO", "P2_Emerg", "P2_MASW", "P2_MASW_Lamp",
                  "P2_ManualGO", "P2_OnOff", "P2_TripEx"],
    "P3": ["P3_FIT01", "P3_LCP01D", "P3_LCV01D", "P3_LH01", "P3_LIT01", "P3_LL01", "P3_PIT01"],
    "P4_HT": ["P4_HT_FD", "P4_HT_PO", "P4_HT_PS", "P4_LD"],
    "P4_ST": ["P4_ST_FD", "P4_ST_GOV", "P4_ST_LD", "P4_ST_PO", "P4_ST_PS", "P4_ST_PT01", "P4_ST_TT01", "P4_LD"],
}
CROSS = [
    # turbine speed <-> vibration and status
    ("P2_SIT01", "P2_VIBTR01"), ("P2_SIT01", "P2_VIBTR02"), ("P2_SIT01", "P2_VIBTR03"), ("P2_SIT01", "P2_VIBTR04"),
    ("P2_OnOff", "P2_SCO"), ("P2_AutoGO", "P2_AutoSD"), ("P2_ManualGO", "P2_ManualSD"), ("P2_Emerg", "P2_SCO"),
    # water treatment discharge drives the hydro-turbine model of the HIL simulator
    ("P3_FIT01", "P4_HT_PO"), ("P3_LCV01D", "P4_HT_PO"), ("P3_LCP01D", "P4_HT_PO"), ("P3_LIT01", "P4_LD"),
    # boiler pressure and temperature feed the steam-turbine model
    ("P1_PIT01", "P4_ST_PT01"), ("P1_TIT01", "P4_ST_TT01"), ("P1_PIT01", "P4_ST_GOV"),
    # turbine process synchronised with the steam-turbine generator model
    ("P2_SIT01", "P4_ST_GOV"), ("P2_SCO", "P4_ST_PO"), ("P2_AutoSD", "P4_ST_PO"),
]


def physical_edges():
    txt = open(GRAPH_DIR / "phy_boiler.json").read()
    return re.findall(r'"source": "([^"]+)", "target": "([^"]+)"', txt)


def build_process_graph(cols):
    idx = {c: i for i, c in enumerate(cols)}
    n = len(cols)
    A = np.zeros((n, n), dtype=np.float32)
    eq_edges = set()
    for s, t in physical_edges():
        eq_edges.add((s, t)); eq_edges.add((t, s))
    # equipment -> channels
    eq2ch = {}
    for c, e in P1_MAP.items():
        eq2ch.setdefault(e, []).append(c)
    for c, es in DCS_MAP.items():
        for e in es:
            eq2ch.setdefault(e, []).append(c)
    # channels on the same equipment
    for e, chs in eq2ch.items():
        for a in chs:
            for b in chs:
                if a != b:
                    A[idx[a], idx[b]] = 1
    # channels on connected equipment
    for (e1, e2) in eq_edges:
        for a in eq2ch.get(e1, []):
            for b in eq2ch.get(e2, []):
                if a != b:
                    A[idx[a], idx[b]] = 1
    for g, chs in GROUPS.items():
        for a in chs:
            for b in chs:
                if a != b:
                    A[idx[a], idx[b]] = 1
    for a, b in CROSS:
        A[idx[a], idx[b]] = 1; A[idx[b], idx[a]] = 1
    A = np.maximum(A, A.T)
    return A


def build_corr_graph(cols, k=K_CORR):
    bins = np.load(WORK / "hai_bins.npz")
    X = np.concatenate([bins["hai-train1"], bins["hai-train2"]], 0).astype(np.float64)
    sd = X.std(0)
    C = np.corrcoef(X.T)
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 0.0)
    C[sd < 1e-8, :] = 0; C[:, sd < 1e-8] = 0
    n = len(cols)
    A = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        order = np.argsort(-np.abs(C[i]))[:k]
        for j in order:
            if abs(C[i, j]) > 0:
                A[i, j] = 1
    A = np.maximum(A, A.T)
    return A, np.abs(C)


def main():
    cols = [str(c) for c in np.load(WORK / "hai_windows.npz")["cols"]]
    assert set(P1_MAP) | set(DCS_MAP) | {c for g in GROUPS.values() for c in g} == set(cols), \
        set(cols) - (set(P1_MAP) | set(DCS_MAP) | {c for g in GROUPS.values() for c in g})
    A_proc = build_process_graph(cols)
    A_corr, C = build_corr_graph(cols)
    A_none = np.eye(len(cols), dtype=np.float32)
    np.savez(WORK / "hai_graphs.npz", process=A_proc, corr=A_corr, none=A_none, absC=C.astype(np.float32),
             cols=np.array(cols))
    for name, A in [("process", A_proc), ("corr", A_corr)]:
        deg = A.sum(1)
        print(f"{name}: edges={int(A.sum()//2)} mean_degree={deg.mean():.1f} isolated={int((deg==0).sum())} "
              f"density={A.sum()/(len(cols)*(len(cols)-1)):.3f}")
    ov = (A_proc * A_corr).sum() / 2
    print(f"overlap process/corr edges: {int(ov)} ({ov/ (A_proc.sum()/2):.0%} of process edges are also corr-kNN edges)")


if __name__ == "__main__":
    main()


# --- Graph-type ablation (GRITA meeting, 2 Oct 2026): physical links vs control links ---------------
# HAI ships two kinds of structure for the boiler (P1): the physical graph (pipes between equipment
# items, phy_boiler.json) and seven control-logic graphs of the DCS (dcs_10xxh.json), each the
# function-block diagram of one control loop or sequence with the field items it reads and drives.
# Both variants keep the links between the points of one device (a valve's command and position, a
# pump's command and running state) and the P2-P4 groups and cross-process links of the process graph,
# which have no shipped graph; they differ only in how the P1 devices are joined:
#   phys : points on items joined by a physical edge (the physical part of the process graph); the
#          DCS set-point outputs and the start/stop command, which have no physical location, stay
#          unconnected
#   ctrl : the points of the field items of one control-logic graph form a clique, together with the
#          set-point outputs of that loop (DCS 1001 pressure, 1002 level, 1003 temperature, 1004 pump
#          and heater sequence, 1010 clean-in-place valves, 1020 cooling pump); 'PP01' in the logic
#          graphs is the duty/standby pump pair PP01A/PP01B
DCS_LOOP_CHANNELS = {
    "dcs_1001h": ["x1001_05_SETPOINT_OUT", "x1001_15_ASSIGN_OUT"],
    "dcs_1002h": ["x1002_07_SETPOINT_OUT", "x1002_08_SETPOINT_OUT"],
    "dcs_1003h": ["x1003_10_SETPOINT_OUT", "x1003_18_SETPOINT_OUT", "x1003_24_SUM_OUT"],
    "dcs_1004h": ["P1_STSP"],
    "dcs_1020h": ["P1_STSP"],
}
DCS_ALIAS = {"PP01": ["PP01A", "PP01B"]}


def control_loops():
    """Field items of every shipped DCS control-logic graph -> {graph name: [equipment items]}."""
    import ast
    loops = {}
    for f in sorted(GRAPH_DIR.glob("dcs_*.json")):
        d = ast.literal_eval(open(f).read())          # the files are Python dict literals, not strict JSON
        items = []
        for nd in d["nodes"]:
            i = nd["id"]
            if i.replace(".", "").isdigit():
                continue                               # function blocks
            items += DCS_ALIAS.get(i, [i])
        loops[f.stem] = items
    return loops


def build_graph_variants(cols):
    """Physical-only and control-only variants of the HAI process graph (see above)."""
    idx = {c: i for i, c in enumerate(cols)}
    n = len(cols)
    eq2ch = {}
    for c, e in P1_MAP.items():
        eq2ch.setdefault(e, []).append(c)

    def clique(A, chs):
        for a in chs:
            for b in chs:
                if a != b:
                    A[idx[a], idx[b]] = 1

    common = np.zeros((n, n), dtype=np.float32)
    for chs in eq2ch.values():
        clique(common, chs)
    for chs in GROUPS.values():
        clique(common, chs)
    for a, b in CROSS:
        common[idx[a], idx[b]] = common[idx[b], idx[a]] = 1
    phys = common.copy()
    for s, t in physical_edges():
        for a in eq2ch.get(s, []):
            for b in eq2ch.get(t, []):
                if a != b:
                    phys[idx[a], idx[b]] = phys[idx[b], idx[a]] = 1
    ctrl = common.copy()
    for g, items in control_loops().items():
        chs = [c for e in items for c in eq2ch.get(e, [])] + DCS_LOOP_CHANNELS.get(g, [])
        clique(ctrl, sorted(set(chs)))
    return dict(phys=np.maximum(phys, phys.T), ctrl=np.maximum(ctrl, ctrl.T))
