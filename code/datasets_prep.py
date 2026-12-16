"""Generic preparation of the datasets used in the multi-dataset study.

Every dataset is expressed as a list of 1-Hz *segments* (contiguous records) with a split role:
    normal    normal-only record that precedes the evaluation period (normal pool)
    norm_only used for normalisation statistics only (HAI's two later normal records)
    pool      labelled pool - the k labelled events of a run are drawn from here
    eval      evaluation period - never used for any choice
The same windowing as the HAI study is applied to all of them (5-s bins, 60-s windows, 30-s
hop, positive if >= 50 % of the seconds are anomalous, ambiguous in between).

Outputs (work/<name>_windows.npz, <name>_bins.npz, <name>_events.json, <name>_graphs.npz)
share one schema so that run_generic.py can run any of them.

    python datasets_prep.py hai skab smartfarm
    python datasets_prep.py skab --win 24      # window-length variant: 24-bin windows, 12-bin hop -> work/skab_w24_*

The window-length variants (GRITA meeting, 2 Oct 2026) change only the window: the bins, the causal reference, the
events and the event tolerance (12 bins, the window length of the main protocol) are those of the main protocol.
"""
import glob
import json
import sys
import time
import numpy as np
import pandas as pd
from config import WORK, WIN_BINS, HOP_BINS, POS_FRAC

DATA = WORK.parent / "data"
SPLIT_ID = {"normal": 0, "pool": 1, "eval": 2, "norm_only": 3, "calib": 4}

# Time base per dataset: (seconds per sample, samples per bin). Windows are always WIN_BINS bins with a
# hop of HOP_BINS bins, so a bin of 5 s at 1 Hz gives 60-s windows and a bin of one 1-min sample gives
# 12-min windows. All reference constants below are in bins and scale with the bin length.
TIME = {"hai": (1, 5), "skab": (1, 5), "smartfarm": (1, 5), "wdsevent": (1, 5), "gecco": (60, 1)}

# Label values: 0 normal, 1 anomalous (scored), 2 unscored. Value 2 marks seconds that are neither
# counted as anomalous nor as normal: the self-referenced prefix of every record, missing-data stretches,
# and the part of an anomaly beyond half the reference window (an adaptive reference has absorbed it by
# then, so only the onset of a persistent anomaly is scored). Windows that contain unscored seconds and
# no scored anomalous seconds are ambiguous.
UNSCORED = 2

# Normal reference. The *scale* of every point is its standard deviation over the label-free normal
# reference period of the dataset (1.0 for points constant in that period). The *level* is causal and
# local to the physical record, so that a change of operating regime between records or within a long
# record does not turn the whole record into an anomaly:
#   trailing  records of at least REF_LONG_BINS bins: the median over the preceding REF_W_BINS bins
#             (label-free; robust to the anomaly share of the window)
#   prefix    shorter experiment records: the mean of the first REF_MIN_BINS bins, which the SKAB
#             benchmark defines as the normal training part of each record; labelled-pool records,
#             whose labels are known, use the mean of their label-clean seconds instead
# The first REF_MIN_BINS bins of every physical record are referenced to themselves and are excluded
# from every role (split "calib"); anomalies inside them are not scored.
REF_W_BINS = 1440       # 2 h at 5-s bins, 24 h at 1-min bins
REF_MIN_BINS = 80       # 400 s at 5-s bins, 80 min at 1-min bins
REF_LONG_BINS = 720     # 1 h at 5-s bins, 12 h at 1-min bins
# Counter-factual of Section 7.8 (v0.5: on all five datasets): every point relative to the mean and standard deviation
# of the normal reference period, with no causal level (python datasets_prep.py <name> --fixed -> work/<name>_fixed_*)
FIXED_REF = False


# ------------------------------------------------------------------ loaders
def load_hai():
    from config import DATA_DIR
    segs = []
    # v0.5: train3 and train4 were recorded after test2 (the evaluation period); they are no longer used, not
    # even for the normalisation scale (v0.4 used them for the scale only)
    roles = {"hai-train1": "normal", "hai-test1": "pool", "hai-train2": "normal", "hai-test2": "eval"}
    for name, role in roles.items():
        df = pd.read_csv(DATA_DIR / f"{name}.csv")
        ts = pd.to_datetime(df["timestamp"]).to_numpy().astype("datetime64[s]").astype(np.int64)
        cols = [c for c in df.columns if c != "timestamp"]
        X = df[cols].to_numpy(dtype=np.float32)
        lab = np.zeros(len(df), dtype=np.int8)
        lp = DATA_DIR / f"label-{name.split('-')[1]}.csv"
        if lp.exists():
            lab = pd.read_csv(lp)["label"].to_numpy(dtype=np.int8)
        segs.append(dict(name=name, role=role, ts=ts, X=X, lab=lab, cols=cols))
    return segs, dict(merge_gap_s=0, min_event_s=1)


SKAB_COLS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature", "Thermocouple",
             "Voltage", "Volume Flow RateRMS"]
SKAB_TYPES = {"other/1": "leak / addition", "other/2": "leak / addition", "other/3": "leak / addition",
              "other/4": "leak / addition", "other/5": "rotor imbalance", "other/6": "rotor imbalance",
              "other/7": "rotor imbalance", "other/8": "rotor imbalance", "other/9": "rotor imbalance",
              "other/10": "water amount", "other/11": "water amount", "other/12": "cavitation (draining)",
              "other/13": "cavitation (two-phase)", "other/14": "hot water supply"}


def load_skab():
    root = DATA / "SKAB" / "data"
    segs = []
    df = pd.read_csv(root / "anomaly-free" / "anomaly-free.csv", sep=";")
    segs.append(dict(name="anomaly-free", role="normal", ts=_ts(df["datetime"]), X=df[SKAB_COLS].to_numpy(np.float32),
                     lab=np.zeros(len(df), np.int8), cols=SKAB_COLS))
    files = []
    for f in glob.glob(str(root / "*" / "*.csv")):
        if "anomaly-free" in f:
            continue
        d = pd.read_csv(f, sep=";")
        files.append((str(pd.to_datetime(d["datetime"].iloc[0])), f, d))
    files.sort()
    for i, (t0, f, d) in enumerate(files):
        key = f.replace(str(root) + "/", "").replace(".csv", "")
        role = "eval" if key.startswith("valve") else "pool"
        segs.append(dict(name=key, role=role, ts=_ts(d["datetime"]), X=d[SKAB_COLS].to_numpy(np.float32),
                         lab=d["anomaly"].to_numpy(np.int8), cols=SKAB_COLS,
                         type=SKAB_TYPES.get(key, "valve closing (inlet)" if key.startswith("valve1") else "valve closing (outlet)")))
    return segs, dict(merge_gap_s=0, min_event_s=1)


SF_COLS = ["WaterLevel", "WaterPumpToTank", "WaterPumpFromTank", "WaterTemperature", "Ec", "Tds", "LightIntensity",
           "Humidity", "Temperature", "HeatIndex", "AirQuality", "SoilHumidity1", "SoilHumidity2", "Light"]


def load_smartfarm(split_hour=22.0):
    df = pd.read_csv(DATA / "Smart-Farm-IDS" / "Smart-Farm-IDS.csv", encoding="utf-8-sig")
    ts = pd.to_datetime(df["Timestamp"], format="%d.%m.%Y %H:%M:%S").to_numpy().astype("datetime64[s]").astype(np.int64)
    # the source file rolls the date over two hours late (rows 79,200-86,399 carry 14.6.2024 instead of
    # 15.6.2024); the record is otherwise a contiguous 1-Hz sequence, so the clock is rebuilt from the
    # first timestamp and the row index
    ts = ts[0] + np.arange(len(df), dtype=np.int64)
    d = df.copy()
    for c in ["WaterPumpToTank", "WaterPumpFromTank"]:
        d[c] = (d[c] == "Active").astype(np.float32)
    d["Light"] = (d["Light"] == "On").astype(np.float32)
    X = d[SF_COLS].to_numpy(np.float32)
    lab = (df["Class"] != "Normal").to_numpy().astype(np.int8)
    cut = np.searchsorted(ts, ts[0] + int(split_hour * 3600))
    segs = [dict(name="pool-period", role="pool", ts=ts[:cut], X=X[:cut], lab=lab[:cut], cols=SF_COLS, record="farm"),
            dict(name="eval-period", role="eval", ts=ts[cut:], X=X[cut:], lab=lab[cut:], cols=SF_COLS, record="farm")]
    return segs, dict(merge_gap_s=60, min_event_s=60)


def _ts(s):
    return pd.to_datetime(s).to_numpy().astype("datetime64[s]").astype(np.int64)


WDS_COLS = ["Pressure 1 Out", "Pressure 2 Out", "Pressure 3 In", "Pressure 4 In", "Water Flow 1", "Water Flow 2",
            "Water Flow 3", "Water Flow 4", "VFD 1", "VFD 2", "VFD 3", "VFD 4-1", "VFD 4-2", "Analog Valve 1", "Analog Valve 2"]
# (file, role, event type); the cyber-attack recording is one physical record split into a pool part (attacks 1-2)
# and an evaluation part (attacks 3-4); the recordings carry no timestamps and are treated as 1-Hz records
WDS_FILES = [("Clean/CleanData.xlsx", "normal", ""), ("Cyberattack/CyberEvent1-4.xlsx", "split", "cyberattack"),
             ("Leakage/LeakEvent1.xlsx", "pool", "leak"), ("Sensor Failure/SensorEvent1.xlsx", "pool", "sensor failure"),
             ("Sensor Failure/SensorEvent23.xlsx", "pool", "sensor failure"), ("Leakage/LeakEvent2.xlsx", "eval", "leak"),
             ("Leakage/LeakEvent3.xlsx", "eval", "leak"), ("Sensor Failure/SensorEvent45.xlsx", "eval", "sensor failure"),
             ("Sensor Failure/SensorEvent67.xlsx", "eval", "sensor failure")]
WDS_CYBER_SPLIT = 2700      # row at which the cyber-attack recording is split (between attacks 2 and 3)


def load_wdsevent():
    root = DATA / "WDSEventDB" / "WDSEventDB"
    segs = []
    for k, (f, role, typ) in enumerate(WDS_FILES):
        df = pd.read_excel(root / f)
        X = df[WDS_COLS].to_numpy(np.float32)
        lab = df["Labels"].to_numpy(np.int8)
        base = 10_000_000 * (k + 1)                                  # disjoint synthetic clocks, 1 Hz
        name = f.split("/")[-1].replace(".xlsx", "")
        if role == "split":
            c = WDS_CYBER_SPLIT
            segs.append(dict(name=name + "-A", role="pool", ts=base + np.arange(c), X=X[:c], lab=lab[:c], cols=WDS_COLS,
                             type=typ, record="cyber"))
            segs.append(dict(name=name + "-B", role="eval", ts=base + np.arange(c, len(X)), X=X[c:], lab=lab[c:], cols=WDS_COLS,
                             type=typ, record="cyber"))
        else:
            segs.append(dict(name=name, role=role, ts=base + np.arange(len(X)), X=X, lab=lab, cols=WDS_COLS, type=typ))
    return segs, dict(merge_gap_s=0, min_event_s=1)


GECCO_COLS = ["Tp", "Cl", "pH", "Redox", "Leit", "Trueb", "Cl_2", "Fm", "Fm_2"]


def load_gecco(split_day=43.0):
    """GECCO 2018 industrial challenge: one 1-min record (3 Aug - 8 Nov 2016) of a bulk drinking-water supply;
    EVENT marks water-quality events (original sensor-check events and imputed events). The first split_day
    days are the labelled pool, the rest the evaluation period; missing rows are forward-filled and unscored."""
    df = pd.read_csv(DATA / "GECCO2018" / "1_gecco2018_water_quality.csv", index_col=0)
    # the rows are contiguous 1-min samples in local time (the clock repeats one hour at the end of
    # daylight-saving time on 30 October); the time base is rebuilt from the first timestamp and the row index
    ts = _ts(df["Time"])[0] + 60 * np.arange(len(df), dtype=np.int64)
    lab = (df["EVENT"].astype(str).str.upper() == "TRUE").to_numpy().astype(np.int8)
    miss = df[GECCO_COLS].isna().any(axis=1).to_numpy()
    X = df[GECCO_COLS].ffill().bfill().to_numpy(np.float32)
    lab = np.where(miss & (lab == 0), UNSCORED, lab).astype(np.int8)
    cut = int(np.searchsorted(ts, ts[0] + int(split_day * 86400)))
    cut -= cut % 1                                                     # one sample per bin: any cut is a bin boundary
    segs = [dict(name="pool-period", role="pool", ts=ts[:cut], X=X[:cut], lab=lab[:cut], cols=GECCO_COLS, record="tfw"),
            dict(name="eval-period", role="eval", ts=ts[cut:], X=X[cut:], lab=lab[cut:], cols=GECCO_COLS, record="tfw")]
    return segs, dict(merge_gap_s=0, min_event_s=60)


def regularize(seg, dt=1, nb=5):
    """Put a segment on a strict grid of dt seconds (forward-filling gaps), so that row-based bins and
    timestamp-based events agree. Segments that are already regular are returned unchanged.
    v0.5: samples filled inside a gap of at least one bin (nb samples) are unscored - a long forward-filled
    stretch is a flat segment that looks like a frozen sensor; single missing samples are filled silently."""
    ts = seg["ts"]
    if len(ts) > 1 and np.all(np.diff(ts) == dt):
        return seg
    grid = np.arange(ts[0], ts[-1] + 1, dt)
    pos = np.searchsorted(ts, grid, side="right") - 1        # last observed row at or before each grid time
    seg = dict(seg); seg["ts"] = grid; seg["X"] = seg["X"][pos]; seg["lab"] = seg["lab"][pos].copy()
    filled = np.ones(len(grid), bool); filled[np.searchsorted(grid, ts)] = False
    d = np.diff(np.concatenate([[0], filled.astype(np.int8), [0]]))
    n_long = 0
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if b - a >= nb:
            seg["lab"][a:b] = UNSCORED; n_long += b - a
    seg["n_gap_filled"] = int(len(grid) - len(ts)); seg["n_gap_unscored"] = int(n_long)
    return seg


LOADERS = {"hai": load_hai, "skab": load_skab, "smartfarm": load_smartfarm, "wdsevent": load_wdsevent, "gecco": load_gecco}


# ------------------------------------------------------------------ normal reference
def reference_zscore(X, policy, sd_global, nb, clean=None, mu_fixed=None):
    """Express the samples of one physical record in units of the causal normal reference.
    nb: samples per bin. `clean` (optional boolean mask) marks the samples known to be normal from the
    record's own labels; it is given for labelled-pool records only, whose level is then that of their
    label-clean samples. Returns (Z, T) with Z the z-scored first T samples (T a multiple of nb)."""
    T = (len(X) // nb) * nb
    C = X.shape[1]
    mb = X[:T].reshape(-1, nb, C).mean(1).astype(np.float64)           # raw bin means
    M = REF_MIN_BINS
    if policy == "prefix":
        n_pref = REF_MIN_BINS * nb
        head = X[clean].astype(np.float64) if clean is not None and clean.sum() >= n_pref // 4 else X[:n_pref].astype(np.float64)
        mu = np.repeat(head.mean(0, keepdims=True), len(mb), 0)
    elif policy == "fixed":                                            # counter-factual: the normal-period mean
        mu = np.repeat(np.asarray(mu_fixed, np.float64)[None, :], len(mb), 0)
    elif policy == "trailing":
        mu = pd.DataFrame(mb).rolling(REF_W_BINS, min_periods=M).median().shift(1).to_numpy().copy()
        mu[:M] = np.median(mb[:M], 0)                                  # self-referenced prefix
    else:
        raise ValueError(policy)
    sd = np.where(sd_global < 1e-8, 1.0, sd_global).astype(np.float64)[None, :].repeat(len(mb), 0)
    Z = (X[:T].astype(np.float64) - np.repeat(mu, nb, 0)) / np.repeat(sd, nb, 0)
    return Z.astype(np.float32), T


# ------------------------------------------------------------------ windowing
def events_from_labels(lab, ts, merge_gap_s=0, min_event_s=1, dt=1):
    """Maximal runs of scored anomalous samples (label 1), merged across gaps shorter than merge_gap_s and
    kept if they contain at least min_event_s seconds of scored anomaly."""
    one = (lab == 1)
    d = np.diff(np.concatenate([[0], one.astype(np.int8), [0]]))
    starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0] - 1
    runs = []
    for s_, e_ in zip(starts, ends):
        # v0.5: runs separated only by unscored samples (e.g. a forward-filled gap inside an anomaly) are one event
        if runs and (ts[s_] - ts[runs[-1][1]] - dt < merge_gap_s or np.all(lab[runs[-1][1] + 1:s_] == UNSCORED)):
            runs[-1][1] = e_
        else:
            runs.append([s_, e_])
    return [(int(ts[s_]), int(ts[e_]) + dt - 1) for s_, e_ in runs if int(one[s_:e_ + 1].sum()) * dt >= min_event_s]


def unscore(lab, dt, nb):
    """Apply the unscored-label rules to one physical record (in place): the self-referenced prefix, and the
    part of every anomaly run beyond half the reference window."""
    lab = lab.copy()
    lab[:REF_MIN_BINS * nb] = np.where(lab[:REF_MIN_BINS * nb] == 1, UNSCORED, lab[:REF_MIN_BINS * nb])
    half = (REF_W_BINS * nb) // 2                                       # samples
    one = (lab == 1)
    d = np.diff(np.concatenate([[0], one.astype(np.int8), [0]]))
    for s_, e_ in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e_ - s_ > half:
            lab[s_ + half:e_] = UNSCORED
    return lab


def prepare(name, win_bins=WIN_BINS, hop_bins=HOP_BINS, out_name=None):
    t_start = time.time()
    out_name = out_name or name
    dt, nb = TIME[name]
    bin_s = dt * nb
    segs, opts = LOADERS[name]()
    segs = [regularize(s, dt, nb) for s in segs]
    filled = sum(s.get("n_gap_filled", 0) for s in segs)
    if filled:
        print(f"  {name}: {filled} samples forward-filled to obtain a regular grid of {dt} s, "
              f"{sum(s.get('n_gap_unscored', 0) for s in segs)} of them in gaps of at least one bin (unscored)")
    cols = segs[0]["cols"]
    # normalisation scale: the normal pool; if there is none, the label-clean samples of the labelled pool
    norm_X = [s["X"] for s in segs if s["role"] == "normal"]
    if not norm_X:
        norm_X = [s["X"][s["lab"] == 0] for s in segs if s["role"] == "pool"]
    Xn = np.concatenate(norm_X, 0).astype(np.float64)
    mu = Xn.mean(0).astype(np.float32); sd = Xn.std(0).astype(np.float32)
    const = sd < 1e-8
    # causal normal reference and unscored labels per physical record (a record may be split into segments)
    Zs, calib_until, policies = {}, {}, {}
    for rec in dict.fromkeys(s.get("record", s["name"]) for s in segs):
        idxs = [i for i, s in enumerate(segs) if s.get("record", s["name"]) == rec]
        lens = [len(segs[i]["X"]) for i in idxs]
        assert all(l % nb == 0 for l in lens[:-1]), "segments of one record must be multiples of the bin length"
        policy = "trailing" if sum(lens) >= REF_LONG_BINS * nb else "prefix"
        policies[rec] = policy
        lab_rec = unscore(np.concatenate([segs[i]["lab"] for i in idxs], 0), dt, nb)
        # v0.5: every short record, labelled-pool records included, uses its causal 400-s prefix (v0.4 used the mean of
        # the label-clean samples of labelled-pool records, which looks at samples after the event)
        pol = "fixed" if FIXED_REF else policy
        Z, T = reference_zscore(np.concatenate([segs[i]["X"] for i in idxs], 0), pol, sd, nb, None, mu_fixed=mu)
        off = 0
        for i, l in zip(idxs, lens):
            Zs[i] = Z[off:min(off + l, T)]; segs[i]["lab"] = lab_rec[off:off + l]; off += l
            calib_until[i] = segs[idxs[0]]["ts"][0] + REF_MIN_BINS * bin_s        # prefix of the physical record
    sd[const] = 1.0
    out = {k: [] for k in ["tab", "node", "frac", "y", "split", "t0", "event", "seg", "sbin"]}
    bins_store, events_all, seg_meta = {}, {}, []
    eid = 0; n_demoted = 0; n_calib = 0
    for si, s in enumerate(segs):
        if s["role"] == "norm_only":
            continue
        Xz = Zs[si]
        T = (len(Xz) // nb) * nb
        Xb = Xz[:T].reshape(-1, nb, Xz.shape[1])
        m, v, mn, mx = Xb.mean(1), Xb.var(1), Xb.min(1), Xb.max(1)
        lab = s["lab"][:T].reshape(-1, nb)
        fr = (lab == 1).mean(1); un = (lab == UNSCORED).any(1); tb = s["ts"][:T:nb]
        bins_store[s["name"]] = m.astype(np.float32)
        bins_store[s["name"] + "__frac"] = np.where(un & (fr == 0), -1.0, fr).astype(np.float32)   # -1: unscored bin
        evs = [(eid + i, a, b) for i, (a, b) in enumerate(events_from_labels(s["lab"], s["ts"], dt=dt, **opts))]
        events_all[s["name"]] = evs
        eid += len(evs)
        starts = np.arange(0, len(m) - win_bins + 1, hop_bins)
        for st in starts:
            sl = slice(st, st + win_bins)
            wm = m[sl].mean(0); wsd = np.sqrt(np.maximum((v[sl] + m[sl] ** 2).mean(0) - wm ** 2, 0))
            stats5 = np.stack([wm, wsd, mn[sl].min(0), mx[sl].max(0), m[st + win_bins - 1] - m[st]], 1)
            node = np.concatenate([stats5, m[sl].T], 1)
            frac = float(fr[sl].mean()); y = 1 if frac >= POS_FRAC else (0 if frac == 0 else -1)
            if y == 0 and un[sl].any():
                y = -1                                                 # unscored samples, no scored anomaly
            t0 = int(tb[st]); t1 = t0 + win_bins * bin_s
            best, ev = 0, -1
            for (k, es, ee) in evs:
                ov = max(0, min(t1, ee + 1) - max(t0, es))
                if ov > best:
                    best, ev = ov, k
            if y == 1 and ev == -1:
                # labelled samples that belong to no retained event (runs shorter than min_event_s):
                # treated as label noise -> ambiguous, excluded from window metrics
                y = -1; n_demoted += 1
            role_id = SPLIT_ID[s["role"]]
            if t0 < calib_until[si]:                                   # self-referenced prefix of the record
                role_id = SPLIT_ID["calib"]; n_calib += 1
            out["tab"].append(stats5.reshape(-1)); out["node"].append(node); out["frac"].append(frac); out["y"].append(y)
            out["split"].append(role_id); out["t0"].append(t0); out["event"].append(ev)
            out["seg"].append(si); out["sbin"].append(int(st))
        seg_meta.append(dict(idx=si, name=s["name"], role=s["role"], n_seconds=int(len(s["X"]) * dt), n_events=len(evs),
                             type=s.get("type", ""), event_types=s.get("event_types", None)))
    arr = {k: np.asarray(v) for k, v in out.items()}
    arr["tab"] = arr["tab"].astype(np.float32); arr["node"] = arr["node"].astype(np.float32)
    np.savez_compressed(WORK / f"{out_name}_windows.npz", **arr, cols=np.array(cols), mu=mu, sd=sd)
    np.savez_compressed(WORK / f"{out_name}_bins.npz", **bins_store)
    json.dump(dict(events={k: [list(e) for e in v] for k, v in events_all.items()}, segments=seg_meta, options=opts,
                   time=dict(dt_s=dt, bin_s=bin_s, win_s=win_bins * bin_s, hop_s=hop_bins * bin_s, win_bins=win_bins,
                             tol_s=WIN_BINS * bin_s),
                   reference=dict(policies=policies, level_window_s=REF_W_BINS * bin_s, prefix_s=REF_MIN_BINS * bin_s,
                                  long_record_s=REF_LONG_BINS * bin_s, onset_scored_s=REF_W_BINS * bin_s // 2)),
              open(WORK / f"{out_name}_events.json", "w"), indent=1)
    y, sp = arr["y"], arr["split"]
    for role, sid in SPLIT_ID.items():
        msk = sp == sid
        if msk.any():
            print(f"  {name} {role:9s}: windows={msk.sum():6d} pos={(y[msk]==1).sum():4d} amb={(y[msk]==-1).sum():4d} "
                  f"neg={(y[msk]==0).sum():6d} events={sum(len(events_all[s['name']]) for s in segs if s['role']==role)}")
    ev_eval = [e for s in segs if s["role"] == "eval" for e in events_all.get(s["name"], [])]
    n_ev_excl = sum(1 for (k, a, b) in ev_eval if not ((arr["split"] == SPLIT_ID["eval"]) & (arr["event"] == k)).any())
    pol = {p: sum(1 for v in policies.values() if v == p) for p in ("trailing", "prefix")}
    print(f"  time base: {dt} s samples, {bin_s} s bins, {win_bins * bin_s} s windows; reference policy: {pol}; constant channels "
          f"in normal data: {int(const.sum())}; prefix windows excluded: {n_calib}; positive windows without a retained event "
          f"demoted to ambiguous: {n_demoted}; evaluation events with no evaluation window: {n_ev_excl}; done in {time.time()-t_start:.0f}s")
    return arr


# ------------------------------------------------------------------ graphs
def corr_graph(name, cols, k):
    bins = np.load(WORK / f"{name}_bins.npz")
    ev = json.load(open(WORK / f"{name}_events.json"))
    segs = [s for s in ev["segments"] if s["role"] == "normal"]
    if segs:
        X = np.concatenate([bins[s["name"]] for s in segs], 0)
    else:   # no normal-only record: use the label-clean bins of the pool
        X = np.concatenate([bins[s["name"]][bins[s["name"] + "__frac"] == 0] for s in ev["segments"] if s["role"] == "pool"], 0)
    X = X.astype(np.float64); sd = X.std(0)
    C = np.nan_to_num(np.corrcoef(X.T), nan=0.0); np.fill_diagonal(C, 0.0)
    C[sd < 1e-8, :] = 0; C[:, sd < 1e-8] = 0
    n = len(cols); A = np.zeros((n, n), np.float32)
    for i in range(n):
        for j in np.argsort(-np.abs(C[i]))[:k]:
            if abs(C[i, j]) > 0:
                A[i, j] = 1
    return np.maximum(A, A.T)


def group_graph(cols, groups, cross):
    idx = {c: i for i, c in enumerate(cols)}; n = len(cols); A = np.zeros((n, n), np.float32)
    for g in groups:
        for a in g:
            for b in g:
                if a != b:
                    A[idx[a], idx[b]] = 1
    for a, b in cross:
        A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1
    return A


def build_graphs(name, out_name=None):
    out_name = out_name or name
    cols = [str(c) for c in np.load(WORK / f"{out_name}_windows.npz")["cols"]]
    n = len(cols)
    extra = {}
    if name == "hai":
        from graphs import build_process_graph, build_graph_variants
        A_proc = build_process_graph(cols); k = 8
        extra = build_graph_variants(cols)            # physical-only and control-only variants (graph-type ablation)
    elif name == "skab":
        motor = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Voltage", "Temperature"]
        loop = ["Pressure", "Thermocouple", "Volume Flow RateRMS"]
        cross = [("Current", "Volume Flow RateRMS"), ("Current", "Pressure"), ("Accelerometer1RMS", "Pressure"),
                 ("Accelerometer2RMS", "Pressure"), ("Accelerometer1RMS", "Volume Flow RateRMS"),
                 ("Accelerometer2RMS", "Volume Flow RateRMS"), ("Temperature", "Thermocouple")]
        A_proc = group_graph(cols, [motor, loop], cross); k = 3
    elif name == "smartfarm":
        water = ["WaterLevel", "WaterPumpToTank", "WaterPumpFromTank", "WaterTemperature", "Ec", "Tds"]
        env = ["LightIntensity", "Humidity", "Temperature", "HeatIndex", "AirQuality", "Light"]
        soil = ["SoilHumidity1", "SoilHumidity2"]
        cross = [("WaterPumpFromTank", "SoilHumidity1"), ("WaterPumpFromTank", "SoilHumidity2"),
                 ("WaterLevel", "SoilHumidity1"), ("WaterLevel", "SoilHumidity2"),
                 ("WaterTemperature", "Temperature"), ("Humidity", "SoilHumidity1"), ("Humidity", "SoilHumidity2")]
        A_proc = group_graph(cols, [water, env, soil], cross); k = 4
    elif name == "wdsevent":
        # four pump lines, each with its variable-frequency drive, pressure transmitter and flow meter; the two
        # analog valves throttle the common circuit and are attached to every flow meter
        lines = [["Pressure 1 Out", "Water Flow 1", "VFD 1"], ["Pressure 2 Out", "Water Flow 2", "VFD 2"],
                 ["Pressure 3 In", "Water Flow 3", "VFD 3"], ["Pressure 4 In", "Water Flow 4", "VFD 4-1", "VFD 4-2"],
                 ["Analog Valve 1", "Analog Valve 2"]]
        cross = [("Pressure 1 Out", "Pressure 2 Out"), ("Pressure 2 Out", "Pressure 3 In"), ("Pressure 3 In", "Pressure 4 In"),
                 ("Water Flow 1", "Water Flow 2"), ("Water Flow 2", "Water Flow 3"), ("Water Flow 3", "Water Flow 4")]
        cross += [(v, f) for v in ["Analog Valve 1", "Analog Valve 2"] for f in ["Water Flow 1", "Water Flow 2", "Water Flow 3", "Water Flow 4"]]
        A_proc = group_graph(cols, lines, cross); k = 3
    elif name == "gecco":
        # the six water-quality indicators are measured on the same bypassed stream (one clique); temperature acts on
        # the chemistry, and each flow line feeds the chlorine-dioxide sensor of its measuring station
        quality = ["Cl", "pH", "Redox", "Leit", "Trueb", "Cl_2"]
        cross = [("Tp", q) for q in ["Cl", "Cl_2", "pH", "Redox"]] + [("Fm", "Cl"), ("Fm", "Trueb"), ("Fm", "Leit"), ("Fm_2", "Cl_2"), ("Fm", "Fm_2")]
        A_proc = group_graph(cols, [quality], cross); k = 3
    else:
        raise ValueError(name)
    A_corr = corr_graph(out_name, cols, k)
    np.savez(WORK / f"{out_name}_graphs.npz", process=A_proc, corr=A_corr, none=np.eye(n, dtype=np.float32), cols=np.array(cols), **extra)
    for g, A in [("process", A_proc), ("corr", A_corr)] + list(extra.items()):
        deg = A.sum(1)
        print(f"  {name} {g}: edges={int(A.sum()//2)} mean_degree={deg.mean():.1f} isolated={int((deg==0).sum())}")
    print(f"  overlap: {int((A_proc*A_corr).sum()//2)} edges in both")


if __name__ == "__main__":
    args = sys.argv[1:]
    win = WIN_BINS
    fixed = "--fixed" in args
    if fixed:
        args.remove("--fixed"); FIXED_REF = True
    if "--win" in args:
        i = args.index("--win"); win = int(args[i + 1]); del args[i:i + 2]
    for name in args or ["hai", "skab", "smartfarm", "wdsevent", "gecco"]:
        out = name if win == WIN_BINS else f"{name}_w{win}"
        out = out + "_fixed" if fixed else out
        print(f"== {out} ({win}-bin windows, {max(1, win // 2)}-bin hop) ==")
        prepare(name, win_bins=win, hop_bins=max(1, win // 2), out_name=out)
        build_graphs(name, out)
