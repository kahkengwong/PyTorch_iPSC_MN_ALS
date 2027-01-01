#!/usr/bin/env python3
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Part2_Features_code.py
# Handcrafted field features and logistic regression, tested with random and
# donor splits and controls.
# Usage  : python Part2_Features_code.py
# Outputs: Part2/ (log, guardrails, workbook, figures)
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
import itertools
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops_table
from skimage.morphology import skeletonize
from skimage.segmentation import expand_labels
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl.styles import Border, Font
try:
    import resource
except ImportError:
    resource = None

# ---- settings ----------------------------------------------------------------
ROOT = Path(os.environ.get("MN_ROOT", Path(__file__).resolve().parent))
DATA = ROOT / "data"
OUT = ROOT / "Part2"
P1C_XLSX = ROOT / "Part1c" / "Part1c_MN_data.xlsx"
P1C_GUARD = ROOT / "Part1c" / "Part1c_MN_guardrails.txt"
PROJ = DATA / "Part1c_MN_proj_uint16.npy"
XLSX = OUT / "Part2_MN_features.xlsx"

CHANNELS = ["DAPI", "BIII", "TDP-43"]
MIN_NUC_AREA = 30
RING_IN, RING_OUT = 3, 8
NEURITE_GAP = 6
MIN_RING_PX = 10
EPS_FRAC = 0.01
LOW_NC = 2.0
CONDENSED_AREA, CONDENSED_DAPI = 0.5, 1.5
C_REG = 1.0
N_FOLDS = 5
SEED_SPLIT, SEED_CTRL = 735921, 908213
PLANT_SHIFT = 2.0
NEG_MAX = 0.65
WORKERS = max(1, (os.cpu_count() or 2) - 2)
COL = {"control": "#2166AC", "als": "#7B3294", "isogenic": "#E08214", "main": "#4D4D4D", "ctrl": "#969696"}

FEATURES = {
    "n_nuclei": "Number of nuclei (objects of at least 30 px in the DAPI mask)",
    "nuc_area_median": "Median nuclear area (px)",
    "nuc_solidity_median": "Median nuclear solidity (area / convex hull area)",
    "nuc_eccentricity_median": "Median nuclear eccentricity",
    "nuc_dapi_median": "Median nuclear DAPI intensity (plate-scaled)",
    "nuc_dapi_cv_median": "Median within-nucleus DAPI coefficient of variation",
    "condensed_frac": "Fraction of nuclei below 0.5 x plate median area and above 1.5 x plate median DAPI",
    "tdp_nuc_median": "Median nuclear TDP-43 intensity (plate-scaled)",
    "tdp_peri_median": "Median perinuclear TDP-43 intensity (ring 3 to 8 px; plate-scaled)",
    "tdp_nc_median": "Median per-nucleus TDP-43 nuclear:perinuclear ratio (background subtracted)",
    "tdp_low_nc_frac": "Fraction of nuclei with TDP-43 nuclear:perinuclear ratio below 2",
    "tdp_nuc_cv_median": "Median within-nucleus TDP-43 coefficient of variation",
    "biii_area_per_nucleus": "BIII-positive area per nucleus (px)",
    "neurite_length_per_nucleus": "BIII skeleton length outside nuclei per nucleus (px)",
    "biii_mean": "Mean BIII intensity in the BIII mask (plate-scaled)",
}
FEATS = list(FEATURES)
BIII_FEATS = ["biii_area_per_nucleus", "neurite_length_per_nucleus", "biii_mean"]
FEATS_NO_BIII = [f for f in FEATS if f not in BIII_FEATS]

LEDGER = []
LOGF = None
CONV = [0]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOGF:
        LOGF.write(line + "\n")
        LOGF.flush()


def guard(gid, status, msg):
    LEDGER.append((gid, status, msg))
    log(f"{gid} {status}: {msg}")
    n = {s: sum(1 for g in LEDGER if g[1] == s) for s in ("PASS", "WARN", "FAIL")}
    with open(OUT / "Part2_MN_guardrails.txt", "w", encoding="utf-8") as f:
        for g in LEDGER:
            f.write("\t".join(g) + "\n")
        f.write(f"SUMMARY\t{n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL\n")
    if status == "FAIL":
        log("Stopping after FAIL.")
        sys.exit(1)


# ---- feature extraction (worker) ---------------------------------------------------
def scaled(x, st, c):
    return (np.asarray(x, dtype=np.float64) - st["lo"][c]) / (st["hi"][c] - st["lo"][c])


def field_features(i, st, has_biii):
    proj = np.load(PROJ, mmap_mode="r")
    img = proj[i].astype(np.float32)
    del proj
    dapi = ndi.gaussian_filter(img[0], 1)
    lab, n = ndi.label(dapi > st["t_dapi"])
    areas = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    keep_ids = np.flatnonzero(areas >= MIN_NUC_AREA) + 1
    lut = np.zeros(n + 1, np.int32)
    lut[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
    lab = lut[lab]
    k = len(keep_ids)
    f = {k_: np.nan for k_ in FEATS}
    f["n_nuclei"] = k
    nuc = {"area": np.array([]), "dapi": np.array([])}
    if k == 0:
        return i, f, nuc
    ids = np.arange(1, k + 1)
    props = regionprops_table(lab, properties=("label", "area", "solidity", "eccentricity"))
    order = np.argsort(props["label"])
    area = np.asarray(props["area"], np.float64)[order]
    lo0, lo2 = st["lo"][0], st["lo"][2]
    eps0, eps2 = EPS_FRAC * (st["hi"][0] - lo0), EPS_FRAC * (st["hi"][2] - lo2)
    d_mean = np.asarray(ndi.mean(img[0], lab, ids))
    d_sd = np.asarray(ndi.standard_deviation(img[0], lab, ids))
    t_mean = np.asarray(ndi.mean(img[2], lab, ids))
    t_sd = np.asarray(ndi.standard_deviation(img[2], lab, ids))
    ring = expand_labels(lab, RING_OUT)
    ring[ndi.binary_dilation(lab > 0, iterations=RING_IN)] = 0
    r_px = np.asarray(ndi.sum(np.ones_like(img[2]), ring, ids))
    r_mean = np.asarray(ndi.mean(img[2], ring, ids))
    r_mean = np.where(r_px >= MIN_RING_PX, r_mean, np.nan)
    nc = (t_mean - lo2) / np.maximum(r_mean - lo2, eps2)
    f["nuc_area_median"] = float(np.median(area))
    f["nuc_solidity_median"] = float(np.median(np.asarray(props["solidity"])[order]))
    f["nuc_eccentricity_median"] = float(np.median(np.asarray(props["eccentricity"])[order]))
    f["nuc_dapi_median"] = float(np.median(scaled(d_mean, st, 0)))
    f["nuc_dapi_cv_median"] = float(np.median(d_sd / np.maximum(d_mean - lo0, eps0)))
    f["tdp_nuc_median"] = float(np.median(scaled(t_mean, st, 2)))
    f["tdp_nuc_cv_median"] = float(np.median(t_sd / np.maximum(t_mean - lo2, eps2)))
    if np.isfinite(r_mean).any():
        f["tdp_peri_median"] = float(np.nanmedian(scaled(r_mean, st, 2)))
        f["tdp_nc_median"] = float(np.nanmedian(nc))
        f["tdp_low_nc_frac"] = float(np.mean(nc[np.isfinite(nc)] < LOW_NC))
    if has_biii:
        neur = ndi.gaussian_filter(img[1], 1) > st["t_biii"]
        skel = skeletonize(neur & ~ndi.binary_dilation(lab > 0, iterations=NEURITE_GAP))
        f["biii_area_per_nucleus"] = float(neur.sum() / k)
        f["neurite_length_per_nucleus"] = float(skel.sum() / k)
        f["biii_mean"] = float(scaled(img[1][neur], st, 1).mean()) if neur.any() else 0.0
    nuc = {"area": area, "dapi": scaled(d_mean, st, 0)}
    return i, f, nuc


def run_pool(fn, jobs, label):
    results, errors = [], []
    t0 = last = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                results.append(fut.result())
            except Exception as e:
                errors.append(str(e))
            now = time.time()
            if now - last >= 30 or n == len(futs):
                el = now - t0
                log(f"{label}: {n}/{len(futs)} fields | {el / 60:.1f} min elapsed | "
                    f"about {el / n * (len(futs) - n) / 60:.1f} min left | errors {len(errors)}")
                last = now
    return results, errors


# ---- models ----------------------------------------------------------------------
def model():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=C_REG, class_weight="balanced", max_iter=5000))


def fit(X, y):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = model().fit(X, y)
    CONV[0] += sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return m


def cv_scores(X, y, splits):
    scores = np.full(len(y), np.nan)
    folds = np.full(len(y), -1)
    for k, (tr, te) in enumerate(splits):
        if len(np.unique(y[tr])) < 2:
            raise ValueError(f"fold {k}: training labels contain one class only")
        m = fit(X[tr], y[tr])
        scores[te] = m.decision_function(X[te])
        folds[te] = k
    if np.isnan(scores).any():
        raise ValueError("some fields received no out-of-fold score")
    return scores, folds


def random_splits(y, seed=SEED_SPLIT):
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def well_splits(y, wells, seed=SEED_SPLIT):
    return list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, wells))


def split_overlap(splits, groups):
    return sum(len(set(groups[tr]) & set(groups[te])) for tr, te in splits)


RSS_SCALE = 1e9 if sys.platform == "darwin" else 1e6


def peak_memory():
    if resource is None:
        return "peak RAM not recorded on this system"
    self_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_SCALE
    child_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / RSS_SCALE
    return f"peak RAM {self_gb:.1f} GB in the main process, {child_gb:.1f} GB in the largest worker process"


def donor_splits(groups):
    splits = list(LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups))
    for tr, te in splits:
        assert len(np.unique(groups[te])) == 1 and not set(groups[tr]) & set(groups[te])
    return splits


def balanced_shuffle(y, groups, rng):
    p = y.mean()
    out = np.zeros(len(y), int)
    for d in np.unique(groups):
        idx = np.flatnonzero(groups == d)
        out[rng.choice(idx, int(round(p * len(idx))), replace=False)] = 1
    return out


def null_band(y):
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    se = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    return 0.5 - 4 * se, 0.5 + 4 * se


def coef_table(X, y, names):
    m = fit(X, y)
    if len(m[-1].coef_[0]) != len(names):
        raise ValueError(f"{len(m[-1].coef_[0])} coefficients for {len(names)} features")
    return pd.DataFrame({"feature": names, "coefficient": m[-1].coef_[0]}).sort_values(
        "coefficient", key=np.abs, ascending=False).reset_index(drop=True), m


# ---- tables and figures --------------------------------------------------------------
def write_xlsx(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.border = Border()
            ws.freeze_panes = "A2"


def save_fig(fig, stem):
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    log(f"Wrote {OUT / stem}.svg and .png")


def plate_stats(scal):
    stats = {}
    for plate, g in scal.groupby("plate"):
        g = g.set_index("channel")
        st = {"lo": [], "hi": []}
        for c in CHANNELS:
            stained = bool(g.at[c, "stained"]) if c in g.index else False
            st["lo"].append(float(g.at[c, "lo_p0.5"]) if stained else 0.0)
            st["hi"].append(float(g.at[c, "hi_p99.8"]) if stained else 1.0)
        st["t_dapi"] = float(g.at["DAPI", "otsu_threshold"])
        st["t_biii"] = float(g.at["BIII", "otsu_threshold"]) if bool(g.at["BIII", "stained"]) else np.inf
        stats[plate] = st
    return stats


# ---- main ----------------------------------------------------------------------
def main():
    global LOGF
    OUT.mkdir(parents=True, exist_ok=True)
    LOGF = open(OUT / "Part2_MN_log.txt", "a", encoding="utf-8")
    log(f"Part2 start | root {ROOT} | {WORKERS} worker processes")
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 9})

    # 1. inputs
    missing = [str(p) for p in (P1C_XLSX, P1C_GUARD, PROJ) if not p.exists()]
    if missing:
        guard("GR-P2-01", "FAIL", f"missing inputs: {missing}; run Part1c first")
    summ = [ln for ln in P1C_GUARD.read_text().splitlines() if ln.startswith("SUMMARY")]
    n_fail_1c = int(summ[-1].split("/")[-1].split()[0]) if summ else -1
    fields = pd.read_excel(P1C_XLSX, sheet_name="Fields")
    scal = pd.read_excel(P1C_XLSX, sheet_name="Plate_scaling")
    proj_n = np.load(PROJ, mmap_mode="r").shape[0]
    idx_ok = (fields["field_index"].to_numpy() == np.arange(len(fields))).all()
    ok = n_fail_1c == 0 and idx_ok and proj_n == len(fields)
    guard("GR-P2-01", "PASS" if ok else "FAIL",
          f"Part1c guardrails report {n_fail_1c} FAIL; {len(fields)} fields in the table and {proj_n} in the "
          f"projection file; field_index runs 0..n-1: {idx_ok}")
    stats = plate_stats(scal)

    # 2. features for every field that passed QC
    use = fields[fields["qc_pass"]].copy()
    jobs = [(int(i), stats[p], bool(b)) for i, p, b in zip(use["field_index"], use["plate"], use["has_biii"])]
    res, err = run_pool(field_features, jobs, "Features")
    if err:
        guard("GR-P2-02", "FAIL", f"{len(err)} errors in feature extraction: {err[0]}")
    res = sorted(res, key=lambda t: t[0])
    feat = pd.DataFrame([dict(field_index=i, **f) for i, f, _ in res])
    if len(feat) != len(use) or not (feat["field_index"].to_numpy() == use["field_index"].to_numpy()).all():
        guard("GR-P2-02", "FAIL", f"feature rows {len(feat)} do not match the {len(use)} QC-passing fields")
    nuc = {i: d for i, _, d in res}
    ref = {}
    for plate, g in use.groupby("plate"):
        a = np.concatenate([nuc[i]["area"] for i in g["field_index"]])
        d = np.concatenate([nuc[i]["dapi"] for i in g["field_index"]])
        ref[plate] = (float(np.median(a)), float(np.median(d)))
    cond = []
    for i, p in zip(use["field_index"], use["plate"]):
        a, d = nuc[i]["area"], nuc[i]["dapi"]
        cond.append(float(np.mean((a < CONDENSED_AREA * ref[p][0]) & (d > CONDENSED_DAPI * ref[p][1])))
                    if len(a) else np.nan)
    feat["condensed_frac"] = cond
    df = use.drop(columns=[c for c in FEATS if c in use.columns]).merge(feat, on="field_index", how="left",
                                                                       validate="one_to_one")
    biii = df["has_biii"].to_numpy()
    nan_biii = int(df.loc[biii, FEATS].isna().sum().sum())
    nan_nobiii = int(df.loc[~biii, FEATS_NO_BIII].isna().sum().sum())
    expected_nan = int(df.loc[~biii, BIII_FEATS].isna().sum().sum())
    const = [c for c in FEATS if df.loc[biii, c].nunique(dropna=True) <= 1]
    nan_by = df.loc[biii, FEATS].isna().mean()
    status = "FAIL" if len(const) > 3 else ("WARN" if const or nan_by.max() > 0.05 else "PASS")
    guard("GR-P2-02", status,
          f"{len(feat)} QC-passing fields, {len(FEATS)} features; missing values in fields with BIII {nan_biii} "
          f"(largest share {nan_by.max():.1%}, {nan_by.idxmax()}), in fields without BIII {nan_nobiii} outside the "
          f"BIII features; BIII features left empty by design in {int((~biii).sum())} fields without BIII "
          f"({expected_nan} values); constant features (kept; they carry no information): {const or 'none'}")
    same = int((df["n_nuclei"].to_numpy() == use["n_nuclei"].to_numpy()).sum())
    frac_same = same / len(df)
    guard("GR-P2-03", "PASS" if frac_same == 1 else ("WARN" if frac_same >= 0.99 else "FAIL"),
          f"technical control: nuclei count recomputed here equals the Part1c count in {same}/{len(df)} fields "
          f"(checks that table rows and projection rows line up)")

    # 3. main set
    main_m = (df["set"] == "main") & (df["condition"] == "untreated") & df["group"].isin(["control", "als"])
    mdf = df[main_m].reset_index(drop=True)
    X, y, g = mdf[FEATS].to_numpy(float), (mdf["group"] == "als").to_numpy(int), mdf["donor"].to_numpy(str)
    w = (mdf["experiment"].astype(str) + "|" + mdf["plate"].astype(str) + "|" + mdf["well"].astype(str)).to_numpy(str)
    dons = mdf.groupby("donor").agg(group=("group", "first"), n=("group", "size")).reset_index()
    n_c, n_a = int((dons["group"] == "control").sum()), int((dons["group"] == "als").sum())
    per_well = pd.Series(w).value_counts()
    mixed_wells = int(pd.DataFrame({"w": w, "d": g}).groupby("w")["d"].nunique().gt(1).sum())
    ok = (n_c == 3 and n_a == 2 and dons["n"].min() >= 20 and mdf.groupby("donor")["group"].nunique().max() == 1
          and mixed_wells == 0 and len(per_well) >= 2 * N_FOLDS)
    guard("GR-P2-04", "PASS" if ok else "FAIL",
          f"main set: {len(mdf)} fields ({int(y.sum())} ALS, {int(len(y) - y.sum())} control); donors "
          + ", ".join(f"{r.donor} {r.n}" for r in dons.itertuples())
          + f"; {n_c} control and {n_a} ALS donors (expected 3 and 2); each donor has one group; {len(per_well)} "
          f"wells with {per_well.min()} to {per_well.max()} fields each (median {per_well.median():.0f}); wells "
          f"holding more than one donor {mixed_wells} (expected 0)")

    # 4. code-level negative control: shuffled labels
    rng_shuf = np.random.default_rng([SEED_CTRL, 2])
    y_shuf = balanced_shuffle(y, mdf["donor"].str.cat(mdf["plate"], sep="|").to_numpy(str), rng_shuf)
    s_shuf, _ = cv_scores(X, y_shuf, random_splits(y_shuf))
    auc_shuf = roc_auc_score(y_shuf, s_shuf)
    _, hi_b = null_band(y_shuf)
    guard("GR-P2-05", "PASS" if auc_shuf <= hi_b else "FAIL",
          f"negative control (labels shuffled within each donor and plate, same ALS share in each; random split): "
          f"AUC {auc_shuf:.3f}, expected at most {hi_b:.3f} (0.5 + 4 null SE). A higher value would mean leakage "
          f"in the code; values below 0.5 are the usual small downward bias of cross-validation under no signal")

    # 5. planted control
    don_list = sorted(dons["donor"])
    ctrl_d = sorted(dons.loc[dons["group"] == "control", "donor"])
    als_d = sorted(dons.loc[dons["group"] == "als", "donor"])
    mixed = [(c, a) for c in ctrl_d for a in als_d]
    rng_pl = np.random.default_rng([SEED_CTRL, 1])
    pl_group = mixed[int(rng_pl.integers(len(mixed)))]
    y_pl = np.isin(g, pl_group).astype(int)
    planted = rng_pl.normal(0, 1, len(y_pl)) + PLANT_SHIFT * y_pl
    X_bg = X[rng_pl.permutation(len(X))]
    s_clean, _ = cv_scores(np.column_stack([X_bg, planted]), y_pl, donor_splits(g))
    auc_clean = roc_auc_score(y_pl, s_clean)
    guard("GR-P2-06", "PASS" if auc_clean >= 0.75 else "FAIL",
          f"planted control (code check): a {PLANT_SHIFT} SD signal planted for donors {pl_group} (arbitrary labels), "
          f"with the real feature rows shuffled so that they carry no donor identity, gives donor-split AUC "
          f"{auc_clean:.3f} (expected at least 0.75)")
    X_pl = np.column_stack([X, planted])
    s_pl, _ = cv_scores(X_pl, y_pl, donor_splits(g))
    auc_pl = roc_auc_score(y_pl, s_pl)
    s_pl0, _ = cv_scores(X, y_pl, donor_splits(g))
    auc_pl0 = roc_auc_score(y_pl, s_pl0)
    ct_pl, _ = coef_table(X_pl, y_pl, FEATS + ["planted"])
    rank_pl = int(ct_pl.index[ct_pl["feature"] == "planted"][0]) + 1
    guard("GR-P2-07", "PASS" if auc_pl >= 0.75 else "WARN",
          f"planted control (real features): the same planted signal next to the real features gives donor-split "
          f"AUC {auc_pl:.3f} (expected at least 0.75), against {auc_pl0:.3f} without the planted column; planted "
          f"coefficient rank {rank_pl} of {len(ct_pl)}. A lower value means donor differences in the real "
          f"features hide a shared signal of this size")

    # 6. stress positive control (P03, no BIII)
    sdf = df[df["set"] == "stress_plate"].reset_index(drop=True)
    Xs, ys, gs = sdf[FEATS_NO_BIII].to_numpy(float), (sdf["condition"] != "untreated").to_numpy(int), \
        sdf["donor"].to_numpy(str)
    const_s = [c for c in FEATS_NO_BIII if sdf[c].nunique(dropna=True) <= 1] if len(sdf) else FEATS_NO_BIII
    pos_ok = len(sdf) and len(np.unique(ys)) == 2 and len(np.unique(gs)) >= 3 and len(const_s) < len(FEATS_NO_BIII)
    if not pos_ok:
        guard("GR-P2-08", "FAIL", f"stress plate has {len(sdf)} QC-passing fields, conditions {np.unique(ys)}, "
              f"donors {np.unique(gs)}, constant features {const_s}; cannot run the positive control")
    s_st, f_st = cv_scores(Xs, ys, donor_splits(gs))
    auc_st = roc_auc_score(ys, s_st)
    per_st = {d: roc_auc_score(ys[gs == d], s_st[gs == d]) for d in np.unique(gs)
              if len(np.unique(ys[gs == d])) == 2}
    auc_st_within = float(np.mean(list(per_st.values()))) if per_st else np.nan
    status = "PASS" if auc_st_within >= 0.8 else ("WARN" if auc_st_within >= 0.6 else "FAIL")
    guard("GR-P2-08", status,
          f"positive control (osmotic stress vs untreated on P03, donor split, features without BIII): mean AUC "
          f"within held-out donors {auc_st_within:.3f} (expected at least 0.80); per donor "
          + ", ".join(f"{d} {v:.2f}" for d, v in per_st.items()) + f"; pooled AUC {auc_st:.3f}")

    # 7. main analysis
    s_rand, f_rand = cv_scores(X, y, random_splits(y))
    auc_rand = roc_auc_score(y, s_rand)
    auc_rand_fold = [roc_auc_score(y[f_rand == k], s_rand[f_rand == k]) for k in range(N_FOLDS)]
    sp_well = well_splits(y, w)
    if split_overlap(sp_well, w) or any(len(np.unique(y[te])) < 2 for _, te in sp_well):
        guard("GR-P2-09", "FAIL", f"well split: wells shared between training and test {split_overlap(sp_well, w)}, "
              f"test folds with one class {sum(len(np.unique(y[te])) < 2 for _, te in sp_well)} (expected 0 and 0)")
    s_well, f_well = cv_scores(X, y, sp_well)
    auc_well = roc_auc_score(y, s_well)
    s_don, f_don = cv_scores(X, y, donor_splits(g))
    auc_don = roc_auc_score(y, s_don)
    i_nn = [FEATS.index(c) for c in FEATS if c != "n_nuclei"]
    s_nocount, _ = cv_scores(X[:, i_nn], y, donor_splits(g))
    auc_nocount = roc_auc_score(y, s_nocount)
    perm = []
    for pos in itertools.combinations(don_list, len(als_d)):
        yp = np.isin(g, pos).astype(int)
        sp, _ = cv_scores(X, yp, donor_splits(g))
        kind = "true labels" if set(pos) == set(als_d) else (
            "mixed (negative control)" if len(set(pos) & set(als_d)) == 1 else "other")
        perm.append({"positive_donors": ", ".join(pos), "kind": kind, "auc_donor_split": roc_auc_score(yp, sp)})
    perm = pd.DataFrame(perm)
    p_perm = float((perm["auc_donor_split"] >= auc_don - 1e-12).mean())
    don_scores = pd.DataFrame({"donor": g, "group": mdf["group"], "score": s_don}).groupby(
        ["donor", "group"])["score"].agg(["mean", "size"]).reset_index().sort_values("mean")
    ranked_ok = bool(don_scores["group"].iloc[-n_a:].eq("als").all())
    guard("GR-P2-09", "PASS",
          f"reported: AUC random field split {auc_rand:.3f} (folds {np.mean(auc_rand_fold):.3f} +/- "
          f"{np.std(auc_rand_fold):.3f}); random well split {auc_well:.3f} (no well in both training and test); "
          f"donor split {auc_don:.3f} (exact permutation p = {p_perm:.2f} over "
          f"{len(perm)} donor labelings; smallest possible {1 / len(perm):.2f}); donor split without nuclei count "
          f"{auc_nocount:.3f}; both ALS donors rank above all controls by mean held-out score: {ranked_ok}")
    neg = perm[perm["kind"] == "mixed (negative control)"]["auc_donor_split"]
    neg_mean = float(neg.mean())
    guard("GR-P2-10", "PASS" if neg_mean <= NEG_MAX else "WARN",
          f"negative control (arbitrary donor groupings, each with one control and one ALS donor): mean "
          f"donor-split AUC {neg_mean:.3f} over {len(neg)} groupings (range {neg.min():.3f}-{neg.max():.3f}); "
          f"expected at most {NEG_MAX}. With five donors, leave-one-donor-out AUC sits at or below 0.5 when "
          f"there is no group effect, so values under 0.5 are expected")

    # 8. isogenic line and new lines
    iso_donor = df.loc[df["group"] == "isogenic", "donor"].unique()
    iso_rows, iso_ok, iso_msg = pd.DataFrame(), False, "no isogenic fields"
    if len(iso_donor) == 1:
        tr = g != iso_donor[0]
        m_iso = fit(X[tr], y[tr])
        p16 = df[(df["plate"] == "P16") & (df["condition"] == "untreated") & df["has_biii"]].copy()
        p16["score"] = m_iso.decision_function(p16[FEATS].to_numpy(float))
        p16["scored_by"] = np.where(p16["donor"] == iso_donor[0], "held out (same donor not in training)",
                                    "training donor")
        iso_rows = p16[["field_index", "field_id", "well", "cell_line", "donor", "group", "scored_by", "score"]]
        par = p16[(p16["donor"] == iso_donor[0]) & (p16["group"] == "als")]["score"]
        iso = p16[p16["group"] == "isogenic"]["score"]
        ctl = p16[p16["group"] == "control"]["score"]
        if len(par) and len(iso):
            auc_iso = roc_auc_score(np.r_[np.ones(len(par)), np.zeros(len(iso))], np.r_[par, iso])
            iso_ok = iso.mean() < par.mean()
            iso_msg = (f"model trained without donor {iso_donor[0]}: mean score parents (MUT1, MUT2 on P16) "
                       f"{par.mean():.2f}, isogenic {iso.mean():.2f}, controls on P16 {ctl.mean():.2f} (training "
                       f"donors); AUC parents vs isogenic {auc_iso:.3f}")
    guard("GR-P2-11", "PASS" if iso_ok else "WARN",
          f"isogenic reading (pre-specified: isogenic scores lower than its parent lines): "
          f"{'as expected' if iso_ok else ('not available' if iso_msg.startswith('no ') else 'not as expected')}; "
          f"{iso_msg}")
    full_coef, m_full = coef_table(X, y, FEATS)
    ndf = df[(df["plate"] == "P28") & df["has_biii"]].copy()
    ndf["score"] = m_full.decision_function(ndf[FEATS].to_numpy(float)) if len(ndf) else []
    newm = ndf["set"] == "new_lines"
    yn = (ndf.loc[newm, "group"] == "als").to_numpy(int)
    auc_new = roc_auc_score(yn, ndf.loc[newm, "score"]) if len(np.unique(yn)) == 2 else np.nan
    new_tab = ndf.groupby(["cell_line", "donor", "group", "set"])["score"].agg(["mean", "size"]).reset_index()
    log(f"New lines on P28 (model trained on all main fields): AUC CTRL6 vs MUT5 and MUT6 {auc_new:.3f}; "
        + "; ".join(f"{r.cell_line} mean score {r.mean:.2f} ({r.size} fields)" for r in new_tab.itertuples()))

    # 9. Figure 1: key features by donor
    uni = {c: roc_auc_score(y, mdf[c].fillna(mdf[c].median())) for c in FEATS}
    show = ["n_nuclei", "nuc_area_median", "tdp_nc_median", "neurite_length_per_nucleus"]
    order = sorted(don_list, key=lambda d: (d not in ctrl_d, d))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    f1 = []
    for ax, c in zip(axes, show):
        vals = [mdf.loc[mdf["donor"] == d, c].dropna().to_numpy() for d in order]
        bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False, medianprops={"color": "black"})
        for patch, d in zip(bp["boxes"], order):
            patch.set_facecolor(COL["control"] if d in ctrl_d else COL["als"])
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(order) + 1), order, rotation=30)
        ax.set_title(f"{c}\nfield AUC {uni[c]:.2f}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        for d, v in zip(order, vals):
            f1 += [{"feature": c, "donor": d, "value": float(x)} for x in v]
    fig.text(0.01, -0.06, "Main set, untreated fields passing QC. Boxes: median and interquartile range; whiskers "
             "1.5 x IQR. Field AUC above 0.5 means higher values in ALS fields.", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "Part2_MN_1_features")

    # 10. Figure 2: classifier results
    rows = [("Random field split (5-fold)", auc_rand, "main"), ("Random well split (5-fold)", auc_well, "main"),
            ("Donor split (leave one donor out)", auc_don, "main"),
            ("Donor split, without nuclei count", auc_nocount, "main"),
            ("Osmotic stress vs untreated, within held-out donors", auc_st_within, "ctrl"),
            ("Planted signal, shuffled background, donor split", auc_clean, "ctrl"),
            ("Planted signal, real features, donor split", auc_pl, "ctrl"),
            ("Labels shuffled within donor and plate, random split", auc_shuf, "ctrl")]
    rows += [(f"Arbitrary donor grouping: {r.positive_donors}", r.auc_donor_split, "ctrl")
             for r in perm[perm["kind"] == "mixed (negative control)"].itertuples()]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.35, 1, 1]},
                                     layout="constrained")
    yy = np.arange(len(rows))[::-1]
    a1.scatter([r[1] for r in rows], yy, c=[COL[r[2]] for r in rows], s=40, zorder=3)
    a1.axvline(0.5, color="#BDBDBD", ls="--", lw=1)
    a1.set_yticks(yy, [r[0] for r in rows], fontsize=8)
    a1.set_xlim(0, 1.02)
    a1.set_xlabel("AUC")
    a1.spines[["top", "right"]].set_visible(False)
    a1.set_title("A. Classifier AUC (dark: main results; grey: controls)", loc="left", fontsize=10)
    cs = full_coef.iloc[::-1]
    a2.barh(range(len(cs)), cs["coefficient"], color=[COL["als"] if v > 0 else COL["control"] for v in cs["coefficient"]])
    a2.set_yticks(range(len(cs)), cs["feature"], fontsize=8)
    a2.axvline(0, color="black", lw=0.8)
    a2.set_xlabel("Standardised coefficient (positive: higher in ALS)")
    a2.spines[["top", "right"]].set_visible(False)
    a2.set_title("B. Coefficients, model on all main fields", loc="left", fontsize=10)
    f2c = []
    if len(iso_rows):
        lines_p16 = sorted(iso_rows["cell_line"].unique(),
                           key=lambda s: (s.startswith("MUT"), s == "MUT_ISOGENIC", s))
        vals = [iso_rows.loc[iso_rows["cell_line"] == ln, "score"].to_numpy() for ln in lines_p16]
        grp = [iso_rows.loc[iso_rows["cell_line"] == ln, "group"].iloc[0] for ln in lines_p16]
        bp = a3.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False, medianprops={"color": "black"})
        for patch, gr in zip(bp["boxes"], grp):
            patch.set_facecolor(COL[gr])
            patch.set_alpha(0.6)
        a3.set_xticks(range(1, len(lines_p16) + 1), lines_p16, rotation=30, fontsize=8)
        a3.axhline(0, color="#BDBDBD", ls="--", lw=1)
        a3.set_ylabel("ALS score (log-odds)")
        f2c = [{"cell_line": ln, "score": float(v)} for ln, vv in zip(lines_p16, vals) for v in vv]
    a3.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.04, "C: the parent lines and the isogenic line are scored by a model that never saw their "
             "donor; the other lines were training donors.", fontsize=8)
    a3.set_title(f"C. Plate P16, model trained without {iso_donor[0] if len(iso_donor) else 'n/a'}",
                 loc="left", fontsize=10)
    save_fig(fig, "Part2_MN_2_classifier")

    guard("GR-P2-12", "PASS" if CONV[0] == 0 else "WARN",
          f"logistic regression convergence warnings across all fits: {CONV[0]}")

    # 11. Excel
    cv = pd.DataFrame([
        {"analysis": "random field split", "fields": len(y), "auc": auc_rand, "note": f"{N_FOLDS}-fold, stratified"},
        {"analysis": "random well split", "fields": len(y), "auc": auc_well,
         "note": f"{N_FOLDS}-fold, stratified, grouped by well ({len(per_well)} wells)"},
        {"analysis": "donor split", "fields": len(y), "auc": auc_don, "note": f"permutation p {p_perm:.2f}"},
        {"analysis": "donor split without nuclei count", "fields": len(y), "auc": auc_nocount, "note": ""},
        {"analysis": "positive control: osmotic stress, mean within held-out donors", "fields": len(ys),
         "auc": auc_st_within, "note": "features without BIII"},
        {"analysis": "positive control: osmotic stress, pooled donor split", "fields": len(ys), "auc": auc_st,
         "note": "features without BIII"},
        {"analysis": "planted control, shuffled background, donor split", "fields": len(y_pl), "auc": auc_clean,
         "note": f"planted donors {', '.join(pl_group)}"},
        {"analysis": "planted control, real features, donor split", "fields": len(y_pl), "auc": auc_pl,
         "note": f"without planted column {auc_pl0:.3f}"},
        {"analysis": "negative control: labels shuffled within donor and plate, random split", "fields": len(y_shuf),
         "auc": auc_shuf,
         "note": f"expected at most {hi_b:.3f}"},
        {"analysis": "negative control: arbitrary groupings, mean", "fields": len(y), "auc": neg_mean,
         "note": f"{len(neg)} groupings"},
        {"analysis": "new lines on P28: CTRL6 vs MUT5 and MUT6", "fields": int(newm.sum()), "auc": auc_new,
         "note": "model trained on all main fields"}])
    scores = mdf[["field_index", "field_id", "plate", "cell_line", "donor", "group"]].assign(
        well_id=w, score_random_split=s_rand, fold_random=f_rand, score_well_split=s_well, fold_well=f_well,
        score_donor_split=s_don, fold_donor=f_don,
        score_donor_split_no_count=s_nocount)
    info = pd.DataFrame({"feature": FEATS, "definition": [FEATURES[c] for c in FEATS],
                         "field_auc_main_set": [uni[c] for c in FEATS],
                         "in_positive_control": [c in FEATS_NO_BIII for c in FEATS]})
    keep_cols = ["field_index", "field_id", "set", "plate", "well", "cell_line", "donor", "group", "condition",
                 "has_biii"] + FEATS
    summary = pd.DataFrame({"item": ["fields_with_features", "main_set_fields", "auc_random_split", "auc_well_split",
                                     "auc_donor_split",
                                     "permutation_p", "auc_donor_split_no_count", "auc_positive_control_within",
                                     "auc_planted_clean", "auc_planted_real", "auc_shuffled", "negative_groupings_mean", "isogenic_reading",
                                     "auc_new_lines"],
                            "value": [len(df), len(mdf), auc_rand, auc_well, auc_don, p_perm, auc_nocount, auc_st_within,
                                      auc_clean, auc_pl,
                                      auc_shuf, neg_mean, "as expected" if iso_ok else (
                                          "not available" if iso_msg.startswith("no ") else "not as expected"),
                                      auc_new]})
    write_xlsx(XLSX, {"Summary": summary, "Features": df[keep_cols], "Feature_info": info, "CV_results": cv,
                      "Scores_main": scores, "Permutation": perm, "Donor_scores": don_scores,
                      "Coefficients": full_coef, "Planted_coefficients": ct_pl,
                      "Positive_control": sdf[["field_index", "field_id", "cell_line", "donor", "condition"]].assign(
                          score=s_st, fold=f_st),
                      "Isogenic_P16": iso_rows, "New_lines_P28": new_tab,
                      "Fig1_data": pd.DataFrame(f1), "Fig2A_data": pd.DataFrame(rows, columns=["row", "auc", "kind"]),
                      "Fig2B_data": full_coef, "Fig2C_data": pd.DataFrame(f2c)})
    log(f"Wrote {XLSX}")
    log(f"Memory: {peak_memory()}")
    n = {s: sum(1 for gg in LEDGER if gg[1] == s) for s in ("PASS", "WARN", "FAIL")}
    log(f"Guardrails: {n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL")


if __name__ == "__main__":
    main()
