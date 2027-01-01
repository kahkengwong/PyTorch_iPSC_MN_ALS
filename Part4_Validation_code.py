#!/usr/bin/env python3
# =============================================================================
# Part4_Validation_code.py
# Purpose : Validation of the three ALS scores (handcrafted features + LR, linear
#           probe on frozen ResNet18 features, fine-tuned ResNet18): held-out
#           scores by donor, the isogenic line against its two parent clones, the
#           new lines on P28, a cell-count check within donors, and close-ups of
#           the highest- and lowest-scoring held-out tiles.
# Usage   : python Part4_Validation_code.py
# Inputs  : Part1c/Part1c_MN_data.xlsx, data/Part1c_MN_tiles_uint8.npy,
#           Part2/Part2_MN_features.xlsx, Part3/Part3_MN_cnn.xlsx,
#           data/Part3_MN_field_embeddings.npy, and the guardrail files of
#           Part1c, Part2 and Part3
# Outputs : Part4/Part4_MN_validation.xlsx, Part4/Part4_MN_log.txt,
#           Part4/Part4_MN_guardrails.txt, Part4/Part4_MN_1_validation.svg/.png,
#           Part4/Part4_MN_2_closeups.svg/.png
# Seeds   : 169054 (bootstrap), 908213 (permutations and planted control)
# =============================================================================
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl.styles import Border, Font

# ---- settings ----------------------------------------------------------------
ROOT = Path(os.environ.get("MN_ROOT", Path.home() / "PyTorch_iPSC_MN_ALS"))
DATA = ROOT / "data"
OUT = ROOT / "Part4"
P1C_XLSX = ROOT / "Part1c" / "Part1c_MN_data.xlsx"
GUARDS = [ROOT / "Part1c" / "Part1c_MN_guardrails.txt", ROOT / "Part2" / "Part2_MN_guardrails.txt",
          ROOT / "Part3" / "Part3_MN_guardrails.txt"]
P2_XLSX = ROOT / "Part2" / "Part2_MN_features.xlsx"
P3_XLSX = ROOT / "Part3" / "Part3_MN_cnn.xlsx"
TILES = DATA / "Part1c_MN_tiles_uint8.npy"
EMB = DATA / "Part3_MN_field_embeddings.npy"
XLSX = OUT / "Part4_MN_validation.xlsx"

GRID = 4
C_REG = 1.0
N_BOOT, N_PERM = 2000, 2000
SEED_BOOT, SEED_CTRL = 169054, 908213
TOL = 1e-6
PLANT_W = 0.5
ALPHA = 0.05
N_SHOW = 4
METHODS = {"hand": "Handcrafted features + LR", "probe": "Frozen ResNet18 features + LR", "cnn": "Fine-tuned ResNet18"}
MCOL = {"hand": "#1B9E77", "probe": "#A6761D", "cnn": "#252525"}
COL = {"control": "#2166AC", "als": "#7B3294", "isogenic": "#E08214", "ctrl": "#969696"}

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
    with open(OUT / "Part4_MN_guardrails.txt", "w", encoding="utf-8") as f:
        for g in LEDGER:
            f.write("\t".join(g) + "\n")
        f.write(f"SUMMARY\t{n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL\n")
    if status == "FAIL":
        log("Stopping after FAIL.")
        sys.exit(1)


def n_fail(path):
    summ = [ln for ln in path.read_text().splitlines() if ln.startswith("SUMMARY")]
    return int(summ[-1].split("/")[-1].split()[0]) if summ else -1


# ---- logistic regression (same model as Part2 and Part3) ---------------------------
def fit(X, y):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                          LogisticRegression(C=C_REG, class_weight="balanced", max_iter=5000)).fit(X, y)
    CONV[0] += sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return m


def donor_cv(X, y, g):
    s = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, groups=g):
        assert len(np.unique(g[te])) == 1 and not set(g[tr]) & set(g[te])
        if len(np.unique(y[tr])) < 2:
            raise ValueError("training labels contain one class only")
        s[te] = fit(X[tr], y[tr]).decision_function(X[te])
    return s


# ---- statistics -----------------------------------------------------------------------
def pooled_sd(values, lines):
    v, ln = np.asarray(values, float), np.asarray(lines)
    m = np.isfinite(v)
    v, ln = v[m], ln[m]
    ss, df = 0.0, 0
    for k in np.unique(ln):
        x = v[ln == k]
        if len(x) > 1:
            ss += ((x - x.mean()) ** 2).sum()
            df += len(x) - 1
    return float(np.sqrt(ss / df)) if df > 0 else np.nan


def boot_ci(x, rng):
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def std_rank(x):
    r = rankdata(x)
    return (r - r.mean()) / r.std()


def perm_spearman(score, count, rng):
    s, c = std_rank(score), std_rank(count)
    rho = float(s @ c / len(s))
    perm = np.argsort(rng.random((N_PERM, len(c))), axis=1)
    null = c[perm] @ s / len(s)
    p = (1 + int((np.abs(null) >= abs(rho) - 1e-12).sum())) / (1 + N_PERM)
    return rho, p, null


def auc_or_nan(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def line_order(lines, iso_last=True):
    return sorted(lines, key=lambda s: (s.startswith("MUT"), iso_last and "ISOGENIC" in s, s))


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


def composite(tile):
    d, b, t = (tile[c].astype(np.float32) / 255 for c in range(3))
    return np.clip(np.stack([b, t, d + b], axis=-1), 0, 1)


def pick_tiles(df, n, ascending):
    out, used = [], set()
    for r in df.sort_values(["logit_donor_split", "tile_index"], ascending=[ascending, True]).itertuples():
        if r.field_index in used:
            continue
        out.append(r)
        used.add(r.field_index)
        if len(out) == n:
            break
    return out


def dot_rows(ax, table, col, lines, title, xlabel):
    yy = {ln: i for i, ln in enumerate(lines[::-1])}
    for j, mk in enumerate(METHODS):
        sub = table[table["method"] == mk]
        ax.scatter(sub[col], [yy[ln] + (j - 1) * 0.22 for ln in sub["cell_line"]], color=MCOL[mk], s=30,
                   label=METHODS[mk], zorder=3)
    ax.set_yticks(list(yy.values()), list(yy.keys()), fontsize=8)
    grp = table.drop_duplicates("cell_line").set_index("cell_line")["group"]
    for lab in ax.get_yticklabels():
        lab.set_color(COL.get(grp.get(lab.get_text(), ""), "black"))
    ax.axvline(0, color="#BDBDBD", ls="--", lw=1)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10)


# ---- main ----------------------------------------------------------------------
def main():
    global LOGF
    OUT.mkdir(parents=True, exist_ok=True)
    LOGF = open(OUT / "Part4_MN_log.txt", "a", encoding="utf-8")
    log(f"Part4 start | root {ROOT}")
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 9})

    # 1. inputs
    missing = [str(p) for p in [P1C_XLSX, P2_XLSX, P3_XLSX, TILES, EMB] + GUARDS if not p.exists()]
    if missing:
        guard("GR-P4-01", "FAIL", f"missing inputs: {missing}; run Part1c, Part2 and Part3 first")
    fails = [n_fail(p) for p in GUARDS]
    fields = pd.read_excel(P1C_XLSX, sheet_name="Fields")
    p2 = pd.read_excel(P2_XLSX, sheet_name=None)
    p3 = pd.read_excel(P3_XLSX, sheet_name=None)
    E = np.load(EMB)
    tl = np.load(TILES, mmap_mode="r")
    feats = p2["Feature_info"]["feature"].tolist()
    p2s, p3s, tmain = p2["Scores_main"], p3["Scores_main"], p3["Tiles_main"]
    fmeta = fields.set_index("field_index")
    same_main = np.array_equal(p2s["field_index"].to_numpy(), p3s["field_index"].to_numpy())
    emb_ok = E.shape[0] == len(fields) and E.ndim == 2
    tiles_ok = (len(tmain) > 0 and (tmain["field_index"] == tmain["tile_index"] // (GRID * GRID)).all()
                and tmain["tile_index"].max() < tl.shape[0]
                and (tmain["donor"].to_numpy() == fmeta.loc[tmain["field_index"], "donor"].to_numpy()).all())
    idx_ok = (fields["field_index"].to_numpy() == np.arange(len(fields))).all()
    ok = all(f == 0 for f in fails) and same_main and emb_ok and tiles_ok and idx_ok
    guard("GR-P4-01", "PASS" if ok else "FAIL",
          f"guardrails report FAIL counts Part1c {fails[0]}, Part2 {fails[1]}, Part3 {fails[2]}; Part2 and Part3 main "
          f"sets list the same {len(p2s)} fields in the same order: {same_main}; embeddings {E.shape} match "
          f"{len(fields)} fields: {emb_ok}; Part3 tile table ({len(tmain)} tiles) lines up with the tile file and "
          f"the Part1c donors: {tiles_ok}; field_index runs 0..n-1: {idx_ok}")

    # 2. technical control: recompute the upstream scores from the saved inputs
    mdf = p2s.reset_index(drop=True)
    fid = mdf["field_index"].to_numpy()
    y = (mdf["group"] == "als").to_numpy(int)
    g = mdf["donor"].to_numpy(str)
    feat = p2["Features"].set_index("field_index")
    X = feat.loc[fid, feats].to_numpy(float)
    s_hand = donor_cv(X, y, g)
    d_hand = float(np.max(np.abs(s_hand - mdf["score_donor_split"].to_numpy(float))))
    has = np.isfinite(E[fid]).all(axis=1)
    s_probe = np.full(len(y), np.nan)
    s_probe[has] = donor_cv(E[fid][has], y[has], g[has])
    ref_probe = p3s["probe_donor_split"].to_numpy(float)
    d_probe = float(np.nanmax(np.abs(s_probe - ref_probe))) if has.any() else np.inf
    nan_probe = np.array_equal(np.isnan(s_probe), np.isnan(ref_probe))
    s_cnn = tmain.groupby("field_index")["logit_donor_split"].mean().reindex(fid).to_numpy(float)
    ref_cnn = p3s["cnn_donor_split"].to_numpy(float)
    d_cnn = float(np.nanmax(np.abs(s_cnn - ref_cnn)))
    nan_cnn = np.array_equal(np.isnan(s_cnn), np.isnan(ref_cnn))
    iso_donor = fields.loc[fields["group"] == "isogenic", "donor"].unique()
    iso_donor = str(iso_donor[0]) if len(iso_donor) == 1 else None
    d_iso, d_new = 0.0, 0.0
    m_full_hand = fit(X, y)
    p16_all = feat[(feat["plate"] == "P16") & (feat["condition"] == "untreated") & feat["has_biii"]]
    p2_iso = p2["Isogenic_P16"]
    if iso_donor and len(p2_iso):
        tr = g != iso_donor
        sc = pd.Series(fit(X[tr], y[tr]).decision_function(p16_all[feats].to_numpy(float)), index=p16_all.index)
        d_iso = float(np.max(np.abs(sc.loc[p2_iso["field_index"]].to_numpy() - p2_iso["score"].to_numpy(float))))
    p28_hand = feat[(feat["plate"] == "P28") & feat["has_biii"]].copy()
    p2_new = p2["New_lines_P28"]
    if len(p28_hand) and len(p2_new):
        p28_hand["score"] = m_full_hand.decision_function(p28_hand[feats].to_numpy(float))
        mean_re = p28_hand.groupby("cell_line")["score"].mean()
        d_new = float(np.max(np.abs(mean_re.loc[p2_new["cell_line"]].to_numpy() - p2_new["mean"].to_numpy(float))))
    worst = max(d_hand, d_probe, d_cnn, d_iso, d_new)
    ok = worst <= TOL and nan_probe and nan_cnn
    guard("GR-P4-02", "PASS" if ok else "FAIL",
          f"technical control (scores recomputed here from the saved inputs; largest absolute difference): "
          f"handcrafted donor split {d_hand:.1e}, probe donor split {d_probe:.1e} (same missing fields: {nan_probe}), "
          f"CNN field scores from the saved tile logits {d_cnn:.1e} (same missing fields: {nan_cnn}), handcrafted "
          f"isogenic scores {d_iso:.1e}, handcrafted new-line means {d_new:.1e}; tolerance {TOL}")

    # 3. held-out scores by donor, three methods
    S = mdf[["field_index", "field_id", "plate", "cell_line", "donor", "group"]].copy()
    S["n_nuclei"] = fmeta.loc[fid, "n_nuclei"].to_numpy(float)
    S["hand"], S["probe"], S["cnn"] = mdf["score_donor_split"].to_numpy(float), ref_probe, ref_cnn
    scale = {mk: pooled_sd(S[mk], S["cell_line"]) for mk in METHODS}
    if not all(np.isfinite(v) and v > 0 for v in scale.values()):
        guard("GR-P4-03", "FAIL", f"pooled within-line SD not positive for every method: {scale}")
    ctrl_d = sorted(S.loc[S["group"] == "control", "donor"].unique())
    als_d = sorted(S.loc[S["group"] == "als", "donor"].unique())
    order = ctrl_d + als_d
    don_rows, rank_ok = [], {}
    for j, mk in enumerate(METHODS):
        v = S[mk].to_numpy(float)
        z = (v - np.nanmean(v)) / scale[mk]
        S[f"{mk}_z"] = z
        means = {}
        for k, d in enumerate(order):
            zz = z[(S["donor"] == d).to_numpy() & np.isfinite(z)]
            lo, hi = boot_ci(zz, np.random.default_rng([SEED_BOOT, j, k]))
            means[d] = zz.mean()
            don_rows.append({"method": METHODS[mk], "donor": d, "group": "control" if d in ctrl_d else "als",
                             "fields": len(zz), "mean_z": zz.mean(), "ci_low": lo, "ci_high": hi})
        rank_ok[mk] = min(means[d] for d in als_d) > max(means[d] for d in ctrl_d)
    don_tab = pd.DataFrame(don_rows)
    agree = []
    for a, b in (("hand", "probe"), ("hand", "cnn"), ("probe", "cnn")):
        m = np.isfinite(S[a]) & np.isfinite(S[b])
        within = [pd.Series(S.loc[m & (S["donor"] == d), a]).corr(S.loc[m & (S["donor"] == d), b], method="spearman")
                  for d in order]
        agree.append({"pair": f"{METHODS[a]} vs {METHODS[b]}", "fields": int(m.sum()),
                      "spearman_all_fields": S.loc[m, a].corr(S.loc[m, b], method="spearman"),
                      "spearman_within_donor_mean": float(np.nanmean(within))})
    agree = pd.DataFrame(agree)
    guard("GR-P4-03", "PASS",
          "reported: mean held-out donor-split score by donor (units of the pooled within-line SD of each method, "
          "centred on the method's mean): " + "; ".join(
              f"{METHODS[mk]} " + ", ".join(f"{r.donor} {r.mean_z:+.2f}" for r in don_tab[don_tab['method'] ==
                                                                                         METHODS[mk]].itertuples())
              + f" (both ALS donors above all controls: {rank_ok[mk]})" for mk in METHODS)
          + "; Spearman correlation of field scores within donor, mean over donors: "
          + ", ".join(f"{r.pair} {r.spearman_within_donor_mean:.2f}" for r in agree.itertuples()))

    # 4. isogenic line against its two parent clones (models trained without the isogenic donor)
    p16 = {"hand": p2_iso[["field_index", "cell_line", "group", "score"]] if len(p2_iso) else pd.DataFrame(),
           "cnn": p3["Isogenic_P16"][["field_index", "cell_line", "group", "score"]] if len(p3["Isogenic_P16"])
           else pd.DataFrame()}
    p16_probe = fields[(fields["plate"] == "P16") & (fields["condition"] == "untreated") & fields["has_biii"]
                       & fields["qc_pass"]]
    p16_probe = p16_probe[np.isfinite(E[p16_probe["field_index"]]).all(axis=1)]
    p16["probe"] = pd.DataFrame()
    if iso_donor and len(p16_probe):
        tr = (g != iso_donor) & has
        mp = fit(E[fid][tr], y[tr])
        p16["probe"] = p16_probe[["field_index", "cell_line", "group"]].assign(
            score=mp.decision_function(E[p16_probe["field_index"]]))
    iso_tab, iso_lines = [], []
    for mk in METHODS:
        t = p16[mk]
        if not len(t) or not (t["group"] == "isogenic").any():
            continue
        par_lines = sorted(t.loc[(fmeta.loc[t["field_index"], "donor"].to_numpy() == iso_donor)
                                 & (t["group"] == "als").to_numpy(), "cell_line"].unique())
        iso_s = t.loc[t["group"] == "isogenic", "score"]
        par_s = t.loc[t["cell_line"].isin(par_lines), "score"]
        if not len(par_s):
            continue
        ref = par_s.mean()
        for ln, gr in t.groupby("cell_line"):
            iso_lines.append({"method": mk, "cell_line": ln, "group": gr["group"].iloc[0], "fields": len(gr),
                              "mean_score": gr["score"].mean(), "shift_vs_parents": (gr["score"].mean() - ref) / scale[mk]})
        row = {"method": METHODS[mk], "parent_lines": ", ".join(par_lines), "isogenic_fields": len(iso_s),
               "auc_parents_vs_isogenic": auc_or_nan(par_s, iso_s),
               "isogenic_shift_vs_parents": (iso_s.mean() - ref) / scale[mk]}
        pm = [t.loc[t["cell_line"] == p, "score"] for p in par_lines]
        for p, s in zip(par_lines, pm):
            row[f"auc_{p}_vs_isogenic"] = auc_or_nan(s, iso_s)
        if len(par_lines) == 2:
            row[f"auc_{par_lines[0]}_vs_{par_lines[1]}"] = auc_or_nan(pm[0], pm[1])
            row["parent_clone_gap"] = abs(pm[0].mean() - pm[1].mean()) / scale[mk]
            row["isogenic_between_parents"] = bool(min(s.mean() for s in pm) <= iso_s.mean() <= max(s.mean() for s in pm))
        iso_tab.append(row)
    iso_tab, iso_lines = pd.DataFrame(iso_tab), pd.DataFrame(iso_lines)
    if len(iso_tab):
        msg = "; ".join(
            f"{r['method']}: isogenic shift from the parent mean {r['isogenic_shift_vs_parents']:+.2f} SD, "
            f"gap between the two parent clones {r.get('parent_clone_gap', np.nan):.2f} SD, isogenic lies between "
            f"its parents: {r.get('isogenic_between_parents', 'n/a')}, AUC parents vs isogenic "
            f"{r['auc_parents_vs_isogenic']:.3f}" for r in iso_tab.to_dict("records"))
        guard("GR-P4-04", "PASS", f"reported (isogenic line {iso_donor}, R155C corrected; negative shift = towards "
              f"control; the gap between the two parent clones is the reference for clone-to-clone variation): {msg}")
    else:
        guard("GR-P4-04", "WARN", "isogenic comparison not available: no isogenic fields in the Part2 or Part3 tables")

    # 5. new lines on P28 (models trained on all main fields; centred on the P28 mean)
    p28 = {"hand": p2_new, "cnn": p3["New_lines_P28"], "probe": pd.DataFrame()}
    aucs = {"hand": p2["CV_results"].set_index("analysis")["auc"].get("new lines on P28: CTRL6 vs MUT5 and MUT6",
                                                                       np.nan),
            "cnn": p3["CV_results"].set_index("analysis")["field_auc"].get(
                "CNN new lines on P28: CTRL6 vs MUT5 and MUT6", np.nan), "probe": np.nan}
    pf = fields[(fields["plate"] == "P28") & fields["has_biii"] & fields["qc_pass"]]
    pf = pf[np.isfinite(E[pf["field_index"]]).all(axis=1)].copy()
    if len(pf):
        pf["score"] = fit(E[fid][has], y[has]).decision_function(E[pf["field_index"]])
        p28["probe"] = pf.groupby(["cell_line", "donor", "group", "set"])["score"].agg(["mean", "size"]).reset_index()
        nm = pf["set"] == "new_lines"
        yn = (pf.loc[nm, "group"] == "als").to_numpy(int)
        aucs["probe"] = roc_auc_score(yn, pf.loc[nm, "score"]) if len(np.unique(yn)) == 2 else np.nan
    new_lines = []
    for mk in METHODS:
        t = p28[mk]
        if not len(t) or not (t["set"] == "new_lines").any():
            continue
        plate_mean = float((t["mean"] * t["size"]).sum() / t["size"].sum())
        for r in t.itertuples():
            new_lines.append({"method": mk, "cell_line": r.cell_line, "group": r.group, "set": r.set,
                              "fields": int(r.size), "mean_score": r.mean,
                              "shift_vs_plate": (r.mean - plate_mean) / scale[mk], "auc_new_lines": aucs[mk]})
    new_lines = pd.DataFrame(new_lines)
    if len(new_lines):
        msg = []
        for mk in METHODS:
            t = new_lines[new_lines["method"] == mk]
            if len(t):
                nl = t[t["set"] == "new_lines"]
                low = nl.loc[nl["group"] == "control", "shift_vs_plate"]
                hi_ = nl.loc[nl["group"] == "als", "shift_vs_plate"]
                msg.append(f"{METHODS[mk]}: AUC new control vs new ALS lines {aucs[mk]:.3f}; " + ", ".join(
                    f"{r.cell_line} {r.shift_vs_plate:+.2f}" for r in t.itertuples())
                    + f"; new control line below both new ALS lines: {bool(len(low) and len(hi_) and low.max() < hi_.min())}")
        guard("GR-P4-05", "PASS", "reported (shift from the P28 mean in SD units; the plate-wide shift removed): "
              + "; ".join(msg))
    else:
        guard("GR-P4-05", "WARN", "new-line comparison not available: no new-line rows in the Part2 or Part3 tables")

    # 6. planted control for the cell-count test, then the cell-count check within donors
    cc_rows, planted = [], {}
    for k, d in enumerate(order):
        dm = (S["donor"] == d).to_numpy()
        n = S.loc[dm, "n_nuclei"].to_numpy(float)
        rng_pl = np.random.default_rng([SEED_CTRL, 2, k])
        pl = PLANT_W * (n - n.mean()) / n.std() + rng_pl.normal(0, 1, len(n))
        planted[d] = perm_spearman(pl, n, np.random.default_rng([SEED_CTRL, 1, k]))[:2]
        _, _, null = perm_spearman(np.arange(len(n)), n, np.random.default_rng([SEED_CTRL, 1, k]))
        for mk in METHODS:
            v = S.loc[dm, mk].to_numpy(float)
            fm = np.isfinite(v)
            rho, p, _ = perm_spearman(v[fm], n[fm], np.random.default_rng([SEED_CTRL, 1, k]))
            cc_rows.append({"method": METHODS[mk], "donor": d, "fields": int(fm.sum()), "spearman_rho": rho,
                            "perm_p": p, "null_2.5": float(np.percentile(null, 2.5)),
                            "null_97.5": float(np.percentile(null, 97.5)), "planted_rho": planted[d][0],
                            "planted_p": planted[d][1]})
    cc = pd.DataFrame(cc_rows)
    det = sum(planted[d][1] < ALPHA for d in order)
    status = "FAIL" if det < len(order) else ("WARN" if PLANT_W != 0.5 else "PASS")
    guard("GR-P4-06", status,
          f"planted control for the cell-count test (planted weight pre-specified 0.5, used {PLANT_W}): a score built "
          f"as {PLANT_W} x standardised nuclei count plus "
          f"unit noise is detected (permutation p < {ALPHA}) in {det}/{len(order)} donors; Spearman rho "
          + ", ".join(f"{d} {planted[d][0]:.2f}" for d in order) + f" ({N_PERM} permutations within each donor)")
    bonf = ALPHA / len(cc)
    guard("GR-P4-07", "PASS",
          f"reported (cell-count check: Spearman correlation of the held-out score with the nuclei count within each "
          f"donor; Bonferroni threshold {bonf:.4f} over {len(cc)} tests): " + "; ".join(
              f"{METHODS[mk]} rho " + ", ".join(f"{r.donor} {r.spearman_rho:+.2f}" for r in cc[cc['method'] ==
                                                                                              METHODS[mk]].itertuples())
              + f" ({int((cc.loc[cc['method'] == METHODS[mk], 'perm_p'] < bonf).sum())} below the threshold)"
              for mk in METHODS))

    # 7. close-ups: highest- and lowest-scoring held-out tiles of the fine-tuned CNN, one tile per field
    picks, fig_rows = [], []
    for d in order:
        td = tmain[tmain["donor"] == d]
        picks.append((d, pick_tiles(td, N_SHOW, False), pick_tiles(td, N_SHOW, True)))
    n_ok = all(len(hi_) == N_SHOW and len(lo) == N_SHOW for _, hi_, lo in picks)
    distinct = all(len({r.field_index for r in hi_}) == len(hi_) and len({r.field_index for r in lo}) == len(lo)
                   for _, hi_, lo in picks)
    guard("GR-P4-08", "PASS" if n_ok and distinct else "WARN",
          f"close-ups: {N_SHOW} highest- and {N_SHOW} lowest-scoring held-out tiles per donor from the CNN donor "
          f"split, one tile per field; complete for every donor: {n_ok}; fields distinct within each set: {distinct}")
    guard("GR-P4-09", "PASS" if CONV[0] == 0 else "WARN",
          f"logistic regression convergence warnings across all fits: {CONV[0]}")

    # 8. Figure 1: validation summary
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), layout="constrained")
    a1, a2, a3, a4 = axes.ravel()
    xs = {d: i for i, d in enumerate(order)}
    for j, mk in enumerate(METHODS):
        t = don_tab[don_tab["method"] == METHODS[mk]]
        x = np.array([xs[d] for d in t["donor"]]) + (j - 1) * 0.22
        a1.errorbar(x, t["mean_z"], yerr=[t["mean_z"] - t["ci_low"], t["ci_high"] - t["mean_z"]], fmt="o",
                    color=MCOL[mk], ms=5, capsize=2, label=METHODS[mk])
    a1.set_xticks(range(len(order)), order)
    for lab in a1.get_xticklabels():
        lab.set_color(COL["control"] if lab.get_text() in ctrl_d else COL["als"])
    a1.axhline(0, color="#BDBDBD", ls="--", lw=1)
    a1.set_ylabel("Mean held-out score (SD units)")
    a1.legend(frameon=False, fontsize=8)
    a1.spines[["top", "right"]].set_visible(False)
    a1.set_title("A. Donor split: held-out scores by donor (95% bootstrap CI)", loc="left", fontsize=10)
    if len(iso_lines):
        dot_rows(a2, iso_lines, "shift_vs_parents", line_order(iso_lines["cell_line"].unique()),
                 f"B. Plate P16, models trained without {iso_donor}", "Shift from the parent-clone mean (SD units)")
    else:
        a2.set_title("B. Plate P16: isogenic line not available", loc="left", fontsize=10)
        a2.axis("off")
    if len(new_lines):
        dot_rows(a3, new_lines, "shift_vs_plate", line_order(new_lines["cell_line"].unique(), False),
                 "C. Plate P28, models trained on all main fields", "Shift from the P28 mean (SD units)")
    else:
        a3.set_title("C. Plate P28: new lines not available", loc="left", fontsize=10)
        a3.axis("off")
    band = cc.drop_duplicates("donor").set_index("donor")
    for d in order:
        a4.fill_between([xs[d] - 0.4, xs[d] + 0.4], band.at[d, "null_2.5"], band.at[d, "null_97.5"],
                        color="#E0E0E0", lw=0)
        a4.scatter(xs[d] + 0.33, band.at[d, "planted_rho"], marker="x", color=COL["ctrl"], s=30,
                   label="Planted control" if d == order[0] else None, zorder=3)
    for j, mk in enumerate(METHODS):
        t = cc[cc["method"] == METHODS[mk]]
        a4.scatter(np.array([xs[d] for d in t["donor"]]) + (j - 1) * 0.22, t["spearman_rho"], color=MCOL[mk], s=30,
                   zorder=3)
    a4.set_xticks(range(len(order)), order)
    a4.axhline(0, color="#BDBDBD", ls="--", lw=1)
    a4.set_ylim(-1, 1)
    a4.set_ylabel("Spearman rho, score vs nuclei count")
    a4.legend(frameon=False, fontsize=8, loc="lower left")
    a4.spines[["top", "right"]].set_visible(False)
    a4.set_title("D. Cell-count check within donors (grey: 95% permutation null)", loc="left", fontsize=10)
    fig.text(0.01, -0.04, "SD units: pooled within-line SD of each method's held-out main-set scores. Handcrafted "
             "values from Part2; probe and CNN values from Part3, except the probe scores in B and C, which are "
             f"computed here.\nB: the parent lines and the isogenic line are scored by models that did not see donor "
             f"{iso_donor}; the other lines were training donors. C: CTRL6, MUT5 and MUT6 are new lines; MUT1 was a "
             "training line.", fontsize=8)
    save_fig(fig, "Part4_MN_1_validation")

    # 9. Figure 2: close-ups
    fig, axes = plt.subplots(len(order), 2 * N_SHOW, figsize=(2 * N_SHOW * 1.9, len(order) * 2.15),
                             layout="constrained")
    axes = np.atleast_2d(axes)
    for i, (d, hi_, lo) in enumerate(picks):
        for j, r in enumerate(list(hi_) + list(lo)):
            ax = axes[i, j]
            ax.imshow(composite(tl[int(r.tile_index)]))
            ax.set_xticks([])
            ax.set_yticks([])
            head = ("Highest ALS score\n" if j == 0 else "Lowest ALS score\n" if j == N_SHOW else "") if i == 0 else ""
            ax.set_title(f"{head}{r.logit_donor_split:+.2f} | {r.plate} {r.cell_line}", fontsize=6.5)
            fig_rows.append({"donor": d, "set": "highest" if j < N_SHOW else "lowest", "position": j % N_SHOW + 1,
                             "tile_index": int(r.tile_index), "field_index": int(r.field_index), "plate": r.plate,
                             "cell_line": r.cell_line, "logit_donor_split": float(r.logit_donor_split)})
        for j in range(len(hi_) + len(lo), 2 * N_SHOW):
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(d, fontsize=10, color=COL["control"] if d in ctrl_d else COL["als"])
    fig.text(0.01, -0.02, "Fine-tuned ResNet18, donor split: each tile is scored by the model that did not see its "
             "donor. Left four: highest held-out logits; right four: lowest; one tile per field. Blue: DAPI. "
             "Magenta: BIII-tubulin. Green: TDP-43.", fontsize=8)
    save_fig(fig, "Part4_MN_2_closeups")

    # 10. Excel
    summary = pd.DataFrame({"item": ["main_fields", "reproduction_max_difference"]
                            + [f"scale_{mk}" for mk in METHODS] + [f"ranking_ok_{mk}" for mk in METHODS]
                            + ["isogenic_methods", "new_line_methods", "planted_detected", "cell_count_tests"],
                            "value": [len(S), worst] + [scale[mk] for mk in METHODS] + [rank_ok[mk] for mk in METHODS]
                            + [len(iso_tab), new_lines["method"].nunique() if len(new_lines) else 0,
                               f"{det}/{len(order)}", len(cc)]})
    repro = pd.DataFrame({"check": ["handcrafted donor split", "probe donor split", "CNN field scores from tile logits",
                                    "handcrafted isogenic scores", "handcrafted new-line means"],
                          "max_abs_difference": [d_hand, d_probe, d_cnn, d_iso, d_new]})
    fig1a = don_tab.copy()
    fig1b = iso_lines.assign(method=iso_lines["method"].map(METHODS)) if len(iso_lines) else iso_lines
    fig1c = new_lines.assign(method=new_lines["method"].map(METHODS)) if len(new_lines) else new_lines
    write_xlsx(XLSX, {"Summary": summary, "Reproduction": repro, "Field_scores": S, "Donor_scores": don_tab,
                      "Agreement": agree, "Isogenic": iso_tab, "Cell_count": cc, "Fig1A_data": fig1a, "Fig1B_data": fig1b, "Fig1C_data": fig1c,
                      "Fig1D_data": cc[["method", "donor", "spearman_rho", "null_2.5", "null_97.5", "planted_rho"]],
                      "Fig2_data": pd.DataFrame(fig_rows)})
    log(f"Wrote {XLSX}")
    n = {s: sum(1 for gg in LEDGER if gg[1] == s) for s in ("PASS", "WARN", "FAIL")}
    log(f"Guardrails: {n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL")


if __name__ == "__main__":
    main()
