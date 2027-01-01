#!/usr/bin/env python3
# =============================================================================
# Part1c_Data_code.py
# Purpose : Field table, donor map, max projections, 224 px tiles and field QC
#           for the Zenodo 4664177 subset of IDR idr0112 (iPSC-derived motor
#           neurons from healthy and VCP-mutant ALS donors) plus the extra IDR
#           wells from Part1b (isogenic line on P16; P03 stress plate).
# Usage   : python Part1c_Data_code.py
# Inputs  : data/annotations_fluoMNs_subset.csv, data/annotations_idr_extra.csv,
#           Part1a/Part1a_MN_download.xlsx, Part1b/Part1b_MN_IDR_download.xlsx,
#           data/raw/ (Part1a and Part1b), IDR idr0112 annotation (GitHub)
# Outputs : Part1c/Part1c_MN_data.xlsx, Part1c/Part1c_MN_log.txt,
#           Part1c/Part1c_MN_guardrails.txt,
#           Part1c/Part1c_MN_1_example_fields.svg/.png,
#           Part1c/Part1c_MN_2_fields_per_line.svg/.png,
#           data/Part1c_MN_proj_uint16.npy, data/Part1c_MN_tiles_uint8.npy
# Seeds   : 374096 (pixel sampling for plate scaling), 100272 (planted QC fields)
# =============================================================================
import os
import shutil
import string
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import tifffile
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.transform import resize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from openpyxl.styles import Border, Font

# ---- settings ----------------------------------------------------------------
ROOT = Path(os.environ.get("MN_ROOT", Path.home() / "PyTorch_iPSC_MN_ALS"))
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "Part1c"
ANNOT = DATA / "annotations_fluoMNs_subset.csv"
EXTRA = DATA / "annotations_idr_extra.csv"
SEL_FILES = [ROOT / "Part1a" / "Part1a_MN_download.xlsx", ROOT / "Part1b" / "Part1b_MN_IDR_download.xlsx"]
IDR_CSV = DATA / "idr0112-screenA-annotation.csv"
IDR_URL = ("https://raw.githubusercontent.com/IDR/idr0112-verzat-motorneurons/"
           "28f36b62209a308f47bea38f19412eba98d8f451/screenA/idr0112-screenA-annotation.csv")
PROJ = DATA / "Part1c_MN_proj_uint16.npy"
TILES = DATA / "Part1c_MN_tiles_uint8.npy"
XLSX = OUT / "Part1c_MN_data.xlsx"

CHANNELS = ["DAPI", "BIII", "TDP-43"]
N_PLANES_KEEP = 2
IMG, GRID, TILE_SRC, TILE = 1080, 4, 270, 224
SEED_SAMPLE, SEED_PLANT = 374096, 100272
SAMPLE_PX = 20000
LO_PCT, HI_PCT = 0.5, 99.8
MIN_NUC_AREA = 30
MIN_NUCLEI = 10
MIN_BIII_FRAC = 0.005
FOCUS_RATIO = 0.25
RING_IN, RING_OUT = 3, 8
TILE_MIN_NUC, TILE_MIN_BIII = 0.003, 0.01
N_PLANTED = 30
WORKERS = max(1, (os.cpu_count() or 2) - 2)
COL = {"control": "#2166AC", "als": "#7B3294", "isogenic": "#E08214"}
EXAMPLE_PLATE = "P16"
EXAMPLE_LINES = ["CTRL1", "MUT1", "MUT3", "MUT_ISOGENIC"]
NEED_GB = 12

LEDGER = []
LOGF = None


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
    with open(OUT / "Part1c_MN_guardrails.txt", "w", encoding="utf-8") as f:
        for g in LEDGER:
            f.write("\t".join(g) + "\n")
        f.write(f"SUMMARY\t{n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL\n")
    if status == "FAIL":
        log("Stopping after FAIL.")
        sys.exit(1)


def middle_planes(n):
    centre = (n + 1) / 2
    return sorted(sorted(range(1, n + 1), key=lambda p: (abs(p - centre), p))[:N_PLANES_KEEP])


def well_name(row, col):
    return f"{string.ascii_uppercase[int(row) - 1]}{int(col)}"


# ---- workers -------------------------------------------------------------------
def read_plane(path):
    a = tifffile.imread(path)
    if a.shape != (IMG, IMG) or a.dtype != np.uint16:
        raise ValueError(f"{path}: shape {a.shape}, dtype {a.dtype}")
    return a


def project_field(i, paths):
    proj = np.lib.format.open_memmap(PROJ, mode="r+")
    rng = np.random.default_rng([SEED_SAMPLE, i])
    idx = rng.choice(IMG * IMG, SAMPLE_PX, replace=False)
    out = {"i": i, "samples": [], "chmax": [], "plane_r": np.nan}
    for c, plist in enumerate(paths):
        if not plist:
            proj[i, c] = 0
            out["samples"].append(None)
            out["chmax"].append(0)
            continue
        planes = [read_plane(p) for p in plist]
        m = np.maximum.reduce(planes)
        proj[i, c] = m
        out["samples"].append(m.ravel()[idx])
        out["chmax"].append(int(m.max()))
        if c == 0 and len(planes) == 2:
            a, b = planes[0].ravel().astype(np.float32), planes[1].ravel().astype(np.float32)
            out["plane_r"] = float(np.corrcoef(a, b)[0, 1])
    proj.flush()
    del proj
    return out


def field_metrics(img, st, has_biii):
    dapi = ndi.gaussian_filter(img[0], 1)
    lab, n = ndi.label(dapi > st["t_dapi"])
    if n:
        areas = np.bincount(lab.ravel())[1:]
        keep = np.zeros(n + 1, bool)
        keep[1:] = areas >= MIN_NUC_AREA
        nuc = keep[lab]
        nuc_areas = areas[areas >= MIN_NUC_AREA]
    else:
        nuc = np.zeros(dapi.shape, bool)
        nuc_areas = np.array([])
    neur = (ndi.gaussian_filter(img[1], 1) > st["t_biii"]) if has_biii else np.zeros(dapi.shape, bool)
    r = {"has_biii": has_biii, "n_nuclei": int(len(nuc_areas)),
         "nuc_area_median": float(np.median(nuc_areas)) if len(nuc_areas) else np.nan,
         "nuc_frac": float(nuc.mean()), "biii_frac": float(neur.mean()) if has_biii else np.nan,
         "focus": np.nan, "tdp_nc": np.nan, "biii_nc": np.nan}
    if r["n_nuclei"]:
        lap = ndi.laplace(dapi)
        r["focus"] = float(lap[ndi.binary_dilation(nuc, iterations=2)].var()
                           / max(dapi[nuc].mean() - st["lo"][0], 1e-6) ** 2)
        ring = ndi.binary_dilation(nuc, iterations=RING_OUT) & ~ndi.binary_dilation(nuc, iterations=RING_IN)
        if ring.sum() >= 100:
            for key, c in (("tdp_nc", 2), ("biii_nc", 1)):
                if c == 1 and not has_biii:
                    continue
                bg = st["lo"][c]
                r[key] = float((img[c][nuc].mean() - bg) / max(img[c][ring].mean() - bg, 1e-6))
    for c, name in enumerate(CHANNELS):
        r[f"sat_{name}"] = float((img[c] >= st["ceil"][c]).mean())
    return r, nuc, neur


def qc_reason(r, focus_median):
    if r["n_nuclei"] < MIN_NUCLEI or (r["has_biii"] and r["biii_frac"] < MIN_BIII_FRAC):
        return "empty"
    if not np.isfinite(r["focus"]) or r["focus"] < FOCUS_RATIO * focus_median:
        return "out_of_focus"
    return ""


def qc_field(i, st, has_biii):
    proj = np.load(PROJ, mmap_mode="r")
    tiles = np.lib.format.open_memmap(TILES, mode="r+")
    img = proj[i].astype(np.float32)
    r, nuc, neur = field_metrics(img, st, has_biii)
    trows = []
    for k in range(GRID * GRID):
        ty, tx = divmod(k, GRID)
        sl = (slice(ty * TILE_SRC, (ty + 1) * TILE_SRC), slice(tx * TILE_SRC, (tx + 1) * TILE_SRC))
        t = np.zeros((3, TILE, TILE), np.uint8)
        for c in range(3):
            if c == 1 and not has_biii:
                continue
            a = resize(img[c][sl], (TILE, TILE), order=1, anti_aliasing=True, preserve_range=True)
            t[c] = np.clip((a - st["lo"][c]) / (st["hi"][c] - st["lo"][c]) * 255, 0, 255).round()
        tiles[i * GRID * GRID + k] = t
        trows.append({"tile_index": i * GRID * GRID + k, "field_index": i, "ty": ty, "tx": tx,
                      "tile_nuc_frac": float(nuc[sl].mean()),
                      "tile_biii_frac": float(neur[sl].mean()) if has_biii else np.nan})
    tiles.flush()
    del tiles, proj
    return i, r, trows


def run_pool(fn, jobs, label):
    results, errors = [], []
    t0 = last = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                results.append(f.result())
            except Exception as e:
                errors.append(str(e))
            now = time.time()
            if now - last >= 30 or n == len(futs):
                el = now - t0
                left = el / n * (len(futs) - n)
                log(f"{label}: {n}/{len(futs)} fields | {el / 60:.1f} min elapsed | "
                    f"about {left / 60:.1f} min left | errors {len(errors)}")
                last = now
    return results, errors


# ---- figures and tables ----------------------------------------------------------
def to_unit(a, lo, hi):
    return np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1)


def composite(img, st):
    d, b, t = (to_unit(img[c], st["lo"][c], st["hi"][c]) for c in range(3))
    return np.clip(np.stack([b, t, d + b], axis=-1), 0, 1)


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


def line_label(line, r):
    base = str(r["mutation"]).split()[0] if isinstance(r["mutation"], str) else ""
    if r["group"] == "control":
        return f"{line} (control)"
    if r["group"] == "isogenic":
        return f"{line} ({r['donor']}, {base} corrected)"
    return f"{line} ({r['donor']}, {base})"


# ---- main ----------------------------------------------------------------------
def main():
    global LOGF
    OUT.mkdir(parents=True, exist_ok=True)
    LOGF = open(OUT / "Part1c_MN_log.txt", "a", encoding="utf-8")
    log(f"Part1c start | root {ROOT} | {WORKERS} worker processes")
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 9})

    # 1. annotation tables
    missing = [str(p) for p in [ANNOT, EXTRA] + SEL_FILES if not p.exists()]
    if missing:
        guard("GR-P1C-01", "FAIL", f"missing inputs: {missing}; run Part1a and Part1b (list, then fetch) first")
    zen = pd.read_csv(ANNOT).assign(source="zenodo_subset")
    z = pd.concat([zen, pd.read_csv(EXTRA, keep_default_na=False, na_values=[""])], ignore_index=True)
    need = ["experiment", "plate", "neuron_type", "condition", "cell_line", "als_label", "well_row",
            "well_col", "fov", "number_of_planes", "exclude", "source"] + [f"channel_{k}" for k in range(1, 5)]
    miss = [c for c in need if c not in z.columns]
    key = ["experiment", "plate", "well_row", "well_col", "fov"]
    dup = int(z.duplicated(key).sum()) if not miss else -1
    chan = z[[f"channel_{k}" for k in range(1, 5)]].astype(str) if not miss else pd.DataFrame()
    has = {name: chan.apply(lambda r: name in r.values, axis=1) for name in CHANNELS} if not miss else {}
    core_ok = (not miss) and has["DAPI"].all() and has["TDP-43"].all()
    no_biii_zen = int((~has["BIII"] & (z["source"] == "zenodo_subset")).sum()) if not miss else -1
    excl = int((z["exclude"].astype(str).str.lower() != "no").sum()) if not miss else -1
    ok = not miss and dup == 0 and core_ok and no_biii_zen == 0 and excl == 0
    guard("GR-P1C-01", "PASS" if ok else "FAIL",
          f"{len(z)} fields ({len(zen)} Zenodo, {len(z) - len(zen)} IDR extra), "
          f"{z['plate'].nunique() if not miss else 0} plates; missing columns {miss or 'none'}; duplicate keys {dup}; "
          f"DAPI and TDP-43 in every row {core_ok}; rows without BIII "
          f"{int((~has['BIII']).sum()) if not miss else -1} (all from the IDR extra wells: {no_biii_zen == 0}); "
          f"rows marked exclude {excl}")
    z["has_biii"] = has["BIII"].to_numpy()
    z = z.sort_values(["source"] + key, ascending=[False] + [True] * len(key)).reset_index(drop=True)
    z["well"] = [well_name(r, c) for r, c in zip(z["well_row"], z["well_col"])]
    z["field_index"] = np.arange(len(z))
    z["field_id"] = [f"{e}_{p}_{w}_f{int(f):02d}" for e, p, w, f in zip(z["experiment"], z["plate"], z["well"], z["fov"])]

    # 2. IDR annotation (well map, donors, DIV, treatment)
    if not IDR_CSV.exists():
        for attempt in range(10):
            try:
                resp = requests.get(IDR_URL, timeout=60)
                resp.raise_for_status()
                IDR_CSV.write_bytes(resp.content)
                break
            except Exception as e:
                log(f"IDR annotation download attempt {attempt + 1} failed: {e}")
                time.sleep(10)
    if not IDR_CSV.exists():
        guard("GR-P1C-02", "FAIL", f"could not download the IDR annotation; fetch it with: wget -O {IDR_CSV} '{IDR_URL}'")
    idr = pd.read_csv(IDR_CSV).rename(columns={
        "Characteristics [Cell Line Designation]": "line", "Characteristics [Diagnosis]": "dx",
        "Characteristics [Mutation]": "mutation", "Characteristics [Donor Sex]": "sex",
        "Characteristics [Donor Age]": "age", "Characteristics [Motor Neuron DIV]": "div_idr",
        "Experimental Condition [Treatment Description]": "treatment_idr",
        "Comment [Quality Control Comments]": "qc_idr"})
    zw = z.drop_duplicates(["plate", "well"])[["plate", "well", "cell_line", "als_label", "neuron_type", "condition"]]
    m = zw.merge(idr[["Plate", "Well", "line", "dx", "div_idr", "treatment_idr"]],
                 left_on=["plate", "well"], right_on=["Plate", "Well"], how="left")
    dxmap = {"control": "Healthy", "als": "Amyotrophic Lateral Sclerosis",
             "isogenic": "Corrected Amyotrophic Lateral Sclerosis"}
    n_match = int(m["line"].notna().sum())
    n_line = int((m["cell_line"] == m["line"]).sum())
    n_dx = int((m["als_label"].map(dxmap) == m["dx"]).sum())
    n_trt = int((m["condition"] == m["treatment_idr"]).sum())
    guard("GR-P1C-02", "PASS" if n_match == n_line == n_dx == n_trt == len(zw) else "FAIL",
          f"{n_match}/{len(zw)} wells found in the IDR well map; cell line agrees in {n_line}, "
          f"diagnosis in {n_dx}, treatment in {n_trt}")
    divdiff = m[m["neuron_type"] != m["div_idr"]]
    if len(divdiff):
        txt = "; ".join(f"{p}: table {a}, IDR {b} ({len(g)} wells)"
                        for (p, a, b), g in divdiff.groupby(["plate", "neuron_type", "div_idr"]))
        guard("GR-P1C-03", "WARN", f"days in vitro differ between the annotation and IDR: {txt}. "
              f"Both are kept in the field table")
    else:
        guard("GR-P1C-03", "PASS", "days in vitro agree between the annotation and IDR for every well")
    z = z.merge(m[["plate", "well", "div_idr"]], on=["plate", "well"], how="left")
    tdp_wells = idr[idr["Channels"].astype(str).str.contains("TDP-43") & idr["Plate"].isin(z["plate"].unique())]
    left_out = tdp_wells.merge(zw, left_on=["Plate", "Well"], right_on=["plate", "well"], how="left")
    left_out = left_out[left_out["cell_line"].isna()][["Plate", "Well", "line", "div_idr", "treatment_idr", "qc_idr"]]
    log(f"IDR TDP-43 wells on these plates that are not used: {len(left_out)} "
        f"({', '.join(sorted(left_out['line'].astype(str).unique()))})")

    # 3. donor map and sets
    lines = idr.drop_duplicates("line")[["line", "dx", "mutation", "sex", "age"]].copy()
    lines["base_mut"] = lines["mutation"].astype(str).str.split().str[0].where(lines["mutation"].notna(), "")
    lines["dkey"] = lines["base_mut"] + "|" + lines["sex"].astype(str) + "|" + lines["age"].astype(str)
    als = lines[lines["base_mut"] != ""]
    order = als.groupby("dkey")["line"].min().sort_values()
    dname = {k: f"ALS-{string.ascii_uppercase[n]}" for n, k in enumerate(order.index)}
    lines["donor"] = np.where(lines["base_mut"] != "", lines["dkey"].map(dname), lines["line"])
    lines["group"] = np.select([lines["dx"] == "Healthy", lines["dx"].astype(str).str.startswith("Corrected")],
                               ["control", "isogenic"], "als")
    zz = z[z["source"] == "zenodo_subset"]
    n_screens = zz.groupby("cell_line")["experiment"].nunique()
    newl = sorted(n_screens[n_screens == 1].index)
    z = z.merge(lines[["line", "donor", "group", "mutation", "sex", "age"]],
                left_on="cell_line", right_on="line", how="left").drop(columns="line")
    z["set"] = np.where(z["source"] == "idr_extra", z["set"],
                        np.where(z["cell_line"].isin(newl), "new_lines", "main"))
    assert (z["field_index"].to_numpy() == np.arange(len(z))).all()
    per_donor = lines[lines["group"] != "control"].groupby("donor")["line"].apply(lambda s: ", ".join(sorted(s)))
    two_clones = lines[lines["group"] == "als"].groupby("donor").size().eq(2).all()
    main = z[z["set"] == "main"]
    n_ctrl = main.loc[main["group"] == "control", "donor"].nunique()
    n_als = main.loc[main["group"] == "als", "donor"].nunique()
    iso_donor = z.loc[z["group"] == "isogenic", "donor"].unique().tolist()
    ok = z["donor"].notna().all() and two_clones and n_ctrl == 3 and n_als == 2 and iso_donor == ["ALS-A"]
    guard("GR-P1C-04", "PASS" if ok else "FAIL",
          f"every line mapped to a donor: {z['donor'].notna().all()}; non-control donors and their lines: "
          + "; ".join(f"{d} = {v}" for d, v in per_donor.items())
          + f"; main set has {n_ctrl} control and {n_als} ALS donors (expected 3 and 2); isogenic line donor "
          f"{iso_donor} (expected ALS-A); fields per set "
          + ", ".join(f"{k} {v}" for k, v in z.groupby("set").size().items()))
    log(f"New lines (one screen only, held out): {', '.join(newl)}. CTRL6 and ALS-C share sex and the age "
        f"label 'fetal' in IDR; IDR does not say whether they come from the same person")

    # 4. file paths
    sel = pd.concat([pd.read_excel(f, sheet_name="Selected") for f in SEL_FILES if f.exists()], ignore_index=True)
    size_of = dict(zip(sel["member"], sel["bytes"])) if "bytes" in sel.columns else {}
    listed = set(sel["member"])
    paths, n_missing, n_wrong, n_files = [], 0, 0, 0
    for r in z.itertuples():
        chans = [str(getattr(r, f"channel_{k}")) for k in range(1, 5)]
        per_c = []
        for name in CHANNELS:
            if name not in chans:
                per_c.append([])
                continue
            ch = chans.index(name) + 1
            plist = []
            for pl in middle_planes(int(r.number_of_planes)):
                mem = (f"{r.source}/{r.experiment}/{r.plate}/{int(r.well_row):03d}{int(r.well_col):03d}-"
                       f"{int(r.fov)}-001{pl:03d}{ch:03d}.tif")
                p = RAW / mem
                n_files += 1
                if mem not in listed or not p.exists():
                    n_missing += 1
                elif mem in size_of and pd.notna(size_of[mem]) and p.stat().st_size != int(size_of[mem]):
                    n_wrong += 1
                plist.append(str(p))
            per_c.append(plist)
        paths.append(per_c)
    guard("GR-P1C-05", "PASS" if n_missing == n_wrong == 0 else "FAIL",
          f"{n_files - n_missing - n_wrong}/{n_files} image files found as listed by Part1a and Part1b "
          f"(missing {n_missing}, wrong size {n_wrong})")

    # 5. disk space, projections, pixel samples
    free = shutil.disk_usage(DATA).free / 1e9
    need = len(z) * (3 * IMG * IMG * 2 + GRID * GRID * 3 * TILE * TILE) / 1e9
    guard("GR-P1C-06", "PASS" if free > max(NEED_GB, need * 1.3) else "FAIL",
          f"{free:.0f} GB free; projections and tiles need {need:.1f} GB")
    np.lib.format.open_memmap(PROJ, mode="w+", dtype=np.uint16, shape=(len(z), 3, IMG, IMG)).flush()
    res1, err1 = run_pool(project_field, [(i, paths[i]) for i in range(len(z))], "Pass 1 (max projection)")
    res1 = sorted(res1, key=lambda d: d["i"])
    plane_r = np.array([d["plane_r"] for d in res1]) if res1 else np.array([np.nan])
    low_r = float(np.mean(plane_r < 0.5))
    status = "FAIL" if err1 else ("WARN" if low_r > 0.05 else "PASS")
    guard("GR-P1C-07", status,
          f"{len(res1)}/{len(z)} fields read as {IMG}x{IMG} uint16 ({len(err1)} errors"
          f"{': ' + err1[0] if err1 else ''}); median DAPI plane-to-plane r {np.nanmedian(plane_r):.3f}, "
          f"{low_r:.1%} of fields below 0.5")
    z["plane_r_dapi"] = plane_r

    gmax = [max(d["chmax"][c] for d in res1) for c in range(3)]
    ceil = [4095 if v <= 4095 else 65535 for v in gmax]
    log(f"Channel maxima across all fields: {dict(zip(CHANNELS, gmax))}; saturation counted at {dict(zip(CHANNELS, ceil))}")
    stats, srows = {}, []
    for plate, g in z.groupby("plate"):
        idx = g["field_index"].to_numpy()
        st = {"lo": [], "hi": [], "ceil": ceil, "t_dapi": np.inf, "t_biii": np.inf}
        for c, name in enumerate(CHANNELS):
            got = [res1[i]["samples"][c] for i in idx if res1[i]["samples"][c] is not None]
            if not got:
                st["lo"].append(0.0)
                st["hi"].append(1.0)
                srows.append({"plate": plate, "channel": name, "stained": False})
                continue
            s = np.concatenate(got).astype(np.float64)
            st["lo"].append(float(np.percentile(s, LO_PCT)))
            st["hi"].append(float(np.percentile(s, HI_PCT)))
            thr = np.nan
            if name == "DAPI":
                thr = st["t_dapi"] = float(threshold_otsu(s))
            if name == "BIII":
                thr = st["t_biii"] = float(np.expm1(threshold_otsu(np.log1p(s))))
            srows.append({"plate": plate, "channel": name, "stained": True, "lo_p0.5": st["lo"][-1],
                          "hi_p99.8": st["hi"][-1], "channel_max": max(res1[i]["chmax"][c] for i in idx),
                          "saturation_value": ceil[c], "otsu_threshold": thr})
        stats[plate] = st
    scal = pd.DataFrame(srows)

    # 6. field QC and tiles
    np.lib.format.open_memmap(TILES, mode="w+", dtype=np.uint8,
                              shape=(len(z) * GRID * GRID, 3, TILE, TILE)).flush()
    jobs = [(i, stats[z.at[i, "plate"]], bool(z.at[i, "has_biii"])) for i in range(len(z))]
    res2, err2 = run_pool(qc_field, jobs, "Pass 2 (QC and tiles)")
    if err2:
        guard("GR-P1C-08", "FAIL", f"{len(err2)} errors in QC and tiling: {err2[0]}")
    met = pd.DataFrame([dict(field_index=i, **r) for i, r, _ in res2]).sort_values("field_index").drop(columns="has_biii")
    tiles_df = pd.DataFrame([t for _, _, tr in res2 for t in tr]).sort_values("tile_index").reset_index(drop=True)
    z = z.merge(met, on="field_index", how="left")
    assert (z["field_index"].to_numpy() == np.arange(len(z))).all()
    fmed = z[z["n_nuclei"] >= MIN_NUCLEI].groupby("plate")["focus"].median()
    z["focus_plate_median"] = z["plate"].map(fmed)
    z["qc_reason"] = [qc_reason(r, fm) for r, fm in zip(z.to_dict("records"), z["focus_plate_median"])]
    z["qc_pass"] = z["qc_reason"] == ""
    scal["focus_plate_median"] = scal["plate"].map(fmed).where(scal["channel"] == "DAPI")

    ev = z[z["tdp_nc"].notna() & z["biii_nc"].notna()]
    frac_id = float((ev["tdp_nc"] > ev["biii_nc"]).mean()) if len(ev) else 0.0
    status = "PASS" if frac_id >= 0.8 else ("WARN" if frac_id >= 0.5 else "FAIL")
    guard("GR-P1C-08", status,
          f"channel identity: TDP-43 is more nuclear than BIII in {frac_id:.1%} of {len(ev)} evaluable fields "
          f"(median nuclear:perinuclear ratio TDP-43 {ev['tdp_nc'].median():.2f}, BIII {ev['biii_nc'].median():.2f})")

    # 7. planted QC controls
    rng = np.random.default_rng(SEED_PLANT)
    pool = z.loc[z["qc_pass"] & (z["set"] == "main"), "field_index"].to_numpy()
    pick = rng.choice(pool, size=min(N_PLANTED, len(pool)), replace=False)
    proj = np.load(PROJ, mmap_mode="r")
    prow = []
    for i in pick:
        st, fm = stats[z.at[i, "plate"]], z.at[i, "focus_plate_median"]
        for kind in ("blurred_dapi", "background_only", "added_noise"):
            img = proj[i].astype(np.float32)
            if kind == "blurred_dapi":
                img[0] = ndi.gaussian_filter(img[0], 3)
            elif kind == "background_only":
                for c, t in ((0, st["t_dapi"]), (1, st["t_biii"])):
                    bg = img[c][img[c] < t]
                    bg = bg if bg.size else np.array([st["lo"][c]], np.float32)
                    img[c] = rng.choice(bg, size=IMG * IMG).reshape(IMG, IMG)
            else:
                for c in range(3):
                    img[c] += rng.normal(0, 0.01 * (st["hi"][c] - st["lo"][c]), (IMG, IMG)).astype(np.float32)
            r = field_metrics(img, st, True)[0]
            reason = qc_reason(r, fm)
            prow.append({"field_index": int(i), "field_id": z.at[i, "field_id"], "planted": kind,
                         "expected": "pass" if kind == "added_noise" else "flagged",
                         "n_nuclei": r["n_nuclei"], "biii_frac": r["biii_frac"], "focus": r["focus"],
                         "focus_plate_median": fm, "qc_reason": reason or "pass"})
    planted = pd.DataFrame(prow)
    rate = {k: float(((g["qc_reason"] != "pass") if k != "added_noise" else (g["qc_reason"] == "pass")).mean())
            for k, g in planted.groupby("planted")}
    worst = min(rate.values()) if rate else 0.0
    status = "PASS" if worst >= 0.9 else ("WARN" if worst >= 0.7 else "FAIL")
    guard("GR-P1C-09", status,
          f"planted QC controls on {len(pick)} passing fields: blurred DAPI flagged {rate.get('blurred_dapi', 0):.0%} "
          f"(expected flagged), background-only flagged {rate.get('background_only', 0):.0%} (expected flagged), "
          f"added 1% noise still passing {rate.get('added_noise', 0):.0%} (expected to pass)")

    # 8. QC summary and tiles
    by_line = z.groupby("cell_line")["qc_pass"].mean()
    by_set = z.groupby("set")["qc_pass"].mean()
    both_before = z[z["set"] == "main"].groupby("plate")["group"].nunique()
    both_after = z[z["qc_pass"] & (z["set"] == "main")].groupby("plate")["group"].nunique()
    unbal = sorted(set(both_before[both_before == 2].index) - set(both_after[both_after == 2].index))
    overall = float(z["qc_pass"].mean())
    reasons = z["qc_reason"].replace("", "pass").value_counts().to_dict()
    status = "FAIL" if overall < 0.6 else ("WARN" if overall < 0.8 or by_line.min() < 0.7 or unbal else "PASS")
    guard("GR-P1C-10", status,
          f"{int(z['qc_pass'].sum())}/{len(z)} fields pass QC ({overall:.1%}); {reasons}; by set "
          + ", ".join(f"{k} {v:.0%}" for k, v in by_set.items())
          + f"; lowest line {by_line.idxmin()} {by_line.min():.0%}; main-set plates without both groups "
          f"after QC: {unbal or 'none'}")
    tiles_df = tiles_df.merge(z[["field_index", "qc_pass", "has_biii"]], on="field_index")
    biii_ok = (~tiles_df["has_biii"]) | (tiles_df["tile_biii_frac"] >= TILE_MIN_BIII)
    tiles_df["keep"] = tiles_df["qc_pass"] & (tiles_df["tile_nuc_frac"] >= TILE_MIN_NUC) & biii_ok
    tiles_df = tiles_df.drop(columns=["qc_pass", "has_biii"])
    z = z.merge(tiles_df.groupby("field_index")["keep"].sum().rename("n_tiles_kept").reset_index(),
                on="field_index", how="left")
    assert (z["field_index"].to_numpy() == np.arange(len(z))).all()
    tl = np.load(TILES, mmap_mode="r")
    kept_idx = tiles_df.loc[tiles_df["keep"] & tiles_df["field_index"].isin(z.loc[z["has_biii"], "field_index"]),
                            "tile_index"].to_numpy()
    chk = kept_idx[np.linspace(0, len(kept_idx) - 1, min(500, len(kept_idx))).astype(int)] if len(kept_idx) else []
    px = tl[np.sort(chk)].transpose(1, 0, 2, 3).reshape(3, -1) if len(chk) else np.zeros((3, 1), np.uint8)
    p99 = np.percentile(px, 99, axis=1)
    sat255 = (px == 255).mean(axis=1)
    lines_wo = sorted(set(z.loc[z["qc_pass"], "cell_line"]) - set(z.loc[z["n_tiles_kept"] > 0, "cell_line"]))
    kept_frac = float(tiles_df.loc[tiles_df["field_index"].isin(z.loc[z["qc_pass"], "field_index"]), "keep"].mean())
    n_kept = int(tiles_df["keep"].sum())
    status = "FAIL" if lines_wo or not n_kept else (
        "WARN" if kept_frac < 0.5 or (p99 < 40).any() or (sat255 > 0.02).any() else "PASS")
    guard("GR-P1C-11", status,
          f"{n_kept} of {len(tiles_df)} tiles kept ({kept_frac:.1%} of tiles in passing fields); "
          f"99th percentile of uint8 values in kept tiles DAPI {p99[0]:.0f}, BIII {p99[1]:.0f}, TDP-43 {p99[2]:.0f} "
          f"(pixels at 255: {sat255.max():.2%} at most); lines without kept tiles: {lines_wo or 'none'}")

    # 9. Figure 1: example fields
    ex_rows = []
    fig, axes = plt.subplots(3, len(EXAMPLE_LINES), figsize=(3.1 * len(EXAMPLE_LINES), 9.6), squeeze=False)
    for j, line in enumerate(EXAMPLE_LINES):
        cand = z[(z["cell_line"] == line) & z["qc_pass"] & (z["n_tiles_kept"] > 0) & z["has_biii"]
                 & (z["condition"] == "untreated")]
        cand = cand[cand["plate"] == EXAMPLE_PLATE] if (cand["plate"] == EXAMPLE_PLATE).any() else cand
        if cand.empty:
            continue
        med = cand["n_nuclei"].median()
        f = cand.iloc[(cand["n_nuclei"] - med).abs().argsort(kind="stable").iloc[0]]
        i, st = int(f["field_index"]), stats[f["plate"]]
        img = proj[i]
        kt = tiles_df[(tiles_df["field_index"] == i) & tiles_df["keep"]].sort_values(["tile_nuc_frac", "tile_index"])
        k = kt.iloc[len(kt) // 2]
        ty, tx = int(k["ty"]), int(k["tx"])
        sl = (slice(ty * TILE_SRC, (ty + 1) * TILE_SRC), slice(tx * TILE_SRC, (tx + 1) * TILE_SRC))
        axes[0, j].imshow(composite(img, st))
        for g in range(1, GRID):
            axes[0, j].axhline(g * TILE_SRC - 0.5, color="white", lw=0.5, alpha=0.6)
            axes[0, j].axvline(g * TILE_SRC - 0.5, color="white", lw=0.5, alpha=0.6)
        axes[0, j].add_patch(Rectangle((tx * TILE_SRC - 0.5, ty * TILE_SRC - 0.5), TILE_SRC, TILE_SRC,
                                       fill=False, ec="#FFD700", lw=1.5))
        axes[1, j].imshow(composite(img[:, sl[0], sl[1]], st))
        axes[2, j].imshow(to_unit(img[2][sl], st["lo"][2], st["hi"][2]), cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(f"{line_label(line, f)}\n{f['field_id']}", fontsize=9)
        ex_rows.append({"column": j + 1, "cell_line": line, "donor": f["donor"], "group": f["group"],
                        "field_index": i, "field_id": f["field_id"], "n_nuclei": int(f["n_nuclei"]),
                        "tile_ty": ty, "tile_tx": tx, "tile_index": int(k["tile_index"]),
                        **{f"display_lo_{c}": st["lo"][n] for n, c in enumerate(CHANNELS)},
                        **{f"display_hi_{c}": st["hi"][n] for n, c in enumerate(CHANNELS)},
                        "source": f"{PROJ.name}[field_index]"})
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    for rr, lab in enumerate(["Whole field (1080 px, 4 x 4 tile grid)", "One 270 px tile (yellow box)",
                              "Same tile, TDP-43 only"]):
        axes[rr, 0].set_ylabel(lab, fontsize=9)
    fig.text(0.5, 0.005, "Blue: DAPI. Magenta: \u03b2III-tubulin. Green: TDP-43. Display range per plate "
             "(0.5th to 99.8th percentile). Max projection of the two middle z-planes.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_fig(fig, "Part1c_MN_1_example_fields")

    # 10. Figure 2: fields per line
    def lkey(s):
        return (s.startswith("MUT"), s == "MUT_ISOGENIC", int("".join(ch for ch in s if ch.isdigit()) or 0))
    line_order = sorted(z["cell_line"].unique(), key=lkey)
    z["column"] = np.where(z["set"] == "stress_plate",
                           z["plate"] + " " + z["condition"].str.replace(" stress", "", regex=False), z["plate"])
    cols = sorted(z["column"].unique(), key=lambda p: (int(p.split()[0][1:]), "untreated" not in p, p))
    cnt = z.groupby(["cell_line", "column"]).agg(n_fields=("qc_pass", "size"), n_pass=("qc_pass", "sum")).reset_index()
    tot = z.groupby("cell_line").agg(n_fields=("qc_pass", "size"), n_pass=("qc_pass", "sum"),
                                     group=("group", "first"), donor=("donor", "first"),
                                     mutation=("mutation", "first")).reindex(line_order)
    tot.index.name = "cell_line"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    y = np.arange(len(line_order))[::-1]
    colors = [COL[g] for g in tot["group"]]
    a1.barh(y, tot["n_fields"], color=colors, alpha=0.35, label="All fields")
    a1.barh(y, tot["n_pass"], color=colors, alpha=1.0, height=0.5, label="Pass QC")
    for yy, (_, r) in zip(y, tot.iterrows()):
        a1.text(r["n_fields"] + 3, yy, f"{int(r['n_pass'])}/{int(r['n_fields'])}", va="center", fontsize=8)
    labels = [line_label(ln, r) + (" *" if ln in newl else "") for ln, r in tot.iterrows()]
    a1.set_yticks(y, labels)
    a1.set_xlabel("Fields (all plates)")
    a1.set_xlim(0, tot["n_fields"].max() * 1.18)
    a1.spines[["top", "right"]].set_visible(False)
    a1.legend(frameon=False, loc="lower right", fontsize=8)
    a1.set_title("A. Fields per line, all and passing QC", loc="left", fontsize=10)
    mat = cnt.pivot(index="cell_line", columns="column", values="n_pass").reindex(index=line_order, columns=cols)
    alln = cnt.pivot(index="cell_line", columns="column", values="n_fields").reindex(index=line_order, columns=cols)
    a2.imshow((mat / alln).fillna(0).to_numpy(), cmap="Greys", vmin=0, vmax=2.5, aspect="auto")
    for yi in range(len(line_order)):
        for xi in range(len(cols)):
            v = mat.iat[yi, xi]
            a2.text(xi, yi, "" if pd.isna(v) else f"{int(v)}", ha="center", va="center", fontsize=8)
    scr = z.drop_duplicates("column").set_index("column")["experiment"].str.replace("screen", "screen ")
    a2.set_xticks(range(len(cols)), [f"{c.replace(' ', chr(10))}\n{scr[c]}" for c in cols], fontsize=7)
    a2.set_yticks(range(len(line_order)), line_order)
    a2.set_title("B. Passing fields per line and plate (shade: fraction passing; blank: no wells)",
                 loc="left", fontsize=10)
    fig.text(0.01, -0.03, "* New lines, imaged on plate P28 only; held out from training. "
             "P03 has no \u03b2III-tubulin stain and is used only for the stress positive control.", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "Part1c_MN_2_fields_per_line")

    # 11. Excel
    lset = z.groupby("cell_line")["set"].agg(lambda s: ", ".join(sorted(s.unique())))
    donor_tab = lines[lines["line"].isin(z["cell_line"])][["line", "donor", "group", "dx", "mutation", "sex", "age"]]
    donor_tab = donor_tab.rename(columns={"line": "cell_line"})
    donor_tab["sets"] = donor_tab["cell_line"].map(lset)
    donor_tab = donor_tab.merge(tot[["n_fields", "n_pass"]].reset_index(), on="cell_line", how="left")
    fields_cols = ["field_index", "field_id", "source", "set", "experiment", "plate", "well", "well_row", "well_col",
                   "fov", "cell_line", "donor", "group", "als_label", "mutation", "sex", "age", "condition",
                   "stress_label", "neuron_type", "div_idr", "number_of_planes", "has_biii", "plane_r_dapi",
                   "n_nuclei", "nuc_area_median", "nuc_frac", "biii_frac", "focus", "focus_plate_median", "tdp_nc",
                   "biii_nc", "sat_DAPI", "sat_BIII", "sat_TDP-43", "qc_reason", "qc_pass", "n_tiles_kept"]
    fields_out = z[fields_cols].rename(columns={"neuron_type": "div_table"})
    summary = pd.DataFrame({"item": [
        "fields", "fields_pass_qc", "tiles_total", "tiles_kept", "plates", "control_donors_main",
        "als_donors_main", "new_lines", "fields_per_set", "projection_file", "tile_file", "tile_size",
        "planted_blur_flagged", "planted_background_flagged", "planted_noise_passing"],
        "value": [len(z), int(z["qc_pass"].sum()), len(tiles_df), n_kept, z["plate"].nunique(),
                  n_ctrl, n_als, ", ".join(newl),
                  ", ".join(f"{k} {v}" for k, v in z.groupby("set").size().items()), str(PROJ), str(TILES),
                  f"{TILE_SRC} px crops resized to {TILE} px, {GRID * GRID} per field",
                  rate.get("blurred_dapi", 0), rate.get("background_only", 0), rate.get("added_noise", 0)]})
    write_xlsx(XLSX, {
        "Summary": summary, "Donor_map": donor_tab, "Fields": fields_out, "Tiles": tiles_df,
        "Plate_scaling": scal, "QC_planted": planted,
        "IDR_not_used": left_out.rename(columns={"line": "cell_line"}),
        "Fig1_data": pd.DataFrame(ex_rows),
        "Fig2_data": cnt.merge(tot[["group", "donor"]].reset_index(), on="cell_line")})
    log(f"Wrote {XLSX}")
    log(f"Done: {int(z['qc_pass'].sum())}/{len(z)} fields pass QC, {n_kept} tiles kept")
    n = {s: sum(1 for g in LEDGER if g[1] == s) for s in ("PASS", "WARN", "FAIL")}
    log(f"Guardrails: {n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL")


if __name__ == "__main__":
    main()
