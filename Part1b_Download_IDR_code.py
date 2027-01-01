#!/usr/bin/env python3
# =============================================================================
# Part1b_Download_IDR_code.py
# Purpose : Download the wells that the Zenodo subset leaves out, from the IDR
#           idr0112 FTP site over HTTPS: the isogenic corrected line (plate P16,
#           wells B5 and C5) and the untreated and osmotic-stress TDP-43 wells
#           of plate P03 (stress positive control; this plate has no tubulin
#           stain). Two middle z-planes; DAPI, BIII (where stained) and TDP-43.
# Usage   : python Part1b_Download_IDR_code.py list    (reads the folder listings)
#           python Part1b_Download_IDR_code.py fetch   (downloads; rerun to resume)
# Outputs : Part1b/Part1b_MN_IDR_download.xlsx, Part1b/Part1b_MN_log.txt,
#           Part1b/Part1b_MN_guardrails_list.txt, Part1b/Part1b_MN_guardrails_fetch.txt,
#           data/annotations_idr_extra.csv, data/raw/idr_extra/
# =============================================================================
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
import tifffile
from openpyxl.styles import Border, Font

BASE = os.environ.get("MN_IDR_BASE",
                      "https://ftp.ebi.ac.uk/pub/databases/IDR/idr0112-verzat-motorneurons/20210526-ftp")
ROOT = Path(os.environ.get("MN_ROOT", Path.home() / "PyTorch_iPSC_MN_ALS"))
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "Part1b"
ZEN_ANNOT = DATA / "annotations_fluoMNs_subset.csv"
IDR_CSV = DATA / "idr0112-screenA-annotation.csv"
IDR_URL = ("https://raw.githubusercontent.com/IDR/idr0112-verzat-motorneurons/"
           "28f36b62209a308f47bea38f19412eba98d8f451/screenA/idr0112-screenA-annotation.csv")
EXTRA_ANNOT = DATA / "annotations_idr_extra.csv"
XLSX = OUT / "Part1b_MN_IDR_download.xlsx"
TARGETS = [
    {"plate": "P16", "lines": ["MUT_ISOGENIC"], "treatments": ["untreated"], "set": "isogenic"},
    {"plate": "P03", "lines": ["CTRL1", "CTRL2", "CTRL3", "MUT1", "MUT2", "MUT3", "MUT4"],
     "treatments": ["untreated", "osmotic stress"], "set": "stress_plate"},
]
KEEP_CHANNELS = ["DAPI", "BIII", "TDP-43"]
TARGET_NAME = {"DNA": "DAPI", "tubulin": "BIII"}
N_PLANES_KEEP = 2
EST_BYTES = 2332974
N_WORKERS = int(os.environ.get("MN_WORKERS", "4"))
MAX_TRIES = 60
TIMEOUT = (20, 180)
PROGRESS_SEC = 30
NAME_RE = re.compile(r"^(\d{3})(\d{3})-(\d+)-(\d{3})(\d{3})(\d{3})\.tiff?$", re.IGNORECASE)
HREF_RE = re.compile(r'href="([^"?/]+\.tiff?)"', re.IGNORECASE)

OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "Part1b_MN_log.txt", "a", encoding="utf-8")
LEDGER = []
MODE = sys.argv[1] if len(sys.argv) > 1 else "none"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def guard(gid, status, msg):
    LEDGER.append((gid, status, msg))
    log(f"{gid} {status}: {msg}")
    with open(OUT / f"Part1b_MN_guardrails_{MODE}.txt", "w", encoding="utf-8") as f:
        for g, s, m in LEDGER:
            f.write(f"{g}\t{s}\t{m}\n")
        n = {k: sum(1 for x in LEDGER if x[1] == k) for k in ("PASS", "WARN", "FAIL")}
        f.write(f"SUMMARY\t{n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL\n")
    if status == "FAIL":
        log("Stopping after FAIL.")
        sys.exit(1)


def write_xlsx(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.border = Border()
            ws.freeze_panes = "A2"


# ---- HTTP with retries -------------------------------------------------------
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers.update({"User-Agent": "Part1b-downloader", "Accept-Encoding": "identity"})
    return _local.s


def get(url, stream=False):
    last = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            r = session().get(url, timeout=TIMEOUT, stream=stream)
            if r.status_code == 200:
                return r
            r.close()
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", "60"))
                log(f"Server asked to slow down (429); waiting {wait} s")
                time.sleep(wait)
                continue
            if r.status_code == 404:
                raise FileNotFoundError(f"HTTP 404 for {url}")
            raise IOError(f"HTTP {r.status_code}")
        except FileNotFoundError:
            raise
        except Exception as e:
            last = e
            time.sleep(min(60, 3 * attempt))
    raise IOError(f"{url} failed after {MAX_TRIES} tries: {last}")


def middle_planes(n):
    centre = (n + 1) / 2
    return sorted(sorted(range(1, n + 1), key=lambda p: (abs(p - centre), p))[:N_PLANES_KEEP])


def channel_names(s):
    out = []
    for part in str(s).split(","):
        target = part.split(":")[-1].strip()
        out.append(TARGET_NAME.get(target, target))
    return out


def load_idr():
    if not IDR_CSV.exists():
        IDR_CSV.write_bytes(get(IDR_URL).content)
    return pd.read_csv(IDR_CSV).rename(columns={
        "Characteristics [Cell Line Designation]": "line", "Characteristics [Diagnosis]": "dx",
        "Characteristics [Motor Neuron DIV]": "div", "Experimental Condition [Treatment Description]": "trt",
        "Comment [Quality Control Comments]": "qc", "Comment [Publication Screen Name]": "screen"})


# ---- list mode -----------------------------------------------------------------
def do_list():
    idr = load_idr()
    idr["row"] = idr["Well"].str[0].map(lambda c: ord(c.upper()) - 64)
    idr["col"] = idr["Well"].str[1:].astype(int)
    parts, missing_all = [], []
    for t in TARGETS:
        s = idr[(idr["Plate"] == t["plate"]) & idr["line"].isin(t["lines"]) & idr["trt"].isin(t["treatments"])
                & idr["Channels"].astype(str).str.contains("TDP-43")].copy()
        s["set"] = t["set"]
        parts.append(s)
        missing = [(ln, tr) for ln in t["lines"] for tr in t["treatments"]
                   if not ((s["line"] == ln) & (s["trt"] == tr)).any()]
        log(f"{t['plate']}: {len(s)} target wells; line and treatment pairs without wells: {missing or 'none'}")
        missing_all.extend(f"{t['plate']} {ln} {tr}" for ln, tr in missing)
    wells = pd.concat(parts, ignore_index=True)
    flagged = wells[wells["qc"].notna()]
    wells = wells[wells["qc"].isna()]
    status = "FAIL" if missing_all or not len(wells) else ("WARN" if len(flagged) else "PASS")
    guard("GR-P1B-01", status,
          f"{len(wells)} target wells in the IDR annotation "
          + ", ".join(f"{p}: {n}" for p, n in wells.groupby("Plate").size().items())
          + f"; target line and treatment pairs without wells: {missing_all or 'none'}"
          + f"; wells with IDR QC comments left out: {len(flagged)}")

    if not ZEN_ANNOT.exists():
        guard("GR-P1B-02", "FAIL", f"{ZEN_ANNOT} not found; run Part1a_Download_code.py list first")
    zen = pd.read_csv(ZEN_ANNOT)
    zen["Well"] = zen["well_row"].map(lambda r: chr(64 + int(r))) + zen["well_col"].astype(str)
    zw = zen.drop_duplicates(["plate", "Well"]).merge(idr[["Plate", "Well", "Channels"]],
                                                      left_on=["plate", "Well"], right_on=["Plate", "Well"])
    agree = zw.apply(lambda r: channel_names(r["Channels"]) == [r[f"channel_{k}"] for k in range(1, 5)], axis=1)
    guard("GR-P1B-02", "PASS" if len(zw) and agree.all() else "FAIL",
          f"the IDR channel order equals the Zenodo channel_1..4 order in {int(agree.sum())}/{len(zw)} wells "
          f"of the Zenodo plates; the same IDR order is used for the extra wells")

    listing, n_names = [], 0
    for (plate, screen), _ in wells.groupby(["Plate", "screen"]):
        folder = f"{screen.replace('Screen ', 'screen')}/P{int(plate[1:])}"
        try:
            html = get(f"{BASE}/{folder}/").text
        except Exception as e:
            guard("GR-P1B-03", "FAIL", f"could not read the folder listing {BASE}/{folder}/: {e}")
        names = sorted(set(HREF_RE.findall(html)))
        n_names += len(names)
        log(f"Listing {folder}: {len(names)} image files")
        for nm in names:
            m = NAME_RE.match(nm)
            listing.append({"plate": plate, "folder": folder, "name": nm, "ok": bool(m),
                            **({k: int(v) for k, v in zip(["row", "col", "fov", "tp", "plane", "ch"], m.groups())}
                               if m else {})})
    lst = pd.DataFrame(listing)
    guard("GR-P1B-03", "PASS" if n_names else "FAIL",
          f"{n_names} image files listed in {lst['folder'].nunique() if n_names else 0} plate folders")
    frac = lst["ok"].mean() if n_names else 0
    tps = sorted(lst.loc[lst["ok"], "tp"].astype(int).unique().tolist()) if "tp" in lst.columns else []
    guard("GR-P1B-04", "PASS" if frac > 0.95 and tps == [1] else "FAIL",
          f"{frac:.1%} of names match RRRCCC-F-TTTPPPCCC.tif; time point codes {tps}")
    lst = lst[lst["ok"]].copy()
    num = ["row", "col", "fov", "tp", "plane", "ch"]
    lst[num] = lst[num].astype(int)

    m = lst.merge(wells[["Plate", "row", "col", "Well", "line", "dx", "div", "trt", "screen", "Channels", "set"]],
                  left_on=["plate", "row", "col"], right_on=["Plate", "row", "col"])
    per_field = m.groupby(["plate", "Well", "fov"]).agg(n_planes=("plane", "nunique"), n_ch=("ch", "nunique"),
                                                        max_plane=("plane", "max"), max_ch=("ch", "max"),
                                                        n_files=("name", "size"),
                                                        channels=("Channels", "first")).reset_index()
    per_field["n_ch_idr"] = per_field["channels"].map(lambda s: len(channel_names(s)))
    full = ((per_field["n_ch"] == per_field["n_ch_idr"]) & (per_field["max_ch"] == per_field["n_ch"])
            & (per_field["max_plane"] == per_field["n_planes"])
            & (per_field["n_files"] == per_field["n_ch"] * per_field["n_planes"]))
    wells_found = m.groupby("plate")["Well"].nunique()
    wells_expected = wells.groupby("Plate")["Well"].nunique()
    all_wells = wells_found.reindex(wells_expected.index).fillna(0).eq(wells_expected).all()
    fields_per_well = per_field.groupby(["plate", "Well"]).size()
    guard("GR-P1B-05", "PASS" if all_wells and full.all() else ("WARN" if all_wells and full.mean() > 0.95 else "FAIL"),
          f"target wells found in the listings: { {k: int(v) for k, v in wells_found.items()} } of "
          f"{ {k: int(v) for k, v in wells_expected.items()} }; fields per well "
          f"{fields_per_well.min()}-{fields_per_well.max()}; planes per field {sorted(per_field['n_planes'].unique().tolist())}; "
          f"{full.mean():.1%} of {len(per_field)} fields have every channel and plane")
    per_field = per_field[full]

    rows, ann = [], []
    for r in per_field.itertuples():
        w = wells[(wells["Plate"] == r.plate) & (wells["Well"] == r.Well)].iloc[0]
        names = channel_names(w["Channels"])
        expname = w["screen"].replace("Screen ", "screen")
        als = {"Healthy": "control", "Amyotrophic Lateral Sclerosis": "als"}.get(w["dx"], "isogenic")
        ann.append({"experiment": expname, "plate": r.plate, "neuron_type": w["div"], "condition": w["trt"],
                    "stress_label": "no_stress" if w["trt"] == "untreated" else w["trt"].replace(" ", "_"),
                    "cell_line": w["line"], "als_label": als, "well_row": int(w["row"]), "well_col": int(w["col"]),
                    "number_of_channels": len(names),
                    **{f"channel_{k}": (names[k - 1] if k <= len(names) else "") for k in range(1, 5)},
                    "fov": int(r.fov), "number_of_planes": int(r.n_planes), "exclude": "no",
                    "source": "idr_extra", "set": w["set"]})
        for c, nm in enumerate(names, 1):
            if nm not in KEEP_CHANNELS:
                continue
            for pl in middle_planes(int(r.n_planes)):
                fname = f"{int(w['row']):03d}{int(w['col']):03d}-{int(r.fov)}-001{pl:03d}{c:03d}.tif"
                folder = f"{expname}/P{int(r.plate[1:])}"
                rows.append({"url": f"{BASE}/{folder}/{fname}", "member": f"idr_extra/{expname}/{r.plate}/{fname}",
                             "experiment": expname, "plate": r.plate, "row": int(w["row"]), "col": int(w["col"]),
                             "fov": int(r.fov), "plane": pl, "ch": c, "channel_name": nm, "cell_line": w["line"],
                             "condition": w["trt"], "set": w["set"]})
    sel = pd.DataFrame(rows)
    listed = set(lst["folder"] + "/" + lst["name"])
    in_list = sel["url"].str.replace(BASE + "/", "", regex=False).isin(listed)
    gb = len(sel) * EST_BYTES / 1e9
    guard("GR-P1B-06", "PASS" if len(sel) and in_list.all() else "FAIL",
          f"selected {len(sel)} files from {len(ann)} fields (about {gb:.2f} GB); "
          f"{int(in_list.sum())}/{len(sel)} are in the folder listings; per set: "
          + ", ".join(f"{k} {v} fields" for k, v in pd.DataFrame(ann).groupby("set").size().items()))
    for mbps in (0.3, 1.0):
        log(f"Estimated download time at {mbps} MB/s: {gb * 1000 / mbps / 3600:.1f} h")
    pd.DataFrame(ann).to_csv(EXTRA_ANNOT, index=False)
    log(f"Wrote {EXTRA_ANNOT}")
    summ = pd.DataFrame({"item": ["source", "target_wells", "fields", "selected_files", "estimated_GB",
                                  "channels_kept", "planes_kept"],
                         "value": [BASE, len(wells), len(ann), len(sel), round(gb, 3),
                                   ", ".join(KEEP_CHANNELS) + " (BIII only where stained)",
                                   f"{N_PLANES_KEEP} middle planes"]})
    write_xlsx(XLSX, {"Summary": summ,
                      "Target_wells": wells[["Plate", "Well", "line", "dx", "div", "trt", "Channels", "set"]],
                      "Listing": m.drop(columns=["Plate", "ok"]), "Selected": sel})
    log(f"Wrote {XLSX}")


# ---- fetch mode --------------------------------------------------------------
def fetch_one(r):
    dest = RAW / r["member"]
    if dest.exists():
        return "skip", 0
    resp = get(r["url"], stream=True)
    expect = int(resp.headers.get("Content-Length", "-1"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    n = 0
    try:
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)
                n += len(chunk)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        resp.close()
    if expect >= 0 and n != expect:
        tmp.unlink(missing_ok=True)
        raise IOError(f"short read for {r['member']}: {n} of {expect} bytes")
    tmp.replace(dest)
    return "ok", n


def fetch_with_retry(r):
    last = None
    for attempt in range(1, 6):
        try:
            return fetch_one(r)
        except FileNotFoundError:
            raise
        except Exception as e:
            last = e
            time.sleep(min(60, 5 * attempt))
    raise IOError(f"{r['member']} failed: {last}")


def readable(p):
    try:
        a = tifffile.imread(p)
        return a.shape == (1080, 1080) and str(a.dtype) == "uint16"
    except Exception:
        return False


def do_fetch():
    if not XLSX.exists():
        log("Run 'list' first.")
        sys.exit(1)
    sel = pd.read_excel(XLSX, sheet_name="Selected")
    total = len(sel)
    have = sel["member"].map(lambda m: (RAW / m).exists())
    todo_gb = (~have).sum() * EST_BYTES / 1e9
    log(f"{total} files selected; {int(have.sum())} already present; about {todo_gb:.2f} GB to fetch "
        f"with {N_WORKERS} parallel connections")
    state = {"done": 0, "skip": 0, "bytes": 0, "fail": []}
    lock, t0, stop = threading.Lock(), time.time(), threading.Event()

    def progress():
        while not stop.wait(PROGRESS_SEC):
            with lock:
                el = time.time() - t0
                mbps = state["bytes"] / 1e6 / max(el, 1)
                left_gb = max(0.0, todo_gb - state["bytes"] / 1e9)
                eta = (left_gb * 1000 / mbps / 3600) if mbps > 0 else float("nan")
                log(f"{state['done'] + state['skip']}/{total} files | {state['bytes'] / 1e9:.2f} GB new | "
                    f"{mbps:.2f} MB/s | about {eta:.1f} h left | failures {len(state['fail'])}")

    th = threading.Thread(target=progress, daemon=True)
    th.start()
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(fetch_with_retry, r): r["member"] for _, r in sel.iterrows()}
        for f in as_completed(futs):
            try:
                kind, nb = f.result()
                with lock:
                    state["skip" if kind == "skip" else "done"] += 1
                    state["bytes"] += nb
            except Exception as e:
                with lock:
                    state["fail"].append((futs[f], str(e)))
    stop.set()
    log(f"Downloaded {state['done']} new, skipped {state['skip']} already present, "
        f"{len(state['fail'])} failed, in {(time.time() - t0) / 3600:.2f} h")
    for name, err in state["fail"][:20]:
        log(f"  failed: {name}: {err}")
    present = sel["member"].map(lambda m: (RAW / m).exists())
    ok = sel.loc[present, "member"].map(lambda m: readable(RAW / m))
    bad = sel.loc[present, "member"][~ok].tolist()
    for b in bad:
        (RAW / b).unlink()
    n_ok = int(ok.sum())
    guard("GR-P1B-07", "PASS" if n_ok == total else "FAIL",
          f"{n_ok}/{total} selected files present and readable as 1080x1080 uint16"
          + (f"; {len(bad)} unreadable files deleted" if bad else "")
          + ("" if n_ok == total else " (rerun 'fetch' to resume)"))


if __name__ == "__main__":
    if MODE == "list":
        do_list()
    elif MODE == "fetch":
        do_fetch()
    else:
        print("Usage: python Part1b_Download_IDR_code.py list | fetch")
        sys.exit(1)
