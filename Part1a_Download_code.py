#!/usr/bin/env python3
# =============================================================================
# Part1a_Download_code.py
# Purpose : Download the annotation table of Zenodo record 4664177, list the
#           Zenodo zip remotely, and download only the images used in this study
#           (DAPI, BIII, TDP-43; two middle z-planes; fields not marked exclude),
#           with retries and resume.
# Usage   : python Part1a_Download_code.py list    (annotation table and zip index)
#           python Part1a_Download_code.py fetch   (downloads the selected files)
# Outputs : data/annotations_fluoMNs_subset.csv, Part1a/Part1a_MN_download.xlsx,
#           Part1a/Part1a_MN_log.txt, Part1a/Part1a_MN_guardrails_list.txt,
#           Part1a/Part1a_MN_guardrails_fetch.txt, data/raw/<zip member paths>
# =============================================================================
import io
import os
import re
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

URL = os.environ.get("MN_URL", "https://zenodo.org/records/4664177/files/fluoMNs_subset.zip?download=1")
ANNOT_URL = os.environ.get("MN_ANNOT_URL",
                           "https://zenodo.org/records/4664177/files/annotations_fluoMNs_subset.csv?download=1")
ROOT = Path(os.environ.get("MN_ROOT", Path.home() / "PyTorch_iPSC_MN_ALS"))
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "Part1a"
ANNOT = DATA / "annotations_fluoMNs_subset.csv"
XLSX = OUT / "Part1a_MN_download.xlsx"
KEEP_CHANNELS = ["DAPI", "BIII", "TDP-43"]
N_PLANES_KEEP = 2
N_WORKERS = int(os.environ.get("MN_WORKERS", "4"))
MAX_TRIES = 60
TIMEOUT = (20, 180)
PROGRESS_SEC = 30
NAME_RE = re.compile(r"(\d{3})(\d{3})-(\d+)-(\d{3})(\d{3})(\d{3})\.tiff?$", re.IGNORECASE)

OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "Part1a_MN_log.txt", "a", encoding="utf-8")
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
    with open(OUT / f"Part1a_MN_guardrails_{MODE}.txt", "w", encoding="utf-8") as f:
        for g, s, m in LEDGER:
            f.write(f"{g}\t{s}\t{m}\n")
        n = {k: sum(1 for x in LEDGER if x[1] == k) for k in ("PASS", "WARN", "FAIL")}
        f.write(f"SUMMARY\t{n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL\n")
    if status == "FAIL":
        log("Stopping after FAIL.")
        sys.exit(1)


# ---- HTTP range requests with retries ---------------------------------------
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "Part1a-downloader"
    return _local.s


def get_range(start, end):
    last = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            r = session().get(URL, headers={"Range": f"bytes={start}-{end}"},
                              timeout=TIMEOUT, allow_redirects=True)
            if r.status_code == 206:
                b = r.content
                if len(b) == end - start + 1:
                    return b, r.headers
                raise IOError(f"short read {len(b)} of {end - start + 1} bytes")
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", "60"))
                log(f"Server asked to slow down (429); waiting {wait} s")
                time.sleep(wait)
                continue
            if r.status_code == 200:
                raise IOError("server ignored the Range header (HTTP 200)")
            raise IOError(f"HTTP {r.status_code}")
        except Exception as e:
            last = e
            time.sleep(min(60, 3 * attempt))
    raise IOError(f"bytes {start}-{end} failed after {MAX_TRIES} tries: {last}")


def remote_size():
    _, h = get_range(0, 0)
    cr = h.get("Content-Range", "")
    m = re.search(r"/(\d+)$", cr)
    if not m:
        raise IOError(f"no total size in Content-Range: {cr!r}")
    return int(m.group(1))


class RemoteFile(io.RawIOBase):
    def __init__(self, size, block=1 << 20):
        self.size, self.pos, self.block, self.cache = size, 0, block, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out, p, end = bytearray(), self.pos, self.pos + n
        while p < end:
            bi = p // self.block
            if bi not in self.cache:
                s = bi * self.block
                self.cache[bi] = get_range(s, min(self.size, s + self.block) - 1)[0]
            blk, o = self.cache[bi], p - bi * self.block
            take = min(end - p, len(blk) - o)
            out += blk[o:o + take]
            p += take
        self.pos = end
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def fetch_annotation():
    if ANNOT.exists():
        return "already present"
    last = None
    for attempt in range(1, 6):
        try:
            r = session().get(ANNOT_URL, timeout=TIMEOUT, allow_redirects=True)
            head = r.content[:200].decode("utf-8", "replace")
            if r.status_code == 200 and head.startswith("experiment,") and ",plate," in head:
                tmp = ANNOT.with_name(ANNOT.name + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(ANNOT)
                return f"downloaded from Zenodo ({len(r.content)} bytes)"
            last = f"HTTP {r.status_code}, content starts {head[:40]!r}"
        except Exception as e:
            last = e
        time.sleep(3 * attempt)
    return f"download failed: {last}"


# ---- list mode ---------------------------------------------------------------
def middle_planes(n):
    centre = (n + 1) / 2
    return sorted(sorted(range(1, n + 1), key=lambda p: (abs(p - centre), p))[:N_PLANES_KEEP])


def do_list():
    log(f"URL: {URL}")
    size = remote_size()
    log(f"Remote zip size: {size / 1e9:.2f} GB")
    zf = zipfile.ZipFile(RemoteFile(size))
    allrows = [(i.filename, i.compress_type, i.compress_size, i.file_size, i.header_offset)
               for i in zf.infolist() if not i.is_dir()]
    lst = pd.DataFrame(allrows, columns=["member", "method", "compressed_bytes", "bytes", "offset"])
    base = lst["member"].str.split("/").str[-1]
    junk = lst["member"].str.startswith("__MACOSX/") | base.str.startswith("._") | (base == ".DS_Store")
    lst = lst[~junk].reset_index(drop=True)
    with pd.ExcelWriter(XLSX) as xw:
        lst.to_excel(xw, sheet_name="Zip_listing", index=False)
    guard("GR-P1A-01", "PASS" if len(lst) else "FAIL",
          f"{len(lst)} image files in the zip index ({int(junk.sum())} Mac system files ignored)")
    folders = lst["member"].str.rsplit("/", n=1).str[0].value_counts()
    log(f"{len(folders)} folders; first 10: " + " | ".join(folders.index[:10]))
    sample = pd.concat([lst["member"].head(20), lst["member"].sample(min(20, len(lst)), random_state=735921)])
    log("Sample file names:\n  " + "\n  ".join(sample))

    ext = lst["member"].str.extract(NAME_RE)
    ext.columns = ["row", "col", "fov", "tp", "a", "b"]
    ok = ext.notna().all(axis=1)
    frac = ok.mean()
    guard("GR-P1A-02", "PASS" if frac > 0.95 else "FAIL",
          f"{frac:.1%} of names match RRRCCC-F-TTTxxxyyy.tif (well row and column, field, then three 3-digit codes)")
    lst = pd.concat([lst, ext.astype(float).astype("Int64")], axis=1)
    tps = sorted(lst["tp"].dropna().unique().tolist())
    log(f"First 3-digit code values: {tps} (expected a single time point)")

    got = fetch_annotation()
    if not ANNOT.exists():
        guard("GR-P1A-03", "FAIL", f"annotation table {ANNOT.name} {got}; download it from Zenodo record 4664177 "
              f"into {DATA}")
    ann = pd.read_csv(ANNOT)
    guard("GR-P1A-03", "PASS" if len(ann) > 0 else "FAIL",
          f"{len(ann)} fields in the annotation table ({ANNOT.name} {got})")

    def find_tok(member, toks):
        hits = [t for t in toks if re.search(rf"(^|[/_\-]){re.escape(t)}([/_\-]|$)", member)]
        return hits[0] if len(hits) == 1 else None

    screens = sorted(ann["experiment"].astype(str).unique())
    plates = sorted(ann["plate"].astype(str).unique())
    lst["experiment"] = lst["member"].map(lambda x: find_tok(x, screens))
    lst["plate"] = lst["member"].map(lambda x: find_tok(x, plates))
    frac_sp = (lst["experiment"].notna() & lst["plate"].notna() & ok).mean()
    guard("GR-P1A-04", "PASS" if frac_sp > 0.95 else "FAIL",
          f"{frac_sp:.1%} of files map to a screen and plate named in the annotation table")

    key = ["experiment", "plate", "row", "col", "fov"]
    ann2 = ann.rename(columns={"well_row": "row", "well_col": "col"})
    for c in ["row", "col", "fov"]:
        ann2[c] = ann2[c].astype("Int64")
    mx = lst.groupby(key)[["a", "b"]].max().reset_index().merge(ann2, on=key)
    pl, ch = mx["number_of_planes"].astype(int), mx["number_of_channels"].astype(int)
    fit_ab = ((mx["a"] == pl) & (mx["b"] == ch)).mean()
    fit_ba = ((mx["b"] == pl) & (mx["a"] == ch)).mean()
    plane_first = fit_ab >= fit_ba
    best = max(fit_ab, fit_ba)
    status = "FAIL" if best < 0.95 else ("WARN" if fit_ab == fit_ba else "PASS")
    guard("GR-P1A-05", status,
          f"order of the last two codes: {'plane then channel' if plane_first else 'channel then plane'} "
          f"(fits {fit_ab:.1%} vs {fit_ba:.1%} of fields by the number of planes and channels in the table)")
    lst["plane"] = lst["a"] if plane_first else lst["b"]
    lst["ch"] = lst["b"] if plane_first else lst["a"]

    m = lst.merge(ann2, on=key, how="inner")
    per_field = m.groupby(key).size().rename("n_files").reset_index().merge(ann2, on=key)
    expect = per_field["number_of_channels"] * per_field["number_of_planes"]
    frac_full = (per_field["n_files"] == expect).mean()
    guard("GR-P1A-06", "PASS" if frac_full > 0.95 else "WARN",
          f"{frac_full:.1%} of fields have channels x planes files ({len(per_field)} of {len(ann)} fields found)")

    m = m[m["exclude"].astype(str).str.lower() == "no"].copy()
    chname = m.apply(lambda r: r.get(f"channel_{int(r['ch'])}", None), axis=1)
    m["channel_name"] = chname
    keep_ch = m["channel_name"].isin(KEEP_CHANNELS)
    keep_pl = m.apply(lambda r: int(r["plane"]) in middle_planes(int(r["number_of_planes"])), axis=1)
    sel = m[keep_ch & keep_pl].copy()
    n_fields = sel.groupby(key).ngroups
    gb = sel["compressed_bytes"].sum() / 1e9
    guard("GR-P1A-07", "PASS" if len(sel) > 0 else "FAIL",
          f"selected {len(sel)} files from {n_fields} fields ({gb:.2f} GB, "
          f"{gb / (size / 1e9):.0%} of the zip)")
    for mbps in (0.3, 1.0):
        log(f"Estimated download time at {mbps} MB/s: {gb * 1000 / mbps / 3600:.1f} h")

    summ = pd.DataFrame({"item": ["zip_bytes", "files_in_zip", "fields_in_annotation", "selected_files",
                                  "selected_fields", "selected_GB", "channels_kept", "planes_kept"],
                         "value": [size, len(lst), len(ann), len(sel), n_fields, round(gb, 3),
                                   ", ".join(KEEP_CHANNELS), f"{N_PLANES_KEEP} middle planes"]})
    with pd.ExcelWriter(XLSX) as xw:
        summ.to_excel(xw, sheet_name="Summary", index=False)
        lst.to_excel(xw, sheet_name="Zip_listing", index=False)
        sel[["member", "method", "compressed_bytes", "bytes", "offset", "experiment", "plate",
             "row", "col", "fov", "plane", "ch", "channel_name", "cell_line", "condition"]
            ].to_excel(xw, sheet_name="Selected", index=False)
    log(f"Wrote {XLSX}")


# ---- fetch mode --------------------------------------------------------------
def fetch_member(r):
    dest = RAW / r["member"]
    if dest.exists() and dest.stat().st_size == int(r["bytes"]):
        return "skip", 0
    off, csize, nlen = int(r["offset"]), int(r["compressed_bytes"]), len(r["member"].encode())
    span = 30 + nlen + 1024 + csize
    buf, _ = get_range(off, off + span - 1)
    sig, _, _, method, _, _, _, _, _, n_len, x_len = struct.unpack("<IHHHHHIIIHH", buf[:30])
    if sig != 0x04034B50:
        raise IOError(f"bad local header for {r['member']}")
    ds = 30 + n_len + x_len
    if ds + csize > len(buf):
        buf += get_range(off + len(buf), off + ds + csize - 1)[0]
    data = buf[ds:ds + csize]
    if method == 8:
        d = zlib.decompressobj(-15)
        data = d.decompress(data) + d.flush()
    elif method != 0:
        raise IOError(f"unsupported compression method {method}")
    if len(data) != int(r["bytes"]):
        raise IOError(f"size mismatch for {r['member']}: {len(data)} vs {r['bytes']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return "ok", csize


def do_fetch():
    if not XLSX.exists():
        log("Run 'list' first.")
        sys.exit(1)
    sel = pd.read_excel(XLSX, sheet_name="Selected")
    total = len(sel)
    have = sel.apply(lambda r: (RAW / r["member"]).exists()
                     and (RAW / r["member"]).stat().st_size == int(r["bytes"]), axis=1)
    todo_gb = sel.loc[~have, "compressed_bytes"].sum() / 1e9
    log(f"{total} files selected; {int(have.sum())} already present; "
        f"{todo_gb:.2f} GB to fetch with {N_WORKERS} parallel connections")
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
        futs = {ex.submit(fetch_member, r): r["member"] for _, r in sel.iterrows()}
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
    present = sum(1 for _, r in sel.iterrows()
                  if (RAW / r["member"]).exists() and (RAW / r["member"]).stat().st_size == int(r["bytes"]))
    log(f"Downloaded {state['done']} new, skipped {state['skip']} already present, "
        f"{len(state['fail'])} failed, in {(time.time() - t0) / 3600:.2f} h")
    for name, err in state["fail"][:20]:
        log(f"  failed: {name}: {err}")
    guard("GR-P1A-08", "PASS" if present == total else "FAIL",
          f"{present}/{total} selected files present with the expected size"
          + ("" if present == total else " (rerun 'fetch' to resume)"))


if __name__ == "__main__":
    if MODE == "list":
        do_list()
    elif MODE == "fetch":
        do_fetch()
    else:
        print("Usage: python Part1a_Download_code.py list | fetch")
        sys.exit(1)
