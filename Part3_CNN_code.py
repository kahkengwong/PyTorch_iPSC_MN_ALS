#!/usr/bin/env python3
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Part3_CNN_code.py
# Fine-tuned ResNet18 and a linear probe on frozen ResNet18 features, tested
# with random and donor splits and controls.
# Usage  : python Part3_CNN_code.py
# Outputs: Part3/ (log, guardrails, workbook, figures),
#          data/Part3_MN_field_embeddings.npy
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
import copy
import itertools
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet18_Weights, resnet18
from skimage.transform import resize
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
from matplotlib.ticker import MaxNLocator
from openpyxl.styles import Border, Font
try:
    import resource
except ImportError:
    resource = None

# ---- settings ----------------------------------------------------------------
ROOT = Path(os.environ.get("MN_ROOT", Path(__file__).resolve().parent))
DATA = ROOT / "data"
OUT = ROOT / "Part3"
P1C_XLSX = ROOT / "Part1c" / "Part1c_MN_data.xlsx"
P1C_GUARD = ROOT / "Part1c" / "Part1c_MN_guardrails.txt"
P2_XLSX = ROOT / "Part2" / "Part2_MN_features.xlsx"
P2_GUARD = ROOT / "Part2" / "Part2_MN_guardrails.txt"
TILES = DATA / "Part1c_MN_tiles_uint8.npy"
PROJ = DATA / "Part1c_MN_proj_uint16.npy"
EMB = DATA / "Part3_MN_field_embeddings.npy"
XLSX = OUT / "Part3_MN_cnn.xlsx"

GRID, TILE_SRC, TILE = 4, 270, 224
EPOCHS = 8
BATCH = 128
EVAL_BATCH = 512
IMG_SIZE = 224
PRETRAINED = True
LR_BACKBONE, LR_HEAD, WEIGHT_DECAY = 1e-4, 1e-3, 1e-4
PLANT_SIGMA = 2.0
N_CHECK = 48
C_REG = 1.0
N_FOLDS = 5
SEED_SPLIT, SEED_CNN, SEED_CTRL = 735921, 482617, 908213
SEEDS_EXTRA = (381998, 681940)
NEG_MAX = 0.65
PRESPEC = {"EPOCHS": 8, "BATCH": 128, "IMG_SIZE": 224, "PRETRAINED": True, "PLANT_SIGMA": 2.0}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CHANNELS = ["DAPI", "BIII", "TDP-43"]
COL = {"control": "#2166AC", "als": "#7B3294", "isogenic": "#E08214", "main": "#4D4D4D", "ctrl": "#969696",
       "tile": "#B2182B", "field": "#EF8A62", "well": "#878787", "donor": "#4D4D4D"}
SPLIT_NAME = {"tile": "Random tile split", "field": "Random field split", "well": "Random well split",
              "donor": "Donor split"}

LEDGER = []
LOGF = None
CONV = [0]
DEV = torch.device("cpu")
T = None
BASE = None
FITS, EPOCH_ROWS = [], []
PLAN = {"total": 0, "done": 0, "t0": 0.0}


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
    with open(OUT / "Part3_MN_guardrails.txt", "w", encoding="utf-8") as f:
        for g in LEDGER:
            f.write("\t".join(g) + "\n")
        f.write(f"SUMMARY\t{n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL\n")
    if status == "FAIL":
        log("Stopping after FAIL.")
        sys.exit(1)


def attempt(gid, fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except Exception as e:
        if LOGF:
            LOGF.write(traceback.format_exc())
        guard(gid, "FAIL", f"{type(e).__name__}: {e}")


def n_fail(path):
    summ = [ln for ln in path.read_text().splitlines() if ln.startswith("SUMMARY")]
    return int(summ[-1].split("/")[-1].split()[0]) if summ else -1


# ---- data ------------------------------------------------------------------------
def load_tiles(tl, idx):
    arr = np.empty((len(idx), 3, TILE, TILE), np.uint8)
    t0 = last = time.time()
    for s in range(0, len(idx), 1024):
        arr[s:s + 1024] = tl[idx[s:s + 1024]]
        if time.time() - last >= 30:
            log(f"Loading tiles: {min(s + 1024, len(idx))}/{len(idx)} | {(time.time() - t0) / 60:.1f} min")
            last = time.time()
    if IMG_SIZE != TILE:
        small = np.empty((len(idx), 3, IMG_SIZE, IMG_SIZE), np.uint8)
        for s in range(0, len(idx), 1024):
            x = torch.from_numpy(arr[s:s + 1024]).float()
            small[s:s + 1024] = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="area").round().clamp(0, 255).byte()
        arr = small
    return arr


def plate_stats(scal):
    stats = {}
    for plate, g in scal.groupby("plate"):
        g = g.set_index("channel")
        st = {"lo": [], "hi": []}
        for c in CHANNELS:
            stained = bool(g.at[c, "stained"]) if c in g.index else False
            st["lo"].append(float(g.at[c, "lo_p0.5"]) if stained else 0.0)
            st["hi"].append(float(g.at[c, "hi_p99.8"]) if stained else 1.0)
        stats[plate] = st
    return stats


def tile_from_proj(proj, i, k, st, has_biii):
    img = proj[i].astype(np.float32)
    ty, tx = divmod(k, GRID)
    sl = (slice(ty * TILE_SRC, (ty + 1) * TILE_SRC), slice(tx * TILE_SRC, (tx + 1) * TILE_SRC))
    t = np.zeros((3, TILE, TILE), np.uint8)
    for c in range(3):
        if c == 1 and not has_biii:
            continue
        a = resize(img[c][sl], (TILE, TILE), order=1, anti_aliasing=True, preserve_range=True)
        t[c] = np.clip((a - st["lo"][c]) / (st["hi"][c] - st["lo"][c]) * 255, 0, 255).round()
    return t


def field_mean(tf, ts, fids):
    ts = np.asarray(ts, float)
    if not np.isfinite(ts).all():
        raise ValueError(f"{int((~np.isfinite(ts)).sum())} tiles have no score")
    s = pd.Series(ts).groupby(np.asarray(tf)).mean()
    return s.reindex(np.asarray(fids)).to_numpy(float)


def field_auc(y, s):
    m = np.isfinite(s)
    return roc_auc_score(y[m], s[m]), int((~m).sum())


def within_auc(y, s, g):
    per = {d: roc_auc_score(y[(g == d) & np.isfinite(s)], s[(g == d) & np.isfinite(s)]) for d in np.unique(g)
           if len(np.unique(y[(g == d) & np.isfinite(s)])) == 2}
    return (float(np.mean(list(per.values()))) if per else np.nan), per


# ---- CNN ---------------------------------------------------------------------------
class GlobalMean(nn.Module):
    def forward(self, x):
        return x.mean(dim=(2, 3), keepdim=True)


def pick_device():
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        return torch.device("cuda:0"), f"GPU {torch.cuda.get_device_name(0)} (using 1 of {n})"
    torch.set_num_threads(os.cpu_count() or 1)
    return torch.device("cpu"), f"CPU only, {torch.get_num_threads()} threads (no GPU found; this will be slow)"


def build_base():
    torch.manual_seed(SEED_CNN)
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if PRETRAINED else None)
    m.avgpool = GlobalMean()
    m.fc = nn.Linear(512, 1)
    state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    fz = copy.deepcopy(m)
    fz.fc = nn.Identity()
    return state, fz.to(DEV, memory_format=torch.channels_last).eval()


def new_model(seed=SEED_CNN):
    m = resnet18(weights=None)
    m.avgpool = GlobalMean()
    m.fc = nn.Linear(512, 1)
    m.load_state_dict(BASE)
    if seed != SEED_CNN:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            m.fc.reset_parameters()
    return m.to(DEV, memory_format=torch.channels_last)


def gauss_kernel(sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    xs = torch.arange(-r, r + 1, dtype=torch.float32)
    k1 = torch.exp(-xs ** 2 / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    return (k1[:, None] * k1[None, :])[None, None]


def blur(x):
    k = gauss_kernel(PLANT_SIGMA * IMG_SIZE / TILE).to(x.device)
    r = k.shape[-1] // 2
    return F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), k)


def d4(x, gen):
    code = torch.randint(0, 8, (x.shape[0],), generator=gen)
    for c in range(1, 8):
        idx = torch.nonzero(code == c).squeeze(1)
        if len(idx) == 0:
            continue
        idx = idx.to(x.device)
        xm = x[idx]
        if c % 2:
            xm = xm.flip(-1)
        if c // 2:
            xm = torch.rot90(xm, c // 2, dims=(2, 3))
        x[idx] = xm
    return x


def prep(rows, plant=None, gen=None):
    x = T[rows.to(T.device)].to(DEV, non_blocking=True).float().div_(255)
    if plant is not None:
        idx = torch.nonzero(plant[rows]).squeeze(1)
        if len(idx):
            idx = idx.to(DEV)
            x[idx, 0:1] = blur(x[idx, 0:1]).to(x.dtype)
    if gen is not None:
        x = d4(x, gen)
    mean = torch.tensor(IMAGENET_MEAN, device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=DEV).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def balanced_bce(out, y, w_pos, w_neg):
    return F.binary_cross_entropy_with_logits(out, y, weight=y * w_pos + (1 - y) * w_neg)


def autocast():
    return torch.autocast(device_type=DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda")


@torch.no_grad()
def predict(model, rows, plant=None):
    model.eval()
    rows = torch.tensor(np.asarray(rows, np.int64))
    out = []
    for s in range(0, len(rows), EVAL_BATCH):
        xb = prep(rows[s:s + EVAL_BATCH], plant)
        with autocast():
            out.append(model(xb).float().cpu())
    if not out:
        return np.zeros((0,), np.float32)
    o = torch.cat(out).numpy()
    return o[:, 0] if o.ndim == 2 and o.shape[1] == 1 else o


def run_fit(name, tr_rows, y_tr, te_rows=None, extra=None, plant=None, monitor=False, seed=SEED_CNN):
    t0 = last = time.time()
    tr_rows = torch.tensor(np.asarray(tr_rows, np.int64))
    y_tr = np.asarray(y_tr, np.int64)
    n, pos = len(y_tr), int(y_tr.sum())
    if pos == 0 or pos == n:
        raise ValueError(f"{name}: training labels contain one class only")
    model = new_model(seed)
    head = list(model.fc.parameters())
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in hid], "lr": LR_BACKBONE},
                             {"params": head, "lr": LR_HEAD}], weight_decay=WEIGHT_DECAY)
    nb = max(1, n // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * nb)
    w_pos, w_neg = n / (2 * pos), n / (2 * (n - pos))
    yt = torch.tensor(y_tr, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    losses, mon = [], []
    for ep in range(EPOCHS):
        model.train()
        tot = torch.zeros((), device=DEV)
        for b, bi in enumerate(torch.tensor_split(torch.randperm(n, generator=gen), nb)):
            xb = prep(tr_rows[bi], plant, gen)
            with autocast():
                out = model(xb)[:, 0].float()
            loss = balanced_bce(out, yt[bi].to(DEV), w_pos, w_neg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(bi)
            if time.time() - last >= 30:
                log(f"  {name}: epoch {ep + 1}/{EPOCHS}, batch {b + 1}/{nb}")
                last = time.time()
        ep_loss = float(tot) / n
        if not np.isfinite(ep_loss):
            raise FloatingPointError(f"{name}: training loss is not finite at epoch {ep + 1}")
        losses.append(ep_loss)
        EPOCH_ROWS.append({"fit": name, "epoch": ep + 1, "train_loss": ep_loss})
        if monitor and te_rows is not None:
            mon.append(predict(model, te_rows, plant))
    test = mon[-1] if mon else (predict(model, te_rows, plant) if te_rows is not None else None)
    res = {"test": test, "monitor": mon}
    for k, rows in (extra or {}).items():
        res[k] = predict(model, rows, plant)
    sec = time.time() - t0
    FITS.append({"fit": name, "train_tiles": n, "train_positive": pos,
                 "test_tiles": 0 if te_rows is None else len(te_rows), "loss_first_epoch": losses[0],
                 "loss_last_epoch": losses[-1], "seconds": round(sec, 1)})
    PLAN["done"] += 1
    el = time.time() - PLAN["t0"]
    left = el / PLAN["done"] * max(0, PLAN["total"] - PLAN["done"])
    log(f"Fit {PLAN['done']}/{PLAN['total']} {name}: loss {losses[0]:.3f} to {losses[-1]:.3f} | {sec:.0f} s | "
        f"{el / 60:.1f} min elapsed | about {left / 60:.0f} min left")
    del model, opt
    return res


def cnn_cv(name, rows, y, fold, plant=None, monitor=False, extra=None, seed=SEED_CNN):
    rows, y, fold = np.asarray(rows), np.asarray(y), np.asarray(fold)
    logit = np.full(len(rows), np.nan)
    mon = np.full((EPOCHS, len(rows)), np.nan) if monitor else None
    ext = {}
    for k in np.unique(fold):
        te = fold == k
        ex = extra(k) if extra else None
        res = run_fit(f"{name} | fold {k}", rows[~te], y[~te], rows[te], ex, plant, monitor, seed)
        logit[te] = res["test"]
        if monitor:
            mon[:, te] = np.vstack(res["monitor"])
        ext[k] = {kk: res[kk] for kk in (ex or {})}
    if not np.isfinite(logit).all():
        raise ValueError(f"{name}: some tiles received no held-out score")
    return logit, mon, ext


@torch.no_grad()
def embed(fz, rows):
    out = []
    rows = torch.tensor(np.asarray(rows, np.int64))
    last = time.time()
    for s in range(0, len(rows), EVAL_BATCH):
        xb = prep(rows[s:s + EVAL_BATCH])
        with autocast():
            out.append(fz(xb).float().cpu())
        if time.time() - last >= 30:
            log(f"Embeddings: {min(s + EVAL_BATCH, len(rows))}/{len(rows)} tiles")
            last = time.time()
    return torch.cat(out).numpy()


# ---- logistic regression (same model as Part2) ---------------------------------------
def lr_model():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=C_REG, class_weight="balanced", max_iter=5000))


def cv_scores(X, y, splits):
    scores = np.full(len(y), np.nan)
    folds = np.full(len(y), -1)
    for k, (tr, te) in enumerate(splits):
        if len(np.unique(y[tr])) < 2:
            raise ValueError(f"fold {k}: training labels contain one class only")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = lr_model().fit(X[tr], y[tr])
        CONV[0] += sum(issubclass(x.category, ConvergenceWarning) for x in w)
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
    msg = (f"peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_SCALE:.1f} GB" if resource
           else "peak RAM not recorded on this system")
    if DEV.type == "cuda":
        msg += (f"; peak GPU memory {torch.cuda.max_memory_allocated(0) / 1e9:.1f} GB allocated, "
                f"{torch.cuda.max_memory_reserved(0) / 1e9:.1f} GB reserved")
    return msg


def donor_splits(groups):
    splits = list(LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups))
    for tr, te in splits:
        assert len(np.unique(groups[te])) == 1 and not set(groups[tr]) & set(groups[te])
    return splits


def fold_vector(splits, n):
    f = np.full(n, -1)
    for k, (_, te) in enumerate(splits):
        f[te] = k
    return f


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


def dot_panel(ax, rows, title):
    yy = np.arange(len(rows))[::-1]
    ax.scatter([r[1] for r in rows], yy, c=[r[2] for r in rows], s=40, zorder=3)
    ax.axvline(0.5, color="#BDBDBD", ls="--", lw=1)
    ax.set_yticks(yy, [r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Field AUC")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10)


def box_panel(ax, labels, vals, colors):
    bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False, medianprops={"color": "black"})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(labels) + 1), labels, rotation=30, fontsize=8)
    ax.axhline(0, color="#BDBDBD", ls="--", lw=1)
    ax.spines[["top", "right"]].set_visible(False)


# ---- main ----------------------------------------------------------------------
def main():
    global LOGF, DEV, T, BASE
    OUT.mkdir(parents=True, exist_ok=True)
    LOGF = open(OUT / "Part3_MN_log.txt", "a", encoding="utf-8")
    log(f"Part3 start | root {ROOT}")
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 9})

    # 1. inputs
    missing = [str(p) for p in (P1C_XLSX, P1C_GUARD, TILES, PROJ, P2_XLSX, P2_GUARD) if not p.exists()]
    if missing:
        guard("GR-P3-01", "FAIL", f"missing inputs: {missing}; run Part1c and Part2 first")
    f1c, f2 = n_fail(P1C_GUARD), n_fail(P2_GUARD)
    fields = pd.read_excel(P1C_XLSX, sheet_name="Fields")
    tdf = pd.read_excel(P1C_XLSX, sheet_name="Tiles")
    scal = pd.read_excel(P1C_XLSX, sheet_name="Plate_scaling")
    p2s = pd.read_excel(P2_XLSX, sheet_name="Scores_main")
    p2cv = pd.read_excel(P2_XLSX, sheet_name="CV_results").set_index("analysis")["auc"]
    tl = np.load(TILES, mmap_mode="r")
    shape_ok = tl.shape == (len(fields) * GRID * GRID, 3, TILE, TILE) and tl.dtype == np.uint8
    tab_ok = (len(tdf) == tl.shape[0] and (tdf["tile_index"].to_numpy() == np.arange(len(tdf))).all()
              and (tdf["field_index"].to_numpy() == tdf["tile_index"].to_numpy() // (GRID * GRID)).all())
    idx_ok = (fields["field_index"].to_numpy() == np.arange(len(fields))).all()
    mm = p2s.merge(fields[["field_index", "donor", "group", "plate", "set", "qc_pass"]], on="field_index",
                   how="left", suffixes=("", "_1c"), validate="one_to_one")
    p2_ok = (p2s["field_index"].is_unique and p2s["field_index"].is_monotonic_increasing
             and mm["set"].eq("main").all() and mm["qc_pass"].eq(True).all()
             and (mm["donor"] == mm["donor_1c"]).all() and (mm["group"] == mm["group_1c"]).all()
             and (mm["plate"] == mm["plate_1c"]).all())
    ok = f1c == 0 and f2 == 0 and shape_ok and tab_ok and idx_ok and p2_ok
    guard("GR-P3-01", "PASS" if ok else "FAIL",
          f"Part1c guardrails report {f1c} FAIL, Part2 {f2} FAIL; tile file {tl.shape} {tl.dtype} matches "
          f"{len(fields)} fields x {GRID * GRID} tiles: {shape_ok}; tile table rows line up with the tile file "
          f"(tile_index 0..n-1, field_index = tile_index // {GRID * GRID}): {tab_ok}; field_index runs 0..n-1: "
          f"{idx_ok}; Part2 main-set rows ({len(p2s)}) agree with Part1c on donor, group, plate, set and QC: {p2_ok}")

    # 2. environment and settings
    DEV, dev_msg = pick_device()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        BASE, frozen = build_base()
    except Exception as e:
        guard("GR-P3-02", "FAIL", f"could not build ResNet18 with ImageNet weights ({type(e).__name__}: {e}); "
              f"the weights download once from download.pytorch.org to ~/.cache/torch")
    settings = {"EPOCHS": EPOCHS, "BATCH": BATCH, "IMG_SIZE": IMG_SIZE, "PRETRAINED": PRETRAINED,
                "PLANT_SIGMA": PLANT_SIGMA}
    off = {k: v for k, v in settings.items() if PRESPEC[k] != v}
    guard("GR-P3-02", "WARN" if off else "PASS",
          f"torch {torch.__version__}, torchvision {torchvision.__version__}; {dev_msg}; "
          f"{'ImageNet weights (IMAGENET1K_V1) loaded' if PRETRAINED else 'random initialisation, no ImageNet weights'}; "
          f"settings {settings}; learning rates backbone {LR_BACKBONE}, head {LR_HEAD}, weight decay {WEIGHT_DECAY}, "
          f"cosine schedule, no early stopping (the last epoch is used); deterministic algorithms on; settings that "
          f"differ from the "
          f"pre-specified ones: {off or 'none'}")

    # 3. tiles
    use_f = fields[fields["qc_pass"]]
    kt = tdf[tdf["keep"] & tdf["field_index"].isin(use_f["field_index"])].sort_values("tile_index")
    kept_outside = int((tdf["keep"] & ~tdf["field_index"].isin(use_f["field_index"])).sum())
    kt = kt.merge(fields[["field_index", "set", "plate", "cell_line", "donor", "group", "condition", "has_biii"]],
                  on="field_index", how="left", validate="many_to_one").reset_index(drop=True)
    kt["row"] = np.arange(len(kt))
    arr = load_tiles(tl, kt["tile_index"].to_numpy())
    where = "CPU memory"
    if DEV.type == "cuda" and arr.nbytes < 0.5 * torch.cuda.mem_get_info(0)[0]:
        where = "GPU memory"
        T = torch.from_numpy(arr).to(DEV)
    else:
        T = torch.from_numpy(arr)
    main_ids = p2s["field_index"].to_numpy()
    no_tiles = np.setdiff1d(main_ids, kt["field_index"].to_numpy())
    mt = kt[kt["field_index"].isin(main_ids)]
    per_don = mt.groupby("donor").size()
    per_set = kt.groupby("set").size()
    dons_ok = set(per_don.index) == set(p2s["donor"]) and per_don.min() > 0
    status = "FAIL" if (not dons_ok or kept_outside) else ("WARN" if len(no_tiles) else "PASS")
    guard("GR-P3-03", status,
          f"{len(kt)} kept tiles loaded ({arr.nbytes / 1e9:.1f} GB, held in {where}) from {kt['field_index'].nunique()} "
          f"QC-passing fields; tiles per set " + ", ".join(f"{k} {v}" for k, v in per_set.items())
          + "; main-set tiles per donor " + ", ".join(f"{k} {v}" for k, v in per_don.items())
          + f"; main-set fields without kept tiles {len(no_tiles)} (left out of the CNN and probe metrics); kept "
          f"tiles in fields failing QC {kept_outside} (expected 0)")
    del arr

    # 4. technical control: tiles recomputed from the projections
    stats = plate_stats(scal)
    proj = np.load(PROJ, mmap_mode="r")
    rng_chk = np.random.default_rng([SEED_CTRL, 4])
    chk = kt.iloc[np.sort(rng_chk.choice(len(kt), min(N_CHECK, len(kt)), replace=False))]
    same, maxdiff, r_own, r_other, recon = 0, 0, [], [], []
    for r in chk.itertuples():
        t = tile_from_proj(proj, int(r.field_index), int(r.tile_index) % (GRID * GRID), stats[r.plate],
                           bool(r.has_biii))
        stored = tl[int(r.tile_index)]
        same += int(np.array_equal(t, stored))
        maxdiff = max(maxdiff, int(np.abs(t.astype(int) - stored.astype(int)).max()))
        recon.append(t[0].ravel().astype(float))
        r_own.append(np.corrcoef(t[0].ravel(), stored[0].ravel())[0, 1])
    for j, r in enumerate(chk.itertuples()):
        r_other.append(np.corrcoef(recon[(j + 1) % len(recon)], tl[int(r.tile_index)][0].ravel())[0, 1])
    del proj, recon
    med_own, med_oth = float(np.nanmedian(r_own)), float(np.nanmedian(r_other))
    status = "PASS" if same == len(chk) else ("WARN" if med_own > 0.99 else "FAIL")
    guard("GR-P3-04", status,
          f"technical control: {len(chk)} kept tiles recomputed from the projection file with the Part1c scaling are "
          f"identical to the stored tiles in {same}/{len(chk)} (largest pixel difference {maxdiff}; median DAPI r "
          f"{med_own:.3f}, against {med_oth:.3f} when each tile is paired with another sampled tile). Checks that "
          f"tile rows, fields and plates line up")

    # 5. design
    mdf = p2s.reset_index(drop=True)
    y = (mdf["group"] == "als").to_numpy(int)
    g = mdf["donor"].to_numpy(str)
    fr = mdf["fold_random"].to_numpy(int)
    fr_re = fold_vector(random_splits(y), len(y))
    if not {"well_id", "fold_well"} <= set(mdf.columns):
        guard("GR-P3-05", "FAIL", "the Part2 workbook has no well split (columns well_id and fold_well); rerun "
              "Part2_Features_code.py")
    w = mdf["well_id"].to_numpy(str)
    fw = mdf["fold_well"].to_numpy(int)
    sp_well = well_splits(y, w)
    fw_re = fold_vector(sp_well, len(y))
    well_ok = np.array_equal(fw, fw_re) and split_overlap(sp_well, w) == 0
    dons = mdf.groupby("donor").agg(group=("group", "first"), n=("group", "size")).reset_index()
    ctrl_d = sorted(dons.loc[dons["group"] == "control", "donor"])
    als_d = sorted(dons.loc[dons["group"] == "als", "donor"])
    don_list = sorted(dons["donor"])
    pos_f = pd.Series(np.arange(len(mdf)), index=mdf["field_index"])
    m_fpos = pos_f.loc[mt["field_index"]].to_numpy()
    m_rows, m_field = mt["row"].to_numpy(), mt["field_index"].to_numpy()
    m_y, m_g = y[m_fpos], g[m_fpos]
    sdf = fields[(fields["set"] == "stress_plate") & fields["qc_pass"]].reset_index(drop=True)
    st_t = kt[kt["set"] == "stress_plate"]
    st_y_f = (sdf["condition"] != "untreated").to_numpy(int)
    st_g_f = sdf["donor"].to_numpy(str)
    st_y = (st_t["condition"] != "untreated").to_numpy(int)
    st_dons = st_t.groupby("donor")["condition"].nunique()
    st_ok = len(st_t) > 0 and len(np.unique(st_y)) == 2 and int((st_dons == 2).sum()) >= 3
    ok = (len(ctrl_d) == 3 and len(als_d) == 2 and mdf.groupby("donor")["group"].nunique().max() == 1
          and np.array_equal(fr, fr_re) and well_ok and st_ok)
    guard("GR-P3-05", "PASS" if ok else "FAIL",
          f"main set {len(mdf)} fields ({int(y.sum())} ALS, {int(len(y) - y.sum())} control), {len(mt)} tiles; "
          f"{len(ctrl_d)} control and {len(als_d)} ALS donors (expected 3 and 2); random field folds read from Part2 "
          f"equal the folds recomputed with seed {SEED_SPLIT}: {np.array_equal(fr, fr_re)}; random well folds "
          f"({len(np.unique(w))} wells) likewise, with no well in both training and test: {well_ok}; stress plate P03 "
          f"{len(sdf)} fields, {len(st_t)} tiles, donors with both conditions {int((st_dons == 2).sum())} "
          f"(positive control {'runs' if st_ok else 'cannot run'})")

    # 6. linear probe on frozen ImageNet features
    t0 = time.time()
    emb_t = embed(frozen, kt["row"].to_numpy())
    E = np.full((len(fields), emb_t.shape[1]), np.nan, np.float32)
    cnt = np.bincount(kt["field_index"], minlength=len(fields))
    sums = np.zeros((len(fields), emb_t.shape[1]), np.float64)
    np.add.at(sums, kt["field_index"].to_numpy(), emb_t)
    E[cnt > 0] = (sums[cnt > 0] / cnt[cnt > 0, None]).astype(np.float32)
    np.save(EMB, E)
    log(f"Embeddings: {len(kt)} tiles to {int((cnt > 0).sum())} field means of {emb_t.shape[1]} values in "
        f"{time.time() - t0:.0f} s; wrote {EMB}")
    del frozen, emb_t
    has = cnt[mdf["field_index"]] > 0
    Xp, yp, gp, fp = E[mdf["field_index"].to_numpy()][has], y[has], g[has], fr[has]
    s_pr, _ = cv_scores(Xp, yp, [(np.flatnonzero(fp != k), np.flatnonzero(fp == k)) for k in range(N_FOLDS)])
    auc_pr_rand = roc_auc_score(yp, s_pr)
    fwp = fw[has]
    s_pw, _ = cv_scores(Xp, yp, [(np.flatnonzero(fwp != k), np.flatnonzero(fwp == k)) for k in range(N_FOLDS)])
    auc_pr_well = roc_auc_score(yp, s_pw)
    s_pd, _ = cv_scores(Xp, yp, donor_splits(gp))
    auc_pr_don = roc_auc_score(yp, s_pd)
    perm_pr = {}
    for pos in itertools.combinations(don_list, len(als_d)):
        ypp = np.isin(gp, pos).astype(int)
        perm_pr[pos] = roc_auc_score(ypp, cv_scores(Xp, ypp, donor_splits(gp))[0])
    p_pr = float(np.mean([v >= auc_pr_don - 1e-12 for v in perm_pr.values()]))
    neg_pr = [v for k, v in perm_pr.items() if len(set(k) & set(als_d)) == 1]
    auc_pr_st = np.nan
    if st_ok:
        hs = cnt[sdf["field_index"]] > 0
        s_ps, _ = cv_scores(E[sdf["field_index"].to_numpy()][hs], st_y_f[hs], donor_splits(st_g_f[hs]))
        auc_pr_st, _ = within_auc(st_y_f[hs], s_ps, st_g_f[hs])
    pr_ok = (auc_pr_st >= 0.8) and np.mean(neg_pr) <= NEG_MAX
    guard("GR-P3-06", "PASS" if pr_ok else "WARN",
          f"linear probe (logistic regression on frozen ImageNet ResNet18 features, field means of tile features): "
          f"AUC random field split {auc_pr_rand:.3f}, random well split {auc_pr_well:.3f}, donor split "
          f"{auc_pr_don:.3f} (exact permutation p = {p_pr:.2f} "
          f"over {len(perm_pr)} donor labelings); arbitrary donor groupings mean {np.mean(neg_pr):.3f} (expected at "
          f"most {NEG_MAX}); stress positive control mean AUC within held-out donors {auc_pr_st:.3f} (expected at "
          f"least 0.80); {int(has.sum())} main fields")

    # planned CNN fits (for the time estimate)
    n_st = int(st_t["donor"].nunique()) if st_ok else 0
    PLAN["total"] = (N_FOLDS * 2 + n_st + len(don_list) + N_FOLDS * 3 + len(don_list) * len(perm_pr)
                     + len(don_list) * len(SEEDS_EXTRA) + 1)
    PLAN["t0"] = time.time()
    log(f"CNN: {PLAN['total']} fits planned, {EPOCHS} epochs each, on {DEV.type}")

    # 7. CNN negative control: labels shuffled within donor and plate, random field split
    rng_shuf = np.random.default_rng([SEED_CTRL, 2])
    y_shuf = balanced_shuffle(y, mdf["donor"].str.cat(mdf["plate"], sep="|").to_numpy(str), rng_shuf)
    f_shuf = fold_vector(random_splits(y_shuf), len(y))
    lg_sh, _, _ = attempt("GR-P3-07", cnn_cv, "shuffled labels", m_rows, y_shuf[m_fpos], f_shuf[m_fpos])
    s_sh = field_mean(m_field, lg_sh, mdf["field_index"])
    auc_sh, n_na = field_auc(y_shuf, s_sh)
    _, hi_b = null_band(y_shuf[np.isfinite(s_sh)])
    guard("GR-P3-07", "PASS" if auc_sh <= hi_b and n_na == len(no_tiles) else "FAIL",
          f"negative control (labels shuffled within each donor and plate, same ALS share in each; random field "
          f"split): field AUC {auc_sh:.3f}, expected at most {hi_b:.3f} (0.5 + 4 null SE); fields without a score "
          f"{n_na} (expected {len(no_tiles)}). A higher value would mean leakage between training and test fields")

    # 8. CNN planted control (code check): same labels and folds, DAPI blur planted in the label-1 fields
    plant_sh = torch.zeros(len(kt), dtype=torch.bool)
    plant_sh[torch.tensor(m_rows[y_shuf[m_fpos] == 1])] = True
    lg_pc, _, _ = attempt("GR-P3-08", cnn_cv, "planted blur, shuffled labels", m_rows, y_shuf[m_fpos],
                          f_shuf[m_fpos], plant=plant_sh)
    auc_pc, _ = field_auc(y_shuf, field_mean(m_field, lg_pc, mdf["field_index"]))
    guard("GR-P3-08", "PASS" if auc_pc >= 0.75 else "FAIL",
          f"planted control (code check): the same shuffled labels and folds, with a Gaussian blur (sigma "
          f"{PLANT_SIGMA} px at 224 px) of the DAPI channel planted in every label-1 field, give field AUC "
          f"{auc_pc:.3f} (expected at least 0.75, against {auc_sh:.3f} without the blur)")

    # 9. CNN positive control: osmotic stress vs untreated on P03 (no BIII), donor split
    if not st_ok:
        guard("GR-P3-09", "FAIL", f"stress plate has {len(st_t)} kept tiles, conditions {np.unique(st_y)}, donors "
              f"with both conditions {int((st_dons == 2).sum()) if len(st_t) else 0}; cannot run the positive control")
    lg_st, _, _ = attempt("GR-P3-09", cnn_cv, "stress positive control", st_t["row"].to_numpy(), st_y,
                          st_t["donor"].to_numpy(str))
    s_st = field_mean(st_t["field_index"].to_numpy(), lg_st, sdf["field_index"])
    auc_st_pool, _ = field_auc(st_y_f, s_st)
    auc_st, per_st = within_auc(st_y_f, s_st, st_g_f)
    status = "PASS" if auc_st >= 0.8 else ("WARN" if auc_st >= 0.6 else "FAIL")
    guard("GR-P3-09", status,
          f"positive control (osmotic stress vs untreated on P03, donor split, BIII channel empty for both classes): "
          f"mean field AUC within held-out donors {auc_st:.3f} (expected at least 0.80); per donor "
          + ", ".join(f"{d} {v:.2f}" for d, v in per_st.items()) + f"; pooled {auc_st_pool:.3f}")

    # 10. CNN main analysis: random tile split, random field split, donor split
    iso_donor = fields.loc[fields["group"] == "isogenic", "donor"].unique()
    p16 = kt[(kt["plate"] == "P16") & (kt["condition"] == "untreated") & kt["has_biii"]]
    f_tile = fold_vector(random_splits(m_y), len(m_y))
    main = {}
    for key, fold in (("tile", f_tile), ("field", fr[m_fpos]), ("well", fw[m_fpos]), ("donor", m_g)):
        extra = None
        if key == "donor" and len(iso_donor) == 1 and len(p16):
            extra = (lambda k: {"p16": p16["row"].to_numpy()} if k == iso_donor[0] else None)
        lg, mon, ext = attempt("GR-P3-10", cnn_cv, f"{SPLIT_NAME[key].lower()} (true labels)", m_rows, m_y, fold,
                               monitor=True, extra=extra)
        sf = field_mean(m_field, lg, mdf["field_index"])
        epoch_auc = [field_auc(y, field_mean(m_field, mon[e], mdf["field_index"]))[0] for e in range(EPOCHS)]
        main[key] = {"logit": lg, "field": sf, "auc": field_auc(y, sf)[0], "tile_auc": roc_auc_score(m_y, lg),
                     "epoch_auc": epoch_auc, "ext": ext}
    perm = [{"positive_donors": ", ".join(als_d), "kind": "true labels", "auc_cnn": main["donor"]["auc"],
             "auc_probe": perm_pr[tuple(als_d)]}]
    for pos in itertools.combinations(don_list, len(als_d)):
        if set(pos) == set(als_d):
            continue
        yy = np.isin(g, pos).astype(int)
        lg, _, _ = attempt("GR-P3-10", cnn_cv, f"donor labeling {'+'.join(pos)}", m_rows, yy[m_fpos], m_g)
        kind = "mixed (negative control)" if len(set(pos) & set(als_d)) == 1 else "other"
        perm.append({"positive_donors": ", ".join(pos), "kind": kind,
                     "auc_cnn": field_auc(yy, field_mean(m_field, lg, mdf["field_index"]))[0],
                     "auc_probe": perm_pr[pos]})
    perm = pd.DataFrame(perm)
    p_cnn = float((perm["auc_cnn"] >= main["donor"]["auc"] - 1e-12).mean())
    seed_auc = {}
    for s in SEEDS_EXTRA:
        lg, _, _ = attempt("GR-P3-10", cnn_cv, f"donor split (true labels), seed {s}", m_rows, m_y, m_g, seed=s)
        seed_auc[s] = field_auc(y, field_mean(m_field, lg, mdf["field_index"]))[0]
    don_scores = pd.DataFrame({"donor": g, "group": mdf["group"], "score": main["donor"]["field"]}).dropna().groupby(
        ["donor", "group"])["score"].agg(["mean", "size"]).reset_index().sort_values("mean")
    ranked_ok = bool(don_scores["group"].iloc[-len(als_d):].eq("als").all())
    guard("GR-P3-10", "PASS",
          f"reported (fine-tuned ResNet18, field AUC from mean tile logits; tile AUC in brackets): random tile split "
          f"{main['tile']['auc']:.3f} ({main['tile']['tile_auc']:.3f}); random field split {main['field']['auc']:.3f} "
          f"({main['field']['tile_auc']:.3f}); random well split {main['well']['auc']:.3f} "
          f"({main['well']['tile_auc']:.3f}); donor split {main['donor']['auc']:.3f} ({main['donor']['tile_auc']:.3f}; "
          f"exact permutation p = {p_cnn:.2f} over {len(perm)} donor labelings, smallest possible "
          f"{1 / len(perm):.2f}); donor split with further training seeds "
          + ", ".join(f"{s} {v:.3f}" for s, v in seed_auc.items())
          + f"; both ALS donors rank above all controls by mean held-out score: {ranked_ok}")
    neg = perm.loc[perm["kind"] == "mixed (negative control)", "auc_cnn"]
    guard("GR-P3-11", "PASS" if neg.mean() <= NEG_MAX else "WARN",
          f"negative control (arbitrary donor groupings, each with one control and one ALS donor): mean donor-split "
          f"field AUC {neg.mean():.3f} over {len(neg)} groupings (range {neg.min():.3f}-{neg.max():.3f}); expected "
          f"at most {NEG_MAX}. With five donors, leave-one-donor-out AUC sits at or below 0.5 when there is no group "
          f"effect, so values under 0.5 are expected")

    # 11. planted artifact in two donors (one control, one ALS), donor split
    mixed = [(c, a) for c in ctrl_d for a in als_d]
    pl_group = mixed[int(np.random.default_rng([SEED_CTRL, 1]).integers(len(mixed)))]
    y_pl = np.isin(g, pl_group).astype(int)
    plant_d = torch.zeros(len(kt), dtype=torch.bool)
    plant_d[torch.tensor(m_rows[np.isin(m_g, pl_group)])] = True
    lg_pd, _, _ = attempt("GR-P3-12", cnn_cv, "planted blur in two donors", m_rows, y_pl[m_fpos], m_g,
                          plant=plant_d)
    auc_pdn = field_auc(y_pl, field_mean(m_field, lg_pd, mdf["field_index"]))[0]
    auc_pdn0 = float(perm.loc[perm["positive_donors"] == ", ".join(sorted(pl_group)), "auc_cnn"].iloc[0])
    guard("GR-P3-12", "PASS" if auc_pdn >= 0.75 else "WARN",
          f"planted control (donor structure): the DAPI blur planted in all tiles of donors {pl_group} (arbitrary "
          f"labels) gives donor-split field AUC {auc_pdn:.3f} (expected at least 0.75), against {auc_pdn0:.3f} for "
          f"the same labels without the blur. A technical artifact shared by the labelled donors is learned and "
          f"carried to unseen donors; a lower value would mean donor differences in the images hide it")

    # 12. isogenic line (model of the fold without its donor) and new lines (model on all main fields)
    iso_rows, iso_ok, iso_msg = pd.DataFrame(), False, "no isogenic fields"
    if len(iso_donor) == 1 and len(p16) and "p16" in main["donor"]["ext"].get(iso_donor[0], {}):
        pf = p16["field_index"].to_numpy()
        fids = np.unique(pf)
        sc = field_mean(pf, main["donor"]["ext"][iso_donor[0]]["p16"], fids)
        iso_rows = fields.set_index("field_index").loc[fids, ["field_id", "well", "cell_line", "donor", "group"]] \
            .reset_index().assign(score=sc)
        iso_rows["scored_by"] = np.where(iso_rows["donor"] == iso_donor[0], "held out (same donor not in training)",
                                         "training donor")
        par = iso_rows.loc[(iso_rows["donor"] == iso_donor[0]) & (iso_rows["group"] == "als"), "score"]
        iso = iso_rows.loc[iso_rows["group"] == "isogenic", "score"]
        ctl = iso_rows.loc[iso_rows["group"] == "control", "score"]
        if len(par) and len(iso):
            auc_iso = roc_auc_score(np.r_[np.ones(len(par)), np.zeros(len(iso))], np.r_[par, iso])
            iso_ok = iso.mean() < par.mean()
            iso_msg = (f"model of the donor-split fold without {iso_donor[0]}: mean field score parents (MUT1, MUT2 on "
                       f"P16) {par.mean():.2f}, isogenic {iso.mean():.2f}, controls on P16 {ctl.mean():.2f} (training "
                       f"donors); AUC parents vs isogenic {auc_iso:.3f}")
    guard("GR-P3-13", "PASS" if iso_ok else "WARN",
          f"isogenic reading (pre-specified: isogenic scores lower than its parent lines): "
          f"{'as expected' if iso_ok else ('not available' if iso_msg.startswith('no ') else 'not as expected')}; "
          f"{iso_msg}")
    p28 = kt[(kt["plate"] == "P28") & kt["has_biii"]]
    res_full = attempt("GR-P3-14", run_fit, "full model (all main tiles)", m_rows, m_y, None,
                       {"p28": p28["row"].to_numpy()})
    new_tab, auc_new = pd.DataFrame(), np.nan
    if len(p28):
        fids = np.unique(p28["field_index"])
        nf = fields.set_index("field_index").loc[fids, ["cell_line", "donor", "group", "set"]].reset_index()
        nf["score"] = field_mean(p28["field_index"].to_numpy(), res_full["p28"], fids)
        newm = nf["set"] == "new_lines"
        yn = (nf.loc[newm, "group"] == "als").to_numpy(int)
        auc_new = roc_auc_score(yn, nf.loc[newm, "score"]) if len(np.unique(yn)) == 2 else np.nan
        new_tab = nf.groupby(["cell_line", "donor", "group", "set"])["score"].agg(["mean", "size"]).reset_index()
        log(f"New lines on P28 (CNN trained on all main tiles): field AUC CTRL6 vs MUT5 and MUT6 {auc_new:.3f}; "
            + "; ".join(f"{r.cell_line} mean score {r.mean:.2f} ({r.size} fields)" for r in new_tab.itertuples()))

    fits = pd.DataFrame(FITS)
    fell = int((fits["loss_last_epoch"] < fits["loss_first_epoch"]).sum())
    guard("GR-P3-14", "PASS" if fell == len(fits) and len(fits) == PLAN["total"] else "WARN",
          f"training: {len(fits)}/{PLAN['total']} planned fits finished, all with finite loss; training loss fell from "
          f"the first to the last epoch in {fell}/{len(fits)}; median {fits['seconds'].median():.0f} s per fit, "
          f"{fits['seconds'].sum() / 60:.1f} min in total")
    guard("GR-P3-15", "PASS" if CONV[0] == 0 else "WARN",
          f"logistic regression (linear probe) convergence warnings across all fits: {CONV[0]}")

    # 13. Figure 1: training and held-out scores by donor
    order = ctrl_d + als_d
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    ep = pd.DataFrame(EPOCH_ROWS)
    f1a, f1b = [], []
    for key in ("tile", "field", "well", "donor"):
        tag = f"{SPLIT_NAME[key].lower()} (true labels) | fold "
        sub = ep[ep["fit"].str.startswith(tag)]
        for j, (fit_name, d) in enumerate(sub.groupby("fit", sort=False)):
            a1.plot(d["epoch"], d["train_loss"], color=COL[key], lw=1, alpha=0.7,
                    label=SPLIT_NAME[key] if j == 0 else None)
            f1a += [{"split": SPLIT_NAME[key], "fit": fit_name, "epoch": int(e), "train_loss": float(v)}
                    for e, v in zip(d["epoch"], d["train_loss"])]
        a2.plot(range(1, EPOCHS + 1), main[key]["epoch_auc"], color=COL[key], marker="o", ms=4, label=SPLIT_NAME[key])
        f1b += [{"split": SPLIT_NAME[key], "epoch": e + 1, "field_auc": float(v)}
                for e, v in enumerate(main[key]["epoch_auc"])]
    a1.axhline(np.log(2), color="#BDBDBD", ls="--", lw=1)
    a1.set_xlabel("Epoch")
    a1.set_ylabel("Training loss (class-balanced BCE; chance 0.693)")
    a1.legend(frameon=False, fontsize=8)
    a1.set_title("A. Training loss, one line per fold", loc="left", fontsize=10)
    a2.axhline(0.5, color="#BDBDBD", ls="--", lw=1)
    a2.set_ylim(0, 1.02)
    a2.set_xlabel("Epoch")
    a2.set_ylabel("Held-out field AUC")
    a2.legend(frameon=False, fontsize=8)
    a2.set_title("B. Held-out field AUC by epoch (monitoring only)", loc="left", fontsize=10)
    vals = [main["donor"]["field"][(g == d) & np.isfinite(main["donor"]["field"])] for d in order]
    box_panel(a3, order, vals, [COL["control"] if d in ctrl_d else COL["als"] for d in order])
    a3.set_ylabel("ALS score (mean tile logit)")
    a3.set_title("C. Field scores, donor split (each donor held out)", loc="left", fontsize=10)
    f1c = [{"donor": d, "group": "control" if d in ctrl_d else "als", "field_score": float(v)}
           for d, vv in zip(order, vals) for v in vv]
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.text(0.01, -0.05, f"Fine-tuned ResNet18 ({'ImageNet weights' if PRETRAINED else 'random initialisation'}), "
             f"{EPOCHS} epochs, last epoch used. B is computed after each epoch for monitoring and was not used to "
             "choose the epoch.", fontsize=8)
    save_fig(fig, "Part3_MN_1_training")

    # 14. Figure 2: methods compared, CNN controls, isogenic line
    rows_a = [("Handcrafted features + LR, random field split", p2cv.get("random field split", np.nan), COL["field"]),
              ("Handcrafted features + LR, random well split", p2cv.get("random well split", np.nan), COL["well"]),
              ("Handcrafted features + LR, donor split", p2cv.get("donor split", np.nan), COL["donor"]),
              ("Frozen ResNet18 features + LR, random field split", auc_pr_rand, COL["field"]),
              ("Frozen ResNet18 features + LR, random well split", auc_pr_well, COL["well"]),
              ("Frozen ResNet18 features + LR, donor split", auc_pr_don, COL["donor"]),
              ("Fine-tuned ResNet18, random tile split", main["tile"]["auc"], COL["tile"]),
              ("Fine-tuned ResNet18, random field split", main["field"]["auc"], COL["field"]),
              ("Fine-tuned ResNet18, random well split", main["well"]["auc"], COL["well"]),
              ("Fine-tuned ResNet18, donor split", main["donor"]["auc"], COL["donor"])]
    rows_a += [(f"Fine-tuned ResNet18, donor split, seed {s}", v, COL["donor"]) for s, v in seed_auc.items()]
    rows_b = [("Osmotic stress vs untreated, within held-out donors", auc_st, COL["ctrl"]),
              ("Planted DAPI blur, shuffled labels, random field split", auc_pc, COL["ctrl"]),
              (f"Planted DAPI blur in {' and '.join(pl_group)}, donor split", auc_pdn, COL["ctrl"]),
              ("Labels shuffled within donor and plate, random field split", auc_sh, COL["ctrl"])]
    rows_b += [(f"Arbitrary donor grouping: {r.positive_donors}", r.auc_cnn, COL["ctrl"])
               for r in perm[perm["kind"] == "mixed (negative control)"].itertuples()]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.1, 1.1, 1]},
                                     layout="constrained")
    dot_panel(a1, rows_a, "A. ALS vs control, main set")
    dot_panel(a2, rows_b, "B. Fine-tuned ResNet18 controls")
    f2c = []
    if len(iso_rows):
        lines_p16 = sorted(iso_rows["cell_line"].unique(), key=lambda s: (s.startswith("MUT"), s == "MUT_ISOGENIC", s))
        vals = [iso_rows.loc[iso_rows["cell_line"] == ln, "score"].to_numpy() for ln in lines_p16]
        grp = [iso_rows.loc[iso_rows["cell_line"] == ln, "group"].iloc[0] for ln in lines_p16]
        box_panel(a3, lines_p16, vals, [COL[gr] for gr in grp])
        a3.set_ylabel("ALS score (mean tile logit)")
        f2c = [{"cell_line": ln, "field_score": float(v)} for ln, vv in zip(lines_p16, vals) for v in vv]
    a3.spines[["top", "right"]].set_visible(False)
    a3.set_title(f"C. Plate P16, CNN trained without {iso_donor[0] if len(iso_donor) else 'n/a'}", loc="left",
                 fontsize=10)
    fig.text(0.01, -0.05, f"A: LR, logistic regression; handcrafted values from Part2; the last rows repeat the CNN "
             f"donor split with two further training seeds (main seed {SEED_CNN}). C: the parent lines and the "
             "isogenic line are scored by a model that never saw their donor; the other lines were training donors.",
             fontsize=8)
    save_fig(fig, "Part3_MN_2_comparison")

    # 15. Excel
    cv = pd.DataFrame([
        {"analysis": "CNN random tile split", "fields": int(np.isfinite(main["tile"]["field"]).sum()),
         "field_auc": main["tile"]["auc"], "tile_auc": main["tile"]["tile_auc"], "note": "tiles of one field in both"},
        {"analysis": "CNN random field split", "fields": int(np.isfinite(main["field"]["field"]).sum()),
         "field_auc": main["field"]["auc"], "tile_auc": main["field"]["tile_auc"], "note": "Part2 folds"},
        {"analysis": "CNN random well split", "fields": int(np.isfinite(main["well"]["field"]).sum()),
         "field_auc": main["well"]["auc"], "tile_auc": main["well"]["tile_auc"], "note": "Part2 well folds"},
        {"analysis": "CNN donor split", "fields": int(np.isfinite(main["donor"]["field"]).sum()),
         "field_auc": main["donor"]["auc"], "tile_auc": main["donor"]["tile_auc"], "note": f"permutation p {p_cnn:.2f}"}]
        + [{"analysis": f"CNN donor split, training seed {s}", "fields": int(np.isfinite(main["donor"]["field"]).sum()),
            "field_auc": v, "tile_auc": np.nan, "note": f"repeat of the donor split (main seed {SEED_CNN})"}
           for s, v in seed_auc.items()] + [
        {"analysis": "probe random field split", "fields": len(yp), "field_auc": auc_pr_rand, "tile_auc": np.nan,
         "note": "frozen ImageNet features, Part2 folds"},
        {"analysis": "probe random well split", "fields": len(yp), "field_auc": auc_pr_well, "tile_auc": np.nan,
         "note": "frozen ImageNet features, Part2 well folds"},
        {"analysis": "probe donor split", "fields": len(yp), "field_auc": auc_pr_don, "tile_auc": np.nan,
         "note": f"permutation p {p_pr:.2f}"},
        {"analysis": "probe positive control: osmotic stress, mean within held-out donors", "fields": len(sdf),
         "field_auc": auc_pr_st, "tile_auc": np.nan, "note": ""},
        {"analysis": "probe negative control: arbitrary groupings, mean", "fields": len(yp),
         "field_auc": float(np.mean(neg_pr)), "tile_auc": np.nan, "note": f"{len(neg_pr)} groupings"},
        {"analysis": "CNN positive control: osmotic stress, mean within held-out donors", "fields": len(sdf),
         "field_auc": auc_st, "tile_auc": np.nan, "note": f"pooled {auc_st_pool:.3f}"},
        {"analysis": "CNN planted blur, shuffled labels, random field split", "fields": len(y), "field_auc": auc_pc,
         "tile_auc": np.nan, "note": "code check"},
        {"analysis": "CNN planted blur in two donors, donor split", "fields": len(y), "field_auc": auc_pdn,
         "tile_auc": np.nan, "note": f"donors {', '.join(pl_group)}; without blur {auc_pdn0:.3f}"},
        {"analysis": "CNN negative control: labels shuffled within donor and plate, random field split",
         "fields": len(y), "field_auc": auc_sh, "tile_auc": np.nan, "note": f"expected at most {hi_b:.3f}"},
        {"analysis": "CNN negative control: arbitrary groupings, mean", "fields": len(y), "field_auc": float(neg.mean()),
         "tile_auc": np.nan, "note": f"{len(neg)} groupings"},
        {"analysis": "CNN new lines on P28: CTRL6 vs MUT5 and MUT6", "fields": int(new_tab["size"].sum())
         if len(new_tab) else 0, "field_auc": auc_new, "tile_auc": np.nan, "note": "CNN trained on all main tiles"}])
    scores = mdf[["field_index", "field_id", "plate", "cell_line", "donor", "group", "well_id", "fold_random",
                  "fold_well"]].assign(
        n_tiles=cnt[mdf["field_index"]], cnn_tile_split=main["tile"]["field"], cnn_field_split=main["field"]["field"],
        cnn_well_split=main["well"]["field"], cnn_donor_split=main["donor"]["field"], label_shuffled=y_shuf,
        cnn_shuffled=s_sh)
    pr_tab = pd.DataFrame({"field_index": mdf["field_index"].to_numpy()[has], "probe_field_split": s_pr,
                           "probe_well_split": s_pw, "probe_donor_split": s_pd})
    scores = scores.merge(pr_tab, on="field_index", how="left", validate="one_to_one")
    tiles_out = mt[["tile_index", "field_index", "ty", "tx", "plate", "cell_line", "donor", "group"]].assign(
        logit_tile_split=main["tile"]["logit"], fold_tile=f_tile, logit_field_split=main["field"]["logit"],
        logit_well_split=main["well"]["logit"], logit_donor_split=main["donor"]["logit"])
    stress_out = sdf[["field_index", "field_id", "cell_line", "donor", "condition"]].assign(
        n_tiles=cnt[sdf["field_index"]], cnn_score=s_st)
    summary = pd.DataFrame({"item": [
        "main_fields", "main_tiles", "fields_without_tiles", "cnn_auc_tile_split", "cnn_auc_field_split",
        "cnn_auc_well_split", "cnn_auc_donor_split", "cnn_permutation_p"]
        + [f"cnn_auc_donor_split_seed_{s}" for s in seed_auc] + [
        "probe_auc_field_split", "probe_auc_well_split", "probe_auc_donor_split",
        "probe_permutation_p", "handcrafted_auc_field_split", "handcrafted_auc_well_split",
        "handcrafted_auc_donor_split",
        "cnn_positive_control_within", "cnn_planted_code_check", "cnn_planted_two_donors", "cnn_shuffled",
        "cnn_negative_groupings_mean", "isogenic_reading", "cnn_auc_new_lines", "device", "fits", "minutes"],
        "value": [len(mdf), len(mt), len(no_tiles), main["tile"]["auc"], main["field"]["auc"], main["well"]["auc"],
                  main["donor"]["auc"], p_cnn] + list(seed_auc.values()) + [
                  auc_pr_rand, auc_pr_well, auc_pr_don, p_pr, p2cv.get("random field split", np.nan),
                  p2cv.get("random well split", np.nan), p2cv.get("donor split", np.nan), auc_st, auc_pc, auc_pdn, auc_sh, float(neg.mean()),
                  "as expected" if iso_ok else ("not available" if iso_msg.startswith("no ") else "not as expected"),
                  auc_new, dev_msg, len(fits), round(fits["seconds"].sum() / 60, 1)]})
    sett = pd.DataFrame({"setting": list(settings) + ["LR_BACKBONE", "LR_HEAD", "WEIGHT_DECAY", "EVAL_BATCH",
                                                      "SEED_SPLIT", "SEED_CNN", "SEEDS_EXTRA", "SEED_CTRL", "torch",
                                                      "torchvision"],
                         "value": [str(v) for v in settings.values()] + [str(v) for v in (
                             LR_BACKBONE, LR_HEAD, WEIGHT_DECAY, EVAL_BATCH, SEED_SPLIT, SEED_CNN, SEEDS_EXTRA, SEED_CTRL,
                             torch.__version__, torchvision.__version__)]})
    write_xlsx(XLSX, {"Summary": summary, "Settings": sett, "CV_results": cv, "Scores_main": scores,
                      "Tiles_main": tiles_out, "Permutation": perm, "Donor_scores": don_scores,
                      "Positive_control": stress_out, "Isogenic_P16": iso_rows, "New_lines_P28": new_tab,
                      "Fits": fits, "Fit_epochs": ep, "Fig1A_data": pd.DataFrame(f1a), "Fig1B_data": pd.DataFrame(f1b),
                      "Fig1C_data": pd.DataFrame(f1c),
                      "Fig2A_data": pd.DataFrame([r[:2] for r in rows_a], columns=["row", "field_auc"]),
                      "Fig2B_data": pd.DataFrame([r[:2] for r in rows_b], columns=["row", "field_auc"]),
                      "Fig2C_data": pd.DataFrame(f2c)})
    log(f"Wrote {XLSX}")
    log(f"Memory: {peak_memory()}")
    n = {s: sum(1 for gg in LEDGER if gg[1] == s) for s in ("PASS", "WARN", "FAIL")}
    log(f"Guardrails: {n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL")


if __name__ == "__main__":
    main()
