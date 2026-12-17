"""
QL_unet.py - U-Net atom-column localisation for quintuple-layer (QL) In2Se3
Hackathon problem 1.20, Group A. Adapted from the organisers' STO_unet.py (SrTiO3 [001] example).

Changes from STO_unet.py
  1. Pixel size is read per image (TIF metadata JSON "pixel_A", meta.csv, or recipe.json); the hard-coded
     0.10 A/px is only a last-resort default. (In2Se3 img_0000 has 0.099172 A/px: a 0.8 % scale error otherwise.)
  2. Loads either the STO layout (images.tif stack + meta.csv + labels.csv) or a folder of single-image
     TIFs (img_0000.tif, ...) whose metadata is in the TIF description, plus labels.csv.
  3. Atom types are read from the labels (e.g. In, Se) instead of the hard-coded Sr / TiO.
  4. Optional OFFSET HEAD (default on): the U-Net predicts a heatmap plus a sub-pixel offset (dx, dy) to the true
     column centre. Use --no-offset to train the original heatmap-only model (baseline #1, parabola peak fit).
  5. Augmentation: flips AND transposition (all 8 square symmetries), with labels/offsets transformed correctly.
     The lattice is rotated in the simulated images, so in-plane / out-of-plane are NOT the image x / y axes.
  6. Distance evaluation required by 1.20: in-plane, out-of-plane (inside a QL) and van der Waals (vdW) gap
     distances. The layer direction, atomic layers and vdW gaps are found per image from the ground-truth
     positions, so it works for any rotation. Errors are reported in pm (mean +/- SD).
  7. --eval-preds evaluates any other method (Atomap, Gaussian fitting, ...) with the SAME matching and
     distance code, so every method in the comparison table is scored identically.
  8. disp_slope is computed per sublattice (atom type x position inside the QL) instead of per type, because
     one element sits on several layers in a QL.
  9. All messages are in English.

Usage (on the RTX 5090 or Colab)
  python QL_unet.py --check
  python QL_unet.py --train --dataset <folder under datasets/unet> --seed 1
  python QL_unet.py --train --dataset <name> --seed 1 --no-offset --tag heatmap-only     (baseline #1)
  python QL_unet.py --eval --model <dataset>/seed1
  python QL_unet.py --eval-preds atomap_positions.csv --name atomap       (columns: image_id,x_px,y_px[,score])
  python QL_unet.py --summary

Folder layout (change with --root):  <root>/datasets/unet/<dataset>/ , <root>/datasets/eval/<evalset>/ ,
                                     <root>/models/unet/ , <root>/results/unet/
"""
import argparse
import csv
import datetime
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

PIXEL_A_DEFAULT = 0.10      # only used when no pixel size is found anywhere
TRAIN_VERSION = 2
EVAL_VERSION = 5
ROOT = Path(__file__).resolve().parent / "In2Se3_001"
DATA_UNET = EVAL_DEFAULT = MODELS = RESULTS = None


def set_root(root):
    global ROOT, DATA_UNET, EVAL_DEFAULT, MODELS, RESULTS
    ROOT = Path(root).resolve()
    DATA_UNET = ROOT / "datasets" / "unet"
    EVAL_DEFAULT = ROOT / "datasets" / "eval" / "default"
    MODELS = ROOT / "models" / "unet"
    RESULTS = ROOT / "results" / "unet"


set_root(ROOT)

# ----------------------------------------------------------------------------------------------- reading data
LABEL_ALIASES = {"x_px": ("x_px", "x", "col", "x_pix", "xpx"), "y_px": ("y_px", "y", "row", "y_pix", "ypx"),
                 "type": ("type", "element", "species", "atom", "label"), "image_id": ("image_id", "img", "image", "id")}


def read_csv(path):
    """Reads comma- OR tab-separated tables (the In2Se3 meta and labels files are tab-separated)."""
    with open(path, newline="", encoding="utf-8") as f:
        head = f.readline()
        f.seek(0)
        delim = "\t" if head.count("\t") > head.count(",") else ","
        return [{k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k is not None}
                for r in csv.DictReader(f, delimiter=delim)]


def find_table(folder, words):
    """First table in folder whose name contains one of words (meta / label), any of .csv .tsv .txt."""
    folder = Path(folder)
    for w in words:
        for ext in ("csv", "tsv", "txt"):
            if (folder / f"{w}.{ext}").exists():
                return folder / f"{w}.{ext}"
    for w in words:
        hits = sorted(p for p in folder.glob(f"*{w}*") if p.suffix.lower() in (".csv", ".tsv", ".txt"))
        if hits:
            return hits[0]
    return None


def write_csv(path, header, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)
    tmp.replace(path)


def _col(row, key):
    for k in LABEL_ALIASES[key]:
        if k in row and row[k] != "":
            return row[k]
    raise KeyError(f"labels file has no column for '{key}' (tried {LABEL_ALIASES[key]}); columns are {list(row)}")


def read_stack(path):
    from PIL import Image
    im = Image.open(path)
    out = np.empty((getattr(im, "n_frames", 1), im.height, im.width), np.float32)
    for k in range(out.shape[0]):
        im.seek(k)
        out[k] = np.asarray(im, dtype=np.float32)
    return out


def tif_description(path):
    from PIL import Image
    try:
        d = Image.open(path).tag_v2.get(270)
        return json.loads(d) if d else {}
    except Exception:
        return {}


COORD = "px"   # which label columns hold the positions: "px" -> x_px, y_px ; "dm" -> x_px_dm, y_px_dm (set by --coord)


def load_dataset(folder):
    """Returns images (N,H,W) float32, meta (list of dict), pts (list of [(x,y,site)]), px (N,) A/pixel.
    meta[i]['_layers'] holds the label 'layer' (L1..L5) of each column when the labels file has it."""
    folder = Path(folder)
    meta_file = find_table(folder, ("meta", "metadata"))
    meta_rows = read_csv(meta_file) if meta_file else None
    if (folder / "images.tif").exists():                       # organisers' STO layout
        images = read_stack(folder / "images.tif")
        meta = meta_rows
        if meta is None or len(meta) != len(images):
            sys.exit(f"{folder}: images.tif has {len(images)} frames but the meta table has "
                     f"{None if meta is None else len(meta)} rows")
        for i, m in enumerate(meta):
            m.setdefault("image_id", str(i))
    elif meta_rows and "file" in meta_rows[0]:                 # In2Se3 layout: meta table with a 'file' column
        meta = meta_rows
        miss = [m["file"] for m in meta if not (folder / m["file"]).exists()]
        if miss:
            sys.exit(f"{folder}: {len(miss)} images listed in {meta_file.name} are missing, e.g. {miss[:3]}")
        images = np.stack([read_stack(folder / m["file"])[0] for m in meta])
        for m in meta:                                         # pixel size etc. from the TIF if the table lacks it
            for k, v in tif_description(folder / m["file"]).items():
                m.setdefault(str(k), json.dumps(v) if isinstance(v, (list, dict)) else str(v))
    else:                                                      # one TIF per image, metadata in the TIF
        files = sorted(folder.glob("img_*.tif")) or sorted(p for p in folder.glob("*.tif") if p.name != "images.tif")
        if not files:
            sys.exit(f"{folder}: no images.tif and no *.tif images found")
        images = np.stack([read_stack(f)[0] for f in files])
        meta = []
        for k, f in enumerate(files):
            m = {str(a): (json.dumps(b) if isinstance(b, (list, dict)) else str(b)) for a, b in tif_description(f).items()}
            m.setdefault("image_id", re.sub(r"\D", "", f.stem) or str(k))
            m["file"] = f.name
            meta.append(m)
        if meta_rows:                                          # a meta table, if present, adds/overrides columns
            extra = {str(int(float(r.get("image_id", i)))): r for i, r in enumerate(meta_rows)}
            for m in meta:
                m.update(extra.get(str(int(m["image_id"])), {}))
    recipe = folder / "recipe.json"
    rec_px = json.loads(recipe.read_text(encoding="utf-8")).get("pixel_A") if recipe.exists() else None
    px = np.array([float(m.get("pixel_A") or rec_px or PIXEL_A_DEFAULT) for m in meta])
    if not any(m.get("pixel_A") for m in meta) and rec_px is None:
        print(f"  WARNING {folder.name}: no pixel size found, using {PIXEL_A_DEFAULT} A/px")
    lab_file = find_table(folder, ("labels", "label"))
    if lab_file is None:
        sys.exit(f"{folder}: no labels table found (ground-truth column positions are needed)")
    labels = read_csv(lab_file)
    xk, yk = ("x_px_dm", "y_px_dm") if COORD == "dm" else (None, None)
    if xk and xk not in labels[0]:
        sys.exit(f"{lab_file.name} has no {xk} column (--coord dm)")
    pos = {str(int(float(m["image_id"]))): i for i, m in enumerate(meta)}
    pts = [[] for _ in range(len(images))]
    lays = [[] for _ in range(len(images))]
    for r in labels:
        i = pos.get(str(int(float(_col(r, "image_id")))))
        if i is not None:
            x = float(r[xk]) if xk else float(_col(r, "x_px"))
            y = float(r[yk]) if yk else float(_col(r, "y_px"))
            site = r.get("site") or _col(r, "type")             # In / Se_outer / Se_center when 'site' exists
            pts[i].append((x, y, str(site)))
            lays[i].append(r.get("layer") or None)
    for i, m in enumerate(meta):
        m["_layers"] = lays[i] if all(lays[i]) and lays[i] else None
        m.setdefault("level", m.get("group", m.get("dose", "all")))
        cnt = [k for k in m if k.startswith("n_") and str(m[k]).isdigit()]
        if cnt and sum(int(m[k]) for k in cnt) != len(pts[i]):
            print(f"  WARNING {folder.name}: image {m['image_id']} has {len(pts[i])} labels, meta says "
                  f"{sum(int(m[k]) for k in cnt)}")
    return images, meta, pts, px


# ------------------------------------------------------------------------------------------ training targets
def targets(pts, shape, sigma_px, r_off_px):
    """Gaussian heatmap + offset (dx, dy)/r_off to the owning column centre + mask of pixels within r_off."""
    n, (h, w) = len(pts), shape
    hm = np.zeros((n, h, w), np.float16)
    off = np.zeros((n, 2, h, w), np.float16)
    msk = np.zeros((n, h, w), bool)
    for i, p in enumerate(pts):
        best = np.zeros((h, w), np.float32)
        s = float(sigma_px[i])
        r = int(np.ceil(4 * s))
        for x, y, _ in p:
            c0, r0 = int(round(x)), int(round(y))
            ys = np.arange(max(r0 - r, 0), min(r0 + r + 1, h))
            xs = np.arange(max(c0 - r, 0), min(c0 + r + 1, w))
            if len(ys) == 0 or len(xs) == 0:
                continue
            dx, dy = x - xs[None, :], y - ys[:, None]
            g = np.exp(-(dx ** 2 + dy ** 2) / (2 * s ** 2))
            sub = np.ix_(ys, xs)
            win = g > best[sub]
            best[sub] = np.where(win, g, best[sub])
            dxb, dyb = np.broadcast_to(dx, g.shape), np.broadcast_to(dy, g.shape)
            off[i, 0][sub] = np.where(win, dxb / r_off_px[i], off[i, 0][sub])
            off[i, 1][sub] = np.where(win, dyb / r_off_px[i], off[i, 1][sub])
            msk[i][sub] = np.where(win, dx ** 2 + dy ** 2 <= r_off_px[i] ** 2, msk[i][sub])
        hm[i] = best
    return hm, off, msk


def split_by_structure(meta, val_frac):
    """Validation = whole source structures, so the same structure never sits in both sets."""
    key = next((k for k in ("src_seed", "structure_id", "struct_id", "structure") if k in meta[0]), None)
    if key is not None:
        groups = sorted({m[key] for m in meta}, key=lambda v: (len(v), v))
        n_val = max(1, int(round(len(groups) * val_frac)))
        val_g = groups[-n_val:]
        val = np.array([m[key] in val_g for m in meta])
        return np.nonzero(~val)[0], np.nonzero(val)[0], val_g
    # No structure id (In2Se3 set: every image has its own rotation/offset/thickness/dose): a fixed random split by
    # image, stratified by dose group and nominal thickness so validation covers every condition.
    rng = np.random.default_rng(12345)
    strata = {}
    for i, m in enumerate(meta):
        strata.setdefault((m.get("level", ""), m.get("thickness_nominal_nm", m.get("thickness_nm", ""))), []).append(i)
    val = np.zeros(len(meta), bool)
    for idx in strata.values():
        idx = np.array(idx)[rng.permutation(len(idx))]
        val[idx[:int(round(len(idx) * val_frac))]] = True
    return np.nonzero(~val)[0], np.nonzero(val)[0], [f"{len(strata)} strata (dose x thickness), random by image"]


# --------------------------------------------------------------------------------------------------- model
def build_unet(base=32, depth=4, n_out=3):
    import torch
    import torch.nn as nn

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [base * 2 ** k for k in range(depth + 1)]
            self.down = nn.ModuleList([block(1 if k == 0 else ch[k - 1], ch[k]) for k in range(depth)])
            self.pool = nn.MaxPool2d(2)
            self.mid = block(ch[depth - 1], ch[depth])
            self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, stride=2) for k in reversed(range(depth))])
            self.dec = nn.ModuleList([block(2 * ch[k], ch[k]) for k in reversed(range(depth))])
            self.out = nn.Conv2d(ch[0], n_out, 1)       # channel 0 heatmap, channels 1-2 offset (dx, dy)/r_off

        def forward(self, x):
            skips = []
            for d in self.down:
                x = d(x)
                skips.append(x)
                x = self.pool(x)
            x = self.mid(x)
            for up, dec, s in zip(self.up, self.dec, reversed(skips)):
                x = dec(torch.cat([up(x), s], 1))
            return self.out(x)

    return UNet()


# Symmetry ops on (B, C, H, W) tensors. Channel 0 = image or heatmap; for outputs, channels 1, 2 = dx, dy.
def sym_op(t, op, has_offset):
    if op == "fx":
        t = t.flip(-1)
        if has_offset:
            t = t.clone(); t[:, 1] = -t[:, 1]
    elif op == "fy":
        t = t.flip(-2)
        if has_offset:
            t = t.clone(); t[:, 2] = -t[:, 2]
    elif op == "t":
        t = t.transpose(-2, -1)
        if has_offset:
            t = t[:, [0, 2, 1]]
    return t


def tta_ops(square):
    base = [(), ("fx",), ("fy",), ("fx", "fy")]
    return base + [o + ("t",) for o in base] if square else base


# ----------------------------------------------------------------------------------------- peaks -> positions
def decode(hm, off, thr, min_dist_px, r_off_px):
    """Peaks of the heatmap; position = heatmap-weighted vote of (pixel + offset) over the 3x3 neighbourhood,
    or the 3-point parabola refinement of the original script when off is None."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(hm, dtype=np.float32))[:, None]
    out = []
    H, W = hm.shape[1:]
    for i in range(len(hm)):
        k = 2 * int(round(min_dist_px[i] / 2)) + 1
        mx = F.max_pool2d(t[i:i + 1], k, stride=1, padding=k // 2)
        ys, xs = np.nonzero(((t[i:i + 1] == mx) & (t[i:i + 1] > thr))[0, 0].numpy())
        h = hm[i]
        res = []
        for y, x in zip(ys, xs):
            if off is not None:
                y0, y1, x0, x1 = max(y - 1, 0), min(y + 2, H), max(x - 1, 0), min(x + 2, W)
                wgt = np.clip(h[y0:y1, x0:x1], 0, None)
                vy, vx = np.mgrid[y0:y1, x0:x1]
                px_ = vx + off[i, 0, y0:y1, x0:x1] * r_off_px[i]
                py_ = vy + off[i, 1, y0:y1, x0:x1] * r_off_px[i]
                sw = wgt.sum()
                fx, fy = (float((wgt * px_).sum() / sw), float((wgt * py_).sum() / sw)) if sw > 0 else (float(x), float(y))
            else:
                dx = dy = 0.0
                if 0 < x < W - 1:
                    a, b, c = h[y, x - 1], h[y, x], h[y, x + 1]
                    den = a - 2 * b + c
                    dx = 0.5 * (a - c) / den if den < 0 else 0.0
                if 0 < y < H - 1:
                    a, b, c = h[y - 1, x], h[y, x], h[y + 1, x]
                    den = a - 2 * b + c
                    dy = 0.5 * (a - c) / den if den < 0 else 0.0
                fx, fy = x + float(np.clip(dx, -0.5, 0.5)), y + float(np.clip(dy, -0.5, 0.5))
            res.append((fx, fy, float(h[y, x])))
        res.sort(key=lambda v: -v[2])
        keep = []
        for v in res:
            if all((v[0] - u[0]) ** 2 + (v[1] - u[1]) ** 2 >= min_dist_px[i] ** 2 for u in keep):
                keep.append(v)
        out.append(keep)
    return out


# ------------------------------------------------------------------------------------ crystal frame and pairs
def layer_candidates(G, px, bin_A=0.15, n_cand=4, min_sep_deg=8.0):
    """Candidate layer normals (degrees), sharpest first: directions along which projected positions bunch up.
    Atom columns usually bunch up along several directions (layers AND columns across layers), so several are kept."""
    span = np.ptp(G, 0).max() if len(G) else 1
    bins = max(int(span * px / bin_A), 10)
    angs = np.arange(0, 180, 0.25)
    sc = np.empty(len(angs))
    for k, a in enumerate(np.deg2rad(angs)):
        h, _ = np.histogram(G @ np.array([np.sin(a), np.cos(a)]), bins=bins)
        sc[k] = float((h.astype(float) ** 2).sum())
    cand = []
    for k in np.argsort(sc)[::-1]:
        if all(min(abs(angs[k] - c), 180 - abs(angs[k] - c)) >= min_sep_deg for c in cand):
            cand.append(float(angs[k]))
        if len(cand) == n_cand:
            break
    return cand


def _layers_along(G, px, deg, gap_A, vdw_factor):
    a = np.deg2rad(deg)
    n = np.array([np.sin(a), np.cos(a)])
    tdir = np.array([n[1], -n[0]])
    s = G @ n
    order = np.argsort(s)
    lid = np.empty(len(G), int)
    cur, centres, members = 0, [], [[order[0]]]
    for a, b in zip(order[:-1], order[1:]):
        if (s[b] - s[a]) * px > gap_A:
            cur += 1
            members.append([])
        members[-1].append(b)
    for k, mem in enumerate(members):
        lid[mem] = k
        centres.append(float(s[mem].mean()))
    sp = np.diff(centres) * px
    vdw = sp > vdw_factor * np.median(sp) if len(sp) else np.zeros(0, bool)
    in_ql = np.zeros(len(centres), int)
    for k in range(1, len(centres)):
        in_ql[k] = 0 if vdw[k - 1] else in_ql[k - 1] + 1
    return dict(n=n, t=tdir, lid=lid, centres=np.array(centres), spacing_A=sp, vdw=vdw, in_ql=in_ql, normal_deg=deg)


def _apply_labels(L, labels):
    """Use the ground-truth layer labels (L1..L5): purity of each found layer, vdW gaps = L5|L1 boundaries,
    position inside the QL from the label number."""
    lab = np.array(labels, dtype=object)
    major, pur = [], []
    for k in range(len(L["centres"])):
        vals, cnts = np.unique(lab[L["lid"] == k].astype(str), return_counts=True)
        major.append(vals[np.argmax(cnts)])
        pur.append(cnts.max() / cnts.sum())
    num = [int(re.sub(r"\D", "", v) or 0) for v in major]
    top = max(num) if num else 5
    vdw = np.array([{a, b} == {1, top} for a, b in zip(num[:-1], num[1:])], bool)
    return L | dict(vdw=vdw, in_ql=np.array(num) - 1, purity=float(np.average(pur, weights=np.bincount(L["lid"]))),
                    layer_labels=major)


def crystal_layers(G, px, gap_A=0.6, vdw_factor=1.3, normal_deg=None, labels=None):
    """Layer id per column, layer centres (along n), vdW flag per layer spacing, index of each layer inside its QL.
    With layer labels (L1..L5) in the labels file: the normal is the candidate whose found layers are label-pure,
    and vdW gaps are the L5|L1 boundaries. Without labels: the sharpest candidate whose spacings show the QL
    signature (regular layers interrupted by wider vdW gaps). normal_deg (--layer-normal-deg) overrides the search."""
    if normal_deg is not None:
        L = _layers_along(G, px, float(normal_deg), gap_A, vdw_factor) | {"auto": False}
        return _apply_labels(L, labels) if labels else L
    if labels:
        tried = [_apply_labels(_layers_along(G, px, d, gap_A, vdw_factor), labels) for d in layer_candidates(G, px)]
        best = max(tried, key=lambda L: L["purity"])
        return best | {"auto": True, "no_vdw": best["purity"] < 0.95}
    tried = []
    for deg in layer_candidates(G, px):
        L = _layers_along(G, px, deg, gap_A, vdw_factor)
        tried.append(L)
        nv = int(L["vdw"].sum())
        # QL signature: at least one vdW gap, and every QL (between gaps) holds 3-7 layers
        if nv >= 1:
            gaps = np.nonzero(L["vdw"])[0]
            inner = np.diff(gaps)
            if len(inner) == 0 or np.all((inner >= 3) & (inner <= 7)):
                return L | {"auto": True}
    return tried[0] | {"auto": True, "no_vdw": True}


def gt_pairs(G, L, px, inplane_factor=1.6):
    """Neighbour pairs in the ground truth: ('in', j, k) same layer, ('out', j, k) adjacent layers inside a QL,
    ('vdw', j, k) across a vdW gap. Pairs use nearest neighbours, so each column has at most one partner per layer."""
    pairs = []
    t = G @ L["t"]
    nl = len(L["centres"])
    for k in range(nl):
        idx = np.nonzero(L["lid"] == k)[0]
        if len(idx) >= 2:
            o = idx[np.argsort(t[idx])]
            d = np.hypot(*(G[o[1:]] - G[o[:-1]]).T)
            ok = d <= inplane_factor * np.median(d)
            pairs += [("in", int(a), int(b)) for a, b, g in zip(o[:-1], o[1:], ok) if g]
        if k + 1 < nl:
            nxt = np.nonzero(L["lid"] == k + 1)[0]
            if len(idx) and len(nxt):
                kind = "vdw" if L["vdw"][k] else "out"
                D = np.hypot(G[idx, None, 0] - G[None, nxt, 0], G[idx, None, 1] - G[None, nxt, 1])
                seen = set()
                for a, j in enumerate(idx):
                    b = nxt[int(np.argmin(D[a]))]
                    if (j, b) not in seen:
                        seen.add((j, b))
                        pairs.append((kind, int(j), int(b)))
    return pairs


def lattice_fit(P):
    if len(P) < 6:
        return None
    c = P[np.argmin(((P - P.mean(0)) ** 2).sum(1))]
    v = P - c
    near = np.argsort(np.hypot(*v.T))[1:9]
    a1 = v[near[0]]
    a2 = next((v[o] for o in near[1:] if abs(a1[0] * v[o][1] - a1[1] * v[o][0]) > 0.5 * np.hypot(*a1) * np.hypot(*v[o])), None)
    if a2 is None:
        return None
    A, origin = np.array([a1, a2]).T, c
    for _ in range(2):
        nn_ = np.round(np.linalg.solve(A, (P - origin).T)).T
        X = np.c_[nn_, np.ones(len(nn_))]
        coef, *_ = np.linalg.lstsq(X, P, rcond=None)
        A, origin = coef[:2].T, coef[2]
    return X @ coef


# ----------------------------------------------------------------------------------------------- matching
def match(pred, gt, tol_px, margin_px, size):
    from scipy.optimize import linear_sum_assignment
    inside = lambda x, y: margin_px <= x <= size - 1 - margin_px and margin_px <= y <= size - 1 - margin_px
    P = np.array([(x, y) for x, y, *_ in pred]) if pred else np.zeros((0, 2))
    G = np.array([(x, y) for x, y, *_ in gt]) if gt else np.zeros((0, 2))
    pairs = []
    if len(P) and len(G):
        D = np.hypot(P[:, None, 0] - G[None, :, 0], P[:, None, 1] - G[None, :, 1])
        r, c = linear_sum_assignment(np.where(D <= tol_px, D, 1e6))
        pairs = [(i, j) for i, j in zip(r, c) if D[i, j] <= tol_px]
    mp, mg = {i for i, _ in pairs}, {j for _, j in pairs}
    tp = [(i, j) for i, j in pairs if inside(*G[j])]
    fn = [j for j in range(len(G)) if j not in mg and inside(*G[j])]
    fp = [i for i in range(len(P)) if i not in mp and inside(*P[i])]
    n_gt = sum(1 for j in range(len(G)) if inside(*G[j]))
    return tp, fn, fp, n_gt, P, G


def env_info(torch=None):
    info = dict(python=sys.version.split()[0], os=f"{platform.system()} {platform.release()}")
    if torch is not None:
        info.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    return info


# ------------------------------------------------------------------------------------------------ training
def train_one(args, dataset, seed):
    import torch
    import torch.nn.functional as F
    ds_dir = DATA_UNET / dataset
    name = f"{dataset}__{args.tag}" if args.tag else dataset
    out = MODELS / name / f"seed{seed}"
    if (out / "model.pt").exists() and not args.overwrite:
        old = json.loads((out / "config.json").read_text(encoding="utf-8")).get("train_version", 1) \
            if (out / "config.json").exists() else 0
        if old == TRAIN_VERSION:
            print(f"  {name} seed{seed}: model exists, skipping training (use --overwrite to retrain)")
            return out, False
        print(f"  {name} seed{seed}: model from training version {old} -> retraining with version {TRAIN_VERSION}")
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    t0 = time.perf_counter()
    images, meta, pts, px = load_dataset(ds_dir)
    use_off = not args.no_offset
    sig_px, roff_px = args.sigma_gt_A / px, args.offset_radius_A / px
    hm, off, msk = targets(pts, images.shape[1:], sig_px, roff_px)
    tr, va, val_groups = split_by_structure(meta, args.val_frac)
    X = torch.from_numpy(images).to(dev, torch.float16)[:, None]
    Y = torch.from_numpy(np.concatenate([hm[:, None], off], 1) if use_off else hm[:, None]).to(dev)
    M = torch.from_numpy(msk).to(dev)[:, None]
    va_t = torch.from_numpy(va).to(dev)
    print(f"  {name} seed{seed}: train {len(tr)} images, validation {len(va)} (structures {val_groups[:6]}), "
          f"device {dev}, loss {args.loss}{' + offset L1 x' + str(args.offset_weight) if use_off else ''}, "
          f"GT width {args.sigma_gt_A} A, pixel {px.min():.6f}-{px.max():.6f} A, setup {time.perf_counter() - t0:.0f} s",
          flush=True)

    def hm_loss(p, y, reduction="mean"):
        if args.loss == "l1":
            e = (p - y).abs()
        elif args.loss == "wmse":
            e = (1 + args.wmse_alpha * y) * (p - y) ** 2
        else:
            e = (p - y) ** 2
        return e.sum() if reduction == "sum" else e.mean()

    def full_loss(p, y, m):
        lh = hm_loss(p[:, :1], y[:, :1])
        if not use_off:
            return lh, lh.detach(), torch.zeros((), device=p.device)
        mm = m.expand(-1, 2, -1, -1).float()
        lo = ((p[:, 1:] - y[:, 1:]).abs() * mm).sum() / mm.sum().clamp(min=1)
        return lh + args.offset_weight * lo, lh.detach(), lo.detach()

    n_out = 3 if use_off else 1
    model = build_unet(args.base, args.depth, n_out).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=args.lr_patience, min_lr=args.min_lr)
    amp = dev.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if (amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16   # real bf16 needs Ampere+ (L4/A100/RTX 30-50); T4 only emulates it -> fp16 + loss scaling
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
    print(f"  mixed precision: {str(amp_dtype).split('.')[-1] if amp else 'off (fp32)'}", flush=True)
    rng = np.random.default_rng(seed)
    square = images.shape[1] == images.shape[2]

    def batch(idx):
        x, y, m = X[idx].float(), Y[idx].float(), M[idx]
        for op in (("fx", "fy", "t") if (square and not args.no_transpose) else ("fx", "fy")):
            sel = torch.from_numpy(rng.random(len(idx)) < 0.5).to(dev)
            if sel.any():
                x[sel] = sym_op(x[sel], op, False)
                y[sel] = sym_op(y[sel], op, use_off)
                m[sel] = sym_op(m[sel], op, False)
        return x, y, m

    def new_perm():
        return torch.from_numpy(tr[rng.permutation(len(tr))]).to(dev)

    def val_loss():
        model.eval()
        tot, toth, toto, n = 0.0, 0.0, 0.0, 0
        with torch.no_grad(), torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            for k in range(0, len(va), 64):
                idx = va_t[k:k + 64]
                p = model(X[idx].float()).float()
                l, lh, lo = full_loss(p, Y[idx].float(), M[idx])
                tot += l.item() * len(idx); toth += lh.item() * len(idx); toto += lo.item() * len(idx); n += len(idx)
        model.train()
        return tot / n, toth / n, toto / n

    out.mkdir(parents=True, exist_ok=True)
    log = [["step", "epoch", "train_loss", "val_loss", "val_heatmap_loss", "val_offset_loss", "lr", "elapsed_s"]]
    best, best_step, bad, run_loss, run_n, best_state = np.inf, 0, 0, 0.0, 0, None
    model.train()
    perm, pos = new_perm(), 0
    step = 0
    for step in range(1, args.max_steps + 1):
        if pos + args.batch > len(perm):
            perm, pos = new_perm(), 0
        x, y, m = batch(perm[pos:pos + args.batch])
        pos += args.batch
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            p = model(x).float()
        loss, _, _ = full_loss(p, y, m)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        run_loss += loss.detach()
        run_n += 1
        if step % args.eval_every == 0 or step == args.max_steps:
            vl, vh, vo = val_loss()
            log.append([step, f"{step * args.batch / len(tr):.2f}", f"{float(run_loss) / run_n:.6g}", f"{vl:.6g}",
                        f"{vh:.6g}", f"{vo:.6g}", f"{opt.param_groups[0]['lr']:.3g}", f"{time.perf_counter() - t0:.0f}"])
            sched.step(vl)
            run_loss, run_n = 0.0, 0
            if vl < best:
                best, best_step, bad = vl, step, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if args.checkpoint:                   # survive a Colab disconnect: best model so far, on disk
                    torch.save({"state_dict": best_state, "config": dict(
                        train_version=TRAIN_VERSION, dataset=dataset, seed=seed, base=args.base, depth=args.depth,
                        n_out=n_out, offset=use_off, offset_radius_A=args.offset_radius_A, coord=COORD,
                        sigma_gt_A=args.sigma_gt_A, best_step=best_step, best_val_loss=best, partial=True)},
                        out / "checkpoint.pt")
            else:
                bad += 1
            el = time.perf_counter() - t0
            print(f"    step {step}/{args.max_steps} ({el / 60:.1f} min, ~{el / step * (args.max_steps - step) / 60:.0f} min left at most): "
                  f"train {log[-1][2]}, val {vl:.6g} (heatmap {vh:.4g}, offset {vo:.4g}); best {best:.6g} @ {best_step}, "
                  f"no improvement {bad}/{args.patience}", flush=True)
            if bad >= args.patience:
                break
    minutes = (time.perf_counter() - t0) / 60
    cfg = dict(train_version=TRAIN_VERSION, dataset=dataset, dataset_dir=str(ds_dir), seed=seed, n_train=int(len(tr)),
               n_val=int(len(va)), val_groups=[str(g) for g in val_groups], base=args.base, depth=args.depth,
               n_out=n_out, offset=use_off, coord=COORD, offset_radius_A=args.offset_radius_A, offset_weight=args.offset_weight,
               sigma_gt_A=args.sigma_gt_A, loss=args.loss, wmse_alpha=args.wmse_alpha if args.loss == "wmse" else None,
               tag=args.tag, optimizer="AdamW", lr=args.lr, weight_decay=args.weight_decay, batch=args.batch,
               schedule=f"plateau x0.5 (patience {args.lr_patience} checks, min {args.min_lr})",
               max_steps=args.max_steps, eval_every=args.eval_every, patience=args.patience, stopped_step=step,
               best_step=best_step, best_val_loss=best, amp=str(amp_dtype).split('.')[-1] if amp else 'off',
               augment="flip lr/ud" + ("" if (args.no_transpose or not square) else " + transpose"), minutes=minutes,
               environment=env_info(torch), finished=f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    torch.save({"state_dict": best_state, "config": json.loads(json.dumps(cfg))}, out / "model.pt")
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(log)
    print(f"  {name} seed{seed}: done in {minutes:.1f} min, best step {best_step}/{step}, val loss {best:.6g}", flush=True)
    return out, True


# ------------------------------------------------------------------------------------------------ inference
def predict(model, images, dev, n_out, batch=32, tta=True):
    """Returns heatmaps (N,H,W) and offsets (N,2,H,W) or None. TTA averages the 8 (square) or 4 symmetries."""
    import torch
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    ops = tta_ops(images.shape[1] == images.shape[2]) if tta else [()]
    has_off = n_out == 3
    out = np.empty((len(images), n_out) + images.shape[1:], np.float32)
    try:
        with torch.no_grad():
            for k in range(0, len(images), batch):
                x = torch.from_numpy(images[k:k + batch]).to(dev)[:, None]
                acc = 0
                for seq in ops:
                    xi = x
                    for op in seq:
                        xi = sym_op(xi, op, False)
                    y = model(xi).float()
                    for op in reversed(seq):
                        y = sym_op(y, op, has_off)
                    acc = acc + y
                out[k:k + batch] = (acc / len(ops)).cpu().numpy()
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved
    return out[:, 0], (out[:, 1:] if has_off else None)


def load_model(path, dev):
    import torch
    ck = torch.load(path, map_location=dev, weights_only=True)
    cfg = ck["config"]
    m = build_unet(cfg["base"], cfg["depth"], cfg.get("n_out", 1)).to(dev)
    m.load_state_dict(ck["state_dict"])
    return m, cfg


# ----------------------------------------------------------------------------------------------- evaluation
def eval_suffix(folder):
    folder = Path(folder)
    return "" if folder.resolve() == EVAL_DEFAULT.resolve() else f"__{folder.name}"


def score(args, name, out_dir, images, meta, pts, px, preds, hm=None):
    """Same scoring for every method: matching, position bias/precision, disp_slope and the 1.20 distances."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sfx = eval_suffix(args.evalset)
    types = sorted({t for p in pts for *_, t in p})
    rows, drows, lrows, agg, dagg = [], [], [], {}, {}
    cagg = {}                       # crystal-frame errors per (level, layer label, site)
    size = images.shape[-1]
    for i, m in enumerate(meta):
        lev = str(m.get("level", "all"))
        tol, margin = args.tol_A / px[i], args.margin_A / px[i]
        tp, fn, fp, n_gt, P, G = match(preds[i], pts[i], tol, margin, size)
        a = agg.setdefault(lev, {t: dict(tp=0, fn=0, e=[], dpg=0.0, dgg=0.0, nd=0) for t in types} | {"fp": 0, "n_gt": 0})
        a["fp"] += len(fp)
        a["n_gt"] += n_gt
        gtype = [t for *_, t in pts[i]]
        nd = args.layer_normal_deg if args.layer_normal_deg is not None else m.get("layer_normal_deg") or None
        L = crystal_layers(G, px[i], args.layer_gap_A, args.vdw_factor, nd, m.get("_layers")) if len(G) >= 4 else None
        fit = {}
        if L is not None:
            how = "no QL signature found" if L.get("no_vdw") else ("auto" if L.get("auto") else "forced")
            if "purity" in L:
                how += f", label purity {L['purity']:.3f}"
            lrows.append([m.get("image_id", i), lev, len(L["centres"]), int(L["vdw"].sum()), f"{L['normal_deg']:.2f}",
                          m.get("rotation_deg", ""), how, " ".join(f"{s:.3f}" for s in L["spacing_A"]),
                          " ".join(L.get("layer_labels", []))])
            for key in {(gtype[j], int(L["in_ql"][L["lid"][j]])) for j in range(len(G))}:
                idx = [j for j in range(len(G)) if (gtype[j], int(L["in_ql"][L["lid"][j]])) == key]
                f_ = lattice_fit(G[idx])
                if f_ is not None:
                    fit.update({j: f_[k] for k, j in enumerate(idx)})
        sc = {gj: pi for pi, gj in tp}
        if L is not None and L.get("layer_labels"):    # crystal frame: c axis = layer normal n, in-plane = t
            labs = L["layer_labels"]
            num = [int(re.sub(r"\D", "", v) or 0) for v in labs]
            qlid = np.concatenate([[0], np.cumsum(L["vdw"])])          # which QL each found layer belongs to
            mid = (min(num) + max(num)) / 2                             # L3 for L1..L5
            def to_centre(k):                                           # +1/-1 along n toward the middle of its own QL
                same = [j for j in range(len(num)) if qlid[j] == qlid[k] and num[j] != num[k]]
                if not same or num[k] == mid:
                    return 0.0
                j = same[0]                                             # label order fixes the QL's orientation
                orient = np.sign((L["centres"][j] - L["centres"][k]) * (num[j] - num[k]))
                return float(orient * np.sign(mid - num[k]))
            for pi, gj in tp:
                k = int(L["lid"][gj])
                e = (P[pi] - G[gj]) * px[i] * 100                     # pm
                ec, et = float(e @ L["n"]), float(e @ L["t"])
                sgn = to_centre(k)                                    # + = toward the middle of its own QL
                cagg.setdefault((lev, labs[k], gtype[gj]), []).append((ec * sgn if sgn else np.nan, ec, et))
        for pi, gj in tp:
            t = gtype[gj]
            ex, ey = (P[pi, 0] - G[gj, 0]) * px[i] * 100, (P[pi, 1] - G[gj, 1]) * px[i] * 100
            a[t]["tp"] += 1
            a[t]["e"].append((ex, ey))
            dg = dp = ("", "")
            if gj in fit:
                g_, p_ = (G[gj] - fit[gj]) * px[i] * 100, (P[pi] - fit[gj]) * px[i] * 100
                a[t]["dpg"] += float(g_ @ p_)
                a[t]["dgg"] += float(g_ @ g_)
                a[t]["nd"] += 1
                dg, dp = (f"{g_[0]:.3f}", f"{g_[1]:.3f}"), (f"{p_[0]:.3f}", f"{p_[1]:.3f}")
            s_ = preds[i][pi][2] if len(preds[i][pi]) > 2 else ""
            rows.append([m.get("image_id", i), lev, t, "TP", f"{ex:.3f}", f"{ey:.3f}", s_, m.get("thickness_nm", ""), m.get("rotation_deg", ""), *dg, *dp])
        for gj in fn:
            t = gtype[gj]
            a[t]["fn"] += 1
            v = ""
            if hm is not None:
                yy, xx = np.mgrid[0:images.shape[1], 0:images.shape[2]]
                v = f"{hm[i][(xx - G[gj, 0]) ** 2 + (yy - G[gj, 1]) ** 2 <= tol ** 2].max():.4f}"
            rows.append([m.get("image_id", i), lev, t, "FN", "", "", v, m.get("thickness_nm", ""), m.get("rotation_deg", ""), "", "", "", ""])
        for pi in fp:
            s_ = preds[i][pi][2] if len(preds[i][pi]) > 2 else ""
            rows.append([m.get("image_id", i), lev, "", "FP", "", "", s_, m.get("thickness_nm", ""), m.get("rotation_deg", ""), "", "", "", ""])
        if L is not None:                                     # 1.20 distances: only pairs whose two columns are matched
            for kind, j, k in gt_pairs(G, L, px[i]):
                if j in sc and k in sc:
                    vg, vp = G[k] - G[j], P[sc[k]] - P[sc[j]]
                    axis = L["t"] if kind == "in" else L["n"]
                    d_err = (np.hypot(*vp) - np.hypot(*vg)) * px[i] * 100
                    c_err = (abs(vp @ axis) - abs(vg @ axis)) * px[i] * 100
                    dagg.setdefault((lev, kind), []).append((d_err, c_err))
                    drows.append([m.get("image_id", i), lev, kind, gtype[j], gtype[k], f"{np.hypot(*vg) * px[i]:.4f}",
                                  f"{abs(vg @ axis) * px[i]:.4f}", f"{d_err:.3f}", f"{c_err:.3f}"])
    head = ["model", "level", "type", "n_gt", "detected", "detection_rate", "false_per_gt", "bias_x_pm", "bias_y_pm",
            "prec_x_pm", "prec_y_pm", "rms_pm", "disp_slope", "disp_rms_gt_pm", "tta", "eval_version"]
    summ = []
    for lev, a in agg.items():
        for t in types:
            e = np.array(a[t]["e"]) if a[t]["e"] else np.zeros((0, 2))
            n = a[t]["tp"] + a[t]["fn"]
            b = e.mean(0) if len(e) else [np.nan, np.nan]
            s = e.std(0) if len(e) else [np.nan, np.nan]
            rms = float(np.sqrt((e ** 2).sum(1).mean())) if len(e) else np.nan
            # displacements from the ideal lattice must be real (> 1 pm rms) for the slope to mean anything
            slope = a[t]["dpg"] / a[t]["dgg"] if a[t]["nd"] and np.sqrt(a[t]["dgg"] / (2 * a[t]["nd"])) > 1.0 else np.nan
            drms = np.sqrt(a[t]["dgg"] / (2 * a[t]["nd"])) if a[t]["nd"] else np.nan
            summ.append([name, lev, t, n, a[t]["tp"], f"{a[t]['tp'] / max(n, 1):.5f}", f"{a['fp'] / max(a['n_gt'], 1):.5f}",
                         f"{b[0]:.3f}", f"{b[1]:.3f}", f"{s[0]:.3f}", f"{s[1]:.3f}", f"{rms:.3f}", f"{slope:.4f}",
                         f"{drms:.3f}", int(not args.no_tta), EVAL_VERSION])
    # main numbers (dist_err_*) = error of the spacing ALONG THE CRYSTAL AXIS: in-plane along the layers, out-of-plane
    # and vdW gap along c (proposal: layer spacing defined along the c-axis). euclid_* = straight-line distance.
    dhead = ["model", "level", "distance", "n_pairs", "dist_err_mean_pm", "dist_err_sd_pm", "dist_err_mae_pm",
             "dist_err_ci95_pm", "euclid_err_mean_pm", "euclid_err_sd_pm", "eval_version"]
    dsumm = []
    for (lev, kind), v in sorted(dagg.items()):
        v = np.array(v)
        dsumm.append([name, lev, kind, len(v), f"{v[:, 1].mean():.3f}", f"{v[:, 1].std():.3f}",
                      f"{np.abs(v[:, 1]).mean():.3f}", f"{1.96 * v[:, 1].std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan:.3f}",
                      f"{v[:, 0].mean():.3f}", f"{v[:, 0].std():.3f}", EVAL_VERSION])
    write_csv(out_dir / f"eval_columns{sfx}.csv", ["image_id", "level", "type", "status", "err_x_pm", "err_y_pm", "score",
                                                    "thickness_nm", "rotation_deg", "gt_dx_pm", "gt_dy_pm", "pred_dx_pm",
                                                    "pred_dy_pm"], rows)
    write_csv(out_dir / f"eval_summary{sfx}.csv", head, summ)
    write_csv(out_dir / f"eval_distances{sfx}.csv", ["image_id", "level", "distance", "type_a", "type_b", "gt_dist_A",
                                                      "gt_component_A", "dist_err_pm", "comp_err_pm"], drows)
    write_csv(out_dir / f"eval_distance_summary{sfx}.csv", dhead, dsumm)
    chead = ["model", "level", "layer", "site", "n", "c_bias_toward_QL_centre_pm", "c_bias_ci95_pm", "c_prec_pm",
             "inplane_prec_pm", "eval_version"]
    csumm = []
    for (lev, lab, site), v in sorted(cagg.items()):
        v = np.array(v, float)
        tw = v[~np.isnan(v[:, 0]), 0]
        b = f"{tw.mean():.3f}" if len(tw) else "n/a"
        ci = f"{1.96 * tw.std(ddof=1) / np.sqrt(len(tw)):.3f}" if len(tw) > 1 else "n/a"
        csumm.append([name, lev, lab, site, len(v), b, ci, f"{v[:, 1].std():.3f}", f"{v[:, 2].std():.3f}", EVAL_VERSION])
    if csumm:
        write_csv(out_dir / f"eval_crystal_bias{sfx}.csv", chead, csumm)
    write_csv(out_dir / f"eval_layers{sfx}.csv", ["image_id", "level", "n_layers", "n_vdw_gaps", "layer_normal_deg",
                                                   "meta_rotation_deg", "how", "layer_spacings_A", "layer_labels"], lrows)
    print(f"  evaluated {name}: {len(images)} images, pixel {px.min():.6f}-{px.max():.6f} A -> {out_dir}")
    print(f"    {'level':>8} {'type':>5} {'detect':>8} {'false/gt':>9} {'bias x/y (pm)':>15} {'prec x/y (pm)':>15} {'disp_slope':>10}")
    for r in summ:
        print(f"    {r[1]:>8} {r[2]:>5} {float(r[5]):8.4f} {float(r[6]):9.4f} {float(r[7]):7.2f}/{float(r[8]):<7.2f} "
              f"{float(r[9]):7.2f}/{float(r[10]):<7.2f} {float(r[12]):10.3f}")
    print(f"    {'level':>8} {'distance':>8} {'pairs':>7} {'spacing err mean +/- SD (pm)':>30} {'MAE (pm)':>9}   (along the crystal axis)")
    for r in dsumm:
        print(f"    {r[1]:>8} {r[2]:>8} {r[3]:>7} {float(r[4]):12.2f} +/- {float(r[5]):<9.2f} {float(r[6]):9.2f}")
    if csumm:
        print(f"    {'level':>8} {'layer':>5} {'site':>9} {'n':>6} {'c-axis bias toward QL centre (pm)':>34} {'prec c / in-plane (pm)':>23}")
        for r in csumm:
            bias = r[5] if r[5] == 'n/a' else f"{float(r[5]):+.2f} +/- {float(r[6]):.2f}"
            print(f"    {r[1]:>8} {r[2]:>5} {r[3]:>9} {r[4]:>6} {bias:>34} {float(r[7]):11.2f} / {float(r[8]):<8.2f}")
        print("    (+ = shifted toward the middle of its own QL, i.e. toward its In neighbour for L1/L5; +/- is the 95 % CI; "
              "L3 is the centre: no direction)")
    if lrows:
        nv = [r[3] for r in lrows]
        bad = sum(r[6].startswith("no QL signature found") for r in lrows)
        print(f"    layers found per image: {min(r[2] for r in lrows)}-{max(r[2] for r in lrows)}, vdW gaps {min(nv)}-{max(nv)}"
              f"; images without a QL signature: {bad} (check eval_layers{sfx}.csv; if needed use --layer-normal-deg, "
              f"--layer-gap-A or --vdw-factor)")


def evaluate(args, model_dir):
    import torch
    model_dir = Path(model_dir)
    if not model_dir.is_absolute():
        model_dir = MODELS / model_dir
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    mfile = model_dir / "model.pt"
    if not mfile.exists() and (model_dir / "checkpoint.pt").exists():
        mfile = model_dir / "checkpoint.pt"
        print(f"  {model_dir.name}: no finished model.pt, evaluating the training checkpoint (interrupted run)")
    model, cfg = load_model(mfile, dev)
    images, meta, pts, px = load_dataset(args.evalset)
    t0 = time.perf_counter()
    n_out = cfg.get("n_out", 1)
    hm, off = predict(model, images, dev, n_out, tta=not args.no_tta)
    preds = decode(hm, off, args.thr, args.min_dist_A / px, cfg.get("offset_radius_A", 0.4) / px)
    print(f"  prediction {time.perf_counter() - t0:.0f} s ({'offset head' if off is not None else 'heatmap + parabola'})")
    score(args, f"{model_dir.parent.name}/{model_dir.name}", model_dir, images, meta, pts, px, preds, hm)


def evaluate_external(args):
    """Score positions from any other method (Atomap, Gaussian fit, ...) with the identical code."""
    images, meta, pts, px = load_dataset(args.evalset)
    pos = {str(int(m["image_id"])): i for i, m in enumerate(meta)}
    preds = [[] for _ in range(len(images))]
    for r in read_csv(args.eval_preds):
        i = pos.get(str(int(float(_col(r, "image_id")))))
        if i is not None:
            preds[i].append((float(_col(r, "x_px")), float(_col(r, "y_px")), float(r.get("score") or 1.0)))
    score(args, f"external/{args.name}", RESULTS / "external" / args.name, images, meta, pts, px, preds)


def eval_version(model_dir, sfx=""):
    f = Path(model_dir) / f"eval_summary{sfx}.csv"
    if not f.exists():
        return 0
    r = read_csv(f)
    return int(r[0].get("eval_version") or 1) if r else 0


def summary(args):
    sfx = eval_suffix(args.evalset)
    dirs = sorted(p.parent for p in MODELS.glob("*/seed*/model.pt")) + sorted(p for p in (RESULTS / "external").glob("*") if p.is_dir())
    dirs = [d for d in dirs if eval_version(d, sfx) == EVAL_VERSION]
    if not dirs:
        sys.exit(f"no results with evaluation version {EVAL_VERSION} (run --eval-all or --eval-preds first)")
    rows = [r for d in dirs for r in read_csv(d / f"eval_summary{sfx}.csv")]
    drows = [r for d in dirs if (d / f"eval_distance_summary{sfx}.csv").exists() for r in read_csv(d / f"eval_distance_summary{sfx}.csv")]
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / f"comparison{sfx}.csv", list(rows[0]), [list(r.values()) for r in rows])
    if drows:
        write_csv(RESULTS / f"comparison_distances{sfx}.csv", list(drows[0]), [list(r.values()) for r in drows])
    print(f"saved {RESULTS / f'comparison{sfx}.csv'} and comparison_distances{sfx}.csv ({len(dirs)} methods)")
    meth = sorted({r["model"] for r in rows})
    print(f"{'method':<44} {'min detect':>10} {'max false/gt':>12} {'rms (pm)':>9} {'in-plane':>14} {'out-of-plane':>14} {'vdW gap':>14}")
    for mth in meth:
        rr = [r for r in rows if r["model"] == mth]
        det = min(float(r["detection_rate"]) for r in rr)
        fpg = max(float(r["false_per_gt"]) for r in rr)
        w = np.array([float(r["detected"]) for r in rr])      # weight every atom equally (90 % of images are noisy)
        rms = np.sqrt(np.nansum(w * np.array([float(r["rms_pm"]) for r in rr]) ** 2) / max(w.sum(), 1))
        cells = []
        for kind in ("in", "out", "vdw"):
            v = [r for r in drows if r["model"] == mth and r["distance"] == kind]
            if v:
                w = np.array([int(r["n_pairs"]) for r in v])
                mu = np.average([float(r["dist_err_mean_pm"]) for r in v], weights=w)
                sd = np.average([float(r["dist_err_sd_pm"]) for r in v], weights=w)
                cells.append(f"{mu:6.2f}+/-{sd:<5.2f}")
            else:
                cells.append("-")
        ok = "PASS" if det >= 0.99 and fpg <= 0.01 else "-"
        print(f"{mth:<44} {det:10.4f} {fpg:12.4f} {rms:9.2f} {cells[0]:>14} {cells[1]:>14} {cells[2]:>14}  {ok}")


def coord_offset(images, pts, px, r_A=0.25, max_img=50):
    """Mean (image centroid - label) over all columns, in pixels. ~0 -> the label columns match the image's pixel
    convention; ~+-0.5 -> they are shifted by half a pixel (use the other columns: --coord px / dm)."""
    d = []
    for i in range(min(len(images), max_img)):
        im = images[i].astype(float)
        s = r_A / px[i]                      # Gaussian window width (px)
        r = int(np.ceil(2.5 * s)) + 2
        for x, y, _ in pts[i]:
            cx, cy = x, y
            ok = True
            for _ in range(15):              # iterative Gaussian-weighted centroid: walks onto the actual peak
                c0, r0 = int(round(cx)), int(round(cy))
                if not (r <= c0 < im.shape[1] - r and r <= r0 < im.shape[0] - r):
                    ok = False
                    break
                win = im[r0 - r:r0 + r + 1, c0 - r:c0 + r + 1]
                yy, xx = np.mgrid[r0 - r:r0 + r + 1, c0 - r:c0 + r + 1]
                w = np.clip(win - np.percentile(win, 20), 0, None) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s ** 2))
                if w.sum() <= 0:
                    ok = False
                    break
                nx, ny = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
                done = abs(nx - cx) + abs(ny - cy) < 1e-3
                cx, cy = nx, ny
                if done:
                    break
            if ok and abs(cx - x) < 1.5 and abs(cy - y) < 1.5:
                d.append((cx - x, cy - y))
    d = np.array(d)
    return (d.mean(0), np.median(d, 0), len(d)) if len(d) else (None, None, 0)


def check(args):
    missing = []
    for mod in ("torch", "scipy", "PIL"):
        try:
            mm = __import__(mod)
            print(f"  {mod} {getattr(mm, '__version__', '')}")
        except ImportError:
            missing.append(mod)
    if missing:
        sys.exit(f"missing packages {missing}: pip install torch scipy pillow")
    import torch
    print("environment:", env_info(torch))
    sets = sorted(p.name for p in DATA_UNET.glob("*") if p.is_dir())
    print(f"U-Net datasets in {DATA_UNET}: {sets}")
    for s in sets[:3]:
        try:
            im, me, pt, px = load_dataset(DATA_UNET / s)
            print(f"  {s}: {len(im)} images {im.shape[1:]}, pixel {px.min():.6f}-{px.max():.6f} A, "
                  f"sites {sorted({t for p in pt for *_, t in p})}, columns/image {np.mean([len(p) for p in pt]):.0f}, "
                  f"layer labels {'yes' if me[0].get('_layers') else 'no'}")
            mean, med, n = coord_offset(im, pt, px)
            if n:
                verdict = ("labels sit on the atom peaks" if np.all(np.abs(med) < 0.15) else
                           "labels are about HALF A PIXEL off the peaks: use the other columns (--coord px / dm)"
                           if np.all(np.abs(np.abs(med) - 0.5) < 0.2) else "unclear: overlay labels on an image")
                print(f"    coordinate check (--coord {COORD}, {n} columns): image centroid - label = "
                      f"median {med[0]:+.3f}/{med[1]:+.3f} px (x/y), mean {mean[0]:+.3f}/{mean[1]:+.3f} px -> {verdict}")
        except SystemExit as e:
            print(f"  {s}: cannot load ({e})")
    print(f"evaluation set: {args.evalset} ({'found' if Path(args.evalset).exists() else 'MISSING'})")
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    m = build_unet(args.base, args.depth, 1 if args.no_offset else 3).to(dev)
    print(f"U-Net parameters {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M, training version {TRAIN_VERSION}, "
          f"evaluation version {EVAL_VERSION}")
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr)
    x = torch.randn(args.batch, 1, 192, 192, device=dev)
    amp = dev.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if (amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
    t0 = time.perf_counter()
    for k in range(6):
        if k == 1:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            loss = m(x).float().pow(2).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / 5
    print(f"one training step (batch {args.batch}) {per * 1e3:.0f} ms -> at most {per * args.max_steps / 60:.0f} min for "
          f"{args.max_steps} steps")
    print("check finished (no files written)")


def parse():
    ap = argparse.ArgumentParser(description="U-Net atom-column localisation for quintuple-layer materials (problem 1.20)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--train", action="store_true")
    g.add_argument("--train-all", action="store_true")
    g.add_argument("--eval", action="store_true")
    g.add_argument("--eval-all", action="store_true", help="evaluate trained models that lack current-version results")
    g.add_argument("--eval-preds", type=Path, help="CSV of positions from another method (image_id,x_px,y_px[,score])")
    g.add_argument("--summary", action="store_true")
    ap.add_argument("--root", type=Path, help=f"project folder (default {ROOT})")
    ap.add_argument("--name", default="external", help="method name for --eval-preds (e.g. atomap, gaussian, joint-gauss)")
    ap.add_argument("--dataset", help="folder name under <root>/datasets/unet")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--model", help="'<dataset>/seed<k>' under <root>/models/unet")
    ap.add_argument("--evalset", type=Path, help="evaluation folder (default <root>/datasets/eval/default)")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--sigma-gt-A", dest="sigma_gt_A", type=float, default=0.4)
    ap.add_argument("--no-offset", action="store_true", help="heatmap only + parabola peaks (original STO model)")
    ap.add_argument("--offset-radius-A", dest="offset_radius_A", type=float, default=0.4,
                    help="pixels within this distance of a column learn the offset")
    ap.add_argument("--offset-weight", type=float, default=0.1, help="weight of the offset L1 loss (check both losses in train_log.csv)")
    ap.add_argument("--no-transpose", action="store_true", help="flips only (no transposition) in augmentation")
    ap.add_argument("--loss", choices=["mse", "wmse", "l1"], default="mse")
    ap.add_argument("--wmse-alpha", dest="wmse_alpha", type=float, default=9.0)
    ap.add_argument("--tag", help="suffix for models with non-default settings (models/unet/<dataset>__<tag>)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--lr-patience", type=int, default=4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--val-frac", type=float, default=1 / 6)
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--min-dist-A", dest="min_dist_A", type=float, default=1.5)
    ap.add_argument("--tol-A", dest="tol_A", type=float, default=0.5, help="matching tolerance (problem 1.20: 0.5 A)")
    ap.add_argument("--margin-A", dest="margin_A", type=float, default=0.8)
    ap.add_argument("--layer-gap-A", type=float, default=0.6, help="columns closer than this along the layer normal share a layer")
    ap.add_argument("--vdw-factor", type=float, default=1.3, help="a layer spacing > factor x median spacing is a vdW gap")
    ap.add_argument("--coord", choices=["px", "dm"], default="px",
                    help="label columns for positions: px = x_px/y_px, dm = x_px_dm/y_px_dm (run --check to see which fits)")
    ap.add_argument("--layer-normal-deg", type=float, default=None,
                    help="force the layer-normal angle in degrees (same convention as layer_normal_deg in eval_layers.csv)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--checkpoint", action=argparse.BooleanOptionalAction, default=True,
                    help="save the best model so far to <model>/checkpoint.pt during training (default on)")
    a = ap.parse_args()
    global COORD
    COORD = a.coord
    if a.root:
        set_root(a.root)
    a.evalset = Path(a.evalset) if a.evalset else EVAL_DEFAULT
    if not a.evalset.is_absolute():
        a.evalset = ROOT / a.evalset
    if a.train and not a.dataset:
        ap.error("--train needs --dataset")
    if a.eval and not a.model:
        ap.error("--eval needs --model")
    if a.tag is not None and (not (a.train or a.train_all) or not re.fullmatch(r"[A-Za-z0-9.\-]+", a.tag)):
        ap.error("--tag only with --train/--train-all, letters, digits, '.' and '-' only")
    nondefault = a.loss != "mse" or a.sigma_gt_A != 0.4 or a.no_offset or a.offset_radius_A != 0.4 or a.offset_weight != 0.1
    if (a.train or a.train_all) and not a.tag and nondefault:
        ap.error("non-default training settings need --tag (so the default model is not overwritten)")
    return a


if __name__ == "__main__":
    A = parse()
    if A.check:
        check(A)
    elif A.summary:
        summary(A)
    elif A.eval:
        evaluate(A, A.model)
    elif A.eval_preds:
        evaluate_external(A)
    elif A.eval_all:
        sfx = eval_suffix(A.evalset)
        todo = [p.parent for p in sorted(MODELS.glob("*/seed*/model.pt")) if A.overwrite or eval_version(p.parent, sfx) != EVAL_VERSION]
        print(f"models to evaluate: {len(todo)} (evaluation version {EVAL_VERSION}, set {Path(A.evalset).name})")
        for k, md in enumerate(todo, 1):
            print(f"[{k}/{len(todo)}]", end="")
            evaluate(A, md)
    else:
        sets = [A.dataset] if A.train else sorted(p.name for p in DATA_UNET.glob("*") if p.is_dir())
        seeds = [A.seed] if A.train else A.seeds
        for ds in sets:
            for sd in seeds:
                md, trained = train_one(A, ds, sd)
                if not A.no_eval and (trained or eval_version(md, eval_suffix(A.evalset)) != EVAL_VERSION):
                    if Path(A.evalset).exists():
                        evaluate(A, md)
                    else:
                        print(f"  no evaluation set ({A.evalset}): evaluation skipped")
