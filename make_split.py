"""
make_split.py - split the In2Se3 images into training(+validation) and a LOCKED test set.

Grouping: images that show the same structure must stay on one side. Groups come from a structure id in the meta
table (src_seed / structure_id) if there is one, otherwise from identical ground-truth labels (same positions and
sites, rounded to --round-px). In the In2Se3 set every image has its own rotation / offset / thickness / dose,
so each image is normally its own group.
Stratification: groups are split separately inside each (dose group x nominal thickness) stratum, so the test set
holds every condition in the same proportion as the training set.

Input: the organisers' folder (meta table with a 'file' column, e.g. images/img_0000.tif, + labels table;
       tab- or comma-separated), or a folder of img_*.tif + labels.csv.
Output (the layout QL_unet.py uses):
  <root>/datasets/unet/<name>/   training images (QL_unet.py makes its validation split from these)
  <root>/datasets/eval/default/  LOCKED TEST images: score them only at the end, never tune on them
Each output keeps the input's columns and delimiter for the meta and labels tables, and the images' sub-folders.

Usage:
  python make_split.py --src <organisers' folder> --root <project folder> --name In2Se3 --test-frac 0.15
"""
import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import QL_unet as ql  # noqa: E402


def fingerprint(p, round_px):
    key = sorted((round(x / round_px), round(y / round_px), t) for x, y, t in p)
    return hashlib.sha1(repr(key).encode()).hexdigest()[:12]


def write_table(path, rows, cols, delim):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, delimiter=delim, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


def delimiter_of(path):
    head = Path(path).open(encoding="utf-8").readline()
    return "\t" if head.count("\t") > head.count(",") else ","


def main():
    ap = argparse.ArgumentParser(description="Split images into training and a locked, stratified test set")
    ap.add_argument("--src", type=Path, required=True, help="folder with the meta table, labels table and images")
    ap.add_argument("--root", type=Path, required=True, help="project folder for QL_unet.py")
    ap.add_argument("--name", default="In2Se3", help="training dataset name under datasets/unet")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round-px", type=float, default=0.05, help="label rounding used to recognise the same structure")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    images, meta, pts, px = ql.load_dataset(a.src)
    meta_file = ql.find_table(a.src, ("meta", "metadata"))
    lab_file = ql.find_table(a.src, ("labels", "label"))
    if "file" not in meta[0] or meta_file is None:
        sys.exit("this script needs a meta table with a 'file' column (one TIF per image)")

    key = next((k for k in ("src_seed", "structure_id", "struct_id", "structure") if k in meta[0]), None)
    groups = [str(m[key]) for m in meta] if key else [fingerprint(p, a.round_px) for p in pts]
    how = f"meta column '{key}'" if key else "identical ground-truth labels"
    cnt = Counter(groups)
    print(f"{len(images)} images, {len(cnt)} structures (grouped by {how}); images per structure: "
          f"{dict(sorted(Counter(cnt.values()).items()))}")

    tkey = "thickness_nominal_nm" if "thickness_nominal_nm" in meta[0] else "thickness_nm"
    first = {}
    for i, g in enumerate(groups):
        first.setdefault(g, i)
    strata = {}
    for g, i in first.items():
        strata.setdefault((str(meta[i].get("level", "")), str(meta[i].get(tkey, ""))), []).append(g)
    rng = np.random.default_rng(a.seed)
    test_g = set()
    for s, gs in sorted(strata.items()):
        gs = sorted(gs)
        rng.shuffle(gs)
        test_g |= set(gs[:int(round(len(gs) * a.test_frac))])
    is_test = np.array([g in test_g for g in groups])

    out_tr = a.root / "datasets" / "unet" / a.name
    out_te = a.root / "datasets" / "eval" / "default"
    for d in (out_tr, out_te):
        if d.exists() and any(d.iterdir()):
            if not a.overwrite:
                sys.exit(f"{d} is not empty (use --overwrite to replace it)")
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)       # Google Drive can leave an empty folder behind after a delete

    meta_raw, lab_raw = ql.read_csv(meta_file), ql.read_csv(lab_file)
    mdl, ldl = delimiter_of(meta_file), delimiter_of(lab_file)
    for d, sel in ((out_tr, ~is_test), (out_te, is_test)):
        ids = {str(int(float(meta[i]["image_id"]))) for i in np.nonzero(sel)[0]}
        mrows = [r for r in meta_raw if str(int(float(r["image_id"]))) in ids]
        for r in mrows:
            (d / r["file"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a.src / r["file"], d / r["file"])
        for side in ("recipe.json",):                          # dataset-wide settings (e.g. pixel size) go to both
            if (a.src / side).exists():
                shutil.copy2(a.src / side, d / side)
        write_table(d / meta_file.name, mrows, list(meta_raw[0]), mdl)
        write_table(d / lab_file.name, [r for r in lab_raw if str(int(float(ql._col(r, "image_id")))) in ids],
                    list(lab_raw[0]), ldl)

    print(f"stratified by dose group x {tkey}:")
    for name, sel in (("train (+validation)", ~is_test), ("TEST (locked)", is_test)):
        idx = np.nonzero(sel)[0]
        lv = Counter(str(meta[i].get("level", "")) for i in idx)
        th = Counter(str(meta[i].get(tkey, "")) for i in idx)
        print(f"  {name:20s}: {len(idx):5d} images, {len({groups[i] for i in idx}):4d} structures, "
              f"dose groups {dict(sorted(lv.items()))}, {tkey} {dict(sorted(th.items()))}")
    leak = {groups[i] for i in np.nonzero(~is_test)[0]} & test_g
    print(f"structures in both sets: {len(leak)} (must be 0)")
    print(f"written: {out_tr}\n         {out_te}")


if __name__ == "__main__":
    main()
