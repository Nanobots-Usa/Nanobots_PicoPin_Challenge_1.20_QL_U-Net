"""
predict.py - find the atom columns in one STEM image with PicoPin (all 3 models) and measure the distances.

    python predict.py my_image.tif --pixel-size 0.099172

The pixel size is in angstrom per pixel. Output, in the folder picopin_output (change with --out):
    <image>_positions.csv   one row per atom column: x, y in pixels and angstrom, confidence, near_edge, layer
    <image>_distances.csv   one row per neighbour pair: in-plane, out-of-plane or vdW gap, in angstrom
If the layers of the crystal cannot be identified, the program says so and writes no distances.

PicoPin was trained and tested on simulated beta-In2Se3 images only. Check the result yourself on anything else.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

import QL_unet as ql

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model" / "PicoPin_Nanobots_v1_fp16.pt"
EDGE_A = 0.8             # columns closer than this to the image edge were not scored in our test
VDW_FACTOR = 1.3         # a layer spacing above 1.3 x the median spacing is a van der Waals gap
KINDS = {"in": "in-plane", "out": "out-of-plane", "vdw": "vdW gap"}


def load_models(path=MODEL, dev="cpu"):
    """The model file is loaded as data only (weights_only=True), so it cannot run code."""
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
    nets = []
    for m in bundle["models"]:
        c = m["config"]
        net = ql.build_unet(c["base"], c["depth"], c["n_out"])
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in m["state_dict"].items()})
        nets.append(net.to(dev).eval())
    return bundle, nets


def read_image(path):
    """Grey image as float32. Colour images are converted to grey; only the first frame of a stack is used."""
    from PIL import Image
    if path.suffix.lower() in (".dm3", ".dm4"):
        sys.exit("Gatan .dm3/.dm4 files are not supported. Export the image as a TIF first and note its pixel size.")
    if path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as im:
            a = np.asarray(im.convert("L") if im.mode in ("P", "LA", "RGB", "RGBA", "CMYK", "YCbCr") else im)
    a = np.asarray(a, np.float32)
    if a.ndim != 2 or min(a.shape) < 32 or not np.isfinite(a).all():
        sys.exit(f"{path.name}: expected one 2D image of at least 32 x 32 pixels without missing values, got {a.shape}")
    return a


def prepare(image, pixel_A, train_pixel_A):
    """Same pixel size and brightness range as the training images. Returns the image and the resize factor."""
    f = train_pixel_A / pixel_A                                   # old pixels per new pixel
    if abs(f - 1) < 1e-3:
        f = 1.0
    else:
        if f > 1:                                                 # shrinking: blur first to avoid aliasing
            image = ndimage.gaussian_filter(image, 0.5 * np.sqrt(f ** 2 - 1))
        h, w = (int((n - 1) / f) + 1 for n in image.shape)
        if min(h, w) < 32:
            sys.exit("The image covers too small an area at this pixel size. Is the pixel size in angstrom per pixel?")
        if h * w > 4096 ** 2:
            sys.exit("The image covers too large an area at this pixel size. Is the pixel size in angstrom per pixel?")
        image = ndimage.map_coordinates(image, np.mgrid[0:h, 0:w] * f, order=3, mode="nearest")
    lo, hi = np.percentile(image, [1, 99])                        # the training images have 1 % -> 0 and 99 % -> 1
    if hi <= lo:
        sys.exit("The image has no contrast.")
    return ((image - lo) / (hi - lo)).astype(np.float32), f


def find_columns(image, pixel_A, bundle, nets, dev="cpu"):
    """Atom columns as an array of (x, y, confidence), in pixels of the original image (pixel centres at integers)."""
    train_px, d = bundle["input"]["pixel_A"], bundle["decode"]
    x, f = prepare(image, pixel_A, train_px)
    h, w = x.shape
    step = 2 ** bundle["architecture"]["depth"]                   # the network needs sides that divide by 16
    x = np.pad(x, ((0, -h % step), (0, -w % step)), mode="reflect")[None]
    out = [ql.predict(net, x, dev, 3) for net in nets]
    hm, off = (np.mean([o[k] for o in out], axis=0) for k in (0, 1))
    found = ql.decode(hm, off, d["threshold"], [d["min_dist_A"] / train_px], [d["offset_radius_A"] / train_px])[0]
    H, W = x.shape[1:]                                            # drop columns that exist only in the padding
    found = np.array([c for c in found if (W == w or c[0] <= w - 0.5) and (H == h or c[1] <= h - 0.5)]).reshape(-1, 3)
    return found * [f, f, 1]


def find_layers(xy, pixel_A):
    """Layers and van der Waals gaps from the positions alone, or None if the layer pattern is not recognised."""
    if len(xy) < 20:
        return None
    layers = ql.crystal_layers(xy, pixel_A, vdw_factor=VDW_FACTOR)
    return None if layers.get("no_vdw") else layers


def find_distances(xy, pixel_A, layers):
    """Neighbour pairs as (kind, j, k, distance in A, part of it across the layers in A)."""
    vec = [(kind, j, k, (xy[k] - xy[j]) * pixel_A) for kind, j, k in ql.gt_pairs(xy, layers, pixel_A)]
    same = [np.hypot(*v) for kind, _, _, v in vec if kind == "in"]
    # The nearest column in the next layer is at most half an in-plane spacing to the side. If it is further away,
    # the true neighbour lies outside the image, so the pair is left out.
    side = 0.6 * np.median(same) if same else 0.0
    return [(kind, j, k, float(np.hypot(*v)), abs(float(v @ layers["n"]))) for kind, j, k, v in vec
            if kind == "in" or abs(float(v @ layers["t"])) <= side]


def main():
    ap = argparse.ArgumentParser(description="Find atom columns and distances in one STEM image with PicoPin.")
    ap.add_argument("image", type=Path, help="image file: .tif, .png, .jpg or .npy")
    ap.add_argument("--pixel-size", type=float, required=True, help="angstrom per pixel, e.g. 0.099172")
    ap.add_argument("--out", type=Path, default=Path("picopin_output"), help="output folder")
    args = ap.parse_args()
    if not args.image.is_file():
        sys.exit(f"File not found: {args.image}")
    if not args.pixel_size > 0:
        sys.exit("--pixel-size must be a positive number (angstrom per pixel)")

    px = args.pixel_size
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = read_image(args.image)
    bundle, nets = load_models(dev=dev)
    cols = find_columns(image, px, bundle, nets, dev)
    xy = cols[:, :2]
    h, w = image.shape
    edge = EDGE_A / px
    inside = (xy[:, 0] >= edge) & (xy[:, 0] <= w - 1 - edge) & (xy[:, 1] >= edge) & (xy[:, 1] <= h - 1 - edge)
    keep = np.nonzero(inside)[0]                                  # distances use only columns away from the edge
    layers = find_layers(xy[keep], px)

    layer_of = {int(i): int(k) + 1 for i, k in zip(keep, layers["lid"])} if layers else {}
    args.out.mkdir(parents=True, exist_ok=True)
    f_pos, f_dist = (args.out / f"{args.image.stem}_{n}.csv" for n in ("positions", "distances"))
    ql.write_csv(f_pos, ["column", "x_px", "y_px", "x_A", "y_A", "confidence", "near_edge", "layer"],
                 [[i + 1, f"{x:.4f}", f"{y:.4f}", f"{x * px:.4f}", f"{y * px:.4f}", f"{s:.3f}", int(not inside[i]),
                   layer_of.get(i, "")] for i, (x, y, s) in enumerate(cols)])
    print(f"{len(nets)} models, {dev.type} | {len(cols)} atom columns found, {len(cols) - len(keep)} of them within "
          f"{EDGE_A} A of the edge\nsaved {f_pos}")

    f_dist.unlink(missing_ok=True)                                # never leave distances from an earlier run behind
    if layers is None:
        print("The layers of the crystal could not be identified in this image, so no distances are reported.")
    else:
        rows, values = [], {k: [] for k in KINDS}
        for kind, j, k, d, along in find_distances(xy[keep], px, layers):
            values[kind].append((d, along))
            rows.append([KINDS[kind], keep[j] + 1, keep[k] + 1, f"{d:.4f}", f"{along:.4f}"])
        ql.write_csv(f_dist, ["type", "column_1", "column_2", "distance_A", "across_layers_A"], rows)
        print(f"saved {f_dist}\n{len(layers['centres'])} layers, {int(layers['vdw'].sum())} van der Waals gaps")
        for kind, v in values.items():
            if v:
                d, along = np.mean(v, axis=0)
                print(f"  {KINDS[kind]:<13} {len(v):>4} pairs, mean distance {d:.3f} A"
                      + ("" if kind == "in" else f", mean spacing across the layers {along:.3f} A"))
    print("Note: PicoPin was tested on simulated beta-In2Se3 images only.")


if __name__ == "__main__":
    main()
