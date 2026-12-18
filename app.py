"""
app.py - a simple web page for PicoPin.

    pip install -r requirements.txt
    streamlit run app.py

The science is in predict.py; this file only shows it. The texts and numbers of the tabs are read from README.md.
"""
import csv
import hashlib
import html
import io
import re
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

import predict as pp

HERE = Path(__file__).resolve().parent
README = (HERE / "README.md").read_text(encoding="utf-8")
SAMPLES = {
    "Synthetic 1: clean": "synthetic_1_clean.png",
    "Synthetic 2: tilted": "synthetic_2_tilted.png",
    "Synthetic 3: noisy": "synthetic_3_noisy.png",
}
TEAL, AMBER, NAVY = (45, 212, 191), (245, 165, 36), (10, 20, 36)
# name, colour and marker of each atom type (the same three groups and marker shapes as in the notebook)
SITES = {"In": ("In (indium)", (255, 92, 122), "circle"),
         "Se_outer": ("Se, outer layers", (45, 212, 191), "square"),
         "Se_center": ("Se, middle layer", (178, 148, 255), "triangle")}
UNKNOWN = ("type not identified", (205, 216, 230), "circle")
SITE_NOTE = ("The AI finds where the atoms are, not which element they are. The colours come from each atom's place in the "
             "five-layer sheet (Se, In, Se, In, Se), so they are right only if the crystal is β-In₂Se₃.")
SPLIT_A = 1.6              # out-of-plane spacings below / above this are the short / long step inside a sheet
MAX_SIDE = 1536            # larger images (at the model's pixel size) would need too much memory
HONEST = ("Tested on simulated β-In₂Se₃ images only. We have not shown that PicoPin works on real images "
          "or on other materials.")

CSS = """
<style>
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: #A9BACF; font-size: 1rem; opacity: 1;}
.block-container {max-width: 1260px; padding: 5rem 2rem 4rem;}
h1.pp-title {font-size: 3.4rem; font-weight: 750; letter-spacing: -.02em; line-height: 1.05; padding: 0; margin: 0;}
p.pp-sub {font-size: 1.35rem; color: #A9BACF; margin: .3rem 0 1rem;}
.pp-steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1rem;}
.pp-step {display: flex; align-items: center; gap: .9rem; background: #101C32; border: 1px solid #22344F;
          border-radius: 14px; padding: .85rem 1.2rem; font-size: 1.15rem; color: #A9BACF;}
.pp-step b {display: inline-flex; width: 2.1rem; height: 2.1rem; align-items: center; justify-content: center;
            border-radius: 50%; border: 2px solid #3A5172; color: #A9BACF; flex: none;}
.pp-step.on {border-color: #2DD4BF; color: #FFFFFF; background: #10293A;}
.pp-step.on b {background: #2DD4BF; border-color: #2DD4BF; color: #0A1424;}
.pp-step.done b {border-color: #2DD4BF; color: #2DD4BF;}
.pp-note {border-left: 4px solid #5B7699; background: #101C32; border-radius: 8px; padding: .75rem 1.1rem;
          color: #D3DEEB; margin: 0 0 .9rem; font-size: 1.1rem;}
.pp-cards {display: grid; gap: 1rem; margin: 1.2rem 0 1.4rem;}
.pp-card {background: #101C32; border: 1px solid #22344F; border-radius: 16px; padding: 1.2rem 1.3rem;}
.pp-card .k {font-size: 1.02rem; color: #A9BACF;}
.pp-card .v {font-size: 2.5rem; font-weight: 700; color: #2DD4BF; line-height: 1.25; white-space: nowrap;}
.pp-card .v small {font-size: 1.2rem; font-weight: 500; color: #A9BACF; margin-left: .3rem;}
.pp-card .sd {font-size: 1.05rem; line-height: 1.5; color: #A9BACF; margin: .1rem 0 .6rem; padding-bottom: .6rem;
              border-bottom: 1px solid #22344F;}
.pp-card .sd b {color: #FFFFFF;}
.pp-card .s {font-size: 1rem; line-height: 1.45; color: #D3DEEB;}
.pp-card.gap {border-color: #8A6420;}
.pp-card.gap .v {color: #F5A524;}
.pp-card ul, .pp-card ol {margin: .4rem 0 0; padding-left: 1.3rem;}
.pp-card li {margin-bottom: .6rem; line-height: 1.5;}
.pp-legend {display: flex; flex-wrap: wrap; gap: .4rem 1.6rem; color: #D3DEEB; font-size: 1rem; margin-top: .2rem;}
.pp-legend i {display: inline-block; width: .85rem; height: .85rem; border-radius: 50%; margin-right: .5rem;}
button[data-baseweb="tab"] p, [data-testid="stTab"] p {font-size: 1.25rem !important; font-weight: 600;}
[data-testid="stImage"] img {border-radius: 12px;}
[data-testid="stBaseButton-primary"] {color: #0A1424; min-height: 3.1rem;}
[data-testid="stBaseButton-primary"] p {font-size: 1.2rem; font-weight: 700;}
[data-testid="stMarkdownContainer"] table {width: 100%; border-collapse: collapse; margin: .6rem 0 1.2rem;}
[data-testid="stMarkdownContainer"] th {color: #A9BACF; text-align: left; font-weight: 600;}
[data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td
    {border: 0; border-bottom: 1px solid #22344F; padding: .8rem .9rem; vertical-align: top;}
[data-testid="stMain"] {scrollbar-gutter: stable;}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p, li, td, th) {font-size: 1.1rem; line-height: 1.55;}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p.pp-sub {font-size: 1.35rem;}
[data-testid="stMarkdownContainer"] a, [data-testid="stMarkdownContainer"] code {color: #2DD4BF !important;}
@media (max-width: 1100px) {.pp-cards, .pp-steps {grid-template-columns: 1fr !important;}}
</style>
"""


# ------------------------------------------------------------------------------------------------ README.md as the source
def section(title):
    """Text of one '## title' section of README.md. Images, and links to files of the repository, become plain text."""
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", README, re.S | re.M)
    if not m:
        return f"*The section \"{title}\" was not found in README.md.*"
    text = re.sub(r"^!\[.*?\]\(.*?\)\n+\*.*?\*\n", "", m[1], flags=re.S | re.M)        # figure and its caption
    return re.sub(r"\[([^\]]+)\]\((?!https?:)[^)]+\)", r"\1", text).strip()


def table_rows(text):
    """Cells of the first markdown table in text, without the header and the bold marks."""
    rows = [[c.strip().replace("**", "") for c in ln.strip().strip("|").split("|")]
            for ln in text.splitlines() if ln.startswith("|")]
    return rows[2:]


# ------------------------------------------------------------------------------------------------ analysis (predict.py)
@st.cache_resource(show_spinner=False)
def models():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return *pp.load_models(dev=dev), dev


class Problem(Exception):
    """Something the user should read in plain words."""


def open_image(name, data):
    """predict.read_image needs a file and may stop the program; here every failure becomes a readable message."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("image" + Path(name).suffix.lower())
        path.write_bytes(data)
        try:
            return pp.read_image(path)
        except SystemExit as e:
            if path.suffix in (".dm3", ".dm4"):
                raise Problem(str(e)) from None
            raise Problem("PicoPin needs one flat image of at least 32 x 32 pixels, without missing values.") from None
        except Exception:
            raise Problem("This file could not be read as an image. Please use a .tif, .png, .jpg or .npy file.") from None


def find_sites(image, xy, px, layers):
    """Atom type of every column from its place in the sheet Se-In-Se-In-Se, counted from the vdW gaps ("" = unknown).
    This assumes beta-In2Se3. As a check, the In columns must be brighter than the Se columns, or no type is given."""
    none = np.full(len(xy), "", dtype=object)
    if not layers:
        return none
    order = ["Se_outer", "In", "Se_center", "In", "Se_outer"]
    sheets = np.split(np.arange(len(layers["centres"])), np.nonzero(layers["vdw"])[0] + 1)
    of_layer = [""] * len(layers["centres"])
    for i, sheet in enumerate(sheets):
        first, last = i == 0, i == len(sheets) - 1
        if len(sheet) > 5 or (len(sheet) < 5 and not (first or last)):
            continue                                              # not a five-layer sheet
        names = order[-len(sheet):] if first else order[:len(sheet)]     # a sheet cut off by the image: count from its gap
        for k, s in zip(sheet, names):
            of_layer[k] = s
    away = np.abs((xy @ np.asarray(layers["n"]))[:, None] - np.asarray(layers["centres"])[None]) * px
    near = away.argmin(1)
    sites = np.array([of_layer[k] if away[i, k] < 0.5 else "" for i, k in enumerate(near)], dtype=object)
    smooth = ndimage.gaussian_filter(image, 0.25 / px)
    light = ndimage.map_coordinates(smooth, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")
    is_in, is_se = sites == "In", np.isin(sites, ["Se_outer", "Se_center"])
    if not is_in.any() or not is_se.any() or np.median(light[is_in]) <= np.median(light[is_se]):
        return none
    return sites


def analyse(image, px):
    """The same steps as main() in predict.py."""
    bundle, nets, dev = models()
    scale = px / bundle["input"]["pixel_A"]
    if image.shape[0] * image.shape[1] * scale ** 2 > MAX_SIDE ** 2:
        raise Problem("This image covers too large an area for this app. Please crop it, or check the pixel size.")
    try:
        cols = pp.find_columns(image, px, bundle, nets, dev)
    except SystemExit as e:
        raise Problem("This image looks blank: it has no bright and dark areas to work with."
                      if "contrast" in str(e) else str(e)) from None
    xy = cols[:, :2]
    h, w = image.shape
    edge = pp.EDGE_A / px
    inside = (xy[:, 0] >= edge) & (xy[:, 0] <= w - 1 - edge) & (xy[:, 1] >= edge) & (xy[:, 1] <= h - 1 - edge)
    keep = np.nonzero(inside)[0]
    layers = pp.find_layers(xy[keep], px)
    pairs = pp.find_distances(xy[keep], px, layers) if layers else []
    return dict(cols=cols, inside=inside, keep=keep, layers=layers, pairs=pairs, sites=find_sites(image, xy, px, layers))


def to_csv(header, rows):
    f = io.StringIO(newline="")
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)
    return f.getvalue().encode("utf-8")


def positions_csv(r, px):
    layer_of = {int(i): int(k) + 1 for i, k in zip(r["keep"], r["layers"]["lid"])} if r["layers"] else {}
    return to_csv(["column", "x_px", "y_px", "x_A", "y_A", "confidence", "near_edge", "layer",
                   "type_from_layer"],
                  [[i + 1, f"{x:.4f}", f"{y:.4f}", f"{x * px:.4f}", f"{y * px:.4f}", f"{s:.3f}",
                    int(not r["inside"][i]), layer_of.get(i, ""), r["sites"][i]] for i, (x, y, s) in enumerate(r["cols"])])


def distances_csv(r):
    keep = r["keep"]
    return to_csv(["type", "column_1", "column_2", "distance_A", "across_layers_A"],
                  [[pp.KINDS[kind], keep[j] + 1, keep[k] + 1, f"{d:.4f}", f"{a:.4f}"] for kind, j, k, d, a in r["pairs"]])


# ------------------------------------------------------------------------------------------------ pictures
def picture(image):
    """The image as an enlarged grey picture, and the enlargement."""
    lo, hi = np.percentile(image, [0.5, 99.8])
    grey = np.clip((image - lo) / max(float(hi - lo), 1e-9), 0, 1) * 255
    f = 1200 / max(image.shape)
    size = (max(round(image.shape[1] * f), 1), max(round(image.shape[0] * f), 1))
    return Image.fromarray(grey.astype(np.uint8)).resize(size, Image.Resampling.BICUBIC).convert("RGB"), f


def marked_picture(image, r, px, show_layers, show_gaps):
    pic, f = picture(image)
    over = Image.new("RGBA", pic.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(over)
    at = lambda p: tuple((np.asarray(p, float) + 0.5) * f)             # pixel centres are at whole numbers
    L = r["layers"]
    if L:
        n, t, reach = np.asarray(L["n"]), np.asarray(L["t"]), 2 * sum(image.shape)
        ends = lambda s: (at(n * s - t * reach), at(n * s + t * reach))
        c = L["centres"]
        if show_gaps:
            for k in np.nonzero(L["vdw"])[0]:
                rim = 0.22 * (c[k + 1] - c[k])
                a, b = ends(c[k] + rim), ends(c[k + 1] - rim)
                draw.polygon([a[0], a[1], b[1], b[0]], fill=AMBER + (120,))
        if show_layers:
            for s in c:
                draw.line(ends(s), fill=(169, 186, 207, 120), width=2)
    rad = float(np.clip(0.27 / px * f, 2.5, 13))
    for (x, y, _), ok, site in zip(r["cols"], r["inside"], r["sites"]):
        cx, cy = at((x, y))
        _, colour, shape = SITES.get(site, UNKNOWN)
        style = dict(fill=colour + (255,), outline=NAVY + (255,), width=2) if ok else dict(outline=colour + (255,), width=4)
        if shape == "square":
            q = rad * 0.9
            draw.rectangle((cx - q, cy - q, cx + q, cy + q), **style)
        elif shape == "triangle":
            q = rad * 1.2
            draw.polygon([(cx, cy - q), (cx + q, cy + 0.8 * q), (cx - q, cy + 0.8 * q)], **style)
        else:
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), **style)
    return Image.alpha_composite(pic.convert("RGBA"), over).convert("RGB")


# ------------------------------------------------------------------------------------------------ page pieces
def put(text, where=st):
    where.markdown(text, unsafe_allow_html=True)


def steps(where, active):
    names = ["Choose an image", "AI finds the atoms", "See the distances"]
    put('<div class="pp-steps">' + "".join(
        f'<div class="pp-step {"on" if i == active else "done" if i < active else ""}"><b>{i}</b>{n}</div>'
        for i, n in enumerate(names, 1)) + "</div>", where)


def note(text):
    put(f'<div class="pp-note">{html.escape(text)}</div>')


def cards(items):
    """items: (label, value, unit, sentence, is_gap)"""
    put(f'<div class="pp-cards" style="grid-template-columns: repeat({len(items)}, 1fr)">' + "".join(
        f'<div class="pp-card{" gap" if gap else ""}"><div class="k">{k}</div><div class="v">{v}<small>{u}</small></div>'
        f'<div class="s">{s}</div></div>' for k, v, u, s, gap in items) + "</div>")


def spacings(r):
    """(name, values in angstrom, sentence, is_gap) of the four distances of this image."""
    get = lambda kind, col, ok=lambda a: True: [p[col] for p in r["pairs"] if p[0] == kind and ok(p[4])]
    return [("In-plane spacing", get("in", 3), "Average distance between neighbours in the same layer.", False),
            ("Short layer step", get("out", 4, lambda a: a < SPLIT_A),
             "Out-of-plane spacing between the layers that sit closest together.", False),
            ("Long layer step", get("out", 4, lambda a: a >= SPLIT_A),
             "Out-of-plane spacing between the layers deeper inside a sheet.", False),
            ("vdW gap", get("vdw", 4), "The wider space between two sheets, which are held together only weakly.", True)]


def result_cards(r, spread=False):
    """Cards of one image. spread=True adds the standard deviation and the number of pairs under each average."""
    line = lambda v: (f'<div class="sd">Spread (SD): <b>{np.std(v) * 100:.1f} pm</b><br>{len(v)} pairs measured</div>'
                      if spread and v else "")
    near = int((~r["inside"]).sum())
    atoms = ("Atoms found", len(r["cols"]), "", "Each one is a column of atoms seen from above. "
             f"Too close to the edge to use for distances: {near}.", False)
    cards([atoms] + ([(n, f"{np.mean(v):.2f}" if v else "–", "Å" if v else "", line(v) + s, g)
                      for n, v, s, g in spacings(r)]
                     if r["layers"] else []))


def type_counts(r):
    """[(type, number of columns)], with the columns of unknown type last."""
    return [(s, int((r["sites"] == s).sum())) for s in [*SITES, ""] if (r["sites"] == s).any()]


def swatch(site):
    _, (a, b, c), shape = SITES.get(site, UNKNOWN)
    look = {"circle": "", "square": "border-radius:2px;", "triangle": "border-radius:0;clip-path:polygon(50% 0,100% 100%,0 100%);"}
    return f'<i style="background:rgb({a},{b},{c});{look[shape]}"></i>'


def wrong_scale(r):
    """True if the in-plane spacing is far from beta-In2Se3 (3.45 A; 3.37 to 3.53 A in the simulated images)."""
    inplane = spacings(r)[0][1]
    return bool(inplane) and abs(np.mean(inplane) - 3.45) > 0.15


WRONG_SCALE = ("These distances do not look like β-In₂Se₃ (its in-plane spacing is about 3.45 Å). The pixel size may be wrong "
               "for this file, or it is another material. Please check before using the numbers.")
SPREAD_NOTE = ("The spread shows how much the single distances differ in this image. It is not the error of PicoPin: "
               "the true positions in your image are not known.")
NO_LAYERS = ("The layers of the crystal could not be identified in this image, so no distances or atom types are given. "
             "First check the pixel size: it must be the size of one pixel of this exact file. A screenshot or a resized "
             "picture has a different pixel size from the original image.")


# ------------------------------------------------------------------------------------------------ the page
st.set_page_config(page_title="PicoPin", layout="wide", initial_sidebar_state="expanded")
put(CSS)

with st.sidebar:
    st.header("Upload image")
    choice = st.selectbox("Pick a sample", list(SAMPLES), help="Drawn by a computer formula. Not microscope images.")
    upload = st.file_uploader("Or upload an image (.tif, .png, .jpg, .npy)")
    px = st.number_input("Pixel size (angstrom per pixel)", min_value=0.001, max_value=10.0, value=0.099172, step=0.001,
                         format="%.6f", help="How much of the sample one pixel covers. 1 angstrom is 0.1 nanometre.")
    go = st.button("Find atoms", type="primary", width="stretch")
    if upload:
        st.caption("Using your uploaded image. Remove it to go back to the samples.")

if upload:
    name, data = upload.name, upload.getvalue()
else:
    name = SAMPLES[choice]
    data = (HERE / "samples" / name).read_bytes()
key = (hashlib.sha256(data).hexdigest(), Path(name).suffix.lower(), px)      # a result belongs to one image and pixel size

put('<h1 class="pp-title">PicoPin</h1>'
    '<p class="pp-sub">Finds atoms in microscope images and measures the gaps between them.</p>')
bar = st.empty()
tab_run, tab_how, tab_results, tab_about = st.tabs(["Analyze", "How it works", "Results", "About"])

with tab_run:
    note(HONEST)
    result, image, failed = None, None, False
    try:
        image = open_image(name, data)
        if go:
            steps(bar, 2)
            with st.spinner("The AI is looking for atoms. This can take several seconds."):
                st.session_state["result"] = (key, analyse(image, px))
        saved = st.session_state.get("result")
        result = saved[1] if saved and saved[0] == key else None             # never show the result of another image
    except Problem as e:
        failed = True
        st.error(str(e))
    steps(bar, 3 if result else 1)

    if image is not None:
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Original image")
            st.image(picture(image)[0], width="stretch")
            st.caption("Your uploaded image" if upload else "Synthetic sample, drawn by a computer formula")
        with right:
            if result is None:
                st.subheader("Atoms found")
                st.markdown("No result for this image." if failed else "Press **Find atoms** on the left to start.")
            else:
                st.subheader(f"Atoms found: {len(result['cols'])}")
                spot = st.empty()
                has = result["layers"] is not None
                a, b = st.columns(2)
                show_layers = a.toggle("Show layers", value=True, disabled=not has)
                show_gaps = b.toggle("Show vdW gaps", value=True, disabled=not has)
                spot.image(marked_picture(image, result, px, show_layers, show_gaps), width="stretch")
                legend = [f"{swatch(s)}{SITES.get(s, UNKNOWN)[0]}: {n}" for s, n in type_counts(result)]
                if not result["inside"].all():
                    legend.append('<i style="border:2px solid #CDD8E6"></i>outline only: atom at the edge')
                if has and show_gaps:
                    legend.append('<i style="background:#F5A524;border-radius:3px"></i>vdW gap')
                put('<div class="pp-legend">' + "".join(f"<span>{s}</span>" for s in legend) + "</div>")

    if result is not None:
        if len(result["cols"]) == 0:
            note("No atoms were found in this image. Please check the image and the pixel size.")
        else:
            st.subheader("Measured in this image")
            result_cards(result, spread=True)
            if result["layers"] is not None:
                st.caption(SPREAD_NOTE)
            if result["layers"] is None:
                note(NO_LAYERS)
            elif wrong_scale(result):
                st.warning(WRONG_SCALE)
            elif (result["sites"] != "").any():
                note(SITE_NOTE)
            stem = Path(name).stem
            a, b, _ = st.columns([1, 1, 1])
            a.download_button("Download positions (CSV)", positions_csv(result, px), f"{stem}_positions.csv", "text/csv",
                              width="stretch", on_click="ignore")
            if result["layers"] is not None:
                b.download_button("Download distances (CSV)", distances_csv(result), f"{stem}_distances.csv", "text/csv",
                                  width="stretch", on_click="ignore")

with tab_how:
    st.header("The problem")
    put(section("The problem"))
    st.header("How it works")
    how = section("How it works")
    for cells in table_rows(how)[:1]:
        parts = [c.split("<br>") for c in cells]
        body = ["<ol>" + "".join(f"<li>{re.sub(r'^[0-9]+[.] *', '', p)}</li>" for p in c) + "</ol>" if len(c) > 1
                else f"<p>{c[0]}</p>" for c in parts]
        put('<div class="pp-cards" style="grid-template-columns: 1fr 2fr 1.3fr">' + "".join(
            f'<div class="pp-card"><div class="v" style="font-size:1.7rem">{t}</div>{b}</div>'
            for t, b in zip(("Input", "Process", "Output"), body)) + "</div>")
    put("\n".join(ln for ln in how.splitlines() if not ln.startswith("|")))

with tab_results:
    st.header("This image")
    if result is None:
        note("No result yet. Press Find atoms on the left to analyse your image.")
    elif len(result["cols"]) == 0:
        note("No atoms were found in this image.")
    else:
        put(f"**{html.escape(upload.name if upload else choice)}**")
        result_cards(result)
        if result["layers"] is None:
            note(NO_LAYERS)
        else:
            if wrong_scale(result):
                st.warning(WRONG_SCALE)
            rows = [f"| {n} | {np.mean(v):.3f} Å | {np.std(v) * 100:.1f} pm | {len(v)} |" for n, v, _, _ in spacings(result) if v]
            put("\n".join(["| Distance | Average | Spread (SD) | Pairs measured |", "|---|---|---|---|"] + rows))
            kinds = [f"| {SITES.get(s, UNKNOWN)[0]} | {n} |" for s, n in type_counts(result)]
            put("\n".join(["| Atom type, from its layer | Atom columns |", "|---|---|"] + kinds))
            put(SPREAD_NOTE)
    st.divider()
    st.header("How accurate is PicoPin? Test on 150 images")
    res = section("Results")
    best = next(iter(table_rows(res)), None)
    if best and len(best) >= 5:
        cards([("Atom columns found", best[1], "", "Share of the atoms in the test images that PicoPin found.", False),
               ("False columns", best[2], "", "Atoms that PicoPin reported but that were not there.", False),
               ("Mean error", best[3], "", "Average distance between the found and the true position.", False),
               ("RMSE", best[4], "", "Like the mean error, but large mistakes count more.", False)])
    note("These numbers are always the same. They come from our 150 simulated test images, not from the image you chose.")
    put(res)
    st.header("Is the score real?")
    put(section("Is the score real?"))

with tab_about:
    intro = re.search(r"^### (.+?)\n\n(.+?)\n\n(.+?)\n\n## ", README, re.S | re.M)
    if intro:
        put(re.sub(r"\[([^\]]+)\]\((?!https?:)[^)]+\)", r"\1", intro[3]))
        put(intro[2].replace("\n", "<br>"))
    st.header("Limitations")
    put(section("Limitations"))
    st.header("Credits")
    put(section("Credits"))
    st.header("Team")
    put(section("Team"))
