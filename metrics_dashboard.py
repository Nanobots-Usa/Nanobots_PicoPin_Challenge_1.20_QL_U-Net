# Metrics dashboard: 4 panels comparing trained models. Run after cells 0-1 of either notebook:
#   %run -i {SCRIPTS_DIR}/metrics_dashboard.py      (or paste into a cell). Edit MODELS / LABELS below.
# ==== METRICS DASHBOARD: compare trained models ==================================================================
MODELS = ["In2Se3/seed1", "In2Se3__heatmap-only/seed1"]     # any trained models: "<folder>/seed<k>"
LABELS = ["offset head, seed 1", "baseline, seed 1"]        # legend names, same order (single models, not the ensembles)

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
MROOT = Path(PROJECT_DIR) / "models" / "unet"
colors = ["#1b6ca8", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e"]
fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# 1. training curves (validation loss)
a = ax[0, 0]
for m, lab, c in zip(MODELS, LABELS, colors):
    f = MROOT / m / "train_log.csv"
    if f.exists():
        L = pd.read_csv(f)
        a.plot(L["step"], L["val_loss"], "-", color=c, label=f"{lab}: validation")
        a.plot(L["step"], pd.to_numeric(L["train_loss"]), ":", color=c, alpha=0.7, label=f"{lab}: training")
a.set_yscale("log"); a.set_xlabel("training step"); a.set_ylabel("loss (log scale)")
a.set_title("1. Training curves: lower is better; validation flat = converged"); a.legend(fontsize=7, frameon=False)

# 2. position precision per site (mean of x/y precision), clean vs noisy
a = ax[0, 1]
rows = []
for m, lab in zip(MODELS, LABELS):
    f = MROOT / m / "eval_summary.csv"
    if f.exists():
        S = pd.read_csv(f); S["model"] = lab; rows.append(S)
S = pd.concat(rows)
S["prec"] = (S["prec_x_pm"].astype(float) + S["prec_y_pm"].astype(float)) / 2
groups = [(lv, t) for lv in sorted(S["level"].astype(str).unique()) for t in sorted(S["type"].unique())]
x = np.arange(len(groups)); w = 0.8 / len(MODELS)
for k, (lab, c) in enumerate(zip(LABELS, colors)):
    v = [S[(S.model == lab) & (S.level.astype(str) == lv) & (S.type == t)]["prec"].mean() for lv, t in groups]
    a.bar(x + k * w - 0.4 + w / 2, v, w, color=c, label=lab)
a.set_xticks(x); a.set_xticklabels([f"{lv}\n{t}" for lv, t in groups], fontsize=8)
a.set_ylabel("position precision (pm)"); a.set_title("2. Position scatter per site: lower is better"); a.legend(fontsize=8, frameon=False)

# 3. distance errors along the crystal axes: mean (bar) and SD (error bar)
a = ax[1, 0]
rows = []
for m, lab in zip(MODELS, LABELS):
    f = MROOT / m / "eval_distance_summary.csv"
    if f.exists():
        D = pd.read_csv(f); D["model"] = lab; rows.append(D)
D = pd.concat(rows)
names = {"in": "in-plane", "out": "out-of-plane", "vdw": "vdW gap"}
groups = [(lv, k) for lv in sorted(D["level"].astype(str).unique()) for k in ("in", "out", "vdw")]
x = np.arange(len(groups))
for k, (lab, c) in enumerate(zip(LABELS, colors)):
    sub = [D[(D.model == lab) & (D.level.astype(str) == lv) & (D.distance == d)] for lv, d in groups]
    mu = [s["dist_err_mean_pm"].astype(float).mean() if len(s) else np.nan for s in sub]
    sd = [s["dist_err_sd_pm"].astype(float).mean() if len(s) else np.nan for s in sub]
    a.bar(x + k * w - 0.4 + w / 2, mu, w, yerr=sd, capsize=3, color=c, label=f"{lab} (bar = mean, line = SD)")
a.axhline(0, color="k", lw=0.8)
a.set_xticks(x); a.set_xticklabels([f"{lv}\n{names[d]}" for lv, d in groups], fontsize=8)
a.set_ylabel("spacing error (pm)"); a.set_title("3. Distance errors: bar near 0 = no bias, short line = precise")
a.legend(fontsize=8, frameon=False)

# 4. Outer Se pull: c-axis bias per layer with 95 % CI
a = ax[1, 1]
rows = []
for m, lab in zip(MODELS, LABELS):
    f = MROOT / m / "eval_crystal_bias.csv"
    if f.exists():
        C = pd.read_csv(f); C["model"] = lab; rows.append(C)
if rows:
    C = pd.concat(rows)
    C["b"] = pd.to_numeric(C["c_bias_toward_QL_centre_pm"], errors="coerce")
    C["ci"] = pd.to_numeric(C["c_bias_ci95_pm"], errors="coerce")
    C = C.dropna(subset=["b"])
    groups = [(lv, l) for lv in sorted(C["level"].astype(str).unique()) for l in sorted(C["layer"].unique())]
    x = np.arange(len(groups))
    for k, (lab, c) in enumerate(zip(LABELS, colors)):
        sub = [C[(C.model == lab) & (C.level.astype(str) == lv) & (C.layer == l)] for lv, l in groups]
        a.errorbar(x + k * w - 0.4 + w / 2, [s["b"].mean() if len(s) else np.nan for s in sub],
                   yerr=[s["ci"].mean() if len(s) else np.nan for s in sub], fmt="o", capsize=3, color=c, label=lab)
    site = {l: s for l, s in zip(C["layer"], C["site"])}
    a.set_xticks(x); a.set_xticklabels([f"{lv}\n{l} {site[l]}" for lv, l in groups], fontsize=7)
a.axhline(0, color="k", lw=0.8)
a.set_ylabel("c-axis bias toward QL centre (pm)")
a.set_title("4. Outer Se pull: L1/L5 above 0 = pulled toward In (bars = 95 % CI)"); a.legend(fontsize=8, frameon=False)

fig.tight_layout()
out = Path(PROJECT_DIR) / "results" / "metrics_dashboard.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150); plt.show()
print("saved", out)