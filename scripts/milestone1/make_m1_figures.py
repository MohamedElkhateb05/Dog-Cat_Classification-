"""Draw the two Milestone 1 report figures: Swin-Tiny block diagram and TEST accuracy summary.
Run from the repo root:  python scripts/milestone1/make_m1_figures.py
"""
import csv, matplotlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
NAVY="#0B3954"; TEAL="#087E8B"; CORAL="#FF6B35"; MIST="#E8F1F2"; INK="#22313F"; GREY="#8A9BA8"
OUT = ROOT / "results" / "milestone1"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":GREY,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK})

# ---------- 1. Swin-Tiny block diagram ----------
fig, ax = plt.subplots(figsize=(13, 4.6)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off")
blocks = [
 ("Input image", "3 × 224 × 224", "resize + ImageNet\nnormalisation", MIST, INK),
 ("Patch split\n+ embed", "56 × 56 × 96", "4×4 patches", MIST, INK),
 ("Stage 1", "56 × 56 × 96", "2 Swin blocks\n3 heads", TEAL, "white"),
 ("Stage 2", "28 × 28 × 192", "merge + 2 blocks\n6 heads", TEAL, "white"),
 ("Stage 3", "14 × 14 × 384", "merge + 6 blocks\n12 heads", TEAL, "white"),
 ("Stage 4", "7 × 7 × 768", "merge + 2 blocks\n24 heads", TEAL, "white"),
 ("LayerNorm +\navg pool", "768", "head removed\n(num_classes=0)", NAVY, "white"),
 ("Feature vector", "768-D", "saved to\nX_backbone_*.npy", CORAL, "white"),
]
w, gap, y0, h = 1.42, 0.17, 1.45, 1.7
for i,(t,shape,note,fc,tc) in enumerate(blocks):
    x = 0.15 + i*(w+gap)
    ax.add_patch(FancyBboxPatch((x,y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=NAVY if fc==MIST else fc, lw=1.2))
    ax.text(x+w/2, y0+h-0.38, t, ha="center", va="center", color=tc, fontsize=9.5, fontweight="bold")
    ax.text(x+w/2, y0+0.55, shape, ha="center", va="center", color=tc, fontsize=9)
    ax.text(x+w/2, y0-0.45, note, ha="center", va="center", color=INK, fontsize=8)
    if i < len(blocks)-1:
        ax.add_patch(FancyArrowPatch((x+w+0.01, y0+h/2), (x+w+gap-0.01, y0+h/2), arrowstyle="-|>", mutation_scale=10, color=NAVY, lw=1.2))
ax.add_patch(FancyBboxPatch((0.08, y0+h+0.12), 12.84, 0.42, boxstyle="round,pad=0.02,rounding_size=0.1", fc="none", ec=TEAL, lw=1, ls="--"))
ax.text(6.5, y0+h+0.33, "Stages 1–4: shifted-window self-attention (7×7 windows)  ·  all 27.5 M weights pretrained on ImageNet-1K and FROZEN", ha="center", va="center", color=TEAL, fontsize=9, fontweight="bold")
ax.text(6.5, 4.4, "Swin-Tiny (swin_tiny_patch4_window7_224, timm) used as a frozen feature extractor", ha="center", fontsize=12, fontweight="bold", color=NAVY)
fig.savefig(OUT / "backbone" / "fig_m1_swin_tiny_diagram.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------- 2. TEST accuracy per feature set (tuned K-NN) ----------
rows=[r for r in csv.DictReader(open(ROOT / "results" / "milestone1" / "knn" / "task7_final_metrics.csv")) if r["classifier"]=="K-NN"]
names={"colour":"Colour","glcm":"GLCM","hogpool":"Pooled HOG","lbp":"LBP","bovw_k100":"BoVW (k=100)","hog":"HOG","all_handcrafted":"All handcrafted","ALL":"ALL (3,096)","backbone":"Backbone (Swin-T)"}
data=sorted([(names[r["feature_set"]], 100*float(r["test_accuracy"])) for r in rows], key=lambda t:t[1])
mr=[r for r in csv.DictReader(open(ROOT / "results" / "milestone1" / "feature_selection" / "task1_4_feature_selection.csv")) if r["k"]=="100"][0]
data.append(("ALL + mRMR (k=100)", 100*float(mr["test_accuracy"]))); data=sorted(data,key=lambda t:t[1])
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ys=range(len(data))
cols=[CORAL if n.startswith("Backbone") else TEAL for n,_ in data]
ax.barh(list(ys), [v for _,v in data], color=cols, height=0.62)
for y,(n,v) in zip(ys,data): ax.text(v+1, y, f"{v:.1f}%", va="center", fontsize=9, color=INK)
ax.set_yticks(list(ys)); ax.set_yticklabels([n for n,_ in data])
ax.axvline(100/37, color=GREY, ls=":", lw=1); ax.text(100/37+0.8, len(data)-0.45, "chance 2.7%", fontsize=8, color=GREY)
ax.set_xlim(0,100); ax.set_xlabel("TEST accuracy with the tuned K-NN (%)")
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.grid(axis="x", color=MIST); ax.set_axisbelow(True)
ax.set_title("Milestone 1 — TEST accuracy by feature set", loc="left", color=NAVY, fontweight="bold")
fig.savefig(OUT / "knn" / "fig_m1_test_accuracy_summary.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("figures written to", OUT)
