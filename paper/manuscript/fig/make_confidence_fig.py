"""Reliability diagram and risk-coverage curve of the MS-MGCA E6 confidence head (paper figure fig/confidence.pdf).

Run from the repo root with the project Python:
    python paper/manuscript/fig/make_confidence_fig.py
Reads calibration_metrics.json ("after" = refitted head on the validation evaluation half) and
inference_confidence_metrics.json (refitted head on the 1,115 test images) of the E6 held-out run.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path("runs/MS-MGCA-Qwen3-VL/run_20261126-155851_pc_5070_e6_full_model_8B_rxhand-heldout_offline")
OUT = Path("paper/manuscript/fig/confidence.pdf")
TAU = 0.70

val = json.loads((RUN / "calibration_metrics.json").read_text(encoding="utf-8"))["after"]
test = json.loads((RUN / "inference_confidence_metrics.json").read_text(encoding="utf-8"))

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = [  # fixed categorical order; line style + marker carry identity in grayscale print as well
    ("Validation half (447)", val, "#257de0", "-", "o"),
    ("Test (1,115)", test, "#f47230", "--", "s"),
]

plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 1.95), layout="constrained")

# (a) Reliability: accuracy per confidence bin, empty bins skipped.
ax1.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":", zorder=1)
for name, m, color, ls, mk in SERIES:
    bins = [b for b in m["ece_bins"] if b["count"] > 0]
    ax1.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], color=color, ls=ls, lw=1.5,
             marker=mk, ms=3.5, mec="white", mew=0.6, label=name, zorder=3)
ax1.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence in bin", ylabel="Exact match in bin")
ax1.set_title("(a) Reliability", fontsize=7, color=INK, loc="left")

# (b) Risk-coverage: error rate of the accepted readings as the threshold rises; tau marked.
for name, m, color, ls, mk in SERIES:
    pts = [p for p in m["risk_coverage_curve"] if p["num_accepted"] > 0]
    ax2.plot([p["coverage"] for p in pts], [p["risk"] for p in pts], color=color, ls=ls, lw=1.5, zorder=3)
    at = min(pts, key=lambda p: abs(p["threshold"] - TAU))
    ax2.plot(at["coverage"], at["risk"], marker=mk, ms=4.5, color=color, mec="white", mew=0.6, zorder=4)
ax2.annotate(r"$\tau = 0.70$", xy=(0.41, 0.137), xytext=(0.50, 0.05), fontsize=6, color=INK2,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax2.set(xlim=(0, 1), ylim=(0, 0.6), xlabel="Coverage (share accepted)", ylabel="Risk (error among accepted)")
ax2.set_title("(b) Risk-coverage", fontsize=7, color=INK, loc="left")

for ax in (ax1, ax2):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
fig.legend(*ax1.get_legend_handles_labels(), frameon=False, fontsize=6, loc="outside lower center", ncol=2,
           handlelength=2.6, labelcolor=INK)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".png"), dpi=300)
print("wrote", OUT, "and", OUT.with_suffix(".png"))
