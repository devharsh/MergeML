"""Generate figs/convergence_trace.pdf from results/convergence_trace.csv.

Raw per-round values are plotted unmodified (no smoothing). Okabe-Ito
colorblind-safe palette; distinct line styles for grayscale printing.
"""
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

STYLE = {  # Okabe-Ito
    "local": ("#000000", ":", "Local only"),
    "splitml": ("#56B4E9", "--", "SplitML-style (input side)"),
    "mergeml": ("#D55E00", "-", "MergeML-style (output side)"),
    "fedavg": ("#009E73", "-.", "FedAvg (all layers)"),
}

df = pd.read_csv(os.path.join(R, "convergence_trace.csv"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
for ax, col, title in [
        (axes[0], "local_test_acc_mean", "Local-test accuracy (mean over clients)"),
        (axes[1], "global_test_acc_mean", "Global-test accuracy (mean over clients)")]:
    for m in ["local", "splitml", "mergeml", "fedavg"]:
        g = df[df["method"] == m].sort_values("round")
        c, ls, lab = STYLE[m]
        ax.plot(g["round"], g[col], color=c, linestyle=ls, linewidth=1.4,
                label=lab)
    ax.set_xlabel("Communication round")
    ax.set_title(title, fontsize=9)
    ax.grid(True, linewidth=0.3, alpha=0.5)
    ax.set_xlim(0, df["round"].max())
axes[0].set_ylabel("Accuracy")
axes[0].legend(fontsize=7, loc="lower right", framealpha=0.9)
fig.tight_layout()
out = os.path.join(FIGS, "convergence_trace.pdf")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
