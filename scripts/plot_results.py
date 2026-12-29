"""Plot historical project means, using the same baseline for both scaling metrics."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
source = root / "analysis_exports/project_run_statistics.csv"
times = {}
with source.open(newline="") as data:
    for row in csv.DictReader(data):
        times.setdefault(row["version"], {})[int(row["np"])] = float(row["mean_s"])

fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
fig.subplots_adjust(left=.055, right=.975, wspace=.32, top=.72, bottom=.22)
styles = [("#536173", "s"), ("#b24c13", "^"), ("#007967", "o"),
          ("#7843ad", "D"), ("#165da4", "v")]
for name, (color, marker) in zip(sorted(times), styles):
    t = times[name]
    ranks = sorted(t)
    speed = [t[1] / t[n] for n in ranks]
    efficiency = [100 * s / n for s, n in zip(speed, ranks)]
    for ax, values in zip(axes, ([t[n] for n in ranks], speed, efficiency)):
        ax.plot(ranks, values, marker=marker, color=color, label=name, lw=2, ms=8)

for ax, title in zip(axes, ("Mean time (s)", "Speedup vs. own 1 rank (×)", "Efficiency (%)")):
    ax.set_title(title, fontsize=12, color="#152f47", weight="bold")
    ax.set_xticks([1, 2, 4])
    ax.set_xlim(.8, 4.2)
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5ed")
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5,
           frameon=False, columnspacing=1.2, fontsize=10)
fig.text(.5, .065, f"Processes   •   Historical data from {source.name}", ha="center")
fig.savefig(root / "docs/results.png", dpi=180)
