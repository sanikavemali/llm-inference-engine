"""Benchmark charts for the README (docs/*.png).

Numbers are the measured results recorded in bench/RESULTS.md: Apple M4 CPU (this repo's
--bench, 128-token prompt + 64 decode steps) and a Kaggle Tesla T4 (same benchmark).

    python scripts/make_charts.py        # needs matplotlib
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "..", "docs")

CPU_COLOR = "#257de0"   # categorical slot 1
GPU_COLOR = "#f47230"   # categorical slot 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# (label, device, prefill tok/s, decode tok/s)
THROUGHPUT = [
    ("M4 CPU, naive", "cpu", 163.6, 91.4),
    ("M4 CPU, optimized", "cpu", 1578.2, 144.3),
    ("T4 GPU, naive matmul", "gpu", 2726.0, 238.0),
    ("T4 GPU, tiled matmul", "gpu", 3811.0, 140.0),
    ("T4 GPU, auto", "gpu", 4344.9, 241.3),
]

# CPU optimization steps (bench/RESULTS.md)
CPU_STEPS = [
    ("0 baseline", 172.1, 96.4),
    ("1 threads", 336.6, 106.9),
    ("2 NEON matmul", 925.8, 102.4),
    ("3 parallel logits", 998.4, 128.8),
    ("4 parallel GELU", 1247.5, 127.4),
    ("5 all 10 cores", 1578.2, 144.3),
]


def style(ax, title, xmax):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlim(0, xmax * 1.22)
    ax.tick_params(colors=MUTED, length=0, labelsize=9.5)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def bars(ax, labels, values, colors):
    y = list(range(len(labels)))[::-1]  # first item on top
    ax.barh(y, values, height=0.55, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    for yi, v in zip(y, values):
        ax.text(v, yi, f"  {v:,.0f}", va="center", color=TEXT, fontsize=9.5)


def throughput_chart():
    labels = [r[0] for r in THROUGHPUT]
    colors = [CPU_COLOR if r[1] == "cpu" else GPU_COLOR for r in THROUGHPUT]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=True)
    for ax, i, title in [(axes[0], 2, "Prefill, 128-token prompt (tokens/s)"),
                         (axes[1], 3, "Decode with KV cache (tokens/s)")]:
        vals = [r[i] for r in THROUGHPUT]
        bars(ax, labels, vals, colors)
        style(ax, title, max(vals))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (CPU_COLOR, GPU_COLOR)]
    fig.legend(handles, ["Apple M4 CPU", "NVIDIA T4 GPU"], loc="lower center", ncol=2, frameon=False,
               fontsize=9.5, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, "throughput.png"), dpi=130)


def cpu_steps_chart():
    labels = [s[0] for s in CPU_STEPS]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.4), sharey=True)
    for ax, i, title in [(axes[0], 1, "M4 CPU prefill by optimization step (tokens/s)"),
                         (axes[1], 2, "M4 CPU decode by optimization step (tokens/s)")]:
        vals = [s[i] for s in CPU_STEPS]
        bars(ax, labels, vals, [CPU_COLOR] * len(vals))
        style(ax, title, max(vals))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cpu_steps.png"), dpi=130)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    throughput_chart()
    cpu_steps_chart()
    print("wrote docs/throughput.png, docs/cpu_steps.png")
