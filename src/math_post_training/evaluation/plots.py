"""Static figures for the README and report (matplotlib, light background)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Validated categorical slots 1-3 (blue, orange, aqua) and text inks.
SERIES = ("#257de0", "#f47230", "#00b894")
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
# Hand-placed direct labels (points offset, alignment) so the 6-15 GPU-hour cluster stays legible.
LABEL_OFFSETS = {
    "SFT (human)": (8, 8, "left"),
    "SFT (teacher)": (8, -4, "left"),
    "Continued SFT": (0, 12, "center"),
    "Off-policy KD": (8, -12, "left"),
    "On-policy KD": (-8, 10, "right"),
    "DAPO (G=4)": (-8, -2, "right"),
    "OPSD (no clip)": (-8, -14, "right"),
    "SDPO (frozen teacher)": (8, -12, "left"),
    "DAPO (dynamic G=8)": (0, 12, "center"),
    "OPSD (clip)": (8, -3, "left"),
}


def _style(ax) -> None:  # type: ignore[no-untyped-def]
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def accuracy_vs_compute(results: pd.DataFrame, path: str | Path) -> None:
    """Greedy MATH-500 accuracy against cumulative training GPU hours, one marker per method.

    ``results`` needs columns ``label, family, greedy, cumulative_gpu_h`` (rows without hours,
    i.e. the teacher and base student, become reference lines).
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8))
    _style(ax)
    trained = results.dropna(subset=["cumulative_gpu_h"]).sort_values("cumulative_gpu_h")
    trained = trained[trained.cumulative_gpu_h > 0]
    for (family, d), color in zip(trained.groupby("family", sort=False), SERIES, strict=False):
        ax.scatter(
            d.cumulative_gpu_h, d.greedy, s=64, color=color, edgecolor="white", linewidth=2, zorder=3, label=family
        )
    for r in trained.itertuples():
        dx, dy, ha = LABEL_OFFSETS.get(r.label, (8, -3, "left"))
        ax.annotate(
            r.label,
            (r.cumulative_gpu_h, r.greedy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            color=INK,
            ha=ha,
            va="center",
        )
    for name, ls in (("Teacher (Qwen3-8B)", "--"), ("Base student", ":")):
        row = results[results.label == name]
        if len(row):
            y = float(row.greedy.iloc[0])
            ax.axhline(y, color=INK_2, ls=ls, lw=1)
            ax.text(
                0.995,
                y + 1,
                f"{name}: {y:.1f}",
                transform=ax.get_yaxis_transform(),
                ha="right",
                fontsize=8,
                color=INK_2,
            )
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 22)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0", "0.5", "1", "2", "5", "10", "20"])
    ax.set_ylim(30, 90)
    ax.set_xlabel("cumulative training GPU hours from the base student (A100)", color=INK_2)
    ax.set_ylabel("MATH-500 greedy accuracy (%)", color=INK_2)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.2), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def sdpo_dynamics(
    runs: dict[str, tuple[pd.DataFrame, pd.DataFrame]], path: str | Path, collapse: dict[str, int | None] | None = None
) -> None:
    """2x2 small multiples: rollout accuracy, truncation, reprompted share and gradient norm per run."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    panels = [
        ("acc", "rollout accuracy", False),
        ("cut", "rollouts truncated at 4,096 tokens", False),
        ("reprompt", "rollouts with a teacher demonstration", False),
        ("grad_norm", "gradient norm", True),
    ]
    for ax, (col, title, from_log) in zip(axes.flat, panels, strict=True):
        _style(ax)
        for (name, (roll, log)), color in zip(runs.items(), SERIES, strict=False):
            d = log if from_log else roll
            ax.plot(d.step, d[col].rolling(20 if from_log else 10).mean(), color=color, lw=2, label=name)
            if col == "cut" and collapse and collapse.get(name) is not None:
                ax.axvline(collapse[name], color=color, ls=":", lw=1)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
    for ax in axes[1]:
        ax.set_xlabel("optimizer step", color=INK_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)
