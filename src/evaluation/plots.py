
from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#f8f9fa",
    "axes.grid":        True,
    "grid.alpha":       0.4,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

COLORS = {
    "base":    "#6c757d",
    "sft":     "#0d6efd",
    "sft_only":"#0d6efd",
    "grpo":    "#198754",
    "plain_grpo": "#fd7e14",
    "abls_grpo":  "#198754",
    "success": "#198754",
    "fail":    "#dc3545",
}

def _color(label: str) -> str:
    label_l = label.lower()
    for k, v in COLORS.items():
        if k in label_l:
            return v
    return "#6c757d"


def _savefig(fig, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK COMPARISON PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_benchmark_comparison(
    all_metrics: Dict[str, dict],
    output_dir: str,
) -> None:
    """Bar chart comparing all six metrics across conditions."""
    labels  = list(all_metrics.keys())
    colors_ = [_color(l) for l in labels]

    metric_keys = [
        ("validity_rate",       "Validity Rate",        "%"),
        ("mean_delta_qed",      "Mean ΔQED",            ""),
        ("in_band_rate",        "In-Band Rate",         "%"),
        ("success_rate",        "Composite Success",    "%"),
        ("mean_tanimoto",       "Mean Tanimoto",        ""),
        ("novel_scaffold_rate", "Novel Scaffold Rate",  "%"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (key, title, unit) in zip(axes.flat, metric_keys):
        vals = []
        for lbl in labels:
            v = all_metrics[lbl].get(key, 0.0) or 0.0
            vals.append(v * 100 if unit == "%" else v)

        bars = ax.bar(labels, vals, color=colors_, alpha=0.85,
                      edgecolor="white", linewidth=0.8)
        ax.bar_label(bars,
                     fmt=("%.1f%%" if unit == "%" else "%.4f"),
                     fontsize=8, padding=3)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("Percent" if unit == "%" else "Value", fontsize=8)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
        if key == "mean_delta_qed":
            ax.axhline(0, color="black", lw=0.8)

    fig.suptitle("Benchmark Comparison — All Conditions",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _savefig(fig, f"{output_dir}/14_benchmark_comparison.png")


def plot_benchmark_radar(
    all_metrics: Dict[str, dict],
    output_dir: str,
) -> None:
    """Radar / spider chart of normalised metrics."""
    keys        = ["validity_rate", "in_band_rate", "success_rate",
                   "novel_scaffold_rate", "mean_tanimoto"]
    labels_nice = ["Validity", "In-Band", "Success", "Novel Scaffold", "Mean Tan"]
    N      = len(keys)
    angles = [n / float(N) * 2 * math.pi for n in range(N)] + [0]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_nice, size=10)
    ax.set_ylim(0, 1)

    palette = ["#6c757d", "#0d6efd", "#fd7e14", "#198754"]
    for (label, m), color in zip(all_metrics.items(), palette):
        vals   = [m.get(k, 0.0) or 0.0 for k in keys] + [m.get(keys[0], 0.0) or 0.0]
        ax.plot(angles, vals, "o-", lw=2, color=color, label=label)
        ax.fill(angles, vals, alpha=0.08, color=color)

    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.set_title("Benchmark Radar Chart", fontsize=12,
                 fontweight="bold", pad=20)
    _savefig(fig, f"{output_dir}/15_benchmark_radar.png")


# ─────────────────────────────────────────────────────────────────────────────
# DISTRIBUTION PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_tanimoto_distributions(
    all_results: Dict[str, List[dict]],
    output_dir: str,
) -> None:
    """Tanimoto similarity histogram per model condition."""
    n = len(all_results)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (label, results) in zip(axes, all_results.items()):
        sims = [r["sim"] for r in results
                if r.get("valid") and r.get("sim") is not None]
        if sims:
            ax.hist(sims, bins=30, color=_color(label), alpha=0.8, edgecolor="white")
            ax.axvspan(0.3, 0.7, alpha=0.12, color="green", label="Target band")
            ax.axvline(float(np.mean(sims)), color="black", ls="--", lw=1.5,
                       label=f"Mean={np.mean(sims):.3f}")
            ax.legend(fontsize=7)
        ax.set_xlabel("Tanimoto Similarity")
        ax.set_title(f"{label}\n(n={len(sims)} valid)", fontsize=9, fontweight="bold")

    axes[0].set_ylabel("Count")
    fig.suptitle("Tanimoto Similarity Distributions",
                 fontsize=13, fontweight="bold")
    _savefig(fig, f"{output_dir}/16_tanimoto_distributions.png")


def plot_delta_qed_distributions(
    all_results: Dict[str, List[dict]],
    output_dir: str,
) -> None:
    """ΔQED histogram overlaid for all conditions."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, results in all_results.items():
        dqeds = [r["delta_qed"] for r in results
                 if r.get("valid") and r.get("delta_qed") is not None]
        if dqeds:
            ax.hist(dqeds, bins=40, alpha=0.55, label=f"{label} (n={len(dqeds)})",
                    color=_color(label), edgecolor="white")

    ax.axvline(0, color="black", ls="-", lw=1.5, label="ΔQED=0")
    ax.set_xlabel("ΔQED (positive = improvement)")
    ax.set_ylabel("Count")
    ax.set_title("ΔQED Distribution by Condition",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    _savefig(fig, f"{output_dir}/17_delta_qed_distributions.png")


def plot_success_scatter(
    results: List[dict],
    label: str,
    output_dir: str,
) -> None:
    """Tanimoto vs ΔQED scatter coloured by success/failure."""
    valid = [r for r in results
             if r.get("valid") and r.get("sim") is not None]
    if not valid:
        return

    sims   = [r["sim"]       for r in valid]
    dqeds  = [r["delta_qed"] for r in valid]
    colors = [COLORS["success"] if r.get("success") else COLORS["fail"]
              for r in valid]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(sims, dqeds, c=colors, alpha=0.45, s=18)
    ax.axvspan(0.3, 0.7, alpha=0.07, color="green")
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.axvline(0.3, color="green", ls="--", lw=0.8, alpha=0.5)
    ax.axvline(0.7, color="green", ls="--", lw=0.8, alpha=0.5)

    n_success = sum(r.get("success", False) for r in valid)
    success_pct = 100 * n_success / len(valid)

    success_p = mpatches.Patch(color=COLORS["success"], alpha=0.7, label="Success")
    fail_p    = mpatches.Patch(color=COLORS["fail"],    alpha=0.5, label="Not success")
    ax.legend(handles=[success_p, fail_p], fontsize=9)

    ax.set_xlabel("Tanimoto Similarity to Seed")
    ax.set_ylabel("ΔQED")
    ax.set_title(
        f"Tanimoto vs ΔQED — {label}\n"
        f"Success: {n_success}/{len(valid)} ({success_pct:.1f}%)",
        fontsize=11, fontweight="bold",
    )
    _savefig(fig, f"{output_dir}/18_success_scatter_{label}.png")


# ─────────────────────────────────────────────────────────────────────────────
# FAILURE ANALYSIS PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_failure_analysis(
    results: List[dict],
    label: str,
    output_dir: str,
) -> None:
    """Bar + pie chart of failure buckets for one model condition."""
    # Import here to avoid circular dependency
    from src.evaluation.failure_analysis import bucket_row, ORDERED_BUCKETS

    bucket_counts: Dict[str, int] = {b: 0 for b in ORDERED_BUCKETS}
    for r in results:
        b = bucket_row(r)
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    bucket_colors = {
        "success":            "#198754",
        "invalid_smiles":     "#dc3545",
        "identity":           "#fd7e14",
        "multi_fragment":     "#6f42c1",
        "pains_alert":        "#d63384",
        "extreme_charge":     "#0dcaf0",
        "macrocycle":         "#20c997",
        "over_similar":       "#ffc107",
        "under_similar":      "#6c757d",
        "in_band_negative_q": "#0d6efd",
        "delta_qed_neutral":  "#adb5bd",
    }

    cats  = [b for b in ORDERED_BUCKETS if bucket_counts.get(b, 0) > 0]
    vals  = [bucket_counts[b] for b in cats]
    cols  = [bucket_colors.get(b, "#6c757d") for b in cats]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Bar chart
    ax = axes[0]
    bars = ax.bar(cats, vals, color=cols, alpha=0.85, edgecolor="white")
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xticklabels(cats, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Count")
    ax.set_title(f"Failure Modes — {label}", fontsize=11, fontweight="bold")

    # Pie chart
    ax2 = axes[1]
    ax2.pie(vals, labels=cats, colors=cols,
            autopct="%1.1f%%", startangle=90,
            textprops={"fontsize": 8})
    ax2.set_title(f"Completion Outcomes — {label}",
                  fontsize=11, fontweight="bold")

    fig.tight_layout()
    _savefig(fig, f"{output_dir}/19_failure_analysis_{label}.png")


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING CURVE PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(log_path: str, output_dir: str) -> None:
    """
    Generate training monitoring plots from a JSON log file.
    Expected keys per entry: step, reward_mean, kl, validity_rate,
    mean_tanimoto, mean_delta_qed, group_variance, phase.
    """
    import json as _json
    try:
        with open(log_path) as f:
            logs = _json.load(f)
    except Exception as e:
        print(f"  Warning: could not load training logs from {log_path}: {e}")
        return

    steps = [entry.get("step", i) for i, entry in enumerate(logs)]

    def _get(key):
        return [entry.get(key) for entry in logs]

    def _plot(key, title, ylabel, fname, color,
              hline=None, hline_label=None):
        vals = [(v if v is not None else float("nan")) for v in _get(key)]
        if all(math.isnan(v) for v in vals):
            return
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(steps, vals, color=color, lw=1.5, alpha=0.75)
        # Smoothed moving average
        clean = [(v if not math.isnan(v) else 0) for v in vals]
        if len(clean) > 10:
            kernel   = np.ones(10) / 10
            smoothed = np.convolve(clean, kernel, mode="valid")
            ax.plot(steps[9:], smoothed, color=color, lw=2.5,
                    label="10-step avg")
        if hline is not None:
            ax.axhline(hline, color="#dc3545", ls="--", lw=1.5,
                       label=hline_label or "")
        ax.set_xlabel("Training Step")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8)
        _savefig(fig, f"{output_dir}/{fname}")

    _plot("reward_mean",   "Mean Group Reward",        "Reward",       "07_reward_curve.png",    "#198754")
    _plot("kl",            "KL Divergence",            "KL",           "08_kl_curve.png",        "#dc3545",  hline=5.0, hline_label="KL=5 threshold")
    _plot("validity_rate", "Validity Rate",            "Rate",         "09_validity_curve.png",  "#0d6efd",  hline=0.7, hline_label="Target 70%")
    _plot("mean_tanimoto", "Mean Tanimoto",            "Tanimoto",     "10_tanimoto_curve.png",  "#6f42c1")
    _plot("mean_delta_qed","Mean ΔQED",                "ΔQED",         "11_delta_qed_curve.png", "#fd7e14",  hline=0.0, hline_label="ΔQED=0")
    _plot("group_variance","Group Variance (DAPO)",    "Variance",     "13_group_variance.png",  "#20c997",  hline=0.05, hline_label="Discard threshold")

    # Combined overview
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    keys_   = ["reward_mean", "kl", "validity_rate", "mean_tanimoto", "mean_delta_qed", "group_variance"]
    titles_ = ["Reward", "KL", "Validity", "Tanimoto", "ΔQED", "Group Variance"]
    cols_   = ["#198754", "#dc3545", "#0d6efd", "#6f42c1", "#fd7e14", "#20c997"]

    for ax, key, title, col in zip(axes.flat, keys_, titles_, cols_):
        vals = [(v if v is not None else float("nan")) for v in _get(key)]
        ss   = steps
        ax.plot(ss, vals, color=col, lw=1.5, alpha=0.7)
        clean = [(v if not math.isnan(v) else 0) for v in vals]
        if len(clean) > 10:
            ax.plot(ss[9:], np.convolve(clean, np.ones(10)/10, "valid"),
                    color=col, lw=2.5)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xlabel("Step", fontsize=8)
        ax.tick_params(labelsize=7)

    fig.suptitle("GRPO Training Overview", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _savefig(fig, f"{output_dir}/12_training_overview.png")


# ─────────────────────────────────────────────────────────────────────────────
# MASTER ENTRY POINT  (called by evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────

def plot_all_evaluation(
    all_metrics: Dict[str, dict],
    all_results_by_model: Dict[str, List[dict]],
    output_dir: str,
) -> None:
    """
    Generate all evaluation plots for all model conditions.

    Parameters
    ----------
    all_metrics          : {label: metrics_dict}
    all_results_by_model : {label: [result_dict, ...]}
    output_dir           : directory to save PNG files
    """
    print(f"\nGenerating evaluation plots → {output_dir}/")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if len(all_metrics) > 1:
        plot_benchmark_comparison(all_metrics, output_dir)
        plot_benchmark_radar(all_metrics, output_dir)

    plot_tanimoto_distributions(all_results_by_model, output_dir)
    plot_delta_qed_distributions(all_results_by_model, output_dir)

    for label, results in all_results_by_model.items():
        plot_success_scatter(results, label, output_dir)
        plot_failure_analysis(results, label, output_dir)

    print(f"✓ {len(list(Path(output_dir).glob('*.png')))} plots saved to {output_dir}/")