from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional

plt.rcParams.update({
    "font.family"       : "DejaVu Sans",
    "font.size"         : 10,
    "axes.titlesize"    : 12,
    "axes.titleweight"  : "bold",
    "axes.labelsize"    : 10,
    "figure.dpi"        : 150,
    "savefig.dpi"       : 200,
    "savefig.bbox"      : "tight",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"         : True,
    "grid.alpha"        : 0.3,
    "grid.linestyle"    : "--",
})

DC_COLOR = "#c62828"
BF_COLOR = "#1565c0"


class ResultChartPlotter:

    def __init__(self, output_dir: str = "output/figures") -> None:
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_runtime_scalability(
        self,
        scalability_df: pd.DataFrame,
        fname: str = "runtime_scalability.png",
    ) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        ax = axes[0]
        ax.errorbar(
            scalability_df["n_units"],
            scalability_df["dc_runtime_ms"],
            yerr=scalability_df.get("dc_runtime_std_ms", 0),
            label="Decrease & Conquer (adaptive k)",
            color=DC_COLOR, marker="o", linewidth=2, capsize=4,
        )
        ax.errorbar(
            scalability_df["n_units"],
            scalability_df["bf_runtime_ms"],
            yerr=scalability_df.get("bf_runtime_std_ms", 0),
            label=f"Brute Force (fixed k={scalability_df.get('bf_n_zones', [5]).iloc[0] if 'bf_n_zones' in scalability_df.columns else 5})",
            color=BF_COLOR, marker="s", linewidth=2, linestyle="--", capsize=4,
        )
        ax.set_xlabel("Number of Spatial Units (n)")
        ax.set_ylabel("Runtime (ms)")
        ax.set_title("Runtime Scalability")
        ax.legend()

        ax2     = axes[1]
        speedup = (
            scalability_df["bf_runtime_ms"] /
            scalability_df["dc_runtime_ms"].replace(0, np.nan)
        )
        ax2.bar(
            range(len(speedup)),
            speedup,
            color=[DC_COLOR if s >= 1 else BF_COLOR for s in speedup],
            edgecolor="white",
        )
        ax2.axhline(1.0, color="black", linewidth=1, linestyle=":",
                    label="Breakeven (ratio = 1)")
        ax2.set_xticks(range(len(speedup)))
        ax2.set_xticklabels(
            [f"{n:,}" for n in scalability_df["n_units"]], rotation=30, ha="right"
        )
        ax2.set_xlabel("Number of Spatial Units (n)")
        ax2.set_ylabel("Speedup ratio (BF runtime / D&C runtime)")
        ax2.set_title("Runtime Ratio: BF / D&C")
        ax2.legend(fontsize=8)

        fig.suptitle(
            "Computational Performance: Decrease and Conquer vs. Brute Force",
            fontsize=13, fontweight="bold",
        )
        self._caption(
            fig,
            "Fig. Runtime scalability comparison (averaged over 5 repetitions, ±1σ error bars).  "
            "Left: absolute wall-clock time in milliseconds.  "
            "Right: ratio of BF runtime to D&C runtime; values below 1.0 indicate "
            "D&C has higher overhead due to its adaptive multi-pass recursion, "
            "a trade-off for not requiring k to be specified a priori."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_granularity_sweep(
        self,
        granularity_df: pd.DataFrame,
        fname: str = "granularity_sweep.png",
    ) -> str:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))

        metrics = [
            ("n_zones",              "Number of Zones",                "#6a1b9a"),
            ("mean_within_zone_var", "Mean Within-Zone Variance (σ²)", DC_COLOR),
            ("hierarchy_quality",    "Hierarchy Quality Score",        "#2e7d32"),
            ("runtime_ms",           "Runtime (ms)",                   BF_COLOR),
        ]

        for ax, (col, ylabel, color) in zip(axes.ravel(), metrics):
            ax.plot(
                granularity_df["granularity"],
                granularity_df[col],
                marker="o", color=color, linewidth=2, markersize=6,
            )
            ax.fill_between(
                granularity_df["granularity"],
                granularity_df[col],
                alpha=0.1, color=color,
            )
            ax.set_xlabel("Granularity threshold g")
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel)

        fig.suptitle(
            "Effect of Granularity Parameter g on Decomposition Quality",
            fontsize=13, fontweight="bold",
        )
        self._caption(
            fig,
            "Fig. Sweep of granularity parameter g across the Decrease and Conquer "
            "decomposer.  Smaller g yields finer zone partitioning (more zones, "
            "lower within-zone variance) at the cost of additional recursion depth "
            "and slightly higher runtime."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_memory_comparison(
        self,
        scalability_df: pd.DataFrame,
        fname: str = "memory_comparison.png",
    ) -> str:
        fig, ax = plt.subplots(figsize=(9, 5))

        x = np.arange(len(scalability_df))
        w = 0.35
        ax.bar(x - w/2, scalability_df["dc_peak_memory_kb"],
               width=w, label="Decrease & Conquer (adaptive)",
               color=DC_COLOR, alpha=0.85, edgecolor="white")
        ax.bar(x + w/2, scalability_df["bf_peak_memory_kb"],
               width=w, label="Brute Force (fixed k=5)",
               color=BF_COLOR, alpha=0.85, edgecolor="white")

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{n:,}" for n in scalability_df["n_units"]], rotation=30, ha="right"
        )
        ax.set_xlabel("Number of Spatial Units (n)")
        ax.set_ylabel("Peak Memory Usage (KB)")
        ax.set_title("Peak Memory Usage: D&C vs. Brute Force")
        ax.legend()

        self._caption(
            fig,
            "Fig. Peak heap memory consumption (measured via tracemalloc) for both "
            "algorithms across increasing grid sizes.  D&C incurs higher memory "
            "overhead than the single-pass Brute Force baseline due to maintaining "
            "index arrays and threshold state across multiple recursion steps — "
            "an inherent trade-off of its adaptive, parameter-free zone determination."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_quality_comparison(
        self,
        result_dc,
        result_bf,
        fname: str = "quality_comparison.png",
    ) -> str:
        dc_k = result_dc.n_zones
        bf_k = result_bf.n_zones

        metrics = {
            "Mean Within-Zone σ²\n(lower is better)" : (
                result_dc.mean_within_zone_variance,
                result_bf.mean_within_zone_variance,
                True,
            ),
            "Hierarchy Quality\n(higher is better)" : (
                result_dc.hierarchy_quality_score,
                result_bf.hierarchy_quality_score,
                False,
            ),
        }

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        x_labels = [
            f"D&C\n(k={dc_k}, adaptive)",
            f"Brute Force\n(k={bf_k}, fixed)",
        ]

        for ax, (label, (dc_val, bf_val, lower_better)) in \
                zip(axes, metrics.items()):
            bars = ax.bar(
                x_labels,
                [dc_val, bf_val],
                color=[DC_COLOR, BF_COLOR],
                edgecolor="white", width=0.45,
            )
            for bar, val in zip(bars, [dc_val, bf_val]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    f"{val:.5f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold",
                )
            ax.set_title(label, fontsize=10, pad=10)
            ax.set_ylabel("Score")

            dc_better = (
                (lower_better and dc_val <= bf_val) or
                (not lower_better and dc_val >= bf_val)
            )
            note  = "✓ D&C wins" if dc_better else "✓ BF wins (fixed k advantage)"
            color = "#1b5e20" if dc_better else "#b71c1c"
            ax.text(0.5, 0.97, note,
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=8.5, color=color, fontweight="bold")

        fig.suptitle(
            f"Zone Quality Metrics: D&C (adaptive, k={dc_k}) vs. Brute Force (fixed, k={bf_k})",
            fontsize=11, fontweight="bold", y=1.03,
        )
        self._caption(
            fig,
            "Fig. Head-to-head quality comparison.  "
            f"D&C adaptively determines k={dc_k} zones from data without requiring "
            f"k to be specified a priori; Brute Force uses a pre-specified fixed k={bf_k}.  "
            "Left: mean within-zone risk variance (homogeneity; lower is better).  "
            "Right: hierarchy quality score (risk ordering; higher is better).  "
            "The principal advantage of D&C lies in its adaptive, parameter-free "
            "zone determination and guaranteed risk-ordered evacuation hierarchy."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_weight_sensitivity(
        self,
        weight_df: pd.DataFrame,
        fname: str = "weight_sensitivity.png",
    ) -> str:
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        configs   = weight_df["weight_config"].tolist()
        x         = np.arange(len(configs))
        colors    = [DC_COLOR, "#6a1b9a", "#e65100", "#2e7d32"]

        for ax, (col, ylabel) in zip(axes, [
            ("mean_within_zone_var", "Mean Within-Zone σ² (lower=better)"),
            ("hierarchy_quality",   "Hierarchy Quality (higher=better)"),
            ("n_zones",             "Number of Zones Produced"),
        ]):
            ax.bar(x, weight_df[col], color=colors[:len(x)],
                   edgecolor="white", alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(configs, rotation=20, ha="right", fontsize=8)
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel.split("(")[0].strip())

        fig.suptitle(
            "Sensitivity to Weight Configuration in Composite Risk Index",
            fontsize=13, fontweight="bold",
        )
        self._caption(
            fig,
            "Fig. Sensitivity analysis of decomposition quality across four "
            "canonical weight configurations for the composite risk index (Eq. 9).  "
            "Zone quality metrics remain relatively stable across all configurations, "
            "demonstrating the robustness of the D&C framework to weight perturbations."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    @staticmethod
    def _caption(fig: plt.Figure, text: str) -> None:
        fig.text(0.5, -0.03, text, ha="center", va="top",
                 fontsize=7.5, style="italic", wrap=True,
                 transform=fig.transFigure)