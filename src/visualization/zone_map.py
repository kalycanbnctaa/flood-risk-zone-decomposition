from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from typing import Optional

from ..algorithm.decrease_conquer import ZoneDecompositionResult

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
})

RISK_CMAP = "YlOrRd"

ZONE_COLORS = [
    "#b71c1c", "#c62828", "#d32f2f", "#e53935",
    "#ef5350", "#ef6c00", "#f57c00", "#ffa000",
    "#ffb300", "#fdd835", "#f9a825", "#e65100",
]


def _get_cmap(name: str, n: int):
    try:
        return matplotlib.colormaps[name].resampled(n)
    except AttributeError:
        return plt.cm.get_cmap(name, n)


class ZoneMapPlotter:

    def __init__(
        self,
        output_dir: str = "output/figures",
        grid_rows: int = 100,
        grid_cols: int = 100,
    ) -> None:
        self.output_dir = output_dir
        self.grid_rows  = grid_rows
        self.grid_cols  = grid_cols
        os.makedirs(output_dir, exist_ok=True)

    def plot_risk_heatmap(
        self,
        risk_df: pd.DataFrame,
        title: str = "Composite Flood Risk Index : Jakarta Metropolitan Area",
        fname: str = "risk_heatmap.png",
    ) -> str:
        grid = self._to_grid(risk_df, "risk_score")

        fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                                 gridspec_kw={"width_ratios": [3, 1]})

        ax = axes[0]
        im = ax.imshow(grid, cmap=RISK_CMAP, vmin=0, vmax=1,
                       origin="upper", aspect="equal")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Composite Flood Risk Score r_i ∈ [0, 1]", fontsize=9)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("West → East  (grid column)")
        ax.set_ylabel("North → South  (grid row)")
        self._add_compass(ax)
        self._add_scale_bar(ax)

        ax2 = axes[1]
        scores = risk_df["risk_score"].values
        ax2.hist(scores, bins=40, color="#c62828", edgecolor="white",
                 linewidth=0.4, density=True)
        ax2.axvline(scores.mean(), color="#1a237e", linestyle="--",
                    linewidth=1.5, label=f"Mean = {scores.mean():.3f}")
        ax2.set_xlabel("Risk Score")
        ax2.set_ylabel("Density")
        ax2.set_title("Risk Score Distribution")
        ax2.legend(fontsize=8)

        self._add_caption(
            fig,
            "Fig. Risk score heatmap derived from the composite flood risk index "
            r"$r_i = w_1\hat{\varphi}_i + w_2\hat{\delta}_i + "
            r"w_3\hat{\kappa}_i + w_4\hat{\rho}_i$. "
            "Northern grid rows exhibit consistently elevated risk, consistent "
            "with Jakarta's documented north-coast flood vulnerability."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_zone_map(
        self,
        result: ZoneDecompositionResult,
        title: Optional[str] = None,
        fname: str = "zone_map.png",
    ) -> str:
        df   = result.zone_df
        grid = self._to_grid(df, "zone_label")
        k    = result.n_zones

        if title is None:
            title = (
                f"Flood Risk Zone Map : Decrease and Conquer "
                f"({k} zones, g={result.granularity_threshold})"
            )

        colors = self._zone_colors(k)
        cmap   = mcolors.ListedColormap(colors)
        bounds = np.arange(0.5, k + 1.5)
        norm   = mcolors.BoundaryNorm(bounds, cmap.N)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                                 gridspec_kw={"width_ratios": [3, 1]})

        ax = axes[0]
        ax.imshow(grid, cmap=cmap, norm=norm, origin="upper", aspect="equal")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("West → East  (grid column)")
        ax.set_ylabel("North → South  (grid row)")
        self._add_compass(ax)

        patches = [
            mpatches.Patch(
                color=colors[z],
                label=f"Zone {z+1}  (Priority {z+1})"
                      + ("  ← EVACUATE FIRST" if z == 0 else ""),
            )
            for z in range(k)
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=7,
                  framealpha=0.85, edgecolor="gray")

        ax2      = axes[1]
        zone_ids = list(range(1, k + 1))

        ax2.barh(
            zone_ids, result.zone_risk_means,
            color=colors, edgecolor="white", linewidth=0.5,
            xerr=[np.sqrt(v) for v in result.zone_risk_variances],
            error_kw={"elinewidth": 1, "capsize": 3, "ecolor": "gray"},
        )
        ax2.invert_yaxis()
        ax2.set_xlabel("Mean Risk Score ± σ")
        ax2.set_ylabel("Zone (Evacuation Priority)")
        ax2.set_title("Per-Zone Risk Profile")
        ax2.set_xlim(0, 1.05)
        ax2.axvline(0.5, color="gray", linestyle=":", linewidth=0.8)

        self._add_caption(
            fig,
            f"Fig. Zone assignment produced by the Decrease and Conquer decomposer "
            f"(g={result.granularity_threshold}).  Zone 1 (darkest red) carries the "
            f"highest mean flood risk and receives the highest evacuation priority.  "
            f"Error bars denote ±σ within-zone risk standard deviation."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_factor_maps(
        self,
        risk_df: pd.DataFrame,
        fname: str = "factor_maps.png",
    ) -> str:
        factors = {
            r"$\hat{\varphi}_i$ — Inv. Elevation" : "phi_hat",
            r"$\hat{\delta}_i$ — Inundation Freq." : "delta_hat",
            r"$\hat{\kappa}_i$ — Inv. Drainage"   : "kappa_hat",
            r"$\hat{\rho}_i$ — Population Density" : "rho_hat",
        }

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        for ax, (label, col) in zip(axes.ravel(), factors.items()):
            grid = self._to_grid(risk_df, col)
            im   = ax.imshow(grid, cmap=RISK_CMAP, vmin=0, vmax=1,
                             origin="upper", aspect="equal")
            ax.set_title(label, fontsize=11, pad=8)
            ax.set_xlabel("Column (W→E)", fontsize=8)
            ax.set_ylabel("Row (N→S)", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(
                "Norm. score", fontsize=7
            )

        fig.suptitle(
            "Normalized Geospatial Determinants of Flood Risk",
            fontsize=14, fontweight="bold", y=1.01,
        )
        self._add_caption(
            fig,
            r"Fig. The four min-max normalized determinants $\hat{\varphi}_i$, "
            r"$\hat{\delta}_i$, $\hat{\kappa}_i$, $\hat{\rho}_i$ "
            "constituting the composite flood risk index (Eq. 9).  "
            "Each map shows a 100×100 grid over the Jakarta metropolitan area."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_threshold_trace(
        self,
        result: ZoneDecompositionResult,
        fname: str = "threshold_trace.png",
    ) -> str:
        depths     = list(range(len(result.thresholds)))
        thresholds = result.thresholds
        sizes      = result.zone_sizes[1:]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

        ax1.plot(depths, thresholds, marker="o", color="#c62828",
                 linewidth=2, markersize=6, label="τ^(t)")
        ax1.fill_between(depths, thresholds, alpha=0.15, color="#c62828")
        ax1.set_ylabel("Pivot threshold τ^(t)")
        ax1.set_title(
            "Decrease and Conquer: Recursion Trace\n"
            f"(total depth={result.recursion_depth}, zones={result.n_zones})",
            fontweight="bold",
        )
        ax1.legend()
        ax1.set_ylim(0, 1.05)
        for d, t in zip(depths, thresholds):
            ax1.annotate(f"{t:.3f}", (d, t), textcoords="offset points",
                         xytext=(4, 4), fontsize=7, color="#b71c1c")

        active_sizes = [len(result.zone_df)]
        remaining    = len(result.zone_df)
        for sz in sizes:
            remaining -= sz
            active_sizes.append(remaining)
        active_sizes = active_sizes[:len(depths) + 1]

        ax2.bar(
            list(range(len(active_sizes))),
            active_sizes,
            color="#1565c0", alpha=0.7, edgecolor="white",
        )
        ax2.set_xlabel("Recursion depth t")
        ax2.set_ylabel("|U^(t)| — Active units")
        ax2.set_title("Size of Active Spatial Domain U^(t) at Each Step")

        self._add_caption(
            fig,
            "Fig. Recursion trace of the Decrease and Conquer decomposer.  "
            "Upper panel: adaptive pivot threshold τ^(t) (Eq. 1) at each "
            "recursion depth, illustrating the variable-size reduction.  "
            "Lower panel: size of the retained active domain |U^(t)| "
            "demonstrating monotone decrease to the granularity threshold g."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_comparison_maps(
        self,
        result_dc: ZoneDecompositionResult,
        result_bf: ZoneDecompositionResult,
        fname: str = "comparison_map.png",
    ) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        for ax, result, label in [
            (axes[0], result_dc, "Decrease and Conquer"),
            (axes[1], result_bf, f"Brute Force (Uniform Grid, k={result_bf.n_zones})"),
        ]:
            k_i    = result.n_zones
            colors = self._zone_colors(k_i)
            cmap   = mcolors.ListedColormap(colors)
            bounds = np.arange(0.5, k_i + 1.5)
            norm   = mcolors.BoundaryNorm(bounds, cmap.N)
            grid   = self._to_grid(result.zone_df, "zone_label")

            ax.imshow(grid, cmap=cmap, norm=norm, origin="upper", aspect="equal")
            ax.set_title(
                f"{label}\n"
                f"σ²_mean={result.mean_within_zone_variance:.5f}  |  "
                f"HQ={result.hierarchy_quality_score:.3f}  |  "
                f"t={result.runtime_seconds*1000:.2f} ms",
                fontsize=10, fontweight="bold",
            )
            ax.set_xlabel("Column (W→E)")
            ax.set_ylabel("Row (N→S)")

            patches = [
                mpatches.Patch(color=colors[z], label=f"Zone {z+1}")
                for z in range(k_i)
            ]
            ax.legend(handles=patches, loc="lower right", fontsize=6,
                      framealpha=0.85, edgecolor="gray")

        fig.suptitle(
            "Zone Decomposition Comparison: Decrease and Conquer vs. Brute Force",
            fontsize=13, fontweight="bold", y=1.02,
        )
        self._add_caption(
            fig,
            "Fig. Side-by-side comparison of zone assignments produced by "
            "the Decrease and Conquer framework (left) and the brute-force "
            "uniform-grid baseline (right).  σ²_mean = mean within-zone risk "
            "variance; HQ = hierarchy quality score; t = runtime.  "
            "Both maps use the same red→yellow color convention: "
            "darker red = higher flood risk priority."
        )

        path = os.path.join(self.output_dir, fname)
        fig.savefig(path)
        plt.close(fig)
        return path

    def _zone_colors(self, k: int) -> list:
        if k <= len(ZONE_COLORS):
            return ZONE_COLORS[:k]
        cmap_obj = _get_cmap("YlOrRd_r", k)
        return [mcolors.to_hex(cmap_obj(i / (k - 1))) for i in range(k)]

    def _to_grid(self, df: pd.DataFrame, col: str) -> np.ndarray:
        return df[col].values.reshape(self.grid_rows, self.grid_cols)

    @staticmethod
    def _add_compass(ax: plt.Axes) -> None:
        ax.text(0.02, 0.96, "N↑", transform=ax.transAxes,
                fontsize=11, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    @staticmethod
    def _add_scale_bar(ax: plt.Axes) -> None:
        ax.text(0.98, 0.02, "Scale: 1 cell = 100 m",
                transform=ax.transAxes, fontsize=7,
                ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    @staticmethod
    def _add_caption(fig: plt.Figure, text: str) -> None:
        fig.text(0.5, -0.02, text, ha="center", va="top",
                 fontsize=7.5, style="italic",
                 wrap=True, transform=fig.transFigure)