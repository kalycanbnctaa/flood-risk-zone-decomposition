import sys
import os
import argparse
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from src.simulation.data_generator import JakartaGridGenerator, GridConfig
from src.risk_index.risk_calculator import FloodRiskCalculator, RiskWeights
from src.algorithm.decrease_conquer import DecreaseAndConquerDecomposer
from src.algorithm.baseline_bruteforce import BruteForceDecomposer
from src.simulation.evaluator import ExperimentEvaluator
from src.visualization.zone_map import ZoneMapPlotter
from src.visualization.charts import ResultChartPlotter

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flood Risk Zone Decomposition — IF2211 Strategi Algoritma"
    )
    parser.add_argument(
        "--experiment", "-e",
        choices=["all", "scalability", "granularity", "weights", "head2head"],
        default="all",
        help="Which experiment to run (default: all).",
    )
    parser.add_argument(
        "--quick", "-q",
        action="store_true",
        help="Quick demo mode: smaller grid, fewer repeats.",
    )
    parser.add_argument(
        "--granularity", "-g",
        type=int, default=50,
        help="Granularity threshold g for D&C (default: 50).",
    )
    parser.add_argument(
        "--seed", "-s",
        type=int, default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--output", "-o",
        type=str, default="output",
        help="Root output directory (default: output/).",
    )
    return parser.parse_args()

def banner(title: str) -> None:
    width = 65
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def step(msg: str) -> None:
    print(f"\n  ▶  {msg}")


def main() -> None:
    args = parse_args()

    FIGURES_DIR = os.path.join(args.output, "figures")
    RESULTS_DIR = os.path.join(args.output, "results")
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    banner("Flood Risk Zone Decomposition — Kalyca Nathania B. Manullang")
    print(f"  Experiment  : {args.experiment}")
    print(f"  Granularity : g = {args.granularity}")
    print(f"  Random seed : {args.seed}")
    print(f"  Quick mode  : {args.quick}")

    banner("Step 1 : Generating Jakarta Grid Dataset")

    grid_size = 30 if args.quick else 100
    cfg       = GridConfig(
        grid_rows=grid_size, grid_cols=grid_size,
        seed=args.seed, north_coast_bias=True,
    )
    gen    = JakartaGridGenerator(cfg)
    raw_df = gen.generate()

    step(f"Grid generated: {cfg.grid_rows}×{cfg.grid_cols} = {len(raw_df):,} units")
    step(f"Elevation range   : {raw_df['elevation_m'].min():.2f} – "
         f"{raw_df['elevation_m'].max():.2f} m")
    step(f"Inundation range  : {raw_df['inundation_freq'].min():.2f} – "
         f"{raw_df['inundation_freq'].max():.2f} events/decade")
    step(f"Drainage range    : {raw_df['drainage_capacity_m3s'].min():.1f} – "
         f"{raw_df['drainage_capacity_m3s'].max():.1f} m³/s")
    step(f"Population range  : {raw_df['pop_density_km2'].min():.0f} – "
         f"{raw_df['pop_density_km2'].max():.0f} /km²")

    raw_df.to_csv(os.path.join(RESULTS_DIR, "jakarta_grid_raw.csv"), index=False)
    step("Saved: output/results/jakarta_grid_raw.csv")

    banner("Step 2 : Computing Composite Flood Risk Index")

    calc    = FloodRiskCalculator(weights=RiskWeights())
    risk_df = calc.fit_transform(raw_df)
    calc.summary(raw_df)

    risk_df.to_csv(os.path.join(RESULTS_DIR, "jakarta_risk_scores.csv"), index=False)
    step("Saved: output/results/jakarta_risk_scores.csv")

    banner("Step 3 : Generating Risk Maps")

    plotter = ZoneMapPlotter(
        output_dir=FIGURES_DIR,
        grid_rows=cfg.grid_rows,
        grid_cols=cfg.grid_cols,
    )
    charts  = ResultChartPlotter(output_dir=FIGURES_DIR)

    step("Plotting factor maps …")
    p = plotter.plot_factor_maps(risk_df)
    step(f"Saved: {p}")

    step("Plotting risk heatmap …")
    p = plotter.plot_risk_heatmap(risk_df)
    step(f"Saved: {p}")

    banner("Step 4 : Decrease and Conquer Decomposition")

    dc     = DecreaseAndConquerDecomposer(granularity=args.granularity)
    result = dc.decompose(risk_df)
    print(result.summary())

    step("Plotting zone map …")
    p = plotter.plot_zone_map(result)
    step(f"Saved: {p}")

    step("Plotting threshold trace …")
    p = plotter.plot_threshold_trace(result)
    step(f"Saved: {p}")

    result.zone_df.to_csv(
        os.path.join(RESULTS_DIR, "zone_assignments_dc.csv"), index=False
    )
    step("Saved: output/results/zone_assignments_dc.csv")

    n_repeats = 3 if args.quick else 5
    evaluator = ExperimentEvaluator(
        output_dir=RESULTS_DIR,
        n_repeats=n_repeats,
    )

    run_all         = args.experiment == "all"
    run_scalability = run_all or args.experiment == "scalability"
    run_granularity = run_all or args.experiment == "granularity"
    run_weights     = run_all or args.experiment == "weights"
    run_head2head   = run_all or args.experiment == "head2head"

    if run_scalability:
        banner("Experiment A : Scalability")
        sizes = (100, 500, 1000, 2000) if args.quick else \
                (100, 500, 1000, 2000, 5000, 10000)
        step(f"Generating size variants: {sizes}")
        variants = gen.generate_scaled_variants(sizes=sizes)

        risk_variants: dict[int, pd.DataFrame] = {}
        for n, raw in variants.items():
            c = FloodRiskCalculator()
            risk_variants[n] = c.fit_transform(raw)
            step(f"  n={n:>6,} → risk computed ✓")

        step("Running scalability experiment …")
        scale_df = evaluator.experiment_scalability(
            risk_variants, granularity=args.granularity
        )
        evaluator.print_scalability_table(scale_df)

        step("Plotting runtime chart …")
        p = charts.plot_runtime_scalability(scale_df)
        step(f"Saved: {p}")

        step("Plotting memory chart …")
        p = charts.plot_memory_comparison(scale_df)
        step(f"Saved: {p}")

    if run_granularity:
        banner("Experiment B : Granularity Sweep")
        granularities = [5, 10, 25, 50, 100, 200] if args.quick else \
                        [5, 10, 25, 50, 75, 100, 150, 200, 300, 500]
        step(f"Granularities: {granularities}")
        gran_df = evaluator.experiment_granularity(risk_df, granularities)
        step("Plotting granularity sweep …")
        p = charts.plot_granularity_sweep(gran_df)
        step(f"Saved: {p}")

    if run_weights:
        banner("Experiment C : Weight Sensitivity")
        weight_df = evaluator.experiment_weight_sensitivity(
            raw_df, granularity=args.granularity
        )
        step(f"\n{weight_df[['weight_config','n_zones','mean_within_zone_var','hierarchy_quality']].to_string(index=False)}")
        step("Plotting weight sensitivity …")
        p = charts.plot_weight_sensitivity(weight_df)
        step(f"Saved: {p}")

    if run_head2head:
        banner("Experiment D : Head-to-Head: D&C vs. Brute Force")
        result_dc, result_bf = evaluator.experiment_head_to_head(
            risk_df, granularity=args.granularity
        )

        step("Plotting comparison map …")
        p = plotter.plot_comparison_maps(result_dc, result_bf)
        step(f"Saved: {p}")

        step("Plotting quality comparison …")
        p = charts.plot_quality_comparison(result_dc, result_bf)
        step(f"Saved: {p}")

    banner("All experiments complete!")
    print(f"\n  Figures  → {FIGURES_DIR}/")
    print(f"  Results  → {RESULTS_DIR}/")
    print(f"\n  Generated figures:")
    for f in sorted(os.listdir(FIGURES_DIR)):
        print(f"    • {f}")
    print(f"\n  Generated CSVs:")
    for f in sorted(os.listdir(RESULTS_DIR)):
        print(f"    • {f}")
    print()


if __name__ == "__main__":
    main()