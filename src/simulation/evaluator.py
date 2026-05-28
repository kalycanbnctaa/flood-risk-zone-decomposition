from __future__ import annotations
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tabulate import tabulate

from ..algorithm.decrease_conquer import DecreaseAndConquerDecomposer, ZoneDecompositionResult
from ..algorithm.baseline_bruteforce import BruteForceDecomposer
from ..risk_index.risk_calculator import FloodRiskCalculator, RiskWeights

BF_FIXED_K = 5


class ExperimentEvaluator:

    def __init__(
        self,
        output_dir: str = "output/results",
        n_repeats: int = 5,
    ) -> None:
        self.output_dir = output_dir
        self.n_repeats  = n_repeats
        os.makedirs(output_dir, exist_ok=True)

    def experiment_scalability(
        self,
        size_variants: Dict[int, pd.DataFrame],
        granularity: int = 50,
    ) -> pd.DataFrame:
        records = []
        calc    = FloodRiskCalculator()

        for n_units, raw_df in sorted(size_variants.items()):
            risk_df = calc.fit_transform(raw_df)

            dc        = DecreaseAndConquerDecomposer(granularity=granularity)
            dc_times  = []
            result_dc = None
            for _ in range(self.n_repeats):
                result_dc = dc.decompose(risk_df)
                dc_times.append(result_dc.runtime_seconds * 1000)

            assert result_dc is not None

            bf        = BruteForceDecomposer(n_zones=BF_FIXED_K)
            bf_times  = []
            result_bf = None
            for _ in range(self.n_repeats):
                result_bf = bf.decompose(risk_df)
                bf_times.append(result_bf.runtime_seconds * 1000)

            assert result_bf is not None
            records.append({
                "n_units"                 : n_units,
                "dc_runtime_ms"           : np.mean(dc_times),
                "dc_runtime_std_ms"       : np.std(dc_times),
                "bf_runtime_ms"           : np.mean(bf_times),
                "bf_runtime_std_ms"       : np.std(bf_times),
                "dc_n_zones"              : result_dc.n_zones,
                "bf_n_zones"              : result_bf.n_zones,
                "dc_mean_within_zone_var" : result_dc.mean_within_zone_variance,
                "bf_mean_within_zone_var" : result_bf.mean_within_zone_variance,
                "dc_hierarchy_quality"    : result_dc.hierarchy_quality_score,
                "bf_hierarchy_quality"    : result_bf.hierarchy_quality_score,
                "dc_peak_memory_kb"       : result_dc.peak_memory_kb,
                "bf_peak_memory_kb"       : result_bf.peak_memory_kb,
            })

        df = pd.DataFrame(records)
        df.to_csv(f"{self.output_dir}/scalability.csv", index=False)
        return df

    def experiment_granularity(
        self,
        risk_df: pd.DataFrame,
        granularities: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        if granularities is None:
            granularities = [5, 10, 25, 50, 75, 100, 150, 200, 300, 500]

        records = []
        for g in granularities:
            dc     = DecreaseAndConquerDecomposer(granularity=g)
            times  = []
            result = None
            for _ in range(self.n_repeats):
                result = dc.decompose(risk_df)
                times.append(result.runtime_seconds * 1000)

            assert result is not None
            records.append({
                "granularity"         : g,
                "n_zones"             : result.n_zones,
                "recursion_depth"     : result.recursion_depth,
                "runtime_ms"          : np.mean(times),
                "runtime_std_ms"      : np.std(times),
                "mean_within_zone_var": result.mean_within_zone_variance,
                "hierarchy_quality"   : result.hierarchy_quality_score,
                "peak_memory_kb"      : result.peak_memory_kb,
            })

        df = pd.DataFrame(records)
        df.to_csv(f"{self.output_dir}/granularity_sweep.csv", index=False)
        return df

    def experiment_weight_sensitivity(
        self,
        raw_df: pd.DataFrame,
        granularity: int = 50,
    ) -> pd.DataFrame:
        weight_configs = {
            "Default (calibrated)" : RiskWeights(),
            "Uniform"              : RiskWeights.uniform(),
            "Elevation-dominant"   : RiskWeights.elevation_dominant(),
            "Humanitarian focus"   : RiskWeights.humanitarian_focus(),
        }

        records = []
        for label, weights in weight_configs.items():
            calc    = FloodRiskCalculator(weights=weights)
            risk_df = calc.fit_transform(raw_df)
            dc      = DecreaseAndConquerDecomposer(granularity=granularity)

            times  = []
            result = None
            for _ in range(self.n_repeats):
                result = dc.decompose(risk_df)
                times.append(result.runtime_seconds * 1000)

            assert result is not None
            records.append({
                "weight_config"       : label,
                "w1_elevation"        : weights.elevation,
                "w2_inundation"       : weights.inundation_freq,
                "w3_drainage"         : weights.drainage,
                "w4_population"       : weights.population,
                "n_zones"             : result.n_zones,
                "runtime_ms"          : np.mean(times),
                "mean_within_zone_var": result.mean_within_zone_variance,
                "hierarchy_quality"   : result.hierarchy_quality_score,
            })

        df = pd.DataFrame(records)
        df.to_csv(f"{self.output_dir}/weight_sensitivity.csv", index=False)
        return df

    def experiment_head_to_head(
        self,
        risk_df: pd.DataFrame,
        granularity: int = 50,
        bf_fixed_k: int = BF_FIXED_K,
    ) -> Tuple[ZoneDecompositionResult, ZoneDecompositionResult]:
        dc        = DecreaseAndConquerDecomposer(granularity=granularity)
        result_dc = dc.decompose(risk_df)

        bf        = BruteForceDecomposer(n_zones=bf_fixed_k)
        result_bf = bf.decompose(risk_df)

        rows = [result_dc.to_metrics_dict(), result_bf.to_metrics_dict()]
        df   = pd.DataFrame(rows)
        df.to_csv(f"{self.output_dir}/head_to_head.csv", index=False)

        self._print_head_to_head(result_dc, result_bf)
        return result_dc, result_bf

    def _print_head_to_head(
        self,
        dc: ZoneDecompositionResult,
        bf: ZoneDecompositionResult,
    ) -> None:
        headers = ["Metric", "Decrease & Conquer", f"Brute Force (k={bf.n_zones}, fixed)"]
        rows = [
            ["Algorithm",           dc.algorithm,                          bf.algorithm],
            ["Zones produced",      dc.n_zones,                            bf.n_zones],
            ["k specified a priori","No (adaptive)",                       "Yes (fixed)"],
            ["Runtime (ms)",        f"{dc.runtime_seconds*1000:.3f}",      f"{bf.runtime_seconds*1000:.3f}"],
            ["Peak memory (KB)",    f"{dc.peak_memory_kb:.2f}",            f"{bf.peak_memory_kb:.2f}"],
            ["Mean within-zone σ²", f"{dc.mean_within_zone_variance:.6f}", f"{bf.mean_within_zone_variance:.6f}"],
            ["Hierarchy quality",   f"{dc.hierarchy_quality_score:.4f}",   f"{bf.hierarchy_quality_score:.4f}"],
        ]
        print("\n" + tabulate(rows, headers=headers, tablefmt="fancy_grid"))

    def print_scalability_table(self, df: pd.DataFrame) -> None:
        cols = [
            "n_units", "dc_n_zones",
            "dc_runtime_ms", "bf_runtime_ms",
            "dc_mean_within_zone_var", "bf_mean_within_zone_var",
            "dc_hierarchy_quality", "bf_hierarchy_quality",
        ]
        print("\n" + tabulate(
            df[cols].values.tolist(),
            headers=cols,
            tablefmt="fancy_grid",
            floatfmt=".4f",
        ))