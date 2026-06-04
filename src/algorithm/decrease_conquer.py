from __future__ import annotations
import time
import tracemalloc
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

@dataclass
class ZoneDecompositionResult:
    zone_df             : pd.DataFrame
    n_zones             : int
    recursion_depth     : int
    thresholds          : List[float]
    zone_sizes          : List[int]
    zone_risk_means     : List[float]
    zone_risk_variances : List[float]
    runtime_seconds     : float
    peak_memory_bytes   : int
    granularity_threshold: int
    algorithm           : str = "Decrease and Conquer (Variable-Size)"

    @property
    def mean_within_zone_variance(self) -> float:
        return float(np.mean(self.zone_risk_variances))

    @property
    def hierarchy_quality_score(self) -> float:
        means = np.array(self.zone_risk_means)
        if len(means) < 2:
            return 1.0
        pairs_correct = np.sum(means[:-1] >= means[1:])
        return float(pairs_correct / (len(means) - 1))

    @property
    def peak_memory_kb(self) -> float:
        return self.peak_memory_bytes / 1024

    def summary(self) -> str:
        lines = [
            "=" * 60,
            f"  {self.algorithm}",
            "=" * 60,
            f"  Spatial units      : {len(self.zone_df):,}",
            f"  Zones produced     : {self.n_zones}",
            f"  Recursion depth    : {self.recursion_depth}",
            f"  Granularity (g)    : {self.granularity_threshold}",
            "-" * 60,
            "  PERFORMANCE",
            f"  Runtime            : {self.runtime_seconds*1000:.3f} ms",
            f"  Peak memory        : {self.peak_memory_kb:.2f} KB",
            "-" * 60,
            "  ZONE QUALITY",
            f"  Mean within-zone σ²: {self.mean_within_zone_variance:.6f}",
            f"  Hierarchy quality  : {self.hierarchy_quality_score:.4f} / 1.0",
            "-" * 60,
            "  ZONE BREAKDOWN",
        ]
        for i, (sz, mu, var) in enumerate(
            zip(self.zone_sizes, self.zone_risk_means, self.zone_risk_variances)
        ):
            lines.append(
                f"    Zone {i+1:>2d} | n={sz:>5,} | "
                f"mean_risk={mu:.4f} | var={var:.6f}"
            )
        lines.append("=" * 60)
        return "\n".join(lines)

    def to_metrics_dict(self) -> dict:
        return {
            "algorithm"             : self.algorithm,
            "n_units"               : len(self.zone_df),
            "n_zones"               : self.n_zones,
            "recursion_depth"       : self.recursion_depth,
            "granularity_threshold" : self.granularity_threshold,
            "runtime_ms"            : self.runtime_seconds * 1000,
            "peak_memory_kb"        : self.peak_memory_kb,
            "mean_within_zone_var"  : self.mean_within_zone_variance,
            "hierarchy_quality"     : self.hierarchy_quality_score,
        }

class DecreaseAndConquerDecomposer:

    def __init__(
        self,
        granularity: int = 50,
        max_depth: int = 100,
        risk_col: str = "risk_score",
        min_zone_fraction: float = 0.05,
    ) -> None:
        if granularity < 1:
            raise ValueError("granularity must be >= 1")
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if not (0.0 <= min_zone_fraction < 1.0):
            raise ValueError("min_zone_fraction must be in [0, 1)")

        self.granularity       = granularity
        self.max_depth         = max_depth
        self.risk_col          = risk_col
        self.min_zone_fraction = min_zone_fraction

    def decompose(self, df: pd.DataFrame) -> ZoneDecompositionResult:
        self._validate(df)

        tracemalloc.start()
        try:
            t0 = time.perf_counter()

            zone_labels    = np.zeros(len(df), dtype=int)
            active_indices = np.arange(len(df))
            risk_values    = df[self.risk_col].to_numpy(dtype=float)

            thresholds          : List[float] = []
            zone_sizes          : List[int]   = []
            zone_risk_means     : List[float] = []
            zone_risk_variances : List[float] = []
            depth               : int         = 0
            zone_counter        : int         = 0

            while len(active_indices) > self.granularity and depth < self.max_depth:
                active_risks = risk_values[active_indices]
                r_min = float(active_risks.min())
                r_max = float(active_risks.max())
                r_bar = float(active_risks.mean())

                if np.isclose(r_max, r_min, atol=1e-10):
                    break

                tau = r_min + (r_max - r_min) * (r_bar - r_min) / (r_max - r_min)

                min_deferred = max(1, int(self.min_zone_fraction * len(active_indices)))
                sorted_risks = np.sort(active_risks)
                n_deferred   = int(np.sum(active_risks < tau))

                if n_deferred < min_deferred:
                    idx = min(min_deferred, len(sorted_risks) - 1)
                    tau = float(sorted_risks[idx])

                thresholds.append(float(tau))

                deferred_mask    = active_risks < tau
                retained_mask    = ~deferred_mask
                deferred_indices = active_indices[deferred_mask]
                retained_indices = active_indices[retained_mask]

                if len(retained_indices) == 0 or len(deferred_indices) == 0:
                    break

                zone_counter += 1
                zone_labels[deferred_indices] = zone_counter

                deferred_risks = risk_values[deferred_indices]
                zone_sizes.append(len(deferred_indices))
                zone_risk_means.append(float(deferred_risks.mean()))
                zone_risk_variances.append(float(deferred_risks.var()))

                active_indices = retained_indices
                depth         += 1

            zone_counter += 1
            zone_labels[active_indices] = zone_counter
            final_risks = risk_values[active_indices]
            zone_sizes.append(len(active_indices))
            zone_risk_means.append(float(final_risks.mean()))
            zone_risk_variances.append(float(final_risks.var()))

            t1 = time.perf_counter()
            _, peak_mem = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        total_zones   = zone_counter
        remapped      = total_zones - zone_labels + 1
        evac_priority = remapped.copy()

        zone_sizes          = list(reversed(zone_sizes))
        zone_risk_means     = list(reversed(zone_risk_means))
        zone_risk_variances = list(reversed(zone_risk_variances))

        out_df = df.copy()
        out_df["zone_label"]    = remapped
        out_df["evac_priority"] = evac_priority

        zone_mean_map            = {i + 1: m for i, m in enumerate(zone_risk_means)}
        out_df["zone_risk_mean"] = out_df["zone_label"].map(zone_mean_map)

        return ZoneDecompositionResult(
            zone_df               = out_df,
            n_zones               = total_zones,
            recursion_depth       = depth,
            thresholds            = thresholds,
            zone_sizes            = zone_sizes,
            zone_risk_means       = zone_risk_means,
            zone_risk_variances   = zone_risk_variances,
            runtime_seconds       = t1 - t0,
            peak_memory_bytes     = peak_mem,
            granularity_threshold = self.granularity,
        )

    def run_experiments(
        self,
        df: pd.DataFrame,
        granularities: Optional[List[int]] = None,
        n_repeats: int = 5,
    ) -> pd.DataFrame:
        if granularities is None:
            granularities = [10, 25, 50, 100, 200, 500]

        rows       = []
        original_g = self.granularity

        for g in granularities:
            self.granularity = g
            runtimes         = []
            result           = None

            for _ in range(n_repeats):
                result = self.decompose(df)
                runtimes.append(result.runtime_seconds * 1000)

            assert result is not None
            row                   = result.to_metrics_dict()
            row["runtime_ms"]     = float(np.mean(runtimes))
            row["runtime_std_ms"] = float(np.std(runtimes))
            rows.append(row)

        self.granularity = original_g
        return pd.DataFrame(rows)

    def _validate(self, df: pd.DataFrame) -> None:
        if self.risk_col not in df.columns:
            raise ValueError(
                f"Column '{self.risk_col}' not found in DataFrame. "
                f"Available columns: {list(df.columns)}"
            )
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        scores = df[self.risk_col]
        if scores.isna().any():
            raise ValueError("risk_score column contains NaN values.")
        if (scores < 0).any() or (scores > 1).any():
            raise ValueError("risk_score values must be in [0, 1].")

    def __repr__(self) -> str:
        return (
            f"DecreaseAndConquerDecomposer("
            f"granularity={self.granularity}, "
            f"max_depth={self.max_depth})"
        )