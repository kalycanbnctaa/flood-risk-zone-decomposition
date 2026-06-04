from __future__ import annotations
import time
import tracemalloc
from typing import List, Optional

import numpy as np
import pandas as pd

from .decrease_conquer import ZoneDecompositionResult

class BruteForceDecomposer:

    DEFAULT_N_ZONES = 5

    def __init__(
        self,
        n_zones: int = DEFAULT_N_ZONES,
        risk_col: str = "risk_score",
    ) -> None:
        if n_zones < 1:
            raise ValueError("n_zones must be ≥ 1")
        self.n_zones  = n_zones
        self.risk_col = risk_col

    def decompose(self, df: pd.DataFrame) -> ZoneDecompositionResult:
        self._validate(df)

        tracemalloc.start()
        try:
            t0 = time.perf_counter()

            risk_values = df[self.risk_col].to_numpy(dtype=float)
            edges       = np.linspace(0.0, 1.0, self.n_zones + 1)
            raw_bins    = np.digitize(risk_values, edges[1:], right=False) + 1
            raw_bins    = np.clip(raw_bins, 1, self.n_zones)
            zone_labels = self.n_zones - raw_bins + 1

            t1 = time.perf_counter()
            _, peak_mem = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        zone_sizes          : List[int]   = []
        zone_risk_means     : List[float] = []
        zone_risk_variances : List[float] = []
        thresholds          : List[float] = list(np.flip(edges[1:-1]))

        for z in range(1, self.n_zones + 1):
            mask    = zone_labels == z
            z_risks = risk_values[mask]
            zone_sizes.append(int(mask.sum()))
            zone_risk_means.append(float(z_risks.mean()) if len(z_risks) > 0 else 0.0)
            zone_risk_variances.append(float(z_risks.var()) if len(z_risks) > 0 else 0.0)

        out_df = df.copy()
        out_df["zone_label"]    = zone_labels
        out_df["evac_priority"] = zone_labels

        zone_mean_map = {i + 1: m for i, m in enumerate(zone_risk_means)}
        out_df["zone_risk_mean"] = out_df["zone_label"].map(zone_mean_map)

        return ZoneDecompositionResult(
            zone_df               = out_df,
            n_zones               = self.n_zones,
            recursion_depth       = 0,
            thresholds            = thresholds,
            zone_sizes            = zone_sizes,
            zone_risk_means       = zone_risk_means,
            zone_risk_variances   = zone_risk_variances,
            runtime_seconds       = t1 - t0,
            peak_memory_bytes     = peak_mem,
            granularity_threshold = 0,
            algorithm             = f"Brute Force (Uniform Grid, k={self.n_zones})",
        )

    def run_experiments(
        self,
        df: pd.DataFrame,
        zone_counts: Optional[List[int]] = None,
        n_repeats: int = 5,
    ) -> pd.DataFrame:
        if zone_counts is None:
            zone_counts = [3, 5, 7, 10, 15, 20]

        rows       = []
        original_k = self.n_zones

        for k in zone_counts:
            self.n_zones = k
            runtimes     = []
            result       = None

            for _ in range(n_repeats):
                result = self.decompose(df)
                runtimes.append(result.runtime_seconds * 1000)

            assert result is not None
            row                  = result.to_metrics_dict()
            row["runtime_ms"]    = float(np.mean(runtimes))
            row["runtime_std_ms"]= float(np.std(runtimes))
            rows.append(row)

        self.n_zones = original_k
        return pd.DataFrame(rows)

    def _validate(self, df: pd.DataFrame) -> None:
        if self.risk_col not in df.columns:
            raise ValueError(f"Column '{self.risk_col}' not found.")
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        scores = df[self.risk_col]
        if (scores < 0).any() or (scores > 1).any():
            raise ValueError("risk_score values must be in [0, 1].")

    def __repr__(self) -> str:
        return f"BruteForceDecomposer(n_zones={self.n_zones})"