from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .normalizer import MinMaxNormalizer

@dataclass
class RiskWeights:
    elevation: float = 0.35      
    inundation_freq: float = 0.30  
    drainage: float = 0.20       
    population: float = 0.15     

    def __post_init__(self) -> None:
        total = self.elevation + self.inundation_freq + self.drainage + self.population
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(
                f"RiskWeights must sum to 1.0, got {total:.6f}. "
                "Adjust the four weight components accordingly."
            )

    def as_array(self) -> np.ndarray:
        return np.array([
            self.elevation,
            self.inundation_freq,
            self.drainage,
            self.population,
        ], dtype=float)

    def as_dict(self) -> Dict[str, float]:
        return {
            "elevation": self.elevation,
            "inundation_freq": self.inundation_freq,
            "drainage": self.drainage,
            "population": self.population,
        }

    @classmethod
    def uniform(cls) -> "RiskWeights":
        return cls(0.25, 0.25, 0.25, 0.25)

    @classmethod
    def elevation_dominant(cls) -> "RiskWeights":
        return cls(0.60, 0.20, 0.10, 0.10)

    @classmethod
    def humanitarian_focus(cls) -> "RiskWeights":
        return cls(0.20, 0.25, 0.15, 0.40)

class FloodRiskCalculator:

    REQUIRED_COLS = [
        "elevation_m",
        "inundation_freq",
        "drainage_capacity_m3s",
        "pop_density_km2",
    ]

    NORMALIZED_COLS = [
        "phi_hat",   # normalized inverse elevation
        "delta_hat", # normalized inundation frequency
        "kappa_hat", # normalized inverse drainage capacity
        "rho_hat",   # normalized population density
    ]

    def __init__(self, weights: Optional[RiskWeights] = None) -> None:
        self.weights = weights or RiskWeights()

        self._norm_elevation   = MinMaxNormalizer(inverse=True,  clip=True)
        self._norm_inundation  = MinMaxNormalizer(inverse=False, clip=True)
        self._norm_drainage    = MinMaxNormalizer(inverse=True,  clip=True)
        self._norm_population  = MinMaxNormalizer(inverse=False, clip=True)

        self._fitted: bool = False
        self._n_units: int = 0

    def fit(self, df: pd.DataFrame) -> "FloodRiskCalculator":
        self._validate(df)
        self._norm_elevation.fit(df["elevation_m"])
        self._norm_inundation.fit(df["inundation_freq"])
        self._norm_drainage.fit(df["drainage_capacity_m3s"])
        self._norm_population.fit(df["pop_density_km2"])
        self._fitted = True
        self._n_units = len(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() or fit_transform() before transform().")
        self._validate(df)

        out = df.copy()

        phi_hat   = self._norm_elevation.transform(df["elevation_m"])
        delta_hat = self._norm_inundation.transform(df["inundation_freq"])
        kappa_hat = self._norm_drainage.transform(df["drainage_capacity_m3s"])
        rho_hat   = self._norm_population.transform(df["pop_density_km2"])

        out["phi_hat"]   = phi_hat
        out["delta_hat"] = delta_hat
        out["kappa_hat"] = kappa_hat
        out["rho_hat"]   = rho_hat

        w = self.weights.as_array()
        factors = np.column_stack([phi_hat, delta_hat, kappa_hat, rho_hat])
        out["risk_score"] = np.clip((factors * w).sum(axis=1), 0.0, 1.0)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def factor_contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Must be fitted first.")
        self._validate(df)

        phi_hat   = self._norm_elevation.transform(df["elevation_m"])
        delta_hat = self._norm_inundation.transform(df["inundation_freq"])
        kappa_hat = self._norm_drainage.transform(df["drainage_capacity_m3s"])
        rho_hat   = self._norm_population.transform(df["pop_density_km2"])
        w = self.weights.as_array()

        contributions = pd.DataFrame({
            "unit_id"       : df.index,
            "w1_elevation"  : w[0] * phi_hat,
            "w2_inundation" : w[1] * delta_hat,
            "w3_drainage"   : w[2] * kappa_hat,
            "w4_population" : w[3] * rho_hat,
        })
        contributions["risk_score"] = contributions.iloc[:, 1:].sum(axis=1)
        return contributions.reset_index(drop=True)

    def sensitivity_analysis(
        self,
        df: pd.DataFrame,
        n_samples: int = 1000,
        seed: int = 42,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        records = []

        phi_hat   = self._norm_elevation.transform(df["elevation_m"])
        delta_hat = self._norm_inundation.transform(df["inundation_freq"])
        kappa_hat = self._norm_drainage.transform(df["drainage_capacity_m3s"])
        rho_hat   = self._norm_population.transform(df["pop_density_km2"])
        factors = np.column_stack([phi_hat, delta_hat, kappa_hat, rho_hat])

        for _ in range(n_samples):
            raw_w = rng.dirichlet(np.ones(4))
            scores = np.clip((factors * raw_w).sum(axis=1), 0.0, 1.0)
            records.append({
                "w1": raw_w[0], "w2": raw_w[1],
                "w3": raw_w[2], "w4": raw_w[3],
                "mean_risk": scores.mean(),
                "std_risk": scores.std(),
            })

        return pd.DataFrame(records)

    def summary(self, df: pd.DataFrame) -> None:
        """Print a formatted risk score summary to stdout."""
        result = self.transform(df)
        rs = result["risk_score"]
        print("\n" + "=" * 55)
        print("  FLOOD RISK INDEX : SUMMARY STATISTICS")
        print("=" * 55)
        print(f"  Spatial units   : {len(rs):,}")
        print(f"  Min risk score  : {rs.min():.4f}")
        print(f"  Max risk score  : {rs.max():.4f}")
        print(f"  Mean risk score : {rs.mean():.4f}")
        print(f"  Std dev         : {rs.std():.4f}")
        print(f"  Median          : {rs.median():.4f}")
        print("-" * 55)
        print("  Weight configuration:")
        for k, v in self.weights.as_dict().items():
            print(f"    {k:<20s}: {v:.2f}")
        print("=" * 55 + "\n")

    def _validate(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(
                f"Input DataFrame is missing required columns: {missing}\n"
                f"Required: {self.REQUIRED_COLS}"
            )
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

    def __repr__(self) -> str:
        return (
            f"FloodRiskCalculator("
            f"fitted={self._fitted}, "
            f"n_units={self._n_units}, "
            f"weights={self.weights})"
        )