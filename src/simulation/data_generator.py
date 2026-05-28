from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, Tuple
from scipy.ndimage import gaussian_filter

@dataclass
class GridConfig:

    grid_rows          : int   = 100
    grid_cols          : int   = 100
    cell_size_m        : float = 100.0
    seed               : int   = 42
    spatial_smoothing  : float = 8.0
    north_coast_bias   : bool  = True

class JakartaGridGenerator:

    def __init__(self, config: Optional[GridConfig] = None) -> None:
        self.config = config or GridConfig()
        self._rng   = np.random.default_rng(self.config.seed)

    def generate(self) -> pd.DataFrame:
        cfg = self.config
        n   = cfg.grid_rows * cfg.grid_cols

        elev_raw   = self._smooth_field(low=0.0,   high=1.0)
        inund_raw  = self._smooth_field(low=0.0,   high=1.0)
        drain_raw  = self._smooth_field(low=0.0,   high=1.0)
        pop_raw    = self._smooth_field(low=0.0,   high=1.0)

        if cfg.north_coast_bias:
            lat_gradient = np.linspace(1.0, 0.0, cfg.grid_rows)
            lat_grid     = np.tile(lat_gradient[:, None], (1, cfg.grid_cols))
            elev_raw   = np.clip(elev_raw   * 0.6 + (1 - lat_grid) * 0.4, 0, 1)
            inund_raw  = np.clip(inund_raw  * 0.5 + lat_grid        * 0.5, 0, 1)
            drain_raw  = np.clip(drain_raw  * 0.6 + (1 - lat_grid) * 0.4, 0, 1)
            pop_raw    = np.clip(pop_raw    * 0.7 + lat_grid        * 0.3, 0, 1)

        elevation_m            = elev_raw.ravel()   * 15.0   
        inundation_freq        = inund_raw.ravel()  * 8.0
        drainage_capacity_m3s  = drain_raw.ravel()  * 190.0 + 10.0
        pop_density_km2        = pop_raw.ravel()    * 44_000 + 1_000

        lats = np.linspace(-6.10, -6.37, cfg.grid_rows)  
        lons = np.linspace(106.68, 106.97, cfg.grid_cols)

        row_indices = np.repeat(np.arange(cfg.grid_rows), cfg.grid_cols)
        col_indices = np.tile(np.arange(cfg.grid_cols), cfg.grid_rows)

        df = pd.DataFrame({
            "unit_id"               : np.arange(n),
            "row"                   : row_indices,
            "col"                   : col_indices,
            "lat"                   : lats[row_indices],
            "lon"                   : lons[col_indices],
            "elevation_m"           : elevation_m,
            "inundation_freq"       : inundation_freq,
            "drainage_capacity_m3s" : drainage_capacity_m3s,
            "pop_density_km2"       : pop_density_km2,
        })

        return df

    def generate_scaled_variants(
        self, sizes: Tuple[int, ...] = (100, 500, 1000, 5000, 10000)
    ) -> dict[int, pd.DataFrame]:
        variants: dict[int, pd.DataFrame] = {}
        for target_n in sizes:
            side = int(np.ceil(np.sqrt(target_n)))
            cfg  = GridConfig(
                grid_rows=side, grid_cols=side, seed=self.config.seed
            )
            gen  = JakartaGridGenerator(cfg)
            raw  = gen.generate().head(target_n).copy()
            raw["unit_id"] = np.arange(len(raw))
            variants[target_n] = raw
        return variants

    def grid_info(self) -> dict:
        cfg = self.config
        return {
            "grid_rows"      : cfg.grid_rows,
            "grid_cols"      : cfg.grid_cols,
            "n_units"        : cfg.grid_rows * cfg.grid_cols,
            "cell_size_m"    : cfg.cell_size_m,
            "area_km2"       : (cfg.grid_rows * cfg.cell_size_m / 1000)
                               * (cfg.grid_cols * cfg.cell_size_m / 1000),
            "seed"           : cfg.seed,
            "north_coast_bias": cfg.north_coast_bias,
        }

    def _smooth_field(self, low: float = 0.0, high: float = 1.0) -> np.ndarray:
        cfg  = self.config
        raw  = self._rng.uniform(low, high, size=(cfg.grid_rows, cfg.grid_cols))
        smooth = gaussian_filter(raw, sigma=cfg.spatial_smoothing)
        s_min, s_max = smooth.min(), smooth.max()
        if np.isclose(s_max, s_min):
            return np.full_like(smooth, (low + high) / 2.0)
        return low + (smooth - s_min) / (s_max - s_min) * (high - low)

    def __repr__(self) -> str:
        cfg = self.config
        return (
            f"JakartaGridGenerator("
            f"grid={cfg.grid_rows}×{cfg.grid_cols}, "
            f"seed={cfg.seed})"
        )