from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Union

ArrayLike = Union[np.ndarray, pd.Series, list]


class MinMaxNormalizer:

    def __init__(
        self,
        inverse: bool = False,
        clip: bool = True,
        eps: float = 1e-10,
    ) -> None:
        self.inverse = inverse
        self.clip = clip
        self.eps = eps

        self._x_min: float | None = None
        self._x_max: float | None = None
        self._fitted: bool = False

    def fit(self, x: ArrayLike) -> "MinMaxNormalizer":
        """Compute and store x_min and x_max from the training array."""
        x = self._to_array(x)
        if self.inverse:
            x = -x
        self._x_min = float(np.nanmin(x))
        self._x_max = float(np.nanmax(x))
        self._fitted = True
        return self

    def transform(self, x: ArrayLike) -> np.ndarray:
        """Apply the fitted normalization to x."""
        self._check_fitted()
        x = self._to_array(x)
        if self.inverse:
            x = -x
        normalized = (x - self._x_min) / (self._x_max - self._x_min + self.eps)
        if self.clip:
            normalized = np.clip(normalized, 0.0, 1.0)
        return normalized

    def fit_transform(self, x: ArrayLike) -> np.ndarray:
        """Fit and transform in one call (convenience method)."""
        return self.fit(x).transform(x)

    def inverse_transform(self, x_hat: ArrayLike) -> np.ndarray:
        self._check_fitted()
        x_hat = self._to_array(x_hat)
        raw = x_hat * (self._x_max - self._x_min + self.eps) + self._x_min
        if self.inverse:
            raw = -raw
        return raw

    @property
    def x_min(self) -> float:
        self._check_fitted()
        return self._x_min  

    @property
    def x_max(self) -> float:
        self._check_fitted()
        return self._x_max  

    @property
    def range(self) -> float:
        return self.x_max - self.x_min

    @staticmethod
    def _to_array(x: ArrayLike) -> np.ndarray:
        if isinstance(x, pd.Series):
            return x.to_numpy(dtype=float)
        return np.asarray(x, dtype=float)

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "MinMaxNormalizer has not been fitted yet. "
                "Call fit() or fit_transform() first."
            )

    def __repr__(self) -> str:
        status = (
            f"fitted [min={self._x_min:.4f}, max={self._x_max:.4f}]"
            if self._fitted
            else "not fitted"
        )
        return (
            f"MinMaxNormalizer(inverse={self.inverse}, clip={self.clip}) — {status}"
        )