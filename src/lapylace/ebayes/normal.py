"""Normal means with known sampling variances."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


def _vector(x: ArrayLike, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return x


def _observations(y, variance, *, common=False):
    y = _vector(y, "y")
    v = np.asarray(variance, dtype=float)
    if v.ndim == 0:
        v = np.broadcast_to(v, y.shape)
    if v.shape != y.shape or not np.isfinite(v).all() or np.any(v <= 0):
        raise ValueError("variance must be positive, finite and scalar or aligned with y")
    if common and np.any(v != v[0]):
        raise ValueError("This rule requires a common sampling variance")
    return y, v


@dataclass(frozen=True)
class NormalFit:
    """Plug-in normal posterior. weight is the coefficient on the observation."""

    estimate: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    posterior_variance: np.ndarray
    prior_variance: float


def _shrink(y, v, target, a):
    weight = a / (a + v)
    return weight * y + (1 - weight) * target, weight


def normal_means(y: ArrayLike, variance: ArrayLike = 1.0, *,
                 center: float | None = None, prior_variance: float | None = None) -> NormalFit:
    """Shrink toward a fixed or estimated common mean using a normal prior.

    By default estimate the prior variance by nonnegative moments and the
    common mean by marginal precision weighting. Variances are on the squared scale.
    """
    y, v = _observations(y, variance)
    if center is not None and (np.ndim(center) or not np.isfinite(center)):
        raise ValueError("center must be finite")
    if prior_variance is None:
        if center is None and len(y) < 2:
            raise ValueError("Need two observations to estimate both prior parameters")
        spread = y.var(ddof=1) if center is None else np.mean((y - center) ** 2)
        prior_variance = max(0.0, spread - v.mean())
    if np.ndim(prior_variance) or not np.isfinite(prior_variance) or prior_variance < 0:
        raise ValueError("prior_variance must be finite and nonnegative")
    if center is None:
        center = np.average(y, weights=1 / (v + prior_variance))
    target = np.full_like(y, center)
    estimate, weight = _shrink(y, v, target, prior_variance)
    return NormalFit(estimate, target, weight, v * weight, float(prior_variance))


def james_stein(y: ArrayLike, variance: ArrayLike = 1.0, *,
                center: float | None = 0.0, positive_part: bool = True) -> np.ndarray:
    """James-Stein estimates. Use center=None for the Efron-Morris rule."""
    y, v = _observations(y, variance, common=True)
    df = len(y) - int(center is None)
    if df < 3:
        raise ValueError("James-Stein requires at least three residual dimensions")
    center = y.mean() if center is None else float(center)
    if not np.isfinite(center):
        raise ValueError("center must be finite")
    r = y - center
    ss = r @ r
    if ss == 0:
        return y.copy()
    weight = 1 - (df - 2) * v[0] / ss
    return center + (max(0, weight) if positive_part else weight) * r
