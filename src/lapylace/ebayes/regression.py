"""Area-level shrinkage and covariate-powered empirical Bayes."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq, minimize_scalar

from .normal import NormalFit, _observations, _shrink, _vector


def _features(x, n):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
        raise ValueError("x must be finite with one row per observation")
    return x


def _design(x, intercept):
    return np.column_stack((np.ones(len(x)), x)) if intercept else x


@dataclass(frozen=True)
class FayHerriotFit(NormalFit):
    """Fay-Herriot fit with GLS coefficients, intercept first when included."""

    coefficients: np.ndarray


def fay_herriot(y: ArrayLike, x: ArrayLike, variance: ArrayLike = 1.0, *,
                intercept: bool = True, prior_variance: float | None = None) -> FayHerriotFit:
    """Solve the Fay-Herriot moment equation, then shrink toward GLS predictions."""
    y, v = _observations(y, variance)
    design = _design(_features(x, len(y)), intercept)
    n, p = design.shape
    if p == 0 or n < p or (n == p and prior_variance is None):
        raise ValueError("Need a nonempty design and residual degrees of freedom to estimate variance")

    def gls(a):
        scale = 1 / np.sqrt(v + a)
        beta, _, rank, _ = np.linalg.lstsq(design * scale[:, None], y * scale, rcond=None)
        if rank < p:
            raise ValueError("Fay-Herriot requires a full-rank design")
        return beta

    def equation(a):
        r = y - design @ gls(a)
        return np.sum(r**2 / (v + a)) - (n - p)

    if prior_variance is None:
        if np.all(v == v[0]):
            residual = y - design @ gls(0)
            prior_variance = max(0.0, residual @ residual / (n - p) - v[0])
        elif equation(0) <= 0:
            prior_variance = 0.0
        else:
            # Q(a) <= ||y||^2/a since beta=0 is feasible.
            upper = (y @ y) / (n - p)
            prior_variance = brentq(equation, 0, upper, xtol=np.finfo(float).tiny)
    if np.ndim(prior_variance) or not np.isfinite(prior_variance) or prior_variance < 0:
        raise ValueError("prior_variance must be finite and nonnegative")
    beta = gls(prior_variance)
    target = design @ beta
    estimate, weight = _shrink(y, v, target, prior_variance)
    return FayHerriotFit(estimate, target, weight, v * weight, float(prior_variance), beta)


def _sure_variance(residual, v):
    squared = residual**2
    if np.all(v == v[0]):
        return max(0.0, float(squared.mean() - v[0]))
    # Each risk term is increasing beyond squared[i] - v[i]. Search
    # multiple basins because unequal variances need not give a convex risk.
    upper = float(np.max(squared - v))
    if upper <= 0:
        return 0.0

    def risk(a):
        b = v / (a + v)
        return np.mean(v + b * (b * squared - 2 * v))

    scale = v.min()
    knots = scale * np.expm1(np.linspace(0, np.log1p(upper / scale), 129))
    values = np.array([risk(a) for a in knots])
    candidates = [0.0, upper]
    for j, value in enumerate(values):
        left, right = max(0, j - 1), min(j + 1, len(knots) - 1)
        if value <= min(values[left], values[right]):
            result = minimize_scalar(risk, bounds=(knots[left], knots[right]),
                                     method="bounded", options={"xatol": scale * 1e-12})
            if not result.success:
                raise RuntimeError("SURE minimization did not converge")
            candidates.append(result.x)
    return float(min(candidates, key=risk))


@dataclass(frozen=True)
class SplitFit:
    """One training/calibration split. Rows are in calibration-set order."""

    estimate: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    prior_variance: float
    predict_mean: Callable[[np.ndarray], np.ndarray]

    def predict(self, y: ArrayLike, x: ArrayLike, variance: ArrayLike = 1.0) -> np.ndarray:
        """Denoise new direct estimates using the frozen regression and calibration."""
        y, v = _observations(y, variance)
        target = self.predict_mean(_features(x, len(y)))
        return _shrink(y, v, target, self.prior_variance)[0]


def _fit_mean(x, y, learner):
    n_features = x.shape[1]
    if learner is None:
        beta = np.linalg.lstsq(_design(x, True), y, rcond=None)[0]

        def predict(new):
            return beta[0] + new @ beta[1:]
    else:
        model = learner()
        model.fit(x, y)
        predict = model.predict

    def checked(new):
        if new.shape[1] != n_features:
            raise ValueError("Prediction columns must match training columns")
        pred = _vector(predict(new), "learner predictions")
        if len(pred) != len(new):
            raise ValueError("Expected one prediction per row")
        return pred

    return checked


def _split(y, x, v, train, learner):
    predict = _fit_mean(x[train], y[train], learner)
    target = predict(x[~train])
    a = _sure_variance(y[~train] - target, v[~train])
    estimate, weight = _shrink(y[~train], v[~train], target, a)
    return SplitFit(estimate, target, weight, a, predict)


def split_sample(y: ArrayLike, x: ArrayLike, variance: ArrayLike = 1.0, *,
                 train: ArrayLike | None = None, seed: int = 0,
                 learner: Callable | None = None) -> SplitFit:
    """Train on a boolean mask and calibrate on its complement (default random half).

    learner is a factory returning a fresh object with fit and predict methods.
    Default regression is least squares with an intercept.
    """
    y, v = _observations(y, variance)
    x = _features(x, len(y))
    if train is None:
        train = np.random.default_rng(seed).permutation(len(y)) < len(y) // 2
    train = np.asarray(train)
    if train.dtype.kind != "b" or train.shape != y.shape or train.all() or not train.any():
        raise ValueError("train must be a boolean mask with nonempty training and calibration sets")
    return _split(y, x, v, train, learner)


@dataclass(frozen=True)
class EBCFFit:
    """Cross-fitted results, including fold labels and calibrated variance per row."""

    estimate: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    prior_variance: np.ndarray
    folds: np.ndarray


def ebcf(y: ArrayLike, x: ArrayLike, variance: ArrayLike = 1.0, *,
         folds: int | ArrayLike = 2, seed: int = 0, learner: Callable | None = None) -> EBCFFit:
    """Ignatiadis-Wager cross-fitting with fold-specific held-out SURE calibration.

    Pass a fold count for a seeded balanced split or integer fold labels.
    The learner factory is called once per fold. Default regression is OLS.
    """
    y, v = _observations(y, variance)
    x = _features(x, len(y))
    if isinstance(folds, (int, np.integer)):
        if not 2 <= folds <= len(y):
            raise ValueError("fold count must be between two and the sample size")
        folds = np.random.default_rng(seed).permutation(len(y)) % folds
    labels = np.asarray(folds)
    if labels.shape != y.shape or labels.dtype.kind not in "iu" or np.unique(labels).size < 2:
        raise ValueError("Provide at least two distinct integer fold labels aligned with y")
    estimate, target, weight, a = np.empty((4, len(y)))
    for label in np.unique(labels):
        held = labels == label
        fit = _split(y, x, v, ~held, learner)
        estimate[held], target[held] = fit.estimate, fit.target
        weight[held], a[held] = fit.weight, fit.prior_variance
    return EBCFFit(estimate, target, weight, a, labels)
