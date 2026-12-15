"""Direct marginal scores and discrete Gaussian location mixtures."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from .normal import _observations, _vector


@dataclass(frozen=True)
class FFit:
    """Tweedie estimates, log marginal densities and their first derivatives."""

    estimate: np.ndarray
    log_density: np.ndarray
    score: np.ndarray
    bandwidth: float


def f_model(y: ArrayLike, variance: ArrayLike = 1.0, *,
            bandwidth: float | None = None, at: ArrayLike | None = None) -> FFit:
    """Fit the marginal by Gaussian KDE and apply Tweedie's formula at y or at."""
    y, v = _observations(y, variance, common=True)
    z = y if at is None else _vector(at, "at")
    if bandwidth is None:
        scale = y.std(ddof=1) if len(y) > 1 else 0.0
        bandwidth = 1.06 * (scale or np.sqrt(v[0])) * len(y) ** -0.2
    if np.ndim(bandwidth) or not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    score = np.empty_like(z)
    log_density = np.empty_like(z)
    # Chunk the pairwise distances. Center exponents before taking ratios.
    block = max(1, 500_000 // len(y))
    for start in range(0, len(z), block):
        rows = slice(start, start + block)
        delta = (y - z[rows, None]) / bandwidth
        kernel = -0.5 * np.square(delta)
        shift = kernel.max(axis=1)
        np.exp(kernel - shift[:, None], out=kernel)
        mass = kernel.sum(axis=1)
        score[rows] = np.einsum("ij,ij->i", kernel, delta) / (mass * bandwidth)
        log_density[rows] = shift + np.log(mass) - np.log(len(y) * bandwidth * np.sqrt(2*np.pi))
    return FFit(z + v[0] * score, log_density, score, float(bandwidth))


@dataclass(frozen=True)
class GFit:
    """Grid NPMLE with posterior moments and a per-observation optimality gap."""

    estimate: np.ndarray
    posterior_variance: np.ndarray
    grid: np.ndarray
    weights: np.ndarray
    log_likelihood: float
    gap: float

    def predict(self, y: ArrayLike, variance: ArrayLike = 1.0) -> np.ndarray:
        """Posterior means under the fitted discrete prior for new observations."""
        y, v = _observations(y, variance)
        return _posterior(y, v, self.grid, self.weights)[0]


def _posterior(y, v, grid, weights):
    keep = weights > 0
    support = grid[keep]
    log_prob = np.log(weights[keep]) - 0.5 * (y[:, None] - support)**2 / v[:, None]
    offset = log_prob.max(axis=1)
    log_prob -= offset[:, None]
    prob = np.exp(log_prob, out=log_prob)
    mass = prob.sum(axis=1)
    prob /= mass[:, None]
    mean = prob @ support
    var = np.einsum("ij,ij->i", prob, (support - mean[:, None])**2)
    log_lik = np.sum(offset + np.log(mass) - 0.5 * np.log(2 * np.pi * v))
    return mean, var, float(log_lik)


def g_model(y: ArrayLike, variance: ArrayLike = 1.0, *, grid: ArrayLike | None = None,
            grid_size: int = 101, tol: float = 1e-6, max_iter: int = 2000) -> GFit:
    """Fit Kiefer-Wolfowitz mixture weights on a finite grid of normal means.

    tol bounds the per-observation log-likelihood gap on this grid. Raises
    RuntimeError if the optimizer cannot certify the requested accuracy.
    """
    y, v = _observations(y, variance)
    if grid is None:
        if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
            raise ValueError("grid_size must be at least two")
        grid = np.linspace(y.min(), y.max(), grid_size)
    grid = np.unique(_vector(grid, "grid"))
    if not np.isfinite(tol) or tol <= 0 or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("tol and max_iter must be positive")
    kernel = -0.5 * (y[:, None] - grid)**2 / v[:, None]
    shift = kernel.max(axis=1, keepdims=True)
    if not np.isfinite(shift).all():
        raise ValueError("Rescale y and the grid to avoid overflowing squared distances")
    kernel -= shift
    np.exp(kernel, out=kernel)

    # The linear penalty fixes the unconstrained total mass at one. Scaling
    # a row of the likelihood matrix only adds a constant to the objective.
    def objective(w):
        prob = kernel @ w
        if np.any(prob <= 0):
            return np.inf, np.zeros_like(w)
        return w.sum() - np.log(prob).mean(), 1 - (1 / prob) @ kernel / len(y)

    w = np.full(len(grid), 1 / len(grid))
    result = minimize(objective, w, jac=True, method="L-BFGS-B",
                      bounds=[(0, None)] * len(w),
                      options={"ftol": 1e-15, "gtol": tol / 10, "maxiter": min(300, max_iter)})
    w = result.x / result.x.sum()
    remaining = max_iter - result.nit
    # Polish on the active support. Add the most profitable missing atom
    # until no feasible direction can improve the average likelihood by tol.
    while True:
        value, gradient = objective(w)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise RuntimeError("Grid likelihood underflow. Rescale inputs or refine the grid.")
        gap = max(0.0, -gradient.min())
        if gap <= tol:
            break
        if remaining <= 0:
            raise RuntimeError(f"Grid likelihood gap {gap:.3g} exceeds tol after {max_iter} steps")
        active = w > 0
        active[gradient.argmin()] = True

        def restricted(x):
            full = np.zeros_like(w)
            full[active] = x
            value, grad = objective(full)
            return value, grad[active]

        result = minimize(restricted, w[active], jac=True, method="SLSQP",
                          bounds=[(0, 1)] * active.sum(),
                          constraints={"type": "eq", "fun": lambda x: x.sum() - 1,
                                       "jac": lambda x: np.ones_like(x)},
                          options={"ftol": 1e-14, "maxiter": remaining})
        if not result.success:
            raise RuntimeError(f"Grid likelihood optimization failed. {result.message}")
        w[active] = result.x / result.x.sum()
        remaining -= max(1, result.nit)
    mean, var, log_lik = _posterior(y, v, grid, w)
    return GFit(mean, var, grid, w, log_lik, gap)
