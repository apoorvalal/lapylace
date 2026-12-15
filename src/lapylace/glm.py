from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel
from formulaic import model_matrix

from .families import Family, gaussian
from .fit import BayesGLMFit
from .priors import Prior
from .stan import model_code, write_model_cache


def _counts(values: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if (not np.isfinite(values).all() or np.any(values < 0)
            or np.any(values > np.iinfo(np.int32).max) or np.any(values != np.floor(values))):
        raise ValueError(f"{name} must contain nonnegative integers in Stan's int range")
    return values.astype(int)


def _coerce_y(y: np.ndarray, family: Family) -> np.ndarray:
    y = y[:, 0]
    if family.name == "gaussian":
        return y.astype(float, copy=False)
    if family.name in {"bernoulli", "poisson", "binomial"}:
        out = _counts(y, f"{family.name} response")
        if family.name == "bernoulli" and np.any(out > 1):
            raise ValueError("bernoulli response must be coded 0/1")
        return out
    raise ValueError(f"Unsupported family: {family.name}")


@lru_cache(maxsize=16)
def _compiled_model(path: Path, mtime_ns: int) -> CmdStanModel:
    # Include source mtime in the key so rewritten cache entries recompile.
    return CmdStanModel(stan_file=str(path))


def _model(path: Path, compile: bool) -> CmdStanModel:
    if not compile:
        return CmdStanModel(stan_file=str(path), compile=False)
    stamp = path.stat().st_mtime_ns
    model = _compiled_model(path, stamp)
    if not Path(model.exe_file).is_file():
        _compiled_model.cache_clear()
        model = _compiled_model(path, stamp)
    # Callers can recompile a returned model with different options.
    return deepcopy(model)


def stan_glm(
    formula: str,
    data: pd.DataFrame,
    *,
    family: Family | None = None,
    prior: Prior | None = None,
    prior_intercept: Prior | None = None,
    prior_aux: Prior | None = None,
    trials: str | np.ndarray | None = None,
    cache_dir: str | Path | None = None,
    compile: bool = True,
    generated_quantities: bool = True,
    **sample_kwargs,
) -> BayesGLMFit | CmdStanModel:
    """Fit a Bayesian GLM from a Formulaic formula.

    Parameters mirror the common `rstanarm::stan_glm()` path: a formula,
    a data frame, a likelihood family, weakly informative priors, and
    CmdStanPy sampling keyword arguments. Set generated_quantities=False to
    omit pointwise log_lik and y_rep when fitting for parameters or prediction.
    """

    family = family or gaussian()
    matrices = model_matrix(formula, data, output="pandas")
    y = matrices.lhs
    x = matrices.rhs
    spec = x.model_spec
    offset = int("1" in spec.term_indices)
    if y.shape[1] != 1:
        raise ValueError("Expected a single numeric response column")
    response = y.columns[0]
    y_arr = _coerce_y(y.to_numpy(), family)
    x_arr = x.to_numpy(dtype=float)[:, offset:]
    columns = list(x.columns[offset:])

    stan_data: dict[str, object] = {
        "N": int(x_arr.shape[0]),
        "K": int(x_arr.shape[1]),
        "X": x_arr,
        "y": y_arr,
    }
    if family.name == "binomial":
        if trials is None:
            raise ValueError("binomial models require a trials column name or array")
        trial_values = data[trials].to_numpy() if isinstance(trials, str) else np.asarray(trials)
        if trial_values.shape != (len(data),):
            raise ValueError("Provide one trial count per input row")
        if len(x) != len(data):
            if not data.index.is_unique:
                raise ValueError("Use a unique index to align trials after dropping missing rows")
            trial_values = trial_values[data.index.get_indexer(x.index)]
        counts = _counts(trial_values, "trials")
        if np.any(y_arr > counts):
            raise ValueError("binomial successes cannot exceed trials")
        stan_data["trials"] = counts

    code = model_code(
        family, prior=prior, prior_intercept=prior_intercept, prior_aux=prior_aux,
        generated_quantities=generated_quantities,
        intercept=bool(offset),
    )
    stan_file = write_model_cache(code, cache_dir=cache_dir)
    model = _model(stan_file, compile)
    if not sample_kwargs:
        return model

    result = model.sample(data=stan_data, **sample_kwargs)
    return BayesGLMFit(
        formula=formula,
        family=family,
        result=result,
        model_spec=spec,
        generated_quantities=generated_quantities,
        response_name=response,
        columns=columns,
    )
