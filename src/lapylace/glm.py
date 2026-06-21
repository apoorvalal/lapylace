from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanModel
from formulaic import model_matrix

from .families import Family, gaussian
from .fit import BayesGLMFit
from .priors import Prior
from .stan import model_code, write_model_cache


def _as_1d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    return arr.reshape(-1)


def _coerce_y(y: np.ndarray, family: Family) -> np.ndarray:
    y = _as_1d(y)
    if family.name == "gaussian":
        return y.astype(float)
    if family.name == "bernoulli":
        out = y.astype(int)
        if not np.all((out == 0) | (out == 1)):
            raise ValueError("bernoulli response must be coded 0/1")
        return out
    if family.name in {"poisson", "binomial"}:
        out = y.astype(int)
        if np.any(out < 0):
            raise ValueError(f"{family.name} response must be nonnegative")
        return out
    raise ValueError(f"Unsupported family: {family.name}")


def _drop_intercept(x: pd.DataFrame) -> pd.DataFrame:
    return x.drop(columns=["Intercept"], errors="ignore")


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
    **sample_kwargs,
) -> BayesGLMFit | CmdStanModel:
    """Fit a Bayesian GLM from a Formulaic formula.

    Parameters mirror the common `rstanarm::stan_glm()` path: a formula,
    a data frame, a likelihood family, weakly informative priors, and
    CmdStanPy sampling keyword arguments.
    """

    family = family or gaussian()
    matrices = model_matrix(formula, data, output="pandas")
    y = matrices.lhs
    x = _drop_intercept(matrices.rhs)
    response = y.columns[0]
    y_arr = _coerce_y(y.to_numpy(), family)
    x_arr = x.to_numpy()
    columns = list(x.columns)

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
        stan_data["trials"] = trial_values.astype(int)

    code = model_code(family, prior=prior, prior_intercept=prior_intercept, prior_aux=prior_aux)
    stan_file = write_model_cache(code, cache_dir=cache_dir)
    model = CmdStanModel(stan_file=str(stan_file), compile=compile)
    if not sample_kwargs:
        return model

    result = model.sample(data=stan_data, **sample_kwargs)
    return BayesGLMFit(
        formula=formula,
        family=family,
        result=result,
        model_spec=matrices.rhs.model_spec,
        response_name=response,
        columns=columns,
    )
