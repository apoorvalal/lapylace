from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
from cmdstanpy import CmdStanMCMC
from formulaic.model_spec import ModelSpec

from .families import Family


@dataclass
class BayesGLMFit:
    """Fitted Bayesian generalized linear model."""

    formula: str
    family: Family
    result: CmdStanMCMC
    model_spec: ModelSpec
    response_name: str
    columns: list[str]

    def draws_pd(self, variables: list[str] | None = None) -> pd.DataFrame:
        return self.result.draws_pd(vars=variables)

    def summary(self, variables: list[str] | None = None) -> pd.DataFrame:
        return self.result.summary(vars=variables)

    def stan_variables(self) -> dict[str, np.ndarray]:
        return self.result.stan_variables()

    def beta_draws(self) -> np.ndarray:
        return self.stan_variables()["beta"]

    def alpha_draws(self) -> np.ndarray:
        return self.stan_variables()["alpha"]

    def linear_predictor(self, data: pd.DataFrame) -> np.ndarray:
        x_new_matrix = self.model_spec.get_model_matrix(data)
        x_new = np.asarray(x_new_matrix.drop(columns=["Intercept"], errors="ignore"))
        return self.alpha_draws()[:, None] + self.beta_draws() @ x_new.T

    def posterior_epred(self, data: pd.DataFrame) -> np.ndarray:
        eta = self.linear_predictor(data)
        if self.family.name == "gaussian":
            return eta
        if self.family.name in {"bernoulli", "binomial"}:
            return 1 / (1 + np.exp(-eta))
        if self.family.name == "poisson":
            return np.exp(eta)
        raise ValueError(f"Unsupported family: {self.family.name}")

    def posterior_predict(
        self,
        data: pd.DataFrame,
        *,
        trials: int | np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        rng = rng or np.random.default_rng()
        mu = self.posterior_epred(data)
        if self.family.name == "gaussian":
            sigma = self.stan_variables()["sigma"][:, None]
            return rng.normal(mu, sigma)
        if self.family.name == "bernoulli":
            return rng.binomial(1, mu)
        if self.family.name == "poisson":
            return rng.poisson(mu)
        if self.family.name == "binomial":
            if trials is None:
                raise ValueError("posterior_predict for binomial models requires trials")
            return rng.binomial(np.asarray(trials), mu)
        raise ValueError(f"Unsupported family: {self.family.name}")

    def to_arviz(self, **kwargs: Any) -> az.InferenceData:
        return az.from_cmdstanpy(posterior=self.result, log_likelihood="log_lik", **kwargs)

    def loo(self, **kwargs: Any) -> az.ELPDData:
        return az.loo(self.to_arviz(), **kwargs)
