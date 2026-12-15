from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanMCMC
from formulaic.model_spec import ModelSpec
from formulaic.parser.types import Factor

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
    generated_quantities: bool = True

    def draws_pd(self, variables: list[str] | None = None) -> pd.DataFrame:
        return self.result.draws_pd(vars=variables)

    def summary(self, variables: list[str] | None = None) -> pd.DataFrame:
        out = self.result.summary()
        if variables is None:
            return out
        prefixes = tuple(variables)
        return out.loc[[idx for idx in out.index if idx in variables or idx.startswith(prefixes)]]

    def stan_variables(self) -> dict[str, np.ndarray]:
        return self.result.stan_variables()

    def beta_draws(self) -> np.ndarray:
        if not self.columns:
            # CmdStan omits zero-length vectors from its CSV header.
            return np.empty((len(self.alpha_draws()), 0))
        return self.result.stan_variable("beta")

    def alpha_draws(self) -> np.ndarray:
        return self.result.stan_variable("alpha")

    @cached_property
    def _plain_numeric(self) -> bool:
        spec = self.model_spec
        terms = [term for term in spec.terms if term != "1"]
        if not terms or len(terms) != len(self.columns):
            return False
        for term, name in zip(terms, self.columns):
            if len(term.factors) != 1:
                return False
            factor = term.factors[0]
            if factor.eval_method != Factor.EvalMethod.LOOKUP or factor.expr != name:
                return False
            if spec.encoder_state[name][0] != Factor.Kind.NUMERICAL:
                return False
        return True

    def _predictors(self, data: pd.DataFrame) -> np.ndarray:
        if self._plain_numeric and isinstance(data, pd.DataFrame) and data.columns.is_unique:
            arrays = [data[name].to_numpy() for name in self.columns]
            if all(a.dtype.kind in "iuf" for a in arrays):
                x = np.column_stack(arrays)
                if x.dtype.kind != "f" or not np.isnan(x).any():
                    return x.astype(float, copy=False)
        matrix = self.model_spec.get_model_matrix(data, output="numpy")
        return np.asarray(matrix, dtype=float)[:, int("1" in self.model_spec.term_indices):]

    def linear_predictor(self, data: pd.DataFrame) -> np.ndarray:
        x_new = self._predictors(data)
        eta = self.beta_draws() @ x_new.T
        eta += self.alpha_draws()[:, None]
        return eta

    def posterior_epred(self, data: pd.DataFrame) -> np.ndarray:
        eta = self.linear_predictor(data)
        if self.family.name == "gaussian":
            return eta
        if self.family.name in {"bernoulli", "binomial"}:
            # exp2 is vectorized on Apple silicon. Extreme logits saturate.
            with np.errstate(over="ignore", under="ignore"):
                eta *= -np.log2(np.e)
                np.exp2(eta, out=eta)
            eta += 1.0
            return np.reciprocal(eta, out=eta)
        if self.family.name == "poisson":
            return np.exp(eta, out=eta)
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
            sigma = self.result.stan_variable("sigma")[:, None]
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

    def to_arviz(self, **kwargs: Any) -> Any:
        import arviz as az

        kwargs.setdefault("log_likelihood", "log_lik" if self.generated_quantities else False)
        return az.from_cmdstanpy(posterior=self.result, **kwargs)

    def loo(self, **kwargs: Any) -> Any:
        if not self.generated_quantities:
            raise ValueError("LOO requires a fit with generated_quantities=True")
        import arviz as az

        return az.loo(self.to_arviz(), **kwargs)
