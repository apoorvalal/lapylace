from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanMCMC
from formulaic.model_spec import ModelSpec
from formulaic.parser.types import Factor

from ._inputs import aligned, log_offset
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
    group: str | None = None
    group_levels: pd.Index | None = None
    categories: int | None = None
    has_offset: bool = False
    offset_column: str | None = None
    exposure_column: str | None = None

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

    def _group_effect(self, data, allow_new_groups, rng):
        labels = aligned(data, data.index, self.group, "group")
        if pd.isna(labels).any():
            raise ValueError("Missing group labels")
        indices = self.group_levels.get_indexer(labels)
        unknown = indices < 0
        if unknown.any() and not allow_new_groups:
            raise ValueError("Unseen group. Set allow_new_groups=True to draw new effects")
        scale = self.result.stan_variable("group_sd")[:, None]
        effects = scale * self.result.stan_variable("z_group")
        if unknown.any():
            codes, unique = pd.factorize(labels[unknown])
            indices[unknown] = len(self.group_levels) + codes
            rng = rng or np.random.default_rng()
            fresh = scale * rng.normal(size=(len(scale), len(unique)))
            effects = np.column_stack((effects, fresh))
        return effects[:, indices]

    def linear_predictor(
        self, data: pd.DataFrame, *, offset=None, exposure=None,
        allow_new_groups: bool = False, rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return draw-by-row predictors, including offsets and group deviations.

        Opt in to one independent new effect per unseen group per draw per call.
        """
        x_new = self._predictors(data)
        needs_alignment = self.group is not None or self.has_offset or offset is not None or exposure is not None
        if needs_alignment and len(x_new) != len(data):
            raise ValueError("Missing prediction covariates. Provide complete rows")
        eta = self.beta_draws() @ x_new.T
        eta += self.alpha_draws()[:, None]
        if self.has_offset and offset is None and exposure is None:
            offset, exposure = self.offset_column, self.exposure_column
            if offset is None and exposure is None:
                raise ValueError("Provide offset or exposure for prediction after an array fit")
        if offset is not None or exposure is not None:
            if self.family.name not in {"poisson", "nb2"}:
                raise ValueError("offset and exposure require poisson or nb2")
            eta += log_offset(data, data.index, offset, exposure)
        if self.group is not None:
            eta += self._group_effect(data, allow_new_groups, rng)
        return eta

    def posterior_epred(
        self, data: pd.DataFrame, *, offset=None, exposure=None,
        allow_new_groups: bool = False, rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Expected responses, or ordered probabilities (draws, rows, categories)."""
        eta = self.linear_predictor(data, offset=offset, exposure=exposure,
                                    allow_new_groups=allow_new_groups, rng=rng)
        if self.family.name == "gaussian":
            return eta
        if self.family.name in {"bernoulli", "binomial"}:
            # exp2 is vectorized on Apple silicon. Extreme logits saturate.
            with np.errstate(over="ignore", under="ignore"):
                eta *= -np.log2(np.e)
                np.exp2(eta, out=eta)
            eta += 1.0
            return np.reciprocal(eta, out=eta)
        if self.family.name in {"poisson", "nb2"}:
            return np.exp(eta, out=eta)
        if self.family.name == "ordered_logit":
            from scipy.special import expit

            cuts = self.result.stan_variable("cutpoints")
            shifted = cuts[:, None, :] - eta[..., None]
            probs = np.empty((*eta.shape, cuts.shape[1] + 1))
            probs[..., 0] = expit(shifted[..., 0])
            probs[..., -1] = expit(-shifted[..., -1])
            # Factor adjacent CDF differences to avoid cancellation in the tails.
            # Compute widths before shifting so nearby cuts remain distinct.
            widths = -np.expm1(-np.diff(cuts, axis=1))
            probs[..., 1:-1] = (
                expit(shifted[..., 1:]) * expit(-shifted[..., :-1]) * widths[:, None, :]
            )
            return probs
        raise ValueError(f"Unsupported family: {self.family.name}")

    def posterior_predict(
        self,
        data: pd.DataFrame,
        *,
        trials: int | np.ndarray | None = None,
        offset=None,
        exposure=None,
        allow_new_groups: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        rng = rng or np.random.default_rng()
        mu = self.posterior_epred(data, offset=offset, exposure=exposure,
                                  allow_new_groups=allow_new_groups, rng=rng)
        if self.family.name == "gaussian":
            sigma = self.result.stan_variable("sigma")[:, None]
            return rng.normal(mu, sigma)
        if self.family.name == "bernoulli":
            return rng.binomial(1, mu)
        if self.family.name == "poisson":
            return rng.poisson(mu)
        if self.family.name == "nb2":
            phi = self.result.stan_variable("phi")[:, None]
            return rng.negative_binomial(phi, phi / (phi + mu))
        if self.family.name == "ordered_logit":
            boundaries = np.cumsum(mu[..., :-1], axis=-1)
            u = rng.random((*mu.shape[:2], 1))
            return 1 + (u >= boundaries).sum(axis=-1)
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
