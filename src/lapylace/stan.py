from __future__ import annotations

import hashlib
from pathlib import Path

from .families import Family
from .priors import Prior, normal


def model_code(
    family: Family,
    prior: Prior | None = None,
    prior_intercept: Prior | None = None,
    prior_aux: Prior | None = None,
) -> str:
    prior = prior or normal(0, 2.5)
    prior_intercept = prior_intercept or normal(0, 5)
    prior_aux = prior_aux or normal(0, 2.5)

    if family.name == "gaussian":
        y_decl = "vector[N] y;"
        extra_data = ""
        aux_param = "real<lower=0> sigma;"
        likelihood = "y ~ normal_id_glm(X, alpha, beta, sigma);"
        log_lik = "log_lik[n] = normal_lpdf(y[n] | alpha + X[n] * beta, sigma);"
        y_rep = "y_rep[n] = normal_rng(alpha + X[n] * beta, sigma);"
        aux_prior = prior_aux.stan_lpdf("sigma")
        y_rep_decl = "array[N] real y_rep;"
    elif family.name == "bernoulli":
        y_decl = "array[N] int<lower=0, upper=1> y;"
        extra_data = ""
        aux_param = ""
        likelihood = "y ~ bernoulli_logit_glm(X, alpha, beta);"
        log_lik = "log_lik[n] = bernoulli_logit_lpmf(y[n] | alpha + X[n] * beta);"
        y_rep = "y_rep[n] = bernoulli_logit_rng(alpha + X[n] * beta);"
        aux_prior = ""
        y_rep_decl = "array[N] int y_rep;"
    elif family.name == "poisson":
        y_decl = "array[N] int<lower=0> y;"
        extra_data = ""
        aux_param = ""
        likelihood = "y ~ poisson_log_glm(X, alpha, beta);"
        log_lik = "log_lik[n] = poisson_log_lpmf(y[n] | alpha + X[n] * beta);"
        y_rep = "y_rep[n] = poisson_log_rng(alpha + X[n] * beta);"
        aux_prior = ""
        y_rep_decl = "array[N] int y_rep;"
    elif family.name == "binomial":
        y_decl = "array[N] int<lower=0> y;"
        extra_data = "array[N] int<lower=0> trials;"
        aux_param = ""
        likelihood = "y ~ binomial_logit(trials, alpha + X * beta);"
        log_lik = "log_lik[n] = binomial_logit_lpmf(y[n] | trials[n], alpha + X[n] * beta);"
        y_rep = "y_rep[n] = binomial_rng(trials[n], inv_logit(alpha + X[n] * beta));"
        aux_prior = ""
        y_rep_decl = "array[N] int y_rep;"
    else:
        raise ValueError(f"Unsupported family: {family.name}")

    return f"""
data {{
  int<lower=1> N;
  int<lower=0> K;
  matrix[N, K] X;
  {y_decl}
  {extra_data}
}}
parameters {{
  real alpha;
  vector[K] beta;
  {aux_param}
}}
model {{
  {prior_intercept.stan_lpdf("alpha")}
  {prior.stan_lpdf("beta")}
  {aux_prior}
  {likelihood}
}}
generated quantities {{
  vector[N] log_lik;
  {y_rep_decl}
  for (n in 1:N) {{
    {log_lik}
    {y_rep}
  }}
}}
"""


def write_model_cache(code: str, cache_dir: str | Path | None = None) -> Path:
    cache_root = Path(cache_dir or Path.home() / ".cache" / "lapylace")
    cache_root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    path = cache_root / f"glm_{digest}.stan"
    if not path.exists() or path.read_text() != code:
        path.write_text(code)
    return path
