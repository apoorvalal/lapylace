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
    *,
    generated_quantities: bool = True,
    intercept: bool = True,
) -> str:
    prior = prior or normal(0, 2.5)
    prior_intercept = prior_intercept or normal(0, 5)
    prior_aux = prior_aux or normal(0, 2.5)

    transformed_data = ""
    if family.name == "gaussian":
        y_decl = "vector[N] y;"
        extra_data = ""
        aux_param = "real<lower=0> sigma;"
        # Orthogonality preserves ||alpha + X beta - y||. Keep the original
        # parameters and priors, and avoid the QR cost for short or wide X.
        transformed_data = """
transformed data {
  int use_qr = N >= 8 * (K + 2) && K <= 128;
  matrix[use_qr ? K + 2 : 0, K + 2] R;
  if (use_qr)
    R = qr_thin_R(append_col(append_col(rep_vector(1.0, N), X), y));
}"""
        likelihood = """if (use_qr) {
    vector[K + 2] residual = R * append_row(append_row(alpha, beta), -1.0);
    target += -N * log(sigma) - 0.5 * dot_self(residual / sigma);
  } else {
    y ~ normal_id_glm(X, alpha, beta, sigma);
  }"""
        log_lik = "log_lik[n] = normal_lpdf(y[n] | eta[n], sigma);"
        y_rep = "y_rep[n] = normal_rng(eta[n], sigma);"
        aux_prior = prior_aux.stan_lpdf("sigma")
        y_rep_decl = "array[N] real y_rep;"
    elif family.name == "bernoulli":
        y_decl = "array[N] int<lower=0, upper=1> y;"
        extra_data = ""
        aux_param = ""
        likelihood = "y ~ bernoulli_logit_glm(X, alpha, beta);"
        log_lik = "log_lik[n] = bernoulli_logit_lpmf(y[n] | eta[n]);"
        y_rep = "y_rep[n] = bernoulli_logit_rng(eta[n]);"
        aux_prior = ""
        y_rep_decl = "array[N] int y_rep;"
    elif family.name == "poisson":
        y_decl = "array[N] int<lower=0> y;"
        extra_data = ""
        aux_param = ""
        likelihood = "y ~ poisson_log_glm(X, alpha, beta);"
        log_lik = "log_lik[n] = poisson_log_lpmf(y[n] | eta[n]);"
        y_rep = "y_rep[n] = poisson_log_rng(eta[n]);"
        aux_prior = ""
        y_rep_decl = "array[N] int y_rep;"
    elif family.name == "binomial":
        y_decl = "array[N] int<lower=0> y;"
        extra_data = "array[N] int<lower=0> trials;"
        aux_param = ""
        likelihood = "y ~ binomial_logit(trials, alpha + X * beta);"
        log_lik = "log_lik[n] = binomial_logit_lpmf(y[n] | trials[n], eta[n]);"
        y_rep = "y_rep[n] = binomial_rng(trials[n], inv_logit(eta[n]));"
        aux_prior = ""
        y_rep_decl = "array[N] int y_rep;"
    else:
        raise ValueError(f"Unsupported family: {family.name}")

    fixed_alpha = "" if intercept else "\ntransformed parameters { real alpha = 0.0; }"
    code = f"""
data {{
  int<lower=1> N;
  int<lower=0> K;
  matrix[N, K] X;
  {y_decl}
  {extra_data}
}}{transformed_data}
parameters {{
  {"real alpha;" if intercept else ""}
  vector[K] beta;
  {aux_param}
}}{fixed_alpha}
model {{
  {prior_intercept.stan_lpdf("alpha") if intercept else ""}
  {prior.stan_lpdf("beta")}
  {aux_prior}
  {likelihood}
}}
"""
    if not generated_quantities:
        return code
    return code + f"""
generated quantities {{
  vector[N] log_lik;
  {y_rep_decl}
  {{
    vector[N] eta = alpha + X * beta;
    for (n in 1:N) {{
      {log_lik}
      {y_rep}
    }}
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
