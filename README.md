# lapylace

`lapylace` is a small, formula-first Bayesian regression library for Python.
It is named after Pierre-Simon Laplace and is meant to cover the day-to-day
surface that `rstanarm::stan_glm()` and simple `brms` formulas cover in R,
while keeping CmdStanPy as the inference backend.

The package is intended to support examples in *Applied Bayesian Computing in
Python* without forcing each page to write bespoke Stan code.

## Features

- Formula parsing through Formulaic.
- Gaussian regression with identity link.
- Bernoulli regression with logit link.
- Poisson regression with log link.
- Grouped binomial regression with logit link.
- Weakly informative normal, Student-t, Cauchy, and exponential priors.
- Generated Stan code cached locally and sampled through CmdStanPy.
- Posterior summaries, posterior predictions, expected predictions, and
  linear predictors.
- ArviZ conversion and PSIS-LOO helpers.

## Requirements

`lapylace` requires Python 3.12 or newer.

Runtime dependencies are:

- ArviZ
- CmdStanPy
- Formulaic
- NumPy
- pandas

CmdStanPy also needs a working CmdStan installation before you can sample
models. If CmdStan is not installed yet, run:

```bash
python -m cmdstanpy.install_cmdstan
```

## Installation

From this repository:

```bash
uv sync
```

For editable development installs without `uv`:

```bash
python -m pip install -e .
```

## Quick Start

```python
import lapylace as lp

fit = lp.stan_glm(
    "switch ~ dist100 + arsenic",
    data=wells,
    family=lp.bernoulli(),
    prior=lp.normal(0, 2.5),
    chains=4,
    iter_sampling=1000,
)

print(fit.summary())
pred = fit.posterior_predict(wells.head())
loo = fit.loo()
```

`stan_glm()` accepts sampling keyword arguments supported by
`cmdstanpy.CmdStanModel.sample()`. If no sampling keyword arguments are passed,
it returns the compiled `CmdStanModel` instead of running the sampler.

## Supported Families

### Gaussian

Use `lp.gaussian()` for continuous outcomes with an identity link.

```python
fit = lp.stan_glm(
    "y ~ x1 + x2",
    data=df,
    family=lp.gaussian(),
    chains=4,
    iter_sampling=1000,
)
```

The generated Stan model uses a normal likelihood with an auxiliary `sigma`
parameter.

### Bernoulli

Use `lp.bernoulli()` for binary outcomes coded as `0` and `1`.

```python
fit = lp.stan_glm(
    "clicked ~ age + previous_visits",
    data=df,
    family=lp.bernoulli(),
    chains=4,
    iter_sampling=1000,
)
```

### Poisson

Use `lp.poisson()` for nonnegative count outcomes.

```python
fit = lp.stan_glm(
    "claims ~ exposure + age",
    data=df,
    family=lp.poisson(),
    chains=4,
    iter_sampling=1000,
)
```

### Grouped Binomial

Use `lp.binomial()` for grouped binomial outcomes. The left-hand side of the
formula is the number of successes. Pass the number of trials with `trials`.

```python
fit = lp.stan_glm(
    "successes ~ treatment + site",
    data=df,
    family=lp.binomial(),
    trials="n_trials",
    chains=4,
    iter_sampling=1000,
)
```

## Formula Handling

Formulas are parsed by Formulaic. The model has an explicit Stan intercept
parameter named `alpha`, so the Formulaic intercept column is removed before
the design matrix is sent to Stan.

This means:

```python
lp.stan_glm("y ~ x", data=df, ...)
```

fits:

```text
eta = alpha + beta_x * x
```

not:

```text
eta = alpha + beta_intercept + beta_x * x
```

Formulaic model state is retained on fitted objects so that prediction data is
encoded consistently with the training data.

## Priors

`stan_glm()` accepts separate priors for coefficients, the intercept, and
auxiliary parameters:

```python
fit = lp.stan_glm(
    "y ~ x",
    data=df,
    family=lp.gaussian(),
    prior=lp.normal(0, 2.5),
    prior_intercept=lp.normal(0, 5),
    prior_aux=lp.exponential(1),
    chains=4,
    iter_sampling=1000,
)
```

Available prior helpers:

- `lp.normal(location=0.0, scale=1.0)`
- `lp.student_t(df=3.0, location=0.0, scale=2.5)`
- `lp.cauchy(location=0.0, scale=2.5)`
- `lp.exponential(scale=1.0)`

Defaults are:

- coefficients: `normal(0, 2.5)`
- intercept: `normal(0, 5)`
- auxiliary parameter: `normal(0, 2.5)`

## Fitted Model API

`stan_glm()` returns a `BayesGLMFit` after sampling.

Useful methods:

- `fit.draws_pd(variables=None)` returns draws as a pandas DataFrame.
- `fit.summary(variables=None)` returns CmdStanPy summaries.
- `fit.stan_variables()` returns the Stan variables dictionary.
- `fit.beta_draws()` returns coefficient draws.
- `fit.alpha_draws()` returns intercept draws.
- `fit.linear_predictor(new_data)` returns posterior draws of `eta`.
- `fit.posterior_epred(new_data)` returns posterior draws of expected outcomes.
- `fit.posterior_predict(new_data)` returns posterior predictive draws.
- `fit.to_arviz()` converts to `arviz.InferenceData`.
- `fit.loo()` runs PSIS-LOO through ArviZ.

For grouped binomial models, `posterior_predict()` requires trial counts for
the prediction data:

```python
y_rep = fit.posterior_predict(new_df, trials=new_df["n_trials"].to_numpy())
```

## Stan Model Cache

Generated Stan code is cached under:

```text
~/.cache/lapylace
```

Pass `cache_dir` to `stan_glm()` to use a different cache location:

```python
fit = lp.stan_glm(
    "y ~ x",
    data=df,
    cache_dir=".stan-cache",
    chains=4,
    iter_sampling=1000,
)
```

## Development

Install dependencies:

```bash
uv sync
```

Run tests:

```bash
uv run pytest -q
```

Run a quick import check:

```bash
uv run python -c "import lapylace as lp; print(lp.gaussian())"
```

## Current Limitations

- Only one-sided response formulas are supported.
- Supported links are fixed by family.
- Offsets, weights, random effects, and distributional formulas are not yet
  implemented.
- Sampling requires a local CmdStan installation.
- Sparse matrices are not currently used.
