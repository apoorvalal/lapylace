# lapylace

[Browse the rendered API and estimator guides](https://apoorvalal.github.io/lapylace/)
or [open the package source on main](https://github.com/apoorvalal/lapylace/tree/main).

`lapylace` fits Bayesian generalized linear models with Stan and estimates
many noisy means with empirical Bayes. Use `stan_glm` for posterior draws
of regression parameters. Use `lapylace.ebayes` for direct estimates with
known sampling variances. Empirical Bayes runs in NumPy and SciPy without
a CmdStan installation.

The package is intended to support examples in *Applied Bayesian Computing in
Python* without forcing each page to write bespoke Stan code.

## Estimator guides

| Submodule | Mathematical content and examples |
| --- | --- |
| `glm`, `families`, `priors`, `stan`, `fit` | [Likelihoods, priors, QR reduction, posterior prediction and PSIS-LOO](docs/glm.md) |
| `ebayes.normal` | [Normal-normal moments, James-Stein and Efron-Morris](docs/normal.md) |
| `ebayes.mixture` | [Tweedie scores, Gaussian KDE and grid-based Kiefer-Wolfowitz NPMLE](docs/mixture.md) |
| `ebayes.regression` | [Fay-Herriot GLS, split samples, cross-fitting and SURE](docs/regression.md) |

## Empirical Bayes

Each input row represents a noisy estimate of a latent quantity. Pass
variances in squared units. One scalar means all observations have the
same sampling variance. A vector allows different precisions for
`normal_means`, `g_model`, `fay_herriot`, `split_sample` and `ebcf`.

```python
import numpy as np
from lapylace import ebayes as eb

rng = np.random.default_rng(7)
x = rng.normal(size=(100, 2))
theta = x[:, 0] + rng.normal(scale=0.5, size=100)
y = theta + rng.normal(size=100)
estimates = {
    "direct": y,
    "normal": eb.normal_means(y).estimate,
    "Stein": eb.james_stein(y),
    "marginal": eb.f_model(y).estimate,
    "mixture": eb.g_model(y).estimate,
    "area regression": eb.fay_herriot(y, x).estimate,
    "cross-fitted": eb.ebcf(y, x, folds=5, seed=7).estimate,
}
for name, estimate in estimates.items():
    print(name, np.mean((estimate - theta) ** 2))
```

Use `split_sample` for a frozen rule that can denoise future observations.
Use `ebcf` when each current observation needs an out-of-fold target.

## GLM Features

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
- SciPy
- ujson for CmdStanPy's JSON writer

CmdStanPy also needs a working CmdStan installation before you can sample
models. If CmdStan is not installed yet, run:

```bash
python -m cmdstanpy.install_cmdstan
```

## Installation

Run the installation commands in a checkout of the `main` branch.

```bash
uv sync
```

For editable development installs without `uv`:

```bash
python -m pip install -e .
```

## GLM Quick Start

```python
import lapylace as lp
import numpy as np
import pandas as pd

rng = np.random.default_rng(4)
wells = pd.DataFrame({"dist100": rng.uniform(0, 2, 300), "arsenic": rng.normal(size=300)})
wells["switch"] = rng.binomial(1, 1 / (1 + np.exp(wells.dist100 - wells.arsenic)))

fit = lp.stan_glm(
    "switch ~ dist100 + arsenic",
    data=wells,
    family=lp.bernoulli(),
    prior=lp.normal(0, 2.5),
    chains=4,
    iter_sampling=1000,
)

print(fit.summary(["alpha", "beta"]))
pred = fit.posterior_predict(wells.head())
loo = fit.loo()
```

`stan_glm()` accepts sampling keyword arguments supported by
`cmdstanpy.CmdStanModel.sample()`. If no sampling keyword arguments are passed,
it returns the compiled `CmdStanModel` instead of running the sampler.

## Performance

For coefficient estimates and predictions on new data, use
`generated_quantities=False`. This saves two CSV columns per training
observation on every draw. The sampler still uses the same likelihood,
priors, chains, warmup, and draw count.

```python
fit = lp.stan_glm(
    "y ~ x1 + x2",
    data=df,
    chains=4,
    iter_sampling=1000,
    generated_quantities=False,
)
predictions = fit.posterior_predict(df.head())
```

Keep the default `generated_quantities=True` for pointwise log likelihoods
(`log_lik`), in-sample replicated outcomes (`y_rep`), or `fit.loo()`.
Each setting compiles a separate model on first use. Repeating a fit in the
same process reuses model setup and always samples fresh draws.

For Gaussian models with at most 128 predictors and at least
`8 * (K + 2)` rows, Stan computes a thin QR factorization of the intercept,
predictors, and response once per chain. This preserves the sum of squared
residuals while reducing the work per likelihood evaluation. Smaller or
wider designs use Stan's `normal_id_glm`. Floating-point differences can
change individual draws even when the seed is fixed.

Prediction uses numeric columns in the fitted order for simple additive
formulas. Interactions, transformations, categorical predictors, and missing
values use the saved Formulaic model specification.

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

For `y ~ x`, the linear predictor is

```text
eta = alpha + beta_x * x
```

Use `y ~ 0 + x` or `y ~ x - 1` for regression through the origin. These
formulas now fix `alpha` at zero, changing earlier fits that always estimated it.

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
- `fit.to_arviz()` converts to the installed ArviZ version's inference data format.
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

The package lives on `main`. The guides, renderer and published HTML live on
`gh-pages`. From the package checkout, create a separate Pages worktree once
and render the reference using the package environment.

```bash
git worktree add ../lapylace-pages gh-pages
uv run --locked --with pdoc python ../lapylace-pages/docs/build.py --output ../lapylace-pages
```

Open `../lapylace-pages/index.html` to preview the site. MathJax loads from
a CDN. For a local preview without changing the Pages worktree, omit
`--output ../lapylace-pages` and open `build/docs/index.html` instead.

Install dependencies:

```bash
uv sync
```

Run tests:

```bash
uv run pytest -q
```

With CmdStan 2.31 or newer installed, run the sampler and gradient tests
and benchmark the two output settings with the following commands.

```bash
LAPYLACE_TEST_STAN=1 uv run pytest -q
uv run python benchmarks/glm.py
uv run python benchmarks/glm.py --lean
uv run python benchmarks/glm.py --family bernoulli
uv run python benchmarks/glm.py --family bernoulli --lean
```

The benchmark reports median time through the first coefficient extraction
over three fits after compilation, CSV size, and repeated expected prediction
times. It uses 2,000 rows, four predictors, one chain, 200 warmup iterations,
and 300 draws. Use `--rows`, `--draws`, and `--runs` to vary the workload.

Run a quick import check:

```bash
uv run python -c "import lapylace as lp; print(lp.gaussian())"
```

## Current Limitations

- Formulas require a single numeric response column.
- Supported links are fixed by family.
- Offsets, weights, random effects, and distributional formulas are not yet
  implemented.
- Sampling requires a local CmdStan installation.
- Sparse matrices are not currently used.
