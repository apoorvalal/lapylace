# lapylace

[Browse the rendered API and estimator guides](https://apoorvalal.github.io/lapylace/)
or [open the package source on main](https://github.com/apoorvalal/lapylace/tree/main).

`lapylace` fits Bayesian generalized linear models with Stan and estimates
many noisy means with empirical Bayes. Use `stan_glm` for posterior draws
of regression parameters and `stan_hierarchy` for crossed Gaussian effects. Use `lapylace.ebayes` for direct estimates with
known sampling variances. Empirical Bayes runs in NumPy and SciPy without
a CmdStan installation.

The package is intended to support examples in *Applied Bayesian Computing in
Python* without forcing each page to write bespoke Stan code.

## Estimator guides

| Submodule | Mathematical content and examples |
| --- | --- |
| `glm`, `families`, `priors`, `stan`, `fit` | [Likelihoods, priors, QR reduction, posterior prediction and PSIS-LOO](docs/glm.md) |
| `fit` | [Varying intercepts and held-out city predictions](docs/fit.md) |
| `hierarchy` | [Crossed Gaussian slopes and nested priors](docs/hierarchy.md) |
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

## Worked examples

| Guide | Run from the repository root |
| --- | --- |
| [Estimate response times, success probabilities, counts and ordered ratings](docs/glm.md) | [`uv run python examples/glms.py`](https://github.com/apoorvalal/lapylace/blob/main/examples/glms.py) |
| [Estimate partially pooled city rates and predict a held-out city](docs/fit.md) | [`uv run python examples/city_rates.py`](https://github.com/apoorvalal/lapylace/blob/main/examples/city_rates.py) |
| [Estimate crossed school and tutor slopes with nested priors](docs/hierarchy.md) | [`uv run python examples/crossed_slopes.py`](https://github.com/apoorvalal/lapylace/blob/main/examples/crossed_slopes.py) |

These scripts generate synthetic data and run four CmdStan chains. For
the local HTML guides and API reference, run
`uv run --locked --with pdoc python docs/build.py` and open
`build/docs/index.html`. MathJax loads from a CDN.

## Features

- Formula parsing through Formulaic.
- Gaussian regression with identity link.
- Bernoulli regression with logit link.
- Poisson and NB2 regression with log link and optional exposure.
- Grouped binomial regression with logit link.
- Ordered logit with learned cutpoints.
- Partial pooling with one noncentered varying intercept.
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
- SciPy and ujson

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

Estimate on-time probability as a function of workload using the
synthetic teams from the [GLM example](https://github.com/apoorvalal/lapylace/blob/main/examples/glms.py). Run from
the repository root.

```python
import lapylace as lp
from examples.glms import synthetic_data

teams = synthetic_data()
fit = lp.stan_glm(
    "on_time ~ load",
    data=teams,
    family=lp.bernoulli(),
    prior=lp.normal(0, 2.5),
    chains=4,
    seed=12,
    iter_sampling=1000,
)

print(fit.summary(["alpha", "beta"]))
print(fit.posterior_epred(teams.head()).mean(axis=0))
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

For ungrouped Gaussian `stan_glm` models with at most 128 predictors and at least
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

### Poisson and negative binomial counts

Use `lp.poisson()` for counts with conditional mean and variance $\mu_i$.
Use `lp.nb2()` for overdispersed counts with conditional variance
$\mu_i + \mu_i^2 / \phi$. Larger $\phi$ means less overdispersion.
The positive parameter `phi` has a half-normal prior with scale 5 by
default. Set `prior_aux` to change it.

```python
fit = lp.stan_glm(
    "claims ~ age",
    data=df,
    family=lp.nb2(),
    exposure="person_years",
    prior_aux=lp.exponential(scale=5),
    chains=4,
    iter_sampling=1000,
)
means = fit.posterior_epred(df.head())
replicates = fit.posterior_predict(df.head())
```

For either count family, the linear predictor is
$\eta_i = \alpha + x_i^\top\beta + \log E_i$ and $\mu_i=\exp(\eta_i)$.
Doubling exposure doubles the expected count at fixed effects. Pass one
of `exposure=` (positive $E_i$) or `offset=` (finite log exposure).
Each accepts a column name or a positional vector with one value per
original row. Leave the exposure out of the formula unless a separate
estimated slope is intentional.

`linear_predictor`, `posterior_epred` and `posterior_predict` reuse the
named column in new data. Pass either keyword explicitly to override it.
With an array at fit time, supply a new offset or exposure on every
prediction call. Missing required values raise an error. Use exposure
of one for rates. Grouped and offset predictions require complete covariate rows.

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

### Ordered logit

Encode the response as consecutive integers from 1 (lowest) to $C$
(highest). The fit infers $C$ from the retained rows, which must include
every label and at least two categories. Keep the usual formula intercept
for reference coding of categorical predictors. For identification, the
global `alpha` is fixed at zero and the design must have full rank without
a constant. The $C-1$ strictly increasing `cutpoints` have independent
normal priors with scale 5 conditioned on their order.

$$
P(Y_i \le k) = \operatorname{logit}^{-1}(c_k - \eta_i),
\qquad P(Y_i=k) = P(Y_i \le k) - P(Y_i \le k-1).
$$

The boundary cumulative probabilities are zero and one.

```python
fit = lp.stan_glm("rating ~ age", df, family=lp.ordered_logit(), chains=4)
prob = fit.posterior_epred(df.head())   # draws x rows x C
lowest = prob[:, :, 0]                  # probability of label 1
labels = fit.posterior_predict(df.head())  # draws x rows, labels 1 through C
```

### Partial pooling across cities

Run `uv run python examples/city_rates.py` with CmdStan installed.
The [self-contained example](https://github.com/apoorvalal/lapylace/blob/main/examples/city_rates.py) generates synthetic
event counts $y_j$ from binomials with different city populations $n_j$.
It compares three estimates of each city's event probability.

1. **Unpooled** uses $y_j/n_j$. Small denominators can produce extreme rates.
2. **Beta-binomial empirical Bayes** estimates positive beta shapes $a,b$
   by maximizing the marginal log likelihood below. The posterior mean
   $(y_j+a)/(n_j+a+b)$ pulls small cities toward $a/(a+b)$. Plugging in
   the shapes ignores uncertainty in their estimation.
3. **Full Bayes** models log odds as $\alpha + \tau z_j$ with independent
   standard normal $z_j$ and a positive group scale $\tau$. Posterior
   draws propagate uncertainty in the intercept and group scale. The
   example reports posterior mean rates and central 90% intervals.
   This model also changes the distribution of rates from beta to
   logistic-normal, so the comparison reflects both choices.

$$
\ell(a,b) = \sum_j \left[\log B(a+y_j,b+n_j-y_j) - \log B(a,b)\right]
  + \text{constant}.
$$

```python
import numpy as np
import pandas as pd

fit = lp.stan_glm("events ~ 1", cities, family=lp.binomial(),
                  trials="population", group="city", chains=4)
rates = fit.posterior_epred(cities)
future = pd.DataFrame({"city": ["C00", "new", "new"]})
rates_new = fit.posterior_epred(future, allow_new_groups=True,
                                rng=np.random.default_rng(7))
```

`group=` names one column outside the formula for any supported family.
The noncentered deviation `group_sd * z_group[j]` enters the linear
predictor. `prior_group` sets the prior on `group_sd` (default half-normal
with scale 1). `fit.group_levels` gives the order of the latent effects.
Known groups reuse their posterior deviations. Unseen groups raise by
default. With `allow_new_groups=True`, each distinct unseen label gets
one fresh deviation per posterior draw, shared across all its rows within
that call. Separate calls resample new effects. Pass a NumPy `Generator`
via `rng` for reproducibility. Replicated outcomes still have separate
observation noise. Group labels are required and cannot be missing.

## Crossed Gaussian Slopes

Use `stan_hierarchy` when two grouping factors cross or when a group's
prior depends on other keys. Here the slope on `x` varies by school,
while the slope on `z` varies independently by tutor. The school table
maps each school to a district for its prior mean and a band for its SD.

```python
import lapylace as lp
from examples.crossed_slopes import simulate, specification

data, tables = simulate()
fit = lp.stan_hierarchy("y ~ w", data, nodes=specification(), tables=tables,
                        chains=4, seed=45, adapt_delta=0.95)
school_slopes = dict(zip(fit.levels["b"], fit.node_draws("b").mean(axis=0)))
```

The [hierarchy guide](docs/hierarchy.md) defines the graph and walks
through predicting two new schools in the same new district.

## Formula Handling

Formulas are parsed by Formulaic. The model has an explicit Stan intercept
parameter named `alpha`, so the Formulaic intercept column is removed before
the design matrix is sent to Stan.

For a fixed-intercept model, `y ~ x` gives

```text
eta = alpha + beta_x * x
```

Use `y ~ 0 + x` to fix the global intercept at zero. Ordered logit
always fixes it at zero.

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
- Gaussian residual scale: half-normal with scale 2.5
- NB2 precision: half-normal with scale 5

## Fitted Model API

`stan_glm()` returns a `BayesGLMFit` after sampling.

Useful methods:

- `fit.draws_pd(variables=None)` returns draws as a pandas DataFrame.
- `fit.summary(variables=None)` returns CmdStanPy summaries.
- `fit.stan_variables()` returns the Stan variables dictionary.
- `fit.beta_draws()` returns coefficient draws.
- `fit.alpha_draws()` returns intercept draws.
- `fit.linear_predictor(new_data)` returns posterior draws of `eta`.
- `fit.posterior_epred(new_data)` returns conditional means for Gaussian and
  count families, success probabilities for Bernoulli and binomial, and
  category probabilities for ordered logit.
- `fit.posterior_predict(new_data)` returns posterior predictive draws.
- `fit.to_arviz()` converts the fit to ArviZ's inference data format.
- `fit.loo()` runs PSIS-LOO through ArviZ.

For grouped binomial models, `posterior_predict()` requires trial counts for
the prediction data:

```python
y_rep = fit.posterior_predict(new_df, trials=new_df["n_trials"].to_numpy())
```

By default Stan saves `y_rep` and one `log_lik` per training row per draw.
Ordered logit uses the log probability of the observed label. ArviZ
receives `log_lik` in the `log_likelihood` group. For grouped fits these
values condition on the sampled group effects. Row-wise PSIS-LOO does
not estimate performance on an entirely new group. Use held-out groups
to answer that question.

Set `generated_quantities=False` for faster fitting without either array.
All prediction helpers still work. ArviZ then omits the log-likelihood
group and `fit.loo()` raises a clear error.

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
LAPYLACE_TEST_STAN=1 uv run pytest -q
```

Run a quick import check:

```bash
uv run python -c "import lapylace as lp; print(lp.gaussian())"
```

## Current Limitations

- Formulas require a single numeric response.
- Supported links are fixed by family.
- Varying slopes and crossed factors require Gaussian identity models via
  `stan_hierarchy`. Weights and distributional formulas are unsupported.
  Offsets are available for Poisson and NB2 via `stan_glm`.
- Sampling requires a local CmdStan installation.
- Sparse matrices are not currently used.
