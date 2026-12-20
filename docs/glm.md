# Formula-first Bayesian GLMs

Run `uv run python examples/glms.py` from the repository root after
`uv sync` and CmdStan installation. The script estimates six models on
the same 180 synthetic service teams. Each row describes a team at a
workload measured in standard deviations. The examples below use the
script's data generator. Run the blocks in order from a Python session
started with `uv run python` at the repository root.

```python
import numpy as np
import pandas as pd
import lapylace as lp
from examples.glms import synthetic_data

df = synthetic_data()
new = pd.DataFrame({"load": [0.0, 1.0]})
rng = np.random.default_rng(83)
sample = dict(chains=4, iter_warmup=500, iter_sampling=750, seed=12,
              show_progress=False, adapt_delta=0.9)
```

The formula names the outcome on the left and predictors on the right.
`family` determines what one observation means. `sample` supplies the same
sampler settings throughout. Without sampling keywords `stan_glm` returns
a CmdStan model, so include `**sample` to obtain a fitted object.

For a shared slope and a different baseline per group, continue to
[Partial pooling with varying intercepts](fit.md).

## Estimate a mean response time and a future wait

```python
timing = lp.stan_glm("minutes ~ load", df, prior_intercept=lp.normal(12, 5), **sample)
print(timing.columns)
print(timing.summary(["alpha", "beta", "sigma"]))
print(timing.result.divergences)
mean = timing.posterior_epred(new)
future = timing.posterior_predict(new, rng=rng)
for draws in (mean, future):
    print(np.quantile(draws, [0.05, 0.5, 0.95], axis=0).T)
```

Gaussian is the default. `alpha` measures the expected time at average
load. `beta[1]` measures the change in minutes for one more standard
deviation of load. Match slopes to `timing.columns` in order. The sample
run estimated about 2.07 extra minutes per standard deviation.

Both arrays have 3,000 posterior draws and two prediction rows. At
average load the middle 90% of mean draws spanned about 11.65 to 12.11
minutes. For one future wait it spanned about 8.72 to 14.96 minutes.
Use the second interval to describe what a customer might experience.

## Estimate a change in on-time probability

```python
single = lp.stan_glm("on_time ~ load", df, family=lp.bernoulli(), **sample)
p = single.posterior_epred(new)
difference = p[:, 1] - p[:, 0]
print(np.quantile(difference, [0.05, 0.5, 0.95]))
```

One observation is one binary result per team, coded 0 or 1. A slope
on the log-odds scale can be hard to interpret. Subtracting probabilities
within each draw gives a contrast on the probability scale while preserving
the dependence between both predictions. The median change was about
$-0.12$, a decrease of 12 percentage points. This is a model-based
association. A causal interpretation would require additional assumptions.

## Estimate how many of 40 requests will arrive on time

```python
batch = lp.stan_glm("met ~ load", df, family=lp.binomial(),
                    trials="requests", **sample)
expected = 40 * batch.posterior_epred(new)
realized = batch.posterior_predict(new, trials=40, rng=rng)
print(expected.mean(axis=0))
print(np.quantile(realized, [0.05, 0.95], axis=0).T)
```

Here each row records successes out of a known number of trials. Supply
counts, never percentages. The two posterior expected counts were about
27.5 and 21.1. Predicted realized counts are integers. The grouped
binomial likelihood aggregates trials within a row. The separate `group`
option shares information across rows through a varying intercept.

## Estimate failure rates and check for excess zeros

```python
periods = pd.DataFrame({"load": [0.0, 0.0], "days": [1.0, 2.0]})
print((df.failures == 0).mean())
for family in [lp.poisson(), lp.nb2()]:
    fit = lp.stan_glm("failures ~ load", df, family=family, exposure="days", **sample)
    expected = fit.posterior_epred(periods)
    np.testing.assert_allclose(expected[:, 1], 2 * expected[:, 0])
    print(family.name, expected.mean(axis=0))
    replicated = fit.result.stan_variable("y_rep")
    print(np.quantile((replicated == 0).mean(axis=1), [0.05, 0.95]))
    print(fit.loo())
```

The first prediction is a daily rate. The second is an expected count
over two days. With the same load, doubling the duration doubles the
expected count in every draw. Supply positive `exposure="days"` or its
logarithm as `offset=np.log(df.days)`. A named column is read again at
prediction time. For an array fit, supply a fresh vector of offsets or
exposures with every prediction. Explicit values override a named column.

The script simulates overdispersed counts. Both models estimated roughly
0.82 failures per day at average load. Yet 23% of teams recorded zero
failures. In replicated datasets, the middle 90% of zero fractions was
roughly 7-14% under Poisson and 16-28% under NB2. The latter reproduced
a feature the Poisson model missed. The comparison uses each team's
actual observation period and load.

## Estimate probabilities for ratings from 1 to 4

```python
ratings = lp.stan_glm("rating ~ load", df, family=lp.ordered_logit(), **sample)
print(ratings.summary(["beta", "cutpoints"]))
prob = ratings.posterior_epred(new)
np.testing.assert_allclose(prob.sum(axis=-1), 1)
print(prob.mean(axis=0))
labels = ratings.posterior_predict(new, rng=rng)
print(labels[:5])
```

Use consecutive integer labels starting at 1, with every category present
in the fitted rows. The last axis of `prob` is in label order, so
`prob[:, :, 0]` gives the probability of rating 1. The example estimated
about 27% at average load and 54% at higher load. `labels` has one sampled
integer per draw and row. The order carries information even if the
distance between adjacent ratings has no physical units.

## Check the fit before reporting estimates

- Inspect `fit.result.divergences` by chain. Investigate divergences and
  the scaling of the predictors and priors before relying on intervals.
- Use `fit.summary` to check that free parameters have R-hat near one and
  enough effective samples for the desired precision. Compare Monte Carlo
  standard errors with the size of the contrasts you intend to report.
  A constant such as ordered logit's fixed `alpha` has no meaningful R-hat.
- Compare observed features with `y_rep`, as with the zero fractions above.
  Sampler convergence alone cannot identify a poor likelihood.
- Compare `fit.loo()` only on the same response and held-out units. Higher
  expected log predictive density favors better prediction. Inspect
  Pareto diagnostics and uncertainty in paired differences. Refit
  influential held-out cases when importance sampling is unreliable.
  `fit.to_arviz()` provides the draws and pointwise likelihoods.

The reported values illustrate one seeded run. Small differences across
platforms and Stan versions are expected.

## Design and likelihoods

With design row $x_i$, set $\eta_i=\alpha+x_i^\top\beta$.
Formulaic's intercept is represented by $\alpha$ exactly once.
For `y ~ 0 + x` or `y ~ x - 1`, $\alpha$ is fixed at zero.
The responses are conditionally independent given the parameters.
`lapylace.families` supplies six likelihoods. The following equations
describe the fitted outcomes and pointwise log likelihoods.

### Gaussian with identity link

For a real response, $Y_i\sim N(\eta_i,\sigma^2)$ with $\sigma>0$.

$$
\ell_i=-\tfrac12\log(2\pi)-\log\sigma-\frac{(y_i-\eta_i)^2}{2\sigma^2}.
$$

The identity-link Gaussian likelihood can be evaluated using a small QR
factor. For $D=[1,X,y]=QR$ and $c=(\alpha,\beta^\top,-1)^\top$,
orthogonality gives $\sum_i(y_i-\eta_i)^2=\lVert Rc\rVert^2$.
Without varying intercepts, when $n\ge 8(K+2)$ and $K\le128$, Stan
factors $D$ once per chain and
evaluates $-n\log\sigma-\lVert Rc\rVert^2/(2\sigma^2)$ up to constants.
The coefficient priors stay on the original scale. Other designs use
`normal_id_glm`. Both paths evaluate individual log likelihoods on
the original observations.

### Bernoulli and grouped binomial with logit link

Let $p_i=1/(1+\exp(-\eta_i))$. Bernoulli sets $t_i=1$.
Grouped binomial takes `trials` as a column name or an array aligned to
the original rows. Counts must be integers with $0\le y_i\le t_i$.

$$
Y_i\sim\operatorname{Binomial}(t_i,p_i), \qquad
\ell_i=\log\binom{t_i}{y_i}+y_i\eta_i-t_i\log(1+\exp(\eta_i)).
$$

The expected success count is $t_i p_i$. `posterior_epred` returns the
probability $p_i$ for both families. Multiply by the new trial counts
for expected grouped counts.

### Poisson with log link

For nonnegative integer counts, $Y_i\sim\operatorname{Poisson}(\exp(\eta_i))$.

$$
\ell_i=y_i\eta_i-\exp(\eta_i)-\log(y_i!).
$$

For Poisson and NB2 the exposure adds $\log E_i$ to $\eta_i$ with
coefficient one. Adding an ordinary predictor to the formula instead
estimates a slope.

### NB2 with log link

The mean is $\mu_i=\exp(\eta_i)$ and conditional variance is
$\mu_i+\mu_i^2/\phi$. Larger $\phi$ approaches Poisson dispersion.
The likelihood for observation $i$ is

$$
P(Y_i=y)=\frac{\Gamma(y+\phi)}{\Gamma(\phi)y!}
\left(\frac{\phi}{\phi+\mu_i}\right)^\phi
\left(\frac{\mu_i}{\phi+\mu_i}\right)^y .
$$

### Ordered logit with proportional odds

For $C$ labels, the $C-1$ cutpoints have independent normal priors
with scale 5 conditioned on strict ordering. The global intercept is
fixed at zero to identify the location. Keep the default Formulaic
intercept for reference coding. A full set of dummy columns would
reintroduce a constant. With $F$ the logistic CDF, $c_0=-\infty$ and
$c_C=+\infty$, the category probabilities are

$$
P(Y_i=k)=F(c_k-\eta_i)-F(c_{k-1}-\eta_i).
$$

All cutpoints share a slope. The pointwise log likelihood is the log
probability of the observed label.

## Priors and posterior

`lapylace.priors` provides independent priors. The defaults are
$\alpha\sim N(0,5^2)$, $\beta_j\sim N(0,2.5^2)$, and for the Gaussian
model $\sigma\sim N(0,2.5^2)$ restricted to positive values.
`prior` is shared by all slopes, `prior_intercept` applies only to a free
intercept, and `prior_aux` applies to Gaussian $\sigma$ or NB2 $\phi$
(default half-normal with scale 5 for $\phi$). Predictors are in the units
defined by the formula. Check whether these scales are plausible for the
chosen units and link.

For location $m$, scale $s>0$, and $u=(b-m)/s$, a normal density is
proportional to $\exp(-u^2/2)/s$. A Student distribution with $\nu>0$
degrees of freedom has density proportional to
$(1+u^2/\nu)^{-(\nu+1)/2}/s$. Cauchy is the case $\nu=1$.
`exponential(scale=s)` has density $\exp(-b/s)/s$ on the nonnegative
line. Use it for a positive auxiliary parameter.

For all free parameters $\psi$ the posterior is

$$
p(\psi\mid y,X)\ \propto\ p(\psi)\exp\left(\sum_i\ell_i(\psi)\right).
$$

CmdStanPy passes sampling options to Stan. Its default NUTS sampler
approximates this distribution with draws. Check divergences, effective
sample size and split-chain convergence diagnostics before summarizing.
Omitting all sampler keywords returns a model object without sampling.

## Prediction, replication and model comparison

`lapylace.fit.BayesGLMFit` reuses fitted feature encodings. Returned
predictions have draws along the first axis and observations along the
second. Ordered probabilities add a third axis for categories.
For a new design $X_*$, `linear_predictor` computes
$\eta_*^{(s)}=\alpha^{(s)}+X_*\beta^{(s)}$ plus any offset and group effect.
`posterior_epred` applies the inverse link separately to each draw.
Averaging these values estimates the posterior mean on the response
scale, subject to the grouped-binomial convention above.
`posterior_predict` additionally draws outcomes from the likelihood.
Its spread therefore includes observation noise.

With `generated_quantities=True`, Stan returns `y_rep` and `log_lik` for
the training observations. `to_arviz` passes pointwise log likelihoods to
ArviZ. `loo` uses Pareto-smoothed importance sampling to approximate

$$
\mathrm{elpd}_{\mathrm{loo}}=\sum_i \log\int p(y_i\mid\psi)
p(\psi\mid y_{-i})\,d\psi .
$$

The raw importance ratios for observation $i$ are proportional to
$\exp(-\ell_i(\psi^{(s)}))$. Inspect Pareto tail diagnostics before
comparing models. The leave-out unit is one row, hence one batch of
trials for grouped counts. Several rows may share a group effect.
With `generated_quantities=False` the two training arrays
are absent and `loo` is unavailable. Prediction on supplied data still works.
