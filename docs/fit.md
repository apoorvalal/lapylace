# Partial pooling with a varying-intercept GLM

## Estimate city event rates from unequal populations

City C00 recorded zero events in 25 people. City C29 recorded 118 in
2,500. How much evidence does a zero provide about the underlying rate?
A varying-intercept model uses all cities to learn how much rates differ,
then estimates each city's rate using its own evidence as well.

Run `uv run python examples/city_rates.py` with CmdStan installed. The
example generates 30 synthetic cities with a fixed seed and prints three
estimates per city. To follow along interactively, start `uv run python`
in the repository root and run the blocks below in order.
The [GLM guide](glm.md) covers the other families and fit diagnostics.

```python
import numpy as np
import pandas as pd
import lapylace as lp
from examples.city_rates import synthetic_cities, beta_binomial, fit_cities

cities = synthetic_cities()
y = cities.events.to_numpy()
n = cities.population.to_numpy()
a, b = beta_binomial(y, n)
raw = y / n
eb = (a + y) / (a + b + n)
```

### Estimate each rate separately

Assume $Y_j\mid p_j\sim\operatorname{Binomial}(n_j,p_j)$.
The unpooled estimate $y_j/n_j$ uses only city $j$. For C00 it equals
zero, although many small positive rates are consistent with the data.
Complete pooling would assign every city $\sum_j y_j/\sum_j n_j$,
ignoring genuine differences between cities.

### Estimate a common beta distribution and shrink toward its mean

With $p_j\sim\operatorname{Beta}(a,b)$ the marginal log likelihood,
up to terms independent of the shapes, is

$$
\ell(a,b)=\sum_j\left[\log B(a+y_j,b+n_j-y_j)-\log B(a,b)\right].
$$

The example optimizes over log shapes so that $a,b>0$. The plug-in
posterior mean is a weighted average of the raw rate and the shared mean.

$$
\frac{a+y_j}{a+b+n_j}
=\frac{n_j}{a+b+n_j}\frac{y_j}{n_j}
+\frac{a+b}{a+b+n_j}\frac{a}{a+b}.
$$

Here the fitted shapes sum to about 70.5. The 25 observations in C00
receive about 26% of the weight, while the 2,500 in C29 receive about
97%. An interval from the beta posterior with these fitted shapes held
fixed omits uncertainty in the shapes. The helper is specific to this
example and lives in the script.

### Estimate city log odds and their population spread jointly

```python
fit = lp.stan_glm(
    "events ~ 1", cities, family=lp.binomial(), trials="population",
    group="city", prior_intercept=lp.normal(-3, 1.5), prior_group=lp.normal(0, 1),
    seed=19, chains=4, iter_warmup=750, iter_sampling=1000,
    adapt_delta=0.95, show_progress=False,
)
print(fit.summary(["alpha", "group_sd"]))
print(fit.result.divergences)
rates = fit.posterior_epred(cities)
print(np.column_stack((raw, eb, rates.mean(axis=0)))[[0, -1]])
print(np.quantile(rates[:, 0], [0.05, 0.95]))
```

The formula estimates a population intercept. `trials` supplies each
binomial denominator. `group` separately identifies the rows sharing a
city effect. These arguments serve different purposes.

$$
\operatorname{logit}(p_j)=\alpha+\tau z_j,\qquad
z_j\sim N(0,1),\quad
\alpha\sim N(-3,1.5^2),\quad \tau\sim\operatorname{HalfNormal}(1).
$$

Stan samples standard-normal deviations `z_group` and multiplies them by
`group_sd` ($\tau$). This noncentered parameterization separates the
unit-scale draws from the learned scale. `fit.group_levels` gives the
order of the deviations. Small $\tau$ gives stronger pooling on the
log-odds scale. The intercept gives the log odds for zero deviation.
A population-average probability requires averaging over deviations
because the inverse logit is nonlinear.

| City | Events / population | Unpooled | Beta EB | Full Bayes |
| --- | --- | --- | --- | --- |
| C00 | 0 / 25 | 0.00% | 4.21% | 4.13% |
| C29 | 118 / 2500 | 4.72% | 4.75% | 4.73% |

The central 90% posterior interval for C00's latent probability was
about 1.6% to 7.7% in a seeded run. It integrates over uncertainty in
$\alpha$, $\tau$ and the city's deviation. The full model also changes
the mixing distribution from beta to logistic-normal, so differences
between estimates cannot be attributed solely to hyperparameter uncertainty.

## Predict a fresh observation in a known city

```python
rng = np.random.default_rng(91)
known = pd.DataFrame({"city": ["C00"]})
p_known = fit.posterior_epred(known)
np.testing.assert_allclose(p_known[:, 0], rates[:, 0])
events = fit.posterior_predict(known, trials=25, rng=rng)
print(np.quantile(events, [0.05, 0.95]))
```

The model already saw C00's data. Each draw reuses that city's fitted
deviation. The future count adds fresh binomial variation. The interval
for a future count and the interval for a latent probability answer
different questions.

## Predict two batches from one new city

```python
future = pd.DataFrame({"city": ["C00", "future", "future"]})
p = fit.posterior_epred(future, allow_new_groups=True, rng=rng)
np.testing.assert_array_equal(p[:, 1], p[:, 2])
counts = fit.posterior_predict(future, trials=[25, 50, 100],
                               allow_new_groups=True, rng=rng)
print(counts.mean(axis=0))
```

Unseen labels raise an error by default. Opting in draws one independent
standard-normal deviation per distinct new city in each posterior draw,
scaled by that draw's $\tau$. Repeated labels share this effect **within
a call**. In this intercept-only model both new rows have identical
probabilities, while their realized counts can differ. With covariates
the shared deviation is added to each row's own linear predictor.

Separate calls resample new effects. To obtain exactly matched probabilities
and counts, compute `p` once and draw `rng.binomial([25, 50, 100], p)`.
Use one label per distinct new city and include a nonmissing grouping
column in every prediction frame.

## Assess predictions for a genuinely held-out city

To evaluate generalization to unseen cities, exclude every observation
of the test city **before fitting**. Renaming a training label at prediction
time would leave its information in the population estimates.

```python
held = cities.city == "C15"
training = cities.loc[~held]
test = cities.loc[held, ["city", "population"]]
refit = fit_cities(training)
assert "C15" not in refit.group_levels
simulated = refit.posterior_predict(
    test, trials=test.population.to_numpy(), allow_new_groups=True,
    rng=np.random.default_rng(92),
)
print(np.quantile(simulated, [0.05, 0.95]))
print(cities.loc[held, "events"].item())
```

The script predicted roughly 4 to 33 events for C15, which recorded 8.
One held-out example illustrates the procedure. To estimate performance
across cities, repeat with disjoint city folds and evaluate predictions
only on the excluded rows. `fit.loo()` works row by row using likelihoods
conditional on sampled group effects. With repeated observations in each
city, leaving out one row generally keeps information from its city.

## Scope of the hierarchy

All six GLM families support one grouping column and one shared scale.
For example, `"events ~ load"` with `group="city"` estimates a common load
slope and a separate baseline per city. `prior_group` controls the positive
scale, while the standardized deviations remain Gaussian. For a continuous
response with an identity link, [crossed slopes and nested priors](hierarchy.md)
shows how to vary slopes, index their scales separately and use Student-t
deviations with the separate `stan_hierarchy` interface.
