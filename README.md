# lapylace

`lapylace` is a small, formula-first Bayesian regression library for
Python. It is named after Pierre-Simon Laplace and is meant to cover the
day-to-day surface that `rstanarm::stan_glm()` and simple `brms` formulas
cover in R, while keeping CmdStanPy as the inference backend.

```python
import lapylace as lp

fit = lp.stan_glm(
    "switch ~ dist100 + arsenic",
    data=wells,
    family=lp.bernoulli("logit"),
    prior=lp.normal(0, 2.5),
    chains=4,
    iter_sampling=1000,
)

fit.summary()
fit.posterior_predict(wells.head())
fit.loo()
```

The first release is deliberately conservative:

- Gaussian regression with identity link.
- Bernoulli regression with logit link.
- Poisson regression with log link.
- Grouped binomial regression with logit link.
- Formula parsing through Patsy.
- Generated Stan code and CmdStanPy sampling.
- ArviZ conversion and PSIS-LOO helpers.

The package is intended to support the examples in *Applied Bayesian
Computing in Python* without forcing each page to write bespoke Stan code.
