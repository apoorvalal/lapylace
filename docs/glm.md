# Bayesian generalized linear models

`lapylace.glm.stan_glm` uses Formulaic to construct the design and
`lapylace.stan` to generate a Stan model. The following example uses a
Gaussian response and requires a working CmdStan installation.

```python
import numpy as np
import pandas as pd
import lapylace as lp

rng = np.random.default_rng(7)
x = rng.normal(size=100)
df = pd.DataFrame({"x": x, "y": 1 + 2*x + rng.normal(size=100)})
fit = lp.stan_glm("y ~ x", df, chains=2, seed=12, show_progress=False)
print(fit.summary(["alpha", "beta", "sigma"]))
print(fit.posterior_epred(df.head()).mean(axis=0))
```

## Design and likelihoods

With design row $x_i$, set $\eta_i=\alpha+x_i^\top\beta$.
Formulaic's intercept is represented by $\alpha$ exactly once.
For `y ~ 0 + x` or `y ~ x - 1`, $\alpha$ is fixed at zero.
The responses are conditionally independent given the parameters.
`lapylace.families` supplies four likelihoods. The following expressions
include normalizing constants for the pointwise log likelihoods.

### Gaussian with identity link

For a real response, $Y_i\sim N(\eta_i,\sigma^2)$ with $\sigma>0$.

$$
\ell_i=-\tfrac12\log(2\pi)-\log\sigma-\frac{(y_i-\eta_i)^2}{2\sigma^2}.
$$

The identity-link Gaussian likelihood can be evaluated using a small QR
factor. For $D=[1,X,y]=QR$ and $c=(\alpha,\beta^\top,-1)^\top$,
orthogonality gives $\sum_i(y_i-\eta_i)^2=\lVert Rc\rVert^2$.
When $n\ge 8(K+2)$ and $K\le128$, Stan factors $D$ once per chain and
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

An exposure variable in the formula estimates a coefficient. Fixed offsets
are unsupported.

## Priors and posterior

`lapylace.priors` provides independent priors. The defaults are
$\alpha\sim N(0,5^2)$, $\beta_j\sim N(0,2.5^2)$, and for the Gaussian
model $\sigma\sim N(0,2.5^2)$ restricted to positive values.
`prior` is shared by all slopes, `prior_intercept` applies only to a free
intercept, and `prior_aux` applies to $\sigma$. Predictors are in the units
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
prediction matrices have draws along rows and observations along columns.
For a new design $X_*$, `linear_predictor` computes
$\eta_*^{(s)}=\alpha^{(s)}+X_*\beta^{(s)}$.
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
comparing models. The leave-out unit is a row, hence a whole group for
grouped counts. With `generated_quantities=False` the two training arrays
are absent and `loo` is unavailable. Prediction on supplied data still works.
