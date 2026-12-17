# Estimate crossed school and tutor slopes

Run `uv run python examples/crossed_slopes.py` from the repository root
with CmdStan installed. The example simulates 720 observations from 36
schools and 18 tutors. Tutors work across schools, so a tutor does not
belong to just one school. In contrast, each school belongs to one
district and each district to one region.

Use `stan_hierarchy` for a continuous outcome with additive scalar effects.
For a single varying intercept with a count, binary or ordered outcome,
see [partial pooling](fit.md) and the [GLM guide](glm.md).

## Which coefficients vary?

Let $j(i)$ and $k(i)$ identify the school and tutor for observation $i$.
Holding the other variables fixed, $b_j$ is the expected change in $y$
for a one-unit increase in $x$ at school $j$. The analogous slope on
$z$ is $g_k$ for tutor $k$. The slope on $w$ is common to all rows.

$$
y_i \mid \eta_i,s \sim N(\eta_i,s^2),\qquad
\eta_i = \alpha + w_i\beta + x_i b_{j(i)} + z_i g_{k(i)} .
$$

Schools borrow information about the **mean** slope through district
$d(j)$ and region $r(d)$. A different key, band $\ell(j)$, controls the
**spread** of school slopes around that mean. Two schools in the same
district can have different prior standard deviations.

$$
\begin{aligned}
a_r &\sim N(0,1), &
\mu_d \mid a &\sim N(a_{r(d)},0.4^2),\\
\sigma_\ell &\sim \mathrm{HalfNormal}(0.6), &
b_j\mid \mu,\sigma &\sim N(\mu_{d(j)},\sigma_{\ell(j)}^2),\\
\tau &\sim \mathrm{HalfNormal}(0.5), &
g_k\mid\tau &\sim \tau\,t_5 .
\end{aligned}
$$

Here $N(m,v)$ uses variance $v$. In Python, `Normal` takes **SD**.
`HalfNormal(c)` is the distribution of $|N(0,c^2)|$ and `StudentT`
uses a scale, so the conditional variance of $g_k$ is $5\tau^2/3$.
The sampler uses independent standardized innovations, for example
$b_j=\mu_{d(j)}+\sigma_{\ell(j)}u_j$ with $u_j\sim N(0,1)$.
Sharing parents induces dependence across coefficients.

## Specify the graph

```python
import numpy as np
import pandas as pd
import lapylace as lp
from examples.crossed_slopes import simulate

data, tables = simulate()
nodes = {
    "b": lp.Effect(by="school", term="0 + x", dist=lp.Normal(
        mean=lp.Ref("mu", via="district"), sd=lp.Ref("sigma", via="band"))),
    "g": lp.Effect(by="tutor", term="0 + z", dist=lp.StudentT(
        df=5, loc=0, scale=lp.Ref("tau"))),
    "mu": lp.Node(by="district", dist=lp.Normal(lp.Ref("region_mean", via="region"), 0.4)),
    "region_mean": lp.Node(by="region", dist=lp.Normal(0, 1)),
    "sigma": lp.Node(by="band", dist=lp.HalfNormal(0.6)),
    "tau": lp.Node(dist=lp.HalfNormal(0.5)),
}
fit = lp.stan_hierarchy(
    "y ~ w", data, nodes=nodes, tables=tables, chains=4, seed=45,
    iter_warmup=750, iter_sampling=750, adapt_delta=0.95, inits=0, step_size=0.02,
)
print(fit.summary(["beta", "sigma", "coef_sigma", "coef_tau"]))
print(fit.result.divergences)
print(pd.Series(fit.node_draws("b").mean(axis=0), index=fit.levels["b"]))
```

- Formulaic builds the common design from `y ~ w` and a separate
  one-column design for each `Effect`. Use `1` for a varying intercept,
  `0 + x` for a varying slope, and `y ~ 0` for no common terms. Writing
  `x` alone also creates an intercept, so it generally yields two columns.
- Each `Effect` enters the predictor. A `Node` enters through another
  node's or effect's distribution. Omit `by` for one global value.
  `Ref("tau")` broadcasts that value. With matching grouping columns,
  a reference without `via` instead uses the same key.
- For `Ref("mu", via="district")`, look up the observation's `school`
  in `tables["school"]` and read its `district`. The same row supplies
  `band`. Then `tables["district"]` maps `district` to `region`.
  Tables must contain their own unique, nonmissing key column.
  Row order does not matter. Terminal levels such as tutor and region are
  inferred from requested labels unless you supply a table to check them.
  Unused rows do not create latent coefficients.
- Declaration order is immaterial. Prior nodes may refer to further
  nodes at any depth in an acyclic graph. Scales must be positive
  constants or references to `HalfNormal` nodes. Student-t degrees of
  freedom are fixed and greater than one.

The common intercept has prior $N(0,5^2)$, each common slope has prior
$N(0,2.5^2)$ and residual SD $s$ has a half-normal prior with scale 2.5.
These defaults are fixed. Scale predictors and outcomes accordingly.
Stan's `sigma` is residual SD, distinct from `coef_sigma`, the two band
SDs in this example. Match columns to `fit.levels` rather than assuming
sorted labels. Inspect divergences, effective sample sizes and R-hat
before interpreting estimates. In the seeded example the posterior mean
of the common slope was about 0.28 (simulated 0.30) and residual SD about
0.61 (simulated 0.60).

## Predict new schools in a shared district

```python
seen = fit.posterior_epred(data.iloc[:3])
future = pd.DataFrame(dict(school=[36, 36, 37], tutor=[0, 18, 18],
                           x=1.0, z=0.0, w=0.0))
new_tables = {
    "school": pd.DataFrame(dict(school=[36, 37], district=[9, 9], band=[0, 1])),
    "district": pd.DataFrame(dict(district=[9], region=[1])),
}
opts = dict(tables=new_tables, allow_new_groups=True, rng=np.random.default_rng(66))
means = fit.posterior_epred(future, **opts)
np.testing.assert_array_equal(means[:, 0], means[:, 1])
rep = fit.posterior_predict(future.assign(z=1.0), **opts)
print(np.quantile(rep, [0.05, 0.95], axis=0).T)
```

An additional observation at a fitted school reuses its posterior slope.
Unseen groups raise by default. With opt-in, each posterior draw uses the
fitted region 1 to simulate one new district 9 mean. Both new schools
share this mean but get separate innovations and use different fitted
band SDs. The first two rows reuse school 36 even with different tutors.
Setting $z=0$ isolates this equality. With $z=1$, rows two and three also
share the new tutor 18 effect. Put related predictions in **one call**:
separate calls resample unseen keys. Supply mappings for new keys at every
level with a foreign key. You cannot reassign fitted keys to other parents.

`posterior_epred` returns draws by rows of conditional means.
`posterior_predict` also adds independent residual noise. By default Stan
saves `y_rep` and pointwise `log_lik` equal to
$\log N(y_i\mid\eta_i,s^2)$ conditional on all fitted coefficients.
`fit.to_arviz()` exposes the latter for row-wise `fit.loo()`. To assess a
new school or district, hold out the whole unit before fitting. Setting
`generated_quantities=False` skips both arrays and disables LOO, while
Python predictions remain available.

## Limits

Only Gaussian identity responses are supported here. There are no
correlated vector blocks, learned covariance matrices, or arbitrary
distribution callbacks. Multiple scalar effects may share a key, but
their innovations are independent. Avoid duplicating a common slope with
an unconstrained global mean of the same varying slope: the likelihood
then identifies only their sum. New group labels are distinct from new
categorical levels in a Formulaic design, which are unsupported.
