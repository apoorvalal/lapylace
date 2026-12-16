# Area-level regression and split-sample shrinkage

`lapylace.ebayes.regression` combines a direct estimate $y_i$ with auxiliary
features $x_i$. Each row is an independent area or unit. Pass a numeric
matrix with one row per estimate, or a vector for a single feature. The
argument `variance` is the known sampling variance $v_i$, scalar or per row.
All three rules have the form

$$
\widehat\theta_i=m_i+w_i(y_i-m_i), \qquad w_i=\frac{A}{A+v_i}.
$$

The returned `target` holds $m_i$, and `weight` multiplies the observation.
The rules differ in how they estimate the regression and calibrate $A$.

## Fay-Herriot regression

`fay_herriot` uses the area-level model

$$
Y_i=\theta_i+e_i,\quad \theta_i=x_i^\top\beta+u_i,\quad
e_i\sim N(0,v_i),\quad u_i\sim N(0,A)
$$

with independent errors and random effects. By default the design $X$
includes a leading column of ones. Use `intercept=False` for a supplied
intercept or a regression through the origin. For a candidate $a$ define

$$
W_a=\operatorname{diag}((v_i+a)^{-1}), \qquad
\widehat\beta(a)=(X^\top W_a X)^{-1}X^\top W_a y,
$$

$$
Q(a)=\sum_i\frac{(y_i-x_i^\top\widehat\beta(a))^2}{v_i+a}.
$$

The implementation solves weighted least squares on scaled rows.
At the true variance the expected weighted residual sum of squares is
$n-p$, where $p$ counts all regression coefficients. Estimate $A$ by
solving $Q(a)=n-p$ on the nonnegative line with Brent's method. Use zero
when $Q(0)\le n-p$. Under common variance $v$ the solution reduces to
$\max(0,\mathrm{RSS}/(n-p)-v)$ using the ordinary least squares residuals.

Pass `prior_variance` to fix $A$ and skip calibration. The design must
have full column rank and estimating $A$ requires $n>p$.
`coefficients` returns the final GLS coefficients. The target is
$X\widehat\beta(\widehat A)$ and `posterior_variance` is $v_i w_i$.
This conditional variance omits regression and variance-component
estimation error. It does not measure the entire prediction MSE.

```python
from lapylace import ebayes as eb

fit = eb.fay_herriot([0, 3, 5, 3], [0, 1, 2, 3], variance=1)
print(fit.coefficients)  # [1.1 1.1]
print(fit.estimate)
```

## One-way sample splitting

`split_sample` implements the procedure in Section 3, equation (8) of
[Ignatiadis and Wager](https://arxiv.org/abs/1906.01611).
Let $T$ denote the training set and $H$ its calibration complement.
Fit a regression of $Y$ on $X$ using only $T$. For $i\in H$ write
$m_i=\widehat m_T(x_i)$ and $r_i=y_i-m_i$. For common variance $v$ set

$$
\widehat A_H=\max\left(0,\frac{1}{|H|}\sum_{i\in H} r_i^2-v\right).
$$

The denominator is the number of held-out rows. The regression was fit
elsewhere, so no regression degrees of freedom are subtracted. The
calibration includes errors in estimating the regression function. A poor
regression increases the weight on the direct observation.

The boolean `train` mask marks training rows. Omitting it selects a seeded
random half. `estimate` contains calibration rows in input order.
`predict` uses the frozen regression and calibrated variance to denoise
**new direct observations**. For predictions from covariates alone, use
`predict_mean` with a two-dimensional feature matrix.

```python
import numpy as np
from lapylace import ebayes as eb

x = np.arange(10.0)
y = x + np.array([1, 0, -1, 0, 1, -2, 1, -1, 2, 0])
fit = eb.split_sample(y, x, variance=1, train=x < 5)
print(fit.prior_variance)
print(fit.predict([10.5], [10], variance=1))
```

## Cross-fitting and unequal variances

`ebcf` repeats the split for every fold $H_k$, using all other folds as
training data. Each row gets its own out-of-fold regression prediction,
then a shrinkage coefficient calibrated on **its own held-out fold**.
This returns estimates in original order. `prior_variance` repeats each
fold's fitted value across its rows. A row's response can influence that
fold's calibration even though it cannot influence its regression fit.

With unequal variances, both procedures minimize the held-out risk estimate
from Section 4 of the paper. For $b_i(a)=v_i/(a+v_i)$, the criterion is

$$
\operatorname{SURE}_H(a)=
\frac{1}{|H|}\sum_{i\in H}
\left[v_i+b_i(a)^2r_i^2-2v_i b_i(a)\right].
$$

For fixed $a$ and an independent training fit, its expectation equals the
mean squared prediction error under independent unbiased direct estimates
with known variances. This identity does not require Gaussian errors.
The minimized value can be optimistic after choosing $a$ on the same data.

Each summand has derivative $2v_i^2(a+v_i-r_i^2)/(a+v_i)^3$.
The search can stop at $\max(0,\max_i(r_i^2-v_i))$.
The implementation checks the boundaries and refines local minima from a
129-point logarithmically spaced search using bounded scalar minimization.
This is a numerical approximation for unequal variances. Equal variances
give the closed-form rule above.

### Choosing a learner and folds

The default learner is least squares with an intercept. A `learner` factory
can return any fresh object implementing `fit(X, y)` and `predict(X)`.
Keep learned preprocessing and tuning inside the training fold. Use
integer fold labels for a predetermined partition, or pass a count for
seeded balanced folds. The default is two folds and seed zero.

```python
import numpy as np
from lapylace import ebayes as eb

rng = np.random.default_rng(12)
x = rng.normal(size=(120, 2))
v = np.linspace(0.25, 2, len(x))
theta = x[:, 0] ** 2 + rng.normal(size=len(x))
y = theta + rng.normal(scale=np.sqrt(v))
fit = eb.ebcf(y, x, v, folds=5, seed=17)
print(np.mean((fit.estimate - theta) ** 2))
```

The equal-variance Gaussian risk guarantee in Theorem 6 of
[Ignatiadis and Wager](https://arxiv.org/abs/1906.01611) assumes two folds
of at least five units each. Smaller folds are allowed by the API. They
can produce noisy calibration estimates. For the classical variance equation
see the [Statistics Canada review of Fay-Herriot prediction error](https://www150.statcan.gc.ca/n1/pub/12-001-x/2025001/article/00005-eng.pdf).
