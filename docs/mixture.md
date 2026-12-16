# Marginal and prior modeling

`lapylace.ebayes.mixture` implements two approaches to denoising independent
Gaussian observations. Write $\phi_v$ for a zero-mean normal density of
**variance** $v$. Given a mixing distribution $G$ for the latent mean,
the marginal density is

$$
f_v(z)=\int \phi_v(z-t)\,dG(t).
$$

An analyst who wants a smooth rule for a common measurement precision can
fit the marginal directly. To reuse an estimated prior across different
measurement precisions, fit the mixing distribution.

## f-modeling with Tweedie's formula

Differentiating the Gaussian kernel under the integral gives
$v f_v'(z)=\int (t-z)\phi_v(z-t)\,dG(t)$. Divide by the marginal to obtain

$$
E(\theta\mid Y=z)=z+v\frac{d}{dz}\log f_v(z).
$$

`f_model` requires a common sampling variance. It uses a Gaussian kernel
density estimate of the observed data with bandwidth $h$ in observation
units. The analytic score avoids a numerical derivative.

$$
K_j(z)=\exp\left(-\frac{(y_j-z)^2}{2h^2}\right), \qquad
\widehat f(z)=\frac{\sum_j K_j(z)}{n h\sqrt{2\pi}},
$$

$$
\widehat s(z)=\frac{\sum_j K_j(z)(y_j-z)}{h^2\sum_j K_j(z)},
\qquad \widehat\theta(z)=z+v\widehat s(z).
$$

The returned `log_density`, `score`, and `estimate` are evaluated at the input
observations, including each observation's own kernel, or at a separate
`at` vector. The default $h=1.06\,s_y n^{-1/5}$ uses the sample standard
deviation, falling back to $\sqrt v$ for a constant or singleton sample.
This bandwidth is a density heuristic. Scores in sparse tails can be
sensitive to $h$, and the fitted rule can be nonmonotone. Compare several
bandwidths when tail decisions matter. Pairwise distances take $O(nm)$
work for $m$ evaluation points and are processed in blocks.

```python
from lapylace import ebayes as eb

fit = eb.f_model([-1, 1], variance=0.25, bandwidth=1, at=[0, 1])
print(fit.score)     # [ 0.         -0.23840584]
print(fit.estimate)  # [0.         0.94039854]
```

## g-modeling with a Kiefer-Wolfowitz grid likelihood

`g_model` permits different known sampling variances $v_i$ and assumes
a shared prior across units. It approximates $G$ by point masses on
$t_1,\ldots,t_J$. By default these are 101 evenly spaced points from
the smallest to largest observation. `grid` supplies alternative support
and overrides `grid_size`. Duplicate atoms are combined before fitting.

$$
L_{ij}=\phi_{v_i}(y_i-t_j), \qquad
\widehat p = \arg\max_{p_j\ge0,\ \sum_j p_j=1}
\frac{1}{n}\sum_i\log (Lp)_i.
$$

This is the nonparametric maximum likelihood problem restricted to a grid.
The implementation scales each row by its largest likelihood, which shifts
the objective by a constant. It first minimizes the negative average log
likelihood plus the total mass over nonnegative weights using L-BFGS-B.
Writing the weights as $s p$, the scale-dependent part is $s-\log s$,
minimized at $s=1$. If needed, a constrained optimizer refines the active
weights and admits the most promising unused atom.

### Checking the fit

For normalized weights define

$$
g_j=\frac1n\sum_i \frac{L_{ij}}{(Lp)_i}, \qquad
\mathrm{gap}=\max(0,\max_j g_j-1).
$$

Concavity bounds the possible improvement in average log likelihood by this
gap because $\sum_j p_j g_j=1$. The solver raises an error if it cannot
meet `tol` (default $10^{-6}$) within the iteration budget. The bound
applies to the chosen grid. It says nothing about discretization error.
Refit with a finer grid and compare posterior means. The likelihood matrix
requires $O(nJ)$ memory. `log_likelihood` is the total on the original scale.

### Posterior moments

$$
r_{ij}=\frac{\widehat p_j L_{ij}}{\sum_k \widehat p_k L_{ik}},
\qquad
\widehat\theta_i=\sum_j r_{ij}t_j,
\qquad
\widehat V_i=\sum_j r_{ij}(t_j-\widehat\theta_i)^2.
$$

These are `estimate` and `posterior_variance` conditional on the estimated
prior. For a fixed sampling variance the derivative of the posterior mean
is the posterior variance divided by the sampling variance, so this rule
is nondecreasing. `predict` reuses the fitted weights. Supply the new
measurement variances explicitly when they differ from one.

```python
from lapylace import ebayes as eb

fit = eb.g_model([-2, -1, 1, 2], [1, 2, 2, 1], grid=[-1, 1])
print(fit.weights)             # [0.5 0.5]
print(fit.predict([2], 2))    # [0.76159416]
```

See Koenker and Gu, [Empirical Bayes for the Reluctant Frequentist](https://arxiv.org/abs/2404.03422),
Proposition 2 and Figure 3, and Efron,
[Two Modeling Strategies for Empirical Bayes Estimation](https://arxiv.org/abs/1409.2677).
The Gaussian kernel and numerical solver are implementation choices.
