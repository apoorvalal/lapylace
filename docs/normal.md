# Normal means and Stein shrinkage

`lapylace.ebayes.normal` estimates many latent means from independent
observations. Let $Y_i$ be a direct estimate of $\theta_i$ with known
sampling variance $v_i>0$. Pass **variances**, squaring any reported standard
errors first. A scalar `variance` is broadcast across units. All estimates
follow input order. The loss is the sum of squared errors across units.

## Normal-normal posterior

`normal_means` assumes the following two stages.

$$
\theta_i \sim N(m,A), \qquad
Y_i \mid \theta_i \sim N(\theta_i,v_i).
$$

Completing the square in the product of the prior and likelihood gives

$$
w_i = \frac{A}{A+v_i}, \qquad
E(\theta_i \mid y_i) = m+w_i(y_i-m), \qquad
\operatorname{Var}(\theta_i \mid y_i) = v_i w_i.
$$

The returned `weight` multiplies the **direct estimate**. A less precise
observation receives less weight. At $A=0$ every estimate equals the target.
The returned `posterior_variance` conditions on the fitted hyperparameters.
It omits uncertainty from learning them.

### Estimating the prior

With `center=None`, let $\bar y$ and $\bar v$ denote arithmetic averages.
Independence implies that the expected sample variance of $Y$ is
$A+\bar v$, even when the $v_i$ differ. The method of moments gives

$$
\widehat A = \max\left(0, \frac{\sum_i (y_i-\bar y)^2}{n-1}-\bar v\right),
\qquad
\widehat m = \frac{\sum_i y_i/(\widehat A+v_i)}
                     {\sum_i 1/(\widehat A+v_i)}.
$$

This requires two observations if both parameters are unknown. With a fixed
`center` $m$, replace the sample variance by $\sum_i(y_i-m)^2/n$.
Passing `prior_variance` skips the moment estimate. Specifying both parameters
gives the ordinary conjugate posterior.

```python
from lapylace import ebayes as eb

fit = eb.normal_means([3, 5], [1, 3], center=1, prior_variance=3)
print(fit.weight)              # [0.75 0.5 ]
print(fit.estimate)            # [2.5 3. ]
print(fit.posterior_variance)  # [0.75 1.5 ]
```

## James-Stein and Efron-Morris

`james_stein` requires a common $v$. For a fixed target $c$ (default zero)
set $d=n$. For `center=None` use $c=\bar y$ and $d=n-1$, because estimating
a common mean consumes one dimension. The second choice yields the
Efron-Morris rule. For $d\ge 3$, define

$$
S=\sum_i(y_i-c)^2, \qquad
\widehat\theta_i=c+\max\left(0,1-\frac{(d-2)v}{S}\right)(y_i-c).
$$

For the untruncated rule `positive_part=False`, drop the maximum. When
$S=0$ the implementation returns the common target. The $d-2$ correction
comes from estimating inverse dispersion. Under a Gaussian random-effects
model centered at the target, $S/(A+v)$ has a chi-square distribution with
$d$ degrees of freedom, so $(d-2)/S$ estimates $1/(A+v)$ without bias.
This is a different correction from plugging the sample variance into
`normal_means`. The risk comparison concerns the vector as a whole.
An individual unit can still incur larger error after shrinkage.

```python
from lapylace import ebayes as eb

y = [1, 2, 3, 4]
print(eb.james_stein(y, variance=1, center=None))  # [1.3 2.1 2.9 3.7]
```

See Koenker and Gu, [Empirical Bayes for the Reluctant Frequentist](https://arxiv.org/abs/2404.03422),
pp. 4-5.
