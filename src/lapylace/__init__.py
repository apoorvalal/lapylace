"""Formula-first Bayesian regression and empirical Bayes shrinkage."""

from importlib import import_module

from .families import Family, bernoulli, binomial, gaussian, nb2, ordered_logit, poisson
from .fit import BayesGLMFit
from .glm import stan_glm
from .priors import Prior, cauchy, exponential, normal, student_t

def __getattr__(name):
    if name == "ebayes":
        return import_module(".ebayes", __name__)
    raise AttributeError(name)


__all__ = [
    "ebayes",
    "BayesGLMFit",
    "Family",
    "Prior",
    "bernoulli",
    "binomial",
    "cauchy",
    "exponential",
    "gaussian",
    "nb2",
    "normal",
    "ordered_logit",
    "poisson",
    "stan_glm",
    "student_t",
]
