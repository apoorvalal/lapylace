from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    """Regression likelihood family and link."""

    name: str
    link: str

    @property
    def stan_name(self) -> str:
        return self.name.replace("-", "_")


def gaussian(link: str = "identity") -> Family:
    if link != "identity":
        raise ValueError("gaussian currently supports only the identity link")
    return Family("gaussian", link)


def bernoulli(link: str = "logit") -> Family:
    if link != "logit":
        raise ValueError("bernoulli currently supports only the logit link")
    return Family("bernoulli", link)


def poisson(link: str = "log") -> Family:
    if link != "log":
        raise ValueError("poisson currently supports only the log link")
    return Family("poisson", link)


def binomial(link: str = "logit") -> Family:
    if link != "logit":
        raise ValueError("binomial currently supports only the logit link")
    return Family("binomial", link)


def nb2(link: str = "log") -> Family:
    """Negative binomial counts with Var(Y) = mu + mu**2 / phi."""
    if link != "log":
        raise ValueError("nb2 currently supports only the log link")
    return Family("nb2", link)


def ordered_logit() -> Family:
    """Cumulative logit for consecutive integer labels 1 through C."""
    return Family("ordered_logit", "logit")
