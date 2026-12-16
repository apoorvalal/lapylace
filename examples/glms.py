"""Estimate means, probabilities and counts. Run with uv run python examples/glms.py."""

import numpy as np
import pandas as pd
from scipy.special import expit

import lapylace as lp


def synthetic_data():
    """One row per service team. Load is measured in standard deviations."""
    rng = np.random.default_rng(47)
    load = rng.normal(size=180)
    requests = rng.integers(20, 80, size=len(load))
    days = rng.uniform(1, 6, size=len(load))
    p = expit(0.8 - 0.7 * load)
    mean = days * np.exp(-0.3 + 0.45 * load)
    return pd.DataFrame({
        "load": load,
        "minutes": rng.normal(12 + 2 * load, 2),
        "on_time": rng.binomial(1, p),
        "requests": requests,
        "met": rng.binomial(requests, p),
        "days": days,
        "failures": rng.negative_binomial(2, 2 / (2 + mean)),
        "rating": 1 + np.digitize(-load + rng.logistic(size=len(load)), [-1, 0, 1]),
    })


def diagnostics(fit, parameters):
    print(fit.summary(parameters))
    print("Divergences by chain", fit.result.divergences)
    assert np.isfinite(fit.result.stan_variable("log_lik")).all()


def main():
    df = synthetic_data()
    new = pd.DataFrame({"load": [0.0, 1.0]})
    rng = np.random.default_rng(83)
    sample = dict(chains=4, iter_warmup=500, iter_sampling=750, seed=12,
                  show_progress=False, adapt_delta=0.9)

    print("\nGaussian | Estimate mean response time and a future response time")
    timing = lp.stan_glm("minutes ~ load", df, prior_intercept=lp.normal(12, 5), **sample)
    diagnostics(timing, ["alpha", "beta", "sigma"])
    print("Slope order", timing.columns)
    for label, draws in [
        ("mean", timing.posterior_epred(new)),
        ("future", timing.posterior_predict(new, rng=rng)),
    ]:
        print(label, "5th, 50th and 95th percentiles by load")
        print(np.quantile(draws, [0.05, 0.5, 0.95], axis=0).T.round(2))

    print("\nBernoulli | Estimate the change in on-time probability")
    single = lp.stan_glm("on_time ~ load", df, family=lp.bernoulli(), **sample)
    diagnostics(single, ["alpha", "beta"])
    p = single.posterior_epred(new)
    print("Change at +1 SD", np.quantile(p[:, 1] - p[:, 0], [0.05, 0.5, 0.95]))

    print("\nGrouped binomial | Estimate on-time counts in a batch of 40")
    batch = lp.stan_glm("met ~ load", df, family=lp.binomial(), trials="requests", **sample)
    diagnostics(batch, ["alpha", "beta"])
    print("Expected counts", 40 * batch.posterior_epred(new).mean(axis=0))
    print("Future counts, central 90% interval")
    print(np.quantile(batch.posterior_predict(new, trials=40, rng=rng), [0.05, 0.95], axis=0).T)

    print("\nPoisson and NB2 | Estimate failure rates and the chance of a zero count")
    periods = pd.DataFrame({"load": [0.0, 0.0], "days": [1.0, 2.0]})
    print("Observed fraction of teams with no failures", (df.failures == 0).mean())
    for family in [lp.poisson(), lp.nb2()]:
        print(family.name)
        fit = lp.stan_glm("failures ~ load", df, family=family, exposure="days", **sample)
        diagnostics(fit, ["alpha", "beta", "phi"] if family.name == "nb2" else ["alpha", "beta"])
        expected = fit.posterior_epred(periods)
        np.testing.assert_allclose(expected[:, 1], 2 * expected[:, 0])
        print("Expected failures in one and two days", expected.mean(axis=0))
        replicated = fit.result.stan_variable("y_rep")
        print("Replicated fraction with no failures, central 90% interval",
              np.quantile((replicated == 0).mean(axis=1), [0.05, 0.95]))
        print(fit.loo())

    print("\nOrdered logit | Estimate probabilities of ratings 1 through 4")
    ratings = lp.stan_glm("rating ~ load", df, family=lp.ordered_logit(), **sample)
    diagnostics(ratings, ["beta", "cutpoints"])
    probabilities = ratings.posterior_epred(new)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1)
    print("Rating probabilities by load", probabilities.mean(axis=0).round(3))
    print("Five draws of future labels", ratings.posterior_predict(new, rng=rng)[:5])


if __name__ == "__main__":
    main()
