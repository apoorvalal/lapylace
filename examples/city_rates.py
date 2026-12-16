"""Estimate city event probabilities. Run with uv run python examples/city_rates.py."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, expit

import lapylace as lp


def beta_binomial(y, n):
    """Estimate the two beta shapes by marginal maximum likelihood for this example."""
    def loss(log_shapes):
        a, b = np.exp(log_shapes)
        # The binomial coefficients are constant in a and b.
        return -np.sum(betaln(a + y, b + n - y) - betaln(a, b))

    result = minimize(loss, np.log([2, 30]), method="Nelder-Mead")
    if not result.success:
        raise RuntimeError(result.message)
    return np.exp(result.x)


def synthetic_cities():
    rng = np.random.default_rng(2026)
    n = np.geomspace(25, 2500, 30).astype(int)
    # Synthetic event counts with unequal denominators and heterogeneous rates.
    p = expit(rng.normal(-3, 0.75, len(n)))
    y = rng.binomial(n, p)
    return pd.DataFrame({"city": [f"C{i:02}" for i in range(len(n))],
                         "population": n, "events": y})


def fit_cities(cities):
    return lp.stan_glm(
        "events ~ 1", cities, family=lp.binomial(), trials="population",
        group="city", prior_intercept=lp.normal(-3, 1.5), prior_group=lp.normal(0, 1),
        seed=19, chains=4, iter_warmup=750, iter_sampling=1000,
        adapt_delta=0.95, show_progress=False,
    )


def main():
    print("Estimate event probabilities for cities with different populations")
    rng = np.random.default_rng(91)
    cities = synthetic_cities()
    y = cities.events.to_numpy()
    n = cities.population.to_numpy()
    a, b = beta_binomial(y, n)
    cities["unpooled"] = y / n
    cities["beta_EB"] = (a + y) / (a + b + n)
    fit = fit_cities(cities)
    rates = fit.posterior_epred(cities)
    cities["full_Bayes"] = rates.mean(axis=0)
    cities["q05"], cities["q95"] = np.quantile(rates, [0.05, 0.95], axis=0)
    print(f"Estimated beta shapes a={a:.3f}, b={b:.3f}")
    print(cities.round(4).to_string(index=False))
    print(fit.summary(["alpha", "group_sd"]))
    print("Divergences by chain", fit.result.divergences)

    # One future city observed twice. Its latent rate is shared in this call.
    future = pd.DataFrame({"city": ["C00", "future", "future"]})
    rates = fit.posterior_epred(future, allow_new_groups=True, rng=rng)
    np.testing.assert_array_equal(rates[:, 1], rates[:, 2])
    print("Mean rates for C00 and a new city", rates[:, :2].mean(axis=0))
    counts = fit.posterior_predict(future, trials=[25, 50, 100],
                                   allow_new_groups=True, rng=rng)
    print("Mean future event counts", counts.mean(axis=0))

    # Remove every row of one city before fitting either population parameter.
    print("Predict an event count for a held-out city")
    held = cities.city == "C15"
    training = cities.loc[~held, ["events", "population", "city"]]
    test = cities.loc[held, ["city", "population"]]
    refit = fit_cities(training)
    assert "C15" not in refit.group_levels
    simulated = refit.posterior_predict(
        test, trials=test.population.to_numpy(), allow_new_groups=True,
        rng=np.random.default_rng(92),
    )
    print("Held-out fit divergences by chain", refit.result.divergences)
    print("C15 predicted count, central 90% interval", np.quantile(simulated, [0.05, 0.95]))
    print("C15 observed count", cities.loc[held, "events"].item())


if __name__ == "__main__":
    main()
