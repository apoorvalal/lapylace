"""Exercise the public API against real CmdStan output in both output modes."""

import os

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import binom, nbinom, poisson

import lapylace as lp


pytestmark = pytest.mark.skipif(
    os.getenv("LAPYLACE_TEST_STAN") != "1", reason="Requires CmdStan",
)


@pytest.fixture(params=[True, False], ids=["full", "fast"])
def sample(request, tmp_path):
    def run(formula, df, **kwargs):
        return lp.stan_glm(
            formula, df, chains=2, seed=396, iter_warmup=200, iter_sampling=60,
            show_progress=False, sig_figs=15, output_dir=str(tmp_path),
            generated_quantities=request.param, **kwargs,
        )
    return run


def check_log_lik(fit, expected):
    draws = fit.stan_variables()
    inference = fit.to_arviz()
    if fit.generated_quantities:
        assert np.isfinite(draws["log_lik"]).all()
        assert np.isfinite(draws["y_rep"]).all()
        np.testing.assert_allclose(draws["log_lik"], expected, atol=1e-9)
        np.testing.assert_allclose(
            inference.log_likelihood["log_lik"].values.reshape(expected.shape),
            expected, atol=1e-9,
        )
    else:
        assert "log_lik" not in draws and "y_rep" not in draws
        assert not hasattr(inference, "log_likelihood")
        with pytest.raises(ValueError, match="generated_quantities"):
            fit.loo()


def test_city_rates(sample):
    df = pd.DataFrame({"city": list("CBADEFGHIJKL"), "n": 40,
                       "events": [2, 9, 1, 4, 12, 8, 6, 19, 4, 3, 5, 15]})
    fit = sample("events ~ 1", df, family=lp.binomial(), group="city", trials="n")
    variables = fit.stan_variables()
    assert (variables["group_sd"] > 0).all()
    effects = variables["group_sd"][:, None] * variables["z_group"]
    p = expit(variables["alpha"][:, None] + effects)
    np.testing.assert_allclose(fit.posterior_epred(df), p)
    check_log_lik(fit, binom.logpmf(df.events.to_numpy(), 40, p))

    new = pd.DataFrame({"city": ["A", "new", "C", "other", "new"]})
    with pytest.raises(ValueError, match="Unseen group"):
        fit.posterior_epred(new)
    with pytest.raises(ValueError, match="group"):
        fit.linear_predictor(new.drop(columns="city"))
    opts = dict(allow_new_groups=True, rng=np.random.default_rng(94))
    pred = fit.linear_predictor(new, **opts)
    np.testing.assert_allclose(expit(pred[:, [0, 2]]), p[:, [2, 0]])
    np.testing.assert_array_equal(pred[:, 1], pred[:, 4])
    fresh = np.random.default_rng(94).normal(size=(120, 2))
    np.testing.assert_allclose(pred[:, [1, 3]], variables["alpha"][:, None] +
                               fresh * variables["group_sd"][:, None])
    y = fit.posterior_predict(new, trials=25, **opts)
    assert y.shape == pred.shape and np.all((0 <= y) & (y <= 25))


@pytest.mark.parametrize("family", [lp.poisson(), lp.nb2()])
def test_exposure(sample, family):
    rng = np.random.default_rng(7)
    exposure = rng.uniform(0.4, 2, size=80)
    x = rng.normal(size=80)
    df = pd.DataFrame({"x": x, "time": exposure, "y": rng.poisson(exposure * np.exp(0.3*x))})
    args = {"exposure": "time"} if family.name == "poisson" else {"offset": np.log(exposure)}
    fit = sample("y ~ x", df, family=family, **args)
    if family.name == "poisson":
        with pytest.raises(ValueError, match="exposure"):
            fit.posterior_epred(df.drop(columns="time"))
        mu = fit.posterior_epred(df)
        expected = poisson.logpmf(df.y.to_numpy(), mu)
    else:
        with pytest.raises(ValueError, match="offset"):
            fit.posterior_predict(df)
        mu = fit.posterior_epred(df, **args)
        phi = fit.stan_variables()["phi"][:, None]
        assert np.all(phi > 0)
        expected = nbinom.logpmf(df.y.to_numpy(), phi, phi / (phi + mu))
    base = np.exp(fit.alpha_draws()[:, None] + fit.beta_draws() * x)
    np.testing.assert_allclose(mu, exposure * base)
    np.testing.assert_allclose(fit.posterior_epred(df, exposure=2 * exposure), 2 * mu)
    np.testing.assert_allclose(fit.posterior_epred(df, offset=np.log(2 * exposure)), 2 * mu)
    counts = fit.posterior_predict(df, exposure="time", rng=rng)
    assert counts.shape == mu.shape and (counts >= 0).all()
    if family.name == "nb2":
        expected_counts = np.random.default_rng(31).negative_binomial(phi, phi / (phi + mu))
        actual = fit.posterior_predict(df, **args, rng=np.random.default_rng(31))
        np.testing.assert_array_equal(actual, expected_counts)
    with pytest.raises(ValueError, match="complete rows"):
        fit.linear_predictor(df.assign(x=df.x.where(df.index != 0)), exposure="time")
    check_log_lik(fit, expected)


def test_ordered_logit(sample):
    rng = np.random.default_rng(6)
    x = rng.normal(size=100)
    y = 1 + np.digitize(x + rng.logistic(size=len(x)), [-1, 0, 1])
    df = pd.DataFrame({"x": x, "y": y})
    fit = sample("y ~ x", df, family=lp.ordered_logit())
    cuts = fit.stan_variables()["cutpoints"]
    assert cuts.shape == (120, 3) and (np.diff(cuts) > 0).all()
    assert np.all(fit.alpha_draws() == 0)
    p = fit.posterior_epred(df)
    assert p.shape == (120, 100, 4)
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=2), 1)
    np.testing.assert_allclose(p.cumsum(axis=2)[:, :, :-1],
                               expit(cuts[:, None, :] - (fit.beta_draws()*x)[:, :, None]))
    labels = fit.posterior_predict(df, rng=rng)
    assert labels.shape == (120, 100) and np.all((labels >= 1) & (labels <= 4))
    check_log_lik(fit, np.log(p[:, np.arange(len(y)), y - 1]))
    if fit.generated_quantities:
        assert np.isin(fit.stan_variables()["y_rep"], [1, 2, 3, 4]).all()


@pytest.mark.parametrize("family", [
    lp.gaussian(), lp.bernoulli(), lp.poisson(), lp.nb2(), lp.ordered_logit(),
])
def test_grouped_predictor_with_covariates(family, tmp_path):
    rng = np.random.default_rng(33)
    x = rng.normal(size=80)
    y = rng.integers(2, size=80) + int(family.name == "ordered_logit")
    df = pd.DataFrame({"x": x, "y": y, "group": np.arange(80) % 8,
                       "duration": rng.uniform(0.5, 1.5, size=80)})
    count = family.name in {"poisson", "nb2"}
    fit = lp.stan_glm(
        "y ~ x", df, family=family, group="group", exposure="duration" if count else None,
        chains=1, seed=94, iter_warmup=200, iter_sampling=60, show_progress=False,
        output_dir=str(tmp_path), sig_figs=15,
    )
    draws = fit.stan_variables()
    eta = fit.alpha_draws()[:, None] + fit.beta_draws() * x
    eta += draws["group_sd"][:, None] * draws["z_group"][:, df.group]
    if count:
        eta += np.log(df.duration.to_numpy())
    np.testing.assert_allclose(fit.linear_predictor(df), eta)
    assert np.isfinite(draws["log_lik"]).all()
    assert np.isfinite(fit.posterior_epred(df)).all()
    assert fit.posterior_predict(df, rng=rng).shape == (60, len(df))
