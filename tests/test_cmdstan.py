"""Opt-in tests for the actual compiler, sampler, and generated quantities."""

import os

import numpy as np
import pandas as pd
import pytest

import lapylace as lp


pytestmark = pytest.mark.skipif(
    os.environ.get("LAPYLACE_TEST_STAN") != "1",
    reason="Set LAPYLACE_TEST_STAN=1 to compile and run CmdStan",
)


@pytest.mark.parametrize("rows", [10, 200])
def test_gaussian_density_and_gradient(rows):
    # Exercise both normal_id_glm and QR, including a rank-deficient design.
    rng = np.random.default_rng(42)
    x = rng.normal(size=(rows, 3))
    x[:, 2] = x[:, 0]
    y = rng.normal(size=rows)
    df = pd.DataFrame(x, columns=list("abc")).assign(y=y)
    model = lp.stan_glm("y ~ a + b + c", df)
    alpha, beta, sigma = 0.3, np.array([0.2, -0.1, 0.4]), 1.2
    actual = model.log_prob(
        params=dict(alpha=alpha, beta=beta, sigma=sigma),
        data=dict(N=rows, K=3, X=x, y=y),
        jacobian=False,
        sig_figs=17,
    )
    residual = y - alpha - x @ beta
    ss = residual @ residual / sigma**2
    prior = (alpha / 5)**2 + (beta @ beta + sigma**2) / 2.5**2
    log_density = -rows * np.log(sigma) - (ss + prior) / 2
    # CmdStan differentiates on the log-sigma scale.
    expected = np.r_[
        log_density,
        residual.sum() / sigma**2 - alpha / 25,
        x.T @ residual / sigma**2 - beta / 2.5**2,
        ss - rows - (sigma / 2.5)**2,
    ]
    np.testing.assert_allclose(actual.iloc[0], expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("family", [lp.gaussian(), lp.bernoulli(), lp.poisson(), lp.binomial()])
@pytest.mark.parametrize("full", [True, False])
def test_sampling_and_predictions(family, full, tmp_path):
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"x": rng.normal(size=100), "y": rng.integers(2, size=100)})
    fit = lp.stan_glm(
        "y ~ x", df, family=family, trials=np.full(len(df), 3),
        generated_quantities=full, chains=2, seed=47, iter_warmup=150,
        iter_sampling=50, output_dir=str(tmp_path), show_progress=False,
    )
    variables = fit.stan_variables()
    assert ("log_lik" in variables) == full
    assert ("y_rep" in variables) == full
    assert "eta" not in variables
    assert fit.posterior_predict(df.head(), trials=3, rng=rng).shape == (100, 5)
    assert hasattr(fit.to_arviz(), "log_likelihood") == full
    if full:
        assert variables["y_rep"].shape == (100, len(df))
        eta = fit.linear_predictor(df)
        y = df.y.to_numpy()
        if family.name == "gaussian":
            sigma = variables["sigma"][:, None]
            expected = -0.5 * ((y - eta) / sigma)**2 - np.log(sigma * np.sqrt(2 * np.pi))
        elif family.name == "poisson":
            expected = y * eta - np.exp(eta)  # y is zero or one
        else:
            n = 3 if family.name == "binomial" else 1
            expected = y * (eta + np.log(n)) - n * np.logaddexp(0, eta)
        # CmdStan's default CSV output rounds parameters to six significant figures.
        np.testing.assert_allclose(variables["log_lik"], expected, atol=5e-5, rtol=5e-5)
    else:
        with pytest.raises(ValueError, match="generated_quantities=True"):
            fit.loo()


def test_no_intercept(tmp_path):
    x = np.linspace(-1, 1, 60)
    df = pd.DataFrame({"x": x, "y": x + np.sin(7 * x)})
    fit = lp.stan_glm("y ~ 0 + x", df, chains=1, seed=42, iter_warmup=150,
                      iter_sampling=50, output_dir=str(tmp_path), show_progress=False)
    np.testing.assert_array_equal(fit.alpha_draws(), np.zeros(50))
    np.testing.assert_allclose(fit.linear_predictor(df), fit.beta_draws() * x)
