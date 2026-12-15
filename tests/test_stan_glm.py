import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import lapylace as lp
import lapylace.glm as glm_module
from lapylace.stan import model_code


def test_gaussian_model_code_contains_log_likelihood():
    code = model_code(lp.gaussian())
    assert "normal_id_glm" in code
    assert "log_lik" in code


def test_bernoulli_model_code_contains_logit_glm():
    code = model_code(lp.bernoulli())
    assert "bernoulli_logit_glm" in code
    assert "bernoulli_logit_lpmf" in code


def test_compile_false_returns_cmdstan_model_without_sampling():
    data = pd.DataFrame({"y": np.arange(5.0), "x": np.arange(5.0)})
    model = lp.stan_glm("y ~ x", data, compile=False)
    assert model.stan_file.endswith(".stan")


def test_formulaic_intercept_column_is_not_sent_to_stan(monkeypatch):
    captured = {}

    class FakeResult:
        def stan_variable(self, name):
            return {
                "alpha": np.array([10.0, 20.0]),
                "beta": np.array([[2.0], [3.0]]),
            }[name]

    class FakeModel:
        def __init__(self, stan_file, compile=True):
            self.stan_file = stan_file
            self.compile = compile

        def sample(self, data, **kwargs):
            captured["data"] = data
            captured["kwargs"] = kwargs
            return FakeResult()

    monkeypatch.setattr(glm_module, "CmdStanModel", FakeModel)

    data = pd.DataFrame({"y": np.arange(5.0), "x": np.arange(5.0)})
    fit = lp.stan_glm("y ~ x", data, compile=False, chains=1)

    assert fit.columns == ["x"]
    assert captured["data"]["K"] == 1
    assert captured["data"]["X"].shape == (5, 1)
    np.testing.assert_allclose(
        fit.linear_predictor(pd.DataFrame({"x": [5.0, 6.0]})),
        np.array([[20.0, 22.0], [35.0, 38.0]]),
    )


@pytest.mark.parametrize("formula,plain", [
    ("y ~ x + z", True),
    ("y ~ z + x - 1", True),
    ("y ~ center(x) + z", False),
    ("y ~ x * C(group)", False),
    ("y ~ 1", False),
])
def test_predictors_match_fitted_formulaic_spec(formula, plain):
    train = pd.DataFrame(dict(y=[1, 2, 3], x=[1, 3, 5], z=[2, 3, 4], group=["a", "b", "c"]))
    rhs = model_matrix(formula, train).rhs
    columns = list(rhs.columns.drop("Intercept", errors="ignore"))
    fit = lp.BayesGLMFit(formula, lp.gaussian(), None, rhs.model_spec, "y", columns)
    assert fit._plain_numeric is plain
    new = pd.DataFrame(dict(z=[2, 4], group=["c", "a"], x=[9.0, 3.0]))
    for frame in (new, new.assign(x=[np.nan, 3.0])):
        expected = rhs.model_spec.get_model_matrix(frame).drop(columns="Intercept", errors="ignore")
        np.testing.assert_allclose(fit._predictors(frame), expected.to_numpy())


@pytest.mark.parametrize("family", [lp.bernoulli(), lp.binomial(), lp.poisson()])
def test_inverse_links_preserve_draws(family):
    class Result:
        def stan_variable(self, name):
            return {"alpha": np.array([0.0]), "beta": np.array([[1.0]])}[name]

    data = pd.DataFrame({"x": [-100.0, -1.2, 0.0, 1.2, 100.0]})
    spec = model_matrix("~ x", data).model_spec
    fit = lp.BayesGLMFit("y ~ x", family, Result(), spec, "y", ["x"])
    eta = data.x.to_numpy()[None, :]
    expected = np.exp(eta) if family.name == "poisson" else 1 / (1 + np.exp(-eta))
    np.testing.assert_allclose(fit.posterior_epred(data), expected, rtol=1e-13)
    np.testing.assert_allclose(fit.linear_predictor(data), eta)


def test_compiled_model_reused_and_rebuilt_after_removal(monkeypatch, tmp_path):
    calls = []

    class Model:
        def __init__(self, stan_file):
            calls.append(stan_file)
            self.exe_file = tmp_path / "model"
            self.exe_file.touch()

    monkeypatch.setattr(glm_module, "CmdStanModel", Model)
    df = pd.DataFrame({"x": [1, 2], "y": [0, 1]})
    first = lp.stan_glm("y ~ x", df, cache_dir=tmp_path)
    second = lp.stan_glm("y ~ x", df, cache_dir=tmp_path)
    assert first is not second
    assert len(calls) == 1
    first.exe_file.unlink()
    lp.stan_glm("y ~ x", df, cache_dir=tmp_path)
    assert len(calls) == 2


def test_trials_align_after_formulaic_drops_a_row(monkeypatch, tmp_path):
    class Model:
        def sample(self, data, **kwargs):
            return data

    monkeypatch.setattr(glm_module, "_model", lambda *args: Model())
    df = pd.DataFrame(dict(x=[1, np.nan, 3], y=[1, 2, 3], n=[4, 5, 6]), index=[9, 7, 6])
    fit = lp.stan_glm("y ~ x", df, family=lp.binomial(), trials="n", chains=1, cache_dir=tmp_path)
    np.testing.assert_array_equal(fit.result["trials"], [4, 6])


@pytest.mark.parametrize("y,n", [(0.2, 1), (1, 1.2), (2, 1), (-1, 1)])
def test_invalid_binomial_counts(y, n):
    df = pd.DataFrame({"y": [y], "n": [n]})
    with pytest.raises(ValueError, match="integers|exceed"):
        lp.stan_glm("y ~ 1", df, family=lp.binomial(), trials="n")
