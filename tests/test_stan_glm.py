import numpy as np
import pandas as pd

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
        def stan_variables(self):
            return {
                "alpha": np.array([10.0, 20.0]),
                "beta": np.array([[2.0], [3.0]]),
            }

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
