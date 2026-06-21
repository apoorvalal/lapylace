import numpy as np
import pandas as pd

import lapylace as lp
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
