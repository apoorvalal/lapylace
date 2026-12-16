import numpy as np
import pandas as pd
import pytest

import lapylace as lp
import lapylace.glm as glm
from lapylace.stan import model_code


@pytest.mark.parametrize("kwargs", [
    {"offset": [1, 2]}, {"exposure": [1, 0, 2]}, {"exposure": [1, -1, 2]},
    {"offset": [1, np.nan, 2]}, {"exposure": [1, 2, np.inf]},
    {"exposure": "x", "offset": "x"}, {"group": "missing"},
    {"prior_group": lp.normal()}, {"group": "labels"},
])
def test_invalid_count_inputs(kwargs):
    df = pd.DataFrame({"y": [1, 2, 1], "x": [1, 2, 3], "labels": ["A", "A", None]})
    with pytest.raises(ValueError):
        lp.stan_glm("y ~ x", df, family=lp.nb2(), compile=False, **kwargs)


@pytest.mark.parametrize("family", [lp.gaussian(), lp.bernoulli(), lp.ordered_logit()])
def test_offset_rejected_for_noncounts(family):
    df = pd.DataFrame({"y": [1, 2, 1] if family.name == "ordered_logit" else [0, 1, 0]})
    with pytest.raises(ValueError, match="offset"):
        lp.stan_glm("y ~ 1", df, family=family, offset=[0, 1, 2], compile=False)


@pytest.mark.parametrize("y", [[0, 1, 2], [1, 3, 3], [1, 1, 1], [1, 1.5, 2]])
def test_invalid_ordered_labels(y):
    with pytest.raises(ValueError, match="consecutive|integers"):
        lp.stan_glm("y ~ 1", pd.DataFrame({"y": y}), family=lp.ordered_logit(), compile=False)


def test_ordered_location():
    df = pd.DataFrame({"y": [1, 2, 3, 2], "x": ["a", "b", "a", "b"]})
    with pytest.raises(ValueError, match="constant"):
        lp.stan_glm("y ~ 0 + x", df, family=lp.ordered_logit(), compile=False)
    with pytest.raises(ValueError, match="alpha"):
        lp.stan_glm("y ~ x", df, family=lp.ordered_logit(), prior_intercept=lp.normal())


def test_extra_inputs_follow_retained_rows(monkeypatch, tmp_path):
    class Capture:
        def sample(self, data, **kwargs):
            return data

    monkeypatch.setattr(glm, "_model", lambda *args: Capture())
    df = pd.DataFrame({"y": [1, 2, 3, 0], "x": [1, np.nan, 4, 5],
                       "g": ["a", "dropped", "b", "a"]}, index=[19, 17, 38, 3])
    fit = lp.stan_glm("y ~ x", df, group="g", family=lp.poisson(), chains=1,
                      exposure=[1, 2, 4, 8], cache_dir=tmp_path)
    np.testing.assert_array_equal(fit.result["group_id"], [1, 2, 1])
    np.testing.assert_array_equal(fit.group_levels, ["a", "b"])
    np.testing.assert_allclose(fit.result["log_offset"], np.log([1, 4, 8]))


def test_priors_and_fast_code():
    code = model_code(lp.nb2(), grouped=True, prior_group=lp.exponential(2),
                      prior_aux=lp.normal(0, 3), generated_quantities=False)
    assert "phi ~ normal(0, 3)" in code
    assert "group_sd ~ exponential(0.5)" in code
    assert "generated quantities" not in code
    assert "z_group ~ std_normal()" in code
