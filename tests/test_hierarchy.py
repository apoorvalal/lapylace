import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import lapylace as lp


@pytest.fixture
def problem():
    rng = np.random.default_rng(121)
    n = 100
    x, w, z, noise = rng.normal(size=(4, n))
    j = rng.permutation(n) % 5
    k = rng.permutation(n) % 4
    y = 1 + w + j * x / 3 - k * z / 4 + noise
    data = pd.DataFrame({"y": y, "x": x, "w": w, "z": z, "j": j, "k": k})
    tables = {
        "j": pd.DataFrame(
            {"j": [3, 4, 0, 1, 2], "district": [1, 1, 0, 0, 1], "band": [0, 1, 1, 0, 0]}
        ),
        "district": pd.DataFrame({"district": [1, 0], "region": ["A", "B"]}),
    }
    nodes = {
        "b": lp.Effect("j", "0 + x", lp.Normal(lp.Ref("mu", "district"), lp.Ref("sd", "band"))),
        "g": lp.Effect("k", "0 + z", lp.StudentT(5, scale=lp.Ref("tau"))),
        "mu": lp.Node(lp.Normal(lp.Ref("r", "region"), 0.5), by="district"),
        "r": lp.Node(lp.Normal(), by="region"),
        "sd": lp.Node(lp.HalfNormal(0.8), by="band"),
        "tau": lp.Node(lp.HalfNormal()),
    }
    return data, tables, nodes


def effect(mean=0, sd=1):
    return lp.Effect("j", "1", lp.Normal(mean, sd))


@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        ({"b": effect(lp.Ref("missing"))}, "prior Node"),
        ({"b": effect(lp.Ref("c")), "c": effect()}, "prior Node"),
        (
            {
                "b": effect(lp.Ref("c")),
                "c": lp.Node(lp.Normal(lp.Ref("d"))),
                "d": lp.Node(lp.Normal(lp.Ref("c"))),
            },
            "Cycle",
        ),
        ({"b": effect(sd=lp.Ref("s")), "s": lp.Node(lp.Normal())}, "HalfNormal"),
        ({"b": effect(lp.Ref("m")), "m": lp.Node(lp.Normal(), "district")}, "needs via"),
        ({"b": effect(lp.Ref("m", "district")), "m": lp.Node(lp.Normal())}, "via requires"),
        ({"b": effect(), "m": lp.Node(lp.Normal())}, "Unused"),
        ({"b": effect(sd=-1)}, "positive scale"),
        ({"b": effect(np.nan)}, "finite"),
        ({"b": lp.Effect("j", "1", lp.StudentT(1))}, "df > 1"),
        ({"bad;": effect()}, "Invalid node name"),
        ({"b": lp.Effect("j", "x", lp.Normal())}, "exactly one column"),
    ],
)
def test_invalid_graphs(problem, nodes, message):
    with pytest.raises(ValueError, match=message):
        lp.stan_hierarchy("y ~ w", problem[0], nodes=nodes)


def test_invalid_inputs(problem):
    data, tables, nodes = problem
    with pytest.raises(ValueError, match="Gaussian identity"):
        lp.stan_hierarchy("y ~ w", data, nodes=nodes, family=lp.poisson())
    with pytest.raises(ValueError, match="Need table"):
        lp.stan_hierarchy("y ~ w", data, nodes=nodes)
    with pytest.raises(ValueError, match="Missing values"):
        lp.stan_hierarchy("y ~ w", data.assign(k=None), nodes=nodes, tables=tables)
    j = tables["j"]
    for changes, message in [
        ({"j": j.assign(j=0)}, "Duplicate keys"),
        ({"j": j.iloc[1:]}, "Missing keys"),
        ({"j": j.assign(district=None)}, "Missing values"),
        ({"j": j.drop(columns="band")}, "Missing key"),
        ({"district": tables["district"].iloc[:1]}, "Missing keys"),
        ({"region": pd.DataFrame({"region": ["A"]})}, "Missing keys"),
        ({"typo": j}, "Unknown group table"),
    ]:
        with pytest.raises(ValueError, match=message):
            lp.stan_hierarchy("y ~ w", data, nodes=nodes, tables=tables | changes)


@pytest.fixture
def fitted(monkeypatch, problem):
    data, tables, nodes = problem
    draws = {
        "alpha": np.zeros(3),
        "beta": np.zeros((3, 1)),
        "sigma": np.ones(3),
        "coef_r": np.full((3, 2), 2.0),
        "coef_sd": np.ones((3, 2)),
        "coef_tau": np.ones((3, 1)),
        "coef_b": np.full((3, 5), 10.0),
        "coef_g": np.full((3, 4), -2.0),
    }
    result = SimpleNamespace(stan_variable=draws.__getitem__)
    model = SimpleNamespace(sample=lambda **kwargs: result)
    monkeypatch.setattr(lp.hierarchy, "_model", lambda *args, **kwargs: model)
    return lp.stan_hierarchy("y ~ C(w)", data.assign(w=data.w > 0), nodes=nodes, tables=tables)


def test_new_keys_and_shared_parents(fitted):
    data = pd.DataFrame({"j": [5, 5, 6, 0, 7], "k": [4, 5, 4, 4, 0], "x": 1.0, "w": True, "z": 1.0})
    tables = {
        "j": pd.DataFrame({"j": [7, 6, 5], "district": [3, 2, 2], "band": 0}),
        "district": pd.DataFrame({"district": [2, 3], "region": "A"}),
    }
    with pytest.raises(ValueError, match="allow_new_groups"):
        fitted.posterior_epred(data)
    with pytest.raises(ValueError, match="Need table"):
        fitted.posterior_epred(data, allow_new_groups=True, tables={"j": tables["j"]})

    # Deterministic innovations distinguish fresh districts, schools and tutors.
    def innovations(size):
        return np.arange(1, 1 + np.prod(size)).reshape(size)

    rng = SimpleNamespace(normal=innovations, standard_t=lambda df, size: -innovations(size))
    opts = {"tables": tables, "allow_new_groups": True, "rng": rng}
    mu = 2 + 0.5 * innovations((3, 2))
    b = mu[:, [0, 0, 1]] + innovations((3, 3))
    g = -innovations((3, 2))
    expected = np.column_stack([b[:, 0], b[:, 0], b[:, 1], np.full(3, 10.0), b[:, 2]])
    np.testing.assert_array_equal(fitted.posterior_epred(data.assign(z=0), **opts), expected)
    expected += np.column_stack([g[:, 0], g[:, 1], g[:, 0], g[:, 0], np.full(3, -2.0)])
    np.testing.assert_array_equal(fitted.linear_predictor(data, **opts), expected)


def test_shared_new_scale_across_effects(monkeypatch, problem):
    data, _, _ = problem
    nodes = {
        "a": lp.Effect("j", "1", lp.Normal(sd=lp.Ref("sd"))),
        "b": lp.Effect("k", "0 + x", lp.Normal(sd=lp.Ref("sd", via="owner"))),
        "sd": lp.Node(lp.HalfNormal(2), by="j"),
    }
    result = SimpleNamespace(stan_variable=lambda name: np.zeros(2))
    model = SimpleNamespace(sample=lambda **kwargs: result)
    monkeypatch.setattr(lp.hierarchy, "_model", lambda *args, **kwargs: model)
    fit = lp.stan_hierarchy(
        "y ~ 0",
        data,
        nodes=nodes,
        tables={"k": pd.DataFrame({"k": [0, 1, 2, 3], "owner": [0, 1, 2, 3]})},
    )
    future = pd.DataFrame({"j": [5, 5], "k": [6, 6], "x": [0, 1]})
    # One fresh HalfNormal for j=5, then two independent innovations.
    values = iter([-3.0, 1.0, 2.0])
    rng = SimpleNamespace(normal=lambda size: np.full(size, next(values)))
    eta = fit.posterior_epred(
        future, allow_new_groups=True, rng=rng, tables={"k": pd.DataFrame({"k": [6], "owner": [5]})}
    )
    np.testing.assert_array_equal(eta, [[6.0, 18.0], [6.0, 18.0]])


def test_no_reparenting_or_unknown_design_levels(fitted):
    data = pd.DataFrame({"j": [0], "k": [0], "x": 1.0, "w": True, "z": 1.0})
    with pytest.raises(ValueError, match="Cannot change"):
        fitted.posterior_epred(data, tables={"j": pd.DataFrame({"j": [0], "district": [1]})})
    with pytest.raises(ValueError, match="Unseen categorical"):
        fitted.posterior_epred(data.assign(w="other"))


@pytest.mark.skipif(os.getenv("LAPYLACE_TEST_STAN") != "1", reason="requires CmdStan")
@pytest.mark.parametrize("full", [True, False])
def test_crossed_cmdstan(problem, full):
    data, tables, nodes = problem
    fit = lp.stan_hierarchy(
        "y ~ w" if full else "y ~ 0",
        data,
        nodes=nodes,
        tables=tables,
        generated_quantities=full,
        seed=15,
        chains=2,
        iter_warmup=300,
        iter_sampling=100,
        show_progress=False,
        sig_figs=15,
        adapt_delta=0.95,
    )

    def select(name, labels):
        return fit.node_draws(name)[:, fit.levels[name].get_indexer(labels)]

    school = tables["j"].set_index("j").loc[fit.levels["b"]]
    np.testing.assert_allclose(
        fit.node_draws("b"),
        select("mu", school.district)
        + select("sd", school.band) * fit.result.stan_variable("raw_b"),
    )
    eta = select("b", data.j) * data.x.to_numpy() + select("g", data.k) * data.z.to_numpy()
    if full:
        eta += fit.alpha_draws()[:, None] + fit.beta_draws() * data.w.to_numpy()
    np.testing.assert_allclose(fit.posterior_epred(data, tables=tables), eta, atol=1e-12)
    assert np.isfinite(fit.posterior_predict(data)).all()
    if full:
        ll = fit.result.stan_variable("log_lik")
        assert np.isfinite(ll).all()
        np.testing.assert_allclose(
            ll, norm.logpdf(data.y, eta, fit.result.stan_variable("sigma")[:, None])
        )
        assert fit.to_arviz().log_likelihood["log_lik"].shape == (2, 100, len(data))
    else:
        assert "log_lik" not in fit.stan_variables()
        with pytest.raises(ValueError, match="generated_quantities"):
            fit.loo()
