"""Estimate school and tutor slopes with uv run python examples/crossed_slopes.py."""

import numpy as np
import pandas as pd

import lapylace as lp


def specification():
    return {
        "b": lp.Effect(
            by="school",
            term="0 + x",
            dist=lp.Normal(
                mean=lp.Ref("mu", via="district"),
                sd=lp.Ref("sigma", via="band"),
            ),
        ),
        "g": lp.Effect(
            by="tutor",
            term="0 + z",
            dist=lp.StudentT(
                df=5,
                loc=0,
                scale=lp.Ref("tau"),
            ),
        ),
        "mu": lp.Node(by="district", dist=lp.Normal(lp.Ref("region_mean", via="region"), 0.4)),
        "region_mean": lp.Node(by="region", dist=lp.Normal(0, 1)),
        "sigma": lp.Node(by="band", dist=lp.HalfNormal(0.6)),
        "tau": lp.Node(dist=lp.HalfNormal(0.5)),
    }


def simulate():
    rng = np.random.default_rng(15)
    schools = pd.DataFrame(
        {"school": np.arange(36), "district": np.arange(36) // 4, "band": np.arange(36) % 2}
    )
    districts = pd.DataFrame({"district": np.arange(9), "region": np.arange(9) // 3})
    mu = rng.normal(np.array([-0.8, 0.2, 1.0])[districts.region], 0.4)
    b = rng.normal(mu[schools.district], np.array([0.2, 0.6])[schools.band])
    g = rng.standard_t(5, size=18) * 0.4

    n = 720
    school = rng.permutation(n) % len(schools)
    tutor = rng.permutation(n) % len(g)
    x, z, w = rng.normal(size=(3, n))
    y = 1 + 0.3 * w + x * b[school] + z * g[tutor] + rng.normal(scale=0.6, size=n)
    data = pd.DataFrame({"y": y, "x": x, "z": z, "w": w, "school": school, "tutor": tutor})
    return data, {"school": schools, "district": districts}


def main():
    data, tables = simulate()
    fit = lp.stan_hierarchy(
        "y ~ w",
        data,
        nodes=specification(),
        tables=tables,
        seed=45,
        chains=4,
        iter_warmup=750,
        iter_sampling=750,
        adapt_delta=0.95,
        show_progress=False,
        inits=0,
        step_size=0.02,
    )
    assert np.isfinite(fit.result.stan_variable("log_lik")).all()
    print("Estimate the common slope, school scales, tutor scale and residual noise")
    print(fit.summary(["beta", "coef_sigma", "coef_tau", "sigma"]))
    print("Divergences by chain", fit.result.divergences)
    print("Estimated slopes for the first five schools")
    print(pd.Series(fit.node_draws("b").mean(axis=0), index=fit.levels["b"]).sort_index().head())

    # Two new schools share a new district within a fitted region. The first
    # school appears with two different tutors. Their z values isolate b.
    future = pd.DataFrame(
        {"school": [36, 36, 37], "tutor": [0, 18, 18], "x": 1.0, "z": 0.0, "w": 0.0}
    )
    new_tables = {
        "school": pd.DataFrame({"school": [36, 37], "district": [9, 9], "band": [0, 1]}),
        "district": pd.DataFrame({"district": [9], "region": [1]}),
    }
    options = {"tables": new_tables, "allow_new_groups": True, "rng": np.random.default_rng(66)}
    means = fit.posterior_epred(future, **options)
    np.testing.assert_array_equal(means[:, 0], means[:, 1])
    print("Central 90% predictive intervals with both effects active")
    outcomes = fit.posterior_predict(future.assign(z=1.0), **options)
    print(np.quantile(outcomes, [0.05, 0.95], axis=0).T)


if __name__ == "__main__":
    main()
