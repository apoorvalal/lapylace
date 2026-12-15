import numpy as np
import pytest
from numpy.testing import assert_allclose

import lapylace as lp
from lapylace import ebayes as eb


def test_normal_means_known_and_estimated():
    assert lp.ebayes is eb
    fit = eb.normal_means([3, 5], [1, 3], center=1, prior_variance=3)
    assert_allclose(fit.weight, [0.75, 0.5])
    assert_allclose(fit.estimate, [2.5, 3])
    assert_allclose(fit.posterior_variance, [0.75, 1.5])
    fit = eb.normal_means([1, 3, 5], 1)
    assert fit.prior_variance == 3
    assert_allclose(fit.estimate, [1.5, 3, 4.5])
    assert_allclose(eb.normal_means([1, 2], [1, 3]).estimate, 1.25)
    assert_allclose(eb.normal_means([1, 1], center=0).estimate, 0)


def test_stein_rules():
    y = np.array([1, 2, 3, 4])
    assert_allclose(eb.james_stein(y, 2), y * (1 - 4/30))
    assert_allclose(eb.james_stein(y, center=None), 2.5 + 0.8 * (y - 2.5))
    assert_allclose(eb.james_stein(y, 30), 0)
    assert_allclose(eb.james_stein(y, 30, positive_part=False), -y)
    assert_allclose(eb.james_stein([3]*4, center=None), 3)


def test_marginal_score_and_tweedie():
    z = np.array([-1, 0, 0.5, 1.0])
    fit = eb.f_model([-1, 1], 0.25, bandwidth=1, at=z)
    # Equal normal mixture centered at +/-1 has score tanh(z) - z.
    assert_allclose(fit.score, np.tanh(z) - z, atol=1e-15)
    assert_allclose(fit.estimate, z + 0.25 * fit.score)
    assert_allclose(fit.log_density, np.log(np.cosh(z)) - (z**2 + 1 + np.log(2*np.pi))/2)
    assert_allclose(eb.f_model([5, 5]).estimate, 5)
    assert np.isfinite(eb.f_model([1, 2], at=[1000]).log_density).all()


def test_mixture_posterior_and_gap():
    y = np.array([-2, -1, 1, 2])
    v = np.array([1, 2, 2, 1])
    fit = eb.g_model(y, v, grid=[-1, 1])
    assert_allclose(fit.weights, [0.5, 0.5])
    assert_allclose(fit.estimate, np.tanh(y/v))
    assert_allclose(fit.posterior_variance, 1 - np.tanh(y/v)**2)
    assert_allclose(fit.predict([2], 2), [np.tanh(1)])
    assert_allclose(eb.g_model([3, 3]).estimate, 3)
    fit = eb.g_model(y, v)
    kernel = np.exp(-0.5*(y[:, None] - fit.grid)**2/v[:, None]) / np.sqrt(2*np.pi*v[:, None])
    marginal = kernel @ fit.weights
    assert fit.gap <= 1e-6
    assert_allclose(fit.log_likelihood, np.log(marginal).sum())
    assert np.max((kernel / marginal[:, None]).mean(axis=0)) <= 1 + 1e-6
    assert np.all(np.diff(fit.predict(np.linspace(-5, 5))) >= -1e-12)


def test_fay_herriot():
    x = np.arange(4)
    y = np.array([0, 3, 5, 3])
    fit = eb.fay_herriot(y, x, 1)
    assert_allclose(fit.coefficients, [1.1, 1.1])
    assert_allclose(fit.prior_variance, np.sum((y - fit.target)**2) / 2 - 1)
    v = np.array([0.1, 0.3, 0.7, 1.0])
    fit = eb.fay_herriot(y, x, v)
    a = fit.prior_variance
    assert_allclose(np.sum((y - fit.target)**2 / (a + v)), 2)
    assert_allclose(np.column_stack((np.ones(4), x)).T @ ((y - fit.target)/(a+v)), 0, atol=1e-12)
    assert_allclose(fit.estimate, (a*y + v*fit.target) / (a+v))
    assert eb.fay_herriot(2*x, x, v).prior_variance == 0


def test_cross_fit_calibrates_each_fold_without_training_on_it():
    seen = []

    class Mean:
        def fit(self, x, y):
            seen.append(x[:, 0].tolist())
            self.mean = y.mean()

        def predict(self, x):
            return np.full(len(x), self.mean)

    y = np.array([0, 2, 4, 2])
    x = np.arange(4)
    folds = np.array([0, 1, 0, 1])
    fit = eb.ebcf(y, x, folds=folds, learner=Mean)
    assert seen == [[1, 3], [0, 2]]
    assert_allclose(fit.prior_variance, [3, 0, 3, 0])
    assert_allclose(fit.estimate, [0.5, 2, 3.5, 2])
    split = eb.split_sample(y, x, train=folds == 1, learner=Mean)
    assert_allclose(split.estimate, fit.estimate[folds == 0])
    assert_allclose(split.predict([6], [5]), [5])
    assert_allclose(eb.ebcf(y, x, seed=10).folds, eb.ebcf(y, x, seed=10).folds)


def test_unequal_variance_sure():
    x = np.arange(12)
    y = np.sin(x) * 3
    v = np.linspace(0.1, 2, len(y))
    fit = eb.ebcf(y, x, v, folds=3)
    for label in range(3):
        idx = fit.folds == label
        d = v[idx]
        ss = (y[idx] - fit.target[idx])**2
        def risk(a):
            return np.mean(d + d**2 * (ss / (d+a)**2 - 2/(d+a)), axis=-1)
        candidate = fit.prior_variance[idx][0]
        assert risk(candidate) <= risk(np.linspace(0, 100, 20001)[:, None]).min() + 1e-9


@pytest.mark.parametrize("call", [
    lambda: eb.normal_means([1, 2], 0),
    lambda: eb.normal_means([1, np.nan]),
    lambda: eb.normal_means([1]),
    lambda: eb.james_stein([1, 2]),
    lambda: eb.f_model([1, 2], [1, 2]),
    lambda: eb.g_model([1], grid=[]),
    lambda: eb.fay_herriot([1, 2, 3], [1, 1, 1]),
    lambda: eb.ebcf([1, 2], [1, 2], folds=3),
    lambda: eb.split_sample([1, 2], [1, 2], train=[True, True]),
])
def test_invalid_inputs(call):
    with pytest.raises(ValueError):
        call()
