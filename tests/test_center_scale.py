"""`center()` and `scale()` in formulas ignore missing values."""

from __future__ import annotations

import formulaic
import numpy as np
import pytest

import pyfixest as pf
from pyfixest.estimation.formula.transforms.scale import center, scale


@pytest.fixture
def data():
    data = pf.get_data()
    assert data["X1"].isna().sum() > 0
    return data


@pytest.mark.parametrize("transform", ["center", "scale"])
def test_missing_value_drops_only_its_row(data, transform):
    """A missing regressor drops its row, not the whole sample (issue #1790)."""
    fit = pf.feols(f"Y ~ {transform}(X1)", data)
    fit_raw = pf.feols("Y ~ X1", data)

    assert fit._N == fit_raw._N

    # the mean and the standard deviation come from the non-missing values
    x1 = data["X1"].to_numpy()
    sd = np.nanstd(x1, ddof=1) if transform == "scale" else 1.0
    slope_raw = fit_raw.coef()["X1"]
    np.testing.assert_allclose(fit.coef()[f"{transform}(X1)"], slope_raw * sd)
    np.testing.assert_allclose(
        fit.coef()["Intercept"],
        fit_raw.coef()["Intercept"] + slope_raw * np.nanmean(x1),
    )
    np.testing.assert_allclose(fit.predict(), fit_raw.predict())


@pytest.mark.parametrize("transform", ["center", "scale"])
def test_predict_newdata_reuses_estimation_sample_moments(data, transform):
    """`predict(newdata=...)` reuses the mean and scale learned at fit time."""
    fit = pf.feols(f"Y ~ {transform}(X1)", data)
    fit_raw = pf.feols("Y ~ X1", data)
    newdata = data.dropna(subset=["X1"]).iloc[:50]

    np.testing.assert_allclose(
        fit.predict(newdata=newdata), fit_raw.predict(newdata=newdata)
    )


def test_matches_formulaic_without_missing_values(data):
    """Without missing values, the result equals formulaic's transforms."""
    x = data["X2"].to_numpy()
    assert not np.isnan(x).any()

    np.testing.assert_allclose(center(x), formulaic.transforms.center(x))
    np.testing.assert_allclose(scale(x), formulaic.transforms.scale(x))
    np.testing.assert_allclose(
        scale(x, center=False, ddof=0),
        formulaic.transforms.scale(x, center=False, ddof=0),
    )


def test_missing_values_stay_missing():
    """Missing inputs give missing outputs; the rest use the observed moments."""
    x = np.array([1.0, np.nan, 3.0, 5.0])
    observed = x[~np.isnan(x)]

    centered = center(x)
    np.testing.assert_array_equal(np.isnan(centered), np.isnan(x))
    np.testing.assert_allclose(centered[~np.isnan(x)], observed - observed.mean())

    scaled = scale(x)
    np.testing.assert_allclose(
        scaled[~np.isnan(x)],
        (observed - observed.mean()) / observed.std(ddof=1),
    )
