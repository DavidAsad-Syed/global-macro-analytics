import numpy as np
import pytest

from gma.curves.bootstrap import bond_price, bootstrap
from gma.curves.curve import DiscountCurve

# A realistic upward-sloping curve (decimals), plus an inverted one (as in 2023).
NORMAL = {
    1 / 12: 0.043,
    0.25: 0.0435,
    0.5: 0.044,
    1: 0.042,
    2: 0.040,
    3: 0.039,
    5: 0.040,
    7: 0.042,
    10: 0.044,
    20: 0.049,
    30: 0.048,
}
INVERTED = {
    1 / 12: 0.055,
    0.25: 0.054,
    0.5: 0.053,
    1: 0.050,
    2: 0.046,
    3: 0.044,
    5: 0.042,
    7: 0.041,
    10: 0.040,
    20: 0.042,
    30: 0.041,
}


@pytest.mark.parametrize("par", [NORMAL, INVERTED])
def test_bootstrap_reprices_inputs(par):
    curve = bootstrap(par)
    for t, y in par.items():
        assert bond_price(curve, t, y) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("par", [NORMAL, INVERTED])
def test_discount_factors_decreasing(par):
    curve = bootstrap(par)
    grid = np.linspace(0.01, 40, 2000)
    assert np.all(np.diff(curve.df(grid)) < 0)


def test_flat_curve_gives_flat_zero_rates():
    # Flat 4% semiannual par curve -> zero rate = 2 * ln(1.02) everywhere (continuous comp.)
    par = {t: 0.04 for t in [0.5, 1, 2, 5, 10, 30]}
    curve = bootstrap(par)
    np.testing.assert_allclose(curve.zero_rate([0.5, 3, 7, 30]), 2 * np.log(1.02), atol=1e-10)


def test_curve_rejects_bad_input():
    with pytest.raises(ValueError):
        DiscountCurve([1.0, 0.5], [0.99, 0.98])
