import numpy as np
import pytest

from gma.curves.bootstrap import bootstrap
from gma.swaps.swap import Swap, dv01, dv01_fd, key_rate_dv01s, par_rate, pv
from tests.test_bootstrap import INVERTED, NORMAL

MATURITIES = [1.0, 2.0, 5.0, 10.0, 30.0, 12.5]  # 12.5y: between nodes, tests interpolation


@pytest.fixture(params=[NORMAL, INVERTED], ids=["normal", "inverted"])
def curve(request):
    return bootstrap(request.param)


@pytest.mark.parametrize("T", MATURITIES)
def test_swap_at_par_rate_is_worth_zero(curve, T):
    k = par_rate(curve, T)
    for payer in (True, False):
        assert pv(curve, Swap(T, k, notional=1e7, payer=payer)) == pytest.approx(0.0, abs=1e-6)


def test_par_swap_rate_equals_input_par_yield():
    # Single curve + same semiannual schedule => par swap rate = par bond yield used to build it.
    curve = bootstrap(NORMAL)
    for T in [1, 2, 5, 10, 30]:
        assert par_rate(curve, T) == pytest.approx(NORMAL[T], abs=1e-12)


@pytest.mark.parametrize("T", MATURITIES)
@pytest.mark.parametrize("strike", [0.01, 0.045, 0.08])
def test_analytic_dv01_matches_finite_difference(curve, T, strike):
    s = Swap(T, strike, notional=1e7)
    # Central difference error is O(h^2 * T^2 / 6): about 1.5e-6 relative for 30y with h = 1bp.
    assert dv01(curve, s) == pytest.approx(dv01_fd(curve, s), rel=1e-5)
    assert dv01(curve, s) == pytest.approx(dv01_fd(curve, s, bp=0.01), rel=1e-9)


def test_payer_and_receiver_are_opposite(curve):
    p, r = Swap(10, 0.04, 1e7, True), Swap(10, 0.04, 1e7, False)
    assert pv(curve, p) == pytest.approx(-pv(curve, r))
    assert dv01(curve, p) > 0 > dv01(curve, r)


@pytest.mark.parametrize("T", MATURITIES)
def test_key_rate_dv01s_sum_to_parallel_dv01(curve, T):
    # Exact to first order; with 1bp bumps a third-order cross term (~1e-7 relative) remains.
    s = Swap(T, 0.04, notional=1e7)
    assert sum(key_rate_dv01s(curve, s).values()) == pytest.approx(dv01(curve, s), rel=1e-6)


def test_key_rate_risk_sits_at_maturity_node(curve):
    krd = key_rate_dv01s(curve, Swap(10.0, 0.04, 1e7))
    assert max(krd, key=lambda t: abs(krd[t])) == 10.0
    assert np.isclose(krd[20.0], 0.0) and np.isclose(krd[30.0], 0.0)
