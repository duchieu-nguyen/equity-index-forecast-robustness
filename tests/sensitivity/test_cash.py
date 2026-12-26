"""Offline tests for cash and dividend accrual conventions."""
import numpy as np
import pandas as pd
import pytest

from src.sensitivity.v31_cash import cash_accrual, net_components, total_opens


def test_bill_price_and_lag():
    q = pd.Series([4., np.nan, 99.], index=pd.to_datetime(["2025-01-02","2025-01-03","2025-01-06"]))
    t = pd.to_datetime(["2025-01-06"])
    dates, rates, cash = cash_accrual(q, t, np.array([91]), "DTB3")
    assert dates[0] == q.index[0]
    assert rates[0] == .04
    np.testing.assert_allclose(cash, 1 / (1 - .04 * 91 / 360) - 1)
    _, _, weekend = cash_accrual(q, t, np.array([3]), "DGS3MO")
    np.testing.assert_allclose(weekend, .04 * 3 / 365)


def test_no_stale_or_future_quote():
    t = pd.to_datetime(["2025-01-15"])
    for date in ["2025-01-02", "2025-01-15","2025-01-16"]:
        with pytest.raises(ValueError):
            cash_accrual(pd.Series([4.], index=pd.to_datetime([date])), t, np.array([1]), "DTB3")


def test_cash_equity_and_turnover():
    w = np.array([[0., 1., .5], [0., 1., .5]])
    gross, turnover = net_components(w, np.array([.10, .02]), np.array([.02, .01]))
    np.testing.assert_allclose(gross, [[.02, .10, .06], [.01, .02, .015]])
    np.testing.assert_allclose(turnover[0], w[0])
    np.testing.assert_allclose(turnover[1], [0., 1.02, abs(.5 - .55 / 1.06) + .51])


def test_flat_bar_uses_prior_close_ratio():
    tr = pd.DataFrame(dict(open=[19, 22], high=[21, 22], low=[18, 22], close=[20, 22]))
    px = pd.DataFrame(dict(Open=[9.5, 10.5], High=[11, 12], Low=[9, 10], Close=[10, 11]))
    result, flag = total_opens(tr, px)
    assert flag.tolist() == [False, True]
    assert result.tolist() == [19, 21]
    assert tr.open.tolist() == [19, 22]

