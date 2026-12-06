"""FIN-xx: screener/finance.py + data.yearly_metrics — ratio math on synthetic statements,
_pick fallbacks, fund_checklist behavior with/without yearly data, formatting."""
import numpy as np
import pandas as pd
import pytest

from screener import data as dat
from screener.finance import (FCF_MARGIN_MIN, OCF_TO_NI_MIN, ROIC_MIN, format_value, format_yearly,
                              fund_checklist)
from screener.screen import Thresholds
from tests.conftest import GOOD_ROW

YEARS = pd.to_datetime(["2021-12-31", "2022-12-31", "2023-12-31"])
NEWEST_FIRST = YEARS[::-1]  # the loader sorts statement columns newest-first; yearly_metrics relies on that


def fake_statements():
    """yfinance-style statements: index = line items, columns = fiscal years (newest first)."""
    income = pd.DataFrame({
        "TotalRevenue": [1000.0, 1200.0, 1500.0],
        "GrossProfit": [400.0, 500.0, 650.0],
        "OperatingIncome": [200.0, 260.0, 350.0],
        "NetIncomeCommonStockholders": [150.0, 200.0, 280.0],
        "EBIT": [200.0, 260.0, 350.0],
        "TaxProvision": [50.0, 65.0, 87.5],
        "PretaxIncome": [200.0, 260.0, 350.0],
        "InterestExpense": [10.0, 10.0, 10.0],
    }, index=YEARS).T[NEWEST_FIRST]
    balance = pd.DataFrame({
        "StockholdersEquity": [1000.0, 1100.0, 1300.0],
        "InvestedCapital": [1500.0, 1600.0, 1800.0],
        "TotalDebt": [500.0, 480.0, 450.0],
        "NetDebt": [300.0, 280.0, 250.0],
        "TotalAssets": [2000.0, 2100.0, 2300.0],
        "TotalLiabilitiesNetMinorityInterest": [1000.0, 1000.0, 1000.0],
    }, index=YEARS).T[NEWEST_FIRST]
    cash = pd.DataFrame({
        "OperatingCashFlow": [250.0, 300.0, 400.0],
        "CapitalExpenditure": [-50.0, -60.0, -70.0],
        # no FreeCashFlow row -> FCF must fall back to OCF + Capex
    }, index=YEARS).T[NEWEST_FIRST]
    return income, balance, cash


class TestYearlyMetrics:
    def test_ratio_math(self):
        income, balance, cash = fake_statements()
        table = dat.yearly_metrics(income, balance, cash)
        latest = NEWEST_FIRST[0]
        # ROE latest = NI / avg(equity latest, equity prior) = 280 / ((1300+1100)/2)
        assert table.loc["ROE", latest] == pytest.approx(280.0 / 1200.0)
        # ROIC latest = EBIT*(1-tax) / invested capital; tax rate = 87.5/350 = 0.25
        assert table.loc["ROIC", latest] == pytest.approx(350.0 * 0.75 / 1800.0)
        # FCF = OCF + Capex (capex negative) = 400 - 70 = 330, stored in millions
        assert table.loc["自由現金流（百萬美元）", latest] == pytest.approx(330.0 / 1e6)
        assert table.loc["營業現金流／淨利", latest] == pytest.approx(400.0 / 280.0)
        assert table.loc["總負債／自由現金流（年）", latest] == pytest.approx(450.0 / 330.0)
        assert table.loc["負債權益比 (D/E)", latest] == pytest.approx(450.0 / 1300.0)
        assert table.loc["營收成長率", latest] == pytest.approx(1500.0 / 1200.0 - 1)
        # oldest year has no prior equity -> ROE NaN there
        assert np.isnan(table.loc["ROE", NEWEST_FIRST[-1]])

    def test_pick_fallback_names(self):
        income, balance, cash = fake_statements()
        income = income.rename(index={"TotalRevenue": "OperatingRevenue"})
        table = dat.yearly_metrics(income, balance, cash)
        assert table.loc["營收（百萬美元）", NEWEST_FIRST[0]] == pytest.approx(1500.0 / 1e6)

    def test_empty_returns_none(self):
        assert dat.yearly_metrics(pd.DataFrame(), None, None) is None


class TestFundChecklist:
    def row(self, **kw):
        return pd.Series({**GOOD_ROW, **kw})

    def test_with_yearly_data(self):
        income, balance, cash = fake_statements()
        yearly = dat.yearly_metrics(income, balance, cash)
        met = pd.DataFrame({k: [True] for k in ("growth_range", "peg_max", "debt_fcf", "debt_equity")},
                           index=["X"])
        cl = fund_checklist(self.row(), met, "X", Thresholds(), yearly)
        assert len(cl) == 12
        roe_row = cl[cl["項目"].str.contains("ROE")].iloc[0]
        # average over available years (oldest has no prior equity -> NaN, dropped):
        # (280/1200 + 200/1050) / 2
        expected = (280.0 / 1200.0 + 200.0 / 1050.0) / 2
        assert expected >= 0.15
        assert "✓ 通過" in roe_row["判斷"] and "2 年平均" in roe_row["目前數值"]
        assert roe_row["資料來源"] == "年度財報"

    def test_without_yearly_falls_back_to_ttm(self):
        met = pd.DataFrame({"growth_range": [True]}, index=["X"])
        cl = fund_checklist(self.row(), met, "X", Thresholds(), None)
        roe_row = cl[cl["項目"].str.contains("ROE")].iloc[0]
        assert "近四季" in roe_row["資料來源"] and roe_row["判斷"] == "—"

    def test_no_data_at_all(self):
        cl = fund_checklist(pd.Series(dtype=float), None, "X", Thresholds(), None)
        assert (cl["資料來源"] == "資料不足").any()
        assert not cl["判斷"].str.contains("✓").any()

    def test_threshold_constants(self):
        assert ROIC_MIN == 0.12 and OCF_TO_NI_MIN == 1.0 and FCF_MARGIN_MIN == 0.15


class TestFormatting:
    def test_format_value(self):
        assert format_value("ROE", 0.2) == "20.0%"
        assert format_value("營收（百萬美元）", 1234.0) == "1,234"
        assert format_value("總負債／自由現金流（年）", 2.5) == "2.5 年"
        assert format_value("x", np.nan) == "—"

    def test_format_yearly(self):
        income, balance, cash = fake_statements()
        table = dat.yearly_metrics(income, balance, cash)
        out = format_yearly(table)
        assert list(out.columns)[0] == "項目"
        assert any(c.startswith("FY") for c in out.columns[1:])
        assert format_yearly(None) is None
