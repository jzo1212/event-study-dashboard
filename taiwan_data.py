"""Independent public data for Taiwanese listed and OTC instruments."""
from __future__ import annotations

import logging
import re

import pandas as pd
import requests

logger = logging.getLogger(__name__)
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TAIWAN_CURRENCY = "TWD"


def stock_code(ticker: str) -> str | None:
    match = re.fullmatch(r"(\d{4,6}[A-Z]?)\.(?:TW|TWO)", ticker.strip().upper())
    return match[1] if match else None


def _finmind(ticker: str, dataset: str, start: str) -> pd.DataFrame:
    code = stock_code(ticker)
    if not code:
        return pd.DataFrame()
    try:
        response = requests.get(FINMIND_URL, params={"data_id": code, "dataset": dataset, "start_date": start}, timeout=8)
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != 200:
            logger.warning("FinMind %s %s returned status %s", ticker, dataset, payload.get("status"))
            return pd.DataFrame()
        return pd.DataFrame(payload["data"])
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as error:
        response = getattr(error, "response", None)
        logger.warning("FinMind %s %s unavailable (%s, HTTP %s)", ticker, dataset, type(error).__name__,
                       getattr(response, "status_code", None))
        return pd.DataFrame()


def income_statements(ticker: str, first_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize FinMind single-quarter TWD data to the dashboard's statement layout."""
    data = _finmind(ticker, "TaiwanStockFinancialStatements", f"{first_year}-01-01")
    if not {"date", "type", "value"}.issubset(data.columns):
        return pd.DataFrame(), pd.DataFrame()
    mapping = {"Revenue": "Total Revenue", "GrossProfit": "Gross Profit", "OperatingIncome": "Operating Income"}
    data = data.loc[data["type"].isin(mapping)].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["date", "value"])
    data = data.loc[data["date"].dt.is_quarter_end]
    quarterly = data.pivot_table(index="date", columns="type", values="value", aggfunc="last").rename(columns=mapping)
    annual = {}
    for year, quarters in quarterly.groupby(quarterly.index.year):
        if set(quarters.index.quarter) == {1, 2, 3, 4} and len(quarters) == 4:
            annual[pd.Timestamp(year=year, month=12, day=31)] = quarters.sum(min_count=4)
    return quarterly.T, pd.DataFrame(annual)


def recent_valuation(ticker: str) -> tuple[float | None, float | None]:
    start = (pd.Timestamp.now(tz="Asia/Taipei") - pd.Timedelta(days=14)).date().isoformat()
    data = _finmind(ticker, "TaiwanStockPER", start)
    if not {"date", "PER", "dividend_yield"}.issubset(data.columns) or data.empty:
        return None, None
    row = data.sort_values("date").iloc[-1]
    pe = pd.to_numeric(row["PER"], errors="coerce")
    dividend = pd.to_numeric(row["dividend_yield"], errors="coerce")
    return (float(pe) if 0 < pe < float("inf") else None,
            float(dividend) if 0 <= dividend < float("inf") else None)


def issued_shares(ticker: str) -> float | None:
    code = stock_code(ticker)
    if not code:
        return None
    if ticker.upper().endswith(".TWO"):
        url = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O"
        code_field, shares_field = "SecuritiesCompanyCode", "IssueShares"
    else:
        url = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
        code_field, shares_field = "公司代號", "已發行普通股數或TDR原股發行股數"
    try:
        response = requests.get(url, timeout=8)
        response.raise_for_status()
        for row in response.json():
            if str(row.get(code_field, "")).strip() == code:
                shares = float(str(row.get(shares_field, "")).replace(",", ""))
                return shares if 0 < shares < float("inf") else None
    except (requests.RequestException, TypeError, ValueError, AttributeError) as error:
        logger.warning("Taiwan exchange issued shares unavailable for %s (%s)", ticker, type(error).__name__)
    return None


def daily_prices(ticker: str, *, start: str) -> pd.DataFrame:
    """Unadjusted end-of-day prices only."""
    data = _finmind(ticker, "TaiwanStockPrice", start)
    mapping = {"open": "Open", "max": "High", "min": "Low", "close": "Close", "Trading_Volume": "Volume"}
    if not {"date", *mapping}.issubset(data.columns):
        return pd.DataFrame(columns=list(mapping.values()))
    daily = data.rename(columns=mapping).copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    daily = daily.dropna(subset=["date"]).set_index("date").sort_index()
    daily = daily[list(mapping.values())].apply(pd.to_numeric, errors="coerce")
    daily = daily[daily["Close"].gt(0) & daily["Close"].lt(float("inf"))]
    return daily[~daily.index.duplicated(keep="last")]
