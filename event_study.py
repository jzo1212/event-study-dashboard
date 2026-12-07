"""Global equity event studies and their source records."""
from __future__ import annotations

from dataclasses import dataclass, replace
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time
from numbers import Real
from typing import Literal
import re

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from scipy.stats import t as student_t


TSMC_CALENDAR = "https://investor.tsmc.com/english/financial-calendar"
TSMC_REVENUE = "https://investor.tsmc.com/english/monthly-revenue"
TSMC_LISTINGS = {"2330.TW", "TSM"}
FED_RATE_TABLE = "https://www.federalreserve.gov/monetarypolicy/openmarket.htm"
MARKET_BENCHMARKS = {
    "TW": "^TWII", "TWO": "^TWOII", "US": "^GSPC", "T": "^N225", "HK": "^HSI",
    "SS": "000001.SS", "SZ": "399001.SZ", "KS": "^KS11", "KQ": "^KQ11",
    "L": "^FTSE", "PA": "^FCHI", "DE": "^GDAXI", "F": "^GDAXI",
    "MI": "FTSEMIB.MI", "MC": "^IBEX", "SW": "^SSMI", "AS": "^AEX",
    "TO": "^GSPTSE", "V": "^GSPTSE", "AX": "^AXJO", "NZ": "^NZ50",
    "NS": "^NSEI", "BO": "^BSESN", "SI": "^STI", "KL": "^KLSE",
    "JK": "^JKSE", "BK": "^SET.BK", "PS": "PSEI.PS", "SA": "^BVSP",
    "MX": "^MXX", "ST": "^OMX", "OL": "^OSEAX", "HE": "^OMXH25",
    "CO": "^OMXC25", "JO": "^J203.JO", "IS": "XU100.IS", "WA": "WIG20.WA",
    "SN": "^IPSA", "BA": "^MERV", "TA": "^TA125.TA", "AT": "GD.AT",
}
REGION_LABELS = dict(zip(
    "ae ar at au be br ca ch cl cn co cz de dk ee eg es fi fr gb gr hk hu id ie il in is it jp kr kw lk lt lv mx my nl no nz pe ph pk pl pt qa ro ru sa se sg sr th tr tw us ve vn za".split(),
    "阿聯 阿根廷 奧地利 澳洲 比利時 巴西 加拿大 瑞士 智利 中國 哥倫比亞 捷克 德國 丹麥 愛沙尼亞 埃及 西班牙 芬蘭 法國 英國 希臘 香港 匈牙利 印尼 愛爾蘭 以色列 印度 冰島 義大利 日本 南韓 科威特 斯里蘭卡 立陶宛 拉脫維亞 墨西哥 馬來西亞 荷蘭 挪威 紐西蘭 秘魯 菲律賓 巴基斯坦 波蘭 葡萄牙 卡達 羅馬尼亞 俄羅斯 沙烏地阿拉伯 瑞典 新加坡 蘇利南 泰國 土耳其 台灣 美國 委內瑞拉 越南 南非".split(),
))
GLOBAL_ALIASES = {
    "TSMC": "2330.TW", "台積電": "2330.TW", "聯發科": "2454.TW", "廣達": "2382.TW",
    "元太": "8069.TWO", "元太科技": "8069.TWO",
    "輝達": "NVDA", "英偉達": "NVDA", "蘋果": "AAPL",
    "微軟": "MSFT", "特斯拉": "TSLA", "亞馬遜": "AMZN", "谷歌": "GOOGL",
    "騰訊": "0700.HK", "阿里巴巴": "9988.HK", "豐田": "7203.T",
    "三星電子": "005930.KS", "艾司摩爾": "ASML.AS",
}
TSMC_CONFERENCES = (
    ("2026-10-15", 2026, 3), ("2026-07-16", 2026, 2),
    ("2026-04-16", 2026, 1), ("2026-01-15", 2025, 4),
    ("2025-10-16", 2025, 3), ("2025-07-17", 2025, 2),
    ("2025-04-17", 2025, 1), ("2025-01-16", 2024, 4),
    ("2024-10-17", 2024, 3), ("2024-07-18", 2024, 2),
    ("2024-04-18", 2024, 1), ("2024-01-18", 2023, 4),
    ("2023-10-19", 2023, 3), ("2023-07-20", 2023, 2),
    ("2023-04-20", 2023, 1), ("2023-01-12", 2022, 4),
)
FED_CHANGES = (
    ("2026-09-17", 25),
    ("2025-12-11", -25), ("2025-10-30", -25), ("2025-09-18", -25),
    ("2024-12-19", -25), ("2024-11-08", -25), ("2024-09-19", -50),
    ("2023-07-27", 25), ("2023-05-04", 25), ("2023-03-23", 25), ("2023-02-02", 25),
    ("2022-12-15", 50), ("2022-11-03", 75), ("2022-09-22", 75), ("2022-07-28", 75),
    ("2022-06-16", 75), ("2022-05-05", 50), ("2022-03-17", 25),
)
YAHOO_SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9-]{0,15}(?:\.[A-Z][A-Z0-9]{0,5})?")
ESTIMATION_WINDOW = (-120, -11)
EVENT_WINDOW = (-5, 10)


def current_research_date() -> date:
    return pd.Timestamp.now(tz="Asia/Taipei").date()


@dataclass(frozen=True)
class Event:
    day: date
    title: str
    after_close: bool = False
    source: str | None = None
    timestamp: pd.Timestamp | None = None


@dataclass(frozen=True)
class MarketCondition:
    ticker: str
    operator: Literal["<", ">"]
    threshold: float
    lookback_days: int

    @property
    def unit(self) -> str:
        return "百分點" if self.ticker == "^TNX" else "%"

    @property
    def label(self) -> str:
        instrument = {"CL=F": "WTI 原油期貨（CL=F）", "^TNX": "美國 10 年期公債殖利率（^TNX）"}
        return (f"{instrument.get(self.ticker, self.ticker)} {self.lookback_days} 交易日變動 "
                f"{self.operator} {self.threshold:g} {self.unit}")


@dataclass(frozen=True)
class StudyQuery:
    tickers: tuple[str, ...]
    event_type: str
    sample_limit: int
    horizons: tuple[int, ...]
    custom_dates: tuple[date, ...]
    start_year: int | None
    end_year: int | None
    benchmark_ticker: str | None = None
    event_ticker: str | None = None
    est_window: tuple[int, int] = ESTIMATION_WINDOW
    evt_window: tuple[int, int] = EVENT_WINDOW
    after_hours: bool | None = None
    rate_change_bps: int | None = None
    action_kind: str | None = None
    market_conditions: tuple[MarketCondition, ...] = ()
    calendar_days: int | None = None

    @property
    def horizon_offsets(self) -> dict[int, int]:
        return {day if self.calendar_days is not None else day - 1: day for day in self.horizons}


def study_events(query: StudyQuery, after_close: bool) -> list[Event]:
    if query.custom_dates:
        return [Event(day, "使用者指定日期", after_close) for day in query.custom_dates]
    if query.event_type == "法說會":
        return [Event(date.fromisoformat(day), f"台積電 {year} Q{quarter} 法說會", True,
                      f"https://investor.tsmc.com/english/quarterly-results/{year}/q{quarter}",
                      pd.Timestamp(datetime.fromisoformat(f"{day}T14:00"), tz="Asia/Taipei"))
                for day, year, quarter in TSMC_CONFERENCES]
    if query.event_type.startswith("聯準會"):
        increase = query.event_type == "聯準會升息"
        return [Event(date.fromisoformat(day), f"{query.event_type} {abs(bps)} 基點（生效日）",
                      source=FED_RATE_TABLE)
                for day, bps in FED_CHANGES if (bps > 0) == increase
                and (query.rate_change_bps is None or abs(bps) == query.rate_change_bps)]
    return []


def regular_market_close(ticker: str, timezone: str | None, observed_close: time | None) -> time | None:
    if ticker.endswith((".TW", ".TWO")):
        return time(13, 30)
    if timezone == "America/New_York":
        return time(16)
    return observed_close


def localize_event(event: Event, timezone: str | None, market_close: time | None) -> Event:
    if event.timestamp is None or timezone is None:
        return event
    local = event.timestamp.tz_convert(timezone)
    after_close = market_close is None or local.time() >= market_close
    return replace(event, day=local.date(), after_close=after_close)


def market_trigger_events(ticker: str, history: pd.DataFrame, start: date) -> list[Event]:
    """Date each candidate at signal-market close, before any outcome is measured."""
    if "Close" not in history:
        return []
    timezone = history.attrs.get("timezone")
    close_time = history.attrs.get("regular_close")
    source = f"https://finance.yahoo.com/quote/{ticker}/history/"
    return [
        Event(day.date(), f"{ticker} 行情觸發", True, source,
              pd.Timestamp(datetime.combine(day.date(), close_time), tz=timezone) if timezone and close_time else None)
        for day in history.index[history["Close"].notna()] if day.date() >= start
    ]


def filter_market_events(
    events: list[Event], conditions: tuple[MarketCondition, ...], histories: dict[str, pd.DataFrame],
) -> tuple[list[Event], pd.DataFrame]:
    """Intersect market conditions using only closes at or before each observation cutoff."""
    if not conditions:
        return events, pd.DataFrame()
    series = {}
    for condition in conditions:
        history = histories[condition.ticker]
        closes = pd.to_numeric(history.get("Close", pd.Series(dtype=float)), errors="coerce").sort_index()
        series[condition.ticker] = (closes, history.attrs.get("timezone"), history.attrs.get("regular_close"))

    passed_events, records = [], []
    for event in events:
        record = {"事件日期": event.day, "事件": event.title, "符合條件": True}
        for condition in conditions:
            closes, timezone, close_time = series[condition.ticker]
            cutoff = localize_event(event, timezone, close_time)
            # A date-only event uses the same-day close when available. For timed
            # events, use the prior session if the market had not closed yet.
            cutoff_side = "right" if event.timestamp is None or (
                timezone and close_time is not None and cutoff.after_close
            ) else "left"
            day = pd.Timestamp(cutoff.day)
            end = closes.index.searchsorted(day, side=cutoff_side) - 1 if not closes.empty else -1
            start = end - condition.lookback_days
            observed_day = closes.index[end] if end >= 0 else None
            change = np.nan
            if start >= 0 and (day - observed_day).days <= 7:
                before, after = closes.iloc[[start, end]]
                if np.isfinite([before, after]).all():
                    if condition.ticker == "^TNX":
                        change = float(after - before)
                    elif before > 0:
                        change = float((after - before) * 100 / before)
            matches = np.isfinite(change) and not np.isclose(
                change, condition.threshold, rtol=1e-12, atol=1e-12,
            ) and (
                change < condition.threshold if condition.operator == "<" else change > condition.threshold
            )
            record[f"{condition.label}｜行情日"] = observed_day.date() if observed_day is not None else None
            record[f"{condition.label}｜觀測值"] = change
            if not matches:
                record["符合條件"] = False
        if record["符合條件"]:
            passed_events.append(event)
        records.append(record)
    return passed_events, pd.DataFrame(records)


def load_daily_history(ticker: str, start: date) -> pd.DataFrame:
    asset = yf.Ticker(ticker)
    history = asset.history(start=start.isoformat(), interval="1d", auto_adjust=False,
                            actions=True, raise_errors=True, timeout=12)
    if history.empty:
        return history
    metadata = asset.history_metadata
    timezone = metadata.get("exchangeTimezoneName") or history.index.tz or "UTC"
    now = pd.Timestamp.now(tz=timezone)
    close_time = metadata.get("currentTradingPeriod", {}).get("regular", {}).get("end")
    close = None
    if close_time is not None:
        close = pd.to_datetime(close_time, unit="s", utc=True) if isinstance(close_time, Real) else pd.Timestamp(close_time)
        close = close.tz_localize(timezone) if close.tzinfo is None else close.tz_convert(timezone)
    closed_today = close is not None and close.date() == now.date() and now >= close + pd.Timedelta(minutes=15)
    history.index = pd.to_datetime(history.index).tz_localize(None).normalize()
    if not closed_today:
        history = history.loc[history.index < pd.Timestamp(now.date())]
    history = history.sort_index().loc[lambda frame: ~frame.index.duplicated(keep="last")]
    history.attrs.update(exchange=metadata.get("exchangeName"), currency=metadata.get("currency"),
                         timezone=str(timezone), regular_close=close.time() if close is not None else None)
    return history


def market_benchmark(ticker: str, exchange: str | None) -> str | None:
    if ticker == "^GSPC":
        return "RSP"
    if ticker in {"^IXIC", "^NDX", "^DJI"}:
        return "^GSPC"
    if ticker.endswith(".TW"):
        return MARKET_BENCHMARKS["TW"]
    if "." in ticker:
        return MARKET_BENCHMARKS.get(ticker.rsplit(".", 1)[1])
    if exchange in {"NMS", "NGM", "NCM", "NYQ", "ASE", "PCX", "ARC", "BTS", "OQX", "PNK", "OQB"}:
        return MARKET_BENCHMARKS["US"]
    return None


def industry_universe(field: str, category: str, region: str, offset: int, size: int) -> dict:
    clauses = [yf.EquityQuery("eq", [field, category])]
    if region:
        clauses.append(yf.EquityQuery("eq", ["region", region]))
    query = yf.EquityQuery("and", clauses) if len(clauses) > 1 else clauses[0]
    return yf.screen(query, offset=offset, size=size, sortField="intradaymarketcap", sortAsc=False)


def corporate_action_events(ticker: str, history: pd.DataFrame, kind: str | None) -> list[Event]:
    source = f"https://finance.yahoo.com/quote/{ticker}/history/"
    dates = {}
    for column, label in [("Dividends", "現金除息"), ("Stock Splits", "股份分割／股票股利")]:
        if column not in history or (kind == "cash" and column != "Dividends") or (kind == "shares" and column != "Stock Splits"):
            continue
        for day in history.index[history[column].fillna(0).gt(0)]:
            dates.setdefault(day.date(), []).append(label)
    return [Event(day, "、".join(labels), source=source) for day, labels in dates.items()]


def _tsmc_soup(url: str) -> BeautifulSoup:
    response = requests.get(url, timeout=(5, 15))
    response.raise_for_status()
    return BeautifulSoup(response.content, "html.parser")


def _tsmc_monthly_revenue(year: int) -> dict[tuple[int, int], int]:
    months = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
              "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
    figures = {}
    for label in _tsmc_soup(f"{TSMC_REVENUE}/{year}").select(".paragraph--type--monthly-revenue"):
        month = months.get(label.get_text(strip=True)[:3])
        cell = label.find_parent("td")
        amount = cell.find_next_sibling("td") if cell else None
        if month is not None and amount is not None:
            value = amount.get_text(strip=True).replace(",", "")
            if value.isdecimal():
                figures[year, month] = int(value)
    return figures


def tsmc_revenue_records(today: date) -> list[Event]:
    """Find consolidated monthly records since 2013 and join to official announcement dates."""
    calendar = _tsmc_soup(TSMC_CALENDAR)
    release_dates = {}
    for title in calendar.select(".views-field-field-event-title"):
        report = re.search(r"Monthly Sales\s*[-–]\s*([A-Za-z]+)\s+(20\d{2})", title.get_text(" ", strip=True), re.I)
        item = title.find_parent(class_="item")
        published = item.find("time", datetime=True) if item else None
        if report and published:
            month = datetime.strptime(report[1][:3].title(), "%b").month
            day = date.fromisoformat(published["datetime"][:10])
            if day <= today:
                key = int(report[2]), month
                release_dates[key] = min(day, release_dates.get(key, day))
    if not release_dates:
        raise ValueError("台積電官方行事曆暫時沒有可核對的月營收公布日。")
    with ThreadPoolExecutor(max_workers=5) as pool:
        years = range(2013, today.year + 1)
        yearly_figures = list(pool.map(_tsmc_monthly_revenue, years))
    if any(len(rows) != 12 for rows in yearly_figures[:-1]):
        raise ValueError("台積電歷年可比月營收資料暫不完整，無法判斷歷史新高。")
    events, previous_max = [], 0
    for rows in yearly_figures:
        for (year, month), value in sorted(rows.items()):
            day = release_dates.get((year, month))
            if day is not None and previous_max and value > previous_max:
                events.append(Event(day, f"台積電 {year}/{month:02d} 月營收創新高", True,
                                    f"{TSMC_REVENUE}/{year}"))
            previous_max = max(value, previous_max)
    return events


def earnings_events(ticker: str, timezone: str | None, market_close: time | None) -> list[Event]:
    earnings = yf.Ticker(ticker).get_earnings_dates(limit=50)
    if earnings is None or "Reported EPS" not in earnings:
        return []
    market_close = regular_market_close(ticker, timezone, market_close)
    source = f"https://finance.yahoo.com/calendar/earnings?symbol={ticker}"
    events_by_day = {}
    for timestamp in earnings.loc[earnings["Reported EPS"].notna()].index:
        if timestamp.tzinfo is not None and timezone:
            timestamp = timestamp.tz_convert(timezone)
        after_close = market_close is None or timestamp.time() == time(0) or timestamp.time() >= market_close
        day = timestamp.date()
        # Prefer the earlier release when the source also lists a call on the same date.
        if day not in events_by_day or not after_close:
            known_time = timestamp if timestamp.tzinfo is not None and timestamp.time() != time(0) else None
            events_by_day[day] = Event(day, "財報公布", after_close, source, known_time)
    return list(events_by_day.values())


def measure_returns(
    events: list[Event],
    stock_adjusted: pd.Series,
    market_adjusted: pd.Series,
    estimation_window: tuple[int, int] = ESTIMATION_WINDOW,
    event_window: tuple[int, int] = EVENT_WINDOW,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return event-day OLS residuals and exclusions on the local market calendar."""
    est_start, est_end = estimation_window
    evt_start, evt_end = event_window
    if not est_start + 2 <= est_end < evt_start <= 0 <= evt_end:
        raise ValueError("估計窗須有至少 3 日且完全早於事件窗，事件窗須包含 t=0。")

    prices = pd.concat([stock_adjusted.rename("stock"), market_adjusted.rename("market")], axis=1).sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.where(prices.gt(0) & np.isfinite(prices))
    returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    calendar = returns.index
    results, excluded = [], []
    studied_dates = set()
    has_adjusted_prices = market_adjusted.notna().any() and stock_adjusted.notna().any()

    for event in events:
        t0 = calendar.searchsorted(pd.Timestamp(event.day), side="right" if event.after_close else "left")
        details = {
            "事件日期": event.day, "事件": event.title, "盤後": event.after_close,
            "有效事件日 (t=0)": calendar[t0].date() if t0 < len(calendar) else None,
            "事件來源": event.source,
        }
        if not has_adjusted_prices:
            reason = "缺少個股或市場指數的還原權息資料"
        elif t0 + est_start < 1 or t0 + evt_end >= len(calendar):
            reason = "資料頭尾不足以覆蓋完整窗口"
        elif t0 in studied_dates:
            reason = "同一標的已有相同有效事件日"
        else:
            estimate = returns.iloc[t0 + est_start:t0 + est_end + 1]
            observed = returns.iloc[t0 + evt_start:t0 + evt_end + 1]
            if estimate.isna().any().any() or observed.isna().any().any():
                reason = "估計窗或事件窗缺少連續有效報酬"
            else:
                estimate_market = estimate["market"].to_numpy()
                design = np.column_stack((np.ones(len(estimate)), estimate_market))
                coefficients, _, rank, _ = np.linalg.lstsq(design, estimate["stock"].to_numpy(), rcond=None)
                if rank < 2:
                    reason = "估計窗的市場報酬變異不足"
                else:
                    alpha, beta = coefficients
                    normal = alpha + beta * observed["market"]
                    abnormal = observed["stock"] - normal
                    results.append(pd.DataFrame({
                        **details,
                        "相對交易日": range(evt_start, evt_end + 1),
                        "交易日期": observed.index.date,
                        "個股日報酬 (%)": observed["stock"].to_numpy() * 100,
                        "市場日報酬 (%)": observed["market"].to_numpy() * 100,
                        "正常日報酬 (%)": normal.to_numpy() * 100,
                        "AR (%)": abnormal.to_numpy() * 100,
                        "CAR (%)": abnormal.cumsum().to_numpy() * 100,
                        "alpha（日 %）": alpha * 100,
                        "beta": beta,
                    }))
                    studied_dates.add(t0)
                    continue
        excluded.append({**details, "排除原因": reason})
    return (pd.concat(results, ignore_index=True) if results else pd.DataFrame()), pd.DataFrame(excluded)


def _mean_test(values: pd.Series) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return np.nan, np.nan
    sample_std = values.std(ddof=1)
    if not np.isfinite(sample_std) or sample_std == 0:
        return np.nan, np.nan
    statistic = values.mean() / (sample_std / np.sqrt(n))
    return float(statistic), float(2 * student_t.sf(abs(statistic), df=n - 1))


def summarize_returns(frame: pd.DataFrame, event_window: tuple[int, int] = EVENT_WINDOW) -> pd.DataFrame:
    groups = {} if frame.empty else dict(tuple(frame.groupby("相對交易日")))
    summaries = []
    for day in range(event_window[0], event_window[1] + 1):
        group = groups.get(day, pd.DataFrame(columns=["AR (%)", "CAR (%)"], dtype=float))
        group = group.loc[np.isfinite(group["AR (%)"]) & np.isfinite(group["CAR (%)"])]
        ar, car = group["AR (%)"], group["CAR (%)"]
        t_aar, p_aar = _mean_test(ar)
        t_caar, p_caar = _mean_test(car)
        summaries.append({
            "相對交易日": day,
            "N": len(group),
            "AAR (%)": ar.mean(), "t_AAR": t_aar, "p_AAR": p_aar,
            "CAAR (%)": car.mean(), "t_CAAR": t_caar, "p_CAAR": p_caar,
            "Win Rate AR (%)": ar.gt(0).mean() * 100,
            "Win Rate CAR (%)": car.gt(0).mean() * 100,
        })
    return pd.DataFrame(summaries)
