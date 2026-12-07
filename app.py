from __future__ import annotations

import importlib
import logging
import math
import os
import re
from dataclasses import replace
from datetime import date
from html import escape
from concurrent.futures import ThreadPoolExecutor

import analyzer
import event_query
import event_study
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
import taiwan_data
import yfinance as yf

from analyzer import analyze_sentiment, calculate_action_ratio, evaluate_valuation


logger = logging.getLogger(__name__)

st.set_page_config(page_title="金融基本面分析儀", page_icon="📈", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"] { background: #131d27; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.7rem; }
[data-testid="stSidebarHeader"] { position: absolute; top: 0; right: 0; z-index: 20; width: 5rem; height: 2.5rem; }
[data-testid="stSidebarUserContent"] { padding-top: 2.5rem; }
[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapsedControl"] button {
  background: #26343f; border: 1px solid #41515d; border-radius: 6px;
}
@media (hover: hover) {
  [data-testid="stSidebarCollapseButton"] { opacity: 0; transform: translateX(0.75rem); transition: opacity 0.18s ease, transform 0.18s ease; }
  [data-testid="stSidebarHeader"]:hover [data-testid="stSidebarCollapseButton"],
  [data-testid="stSidebar"]:has([data-testid="stSidebarResizeHandle"]:hover) [data-testid="stSidebarCollapseButton"],
  [data-testid="stSidebarCollapseButton"]:focus-within { opacity: 1; transform: translateX(0); }
  [data-testid="stSidebarCollapsedControl"] { opacity: 0; transform: translateX(-0.75rem); transition: opacity 0.18s ease, transform 0.18s ease; }
  [data-testid="stSidebarCollapsedControl"]:hover,
  [data-testid="stSidebarCollapsedControl"]:focus-within { opacity: 1; transform: translateX(0); }
}
[data-testid="stMetric"] { background: #19232f; border: 1px solid #30404e; border-radius: 12px; padding: 16px; }
[data-testid="stMetric"] { height: 100%; min-height: 138px; }
[data-testid="stMetricValue"] { overflow-wrap: anywhere; }
[data-testid="stMetricLabel"] { color: #b4c4cc; }
.market-cap-card { background: #19232f; border: 1px solid #30404e; border-radius: 12px; padding: 16px; min-height: 138px; box-sizing: border-box; }
.market-cap-label { color: #b4c4cc; font-size: 0.875rem; margin-bottom: 0.55rem; }
.market-cap-value { font-size: 2rem; line-height: 1.2; overflow-wrap: anywhere; }
.market-cap-currency { color: #b4c4cc; font-size: 0.85rem; white-space: nowrap; }
.stock-quote-title { display: flex; flex-wrap: wrap; align-items: center; gap: 0.25rem 1.25rem; }
.stock-quote { display: flex; flex-direction: column; line-height: 1.3; }
.stock-quote-value { font-size: 1.45rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.stock-quote-time { color: #b4c4cc; font-size: 0.8rem; }
.diagnosis-heading { font-size: 2.2rem; font-weight: 600; line-height: 1.2; min-height: 2.5rem; display: flex; align-items: center; white-space: nowrap; }
.st-key-diagnosis_header { margin-top: 1rem; }
.st-key-diagnosis_header [data-testid="stHorizontalBlock"] { gap: 0.5rem; }
.st-key-diagnosis_header [data-testid="stColumn"]:first-child { flex: 0 0 max-content; width: max-content; }
.st-key-diagnosis_header [data-testid="stColumn"]:nth-child(2) { flex: 0 0 5rem; width: 5rem; transform: translate(0.5rem, 0.5rem); }
.st-key-diagnosis_header [data-testid="stSelectbox"] { max-width: 5rem; }
.block-container { padding-top: 2rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: -0.02em; }
[data-testid="stHeaderActionElements"] a[aria-label="Link to heading"] { display: none; }
.st-key-financial_quality_heading [data-testid="stHorizontalBlock"] {
  width: fit-content; max-width: 100%; flex-wrap: nowrap; gap: 0.35rem;
}
.st-key-financial_quality_heading [data-testid="stColumn"]:first-child {
  flex: 0 1 auto; width: auto; min-width: 0;
}
.st-key-financial_quality_heading [data-testid="stColumn"]:last-child {
  flex: 0 0 2rem; width: 2rem; min-width: 0;
}
.st-key-financial_glossary button { min-height: 2rem; padding: 0.15rem 0.3rem; border: none; background: transparent; }
.st-key-financial_glossary button:hover { background: #26343f; }
.st-key-app_modes [data-testid="stHorizontalBlock"] { gap: 0.25rem; flex-wrap: nowrap; }
.st-key-app_modes button { font-size: 0.8rem; min-height: 1.8rem; padding: 0.15rem 0.2rem; }
.st-key-app_modes button p { font-size: 0.8rem; }
.st-key-event_search { max-width: 44rem; margin: 1.25rem auto 1.5rem; }
.st-key-event_search [data-testid="stForm"] { padding: 0; }
.st-key-event_search [data-testid="stHorizontalBlock"] {
  flex-wrap: nowrap; gap: 0.5rem; padding: 0.25rem 0.4rem 0.25rem 0.8rem;
  border: 1px solid #41515d; border-radius: 2rem; background: #19232f;
}
.st-key-event_search [data-testid="stHorizontalBlock"]:focus-within { border-color: #00d4aa; }
.st-key-event_search [data-testid="stColumn"]:first-child { flex: 1 1 0; min-width: 0; }
.st-key-event_search [data-testid="stColumn"]:last-child { flex: 0 0 6rem; width: 6rem; min-width: 0; }
.st-key-event_search [data-testid="stTextInputRootElement"] { background: transparent; border: none; }
.st-key-event_search [data-testid="InputInstructions"] > span:first-child:not(:only-child) { display: none; }
.st-key-event_search [data-testid="InputInstructions"] > span:last-child::before { content: none; }
.st-key-event_search button { border-radius: 2rem; white-space: nowrap; }

</style>""", unsafe_allow_html=True)

DEFAULT_TICKERS = {"台積電": "2330.TW", "聯發科": "2454.TW", "廣達": "2382.TW"}
QUOTE_REFRESH_SECONDS = 30
COMPANY_SECTORS = {
    "科技": "Technology", "金融服務": "Financial Services", "工業": "Industrials",
    "通訊服務": "Communication Services", "非必需消費": "Consumer Cyclical",
    "必需消費": "Consumer Defensive", "醫療保健": "Healthcare", "基礎原物料": "Basic Materials",
    "能源": "Energy", "公用事業": "Utilities", "房地產": "Real Estate",
}

TOOLTIPS = {
    "revenue": "單季營收是公司一季賣出產品或服務的總收入，數字成長通常代表需求或市占擴大；仍應搭配獲利率判讀品質。",
    "gross": "毛利率＝（營收－產品直接成本）÷ 營收。它反映產品定價力與護城河；長期維持高檔或上升通常較有利。",
    "operating": "營業利益率＝營業利益 ÷ 營收，扣除研發、行銷與管理等本業費用後的獲利能力。持續為正且走升，通常代表本業效率改善。",
    "pe": "本益比（PE）＝股價 ÷ 每股盈餘（EPS），代表市場願意用幾年的獲利購買公司。應與同業、成長率及歷史區間一起比較；不是越低就一定越好。",
    "yield": "殖利率＝近一期現金股利 ÷ 股價。較高代表現金回饋相對股價較多，但也要確認配息是否能由穩定獲利支撐。",
    "news": "新聞情緒分依個股、全球市場、總體經濟與科技新聞標題中的正負關鍵字換算，每類最多 6 則；僅為簡易輔助訊號。",
    "flow": "市場資金分依近半年收盤價相對 60 日均線的位置換算為 0～100 分；高於均線越多分數越高，代表短中期價格動能偏強。",
    "sentiment": "綜合情緒分＝新聞情緒分 45%＋市場資金分 55%。缺一項時採用可取得的一項。60 分以上偏多，低於 40 分偏空，其餘為中性觀望。",
    "valuation": "以最新可得股價 ÷ 目前本益比反推 EPS，再乘以自訂合理本益比。偏離度＝（現價－合理價）÷ 合理價；超過正負 15% 分別視為高估或低估。",
}


class IncompleteFinancials(Exception):
    def __init__(self, financials: pd.DataFrame):
        self.financials = financials


@st.cache_data(ttl=3600, show_spinner=False)
def cached_complete_financials(ticker: str) -> pd.DataFrame:
    """快取已取得的完整財報，保留備援來源。"""
    frame = analyzer.fetch_5yr_financials(ticker, include_market_data=False)
    if frame.empty or frame.attrs.get("incomplete_statements"):
        raise IncompleteFinancials(frame)
    return frame


@st.cache_data(ttl=120, show_spinner="正在取得五年財報…")
def cached_financials(ticker: str) -> pd.DataFrame:
    try:
        return cached_complete_financials(ticker)
    except IncompleteFinancials as error:
        return error.financials


@st.cache_data(ttl=3600, show_spinner="正在彙整新聞與資金情緒…")
def cached_sentiment(name: str, ticker: str) -> dict:
    """快取新聞與資金訊號，保留各來源缺值。"""
    return analyzer.analyze_sentiment(name, ticker)


@st.cache_data(ttl=3600, show_spinner="正在取得量價資料…")
def cached_price_volume(ticker: str, timeframe: str) -> dict:
    """快取量價資料及行情來源。"""
    return analyzer.analyze_price_volume_truth(ticker, timeframe)


@st.cache_data(ttl=3600, show_spinner="正在計算歷史本益比…")
def cached_historical_pe(ticker: str) -> dict:
    return analyzer.historical_fair_pe(ticker)


def refresh_stock_data(name: str, ticker: str, timeframe: str) -> None:
    cached_financials.clear(ticker)
    cached_complete_financials.clear(ticker)
    cached_market_cap.clear(ticker)
    cached_historical_pe.clear(ticker)
    cached_intraday_quote.clear(ticker)
    cached_taiwan_close.clear(ticker)
    cached_taiwan_shares.clear(ticker)
    cached_sentiment.clear(name, ticker)
    cached_price_volume.clear(ticker, timeframe)


@st.cache_data(ttl=QUOTE_REFRESH_SECONDS, show_spinner=False)
def cached_intraday_quote(ticker: str) -> tuple[float, pd.Timestamp] | None:
    try:
        history = yf.Ticker(ticker).history(
            period="5d", interval="1m", auto_adjust=False, prepost=False, timeout=8
        )
        closes = pd.to_numeric(history["Close"], errors="coerce")
        closes = closes[(closes > 0) & (closes < float("inf"))].sort_index()
        if not closes.empty:
            return float(closes.iloc[-1]), closes.index[-1]
    except Exception:
        pass
    return None


@st.cache_data(ttl=600, show_spinner=False)
def cached_taiwan_close(ticker: str) -> tuple[float, pd.Timestamp] | None:
    if not taiwan_data.stock_code(ticker):
        return None
    start = (pd.Timestamp.now(tz="Asia/Taipei") - pd.Timedelta(days=14)).date().isoformat()
    prices = taiwan_data.daily_prices(ticker, start=start)
    if not prices.empty:
        return float(prices["Close"].iloc[-1]), prices.index[-1]
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def cached_taiwan_shares(ticker: str) -> float | None:
    return taiwan_data.issued_shares(ticker)


@st.cache_data(ttl=120, show_spinner=False)
def cached_market_cap(ticker: str) -> tuple[float | None, str, str, float | None, float | None, bool]:
    stock = None
    try:
        stock = yf.Ticker(ticker)
        info = stock.get_info() or {}
    except Exception as error:
        logger.warning("Yahoo Finance %s company data failed (%s)", ticker, type(error).__name__)
        info = {}
    market_cap = positive_number(info.get("marketCap"))
    quote_currency = info.get("currency") or ""
    report_currency = info.get("financialCurrency") or ""
    pe, dividend_yield = analyzer.market_multiples_from_info(info)
    if not quote_currency and stock is not None:
        try:
            quote_currency = stock.fast_info.get("currency") or ""
        except Exception as error:
            logger.warning("Yahoo Finance %s quote currency unavailable (%s)", ticker, type(error).__name__)
    if market_cap is None and stock is not None:
        try:
            market_cap = positive_number(stock.fast_info.get("marketCap"))
        except Exception as error:
            logger.warning("Yahoo Finance %s fast market cap unavailable (%s)", ticker, type(error).__name__)
    cap_is_estimated = False
    if taiwan_data.stock_code(ticker):
        quote_currency = quote_currency or taiwan_data.TAIWAN_CURRENCY
        if pe is None or dividend_yield is None:
            backup_pe, backup_yield = taiwan_data.recent_valuation(ticker)
            pe = pe if pe is not None else backup_pe
            dividend_yield = dividend_yield if dividend_yield is not None else backup_yield
        if market_cap is None and quote_currency == taiwan_data.TAIWAN_CURRENCY:
            close = cached_taiwan_close(ticker)
            shares = cached_taiwan_shares(ticker) if close is not None else None
            if shares is not None:
                market_cap = close[0] * shares
                cap_is_estimated = True
    return (market_cap / 100_000_000 if market_cap is not None else None, quote_currency, report_currency, pe,
            dividend_yield, cap_is_estimated)


@st.cache_data(ttl=86400, show_spinner="正在載入上市及上櫃公司名冊…")
def company_directory() -> tuple[list[dict], list[str]]:
    sources = [("上市", "https://openapi.twse.com.tw/v1/opendata/t187ap03_L", ".TW"),
               ("上櫃", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", ".TWO")]
    companies, failures = [], []
    for market, url, suffix in sources:
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            for row in response.json():
                code = str(row.get("公司代號") or row.get("SecuritiesCompanyCode") or "").strip()
                short = str(row.get("公司簡稱") or row.get("CompanyAbbreviation") or "").strip()
                full = str(row.get("公司名稱") or row.get("CompanyName") or "").strip()
                if code and short:
                    companies.append({"代號": code + suffix, "名稱": short, "全名": full, "市場": market})
        except (requests.RequestException, ValueError, TypeError):
            failures.append(market)
    return companies, failures


@st.cache_data(ttl=3600, show_spinner="正在搜尋投資標的…")
def search_companies(query: str) -> tuple[list[dict], list[str]]:
    companies, failures = company_directory()
    normalized = query.strip().casefold().replace("臺", "台")
    matches = [c for c in companies if any(normalized in c[k].casefold().replace("臺", "台") for k in ("代號", "名稱", "全名"))] if normalized else []
    if not matches:
        try:
            quotes = yf.Search(query, max_results=12, news_count=0, timeout=10).quotes
            matches = [{"代號": q["symbol"], "名稱": q.get("shortname") or q.get("longname") or q["symbol"],
                        "全名": q.get("longname") or "", "市場": q.get("exchange") or "其他"}
                       for q in quotes if q.get("symbol") and q.get("quoteType") in ("EQUITY", "ETF")]
        except Exception:
            pass
    return matches[:30], failures


def screen_taiwan(filters: list[tuple[str, str, float]], sectors: list[str] | None = None) -> dict:
    clauses = [yf.EquityQuery("eq", ["region", "tw"])]
    if sectors:
        clauses.append(yf.EquityQuery("is-in", ["sector", *sectors]))
    clauses.extend(yf.EquityQuery(op, [field, value]) for op, field, value in filters)
    query = yf.EquityQuery("and", clauses) if len(clauses) > 1 else clauses[0]
    return yf.screen(query, size=100, sortField="intradaymarketcap", sortAsc=False)


@st.cache_data(ttl=3600, show_spinner=False)
def screen_valuations(tickers: tuple[str, ...]) -> dict:
    """批次取得每家公司各自的歷史估值基準。"""
    def get_one(ticker: str) -> tuple[str, dict]:
        try:
            return ticker, analyzer.historical_fair_pe(ticker)
        except Exception:
            return ticker, {"fair_pe": None, "samples": []}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(get_one, tickers))


def fmt(value: float | None, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "—"
    if suffix == " 億":
        return format_market_cap(value, "")
    if not suffix:
        divisor, unit = magnitude_scale([value])
        return f"{value / divisor:,.2f}{unit}"
    return f"{value:,.2f}{suffix}"


def positive_number(value: float | None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


@st.dialog("手動輸入診斷條件", width="large")
def show_valuation_inputs(name, ticker, currency, automatic_price, automatic_pe, fair_pe):
    key = f"valuation_inputs_{ticker}"
    conditions_key = f"diagnosis_conditions_{ticker}"
    saved_price, saved_pe = st.session_state.get(key, (None, None))
    saved_conditions = st.session_state.get(conditions_key, {})
    price_label = f"股價（{currency}）" if currency else "股價"
    currency_suffix = f"（{currency}）" if currency else ""
    st.markdown(f"**{name}（{ticker}）**")
    st.caption(f"自動取得的股價 {fmt(automatic_price)}，目前本益比 {fmt(automatic_pe, ' 倍')}。合理本益比基準 {fair_pe:.2f} 倍，可在側欄調整。")
    st.caption("所有欄位可留空。填入的條件只保留在此網頁工作階段，並套用至這檔標的。")
    with st.form("manual_valuation_form"):
        price_col, pe_col = st.columns(2)
        price = price_col.number_input(price_label, min_value=0.0, value=saved_price,
                                       placeholder="使用自動股價", format="%.4f")
        pe = pe_col.number_input("目前本益比（倍）", min_value=0.0, value=saved_pe,
                                 placeholder="使用自動本益比", format="%.2f")
        st.markdown("**個人資金與投資條件**")
        personal_col, risk_col = st.columns(2)
        with personal_col:
            personal_fields = [
                ("monthly_income", f"每月可支配收入{currency_suffix}", None, "扣除生活費及必要支出後，每月可用於投資的金額。"),
                ("available_capital", f"可投入資金{currency_suffix}", None, "買進比例的分母。留空時，可用已填的每月可支配收入作為基準。"),
                ("related_assets_pct", "其他同類資產占投資組合（%）", 100.0, "填寫其他同產業或類似風險資產的占比。占比越高，試算的新增配置越低。"),
            ]
            conditions = {field: st.number_input(label, min_value=0.0, max_value=upper,
                                                 value=saved_conditions.get(field), help=help_text)
                          for field, label, upper, help_text in personal_fields}
        with risk_col:
            risk_fields = [
                ("max_loss_pct", "可承受損失（%）", 100.0, "以可投入資金為分母。用部位全損作為保守情境，限制單一標的的買進比例。"),
                ("investment_months", "投資期限（月）", None, "未滿 12 個月時，試算按期限比例縮減買進。"),
                ("trade_cost_pct", "預估交易成本（%）", 100.0, "包含手續費、稅和滑價。模型以相同百分點減少買賣試算比例。"),
            ]
            conditions.update({field: st.number_input(label, min_value=0.0, max_value=upper,
                                                       value=saved_conditions.get(field), help=help_text)
                               for field, label, upper, help_text in risk_fields})
        st.markdown("**流動性與籌碼**")
        st.caption("可填入從券商或交易所看到的行情。使用者輸入的籌碼數字是快照。")
        liquidity_col, orders_col, institutions_col = st.columns(3)
        conditions["liquidity_cap_pct"] = liquidity_col.number_input(
            "流動性可執行上限（%）", min_value=0.0, max_value=100.0, value=saved_conditions.get("liquidity_cap_pct"),
            help="依成交深度可接受的單次最大比例，買進以可投入資金、賣出以持股為分母。",
        )
        conditions["order_imbalance_pct"] = orders_col.number_input(
            "即時委買賣差（%）", min_value=-100.0, max_value=100.0, value=saved_conditions.get("order_imbalance_pct"),
            help="（委買量－委賣量）÷（委買量＋委賣量）×100。分母需大於零。",
        )
        conditions["institutional_net_pct"] = institutions_col.number_input(
            "法人淨買賣占成交量（%）", min_value=-100.0, max_value=100.0, value=saved_conditions.get("institutional_net_pct"),
            help="同一期間的法人淨買超量 ÷ 成交量 ×100。買超填正、賣超填負。",
        )
        submitted = st.form_submit_button("套用並重新計算", type="primary")
    if submitted:
        if any(value is not None and positive_number(value) is None for value in (price, pe)):
            st.error("手動填寫的股價與目前本益比須為正數。也可留空，使用現有資料。")
        else:
            if price is None and pe is None:
                st.session_state.pop(key, None)
            else:
                st.session_state[key] = (price, pe)
            st.session_state[conditions_key] = {field: value for field, value in conditions.items() if value is not None}
            st.rerun()


def magnitude_scale(values, base_unit: str = "") -> tuple[float, str]:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    maximum = float(numeric.abs().max()) if not numeric.empty else 0
    if base_unit == "億":
        return (10_000, "兆") if maximum >= 10_000 else (1, "億")
    for divisor, unit in ((1e12, "兆"), (1e8, "億"), (1e4, "萬")):
        if maximum >= divisor:
            return divisor, unit
    return 1, base_unit


def scale_column(frame: pd.DataFrame, column: str, base_unit: str = "") -> str:
    if column not in frame:
        return base_unit
    divisor, unit = magnitude_scale(frame[column], base_unit)
    frame[column] = pd.to_numeric(frame[column], errors="coerce") / divisor
    return unit


def format_market_cap(value_in_yi: float | None, currency: str) -> str:
    if value_in_yi is None or pd.isna(value_in_yi):
        return "—"
    value, unit = (value_in_yi / 10_000, "兆") if value_in_yi >= 10_000 else (value_in_yi, "億")
    return f"{value:,.2f} {unit}{' ' + currency if currency else ''}"


def money_card(column, label: str, formatted_value: str, currency: str) -> None:
    currency_label = f"<span class='market-cap-currency'>（{escape(currency or '幣別未提供')}）</span>" if formatted_value != "—" else ""
    with column:
        st.markdown(f"<div class='market-cap-card'><div class='market-cap-label'>{escape(label)}</div><div class='market-cap-value'>{escape(formatted_value)} {currency_label}</div></div>", unsafe_allow_html=True)


def money_label(label: str, unit: str, currency: str) -> str:
    return f"{label}（{unit}{' ' if unit else ''}{currency or '幣別未提供'}）"


@st.fragment(run_every=QUOTE_REFRESH_SECONDS)
def show_stock_quote_title(title: str, ticker: str, currency: str) -> None:
    quote = cached_intraday_quote(ticker)
    previous_ticker, previous_quote = st.session_state.get("last_title_quote", (None, None))
    if quote is not None and (previous_ticker != ticker or quote[1] >= previous_quote[1]):
        st.session_state.last_title_quote = (ticker, quote)
    elif previous_ticker == ticker:
        quote = previous_quote

    value = "—"
    currency_label = ""
    quote_time = "暫無報價"
    if quote is not None:
        price, timestamp = quote
        value = fmt(price)
        currency_label = f"（{escape(currency or '幣別未提供')}）"
        quote_time = f"{timestamp:%Y-%m-%d %H:%M}（市場當地時間）"
    label = "現價"
    if quote is None and (backup := cached_taiwan_close(ticker)) is not None:
        price, timestamp = backup
        label = "最近收盤"
        value = fmt(price)
        currency_label = f"（{escape(currency or taiwan_data.TAIWAN_CURRENCY)}）"
        quote_time = f"{timestamp:%Y-%m-%d}（FinMind 日行情）"

    st.markdown(
        f"<div class='stock-quote-title'><h1>{escape(title)}</h1>"
        f"<div class='stock-quote'><div>{label} <span class='stock-quote-value'>{value}</span>"
        f"<span class='market-cap-currency'>{currency_label}</span></div>"
        f"<div class='stock-quote-time'>{quote_time}</div></div></div>",
        unsafe_allow_html=True,
    )


def safe_score(value: float | None, multiplier: float) -> float:
    """把缺值與極端值轉成可安全顯示的 0～100 分。"""
    if value is None or pd.isna(value):
        return 0.0
    return max(0.0, min(100.0, float(value) * multiplier))


@st.dialog("📖 金融名詞小百科", width="large")
def show_glossary():
    st.caption("點選外部或右上角關閉，回到原本的分析畫面。")
    for title, key in [("單季營收", "revenue"), ("毛利率", "gross"), ("營業利益率", "operating"),
                       ("本益比（PE）", "pe"), ("殖利率", "yield"), ("新聞情緒分", "news"),
                       ("市場資金分", "flow"), ("綜合情緒分", "sentiment"), ("合理價與估值偏離", "valuation")]:
        st.markdown(f"**{title}**\n\n{TOOLTIPS[key]}")


@st.cache_data(ttl=3600, show_spinner=False)
def cached_study_history(ticker, start):
    return event_study.load_daily_history(ticker, start)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_industry_universe(field, category, region, offset, size):
    return event_study.industry_universe(field, category, region, offset, size)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_study_earnings(ticker, timezone, market_close):
    return event_study.earnings_events(ticker, timezone, market_close)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_revenue_records(today):
    return event_study.tsmc_revenue_records(today)


def run_event_study(query, today):
    rolling_start = (pd.Timestamp(today) - pd.DateOffset(years=5)).date()
    needs_issuer = query.event_type in {"法說會", "營收創新高"}
    supported_issuer = (
        query.event_ticker in event_study.TSMC_LISTINGS if query.event_ticker
        else bool(set(query.tickers) & event_study.TSMC_LISTINGS)
    )
    if query.custom_dates:
        confirmed = {
            event.day: event for event in event_study.study_events(replace(query, custom_dates=()), True)
        } if not needs_issuer or supported_issuer else {}
        static_events = [confirmed.get(event.day, event) for event in event_study.study_events(query, True)]
    elif needs_issuer and not supported_issuer:
        static_events = []
    elif query.event_type == "營收創新高":
        static_events = cached_revenue_records(today)
    else:
        static_events = event_study.study_events(query, True)
    per_issuer = not query.custom_dates and query.event_type in {"除權息", "財報公布"}
    trigger_source = query.market_conditions[0].ticker if (
        not query.custom_dates and query.event_type == "市場行情觸發" and query.market_conditions
    ) else None
    trigger_start = date(query.start_year, 1, 1) if query.start_year is not None else rolling_start
    first_event = min((event.day for event in static_events), default=trigger_start if trigger_source else rolling_start)
    # Extra download coverage is in calendar days; windows use trading positions.
    lookback = max((condition.lookback_days for condition in query.market_conditions), default=0)
    padding = 2 * max(abs(query.est_window[0]), lookback) + 60
    start = (pd.Timestamp(first_event) - pd.Timedelta(days=padding)).date()
    event_window = (query.evt_window[0], max(query.evt_window[1], max(query.horizon_offsets)))
    if not static_events and not per_issuer and not trigger_source:
        return pd.DataFrame(), pd.DataFrame(), [], event_window, {}

    def fetch_history(ticker):
        try:
            return cached_study_history(ticker, start)
        except Exception:
            return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=5) as pool:
        source_tickers = tuple(dict.fromkeys(
            (*query.tickers, query.event_ticker) if per_issuer and query.event_ticker else query.tickers
        ))
        history_tickers = tuple(dict.fromkeys((*source_tickers, *(item.ticker for item in query.market_conditions))))
        histories = dict(zip(history_tickers, pool.map(fetch_history, history_tickers)))
        benchmark_by_ticker = {
            ticker: query.benchmark_ticker or event_study.market_benchmark(ticker, histories[ticker].attrs.get("exchange"))
            for ticker in query.tickers
        }
        indices = sorted(set(benchmark_by_ticker.values()) - {None})
        other_indices = [ticker for ticker in indices if ticker not in histories]
        benchmarks = {ticker: histories[ticker] for ticker in indices if ticker in histories}
        benchmarks.update(zip(other_indices, pool.map(fetch_history, other_indices)))
        def fetch_earnings(ticker):
            history = histories[ticker]
            if history.empty:
                return []
            try:
                return cached_study_earnings(ticker, history.attrs.get("timezone"), history.attrs.get("regular_close"))
            except Exception:
                return None

        earnings_by_ticker = (
            dict(zip(source_tickers, pool.map(fetch_earnings, source_tickers)))
            if per_issuer and query.event_type == "財報公布" else {}
        )
    if trigger_source:
        static_events = event_study.market_trigger_events(trigger_source, histories[trigger_source], trigger_start)
    results, exclusions, missing = [], [], []
    selected_by_source, filter_report = {}, {}
    for ticker in query.tickers:
        history = histories[ticker]
        source_ticker = (query.event_ticker or ticker) if per_issuer else None
        if source_ticker not in selected_by_source:
            if per_issuer and query.event_type == "除權息":
                events = event_study.corporate_action_events(source_ticker, histories[source_ticker], query.action_kind)
            elif per_issuer:
                events = earnings_by_ticker[source_ticker] or []
            else:
                events = static_events
            eligible = [
                event for event in events if event.day <= today
                and (not per_issuer or event.day >= rolling_start)
                and (query.custom_dates or query.start_year is None or event.day.year >= query.start_year)
                and (query.custom_dates or query.end_year is None or event.day.year <= query.end_year)
            ]
            eligible.sort(key=lambda event: event.day, reverse=True)
            matched, audit = event_study.filter_market_events(eligible, query.market_conditions, histories)
            selected_by_source[source_ticker] = matched[:query.sample_limit]
            if query.market_conditions:
                filter_report[source_ticker] = len(eligible), len(matched), len(selected_by_source[source_ticker]), audit
        if history.empty or (per_issuer and query.event_type == "財報公布" and not earnings_by_ticker[source_ticker]):
            missing.append(ticker)
            continue
        timezone = history.attrs.get("timezone")
        market_close = event_study.regular_market_close(ticker, timezone, history.attrs.get("regular_close"))
        selected_events = [event_study.localize_event(event, timezone, market_close)
                           for event in selected_by_source[source_ticker]]
        if query.after_hours is not None and not trigger_source:
            selected_events = [replace(event, after_close=query.after_hours) for event in selected_events]
        if selected_events:
            benchmark_code = benchmark_by_ticker[ticker]
            benchmark_history = benchmarks.get(benchmark_code, pd.DataFrame())
            adjusted_stock = history.get("Adj Close", pd.Series(index=history.index, dtype=float))
            adjusted_market = benchmark_history.get("Adj Close", pd.Series(index=benchmark_history.index, dtype=float))
            returns, excluded = event_study.measure_returns(
                selected_events, adjusted_stock, adjusted_market, estimation_window=query.est_window, event_window=event_window,
            )
            labels = {"代號": ticker, "市場基準": benchmark_code, "幣別": history.attrs.get("currency")}
            if not returns.empty:
                results.append(returns.assign(**labels))
            if not excluded.empty:
                exclusions.append(excluded.assign(**labels))
    return (
        pd.concat(results, ignore_index=True) if results else pd.DataFrame(),
        pd.concat(exclusions, ignore_index=True) if exclusions else pd.DataFrame(),
        missing, event_window, filter_report,
    )


def configured_gemini_api_key() -> str | None:
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
    except StreamlitSecretNotFoundError:
        secret_key = None
    for candidate in (secret_key, os.getenv("GEMINI_API_KEY")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def study_universe_from_intent(intent):
    category = intent["universe_category"]
    if not category:
        return (), None
    options = yf.EquityQuery("eq", ["sector", "Technology"]).valid_values
    industries = set().union(*options["industry"].values())
    categories = {name.casefold(): ("sector", name) for name in options["sector"]}
    categories.update({name.casefold(): ("industry", name) for name in industries})
    categories.update({name: ("sector", value) for name, value in COMPANY_SECTORS.items()})
    match = categories.get(category.strip().casefold())
    if match is None:
        raise ValueError(f"找不到「{category}」這個產業分類，可以改用更明確的產業名稱。")
    field, category = match
    region = (intent["universe_region"] or "").strip().lower()
    if region and region not in options["region"]:
        raise ValueError("找不到該股票市場，請在問句裡指定國家或地區。")
    page, size = intent["universe_page"], intent["universe_size"]
    if not 1 <= page <= 1000 or not 1 <= size <= 50:
        raise ValueError("請選擇第 1～1000 頁，每頁可比較 1～50 檔股票。")
    response = cached_industry_universe(field, category, region, (page - 1) * size, size)
    quotes = {q["symbol"]: q.get("longName") or q.get("shortName") or q["symbol"]
              for q in response.get("quotes", []) if q.get("symbol") and q.get("quoteType") == "EQUITY"}
    if not quotes:
        raise ValueError("這個市場與產業範圍沒有找到可研究的股票。")
    return tuple(quotes), (category, region, page, response.get("total"), quotes)


def exact_company_matches(question):
    normalized = question.replace("臺", "台")
    if (not re.fullmatch(r"[\w.&' -]{1,32}", normalized) or len(normalized.split()) > 4
            or re.search(r"\d{4}[-/年]\s*\d", normalized)):
        return []
    if ticker := event_study.GLOBAL_ALIASES.get(normalized.upper()):
        market = "上櫃" if ticker.endswith(".TWO") else "上市" if ticker.endswith(".TW") else "海外"
        return [{"名稱": normalized, "代號": ticker, "市場": market}]
    matches, _ = search_companies(normalized)
    normalized = normalized.casefold()
    exact = {}
    for company in matches:
        ticker = company["代號"]
        name_fields = (company["名稱"], company["全名"], ticker)
        if any(normalized == value.replace("臺", "台").casefold() for value in name_fields) or (
            ticker.endswith((".TW", ".TWO")) and normalized == ticker.split(".")[0]
        ):
            exact[ticker] = company
    return list(exact.values())


def show_event_study():
    st.title("事件研究")
    api_key = configured_gemini_api_key()
    if api_key is None:
        with st.sidebar.expander("語意解析設定"):
            api_key = st.text_input("Gemini API Key（備用）", type="password", key="event_gemini_api_key",
                                    help="此環境尚未讀到 Gemini 金鑰，可在此輸入。").strip() or None
    today = event_study.current_research_date()
    with st.container(key="event_search"):
        with st.form("event_search_form", border=False, enter_to_submit=True):
            search_col, button_col = st.columns([5, 1], vertical_alignment="center")
            question = search_col.text_input(
                "搜尋公司、產業或事件", placeholder="搜尋公司、產業或事件",
                label_visibility="collapsed", max_chars=500, key="event_search_query",
            ).strip()
            with button_col:
                submitted = st.form_submit_button("搜尋", icon=":material/search:", width="stretch")
    companies = exact_company_matches(question) if submitted and question else []
    if companies:
        st.session_state.event_chat_turn = {"companies": companies}
        st.session_state.event_chat_context = (
            ({"target_tickers": [companies[0]["代號"]]}, ()) if len(companies) == 1 else (None, ())
        )
    elif submitted and question:
        previous_intent, previous_dates = st.session_state.get("event_chat_context", (None, ()))
        turn = {"diagnostics": (), "model": None, "result": None}
        with st.spinner("正在查詢事件與歷史行情…"):
            try:
                query = event_query.direct_date_query(question, today)
                universe = None
                if query is None:
                    intent, model, diagnostics = event_query.request_intent(question, api_key, previous_intent)
                    turn.update(model=model, diagnostics=diagnostics)
                    tickers = ()
                    if intent["confidence"] in {"high", "medium"} and not (
                        intent["clarification_needed"] or intent["unsupported_conditions"]
                    ):
                        tickers, universe = study_universe_from_intent(intent)
                    query = event_query.validate_intent(intent, question, tickers, today, previous_dates)
                    st.session_state.event_chat_context = intent, query.custom_dates
                else:
                    est_start, est_end = query.est_window
                    evt_start, evt_end = query.evt_window
                    st.session_state.event_chat_context = ({
                        "target_tickers": query.tickers,
                        "event_category": query.event_type, "after_hours": query.after_hours,
                        "inferred_event_dates": [day.isoformat() for day in query.custom_dates],
                        "horizons": query.horizons, "sample_limit": query.sample_limit,
                        "est_start": est_start, "est_end": est_end, "evt_start": evt_start, "evt_end": evt_end,
                        "market_conditions": [], "calendar_days": None,
                    }, query.custom_dates)
                result = run_event_study(query, today)
                turn["result"] = query, result, universe
                if result[0].empty:
                    if not result[1].empty:
                        turn["message"] = "找到候選事件，但行情不足以覆蓋完整窗口。可查看下方排除原因。"
                    elif any(original and not matched for original, matched, _, _ in result[4].values()):
                        turn["message"] = "目前沒有通過行情條件的事件可供回測。"
                    else:
                        turn["message"] = "目前找不到符合這個問題的歷史事件紀錄。"
            except event_query.GeminiRequestError as error:
                turn.update(message=str(error), diagnostics=error.details)
            except ValueError as error:
                turn["message"] = str(error)
            except Exception:
                turn["message"] = "目前無法核對歷史事件或取得行情，請稍後再試。"
            st.session_state.event_chat_turn = turn
    if submitted and not question:
        st.warning("請先輸入要研究的問題。")
    if turn := st.session_state.get("event_chat_turn"):
        show_study_answer(turn, today)
    else:
        st.caption("例如「Fed 降息後，日本半導體股 5 個交易日的表現」或「台積電 2025-01-16 盤後」。")


def show_study_answer(turn, today):
    if companies := turn.get("companies"):
        st.subheader("找到的標的")
        for company in companies:
            name, ticker = company["名稱"], company["代號"]
            if st.button(f"查看 {name}（{ticker}）個股總覽", key=f"event_company_{ticker}"):
                st.session_state.selected_company = company
                st.session_state.app_mode = "查詢個股"
                st.session_state.browse_section = "個股總覽"
                st.rerun()
        st.caption(f"若要做事件回測，可接著問「{companies[0]['名稱']}公布財報後 5 個交易日的表現」。")
        return
    if message := turn.get("message"):
        st.warning(message)
        st.caption("可補充股票、產業或事件日期再問一次。已知日期可直接輸入「2330.TW 2025-01-16 盤後」。")
        with st.expander("支援的事件與問法"):
            for category, example in event_query.EVENT_EXAMPLES.items():
                st.markdown(f"- **{category}**　{example}")
    if turn["diagnostics"]:
        with st.expander("查看詳細 API 錯誤訊息"):
            if turn["model"]:
                st.caption(f"已由備援模型 {turn['model']} 完成語意解析。")
            for detail in turn["diagnostics"]:
                st.code(detail, language="text")
    if turn["result"] is None:
        return
    query, (frame, excluded, missing, event_window, *filter_data), universe = turn["result"]
    filter_report = filter_data[0] if filter_data else {}
    if universe:
        category, region, page, total, quotes = universe
        market = event_study.REGION_LABELS.get(region, region.upper()) if region else "全球"
        st.subheader(f"{query.event_type} · {market} · {category}")
        total_text = f"Yahoo Finance 回報 {total:,} 筆符合條件的標的。" if isinstance(total, int) else ""
        st.caption(f"{total_text}第 {page} 頁分析 {len(quotes)} 檔股票，採 Yahoo Finance 市值排序及目前的產業分類。跨市場掛牌以交易代號分列。")
        with st.expander("本次研究公司"):
            st.dataframe(pd.DataFrame(quotes.items(), columns=["代號", "公司"]), hide_index=True)
    else:
        st.subheader(f"{query.event_type} · {'、'.join(query.tickers)}")
    if query.calendar_days is not None or query.market_conditions:
        with st.expander("查詢解析與行情篩選", expanded=True):
            if query.calendar_days is not None:
                days = query.horizons[0]
                st.write(
                    f"**{query.calendar_days} 個自然日 ≈ {days} 個交易日**。"
                    f"按每週 5 個交易日換算並四捨五入，回測窗口為 t=0 至 t=+{days}，不逐一扣除交易所假日。"
                )
            if query.market_conditions:
                st.write("；".join(item.label for item in query.market_conditions))
                st.caption(
                    "所有條件取交集。使用條件標的的收盤價，假日往前找最近交易日。"
                    "有事件時間時只使用當時已收盤的行情；只有日期時可使用同日收盤，適合事後研究。"
                )
                if not filter_report:
                    st.write("原始事件 0 次 → 符合條件 0 次")
                for source, (original, matched, selected, audit) in filter_report.items():
                    st.write(f"**{source or '共用事件'}**｜原始事件 **{original}** 次 → "
                             f"符合條件 **{matched}** 次 → 納入回測候選 **{selected}** 次")
                    if not audit.empty:
                        matched_dates = audit.loc[audit["符合條件"]]
                        if not matched_dates.empty:
                            st.dataframe(matched_dates.drop(columns="符合條件"), hide_index=True)
                        value_columns = [column for column in audit if column.endswith("｜觀測值")]
                        unavailable = audit[value_columns].isna().any(axis=1).sum()
                        if unavailable:
                            st.caption(f"有 {unavailable} 次事件因條件行情缺失或區間不足而排除。")
        if any(not report[3].empty for report in filter_report.values()):
            with st.expander("查看全部條件篩選明細"):
                for source, (_, _, _, audit) in filter_report.items():
                    if not audit.empty:
                        st.caption(source or "共用事件")
                        st.dataframe(audit, hide_index=True)

    ends = pd.DataFrame()
    if not frame.empty:
        post_event = frame.loc[frame["相對交易日"].ge(0)].sort_values("相對交易日").copy()
        group_keys = [post_event["代號"], post_event["有效事件日 (t=0)"]]
        column_names = {"個股日報酬 (%)": "個股累計 (%)", "市場日報酬 (%)": "大盤累計 (%)"}
        for daily, cumulative in column_names.items():
            post_event[cumulative] = ((1 + post_event[daily] / 100).groupby(group_keys).cumprod() - 1) * 100
        post_event["事件日後 CAR (%)"] = post_event["AR (%)"].groupby(group_keys).cumsum()
        ends = post_event.loc[post_event["相對交易日"].isin(query.horizon_offsets)]
        ends = ends.assign(觀察交易日=ends["相對交易日"].map(query.horizon_offsets))
        if len(query.tickers) == 1:
            answer = ends.groupby("觀察交易日").agg(
                樣本數=("代號", "size"),
                個股平均累計=("個股累計 (%)", "mean"),
                大盤平均累計=("大盤累計 (%)", "mean"),
                平均累計異常報酬=("事件日後 CAR (%)", "mean"),
                異常報酬為正比例=("事件日後 CAR (%)", lambda values: values.gt(0).mean() * 100),
            )
            for day, row in answer.iterrows():
                st.write(
                    f"**第 {day} 個交易日**｜{int(row['樣本數'])} 個樣本的個股平均累計報酬 "
                    f"**{row['個股平均累計']:+.2f}%**，同期大盤平均 {row['大盤平均累計']:+.2f}%。"
                    f"平均累計異常報酬 {row['平均累計異常報酬']:+.2f}%，其中 {row['異常報酬為正比例']:.0f}% 為正。"
                )

    est_start, est_end = query.est_window
    evt_start, evt_end = event_window
    st.caption(
        f"每檔最多取 {query.sample_limit} 筆候選事件。用各市場交易日的還原權息收盤價計算日報酬。"
        f"估計窗 t={est_start} 至 {est_end}，事件窗 t={evt_start} 至 +{evt_end}，均含兩端。"
    )
    if query.custom_dates:
        st.caption("使用你指定的事件日期。若與內建公布日吻合，明細會附上官方來源。")
    elif query.event_type == "法說會":
        st.caption(f"事件採[台積電官方法說會日程]({event_study.TSMC_CALENDAR})，內建 2023 年 1 月至 2026 年 10 月，以台北 14:00 轉換至各市場時區。盤後事件以下一交易日為 t=0。")
    elif query.event_type.startswith("聯準會"):
        st.caption(f"採[Fed 公布的利率生效日]({event_study.FED_RATE_TABLE})，內建 2022 年 3 月至 2026 年 9 月。各市場從不早於生效日的第一個當地交易日起算。")
    elif query.event_type == "除權息":
        st.caption("使用 Yahoo Finance 的現金股利及股份分割紀錄，往前最多查五年。")
    elif query.event_type == "營收創新高":
        st.caption(f"使用[台積電官方合併月營收表]({event_study.TSMC_REVENUE}/{today.year})從 2013 年起逐月比較，公告日期採[官方行事曆]({event_study.TSMC_CALENDAR})。只有日期的公告保守視為盤後。")
    elif query.event_type == "財報公布":
        st.caption("財報日期來自 Yahoo Finance，僅採有實際 EPS 的紀錄，往前最多比較五年。盤後發布或時間不明時，從下一交易日起算。")
    elif query.event_type == "市場行情觸發":
        st.caption("行情門檻以觸發市場的收盤價確認，回測從收盤後第一個可觀察的標的交易日開始。")
    if missing:
        st.warning(f"以下標的暫無可用行情或研究事件：{'、'.join(missing)}。")
    source_column = st.column_config.LinkColumn("事件來源", display_text="查看來源")
    if not excluded.empty:
        with st.expander(f"查看排除的 {len(excluded)} 筆事件"):
            st.dataframe(excluded, hide_index=True, column_config={"事件來源": source_column})

    groups = {} if frame.empty else dict(tuple(frame.groupby("代號")))
    summary = pd.concat([
        event_study.summarize_returns(groups.get(ticker, pd.DataFrame()), event_window).assign(代號=ticker)
        for ticker in query.tickers
    ], ignore_index=True)
    if not frame.empty:
        endpoint_columns = ["代號", "相對交易日", "N", "CAAR (%)", "t_CAAR", "p_CAAR", "Win Rate CAR (%)"]
        endpoints = summary.loc[summary["相對交易日"].isin(query.horizon_offsets), endpoint_columns]
        raw_ends = ends.groupby(["代號", "相對交易日"])[["個股累計 (%)", "大盤累計 (%)"]].mean().reset_index()
        endpoints = endpoints.merge(raw_ends, on=["代號", "相對交易日"], how="left")
        endpoints.insert(1, "觀察交易日", endpoints["相對交易日"].map(query.horizon_offsets))
        st.markdown("**期末比較**")
        st.dataframe(endpoints.sort_values(["觀察交易日", "CAAR (%)"], ascending=[True, False]), hide_index=True,
                     column_config={
                         "CAAR (%)": st.column_config.NumberColumn("CAAR (%)", format="%.2f%%"),
                         "p_CAAR": st.column_config.NumberColumn("p_CAAR", format="%.4g"),
                         "Win Rate CAR (%)": st.column_config.NumberColumn("CAR 勝率 (%)", format="%.1f%%"),
                     })
    if summary["N"].lt(2).any():
        st.warning("有效事件數 N < 2 時，t 值與 p 值留空。")
    if summary["N"].between(1, 2).any():
        st.warning("只有 1～2 筆有效事件，樣本不足，請謹慎解讀。")
    if not frame.empty and (
        summary["N"].ge(2) & (summary["t_AAR"].isna() | summary["t_CAAR"].isna())
    ).any():
        st.info("樣本報酬沒有變異時，對應的 t 值與 p 值留空。")
    st.caption(
        f"AR 是實際報酬減去 OLS 正常報酬。CAR 從 t={evt_start} 累加至當日。"
        "N 按標的計算有效事件數。個股與大盤實際累計報酬從 t=0 起算；勝率以 AR > 0 與 CAR > 0 計算。"
        "雙尾 t 檢定使用樣本標準差；同日或重疊事件可能相關，p 值未做群聚或多重比較校正。"
    )
    if not frame.empty:
        figure = px.line(summary, x="相對交易日", y="CAAR (%)", color="代號",
                         hover_data=["N"], markers=True)
        figure.add_vline(x=0, line_dash="dot")
        st.plotly_chart(figure, width="stretch")
    stat_formats = {
        name: st.column_config.NumberColumn(name, format="%.4g" if name.startswith("p_") else "%.3f")
        for name in summary if name not in {"代號", "相對交易日", "N"}
    }
    with st.expander("統計與逐筆事件明細"):
        st.dataframe(summary, hide_index=True, column_config=stat_formats)
        if not frame.empty:
            st.dataframe(ends, hide_index=True, column_config={"事件來源": source_column})


with st.sidebar:
    if "app_mode" not in st.session_state:
        st.session_state.app_mode = "查詢個股"
    with st.container(key="app_modes"):
        mode_columns = st.columns(3, gap="small")
        for column, item in zip(mode_columns, ("查詢個股", "條件選股", "事件研究")):
            with column:
                if st.button(item, key=f"mode_{item}", use_container_width=True,
                             type="primary" if st.session_state.app_mode == item else "secondary"):
                    st.session_state.app_mode = item
                    st.rerun()

if st.session_state.app_mode == "事件研究":
    show_event_study()
    st.stop()

if st.session_state.app_mode == "條件選股":
    st.title("🔎 條件選股")
    st.caption("搜尋 Yahoo Finance 收錄的台灣上市及上櫃公司，勾選條件後按搜尋；各條件須同時符合。")
    with st.form("screen_form"):
        selected_sectors = st.multiselect("公司類型（產業類別）", list(COMPANY_SECTORS),
                                          placeholder="不選代表全部類型，可複選",
                                          help="依 Yahoo Finance 的產業分類篩選，可選多種類型；不同分類間為『或』。")
        left, right = st.columns(2)
        with left:
            use_pe = st.checkbox("設定本益比上限", value=True, help=TOOLTIPS["pe"])
            pe_max = st.number_input("本益比最高（倍）", min_value=0.1, value=20.0, step=1.0)
            use_margin = st.checkbox("設定毛利率下限", help=TOOLTIPS["gross"])
            margin_min = st.number_input("毛利率最低（%）", min_value=-100.0, max_value=100.0, value=30.0, step=1.0)
        with right:
            use_price = st.checkbox("設定股價上限")
            price_max = st.number_input("股價最高（元）", min_value=0.1, value=100.0, step=10.0)
            use_growth = st.checkbox("設定營收成長率下限", help="以 Yahoo Finance 近四季營收年成長率為準。")
            growth_min = st.number_input("營收年成長率最低（%）", min_value=-100.0, value=10.0, step=1.0)
        use_market_cap = st.checkbox("設定公司市值範圍", help="市值約為股價乘以流通在外股數；以新台幣億元設定上下限。")
        market_cap_min, market_cap_slider_max = st.slider(
            "市值範圍（新台幣億元）", min_value=0, max_value=100_000,
            value=(0, 100_000), step=100,
            help="拖曳兩端設定範圍；上限拉到最右端表示不限最高市值。"
        )
        market_cap_max = 0 if market_cap_slider_max == 100_000 else market_cap_slider_max
        st.caption("範圍 0～100,000 億元；上限拉到最右端為不限。")
        submitted = st.form_submit_button("搜尋符合條件的公司", type="primary")
    if submitted:
        filters = []
        if use_pe:
            filters.extend([("gt", "peratio.lasttwelvemonths", 0), ("lte", "peratio.lasttwelvemonths", pe_max)])
        if use_margin:
            filters.append(("gte", "grossprofitmargin.lasttwelvemonths", margin_min))
        if use_price:
            filters.append(("lte", "intradayprice", price_max))
        if use_growth:
            filters.append(("gte", "totalrevenues1yrgrowth.lasttwelvemonths", growth_min))
        if use_market_cap:
            if market_cap_min > 0:
                filters.append(("gte", "intradaymarketcap", market_cap_min * 100_000_000))
            if market_cap_max > 0:
                filters.append(("lte", "intradaymarketcap", market_cap_max * 100_000_000))
        if use_market_cap and market_cap_max > 0 and market_cap_min > market_cap_max:
            st.session_state.pop("screen_result", None)
            st.warning("市值最低不可高於市值最高。")
        elif not filters and not selected_sectors:
            st.session_state.pop("screen_result", None)
            st.warning("請至少勾選一項條件。")
        else:
            try:
                with st.spinner("正在搜尋公司，請稍候…"):
                    response = screen_taiwan(filters, [COMPANY_SECTORS[sector] for sector in selected_sectors])
                    directory, missing_markets = company_directory()
                lookup = {c["代號"]: c for c in directory}
                quotes = [q for q in response.get("quotes", []) if q.get("symbol", "").endswith((".TW", ".TWO"))]
                if use_pe:
                    # Yahoo 篩選欄位與報價欄位可能不同步；再依畫面顯示的本益比檢查。
                    quotes = [q for q in quotes if isinstance(q.get("trailingPE"), (int, float))
                              and 0 < q["trailingPE"] <= pe_max]
                with st.spinner(f"正在估算 {len(quotes)} 家公司的合理價，首次查詢可能需要數分鐘…"):
                    pe_bases = screen_valuations(tuple(q["symbol"] for q in quotes))
                valuations = {}
                for q in quotes:
                    history = pe_bases[q["symbol"]]
                    fair_pe = history.get("fair_pe")
                    reference_pe = fair_pe if fair_pe is not None else 18.0
                    estimate = evaluate_valuation(q.get("regularMarketPrice"), q.get("trailingPE"), reference_pe)
                    valuations[q["symbol"]] = {"估算合理價": estimate["合理股價"],
                                                "估值偏離(%)": estimate["估值偏離度(%)"],
                                                "高低估狀態": estimate["高低估狀態"],
                                                "合理本益比": reference_pe,
                                                "估值基準": f"歷史中位數（{len(history.get('samples', []))} 年）" if fair_pe is not None else "預設 18 倍（資料不足）"}
                st.session_state.screen_result = [{"代號": q["symbol"], "名稱": lookup.get(q["symbol"], {}).get("名稱", q.get("shortName") or q["symbol"]),
                                                   "市場": "上櫃" if q["symbol"].endswith(".TWO") else "上市",
                                                   "股價": q.get("regularMarketPrice"), "本益比": q.get("trailingPE"),
                                                   "市值(億元)": q.get("marketCap") / 100_000_000 if isinstance(q.get("marketCap"), (int, float)) else None,
                                                   **valuations[q["symbol"]]} for q in quotes]
                st.session_state.screen_total = response.get("total", len(quotes))
                st.session_state.screen_missing = missing_markets
            except Exception:
                st.session_state.pop("screen_result", None)
                st.error("目前無法連接選股資料來源，請稍後再試。")
    if "screen_result" in st.session_state:
        results = st.session_state.screen_result
        st.caption(f"Yahoo Finance 回報 {st.session_state.screen_total} 筆台灣地區候選結果；按市值擷取前 100 筆後再檢查市場與畫面上的本益比，因此顯示筆數可能較少。缺少指定欄位的公司可能不會出現在結果中。")
        if st.session_state.screen_missing:
            st.warning("部分中文公司名冊無法取得，結果可能顯示英文名稱。")
        if results:
            if "估值偏離(%)" not in results[0]:
                st.info("請再按一次搜尋，取得各公司的估值與排序功能。")
                st.stop()
            sort_options = {
                "高估最多 → 低估最多": ("估值偏離(%)", False),
                "低估最多 → 高估最多": ("估值偏離(%)", True),
                "本益比：低 → 高": ("本益比", True),
                "本益比：高 → 低": ("本益比", False),
                "股價：低 → 高": ("股價", True),
                "股價：高 → 低": ("股價", False),
            }
            selected_sort = st.selectbox("結果排序", list(sort_options))
            field, ascending = sort_options[selected_sort]
            result_frame = pd.DataFrame(results).sort_values(field, ascending=ascending, na_position="last", kind="stable")
            display_frame = result_frame.copy()
            cap_unit = scale_column(display_frame, "市值(億元)", "億")
            price_unit = scale_column(display_frame, "股價")
            fair_unit = scale_column(display_frame, "估算合理價")
            st.caption("估值偏離＝（現價－估算合理價）÷ 估算合理價：正值為高於估算價，負值為低於估算價。各公司預設採歷史本益比中位數；資料不足時使用 18 倍，表中會標明。估算受財報公布時間與資料品質影響。")
            st.dataframe(display_frame, hide_index=True, use_container_width=True, column_config={
                "股價": st.column_config.NumberColumn(money_label("現價", price_unit, "TWD"), format="%.2f"),
                "市值(億元)": st.column_config.NumberColumn(money_label("市值", cap_unit, "TWD"), format="%.2f", help="以 Yahoo Finance 報價市值換算。"),
                "本益比": st.column_config.NumberColumn("本益比", format="%.2f"),
                "估算合理價": st.column_config.NumberColumn(money_label("估算合理價", fair_unit, "TWD"), format="%.2f", help=TOOLTIPS["valuation"]),
                "估值偏離(%)": st.column_config.NumberColumn("估值偏離(%)", format="%.2f%%", help=TOOLTIPS["valuation"]),
                "合理本益比": st.column_config.NumberColumn("合理本益比", format="%.2f"),
            })
            choices = {f"{r['名稱']}（{r['代號']}）": r for r in result_frame.to_dict("records")}
            choice = st.selectbox("選擇公司進一步分析", list(choices))
            if st.button("開啟個股分析", type="primary"):
                selected_company = choices[choice]
                st.session_state.selected_company = selected_company
                st.session_state.app_mode = "查詢個股"
                st.rerun()
        else:
            st.info("沒有找到符合條件的公司，請放寬條件後再試。")
    st.stop()


with st.sidebar:
    with st.form("company_search"):
        query = st.text_input("搜尋公司名稱或代號", placeholder="例如：台積電、2330、AAPL")
        search_clicked = st.form_submit_button("搜尋標的", use_container_width=True)
    if search_clicked:
        if query.strip():
            matches, failures = search_companies(query)
            st.session_state.company_matches = matches
            if failures:
                st.warning("部分台灣公司名冊暫時無法取得：" + "、".join(failures))
            if not matches:
                st.warning("找不到符合的標的，請嘗試其他名稱或代號。")
        else:
            st.warning("請輸入公司名稱或代號。")
    matches = st.session_state.get("company_matches", [])
    if matches:
        options = {f"{c['名稱']}（{c['代號']}，{c['市場']}）": c for c in matches}
        selected_match = st.selectbox("搜尋結果", list(options), key="company_search_choice")
        if st.button("查看此標的", use_container_width=True):
            st.session_state.selected_company = options[selected_match]
    selected_company = st.session_state.get("selected_company", {"名稱": "台積電", "代號": "2330.TW"})
    ticker, name = selected_company["代號"], selected_company["名稱"]
    market_cap, market_currency, financial_currency, automatic_pe, dividend_yield, cap_is_estimated = cached_market_cap(ticker)
    currency_key = f"last_report_currency_{ticker}"
    if financial_currency:
        st.session_state[currency_key] = financial_currency
    else:
        financial_currency = st.session_state.get(currency_key, "")
    st.markdown("**瀏覽區域**")
    if "browse_section" not in st.session_state:
        st.session_state.browse_section = "個股總覽"
    for label in ("個股總覽", "財報分析", "量價診斷", "最新新聞"):
        if st.button(label, key=f"nav_{label}", use_container_width=True,
                     type="primary" if st.session_state.browse_section == label else "secondary"):
            st.session_state.browse_section = label
            st.rerun()
    section = st.session_state.browse_section
    st.divider()
    st.subheader("快速設定")
    if not hasattr(analyzer, "historical_fair_pe"):
        importlib.reload(analyzer)
    pe_history = cached_historical_pe(ticker)
    auto_pe = pe_history["fair_pe"] if pe_history["fair_pe"] is not None else 18.0
    mode = st.radio("合理本益比設定", ["自動（歷史中位數）", "手動調整"], key=f"pe_mode_{ticker}")
    if mode == "手動調整":
        fair_pe = st.number_input("手動合理本益比（倍）", min_value=0.1, max_value=1000.0,
                                  value=float(min(1000.0, max(0.1, round(auto_pe, 2)))), step=0.5,
                                  key=f"fair_pe_{ticker}", help=TOOLTIPS["valuation"])
    else:
        fair_pe = auto_pe
    st.caption(f"自動基準：{auto_pe:.2f} 倍。{pe_history['message']}")
    if pe_history["samples"]:
        with st.popover("查看歷史樣本"):
            st.caption("歷史樣本以各會計年度結束日或之前最近交易日收盤價除以當年度 EPS 計算；使用年度事後公布的 EPS，並非當時可知的本益比。")
            samples = pd.DataFrame(pe_history["samples"])
            samples_price_unit = scale_column(samples, "收盤價")
            samples_eps_unit = scale_column(samples, "年度EPS")
            st.dataframe(samples, hide_index=True, use_container_width=True, column_config={
                "收盤價": st.column_config.NumberColumn(money_label("收盤價", samples_price_unit, market_currency), format="%.2f"),
                "年度EPS": st.column_config.NumberColumn(money_label("年度 EPS", samples_eps_unit, financial_currency), format="%.2f"),
            })
    position_status = st.selectbox("目前持倉狀態", ["空手觀望", "已持有部位"])
    risk_level = st.selectbox("風險偏好", ["保守型", "穩健型", "積極型"], index=1)
    display_periods = st.selectbox("量價查看範圍", ["最近 5 期", "最近 10 期", "最近 20 期", "最近 60 期", "全部可用資料"], index=2,
                                   help="選擇圖表與近期高點分析使用的 K 棒數量；每期代表所選的日、週或月。")
    st.button("重新取得資料", on_click=refresh_stock_data,
              args=(name, ticker, st.session_state.get("selected_timeframe", "日線")))

stock_title = f"📈 {name}（{ticker}）" if name != ticker else f"📈 {ticker}"
if section in ("個股總覽", "量價診斷"):
    show_stock_quote_title(stock_title, ticker, market_currency)
else:
    st.title(stock_title)
st.caption("資料來源：Yahoo Finance、Google News RSS。台股備援使用 FinMind 與證交所／櫃買中心資料。")
summary_slot = st.container()
timeframe = st.session_state.get("selected_timeframe", "日線")
if section in ("個股總覽", "量價診斷"):
    with st.container(key="diagnosis_header"):
        heading_col, period_col, _ = st.columns([3, 1.1, 7.4], vertical_alignment="center", gap="small")
        with heading_col:
            st.markdown(f"<div class='diagnosis-heading'>{'個股診斷室' if section == '個股總覽' else '量價診斷'}</div>", unsafe_allow_html=True)
        with period_col:
            timeframe = st.selectbox("量價觀察週期", ["日線", "週線", "月線"],
                                     index=["日線", "週線", "月線"].index(timeframe),
                                     key=f"period_{section}", label_visibility="collapsed")
            st.session_state.selected_timeframe = timeframe

df = cached_financials(ticker)
missing_statements = df.attrs.get("incomplete_statements", {}).get(ticker, [])
financials_key = f"last_financials_{ticker}"
if not df.empty and not missing_statements:
    st.session_state[financials_key] = df
previous_financials = st.session_state.get(financials_key)
if (df.empty or missing_statements) and previous_financials is not None:
    restored = False
    if df.empty:
        df = previous_financials
        restored = True
    else:
        if previous_financials.attrs.get("financial_sources") == df.attrs.get("financial_sources"):
            attrs = df.attrs.copy()
            annual = previous_financials["季度"].eq("全年平均")
            restore = annual if "年報" in missing_statements else ~annual
            df = pd.concat([previous_financials.loc[restore], df], ignore_index=True)
            df = df.drop_duplicates(subset=["年份", "季度"], keep="first").sort_values(["年份", "季度"])
            df.attrs = attrs
            restored = True
    if restored:
        st.warning("資料來源暫未回傳完整財報，缺少的報表已用本次工作階段上次成功取得的資料補上。")
    elif section in ("個股總覽", "財報分析"):
        st.warning(f"目前缺少{'、'.join(missing_statements)}，畫面顯示已取得的報表。")
elif df.empty:
    st.warning("Yahoo Finance 暫未回傳財報。可從側欄重新取得資料。")
elif missing_statements and section in ("個股總覽", "財報分析"):
    st.warning(f"Yahoo Finance 暫未回傳{'、'.join(missing_statements)}。目前顯示已取得的報表。")
financial_source = df.attrs.get("financial_sources", {}).get(ticker, "Yahoo Finance")
if financial_source == "FinMind":
    financial_currency = taiwan_data.TAIWAN_CURRENCY
    if section in ("個股總覽", "財報分析"):
        st.caption("目前台股財報由 FinMind 備援提供，金額以新台幣（TWD）顯示。")
if not financial_currency and section in ("個股總覽", "財報分析"):
    st.caption("Yahoo Finance 暫未提供財報幣別。股價幣別與公司財報幣別分開顯示。")

years = sorted(df["年份"].unique().tolist(), reverse=True) or [None]
period_options = ["Q1", "Q2", "Q3", "Q4", "全年平均"]
financial_fields = {"單季營收(億)": "單季營收", "毛利率(%)": "毛利率", "營業利益率(%)": "營業利益率"}
with st.sidebar:
    period_title_col, year_col = st.columns([3, 2], vertical_alignment="center")
    period_title_col.markdown("財報週期")
    selected_year = year_col.selectbox("近五年年份", years, label_visibility="collapsed", key=f"financial_year_{ticker}",
                                       format_func=lambda year: "無資料" if year is None else str(year), disabled=df.empty)
    year_rows = df.loc[df["年份"].eq(selected_year)]
    available_periods = set(year_rows.dropna(subset=list(financial_fields), how="all")["季度"])
    default_period = next((period for period in reversed(period_options[:-1]) if period in available_periods), "全年平均")
    selected_period = st.selectbox(
        "財報週期", period_options, index=period_options.index(default_period), label_visibility="collapsed",
        key=f"financial_period_{ticker}_{selected_year}", disabled=df.empty,
    )
    st.divider()
    st.caption(f"目前分析：{name}（{ticker}）")

selected = year_rows.loc[year_rows["季度"].eq(selected_period)]
record = selected.iloc[0] if not selected.empty else pd.Series(dtype="object")
missing_financials = [label for field, label in financial_fields.items() if pd.isna(record.get(field))]
sentiment = cached_sentiment(name, ticker)
if "新聞抓取失敗類別" not in sentiment:
    importlib.reload(analyzer)
    cached_sentiment.clear()
    sentiment = cached_sentiment(name, ticker)
automatic_price = positive_number(sentiment["現價"])
valuation_from_close = False
if automatic_price is None and (quote := cached_intraday_quote(ticker)) is not None:
    automatic_price = quote[0]
if automatic_price is None and (quote := cached_taiwan_close(ticker)) is not None:
    automatic_price = quote[0]
    valuation_from_close = True
valuation_key = f"valuation_inputs_{ticker}"
conditions_key = f"diagnosis_conditions_{ticker}"
diagnosis_conditions = st.session_state.get(conditions_key, {})
manual_price, manual_pe = st.session_state.get(valuation_key, (None, None))
valuation_price = manual_price if manual_price is not None else automatic_price
valuation_pe = manual_pe if manual_pe is not None else automatic_pe
valuation = evaluate_valuation(valuation_price, valuation_pe, fair_pe)
valuation_price_label = "手動估值股價" if manual_price is not None else "最近收盤" if valuation_from_close else "現價"
price_volume = cached_price_volume(ticker, timeframe)
if "swing" not in price_volume:
    # Streamlit 可能仍持有修改前的模組或快取，重新載入後再取一次。
    importlib.reload(analyzer)
    cached_price_volume.clear()
    price_volume = cached_price_volume(ticker, timeframe)
action = calculate_action_ratio(valuation["高低估狀態"], record.get("毛利率(%)"),
                                record.get("營業利益率(%)"), sentiment["綜合情緒分"],
                                price_volume["truth_label"], position_status, risk_level, conditions=diagnosis_conditions)

if section == "個股總覽":
    with summary_slot:
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        money_card(kpi1, "單季營收", fmt(record.get("單季營收(億)"), " 億"), financial_currency)
        kpi2.metric("毛利率", fmt(record.get("毛利率(%)"), "%"), help=TOOLTIPS["gross"])
        kpi3.metric("綜合情緒", "—" if sentiment["綜合情緒分"] is None else f"{sentiment['綜合情緒分']:.1f}／100", sentiment["判讀標籤"], help=TOOLTIPS["sentiment"])
        money_card(kpi4, "公司市值（估算）" if cap_is_estimated else "公司市值", format_market_cap(market_cap, ""), market_currency)

if section in ("個股總覽", "財報分析") and not df.empty and missing_financials:
    st.warning(f"{financial_source} 的 {selected_year} 年 {selected_period} 財報缺少{'、'.join(missing_financials)}。可切換到其他期間查看。")


if section == "財報分析":
    strategy_tab, builder_tab = st.tabs(["預設中長線策略", "自訂指標滑桿組合器"])
    with strategy_tab:
        with st.container(key="financial_quality_heading"):
            heading, glossary = st.columns([5, 1], vertical_alignment="bottom")
            heading.subheader(f"{selected_year} 年 {selected_period} 財務品質" if selected_year is not None else "財務品質")
            if glossary.button("📖", help="開啟金融名詞小百科", key="financial_glossary"):
                show_glossary()
        left, right = st.columns(2)
        with left:
            gross = record.get("毛利率(%)")
            st.write(f"毛利率　{fmt(gross, '%')}")
            st.progress(int(max(0, min(100, gross if pd.notna(gross) else 0))))
        with right:
            operating = record.get("營業利益率(%)")
            st.write(f"營益率　{fmt(operating, '%')}")
            st.progress(int(max(0, min(100, operating if pd.notna(operating) else 0))))
        table_data = selected.drop(columns=["代號", "年份", "季度"]).copy()
        table_data["新聞情緒分"] = sentiment["新聞情緒分"]
        table_data["市場資金分"] = sentiment["資金分"]
        table_data["綜合情緒分"] = sentiment["綜合情緒分"]
        table_data["現價"] = valuation_price
        table_data["本益比"] = valuation_pe
        table_data["殖利率(%)"] = dividend_yield
        table_data["估算合理價"] = valuation["合理股價"]
        table_data["估值偏離(%)"] = valuation["估值偏離度(%)"]
        table_data["高低估狀態"] = valuation["高低估狀態"]
        table_data["上漲潛能分"] = action["potential_score"]
        table_data["建議買進(%)"] = action["buy_pct"]
        table_data["建議賣出(%)"] = action["sell_pct"]
        revenue_unit = scale_column(table_data, "單季營收(億)", "億")
        price_unit = scale_column(table_data, "現價")
        fair_unit = scale_column(table_data, "估算合理價")
        st.dataframe(
            table_data,
            use_container_width=True,
            hide_index=True,
            column_config={
                "單季營收(億)": st.column_config.NumberColumn(money_label("單季營收", revenue_unit, financial_currency), format="%.2f"),
                "毛利率(%)": st.column_config.NumberColumn("毛利率(%)", help=TOOLTIPS["gross"], format="%.2f%%"),
                "營業利益率(%)": st.column_config.NumberColumn("營業利益率(%)", help=TOOLTIPS["operating"], format="%.2f%%"),
                "本益比": st.column_config.NumberColumn("手動本益比" if manual_pe is not None else "本益比", help=TOOLTIPS["pe"], format="%.2f 倍"),
                "殖利率(%)": st.column_config.NumberColumn("殖利率(%)", help=TOOLTIPS["yield"], format="%.2f%%"),
                "新聞情緒分": st.column_config.NumberColumn("新聞情緒分", help=TOOLTIPS["news"], format="%.1f／100"),
                "市場資金分": st.column_config.NumberColumn("市場資金分", help=TOOLTIPS["flow"], format="%.1f／100"),
                "綜合情緒分": st.column_config.NumberColumn("綜合情緒分", help=TOOLTIPS["sentiment"], format="%.1f／100"),
                "現價": st.column_config.NumberColumn(money_label(valuation_price_label, price_unit, market_currency), help="估值使用的股價，預設採用 Yahoo Finance 最新可得的調整後收盤價。", format="%.2f"),
                "估算合理價": st.column_config.NumberColumn(money_label("估算合理價", fair_unit, market_currency), help=TOOLTIPS["valuation"], format="%.2f"),
                "估值偏離(%)": st.column_config.NumberColumn("估值偏離(%)", help=TOOLTIPS["valuation"], format="%.2f%%"),
                "高低估狀態": st.column_config.TextColumn("高低估狀態", help=TOOLTIPS["valuation"]),
                "上漲潛能分": st.column_config.NumberColumn("上漲潛能分", help="以估值、獲利率、情緒與量價規則計算的示意分數。", format="%.1f"),
                "建議買進(%)": st.column_config.NumberColumn("建議買進(%)", help="空手時以可投入資金為分母的模型示意比例。", format="%.2f%%"),
                "建議賣出(%)": st.column_config.NumberColumn("建議賣出(%)", help="持有時以現有持股為分母的模型示意比例。", format="%.2f%%"),
            },
        )
        st.info(f"預設判讀：{sentiment['判讀標籤']}。新聞分 {fmt(sentiment['新聞情緒分'])}、資金分 {fmt(sentiment['資金分'])}。")

    with builder_tab:
        st.caption("調整權重，建立你自己的篩選視角。")
        c1, c2, c3 = st.columns(3)
        with c1:
            gross_weight = st.slider("毛利率權重", 0, 100, 40, 5, help=TOOLTIPS["gross"])
        with c2:
            op_weight = st.slider("營益率權重", 0, 100, 30, 5, help=TOOLTIPS["operating"])
        with c3:
            sentiment_weight = st.slider("情緒權重", 0, 100, 30, 5, help=TOOLTIPS["sentiment"])
        total = gross_weight + op_weight + sentiment_weight
        if total == 0:
            st.warning("請至少設定一項權重。")
        elif sentiment_weight and sentiment["綜合情緒分"] is None:
            st.warning("目前無可用的情緒分，請調整情緒權重。")
        else:
            gross_score = safe_score(record.get("毛利率(%)"), 2)
            op_score = safe_score(record.get("營業利益率(%)"), 3)
            composite = (gross_score * gross_weight + op_score * op_weight + (sentiment["綜合情緒分"] or 0) * sentiment_weight) / total
            st.metric("你的自訂分數", f"{composite:.1f}／100")
            st.progress(int(composite))

    st.subheader("近五年營收走勢")
    chart_data = df[df["季度"] != "全年平均"].copy()
    chart_data["期間"] = chart_data["年份"].astype(str) + " " + chart_data["季度"]
    revenue_unit = scale_column(chart_data, "單季營收(億)", "億")
    fig = px.bar(chart_data, x="期間", y="單季營收(億)", color="季度", text_auto=".2f",
                 labels={"單季營收(億)": money_label("單季營收", revenue_unit, financial_currency)},
                 color_discrete_sequence=px.colors.sequential.Teal)
    fig.update_layout(template="plotly_dark", xaxis_title=None, yaxis_title=money_label("營收", revenue_unit, financial_currency), legend_title="財報週期")
    st.plotly_chart(fig, use_container_width=True)


if section == "最新新聞":
    st.subheader("最新繁體中文新聞")
    st.caption("涵蓋個股、全球市場、總體經濟與科技；每類最多顯示 6 則。其他世界新聞可能影響情緒，但不保證與所選個股直接相關。")
    if sentiment["新聞抓取失敗類別"]:
        st.warning("以下類別暫時無法取得：" + "、".join(sentiment["新聞抓取失敗類別"]) + "。情緒結果可能不完整。")
    if sentiment["news"]:
        for item in sentiment["news"]:
            st.markdown(f"- **{item['category']}**　[{item['title']}]({item['link']})　`情緒 {item['score']:+d}`　{item['published']}")
    else:
        st.caption("新聞暫時無法取得，或搜尋沒有結果；新聞情緒分不予計算。")


if section == "個股總覽":
    score_col, buy_col, sell_col = st.columns(3)
    score_level = action["potential_level"]
    if action["potential_score"] is not None and action["coverage_pct"] < 100:
        score_level += f" · 部分資料 {action['coverage_pct']}%"
    score_col.metric("上漲潛能分數", fmt(action["potential_score"], " / 100"), score_level)
    buy_col.metric("建議買進比例 (%)", fmt(action["buy_pct"], "%"))
    sell_col.metric("建議賣出比例 (%)", fmt(action["sell_pct"], "%"))
    if action["buy_amount"] is not None:
        buy_col.caption(f"試算投入金額 {fmt(action['buy_amount'])}（{market_currency or '幣別未提供'}）")
    if action["potential_score"] is not None:
        st.progress(int(action["potential_score"]))
    st.caption(action["ratio_reason"])
    if st.button("手動輸入診斷條件"):
        show_valuation_inputs(name, ticker, market_currency, automatic_price, automatic_pe, fair_pe)
    if diagnosis_conditions and st.button("清除選填條件"):
        st.session_state.pop(conditions_key, None)
        st.rerun()
    if valuation_key in st.session_state:
        st.caption(f"已套用手動估值條件。本次使用股價 {fmt(valuation_price)}（{market_currency or '幣別未提供'}）、目前本益比 {fmt(valuation_pe, ' 倍')}。")
        if st.button("恢復自動估值"):
            del st.session_state[valuation_key]
            st.rerun()
    else:
        st.caption("預設採用最新可得的調整後收盤價及目前本益比估算。合理本益比基準可在側欄調整。")
    price_col, fair_col, deviation_col = st.columns(3)
    money_card(price_col, "目前股價" if valuation_price_label == "現價" else valuation_price_label, fmt(valuation_price), market_currency)
    money_card(fair_col, "估算合理價", fmt(valuation["合理股價"]), market_currency)
    deviation_col.metric("高/低估幅度（%）", fmt(valuation["估值偏離度(%)"], "%"), help=TOOLTIPS["valuation"])
    st.write(valuation["高低估狀態"])
    if valuation["合理股價"] is not None:
        comparison = pd.DataFrame({
            "項目": [valuation_price_label, "合理價"],
            "價格": [valuation_price, valuation["合理股價"]],
        })
        comparison_unit = scale_column(comparison, "價格")
        valuation_fig = px.bar(comparison, x="價格", y="項目", color="項目", orientation="h",
                               text_auto=".2f", color_discrete_map={valuation_price_label: "#00D4AA", "合理價": "#6795E5"},
                               title=f"{valuation_price_label} vs. 合理價")
        valuation_fig.update_layout(template="plotly_dark", showlegend=False, yaxis_title=None,
                                    xaxis_title=money_label("價格", comparison_unit, market_currency))
        st.plotly_chart(valuation_fig, use_container_width=True)
    else:
        missing_valuation = [label for label, value in (("股價", valuation_price), ("目前本益比", valuation_pe)) if value is None]
        st.info(f"缺少{'、'.join(missing_valuation)}，請補填估值條件。" if missing_valuation else "目前輸入的股價或本益比無法估算合理價，請核對數值。")


if section in ("個股總覽", "量價診斷"):
    if section == "個股總覽":
        st.markdown("#### 量價診斷")
    st.caption(f"目前週期：{timeframe}")
    if price_volume.get("價格來源"):
        st.warning(f"目前使用{price_volume['價格來源']}。除權息、分割或減資可能造成跳空，請留意量價及高低點判讀。")
    st.caption("漲跌幅比較最新一期與前一期收盤價；量能倍數＝最新成交量 ÷ 包含當期的五期平均成交量。最新週線或月線可能尚未收盤，量價及判讀會變動。")
    change_col, cumulative_col, volume_col = st.columns(3)
    change_col.metric("單期漲跌幅", fmt(price_volume["single_pct"], "%"))
    cumulative_col.metric("波段累積漲跌幅", fmt(price_volume["cum_pct"], "%"))
    volume_col.metric("量能倍數", fmt(price_volume["vol_ratio"], " 倍"))
    st.write(price_volume["truth_label"])
    truth_detail = price_volume["truth_detail"]
    if truth_detail.startswith("已連續") and "，單期" in truth_detail:
        truth_detail = "單期" + truth_detail.split("，單期", 1)[1]
    st.info(truth_detail)
    st.caption("量價訊號只能描述價格與成交量變化，無法證實資金意圖或保證未來走勢。")
    st.markdown("##### 高點回落與跌破前低")
    period_counts = {"最近 5 期": 5, "最近 10 期": 10, "最近 20 期": 20, "最近 60 期": 60}
    all_ohlcv = price_volume["K線資料"]
    period_count = period_counts.get(display_periods)
    ohlcv = all_ohlcv.tail(period_count) if period_count else all_ohlcv
    swing = analyzer._swing_context(ohlcv, lookback=len(ohlcv)) if not ohlcv.empty else {}
    peak_col, break_col = st.columns(2)
    unit = price_volume["streak_unit"]
    if swing.get("peak_date") is not None:
        peak_day = swing["peak_date"].strftime("%Y-%m-%d")
        money_card(peak_col, "近期高點", fmt(swing["peak_price"]), market_currency)
        peak_col.write(f"高點 K 棒日期：**{peak_day}**")
        peak_col.caption(f"最新收盤相對高點 {fmt(swing['peak_decline_pct'], '%')}。")
        if swing["break_date"] is not None:
            break_day = swing["break_date"].strftime("%Y-%m-%d")
            break_elapsed = swing["break_periods_elapsed"]
            break_col.metric("高點後首次跌破前低", "本期" if break_elapsed == 0 else f"{break_elapsed} {unit}前",
                             help="高點之後，每一期最低價與前一期最低價比較；首次低於前一期最低價即標記，非收盤跌破。")
            break_col.caption(f"跌破所在 K 棒日期 {break_day}；前一期最低價 {fmt(swing['break_low'])}（{market_currency or '幣別未提供'}）。")
        else:
            break_col.metric("高點後首次跌破前低", "尚未出現")
    else:
        peak_col.metric("近期高點", "—")
        break_col.metric("高點後首次跌破前低", "—")
    st.caption("週線與月線日期是 K 棒期間起始日，不代表高點或跌破發生的實際交易日；最新一期可能尚未完成。前低在此指前一根 K 棒的最低價。")
    if not ohlcv.empty:
        ohlcv = ohlcv.copy()
        price_factor, chart_price_unit = magnitude_scale(ohlcv["High"])
        for column in ("Open", "High", "Low", "Close", "MA5", "MA20"):
            ohlcv[column] = ohlcv[column] / price_factor
        volume_factor, chart_volume_unit = magnitude_scale(ohlcv["Volume"])
        ohlcv["Volume"] = ohlcv["Volume"] / volume_factor
        ohlcv["Vol_MA5"] = ohlcv["Vol_MA5"] / volume_factor
        st.caption(f"圖表與高點分析範圍：{display_periods}，共 {len(ohlcv)} 期。均線仍以前面的完整歷史資料計算。")
        fig_pv = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                               row_heights=[0.7, 0.3], subplot_titles=(f"{timeframe} K 線與均線", "成交量與五期均量"))
        fig_pv.add_trace(go.Candlestick(x=ohlcv.index, open=ohlcv["Open"], high=ohlcv["High"],
                                        low=ohlcv["Low"], close=ohlcv["Close"], name="K 線"), row=1, col=1)
        for column, color in [("MA5", "#FFC857"), ("MA20", "#61A5FA")]:
            fig_pv.add_trace(go.Scatter(x=ohlcv.index, y=ohlcv[column], name=column, line={"color": color}), row=1, col=1)
        fig_pv.add_trace(go.Bar(x=ohlcv.index, y=ohlcv["Volume"], name="成交量", marker_color="#00D4AA"), row=2, col=1)
        fig_pv.add_trace(go.Scatter(x=ohlcv.index, y=ohlcv["Vol_MA5"], name="五期均量", line={"color": "#FFC857"}), row=2, col=1)
        fig_pv.update_layout(template="plotly_dark", height=650, xaxis_rangeslider_visible=False, hovermode="x unified")
        fig_pv.update_yaxes(title_text=money_label("價格", chart_price_unit, market_currency), row=1, col=1)
        fig_pv.update_yaxes(title_text=f"成交量（{chart_volume_unit}）" if chart_volume_unit else "成交量", row=2, col=1)
        st.plotly_chart(fig_pv, use_container_width=True)
