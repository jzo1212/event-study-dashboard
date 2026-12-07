"""資料取得與情緒分析工具。"""
from __future__ import annotations

from datetime import datetime
import logging
import math
from urllib.parse import quote_plus

import feedparser
import pandas as pd
import requests
import yfinance as yf

import taiwan_data


logger = logging.getLogger(__name__)
FINANCIAL_COLUMNS = [
    "代號", "年份", "季度", "單季營收(億)", "毛利率(%)", "營業利益率(%)", "本益比", "殖利率(%)",
]


def historical_fair_pe(ticker: str) -> dict:
    """以已結束會計年度的期末未調整股價及年度 EPS 估算歷史 PE 中位數。"""
    result = {"fair_pe": None, "samples": [], "message": "歷史資料不足，使用預設 18 倍。"}
    try:
        stock = yf.Ticker(ticker)
        annual = stock.financials
        history = stock.history(period="6y", interval="1d", auto_adjust=False)
        if annual is None or annual.empty or history is None or history.empty or "Close" not in history:
            return result
        eps_name = next((name for name in ("Diluted EPS", "Basic EPS") if name in annual.index), None)
        if eps_name is None:
            return result
        prices = history["Close"].copy()
        prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
        prices = pd.to_numeric(prices, errors="coerce").dropna().sort_index()
        if prices.empty:
            return result
        samples = []
        today = pd.Timestamp.now().normalize()
        for column in annual.columns:
            date = pd.Timestamp(column)
            if date.tzinfo is not None:
                date = date.tz_localize(None)
            date = date.normalize()
            if date >= today or date < today - pd.DateOffset(years=5):
                continue
            eps = pd.to_numeric(annual.loc[eps_name, column], errors="coerce")
            eligible = prices.loc[:date]
            if pd.isna(eps) or not math.isfinite(float(eps)) or eps <= 0 or eligible.empty:
                continue
            price_date = eligible.index[-1]
            if (date - price_date).days > 7:
                continue
            price = float(eligible.iloc[-1])
            pe = price / float(eps)
            if math.isfinite(pe) and pe > 0:
                samples.append({"年度結束日": date.strftime("%Y-%m-%d"), "股價日期": price_date.strftime("%Y-%m-%d"),
                                "收盤價": price, "年度EPS": float(eps), "估算本益比": pe})
        if samples:
            result.update({"fair_pe": float(pd.Series([item["估算本益比"] for item in samples]).median()),
                           "samples": samples, "message": f"依 {len(samples)} 個年度樣本的估算本益比中位數。"})
        return result
    except Exception:
        return result


def _swing_context(data: pd.DataFrame, lookback: int = 20) -> dict:
    """尋找近 20 期最高價，及高點之後首次跌破前一期最低價的日期。"""
    output = {"peak_date": None, "peak_price": None, "peak_periods_elapsed": None,
              "peak_decline_pct": None, "break_date": None, "break_low": None,
              "break_periods_elapsed": None}
    if data.empty or not {"High", "Low", "Close"}.issubset(data.columns):
        return output
    recent = data.tail(lookback)
    valid_high = recent["High"].where(recent["High"] > 0).dropna()
    if valid_high.empty:
        return output
    peak_pos = len(data) - len(recent) + int(recent["High"].to_numpy().argmax()) if recent["High"].notna().all() else None
    if peak_pos is None:
        peak_pos = len(data) - len(recent) + int(recent["High"].fillna(float("-inf")).to_numpy().argmax())
    peak_price = float(data["High"].iloc[peak_pos])
    output.update({"peak_date": data.index[peak_pos], "peak_price": peak_price,
                   "peak_periods_elapsed": len(data) - 1 - peak_pos})
    latest = data["Close"].iloc[-1]
    if pd.notna(latest) and latest > 0:
        output["peak_decline_pct"] = (float(latest) / peak_price - 1) * 100
    for i in range(peak_pos + 1, len(data)):
        low, prior_low = data["Low"].iloc[i], data["Low"].iloc[i - 1]
        if pd.notna(low) and pd.notna(prior_low) and low > 0 and prior_low > 0 and low < prior_low:
            output.update({"break_date": data.index[i], "break_low": float(prior_low),
                           "break_periods_elapsed": len(data) - 1 - i})
            break
    return output


def _bounded_number(value, minimum=-math.inf, maximum=math.inf):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and minimum <= number <= maximum else None


def calculate_action_ratio(valuation_status, gross_margin, op_margin, sentiment_score,
                           truth_label, position_status="空手觀望", risk_level="穩健型",
                           *, conditions=None) -> dict:
    """依有效訊號估算情境分數，再套用可選的交易與資金限制。"""
    unavailable = {"potential_score": None, "potential_level": "資料不足", "buy_pct": None,
                   "sell_pct": None, "coverage_pct": 0, "buy_amount": None}
    risk_factor = {"保守型": 0.5, "穩健型": 0.75, "積極型": 1.0}.get(risk_level)
    if position_status not in ("空手觀望", "已持有部位") or risk_factor is None:
        return {**unavailable, "ratio_reason": "持倉狀態或風險偏好無效。"}

    gross = _bounded_number(gross_margin)
    operating = _bounded_number(op_margin)
    sentiment = _bounded_number(sentiment_score, 0, 100)
    valuation = valuation_status if isinstance(valuation_status, str) else ""
    truth = truth_label if isinstance(truth_label, str) else ""
    value_points = None
    if "合理區間" in valuation:
        value_points = 13
    elif "低估" in valuation and "高估" not in valuation:
        value_points = 25
    elif "高估" in valuation and "低估" not in valuation:
        value_points = 0
    volume_points = None
    if "無量拉盤" in truth or "帶量下殺" in truth:
        volume_points = 0
    elif "真實買盤" in truth:
        volume_points = 15
    elif any(word in truth for word in ("溫和緩漲", "溫和下跌", "量縮下跌", "盤整")):
        volume_points = 7.5

    signals = [
        ("估值", value_points, 25),
        ("毛利率", min(20, max(0, gross * 0.4)) if gross is not None else None, 20),
        ("營業利益率", min(15, max(0, operating * 0.5)) if operating is not None else None, 15),
        ("綜合情緒", sentiment / 4 if sentiment is not None else None, 25),
        ("量價", volume_points, 15),
    ]
    missing = [label for label, points, _ in signals if points is None]
    used = [(label, points, weight) for label, points, weight in signals if points is not None]
    coverage = sum(weight for _, _, weight in used)
    conditions = conditions or {}
    for key, label in (("order_imbalance_pct", "委買委賣"), ("institutional_net_pct", "法人籌碼")):
        flow = _bounded_number(conditions.get(key), -100, 100)
        if flow is not None:
            used.append((label, (flow + 100) / 40, 5))
    if not used:
        return {**unavailable, "ratio_reason": "目前沒有可用的評分訊號。缺少" + "、".join(missing) + "。"}

    weight = sum(weight for _, _, weight in used)
    raw_score = 100 * sum(points for _, points, _ in used) / weight
    # 部分資料的分數向中性 50 收斂，避免一項訊號被放大成結論。
    confidence = min(1, weight / 100)
    score = round(50 + (raw_score - 50) * confidence, 1)
    level = "高潛力" if score >= 75 else "中性偏多" if score >= 60 else "觀望" if score >= 40 else "高風險"
    buy = max(0, (score - 40) / 60) * 100 * risk_factor * confidence if position_status == "空手觀望" else 0
    sell = max(0, (60 - score) / 60) * 100 * (1.5 - risk_factor) * confidence if position_status == "已持有部位" else 0

    adjustments = []
    cost = _bounded_number(conditions.get("trade_cost_pct"), 0, 100)
    if cost is not None:
        buy, sell = max(0, buy - cost), max(0, sell - cost)
        adjustments.append(f"交易成本各扣 {cost:g} 個百分點")
    loss = _bounded_number(conditions.get("max_loss_pct"), 0, 100)
    if loss is not None:
        buy = min(buy, loss)
        adjustments.append(f"可承受損失將買進上限設為 {loss:g}%（以投入部位全損估算）")
    horizon = _bounded_number(conditions.get("investment_months"), 0)
    if horizon is not None:
        buy *= min(1, horizon / 12)
        adjustments.append(f"期限 {horizon:g} 個月，買進比例乘以 {min(1, horizon / 12):.0%}")
    exposure = _bounded_number(conditions.get("related_assets_pct"), 0, 100)
    if exposure is not None:
        buy *= 1 - exposure / 100
        adjustments.append(f"同類資產占比 {exposure:g}%，下調新增配置")
    liquidity = _bounded_number(conditions.get("liquidity_cap_pct"), 0, 100)
    if liquidity is not None:
        buy, sell = min(buy, liquidity), min(sell, liquidity)
        adjustments.append(f"流動性限制單次執行上限為 {liquidity:g}%")
    income = _bounded_number(conditions.get("monthly_income"), 0)
    capital = _bounded_number(conditions.get("available_capital"), 0)
    budget = capital if capital is not None else income
    if income is not None and capital is not None:
        buy = min(buy, min(income, capital) / capital * 100) if capital else 0
        adjustments.append("買進金額以每月可支配收入為上限")
    elif income is not None:
        adjustments.append("以每月可支配收入為可投入資金")
    if budget == 0:
        buy = 0
    buy_amount = budget * (buy / 100) if budget is not None and position_status == "空手觀望" else None

    details = "、".join(f"{label} {points:g}/{weight}" for label, points, weight in used)
    reason = f"納入{details}。原始資料覆蓋 {coverage}%。"
    if missing:
        reason += "目前缺少" + "、".join(missing) + "。部分資料的分數向中性靠攏，並縮小買賣比例。"
    if adjustments:
        reason += "已套用：" + "、".join(adjustments) + "。"
    reason += "買進比例以可投入資金為分母，賣出比例以現有持股為分母。這是規則式情境試算。"
    return {"potential_score": score, "potential_level": level, "buy_pct": round(buy, 2), "sell_pct": round(sell, 2),
            "coverage_pct": coverage, "buy_amount": buy_amount, "ratio_reason": reason}


def analyze_price_volume_truth(ticker, timeframe="日線") -> dict:
    """比較最新收盤價與前一期，以及最新成交量與包含當期的五期均量。"""
    settings = {"日線": ("6mo", "1d"), "週線": ("2y", "1wk"), "月線": ("5y", "1mo")}
    empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "MA5", "MA20", "Vol_MA5"])
    result = {"K線資料": empty, "價格漲跌幅(%)": None, "量能倍數": None,
              "診斷標籤": "⚪ 資料不足，無法診斷", "白話解析": "需要至少五期有效成交量和兩期有效收盤價才能判讀。",
              "single_pct": None, "streak_count": None, "streak_type": None,
              "streak_unit": {"日線": "天", "週線": "週", "月線": "個月"}.get(timeframe),
              "cum_pct": None, "vol_ratio": None,
              "truth_label": "⚪ 資料不足，無法診斷", "truth_detail": "需要至少五期有效成交量和兩期有效收盤價才能判讀。",
              "swing": _swing_context(empty)}
    if timeframe not in settings:
        result["白話解析"] = "不支援此週期，請選擇日線、週線或月線。"
        result["truth_detail"] = result["白話解析"]
        return result
    if not isinstance(ticker, str) or not ticker.strip():
        result["白話解析"] = "請提供有效的股票代號。"
        result["truth_detail"] = result["白話解析"]
        return result
    period, interval = settings[timeframe]
    try:
        history = yf.Ticker(ticker.strip()).history(period=period, interval=interval, auto_adjust=True)
    except Exception as error:
        logger.warning("Yahoo Finance %s %s history failed (%s)", ticker, interval, type(error).__name__)
        history = pd.DataFrame()
    price_columns = {"Open", "High", "Low", "Close", "Volume"}
    if history is None or history.empty or not price_columns.issubset(history.columns):
        span = {"日線": pd.DateOffset(months=6), "週線": pd.DateOffset(years=2), "月線": pd.DateOffset(years=5)}
        start = (pd.Timestamp.now(tz="Asia/Taipei") - span[timeframe]).date().isoformat()
        history = taiwan_data.daily_prices(ticker, start=start)
        if history.empty:
            return result
        if interval != "1d":
            buckets = history.index.to_period("W-SUN" if interval == "1wk" else "M").start_time
            history = history.groupby(buckets).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        result["價格來源"] = "FinMind 未還原權息日行情"
    try:
        data = history.copy().sort_index()
        for column in ("Open", "High", "Low", "Close", "Volume"):
            data[column] = pd.to_numeric(data[column], errors="coerce").replace([float("inf"), float("-inf")], float("nan"))
        data["MA5"] = data["Close"].rolling(5, min_periods=5).mean()
        data["MA20"] = data["Close"].rolling(20, min_periods=20).mean()
        data["Vol_MA5"] = data["Volume"].where(data["Volume"] >= 0).rolling(5, min_periods=5).mean()
        result["K線資料"] = data
        result["swing"] = _swing_context(data)
        if len(data) < 2:
            return result
        previous, latest = data["Close"].iloc[-2], data["Close"].iloc[-1]
        volume, average = data["Volume"].iloc[-1], data["Vol_MA5"].iloc[-1]
        if pd.notna(previous) and pd.notna(latest) and previous > 0 and latest > 0:
            result["價格漲跌幅(%)"] = (float(latest) / float(previous) - 1) * 100
            result["single_pct"] = round(result["價格漲跌幅(%)"], 2)
            direction = "up" if latest > previous else "down" if latest < previous else "flat"
            count = 0
            if direction != "flat":
                closes = data["Close"]
                for i in range(len(closes) - 1, 0, -1):
                    current, prior = closes.iloc[i], closes.iloc[i - 1]
                    if pd.isna(current) or pd.isna(prior) or current <= 0 or prior <= 0:
                        break
                    if (direction == "up" and current > prior) or (direction == "down" and current < prior):
                        count += 1
                    else:
                        break
            result["streak_type"], result["streak_count"] = direction, count
            base = data["Close"].iloc[-1 - count]
            result["cum_pct"] = round((float(latest) / float(base) - 1) * 100, 2) if count else result["single_pct"]
        if pd.notna(volume) and pd.notna(average) and volume >= 0 and average > 0:
            result["量能倍數"] = float(volume) / float(average)
            result["vol_ratio"] = round(result["量能倍數"], 2)
        change, multiple = result["價格漲跌幅(%)"], result["量能倍數"]
        if change is None or multiple is None:
            return result
        direction = result["streak_type"]
        unit = result["streak_unit"]
        if direction != "flat":
            verb = "上漲" if direction == "up" else "下跌"
            summary = (f"已連續{verb} {result['streak_count']} {unit}，單期漲跌幅 {result['single_pct']:+.2f}%，"
                       f"本波段累計 {result['cum_pct']:+.2f}%，量能為五期均量 {multiple:.2f} 倍。")
        else:
            summary = f"最新一期收盤持平，單期及波段漲跌幅 {result['single_pct']:+.2f}%，量能為五期均量 {multiple:.2f} 倍。"
        if direction == "up" and multiple >= 1.2:
            label, explanation = "🟢 真實買盤推升（價漲量增）", "價漲量增顯示交易活絡，可能有較強買盤承接。"
        elif direction == "up" and multiple < 0.8:
            label, explanation = "⚠️ 疑似無量拉盤（價漲量縮背離）", "量能偏低，需留意追價意願不足及後續回落風險；單憑量價不能確認是否刻意拉抬。"
        elif direction == "up":
            label, explanation = "🟡 溫和緩漲（量價平穩）", "量能接近近期平均，可持續觀察後續是否補量。"
        elif direction == "down" and multiple >= 1.2:
            label, explanation = "🔴 帶量下殺（價跌量增）", "成交量放大，顯示賣壓可能較重。"
        elif direction == "down" and multiple < 0.8:
            label, explanation = "🔵 量縮下跌（價跌量縮）", "量能萎縮，可能是低量回檔或惜售整理，仍須觀察後續走勢。"
        elif direction == "down":
            label, explanation = "🟠 溫和下跌（量能平穩）", "量能接近近期平均，可觀察後續價格與成交量是否轉強。"
        else:
            label, explanation = "⚪ 量價盤整觀望", "目前處於狹幅震盪整理區間，等待方向表態。"
        result.update({"診斷標籤": label, "白話解析": summary + explanation,
                       "truth_label": label, "truth_detail": summary + explanation})
        return result
    except Exception:
        result["白話解析"] = "目前無法取得或處理量價資料，請確認代號或稍後重試。"
        result["truth_detail"] = result["白話解析"]
        return result


def evaluate_valuation(current_price, current_pe, fair_pe=18.0) -> dict:
    """以現價及本益比反推 EPS，估算合理價格及相對偏離度。"""
    unavailable = {"隱含EPS": None, "合理股價": None, "估值偏離度(%)": None, "高低估狀態": "無法估值"}
    try:
        price, pe, benchmark = float(current_price), float(current_pe), float(fair_pe)
        if not all(math.isfinite(value) and value > 0 for value in (price, pe, benchmark)):
            return unavailable
        implied_eps = price / pe
        fair_price = implied_eps * benchmark
        if not math.isfinite(fair_price) or fair_price <= 0:
            return unavailable
        deviation = (price - fair_price) / fair_price * 100
        if not math.isfinite(implied_eps) or not math.isfinite(deviation):
            return unavailable
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return unavailable
    status = ("🟢 低估（低於合理價 >15%）" if deviation < -15 and not math.isclose(deviation, -15, abs_tol=1e-10) else
              "🔴 高估（高於合理價 >15%）" if deviation > 15 and not math.isclose(deviation, 15, abs_tol=1e-10) else "🟡 合理區間")
    return {"隱含EPS": implied_eps, "合理股價": fair_price, "估值偏離度(%)": deviation, "高低估狀態": status}


def generate_cross_insight(valuation_status, sentiment_score, gross_margin=None) -> dict:
    """交叉判讀估值和以 0 為中點的情緒分；毛利率保留供未來延伸。"""
    unavailable = {"策略象限標籤": "無法判讀", "白話觀察提醒": "缺少有效的估值狀態或情緒分數，請確認資料後再評估。"}
    try:
        score = float(sentiment_score)
    except (TypeError, ValueError, OverflowError):
        return unavailable
    if not math.isfinite(score) or not isinstance(valuation_status, str):
        return unavailable
    mood = "樂觀" if score >= 30 else "悲觀" if score <= -20 else "中性"
    if "低估" in valuation_status and "高估" not in valuation_status:
        valuation = "低估"
    elif "高估" in valuation_status and "低估" not in valuation_status:
        valuation = "高估"
    elif "合理區間" in valuation_status:
        valuation = "合理區間"
    else:
        return unavailable

    insights = {
        ("低估", "樂觀"): ("💎 黃金擊球區（低估且動能轉強）", "股價低於合理價值，且近期新聞與市場資金偏多，具備安全邊際與反彈契機，適合中長線分批布局。"),
        ("低估", "中性"): ("🌱 價值潛伏區（低估待催化）", "估值處於便宜區間，但市場尚未明顯表態，適合納入觀察名單耐心等待基本面或新聞催化劑。"),
        ("低估", "悲觀"): ("⚠️ 價值陷阱警示（低估但情緒偏空）", "雖然股價便宜，但近期新聞或資金面偏弱，需留意是否為基本面衰退導致的『價值陷阱』，建議等情緒止穩再評估。"),
        ("合理區間", "樂觀"): ("🚀 順勢成長區（合理價且趨勢偏多）", "估值尚在合理範圍且市場氣氛熱絡，若毛利率維持高檔，可沿中長線均線偏多看待。"),
        ("合理區間", "中性"): ("⚖️ 觀望整理區", "目前股價接近合理價值且缺乏強烈多頭動能，建議持續追蹤下一季財報毛利率變化。"),
        ("合理區間", "悲觀"): ("⚖️ 觀望整理區", "目前股價接近合理價值且缺乏強烈多頭動能，建議持續追蹤下一季財報毛利率變化。"),
        ("高估", "樂觀"): ("🔥 情緒過熱警示（高估且追價風險高）", "股價已明顯高於合理價值，市場情緒高度樂觀，雖然短線強勢但中長線安全邊際不足，切忌盲目追高。"),
        ("高估", "中性"): ("🚨 修正風險區（高估且動能轉弱）", "股價偏貴且市場情緒轉弱，面臨估值下修（殺本益比）的雙重風險，中長線宜保守應對。"),
        ("高估", "悲觀"): ("🚨 修正風險區（高估且動能轉弱）", "股價偏貴且市場情緒轉弱，面臨估值下修（殺本益比）的雙重風險，中長線宜保守應對。"),
    }
    label, reminder = insights[(valuation, mood)]
    return {"策略象限標籤": label, "白話觀察提醒": reminder}


def _statement_value(statement: pd.DataFrame, names: list[str], period: pd.Timestamp) -> float | None:
    """在不同版本的 Yahoo 財報欄位名稱中安全取值。"""
    if statement is None or statement.empty or period not in statement.columns:
        return None
    for name in names:
        if name in statement.index:
            value = _bounded_number(statement.loc[name, period])
            if value is not None:
                return value
    return None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator * 100


def market_multiples_from_info(info: dict) -> tuple[float | None, float | None]:
    pe = _bounded_number(info.get("trailingPE"), 0) or _bounded_number(info.get("forwardPE"), 0) or None
    dividend = _bounded_number(info.get("dividendYield"), 0)
    return pe, dividend * 100 if dividend is not None else None


def _market_multiples(stock: yf.Ticker) -> tuple[float | None, float | None]:
    try:
        return market_multiples_from_info(stock.get_info() or {})
    except Exception:
        return None, None


def _period_row(ticker: str, statement: pd.DataFrame, period: pd.Timestamp, pe: float | None,
                dividend_yield: float | None, label: str | None = None) -> dict:
    revenue = _statement_value(statement, ["Total Revenue", "Operating Revenue"], period)
    gross_profit = _statement_value(statement, ["Gross Profit"], period)
    operating_income = _statement_value(statement, ["Operating Income", "Operating Income Loss"], period)
    quarter = label or f"Q{((period.month - 1) // 3) + 1}"
    return {
        "代號": ticker.upper(),
        "年份": int(period.year),
        "季度": quarter,
        "單季營收(億)": revenue / 1e8 if revenue is not None else None,
        "毛利率(%)": _ratio(gross_profit, revenue),
        "營業利益率(%)": _ratio(operating_income, revenue),
        "本益比": pe,
        "殖利率(%)": dividend_yield,
    }


def _financial_rows(stock, ticker, attribute, min_year, pe, dividend_yield, label=None):
    if stock is None:
        return []
    try:
        statement = getattr(stock, attribute)
        if statement is None or statement.empty:
            return []
        rows = []
        for period in statement.columns:
            period = pd.to_datetime(period, errors="coerce")
            if pd.isna(period) or period.year < min_year:
                continue
            row = _period_row(ticker, statement, period, pe, dividend_yield, label)
            if any(row[column] is not None for column in FINANCIAL_COLUMNS[3:6]):
                rows.append(row)
        return rows
    except Exception as error:
        logger.warning("Yahoo Finance %s %s failed (%s)", ticker, attribute, type(error).__name__)
        return []


def fetch_5yr_financials(tickers: list[str] | tuple[str, ...] | str, *, include_market_data: bool = True) -> pd.DataFrame:
    """取得代號近五年季報資料及每年的全年平均。

    優先採用 Yahoo，季報或年報無法取得時可改用台股備援。
    回傳固定欄位及來源資訊，便於區分缺值與備援資料。
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    if not tickers:
        return pd.DataFrame(columns=FINANCIAL_COLUMNS)

    min_year = datetime.now().year - 4
    rows: list[dict] = []
    incomplete = {}
    sources = {}
    for ticker in dict.fromkeys(str(x).strip().upper() for x in tickers if str(x).strip()):
        try:
            stock = yf.Ticker(ticker)
        except Exception as error:
            logger.warning("Yahoo Finance %s initialization failed (%s)", ticker, type(error).__name__)
            stock = None
        pe, dividend_yield = _market_multiples(stock) if include_market_data and stock is not None else (None, None)
        quarterly = _financial_rows(stock, ticker, "quarterly_financials", min_year, pe, dividend_yield)
        annual = _financial_rows(stock, ticker, "financials", min_year, pe, dividend_yield, "全年平均")
        if (not quarterly or not annual) and taiwan_data.stock_code(ticker):
            backup_quarterly, backup_annual = taiwan_data.income_statements(ticker, min_year)
            if not backup_quarterly.empty and (not quarterly or not backup_annual.empty):
                if include_market_data and (pe is None or dividend_yield is None):
                    backup_pe, backup_yield = taiwan_data.recent_valuation(ticker)
                    pe = pe if pe is not None else backup_pe
                    dividend_yield = dividend_yield if dividend_yield is not None else backup_yield
                quarterly = [_period_row(ticker, backup_quarterly, period, pe, dividend_yield) for period in backup_quarterly]
                annual = [_period_row(ticker, backup_annual, period, pe, dividend_yield, "全年平均") for period in backup_annual]
                sources[ticker] = "FinMind"
        missing = [label for label, values in (("季報", quarterly), ("年報", annual)) if not values]
        if missing:
            incomplete[ticker] = missing
        rows.extend(quarterly)
        yearly = {row["年份"]: row for row in annual}
        for row in annual:
            # 用已公布的年報營收計算平均單季營收。
            if row["單季營收(億)"] is not None:
                row["單季營收(億)"] /= 4
        for year in sorted({row["年份"] for row in quarterly}):
            if year in yearly:
                continue
            values = [row for row in quarterly if row["年份"] == year]
            average = {"代號": ticker, "年份": year, "季度": "全年平均", "本益比": pe, "殖利率(%)": dividend_yield}
            for col in FINANCIAL_COLUMNS[3:6]:
                available = [row[col] for row in values if row[col] is not None]
                average[col] = sum(available) / len(available) if available else None
            yearly[year] = average
        rows.extend(yearly.values())

    result = pd.DataFrame(rows, columns=FINANCIAL_COLUMNS)
    order = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "全年平均": 5}
    result["_order"] = result["季度"].map(order).fillna(99)
    result = result.sort_values(["代號", "年份", "_order"]).drop(columns="_order").reset_index(drop=True)
    result.attrs["incomplete_statements"] = incomplete
    result.attrs["financial_sources"] = sources
    return result


def analyze_sentiment(name: str, ticker: str) -> dict:
    """依個股、世界市場、總體經濟及科技新聞與股價計算情緒。"""
    positive = ("上漲", "成長", "創高", "利多", "獲利", "買進", "調升", "擴產", "突破")
    negative = ("下跌", "衰退", "利空", "虧損", "賣出", "調降", "裁員", "風險", "跌停")
    searches = [
        ("個股", f'"{name or ticker}" when:30d'),
        ("全球市場", "全球股市 OR 國際市場 OR 地緣政治 when:7d"),
        ("總體經濟", "全球經濟 OR 央行利率 OR 通膨 when:7d"),
        ("科技", "人工智慧 OR 半導體 OR 科技產業 when:7d"),
    ]
    news = []
    raw_scores = []
    failures = []
    seen = set()
    for category, query in searches:
        try:
            response = requests.get("https://news.google.com/rss/search", params={"q": query, "hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"}, timeout=10)
            response.raise_for_status()
            parsed = feedparser.parse(response.content)
            if parsed.bozo and not parsed.entries:
                raise ValueError("RSS 格式無法解析")
            for entry in parsed.entries:
                title = getattr(entry, "title", "")
                link = getattr(entry, "link", "")
                if not title or (title, link) in seen:
                    continue
                seen.add((title, link))
                # 僅判斷標題，避免 RSS 摘要重複標題造成重複計分。
                score = sum(word in title for word in positive) - sum(word in title for word in negative)
                raw_scores.append(score)
                news.append({"title": title, "link": link, "published": getattr(entry, "published", ""), "score": score, "category": category})
                if sum(item["category"] == category for item in news) >= 6:
                    break
        except (requests.RequestException, ValueError, OSError):
            failures.append(category)
    news_score = max(0, min(100, (sum(raw_scores) / (len(raw_scores) * 2)) * 50 + 50)) if raw_scores else None

    price_score = None
    last_price = ma60 = None
    try:
        history = yf.Ticker(ticker).history(period="6mo", auto_adjust=True)
        if not history.empty:
            closes = pd.to_numeric(history["Close"], errors="coerce")
            closes = closes[(closes > 0) & (closes < math.inf)]
            if not closes.empty:
                last_price = float(closes.iloc[-1])
            if len(closes) >= 20:
                ma60 = float(closes.tail(60).mean())
                price_score = max(0, min(100, 50 + (last_price / ma60 - 1) * 500))
    except Exception:
        pass

    components = [(score, weight) for score, weight in ((news_score, 0.45), (price_score, 0.55)) if score is not None]
    combined = round(sum(score * weight for score, weight in components) / sum(weight for _, weight in components), 1) if components else None
    label = "資料不足" if combined is None else "偏多" if combined >= 60 else "偏空" if combined < 40 else "中性觀望"
    return {
        "綜合情緒分": combined, "判讀標籤": label, "新聞情緒分": round(news_score, 1) if news_score is not None else None,
        "資金分": round(price_score, 1) if price_score is not None else None, "現價": last_price, "60日均線": ma60, "news": news,
        "新聞抓取失敗類別": failures,
    }
