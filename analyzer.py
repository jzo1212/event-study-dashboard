"""資料取得與情緒分析工具。"""
from __future__ import annotations

from datetime import datetime
import math
from urllib.parse import quote_plus

import feedparser
import pandas as pd
import requests
import yfinance as yf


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


def calculate_action_ratio(valuation_status, gross_margin, op_margin, sentiment_score,
                           truth_label, position_status="空手觀望", risk_level="穩健型") -> dict:
    """以啟發式規則計算示意比例；情緒分採用本程式的 0～100 分。"""
    missing_note = "尚未納入：個人收入、可承受損失、投資期限、其他資產、成本、流動性，以及即時委買委賣與法人籌碼。"
    unavailable = {"potential_score": None, "potential_level": "資料不足", "buy_pct": None, "sell_pct": None}
    if position_status not in ("空手觀望", "已持有部位") or risk_level not in ("保守型", "穩健型", "積極型"):
        return {**unavailable, "ratio_reason": "持倉狀態或風險偏好無效。" + missing_note}
    values = []
    missing = []
    for label, value in (("毛利率", gross_margin), ("營業利益率", op_margin), ("綜合情緒分", sentiment_score)):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            number = math.nan
        if not math.isfinite(number) or (label == "綜合情緒分" and not 0 <= number <= 100):
            missing.append(label)
        values.append(number)
    gross, operating, sentiment = values
    valuation_status = valuation_status if isinstance(valuation_status, str) else ""
    truth_label = truth_label if isinstance(truth_label, str) else ""
    if "低估" in valuation_status and "高估" not in valuation_status:
        value_score = 25
    elif "高估" in valuation_status and "低估" not in valuation_status:
        value_score = 0
    elif "合理區間" in valuation_status:
        value_score = 13
    else:
        missing.append("有效估值")
    if "無量拉盤" in truth_label or "帶量下殺" in truth_label:
        volume_score = 0
    elif "真實買盤" in truth_label:
        volume_score = 15
    elif any(word in truth_label for word in ("溫和緩漲", "溫和下跌", "量縮下跌", "盤整")):
        volume_score = 7.5
    else:
        missing.append("量價診斷")
    if missing:
        return {**unavailable, "ratio_reason": f"缺少{'、'.join(missing)}，暫時無法計算買賣比例。" + missing_note}
    gross_score = min(20, max(0, gross / 50 * 20))
    op_score = min(15, max(0, operating / 30 * 15))
    sentiment_points = sentiment / 100 * 25
    score = round(value_score + gross_score + op_score + sentiment_points + volume_score, 1)
    level = "高潛力" if score >= 75 else "中性偏多" if score >= 60 else "觀望" if score >= 40 else "高風險"
    risk_factor = {"保守型": 0.5, "穩健型": 0.75, "積極型": 1.0}[risk_level]
    if position_status == "空手觀望":
        buy = round(max(0, (score - 40) / 60) * 100 * risk_factor)
        sell = 0
    else:
        buy = 0
        sell = round(max(0, (60 - score) / 60) * 100 * (1.5 - risk_factor))
    reason = (f"估值 {value_score:g}/25、毛利率 {gross_score:.1f}/20、營益率 {op_score:.1f}/15、"
              f"情緒 {sentiment_points:.1f}/25、量價 {volume_score:g}/15；持倉為{position_status}、風險偏好為{risk_level}。"
              "空手時買進比例以可投入資金為分母；持有時賣出比例以現有持股為分母。"
              "比例是固定規則的情境示意，並非個人化投資建議。" + missing_note)
    return {"potential_score": score, "potential_level": level, "buy_pct": buy, "sell_pct": sell, "ratio_reason": reason}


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
    try:
        period, interval = settings[timeframe]
        history = yf.Ticker(ticker.strip()).history(period=period, interval=interval, auto_adjust=True)
        if history is None or history.empty or not {"Open", "High", "Low", "Close", "Volume"}.issubset(history.columns):
            return result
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
            value = statement.loc[name, period]
            if pd.notna(value):
                return float(value)
    return None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator * 100


def _market_multiples(stock: yf.Ticker) -> tuple[float | None, float | None]:
    try:
        info = stock.get_info()
        pe = info.get("trailingPE") or info.get("forwardPE")
        dividend = info.get("dividendYield")
        return (float(pe) if pe is not None else None,
                float(dividend) * 100 if dividend is not None else None)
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


def fetch_5yr_financials(tickers: list[str] | tuple[str, ...] | str) -> pd.DataFrame:
    """取得代號近五年季報資料及每年的全年平均。

    Yahoo 不保證每支股票都有完整季報；函式會保留可取得資料，並以年報補足
    完全沒有季報的年份，永遠回傳固定欄位的 DataFrame。
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    if not tickers:
        return pd.DataFrame(columns=FINANCIAL_COLUMNS)

    min_year = datetime.now().year - 4
    rows: list[dict] = []
    for ticker in dict.fromkeys(str(x).strip().upper() for x in tickers if str(x).strip()):
        try:
            stock = yf.Ticker(ticker)
            quarterly = stock.quarterly_financials
            annual = stock.financials
            pe, dividend_yield = _market_multiples(stock)
            ticker_rows: list[dict] = []
            if quarterly is not None and not quarterly.empty:
                for period in quarterly.columns:
                    period = pd.Timestamp(period)
                    if period.year >= min_year:
                        ticker_rows.append(_period_row(ticker, quarterly, period, pe, dividend_yield))

            present_years = {row["年份"] for row in ticker_rows}
            if annual is not None and not annual.empty:
                for period in annual.columns:
                    period = pd.Timestamp(period)
                    if period.year >= min_year and period.year not in present_years:
                        # 只有年報時，年營收除以四呈現為單季平均，並清楚標為全年平均。
                        row = _period_row(ticker, annual, period, pe, dividend_yield, "全年平均")
                        if row["單季營收(億)"] is not None:
                            row["單季營收(億)"] /= 4
                        ticker_rows.append(row)

            quarterly_rows = [row for row in ticker_rows if row["季度"].startswith("Q")]
            for year in sorted({row["年份"] for row in quarterly_rows}):
                values = [row for row in quarterly_rows if row["年份"] == year]
                average = {"代號": ticker, "年份": year, "季度": "全年平均"}
                for col in ["單季營收(億)", "毛利率(%)", "營業利益率(%)"]:
                    series = pd.Series([row[col] for row in values], dtype="float64").dropna()
                    average[col] = series.mean() if not series.empty else None
                average["本益比"], average["殖利率(%)"] = pe, dividend_yield
                ticker_rows.append(average)
            rows.extend(ticker_rows)
        except Exception:
            # 單一股票故障不影響其他代號或 UI；空表由呼叫端提示。
            continue

    result = pd.DataFrame(rows, columns=FINANCIAL_COLUMNS)
    if result.empty:
        return result
    order = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "全年平均": 5}
    result["_order"] = result["季度"].map(order).fillna(99)
    return result.sort_values(["代號", "年份", "_order"]).drop(columns="_order").reset_index(drop=True)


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

    price_score = 50.0
    last_price = ma60 = None
    try:
        history = yf.Ticker(ticker).history(period="6mo", auto_adjust=True)
        if not history.empty:
            last_price = float(history["Close"].iloc[-1])
        if len(history) >= 20:
            ma60 = float(history["Close"].rolling(60, min_periods=20).mean().iloc[-1])
            price_score = max(0, min(100, 50 + ((last_price / ma60 - 1) * 500))) if ma60 else 50.0
    except Exception:
        pass

    combined = round(news_score * 0.45 + price_score * 0.55, 1) if news_score is not None else None
    label = "資料不足" if combined is None else "偏多" if combined >= 60 else "偏空" if combined < 40 else "中性觀望"
    return {
        "綜合情緒分": combined, "判讀標籤": label, "新聞情緒分": round(news_score, 1) if news_score is not None else None,
        "資金分": round(price_score, 1), "現價": last_price, "60日均線": ma60, "news": news,
        "新聞抓取失敗類別": failures,
    }
