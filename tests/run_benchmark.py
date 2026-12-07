"""Run all Kensho-style questions through Streamlit, Gemini, and the event-study engine."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import date, time
import json
import os
from pathlib import Path
import re
import sys
from time import sleep
from unittest.mock import patch

import httpx2
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import event_query
import event_study


DEFAULT_INTENT = {
    "target_tickers": [], "benchmark_ticker": None, "event_ticker": None, "event_category": None,
    "inferred_event_dates": [], "est_start": -120, "est_end": -11, "evt_start": -5, "evt_end": 10,
    "horizons": [1, 5, 20], "sample_limit": 10, "start_year": None, "end_year": None, "after_hours": None,
    "rate_change_bps": None, "action_kind": None, "confidence": "high", "clarification_needed": False,
    "clarification_message": None, "unsupported_conditions": [], "universe_category": None,
    "universe_region": None, "universe_size": 10, "universe_page": 1, "market_conditions": [],
    "calendar_days": None,
}
CALENDAR = pd.bdate_range("2020-01-02", "2026-11-30").difference(
    pd.to_datetime(["2024-09-02", "2025-01-20"])
)
OIL_DOWN = {"2024-11-08": -0.009, "2025-09-18": -0.025, "2025-12-11": -0.009}
VIX_SHOCKS = {"2024-08-02", "2024-09-06", "2024-12-18"}
DIVIDEND_FIXTURES = {
    "0050.TW": {"2024-07-16", "2025-07-21"},
    "2317.TW": {"2024-07-02", "2025-07-02"},
}


def load_api_key() -> str | None:
    load_dotenv(ROOT / ".env", override=False, interpolate=False, encoding="utf-8-sig")
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if value := os.getenv(name, "").strip():
            return value
    return None


def fixture_history(ticker: str, start: date) -> pd.DataFrame:
    dates = CALENDAR.strftime("%Y-%m-%d")
    steps = np.arange(len(CALENDAR), dtype=float)
    phase = sum(map(ord, ticker)) % 17 / 7
    daily_returns = 0.0003 + (0.003 + phase / 1000) * np.sin(steps * 0.31 + phase)
    daily_returns += 0.0013 * np.cos(steps * (0.11 + phase / 100))
    prices = 100 * np.cumprod(1 + daily_returns)
    if ticker == "CL=F":
        prices = 80 * np.cumprod([1 + OIL_DOWN.get(day, 0.002) for day in dates])
    elif ticker == "^VIX":
        prices = 16 * np.cumprod([1.25 if day in VIX_SHOCKS else 0.999 for day in dates])
    elif ticker == "^TNX":
        prices = 3.5 + np.cumsum([0.15 if day == "2025-09-18" else 0.0001 for day in dates])
    dividends = np.where(dates.isin(DIVIDEND_FIXTURES.get(ticker, set())), 1.5, 0.0)
    unadjusted = prices * np.where(CALENDAR < pd.Timestamp("2025-01-02"), 2, 1)
    frame = pd.DataFrame({"Close": unadjusted, "Adj Close": prices, "Dividends": dividends}, index=CALENDAR)
    if ticker in {"CL=F", "^VIX", "^TNX"}:
        frame["Close"] = prices
    domestic = ticker.endswith((".TW", ".TWO")) or ticker == "^TWII"
    frame.attrs.update(
        timezone="Asia/Taipei" if domestic else "America/New_York",
        regular_close=time(13, 30) if domestic else time(16),
        exchange="TAI" if domestic else "PCX",
        currency="TWD" if domestic else "USD",
    )
    return frame.loc[pd.Timestamp(start):]


def replay_client(intent, question):
    """Simulate Gemini's HTTP response while exercising the real SDK and Pydantic schema."""
    original = event_query.genai.Client
    count = 0

    def reply(request):
        nonlocal count
        count += 1
        request_body = json.loads(request.content)
        config = request_body["generationConfig"]
        assert config["responseMimeType"] == "application/json"
        schema = config["responseJsonSchema"]
        assert schema["properties"]["target_tickers"]["type"] == "array"
        assert "market_conditions" in schema["properties"]
        assert event_query.EventIntent.model_validate(intent)
        assert any(question in part.get("text", "") for item in request_body["contents"] for part in item["parts"])
        return httpx2.Response(200, json={"candidates": [
            {"content": {"role": "model", "parts": [{"text": json.dumps(intent, ensure_ascii=False)}]}, "finishReason": "STOP"}
        ]})

    def factory(**kwargs):
        client = httpx2.Client(transport=httpx2.MockTransport(reply))
        return original(api_key=kwargs["api_key"], vertexai=False, http_options=event_query.types.HttpOptions(
            httpx_client=client, retry_options=event_query.types.HttpRetryOptions(attempts=1),
        ))

    return patch.object(event_query.genai, "Client", side_effect=factory), lambda: count


def oracle_returns(ticker, benchmark, days, *, after_close, window, estimate):
    """Independent closed-form OLS, using raw numpy price vectors and trading positions."""
    prices = fixture_history(ticker, CALENDAR[0].date())["Adj Close"].to_numpy()
    index_prices = fixture_history(benchmark, CALENDAR[0].date())["Adj Close"].to_numpy()
    stock = np.diff(prices) / prices[:-1]
    market = np.diff(index_prices) / index_prices[:-1]
    sessions = CALENDAR.to_numpy(dtype="datetime64[D]")
    estimate_offsets = np.arange(estimate[0], estimate[1] + 1)
    event_offsets = np.arange(window[0], window[1] + 1)
    answer = {}
    for day in days:
        d = np.datetime64(day, "D")
        positions = np.flatnonzero(sessions > d if after_close else sessions >= d)
        event_index = positions[0]
        training = event_index + estimate_offsets - 1
        outcomes = event_index + event_offsets - 1
        market_centered = market[training] - market[training].mean()
        stock_centered = stock[training] - stock[training].mean()
        beta = np.dot(market_centered, stock_centered) / np.dot(market_centered, market_centered)
        alpha = stock[training].mean() - beta * market[training].mean()
        ar = (stock[outcomes] - alpha - beta * market[outcomes]) * 100
        answer[day] = (sessions[event_index], ar)
    return answer


def check_case(app, case):
    expected = case["expected"]
    turn = app.session_state["event_chat_turn"]
    if expected.get("clarification"):
        assert turn.get("message") and turn["result"] is None and not turn["diagnostics"], turn.get("message")
        # A clarification should describe the unsupported request and render directions.
        assert any(item.label == "支援的事件與問法" for item in app.expander)
        assert app.session_state.get("event_chat_context", (None, ()))[0] is None
        return "友善引導，無行情請求"

    assert turn["result"] is not None, f"{turn.get('message', 'no result')} {turn.get('diagnostics', ())}"
    query, (frame, excluded, missing, window, reports), _ = turn["result"]
    parsed = {
        "tickers": list(query.tickers), "benchmark": query.benchmark_ticker, "event": query.event_type,
        "conditions": [[c.ticker, c.operator, c.threshold, c.lookback_days] for c in query.market_conditions],
        "window": list(window), "horizons": list(query.horizons), "rate_change_bps": query.rate_change_bps,
        "calendar_days": query.calendar_days,
    }
    for field, value in parsed.items():
        if field in expected:
            assert value == expected[field], f"{field}: expected={expected[field]!r}, actual={value!r}"
    assert query.est_window == (-120, -11), f"Unexpected estimation window: {query.est_window}"
    assert not frame.empty and excluded.empty and not missing, f"missing={missing}, excluded={len(excluded)}"
    assert set(frame["代號"]) == set(expected["tickers"])
    assert np.isfinite(frame.select_dtypes(include="number").to_numpy()).all()

    audits = []
    for raw, matched, selected, audit in reports.values():
        assert 0 <= selected <= matched <= raw and len(audit) == raw
        assert int(audit["符合條件"].sum()) == matched
        if "raw_count" in expected:
            assert raw == expected["raw_count"], f"raw count {raw}"
        if "filtered_count" in expected:
            assert matched == expected["filtered_count"], f"filtered count {matched}"
        assert set(audit.loc[audit["符合條件"], "事件日期"].map(str)) == set(expected["dates"])
        audits.append(f"{raw}→{matched}")

    stats = next(table.value for table in app.dataframe if "t_AAR" in table.value.columns)
    assert np.isfinite(stats[["N", "AAR (%)", "CAAR (%)", "Win Rate AR (%)", "Win Rate CAR (%)"]].to_numpy()).all()
    inferential = ["t_AAR", "p_AAR", "t_CAAR", "p_CAAR"]
    assert not np.isinf(stats[inferential].to_numpy()).any()
    complete = stats["N"] >= 2
    assert np.isfinite(stats.loc[complete, inferential].to_numpy()).all()
    assert stats.loc[complete, ["p_AAR", "p_CAAR"]].ge(0).all().all()
    assert stats.loc[complete, ["p_AAR", "p_CAAR"]].le(1).all().all()
    serialized = json.loads(stats.loc[~complete, inferential].to_json(orient="records"))
    assert all(value is None for row in serialized for value in row.values())

    n_by_ticker, largest_error = [], 0.0
    for ticker, rows in frame.groupby("代號"):
        event_days = expected["dates_by_ticker"][ticker] if "dates_by_ticker" in expected else expected["dates"]
        assert set(rows["事件日期"].map(str)) == set(event_days)
        ticker_summary = stats.loc[stats["代號"].eq(ticker)].sort_values("相對交易日")
        assert ticker_summary.N.eq(len(event_days)).all()
        n_by_ticker.append(f"{ticker} N={len(event_days)}")
        if expected.get("oracle"):
            reference = oracle_returns(ticker, expected["benchmark"], sorted(event_days),
                                       after_close=expected.get("after_close", False),
                                       window=tuple(expected["window"]), estimate=(-120, -11))
            all_ar = []
            for day, (event_day, ar) in reference.items():
                actual = rows.loc[rows["事件日期"].map(str).eq(day)].sort_values("相對交易日")
                assert actual["有效事件日 (t=0)"].map(str).eq(str(event_day)).all(), f"{day}: wrong t=0"
                largest_error = max(largest_error, float(np.max(np.abs(actual["AR (%)"].to_numpy() - ar))))
                all_ar.append(ar)
            matrix = np.stack(all_ar)
            aar = matrix.mean(axis=0)
            caar = matrix.cumsum(axis=1).mean(axis=0)
            largest_error = max(largest_error, float(np.max(np.abs(ticker_summary["AAR (%)"] - aar))),
                                float(np.max(np.abs(ticker_summary["CAAR (%)"] - caar))))
            assert largest_error < 1e-6, f"Oracle absolute error {largest_error:g}"

    if expected.get("low_sample"):
        assert stats.N.eq(1).all()
        assert any("樣本不足" in item.value for item in app.warning)
    figure = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert {trace["name"] for trace in figure["data"]} == set(expected["tickers"])
    if expected.get("oracle"):
        n_by_ticker.append(f"Oracle max abs error={largest_error:.2e}")
    return "｜".join([*n_by_ticker, *audits])


def parse_with_backoff(parse, *, case_id, retries, delay, args, kwargs):
    for attempt in range(retries + 1):
        try:
            return parse(*args, **kwargs)
        except event_query.GeminiRequestError as error:
            retryable = [
                (detail, match[1]) for detail in error.details
                if (match := re.search(r"\bHTTP (429|502|503|504)\b", detail))
            ]
            if not retryable or attempt == retries:
                raise
            retry_hints = [
                float(seconds) for detail, _ in retryable
                for seconds in re.findall(r"retry in (\d+(?:\.\d+)?)\s*s", detail, flags=re.I)
            ]
            wait = min(60.0, max(8.0, delay) * (2 ** attempt))
            wait = max(wait, min(max(retry_hints, default=0) + 1, 60.0))
            statuses = "/".join(sorted({status for _, status in retryable}))
            print(f"RETRY {case_id}｜Gemini HTTP {statuses}，等候 {wait:.0f} 秒後重試", flush=True)
            sleep(wait)


def run_case(case, fixture_day, api_key, *, retries=0, delay=4.0):
    intent = {**DEFAULT_INTENT, **case["replay"]}
    transport, count = replay_client(intent, case["question"]) if not api_key else (nullcontext(), None)
    parse = event_query.request_intent
    parsed_responses = []

    def capture_parse(*args, **kwargs):
        response = parse_with_backoff(
            parse, case_id=case["id"], retries=retries, delay=delay, args=args, kwargs=kwargs,
        )
        parsed_responses.append(response[0])
        return response

    with transport, patch.object(event_study, "load_daily_history", side_effect=fixture_history) as history, (
        patch.object(event_study, "current_research_date", return_value=fixture_day)
    ), patch.object(event_query, "request_intent", side_effect=capture_parse) as parser:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=95 + 150 * retries)
        app.session_state["app_mode"] = "事件研究"
        app.secrets["GEMINI_API_KEY"] = api_key or "benchmark-replay"
        app.run()
        assert not app.exception, app.exception
        app.main.text_input[0].set_value(case["question"])
        next(button for button in app.button if button.label == "搜尋").click().run()
        assert not app.exception, app.exception
        assert parser.call_count == 1, "Expected one semantic request"
        if count:
            assert count() == 1, "The replay must exercise one SDK request"
        if case["expected"].get("clarification"):
            assert not history.called, "An unsupported question should not fetch quotes"
            turn = app.session_state["event_chat_turn"]
            assert parsed_responses, f"{turn.get('message', 'No Gemini response')} {turn.get('diagnostics', ())}"
            parsed = parsed_responses[0]
            assert parsed["confidence"] == "low" and parsed["clarification_needed"]
            assert not parsed["target_tickers"] and not parsed["market_conditions"]
            assert parsed["benchmark_ticker"] is None and parsed["event_category"] is None
        try:
            return check_case(app, case)
        except AssertionError as error:
            if not parsed_responses:
                raise
            fields = ("target_tickers", "benchmark_ticker", "event_category", "market_conditions", "horizons",
                      "evt_start", "evt_end", "calendar_days", "rate_change_bps", "confidence",
                      "start_year", "end_year", "after_hours", "clarification_needed", "unsupported_conditions")
            diagnostics = {name: parsed_responses[0].get(name) for name in fields}
            raise AssertionError(f"{error}｜Gemini 欄位 {json.dumps(diagnostics, ensure_ascii=False)}") from None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true", help="Force offline Gemini response replay.")
    modes.add_argument("--live", action="store_true", help="Require a real Gemini key; prices are still deterministic.")
    cli.add_argument("--case", metavar="ID", help="Run just one failing or targeted case.")
    cli.add_argument("--delay", type=float, default=4.0, help="Seconds between live cases (default 4).")
    cli.add_argument("--rate-retries", type=int, default=2,
                     help="Maximum additional attempts after rate limits or gateway outages (default 2).")
    args = cli.parse_args()
    if not 0 <= args.delay <= 60 or not 0 <= args.rate_retries <= 5:
        cli.error("--delay must be 0..60 seconds and --rate-retries must be 0..5")
    suite = json.loads(Path(__file__).with_name("kensho_benchmark_cases.json").read_text())
    cases = [case for case in suite["cases"] if not args.case or case["id"] == args.case]
    if not cases:
        cli.error("Unknown case ID")
    key = None if args.replay else load_api_key()
    if args.live and not key:
        cli.error("No Gemini key found in the environment or project .env")
    print(f"Parser: {'Gemini API' if key else 'SDK replay'} | Prices: deterministic fixture", flush=True)
    failed = 0
    for index, case in enumerate(cases):
        if key and index:
            sleep(args.delay)
        try:
            info = run_case(case, date.fromisoformat(suite["fixture_date"]), key,
                            retries=args.rate_retries if key else 0, delay=args.delay)
            print(f"PASS {case['id']} {case['title']}｜{info}", flush=True)
        except Exception as error:
            failed += 1
            diagnostic = str(error).replace(key, "[redacted]") if key else str(error)
            print(f"FAIL {case['id']} {case['title']}｜{type(error).__name__}: {diagnostic}", flush=True)
    print(f"Result: {len(cases) - failed}/{len(cases)} PASS", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
