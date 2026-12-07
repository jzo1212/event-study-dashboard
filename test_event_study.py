from datetime import date, time
import unittest

import pandas as pd

from event_study import Event, MarketCondition, filter_market_events


class MarketConditionTests(unittest.TestCase):
    def setUp(self):
        dates = pd.to_datetime(["2024-09-17", "2024-09-18", "2024-09-19", "2024-09-20", "2024-09-23"])
        self.oil = pd.DataFrame({"Close": [100, 95, 90, 94, 88]}, index=dates)
        self.yield_history = pd.DataFrame({"Close": [3.65, 3.60, 3.70, 3.62, 3.70]}, index=dates)
        for history in (self.oil, self.yield_history):
            history.attrs.update(timezone="America/New_York", regular_close=time(16))
        self.oil_down = MarketCondition("CL=F", "<", 0, 1)
        self.yield_up = MarketCondition("^TNX", ">", 0, 1)

    def test_conditions_intersect_and_weekends_use_previous_session(self):
        thursday = Event(date(2024, 9, 19), "有效事件")
        sunday = Event(date(2024, 9, 22), "週末事件")
        passed, audit = filter_market_events(
            [thursday, sunday], (self.oil_down, self.yield_up), {"CL=F": self.oil, "^TNX": self.yield_history}
        )
        self.assertEqual(passed, [thursday])
        self.assertEqual(audit[f"{self.oil_down.label}｜行情日"].iloc[1], date(2024, 9, 20))
        self.assertAlmostEqual(audit[f"{self.yield_up.label}｜觀測值"].iloc[0], 0.10)

    def test_known_announcement_does_not_use_future_close(self):
        event_time = pd.Timestamp("2024-09-19 14:00", tz="America/New_York")
        event = Event(event_time.date(), "盤中公告", timestamp=event_time)
        passed, audit = filter_market_events([event], (self.oil_down,), {"CL=F": self.oil})
        self.assertEqual(passed, [event])
        self.assertEqual(audit[f"{self.oil_down.label}｜行情日"].iloc[0], date(2024, 9, 18))

    def test_equality_and_missing_prices_fail_closed(self):
        event = Event(date(2024, 9, 18), "嚴格小於")
        equal_threshold = MarketCondition("CL=F", "<", -5, 1)
        self.assertEqual(filter_market_events([event], (equal_threshold,), {"CL=F": self.oil})[0], [])
        passed, audit = filter_market_events([event], (self.oil_down,), {"CL=F": pd.DataFrame()})
        self.assertEqual(passed, [])
        self.assertTrue(audit[f"{self.oil_down.label}｜觀測值"].isna().all())

    def test_lookback_is_counted_in_market_sessions(self):
        event = Event(date(2024, 9, 22), "週末事件")
        two_sessions = MarketCondition("CL=F", "<", 0, 2)
        passed, audit = filter_market_events([event], (two_sessions,), {"CL=F": self.oil})
        self.assertEqual(passed, [event])
        self.assertAlmostEqual(audit[f"{two_sessions.label}｜觀測值"].iloc[0], (94 - 95) / 95 * 100)
