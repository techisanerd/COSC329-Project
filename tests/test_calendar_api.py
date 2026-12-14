import datetime
import unittest
from unittest.mock import MagicMock, patch

import calendarAPI


class CalendarApiTests(unittest.TestCase):
    @patch.object(calendarAPI, "get_credentials", return_value=object())
    @patch.object(calendarAPI, "build")
    def test_add_event_builds_expected_event(self, build, get_credentials):
        created_event = {"id": "event-123"}
        service = MagicMock()
        service.events.return_value.insert.return_value.execute.return_value = created_event
        build.return_value = service
        event_date = datetime.date(2026, 11, 15)

        result = calendarAPI.add_event(
            "EVENING", 1.5, summary="Study session", date=event_date
        )

        self.assertEqual(result, created_event)
        build.assert_called_once_with(
            "calendar", "v3", credentials=get_credentials.return_value
        )
        insert = service.events.return_value.insert
        self.assertEqual(insert.call_args.kwargs["calendarId"], "primary")
        event = insert.call_args.kwargs["body"]
        self.assertEqual(event["summary"], "Study session")

        start = datetime.datetime.fromisoformat(event["start"]["dateTime"])
        end = datetime.datetime.fromisoformat(event["end"]["dateTime"])
        self.assertEqual(start.date(), event_date)
        self.assertEqual(start.hour, calendarAPI.TIME_SLOTS["evening"])
        self.assertEqual(end - start, datetime.timedelta(hours=1.5))
        self.assertIsNotNone(start.utcoffset())

    @patch.object(calendarAPI, "get_credentials")
    @patch.object(calendarAPI, "build")
    def test_invalid_time_slot_fails_before_credentials(self, build, get_credentials):
        with self.assertRaisesRegex(ValueError, "time_of_day must be one of"):
            calendarAPI.add_event("night", 1)

        build.assert_not_called()
        get_credentials.assert_not_called()

    @patch.object(calendarAPI, "get_credentials", return_value=object())
    @patch.object(calendarAPI, "build")
    def test_api_error_is_reported_and_returns_none(self, build, _get_credentials):
        class FakeHttpError(Exception):
            pass

        service = MagicMock()
        service.events.return_value.insert.return_value.execute.side_effect = (
            FakeHttpError("request failed")
        )
        build.return_value = service

        with (
            patch.object(calendarAPI, "HttpError", FakeHttpError),
            patch("builtins.print") as print_error,
        ):
            result = calendarAPI.add_event("morning", 1)

        self.assertIsNone(result)
        print_error.assert_called_once()


if __name__ == "__main__":
    unittest.main()
