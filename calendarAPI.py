import datetime
import os.path

from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# If modifying these scopes, delete the file token.json.
SCOPES = ["https://www.googleapis.com/auth/calendar.events"]

# Start hour (24h, local time) for each time-of-day option
TIME_SLOTS = {
    "morning": 9, 
    "afternoon": 14,
    "evening": 19,
}

def get_credentials():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except RefreshError:
                creds = None
        if not creds or not creds.valid:
            flow = InstalledAppFlow.from_client_secrets_file(
                "credentials.json", SCOPES
            )
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token:
            token.write(creds.to_json())
    return creds


def add_event(time_of_day, duration_hours, summary="New event", date=None):
    if not isinstance(time_of_day, str):
        raise ValueError(f"time_of_day must be one of {list(TIME_SLOTS)}")
    time_of_day = time_of_day.lower()
    if time_of_day not in TIME_SLOTS:
        raise ValueError(f"time_of_day must be one of {list(TIME_SLOTS)}")
    if not isinstance(duration_hours, (int, float)) or duration_hours <= 0:
        raise ValueError("duration_hours must be a positive number")

    date = date or (datetime.date.today() + datetime.timedelta(days=1))
    local_tz = datetime.datetime.now().astimezone().tzinfo

    start = datetime.datetime.combine(
        date, datetime.time(hour=TIME_SLOTS[time_of_day]), tzinfo=local_tz
    )
    end = start + datetime.timedelta(hours=duration_hours)

    event = {
        "summary": summary,
        "start": {"dateTime": start.isoformat()},
        "end": {"dateTime": end.isoformat()},
    }

    try:
        service = build("calendar", "v3", credentials=get_credentials())
        created = (
            service.events()
            .insert(calendarId="primary", body=event)
            .execute()
        )
        return created
    except HttpError as error:
        print(error)