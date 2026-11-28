from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

COPENHAGEN = ZoneInfo("Europe/Copenhagen")
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)


def utcnow():
    return datetime.now(UTC)


def utc(value: str | datetime, *, assume_utc=False) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        if not assume_utc:
            raise ValueError("Timestamp requires an explicit UTC offset")
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def floor_hour(value: datetime) -> datetime:
    return utc(value).replace(minute=0, second=0, microsecond=0)


def local_midnight(day: date) -> datetime:
    return datetime.combine(day, time(), COPENHAGEN).astimezone(UTC)


def local_hours(day: date) -> int:
    return (local_midnight(day + DAY) - local_midnight(day)) // HOUR


def hours_between(start: datetime, end: datetime):
    while start < end:
        yield start
        start += HOUR
