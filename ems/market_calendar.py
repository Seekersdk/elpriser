from datetime import date
from functools import lru_cache
from zoneinfo import ZoneInfo

from .timebase import COPENHAGEN, DAY

BERLIN = ZoneInfo("Europe/Berlin")
CALENDAR_VERSION = "dk-de-north-nrw-v1"
CALENDAR_FEATURES = (
    "de_weekend", "de_public_holiday", "de_north_regional_holiday", "de_nrw_regional_holiday",
    "de_possible_bridge_day", "de_christmas_new_year_period", "dk_public_holiday",
    "dk_possible_bridge_day",
)


def easter_sunday(year):
    # Gregorian computus.
    a, b, c = year % 19, year // 100, year % 100
    d, e, f = b // 4, b % 4, (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    leap = (32 + 2 * e + 2 * i - h - k) % 7
    correction = (a + 11 * h + 22 * leap) // 451
    month, day = divmod(h + leap - 7 * correction + 114, 31)
    return date(year, month, day + 1)


@lru_cache(maxsize=32)
def holidays(year):
    easter = easter_sunday(year)
    shared = {date(year, 1, 1), date(year, 12, 25), date(year, 12, 26),
              *(easter + offset * DAY for offset in (-2, 1, 39, 50))}
    germany = shared | {date(year, 5, 1), date(year, 10, 3)}
    denmark = shared | {easter + offset * DAY for offset in (-3, 0, 49)}
    if year < 2024:
        denmark.add(easter + 26 * DAY)
    if year == 2017:
        germany.add(date(year, 10, 31))
    north = {date(year, 10, 31)} if year >= 2018 else set()
    nrw = {easter + 60 * DAY, date(year, 11, 1)}
    return germany, north, nrw, denmark


def bridge(day, days):
    return day not in days and (
        (day.weekday() == 0 and day + DAY in days) or (day.weekday() == 4 and day - DAY in days)
    )


def calendar_features(target):
    german_day = target.astimezone(BERLIN).date()
    danish_day = target.astimezone(COPENHAGEN).date()
    national, north, nrw, _ = holidays(german_day.year)
    _, _, _, denmark = holidays(danish_day.year)
    return (
        int(german_day.weekday() >= 5), int(german_day in national), int(german_day in north),
        int(german_day in nrw), int(bridge(german_day, national | north | nrw)),
        int((german_day.month == 12 and german_day.day >= 24) or (german_day.month == 1 and german_day.day <= 2)),
        int(danish_day in denmark), int(bridge(danish_day, denmark)),
    )
