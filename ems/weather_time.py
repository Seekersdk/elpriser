"""Time conventions for Open-Meteo hourly fields and older EMS model inputs."""

from .timebase import HOUR

SOURCE_HOUR = "source_hour_v1"
DELIVERY_HOUR = "delivery_hour_v2"
PRECEDING_HOUR = frozenset(("precipitation", "shortwave_radiation"))
OPEN_METEO = frozenset(("open-meteo", "open-meteo:reanalysis"))
INTERVAL_SUFFIX = "/" + DELIVERY_HOUR


def delivery_start(name, stored_start, version):
    """Normalize an old database interval; new intervals already use delivery time."""
    if name in PRECEDING_HOUR and not (version or "").endswith(INTERVAL_SUFFIX):
        return stored_start - HOUR
    return stored_start
