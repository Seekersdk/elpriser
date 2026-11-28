from datetime import date, timedelta
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import func, select

from ems.features import PriceBook, SignalBook, feature_row
from ems.schema import prices, signals
from ems.sources import (TRANSITION, eds_records, entsoe_document, price_record, retry_after,
                         signal, store_prices)
from ems.timebase import COPENHAGEN, DAY, HOUR, local_hours, local_midnight, utc


def price(timestamp, eur=45, dkk=300, *, historical=False, retrieved=None, area="DK1"):
    timestamp = utc(timestamp)
    dataset = "DayAheadPrices" if timestamp >= TRANSITION else "Elspotprices"
    current = dataset == "DayAheadPrices"
    return price_record(dataset, {
        ("TimeUTC" if current else "HourUTC"): timestamp,
        ("DayAheadPriceEUR" if current else "SpotPriceEUR"): eur,
        ("DayAheadPriceDKK" if current else "SpotPriceDKK"): dkk, "PriceArea": area,
    }, retrieved or timestamp - DAY, historical=historical)


def test_native_intervals_and_dst():
    assert local_hours(date(2026, 3, 29)) == 23
    assert local_hours(date(2026, 10, 25)) == 25
    assert local_midnight(date(2025, 10, 1)) == utc("2025-09-30T22:00Z")
    a, b = (utc(label).astimezone(COPENHAGEN) for label in ("2026-10-25T00:00Z", "2026-10-25T01:00Z"))
    assert a.hour == b.hour == 2 and a.utcoffset() != b.utcoffset()
    assert price("2025-09-30T21:00Z")["resolution_minutes"] == 60
    assert price("2025-09-30T22:00Z")["resolution_minutes"] == 15


def test_eds_utc_filter_with_local_pad(cfg):
    start = utc("2026-10-25T00:00Z")
    rows = [{"TimeUTC": value, "PriceArea": "DK1"} for value in
            ("2026-10-24T23:45", "2026-10-25T00:00", "2026-10-25T00:45", "2026-10-25T01:00")]

    class Reader:
        def get(self, url, *, params):
            assert url.endswith("/DayAheadPrices")
            assert params["limit"] == 0
            assert params["start"] == "2026-10-24"
            assert params["end"] == "2026-10-26"
            return SimpleNamespace(json=lambda: {"records": rows})

    assert list(eds_records(Reader(), cfg, "DayAheadPrices", "TimeUTC", start, start + HOUR,
                            ["DK1"], unlimited=True)) == rows[1:3]


def test_reimport_correction_and_return_to_original(db):
    start = utc("2026-11-01T10:00Z")
    seen = start - DAY
    with db.begin() as conn:
        assert store_prices(conn, [price(start, -22, retrieved=seen)]) == 1
        assert store_prices(conn, [price(start, -22, retrieved=seen + HOUR)]) == 0
        assert store_prices(conn, [price(start, 33, retrieved=seen + 2 * HOUR)]) == 1
        assert store_prices(conn, [price(start, -22, retrieved=seen + 3 * HOUR)]) == 1
        book = PriceBook.load(conn, start, start + DAY, start, ["DK1"])
    for offset, expected in ((0, -22), (1, -22), (2, 33), (3, -22)):
        assert book.native("DK1", start, seen + offset * HOUR)["eur_mwh"] == expected
    assert book.native("DK1", start, seen - HOUR) is None


def test_quarters_require_all_values_and_are_averaged(db):
    start = utc("2026-11-01T10:00Z")
    cycle = start - DAY
    with db.begin() as conn:
        for i in range(4):
            ts = start + timedelta(minutes=15 * i)
            store_prices(conn, [price(ts, i * 20, dkk=i * 70,
                                      retrieved=cycle + (HOUR if i == 3 else 0 * HOUR))])
        book = PriceBook.load(conn, start, start + DAY, start, ["DK1"])
    assert book.hour("DK1", start, cycle) is None
    averaged = book.hour("DK1", start, cycle + HOUR)
    assert (averaged.eur, averaged.dkk, len(averaged.ids)) == (30, 105, 4)


def test_asof_prevents_revision_and_weather_leakage(db):
    target = utc("2026-11-10T10:00Z")
    origin = target - 2 * DAY
    older = target - 7 * DAY
    with db.begin() as conn:
        for i in range(4):
            ts = older + timedelta(minutes=15 * i)
            store_prices(conn, [price(ts, -12, retrieved=target, historical=True)])
            store_prices(conn, [price(ts, 900, retrieved=target + DAY, historical=True)])
        common = ("open-meteo", "temperature_2m", "DK1")
        entries = [
            signal(*common, "forecast", "degC", target, target + HOUR, 10, target,
                   available=origin - HOUR, basis="run_plus_8h", version="older"),
            signal(*common, "forecast", "degC", target, target + HOUR, 70, origin + HOUR,
                   version="late"),
            signal(*common, "observation", "degC", target, target + HOUR, 99, target, version="actual"),
        ]
        conn.execute(signals.insert(), entries)
        book = PriceBook.load(conn, target - 35 * DAY, target + DAY, target + 2 * DAY, ["DK1"])
        signal_book = SignalBook.load(conn, origin, target + DAY, target + 2 * DAY)
    row, baseline, provenance, diagnostics = feature_row(book, signal_book, origin, target, True, track=True)
    from ems.features import FEATURE_NAMES
    assert baseline == -12
    assert row[FEATURE_NAMES.index("temperature_2m")] == 10
    assert provenance["signals"] == [1]
    assert set(diagnostics["availability_assumptions"]) == {"run_plus_8h", "settled_proxy"}
    assert book.hour("DK1", older, origin) is None
    assert book.hour("DK1", older, target + 2 * DAY).eur == 900


def test_retry_and_entsoe_reject_invalid_acknowledgement():
    assert retry_after(httpx.Response(429, text="Rate limit is exceeded. Try again in 14 seconds")) == 14
    assert retry_after(httpx.Response(429, headers={"Retry-After": "23"})) == 23
    assert entsoe_document(b"<Acknowledgement_MarketDocument><Reason><code>999</code>"
                           b"<text>No matching data found</text></Reason></Acknowledgement_MarketDocument>") is None
    with pytest.raises(RuntimeError, match="codes"):
        entsoe_document(b"<Acknowledgement_MarketDocument><Reason><code>999</code>"
                         b"<text>Invalid token</text></Reason></Acknowledgement_MarketDocument>")


def test_empty_csv_path_disables_optional_adapter(cfg):
    assert type(cfg).model_validate({**cfg.model_dump(), "licensed_market_csv": ""}).licensed_market_csv is None
