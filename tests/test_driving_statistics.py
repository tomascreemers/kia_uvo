"""Tests for the long-term statistics of the driving energy."""

from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from homeassistant.util import dt as dt_util
from hyundai_kia_connect_api import Vehicle
from hyundai_kia_connect_api.Vehicle import DailyDrivingStats
import pytest

from custom_components.kia_uvo import driving_statistics
from custom_components.kia_uvo.driving_statistics import async_import_driving_statistics

TOTAL = "kia_uvo:ab_12_total_consumed"


class FakeRecorder:
    """Statistics rows by id and start, like the recorder's table."""

    def __init__(self) -> None:
        """Start without statistics."""
        self.rows: dict[str, dict[datetime, dict[str, Any]]] = {}
        self.written: list[int] = []

    def add(self, hass: Any, metadata: Any, statistics: list[dict[str, Any]]) -> None:
        """Stand in for async_add_external_statistics."""
        table = self.rows.setdefault(metadata["statistic_id"], {})
        table.update({row["start"]: row for row in statistics})
        if metadata["statistic_id"] == TOTAL:
            self.written.append(len(statistics))

    def last(self, hass: Any, count: int, statistic_id: str, *_: Any) -> dict[str, Any]:
        """Stand in for get_last_statistics: newest first, start as a timestamp."""
        table = self.rows.get(statistic_id, {})
        newest = sorted(table, reverse=True)[:count]
        rows = [{**table[start], "start": start.timestamp()} for start in newest]
        return {statistic_id: rows} if rows else {}

    def per_day(self, statistic_id: str = TOTAL) -> dict[int, float]:
        """Return the energy per day of the month, from the sums."""
        days, previous = {}, 0.0
        for start, row in sorted(self.rows.get(statistic_id, {}).items()):
            days[start.day] = round(row["sum"] - previous, 3)
            previous = row["sum"]
        return days


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> FakeRecorder:
    """Replace the recorder functions the module uses."""
    fake = FakeRecorder()
    instance = MagicMock()
    instance.async_add_executor_job = AsyncMock(side_effect=lambda job, *a: job(*a))
    monkeypatch.setattr(driving_statistics, "get_instance", lambda hass: instance)
    monkeypatch.setattr(driving_statistics, "get_last_statistics", fake.last)
    monkeypatch.setattr(driving_statistics, "async_add_external_statistics", fake.add)
    return fake


async def poll(days: dict[int, int], total: float | None = 1) -> None:
    """Import a response with these days of December, in Wh."""
    vehicle = Vehicle(id="AB-12", name="EV6", model="EV6")
    vehicle.total_power_consumed = total
    vehicle.daily_stats = [
        DailyDrivingStats(date=datetime(2026, 12, day), total_consumed=wh)
        for day, wh in days.items()
    ]
    hass = MagicMock()
    hass.config.components = {"recorder"}
    await async_import_driving_statistics(hass, vehicle)


async def test_days_before_setup_are_imported(recorder: FakeRecorder) -> None:
    """The first import books every day the API returns, in local time."""
    await poll({3: 5000, 1: 26107, 2: 700})
    assert recorder.per_day() == {1: 26.107, 2: 0.7, 3: 5.0}
    first = min(recorder.rows[TOTAL])
    assert first == datetime(2026, 12, 1, 1, tzinfo=dt_util.get_default_time_zone())
    assert set(recorder.rows) == {TOTAL}  # the parts have no values here


async def test_late_trip_counts_on_the_day_it_was_driven(
    recorder: FakeRecorder,
) -> None:
    """A day that grows afterwards is rewritten, with the days after it."""
    await poll({1: 1000, 2: 2000, 3: 3000})
    await poll({1: 1000, 2: 2500, 3: 3000})
    assert recorder.per_day() == {1: 1.0, 2: 2.5, 3: 3.0}
    assert recorder.written == [3, 2]


async def test_unchanged_days_are_not_written_again(recorder: FakeRecorder) -> None:
    """Most polls bring nothing new."""
    await poll({1: 1000, 2: 2000})
    await poll({1: 1000, 2: 2000})
    await poll({})
    assert recorder.written == [2]


async def test_days_that_left_the_response_are_kept(recorder: FakeRecorder) -> None:
    """The API's window moves on, and a response can lack days."""
    await poll({1: 1000, 2: 2000, 3: 3000, 4: 4000})
    await poll({2: 2100, 4: 4000, 5: 5000})
    assert recorder.per_day() == {1: 1.0, 2: 2.1, 3: 3.0, 4: 4.0, 5: 5.0}


async def test_regions_that_report_trips_are_skipped(recorder: FakeRecorder) -> None:
    """Without the 90-day total, daily_stats holds trips."""
    await poll({1: 1000}, total=None)
    assert recorder.rows == {}


@pytest.mark.parametrize(
    ("unit", "km"), [("km", 100.0), ("mi", 160.934), (None, 100.0)]
)
async def test_distance_is_kept_in_km(
    recorder: FakeRecorder, unit: str | None, km: float
) -> None:
    """The odometer's unit can change, the statistic's cannot."""
    vehicle = Vehicle(id="AB-12", name="EV6", model="EV6")
    vehicle.total_power_consumed = 1
    vehicle.daily_stats = [
        DailyDrivingStats(date=datetime(2026, 12, 1), distance=100, distance_unit=unit)
    ]
    hass = MagicMock()
    hass.config.components = {"recorder"}
    await async_import_driving_statistics(hass, vehicle)
    assert recorder.per_day("kia_uvo:ab_12_distance") == {1: km}
