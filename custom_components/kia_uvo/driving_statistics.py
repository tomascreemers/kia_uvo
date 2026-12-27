"""Long-term statistics of the energy used and distance driven per day."""

from __future__ import annotations

from datetime import datetime, time

from homeassistant.components.recorder.models import (
    StatisticData,
    StatisticMeanType,
    StatisticMetaData,
)
from homeassistant.components.recorder.statistics import (
    async_add_external_statistics,
    get_last_statistics,
)
from homeassistant.const import UnitOfEnergy
from homeassistant.core import HomeAssistant
from homeassistant.helpers.recorder import get_instance
from homeassistant.util import dt as dt_util, slugify
from homeassistant.util.unit_conversion import EnergyConverter
from hyundai_kia_connect_api import Vehicle

from .const import DOMAIN

# DailyDrivingStats attribute (Wh) -> statistic name
ENERGY_STATISTICS = {
    "total_consumed": "Driving Energy",
    "engine_consumption": "Driving Energy Motor",
    "climate_consumption": "Driving Energy Climate",
    "onboard_electronics_consumption": "Driving Energy Electronics",
    "battery_care_consumption": "Driving Energy Battery Care",
    "regenerated_energy": "Driving Energy Regenerated",
}


async def async_import_driving_statistics(
    hass: HomeAssistant, vehicle: Vehicle
) -> None:
    """Book the energy on the day it was used, as the car uploads trips days late."""
    # Without the 90-day total, the region reports trips here instead of days.
    if vehicle.total_power_consumed is None or "recorder" not in hass.config.components:
        return
    for attribute, name in ENERGY_STATISTICS.items():
        statistic_id = f"{DOMAIN}:{slugify(vehicle.id)}_{attribute}"
        # The API returns about 30 days; 40 rows include the one before them.
        last = await get_instance(hass).async_add_executor_job(
            get_last_statistics, hass, 40, statistic_id, False, {"state", "sum"}
        )
        stored = {
            dt_util.as_local(dt_util.utc_from_timestamp(row["start"])).date(): row
            for row in last.get(statistic_id, [])
        }
        days = {day: row["state"] or 0.0 for day, row in stored.items()}
        reported = {
            day.date.date(): value / 1000
            for day in vehicle.daily_stats
            if day.date and (value := getattr(day, attribute)) is not None
        }
        changed = [day for day, value in reported.items() if days.get(day) != value]
        if not changed:
            continue
        first = min(changed)
        total = next((r["sum"] or 0.0 for day, r in stored.items() if day < first), 0.0)
        statistics: list[StatisticData] = []
        for day, value in sorted((days | reported).items()):
            if day >= first:
                total += value
                # At 00:00, daily sums can miss the last day when the clocks change.
                start = datetime.combine(day, time(1), dt_util.get_default_time_zone())
                statistics.append({"start": start, "state": value, "sum": total})
        metadata = StatisticMetaData(
            mean_type=StatisticMeanType.NONE,
            has_sum=True,
            name=f"{vehicle.name} {name}",
            source=DOMAIN,
            statistic_id=statistic_id,
            unit_class=EnergyConverter.UNIT_CLASS,
            unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
        )
        async_add_external_statistics(hass, metadata, statistics)
