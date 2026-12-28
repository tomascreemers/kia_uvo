"""Tests for showing a new charge limit once the car has reported it."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

from homeassistant.exceptions import HomeAssistantError
from hyundai_kia_connect_api import Vehicle
import pytest

from custom_components.kia_uvo.const import COMMAND_REPORT_DELAYS_S
from custom_components.kia_uvo.coordinator import HyundaiKiaConnectDataUpdateCoordinator

ACTION_CHECK_DELAY_S = 5


class _FakeManager:
    """A server that shows a new limit after ``late_reads`` reads."""

    def __init__(self, late_reads: int) -> None:
        self.vehicle = Vehicle(id="ev", name="EV")
        self.vehicle.ev_charge_limits_ac = 100
        self.vehicle.ev_charge_limits_dc = 100
        self.vehicles = {"ev": self.vehicle}
        self.late_reads = late_reads
        self.commands: list[tuple[int, int]] = []
        self.force_refresh_vehicle_state = MagicMock()
        self.check_action_status = MagicMock()

    def set_charge_limits(self, vehicle_id: str, ac: int, dc: int) -> str:
        self.commands.append((ac, dc))
        return "message-id"

    def update_vehicle_with_cached_state(self, vehicle_id: str) -> None:
        if self.late_reads:
            self.late_reads -= 1
            return
        self.vehicle.ev_charge_limits_ac, self.vehicle.ev_charge_limits_dc = (
            self.commands[-1]
        )


def _make_coordinator(late_reads: int) -> HyundaiKiaConnectDataUpdateCoordinator:
    """Build a coordinator with the attributes a command touches."""
    coordinator = HyundaiKiaConnectDataUpdateCoordinator.__new__(
        HyundaiKiaConnectDataUpdateCoordinator
    )
    manager = _FakeManager(late_reads)

    async def run_inline(func: Any, *args: Any) -> Any:
        return func(*args)

    async def refresh() -> None:
        manager.update_vehicle_with_cached_state("ev")

    coordinator.hass = MagicMock(async_add_executor_job=run_inline)
    coordinator.data = {}
    coordinator._action_lock = asyncio.Lock()
    coordinator.vehicle_manager = manager  # type: ignore[assignment]
    coordinator.async_check_and_refresh_token = AsyncMock()  # type: ignore[method-assign]
    coordinator.async_refresh = refresh  # type: ignore[method-assign]
    coordinator.async_set_updated_data = MagicMock()  # type: ignore[method-assign]
    return coordinator


@pytest.mark.parametrize("late_reads", [0, 1, 2, 3])
async def test_reads_again_only_until_the_limit_is_reported(late_reads: int) -> None:
    """Every read before the report leads to one more, none of them wakes the car."""
    coordinator = _make_coordinator(late_reads)
    manager = coordinator.vehicle_manager

    with patch("asyncio.sleep", AsyncMock()) as sleep:
        await coordinator.async_set_charge_limits("ev", 80, 100)

    assert manager.vehicle.ev_charge_limits_ac == 80
    assert manager.commands == [(80, 100)]
    delays = (ACTION_CHECK_DELAY_S, *COMMAND_REPORT_DELAYS_S[:late_reads])
    assert sleep.await_args_list == [call(delay) for delay in delays]
    assert coordinator.async_set_updated_data.call_count == late_reads
    manager.force_refresh_vehicle_state.assert_not_called()


async def test_gives_up_when_the_car_does_not_report() -> None:
    """The next poll takes over; the command itself was accepted, so no error."""
    coordinator = _make_coordinator(late_reads=99)

    with patch("asyncio.sleep", AsyncMock()) as sleep:
        await coordinator.async_set_charge_limits("ev", 80, 100)

    assert sleep.await_count == 1 + len(COMMAND_REPORT_DELAYS_S)
    assert coordinator.vehicle_manager.vehicle.ev_charge_limits_ac == 100
    assert not coordinator._action_lock.locked()


async def test_other_commands_are_refused_until_the_report() -> None:
    """The backend would refuse them too, while the car handles the last one."""
    coordinator = _make_coordinator(late_reads=1)

    async def second_command(delay: float) -> None:
        if delay == COMMAND_REPORT_DELAYS_S[0]:
            with pytest.raises(HomeAssistantError, match="in progress"):
                await coordinator.async_set_charge_limits("ev", 60, 100)

    with patch("asyncio.sleep", side_effect=second_command) as sleep:
        await coordinator.async_set_charge_limits("ev", 80, 100)

    assert sleep.await_count == 2
    assert coordinator.vehicle_manager.commands == [(80, 100)]


async def test_a_failing_read_does_not_fail_the_command(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The limit was accepted, so a server error afterwards is only logged."""
    coordinator = _make_coordinator(late_reads=99)
    coordinator._async_poll_vehicle = AsyncMock(side_effect=TimeoutError)  # type: ignore[method-assign]

    with patch("asyncio.sleep", AsyncMock()):
        await coordinator.async_set_charge_limits("ev", 80, 100)

    assert "was sent but confirmation polling failed" in caplog.text
