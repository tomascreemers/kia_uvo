"""Tests for retrying a sign-in that bounced back to the login page."""

from __future__ import annotations

from unittest.mock import AsyncMock

from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.update_coordinator import UpdateFailed
from hyundai_kia_connect_api.exceptions import (
    AuthenticationInvalidCredentialsError,
    AuthenticationRedirectError,
)
import pytest

from custom_components.kia_uvo.coordinator import (
    AUTH_REDIRECT_RETRY_MINUTES,
    HyundaiKiaConnectDataUpdateCoordinator,
)

REDIRECT = AuthenticationRedirectError(
    "Authentication failed — returned to login page. Check username and password."
)


def _make_coordinator() -> HyundaiKiaConnectDataUpdateCoordinator:
    """Build a coordinator whose token check and vehicle poll are mocks."""
    coordinator = HyundaiKiaConnectDataUpdateCoordinator.__new__(
        HyundaiKiaConnectDataUpdateCoordinator
    )
    coordinator.data = {}
    coordinator.scan_interval = 1800
    coordinator.force_refresh_interval = 86400
    coordinator.no_force_refresh_hour_start = 22
    coordinator.no_force_refresh_hour_finish = 7
    coordinator._auth_redirects = None
    coordinator.async_check_and_refresh_token = AsyncMock()  # type: ignore[method-assign]
    coordinator._async_poll_vehicles = AsyncMock()  # type: ignore[method-assign]
    return coordinator


def _token_check_fails(
    coordinator: HyundaiKiaConnectDataUpdateCoordinator, err: Exception | None
) -> None:
    coordinator.async_check_and_refresh_token.side_effect = err  # type: ignore[attr-defined]


async def test_redirect_on_first_update_asks_for_credentials() -> None:
    """Setup has no good sign-in to fall back on, so it re-auths at once."""
    coordinator = _make_coordinator()
    _token_check_fails(coordinator, REDIRECT)

    with pytest.raises(ConfigEntryAuthFailed):
        await coordinator._async_update_data()


async def test_redirect_after_good_update_retries_then_reauths() -> None:
    """Bounced sign-ins keep polling with growing delays before re-auth."""
    coordinator = _make_coordinator()
    await coordinator._async_update_data()
    _token_check_fails(coordinator, REDIRECT)

    delays = []
    for _ in AUTH_REDIRECT_RETRY_MINUTES:
        with pytest.raises(UpdateFailed) as err:
            await coordinator._async_update_data()
        delays.append(err.value.retry_after)

    assert delays == [m * 60 for m in AUTH_REDIRECT_RETRY_MINUTES]
    with pytest.raises(ConfigEntryAuthFailed):
        await coordinator._async_update_data()


async def test_good_update_resets_the_redirect_retries() -> None:
    """A sign-in that works again starts the next bounce from the first delay."""
    coordinator = _make_coordinator()
    await coordinator._async_update_data()
    _token_check_fails(coordinator, REDIRECT)
    for _ in range(3):
        with pytest.raises(UpdateFailed):
            await coordinator._async_update_data()

    _token_check_fails(coordinator, None)
    await coordinator._async_update_data()
    _token_check_fails(coordinator, REDIRECT)

    with pytest.raises(UpdateFailed) as err:
        await coordinator._async_update_data()
    assert err.value.retry_after == AUTH_REDIRECT_RETRY_MINUTES[0] * 60


async def test_rejected_credentials_reauth_without_retry() -> None:
    """An explicit credentials rejection is not retried."""
    coordinator = _make_coordinator()
    await coordinator._async_update_data()
    _token_check_fails(coordinator, AuthenticationInvalidCredentialsError("7404"))

    with pytest.raises(ConfigEntryAuthFailed):
        await coordinator._async_update_data()
