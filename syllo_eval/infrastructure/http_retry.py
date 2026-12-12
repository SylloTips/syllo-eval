"""Retries and error reporting shared by the HTTP trace source clients."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime

import httpx

from syllo_eval.infrastructure.exceptions import ExternalServiceError

logger = logging.getLogger(__name__)


async def retry_transient[T](
  send: Callable[[], Awaitable[T]],
  *,
  service: str,
  operation: str,
  attempts: int,
  initial_backoff_seconds: float,
  max_backoff_seconds: float,
) -> T:
  """Await ``send``, retrying network errors, rate limits and server errors, which can pass; other errors cannot."""
  last_error: httpx.HTTPError | None = None
  for attempt in range(1, attempts + 1):
    try:
      return await send()
    except httpx.HTTPError as err:
      last_error = err
      if not _is_transient(err) or attempt == attempts:
        break
      delay = backoff_seconds(attempt, initial_backoff_seconds, max_backoff_seconds)
      logger.warning(
        '%s %s attempt %s/%s failed backoff_seconds=%s: %s', service, operation, attempt, attempts, delay, err
      )
      await asyncio.sleep(delay)
  raise ExternalServiceError(service, operation, last_error) from last_error


def raise_for_status_with_body(response: httpx.Response) -> None:
  """Raise for an error response with the start of its body, where services explain a refusal."""
  if response.is_error:
    raise httpx.HTTPStatusError(
      f'HTTP {response.status_code}: {response.text[:500]}', request=response.request, response=response
    )


def backoff_seconds(attempt: int, initial_seconds: float, max_seconds: float) -> float:
  return min(initial_seconds * (2 ** (attempt - 1)), max_seconds)


def format_iso_datetime(value: datetime) -> str:
  return value.isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def _is_transient(err: httpx.HTTPError) -> bool:
  if isinstance(err, httpx.HTTPStatusError):
    return err.response.status_code == 429 or err.response.status_code >= 500
  return True
