"""Client for a Langfuse v4 project: finds an agent run's trace and fetches its observations."""

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from syllo_eval.infrastructure.exceptions import ConfigurationError, DataMappingError, ExternalServiceError
from syllo_eval.settings import LangfuseSettings

logger = logging.getLogger(__name__)


class LangfuseClient:
  """Read traces through Langfuse's v2 observations API, the only read path that Langfuse v4 serves.

  Langfuse keeps no trace object of its own: a trace is the observations that share its ID. They are returned as the
  API sends them, for ``LangfuseTraceAdapter`` to decode.
  """

  _OBSERVATIONS_PATH = '/api/public/v2/observations'
  _PAGE_SIZE = 1000
  _REQUEST_ID_LOOKUP_PAGE_SIZE = 10
  # The field groups the adapter reads. Langfuse cuts metadata values over 200 characters unless it also reads input
  # and output, as here, or `expandMetadata` names them.
  _TRACE_FIELDS = 'core,basic,io,metadata,model,usage'

  def __init__(self, config: LangfuseSettings):
    if not config.public_key:
      raise ConfigurationError('langfuse', 'public_key', 'set settings.langfuse.public_key or LANGFUSE_PUBLIC_KEY')
    if config.secret_key is None:
      raise ConfigurationError('langfuse', 'secret_key', 'set settings.langfuse.secret_key or LANGFUSE_SECRET_KEY')
    self.config = config
    self._auth = httpx.BasicAuth(config.public_key, config.secret_key.get_secret_value())

  async def get_trace_id_by_request_id(self, request_id: str) -> str | None:
    """Resolve the trace whose root observation holds ``request_id`` under the configured metadata key.

    Langfuse stores spans a few seconds after it receives them, so a lookup that finds nothing is retried.
    """
    if not request_id or not request_id.strip():
      raise ConfigurationError('langfuse', 'request_id', 'must be a non-empty string')
    attempts = self.config.request_id_lookup_max_attempts
    for attempt in range(1, attempts + 1):
      trace_id = await self._lookup_trace_id(request_id)
      if trace_id is not None:
        return trace_id
      if attempt < attempts:
        backoff_seconds = _backoff_seconds(
          attempt,
          self.config.request_id_lookup_initial_backoff_seconds,
          self.config.request_id_lookup_max_backoff_seconds,
        )
        logger.info(
          'Langfuse request_id lookup returned no rows yet request_id=%s attempt=%s/%s backoff_seconds=%s',
          request_id,
          attempt,
          attempts,
          backoff_seconds,
        )
        await asyncio.sleep(backoff_seconds)
    logger.warning('Langfuse request_id lookup exhausted attempts request_id=%s attempts=%s', request_id, attempts)
    return None

  async def get_trace_json(self, trace_id: str) -> list[dict[str, Any]]:
    """Fetch every observation of a trace, again while one of them names a parent that Langfuse has not stored yet.

    The last fetch is returned as it is, and normalization rejects a parent that is still missing.
    """
    if not trace_id or not trace_id.strip():
      raise ConfigurationError('langfuse', 'trace_id', 'must be a non-empty string')
    params = {'traceId': trace_id, 'fields': self._TRACE_FIELDS, 'limit': self._PAGE_SIZE}
    operation = f'get_trace_json(trace_id={trace_id})'
    attempts = self.config.max_retries
    for attempt in range(1, attempts + 1):
      observations = await self._get_all(params, operation)
      missing = _missing_parents(observations)
      if not missing or attempt == attempts:
        break
      backoff_seconds = self._trace_fetch_backoff_seconds(attempt)
      logger.info(
        'Langfuse trace is missing parent observations yet trace_id=%s missing=%s attempt=%s/%s backoff_seconds=%s',
        trace_id,
        missing,
        attempt,
        attempts,
        backoff_seconds,
      )
      await asyncio.sleep(backoff_seconds)
    return observations

  async def _lookup_trace_id(self, request_id: str) -> str | None:
    start_time = datetime.now(timezone.utc) - timedelta(seconds=self.config.request_id_lookup_time_window_seconds)
    request_id_filter = {
      'type': 'stringObject',
      'column': 'metadata',
      'key': self.config.request_id_metadata_key,
      'operator': '=',
      'value': request_id,
    }
    params = {
      'fields': 'core',
      'isRootObservation': 'true',
      'fromStartTime': _format_iso_datetime(start_time),
      'filter': json.dumps([request_id_filter]),
      'limit': self._REQUEST_ID_LOOKUP_PAGE_SIZE,
    }
    observations = await self._get_all(params, f'get_trace_id_by_request_id(request_id={request_id})')
    for observation in observations:
      trace_id = observation.get('traceId')
      if isinstance(trace_id, str) and trace_id.strip():
        return trace_id
    return None

  async def _get_all(self, params: dict[str, Any], operation: str) -> list[dict[str, Any]]:
    """Follow the cursor until Langfuse sends none; a page can be empty while a cursor follows it."""
    observations: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
      body = await self._get({**params, 'cursor': cursor} if cursor else params, operation)
      observations.extend(body['data'])
      next_cursor = (body.get('meta') or {}).get('cursor')
      if not next_cursor:
        return observations
      if next_cursor == cursor:
        raise DataMappingError('langfuse', f'repeated cursor during {operation}')
      cursor = next_cursor

  async def _get(self, params: dict[str, Any], operation: str) -> dict[str, Any]:
    """Get one page, retrying network errors, rate limits and server errors, which can pass; other errors cannot."""
    last_error: httpx.HTTPError | None = None
    attempts = self.config.max_retries
    for attempt in range(1, attempts + 1):
      try:
        return await self._get_once(params)
      except httpx.HTTPError as err:
        last_error = err
        if not _is_transient(err) or attempt == attempts:
          break
        backoff_seconds = self._trace_fetch_backoff_seconds(attempt)
        logger.warning(
          'Langfuse %s attempt %s/%s failed backoff_seconds=%s: %s', operation, attempt, attempts, backoff_seconds, err
        )
        await asyncio.sleep(backoff_seconds)
    raise ExternalServiceError('langfuse', operation, last_error) from last_error

  async def _get_once(self, params: dict[str, Any]) -> dict[str, Any]:
    url = f'{self.config.base_url.rstrip("/")}{self._OBSERVATIONS_PATH}'
    async with httpx.AsyncClient(timeout=self.config.timeout_seconds, auth=self._auth) as client:
      response = await client.get(url, params=params)
    if response.is_error:
      # Langfuse explains a refusal in the body, for example that the deployment does not run Langfuse v4.
      raise httpx.HTTPStatusError(
        f'HTTP {response.status_code}: {response.text[:500]}', request=response.request, response=response
      )
    try:
      body = response.json()
    except ValueError as err:
      raise DataMappingError('langfuse', 'observations response is not valid JSON', err) from err
    data = body.get('data') if isinstance(body, dict) else None
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
      raise DataMappingError('langfuse', 'observations response has no list of observations in data')
    return body

  def _trace_fetch_backoff_seconds(self, attempt: int) -> float:
    return _backoff_seconds(
      attempt, self.config.trace_fetch_initial_backoff_seconds, self.config.trace_fetch_max_backoff_seconds
    )


def _is_transient(err: httpx.HTTPError) -> bool:
  if isinstance(err, httpx.HTTPStatusError):
    return err.response.status_code == 429 or err.response.status_code >= 500
  return True


def _missing_parents(observations: list[dict[str, Any]]) -> list[str]:
  """Parents named by observations but not returned. An app root's parent is skipped: it never reaches Langfuse."""
  ids = {observation.get('id') for observation in observations}
  parents = {
    observation['parentObservationId']
    for observation in observations
    if observation.get('parentObservationId') and not observation.get('isRootObservation')
  }
  return sorted(parents - ids)


def _backoff_seconds(attempt: int, initial_seconds: float, max_seconds: float) -> float:
  return min(initial_seconds * (2 ** (attempt - 1)), max_seconds)


def _format_iso_datetime(value: datetime) -> str:
  return value.isoformat(timespec='milliseconds').replace('+00:00', 'Z')
