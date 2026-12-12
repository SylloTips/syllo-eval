"""Client for LangSmith's v2 API: finds an agent run's trace and fetches its runs."""

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from syllo_eval.infrastructure.exceptions import ConfigurationError, DataMappingError
from syllo_eval.infrastructure.http_retry import (
  backoff_seconds,
  format_iso_datetime,
  raise_for_status_with_body,
  retry_transient,
)
from syllo_eval.settings import LangSmithSettings

logger = logging.getLogger(__name__)


class LangSmithClient:
  """Read traces through LangSmith's v2 API, which every LangSmith store serves, SmithDB included.

  A trace is the runs that share its ID. They are returned as the API sends them, for ``LangSmithTraceAdapter`` to
  decode.
  """

  _PROJECTS_PATH = '/api/v1/sessions'
  _RUNS_QUERY_PATH = '/api/v2/runs/query'
  _REQUEST_ID_LOOKUP_PAGE_SIZE = 10
  # v2 returns only the fields that a request selects: these are the ones the adapter reads.
  _TRACE_SELECTS = (
    'ID',
    'NAME',
    'RUN_TYPE',
    'STATUS',
    'START_TIME',
    'END_TIME',
    'ERROR',
    'INPUTS',
    'OUTPUTS',
    'METADATA',
    'PARENT_RUN_IDS',
    'PROMPT_TOKENS',
    'COMPLETION_TOKENS',
    'TOTAL_TOKENS',
    'PROMPT_TOKEN_DETAILS',
    'COMPLETION_TOKEN_DETAILS',
    'TOTAL_COST',
    'PRICE_MODEL_ID',
  )

  def __init__(self, config: LangSmithSettings):
    if config.api_key is None:
      raise ConfigurationError('langsmith', 'api_key', 'set settings.langsmith.api_key or LANGSMITH_API_KEY')
    self.config = config
    self._headers = {'x-api-key': config.api_key.get_secret_value()}
    if config.workspace_id:
      self._headers['X-Tenant-Id'] = config.workspace_id
    self._base_url = _api_base_url(config.endpoint)
    self._project_id: str | None = None
    self._project_lock = asyncio.Lock()

  async def get_trace_id_by_request_id(self, request_id: str) -> str | None:
    """Resolve the trace whose root run holds ``request_id`` in its metadata, under the configured key.

    LangSmith stores runs a few seconds after it receives them, so a lookup that finds nothing is retried.
    """
    if not request_id or not request_id.strip():
      raise ConfigurationError('langsmith', 'request_id', 'must be a non-empty string')
    attempts = self.config.request_id_lookup_max_attempts
    for attempt in range(1, attempts + 1):
      trace_id = await self._lookup_trace_id(request_id)
      if trace_id is not None:
        return trace_id
      if attempt < attempts:
        delay = backoff_seconds(
          attempt,
          self.config.request_id_lookup_initial_backoff_seconds,
          self.config.request_id_lookup_max_backoff_seconds,
        )
        logger.info(
          'LangSmith request_id lookup returned no runs yet request_id=%s attempt=%s/%s backoff_seconds=%s',
          request_id,
          attempt,
          attempts,
          delay,
        )
        await asyncio.sleep(delay)
    logger.warning('LangSmith request_id lookup exhausted attempts request_id=%s attempts=%s', request_id, attempts)
    return None

  async def get_trace_json(self, trace_id: str) -> list[dict[str, Any]]:
    """Retry an empty trace, an unfinished run or a missing parent.

    The LangSmith SDK sends a run when it starts and again when it ends. The last fetch is returned as it is, and
    normalization rejects a run that is still unfinished or a parent that is still missing.
    """
    if not trace_id or not trace_id.strip():
      raise ConfigurationError('langsmith', 'trace_id', 'must be a non-empty string')
    params = {'project_id': await self._resolve_project_id(), 'selects': list(self._TRACE_SELECTS)}
    operation = f'get_trace_json(trace_id={trace_id})'
    attempts = self.config.max_retries
    for attempt in range(1, attempts + 1):
      # Without a page size, LangSmith returns every run of the trace in one response.
      runs = _items(await self._request('GET', f'/api/v2/traces/{trace_id}/runs', operation, params=params), operation)
      unfinished = _unfinished(runs)
      if (runs and not unfinished) or attempt == attempts:
        break
      delay = self._trace_fetch_backoff_seconds(attempt)
      logger.info(
        'LangSmith trace is not complete yet trace_id=%s waiting_for=%s attempt=%s/%s backoff_seconds=%s',
        trace_id,
        unfinished,
        attempt,
        attempts,
        delay,
      )
      await asyncio.sleep(delay)
    return runs

  async def _lookup_trace_id(self, request_id: str) -> str | None:
    start_time = datetime.now(timezone.utc) - timedelta(seconds=self.config.request_id_lookup_time_window_seconds)
    # Quoted as JSON strings, as the LangSmith SDK quotes the values of its filters.
    key, value = json.dumps(self.config.request_id_metadata_key), json.dumps(request_id)
    body: dict[str, Any] = {
      'project_ids': [await self._resolve_project_id()],
      'is_root': True,
      'min_start_time': format_iso_datetime(start_time),
      'filter': f'and(eq(metadata_key, {key}), eq(metadata_value, {value}))',
      'selects': ['ID', 'TRACE_ID'],
      'page_size': self._REQUEST_ID_LOOKUP_PAGE_SIZE,
    }
    operation = f'get_trace_id_by_request_id(request_id={request_id})'
    cursor: str | None = None
    while True:
      page = await self._request(
        'POST', self._RUNS_QUERY_PATH, operation, json={**body, 'cursor': cursor} if cursor else body
      )
      for run in _items(page, operation):
        trace_id = run.get('trace_id')
        if isinstance(trace_id, str) and trace_id.strip():
          return trace_id
      next_cursor = page.get('next_cursor')
      if not next_cursor:
        return None
      if next_cursor == cursor:
        raise DataMappingError('langsmith', f'repeated cursor during {operation}')
      cursor = next_cursor

  async def _resolve_project_id(self) -> str:
    """Look up the configured project's ID once: LangSmith's v2 API names projects by ID only."""
    async with self._project_lock:
      if self._project_id is not None:
        return self._project_id
      projects = await self._request(
        'GET', self._PROJECTS_PATH, 'resolve_project', params={'name': self.config.project, 'limit': 1}
      )
      if not isinstance(projects, list) or not all(isinstance(project, dict) for project in projects):
        raise DataMappingError('langsmith', 'projects response is not a list of projects')
      if not projects:
        raise ConfigurationError(
          'langsmith', 'project', f'no project is named {self.config.project!r}; set LANGSMITH_PROJECT'
        )
      project_id = projects[0].get('id')
      if not isinstance(project_id, str) or not project_id:
        raise DataMappingError('langsmith', f'project {self.config.project!r} has no ID')
      self._project_id = project_id
    return self._project_id

  async def _request(self, method: str, path: str, operation: str, **kwargs: Any) -> Any:
    return await retry_transient(
      lambda: self._request_once(method, path, **kwargs),
      service='langsmith',
      operation=operation,
      attempts=self.config.max_retries,
      initial_backoff_seconds=self.config.trace_fetch_initial_backoff_seconds,
      max_backoff_seconds=self.config.trace_fetch_max_backoff_seconds,
    )

  async def _request_once(self, method: str, path: str, **kwargs: Any) -> Any:
    async with httpx.AsyncClient(timeout=self.config.timeout_seconds, headers=self._headers) as client:
      response = await client.request(method, f'{self._base_url}{path}', **kwargs)
    raise_for_status_with_body(response)
    try:
      return response.json()
    except ValueError as err:
      raise DataMappingError('langsmith', f'{path} response is not valid JSON', err) from err

  def _trace_fetch_backoff_seconds(self, attempt: int) -> float:
    return backoff_seconds(
      attempt, self.config.trace_fetch_initial_backoff_seconds, self.config.trace_fetch_max_backoff_seconds
    )


def _api_base_url(endpoint: str) -> str:
  """The endpoint without the ``/api/v1`` suffix that self-hosted deployments give it, as the LangSmith SDK reads it."""
  base_url = endpoint.rstrip('/')
  for suffix in ('/api/v1', '/api'):
    if base_url.endswith(suffix):
      return base_url[: -len(suffix)]
  return base_url


def _items(body: Any, operation: str) -> list[dict[str, Any]]:
  """The runs of a v2 response, which leaves ``items`` out, or null, when there are none."""
  runs = (body.get('items') or []) if isinstance(body, dict) else None
  if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
    raise DataMappingError('langsmith', f'{operation} response has no list of runs in items')
  return runs


def _unfinished(runs: list[dict[str, Any]]) -> list[str]:
  """IDs of the runs still pending, and of the parents that runs name but that were not returned."""
  ids = {run.get('id') for run in runs}
  pending = {str(run.get('id')) for run in runs if run.get('status') == 'PENDING' or run.get('end_time') is None}
  parents = {str(run['parent_run_ids'][-1]) for run in runs if run.get('parent_run_ids')}
  return sorted(pending | (parents - ids))
