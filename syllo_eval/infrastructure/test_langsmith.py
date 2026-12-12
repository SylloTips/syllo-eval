import asyncio
import json
import os
import unittest
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from pydantic import SecretStr

from syllo_eval.infrastructure.exceptions import ConfigurationError, DataMappingError, ExternalServiceError
from syllo_eval.infrastructure.langsmith import LangSmithClient
from syllo_eval.settings import LangSmithSettings

_ASYNC_CLIENT = httpx.AsyncClient
_Reply = dict[str, Any] | list[Any] | httpx.Response | Exception
_PROJECTS = [{'id': 'p1', 'name': 'default'}]


def _settings(**overrides: Any) -> LangSmithSettings:
  return LangSmithSettings(api_key=SecretStr('lsv2-test'), **overrides)


def _run(id: str, *ancestors: str, status: str = 'SUCCESS') -> dict[str, Any]:
  end_time = None if status == 'PENDING' else '2026-01-01T00:00:01Z'
  return {'id': id, 'trace_id': 't1', 'parent_run_ids': list(ancestors), 'status': status, 'end_time': end_time}


def _page(*runs: dict[str, Any], cursor: str | None = None) -> dict[str, Any]:
  return {'items': list(runs), 'next_cursor': cursor}


class _LangSmith:
  """Answers each request with the next reply, which can be a JSON body, a response, or a network error to raise."""

  def __init__(self, *replies: _Reply):
    self.replies = list(replies)
    self.requests: list[httpx.Request] = []

  def serve(self) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
      self.requests.append(request)
      reply = self.replies.pop(0)
      if isinstance(reply, Exception):
        raise reply
      return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    def client(**kwargs: Any) -> httpx.AsyncClient:
      return _ASYNC_CLIENT(transport=httpx.MockTransport(handle), **kwargs)

    return patch('syllo_eval.infrastructure.langsmith.httpx.AsyncClient', side_effect=client)

  def body(self, index: int) -> Any:
    return json.loads(self.requests[index].content)


def _no_sleep() -> Any:
  return patch('syllo_eval.infrastructure.langsmith.asyncio.sleep', new=AsyncMock())


class LangSmithClientTest(unittest.IsolatedAsyncioTestCase):
  def test_the_api_key_is_required(self) -> None:
    with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ConfigurationError, 'LANGSMITH_API_KEY'):
      LangSmithClient(LangSmithSettings())

  async def test_lookup_resolves_the_project_once_and_asks_for_the_root_run_holding_the_request_id(self) -> None:
    langsmith = _LangSmith(_PROJECTS, _page({'id': 'root', 'trace_id': 't1'}), _page({'id': 'root', 'trace_id': 't2'}))
    settings = _settings(endpoint='https://langsmith.example.com/api/v1/', project='support', workspace_id='w1')
    client = LangSmithClient(settings)
    with langsmith.serve():
      self.assertEqual(await client.get_trace_id_by_request_id('r"1'), 't1')
      self.assertEqual(await client.get_trace_id_by_request_id('r2'), 't2')

    projects, query = langsmith.requests[0], langsmith.requests[1]
    self.assertEqual(projects.method, 'GET')
    self.assertEqual(str(projects.url), 'https://langsmith.example.com/api/v1/sessions?name=support&limit=1')
    self.assertEqual((projects.headers['x-api-key'], projects.headers['x-tenant-id']), ('lsv2-test', 'w1'))
    self.assertEqual((query.method, str(query.url)), ('POST', 'https://langsmith.example.com/api/v2/runs/query'))
    body = langsmith.body(1)
    self.assertRegex(body.pop('min_start_time'), r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$')
    self.assertEqual(
      body,
      {
        'project_ids': ['p1'],
        'is_root': True,
        # Values are quoted as JSON strings, so a quote in a request ID cannot end the filter's string.
        'filter': 'and(eq(metadata_key, "request_id"), eq(metadata_value, "r\\"1"))',
        'selects': ['ID', 'TRACE_ID'],
        'page_size': 10,
      },
    )
    # The project was looked up once, for both lookups.
    self.assertEqual([request.method for request in langsmith.requests], ['GET', 'POST', 'POST'])

  async def test_lookup_follows_cursors_and_retries_until_the_root_run_arrives(self) -> None:
    langsmith = _LangSmith(_PROJECTS, _page(cursor='c1'), _page(), _page({'id': 'root', 'trace_id': 't1'}))
    with langsmith.serve(), _no_sleep() as sleep:
      self.assertEqual(await LangSmithClient(_settings()).get_trace_id_by_request_id('r1'), 't1')

    self.assertEqual(langsmith.body(2)['cursor'], 'c1')
    self.assertNotIn('cursor', langsmith.body(3))
    sleep.assert_awaited_once_with(2.0)

    langsmith = _LangSmith(_PROJECTS, _page(), _page())
    with langsmith.serve(), _no_sleep():
      client = LangSmithClient(_settings(request_id_lookup_max_attempts=2))
      self.assertIsNone(await client.get_trace_id_by_request_id('r1'))

  async def test_concurrent_lookups_share_one_project_request(self) -> None:
    client = LangSmithClient(_settings())

    async def lookup(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
      await asyncio.sleep(0)
      return _PROJECTS

    with patch.object(client, '_request', side_effect=lookup) as request:
      self.assertEqual(await asyncio.gather(client._resolve_project_id(), client._resolve_project_id()), ['p1', 'p1'])
      request.assert_awaited_once()

  async def test_an_unknown_project_fails_with_its_name(self) -> None:
    with _LangSmith([]).serve(), self.assertRaisesRegex(ConfigurationError, "'support'.*LANGSMITH_PROJECT"):
      await LangSmithClient(_settings(project='support')).get_trace_id_by_request_id('r1')

  async def test_trace_fetch_selects_the_adapter_fields_and_waits_for_pending_runs_and_missing_parents(self) -> None:
    complete = _page(_run('root'), _run('child', 'root'), _run('grandchild', 'root', 'child'))
    langsmith = _LangSmith(
      _PROJECTS,
      _page(_run('root', status='PENDING'), _run('child', 'root')),
      _page(_run('root'), _run('grandchild', 'root', 'child')),
      complete,
    )
    with langsmith.serve(), _no_sleep() as sleep:
      runs = await LangSmithClient(_settings()).get_trace_json('t1')

    self.assertEqual(runs, complete['items'])
    self.assertEqual([call.args[0] for call in sleep.await_args_list], [5.0, 10.0])
    fetch = langsmith.requests[1]
    self.assertEqual((fetch.method, fetch.url.path), ('GET', '/api/v2/traces/t1/runs'))
    self.assertEqual(fetch.url.params['project_id'], 'p1')
    self.assertNotIn('page_size', fetch.url.params)
    selects = fetch.url.params.get_list('selects')
    for field in ('INPUTS', 'OUTPUTS', 'METADATA', 'PARENT_RUN_IDS', 'STATUS', 'END_TIME', 'TOTAL_COST'):
      self.assertIn(field, selects)

    # The last fetch is returned as it is once the attempts run out; normalization rejects what is unfinished.
    pending = _page(_run('root', status='PENDING'))
    with _LangSmith(_PROJECTS, pending, pending).serve(), _no_sleep():
      self.assertEqual(await LangSmithClient(_settings(max_retries=2)).get_trace_json('t1'), pending['items'])

  async def test_trace_fetch_retries_empty_results_and_runs_without_an_end_time(self) -> None:
    root = _run('root')
    with _LangSmith(_PROJECTS, _page(), _page({**root, 'end_time': None}), _page(root)).serve(), _no_sleep():
      self.assertEqual(await LangSmithClient(_settings()).get_trace_json('t1'), [root])

  async def test_transient_errors_are_retried_and_other_errors_fail_at_once(self) -> None:
    langsmith = _LangSmith(
      httpx.ConnectError('down'), httpx.Response(429), httpx.Response(503), _PROJECTS, _page(_run('root'))
    )
    with langsmith.serve(), _no_sleep():
      self.assertEqual(await LangSmithClient(_settings()).get_trace_json('t1'), [_run('root')])
    self.assertEqual(len(langsmith.requests), 5)

    with _LangSmith(httpx.Response(503), httpx.Response(503)).serve(), _no_sleep():
      with self.assertRaisesRegex(ExternalServiceError, 'langsmith.resolve_project.*HTTP 503'):
        await LangSmithClient(_settings(max_retries=2)).get_trace_json('t1')

    langsmith = _LangSmith(httpx.Response(401, text='Invalid token'))
    with langsmith.serve(), self.assertRaisesRegex(ExternalServiceError, 'HTTP 401: Invalid token'):
      await LangSmithClient(_settings()).get_trace_json('t1')
    self.assertEqual(len(langsmith.requests), 1)

  async def test_malformed_replies_are_rejected(self) -> None:
    cases: list[tuple[tuple[_Reply, ...], str]] = [
      (({'detail': 'not a list'},), 'not a list of projects'),
      (([{'name': 'default'}],), 'has no ID'),
      ((_PROJECTS, httpx.Response(200, text='not json')), 'not valid JSON'),
      ((_PROJECTS, {'items': 'none'}), 'no list of runs'),
      ((_PROJECTS, {'items': ['root']}), 'no list of runs'),
      ((_PROJECTS, _page(cursor='c1'), _page(cursor='c1')), 'repeated cursor'),
    ]
    for replies, message in cases:
      with self.subTest(message=message), _LangSmith(*replies).serve():
        with self.assertRaisesRegex(DataMappingError, message):
          await LangSmithClient(_settings()).get_trace_id_by_request_id('r1')

  async def test_blank_identifiers_are_rejected_before_any_request(self) -> None:
    langsmith = _LangSmith()
    with langsmith.serve():
      with self.assertRaisesRegex(ConfigurationError, 'request_id'):
        await LangSmithClient(_settings()).get_trace_id_by_request_id(' ')
      with self.assertRaisesRegex(ConfigurationError, 'trace_id'):
        await LangSmithClient(_settings()).get_trace_json('')
    self.assertEqual(langsmith.requests, [])


if __name__ == '__main__':
  unittest.main()
