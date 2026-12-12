import base64
import json
import os
import unittest
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from pydantic import SecretStr

from syllo_eval.infrastructure.exceptions import ConfigurationError, DataMappingError, ExternalServiceError
from syllo_eval.infrastructure.langfuse import LangfuseClient
from syllo_eval.settings import LangfuseSettings

_ASYNC_CLIENT = httpx.AsyncClient
_Reply = dict[str, Any] | httpx.Response | Exception
_TRACE_FIELDS = 'core,basic,io,metadata,model,usage'


def _settings(**overrides: Any) -> LangfuseSettings:
  return LangfuseSettings(public_key='pk-lf-test', secret_key=SecretStr('sk-lf-test'), **overrides)


def _observation(id: str, parent: str | None = None, **fields: Any) -> dict[str, Any]:
  return {'id': id, 'traceId': 't1', 'parentObservationId': parent, 'type': 'SPAN', **fields}


def _page(*observations: dict[str, Any], cursor: str | None = None) -> dict[str, Any]:
  return {'data': list(observations), 'meta': {'cursor': cursor} if cursor else {}}


class _Langfuse:
  """Answers each request with the next reply, which can be a page, a response, or a network error to raise."""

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

    return patch('syllo_eval.infrastructure.langfuse.httpx.AsyncClient', side_effect=client)

  def params(self, index: int = 0) -> dict[str, str]:
    return dict(self.requests[index].url.params)


def _no_sleep() -> Any:
  return patch('syllo_eval.infrastructure.langfuse.asyncio.sleep', new=AsyncMock())


class LangfuseClientTest(unittest.IsolatedAsyncioTestCase):
  def test_the_keys_are_required(self) -> None:
    with patch.dict(os.environ, {}, clear=True):
      for settings, variable in [
        (LangfuseSettings(), 'LANGFUSE_PUBLIC_KEY'),
        (LangfuseSettings(public_key='pk-lf-test'), 'LANGFUSE_SECRET_KEY'),
      ]:
        with self.subTest(variable=variable), self.assertRaisesRegex(ConfigurationError, variable):
          LangfuseClient(settings)

  async def test_lookup_asks_for_the_root_observation_holding_the_request_id_in_metadata(self) -> None:
    for key in ('request_id', 'attributes.request_id'):
      with self.subTest(key=key):
        langfuse = _Langfuse(_page({'id': 'root', 'traceId': 't1'}))
        settings = _settings(base_url='https://langfuse.example.com/', request_id_metadata_key=key)
        with langfuse.serve():
          self.assertEqual(await LangfuseClient(settings).get_trace_id_by_request_id('r1'), 't1')

        request = langfuse.requests[0]
        self.assertEqual(
          str(request.url.copy_with(query=None)), 'https://langfuse.example.com/api/public/v2/observations'
        )
        self.assertEqual(
          request.headers['authorization'], f'Basic {base64.b64encode(b"pk-lf-test:sk-lf-test").decode()}'
        )
        params = langfuse.params()
        request_id_filter = {'type': 'stringObject', 'column': 'metadata', 'key': key, 'operator': '=', 'value': 'r1'}
        self.assertEqual(json.loads(params.pop('filter')), [request_id_filter])
        self.assertRegex(params.pop('fromStartTime'), r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$')
        self.assertEqual(params, {'fields': 'core', 'isRootObservation': 'true', 'limit': '10'})

  async def test_lookup_retries_while_langfuse_has_not_stored_the_root_yet(self) -> None:
    for replies, attempts, expected in [
      ((_page(), _page({'id': 'root', 'traceId': 't1'})), 10, 't1'),
      ((_page(), _page()), 2, None),
    ]:
      with self.subTest(expected=expected):
        langfuse = _Langfuse(*replies)
        settings = _settings(request_id_lookup_max_attempts=attempts)
        with langfuse.serve(), _no_sleep() as sleep:
          self.assertEqual(await LangfuseClient(settings).get_trace_id_by_request_id('r1'), expected)
        self.assertEqual(len(langfuse.requests), 2)
        sleep.assert_awaited_once_with(settings.request_id_lookup_initial_backoff_seconds)

  async def test_fetch_follows_the_cursor_through_empty_pages(self) -> None:
    root, child = _observation('root'), _observation('child', 'root')
    langfuse = _Langfuse(_page(root, cursor='c1'), _page(cursor='c2'), _page(child))
    with langfuse.serve():
      self.assertEqual(await LangfuseClient(_settings()).get_trace_json('t1'), [root, child])

    self.assertEqual([request.url.params.get('cursor') for request in langfuse.requests], [None, 'c1', 'c2'])
    self.assertEqual(langfuse.params(), {'traceId': 't1', 'fields': _TRACE_FIELDS, 'limit': '1000'})

  async def test_fetch_waits_for_missing_parents_but_not_for_the_parent_of_an_app_root(self) -> None:
    app_root = _observation('root', 'outside', isRootObservation=True)
    middle, child = _observation('middle', 'root'), _observation('child', 'middle')
    partial, complete = _page(app_root, child), _page(app_root, middle, child)
    for replies, settings, expected in [
      ((partial, complete), _settings(), [app_root, middle, child]),
      ((partial, partial), _settings(max_retries=2), [app_root, child]),
    ]:
      with self.subTest(expected=[observation['id'] for observation in expected]):
        langfuse = _Langfuse(*replies)
        with langfuse.serve(), _no_sleep() as sleep:
          self.assertEqual(await LangfuseClient(settings).get_trace_json('t1'), expected)
        self.assertEqual(len(langfuse.requests), 2)
        sleep.assert_awaited_once_with(settings.trace_fetch_initial_backoff_seconds)

    langfuse = _Langfuse(_page(app_root))
    with langfuse.serve(), _no_sleep() as sleep:
      self.assertEqual(await LangfuseClient(_settings()).get_trace_json('t1'), [app_root])
    sleep.assert_not_awaited()

  async def test_network_errors_rate_limits_and_server_errors_are_retried(self) -> None:
    for failure in (
      httpx.ConnectError('connection refused'),
      httpx.Response(429, text='Too many requests'),
      httpx.Response(503, text='Unavailable'),
    ):
      with self.subTest(failure=failure):
        langfuse = _Langfuse(failure, _page(_observation('root')))
        with langfuse.serve(), _no_sleep() as sleep:
          self.assertEqual(len(await LangfuseClient(_settings()).get_trace_json('t1')), 1)
        self.assertEqual(len(langfuse.requests), 2)
        sleep.assert_awaited_once()

    langfuse = _Langfuse(httpx.Response(503), httpx.Response(503))
    with langfuse.serve(), _no_sleep(), self.assertRaisesRegex(ExternalServiceError, 'HTTP 503'):
      await LangfuseClient(_settings(max_retries=2)).get_trace_json('t1')

  async def test_other_errors_fail_at_once_with_the_reason_langfuse_gives(self) -> None:
    message = 'The observations v2 API is only available in a Langfuse v4 write mode.'
    for status in (401, 404):
      with self.subTest(status=status):
        langfuse = _Langfuse(httpx.Response(status, json={'message': message}))
        with langfuse.serve(), self.assertRaisesRegex(ExternalServiceError, f'HTTP {status}: .*v4 write mode'):
          await LangfuseClient(_settings()).get_trace_json('t1')
        self.assertEqual(len(langfuse.requests), 1)

  async def test_malformed_replies_are_rejected(self) -> None:
    cases: list[tuple[tuple[_Reply, ...], str]] = [
      ((httpx.Response(200, text='not json'),), 'not valid JSON'),
      (({'data': 'none'},), 'no list of observations'),
      (({'data': ['root']},), 'no list of observations'),
      ((_page(_observation('root'), cursor='c1'), _page(cursor='c1')), 'repeated cursor'),
    ]
    for replies, message in cases:
      with self.subTest(message=message):
        langfuse = _Langfuse(*replies)
        with langfuse.serve(), self.assertRaisesRegex(DataMappingError, message):
          await LangfuseClient(_settings()).get_trace_json('t1')

  async def test_blank_identifiers_are_rejected_before_any_request(self) -> None:
    client = LangfuseClient(_settings())
    with self.assertRaisesRegex(ConfigurationError, 'request_id'):
      await client.get_trace_id_by_request_id(' ')
    with self.assertRaisesRegex(ConfigurationError, 'trace_id'):
      await client.get_trace_json('')


if __name__ == '__main__':
  unittest.main()
