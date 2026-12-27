import asyncio
import json
import unittest
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from google.genai import types
from google.genai.errors import ClientError
from google.genai.models import AsyncModels
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.judge.base import judge_metadata
from syllo_eval.evaluation.judge.failures import JudgeFailureKind, judge_failure_result, mismatch_kind
from syllo_eval.evaluation.judge.metric_base import BaseLlmJudgeMetric, JudgeScorePayload
from syllo_eval.evaluation.metrics.test_support import Judge
from syllo_eval.infrastructure.llm_judge import build_llm_judge_client
from syllo_eval.infrastructure.exceptions import (
  DataMappingError,
  ExternalServiceError,
  InfrastructureError,
  JudgeOutputError,
)
from syllo_eval.infrastructure.llm_judge.gemini import GeminiLlmJudgeClient
from syllo_eval.infrastructure.llm_judge.openai import OpenAILlmJudgeClient
from syllo_eval.model import GroundTruth, MetricComputationStatus, Span
from syllo_eval.settings import GeminiJudgeSettings, LlmJudgeSettings, OpenAIJudgeSettings


class _FakeStructuredRunnable:
  def __init__(self, result: dict[str, Any] | list[Any], recorded_inputs: list[Any]):
    self._result = result
    self._recorded_inputs = recorded_inputs

  async def ainvoke(self, input: Any) -> dict[str, Any]:
    self._recorded_inputs.append(input)
    if isinstance(self._result, list):
      result = self._result.pop(0)
    else:
      result = self._result
    if isinstance(result, Exception):
      raise result
    return result


class _FakeChatModel:
  """A chat model whose structured runnable sees only options set on a model copy, as with real LangChain models."""

  def __init__(self, result: dict[str, Any] | list[Any], options: dict[str, Any] | None = None, root=None):
    self._result = result
    self.options = options or {}
    self._root = root or self
    if root is None:
      self.calls: list[dict[str, Any]] = []
      self.inputs: list[Any] = []
      self.copy_updates: list[dict[str, Any]] = []

  def model_copy(self, *, update: dict[str, Any]) -> '_FakeChatModel':
    self._root.copy_updates.append(dict(update))
    return _FakeChatModel(self._result, {**self.options, **update}, self._root)

  def with_structured_output(
    self,
    schema: dict[str, Any] | type[BaseModel] | None = None,
    *,
    method: str = 'function_calling',
    include_raw: bool = False,
    **kwargs: Any,
  ) -> Any:
    self._root.calls.append(
      {'schema': schema, 'method': method, 'include_raw': include_raw, 'kwargs': kwargs, 'options': dict(self.options)}
    )
    return _FakeStructuredRunnable(self._result, self._root.inputs)


class _FakeJudgeClient:
  def __init__(self, *, error: Exception):
    self._error = error

  async def judge(self, request: LlmJudgeRequest) -> LlmJudgeResponse:
    del request
    raise self._error

  async def aclose(self) -> None:
    return None


class _TestJudgeMetric(BaseLlmJudgeMetric):
  @property
  def name(self) -> str:
    return 'test_judge_metric'

  @property
  def description(self) -> str:
    return 'Metric used to test judge error handling.'

  @property
  def target_span_types(self) -> tuple[str, ...]:
    return ('agent',)

  def build_system_prompt(self) -> str:
    return 'system'

  def build_user_prompt(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> str:
    del span, ground_truths
    return 'user'


def _make_span() -> Span:
  now = datetime.now(timezone.utc)
  return Span(
    external_id='span_test',
    trace_id='trace_test',
    parent_span_id=None,
    span_type='agent',
    name='agent_span',
    start_time=now,
    end_time=now,
    input_data='{}',
    output_data='{}',
    metadata=None,
  )


class TestOpenAILlmJudgeClient(unittest.IsolatedAsyncioTestCase):
  def test_openai_client_passes_use_responses_api_flag_to_chat_openai(self) -> None:
    with patch('syllo_eval.infrastructure.llm_judge.openai.ChatOpenAI') as chat_model_cls:
      OpenAILlmJudgeClient(
        config=OpenAIJudgeSettings(api_key='test-key', model='deepseek-v4-flash', use_responses_api=False),
        max_concurrent_requests=2,
      )

    self.assertEqual(chat_model_cls.call_args.kwargs['use_responses_api'], False)

  def test_openai_client_defaults_use_responses_api_to_true(self) -> None:
    with patch('syllo_eval.infrastructure.llm_judge.openai.ChatOpenAI') as chat_model_cls:
      OpenAILlmJudgeClient(
        config=OpenAIJudgeSettings(api_key='test-key', model='gpt-5-mini'),
        max_concurrent_requests=2,
      )

    self.assertEqual(chat_model_cls.call_args.kwargs['use_responses_api'], True)

  async def test_judge_uses_pydantic_structured_output_and_parses_raw_message(self) -> None:
    fake_chat_model = _FakeChatModel(
      {
        'raw': AIMessage(
          content='',
          id='resp_123',
          response_metadata={'model_name': 'gpt-5-mini'},
          usage_metadata={'input_tokens': 10, 'output_tokens': 4, 'total_tokens': 14},
        ),
        'parsed': JudgeScorePayload(
          score=0.8,
          reasoning='Mostly correct.',
          metadata={'label': 'pass'},
        ),
        'parsing_error': None,
      }
    )

    client = OpenAILlmJudgeClient(
      config=OpenAIJudgeSettings(api_key='test-openai-key', model='gpt-5-mini'),
      max_concurrent_requests=2,
      chat_model=fake_chat_model,
    )
    response = await client.judge(
      LlmJudgeRequest(
        system_prompt='system',
        user_prompt='user',
        response_model=JudgeScorePayload,
        max_output_tokens=400,
      )
    )

    self.assertEqual(response.provider, 'openai')
    self.assertEqual(response.model, 'gpt-5-mini')
    self.assertEqual(response.response_id, 'resp_123')
    self.assertIsInstance(response.output, JudgeScorePayload)
    self.assertEqual(response.output.score, 0.8)
    self.assertEqual(response.usage, {'input_tokens': 10, 'output_tokens': 4, 'total_tokens': 14})
    self.assertEqual(response.attempts, 1)
    self.assertIsNotNone(response.latency_seconds)

    self.assertEqual(len(fake_chat_model.calls), 1)
    # gpt-5 reasoning models take only their default temperature, so none is sent.
    self.assertEqual(fake_chat_model.copy_updates, [{'max_tokens': 400}])
    call = fake_chat_model.calls[0]
    self.assertIs(call['schema'], JudgeScorePayload)
    self.assertEqual(call['method'], 'json_mode')
    self.assertTrue(call['include_raw'])
    self.assertEqual(call['options'], {'max_tokens': 400})
    self.assertEqual(call['kwargs'], {})

    self.assertEqual(len(fake_chat_model.inputs), 1)
    messages = fake_chat_model.inputs[0]
    self.assertEqual(messages[1], ('human', 'user'))
    system_role, system_content = messages[0]
    self.assertEqual(system_role, 'system')
    self.assertTrue(system_content.startswith('system'))
    self.assertIn('JSON', system_content)
    self.assertIn('"score"', system_content)

  async def test_invalid_outputs_fail_at_client_boundary(self) -> None:
    cases: list[dict[str, Any]] = [
      {'raw': AIMessage(content=''), 'parsed': {'score': 'invalid', 'reasoning': 'bad'}, 'parsing_error': None},
      {'raw': AIMessage(content=''), 'parsed': None, 'parsing_error': ValueError('invalid JSON')},
      {'raw': AIMessage(content='', additional_kwargs={'refusal': 'declined'}), 'parsed': None, 'parsing_error': None},
    ]
    for result in cases:
      with self.subTest(result=result):
        client = OpenAILlmJudgeClient(
          config=OpenAIJudgeSettings(), max_concurrent_requests=1, chat_model=_FakeChatModel(result)
        )
        with self.assertRaises(DataMappingError):
          await client.judge(
            LlmJudgeRequest(system_prompt='system', user_prompt='user', response_model=JudgeScorePayload)
          )

  async def test_invalid_outputs_are_retried_up_to_the_output_attempts(self) -> None:
    def result(parsed: dict[str, Any] | None, output_tokens: int = 40, **kwargs: Any) -> dict[str, Any]:
      usage = {'input_tokens': 10, 'output_tokens': output_tokens, 'total_tokens': 10 + output_tokens}
      return {'raw': AIMessage(content='', usage_metadata=usage, **kwargs), 'parsed': parsed, 'parsing_error': None}

    invalid = {'score': 'invalid', 'reasoning': 'bad'}
    request = LlmJudgeRequest(
      system_prompt='system', user_prompt='user', response_model=JudgeScorePayload, max_output_tokens=100
    )
    chat_model = _FakeChatModel([result(invalid), result({'score': 1, 'reasoning': 'ok'})])
    client = OpenAILlmJudgeClient(config=OpenAIJudgeSettings(), max_concurrent_requests=1, chat_model=chat_model)
    response = await client.judge(request)
    self.assertEqual((response.output.score, response.attempts), (1.0, 2))
    self.assertEqual(judge_metadata([response])['judge_usage']['output_tokens'], 80)
    self.assertEqual(mismatch_kind(response, 60), JudgeFailureKind.MISALIGNED)

    cases: list[tuple[str, list[Any], str]] = [
      ('exhausted', [result(invalid)] * 3, 'invalid_output'),
      ('refusal', [result(None, additional_kwargs={'refusal': 'declined'})], 'invalid_output'),
      ('truncated', [result(invalid, output_tokens=100)], 'truncated'),
      ('provider error', [result(invalid), ExternalServiceError('openai', 'judge', RuntimeError('503'))], 'provider'),
    ]
    for name, results, failure in cases:
      with self.subTest(name):
        chat_model = _FakeChatModel(list(results))
        client = OpenAILlmJudgeClient(config=OpenAIJudgeSettings(), max_concurrent_requests=1, chat_model=chat_model)
        with self.assertRaises(InfrastructureError) as raised:
          await client.judge(request)
        self.assertEqual(len(chat_model.inputs), len(results))
        metadata = judge_failure_result(raised.exception, [], max_output_tokens=100).metadata
        assert metadata is not None
        self.assertEqual(metadata['failure'], failure)
        self.assertEqual(metadata['judge_usage']['input_tokens'], 10 * sum(isinstance(item, dict) for item in results))

  async def test_a_rejected_output_is_logged_with_its_raw_text_even_when_a_retry_recovers(self) -> None:
    text = '{"judgments": [{"retrieved_id": "d1"}]}'
    rejected = AIMessage(content=text, response_metadata={'finish_reason': 'STOP'})
    chat_model = _FakeChatModel(
      [
        {'raw': rejected, 'parsed': {'score': 'invalid'}, 'parsing_error': None},
        {'raw': AIMessage(content=''), 'parsed': {'score': 1, 'reasoning': 'ok'}, 'parsing_error': None},
      ]
    )
    client = OpenAILlmJudgeClient(config=OpenAIJudgeSettings(), max_concurrent_requests=1, chat_model=chat_model)
    with self.assertLogs('syllo_eval.infrastructure.llm_judge.base', 'WARNING') as logs:
      await client.judge(LlmJudgeRequest(system_prompt='system', user_prompt='user', response_model=JudgeScorePayload))

    (line,) = logs.output
    logged = json.loads(line.split('Judge output rejected: ', 1)[1])
    self.assertEqual((logged['attempt'], logged['finish_reason'], logged['text']), (1, 'STOP', text))
    self.assertIn('invalid structured output', logged['error'])

  async def test_client_limits_concurrent_calls(self) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def invoke(request):
      entered.set()
      await release.wait()
      return {'raw': AIMessage(content=''), 'parsed': {'score': 1, 'reasoning': 'ok'}, 'parsing_error': None}

    client = OpenAILlmJudgeClient(
      config=OpenAIJudgeSettings(), max_concurrent_requests=1, chat_model=_FakeChatModel({})
    )
    request = LlmJudgeRequest(system_prompt='system', user_prompt='user', response_model=JudgeScorePayload)
    with patch.object(client, '_invoke', side_effect=invoke) as mocked_invoke:
      first = asyncio.create_task(client.judge(request))
      second = asyncio.create_task(client.judge(request))
      try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        self.assertEqual(mocked_invoke.call_count, 1)
      finally:
        release.set()
        await asyncio.gather(first, second)
      self.assertEqual(mocked_invoke.call_count, 2)

  async def test_only_owned_provider_clients_are_closed(self) -> None:
    for client_type, config, model_path, close_path in [
      (OpenAILlmJudgeClient, OpenAIJudgeSettings(), 'openai.ChatOpenAI', 'root_async_client.close'),
      (GeminiLlmJudgeClient, GeminiJudgeSettings(), 'gemini.ChatGoogleGenerativeAI', 'async_client.aclose'),
    ]:
      with self.subTest(provider=client_type.__name__):
        with patch(f'syllo_eval.infrastructure.llm_judge.{model_path}') as model_class:
          close = AsyncMock()
          parent, attr = close_path.split('.')
          setattr(getattr(model_class.return_value, parent), attr, close)
          owned = client_type(config=config, max_concurrent_requests=1)
          await owned.aclose()
          close.assert_awaited_once()
          close.reset_mock()
          borrowed = client_type(config=config, max_concurrent_requests=1, chat_model=model_class.return_value)
          await borrowed.aclose()
          close.assert_not_awaited()


# langchain-core 1.7.5 and later turn a provider's refusal, such as Gemini's safety stop, into a refusal block.
_REFUSAL_BLOCKS = AIMessage(content=[{'type': 'refusal', 'refusal': ''}]).content_blocks[0]['type'] == 'refusal'


class TestGeminiLlmJudgeClient(unittest.IsolatedAsyncioTestCase):
  @unittest.skipUnless(_REFUSAL_BLOCKS, 'this langchain-core reports no refusal blocks')
  async def test_a_reply_the_safety_filter_stopped_is_a_refusal_and_is_not_asked_again(self) -> None:
    usage = {'input_tokens': 10, 'output_tokens': 40, 'total_tokens': 50}
    # The JSON parses, but Gemini stopped the reply for safety: LangChain's parser raises a refusal.
    raw = AIMessage(
      content='{"score": 1, "reasoning": "ok"}',
      usage_metadata=usage,
      response_metadata={'model_provider': 'google_genai', 'finish_reason': 'SAFETY'},
    )
    chat_model = _FakeChatModel([{'raw': raw, 'parsed': None, 'parsing_error': ValueError('refused')}] * 3)
    client = GeminiLlmJudgeClient(
      config=GeminiJudgeSettings(api_key='test-gemini-key', model='gemini-2.5-flash', output_attempts=3),
      max_concurrent_requests=1,
      chat_model=chat_model,
    )

    with self.assertRaisesRegex(DataMappingError, 'model refused judge request') as raised:
      await client.judge(LlmJudgeRequest(system_prompt='system', user_prompt='user', response_model=JudgeScorePayload))

    self.assertEqual(len(chat_model.inputs), 1)
    metadata = judge_failure_result(raised.exception, []).metadata
    assert metadata is not None
    self.assertEqual(metadata['failure'], JudgeFailureKind.INVALID_OUTPUT)

  def test_a_failure_shared_by_two_computations_is_classified_for_both_and_charged_once(self) -> None:
    error = JudgeOutputError('gemini', 'cut off', usage={'input_tokens': 10, 'output_tokens': 100})

    first, second = (judge_failure_result(error, [], max_output_tokens=100).metadata or {} for _ in range(2))

    self.assertEqual((first['failure'], second['failure']), (JudgeFailureKind.TRUNCATED, JudgeFailureKind.TRUNCATED))
    self.assertEqual((first['judge_usage']['output_tokens'], second.get('judge_usage')), (100, None))

  def test_gemini_disables_sdk_retries(self) -> None:
    with patch('syllo_eval.infrastructure.llm_judge.gemini.ChatGoogleGenerativeAI') as chat_model_cls:
      GeminiLlmJudgeClient(
        config=GeminiJudgeSettings(api_key='test-gemini-key', model='gemini-2.5-flash', max_retries=4),
        max_concurrent_requests=2,
      )

    self.assertEqual(chat_model_cls.call_args.kwargs['max_retries'], 1)

  async def test_judge_uses_json_schema_for_gemini_and_preserves_raw_message_id(self) -> None:
    fake_chat_model = _FakeChatModel(
      {
        'raw': AIMessage(
          content='',
          id='lc_run--123',
          response_metadata={'model_name': 'gemini-2.5-flash'},
          usage_metadata={
            'input_tokens': 9,
            'output_tokens': 6,
            'total_tokens': 15,
            'input_token_details': {'cache_read': 4},
            'output_token_details': {'reasoning': 2},
          },
        ),
        'parsed': {'score': 0.6, 'reasoning': 'Partially correct.', 'metadata': {'label': 'partial'}},
        'parsing_error': None,
      }
    )

    client = GeminiLlmJudgeClient(
      config=GeminiJudgeSettings(api_key='test-gemini-key', model='gemini-2.5-flash'),
      max_concurrent_requests=2,
      chat_model=fake_chat_model,
    )
    response = await client.judge(
      LlmJudgeRequest(
        system_prompt='system',
        user_prompt='user',
        response_model=JudgeScorePayload,
        max_output_tokens=400,
      )
    )

    self.assertEqual(response.provider, 'gemini')
    self.assertEqual(response.model, 'gemini-2.5-flash')
    self.assertEqual(response.response_id, 'lc_run--123')
    self.assertIsInstance(response.output, JudgeScorePayload)
    self.assertEqual(response.output.score, 0.6)
    self.assertEqual(
      response.usage,
      {'input_tokens': 9, 'output_tokens': 6, 'total_tokens': 15, 'cached_input_tokens': 4, 'reasoning_tokens': 2},
    )
    self.assertEqual(response.attempts, 1)
    self.assertIsNotNone(response.latency_seconds)

    self.assertEqual(len(fake_chat_model.calls), 1)
    self.assertEqual(fake_chat_model.copy_updates, [{'temperature': 0.0, 'max_output_tokens': 400}])
    call = fake_chat_model.calls[0]
    self.assertEqual(call['schema'], JudgeScorePayload.model_json_schema())
    self.assertEqual(call['method'], 'json_schema')
    self.assertTrue(call['include_raw'])
    self.assertEqual(call['options'], {'temperature': 0.0, 'max_output_tokens': 400})
    self.assertEqual(call['kwargs'], {})
    self.assertEqual(fake_chat_model.inputs, [[('system', 'system'), ('human', 'user')]])

  async def test_gemini_retries_429_after_api_retry_delay(self) -> None:
    fake_chat_model = _FakeChatModel(
      [
        ClientError(
          429,
          {
            'error': {
              'code': 429,
              'message': 'Quota exceeded. Please retry in 57.970153168s.',
              'status': 'RESOURCE_EXHAUSTED',
              'details': [
                {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '57s'},
              ],
            }
          },
          None,
        ),
        {
          'raw': AIMessage(content='', id='lc_run--retry', response_metadata={'model_name': 'gemini-2.5-flash'}),
          'parsed': {'score': 0.9, 'reasoning': 'Correct after retry.', 'metadata': {}},
          'parsing_error': None,
        },
      ]
    )
    client = GeminiLlmJudgeClient(
      config=GeminiJudgeSettings(api_key='test-gemini-key', model='gemini-2.5-flash', max_retries=2),
      max_concurrent_requests=2,
      chat_model=fake_chat_model,
    )

    with (
      patch('syllo_eval.infrastructure.llm_judge.gemini.asyncio.sleep', new_callable=AsyncMock) as sleep_mock,
      patch('syllo_eval.infrastructure.llm_judge.gemini.random.uniform', return_value=1.0),
    ):
      response = await client.judge(
        LlmJudgeRequest(
          system_prompt='system',
          user_prompt='user',
          response_model=JudgeScorePayload,
        )
      )

    self.assertEqual(response.response_id, 'lc_run--retry')
    self.assertEqual(response.attempts, 2)
    sleep_mock.assert_awaited_once_with(57.970153168)
    self.assertEqual(len(fake_chat_model.inputs), 2)

  async def test_gemini_uses_message_hint_when_structured_retry_delay_is_zero(self) -> None:
    fake_chat_model = _FakeChatModel(
      [
        ClientError(
          429,
          {
            'error': {
              'code': 429,
              'message': 'Quota exceeded. Please retry in 762.168097ms.',
              'status': 'RESOURCE_EXHAUSTED',
              'details': [
                {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '0s'},
              ],
            }
          },
          None,
        ),
        {
          'raw': AIMessage(content='', id='lc_run--retry-ms', response_metadata={'model_name': 'gemini-2.5-flash'}),
          'parsed': {'score': 0.5, 'reasoning': 'Recovered.', 'metadata': {}},
          'parsing_error': None,
        },
      ]
    )
    client = GeminiLlmJudgeClient(
      config=GeminiJudgeSettings(api_key='test-gemini-key', model='gemini-2.5-flash', max_retries=2),
      max_concurrent_requests=2,
      chat_model=fake_chat_model,
    )

    with (
      patch('syllo_eval.infrastructure.llm_judge.gemini.asyncio.sleep', new_callable=AsyncMock) as sleep_mock,
      patch('syllo_eval.infrastructure.llm_judge.gemini.random.uniform', return_value=1.5),
    ):
      response = await client.judge(
        LlmJudgeRequest(
          system_prompt='system',
          user_prompt='user',
          response_model=JudgeScorePayload,
        )
      )

    self.assertEqual(response.response_id, 'lc_run--retry-ms')
    sleep_mock.assert_awaited_once()
    assert sleep_mock.await_args is not None
    (delay,), _ = sleep_mock.await_args
    self.assertAlmostEqual(delay, 0.762168097 * 1.5)

  async def test_gemini_retries_503_when_message_carries_retry_hint(self) -> None:
    fake_chat_model = _FakeChatModel(
      [
        ClientError(
          503,
          {
            'error': {
              'code': 503,
              'message': 'Service overloaded. Please retry in 2s.',
              'status': 'UNAVAILABLE',
            }
          },
          None,
        ),
        {
          'raw': AIMessage(content='', id='lc_run--503-retry', response_metadata={'model_name': 'gemini-2.5-flash'}),
          'parsed': {'score': 0.5, 'reasoning': 'OK.', 'metadata': {}},
          'parsing_error': None,
        },
      ]
    )
    client = GeminiLlmJudgeClient(
      config=GeminiJudgeSettings(api_key='test-gemini-key', model='gemini-2.5-flash', max_retries=2),
      max_concurrent_requests=2,
      chat_model=fake_chat_model,
    )

    with (
      patch('syllo_eval.infrastructure.llm_judge.gemini.asyncio.sleep', new_callable=AsyncMock) as sleep_mock,
      patch('syllo_eval.infrastructure.llm_judge.gemini.random.uniform', return_value=1.0),
    ):
      response = await client.judge(
        LlmJudgeRequest(
          system_prompt='system',
          user_prompt='user',
          response_model=JudgeScorePayload,
        )
      )

    self.assertEqual(response.response_id, 'lc_run--503-retry')
    sleep_mock.assert_awaited_once_with(2.0)

  async def test_gemini_retries_503_without_retry_hint_after_default_delay(self) -> None:
    fake_chat_model = _FakeChatModel(
      [
        ClientError(
          503,
          {
            'error': {
              'code': 503,
              'message': 'This model is currently experiencing high demand.',
              'status': 'UNAVAILABLE',
            }
          },
          None,
        ),
        {
          'raw': AIMessage(
            content='', id='lc_run--503-default-retry', response_metadata={'model_name': 'gemini-2.5-flash'}
          ),
          'parsed': {'score': 0.5, 'reasoning': 'Recovered.', 'metadata': {}},
          'parsing_error': None,
        },
      ]
    )
    client = GeminiLlmJudgeClient(
      config=GeminiJudgeSettings(api_key='test-gemini-key', model='gemini-2.5-flash', max_retries=3),
      max_concurrent_requests=2,
      chat_model=fake_chat_model,
    )

    with patch('syllo_eval.infrastructure.llm_judge.gemini.asyncio.sleep', new_callable=AsyncMock) as sleep_mock:
      response = await client.judge(
        LlmJudgeRequest(
          system_prompt='system',
          user_prompt='user',
          response_model=JudgeScorePayload,
        )
      )

    self.assertEqual(response.response_id, 'lc_run--503-default-retry')
    sleep_mock.assert_awaited_once_with(60.0)


class TestJudgeOptionsReachTheProvider(unittest.IsolatedAsyncioTestCase):
  """Real LangChain chat models with a stubbed transport: what the provider receives, not what the client binds."""

  _REQUEST = LlmJudgeRequest(
    system_prompt='system', user_prompt='user', response_model=JudgeScorePayload, max_output_tokens=123
  )

  async def test_gemini_receives_the_temperature_and_the_output_limit(self) -> None:
    configs: list[Any] = []

    async def generate_content(self: AsyncModels, *, model: str, contents: Any, config: Any = None) -> Any:
      configs.append(config)
      part = types.Part(text='{"score": 1, "reasoning": "ok"}')
      return types.GenerateContentResponse(
        candidates=[
          types.Candidate(content=types.Content(role='model', parts=[part]), finish_reason=types.FinishReason.STOP)
        ]
      )

    chat_model = ChatGoogleGenerativeAI(model='gemini-test', api_key='test-key')
    client = GeminiLlmJudgeClient(
      GeminiJudgeSettings(api_key='test-key', model='gemini-test'), max_concurrent_requests=1, chat_model=chat_model
    )
    with patch.object(AsyncModels, 'generate_content', generate_content):
      await client.judge(self._REQUEST)

    self.assertEqual((configs[0].temperature, configs[0].max_output_tokens), (0.0, 123))

  async def test_openai_receives_the_temperature_except_on_gpt_5_reasoning_models(self) -> None:
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
      bodies.append(json.loads(request.content))
      message = {'role': 'assistant', 'content': '{"score": 1, "reasoning": "ok"}'}
      choice = {'index': 0, 'finish_reason': 'stop', 'message': message}
      usage = {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5}
      completion = {'id': 'c', 'object': 'chat.completion', 'created': 0, 'model': 'm', 'choices': [choice]}
      return httpx.Response(200, json={**completion, 'usage': usage})

    for model, temperature in (('deepseek-v4-flash', 0.0), ('gpt-5-mini', None)):
      chat_model = ChatOpenAI(
        model=model,
        api_key=SecretStr('test-key'),
        base_url='http://judge.invalid/v1',
        use_responses_api=False,
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
      )
      client = OpenAILlmJudgeClient(
        OpenAIJudgeSettings(model=model, use_responses_api=False), max_concurrent_requests=1, chat_model=chat_model
      )
      with self.subTest(model=model):
        await client.judge(self._REQUEST)
        self.assertEqual((bodies[-1].get('temperature'), bodies[-1]['max_completion_tokens']), (temperature, 123))


class TestSelfHostedServers(unittest.IsolatedAsyncioTestCase):
  """The replies of llama.cpp b13723, Ollama 0.40.26 and vLLM 0.36.0, through the real LangChain and OpenAI clients."""

  async def _failure(self, status: int, body: dict[str, Any], *, use_responses_api: bool = False) -> dict[str, Any]:
    config = OpenAIJudgeSettings(
      api_key='local', base_url='http://judge.invalid/v1', model='m', use_responses_api=use_responses_api, max_retries=1
    )
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
      requests.append(request)
      return httpx.Response(status, json=body)

    chat_model = ChatOpenAI(
      model=config.model,
      api_key=SecretStr('local'),
      base_url=config.base_url,
      use_responses_api=use_responses_api,
      http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    client = OpenAILlmJudgeClient(config, max_concurrent_requests=1, chat_model=chat_model)
    request = LlmJudgeRequest(
      system_prompt='system', user_prompt='user', response_model=JudgeScorePayload, max_output_tokens=12
    )
    with self.assertRaises(InfrastructureError) as raised:
      await client.judge(request)
    self.assertEqual(len(requests), 1)
    return judge_failure_result(raised.exception, [], max_output_tokens=12).model_dump()

  @staticmethod
  def _completion(content: str, finish_reason: str, system_fingerprint: str) -> dict[str, Any]:
    message = {'role': 'assistant', 'content': content}
    return {
      'id': 'c',
      'object': 'chat.completion',
      'created': 0,
      'model': 'm',
      'system_fingerprint': system_fingerprint,
      'choices': [{'index': 0, 'finish_reason': finish_reason, 'message': message}],
      'usage': {'prompt_tokens': 200, 'completion_tokens': 12, 'total_tokens': 212},
    }

  async def test_a_prompt_longer_than_the_servers_context_is_a_context_overflow(self) -> None:
    llama_cpp = 'request (7986 tokens) exceeds the available context size (4096 tokens), try increasing it'
    errors: dict[str, dict[str, Any]] = {
      'llama.cpp': {'code': 400, 'message': llama_cpp, 'type': 'exceed_context_size_error', 'n_ctx': 4096},
      'ollama': {'code': None, 'message': llama_cpp, 'type': 'invalid_request_error', 'param': None},
      'ollama, prompt that fills the context': {
        'code': None,
        'message': 'the prompt is longer than the context length currently available to the model; shorten the prompt',
        'type': 'invalid_request_error',
      },
      'vllm': {
        'code': 400,
        'message': "This model's maximum context length is 4096 tokens. However, your prompt contains at least 4097 "
        'input tokens, which exceeds this limit even without any output tokens.',
        'type': 'BadRequestError',
      },
    }
    for server, error in errors.items():
      for use_responses_api in (False, True):
        with self.subTest(server=server, use_responses_api=use_responses_api):
          result = await self._failure(400, {'error': error}, use_responses_api=use_responses_api)
          self.assertEqual(result['metadata']['failure'], JudgeFailureKind.CONTEXT_OVERFLOW)
          self.assertIn(error['message'], result['error_message'])

    result = await self._failure(400, {'error': {'code': 400, 'message': 'invalid temperature', 'type': 'e'}})
    self.assertEqual(result['metadata']['failure'], JudgeFailureKind.PROVIDER)

  async def test_a_chat_reply_cut_at_the_output_limit_is_truncated_and_keeps_its_usage(self) -> None:
    body = self._completion('{"score": 1, "reas', 'length', 'b13723-a08d6ab7')
    body['usage'] |= {
      'prompt_tokens_details': {'cached_tokens': 100},
      'completion_tokens_details': {'reasoning_tokens': 5},
    }
    result = await self._failure(200, body)

    self.assertEqual(result['metadata']['failure'], JudgeFailureKind.TRUNCATED)
    self.assertEqual(
      result['metadata']['judge_usage'],
      {
        'input_tokens': 200,
        'output_tokens': 12,
        'total_tokens': 212,
        'cached_input_tokens': 100,
        'reasoning_tokens': 5,
      },
    )

  @staticmethod
  def _incomplete_response(text: str) -> dict[str, Any]:
    content = [{'type': 'output_text', 'text': text, 'annotations': []}]
    return {
      'id': 'r',
      'object': 'response',
      'created_at': 0,
      'model': 'm',
      'status': 'incomplete',
      'incomplete_details': {'reason': 'max_output_tokens'},
      'output': [{'type': 'message', 'id': 'x', 'role': 'assistant', 'status': 'incomplete', 'content': content}],
      'parallel_tool_calls': False,
      'tool_choice': 'auto',
      'tools': [],
    }

  async def test_a_reply_cut_before_the_output_limit_is_truncated_and_not_retried(self) -> None:
    for text in ('{"score": 1, "reas', '{"score": 1, "reasoning": "cut'):
      chat = self._completion(text, 'length', 'b13723-a08d6ab7')
      chat['usage'] = {'prompt_tokens': 200, 'completion_tokens': 8, 'total_tokens': 208}
      for use_responses_api, body in ((False, chat), (True, self._incomplete_response(text))):
        with self.subTest(text=text, use_responses_api=use_responses_api):
          result = await self._failure(200, body, use_responses_api=use_responses_api)
          self.assertEqual(result['metadata']['failure'], JudgeFailureKind.TRUNCATED)

  async def test_a_reply_of_ollamas_chat_api_is_rejected_since_its_prompt_may_have_been_cut(self) -> None:
    for content, finish_reason in (('{"score": 1, "reasoning": "ok"}', 'stop'), ('{"score": 1, "reas', 'length')):
      with self.subTest(finish_reason=finish_reason):
        result = await self._failure(200, self._completion(content, finish_reason, 'fp_ollama'))
        self.assertIn('use_responses_api', result['error_message'])
        self.assertEqual(result['metadata']['failure'], JudgeFailureKind.PROVIDER)
        self.assertEqual(result['metadata']['judge_usage']['input_tokens'], 200)

  async def test_closing_a_judge_leaves_the_next_one_of_the_process_open(self) -> None:
    config = LlmJudgeSettings(provider='openai', openai=OpenAIJudgeSettings(api_key='key'))
    first, second = (build_llm_judge_client(config) for _ in range(2))
    assert isinstance(first, OpenAILlmJudgeClient) and isinstance(second, OpenAILlmJudgeClient)

    await first.aclose()

    self.assertTrue(first._chat_model.root_async_client.is_closed())
    self.assertFalse(second._chat_model.root_async_client.is_closed())
    await second.aclose()


class TestLlmJudgeFactory(unittest.TestCase):
  def test_factory_returns_none_when_provider_is_disabled(self) -> None:
    config = LlmJudgeSettings(
      provider=None,
      max_concurrent_requests=5,
      openai=OpenAIJudgeSettings(),
      gemini=GeminiJudgeSettings(),
    )

    client = build_llm_judge_client(config)

    self.assertIsNone(client)

  def test_factory_builds_openai_client(self) -> None:
    config = LlmJudgeSettings(
      provider='openai',
      max_concurrent_requests=3,
      openai=OpenAIJudgeSettings(api_key='key'),
      gemini=GeminiJudgeSettings(),
    )

    client = build_llm_judge_client(config)

    assert isinstance(client, OpenAILlmJudgeClient)
    self.assertEqual((client.provider, client.models), ('openai', ('gpt-5-mini',)))

  def test_factory_builds_gemini_client(self) -> None:
    config = LlmJudgeSettings(
      provider='gemini',
      max_concurrent_requests=3,
      openai=OpenAIJudgeSettings(),
      gemini=GeminiJudgeSettings(api_key='key'),
    )

    client = build_llm_judge_client(config)

    assert isinstance(client, GeminiLlmJudgeClient)
    self.assertEqual((client.provider, client.models), ('gemini', ('gemini-3.1-flash-lite',)))


class TestBaseLlmJudgeMetric(unittest.IsolatedAsyncioTestCase):
  async def test_a_judge_call_error_is_a_classified_failed_result(self) -> None:
    metric = _TestJudgeMetric(judge_client=_FakeJudgeClient(error=RuntimeError('judge service unavailable')))

    result = await metric.compute(_make_span(), {})

    self.assertEqual(result.status, MetricComputationStatus.FAILED)
    self.assertIn('judge service unavailable', result.error_message or '')
    self.assertEqual(result.metadata, {'failure': 'provider', 'judge_calls': 1, 'judge_failed_calls': 1})

  async def test_an_invalid_payload_is_a_failed_result_that_keeps_its_usage(self) -> None:
    usage = {'input_tokens': 10, 'output_tokens': 4, 'total_tokens': 14}
    metric = _TestJudgeMetric(
      judge_client=OpenAILlmJudgeClient(
        config=OpenAIJudgeSettings(output_attempts=1),
        max_concurrent_requests=1,
        chat_model=_FakeChatModel(
          {
            'raw': AIMessage(content='', usage_metadata=usage),
            'parsed': {'score': 'invalid', 'reasoning': 'bad payload'},
            'parsing_error': None,
          }
        ),
      )
    )

    result = await metric.compute(_make_span(), {})

    self.assertEqual(result.status, MetricComputationStatus.FAILED)
    assert result.metadata is not None
    self.assertEqual(result.metadata['failure'], 'invalid_output')
    self.assertEqual(result.metadata['judge_usage'], usage)

  async def test_judge_input_can_await_the_prompt_and_add_metadata(self) -> None:
    class AwaitedPrompt(_TestJudgeMetric):
      async def judge_input(self, span, ground_truths):
        return 'awaited prompt', {'prompt_source': 'loaded'}

    judge = Judge({'score': 0.5, 'reasoning': 'half'})

    result = await AwaitedPrompt(judge_client=judge).compute(_make_span(), {})

    self.assertEqual(judge.requests[0].user_prompt, 'awaited prompt')
    self.assertEqual(result.score, 0.5)
    assert result.metadata is not None
    self.assertEqual((result.metadata['prompt_source'], result.metadata['judge_calls']), ('loaded', 1))
