"""A scripted chat model in place of the shared judge's, for the judges of the baseline frameworks."""

import asyncio
import inspect
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from google.genai.errors import ClientError
from langchain_core.messages import AIMessage


class Unparsed:
  """A reply whose structured output did not parse."""

  def __init__(self, error: Exception):
    self.error = error


class FakeChatModel:
  """Stands in for the judge's chat model: records each structured-output call and answers from a script.

  A reply is the parsed output, ``None`` for no output, an ``Unparsed`` output, or an exception the call raises; a
  single function of the prompt answers every call. ``input_tokens`` is a count, or a function of the prompt. Copies
  share the script, the calls and ``load``, the peak number of calls in flight, as copies of a real chat model share
  its client.
  """

  model = 'judge-1'

  def __init__(self, *replies: Any, output_tokens: int = 7, input_tokens: int | Callable[[str], int] = 100):
    self.replies = list(replies)
    self.output_tokens = output_tokens
    self.input_tokens = input_tokens
    self.options: dict[str, Any] = {}
    self.calls: list[dict[str, Any]] = []
    self.load = {'in_flight': 0, 'peak': 0}
    self.async_client = MagicMock(aclose=AsyncMock())
    self.async_client.caches.create = AsyncMock(side_effect=ClientError(400, {}))

  def model_copy(self, *, update: dict[str, Any]) -> 'FakeChatModel':
    copy = FakeChatModel.__new__(FakeChatModel)
    copy.__dict__.update(self.__dict__)
    copy.options = {**self.options, **update}
    return copy

  def with_structured_output(self, *, schema: Any, method: str, include_raw: bool) -> '_Runnable':
    return _Runnable(self, {'schema': schema, 'method': method, 'include_raw': include_raw, 'options': self.options})

  async def ainvoke(self, messages: list[Any]) -> AIMessage:
    """A call for a reply in plain text, as the promptfoo judge makes: the reply is the text, or an exception."""
    raw, reply = await _answer(self, {'options': self.options}, messages, messages_text(messages))
    return raw.model_copy(update={'content': reply})


class _Runnable:
  def __init__(self, chat: FakeChatModel, call: dict[str, Any]):
    self._chat = chat
    self._call = call

  async def ainvoke(self, messages: list[Any]) -> dict[str, Any]:
    raw, reply = await _answer(self._chat, self._call, messages, prompt_text(messages))
    if isinstance(reply, Unparsed):
      return {'raw': raw, 'parsed': None, 'parsing_error': reply.error}
    return {'raw': raw, 'parsed': reply, 'parsing_error': None}


async def _answer(chat: FakeChatModel, call: dict[str, Any], messages: list[Any], prompt: str) -> tuple[AIMessage, Any]:
  """Record a call and take its reply from the script: the raw message without content, and the reply."""
  call_id = f'response-{len(chat.calls) + 1}'
  chat.calls.append({**call, 'messages': messages, 'id': call_id})
  chat.load['in_flight'] += 1
  chat.load['peak'] = max(chat.load['peak'], chat.load['in_flight'])
  try:
    await _pause()
  finally:
    chat.load['in_flight'] -= 1
  reply = chat.replies[0](prompt) if len(chat.replies) == 1 and callable(chat.replies[0]) else chat.replies.pop(0)
  if isinstance(reply, Exception):
    raise reply
  input_tokens = chat.input_tokens(prompt) if callable(chat.input_tokens) else chat.input_tokens
  raw = AIMessage(
    content='',
    id=call_id,
    response_metadata={'model_name': 'judge-1-001'},
    usage_metadata={
      'input_tokens': input_tokens,
      'output_tokens': chat.output_tokens,
      'total_tokens': input_tokens + chat.output_tokens,
    },
  )
  return raw, reply


class FakeGemini:
  """Stands in for the judge's chat model where a framework formats its own Gemini requests, as Strands does: the
  model's client records each request and answers it from a script.

  A reply is a Gemini response, an exception the call raises, or, alone, a function of the call returning either, or a
  coroutine that does. A call holds the request's ``model``, ``contents`` and ``config``. ``load`` is the peak number
  of calls in flight.
  """

  model = 'judge-1'
  timeout = 300.0
  max_retries = 1

  def __init__(self, *replies: Any):
    self.replies = list(replies)
    self.calls: list[dict[str, Any]] = []
    self.load = {'in_flight': 0, 'peak': 0}
    self.async_client = MagicMock(aclose=AsyncMock())
    self.async_client.models.generate_content = self._generate_content

  def model_copy(self, *, update: dict[str, Any]) -> 'FakeGemini':
    # The framework sets the temperature in its own requests.
    return self

  async def _generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
    call = {'model': model, 'contents': contents, 'config': config}
    self.calls.append(call)
    self.load['in_flight'] += 1
    self.load['peak'] = max(self.load['peak'], self.load['in_flight'])
    try:
      await _pause()
    finally:
      self.load['in_flight'] -= 1
    reply = self.replies[0](call) if len(self.replies) == 1 and callable(self.replies[0]) else self.replies.pop(0)
    if inspect.isawaitable(reply):
      reply = await reply
    if isinstance(reply, Exception):
      raise reply
    return reply


def prompt_text(messages: list[Any]) -> str:
  """The text of a call's only message: a (role, text) pair, as the DeepEval judge sends it, or an OpenAI message."""
  [message] = messages
  return message[1] if isinstance(message, tuple) else message['content']


def messages_text(messages: list[Any]) -> str:
  """The text of a call's LangChain messages, one per line, as the promptfoo judge sends them."""
  return '\n'.join(str(message.text) for message in messages)


async def _pause() -> None:
  """Let other tasks run, as a request in flight does, without asyncio.sleep, which some tests patch."""
  future = asyncio.get_running_loop().create_future()
  future.get_loop().call_soon(future.set_result, None)
  await future


def rate_limit() -> ClientError:
  return ClientError(
    429,
    {
      'error': {
        'code': 429,
        'message': 'Quota exceeded. Please retry in 2s.',
        'status': 'RESOURCE_EXHAUSTED',
        'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '2s'}],
      }
    },
    None,
  )


def context_overflow() -> ClientError:
  return ClientError(
    400,
    {
      'error': {
        'code': 400,
        'message': 'The input token count (1048577) exceeds the maximum number of tokens allowed (1048576).',
        'status': 'INVALID_ARGUMENT',
      }
    },
    None,
  )
