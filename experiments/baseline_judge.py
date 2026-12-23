"""The shared judge model as the baseline frameworks call it, and the documents they give it to judge.

A framework sends its own prompt, with the JSON schema of its output as structured output. Everything else mirrors
Syllo-eval's judge client: the temperature, the concurrency limit and the retries of rate limits come from the
experiment config. Usage is read and the output validated the same way, so an output that does not parse or validate
raises with its usage and never reaches the framework's own parsing. Every call must run inside
``recorded_judge_calls``, which receives the successful ones, so that run reports count a framework's calls and tokens
as they count Syllo-eval's, and failed units record the same failure classes.

Promptfoo asks for no structured output: it parses the judge's text itself. ``BaselineJudge.generate_text`` returns
such a call as a judge response, which the promptfoo baseline records itself (``promptfoo_baseline``). Strands Evals
formats its own Gemini requests and reads the responses itself: ``BaselineJudge.call`` sends each request within the
same limits and retries, and ``record_judge_calls`` records the calls (``strands_baseline``).
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse, judge_metadata
from syllo_eval.evaluation.judge.failures import mismatch_kind
from syllo_eval.evaluation.metric_support.retrieved_context import RetrievedItem
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.infrastructure.exceptions import DataMappingError, ExternalServiceError, JudgeOutputError
from syllo_eval.infrastructure.llm_judge.base import LangChainLlmJudgeClient
from syllo_eval.infrastructure.llm_judge.gemini import GeminiLlmJudgeClient
from syllo_eval.model import MetricComputationStatus

from judge import JudgeChatModel

PROVIDER = 'gemini'

_recorded_calls: ContextVar[list[LlmJudgeResponse]] = ContextVar('baseline_judge_calls')


class JudgeText(BaseModel):
  """A judge reply without structured output: its text, which the framework parses itself."""

  model_config = ConfigDict(extra='forbid')

  text: str


@contextmanager
def recorded_judge_calls() -> Iterator[list[LlmJudgeResponse]]:
  """Collect the judge calls that a framework makes in this context, so each unit reports its own calls."""
  calls: list[LlmJudgeResponse] = []
  token = _recorded_calls.set(calls)
  try:
    yield calls
  finally:
    _recorded_calls.reset(token)


def record_judge_calls(responses: Sequence[LlmJudgeResponse]) -> None:
  """Record the successful calls of a framework that sends its own requests (``BaselineJudge.call``)."""
  _recorded_calls.get().extend(responses)


class BaselineJudge:
  """The shared judge's chat model, at the configured temperature, with its concurrency limit and retries."""

  def __init__(
    self,
    chat_model: JudgeChatModel,
    *,
    temperature: float,
    max_concurrent_requests: int,
    max_attempts: int,
  ):
    self.chat_model = chat_model.model_copy(update={'temperature': temperature})
    self.provider = 'openai' if isinstance(chat_model, ChatOpenAI) else PROVIDER
    self._semaphore = asyncio.Semaphore(max_concurrent_requests)
    self._max_attempts = max_attempts

  async def generate[Output: BaseModel](
    self, runnable: Runnable[Any, Any], messages: Any, validate: Callable[[Any], Output]
  ) -> Output:
    """Send ``messages`` through ``runnable``, the chat model with structured output and its raw message, and record
    the call. ``validate`` turns the parsed output into the framework's schema, raising ``ValidationError``."""
    calls = _recorded_calls.get()
    result, latency_seconds, attempts = await self.call(lambda: runnable.ainvoke(messages))

    raw = result['raw']
    if not isinstance(raw, AIMessage):
      raise DataMappingError(PROVIDER, 'structured output runnable did not return an AI message')
    # A response that cannot be used still cost its tokens.
    usage = LangChainLlmJudgeClient._usage(raw)
    if result['parsing_error'] is not None:
      raise JudgeOutputError(PROVIDER, 'failed to parse structured output', result['parsing_error'], usage=usage)
    if result['parsed'] is None:
      refusal = raw.additional_kwargs.get('refusal')
      reason = f'model refused judge request: {refusal}' if refusal else 'model returned no structured output'
      raise JudgeOutputError(PROVIDER, reason, usage=usage)
    try:
      output = validate(result['parsed'])
    except ValidationError as error:
      raise JudgeOutputError(PROVIDER, 'invalid structured output', error, usage=usage) from error

    calls.append(self._response(raw, output, usage, latency_seconds, attempts))
    return output

  async def generate_text(self, messages: Any) -> LlmJudgeResponse[JudgeText]:
    """Send ``messages`` to the chat model for a reply in plain text, and return the call, which the caller records.
    A reply without text raises with its usage, as a structured output that does not parse does."""
    raw, latency_seconds, attempts = await self.call(lambda: self.chat_model.ainvoke(messages))
    if not isinstance(raw, AIMessage):
      raise DataMappingError(PROVIDER, 'chat model did not return an AI message')
    usage = LangChainLlmJudgeClient._usage(raw)
    text = str(raw.text)
    if not text.strip():
      refusal = raw.additional_kwargs.get('refusal')
      raise JudgeOutputError(
        PROVIDER, f'model refused judge request: {refusal}' if refusal else 'model returned no text', usage=usage
      )
    return self._response(raw, JudgeText(text=text), usage, latency_seconds, attempts)

  def _response[Output: BaseModel](
    self, raw: AIMessage, output: Output, usage: dict[str, int] | None, latency_seconds: float, attempts: int
  ) -> LlmJudgeResponse[Output]:
    return LlmJudgeResponse(
      provider=self.provider,
      model=raw.response_metadata.get('model_name') or self.chat_model.model,
      output=output,
      response_id=(
        raw.id
        or raw.response_metadata.get('id')
        or raw.additional_kwargs.get('response_id')
        or raw.additional_kwargs.get('id')
      ),
      usage=usage,
      latency_seconds=latency_seconds,
      attempts=attempts,
    )

  async def call[Result](self, request: Callable[[], Awaitable[Result]]) -> tuple[Result, float, int]:
    """Make one judge call, ``request``, within the concurrency limit, retrying its rate limits. Return its result,
    the latency of the attempt that succeeded, and the number of attempts; the caller records the call."""
    async with self._semaphore:
      return await self._invoke(request)

  async def _invoke[Result](self, request: Callable[[], Awaitable[Result]]) -> tuple[Result, float, int]:
    attempt = 1
    while True:
      started = time.monotonic()
      try:
        return await request(), time.monotonic() - started, attempt
      except Exception as error:
        failure = ExternalServiceError(PROVIDER, 'judge', error)
        retry_delay = GeminiLlmJudgeClient._retry_delay_seconds(failure)
        if retry_delay is None or attempt >= self._max_attempts:
          raise failure from error
        attempt += 1
        await asyncio.sleep(retry_delay)


class _NoSylloEvalJudge:
  """The judge client of the compared metrics' constructors: the baseline metrics judge through their framework."""

  async def judge[Payload: BaseModel](self, request: LlmJudgeRequest[Payload]) -> LlmJudgeResponse[Payload]:
    raise RuntimeError('Baseline metrics judge through their framework, not through a Syllo-eval judge client.')

  async def aclose(self) -> None:
    pass


NO_SYLLO_EVAL_JUDGE = _NoSylloEvalJudge()


def misaligned_result(
  metric_name: str,
  message: str,
  responses: Sequence[LlmJudgeResponse],
  output_token_limit: int,
  **metadata: Any,
) -> MetricComputationResult:
  """A unit whose verdicts, from its last call, do not match its items: misaligned, or truncated at the output limit."""
  response = responses[-1]
  return MetricComputationResult(
    score=None,
    status=MetricComputationStatus.FAILED,
    reasoning=f'Failed to compute {metric_name}: {message}',
    metadata={**metadata, 'failure': mismatch_kind(response, output_token_limit).value, **judge_metadata(responses)},
    error_message=message,
    raw_output=response.output.model_dump(mode='json'),
  )


def node_text(item: RetrievedItem) -> str:
  """A retrieved document as the baselines give it to their judges, as DeepEval's retrieval-context nodes carry it:
  its title, if any, a blank line, then its content."""
  return '\n\n'.join(part for part in (item.item.title, item.item.content) if part)
