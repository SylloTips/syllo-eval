"""The single judge client shared by every experiment metric.

Experiment services disable the built-in metrics, so they never allocate a judge of their own: built-in metric classes
and the experiment metrics all receive this client. It pins the model, thinking level, timeout and retries from the
experiment config, and applies one concurrency limit to every judge call of a run. A request identical to an earlier
one of the same sample gets its verdict without a new call; only the first metric to receive a verdict reports its
tokens, and a call no metric waits for any more is cancelled. In the main arm, a per-document
contextual precision verdict is also stored and reused by later runs of the same repetition and judge settings, with
its original usage. ``judge_metrics`` binds each experiment arm's metrics to it.
"""

import asyncio
import hashlib
import sqlite3
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.judge.failures import JudgeFailureKind
from syllo_eval.evaluation.metrics.contracts import EvaluationMetric
from syllo_eval.evaluation.metrics.implementations.answer.correctness_judge import AnswerCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.plan.correctness_judge import PlanCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.rag.contextual_precision_judge import (
  ContextualPrecisionDocumentJudgeMetric,
  ContextualPrecisionItemJudgePayload,
)
from syllo_eval.evaluation.plan_executor import sample_cache
from syllo_eval.infrastructure import DatabaseManager
from syllo_eval.infrastructure.llm_judge.base import LangChainLlmJudgeClient
from syllo_eval.infrastructure.llm_judge.gemini import GeminiLlmJudgeClient
from syllo_eval.settings import GeminiJudgeSettings, OpenAIJudgeSettings

from ablation_metrics import (
  SEARCH_SPAN_TYPE,
  AnswerCorrectnessWT,
  ContextualPrecisionSC,
  GoldClaimsContextualRecall,
  GoldClaimsContextualRecallSC,
  OrbitalsClaimsContextualRecall,
  PlanCorrectnessWT,
  stored_span_loader,
)
from config import Benchmark, JudgeConfig

JudgeSettings = GeminiJudgeSettings | OpenAIJudgeSettings
JudgeChatModel = ChatGoogleGenerativeAI | ChatOpenAI
Arm = Literal['main', 'sc', 'wt']
ARMS: tuple[Arm, ...] = ('main', 'sc', 'wt')
# Failures that are outcomes of the judge: the unit counts as wrong (METHODOLOGY.md, Failures). Any other failed unit,
# such as one with a provider error, is unscored and must run again, so a judge step that has one is not complete.
JUDGE_OUTCOMES = frozenset(
  kind.value
  for kind in (
    JudgeFailureKind.MISALIGNED,
    JudgeFailureKind.TRUNCATED,
    JudgeFailureKind.INVALID_OUTPUT,
    JudgeFailureKind.CONTEXT_OVERFLOW,
    JudgeFailureKind.TIMEOUT,
  )
)


class ConfiguredTemperatureJudgeClient:
  """Applies the configured temperature to every request; built-in metrics hardcode 0.0."""

  def __init__(self, inner: LlmJudgeClient, temperature: float):
    self._inner = inner
    self._temperature = temperature
    self.provider = getattr(inner, 'provider', None)
    self.models = getattr(inner, 'models', ())

  async def judge[Payload: BaseModel](self, request: LlmJudgeRequest[Payload]) -> LlmJudgeResponse[Payload]:
    return await self._inner.judge(request.model_copy(update={'temperature': self._temperature}))

  async def aclose(self) -> None:
    await self._inner.aclose()


@dataclass
class _SharedCall:
  task: asyncio.Task[Any]
  waiters: int = 0
  charged: bool = False


JudgeCall = Callable[[], Coroutine[Any, Any, LlmJudgeResponse[Any]]]


async def shared_call(key: Any, run: JudgeCall) -> LlmJudgeResponse[Any]:
  calls: dict[Any, _SharedCall] | None = sample_cache.get(None)
  if calls is None:
    return await run()
  call = calls.get(key)
  if call is None or call.task.cancelling():
    call = calls[key] = _SharedCall(asyncio.create_task(run()))
    call.task.add_done_callback(
      lambda done: (done.cancelled() or done.exception()) and calls.get(key) is call and calls.pop(key)
    )
  call.waiters += 1
  try:
    response = await asyncio.shield(call.task)
  except asyncio.CancelledError:
    call.waiters -= 1
    if not call.waiters:
      call.task.cancel()
      await asyncio.gather(call.task, return_exceptions=True)
    raise
  if not call.charged:
    call.charged = True
    return response
  usage = None if response.usage is None else dict.fromkeys(response.usage, 0)
  return response.model_copy(update={'usage': usage, 'retry_usage': None, 'latency_seconds': 0.0})


class ReusingJudgeClient:
  def __init__(self, inner: LlmJudgeClient):
    self._inner = inner

  async def judge[Payload: BaseModel](self, request: LlmJudgeRequest[Payload]) -> LlmJudgeResponse[Payload]:
    model = request.response_model
    fields = request.model_dump_json(exclude={'response_model'})
    key = ('judge', hashlib.sha256(f'{model.__module__}.{model.__qualname__}\0{fields}'.encode()).hexdigest())
    return await shared_call(key, lambda: self._inner.judge(request))

  async def aclose(self) -> None:
    await self._inner.aclose()


class VerdictStore:
  def __init__(self, path: Path, scope: str):
    self._path = path
    self._scope = scope
    self._db: sqlite3.Connection | None = None

  def _connection(self) -> sqlite3.Connection:
    if self._db is None:
      self._path.parent.mkdir(parents=True, exist_ok=True)
      db = sqlite3.connect(self._path, isolation_level=None)
      try:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS verdicts (key TEXT PRIMARY KEY, response TEXT NOT NULL)')
      except BaseException:
        db.close()
        raise
      self._db = db
    return self._db

  async def judged(
    self, fields: str, response_type: type[LlmJudgeResponse[Any]], run: JudgeCall
  ) -> LlmJudgeResponse[Any]:
    db = self._connection()
    key = hashlib.sha256(f'{self._scope}\0{fields}'.encode()).hexdigest()
    select = 'SELECT response FROM verdicts WHERE key = ?'
    row = db.execute(select, (key,)).fetchone()
    if row is not None:
      return response_type.model_validate_json(row[0])
    response = await run()
    db.execute('INSERT OR IGNORE INTO verdicts VALUES (?, ?)', (key, response.model_dump_json()))
    stored = response_type.model_validate_json(db.execute(select, (key,)).fetchone()[0])
    return response.model_copy(update={'output': stored.output})

  def close(self) -> None:
    if self._db is not None:
      self._db.close()


class StoredPrecisionJudgeClient:
  def __init__(self, inner: LlmJudgeClient, path: Path, scope: str):
    self._inner = inner
    self._store = VerdictStore(path, scope)

  async def judge[Payload: BaseModel](self, request: LlmJudgeRequest[Payload]) -> LlmJudgeResponse[Payload]:
    if request.response_model is not ContextualPrecisionItemJudgePayload:
      return await self._inner.judge(request)
    fields = request.model_dump_json(exclude={'response_model'})
    response_type = LlmJudgeResponse[request.response_model]  # type: ignore[name-defined]
    return await self._store.judged(fields, response_type, lambda: self._inner.judge(request))

  async def aclose(self) -> None:
    self._store.close()
    await self._inner.aclose()


def judge_settings(config: JudgeConfig) -> JudgeSettings:
  return OpenAIJudgeSettings() if config.provider == 'openai' else GeminiJudgeSettings()


def build_chat_model(config: JudgeConfig, settings: JudgeSettings) -> JudgeChatModel:
  """The judge model of every framework: the API key comes from ``settings``, the rest from the experiment config."""
  if config.provider == 'openai':
    return ChatOpenAI(
      model=config.model,
      api_key=None if settings.api_key is None else SecretStr(settings.api_key),
      base_url=config.base_url,
      timeout=config.timeout_seconds,
      max_retries=config.max_retries,
      reasoning_effort=config.reasoning_effort,
      use_responses_api=False,
    )
  return ChatGoogleGenerativeAI(
    model=config.model,
    api_key=settings.api_key,
    timeout=config.timeout_seconds,
    # The callers retry rate limits themselves, honouring the server's retry hints.
    max_retries=1,
    convert_system_message_to_human=True,
    thinking_level=config.thinking_level,
  )


async def close_chat_model(chat_model: JudgeChatModel) -> None:
  if isinstance(chat_model, ChatOpenAI):
    await chat_model.root_async_client.close()
  else:
    await chat_model.async_client.aclose()


@asynccontextmanager
async def open_judge_client(
  config: JudgeConfig, settings: JudgeSettings, verdict_store: Path | None = None, repetition: int = 1
) -> AsyncIterator[LlmJudgeClient]:
  """Yield the shared judge. ``settings`` supplies the API key; everything else comes from the experiment config.
  With ``verdict_store``, per-document contextual precision verdicts are reused across the runs of ``repetition``."""
  chat_model = build_chat_model(config, settings)
  client: LlmJudgeClient
  if config.provider == 'openai':
    client = LangChainLlmJudgeClient(
      provider_name='openai',
      model=config.model,
      max_concurrent_requests=config.max_concurrent_requests,
      chat_model=chat_model,
      structured_output_method='json_schema',
      max_tokens_option='max_tokens',
      output_attempts=config.output_attempts,
    )
  else:
    assert isinstance(settings, GeminiJudgeSettings)
    client = GeminiLlmJudgeClient(
      settings.model_copy(
        update={'model': config.model, 'max_retries': config.max_retries, 'output_attempts': config.output_attempts}
      ),
      max_concurrent_requests=config.max_concurrent_requests,
      chat_model=chat_model,
    )
  judge: LlmJudgeClient = ConfiguredTemperatureJudgeClient(client, config.temperature)
  if verdict_store is not None:
    scope = f'{config.model_dump_json(include={"model", "temperature", "thinking_level"})}\0{repetition}'
    judge = StoredPrecisionJudgeClient(judge, verdict_store, scope)
  try:
    yield ReusingJudgeClient(judge)
  finally:
    if isinstance(judge, StoredPrecisionJudgeClient):
      await judge.aclose()
    # The judge client leaves an injected chat model to its owner.
    await close_chat_model(chat_model)


def judge_metrics(
  benchmark: Benchmark, arm: Arm, *, judge: LlmJudgeClient, db_manager: DatabaseManager, output_token_limit: int
) -> list[EvaluationMetric]:
  """The metrics of ``arm`` on ``benchmark``, bound to ``judge``; empty when the arm does not apply to it.

  ``main`` is Syllo-eval itself; ``sc`` judges every document or claim of a unit in one call (RQ1 Relevance and Fact
  Support); ``wt`` reads the whole trace (RQ1 Answers and Plans).
  """
  search = (SEARCH_SPAN_TYPE,)
  if benchmark == 'tau2':
    if arm == 'main':
      return [PlanCorrectnessJudgeMetric(judge_client=judge)]
    return [PlanCorrectnessWT(judge_client=judge, load_spans=stored_span_loader(db_manager))] if arm == 'wt' else []
  if arm == 'main':
    recall = GoldClaimsContextualRecall if benchmark == 'erb' else OrbitalsClaimsContextualRecall
    return [
      AnswerCorrectnessJudgeMetric(judge_client=judge),
      ContextualPrecisionDocumentJudgeMetric(judge_client=judge, target_span_types=search),
      recall(judge_client=judge),
    ]
  if arm == 'sc':
    precision = ContextualPrecisionSC(
      judge_client=judge, output_token_limit=output_token_limit, target_span_types=search
    )
    if benchmark == 'wixqa':
      return [precision]
    return [precision, GoldClaimsContextualRecallSC(judge_client=judge, output_token_limit=output_token_limit)]
  return (
    [AnswerCorrectnessWT(judge_client=judge, load_spans=stored_span_loader(db_manager))] if benchmark == 'erb' else []
  )
