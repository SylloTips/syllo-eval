"""The promptfoo baseline: promptfoo 0.126.0, called on the units of the main pass.

Promptfoo is a Node.js framework. Its checks, which it calls assertions, run in a Node.js worker
(``promptfoo_worker/worker.mjs``), one per run. Each judge call of a check comes back to Python, where
``PromptfooJudge`` sends it to the shared judge model; promptfoo then reads the judge's reply with its own code and
grades the check. Each metric subclasses the Syllo-eval metric it is compared with and replaces only how it judges, so
units, skip rules and result metadata stay those of the compared metric, and so does scoring for retrieval:

- ``PromptfooContextRelevance``: ``context-relevance`` on each document of a ranking, one call per document. A document
  is relevant when promptfoo's check passes, and contextual precision scores the verdicts.
- ``PromptfooGoldClaimsContextRecall`` and ``PromptfooOrbitalsClaimsContextRecall``: ``context-recall`` over all the
  claims of a unit in one call, given one claim per line as the expected answer. Its classifications are matched to
  the claims by position, and contextual recall scores them.
- ``PromptfooFactuality``: ``factuality``, with the expected answer as the reference. Its score, 1.0 or 0.0, is the
  result.

Promptfoo has no judge that grades a plan against a reference plan, so plans have no promptfoo arm. Every judge call is
recorded as a judge response, so that run reports count promptfoo's calls and tokens as they count Syllo-eval's, and
failed units record the same failure classes.
"""

import asyncio
import json
import logging
import os
import re
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from itertools import count
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ConfigDict, JsonValue
from pydantic_settings import SettingsConfigDict

from syllo_eval.evaluation.judge import LlmJudgeResponse, judge_metadata
from syllo_eval.evaluation.judge.base import aggregate_usage
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.metric_support.agent_outputs import display_text, extract_final_answer
from syllo_eval.evaluation.metric_support.retrieved_context import RetrievedItem
from syllo_eval.evaluation.metrics.contracts import EvaluationMetric, MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.answer.correctness_judge import AnswerCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.rag.contextual_precision_judge import (
  ContextualPrecisionDocumentJudgeMetric,
  ContextualPrecisionJudgment,
)
from syllo_eval.evaluation.metrics.implementations.rag.contextual_recall_judge import ContextualRecallJudgment
from syllo_eval.infrastructure.exceptions import JudgeOutputError
from syllo_eval.model import GroundTruth, MetricComputationStatus, Span
from syllo_eval.settings import EnvSettings, GeminiJudgeSettings

from ablation_metrics import SEARCH_SPAN_TYPE, GoldClaimsContextualRecall
from baseline_judge import NO_SYLLO_EVAL_JUDGE, PROVIDER, BaselineJudge, JudgeText, misaligned_result, node_text
from benchmarks.orbitals_claims import CLAIMS_KEY as ORBITALS_CLAIMS_KEY
from config import Benchmark, JudgeConfig
from judge import VerdictStore, build_chat_model, shared_call

logger = logging.getLogger(__name__)

WORKER_DIR = Path(__file__).resolve().parent / 'promptfoo_worker'
# The pinned release; the worker must run exactly this one.
PROMPTFOO_VERSION: str = json.loads((WORKER_DIR / 'package.json').read_text())['dependencies']['promptfoo']
# The oldest Node.js release that promptfoo supports.
MINIMUM_NODE_VERSION = (22, 22)
# The baseline's metrics, keyed by the names the CLI selects them with.
METRIC_KEYS = ('relevance', 'recall', 'answer')

_SETUP = 'The worker needs Node.js 22.22 or later (PROMPTFOO_WORKER_NODE) and `npm ci` in experiments/promptfoo_worker.'
# A grading prompt holds every document of a unit, so a message can be far longer than asyncio's default line limit.
_LINE_LIMIT = 256 * 1024 * 1024
_START_SECONDS = 120
_STOP_SECONDS = 10
_ROLES: dict[str, type[BaseMessage]] = {'system': SystemMessage, 'user': HumanMessage, 'assistant': AIMessage}
_NUMBERED = re.compile(r'\W*(\d+)[.)](?!\d)')


class PromptfooWorkerSettings(EnvSettings):
  """The Node.js that runs the worker: a command on the path or a file, from ``PROMPTFOO_WORKER_NODE``."""

  model_config = SettingsConfigDict(env_prefix='PROMPTFOO_WORKER_')

  node: str = 'node'


class PromptfooWorkerError(RuntimeError):
  """The worker stopped, or a check failed in promptfoo, which happens only on input that promptfoo refuses."""

  def __init__(self, message: str, *, usage: dict[str, int] | None = None):
    super().__init__(message)
    self.usage = usage


def worker_environment() -> dict[str, str]:
  """The worker's environment: this process's, with promptfoo offline unless the environment sets otherwise."""
  switches = {
    # No telemetry, no update checks, and no grading or generation on promptfoo's servers.
    'PROMPTFOO_DISABLE_TELEMETRY': '1',
    'PROMPTFOO_DISABLE_UPDATE': '1',
    'PROMPTFOO_DISABLE_REMOTE_GENERATION': '1',
    # No cache of judge replies: every grading prompt reaches the shared judge, which records its calls.
    'PROMPTFOO_CACHE_ENABLED': 'false',
    # Promptfoo's files go to the gitignored outputs folder, and its logs to stderr.
    'PROMPTFOO_CONFIG_DIR': str(Path(__file__).resolve().parent / 'outputs' / 'promptfoo'),
    'PROMPTFOO_LOG_TO_STDERR': 'true',
  }
  # LOG_LEVEL is also Syllo-eval's, in its own spelling: promptfoo logs its warnings and errors only.
  return {**switches, **os.environ, 'LOG_LEVEL': 'warn'}


class PromptfooWorker:
  """The worker of a run: it runs promptfoo's checks and passes each of their judge calls back to the caller.

  The checks of concurrent units share it, and each check answers its own judge calls in its own task.
  """

  def __init__(self, process: asyncio.subprocess.Process):
    self._process = process
    self._ids = count(1)
    self._inboxes: dict[int, asyncio.Queue[dict[str, Any]]] = {}
    self._ready: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    self._exited: PromptfooWorkerError | None = None
    self._stderr: deque[str] = deque(maxlen=20)
    self._write_lock = asyncio.Lock()
    self._logs = asyncio.create_task(self._read_logs())
    self._messages = asyncio.create_task(self._read_messages())

  async def check(
    self,
    judge: Callable[[str], Awaitable[LlmJudgeResponse[JudgeText]]],
    *,
    assertion: Mapping[str, JsonValue],
    variables: Mapping[str, JsonValue],
    prompt: str,
    output: str = '',
  ) -> tuple[dict[str, Any], list[LlmJudgeResponse[JudgeText]]]:
    """Run one check on ``output``, answering each of its judge calls with ``judge``, and return promptfoo's grading
    result with the judge's responses. A judge call that raises fails the check with its error, once promptfoo is
    done with it; a later call of the same check gets no reply from the judge."""
    if self._exited is not None:
      raise self._exited
    check_id = next(self._ids)
    inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    self._inboxes[check_id] = inbox
    responses: list[LlmJudgeResponse[JudgeText]] = []
    error: Exception | None = None
    call: int | None = None
    try:
      request = {'op': 'check', 'id': check_id, 'assertion': assertion, 'vars': variables, 'prompt': prompt}
      await self._send({**request, 'output': output})
      while True:
        message = await inbox.get()
        if message['op'] == 'judge':
          call = message['call']
          reply: dict[str, Any] = {'op': 'judged', 'id': check_id, 'call': call}
          if error is None:
            try:
              response = await judge(message['prompt'])
            except Exception as exc:
              error = exc
            else:
              responses.append(response)
              reply['output'] = response.output.text
          if error is not None:
            reply['error'] = f'{type(error).__name__}: {error}'
          await self._send(reply)
          call = None
        elif error is not None:
          raise error
        elif message['op'] == 'result':
          return message['result'], responses
        elif message['op'] == 'failed':
          raise PromptfooWorkerError(f'promptfoo refused a {assertion["type"]} check: {message["error"]}')
        else:
          raise PromptfooWorkerError(message['error'])
    except PromptfooWorkerError as stopped:
      usage = aggregate_usage([response.usage for response in responses])
      raise PromptfooWorkerError(str(stopped), usage=usage) from stopped
    finally:
      del self._inboxes[check_id]
      if call is not None and self._exited is None:
        # Cancelled while the judge answered: promptfoo still finishes the check, and its result is dropped.
        self._write({'op': 'judged', 'id': check_id, 'call': call, 'error': 'cancelled'})

  async def _started(self) -> None:
    """Wait until promptfoo is loaded, and check that it is the pinned release, on a Node.js it supports."""
    try:
      ready = await asyncio.wait_for(asyncio.shield(self._ready), _START_SECONDS)
    except (PromptfooWorkerError, TimeoutError) as error:
      reason = str(error) or f'promptfoo did not load within {_START_SECONDS} seconds'
      raise ValueError(f'The promptfoo worker did not start: {reason}. {_SETUP}') from error
    node = tuple(int(part) for part in ready['node'].lstrip('v').split('.')[:2])
    if node < MINIMUM_NODE_VERSION:
      raise ValueError(f'promptfoo {PROMPTFOO_VERSION} runs on Node.js {ready["node"]}. {_SETUP}')
    if ready['promptfoo'] != PROMPTFOO_VERSION:
      raise ValueError(
        f'promptfoo {ready["promptfoo"]} is installed, but the baseline pins {PROMPTFOO_VERSION}. {_SETUP}'
      )

  async def _send(self, message: dict[str, Any]) -> None:
    async with self._write_lock:
      self._write(message)
      stdin = self._process.stdin
      assert stdin is not None
      try:
        await stdin.drain()
      except ConnectionError as error:
        # The worker exited: its exit, with its last logs, says why.
        await asyncio.wait({self._messages}, timeout=_STOP_SECONDS)
        raise self._exited or PromptfooWorkerError('the promptfoo worker stopped reading its input') from error

  def _write(self, message: dict[str, Any]) -> None:
    stdin = self._process.stdin
    assert stdin is not None
    # Once the worker's input is closed, nothing more reaches it, and a waiting check fails when it exits.
    if not stdin.is_closing():
      stdin.write(json.dumps(message).encode() + b'\n')

  async def _read_messages(self) -> None:
    stdout = self._process.stdout
    assert stdout is not None
    try:
      while line := await stdout.readline():
        message = json.loads(line)
        if message['op'] == 'ready':
          self._ready.set_result(message)
        elif (inbox := self._inboxes.get(message['id'])) is not None:
          inbox.put_nowait(message)
        elif message['op'] == 'judge':
          # A check given up, as a cancelled unit's is: promptfoo still finishes it.
          self._write({'op': 'judged', 'id': message['id'], 'call': message['call'], 'error': 'cancelled'})
    except BaseException:
      # Without its messages no check can finish, so the worker stops, and every waiting check fails.
      self._kill()
      raise
    finally:
      returncode = await self._process.wait()
      await asyncio.gather(self._logs, return_exceptions=True)
      logs = ' | '.join(self._stderr) or 'no output on stderr'
      self._exited = PromptfooWorkerError(f'the promptfoo worker exited with code {returncode} ({logs})')
      if not self._ready.done():
        self._ready.set_exception(self._exited)
      for inbox in self._inboxes.values():
        inbox.put_nowait({'op': 'exited', 'error': str(self._exited)})

  async def _read_logs(self) -> None:
    stderr = self._process.stderr
    assert stderr is not None
    while line := await stderr.readline():
      if text := line.decode(errors='replace').rstrip():
        self._stderr.append(text)
        logger.warning('promptfoo: %s', text)

  async def _stop(self) -> None:
    """Stop the worker: it exits when its input ends, and is killed if it is still running after a few seconds."""
    stdin = self._process.stdin
    assert stdin is not None
    stdin.close()
    try:
      await asyncio.wait_for(asyncio.shield(self._process.wait()), _STOP_SECONDS)
    except TimeoutError:
      pass
    finally:
      self._kill()
      await asyncio.gather(self._messages, self._logs, return_exceptions=True)
      if self._ready.done() and not self._ready.cancelled():
        # Mark a start failure that nobody waited for as seen.
        self._ready.exception()

  def _kill(self) -> None:
    if self._process.returncode is None:
      with suppress(ProcessLookupError):
        self._process.kill()


@asynccontextmanager
async def open_promptfoo_worker(node: str) -> AsyncIterator[PromptfooWorker]:
  """Start the worker with ``node``, wait until promptfoo is loaded, and stop it at the end, on failure too."""
  try:
    process = await asyncio.create_subprocess_exec(
      node,
      str(WORKER_DIR / 'worker.mjs'),
      stdin=asyncio.subprocess.PIPE,
      stdout=asyncio.subprocess.PIPE,
      stderr=asyncio.subprocess.PIPE,
      cwd=WORKER_DIR,
      env=worker_environment(),
      limit=_LINE_LIMIT,
    )
  except OSError as error:
    raise ValueError(f'Node.js did not start ({node}): {error}. {_SETUP}') from error
  worker = PromptfooWorker(process)
  try:
    await worker._started()
    yield worker
  finally:
    await worker._stop()


def grading_messages(prompt: str) -> list[BaseMessage]:
  """A grading prompt as promptfoo's Gemini provider sends it: a JSON list of chat messages as those messages, with
  system messages as the system instruction, and any other prompt as one user message. A prompt of system messages
  only goes out as one user message, as Gemini requires."""
  try:
    chat = json.loads(prompt)
  except json.JSONDecodeError:
    chat = None
  if not isinstance(chat, list) or not chat:
    return [HumanMessage(prompt)]
  if not all(
    isinstance(item, dict) and item.get('role') in _ROLES and isinstance(item.get('content'), str) for item in chat
  ):
    return [HumanMessage(prompt)]
  if all(item['role'] == 'system' for item in chat):
    return [HumanMessage([{'type': 'text', 'text': item['content']} for item in chat])]
  return [_ROLES[item['role']](item['content']) for item in chat]


class PromptfooGrade(BaseModel):
  """A check's grading of the judge's reply: the reply, then promptfoo's verdict, score, reason and metadata."""

  model_config = ConfigDict(extra='forbid')

  text: str
  passed: bool
  score: float
  reason: str
  metadata: dict[str, JsonValue]


class PromptfooJudge:
  """The shared judge model as promptfoo's Gemini provider calls it, judging the checks of a running worker.

  Each grading prompt goes out as ``grading_messages`` turns it into messages. The reply is plain text, with no output
  limit, as promptfoo's Gemini provider sets none, and promptfoo parses it. The rest is the shared judge's
  (``baseline_judge.BaselineJudge``).
  """

  def __init__(
    self,
    chat_model: ChatGoogleGenerativeAI,
    *,
    worker: PromptfooWorker,
    temperature: float,
    max_concurrent_requests: int,
    max_attempts: int,
    verdicts: VerdictStore | None = None,
  ):
    # Promptfoo's Gemini provider sends system messages as the system instruction.
    self._judge = BaselineJudge(
      chat_model.model_copy(update={'convert_system_message_to_human': False}),
      temperature=temperature,
      max_concurrent_requests=max_concurrent_requests,
      max_attempts=max_attempts,
    )
    self._worker = worker
    self._verdicts = verdicts

  async def reply(self, prompt: str) -> LlmJudgeResponse[JudgeText]:
    """The judge's reply to one grading prompt of promptfoo's."""
    return await self._judge.generate_text(grading_messages(prompt))

  async def grade(
    self,
    *,
    assertion: Mapping[str, JsonValue],
    variables: Mapping[str, JsonValue],
    prompt: str,
    output: str = '',
    reuse: bool = False,
  ) -> LlmJudgeResponse[PromptfooGrade]:
    """Run one check that makes one judge call, and return that call with promptfoo's grading as its output.

    A reply promptfoo cannot read fails as an invalid output, with its usage, as a structured output that does not
    parse fails in the other baselines. With ``reuse``, an identical check is graded once per sample, and its grading
    is stored for later runs, as OpenEvals' relevance verdicts are; a failed check is neither shared nor stored.
    """

    def run() -> Coroutine[Any, Any, LlmJudgeResponse[Any]]:
      return self._graded(assertion=assertion, variables=variables, prompt=prompt, output=output)

    if not reuse:
      return await run()
    # Promptfoo renders the same grading prompt from the same check.
    check = json.dumps({'assertion': assertion, 'vars': variables, 'prompt': prompt, 'output': output}, sort_keys=True)
    verdicts = self._verdicts
    stored = run if verdicts is None else lambda: verdicts.judged(check, LlmJudgeResponse[PromptfooGrade], run)
    return await shared_call(('promptfoo', check), stored)

  async def _graded(
    self, *, assertion: Mapping[str, JsonValue], variables: Mapping[str, JsonValue], prompt: str, output: str
  ) -> LlmJudgeResponse[PromptfooGrade]:
    result, responses = await self._worker.check(
      self.reply, assertion=assertion, variables=variables, prompt=prompt, output=output
    )
    if len(responses) != 1:
      raise PromptfooWorkerError(f'A {assertion["type"]} check made {len(responses)} judge calls instead of one.')
    [response] = responses
    metadata = result.get('metadata') or {}
    if metadata.get('graderError'):
      message = f'promptfoo could not read the judge output: {result["reason"]}'
      raise JudgeOutputError(PROVIDER, message, usage=response.usage)
    grade = PromptfooGrade(
      text=response.output.text,
      passed=result['pass'],
      score=result['score'],
      reason=result['reason'],
      metadata=metadata,
    )
    return LlmJudgeResponse[PromptfooGrade].model_validate({**response.model_dump(exclude={'output'}), 'output': grade})


def _documents(items: Sequence[RetrievedItem]) -> list[JsonValue]:
  """Retrieved context as promptfoo takes it: one chunk per document, which it joins with blank lines."""
  return [node_text(item) for item in items]


class PromptfooContextRelevance(ContextualPrecisionDocumentJudgeMetric):
  """Promptfoo's context relevance of each document of a ranking, one call per document, scored as precision."""

  metric_name = 'promptfoo_context_relevance'
  metric_description = f'promptfoo {PROMPTFOO_VERSION} context relevance of each ranked document, scored as precision.'

  def __init__(
    self, *, judge: PromptfooJudge, output_token_limit: int, target_span_types: Sequence[str] = ('agent_root',)
  ):
    super().__init__(judge_client=NO_SYLLO_EVAL_JUDGE, target_span_types=target_span_types)
    self._judge = judge
    self._output_token_limit = output_token_limit

  async def judge_items(
    self, span: Span, ground_truth: GroundTruth, rankings: list[list[RetrievedItem]]
  ) -> tuple[list[LlmJudgeResponse], list[ContextualPrecisionJudgment]] | MetricComputationResult:
    ranked_items = [(rank, item) for items in rankings for rank, item in enumerate(items, start=1)]
    query = span.semantics.request or '<empty>'
    responses, failure = await judge_batch(
      (
        self._judge.grade(
          assertion={'type': 'context-relevance'},
          variables={'query': query, 'context': _documents([item])},
          prompt=query,
          reuse=True,
        )
        for _, item in ranked_items
      ),
      max_output_tokens=self._output_token_limit,
    )
    if failure is not None:
      return failure
    return responses, [
      ContextualPrecisionJudgment(
        rank=rank, retrieved_id=item.retrieved_id, relevant=response.output.passed, reasoning=response.output.text
      )
      for (rank, item), response in zip(ranked_items, responses)
    ]


class PromptfooGoldClaimsContextRecall(GoldClaimsContextualRecall):
  """Promptfoo's context recall over the ERB gold claims: all claims judged in one call, matched by position."""

  metric_name = 'promptfoo_context_recall_gold_claims'
  metric_description = f'promptfoo {PROMPTFOO_VERSION} context recall over the ERB gold claims, in one call.'

  def __init__(
    self, *, judge: PromptfooJudge, output_token_limit: int, target_span_types: Sequence[str] = ('agent_root',)
  ):
    super().__init__(judge_client=NO_SYLLO_EVAL_JUDGE, target_span_types=target_span_types)
    self._judge = judge
    self._output_token_limit = output_token_limit

  async def judge_claims(
    self,
    span: Span,
    retrieved_items: list[RetrievedItem],
    claims: list[str],
    *,
    prior_responses: Sequence[LlmJudgeResponse] = (),
  ) -> tuple[list[LlmJudgeResponse], list[ContextualRecallJudgment]] | MetricComputationResult:
    # Promptfoo's judge classifies each sentence of the expected answer, so each claim takes one line.
    if any('\n' in claim for claim in claims):
      raise ValueError('Promptfoo recall gives one claim per line, so a claim cannot span several lines.')
    grade = self._judge.grade(
      # The claims reach promptfoo as a variable, which it inserts as they are, never rendering them as a template.
      assertion={'type': 'context-recall', 'value': '{{ claims }}'},
      variables={'claims': '\n'.join(claims), 'context': _documents(retrieved_items)},
      prompt=span.semantics.request or '<empty>',
    )
    responses, failure = await judge_batch(
      [grade], prior_responses=prior_responses, max_output_tokens=self._output_token_limit
    )
    if failure is not None:
      return failure
    [response] = responses
    attributions = response.output.metadata.get('sentenceAttributions') or []
    # The lines promptfoo classified, those holding an attribution token, give each claim its reasoning.
    lines = [
      line
      for line in response.output.text.split('\n')
      if '[attributed]' in line.lower() or '[not attributed]' in line.lower()
    ]
    numbers = [int(match[1]) if (match := _NUMBERED.match(line)) else rank for rank, line in enumerate(lines, 1)]
    if len(attributions) != len(claims) or numbers != list(range(1, len(claims) + 1)):
      message = f'promptfoo returned {len(attributions)} context recall classifications for {len(claims)} statements.'
      if len(attributions) == len(numbers) == len(claims):
        message = f'promptfoo numbered its context recall classifications {numbers}, for {len(claims)} statements.'
      return misaligned_result(
        self.name,
        message,
        [*prior_responses, *responses],
        self._output_token_limit,
        variant=self.variant,
        retrieval_kind=self.variant,
      )
    return responses, [
      ContextualRecallJudgment(
        statement=claim, attributable=attribution['attributed'] is True, supporting_retrieved_ids=[], reasoning=line
      )
      for claim, attribution, line in zip(claims, attributions, lines)
    ]


class PromptfooOrbitalsClaimsContextRecall(PromptfooGoldClaimsContextRecall):
  """The same over the Orbitals claims of a WixQA expected answer, as the main pass scores WixQA's recall."""

  claims_key = ORBITALS_CLAIMS_KEY
  metric_name = 'promptfoo_context_recall_orbitals_claims'
  metric_description = (
    f'promptfoo {PROMPTFOO_VERSION} context recall over the Orbitals claims of the WixQA expected answer, in one call.'
  )


class PromptfooFactuality(AnswerCorrectnessJudgeMetric):
  """Promptfoo's factuality of the answer against the expected one, in one call: its score, 1.0 or 0.0."""

  metric_name = 'promptfoo_factuality'
  metric_description = f'promptfoo {PROMPTFOO_VERSION} factuality of the answer against the expected one.'

  def __init__(self, *, judge: PromptfooJudge, output_token_limit: int):
    super().__init__(judge_client=NO_SYLLO_EVAL_JUDGE)
    self._judge = judge
    self._output_token_limit = output_token_limit

  async def compute(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    # Also support direct compute() calls that bypass the planner.
    if reason := self.input_skip_reason(span):
      return MetricComputationResult(score=None, status=MetricComputationStatus.SKIPPED, error_message=reason)
    grade = self._judge.grade(
      # The expected answer reaches promptfoo as a variable, which it inserts as is, never rendering it as a template.
      assertion={'type': 'factuality', 'value': '{{ expected }}'},
      variables={'expected': self._extract_expected_answer(ground_truths.get(self.ground_truth_keys[0]))},
      prompt=display_text(span.semantics.request),
      output=extract_final_answer(span),
    )
    responses, failure = await judge_batch([grade], max_output_tokens=self._output_token_limit)
    if failure is not None:
      return failure
    [response] = responses
    return MetricComputationResult(
      score=response.output.score, reasoning=response.output.reason, metadata=judge_metadata(responses)
    )


def promptfoo_metrics(
  benchmark: Benchmark, judge: PromptfooJudge, *, output_token_limit: int
) -> dict[str, EvaluationMetric]:
  """The baseline's metrics for ``benchmark`` by key: one for each judge metric of the main arm that promptfoo has, so
  none for τ²-bench, whose plans promptfoo cannot grade against a reference plan."""
  if benchmark == 'tau2':
    return {}
  recall = PromptfooGoldClaimsContextRecall if benchmark == 'erb' else PromptfooOrbitalsClaimsContextRecall
  return {
    'relevance': PromptfooContextRelevance(
      judge=judge, output_token_limit=output_token_limit, target_span_types=(SEARCH_SPAN_TYPE,)
    ),
    'recall': recall(judge=judge, output_token_limit=output_token_limit),
    'answer': PromptfooFactuality(judge=judge, output_token_limit=output_token_limit),
  }


@asynccontextmanager
async def open_promptfoo_judge(
  config: JudgeConfig, settings: GeminiJudgeSettings, verdict_store: Path | None = None
) -> AsyncIterator[PromptfooJudge]:
  """Yield the shared judge as promptfoo calls it, with a running worker: the model, temperature, concurrency and
  retries of ``config``, and the Node.js of ``PromptfooWorkerSettings``. With ``verdict_store``, relevance verdicts
  are reused across runs, as the main arm reuses its CP verdicts."""
  chat_model = build_chat_model(config, settings)
  # A stored grading holds promptfoo's prompt and parsing as well as the judge's reply.
  scope = f'{config.model_dump_json(include={"model", "temperature", "thinking_level"})}\0promptfoo {PROMPTFOO_VERSION}'
  verdicts = None if verdict_store is None else VerdictStore(verdict_store, scope)
  try:
    async with open_promptfoo_worker(PromptfooWorkerSettings().node) as worker:
      yield PromptfooJudge(
        chat_model,
        worker=worker,
        temperature=config.temperature,
        max_concurrent_requests=config.max_concurrent_requests,
        max_attempts=config.max_retries,
        verdicts=verdicts,
      )
  finally:
    if verdicts is not None:
      verdicts.close()
    await chat_model.async_client.aclose()
