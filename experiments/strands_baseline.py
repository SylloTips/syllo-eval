"""The Strands Evals baseline: Strands Evals 1.8.0, with the Strands Agents SDK 1.63.0, called on the units of the main
pass.

Strands Evals' dependencies conflict with the experiments' (rich with DeepEval's, mcp with fastmcp's), so its
evaluators run in a worker of their own, ``strands_runtime/worker.py``, with the Python of ``.venv-strands``
(``scripts/setup-strands.sh``), one worker per run. An evaluator judges through Strands' own Gemini model, which formats
each judge call as it would for Gemini. The worker sends that request back here, where ``StrandsJudge`` sends it to the
shared judge model, and gives Strands the response. Strands then reads the response with its own code: its judges give
their verdict by calling a structured-output tool, which Strands forces when a judge replies in text instead, and
Strands asks again when the call does not validate.

Each metric subclasses the Syllo-eval metric it is compared with and replaces only how it judges, so units, skip rules
and result metadata stay those of the compared metric:

- ``StrandsCorrectness``: ``CorrectnessEvaluator`` in its reference mode, with the expected answer as the reference,
  Strands' ``expected_assertion``. A CORRECT verdict scores 1.0, INCORRECT 0.0.
- ``StrandsGoalSuccess``: ``GoalSuccessRateEvaluator`` in its assertion mode, with the expected plan as the success
  assertions. A SUCCESS verdict scores 1.0, FAILURE 0.0.

Strands Evals has no judge of the relevance of retrieved documents, and its faithfulness judge checks that an answer
does not conflict with its context, not that the context supports each claim, so retrieval has no Strands arm.

A unit reaches Strands as its evaluators read an agent's run: a session of one trace, whose agent invocation holds the
request. For answers, it also holds the answer. For plans, it holds no answer, since Plan Correctness reads none; each
executed step follows as a tool execution, with the step's input as the arguments and its output as the result, which
is JSON when it is not text. Strands has no place for a step's instruction or status. The expected plan becomes the
assertions, one numbered line per step, in the form Strands' documentation gives for an expected tool call: ``<tool> is
called with <arguments as JSON>``. Arguments are JSON objects with sorted keys, as Plan Correctness renders them.

Strands' judges ask for a verdict until one validates. A check here gets as many judge calls as the main arm's judge
has attempts at a valid output (``output_attempts``); a check without a verdict after them fails as an invalid output.
Every judge call is recorded as a judge response, with its usage as LangChain reads Gemini's, so that run reports count
Strands' calls and tokens as they count Syllo-eval's, and failed units record the same failure classes.
"""

import json
import os
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

from google.genai import errors, types
from langchain_google_genai.chat_models import _handle_client_error
from langchain_openai import ChatOpenAI
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict, JsonValue
from pydantic_settings import SettingsConfigDict

from syllo_eval.evaluation.judge import LlmJudgeResponse, judge_metadata
from syllo_eval.evaluation.judge.failures import judge_failure_result
from syllo_eval.evaluation.metric_support.agent_outputs import (
  display_text,
  extract_actual_plan_steps,
  extract_final_answer,
)
from syllo_eval.evaluation.metrics.contracts import EvaluationMetric, MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.answer.correctness_judge import AnswerCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.plan.correctness_judge import PlanCorrectnessJudgeMetric
from syllo_eval.infrastructure.exceptions import JudgeOutputError
from syllo_eval.model import GroundTruth, MetricComputationStatus, Span
from syllo_eval.settings import EnvSettings

from baseline_judge import NO_SYLLO_EVAL_JUDGE, PROVIDER, BaselineJudge, record_judge_calls, recorded_judge_calls
from config import EXPERIMENTS_DIR, Benchmark, JudgeConfig
from judge import JudgeChatModel, JudgeSettings, build_chat_model, close_chat_model
from judge_worker import JudgeWorker, WorkerError, open_worker

RUNTIME_DIR = EXPERIMENTS_DIR / 'strands_runtime'
_REQUIREMENTS = (RUNTIME_DIR / 'requirements.txt').read_text()
_SETUP = 'The worker needs the Strands environment: run scripts/setup-strands.sh, or set STRANDS_WORKER_PYTHON.'


def _pinned(package: str) -> str:
  match = re.search(rf'^{re.escape(package)}==(\S+)$', _REQUIREMENTS, re.MULTILINE)
  if match is None:
    raise ValueError(f'strands_runtime/requirements.txt does not pin {package}')
  return match[1]


# The pinned releases; the worker must run exactly these.
STRANDS_EVALS_VERSION = _pinned('strands-agents-evals')
STRANDS_AGENTS_VERSION = _pinned('strands-agents')


class StrandsWorkerSettings(EnvSettings):
  """The Python that runs the worker, from ``STRANDS_WORKER_PYTHON``: by default the one of ``.venv-strands``."""

  model_config = SettingsConfigDict(env_prefix='STRANDS_WORKER_')

  python: Path = EXPERIMENTS_DIR / '.venv-strands' / 'bin' / 'python'


class StrandsWorkerError(WorkerError):
  """The worker stopped, or Strands refused the input of a check."""


class StrandsWorker(JudgeWorker):
  """The worker of a run: it runs Strands' evaluators and passes each of their judge calls back to the caller."""

  framework = 'Strands Evals'
  runtime = 'Python'
  setup = _SETUP
  error = StrandsWorkerError

  def check_ready(self, ready: dict[str, Any]) -> None:
    """Check that the worker runs the pinned Strands Evals and Strands Agents."""
    installed = (ready['strands_evals'], ready['strands_agents'])
    if installed != (STRANDS_EVALS_VERSION, STRANDS_AGENTS_VERSION):
      raise ValueError(
        f'Strands Evals {installed[0]} with Strands Agents {installed[1]} is installed, but the baseline pins '
        f'{STRANDS_EVALS_VERSION} with {STRANDS_AGENTS_VERSION}. {_SETUP}'
      )


def open_strands_worker(python: Path) -> AbstractAsyncContextManager[StrandsWorker]:
  """Start the worker with ``python``, wait until Strands is loaded, and stop it at the end, on failure too.

  The worker calls no service itself, so its environment holds only the path: no credential reaches it, and no setting
  of this process changes what Strands does. For the same reason Python runs isolated (``-I``)."""
  command = [str(python), '-I', str(RUNTIME_DIR / 'worker.py')]
  return open_worker(StrandsWorker, command, cwd=RUNTIME_DIR, env={'PATH': os.environ.get('PATH', os.defpath)})


class StrandsReply(BaseModel):
  """A judge reply as Strands reads it: its text, and the tool calls with which a judge gives its verdict."""

  model_config = ConfigDict(extra='forbid')

  text: str
  tool_calls: list[dict[str, JsonValue]]


class _NoVerdict(Exception):
  """A check asked for a judge call beyond its limit."""


class StrandsJudge:
  """The shared judge model as Strands' Gemini model calls it, judging the checks of a running worker.

  Strands formats each judge call: its prompt, its structured-output tool and its parameters, given the temperature and
  thinking level of the experiment config. The call goes out on the shared judge model's client, with its timeout, as
  LangChain sends the judge's other calls, and with the shared judge's concurrency limit and retries
  (``baseline_judge.BaselineJudge``).
  """

  def __init__(
    self,
    chat_model: JudgeChatModel,
    *,
    worker: StrandsWorker,
    temperature: float,
    thinking_level: str | None,
    max_concurrent_requests: int,
    max_attempts: int,
    max_calls: int,
  ):
    self._judge = BaselineJudge(
      chat_model, temperature=temperature, max_concurrent_requests=max_concurrent_requests, max_attempts=max_attempts
    )
    self._model_name = chat_model.model
    params: dict[str, JsonValue] = {'temperature': temperature}
    self._model: dict[str, JsonValue] = {'model_id': chat_model.model, 'params': params}
    self._openai = chat_model.root_async_client if isinstance(chat_model, ChatOpenAI) else None
    if isinstance(chat_model, ChatOpenAI):
      if chat_model.reasoning_effort is not None:
        params['reasoning_effort'] = chat_model.reasoning_effort
      if chat_model.extra_body is not None:
        params['extra_body'] = dict(chat_model.extra_body)
      self._model['stream'] = False
    else:
      self._client = chat_model.async_client
      # LangChain gives each call the model's timeout, in milliseconds, and its retries as the client's attempts.
      self._http_options = types.HttpOptions(
        timeout=None if chat_model.timeout is None else int(chat_model.timeout * 1000),
        retry_options=types.HttpRetryOptions(attempts=chat_model.max_retries),
      )
      if thinking_level is not None:
        params['thinking_config'] = {'thinking_level': thinking_level}
    self._worker = worker
    self._max_calls = max_calls

  async def evaluate(self, evaluator: str, case: Mapping[str, JsonValue]) -> dict[str, Any]:
    """Run Strands' ``evaluator`` on ``case``, Strands' evaluation data, and return its output: a score, whether it
    passed, a reason and a label. Each judge call is recorded in the context's ``recorded_judge_calls``.

    A check that ends without a verdict, because Strands could not read the judge's last reply or asked for a call
    beyond the limit, fails as an invalid output of that reply, with its usage. A judge call that fails fails the
    check with its error."""
    responses: list[LlmJudgeResponse[StrandsReply]] = []

    async def answer(message: dict[str, Any]) -> dict[str, Any]:
      if len(responses) == self._max_calls:
        raise _NoVerdict(f'Strands asked for a judge call beyond the limit of {self._max_calls}')
      response, reply = await self._judged(message['request'])
      responses.append(response)
      return {'response': reply}

    try:
      message = await self._worker.run_check(
        {'evaluator': evaluator, 'case': case, 'model': self._model, 'openai': self._openai is not None}, answer
      )
    except _NoVerdict as limit:
      reason = str(limit)
    except BaseException:
      record_judge_calls(responses)
      raise
    else:
      if message['op'] == 'result':
        record_judge_calls(responses)
        [output] = message['outputs']
        return output
      if not responses:
        raise StrandsWorkerError(f'Strands refused a {evaluator} check: {message["error"]}')
      reason = message['error']
    *answered, last = responses
    record_judge_calls(answered)
    message_text = f'Strands found no verdict in {len(responses)} judge calls: {reason}'
    raise JudgeOutputError(last.provider, message_text, usage=last.usage)

  async def _judged(self, request: Mapping[str, Any]) -> tuple[LlmJudgeResponse[StrandsReply], dict[str, Any]]:
    """Send a request that Strands formatted to the shared judge model: the call, and its response for Strands."""
    if self._openai is not None:
      return await self._judged_openai(self._openai, request)
    contents = [types.Content.model_validate(content) for content in request['contents']]
    config = types.GenerateContentConfig.model_validate(request['config'])
    config.http_options = self._http_options
    response, latency_seconds, attempts = await self._judge.call(lambda: self._generate(contents, config))
    call = LlmJudgeResponse(
      provider=PROVIDER,
      model=response.model_version or self._model_name,
      output=_reply(response),
      response_id=response.response_id,
      usage=gemini_usage(response),
      latency_seconds=latency_seconds,
      attempts=attempts,
    )
    exclude = {'sdk_http_response', 'automatic_function_calling_history', 'parsed'}
    return call, response.model_dump(mode='json', exclude_none=True, exclude=exclude)

  async def _judged_openai(
    self, client: Any, request: Mapping[str, Any]
  ) -> tuple[LlmJudgeResponse[StrandsReply], dict[str, Any]]:
    response, latency_seconds, attempts = await self._judge.call(lambda: client.chat.completions.create(**request))
    call = LlmJudgeResponse(
      provider='openai',
      model=response.model or self._model_name,
      output=_openai_reply(response),
      response_id=response.id,
      usage=openai_usage(response),
      latency_seconds=latency_seconds,
      attempts=attempts,
    )
    return call, response.model_dump(mode='json', exclude_none=True)

  async def _generate(
    self, contents: list[types.Content], config: types.GenerateContentConfig
  ) -> types.GenerateContentResponse:
    try:
      return await self._client.models.generate_content(model=self._model_name, contents=contents, config=config)
    except errors.ClientError as error:
      _handle_client_error(error, {'model': self._model_name})
      raise


def gemini_usage(response: types.GenerateContentResponse) -> dict[str, int] | None:
  """A response's usage as LangChain reads Gemini's for the shared judge's other calls
  (``LangChainLlmJudgeClient._usage``): prompt tokens of server-side tools are input, and thoughts are output."""
  metadata = response.usage_metadata
  if metadata is None:
    return None
  thoughts = metadata.thoughts_token_count or 0
  usage = {
    'input_tokens': (metadata.prompt_token_count or 0) + (metadata.tool_use_prompt_token_count or 0),
    'output_tokens': (metadata.candidates_token_count or 0) + thoughts,
    'total_tokens': metadata.total_token_count or 0,
    'cached_input_tokens': metadata.cached_content_token_count or 0,
  }
  if thoughts:
    usage['reasoning_tokens'] = thoughts
  return usage if any(usage.values()) else None


def openai_usage(response: ChatCompletion) -> dict[str, int] | None:
  usage = response.usage
  if usage is None:
    return None
  counts = {
    'input_tokens': usage.prompt_tokens,
    'output_tokens': usage.completion_tokens,
    'total_tokens': usage.total_tokens,
    'cached_input_tokens': usage.prompt_tokens_details and usage.prompt_tokens_details.cached_tokens,
    'reasoning_tokens': usage.completion_tokens_details and usage.completion_tokens_details.reasoning_tokens,
  }
  return {key: value for key, value in counts.items() if isinstance(value, int)} or None


def _openai_reply(response: ChatCompletion) -> StrandsReply:
  message = response.choices[0].message if response.choices else None
  tool_calls = (message.tool_calls or []) if message is not None else []
  return StrandsReply(
    text=(message.content or '') if message is not None else '',
    tool_calls=[
      {'name': call.function.name, 'args': call.function.arguments} for call in tool_calls if call.type == 'function'
    ],
  )


def _reply(response: types.GenerateContentResponse) -> StrandsReply:
  content = response.candidates[0].content if response.candidates else None
  parts = content.parts if content is not None and content.parts else []
  return StrandsReply(
    text=''.join(part.text for part in parts if part.text and not part.thought),
    tool_calls=[
      {'name': part.function_call.name, 'args': part.function_call.args}
      for part in parts
      if part.function_call is not None
    ],
  )


def _json(value: JsonValue) -> str:
  """JSON as Plan Correctness renders it: sorted keys, non-ASCII characters kept."""
  return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _arguments(operation: str, arguments: JsonValue) -> dict[str, JsonValue]:
  # Strands takes a tool call's arguments as an object; anything else would be guessed into one.
  if not isinstance(arguments, dict):
    raise ValueError(f'Strands takes tool-call arguments as a JSON object; {operation} has {arguments!r}.')
  # The keys in sorted order, at every level, so that Strands shows them as Plan Correctness does.
  sorted_arguments: dict[str, JsonValue] = json.loads(_json(arguments))
  return sorted_arguments


def _span_info(span: Span, span_id: str, parent_span_id: str | None) -> dict[str, JsonValue]:
  # Strands requires times on every span. Its prompts show none, so each span has the unit's.
  return {
    'trace_id': span.trace_id,
    'span_id': span_id,
    'parent_span_id': parent_span_id,
    'session_id': span.trace_id,
    'start_time': span.start_time.isoformat(),
    'end_time': span.end_time.isoformat(),
  }


def session(span: Span, *, request: str, answer: str, steps: bool) -> dict[str, Any]:
  """The unit as a Strands session of one trace: an agent invocation with ``request`` and ``answer``, then, with
  ``steps``, a tool execution for each executed step."""
  spans: list[dict[str, Any]] = [
    {
      'span_type': 'invoke_agent',
      'span_info': _span_info(span, span.external_id, None),
      'user_prompt': request,
      'agent_response': answer,
      'available_tools': [],
    }
  ]
  for step in extract_actual_plan_steps(span) if steps else ():
    tool_call_id = step.attributes.get('tool_call_id')
    call_id = tool_call_id if isinstance(tool_call_id, str) and tool_call_id else step.id
    # Strands requires a result: a step whose output the trace did not observe has an empty one.
    output = step.output if isinstance(step.output, str) else '' if step.output is None else _json(step.output)
    spans.append(
      {
        'span_type': 'execute_tool',
        'span_info': _span_info(span, step.id, span.external_id),
        'tool_call': {
          'name': step.operation,
          'arguments': _arguments(step.operation, step.input),
          'tool_call_id': call_id,
        },
        'tool_result': {'content': output, 'tool_call_id': call_id},
      }
    )
  trace = {'trace_id': span.trace_id, 'session_id': span.trace_id, 'spans': spans}
  return {'session_id': span.trace_id, 'traces': [trace]}


def plan_assertions(ground_truth: GroundTruth | None) -> str:
  """The expected plan as Strands' success assertions: one numbered line per step, ``<tool> is called with
  <arguments>``, as Strands' documentation writes an expected tool call."""
  steps = ground_truth.ground_truth_value.get('expected_plan') if ground_truth is not None else None
  if not isinstance(steps, list) or not steps:
    # Without assertions, Strands would judge in its basic mode, inferring the user's goals itself.
    raise ValueError('Strands goal success needs the expected plan as its assertions.')
  return '\n'.join(
    f'{number}. {step["operation"]} is called with {_json(_arguments(step["operation"], step.get("parameters", {})))}'
    for number, step in enumerate(steps, start=1)
  )


async def _verdict(
  judge: StrandsJudge, evaluator: str, case: Mapping[str, JsonValue], output_token_limit: int
) -> MetricComputationResult:
  with recorded_judge_calls() as calls:
    try:
      output = await judge.evaluate(evaluator, case)
    except Exception as error:
      return judge_failure_result(error, calls, max_output_tokens=output_token_limit)
  return MetricComputationResult(score=output['score'], reasoning=output['reason'], metadata=judge_metadata(calls))


class StrandsCorrectness(AnswerCorrectnessJudgeMetric):
  """Strands' correctness of the answer against the expected one, in its reference mode: 1.0 when CORRECT."""

  metric_name = 'strands_correctness'
  metric_description = f'Strands Evals {STRANDS_EVALS_VERSION} correctness of the answer against the expected one.'

  def __init__(self, *, judge: StrandsJudge, output_token_limit: int):
    super().__init__(judge_client=NO_SYLLO_EVAL_JUDGE)
    self._judge = judge
    self._output_token_limit = output_token_limit

  async def compute(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    # Also support direct compute() calls that bypass the planner.
    if reason := self.input_skip_reason(span):
      return MetricComputationResult(score=None, status=MetricComputationStatus.SKIPPED, error_message=reason)
    request, answer = display_text(span.semantics.request), extract_final_answer(span)
    case: dict[str, JsonValue] = {
      'input': request,
      'actual_output': answer,
      'expected_assertion': self._extract_expected_answer(ground_truths.get(self.ground_truth_keys[0])),
      'actual_trajectory': session(span, request=request, answer=answer, steps=False),
    }
    return await _verdict(self._judge, 'correctness', case, self._output_token_limit)


class StrandsGoalSuccess(PlanCorrectnessJudgeMetric):
  """Strands' goal success against the expected plan, in its assertion mode: 1.0 when SUCCESS."""

  metric_name = 'strands_goal_success'
  metric_description = (
    f'Strands Evals {STRANDS_EVALS_VERSION} goal success, in assertion mode, with the expected plan as the assertions.'
  )

  def __init__(self, *, judge: StrandsJudge, output_token_limit: int):
    super().__init__(judge_client=NO_SYLLO_EVAL_JUDGE)
    self._judge = judge
    self._output_token_limit = output_token_limit

  async def compute(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    # Also support direct compute() calls that bypass the planner.
    if reason := self.input_skip_reason(span):
      return MetricComputationResult(score=None, status=MetricComputationStatus.SKIPPED, error_message=reason)
    request = display_text(span.semantics.request)
    case: dict[str, JsonValue] = {
      'input': request,
      'expected_assertion': plan_assertions(ground_truths.get(self.ground_truth_keys[0])),
      'actual_trajectory': session(span, request=request, answer='', steps=True),
    }
    return await _verdict(self._judge, 'goal_success_rate', case, self._output_token_limit)


def strands_metrics(
  benchmark: Benchmark, judge: StrandsJudge, *, output_token_limit: int
) -> dict[str, EvaluationMetric]:
  """The baseline's metrics for ``benchmark`` by key: answers on ERB and WixQA, plans on τ²-bench."""
  if benchmark == 'tau2':
    return {'plan': StrandsGoalSuccess(judge=judge, output_token_limit=output_token_limit)}
  return {'answer': StrandsCorrectness(judge=judge, output_token_limit=output_token_limit)}


@asynccontextmanager
async def open_strands_judge(config: JudgeConfig, settings: JudgeSettings) -> AsyncIterator[StrandsJudge]:
  """Yield the shared judge as Strands calls it, with a running worker: the model, temperature, thinking level,
  concurrency and retries of ``config``, ``config.output_attempts`` judge calls per check, and the Python of
  ``StrandsWorkerSettings``."""
  chat_model = build_chat_model(config, settings)
  try:
    async with open_strands_worker(StrandsWorkerSettings().python) as worker:
      yield StrandsJudge(
        chat_model,
        worker=worker,
        temperature=config.temperature,
        thinking_level=config.thinking_level,
        max_concurrent_requests=config.max_concurrent_requests,
        max_attempts=config.max_retries,
        max_calls=config.output_attempts,
      )
  finally:
    await close_chat_model(chat_model)
