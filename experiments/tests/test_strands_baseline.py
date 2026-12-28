import asyncio
import json
import unittest
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from google.genai import types
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import _response_to_result
from langchain_openai import ChatOpenAI
from openai.types.chat import ChatCompletion

from syllo_eval.evaluation.metrics.implementations.answer.correctness_judge import AnswerCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.plan.correctness_judge import PlanCorrectnessJudgeMetric
from syllo_eval.infrastructure.exceptions import ExternalServiceError, JudgeOutputError
from syllo_eval.infrastructure.llm_judge.base import LangChainLlmJudgeClient
from syllo_eval.model import GroundTruth, GroundTruthKey, MetricComputationStatus, Span
from syllo_eval.trace_semantics import Answer, ExecutionStep, PlanningData

from agents.tau2 import Tau2TraceAdapter
from baseline_judge import recorded_judge_calls
from judge_fakes import FakeGemini, context_overflow, rate_limit
from metric_fakes import EXPECTED_ANSWER, QUESTION, ground_truths, span, truth
from strands_baseline import (
  STRANDS_AGENTS_VERSION,
  STRANDS_EVALS_VERSION,
  StrandsCorrectness,
  StrandsGoalSuccess,
  StrandsJudge,
  StrandsReply,
  StrandsWorker,
  StrandsWorkerError,
  StrandsWorkerSettings,
  gemini_usage,
  open_strands_worker,
  plan_assertions,
  session,
  strands_metrics,
)
from test_agents_tau2 import PROMPT, TRACE_ID, _simulation

OUTPUT_LIMIT = 1_000
USAGE = {'input_tokens': 100, 'output_tokens': 7, 'total_tokens': 107, 'cached_input_tokens': 0}
ANSWER = 'Dana approved it, in May.'
SCENARIO = 'You are Sam. Cancel order #W1, which you no longer need.'
EXPECTED_PLAN = [
  {'operation': 'find_user_id_by_email', 'instruction': '', 'parameters': {'email': 'sam@example.com'}},
  {
    'operation': 'cancel_pending_order',
    'instruction': '',
    'parameters': {'reason': 'no longer needed', 'order_id': '#W1'},
  },
]
ASSERTIONS = (
  '1. find_user_id_by_email is called with {"email": "sam@example.com"}\n'
  '2. cancel_pending_order is called with {"order_id": "#W1", "reason": "no longer needed"}'
)
# The structured-output tools of Strands' evaluators: their judges give a verdict by calling them.
CORRECTNESS_TOOL = 'CorrectnessReferenceRating'
GOAL_TOOL = 'GoalSuccessAssertionRating'


def response(
  *parts: dict[str, Any], output_tokens: int = 7, response_id: str = 'response-1'
) -> types.GenerateContentResponse:
  """A Gemini response with ``parts``, which used 100 input tokens and ``output_tokens``."""
  return types.GenerateContentResponse.model_validate(
    {
      'candidates': [{'content': {'role': 'model', 'parts': list(parts)}, 'finish_reason': 'STOP'}],
      'usage_metadata': {
        'prompt_token_count': 100,
        'candidates_token_count': output_tokens,
        'total_token_count': 100 + output_tokens,
      },
      'model_version': 'judge-1-001',
      'response_id': response_id,
    }
  )


def tool_call(name: str, **args: Any) -> dict[str, Any]:
  return {'function_call': {'name': name, 'args': args}}


def answer_span(text: str | None = ANSWER) -> Span:
  answer = Answer(text=text) if text is not None else None
  return span('root', 'agent_root', parent=None, request=QUESTION, answer=answer)


def step(
  step_id: str,
  operation: str,
  arguments: Any,
  output: Any = None,
  *,
  status: Literal['completed', 'error'] = 'completed',
  **fields: Any,
) -> ExecutionStep:
  return ExecutionStep(id=step_id, operation=operation, status=status, input=arguments, output=output, **fields)


def plan_span(*steps: ExecutionStep, request: str | None = SCENARIO, external_id: str = 'agent') -> Span:
  return span(
    external_id, 'agent_root', parent=None, request=request, planning=PlanningData(executed_steps=list(steps))
  )


def trajectory_span(external_id: str = 'agent') -> Span:
  return plan_span(
    step(
      's1',
      'find_user_id_by_email',
      {'email': 'sam@example.com'},
      'sam_1',
      attributes={'tool_call_id': f'call-{external_id}'},
    ),
    step('s2', 'cancel_pending_order', {'reason': 'no longer needed', 'order_id': '#W1'}, {'status': 'cancelled'}),
    external_id=external_id,
  )


def plan_truth(expected_plan: Any = None) -> dict[str, GroundTruth]:
  plan = EXPECTED_PLAN if expected_plan is None else expected_plan
  return ground_truths(truth(GroundTruthKey.EXPECTED_PLAN.value, expected_plan=plan))


def strands_judge(chat: FakeGemini, worker: Any, *, max_attempts: int = 1, max_calls: int = 3) -> StrandsJudge:
  return StrandsJudge(
    cast(ChatGoogleGenerativeAI, chat),
    worker=cast(StrandsWorker, worker),
    temperature=0.0,
    thinking_level=None,
    max_concurrent_requests=2,
    max_attempts=max_attempts,
    max_calls=max_calls,
  )


# How a fake check ends: a function of the check and of the judge's responses, as Strands' code would end it.
Outcome = Callable[[Mapping[str, Any], list[types.GenerateContentResponse]], dict[str, Any]]


def verdict_outcome(check: Mapping[str, Any], responses: list[types.GenerateContentResponse]) -> dict[str, Any]:
  """Strands' reading of the last response: its tool call's verdict, or a failure without one."""
  content = responses[-1].candidates[0].content if responses[-1].candidates else None
  calls = [part.function_call for part in (content.parts if content and content.parts else []) if part.function_call]
  if not calls or calls[0].args is None:
    return {'op': 'failed', 'error': 'StructuredOutputException: The model failed to invoke the structured output tool'}
  args = calls[0].args
  score = 1.0 if args['verdict'] in ('CORRECT', 'SUCCESS') else 0.0
  output = {'score': score, 'test_pass': score >= 1.0, 'reason': args['reasoning'], 'label': args['verdict']}
  return {'op': 'result', 'outputs': [{**output, 'metadata': None}]}


class FakeWorker:
  """Stands in for the Strands worker: a check makes ``calls`` judge calls, one after the other, each a request that
  holds the check's case, and ``outcome`` ends it from the judge's responses."""

  def __init__(self, outcome: Outcome = verdict_outcome, *, calls: int = 1):
    self._outcome = outcome
    self._calls = calls
    self.checks: list[dict[str, Any]] = []
    self.replies: list[dict[str, Any]] = []

  async def run_check(self, check: Mapping[str, Any], answer: Any) -> dict[str, Any]:
    self.checks.append(dict(check))
    request = {
      'model': 'strands-model',
      'contents': [{'role': 'user', 'parts': [{'text': json.dumps(check['case'])}]}],
      'config': {'system_instruction': 'Judge.', 'temperature': check['model']['params']['temperature']},
    }
    responses = []
    for call in range(1, self._calls + 1):
      reply = await answer({'op': 'judge', 'id': 1, 'call': call, 'request': request})
      self.replies.append(reply['response'])
      responses.append(types.GenerateContentResponse.model_validate(reply['response']))
    return {**self._outcome(check, responses), 'id': 1}


class SessionTest(unittest.TestCase):
  def test_an_answer_unit_is_one_agent_invocation_with_the_request_and_the_answer(self) -> None:
    target = answer_span()

    unit = session(target, request=QUESTION, answer=ANSWER, steps=False)

    [trace] = unit['traces']
    self.assertEqual((unit['session_id'], trace['trace_id'], trace['session_id']), ('trace-1',) * 3)
    [invocation] = trace['spans']
    self.assertEqual(
      invocation,
      {
        'span_type': 'invoke_agent',
        'span_info': {
          'trace_id': 'trace-1',
          'span_id': 'root',
          'parent_span_id': None,
          'session_id': 'trace-1',
          'start_time': target.start_time.isoformat(),
          'end_time': target.end_time.isoformat(),
        },
        'user_prompt': QUESTION,
        'agent_response': ANSWER,
        'available_tools': [],
      },
    )

  def test_a_plan_unit_is_the_request_then_one_tool_execution_per_step(self) -> None:
    target = plan_span(
      step('s1', 'get_order_details', {'order_id': '#W1'}, '{"status": "pending"}', attributes={'tool_call_id': 'c1'}),
      step('s2', 'calculate', {'expression': '2 + 2'}, {'total': 4, 'currency': '€'}, instruction='Add the totals.'),
      step('s3', 'transfer_to_human_agents', {'summary': 'Refund.'}),
      step('s4', 'list_all_product_types', {}, ''),
      step('s5', 'get_order_details', {'order_id': '#W2'}, 'Error: Order not found', status='error'),
      step('s6', 'modify_user_address', {'zip': '80331', 'city': 'München'}, 'ok', attributes={'tool_call_id': ''}),
    )

    [invocation, *executions] = session(target, request=SCENARIO, answer='', steps=True)['traces'][0]['spans']

    self.assertEqual((invocation['user_prompt'], invocation['agent_response']), (SCENARIO, ''))
    self.assertEqual(
      [(execution['tool_call'], execution['tool_result']) for execution in executions],
      [
        (
          {'name': 'get_order_details', 'arguments': {'order_id': '#W1'}, 'tool_call_id': 'c1'},
          {'content': '{"status": "pending"}', 'tool_call_id': 'c1'},
        ),
        # A result that is not text is JSON as Plan Correctness renders it; Strands has no place for an instruction.
        (
          {'name': 'calculate', 'arguments': {'expression': '2 + 2'}, 'tool_call_id': 's2'},
          {'content': '{"currency": "€", "total": 4}', 'tool_call_id': 's2'},
        ),
        # Strands requires a result: one the trace did not observe is empty, as an observed empty one is.
        (
          {'name': 'transfer_to_human_agents', 'arguments': {'summary': 'Refund.'}, 'tool_call_id': 's3'},
          {'content': '', 'tool_call_id': 's3'},
        ),
        (
          {'name': 'list_all_product_types', 'arguments': {}, 'tool_call_id': 's4'},
          {'content': '', 'tool_call_id': 's4'},
        ),
        # A failed call stays, with the error the agent read.
        (
          {'name': 'get_order_details', 'arguments': {'order_id': '#W2'}, 'tool_call_id': 's5'},
          {'content': 'Error: Order not found', 'tool_call_id': 's5'},
        ),
        (
          {'name': 'modify_user_address', 'arguments': {'city': 'München', 'zip': '80331'}, 'tool_call_id': 's6'},
          {'content': 'ok', 'tool_call_id': 's6'},
        ),
      ],
    )
    # Each execution belongs to the agent invocation; arguments keep their keys sorted, as Plan Correctness has them.
    self.assertEqual({execution['span_info']['parent_span_id'] for execution in executions}, {'agent'})
    self.assertEqual(list(executions[-1]['tool_call']['arguments']), ['city', 'zip'])

  def test_a_tau2_trace_becomes_the_request_and_every_call_of_the_agent(self) -> None:
    spans = Tau2TraceAdapter().normalize(TRACE_ID, _simulation()).spans
    [agent] = [span for span in spans if span.span_type == 'agent_root']

    [invocation, *executions] = session(agent, request=PROMPT, answer='', steps=True)['traces'][0]['spans']

    self.assertEqual(invocation['user_prompt'], PROMPT)
    self.assertEqual(
      [(execution['tool_call'], execution['tool_result']['content']) for execution in executions],
      [
        (
          {
            'name': 'find_user_id_by_name_zip',
            'arguments': {'first_name': 'Yusuf', 'last_name': 'Rossi', 'zip': '19122'},
            'tool_call_id': 'call_1',
          },
          'yusuf_rossi_9620',
        ),
        (
          {'name': 'get_order_details', 'arguments': {'order_id': '#W0000000'}, 'tool_call_id': 'call_2'},
          'Error: Order not found',
        ),
      ],
    )

  def test_the_expected_plan_is_one_numbered_assertion_per_step(self) -> None:
    self.assertEqual(plan_assertions(plan_truth()[GroundTruthKey.EXPECTED_PLAN.value]), ASSERTIONS)

    unicode_plan = [{'operation': 'modify_user_address', 'parameters': {'zip': '80331', 'city': 'München'}}]
    self.assertEqual(
      plan_assertions(plan_truth(unicode_plan)[GroundTruthKey.EXPECTED_PLAN.value]),
      '1. modify_user_address is called with {"city": "München", "zip": "80331"}',
    )

  def test_without_an_expected_plan_strands_would_infer_the_goals_so_the_unit_is_refused(self) -> None:
    for ground_truth in (None, plan_truth([])[GroundTruthKey.EXPECTED_PLAN.value]):
      with self.subTest(ground_truth=ground_truth), self.assertRaises(ValueError):
        plan_assertions(ground_truth)

  def test_arguments_that_are_not_an_object_are_refused(self) -> None:
    for arguments in (None, 'order #W1', ['#W1']):
      with self.subTest(arguments=arguments):
        with self.assertRaises(ValueError):
          session(plan_span(step('s1', 'get_order_details', arguments, 'pending')), request='', answer='', steps=True)
        with self.assertRaises(ValueError):
          plan_assertions(
            plan_truth([{'operation': 'get_order_details', 'parameters': arguments}])[
              GroundTruthKey.EXPECTED_PLAN.value
            ]
          )


class StrandsJudgeTest(unittest.IsolatedAsyncioTestCase):
  async def test_sends_strands_request_to_the_shared_judge_and_gives_strands_the_whole_response(self) -> None:
    verdict = tool_call(CORRECTNESS_TOOL, reasoning='Same person.', verdict='CORRECT')
    thought = {'text': 'Thinking.', 'thought': True, 'thought_signature': 'c2lnbmF0dXJl'}
    chat = FakeGemini(response(thought, verdict, response_id='r1'))
    worker = FakeWorker()

    with recorded_judge_calls() as calls:
      output = await strands_judge(chat, worker).evaluate('correctness', {'input': QUESTION})

    self.assertEqual(output['score'], 1.0)
    [check] = worker.checks
    self.assertEqual(check['evaluator'], 'correctness')
    self.assertEqual(check['case'], {'input': QUESTION})
    self.assertEqual(check['model'], {'model_id': 'judge-1', 'params': {'temperature': 0.0}})
    [sent] = chat.calls
    # The shared judge's model, whatever Strands names; Strands' contents and config, with LangChain's timeout.
    self.assertEqual(sent['model'], 'judge-1')
    self.assertEqual(
      sent['contents'], [types.Content(role='user', parts=[types.Part(text='{"input": "' + QUESTION + '"}')])]
    )
    self.assertEqual((sent['config'].system_instruction, sent['config'].temperature), ('Judge.', 0.0))
    self.assertEqual(
      sent['config'].http_options,
      types.HttpOptions(timeout=300_000, retry_options=types.HttpRetryOptions(attempts=1)),
    )
    # Strands gets the response whole, thought signature included.
    [reply] = worker.replies
    self.assertEqual(reply['candidates'][0]['content']['parts'][0]['thought_signature'], 'c2lnbmF0dXJl')
    self.assertNotIn('sdk_http_response', reply)
    [call] = calls
    self.assertEqual(
      call.output,
      StrandsReply(text='', tool_calls=[{'name': CORRECTNESS_TOOL, 'args': verdict['function_call']['args']}]),
    )
    self.assertEqual((call.provider, call.model, call.response_id, call.attempts), ('gemini', 'judge-1-001', 'r1', 1))
    self.assertEqual(call.usage, USAGE)

  async def test_the_thinking_level_of_the_config_goes_to_strands_model(self) -> None:
    chat = FakeGemini(response(tool_call(CORRECTNESS_TOOL, reasoning='Same.', verdict='CORRECT')))
    worker = FakeWorker()
    judge = StrandsJudge(
      cast(ChatGoogleGenerativeAI, chat),
      worker=cast(StrandsWorker, worker),
      temperature=1.0,
      thinking_level='low',
      max_concurrent_requests=1,
      max_attempts=1,
      max_calls=3,
    )

    with recorded_judge_calls():
      await judge.evaluate('correctness', {'input': QUESTION})

    params = {'temperature': 1.0, 'thinking_config': {'thinking_level': 'low'}}
    self.assertEqual(worker.checks[0]['model'], {'model_id': 'judge-1', 'params': params})

  def test_usage_is_read_as_langchain_reads_the_judge_s_other_calls(self) -> None:
    for usage in (
      {'prompt_token_count': 100, 'candidates_token_count': 7, 'total_token_count': 107},
      {'prompt_token_count': 100, 'candidates_token_count': 7, 'thoughts_token_count': 30, 'total_token_count': 137},
      {
        'prompt_token_count': 100,
        'tool_use_prompt_token_count': 5,
        'cached_content_token_count': 60,
        'candidates_token_count': 7,
        'total_token_count': 112,
      },
      {},
      None,
    ):
      with self.subTest(usage=usage):
        gemini = types.GenerateContentResponse.model_validate(
          {'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'x'}]}}], 'usage_metadata': usage}
        )
        [generation] = _response_to_result(gemini).generations

        self.assertEqual(gemini_usage(gemini), LangChainLlmJudgeClient._usage(cast(AIMessage, generation.message)))

  async def test_retries_rate_limits_after_the_server_hint_and_counts_the_attempts(self) -> None:
    chat = FakeGemini(rate_limit(), response(tool_call(CORRECTNESS_TOOL, reasoning='Same.', verdict='CORRECT')))
    with (
      patch('baseline_judge.asyncio.sleep', new_callable=AsyncMock) as sleep,
      patch('syllo_eval.infrastructure.llm_judge.gemini.random.uniform', return_value=1.0),
      recorded_judge_calls() as calls,
    ):
      await strands_judge(chat, FakeWorker(), max_attempts=2).evaluate('correctness', {'input': QUESTION})

    sleep.assert_awaited_once_with(2.0)
    self.assertEqual([call.attempts for call in calls], [2])

  async def test_a_judge_call_that_fails_fails_the_check_and_the_calls_before_it_are_recorded(self) -> None:
    chat = FakeGemini(response(response_id='r1'), RuntimeError('500 internal'))

    with recorded_judge_calls() as calls, self.assertRaises(ExternalServiceError):
      await strands_judge(chat, FakeWorker(calls=2)).evaluate('correctness', {'input': QUESTION})

    self.assertEqual([call.response_id for call in calls], ['r1'])

  async def test_a_check_without_a_verdict_fails_as_an_invalid_output_of_its_last_reply(self) -> None:
    chat = FakeGemini(response({'text': 'Correct.'}, response_id='r1'), response({'text': 'Correct!'}, output_tokens=9))

    with recorded_judge_calls() as calls, self.assertRaises(JudgeOutputError) as raised:
      await strands_judge(chat, FakeWorker(calls=2)).evaluate('correctness', {'input': QUESTION})

    self.assertIn('no verdict in 2 judge calls: StructuredOutputException', str(raised.exception))
    self.assertEqual(raised.exception.usage, {**USAGE, 'output_tokens': 9, 'total_tokens': 109})
    self.assertEqual([call.response_id for call in calls], ['r1'])

  async def test_a_check_gets_as_many_judge_calls_as_the_judge_has_output_attempts(self) -> None:
    chat = FakeGemini(lambda call: response({'text': 'Correct.'}))

    with recorded_judge_calls() as calls, self.assertRaises(JudgeOutputError) as raised:
      await strands_judge(chat, FakeWorker(calls=4), max_calls=3).evaluate('correctness', {'input': QUESTION})

    self.assertIn('no verdict in 3 judge calls: Strands asked for a judge call beyond the limit', str(raised.exception))
    self.assertEqual((len(chat.calls), len(calls)), (3, 2))

  async def test_a_check_strands_refuses_before_any_judge_call_is_a_worker_error(self) -> None:
    def refused(check: Mapping[str, Any], responses: list[types.GenerateContentResponse]) -> dict[str, Any]:
      return {'op': 'failed', 'error': 'TypeError: Trace parsing requires actual_trajectory to be a Session object'}

    with recorded_judge_calls() as calls, self.assertRaisesRegex(StrandsWorkerError, 'refused a correctness check'):
      await strands_judge(FakeGemini(), FakeWorker(refused, calls=0)).evaluate('correctness', {'input': QUESTION})

    self.assertEqual(calls, [])


class StrandsCorrectnessTest(unittest.IsolatedAsyncioTestCase):
  def metric(self, chat: FakeGemini, worker: Any) -> StrandsCorrectness:
    return StrandsCorrectness(judge=strands_judge(chat, worker), output_token_limit=OUTPUT_LIMIT)

  async def test_scores_strands_verdict_with_the_expected_answer_as_the_reference(self) -> None:
    for verdict, score in (('CORRECT', 1.0), ('INCORRECT', 0.0)):
      with self.subTest(verdict=verdict):
        chat = FakeGemini(response(tool_call(CORRECTNESS_TOOL, reasoning='It names Dana.', verdict=verdict)))
        worker = FakeWorker()

        result = await self.metric(chat, worker).compute(answer_span(), ground_truths(truth()))

        self.assertEqual(result.status, MetricComputationStatus.COMPLETED)
        self.assertEqual((result.score, result.reasoning), (score, 'It names Dana.'))
        assert result.metadata is not None
        self.assertEqual(result.metadata['judge_calls'], 1)
        self.assertEqual(result.metadata['judge_usage'], USAGE)
        [check] = worker.checks
        self.assertEqual(check['evaluator'], 'correctness')
        case = check['case']
        self.assertEqual(
          (case['input'], case['actual_output'], case['expected_assertion']), (QUESTION, ANSWER, EXPECTED_ANSWER)
        )
        self.assertEqual(
          case['actual_trajectory'], session(answer_span(), request=QUESTION, answer=ANSWER, steps=False)
        )

  async def test_keeps_the_units_and_skip_rules_of_answer_correctness(self) -> None:
    chat = FakeGemini()
    metric = self.metric(chat, FakeWorker())
    built_in = AnswerCorrectnessJudgeMetric(judge_client=MagicMock())

    self.assertIsInstance(metric, AnswerCorrectnessJudgeMetric)
    self.assertEqual(metric.name, 'strands_correctness')
    self.assertEqual(metric.target_span_types, built_in.target_span_types)
    self.assertEqual(metric.ground_truth_keys, built_in.ground_truth_keys)

    result = await metric.compute(answer_span(None), ground_truths(truth()))

    self.assertEqual(result.status, MetricComputationStatus.SKIPPED)
    self.assertEqual(result.error_message, built_in.input_skip_reason(answer_span(None)))
    self.assertEqual(chat.calls, [])

  async def test_failures_record_the_library_classes(self) -> None:
    cases: list[tuple[Any, int, str]] = [
      (response({'text': 'Correct.'}), 2, 'invalid_output'),
      (response({'text': 'Correct.'}, output_tokens=OUTPUT_LIMIT), 2, 'truncated'),
      (httpx.ReadTimeout('slow'), 1, 'timeout'),
      (RuntimeError('500 internal'), 1, 'provider'),
      (context_overflow(), 1, 'context_overflow'),
    ]
    for reply, judge_calls, failure in cases:
      with self.subTest(failure=failure):
        chat = FakeGemini(lambda call: reply)

        result = await self.metric(chat, FakeWorker(calls=judge_calls)).compute(answer_span(), ground_truths(truth()))

        self.assertEqual(result.status, MetricComputationStatus.FAILED)
        self.assertIsNone(result.score)
        assert result.metadata is not None
        self.assertEqual(result.metadata['failure'], failure)
        self.assertEqual((result.metadata['judge_calls'], result.metadata['judge_failed_calls']), (judge_calls, 1))
        # A reply that came back still cost its tokens; a call that raised reported none.
        self.assertEqual('judge_usage' in result.metadata, not isinstance(reply, Exception))

  async def test_concurrent_units_each_report_their_own_calls(self) -> None:
    def reply(call: dict[str, Any]) -> types.GenerateContentResponse:
      case = json.loads(call['contents'][0].parts[0].text)
      unit = case['actual_trajectory']['session_id']
      verdict = 'CORRECT' if unit == 'trace-u1' else 'INCORRECT'
      return response(tool_call(CORRECTNESS_TOOL, reasoning=unit, verdict=verdict), response_id=f'response-{unit}')

    chat = FakeGemini(reply)
    metric = self.metric(chat, FakeWorker())
    units = [answer_span().model_copy(update={'trace_id': f'trace-u{index}'}) for index in range(4)]

    results = await asyncio.gather(*(metric.compute(unit, ground_truths(truth())) for unit in units))

    self.assertEqual([result.score for result in results], [0.0, 1.0, 0.0, 0.0])
    for index, result in enumerate(results):
      assert result.metadata is not None
      self.assertEqual(
        (result.reasoning, result.metadata['judge_response_id']), (f'trace-u{index}', f'response-trace-u{index}')
      )
    # The units overlapped, up to the judge's limit of two calls in flight.
    self.assertEqual(chat.load['peak'], 2)


class StrandsGoalSuccessTest(unittest.IsolatedAsyncioTestCase):
  def metric(self, chat: FakeGemini, worker: Any) -> StrandsGoalSuccess:
    return StrandsGoalSuccess(judge=strands_judge(chat, worker), output_token_limit=OUTPUT_LIMIT)

  async def test_scores_strands_verdict_with_the_expected_plan_as_the_assertions(self) -> None:
    for verdict, score in (('SUCCESS', 1.0), ('FAILURE', 0.0)):
      with self.subTest(verdict=verdict):
        chat = FakeGemini(response(tool_call(GOAL_TOOL, reasoning='It cancels the order.', verdict=verdict)))
        worker = FakeWorker()

        result = await self.metric(chat, worker).compute(trajectory_span(), plan_truth())

        self.assertEqual(result.status, MetricComputationStatus.COMPLETED)
        self.assertEqual((result.score, result.reasoning), (score, 'It cancels the order.'))
        [check] = worker.checks
        self.assertEqual(check['evaluator'], 'goal_success_rate')
        self.assertEqual(
          check['case'],
          {
            'input': SCENARIO,
            'expected_assertion': ASSERTIONS,
            'actual_trajectory': session(trajectory_span(), request=SCENARIO, answer='', steps=True),
          },
        )

  async def test_keeps_the_units_skip_rules_and_reference_of_plan_correctness(self) -> None:
    chat = FakeGemini()
    metric = self.metric(chat, FakeWorker())
    built_in = PlanCorrectnessJudgeMetric(judge_client=MagicMock())

    self.assertIsInstance(metric, PlanCorrectnessJudgeMetric)
    self.assertEqual(metric.name, 'strands_goal_success')
    self.assertEqual(metric.target_span_types, built_in.target_span_types)
    self.assertEqual(metric.ground_truth_keys, built_in.ground_truth_keys)

    no_steps = span('agent', 'agent_root', parent=None, request=SCENARIO)
    result = await metric.compute(no_steps, plan_truth())

    self.assertEqual(result.status, MetricComputationStatus.SKIPPED)
    self.assertEqual(result.error_message, built_in.input_skip_reason(no_steps))
    self.assertEqual(chat.calls, [])


class StrandsSetupTest(unittest.IsolatedAsyncioTestCase):
  def test_each_benchmark_gets_the_metric_of_its_main_arm_that_strands_has(self) -> None:
    judge = strands_judge(FakeGemini(), FakeWorker())

    for benchmark, metric_type in (
      ('erb', StrandsCorrectness),
      ('wixqa', StrandsCorrectness),
      ('tau2', StrandsGoalSuccess),
    ):
      with self.subTest(benchmark=benchmark):
        [metric] = strands_metrics(benchmark, judge, output_token_limit=OUTPUT_LIMIT).values()  # type: ignore[arg-type]
        self.assertIsInstance(metric, metric_type)

  def test_the_pinned_releases_are_the_worker_requirements(self) -> None:
    self.assertEqual((STRANDS_EVALS_VERSION, STRANDS_AGENTS_VERSION), ('1.8.0', '1.63.0'))

  def test_a_worker_of_another_release_is_refused(self) -> None:
    worker = cast(StrandsWorker, None)
    StrandsWorker.check_ready(worker, {'strands_evals': '1.8.0', 'strands_agents': '1.63.0', 'python': '3.12.11'})
    for installed in (('1.13.2', '1.63.0'), ('1.8.0', '1.69.0')):
      with self.subTest(installed=installed), self.assertRaisesRegex(ValueError, 'the baseline pins 1.8.0 with 1.63.0'):
        StrandsWorker.check_ready(worker, {'strands_evals': installed[0], 'strands_agents': installed[1]})

  async def test_a_python_that_does_not_start_is_a_setup_error(self) -> None:
    with self.assertRaisesRegex(ValueError, r'Python did not start \(/nonexistent/python\).*setup-strands.sh'):
      async with open_strands_worker(Path('/nonexistent/python')):
        pass


def _strands_python() -> Path | None:
  """The Python of ``STRANDS_WORKER_PYTHON``, when it exists."""
  python = StrandsWorkerSettings().python
  return python if python.exists() else None


PYTHON = _strands_python()


@unittest.skipIf(PYTHON is None, 'needs the Strands environment of scripts/setup-strands.sh, or STRANDS_WORKER_PYTHON')
class StrandsWorkerTest(unittest.IsolatedAsyncioTestCase):
  """Strands' own evaluators, run by the real worker, with the judge's responses scripted."""

  async def compute(
    self, metric_type: type[StrandsCorrectness] | type[StrandsGoalSuccess], chat: FakeGemini, *unit: Any
  ) -> Any:
    assert PYTHON is not None
    async with open_strands_worker(PYTHON) as worker:
      metric = metric_type(judge=strands_judge(chat, worker), output_token_limit=OUTPUT_LIMIT)
      return await metric.compute(*unit)

  async def test_correctness_judges_with_strands_reference_prompt_and_reads_the_verdict_from_its_tool(self) -> None:
    chat = FakeGemini(response(tool_call(CORRECTNESS_TOOL, reasoning='It names Dana.', verdict='CORRECT')))

    result = await self.compute(StrandsCorrectness, chat, answer_span(), ground_truths(truth()))

    self.assertEqual(
      (result.status, result.score, result.reasoning), (MetricComputationStatus.COMPLETED, 1.0, 'It names Dana.')
    )
    [call] = chat.calls
    [content] = call['contents']
    self.assertEqual(
      content.parts[0].text,
      f'USER QUERY:\n{QUESTION}\n\nAGENT RESPONSE:\n{ANSWER}\n\nEXPECTED RESPONSE:\n{EXPECTED_ANSWER}',
    )
    config = call['config']
    self.assertTrue(config.system_instruction.startswith("You are an evaluator assessing whether an agent's response"))
    self.assertEqual(config.temperature, 0.0)
    self.assertEqual([tool.function_declarations[0].name for tool in config.tools], [CORRECTNESS_TOOL])
    # The judge may answer in text first: the first call does not force the tool.
    self.assertIsNone(config.tool_config)
    self.assertEqual(config.http_options.timeout, 300_000)

  async def test_goal_success_judges_the_executed_steps_against_the_assertions(self) -> None:
    chat = FakeGemini(response(tool_call(GOAL_TOOL, reasoning='It cancels the order.', verdict='FAILURE')))

    result = await self.compute(StrandsGoalSuccess, chat, trajectory_span(), plan_truth())

    self.assertEqual((result.status, result.score), (MetricComputationStatus.COMPLETED, 0.0))
    [call] = chat.calls
    self.assertEqual(
      call['contents'][0].parts[0].text,
      'CONVERSATION RECORD:\n'
      f'User: {SCENARIO}\n'
      "Action: find_user_id_by_email({'email': 'sam@example.com'})\n"
      'Tool: sam_1\n'
      "Action: cancel_pending_order({'order_id': '#W1', 'reason': 'no longer needed'})\n"
      'Tool: {"status": "cancelled"}\n'
      'Assistant: \n\n'
      f'SUCCESS ASSERTIONS:\n{ASSERTIONS}',
    )
    self.assertTrue(call['config'].system_instruction.startswith('You are an evaluator for an LLM-based agent.'))
    self.assertEqual([tool.function_declarations[0].name for tool in call['config'].tools], [GOAL_TOOL])

  async def test_a_reply_in_text_is_followed_by_a_call_that_forces_strands_tool(self) -> None:
    signed = {'text': 'It is correct.', 'thought_signature': 'c2lnbmF0dXJl'}
    chat = FakeGemini(
      response(signed, response_id='r1'),
      response(tool_call(CORRECTNESS_TOOL, reasoning='It names Dana.', verdict='CORRECT'), response_id='r2'),
    )

    result = await self.compute(StrandsCorrectness, chat, answer_span(), ground_truths(truth()))

    self.assertEqual(result.score, 1.0)
    assert result.metadata is not None
    self.assertEqual((result.metadata['judge_calls'], result.metadata['judge_response_ids']), (2, ['r1', 'r2']))
    forced = chat.calls[1]
    function_calling = forced['config'].tool_config.function_calling_config
    self.assertEqual((function_calling.mode, function_calling.allowed_function_names), ('ANY', [CORRECTNESS_TOOL]))
    # The second call carries the first reply, with its thought signature, then Strands' request for its tool.
    [_, reply, request] = forced['contents']
    self.assertEqual(reply.parts[0].text, 'It is correct.')
    self.assertIn(b'signature', [part.thought_signature for part in reply.parts])
    self.assertEqual(request.parts[0].text, 'You must format the previous response as structured output.')

  async def test_a_verdict_that_does_not_validate_is_asked_again(self) -> None:
    chat = FakeGemini(
      response(tool_call(CORRECTNESS_TOOL, reasoning='Unsure.', verdict='MAYBE')),
      response(tool_call(CORRECTNESS_TOOL, reasoning='It names Dana.', verdict='CORRECT')),
    )

    result = await self.compute(StrandsCorrectness, chat, answer_span(), ground_truths(truth()))

    self.assertEqual((result.score, result.reasoning), (1.0, 'It names Dana.'))
    self.assertEqual(len(chat.calls), 2)
    # Strands returned the validation error to the judge as its tool's result.
    [error] = [part.function_response for part in chat.calls[1]['contents'][-1].parts if part.function_response]
    self.assertIn("Field 'verdict': Input should be 'CORRECT' or 'INCORRECT'", json.dumps(error.response))

  async def test_a_unit_without_a_verdict_after_the_judge_s_output_attempts_fails_as_an_invalid_output(self) -> None:
    chat = FakeGemini(lambda call: response(tool_call(CORRECTNESS_TOOL, reasoning='Unsure.', verdict='MAYBE')))

    result = await self.compute(StrandsCorrectness, chat, answer_span(), ground_truths(truth()))

    self.assertEqual(result.status, MetricComputationStatus.FAILED)
    assert result.metadata is not None
    self.assertEqual(result.metadata['failure'], 'invalid_output')
    self.assertEqual((result.metadata['judge_calls'], result.metadata['judge_failed_calls']), (3, 1))
    self.assertEqual(result.metadata['judge_usage']['input_tokens'], 300)
    self.assertIn('beyond the limit of 3', result.error_message or '')
    self.assertEqual(len(chat.calls), 3)

  async def test_an_openai_compatible_judge_gets_strands_openai_request_without_streaming(self) -> None:
    requests: list[dict[str, Any]] = []
    verdict = {'reasoning': 'It names Dana.', 'verdict': 'CORRECT'}

    async def create(**request: Any) -> ChatCompletion:
      requests.append(request)
      tool_call = {
        'id': 'c1',
        'type': 'function',
        'function': {'name': CORRECTNESS_TOOL, 'arguments': json.dumps(verdict)},
      }
      message = {'role': 'assistant', 'content': None, 'reasoning_content': 'Thinking.', 'tool_calls': [tool_call]}
      usage = {
        'prompt_tokens': 100,
        'completion_tokens': 7,
        'total_tokens': 107,
        'prompt_tokens_details': {'cached_tokens': 60},
        'completion_tokens_details': {'reasoning_tokens': 5},
      }
      choice = {'index': 0, 'finish_reason': 'tool_calls', 'message': message}
      return ChatCompletion.model_validate(
        {
          'id': 'r1',
          'object': 'chat.completion',
          'created': 0,
          'model': 'judge-1-q4',
          'choices': [choice],
          'usage': usage,
        }
      )

    chat = MagicMock(spec=ChatOpenAI)
    chat.model, chat.reasoning_effort, chat.root_async_client = 'judge-1', 'high', MagicMock()
    chat.extra_body = {'provider': {'only': ['a']}}
    chat.model_copy.return_value = chat
    chat.root_async_client.chat.completions.create = create

    result = await self.compute(StrandsCorrectness, cast(Any, chat), answer_span(), ground_truths(truth()))

    self.assertEqual((result.status, result.score), (MetricComputationStatus.COMPLETED, 1.0), result.error_message)
    [request] = requests
    self.assertEqual(
      (request['model'], request['stream'], request['temperature'], request['reasoning_effort']),
      ('judge-1', False, 0.0, 'high'),
    )
    self.assertEqual(request['extra_body'], {'provider': {'only': ['a']}})
    self.assertEqual([tool['function']['name'] for tool in request['tools']], [CORRECTNESS_TOOL])
    self.assertEqual(request['messages'][0]['role'], 'system')
    assert result.metadata is not None
    self.assertEqual((result.metadata['judge_provider'], result.metadata['judge_response_id']), ('openai', 'r1'))
    self.assertEqual(
      result.metadata['judge_usage'],
      {'input_tokens': 100, 'output_tokens': 7, 'total_tokens': 107, 'cached_input_tokens': 60, 'reasoning_tokens': 5},
    )

  async def test_a_judge_error_fails_the_unit_with_its_class(self) -> None:
    result = await self.compute(
      StrandsCorrectness, FakeGemini(RuntimeError('500 internal')), answer_span(), ground_truths(truth())
    )

    self.assertEqual(result.status, MetricComputationStatus.FAILED)
    assert result.metadata is not None
    self.assertEqual((result.metadata['failure'], result.metadata['judge_calls']), ('provider', 1))
    self.assertIn('500 internal', result.error_message or '')

  async def test_a_check_strands_refuses_raises_a_worker_error(self) -> None:
    assert PYTHON is not None
    async with open_strands_worker(PYTHON) as worker:
      judge = strands_judge(FakeGemini(), worker)
      with recorded_judge_calls(), self.assertRaisesRegex(StrandsWorkerError, 'requires actual_trajectory'):
        await judge.evaluate('correctness', {'input': QUESTION, 'expected_assertion': EXPECTED_ANSWER})

  async def test_concurrent_checks_each_get_their_own_replies_and_a_cancelled_one_holds_up_none(self) -> None:
    blocked = asyncio.Event()

    async def reply(call: dict[str, Any]) -> types.GenerateContentResponse:
      question = call['contents'][0].parts[0].text.split('\n')[1]
      if question == 'Blocked?':
        blocked.set()
        await asyncio.Event().wait()
      return response(tool_call(CORRECTNESS_TOOL, reasoning=question, verdict='CORRECT'))

    questions = [f'Question {number}?' for number in range(5)]
    assert PYTHON is not None
    async with open_strands_worker(PYTHON) as worker:
      metric = StrandsCorrectness(judge=strands_judge(FakeGemini(reply), worker), output_token_limit=OUTPUT_LIMIT)

      def unit(question: str) -> Any:
        target = span('root', 'agent_root', parent=None, request=question, answer=Answer(text=ANSWER))
        return metric.compute(target, ground_truths(truth()))

      cancelled = asyncio.create_task(unit('Blocked?'))
      await blocked.wait()
      cancelled.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await cancelled
      results = await asyncio.gather(*(unit(question) for question in questions))

    self.assertEqual([result.reasoning for result in results], questions)

  async def test_a_worker_that_exits_fails_its_waiting_checks(self) -> None:
    assert PYTHON is not None
    async with open_strands_worker(PYTHON) as worker:

      async def reply(call: dict[str, Any]) -> types.GenerateContentResponse:
        worker._process.kill()
        await worker._process.wait()
        return response(tool_call(CORRECTNESS_TOOL, reasoning='Too late.', verdict='CORRECT'))

      judge = strands_judge(FakeGemini(reply), worker)
      case = {
        'input': QUESTION,
        'expected_assertion': EXPECTED_ANSWER,
        'actual_trajectory': session(answer_span(), request=QUESTION, answer=ANSWER, steps=False),
      }
      # The check whose judge call outlived the worker, with that call recorded, then a later one.
      for recorded in (1, 0):
        with recorded_judge_calls() as calls, self.assertRaisesRegex(StrandsWorkerError, 'exited with code'):
          await judge.evaluate('correctness', case)
        self.assertEqual(len(calls), recorded)


if __name__ == '__main__':
  unittest.main()
