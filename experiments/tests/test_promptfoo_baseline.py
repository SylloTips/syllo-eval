import asyncio
import json
import subprocess
import tempfile
import unittest
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import JsonValue

from syllo_eval.evaluation.judge import LlmJudgeResponse
from syllo_eval.evaluation.metrics.implementations.rag.contextual_precision_judge import (
  ContextualPrecisionDocumentJudgeMetric,
)
from syllo_eval.infrastructure.exceptions import ExternalServiceError, JudgeOutputError
from syllo_eval.model import MetricComputationStatus, Span
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

from ablation_metrics import SEARCH_SPAN_TYPE, GoldClaimsContextualRecall, OrbitalsClaimsContextualRecall
from baseline_judge import JudgeText
from benchmarks.common import Claim
from benchmarks.orbitals_claims import CLAIMS_KEY as ORBITALS_CLAIMS_KEY
from judge import VerdictStore
from judge_fakes import FakeChatModel, rate_limit
from metric_fakes import (
  EXPECTED_ANSWER,
  QUESTION,
  ScriptedJudge,
  claims_truth,
  ground_truths,
  search_span,
  span,
  truth,
  without_judge_keys,
)
from promptfoo_baseline import (
  METRIC_KEYS,
  PROMPTFOO_VERSION,
  WORKER_DIR,
  PromptfooContextRelevance,
  PromptfooFactuality,
  PromptfooGoldClaimsContextRecall,
  PromptfooJudge,
  PromptfooOrbitalsClaimsContextRecall,
  PromptfooWorker,
  PromptfooWorkerError,
  PromptfooWorkerSettings,
  grading_messages,
  open_promptfoo_worker,
  promptfoo_metrics,
)

OUTPUT_LIMIT = 1_000
USAGE = {'input_tokens': 100, 'output_tokens': 7, 'total_tokens': 107}
CLAIMS = (Claim('c1', 'Dana approved the budget.'), Claim('c2', 'The approval was in May.'))
# A context-recall reply: one classification line per claim, as promptfoo's prompt asks for.
RECALL_LINES = (
  '1. Dana approved the budget. The first document says so. So [Attributed]',
  '2. The approval was in May. No document gives a date. So [Not Attributed]',
)
ANSWER = 'Dana approved it, in May.'

# A grading result, as the worker returns promptfoo's: a function of the check and of the judge's reply.
Grading = Callable[[dict[str, Any], str], dict[str, Any]]


def graded(passed: bool, score: float | None = None, reason: str = 'Graded.', **metadata: Any) -> dict[str, Any]:
  return {'pass': passed, 'score': float(passed) if score is None else score, 'reason': reason, 'metadata': metadata}


def recall_grading(check: dict[str, Any], reply: str) -> dict[str, Any]:
  """Context recall as promptfoo grades it: one attribution per line that holds an attribution token."""
  lines = [line for line in reply.split('\n') if '[attributed]' in line.lower() or '[not attributed]' in line.lower()]
  attributions: list[dict[str, Any]] = [
    {'sentence': line, 'attributed': '[not attributed]' not in line.lower()} for line in lines
  ]
  score = sum(item['attributed'] for item in attributions) / len(attributions)
  return graded(score >= 0.5, score, sentenceAttributions=attributions)


class FakeWorker:
  """Stands in for promptfoo's worker: a check sends itself, as JSON, to the judge as its grading prompt, and
  ``grading`` grades the judge's reply, as promptfoo would."""

  def __init__(self, grading: Grading):
    self._grading = grading
    self.checks: list[dict[str, Any]] = []

  async def check(
    self,
    judge: Callable[[str], Any],
    *,
    assertion: Mapping[str, JsonValue],
    variables: Mapping[str, JsonValue],
    prompt: str,
    output: str = '',
  ) -> tuple[dict[str, Any], list[LlmJudgeResponse[JudgeText]]]:
    check = {'assertion': dict(assertion), 'vars': dict(variables), 'prompt': prompt, 'output': output}
    self.checks.append(check)
    response = await judge(json.dumps(check))
    return self._grading(check, response.output.text), [response]


def promptfoo_judge(
  chat: FakeChatModel, worker: Any, *, max_attempts: int = 1, verdicts: VerdictStore | None = None
) -> PromptfooJudge:
  return PromptfooJudge(
    cast(ChatGoogleGenerativeAI, chat),
    worker=cast(PromptfooWorker, worker),
    temperature=0.0,
    max_concurrent_requests=2,
    max_attempts=max_attempts,
    verdicts=verdicts,
  )


def judged_document(prompt: str) -> str:
  """The text of the only document of a fake relevance check's grading prompt."""
  [document] = json.loads(prompt)['vars']['context']
  return document


def relevance_reply(prompt: str) -> str:
  """The judge quotes each document, but d2, which it finds irrelevant."""
  document = judged_document(prompt)
  return 'Insufficient Information' if document == 'Text of d2.' else document


def relevance_grading(check: dict[str, Any], reply: str) -> dict[str, Any]:
  return graded(reply != 'Insufficient Information')


def answer_span(text: str | None = ANSWER) -> Span:
  answer = Answer(text=text) if text is not None else None
  return span('root', 'agent_root', parent=None, request=QUESTION, answer=answer)


class GradingMessagesTest(unittest.TestCase):
  def test_a_plain_prompt_is_one_user_message(self) -> None:
    self.assertEqual(grading_messages('Grade this.\ncontext: [1, 2]'), [HumanMessage('Grade this.\ncontext: [1, 2]')])

  def test_a_chat_prompt_keeps_its_messages_with_system_messages_as_such(self) -> None:
    prompt = json.dumps([{'role': 'system', 'content': 'You grade.'}, {'role': 'user', 'content': 'Grade this.'}])

    self.assertEqual(grading_messages(prompt), [SystemMessage('You grade.'), HumanMessage('Grade this.')])

  def test_system_messages_alone_go_out_as_one_user_message(self) -> None:
    prompt = json.dumps([{'role': 'system', 'content': 'Grade this.'}, {'role': 'system', 'content': 'Answer Y.'}])

    [message] = grading_messages(prompt)

    self.assertIsInstance(message, HumanMessage)
    self.assertEqual(message.content, [{'type': 'text', 'text': 'Grade this.'}, {'type': 'text', 'text': 'Answer Y.'}])

  def test_json_that_is_no_list_of_chat_messages_stays_one_user_message(self) -> None:
    for prompt in ('["Grade this."]', '{"role": "user", "content": "Grade this."}', '[]', '[{"role": "tool"}]'):
      with self.subTest(prompt=prompt):
        self.assertEqual(grading_messages(prompt), [HumanMessage(prompt)])


class PromptfooJudgeTest(unittest.IsolatedAsyncioTestCase):
  async def test_replies_in_plain_text_with_system_messages_as_the_system_instruction(self) -> None:
    chat = FakeChatModel('{"category": "C", "reason": "Same facts."}')
    prompt = json.dumps([{'role': 'system', 'content': 'You compare.'}, {'role': 'user', 'content': 'Compare.'}])

    response = await promptfoo_judge(chat, FakeWorker(relevance_grading)).reply(prompt)

    self.assertEqual(response.output, JudgeText(text='{"category": "C", "reason": "Same facts."}'))
    self.assertEqual((response.provider, response.model, response.response_id), ('gemini', 'judge-1-001', 'response-1'))
    self.assertEqual((response.usage, response.attempts), (USAGE, 1))
    [call] = chat.calls
    self.assertEqual(call['messages'], [SystemMessage('You compare.'), HumanMessage('Compare.')])
    # The configured temperature, system messages as the system instruction, and no output limit, as in promptfoo.
    self.assertEqual(call['options'], {'convert_system_message_to_human': False, 'temperature': 0.0})

  async def test_a_reply_without_text_fails_as_an_invalid_output_with_its_usage(self) -> None:
    with self.assertRaises(JudgeOutputError) as raised:
      await promptfoo_judge(FakeChatModel(' '), FakeWorker(relevance_grading)).reply('Grade this.')

    self.assertEqual(raised.exception.usage, USAGE)

  async def test_a_check_returns_its_judge_call_with_promptfoo_grading_as_the_output(self) -> None:
    worker = FakeWorker(lambda check, reply: graded(True, 0.75, 'Good.', extractedSentences=[reply]))
    judge = promptfoo_judge(FakeChatModel('Dana approved it.'), worker)

    response = await judge.grade(assertion={'type': 'context-relevance'}, variables={'query': 'q'}, prompt='q')

    self.assertEqual((response.output.passed, response.output.score, response.output.reason), (True, 0.75, 'Good.'))
    self.assertEqual(response.output.text, 'Dana approved it.')
    self.assertEqual(response.output.metadata, {'extractedSentences': ['Dana approved it.']})
    self.assertEqual((response.usage, response.response_id), (USAGE, 'response-1'))

  async def test_a_reply_promptfoo_cannot_read_fails_as_an_invalid_output_with_its_usage(self) -> None:
    worker = FakeWorker(lambda check, reply: graded(False, 0.0, 'Could not extract JSON', graderError=True))

    with self.assertRaises(JudgeOutputError) as raised:
      await promptfoo_judge(FakeChatModel('No JSON here.'), worker).grade(
        assertion={'type': 'factuality'}, variables={}, prompt='q'
      )

    self.assertIn('promptfoo could not read the judge output: Could not extract JSON', str(raised.exception))
    self.assertEqual(raised.exception.usage, USAGE)

  async def test_a_relevance_reply_rejected_for_its_formatting_is_graded_again_without_it(self) -> None:
    text = '**Relevant sentences:**\n\n- "Dana approved it."\n2. “It was in May.”'

    def grading(check: dict[str, Any], reply: str) -> dict[str, Any]:
      if '"' in reply:
        return graded(False, 0.0, 'Grader output does not quote the provided context', graderError=True)
      return graded(True, extractedSentences=reply.split('\n')[2:])

    chat = FakeChatModel(text)

    response = await promptfoo_judge(chat, FakeWorker(grading)).grade(
      assertion={'type': 'context-relevance'}, variables={}, prompt='q'
    )

    self.assertEqual((response.output.passed, response.output.text), (True, text))
    self.assertEqual(response.output.metadata, {'extractedSentences': ['Dana approved it.', 'It was in May.']})
    self.assertEqual((len(chat.calls), response.usage), (1, USAGE))

  async def test_a_check_must_make_exactly_one_judge_call(self) -> None:
    class SilentWorker:
      async def check(self, judge: Any, **check: Any) -> tuple[dict[str, Any], list[Any]]:
        return graded(True), []

    with self.assertRaisesRegex(PromptfooWorkerError, 'made 0 judge calls'):
      await promptfoo_judge(FakeChatModel(), SilentWorker()).grade(
        assertion={'type': 'factuality'}, variables={}, prompt='q'
      )


class PromptfooContextRelevanceTest(unittest.IsolatedAsyncioTestCase):
  def metric(self, chat: FakeChatModel, worker: FakeWorker, **judge: Any) -> PromptfooContextRelevance:
    return PromptfooContextRelevance(
      judge=promptfoo_judge(chat, worker, **judge),
      output_token_limit=OUTPUT_LIMIT,
      target_span_types=(SEARCH_SPAN_TYPE,),
    )

  async def test_judges_each_document_in_its_own_call_and_scores_the_verdicts_as_precision(self) -> None:
    chat, worker = FakeChatModel(relevance_reply), FakeWorker(relevance_grading)
    target = search_span('s1', ['d1', 'd2', 'd3'])

    result = await self.metric(chat, worker).compute(target, ground_truths(truth()))

    def decision(rank: int, document: str, relevant: bool) -> dict[str, Any]:
      text = f'Text of {document}.'
      reasoning = text if relevant else 'Insufficient Information'
      return {'judgments': [{'rank': rank, 'retrieved_id': document, 'relevant': relevant, 'reasoning': reasoning}]}

    built_in = ContextualPrecisionDocumentJudgeMetric(
      judge_client=ScriptedJudge(decision(1, 'd1', True), decision(2, 'd2', False), decision(3, 'd3', True)),
      target_span_types=(SEARCH_SPAN_TYPE,),
    )
    expected = await built_in.compute(target, ground_truths(truth()))
    self.assertEqual(result.status, MetricComputationStatus.COMPLETED)
    self.assertAlmostEqual(result.score or 0.0, (1 + 2 / 3) / 2)
    self.assertEqual(result.score, expected.score)
    self.assertEqual(without_judge_keys(result.metadata), without_judge_keys(expected.metadata))
    self.assertEqual(result.raw_output, expected.raw_output)
    assert result.metadata is not None
    self.assertEqual((result.metadata['judge_calls'], result.metadata['judge_usage']['output_tokens']), (3, 21))

    self.assertEqual(
      sorted(worker.checks, key=lambda check: check['vars']['context']),
      [
        {
          'assertion': {'type': 'context-relevance'},
          'vars': {'query': QUESTION, 'context': [f'Text of {document}.']},
          'prompt': QUESTION,
          'output': '',
        }
        for document in ('d1', 'd2', 'd3')
      ],
    )

  async def test_a_document_is_its_title_then_its_content(self) -> None:
    worker = FakeWorker(relevance_grading)
    items = [RetrievalItem(id='d1', title='Budget policy', content='Dana approves budgets.')]
    ranking = RetrievalResult(kind='document', stage='selected', items=items, ranked=True)
    target = span('s1', SEARCH_SPAN_TYPE, request=QUESTION, retrieval=[ranking])

    await self.metric(FakeChatModel('Dana approves budgets.'), worker).compute(target, ground_truths(truth()))

    [check] = worker.checks
    self.assertEqual(check['vars']['context'], ['Budget policy\n\nDana approves budgets.'])

  async def test_a_stored_grading_is_reused_by_a_later_run_with_its_original_usage(self) -> None:
    chat, worker = FakeChatModel(relevance_reply), FakeWorker(relevance_grading)
    with tempfile.TemporaryDirectory() as folder:
      verdicts = VerdictStore(Path(folder) / 'verdicts.sqlite', 'scope')
      metric = self.metric(chat, worker, verdicts=verdicts)
      first = await metric.compute(search_span('s1', ['d1', 'd2']), ground_truths(truth()))
      later = await metric.compute(search_span('s2', ['d2', 'd1']), ground_truths(truth()))
      verdicts.close()

    self.assertEqual(
      sorted(judged_document(call['messages'][0].text) for call in chat.calls), ['Text of d1.', 'Text of d2.']
    )
    # A reused check reaches neither the judge nor promptfoo.
    self.assertEqual(len(worker.checks), 2)
    assert first.metadata is not None and later.metadata is not None
    self.assertEqual(first.metadata['judge_usage'], later.metadata['judge_usage'])
    self.assertEqual((first.score, later.score), (1.0, 0.5))

  async def test_a_check_that_failed_is_not_stored_and_a_later_run_judges_it_again(self) -> None:
    def grading(check: dict[str, Any], reply: str) -> dict[str, Any]:
      if reply == 'Garbled.':
        return graded(False, 0.0, 'Grader output does not quote the provided context', graderError=True)
      return graded(True)

    chat = FakeChatModel('Garbled.', 'Text of d1.')
    with tempfile.TemporaryDirectory() as folder:
      verdicts = VerdictStore(Path(folder) / 'verdicts.sqlite', 'scope')
      metric = self.metric(chat, FakeWorker(grading), verdicts=verdicts)
      first = await metric.compute(search_span('s1', ['d1']), ground_truths(truth()))
      later = await metric.compute(search_span('s2', ['d1']), ground_truths(truth()))
      verdicts.close()

    self.assertEqual((first.status, later.status), (MetricComputationStatus.FAILED, MetricComputationStatus.COMPLETED))
    self.assertEqual((len(chat.calls), later.score), (2, 1.0))

  async def test_a_reply_promptfoo_cannot_read_fails_the_unit_as_an_invalid_output(self) -> None:
    def grading(check: dict[str, Any], reply: str) -> dict[str, Any]:
      if reply == 'Insufficient Information':
        return graded(False, 0.0, 'Grader output does not quote the provided context', graderError=True)
      return graded(True)

    result = await self.metric(FakeChatModel(relevance_reply), FakeWorker(grading)).compute(
      search_span('s1', ['d1', 'd2']), ground_truths(truth())
    )

    self.assertEqual(result.status, MetricComputationStatus.FAILED)
    assert result.metadata is not None
    self.assertEqual(result.metadata['failure'], 'invalid_output')
    self.assertEqual(result.metadata['judge_failed_calls'], 1)
    self.assertIn('does not quote the provided context', result.error_message or '')

  async def test_a_provider_error_fails_the_unit_with_its_class(self) -> None:
    result = await self.metric(FakeChatModel(lambda prompt: rate_limit()), FakeWorker(relevance_grading)).compute(
      search_span('s1', ['d1']), ground_truths(truth())
    )

    self.assertEqual(result.status, MetricComputationStatus.FAILED)
    assert result.metadata is not None
    self.assertEqual(result.metadata['failure'], 'provider')


class PromptfooContextRecallTest(unittest.IsolatedAsyncioTestCase):
  def metric(self, chat: FakeChatModel, worker: FakeWorker) -> PromptfooGoldClaimsContextRecall:
    return PromptfooGoldClaimsContextRecall(
      judge=promptfoo_judge(chat, worker), output_token_limit=OUTPUT_LIMIT, target_span_types=(SEARCH_SPAN_TYPE,)
    )

  async def test_judges_every_claim_in_one_call_and_matches_the_classifications_by_position(self) -> None:
    chat, worker = FakeChatModel('classification\n' + '\n'.join(RECALL_LINES)), FakeWorker(recall_grading)
    target = search_span('s1', ['d1', 'd2'], stage='retrieved')

    result = await self.metric(chat, worker).compute(target, ground_truths(claims_truth(*CLAIMS)))

    def judgment(claim: Claim, attributable: bool, line: str) -> dict[str, Any]:
      return {
        'judgments': [
          {'statement': claim.text, 'attributable': attributable, 'supporting_retrieved_ids': [], 'reasoning': line}
        ]
      }

    built_in = GoldClaimsContextualRecall(
      judge_client=ScriptedJudge(
        judgment(CLAIMS[0], True, RECALL_LINES[0]), judgment(CLAIMS[1], False, RECALL_LINES[1])
      ),
      target_span_types=(SEARCH_SPAN_TYPE,),
    )
    expected = await built_in.compute(target, ground_truths(claims_truth(*CLAIMS)))
    self.assertEqual(result.score, 0.5)
    self.assertEqual(without_judge_keys(result.metadata), without_judge_keys(expected.metadata))
    assert result.metadata is not None
    self.assertEqual([entry['claim_id'] for entry in result.metadata['statement_results']], ['c1', 'c2'])
    self.assertEqual(result.metadata['judge_calls'], 1)
    # The claims reach promptfoo one per line, through a variable that it inserts as is.
    self.assertEqual(
      worker.checks,
      [
        {
          'assertion': {'type': 'context-recall', 'value': '{{ claims }}'},
          'vars': {'claims': f'{CLAIMS[0].text}\n{CLAIMS[1].text}', 'context': ['Text of d1.', 'Text of d2.']},
          'prompt': QUESTION,
          'output': '',
        }
      ],
    )

  async def test_a_wrong_number_of_classifications_fails_the_unit_as_misaligned(self) -> None:
    chat = FakeChatModel(RECALL_LINES[0])

    result = await self.metric(chat, FakeWorker(recall_grading)).compute(
      search_span('s1', ['d1'], stage='retrieved'), ground_truths(claims_truth(*CLAIMS))
    )

    self.assertEqual(result.status, MetricComputationStatus.FAILED)
    assert result.metadata is not None and result.raw_output is not None
    self.assertEqual((result.metadata['failure'], result.metadata['judge_calls']), ('misaligned', 1))
    self.assertEqual(result.error_message, 'promptfoo returned 1 context recall classifications for 2 statements.')
    self.assertEqual(result.raw_output['text'], RECALL_LINES[0])

  async def test_a_numbered_classification_must_be_the_claim_at_its_position(self) -> None:
    target, truths = search_span('s1', ['d1'], stage='retrieved'), ground_truths(claims_truth(*CLAIMS))
    repeated, unnumbered = [
      await self.metric(FakeChatModel(text), FakeWorker(recall_grading)).compute(target, truths)
      for text in (
        f'{RECALL_LINES[0]}\n{RECALL_LINES[0]}',
        '**Classification:** [Attributed]\n**Classification:** [Not Attributed]',
      )
    ]

    assert repeated.metadata is not None
    self.assertEqual((repeated.status, repeated.metadata['failure']), (MetricComputationStatus.FAILED, 'misaligned'))
    self.assertEqual(
      repeated.error_message, 'promptfoo numbered its context recall classifications [1, 1], for 2 statements.'
    )
    self.assertEqual((unnumbered.status, unnumbered.score), (MetricComputationStatus.COMPLETED, 0.5))

  async def test_a_list_written_twice_counts_once_only_if_its_numbers_and_verdicts_repeat(self) -> None:
    target, truths = search_span('s1', ['d1'], stage='retrieved'), ground_truths(claims_truth(*CLAIMS))
    reasoning = ('So **[Attributed]**', 'So **[Not Attributed]**')

    for lines, completed in (
      ((*reasoning, *RECALL_LINES), True),
      ((*RECALL_LINES, *RECALL_LINES), True),
      ((*reversed(reasoning), *RECALL_LINES), False),
      ((*RECALL_LINES, *reasoning), False),
      ((RECALL_LINES[0], RECALL_LINES[0], RECALL_LINES[1], RECALL_LINES[1]), False),
      ((*reasoning, *reversed(RECALL_LINES)), False),
    ):
      with self.subTest(lines=lines):
        result = await self.metric(FakeChatModel('\n'.join(lines)), FakeWorker(recall_grading)).compute(target, truths)
        assert result.metadata is not None
        if completed:
          self.assertEqual((result.status, result.score), (MetricComputationStatus.COMPLETED, 0.5))
          self.assertEqual([r['reasoning'] for r in result.metadata['statement_results']], list(RECALL_LINES))
        else:
          self.assertEqual(result.metadata['failure'], 'misaligned')

  async def test_a_claim_on_several_lines_is_refused_rather_than_split(self) -> None:
    claims = (Claim('c1', 'Dana approved the budget.\nIn May.'),)

    with self.assertRaisesRegex(ValueError, 'one claim per line'):
      await self.metric(FakeChatModel(), FakeWorker(recall_grading)).compute(
        search_span('s1', ['d1'], stage='retrieved'), ground_truths(claims_truth(*claims))
      )

  async def test_the_wixqa_variant_reads_the_orbitals_claims_as_the_main_pass_does(self) -> None:
    chat = FakeChatModel('\n'.join(line.replace('[Not Attributed]', '[Attributed]') for line in RECALL_LINES))
    metric = PromptfooOrbitalsClaimsContextRecall(
      judge=promptfoo_judge(chat, FakeWorker(recall_grading)), output_token_limit=OUTPUT_LIMIT
    )

    self.assertEqual(
      metric.ground_truth_keys, OrbitalsClaimsContextualRecall(judge_client=ScriptedJudge()).ground_truth_keys
    )
    self.assertEqual(
      (metric.ground_truth_keys, metric.name), ((ORBITALS_CLAIMS_KEY,), 'promptfoo_context_recall_orbitals_claims')
    )
    result = await metric.compute(
      search_span('s1', ['d1'], stage='retrieved'), ground_truths(claims_truth(*CLAIMS, key=ORBITALS_CLAIMS_KEY))
    )
    self.assertEqual((result.score, len(chat.calls)), (1.0, 1))


class PromptfooFactualityTest(unittest.IsolatedAsyncioTestCase):
  async def test_grades_the_answer_against_the_expected_one_in_one_call(self) -> None:
    for passed, score in ((True, 1.0), (False, 0.0)):
      with self.subTest(passed=passed):

        def grading(check: dict[str, Any], reply: str, passed: bool = passed) -> dict[str, Any]:
          return graded(passed, reason='Category A: a subset.')

        worker = FakeWorker(grading)
        metric = PromptfooFactuality(
          judge=promptfoo_judge(FakeChatModel('{"category": "A"}'), worker), output_token_limit=OUTPUT_LIMIT
        )

        result = await metric.compute(answer_span(), ground_truths(truth()))

        self.assertEqual((result.status, result.score), (MetricComputationStatus.COMPLETED, score))
        self.assertEqual(result.reasoning, 'Category A: a subset.')
        assert result.metadata is not None
        self.assertEqual((result.metadata['judge_calls'], result.metadata['judge_usage']), (1, USAGE))
        # The expected answer reaches promptfoo through a variable that it inserts as is.
        self.assertEqual(
          worker.checks,
          [
            {
              'assertion': {'type': 'factuality', 'value': '{{ expected }}'},
              'vars': {'expected': EXPECTED_ANSWER},
              'prompt': QUESTION,
              'output': ANSWER,
            }
          ],
        )

  async def test_skips_a_trace_without_an_answer(self) -> None:
    chat = FakeChatModel()
    metric = PromptfooFactuality(
      judge=promptfoo_judge(chat, FakeWorker(relevance_grading)), output_token_limit=OUTPUT_LIMIT
    )

    result = await metric.compute(answer_span(None), ground_truths(truth()))

    self.assertEqual(result.status, MetricComputationStatus.SKIPPED)
    self.assertEqual(chat.calls, [])


class PromptfooMetricsTest(unittest.TestCase):
  def test_each_benchmark_gets_a_metric_for_each_judge_metric_of_its_main_arm_that_promptfoo_has(self) -> None:
    judge = promptfoo_judge(FakeChatModel(), FakeWorker(relevance_grading))
    expected = {
      'erb': ['promptfoo_context_relevance', 'promptfoo_context_recall_gold_claims', 'promptfoo_factuality'],
      'wixqa': ['promptfoo_context_relevance', 'promptfoo_context_recall_orbitals_claims', 'promptfoo_factuality'],
      # Promptfoo cannot grade plans against a reference plan.
      'tau2': [],
    }
    for benchmark, names in expected.items():
      with self.subTest(benchmark=benchmark):
        metrics = promptfoo_metrics(benchmark, judge, output_token_limit=OUTPUT_LIMIT)  # type: ignore[arg-type]
        self.assertEqual([metric.name for metric in metrics.values()], names)
        self.assertEqual(tuple(metrics), METRIC_KEYS if names else ())
        self.assertTrue(all(PROMPTFOO_VERSION in (metric.description or '') for metric in metrics.values()))

  def test_the_pinned_release_is_the_worker_dependency(self) -> None:
    self.assertEqual(PROMPTFOO_VERSION, '0.126.0')


class PromptfooWorkerSetupTest(unittest.IsolatedAsyncioTestCase):
  async def test_a_node_that_does_not_start_is_a_setup_error(self) -> None:
    with self.assertRaisesRegex(ValueError, r'Node.js did not start \(/nonexistent/node\).*npm ci'):
      async with open_promptfoo_worker('/nonexistent/node'):
        pass


def _supported_node() -> str | None:
  """The Node.js of ``PROMPTFOO_WORKER_NODE`` when it runs the installed promptfoo, else None."""
  node = PromptfooWorkerSettings().node
  if not (WORKER_DIR / 'node_modules' / 'promptfoo' / 'package.json').exists():
    return None
  try:
    version = subprocess.run([node, '--version'], capture_output=True, text=True, check=True, timeout=30).stdout
  except (OSError, subprocess.SubprocessError):
    return None
  return node if tuple(int(part) for part in version.strip().lstrip('v').split('.')[:2]) >= (22, 22) else None


NODE = _supported_node()


def reply(text: str) -> LlmJudgeResponse[JudgeText]:
  return LlmJudgeResponse(provider='fake', model='judge', output=JudgeText(text=text), usage=USAGE)


@unittest.skipIf(NODE is None, 'needs Node.js 22.22 or later in PROMPTFOO_WORKER_NODE and `npm ci` in promptfoo_worker')
class PromptfooWorkerTest(unittest.IsolatedAsyncioTestCase):
  """Promptfoo's own checks, run by the real worker, with the judge's replies scripted."""

  async def test_runs_a_check_and_passes_its_judge_call_back(self) -> None:
    prompts: list[str] = []

    async def judge(prompt: str) -> LlmJudgeResponse[JudgeText]:
      prompts.append(prompt)
      return reply('Dana approved the budget in May.')

    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:
      result, responses = await worker.check(
        judge,
        assertion={'type': 'context-relevance'},
        variables={
          'query': QUESTION,
          'context': ['Budget policy\n\nDana approved the budget in May. The office has a cat.'],
        },
        prompt=QUESTION,
      )

    [prompt] = prompts
    self.assertTrue(prompt.startswith('Please extract relevant sentences from the provided context'))
    self.assertIn(f'query: {QUESTION}\ncontext: Budget policy\n\nDana approved the budget in May.', prompt)
    self.assertEqual(
      (result['pass'], result['score'], responses), (True, 1, [reply('Dana approved the budget in May.')])
    )
    self.assertEqual(result['metadata']['extractedSentences'], ['Dana approved the budget in May.'])
    # The documents Python sent are not sent back.
    self.assertNotIn('context', result['metadata'])

  async def test_a_quoted_sentence_counts_only_if_the_document_holds_it(self) -> None:
    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:
      for text, passed in (
        ('- "Dana approved the budget."', True),
        ('"The limit is 10. Ask Dana."', True),
        ('- "Sam approved the budget."', False),
        ('"The code is A- B."', False),
        ('""', False),
      ):
        with self.subTest(text=text):
          grade = promptfoo_judge(FakeChatModel(text), worker).grade(
            assertion={'type': 'context-relevance'},
            variables={
              'query': QUESTION,
              'context': ['Dana approved the budget. The limit is 10. Ask Dana. The code is AB.'],
            },
            prompt=QUESTION,
          )
          if passed:
            self.assertTrue((await grade).output.passed)
          else:
            with self.assertRaisesRegex(JudgeOutputError, 'does not quote the provided context'):
              await grade

  async def test_context_recall_inserts_the_claims_as_they_are_and_classifies_each(self) -> None:
    prompts: list[str] = []

    async def judge(prompt: str) -> LlmJudgeResponse[JudgeText]:
      prompts.append(prompt)
      return reply('\n'.join(RECALL_LINES))

    claims = 'Dana approved the budget.\nThe approval was in {{ May }}.'
    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:
      result, _ = await worker.check(
        judge,
        assertion={'type': 'context-recall', 'value': '{{ claims }}'},
        variables={'claims': claims, 'context': ['Text of d1.', 'Text of d2.']},
        prompt=QUESTION,
      )

    self.assertTrue(prompts[0].endswith(f'context:Text of d1.\n\nText of d2.\nanswer:{claims}\nclassification:\n'))
    attributions = result['metadata']['sentenceAttributions']
    self.assertEqual([item['attributed'] for item in attributions], [True, False])
    self.assertEqual(result['score'], 0.5)

  async def test_factuality_sends_a_chat_prompt_and_grades_its_category(self) -> None:
    prompts: list[str] = []

    async def judge(prompt: str) -> LlmJudgeResponse[JudgeText]:
      prompts.append(prompt)
      return reply('{"category": "D", "reason": "It names someone else."}')

    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:
      result, _ = await worker.check(
        judge,
        assertion={'type': 'factuality', 'value': '{{ expected }}'},
        variables={'expected': EXPECTED_ANSWER},
        prompt=QUESTION,
        output='Sam approved it.',
      )

    system, user = grading_messages(prompts[0])
    self.assertIsInstance(system, SystemMessage)
    self.assertIn('precise factuality evaluator', str(system.content))
    for value in (QUESTION, EXPECTED_ANSWER, 'Sam approved it.'):
      self.assertIn(value, str(user.content))
    self.assertEqual((result['pass'], result['score'], result['reason']), (False, 0, 'It names someone else.'))

  async def test_a_judge_error_fails_the_check_with_that_error(self) -> None:
    failure = ExternalServiceError('gemini', 'judge', RuntimeError('quota exhausted'))

    async def judge(prompt: str) -> LlmJudgeResponse[JudgeText]:
      raise failure

    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:
      with self.assertRaises(ExternalServiceError) as raised:
        await worker.check(judge, assertion={'type': 'factuality', 'value': 'X'}, variables={}, prompt='Q', output='Y')

    self.assertIs(raised.exception, failure)

  async def test_a_check_promptfoo_refuses_raises_a_worker_error(self) -> None:
    async def judge(prompt: str) -> LlmJudgeResponse[JudgeText]:
      raise AssertionError('no judge call expected')

    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:
      with self.assertRaisesRegex(PromptfooWorkerError, 'Context is required'):
        await worker.check(judge, assertion={'type': 'context-relevance'}, variables={'query': 'q'}, prompt='q')

  async def test_concurrent_checks_each_get_their_own_replies_and_a_cancelled_one_holds_up_none(self) -> None:
    blocked = asyncio.Event()

    async def judge(prompt: str) -> LlmJudgeResponse[JudgeText]:
      document = prompt.rpartition('context: ')[2].split('\n')[0]
      if document == 'Blocked.':
        blocked.set()
        await asyncio.Event().wait()
      return reply(document)

    documents = [f'Document {number} holds the answer.' for number in range(5)]
    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:

      def check(document: str) -> Any:
        return worker.check(
          judge, assertion={'type': 'context-relevance'}, variables={'query': 'q', 'context': [document]}, prompt='q'
        )

      cancelled = asyncio.create_task(check('Blocked.'))
      await blocked.wait()
      cancelled.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await cancelled
      results = await asyncio.gather(*(check(document) for document in documents))

    self.assertEqual([result['metadata']['extractedSentences'] for result, _ in results], [[d] for d in documents])

  async def test_a_worker_that_exits_fails_its_waiting_checks(self) -> None:
    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:

      async def judge(prompt: str) -> LlmJudgeResponse[JudgeText]:
        worker._process.kill()
        await worker._process.wait()
        return reply('Too late.')

      for usage in (USAGE, None):
        # The check whose judge call outlived the worker, with that call's usage, then a later one.
        with self.assertRaisesRegex(PromptfooWorkerError, 'exited with code') as raised:
          await worker.check(
            judge, assertion={'type': 'context-relevance'}, variables={'query': 'q', 'context': ['A.']}, prompt='q'
          )
        self.assertEqual(raised.exception.usage, usage)

  async def test_the_metrics_score_through_the_real_worker(self) -> None:
    def chat_reply(prompt: str) -> str:
      if prompt.startswith('Please extract relevant sentences'):
        return 'Insufficient Information' if 'context: Text of d2.' in prompt else 'Text of d1.'
      if 'precise factuality evaluator' in prompt:
        return '{"category": "D", "reason": "It names someone else."}'
      return '\n'.join(RECALL_LINES)

    chat = FakeChatModel(chat_reply)
    assert NODE is not None
    async with open_promptfoo_worker(NODE) as worker:
      judge = promptfoo_judge(chat, worker)
      metrics = promptfoo_metrics('erb', judge, output_token_limit=OUTPUT_LIMIT)
      relevance = await metrics['relevance'].compute(search_span('s1', ['d1', 'd2']), ground_truths(truth()))
      recall = await metrics['recall'].compute(
        span(
          'root',
          'agent_root',
          parent=None,
          request=QUESTION,
          retrieval=[
            RetrievalResult(
              kind='document', stage='retrieved', items=[RetrievalItem(id='d1', content='Text of d1.')], ranked=False
            )
          ],
        ),
        ground_truths(claims_truth(*CLAIMS)),
      )
      answer = await metrics['answer'].compute(answer_span('Sam approved it.'), ground_truths(truth()))

    self.assertEqual((relevance.score, recall.score, answer.score), (1.0, 0.5, 0.0))
    self.assertEqual(answer.reasoning, 'It names someone else.')
    factuality_call = next(call for call in chat.calls if len(call['messages']) == 2)
    self.assertIsInstance(factuality_call['messages'][0], SystemMessage)


if __name__ == '__main__':
  unittest.main()
