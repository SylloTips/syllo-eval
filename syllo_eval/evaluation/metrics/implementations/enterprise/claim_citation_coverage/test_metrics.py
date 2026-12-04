import asyncio
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from syllo_eval.evaluation.claim_extractor import ClaimExtractionResult, ExtractedClaim
from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.metric_planner import MetricPlanItem, SpanTarget
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, SpanEvaluationMetric, sample_cache
from syllo_eval.evaluation.metrics.implementations.enterprise import (
  ClaimCitationCoverageClaimLevelClaimExtractorMetric,
  ClaimCitationCoverageClaimLevelJudgeMetric,
  ClaimCitationCoverageQuestionLevelClaimExtractorMetric,
  ClaimCitationCoverageQuestionLevelJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_claims import AnswerClaims
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_citation_coverage.assessment import (
  CitationAttachments,
  ClaimSupportJudgment,
)
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.evaluation.plan_executor import PlanExecutor
from syllo_eval.infrastructure.exceptions import JudgeOutputError
from syllo_eval.model import MetricComputation, MetricComputationStatus, Span
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

COMPLETED = MetricComputationStatus.COMPLETED
SKIPPED = MetricComputationStatus.SKIPPED
FAILED = MetricComputationStatus.FAILED
USAGE = {'input_tokens': 2, 'output_tokens': 1, 'total_tokens': 3}

REFUND = RetrievalItem(id='chunk-1', document_id='refund-policy', content='Refunds are issued within 14 days.')
SHIPPING = RetrievalItem(id='chunk-2', document_id='shipping-policy', content='Standard shipping costs 5 EUR.')
ANSWER = 'Refunds take 14 days [1]. Shipping is free [2].'
CLAIMS = ['Refunds take 14 days.', 'Shipping is free.']


def _attached(*cited: list[int]) -> dict[str, Any]:
  return {'attachments': [{'claim': number, 'cited_sources': sources} for number, sources in enumerate(cited, 1)]}


def _support(*supporting: int, reasoning: str = 'r') -> dict[str, Any]:
  return {'supporting_sources': list(supporting), 'reasoning': reasoning}


SUPPORT: dict[str, Any] = {
  CLAIMS[0]: _support(1, reasoning='Source 1 states 14 days.'),
  CLAIMS[1]: _support(reasoning='Source 2 says that shipping costs 5 EUR.'),
}
SOURCES_FOR_CLAIM = 'Sources that the answer cites for the claim:'


class _Judge:
  """Answers each kind of request: the claims, the attachment, and each claim's support judgment by its text.

  Any of them can be an exception, which the call raises.
  """

  def __init__(
    self,
    claims: list[str] | Exception,
    attachment: dict[str, Any] | Exception | None = None,
    support: dict[str, Any] | None = None,
  ):
    self.outputs: dict[type, Any] = {AnswerClaims: claims, CitationAttachments: attachment}
    self.support = support or {}
    self.requests: list[LlmJudgeRequest] = []

  async def judge(self, request: LlmJudgeRequest) -> LlmJudgeResponse:
    self.requests.append(request)
    # Let concurrent computations interleave, as real calls would.
    await asyncio.sleep(0)
    if request.response_model is ClaimSupportJudgment:
      output = self.support[_claim_of(request)]
    else:
      output = self.outputs[request.response_model]
    if isinstance(output, Exception):
      raise output
    if request.response_model is AnswerClaims:
      output = {'claims': output}
    return LlmJudgeResponse(
      provider='fake', model='test', output=request.response_model.model_validate(output), usage=dict(USAGE)
    )

  async def aclose(self) -> None:
    pass

  def of(self, response_model: type) -> list[LlmJudgeRequest]:
    return [request for request in self.requests if request.response_model is response_model]


def _claim_of(request: LlmJudgeRequest) -> str:
  return request.user_prompt.rsplit('\n', 1)[-1]


def _target(*citations: str, text: str = ANSWER, retrieval: list[RetrievalResult] | None = None) -> Span:
  if retrieval is None:
    retrieval = [RetrievalResult(kind='snippet', stage='selected', items=[REFUND, SHIPPING])]
  return span(answer=Answer(text=text, citations=list(citations)), retrieval=retrieval)


def _metadata(result: MetricComputationResult | MetricComputation) -> dict[str, Any]:
  assert result.metadata is not None
  return result.metadata


@contextmanager
def _sample() -> Iterator[None]:
  token = sample_cache.set({})
  try:
    yield
  finally:
    sample_cache.reset(token)


class ClaimCitationCoverageJudgeTest(unittest.IsolatedAsyncioTestCase):
  async def test_claim_level_scores_the_share_of_claims_that_cite_a_supporting_source(self) -> None:
    judge = _Judge(CLAIMS, _attached([1], [2]), SUPPORT)

    result = await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(
      _target('chunk-1', 'shipping-policy'), {}
    )

    self.assertEqual((result.status, result.score), (COMPLETED, 0.5))
    self.assertEqual(result.reasoning, '1 of 2 claims cite a source that supports them.')
    metadata = _metadata(result)
    self.assertEqual((metadata['claim_source'], metadata['citation_scope']), ('judge', 'claim'))
    self.assertEqual(
      metadata['counts'],
      {'claims': 2, 'uncited_claims': 0, 'citation_supported_claims': 1, 'citations': 2, 'citations_not_found': 0},
    )
    self.assertEqual(metadata['score_ratio'], {'numerator': 1, 'denominator': 2})
    self.assertEqual(
      metadata['claim_results'],
      [
        {
          'claim': CLAIMS[0],
          'supported': True,
          'cited_citations': ['chunk-1'],
          'supporting_citations': ['chunk-1'],
          'reasoning': 'Source 1 states 14 days.',
        },
        {
          'claim': CLAIMS[1],
          'supported': False,
          'cited_citations': ['shipping-policy'],
          'supporting_citations': [],
          'reasoning': 'Source 2 says that shipping costs 5 EUR.',
        },
      ],
    )
    self.assertEqual((metadata['judge_calls'], metadata['judge_usage']), (4, {key: 4 * n for key, n in USAGE.items()}))
    self.assertNotIn('citations_not_found', metadata)
    self.assertNotIn('usage_reported_by', metadata)
    self.assertEqual(
      result.raw_output,
      {
        'claim_extraction': {'claims': CLAIMS},
        'citation_attachment': _attached([1], [2]),
        'judgments': [{'claim': 1, **SUPPORT[CLAIMS[0]]}, {'claim': 2, **SUPPORT[CLAIMS[1]]}],
      },
    )

    decomposition, attachment = judge.of(AnswerClaims)[0], judge.of(CitationAttachments)[0]
    self.assertTrue(decomposition.user_prompt.endswith(f'Question:\nQuestion\n\nAnswer:\n{ANSWER}'))
    self.assertEqual(
      attachment.user_prompt,
      'Find the sources that the inline citations of the answer attach to each claim.\n\n'
      'Question:\nQuestion\n\n'
      f'Answer:\n{ANSWER}\n\n'
      'Sources that the answer cites, numbered in the order of its citation list:\n'
      'Source 1: citation "chunk-1"\nSource 2: citation "shipping-policy"\n\n'
      'Claims of the answer:\n1. Refunds take 14 days.\n2. Shipping is free.',
    )
    first, second = judge.of(ClaimSupportJudgment)
    self.assertEqual(first.system_prompt, second.system_prompt)
    self.assertNotIn('Additional requirements', first.system_prompt)
    self.assertEqual(
      first.user_prompt,
      'Judge whether the sources that the answer cites for the claim support it.\n\n'
      'Question:\nQuestion\n\n'
      f'Answer:\n{ANSWER}\n\n'
      f'{SOURCES_FOR_CLAIM}\n'
      'Source 1 (citation "chunk-1")\n'
      'retrieved_id: chunk-1\ndocument_id: refund-policy\ntitle: \nlocation: \n'
      'content:\nRefunds are issued within 14 days.\n\n'
      'Claim:\nRefunds take 14 days.',
    )
    self.assertIn('Source 2 (citation "shipping-policy")\nretrieved_id: chunk-2', second.user_prompt)
    self.assertNotIn('chunk-1', second.user_prompt.split(SOURCES_FOR_CLAIM)[1])
    self.assertTrue(all(request.temperature == 0.0 for request in judge.requests))

  async def test_question_level_scores_one_only_when_every_claim_cites_a_supporting_source(self) -> None:
    cases = [
      (SUPPORT, 0.0, '1 of 2 claims cite no source that supports them.'),
      ({**SUPPORT, CLAIMS[1]: _support(2)}, 1.0, 'All 2 claims cite a source that supports them.'),
    ]
    for support, score, reasoning in cases:
      with self.subTest(score=score):
        result = await ClaimCitationCoverageQuestionLevelJudgeMetric(
          judge_client=_Judge(CLAIMS, _attached([1], [2]), support)
        ).compute(_target('chunk-1', 'chunk-2'), {})

        self.assertEqual((result.status, result.score, result.reasoning), (COMPLETED, score, reasoning))
        self.assertNotIn('score_ratio', _metadata(result))
        self.assertEqual(_metadata(result)['counts']['citation_supported_claims'], 2 if score else 1)

  async def test_an_answer_attaching_no_citation_to_a_claim_cites_every_source_for_each_claim(self) -> None:
    exchange = RetrievalItem(id='chunk-3', document_id='refund-policy', content='Exchanges within 30 days.')
    target = _target(
      'refund-policy',
      'shipping-policy',
      text='Refunds take 14 days and shipping is free.\n\nSources: Refund policy, Shipping policy',
      retrieval=[RetrievalResult(kind='snippet', items=[REFUND, SHIPPING, exchange])],
    )
    judge = _Judge(CLAIMS, _attached([], []), {CLAIMS[0]: _support(1), CLAIMS[1]: _support()})

    result = await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(target, {})

    self.assertEqual(result.score, 0.5)
    metadata = _metadata(result)
    self.assertEqual((metadata['citation_scope'], metadata['counts']['uncited_claims']), ('answer', 0))
    self.assertEqual(
      [entry['cited_citations'] for entry in metadata['claim_results']], [['refund-policy', 'shipping-policy']] * 2
    )
    for request in judge.of(ClaimSupportJudgment):
      self.assertIn(
        'Source 1 (citation "refund-policy"), made of 2 retrieved items:\n'
        'Item 1 of 2 in source 1:\nretrieved_id: chunk-1\n',
        request.user_prompt,
      )
      self.assertIn('Item 2 of 2 in source 1:\nretrieved_id: chunk-3\n', request.user_prompt)
      self.assertIn('Source 2 (citation "shipping-policy")\nretrieved_id: chunk-2', request.user_prompt)

  async def test_claims_citing_nothing_or_only_unretrieved_sources_are_unsupported_without_a_judgment(self) -> None:
    claims = [*CLAIMS, 'Exchanges take 30 days.']
    # The first claim cites a retrieved and an unretrieved source, the second none, the third only the unretrieved one.
    judge = _Judge(claims, _attached([1, 2], [], [2]), {CLAIMS[0]: _support(1)})

    result = await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(
      _target('chunk-1', 'faq', 'chunk-2', text='Refunds take 14 days [1][2]. Shipping is free. Exchanges [2].'), {}
    )

    self.assertEqual(result.score, 1 / 3)
    self.assertEqual(
      result.reasoning, '1 of 3 claims cite a source that supports them. 1 of 3 citations match no retrieved item.'
    )
    metadata = _metadata(result)
    self.assertEqual((metadata['counts']['uncited_claims'], metadata['citations_not_found']), (1, ['faq']))
    self.assertEqual(
      [(entry['cited_citations'], entry['reasoning']) for entry in metadata['claim_results'][1:]],
      [([], 'The claim cites no source.'), (['faq'], 'No source the claim cites is a retrieved item.')],
    )
    (judged,) = judge.of(ClaimSupportJudgment)
    self.assertEqual(_claim_of(judged), CLAIMS[0])
    self.assertNotIn('faq', judged.user_prompt.split(SOURCES_FOR_CLAIM)[1])
    self.assertIn(
      'Source 2: citation "faq", not found among the retrieved items', judge.of(CitationAttachments)[0].user_prompt
    )
    self.assertEqual(metadata['judge_calls'], 3)

  async def test_both_levels_of_a_sample_score_one_assessment_whose_usage_one_of_them_reports(self) -> None:
    judge = _Judge(CLAIMS, _attached([1], [2]), SUPPORT)
    claim_level = ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge)
    question_level = ClaimCitationCoverageQuestionLevelJudgeMetric(judge_client=judge)
    target = _target('chunk-1', 'chunk-2')

    with _sample():
      claim_result, question_result = await asyncio.gather(
        claim_level.compute(target, {}), question_level.compute(target, {})
      )
      again = await question_level.compute(target, {})

    self.assertEqual(len(judge.requests), 4)
    self.assertEqual((claim_result.score, question_result.score, again.score), (0.5, 0.0, 0.0))
    self.assertEqual(_metadata(claim_result)['judge_calls'], 4)
    for result in (question_result, again):
      self.assertEqual(_metadata(result)['usage_reported_by'], claim_level.name)
      self.assertFalse(any(key.startswith('judge_') for key in _metadata(result)))
    self.assertEqual(_metadata(claim_result)['claim_results'], _metadata(question_result)['claim_results'])
    # Each result owns its values: changing one does not change the other.
    _metadata(claim_result)['claim_results'][0]['supported'] = False
    self.assertTrue(_metadata(question_result)['claim_results'][0]['supported'])

    with _sample():
      strict, plain = await asyncio.gather(
        ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge, rubric_addition='Be strict.').compute(
          target, {}
        ),
        question_level.compute(target, {}),
      )
    # Different rubric additions make different prompts, so the levels do not share an assessment. They still share the
    # extraction of the claims, whose usage the first of them reports.
    self.assertEqual(len(judge.requests), 11)
    self.assertEqual(len(judge.of(AnswerClaims)), 2)
    self.assertEqual(sum('Be strict.' in request.system_prompt for request in judge.requests), 2)
    self.assertEqual((_metadata(strict)['judge_calls'], _metadata(plain)['judge_calls']), (4, 3))
    self.assertNotIn('claim_extraction_usage_reported_by', _metadata(strict))
    self.assertEqual(_metadata(plain)['claim_extraction_usage_reported_by'], claim_level.name)
    self.assertNotIn('usage_reported_by', _metadata(plain))

  async def test_the_plan_executor_shares_the_assessment_between_the_computations_of_a_sample(self) -> None:
    judge = _Judge(CLAIMS, _attached([1], [2]), SUPPORT)
    target = _target('chunk-1', 'chunk-2')
    metrics: list[SpanEvaluationMetric] = [
      ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge),
      ClaimCitationCoverageQuestionLevelJudgeMetric(judge_client=judge),
    ]

    async def plan_items():
      for metric in metrics:
        target_span = SpanTarget(target_span_type='agent_root', span=target)
        yield MetricPlanItem(metric=metric, target=target_span, ground_truths={})

    created: list[MetricComputation] = []

    async def create(computation: MetricComputation) -> MetricComputation:
      created.append(computation)
      return computation

    unit_of_work = AsyncMock()
    unit_of_work.__aenter__.return_value.metric_computations.create = create
    with patch('syllo_eval.evaluation.plan_executor.UnitOfWork', return_value=unit_of_work):
      computations = await PlanExecutor(cast(Any, None)).execute(plan_items(), uuid4())

    self.assertEqual(len(judge.requests), 4)
    self.assertEqual([computation.score for computation in computations], [0.5, 0.0])
    self.assertEqual(sum('judge_usage' in _metadata(computation) for computation in created), 1)
    self.assertEqual(sum('usage_reported_by' in _metadata(computation) for computation in created), 1)

  async def test_an_answer_citing_no_retrieved_source_scores_zero_with_only_its_claims_extracted(self) -> None:
    cases = [
      ((), ' The answer cites no source.', 'The answer cites no source.', 2),
      (('faq',), ' 1 of 1 citations match no retrieved item.', 'No source the answer cites is a retrieved item.', None),
    ]
    for citations, suffix, claim_reasoning, uncited in cases:
      with self.subTest(citations=citations):
        judge = _Judge(CLAIMS)
        result = await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(_target(*citations), {})

        self.assertEqual((result.status, result.score), (COMPLETED, 0.0))
        self.assertEqual(result.reasoning, f'0 of 2 claims cite a source that supports them.{suffix}')
        self.assertEqual(len(judge.requests), 1)
        metadata = _metadata(result)
        self.assertEqual(metadata['judge_calls'], 1)
        self.assertEqual(metadata['counts'].get('uncited_claims'), uncited)
        self.assertEqual(metadata['counts']['citations_not_found'], len(citations))
        self.assertEqual(metadata.get('citations_not_found'), list(citations) or None)
        self.assertNotIn('citation_scope', metadata)
        self.assertEqual(
          [(entry['cited_citations'], entry['reasoning']) for entry in metadata['claim_results']],
          [(None, claim_reasoning)] * 2,
        )

  async def test_an_answer_without_claims_is_skipped(self) -> None:
    judge = _Judge([])
    result = await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(_target('chunk-1'), {})

    self.assertEqual((result.status, result.error_message), (SKIPPED, 'The answer makes no factual claims.'))
    self.assertEqual((_metadata(result)['counts']['claims'], _metadata(result)['judge_calls']), (0, 1))
    self.assertEqual(result.raw_output, {'claim_extraction': {'claims': []}})

    for text in ('', '  \n'):
      judge = _Judge(CLAIMS)
      result = await ClaimCitationCoverageQuestionLevelJudgeMetric(judge_client=judge).compute(
        _target('chunk-1', text=text), {}
      )
      self.assertEqual((result.status, result.error_message), (SKIPPED, 'The answer makes no factual claims.'))
      self.assertEqual(judge.requests, [])

  async def test_claims_are_kept_once_whatever_their_case_and_spacing(self) -> None:
    claims = ['Refunds take 14 days.', ' refunds  take 14 DAYS. ', '', 'Shipping is free.']
    judge = _Judge(claims, _attached([1], [2]), SUPPORT)

    result = await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(
      _target('chunk-1', 'chunk-2'), {}
    )

    self.assertEqual([_claim_of(request) for request in judge.of(ClaimSupportJudgment)], CLAIMS)
    self.assertEqual(_metadata(result)['score_ratio'], {'numerator': 1, 'denominator': 2})

  async def test_inputs_that_do_not_show_the_cited_content_are_skipped_before_any_call(self) -> None:
    unavailable = RetrievalResult(kind='document', availability='unavailable', reason='not exported')
    cases = [
      (span(), 'Trace does not provide an answer.'),
      (
        _target('chunk-1', retrieval=[RetrievalResult(kind='snippet', items=[RetrievalItem(id='chunk-1')])]),
        'Retrieved items the answer cites do not contain the content required by this metric.',
      ),
      (_target('faq', retrieval=[unavailable]), 'Trace does not provide the retrieved items the answer cites.'),
    ]
    for target, reason in cases:
      with self.subTest(reason):
        judge = _Judge(CLAIMS)
        metric = ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge)

        self.assertEqual(metric.input_skip_reason(target), reason)
        result = await metric.compute(target, {})
        self.assertEqual((result.status, result.error_message), (SKIPPED, reason))
        self.assertEqual(judge.requests, [])

  async def test_an_attachment_that_does_not_match_the_claims_and_sources_fails_with_its_usage(self) -> None:
    left_out = 'Judge did not attach citations to each claim exactly once.'
    cases = [
      ('a claim left out', _attached([1]), left_out),
      ('a claim twice', {'attachments': [{'claim': 1, 'cited_sources': [1]}] * 2}, left_out),
      ('a source the answer lacks', _attached([1], [3]), 'Judge named a source number that the answer does not cite.'),
    ]
    target = _target('chunk-1', 'chunk-2')
    for name, attachment, error in cases:
      with self.subTest(name):
        judge = _Judge(CLAIMS, attachment, SUPPORT)
        with _sample():
          failed, shared = await asyncio.gather(
            ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(target, {}),
            ClaimCitationCoverageQuestionLevelJudgeMetric(judge_client=judge).compute(target, {}),
          )

        self.assertEqual((failed.status, failed.error_message), (FAILED, error))
        metadata = _metadata(failed)
        self.assertEqual((metadata['failure'], metadata['attachment']), ('misaligned', attachment))
        self.assertEqual((metadata['judge_calls'], metadata['counts']['claims']), (2, 2))
        self.assertEqual(failed.raw_output, {'claim_extraction': {'claims': CLAIMS}})
        self.assertEqual(judge.of(ClaimSupportJudgment), [])
        self.assertEqual((shared.status, shared.error_message), (FAILED, error))
        self.assertEqual(_metadata(shared)['usage_reported_by'], 'claim_citation_coverage_claim_level_judge')
        self.assertNotIn('judge_calls', _metadata(shared))

  async def test_a_judgment_naming_a_source_the_claim_does_not_cite_fails(self) -> None:
    judge = _Judge(CLAIMS, _attached([1], [2]), {CLAIMS[0]: _support(1), CLAIMS[1]: _support(1)})

    result = await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(
      _target('chunk-1', 'chunk-2'), {}
    )

    error = 'Judge named a supporting source that the claim does not cite.'
    self.assertEqual((result.status, result.error_message), (FAILED, error))
    metadata = _metadata(result)
    self.assertEqual(
      (metadata['failure'], metadata['claim'], metadata['judgment']), ('misaligned', CLAIMS[1], _support(1))
    )
    self.assertEqual((metadata['judge_calls'], metadata['citation_scope']), (4, 'claim'))
    judgments = cast(dict, result.raw_output)['judgments']
    self.assertEqual(judgments, [{'claim': 1, **_support(1)}, {'claim': 2, **_support(1)}])

  async def test_a_failed_judge_call_fails_the_computation_and_keeps_its_usage(self) -> None:
    truncated = JudgeOutputError('judge', 'output does not parse', usage={'input_tokens': 5, 'output_tokens': 8_000})
    cases = [
      ('decomposition', _Judge(RuntimeError('provider down')), 'provider', 1),
      ('attachment', _Judge(CLAIMS, RuntimeError('provider down')), 'provider', 2),
      ('support', _Judge(CLAIMS, _attached([1], [2]), {**SUPPORT, CLAIMS[1]: truncated}), 'truncated', 4),
    ]
    for name, judge, failure, calls in cases:
      with self.subTest(name):
        result = await ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(
          _target('chunk-1', 'chunk-2'), {}
        )

        self.assertEqual(result.status, FAILED)
        metadata = _metadata(result)
        self.assertEqual(
          (metadata['failure'], metadata['judge_calls'], metadata['judge_failed_calls']), (failure, calls, 1)
        )
        self.assertEqual(metadata['claim_source'], 'judge')
        if name == 'support':
          self.assertEqual(metadata['judge_usage']['output_tokens'], 3 + 8_000)
          self.assertEqual(metadata['citation_scope'], 'claim')


class ClaimCitationCoverageClaimExtractorTest(unittest.IsolatedAsyncioTestCase):
  def _extractor(self) -> AsyncMock:
    extractor = AsyncMock()
    extractor.extract.return_value = ClaimExtractionResult(
      claims=[
        ExtractedClaim(subtype='Factoid', content=CLAIMS[0], evidences=[]),
        ExtractedClaim(subtype=' Unverifiable ', content='Happy to help.', evidences=[]),
        ExtractedClaim(subtype='Factoid', content=CLAIMS[1], evidences=[]),
      ],
      model='claim-extractor',
      usage={'input_tokens': 7},
      time_taken=0.2,
    )
    return extractor

  async def test_the_verifiable_extracted_claims_are_judged_and_both_levels_share_one_extraction(self) -> None:
    extractor = self._extractor()
    no_claims = AssertionError('the claim extractor variant does not ask the judge for claims')
    judge = _Judge(no_claims, _attached([1], [2]), SUPPORT)
    claim_level = ClaimCitationCoverageClaimLevelClaimExtractorMetric(
      judge_client=judge, claim_extractor_client=extractor
    )
    question_level = ClaimCitationCoverageQuestionLevelClaimExtractorMetric(
      judge_client=judge, claim_extractor_client=extractor
    )
    target = _target('chunk-1', 'chunk-2', text=f'{ANSWER} Happy to help.')

    with _sample():
      claim_result, question_result = await asyncio.gather(
        claim_level.compute(target, {}), question_level.compute(target, {})
      )

    extractor.extract.assert_awaited_once()
    user, assistant = extractor.extract.call_args.args[0]
    self.assertEqual((user.role, user.content), ('user', 'Question'))
    self.assertEqual((assistant.role, assistant.content), ('assistant', f'{ANSWER} Happy to help.'))
    self.assertEqual((len(judge.requests), judge.of(AnswerClaims)), (3, []))
    self.assertEqual((claim_result.score, question_result.score), (0.5, 0.0))
    metadata = _metadata(claim_result)
    self.assertEqual(metadata['claim_source'], 'orbitals')
    self.assertEqual(
      metadata['counts'],
      {
        'claims': 2,
        'excluded_unverifiable_claims': 1,
        'uncited_claims': 0,
        'citation_supported_claims': 1,
        'citations': 2,
        'citations_not_found': 0,
      },
    )
    self.assertEqual([entry['subtype'] for entry in metadata['claim_results']], ['Factoid', 'Factoid'])
    self.assertEqual(
      metadata['claim_extractor'],
      {'provider': 'orbitals', 'model': 'claim-extractor', 'usage': {'input_tokens': 7}, 'time_taken': 0.2},
    )
    self.assertEqual(metadata['judge_calls'], 3)
    self.assertNotIn('claim_extractor', _metadata(question_result))
    self.assertEqual(_metadata(question_result)['usage_reported_by'], claim_level.name)
    self.assertEqual(cast(dict, claim_result.raw_output)['claim_extraction']['model'], 'claim-extractor')

  async def test_the_judge_and_claim_extractor_variants_do_not_share_an_assessment(self) -> None:
    extractor = self._extractor()
    judge = _Judge(CLAIMS, _attached([1], [2]), SUPPORT)
    target = _target('chunk-1', 'chunk-2')

    with _sample():
      await asyncio.gather(
        ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge).compute(target, {}),
        ClaimCitationCoverageClaimLevelClaimExtractorMetric(
          judge_client=judge, claim_extractor_client=extractor
        ).compute(target, {}),
      )

    extractor.extract.assert_awaited_once()
    self.assertEqual((len(judge.of(AnswerClaims)), len(judge.of(CitationAttachments))), (1, 2))

  async def test_an_extraction_of_only_unverifiable_claims_is_skipped_with_its_usage(self) -> None:
    extractor = AsyncMock()
    extractor.extract.return_value = ClaimExtractionResult(
      claims=[ExtractedClaim(subtype='Unverifiable', content='Happy to help.', evidences=[])], model='m'
    )
    judge = _Judge(CLAIMS)

    result = await ClaimCitationCoverageQuestionLevelClaimExtractorMetric(
      judge_client=judge, claim_extractor_client=extractor
    ).compute(_target('chunk-1', text='Happy to help.'), {})

    self.assertEqual((result.status, result.error_message), (SKIPPED, 'The answer makes no factual claims.'))
    self.assertEqual(_metadata(result)['counts']['excluded_unverifiable_claims'], 1)
    self.assertEqual(_metadata(result)['claim_extractor']['model'], 'm')
    self.assertEqual(judge.requests, [])


if __name__ == '__main__':
  unittest.main()
