import asyncio
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock

from syllo_eval.evaluation.claim_extractor import ClaimExtractionResult, ExtractedClaim
from syllo_eval.evaluation.judge import LlmJudgeRequest, LlmJudgeResponse
from syllo_eval.evaluation.judge.prefix import SharedPromptPrefix, shared_prefix_of
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, sample_cache
from syllo_eval.evaluation.metrics.implementations.enterprise import (
  GroundednessClaimLevelClaimExtractorMetric,
  GroundednessClaimLevelJudgeMetric,
  GroundednessQuestionLevelClaimExtractorMetric,
  GroundednessQuestionLevelJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_claims import AnswerClaims
from syllo_eval.evaluation.metrics.implementations.enterprise.groundedness.assessment import ClaimGroundingJudgment
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.infrastructure.exceptions import JudgeOutputError
from syllo_eval.model import MetricComputation, MetricComputationStatus, Span
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

COMPLETED = MetricComputationStatus.COMPLETED
SKIPPED = MetricComputationStatus.SKIPPED
FAILED = MetricComputationStatus.FAILED
USAGE = {'input_tokens': 2, 'output_tokens': 1, 'total_tokens': 3}

REFUND = RetrievalItem(
  id='chunk-1', document_id='refund-policy', title='Refunds', content='Refunds are issued within 14 days.'
)
SHIPPING = RetrievalItem(id='chunk-2', document_id='shipping-policy', content='Standard shipping costs 5 EUR.')
ANSWER = 'Refunds take 14 days. Shipping is free.'
CLAIMS = ['Refunds take 14 days.', 'Shipping is free.']


def _grounding(*items: int, reasoning: str = 'r') -> dict[str, Any]:
  return {'supporting_items': list(items), 'reasoning': reasoning}


GROUNDING: dict[str, Any] = {
  CLAIMS[0]: _grounding(1, reasoning='Item 1 states 14 days.'),
  CLAIMS[1]: _grounding(reasoning='Item 2 says that shipping costs 5 EUR.'),
}


class _Judge:
  """Answers the extraction with ``claims`` and each grounding judgment by the text of its claim.

  Either can be an exception, which the call raises.
  """

  def __init__(self, claims: list[str] | Exception, grounding: dict[str, Any] | None = None):
    self.claims = claims
    self.grounding = grounding or {}
    self.requests: list[LlmJudgeRequest] = []

  async def judge(self, request: LlmJudgeRequest) -> LlmJudgeResponse:
    self.requests.append(request)
    # Let concurrent computations interleave, as real calls would.
    await asyncio.sleep(0)
    output = self.claims if request.response_model is AnswerClaims else self.grounding[_claim_of(request)]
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


def _target(
  text: str = ANSWER, retrieval: list[RetrievalResult] | None = None, citations: tuple[str, ...] = ()
) -> Span:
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


class GroundednessJudgeTest(unittest.IsolatedAsyncioTestCase):
  async def test_claim_level_scores_the_share_of_claims_that_the_retrieved_context_supports(self) -> None:
    judge = _Judge(CLAIMS, GROUNDING)

    result = await GroundednessClaimLevelJudgeMetric(judge_client=judge).compute(_target(), {})

    self.assertEqual((result.status, result.score), (COMPLETED, 0.5))
    self.assertEqual(result.reasoning, '1 of 2 claims are grounded in the retrieved context.')
    metadata = _metadata(result)
    self.assertEqual(metadata['claim_source'], 'judge')
    self.assertEqual(metadata['counts'], {'claims': 2, 'grounded_claims': 1, 'context_items': 2})
    self.assertEqual(metadata['score_ratio'], {'numerator': 1, 'denominator': 2})
    self.assertEqual(
      metadata['claim_results'],
      [
        {
          'claim': CLAIMS[0],
          'grounded': True,
          'supporting_retrieved_ids': ['chunk-1'],
          'reasoning': 'Item 1 states 14 days.',
        },
        {
          'claim': CLAIMS[1],
          'grounded': False,
          'supporting_retrieved_ids': [],
          'reasoning': 'Item 2 says that shipping costs 5 EUR.',
        },
      ],
    )
    self.assertEqual((metadata['judge_calls'], metadata['judge_usage']), (3, {key: 3 * n for key, n in USAGE.items()}))
    self.assertFalse({'usage_reported_by', 'claim_extraction_usage_reported_by', 'judge_cache_seconds'} & set(metadata))
    self.assertEqual(
      result.raw_output,
      {
        'claim_extraction': {'claims': CLAIMS},
        'judgments': [{'claim': 1, **GROUNDING[CLAIMS[0]]}, {'claim': 2, **GROUNDING[CLAIMS[1]]}],
      },
    )

    (decomposition,) = judge.of(AnswerClaims)
    self.assertTrue(decomposition.user_prompt.endswith(f'Question:\nQuestion\n\nAnswer:\n{ANSWER}'))
    first, second = judge.of(ClaimGroundingJudgment)
    self.assertEqual(first.system_prompt, second.system_prompt)
    self.assertNotIn('Additional requirements', first.system_prompt)
    self.assertEqual(
      first.user_prompt,
      'Judge whether the retrieved context supports the claim.\n\n'
      'Question:\nQuestion\n\n'
      f'Answer:\n{ANSWER}\n\n'
      'Retrieved context:\n'
      'Item 1\nretrieved_id: chunk-1\ndocument_id: refund-policy\ntitle: Refunds\nlocation: \n'
      'content:\nRefunds are issued within 14 days.\n\n'
      'Item 2\nretrieved_id: chunk-2\ndocument_id: shipping-policy\ntitle: \nlocation: \n'
      'content:\nStandard shipping costs 5 EUR.\n\n'
      'Claim:\nRefunds take 14 days.',
    )
    self.assertEqual(second.user_prompt, first.user_prompt.removesuffix(CLAIMS[0]) + CLAIMS[1])
    self.assertTrue(all(request.temperature == 0.0 for request in judge.requests))

  async def test_question_level_scores_one_only_when_the_context_supports_every_claim(self) -> None:
    cases = [
      (GROUNDING, 0.0, '1 of 2 claims are not grounded in the retrieved context.'),
      ({**GROUNDING, CLAIMS[1]: _grounding(2, 1)}, 1.0, 'All 2 claims are grounded in the retrieved context.'),
    ]
    for grounding, score, reasoning in cases:
      with self.subTest(score=score):
        result = await GroundednessQuestionLevelJudgeMetric(judge_client=_Judge(CLAIMS, grounding)).compute(
          _target(), {}
        )

        self.assertEqual((result.status, result.score, result.reasoning), (COMPLETED, score, reasoning))
        metadata = _metadata(result)
        self.assertNotIn('score_ratio', metadata)
        self.assertEqual(metadata['counts']['grounded_claims'], 2 if score else 1)
        if score:
          self.assertEqual(metadata['claim_results'][1]['supporting_retrieved_ids'], ['chunk-1', 'chunk-2'])

  async def test_claims_are_judged_against_every_available_item_whatever_its_kind_and_stage(self) -> None:
    exchange = RetrievalItem(id='doc-9', content='Exchanges are free within 30 days.')
    claims = [*CLAIMS, 'Exchanges are free.']
    judge = _Judge(claims, {CLAIMS[0]: _grounding(1), CLAIMS[1]: _grounding(), claims[2]: _grounding(3, 3)})
    target = _target(
      retrieval=[
        RetrievalResult(kind='snippet', stage='retrieved', ranked=False, items=[REFUND, SHIPPING]),
        RetrievalResult(kind='snippet', stage='selected', items=[REFUND]),
        RetrievalResult(kind='document', stage='generation_context', items=[exchange]),
      ]
    )

    result = await GroundednessClaimLevelJudgeMetric(judge_client=judge).compute(target, {})

    self.assertEqual(result.score, 2 / 3)
    metadata = _metadata(result)
    self.assertEqual(metadata['counts']['context_items'], 3)
    self.assertEqual(
      [entry['supporting_retrieved_ids'] for entry in metadata['claim_results']], [['chunk-1'], [], ['doc-9']]
    )
    for request in judge.of(ClaimGroundingJudgment):
      self.assertEqual(request.user_prompt.count('retrieved_id: chunk-1\n'), 1)
      self.assertIn('Item 3\nretrieved_id: doc-9\n', request.user_prompt)

  async def test_citations_play_no_part_in_groundedness(self) -> None:
    text = 'Refunds take 14 days [1]. Shipping is free [2].'
    for citations in ((), ('faq',), ('chunk-2', 'faq')):
      with self.subTest(citations=citations):
        judge = _Judge(CLAIMS, {**GROUNDING, CLAIMS[1]: _grounding(2)})
        metric = GroundednessClaimLevelJudgeMetric(judge_client=judge)
        target = _target(text, citations=citations)

        self.assertIsNone(metric.input_skip_reason(target))
        result = await metric.compute(target, {})

        self.assertEqual(
          (result.score, result.reasoning), (1.0, '2 of 2 claims are grounded in the retrieved context.')
        )
        self.assertFalse(any('citation' in key for key in _metadata(result)))
        for request in judge.of(ClaimGroundingJudgment):
          self.assertIn('Item 1\nretrieved_id: chunk-1\n', request.user_prompt)
          self.assertIn('Item 2\nretrieved_id: chunk-2\n', request.user_prompt)

  async def test_an_observed_empty_context_grounds_no_claim_without_judging_them(self) -> None:
    empty = [RetrievalResult(kind='document', stage='retrieved', ranked=False)]
    note = ' The retrieved context is empty.'
    cases = [
      (GroundednessClaimLevelJudgeMetric, f'0 of 2 claims are grounded in the retrieved context.{note}'),
      (GroundednessQuestionLevelJudgeMetric, f'2 of 2 claims are not grounded in the retrieved context.{note}'),
    ]
    for metric_class, reasoning in cases:
      with self.subTest(metric_class.metric_name):
        judge = _Judge(CLAIMS)
        result = await metric_class(judge_client=judge).compute(_target(retrieval=empty), {})

        self.assertEqual((result.status, result.score, result.reasoning), (COMPLETED, 0.0, reasoning))
        self.assertEqual(len(judge.requests), 1)
        metadata = _metadata(result)
        self.assertEqual(metadata['counts'], {'claims': 2, 'grounded_claims': 0, 'context_items': 0})
        self.assertEqual(metadata['judge_calls'], 1)
        self.assertEqual(
          [entry['reasoning'] for entry in metadata['claim_results']], ['The retrieved context is empty.'] * 2
        )
        self.assertEqual(result.raw_output, {'claim_extraction': {'claims': CLAIMS}})

  async def test_inputs_that_do_not_show_the_whole_context_are_skipped_before_any_call(self) -> None:
    unavailable = RetrievalResult(kind='document', availability='unavailable', reason='not exported')
    no_content = RetrievalResult(kind='snippet', items=[REFUND, RetrievalItem(id='chunk-3')])
    cases = [
      (span(), 'Trace does not provide an answer.'),
      (_target(retrieval=[]), 'Trace does not provide the retrieved context.'),
      (
        _target(retrieval=[RetrievalResult(kind='snippet', items=[REFUND]), unavailable]),
        'Retrieval unavailable: not exported.',
      ),
      (_target(retrieval=[no_content]), 'Retrieved items do not contain the content required by this metric.'),
    ]
    for target, reason in cases:
      with self.subTest(reason):
        judge = _Judge(CLAIMS)
        metric = GroundednessQuestionLevelJudgeMetric(judge_client=judge)

        self.assertEqual(metric.input_skip_reason(target), reason)
        result = await metric.compute(target, {})
        self.assertEqual((result.status, result.error_message), (SKIPPED, reason))
        self.assertEqual(judge.requests, [])

  async def test_an_answer_without_claims_is_skipped(self) -> None:
    judge = _Judge([])
    result = await GroundednessClaimLevelJudgeMetric(judge_client=judge).compute(_target(), {})

    self.assertEqual((result.status, result.error_message), (SKIPPED, 'The answer makes no factual claims.'))
    metadata = _metadata(result)
    self.assertEqual((metadata['counts'], metadata['judge_calls']), ({'claims': 0, 'context_items': 2}, 1))
    self.assertEqual(result.raw_output, {'claim_extraction': {'claims': []}})

    for text in ('', ' \n'):
      judge = _Judge(CLAIMS)
      result = await GroundednessQuestionLevelJudgeMetric(judge_client=judge).compute(_target(text), {})
      self.assertEqual((result.status, result.error_message), (SKIPPED, 'The answer makes no factual claims.'))
      self.assertEqual(judge.requests, [])

  async def test_both_levels_of_a_sample_score_one_assessment_whose_usage_one_of_them_reports(self) -> None:
    judge = _Judge(CLAIMS, GROUNDING)
    claim_level = GroundednessClaimLevelJudgeMetric(judge_client=judge)
    question_level = GroundednessQuestionLevelJudgeMetric(judge_client=judge)

    with _sample():
      claim_result, question_result = await asyncio.gather(
        claim_level.compute(_target(), {}), question_level.compute(_target(), {})
      )

    self.assertEqual(len(judge.requests), 3)
    self.assertEqual((claim_result.score, question_result.score), (0.5, 0.0))
    self.assertEqual(_metadata(claim_result)['judge_calls'], 3)
    self.assertEqual(_metadata(question_result)['usage_reported_by'], claim_level.name)
    self.assertFalse(any(key.startswith('judge_') for key in _metadata(question_result)))
    self.assertEqual(_metadata(claim_result)['claim_results'], _metadata(question_result)['claim_results'])
    # Each result owns its values: changing one does not change the other.
    _metadata(claim_result)['claim_results'][0]['grounded'] = False
    self.assertTrue(_metadata(question_result)['claim_results'][0]['grounded'])

  async def test_the_calls_of_an_answer_share_a_prompt_prefix_whose_cache_cost_is_reported(self) -> None:
    prefixes: list[SharedPromptPrefix | None] = []

    class CachingJudge(_Judge):
      """Caches the shared prefix, as the Gemini judge client does."""

      async def judge(self, request: LlmJudgeRequest) -> LlmJudgeResponse:
        if request.response_model is ClaimGroundingJudgment:
          prefix = shared_prefix_of(request.system_prompt, request.user_prompt)
          prefixes.append(prefix)
          if prefix is not None and not prefix.cache_attempted:
            prefix.cache_attempted = True
            prefix.cache_creation_input_tokens = 100
            prefix.cache_seconds = 0.25
        return await super().judge(request)

    judge = CachingJudge(CLAIMS, GROUNDING)
    result = await GroundednessClaimLevelJudgeMetric(judge_client=judge).compute(_target(), {})

    first, second = prefixes
    assert first is not None
    self.assertIs(first, second)
    self.assertEqual(first.requests, 2)
    for request in judge.of(ClaimGroundingJudgment):
      self.assertEqual(request.system_prompt, first.system_prompt)
      self.assertEqual(request.user_prompt, f'{first.user_prefix}\n\nClaim:\n{_claim_of(request)}')
    metadata = _metadata(result)
    self.assertEqual(
      metadata['judge_usage'], {**{key: 3 * n for key, n in USAGE.items()}, 'cache_creation_input_tokens': 100}
    )
    self.assertEqual(metadata['judge_cache_seconds'], 0.25)

  async def test_a_judgment_naming_an_item_outside_the_context_fails_with_its_usage(self) -> None:
    for number in (0, 3):
      with self.subTest(number=number):
        judgment = _grounding(1, number)
        judge = _Judge(CLAIMS, {CLAIMS[0]: _grounding(1), CLAIMS[1]: judgment})

        result = await GroundednessClaimLevelJudgeMetric(judge_client=judge).compute(_target(), {})

        error = 'Judge named an item number that is not in the retrieved context.'
        self.assertEqual((result.status, result.error_message), (FAILED, error))
        metadata = _metadata(result)
        self.assertEqual(
          (metadata['failure'], metadata['claim'], metadata['judgment']), ('misaligned', CLAIMS[1], judgment)
        )
        self.assertEqual((metadata['judge_calls'], metadata['counts']), (3, {'claims': 2, 'context_items': 2}))
        self.assertEqual(
          result.raw_output,
          {
            'claim_extraction': {'claims': CLAIMS},
            'judgments': [{'claim': 1, **_grounding(1)}, {'claim': 2, **judgment}],
          },
        )

  async def test_a_failed_judge_call_fails_the_computation_and_keeps_its_usage(self) -> None:
    truncated = JudgeOutputError('judge', 'output does not parse', usage={'input_tokens': 5, 'output_tokens': 8_000})
    cases = [
      ('extraction', _Judge(RuntimeError('provider down')), 'provider', 1, None),
      ('grounding', _Judge(CLAIMS, {**GROUNDING, CLAIMS[1]: truncated}), 'truncated', 3, 2 + 8_000),
    ]
    for name, judge, failure, calls, output_tokens in cases:
      with self.subTest(name):
        result = await GroundednessClaimLevelJudgeMetric(judge_client=judge).compute(_target(), {})

        self.assertEqual(result.status, FAILED)
        metadata = _metadata(result)
        self.assertEqual(
          (metadata['failure'], metadata['judge_calls'], metadata['judge_failed_calls']), (failure, calls, 1)
        )
        self.assertEqual(metadata.get('judge_usage', {}).get('output_tokens'), output_tokens)
        self.assertEqual(metadata['claim_source'], 'judge')
        self.assertEqual(metadata['counts'].get('claims'), None if name == 'extraction' else 2)

  async def test_a_rubric_addition_applies_to_the_grounding_calls_only(self) -> None:
    judge = _Judge(CLAIMS, GROUNDING)

    await GroundednessClaimLevelJudgeMetric(judge_client=judge, rubric_addition='Count exact figures only.').compute(
      _target(), {}
    )

    for request in judge.of(ClaimGroundingJudgment):
      self.assertTrue(request.system_prompt.endswith('Count exact figures only.'))
    self.assertNotIn('Count exact figures only.', judge.of(AnswerClaims)[0].system_prompt)


class GroundednessClaimExtractorTest(unittest.IsolatedAsyncioTestCase):
  async def test_the_verifiable_extracted_claims_are_judged_and_both_levels_share_one_extraction(self) -> None:
    extractor = AsyncMock()
    extractor.extract.return_value = ClaimExtractionResult(
      claims=[
        ExtractedClaim(subtype='Factoid', content=CLAIMS[0], evidences=[]),
        ExtractedClaim(subtype='Unverifiable', content='Happy to help.', evidences=[]),
        ExtractedClaim(subtype='Factoid', content=CLAIMS[1], evidences=[]),
      ],
      model='claim-extractor',
      usage={'input_tokens': 7},
      time_taken=0.2,
    )
    judge = _Judge(AssertionError('the claim extractor variant does not ask the judge for claims'), GROUNDING)
    claim_level = GroundednessClaimLevelClaimExtractorMetric(judge_client=judge, claim_extractor_client=extractor)
    question_level = GroundednessQuestionLevelClaimExtractorMetric(judge_client=judge, claim_extractor_client=extractor)

    with _sample():
      claim_result, question_result = await asyncio.gather(
        claim_level.compute(_target(), {}), question_level.compute(_target(), {})
      )

    extractor.extract.assert_awaited_once()
    self.assertEqual((len(judge.requests), judge.of(AnswerClaims)), (2, []))
    self.assertEqual((claim_result.score, question_result.score), (0.5, 0.0))
    metadata = _metadata(claim_result)
    self.assertEqual(metadata['claim_source'], 'orbitals')
    self.assertEqual(
      metadata['counts'],
      {'claims': 2, 'excluded_unverifiable_claims': 1, 'grounded_claims': 1, 'context_items': 2},
    )
    self.assertEqual([entry['subtype'] for entry in metadata['claim_results']], ['Factoid', 'Factoid'])
    self.assertEqual(
      metadata['claim_extractor'],
      {'provider': 'orbitals', 'model': 'claim-extractor', 'usage': {'input_tokens': 7}, 'time_taken': 0.2},
    )
    self.assertEqual(metadata['judge_calls'], 2)
    self.assertNotIn('claim_extractor', _metadata(question_result))
    self.assertEqual(_metadata(question_result)['usage_reported_by'], claim_level.name)

  async def test_a_claim_extractor_error_fails_the_computation(self) -> None:
    extractor = AsyncMock()
    extractor.extract.side_effect = RuntimeError('claim extractor down')
    metric = GroundednessClaimLevelClaimExtractorMetric(judge_client=_Judge(CLAIMS), claim_extractor_client=extractor)

    with self.assertRaisesRegex(RuntimeError, 'claim extractor down'):
      await metric.compute(_target(), {})


if __name__ == '__main__':
  unittest.main()
