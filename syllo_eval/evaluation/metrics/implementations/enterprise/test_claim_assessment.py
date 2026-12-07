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
  ClaimCitationCoverageQuestionLevelJudgeMetric,
  GroundednessClaimLevelClaimExtractorMetric,
  GroundednessClaimLevelJudgeMetric,
  GroundednessQuestionLevelJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_claims import AnswerClaims
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_citation_coverage.assessment import (
  CitationAttachments,
  ClaimSupportJudgment,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.groundedness.assessment import ClaimGroundingJudgment
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.evaluation.plan_executor import PlanExecutor
from syllo_eval.model import MetricComputation, MetricComputationStatus, Span
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

USAGE = {'input_tokens': 2, 'output_tokens': 1, 'total_tokens': 3}
CLAIMS = ['Refunds take 14 days.', 'Shipping is free.']
OUTPUTS: dict[type, dict[str, Any]] = {
  AnswerClaims: {'claims': CLAIMS},
  CitationAttachments: {'attachments': [{'claim': 1, 'cited_sources': [1]}, {'claim': 2, 'cited_sources': [2]}]},
  ClaimSupportJudgment: {'supporting_sources': [], 'reasoning': 'r'},
  ClaimGroundingJudgment: {'supporting_items': [1], 'reasoning': 'r'},
}
CCC_CLAIM = ClaimCitationCoverageClaimLevelJudgeMetric.metric_name
GROUNDEDNESS_CLAIM = GroundednessClaimLevelJudgeMetric.metric_name


class _Judge:
  """Answers every kind of request of both families; the extraction can fail, or wait until ``release`` is set."""

  def __init__(self, extraction_error: Exception | None = None, release: asyncio.Event | None = None):
    self.extraction_error = extraction_error
    self.release = release
    self.requests: list[LlmJudgeRequest] = []

  async def judge(self, request: LlmJudgeRequest) -> LlmJudgeResponse:
    self.requests.append(request)
    await asyncio.sleep(0)
    if request.response_model is AnswerClaims:
      if self.release is not None:
        await self.release.wait()
      if self.extraction_error is not None:
        raise self.extraction_error
    output = request.response_model.model_validate(OUTPUTS[request.response_model])
    return LlmJudgeResponse(provider='fake', model='test', output=output, usage=dict(USAGE))

  async def aclose(self) -> None:
    pass

  def of(self, response_model: type) -> list[LlmJudgeRequest]:
    return [request for request in self.requests if request.response_model is response_model]


def _target() -> Span:
  items = [
    RetrievalItem(id='chunk-1', content='Refunds are issued within 14 days.'),
    RetrievalItem(id='chunk-2', content='Standard shipping costs 5 EUR.'),
  ]
  return span(
    answer=Answer(text='Refunds take 14 days [1]. Shipping is free [2].', citations=['chunk-1', 'chunk-2']),
    retrieval=[RetrievalResult(kind='snippet', items=items)],
  )


def _families(judge: _Judge) -> list[SpanEvaluationMetric]:
  return [
    ClaimCitationCoverageClaimLevelJudgeMetric(judge_client=judge),
    ClaimCitationCoverageQuestionLevelJudgeMetric(judge_client=judge),
    GroundednessClaimLevelJudgeMetric(judge_client=judge),
    GroundednessQuestionLevelJudgeMetric(judge_client=judge),
  ]


def _metadata(result: MetricComputationResult | MetricComputation) -> dict[str, Any]:
  assert result.metadata is not None
  return result.metadata


def _judge_calls(results: list[MetricComputationResult] | list[MetricComputation]) -> int:
  return sum(_metadata(result).get('judge_calls', 0) for result in results)


@contextmanager
def _sample() -> Iterator[None]:
  token = sample_cache.set({})
  try:
    yield
  finally:
    sample_cache.reset(token)


class SharedClaimExtractionTest(unittest.IsolatedAsyncioTestCase):
  async def test_both_families_judge_one_extraction_whose_usage_one_computation_reports(self) -> None:
    judge = _Judge()
    target = _target()

    with _sample():
      results = await asyncio.gather(*(metric.compute(target, {}) for metric in _families(judge)))

    ccc_claim, ccc_question, groundedness_claim, groundedness_question = results
    self.assertEqual(len(judge.of(AnswerClaims)), 1)
    self.assertEqual((len(judge.of(ClaimSupportJudgment)), len(judge.of(ClaimGroundingJudgment))), (2, 2))
    self.assertEqual([result.score for result in results], [0.0, 0.0, 1.0, 1.0])
    for result in results:
      self.assertEqual([entry['claim'] for entry in _metadata(result)['claim_results']], CLAIMS)
    # Every call is counted once: the extraction and claim citation coverage's calls in its claim level, and
    # groundedness's calls in its own claim level.
    self.assertEqual(_judge_calls(results), len(judge.requests))
    self.assertEqual((_metadata(ccc_claim)['judge_calls'], _metadata(groundedness_claim)['judge_calls']), (4, 2))
    self.assertEqual(_metadata(ccc_question)['usage_reported_by'], CCC_CLAIM)
    self.assertEqual(_metadata(groundedness_question)['usage_reported_by'], GROUNDEDNESS_CLAIM)
    for result in (groundedness_claim, groundedness_question):
      self.assertEqual(_metadata(result)['claim_extraction_usage_reported_by'], CCC_CLAIM)
    for result in (ccc_claim, ccc_question):
      self.assertNotIn('claim_extraction_usage_reported_by', _metadata(result))

  async def test_the_plan_executor_shares_the_extraction_between_the_families_of_a_sample(self) -> None:
    judge = _Judge()
    target = _target()

    async def plan_items():
      for metric in _families(judge):
        yield MetricPlanItem(
          metric=metric, target=SpanTarget(target_span_type='agent_root', span=target), ground_truths={}
        )

    created: list[MetricComputation] = []

    async def create(computation: MetricComputation) -> MetricComputation:
      created.append(computation)
      return computation

    unit_of_work = AsyncMock()
    unit_of_work.__aenter__.return_value.metric_computations.create = create
    with patch('syllo_eval.evaluation.plan_executor.UnitOfWork', return_value=unit_of_work):
      computations = await PlanExecutor(cast(Any, None), max_concurrent_tasks=2).execute(plan_items(), uuid4())

    self.assertEqual([computation.score for computation in computations], [0.0, 0.0, 1.0, 1.0])
    self.assertEqual(len(judge.of(AnswerClaims)), 1)
    self.assertEqual(_judge_calls(created), len(judge.requests))

  async def test_a_family_that_starts_after_the_other_ended_reuses_its_extraction(self) -> None:
    judge = _Judge()
    ccc, _, groundedness, _ = _families(judge)

    with _sample():
      first = await ccc.compute(_target(), {})
      later = await groundedness.compute(_target(), {})

    self.assertEqual(len(judge.of(AnswerClaims)), 1)
    self.assertEqual((_metadata(first)['judge_calls'], _metadata(later)['judge_calls']), (4, 2))
    self.assertEqual(_metadata(later)['claim_extraction_usage_reported_by'], CCC_CLAIM)

  async def test_a_failed_extraction_fails_both_families_and_counts_its_usage_once(self) -> None:
    judge = _Judge(extraction_error=RuntimeError('provider down'))

    with _sample():
      results = await asyncio.gather(*(metric.compute(_target(), {}) for metric in _families(judge)))

    self.assertEqual(len(judge.requests), 1)
    for result in results:
      self.assertEqual((result.status, result.error_message), (MetricComputationStatus.FAILED, 'provider down'))
      self.assertEqual(_metadata(result)['failure'], 'provider')
    self.assertEqual(_judge_calls(results), 1)
    self.assertEqual(_metadata(results[0])['judge_failed_calls'], 1)
    self.assertEqual(_metadata(results[1])['usage_reported_by'], CCC_CLAIM)
    for result in results[2:]:
      self.assertEqual(_metadata(result)['claim_extraction_usage_reported_by'], CCC_CLAIM)
      self.assertFalse(any(key.startswith('judge_') for key in _metadata(result)))

  async def test_an_extraction_outlives_a_cancelled_family_that_shared_it(self) -> None:
    release = asyncio.Event()
    judge = _Judge(release=release)
    ccc, _, groundedness, _ = _families(judge)

    with _sample():
      cancelled = asyncio.create_task(ccc.compute(_target(), {}))
      remaining = asyncio.create_task(groundedness.compute(_target(), {}))
      while not judge.of(AnswerClaims):
        await asyncio.sleep(0)
      cancelled.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await cancelled
      release.set()
      result = await remaining

    self.assertEqual(len(judge.of(AnswerClaims)), 1)
    self.assertEqual(result.score, 1.0)
    # The family that remains is the first to receive the extraction, so it reports the extraction's usage.
    self.assertEqual(_metadata(result)['judge_calls'], 3)
    self.assertNotIn('claim_extraction_usage_reported_by', _metadata(result))

  async def test_both_families_share_the_claim_extractor_extraction_and_report_its_usage_once(self) -> None:
    judge = _Judge()
    extractor = AsyncMock()
    extractor.extract.return_value = ClaimExtractionResult(
      claims=[ExtractedClaim(subtype='Factoid', content=claim, evidences=[]) for claim in CLAIMS], model='m'
    )

    with _sample():
      ccc, groundedness = await asyncio.gather(
        ClaimCitationCoverageClaimLevelClaimExtractorMetric(
          judge_client=judge, claim_extractor_client=extractor
        ).compute(_target(), {}),
        GroundednessClaimLevelClaimExtractorMetric(judge_client=judge, claim_extractor_client=extractor).compute(
          _target(), {}
        ),
      )

    extractor.extract.assert_awaited_once()
    self.assertEqual(judge.of(AnswerClaims), [])
    self.assertEqual(_metadata(ccc)['claim_extractor']['model'], 'm')
    self.assertNotIn('claim_extractor', _metadata(groundedness))
    self.assertEqual(
      _metadata(groundedness)['claim_extraction_usage_reported_by'],
      ClaimCitationCoverageClaimLevelClaimExtractorMetric.metric_name,
    )

  async def test_metrics_that_take_claims_from_different_sources_do_not_share_an_extraction(self) -> None:
    judge = _Judge()
    extractor = AsyncMock()
    extractor.extract.return_value = ClaimExtractionResult(
      claims=[ExtractedClaim(subtype='Factoid', content=claim, evidences=[]) for claim in CLAIMS], model='m'
    )

    with _sample():
      await asyncio.gather(
        GroundednessClaimLevelJudgeMetric(judge_client=judge).compute(_target(), {}),
        GroundednessClaimLevelClaimExtractorMetric(judge_client=judge, claim_extractor_client=extractor).compute(
          _target(), {}
        ),
      )

    extractor.extract.assert_awaited_once()
    self.assertEqual((len(judge.of(AnswerClaims)), len(judge.of(ClaimGroundingJudgment))), (1, 4))


if __name__ == '__main__':
  unittest.main()
