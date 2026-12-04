"""Claim citation coverage: whether an answer backs each of its claims with a citation to a source that supports it.

The claim-level metric (CCCC) scores the share of an answer's claims that cite a supporting source; the question-level
metric (QCCC) scores 1.0 when all of them do and 0.0 otherwise. A citation counts only when its source supports the
claim: citing a source is not enough. Claims come from the LLM judge or, in the ``_claim_extractor`` variants, from the
Orbitals ClaimExtractor. Both levels of a variant score one shared assessment per answer (see ``assessment``).
"""

import copy
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from syllo_eval.evaluation.claim_extractor import ClaimExtractorClient
from syllo_eval.evaluation.judge import LlmJudgeClient
from syllo_eval.evaluation.metric_support.sample_sharing import share_in_sample
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, SpanEvaluationMetric
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_citation_coverage.assessment import (
  ClaimCitationAssessment,
  ClaimCitationAssessor,
  ClaimExtractorCitationAssessor,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_citation_coverage.cited_sources import (
  cited_sources_skip_reason,
)
from syllo_eval.model import GroundTruth, MetricComputationStatus, Span


class BaseClaimCitationCoverageMetric(SpanEvaluationMetric):
  """Scores how well the answer backs its claims with citations; ``level`` picks the claim or question level."""

  level: ClassVar[Literal['claim', 'question']]
  prompt_version: ClassVar[str] = ClaimCitationAssessor.prompt_version
  requires_judge_client = True

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    self._assessor = ClaimCitationAssessor(judge_client=judge_client, rubric_addition=rubric_addition)

  @property
  def target_span_types(self) -> tuple[str, ...]:
    return ('agent_root',)

  def input_skip_reason(self, span: Span) -> str | None:
    if span.semantics.answer is None:
      return 'Trace does not provide an answer.'
    return cited_sources_skip_reason(span)

  def build_system_prompt(self) -> str:
    return self._assessor.build_system_prompt()

  async def compute(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    del ground_truths
    # Also support direct compute() calls that bypass the planner.
    if reason := self.input_skip_reason(span):
      return MetricComputationResult(score=None, status=MetricComputationStatus.SKIPPED, error_message=reason)
    assessment, first_receiver = await share_in_sample(
      self._assessor.sharing_key(span), lambda: self._assessor.assess(span), receiver=self.name
    )
    if first_receiver == self.name:
      usage = assessment.usage
    else:
      usage = {'usage_reported_by': first_receiver} if assessment.usage else {}
    # Other computations score the same assessment: each result gets its own copy of the shared values.
    if assessment.ended is not None:
      ended = assessment.ended
      metadata = {**assessment.metadata, **(ended.metadata or {}), **usage}
      raw_output = ended.raw_output or assessment.raw_output
      return ended.model_copy(update={'metadata': copy.deepcopy(metadata), 'raw_output': copy.deepcopy(raw_output)})
    score, reasoning, level_metadata = self._score(assessment)
    return MetricComputationResult(
      score=score,
      reasoning=reasoning,
      metadata=copy.deepcopy({**assessment.metadata, **level_metadata, **usage}),
      raw_output=copy.deepcopy(assessment.raw_output),
    )

  def _score(self, assessment: ClaimCitationAssessment) -> tuple[float, str, dict[str, Any]]:
    claims = len(assessment.claims)
    supported = assessment.supported_count
    if self.level == 'claim':
      score = supported / claims
      reasoning = f'{supported} of {claims} claims cite a source that supports them.'
      # The report pools these counts over the run: supported claims of all answers over all their claims.
      metadata: dict[str, Any] = {'score_ratio': {'numerator': supported, 'denominator': claims}}
    else:
      score = 1.0 if supported == claims else 0.0
      if supported == claims:
        reasoning = f'All {claims} claims cite a source that supports them.'
      else:
        reasoning = f'{claims - supported} of {claims} claims cite no source that supports them.'
      metadata = {}
    citations = len(assessment.sources)
    if not citations:
      reasoning += ' The answer cites no source.'
    elif not_found := assessment.not_found_count:
      reasoning += f' {not_found} of {citations} citations match no retrieved item.'
    return score, reasoning, metadata


class BaseClaimCitationCoverageClaimExtractorMetric(BaseClaimCitationCoverageMetric):
  """Claim citation coverage over the verifiable claims that the Orbitals ClaimExtractor finds in the answer."""

  requires_claim_extractor_client = True

  def __init__(
    self,
    *,
    judge_client: LlmJudgeClient,
    claim_extractor_client: ClaimExtractorClient,
    rubric_addition: str | None = None,
  ):
    self._assessor = ClaimExtractorCitationAssessor(
      judge_client=judge_client, claim_extractor_client=claim_extractor_client, rubric_addition=rubric_addition
    )


class ClaimCitationCoverageClaimLevelJudgeMetric(BaseClaimCitationCoverageMetric):
  """CCCC: the share of the answer's claims that cite a source supporting them."""

  level = 'claim'
  metric_name = 'claim_citation_coverage_claim_level_judge'
  metric_description = 'Uses an LLM judge to compute the share of the answer claims that cite a source supporting them.'


class ClaimCitationCoverageQuestionLevelJudgeMetric(BaseClaimCitationCoverageMetric):
  """QCCC: 1.0 when every claim of the answer cites a source supporting it, 0.0 otherwise."""

  level = 'question'
  metric_name = 'claim_citation_coverage_question_level_judge'
  metric_description = 'Uses an LLM judge to score whether every answer claim cites a source supporting it.'


class ClaimCitationCoverageClaimLevelClaimExtractorMetric(BaseClaimCitationCoverageClaimExtractorMetric):
  """CCCC over the claims that the Orbitals ClaimExtractor finds."""

  level = 'claim'
  metric_name = 'claim_citation_coverage_claim_level_claim_extractor'
  metric_description = (
    'Uses Orbitals ClaimExtractor and an LLM judge to compute the share of the answer claims that cite a source '
    'supporting them.'
  )


class ClaimCitationCoverageQuestionLevelClaimExtractorMetric(BaseClaimCitationCoverageClaimExtractorMetric):
  """QCCC over the claims that the Orbitals ClaimExtractor finds."""

  level = 'question'
  metric_name = 'claim_citation_coverage_question_level_claim_extractor'
  metric_description = (
    'Uses Orbitals ClaimExtractor and an LLM judge to score whether every answer claim cites a source supporting it.'
  )
