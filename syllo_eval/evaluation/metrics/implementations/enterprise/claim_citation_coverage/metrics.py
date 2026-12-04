"""Claim citation coverage: whether an answer backs each of its claims with a citation to a source that supports it.

The claim-level metric (CCCC) scores the share of an answer's claims that cite a supporting source; the question-level
metric (QCCC) scores 1.0 when all of them do and 0.0 otherwise. A citation counts only when its source supports the
claim: citing a source is not enough. Claims come from the LLM judge or, in the ``_claim_extractor`` variants, from the
Orbitals ClaimExtractor. Both levels of a variant score one shared assessment per answer (see ``claim_assessment``).
"""

from typing import ClassVar

from syllo_eval.evaluation.claim_extractor import ClaimExtractorClient
from syllo_eval.evaluation.judge import LlmJudgeClient
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_claims import (
  ClaimExtractorClaimSource,
  JudgeClaimSource,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_assessment import AnswerClaimMetric
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_citation_coverage.assessment import (
  ClaimCitationAssessor,
)


class BaseClaimCitationCoverageMetric(AnswerClaimMetric):
  """Scores how well the answer backs its claims with citations; ``level`` picks the claim or question level."""

  prompt_version: ClassVar[str] = ClaimCitationAssessor.prompt_version
  passed_phrase = 'cite a source that supports them'
  failed_phrase = 'cite no source that supports them'

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    self._assessor = ClaimCitationAssessor(
      judge_client=judge_client,
      claim_source=JudgeClaimSource(judge_client=judge_client),
      rubric_addition=rubric_addition,
    )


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
    self._assessor = ClaimCitationAssessor(
      judge_client=judge_client,
      claim_source=ClaimExtractorClaimSource(claim_extractor_client=claim_extractor_client),
      rubric_addition=rubric_addition,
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
