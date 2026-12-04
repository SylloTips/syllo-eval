"""Groundedness: whether the claims of an answer are supported by the context the agent retrieved.

The claim-level metric (CLG) scores the share of an answer's claims that the retrieved context supports; the
question-level metric (QLG) scores 1.0 when the context supports all of them and 0.0 otherwise. Citations play no part:
the metrics apply to every agent, including those that do not cite by design. Claims come from the LLM judge or, in the
``_claim_extractor`` variants, from the Orbitals ClaimExtractor. Both levels of a variant score one shared assessment
per answer, and they judge the same claims as claim citation coverage (see ``claim_assessment``).
"""

from typing import ClassVar

from syllo_eval.evaluation.claim_extractor import ClaimExtractorClient
from syllo_eval.evaluation.judge import LlmJudgeClient
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_claims import (
  ClaimExtractorClaimSource,
  JudgeClaimSource,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.claim_assessment import AnswerClaimMetric
from syllo_eval.evaluation.metrics.implementations.enterprise.groundedness.assessment import GroundednessAssessor


class BaseGroundednessMetric(AnswerClaimMetric):
  """Scores whether the retrieved context supports the answer's claims; ``level`` picks the claim or question level."""

  prompt_version: ClassVar[str] = GroundednessAssessor.prompt_version
  passed_phrase = 'are grounded in the retrieved context'
  failed_phrase = 'are not grounded in the retrieved context'

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    self._assessor = GroundednessAssessor(
      judge_client=judge_client,
      claim_source=JudgeClaimSource(judge_client=judge_client),
      rubric_addition=rubric_addition,
    )


class BaseGroundednessClaimExtractorMetric(BaseGroundednessMetric):
  """Groundedness of the verifiable claims that the Orbitals ClaimExtractor finds in the answer."""

  requires_claim_extractor_client = True

  def __init__(
    self,
    *,
    judge_client: LlmJudgeClient,
    claim_extractor_client: ClaimExtractorClient,
    rubric_addition: str | None = None,
  ):
    self._assessor = GroundednessAssessor(
      judge_client=judge_client,
      claim_source=ClaimExtractorClaimSource(claim_extractor_client=claim_extractor_client),
      rubric_addition=rubric_addition,
    )


class GroundednessClaimLevelJudgeMetric(BaseGroundednessMetric):
  """CLG: the share of the answer's claims that the retrieved context supports."""

  level = 'claim'
  metric_name = 'groundedness_claim_level_judge'
  metric_description = (
    'Uses an LLM judge to compute the share of the answer claims that the retrieved context supports.'
  )


class GroundednessQuestionLevelJudgeMetric(BaseGroundednessMetric):
  """QLG: 1.0 when the retrieved context supports every claim of the answer, 0.0 otherwise."""

  level = 'question'
  metric_name = 'groundedness_question_level_judge'
  metric_description = 'Uses an LLM judge to score whether the retrieved context supports every answer claim.'


class GroundednessClaimLevelClaimExtractorMetric(BaseGroundednessClaimExtractorMetric):
  """CLG over the claims that the Orbitals ClaimExtractor finds."""

  level = 'claim'
  metric_name = 'groundedness_claim_level_claim_extractor'
  metric_description = (
    'Uses Orbitals ClaimExtractor and an LLM judge to compute the share of the answer claims that the retrieved '
    'context supports.'
  )


class GroundednessQuestionLevelClaimExtractorMetric(BaseGroundednessClaimExtractorMetric):
  """QLG over the claims that the Orbitals ClaimExtractor finds."""

  level = 'question'
  metric_name = 'groundedness_question_level_claim_extractor'
  metric_description = (
    'Uses Orbitals ClaimExtractor and an LLM judge to score whether the retrieved context supports every answer claim.'
  )
