"""Claim citation coverage and groundedness: metrics that judge the factual claims of an agent's answer.

A family's claim-level metric scores the share of the answer's claims that pass the family's test, and its
question-level metric scores 1.0 when all of them pass and 0.0 otherwise. The computations of a sample share two steps:

- The extraction: the assessments that take claims from the same source share one extraction (see ``answer_claims``),
  so both families judge the same claims.
- The assessment: each family judges the claims once for both of its levels, so the two scores agree.

The usage of each step is counted once. The assessment that first receives the extraction includes the extraction's
usage in its own; the others name, in ``claim_extraction_usage_reported_by``, the computation that runs it. The
computation that first receives an assessment reports the assessment's usage; the others name it in
``usage_reported_by``.
"""

import copy
from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal

from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeResponse, judge_metadata
from syllo_eval.evaluation.judge.failures import mismatch_kind
from syllo_eval.evaluation.metric_support.sample_sharing import share_in_sample
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, SpanEvaluationMetric
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_claims import (
  NO_CLAIMS_REASON,
  AnswerClaim,
  ClaimSource,
)
from syllo_eval.model import GroundTruth, MetricComputationStatus, Span


@dataclass(frozen=True, slots=True)
class ClaimAssessment:
  """A family's judgment of an answer's claims, which its claim-level and question-level metrics score.

  ``passed`` holds the verdict on each claim. ``ended`` is a skipped or failed result that ends every computation that
  scores the assessment. ``usage`` is the accounting of the calls made, which only the computation that first receives
  the assessment reports. ``metadata`` and ``raw_output`` go to every computation, and ``note`` ends the reasoning of
  both levels.
  """

  passed: tuple[bool, ...] = ()
  ended: MetricComputationResult | None = None
  metadata: dict[str, Any] = field(default_factory=dict)
  usage: dict[str, Any] = field(default_factory=dict)
  raw_output: dict[str, Any] | None = None
  note: str = ''


@dataclass(frozen=True, slots=True)
class ReceivedClaims:
  """The claims that an assessment judges, with the extraction's accounting when the assessment reports it.

  Pass ``judge_responses`` as prior responses to the assessment's judge calls, so that a failure counts them too.
  """

  claims: tuple[AnswerClaim, ...]
  counts: dict[str, int]
  raw_output: dict[str, Any]
  judge_responses: tuple[LlmJudgeResponse, ...] = ()
  usage: dict[str, Any] = field(default_factory=dict)

  def usage_with(self, responses: Sequence[LlmJudgeResponse]) -> dict[str, Any]:
    """The accounting of ``responses``, the assessment's calls, and of the extraction when the assessment reports it."""
    return {**judge_metadata([*self.judge_responses, *responses]), **self.usage}


class ClaimAssessor(ABC):
  """Judges the claims of an answer for one family, once for both of its levels.

  Instances are shared by concurrent computations and keep no state between calls.
  """

  prompt_version: ClassVar[str]
  max_output_tokens: ClassVar[int] = 8_000

  def __init__(self, *, judge_client: LlmJudgeClient, claim_source: ClaimSource, rubric_addition: str | None = None):
    self._judge_client = judge_client
    self._claim_source = claim_source
    self._rubric_addition = rubric_addition

  def sharing_key(self, span: Span) -> Hashable:
    """Computations share an assessment when their keys are equal: same class, settings, clients and claims."""
    return (
      type(self),
      self.prompt_version,
      self.max_output_tokens,
      self._rubric_addition,
      id(self._judge_client),
      self._claim_source.sharing_key(span),
    )

  @abstractmethod
  def input_skip_reason(self, span: Span) -> str | None:
    """Why the trace does not show what the family judges the claims against, or None when it does."""

  @abstractmethod
  def build_system_prompt(self) -> str:
    """The system prompt of the judge calls that rubric additions apply to."""

  @abstractmethod
  def metadata(self, span: Span, counts: dict[str, int]) -> dict[str, Any]:
    """The family's metadata for an assessment that ends without judgments, with ``counts``."""

  @abstractmethod
  async def judge(self, span: Span, claims: ReceivedClaims) -> ClaimAssessment:
    """Judge each of the claims, which are at least one."""

  async def assess(self, span: Span, creator: str) -> ClaimAssessment:
    """Judge the claims of the answer, which the shared extraction provides.

    ``creator`` names the computation that runs this assessment, and receives the extraction for it.
    """
    answer = span.semantics.answer
    if answer is None or not answer.text.strip():
      return self.skipped(span, {'claims': 0})
    source = self._claim_source
    extraction, reporter = await share_in_sample(
      source.sharing_key(span), lambda: source.extract(span), receiver=creator
    )
    reports = reporter == creator
    if extraction.failure is not None:
      failure, judge_usage = split_judge_usage(extraction.failure)
      usage = {**judge_usage, **extraction.usage}
      assessment = ClaimAssessment(
        ended=failure, metadata=self.metadata(span, {}), usage=usage if reports else {}, raw_output=failure.raw_output
      )
    else:
      usage = {**judge_metadata(extraction.judge_responses), **extraction.usage}
      claims = ReceivedClaims(
        claims=extraction.claims,
        counts={'claims': len(extraction.claims), **extraction.counts},
        raw_output={'claim_extraction': extraction.raw_output},
        judge_responses=extraction.judge_responses if reports else (),
        usage=extraction.usage if reports else {},
      )
      if claims.claims:
        assessment = await self.judge(span, claims)
      else:
        assessment = self.skipped(span, claims.counts, usage=claims.usage_with(()), raw_output=claims.raw_output)
    if reports or not usage:
      return assessment
    return replace(assessment, metadata={**assessment.metadata, 'claim_extraction_usage_reported_by': reporter})

  def skipped(
    self,
    span: Span,
    counts: dict[str, int],
    *,
    usage: dict[str, Any] | None = None,
    raw_output: dict[str, Any] | None = None,
  ) -> ClaimAssessment:
    """End with no claims to judge."""
    return ClaimAssessment(
      ended=MetricComputationResult(score=None, status=MetricComputationStatus.SKIPPED, error_message=NO_CLAIMS_REASON),
      metadata=self.metadata(span, counts),
      usage=usage or {},
      raw_output=raw_output,
    )

  def ended(
    self,
    span: Span,
    failure: MetricComputationResult,
    claims: ReceivedClaims,
    *,
    counts: dict[str, int],
    raw_output: dict[str, Any],
    **metadata: Any,
  ) -> ClaimAssessment:
    """End with a FAILED result whose judge accounting counts the extraction's calls that the assessment reports."""
    failed, judge_usage = split_judge_usage(failure)
    return ClaimAssessment(
      ended=failed,
      metadata={**self.metadata(span, counts), **metadata},
      usage={**judge_usage, **claims.usage},
      raw_output=failed.raw_output or raw_output,
    )

  def mismatch(
    self, error: str, response: LlmJudgeResponse, all_responses: Sequence[LlmJudgeResponse], **details: Any
  ) -> MetricComputationResult:
    """A FAILED result for a response whose judgments do not match what it judged."""
    return MetricComputationResult(
      score=None,
      status=MetricComputationStatus.FAILED,
      error_message=error,
      metadata={
        'failure': mismatch_kind(response, self.max_output_tokens).value,
        **details,
        **judge_metadata(all_responses),
      },
    )


class AnswerClaimMetric(SpanEvaluationMetric):
  """Scores a family's assessment of the answer's claims; ``level`` picks the claim or question level."""

  level: ClassVar[Literal['claim', 'question']]
  # What passing and failing the family's test say about claims, as in '2 of 3 claims {passed_phrase}.'
  passed_phrase: ClassVar[str]
  failed_phrase: ClassVar[str]
  requires_judge_client = True
  _assessor: ClaimAssessor

  @property
  def target_span_types(self) -> tuple[str, ...]:
    return ('agent_root',)

  def input_skip_reason(self, span: Span) -> str | None:
    if span.semantics.answer is None:
      return 'Trace does not provide an answer.'
    return self._assessor.input_skip_reason(span)

  def build_system_prompt(self) -> str:
    return self._assessor.build_system_prompt()

  async def compute(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    del ground_truths
    # Also support direct compute() calls that bypass the planner.
    if reason := self.input_skip_reason(span):
      return MetricComputationResult(score=None, status=MetricComputationStatus.SKIPPED, error_message=reason)
    assessor = self._assessor
    assessment, first_receiver = await share_in_sample(
      assessor.sharing_key(span), lambda: assessor.assess(span, self.name), receiver=self.name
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
      reasoning=reasoning + assessment.note,
      metadata=copy.deepcopy({**assessment.metadata, **level_metadata, **usage}),
      raw_output=copy.deepcopy(assessment.raw_output),
    )

  def _score(self, assessment: ClaimAssessment) -> tuple[float, str, dict[str, Any]]:
    claims = len(assessment.passed)
    passed = sum(assessment.passed)
    if self.level == 'claim':
      # The report pools these counts over the run: the passing claims of all answers over all their claims.
      ratio = {'score_ratio': {'numerator': passed, 'denominator': claims}}
      return passed / claims, f'{passed} of {claims} claims {self.passed_phrase}.', ratio
    if passed == claims:
      return 1.0, f'All {claims} claims {self.passed_phrase}.', {}
    return 0.0, f'{claims - passed} of {claims} claims {self.failed_phrase}.', {}


def split_judge_usage(result: MetricComputationResult) -> tuple[MetricComputationResult, dict[str, Any]]:
  """The result without its judge accounting, and that accounting."""
  metadata = result.metadata or {}
  usage = {key: value for key, value in metadata.items() if key.startswith('judge_')}
  rest = {key: value for key, value in metadata.items() if not key.startswith('judge_')}
  return result.model_copy(update={'metadata': rest or None}), usage
