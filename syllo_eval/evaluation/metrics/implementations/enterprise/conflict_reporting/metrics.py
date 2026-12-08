"""Conflict reporting: how reliably an agent reports conflicts in its sources, whether or not it then chooses one.

Conflict reporting precision (CRP) is the share of the answers that report a conflict whose report is correct, and
conflict reporting recall (CRR) is the share of the samples that expect a reported conflict where the answer reports
one. Both read the expected action that labels each sample (see ``expected_actions``). CRP can also be estimated
without labels: ``ConflictReportingPrecisionContextJudgeMetric`` checks each reported conflict against the context the
agent retrieved.
"""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel

from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeRequest
from syllo_eval.evaluation.judge.batch import judge_batch
from syllo_eval.evaluation.judge.failures import mismatch_kind
from syllo_eval.evaluation.metric_support.agent_outputs import display_text, extract_final_answer
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.enterprise.groundedness.context import (
  render_context,
  retrieved_context,
  retrieved_context_skip_reason,
)
from syllo_eval.evaluation.metrics.implementations.enterprise.expected_actions import (
  ExpectedActionMetric,
  ExpectedActionPrecisionMetric,
  ExpectedActionRecallMetric,
)
from syllo_eval.evaluation.metrics.prompts import render_prompt
from syllo_eval.model import ExpectedAction, GroundTruth, MetricComputationStatus, Span
from syllo_eval.trace_semantics import RetrievalItem


class ConflictVerification(BaseModel):
  """The items of the retrieved context that state the conflict the answer reports."""

  reasoning: str
  conflicting_items: list[int]


class ConflictReportingPrecisionJudgeMetric(ExpectedActionPrecisionMetric):
  """CRP: of the answers that report a conflict, the share whose sample expects a reported conflict."""

  action = ExpectedAction.CONFLICT
  metric_name = 'conflict_reporting_precision_judge'
  metric_description = (
    'Uses an LLM judge to find the answers that report a conflict, and scores whether their sample expects one.'
  )


class ConflictReportingRecallJudgeMetric(ExpectedActionRecallMetric):
  """CRR: of the samples that expect a reported conflict, the share whose answer reports one."""

  action = ExpectedAction.CONFLICT
  metric_name = 'conflict_reporting_recall_judge'
  metric_description = 'Uses an LLM judge to score whether the answer reports a conflict when its sample expects one.'


class ConflictReportingPrecisionContextJudgeMetric(ExpectedActionMetric):
  """CRP without labels: of the answers that report a conflict, the share whose conflict the retrieved context holds.

  The context is every item of every available result set, as for groundedness. Rubric additions apply to both calls:
  the shared detection and this metric's check of the context.
  """

  action = ExpectedAction.CONFLICT
  metric_name = 'conflict_reporting_precision_context_judge'
  metric_description = (
    'Uses an LLM judge to find the answers that report a conflict, and scores whether the retrieved context holds it.'
  )
  max_output_tokens: ClassVar[int] = 8_000

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    super().__init__(judge_client=judge_client, rubric_addition=rubric_addition)
    self._judge_client = judge_client
    self._rubric_addition = rubric_addition

  def input_skip_reason(self, span: Span) -> str | None:
    return super().input_skip_reason(span) or retrieved_context_skip_reason(span)

  async def score(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    del ground_truths
    received = await self.detect(span)
    if (failure := received.detection.failure) is not None:
      return received.failed(failure)
    if not self.takes(received):
      return self.not_taken(received, {})
    context = retrieved_context(span)
    metadata: dict[str, Any] = {'counts': {'context_items': len(context)}}
    if not context:
      # The agent retrieved nothing, so the context holds no conflict, and the judge is not needed.
      reasoning = 'The answer reports a conflict, but the retrieved context is empty.'
      return self.result(received, score=0.0, reasoning=reasoning, metadata=metadata)

    responses, failure = await judge_batch(
      [
        self._judge_client.judge(
          LlmJudgeRequest(
            system_prompt=self.build_verification_system_prompt(),
            user_prompt=self.build_verification_user_prompt(span, context),
            response_model=ConflictVerification,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
          )
        )
      ],
      prior_responses=received.prior_responses,
      max_output_tokens=self.max_output_tokens,
    )
    if failure is not None:
      # The failure's usage already counts the detection's calls that this computation reports.
      return failure.model_copy(
        update={'metadata': {'reports_conflict': True, **metadata, **(failure.metadata or {}), **received.pointer()}}
      )
    response = responses[0]
    judgment = response.output
    raw_output = {'conflict_verification': judgment.model_dump()}
    if any(not 1 <= number <= len(context) for number in judgment.conflicting_items):
      return self.result(
        received,
        score=None,
        status=MetricComputationStatus.FAILED,
        error_message='Judge named an item number that is not in the retrieved context.',
        reasoning=None,
        metadata={**metadata, 'failure': mismatch_kind(response, self.max_output_tokens).value},
        responses=responses,
        raw_output=raw_output,
      )
    items = sorted(set(judgment.conflicting_items))
    metadata['conflicting_retrieved_ids'] = list(dict.fromkeys(context[number - 1].id for number in items))
    if items:
      outcome = 'The retrieved context holds the conflict that the answer reports.'
    else:
      outcome = 'The retrieved context does not hold the conflict that the answer reports.'
    return self.result(
      received,
      score=1.0 if items else 0.0,
      reasoning=f'{outcome} {judgment.reasoning}',
      metadata=metadata,
      responses=responses,
      raw_output=raw_output,
    )

  def build_verification_system_prompt(self) -> str:
    return render_prompt(f'conflict_reporting/{self.prompt_version}/system.md', rubric_addition=self._rubric_addition)

  def build_verification_user_prompt(self, span: Span, context: Sequence[RetrievalItem]) -> str:
    return render_prompt(
      f'conflict_reporting/{self.prompt_version}/user.md',
      question=display_text(span.semantics.request),
      answer=extract_final_answer(span),
      context=render_context(context),
    )
