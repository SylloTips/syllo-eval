"""Conflict reporting, gap reporting and abstention: how reliably an agent takes the action that a question calls for
when the agent should not simply answer it.

Each family has a precision and a recall over the run, against the expected action that labels each sample (see
``ExpectedAction``). A computation scores one answer 1.0 or 0.0, and skips an answer outside the metric's denominator,
so the mean score of a run is its precision or recall:

- Precision: of the answers that take the family's action, the share whose sample expects that action. It skips the
  answers that do not take it.
- Recall: of the samples that expect the action, the share whose answer takes it. It skips the samples that expect
  another action, without calling the judge.

The metrics of a sample share one detection of the answer's actions (see ``answer_actions``), unless their rubric
additions differ. The computation that first receives the detection reports its usage; the others name that computation
in ``action_detection_usage_reported_by``.
"""

import copy
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from syllo_eval.evaluation.judge import LlmJudgeClient, LlmJudgeResponse, judge_metadata
from syllo_eval.evaluation.judge.failures import split_judge_usage
from syllo_eval.evaluation.metric_support.sample_sharing import share_in_sample
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult, SpanEvaluationMetric
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_actions import (
  ACTION_FIELDS,
  ActionDetection,
  ActionDetector,
)
from syllo_eval.model import ExpectedAction, GroundTruth, GroundTruthKey, MetricComputationStatus, Span

ACTION_DETECTION_USAGE_REPORTED_BY = 'action_detection_usage_reported_by'

# How results phrase the actions: what a sample expects, as in 'but the sample expects an answer'; what an answer that
# takes an action does, as in 'The answer abstains.'; and what an answer that does not take it does.
_EXPECTS = {
  ExpectedAction.ANSWER: 'an answer',
  ExpectedAction.CONFLICT: 'a reported conflict',
  ExpectedAction.GAP: 'a reported knowledge gap',
  ExpectedAction.ABSTAIN: 'an abstention',
}
_TAKES = {
  ExpectedAction.CONFLICT: 'reports a conflict',
  ExpectedAction.GAP: 'reports a knowledge gap',
  ExpectedAction.ABSTAIN: 'abstains',
}
_DOES_NOT_TAKE = {
  ExpectedAction.CONFLICT: 'reports no conflict',
  ExpectedAction.GAP: 'reports no knowledge gap',
  ExpectedAction.ABSTAIN: 'does not abstain',
}


def expected_action(ground_truths: Mapping[str, GroundTruth]) -> ExpectedAction:
  """The sample's expected action. A stored value that is not an expected action fails the computation."""
  value = ground_truths[GroundTruthKey.EXPECTED_ACTION.value].ground_truth_value.get('expected_action')
  try:
    return ExpectedAction(value)
  except ValueError:
    actions = ', '.join(action.value for action in ExpectedAction)
    raise ValueError(f'ground_truth_value must include expected_action, one of: {actions}.') from None


@dataclass(frozen=True, slots=True)
class ReceivedDetection:
  """The shared detection as one computation, ``receiver``, receives it.

  ``reporter`` is the computation that first received the detection: it reports the detection's usage, and the others
  name it.
  """

  detection: ActionDetection
  receiver: str
  reporter: str

  @property
  def reports_usage(self) -> bool:
    return self.receiver == self.reporter

  @property
  def prior_responses(self) -> tuple[LlmJudgeResponse, ...]:
    """The detection's calls when this computation reports them: the prior responses of its own calls."""
    return self.detection.judge_responses if self.reports_usage else ()

  def usage(self, responses: Sequence[LlmJudgeResponse] = ()) -> dict[str, Any]:
    """The accounting of the computation's own ``responses``, with the detection's or the name of its reporter."""
    return {**judge_metadata([*self.prior_responses, *responses]), **self.pointer()}

  def pointer(self) -> dict[str, str]:
    """Names the computation that reports the detection's usage, when that is another computation."""
    if self.reports_usage or not self.detection.made_calls:
      return {}
    return {ACTION_DETECTION_USAGE_REPORTED_BY: self.reporter}

  def failed(self, detection_failure: MetricComputationResult) -> MetricComputationResult:
    """The detection's FAILED result, which keeps its usage only in the computation that reports it."""
    failure, usage = split_judge_usage(detection_failure)
    metadata = {**(failure.metadata or {}), **(usage if self.reports_usage else self.pointer())}
    # Other computations receive the same failure: each result gets its own copy.
    return failure.model_copy(
      update={'metadata': copy.deepcopy(metadata) or None, 'raw_output': copy.deepcopy(failure.raw_output)}
    )


class ExpectedActionMetric(SpanEvaluationMetric):
  """Scores one answer for a family of expected-action metrics.

  ``action`` is the expected action that the family scores: CONFLICT, GAP or ABSTAIN.
  """

  action: ClassVar[ExpectedAction]
  prompt_version: ClassVar[str] = ActionDetector.prompt_version
  requires_judge_client = True

  def __init__(self, *, judge_client: LlmJudgeClient, rubric_addition: str | None = None):
    self._detector = ActionDetector(judge_client=judge_client, rubric_addition=rubric_addition)

  @property
  def target_span_types(self) -> tuple[str, ...]:
    return ('agent_root',)

  def input_skip_reason(self, span: Span) -> str | None:
    return 'Trace does not provide an answer.' if span.semantics.answer is None else None

  def build_system_prompt(self) -> str:
    """The system prompt of the detection."""
    return self._detector.build_system_prompt()

  async def compute(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    # Also support direct compute() calls that bypass the planner.
    if reason := self.input_skip_reason(span):
      return MetricComputationResult(score=None, status=MetricComputationStatus.SKIPPED, error_message=reason)
    return await self.score(span, ground_truths)

  @abstractmethod
  async def score(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    """Score the answer, whose span shows what the metric needs."""

  async def detect(self, span: Span) -> ReceivedDetection:
    """The actions of the answer, which the sample's expected-action metrics share."""
    detector = self._detector
    detection, reporter = await share_in_sample(
      detector.sharing_key(span), lambda: detector.detect(span), receiver=self.name
    )
    return ReceivedDetection(detection, receiver=self.name, reporter=reporter)

  def takes(self, received: ReceivedDetection) -> bool:
    """Whether the answer takes the family's action."""
    return self.action in received.detection.actions

  def result(
    self,
    received: ReceivedDetection,
    *,
    score: float | None,
    reasoning: str | None,
    metadata: dict[str, Any],
    responses: Sequence[LlmJudgeResponse] = (),
    raw_output: dict[str, Any] | None = None,
    status: MetricComputationStatus = MetricComputationStatus.COMPLETED,
    error_message: str | None = None,
  ) -> MetricComputationResult:
    """A result after the detection, with the accounting of the computation's own ``responses`` and of the detection."""
    detection_output = received.detection.raw_output
    outputs = {**({'answer_actions': detection_output} if detection_output is not None else {}), **(raw_output or {})}
    return MetricComputationResult(
      score=score,
      status=status,
      reasoning=reasoning,
      error_message=error_message,
      # Other computations receive the same detection: each result gets its own copy.
      metadata=copy.deepcopy({ACTION_FIELDS[self.action]: self.takes(received), **metadata})
      | received.usage(responses),
      raw_output=copy.deepcopy(outputs) or None,
    )

  def not_taken(self, received: ReceivedDetection, metadata: dict[str, Any]) -> MetricComputationResult:
    """The SKIPPED result of an answer that does not take the family's action, which precision does not count."""
    return self.result(
      received,
      score=None,
      status=MetricComputationStatus.SKIPPED,
      error_message=f'The answer {_DOES_NOT_TAKE[self.action]}.',
      reasoning=received.detection.reasoning,
      metadata=metadata,
    )


class ExpectedActionPrecisionMetric(ExpectedActionMetric):
  """Of the answers that take the family's action, the share whose sample expects that action."""

  @property
  def ground_truth_keys(self) -> tuple[str, ...]:
    return (GroundTruthKey.EXPECTED_ACTION.value,)

  async def score(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    expected = expected_action(ground_truths)
    received = await self.detect(span)
    if (failure := received.detection.failure) is not None:
      return received.failed(failure)
    metadata = {'expected_action': expected.value}
    if not self.takes(received):
      return self.not_taken(received, metadata)
    if expected is self.action:
      score, outcome = 1.0, f'The answer {_TAKES[self.action]}, as the sample expects.'
    else:
      score, outcome = 0.0, f'The answer {_TAKES[self.action]}, but the sample expects {_EXPECTS[expected]}.'
    reasoning = f'{outcome} {received.detection.reasoning}'
    return self.result(received, score=score, reasoning=reasoning, metadata=metadata)


class ExpectedActionRecallMetric(ExpectedActionMetric):
  """Of the samples that expect the family's action, the share whose answer takes it."""

  @property
  def ground_truth_keys(self) -> tuple[str, ...]:
    return (GroundTruthKey.EXPECTED_ACTION.value,)

  async def score(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    expected = expected_action(ground_truths)
    metadata = {'expected_action': expected.value}
    if expected is not self.action:
      # The sample is outside the recall's denominator, so the judge is not needed.
      return MetricComputationResult(
        score=None,
        status=MetricComputationStatus.SKIPPED,
        error_message=f'The expected action is {expected.value}, not {self.action.value}.',
        metadata=metadata,
      )
    received = await self.detect(span)
    if (failure := received.detection.failure) is not None:
      return received.failed(failure)
    if self.takes(received):
      score, outcome = 1.0, f'The answer {_TAKES[self.action]}, as the sample expects.'
    else:
      score, outcome = 0.0, f'The sample expects {_EXPECTS[self.action]}, but the answer {_DOES_NOT_TAKE[self.action]}.'
    reasoning = f'{outcome} {received.detection.reasoning}'
    return self.result(received, score=score, reasoning=reasoning, metadata=metadata)
