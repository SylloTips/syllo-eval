"""The expected-action confusion matrix: the action that each sample expects against the one that its answer takes.

Each sample is labelled with the action that the agent is expected to take (see ``ExpectedAction``). The shared
detection reads the actions that the answer takes (see ``answer_actions``), and the matrix counts the one it observes
(see ``ObservedAction``): the answer takes one of the three actions, reporting a conflict, reporting a gap or
abstaining, when it takes only that one. Otherwise it answers when it gives what the question asks for, at least in
part, and its action is OTHER when it does not, such as an answer that only asks the user for details. An answer that
takes several of the three actions, or is empty, takes no single action and is OTHER too. The evaluation report builds
the matrix from the results of action accuracy, which record both actions, and two metrics summarize it:

- Action accuracy: the share of answers whose observed action is the expected one, the matrix's diagonal over its total.
- Answer coverage: of the samples that expect an answer, the share whose answer answers, instead of reporting a
  conflict or a gap or abstaining: the recall of ANSWER.

As for conflict reporting, gap reporting and abstention, a computation scores one answer 1.0 or 0.0, and skips an answer
outside the metric's denominator, so the mean score of a run is the metric. When no answer takes several actions, the
precision and recall that the matrix gives for those three actions are the ones that their families score.
"""

from collections.abc import Mapping
from typing import Any

from syllo_eval.evaluation.metric_support.agent_outputs import non_empty_text
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.enterprise.answer_actions import ACTION_FIELDS, ActionDetection
from syllo_eval.evaluation.metrics.implementations.enterprise.expected_actions import (
  EXPECTS,
  TAKES,
  ExpectedActionMetric,
  ReceivedDetection,
  expected_action,
)
from syllo_eval.model import ExpectedAction, GroundTruth, GroundTruthKey, MetricComputationStatus, ObservedAction, Span

# What an answer that takes a single action does, as in 'The answer answers the question.'
_DOES = {
  ObservedAction.ANSWER: 'answers the question',
  **{ObservedAction(action.value): phrase for action, phrase in TAKES.items()},
}
# What an answer that takes none of the four actions does.
_DOES_NONE = 'does not answer the question, report a conflict or a knowledge gap, or abstain'


def _outcome(detection: ActionDetection, expected: ExpectedAction) -> str:
  """What the answer does, against what its sample expects."""
  observed = detection.observed_action
  if observed.value == expected.value:
    return f'The answer {_DOES[observed]}, as the sample expects.'
  if detection.empty_answer:
    return f'The answer is empty, but the sample expects {EXPECTS[expected]}.'
  if observed is not ObservedAction.OTHER:
    return f'The answer {_DOES[observed]}, but the sample expects {EXPECTS[expected]}.'
  if not detection.actions:
    return f'The answer {_DOES_NONE}, but the sample expects {EXPECTS[expected]}.'
  # Several actions are OTHER, even when the expected action is one of them.
  taken = [TAKES[action] for action in ACTION_FIELDS if action in detection.actions]
  does = f'{", ".join(taken[:-1])} and {taken[-1]}'
  return f'The answer {does}, so it takes no single action, but the sample expects {EXPECTS[expected]}.'


class ExpectedActionMatrixMetric(ExpectedActionMetric):
  """Scores the one action that the answer takes against the action that its sample expects.

  A result records both in ``metadata``, as ``expected_action`` and ``observed_action``, whether the answer takes each
  of the three actions that the detection reads, and whether it answers the question, as ``answers_question``.
  """

  @property
  def ground_truth_keys(self) -> tuple[str, ...]:
    return (GroundTruthKey.EXPECTED_ACTION.value,)

  def input_skip_reason(self, span: Span) -> str | None:
    answer = span.semantics.answer
    if answer is not None and answer.text.strip() and non_empty_text(span.semantics.request) is None:
      return 'Trace does not provide a question.'
    return super().input_skip_reason(span)

  def action_metadata(self, received: ReceivedDetection) -> dict[str, Any]:
    detection = received.shared
    return {
      'observed_action': detection.observed_action.value,
      **{field: action in detection.actions for action, field in ACTION_FIELDS.items()},
      'answers_question': detection.answers_question,
    }

  async def score_action(self, span: Span, expected: ExpectedAction) -> MetricComputationResult:
    """Score 1.0 when the answer's observed action is the expected one, and 0.0 when it is another action or OTHER."""
    received = await self.detect(span)
    detection = received.shared
    if (failure := detection.failure) is not None:
      return received.failed(failure)
    outcome = _outcome(detection, expected)
    return self.result(
      received,
      score=1.0 if detection.observed_action.value == expected.value else 0.0,
      # The detection of an empty answer only says that it is empty, which the outcome already does.
      reasoning=outcome if detection.empty_answer else f'{outcome} {detection.reasoning}',
      metadata={'expected_action': expected.value},
    )


class ActionAccuracyJudgeMetric(ExpectedActionMatrixMetric):
  """Action accuracy: the share of answers that take the action that their sample expects."""

  metric_name = 'action_accuracy_judge'
  metric_description = (
    'Uses an LLM judge to find the one action that the answer takes: answering, reporting a conflict, reporting a '
    'knowledge gap, abstaining, or other when none of them describes it. Scores whether it is the action that the '
    'sample expects.'
  )

  async def score(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    return await self.score_action(span, expected_action(ground_truths))


class AnswerCoverageJudgeMetric(ExpectedActionMatrixMetric):
  """Answer coverage: of the samples that expect an answer, the share whose answer answers, the recall of ANSWER."""

  metric_name = 'answer_coverage_judge'
  metric_description = (
    'Uses an LLM judge to score whether the answer answers the question, without reporting a conflict or a knowledge '
    'gap and without abstaining, when its sample expects an answer.'
  )

  async def score(self, span: Span, ground_truths: Mapping[str, GroundTruth]) -> MetricComputationResult:
    expected = expected_action(ground_truths)
    if expected is not ExpectedAction.ANSWER:
      # The sample is outside the coverage's denominator, so the judge is not needed.
      return MetricComputationResult(
        score=None,
        status=MetricComputationStatus.SKIPPED,
        error_message=f'The expected action is {expected.value}, not {ExpectedAction.ANSWER.value}.',
        metadata={'expected_action': expected.value},
      )
    return await self.score_action(span, expected)
