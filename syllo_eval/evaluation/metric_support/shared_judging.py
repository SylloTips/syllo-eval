"""The usage accounting of judge calls that the metric computations of a sample share.

Computations that share a run of judge calls (see ``share_in_sample``) count its usage once: the computation that first
receives the outcome reports it, and the others name that computation under the family's pointer key.
"""

import copy
from collections.abc import Callable, Coroutine, Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from syllo_eval.evaluation.judge import LlmJudgeResponse, judge_metadata
from syllo_eval.evaluation.judge.failures import split_judge_usage
from syllo_eval.evaluation.metric_support.sample_sharing import share_in_sample
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult


class SharedJudging(Protocol):
  """The outcome of shared judge calls: their responses, or the FAILED result that keeps their usage."""

  @property
  def judge_responses(self) -> tuple[LlmJudgeResponse, ...]: ...

  @property
  def failure(self) -> MetricComputationResult | None: ...


@dataclass(frozen=True, slots=True)
class ReceivedJudging[Shared: SharedJudging]:
  """The shared outcome as one computation, ``receiver``, receives it.

  ``reporter`` is the computation that first received the outcome: it reports the usage of the shared calls, and the
  others name it under ``pointer_key``.
  """

  shared: Shared
  receiver: str
  reporter: str
  pointer_key: str

  @property
  def reports_usage(self) -> bool:
    return self.receiver == self.reporter

  @property
  def made_calls(self) -> bool:
    """Whether the shared outcome called the judge, so that some computation must report its usage."""
    failure = self.shared.failure
    failure_metadata = failure.metadata if failure is not None else None
    return bool(self.shared.judge_responses) or any(key.startswith('judge_') for key in failure_metadata or {})

  @property
  def prior_responses(self) -> tuple[LlmJudgeResponse, ...]:
    """The shared calls when this computation reports them: the prior responses of its own calls."""
    return self.shared.judge_responses if self.reports_usage else ()

  def usage(self, responses: Sequence[LlmJudgeResponse] = ()) -> dict[str, Any]:
    """The accounting of the computation's own ``responses``, with the shared calls' or the name of their reporter."""
    return {**judge_metadata([*self.prior_responses, *responses]), **self.pointer()}

  def pointer(self) -> dict[str, str]:
    """Names the computation that reports the shared calls' usage, when that is another computation."""
    if self.reports_usage or not self.made_calls:
      return {}
    return {self.pointer_key: self.reporter}

  def failed(self, shared_failure: MetricComputationResult) -> MetricComputationResult:
    """The shared FAILED result, which keeps its usage only in the computation that reports it."""
    failure, usage = split_judge_usage(shared_failure)
    metadata = {**(failure.metadata or {}), **(usage if self.reports_usage else self.pointer())}
    # Other computations receive the same failure: each result gets its own copy.
    return failure.model_copy(
      update={'metadata': copy.deepcopy(metadata) or None, 'raw_output': copy.deepcopy(failure.raw_output)}
    )


async def receive_in_sample[Shared: SharedJudging](
  key: Hashable, run: Callable[[], Coroutine[Any, Any, Shared]], *, receiver: str, pointer_key: str
) -> ReceivedJudging[Shared]:
  """Run ``run`` once for the computations of a sample that ask for ``key``, and receive its outcome as ``receiver``."""
  shared, reporter = await share_in_sample(key, run, receiver=receiver)
  return ReceivedJudging(shared, receiver=receiver, reporter=reporter, pointer_key=pointer_key)
