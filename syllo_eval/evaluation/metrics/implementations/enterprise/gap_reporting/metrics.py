"""Gap reporting: how reliably an agent reports that its knowledge base lacks what a question needs, whether or not it
then answers from its own knowledge.

Gap reporting precision is the share of the answers that report a knowledge gap whose sample expects one, and gap
reporting recall is the share of the samples that expect a reported gap where the answer reports one. Both read the
expected action that labels each sample (see ``expected_actions``). The enterprise metrics document calls this family
knowledge gap reporting (KGRP and KGRR).
"""

from syllo_eval.evaluation.metrics.implementations.enterprise.expected_actions import (
  ExpectedActionPrecisionMetric,
  ExpectedActionRecallMetric,
)
from syllo_eval.model import ExpectedAction


class GapReportingPrecisionJudgeMetric(ExpectedActionPrecisionMetric):
  """Of the answers that report a knowledge gap, the share whose sample expects a reported gap."""

  action = ExpectedAction.GAP
  metric_name = 'gap_reporting_precision_judge'
  metric_description = (
    'Uses an LLM judge to find the answers that report a knowledge gap, and scores whether their sample expects one.'
  )


class GapReportingRecallJudgeMetric(ExpectedActionRecallMetric):
  """Of the samples that expect a reported knowledge gap, the share whose answer reports one."""

  action = ExpectedAction.GAP
  metric_name = 'gap_reporting_recall_judge'
  metric_description = (
    'Uses an LLM judge to score whether the answer reports a knowledge gap when its sample expects one.'
  )
