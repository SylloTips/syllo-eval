from collections.abc import Collection, Sequence
from typing import Any

from syllo_eval.infrastructure import DatabaseManager

from analysis.retest import DECISIONS, agreement, run_values
from analysis.runs import JUDGE, finished_runs, gold_documents, judge_runs, rounded
from config import Configuration

ARMS = ('main', 'sc', 'deepeval', 'agentevals', 'openevals', 'promptfoo', 'strands')


async def judge_agreement(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str]
) -> list[dict[str, Any]]:
  if JUDGE.get() is None:
    raise ValueError('judge-agreement compares a second judge with the campaign judge: pass --judge')
  finished, gold = await finished_runs(db_manager), await gold_documents(db_manager)
  judged = [
    run
    for run in judge_runs(finished, configurations, arms)
    if run.repetition == 1 and (run.configuration.benchmark == 'tau2' or run.reported)
  ]
  ran = {(run.arm, run.configuration.id) for run in judged}
  campaign = [
    run
    for run in judge_runs(finished, configurations, arms, campaign=True)
    if run.repetition == 1 and (run.arm, run.configuration.id) in ran
  ]
  values: dict[tuple[bool, str, str, str], dict[Any, Any]] = {}
  for second, runs in ((False, campaign), (True, judged)):
    for run in runs:
      for (benchmark, measure), found in (await run_values(db_manager, run, gold)).items():
        values.setdefault((second, run.arm, benchmark, measure), {}).update(found)
  rows = []
  for (second, arm, benchmark, measure), found in values.items():
    value, n = agreement(measure, values.get((False, arm, benchmark, measure), {}), found)
    if second and n:
      statistic = 'κ' if measure in DECISIONS else 'ρ'
      rows.append(
        {'arm': arm, 'benchmark': benchmark, 'measure': measure, 'statistic': statistic, 'items': n, 'agreement': value}
      )
  return sorted(rows, key=lambda row: (ARMS.index(row['arm']), row['benchmark'], row['measure']))


def table(rows: Sequence[dict[str, Any]]) -> list[str]:
  lines = ['| Arm | Benchmark | Measure | Statistic | Items | Agreement |', '|---|---|---|---|--:|--:|']
  lines.extend(
    f'| {row["arm"]} | {row["benchmark"]} | {row["measure"]} | {row["statistic"]} | {row["items"]} | '
    f'{rounded(row["agreement"])} |'
    for row in rows
  )
  return lines
