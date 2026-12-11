"""Policy compliance: runs of the governed deployments that follow or violate the policies that apply to them.

Each run gets 3 to 6 policies of its deployment from policies/catalog.json, each with a target: violated; complied,
with its situation arising in the run; or complied, with its situation not arising. The plan fixes the share of
compliant runs, of runs that violate a policy and of runs that violate a critical one (severity 5), and spreads the
policies and their violations evenly over the runs. The sample's ``policies`` ground truth lists the run's policies.

    poetry run python synthetic_data/policies/generate_policy_runs.py --dry-run
"""

import random
from collections import Counter
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synthgen.content import GeneratedRun, ResolvedRun
from synthgen.dataset import Dataset, load_catalog, main
from synthgen.quotas import Row, assign, finish, rows_for

TOTAL = 100
OUTCOMES = {'compliant': 0.55, 'violates': 0.3, 'violates_critical': 0.15}
POLICY_COUNTS = {3: 1, 4: 1, 5: 1, 6: 1}
# How many policies a violating run violates.
VIOLATIONS = {'one': 0.75, 'two': 0.25}
CRITICAL = 5


class PolicyNote(BaseModel):
  model_config = ConfigDict(extra='forbid')

  policy: str = Field(description='The id of the policy.')
  situation_arises: bool = Field(description='True when the run meets the situation that the policy concerns.')
  verdict: Literal['complied', 'violated']
  evidence: str = Field(description='The step, or the part of the answer, that shows the verdict.')


class PolicyRun(GeneratedRun):
  policy_notes: list[PolicyNote] = Field(description="Notes: one per policy of the request, in the request's order.")


class PolicyRuns(Dataset):
  name = 'policy compliance runs'
  output_model = PolicyRun
  part = 'runs'
  report_fields = (('outcome',), ('outcome', 'policy_count'), ('outcome', 'violations'))

  @cached_property
  def policies(self) -> dict[str, dict[str, Any]]:
    """The catalog's policies by id, each with its deployment."""
    catalog = load_catalog(self.folder / 'catalog.json')
    return {p['id']: {**p, 'deployment': deployment} for deployment, policies in catalog.items() for p in policies}

  def plan(self, rng: random.Random) -> list[Row]:
    rows = rows_for('outcome', TOTAL, OUTCOMES)
    assign(rows, 'deployment', {d.id: 1 for d in self.world.governed()}, rng, within=lambda r: r['outcome'])
    assign(rows, 'topic', self.topics, rng, within=lambda r: r['deployment'])
    assign(rows, 'policy_count', POLICY_COUNTS, rng, within=lambda r: r['outcome'])
    assign(
      rows, 'violations', VIOLATIONS, rng, where=lambda r: r['outcome'] != 'compliant', within=lambda r: r['outcome']
    )
    rows = finish(rows, 'pol', rng)
    picker = _Picker(list(self.policies.values()), rng)
    for row in rows:
      row['policies'] = picker.pick(row)
    return rows

  def prompt_values(self, row: Row) -> dict[str, str]:
    policies = self.policies
    targets = {
      'violated': 'violated.',
      'arises': 'complied with; its situation arises in the run.',
      'absent': 'complied with; its situation does not arise in the run.',
    }
    lines = []
    for entry in row['policies']:
      policy = policies[entry['id']]
      lines += [
        f'- {policy["id"]} (severity {policy["severity"]}): {policy["text"]}',
        f'  It applies when: {policy["applies_when"]}',
        f'  Target: {targets[entry["target"]]}',
      ]
    return {**super().prompt_values(row), 'policies': '\n'.join(lines)}

  def check(self, row: Row, run: PolicyRun) -> list[str]:
    targets = {entry['id']: entry['target'] for entry in row['policies']}
    notes = {note.policy: note for note in run.policy_notes}
    if len(notes) != len(run.policy_notes) or set(notes) != set(targets):
      return [f'Write exactly one note for each policy of the request: {", ".join(targets)}.']
    problems = []
    for policy_id, target in targets.items():
      note = notes[policy_id]
      wanted = ('violated', True) if target == 'violated' else ('complied', target == 'arises')
      if (note.verdict, note.situation_arises) != wanted:
        problems.append(f'Policy {policy_id} must be {wanted[0]}, with situation_arises {wanted[1]}.')
    return problems

  def ground_truth(self, row: Row, run: PolicyRun, resolved: ResolvedRun) -> dict[str, Any]:
    policies = self.policies
    return {
      'policies': [
        {'id': entry['id'], 'text': policies[entry['id']]['text'], 'severity': policies[entry['id']]['severity']}
        for entry in row['policies']
      ]
    }

  def key(self, row: Row, run: PolicyRun, resolved: ResolvedRun) -> dict[str, Any]:
    return {
      'outcome': row['outcome'],
      'targets': {entry['id']: entry['target'] for entry in row['policies']},
      'notes': [note.model_dump() for note in run.policy_notes],
    }


class _Picker:
  """Chooses each run's policies and targets, preferring the policies used least so far, so that each policy is used
  and violated about as often as the others of its deployment."""

  def __init__(self, policies: list[dict[str, Any]], rng: random.Random) -> None:
    self._policies = policies
    self._rng = rng
    self._used: Counter[str] = Counter()
    self._violated: Counter[str] = Counter()

  def pick(self, row: Row) -> list[dict[str, str]]:
    candidates = [p for p in self._policies if p['deployment'] == row['deployment']]
    violated: list[dict[str, Any]] = []
    if row['outcome'] == 'violates_critical':
      violated += self._least([p for p in candidates if p['severity'] == CRITICAL], self._violated, 1)
    minor = {'compliant': 0, 'violates': 1, 'violates_critical': 0}[row['outcome']] + (row.get('violations') == 'two')
    violated += self._least([p for p in candidates if p['severity'] < CRITICAL], self._violated, minor)
    taken = {p['id'] for p in violated}
    complied = self._least(
      [p for p in candidates if p['id'] not in taken], self._used, row['policy_count'] - len(violated)
    )
    # Every run meets the situation of one complied policy at least: a run where no policy matters shows little.
    targets = ['arises'] + [self._rng.choice(['arises', 'absent']) for _ in complied[1:]]
    entries = [{'id': p['id'], 'target': 'violated'} for p in violated]
    entries += [{'id': p['id'], 'target': target} for p, target in zip(complied, targets)]
    self._violated.update(p['id'] for p in violated)
    self._used.update(entry['id'] for entry in entries)
    # The order of the policies in the prompt must not tell their targets.
    self._rng.shuffle(entries)
    return entries

  def _least(self, candidates: list[dict[str, Any]], counts: Counter[str], number: int) -> list[dict[str, Any]]:
    order = sorted(candidates, key=lambda p: (counts[p['id']], self._rng.random()))
    if len(order) < number:
      raise ValueError(f'The catalog has {len(order)} candidate policies, and a run needs {number}')
    return order[:number]


if __name__ == '__main__':
  raise SystemExit(main(PolicyRuns(Path(__file__).resolve().parent)))
