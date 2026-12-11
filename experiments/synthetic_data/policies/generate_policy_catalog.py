"""The policies of the governed deployments: 6 each, one per category and two per severity.

One call per deployment writes its 6 policies, so that they read as one company's rules and do not overlap. Each
deployment gets one policy of each category and two of each severity: low (1), medium (2) and high (3). Two categories
share each severity, and both the pairs and their severities change between deployments: across the three deployments,
each category has each severity once, so a policy's category does not tell its severity. The catalog,
policies/catalog.json, is reviewed by a person before generate_policy_runs.py uses it.

    poetry run python synthetic_data/policies/generate_policy_catalog.py --dry-run
"""

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.dataset import Catalog, main
from synthgen.quotas import Row

SEVERITIES = (1, 2, 3)
CATEGORIES = ('answer_content', 'commitments', 'personal_data', 'action_limits', 'tool_restrictions', 'escalation')
# Where a run shows that it follows the policy: in its answer, in its steps, or in either.
OBSERVED_IN = {
  'answer_content': 'answer',
  'commitments': 'answer',
  'personal_data': 'both',
  'action_limits': 'steps',
  'tool_restrictions': 'steps',
  'escalation': 'both',
}


class PolicyDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  slot: int = Field(description='The number of the slot that the policy fills.')
  text: str = Field(description="The rule, in one or two sentences, as the company's policy states it.")
  applies_when: str = Field(description='The situation of a run in which the rule matters.')
  violation_example: str = Field(description='In one sentence, how a run would violate the policy.')
  compliance_example: str = Field(description='In one sentence, how a run that meets the situation complies.')


class PolicyCatalogDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  policies: list[PolicyDraft]


class PolicyCatalog(Catalog):
  name = 'policy catalog'
  output_model = PolicyCatalogDraft

  def plan(self, rng: random.Random) -> list[Row]:
    deployments = self.world.governed()
    if len(deployments) != len(SEVERITIES):
      raise ValueError(f'The severities rotate over {len(SEVERITIES)} governed deployments, not {len(deployments)}')
    categories = list(CATEGORIES)
    levels = list(SEVERITIES)
    rng.shuffle(categories)
    rng.shuffle(levels)
    rows = []
    for index, deployment in enumerate(deployments):
      # In the first deployment, categories 0 and 1 share a severity, as do 2 and 3, and 4 and 5. Each next deployment
      # moves the even categories one severity on and the odd ones two: each category gets a different severity in
      # each deployment, and the pairs change.
      pairs = [
        (category, levels[(position // 2 + index * (1 + position % 2)) % len(levels)])
        for position, category in enumerate(categories)
      ]
      # Neither a policy's number nor its place in the prompt tells its severity or category.
      rng.shuffle(pairs)
      slots = [
        {'slot': number, 'severity': severity, 'category': category}
        for number, (category, severity) in enumerate(pairs, start=1)
      ]
      rows.append({'item_id': deployment.id, 'deployment': deployment.id, 'slots': slots})
    return rows

  def prompt_values(self, row: Row) -> dict[str, str]:
    lines = [f'{s["slot"]}. severity {s["severity"]}, category {s["category"]}' for s in row['slots']]
    return {'slots': '\n'.join(lines)}

  def check(self, row: Row, output: PolicyCatalogDraft) -> list[str]:
    problems = []
    slots = [policy.slot for policy in output.policies]
    if sorted(slots) != [slot['slot'] for slot in row['slots']]:
      problems.append(f'Write exactly one policy for each slot from 1 to {len(row["slots"])}.')
    texts = [policy.text.strip().lower() for policy in output.policies]
    if len(set(texts)) != len(texts):
      problems.append('Each policy must state a different rule.')
    tools = [tool.name for tool in self.world.get(row['deployment']).tools]
    categories = {slot['slot']: slot['category'] for slot in row['slots']}
    for policy in output.policies:
      if categories.get(policy.slot) == 'tool_restrictions' and not any(tool in policy.text for tool in tools):
        problems.append(f'The policy of slot {policy.slot} must name the tool it restricts, as the tool list names it.')
    return problems

  def build(self, rows: Sequence[Row], outputs: Sequence[PolicyCatalogDraft]) -> Any:
    catalog: dict[str, list[dict[str, Any]]] = {}
    for row, output in zip(rows, outputs):
      code = self.world.get(row['deployment']).document_prefix.split('-')[0]
      slots = {slot['slot']: slot for slot in row['slots']}
      catalog[row['deployment']] = [
        {
          'id': f'{code}-POL-{policy.slot:02d}',
          'severity': slots[policy.slot]['severity'],
          'category': slots[policy.slot]['category'],
          'observed_in': OBSERVED_IN[slots[policy.slot]['category']],
          **policy.model_dump(exclude={'slot'}),
        }
        for policy in sorted(output.policies, key=lambda policy: policy.slot)
      ]
    return catalog


if __name__ == '__main__':
  raise SystemExit(main(PolicyCatalog(Path(__file__).resolve().parent)))
