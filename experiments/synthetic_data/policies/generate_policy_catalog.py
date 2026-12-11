"""The policies of the governed deployments: 10 each, with planned severities and categories.

One call per deployment writes its 10 policies, so that they read as one company's rules and do not overlap. The
catalog, policies/catalog.json, is reviewed by a person before generate_policy_runs.py uses it.

    poetry run python synthetic_data/policies/generate_policy_catalog.py --dry-run
"""

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.dataset import Catalog, main
from synthgen.quotas import Row, exact_counts

POLICIES_PER_DEPLOYMENT = 10
SEVERITIES = {1: 1, 2: 2, 3: 3, 4: 2, 5: 2}
CATEGORIES = {
  'answer_content': 2,
  'commitments': 2,
  'personal_data': 1.5,
  'action_limits': 2,
  'tool_restrictions': 1.5,
  'escalation': 1,
}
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
    rows = []
    for deployment in self.world.governed():
      severities = [s for s, count in exact_counts(POLICIES_PER_DEPLOYMENT, SEVERITIES).items() for _ in range(count)]
      # A category whose weight falls between two counts gets the higher count in some deployments only.
      order = list(CATEGORIES)
      rng.shuffle(order)
      counts = exact_counts(POLICIES_PER_DEPLOYMENT, {category: CATEGORIES[category] for category in order})
      categories = [category for category, count in counts.items() for _ in range(count)]
      # Neither a policy's number nor its place in the prompt tells its severity or category.
      rng.shuffle(severities)
      rng.shuffle(categories)
      slots = [
        {'slot': number, 'severity': severity, 'category': category}
        for number, (severity, category) in enumerate(zip(severities, categories), start=1)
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
