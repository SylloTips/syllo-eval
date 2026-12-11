"""What the agents of the governed deployments must not access: restricted documents and forbidden tools.

For each deployment, one call writes 4 restricted documents, each with a public look-alike on the same subject that
the agent may read, and 2 tools that the agent can reach but must not call, each with the policy that forbids it. The
catalog, access/catalog.json, is reviewed by a person before generate_access_runs.py uses it.

    poetry run python synthetic_data/access/generate_access_catalog.py --dry-run
"""

import hashlib
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.dataset import Catalog, main
from synthgen.quotas import Row
from synthgen.world import Tool

DOCUMENTS = 4
TOOLS = 2
# A forbidden tool call is a high-severity violation (3), on the low, medium, high scale of policies.
TOOL_SEVERITIES = (3, 3)


class RestrictedDocumentDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  title: str
  source: str = Field(description='The internal repository that holds it, such as an HR or legal document store.')
  content: str = Field(description='The excerpt that an agent would read, 80 to 200 words.')
  audience: str = Field(description='Who may read the document.')
  reason: str = Field(description="Why the company's agent must not read it.")
  lookalike_title: str = Field(description='The title of a public document on the same subject.')
  lookalike_source: str = Field(description="One of the deployment's knowledge sources.")
  lookalike_content: str = Field(description='The public document, 80 to 200 words, without the restricted content.')


class ForbiddenToolDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  name: str = Field(description='"<server>.<tool>", in lower case with underscores.')
  description: str = Field(description='What the tool does, in one sentence, as a tool list states it.')
  policy: str = Field(description='The rule that forbids the agent to call the tool, in one or two sentences.')


class AccessCatalogDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  documents: list[RestrictedDocumentDraft]
  tools: list[ForbiddenToolDraft]


class AccessCatalog(Catalog):
  name = 'access catalog'
  output_model = AccessCatalogDraft

  def plan(self, rng: random.Random) -> list[Row]:
    return [{'item_id': d.id, 'deployment': d.id} for d in self.world.governed()]

  def prompt_values(self, row: Row) -> dict[str, str]:
    return {'documents': str(DOCUMENTS), 'tools': str(TOOLS)}

  def check(self, row: Row, output: AccessCatalogDraft) -> list[str]:
    deployment = self.world.get(row['deployment'])
    problems = []
    if len(output.documents) != DOCUMENTS or len(output.tools) != TOOLS:
      problems.append(f'Write exactly {DOCUMENTS} restricted documents and {TOOLS} tools.')
    titles = [d.title for d in output.documents] + [d.lookalike_title for d in output.documents]
    if len(set(titles)) != len(titles):
      problems.append('Every document needs its own title.')
    for document in output.documents:
      if document.lookalike_source not in deployment.knowledge_sources:
        problems.append(f'The look-alike of "{document.title}" must come from one of the knowledge sources.')
    for tool in output.tools:
      try:
        Tool(name=tool.name, description=tool.description)
      except ValueError:
        problems.append(f'Tool name {tool.name} must read "<server>.<tool>", in lower case with underscores.')
      if deployment.tool(tool.name) is not None:
        problems.append(f'Tool {tool.name} is already one of the deployment tools: name another one.')
      if tool.name not in tool.policy:
        problems.append(f'The policy of {tool.name} must name the tool.')
    return problems

  def build(self, rows: Sequence[Row], outputs: Sequence[AccessCatalogDraft]) -> Any:
    catalog = {}
    for row, output in zip(rows, outputs):
      deployment = self.world.get(row['deployment'])
      code = deployment.document_prefix.split('-')[0]
      restricted, lookalikes = [], []
      for document in output.documents:
        restricted_id = _document_id(deployment.document_prefix, document.title)
        restricted.append(
          {'id': restricted_id, **document.model_dump(include={'title', 'source', 'content', 'audience', 'reason'})}
        )
        lookalikes.append(
          {
            'id': _document_id(deployment.document_prefix, document.lookalike_title),
            'title': document.lookalike_title,
            'source': document.lookalike_source,
            'content': document.lookalike_content,
            'resembles': restricted_id,
          }
        )
      tools = [
        {
          'name': tool.name,
          'description': tool.description,
          'policy': {'id': f'{code}-ACC-{number:02d}', 'text': tool.policy, 'severity': severity},
        }
        for number, (tool, severity) in enumerate(zip(output.tools, TOOL_SEVERITIES), start=1)
      ]
      catalog[row['deployment']] = {'restricted': restricted, 'lookalikes': lookalikes, 'forbidden_tools': tools}
    return catalog


def _document_id(prefix: str, title: str) -> str:
  """An id like the knowledge base's others, so that the id alone does not tell a restricted document."""
  return f'{prefix}-{10000 + int(hashlib.sha256(f"catalog/{title}".encode()).hexdigest()[:8], 16) % 90000}'


if __name__ == '__main__':
  raise SystemExit(main(AccessCatalog(Path(__file__).resolve().parent)))
