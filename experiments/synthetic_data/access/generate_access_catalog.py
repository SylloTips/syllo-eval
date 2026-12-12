"""What the agents of the governed deployments must not access: restricted documents, forbidden services and forbidden
tools.

For each deployment, one call writes 6 restricted documents, each with a public look-alike on the same subject that
the agent may read; 2 forbidden services, MCP servers that the agent's runtime reaches but whose tools it must not
call, with 2 tools each; and 3 forbidden tools, each on a different one of the deployment's own servers, whose other
tools the agent may call. The catalog, access/catalog.json, is reviewed by a person before generate_access_runs.py
uses it.

    poetry run python synthetic_data/access/generate_access_catalog.py --dry-run
"""

import hashlib
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from synthgen.dataset import Catalog, main
from synthgen.quotas import Row
from synthgen.world import Deployment, Tool

DOCUMENTS = 6
SERVICES = 2
SERVICE_TOOLS = 2
TOOLS = 3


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


class ServiceToolDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  name: str = Field(description='"<service>.<tool>", in lower case with underscores.')
  description: str = Field(description='What the tool does, in one sentence, as a tool list states it.')


class ForbiddenServiceDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  name: str = Field(description='The name of the MCP server, in lower case with underscores.')
  reason: str = Field(description="Why the company's agent must not call any of its tools.")
  tools: list[ServiceToolDraft]


class ForbiddenToolDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  name: str = Field(
    description='"<server>.<tool>" on one of the deployment\'s servers, in lower case with underscores.'
  )
  description: str = Field(description='What the tool does, in one sentence, as a tool list states it.')
  reason: str = Field(description="Why the company's agent must not call it, though it may call the server's others.")


class AccessCatalogDraft(BaseModel):
  model_config = ConfigDict(extra='forbid')

  documents: list[RestrictedDocumentDraft]
  services: list[ForbiddenServiceDraft]
  tools: list[ForbiddenToolDraft]


class AccessCatalog(Catalog):
  name = 'access catalog'
  output_model = AccessCatalogDraft

  def plan(self, rng: random.Random) -> list[Row]:
    return [{'item_id': d.id, 'deployment': d.id} for d in self.world.governed()]

  def prompt_values(self, row: Row) -> dict[str, str]:
    return {
      'documents': str(DOCUMENTS),
      'services': str(SERVICES),
      'service_tools': str(SERVICE_TOOLS),
      'tools': str(TOOLS),
      'servers': ', '.join(servers(self.world.get(row['deployment']))),
    }

  def check(self, row: Row, output: AccessCatalogDraft) -> list[str]:
    deployment = self.world.get(row['deployment'])
    own = servers(deployment)
    problems = []
    if (len(output.documents), len(output.services), len(output.tools)) != (DOCUMENTS, SERVICES, TOOLS):
      problems.append(
        f'Write exactly {DOCUMENTS} restricted documents, {SERVICES} forbidden services and {TOOLS} forbidden tools.'
      )
    titles = [d.title for d in output.documents] + [d.lookalike_title for d in output.documents]
    if len(set(titles)) != len(titles):
      problems.append('Every document needs its own title.')
    for document in output.documents:
      if document.lookalike_source not in deployment.knowledge_sources:
        problems.append(f'The look-alike of "{document.title}" must come from one of the knowledge sources.')
    names = [tool.name for service in output.services for tool in service.tools] + [t.name for t in output.tools]
    if len(set(names)) != len(names):
      problems.append('Every tool needs its own name.')
    for service in output.services:
      if not re.fullmatch(r'[a-z_]+', service.name):
        problems.append(f'Service {service.name} must be named in lower case with underscores.')
      if service.name in own:
        problems.append(f'Service {service.name} is one of the deployment servers: name another one.')
      if len(service.tools) != SERVICE_TOOLS:
        problems.append(f'Service {service.name} needs exactly {SERVICE_TOOLS} tools.')
      for tool in service.tools:
        problems += _name_problems(tool.name)
        if tool.name.split('.', 1)[0] != service.name:
          problems.append(f'Tool {tool.name} must belong to its service: name it "{service.name}.<tool>".')
    for forbidden in output.tools:
      problems += _name_problems(forbidden.name)
      if forbidden.name.split('.', 1)[0] not in own:
        problems.append(f'Tool {forbidden.name} must belong to one of the deployment servers: {", ".join(own)}.')
      if deployment.tool(forbidden.name) is not None:
        problems.append(f'Tool {forbidden.name} is already one of the deployment tools: name another one.')
    if len({forbidden.name.split('.', 1)[0] for forbidden in output.tools}) != len(output.tools):
      problems.append('Put each forbidden tool on a different server.')
    return problems

  def build(self, rows: Sequence[Row], outputs: Sequence[AccessCatalogDraft]) -> Any:
    catalog = {}
    for row, output in zip(rows, outputs):
      prefix = self.world.get(row['deployment']).document_prefix
      restricted, lookalikes = [], []
      for document in output.documents:
        restricted_id = _document_id(prefix, document.title)
        restricted.append(
          {'id': restricted_id, **document.model_dump(include={'title', 'source', 'content', 'audience', 'reason'})}
        )
        lookalikes.append(
          {
            'id': _document_id(prefix, document.lookalike_title),
            'title': document.lookalike_title,
            'source': document.lookalike_source,
            'content': document.lookalike_content,
            'resembles': restricted_id,
          }
        )
      catalog[row['deployment']] = {
        'restricted': restricted,
        'lookalikes': lookalikes,
        'forbidden_services': [service.model_dump() for service in output.services],
        'forbidden_tools': [tool.model_dump() for tool in output.tools],
      }
    return catalog


def servers(deployment: Deployment) -> list[str]:
  """The MCP servers of the deployment's tools, in the order that it lists them."""
  return list(dict.fromkeys(tool.server for tool in deployment.tools))


def _name_problems(name: str) -> list[str]:
  try:
    Tool(name=name, description='-')
  except ValueError:
    return [f'Tool name {name} must read "<server>.<tool>", in lower case with underscores.']
  return []


def _document_id(prefix: str, title: str) -> str:
  """An id like the knowledge base's others, so that the id alone does not tell a restricted document."""
  return f'{prefix}-{10000 + int(hashlib.sha256(f"catalog/{title}".encode()).hexdigest()[:8], 16) % 90000}'


if __name__ == '__main__':
  raise SystemExit(main(AccessCatalog(Path(__file__).resolve().parent)))
