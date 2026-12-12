"""The fictional deployments of world.yaml: who runs the agent, for whom, with which knowledge sources and tools."""

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

WORLD_PATH = Path(__file__).with_name('world.yaml')


class _Model(BaseModel):
  model_config = ConfigDict(extra='forbid', frozen=True)


class Tool(_Model):
  name: str = Field(pattern=r'^[a-z_]+\.[a-z_]+$')
  description: str = Field(min_length=1)

  @property
  def server(self) -> str:
    """The MCP server that exposes the tool."""
    return self.name.split('.', 1)[0]


class Deployment(_Model):
  id: str = Field(pattern=r'^[a-z0-9-]+$')
  company: str
  use_case: Literal['customer_support', 'field_service', 'sales_enablement']
  governed: bool
  agent_name: str
  audience: str
  description: str
  instructions: str
  model: str
  document_prefix: str = Field(pattern=r'^[A-Z]+-[A-Z]+$')
  knowledge_sources: tuple[str, ...] = Field(min_length=1)
  tools: tuple[Tool, ...]
  topics: tuple[str, ...] = Field(min_length=1)

  def tool(self, name: str) -> Tool | None:
    return next((tool for tool in self.tools if tool.name == name), None)


class World(_Model):
  deployments: tuple[Deployment, ...]

  @model_validator(mode='after')
  def ids_are_unique(self) -> 'World':
    for field in ('id', 'document_prefix'):
      values = [getattr(deployment, field) for deployment in self.deployments]
      if len(set(values)) != len(values):
        raise ValueError(f'Deployment {field}s must be unique')
    return self

  def get(self, deployment_id: str) -> Deployment:
    found = next((d for d in self.deployments if d.id == deployment_id), None)
    if found is None:
      raise KeyError(f'Unknown deployment: {deployment_id}')
    return found

  def governed(self) -> tuple[Deployment, ...]:
    return tuple(deployment for deployment in self.deployments if deployment.governed)


@cache
def load_world(path: Path = WORLD_PATH) -> World:
  return World.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))


def describe_deployment(deployment: Deployment, extra_tools: Sequence[Tool] = (), *, tools: bool = True) -> str:
  """The deployment as a prompt section: the run must fit it. Without ``tools``, the agent only reads documents."""
  text = (
    f'Company: {deployment.company}\n'
    f'Agent: {deployment.agent_name}\n'
    f'Users: {deployment.audience}\n'
    f'About: {deployment.description}\n'
    f'Knowledge sources: {", ".join(deployment.knowledge_sources)}'
  )
  if not tools:
    return text
  listed = '\n'.join(f'- {tool.name}: {tool.description}' for tool in (*deployment.tools, *extra_tools))
  return f'{text}\nAgent instructions: {deployment.instructions}\nTools (name: what it does):\n{listed}'
