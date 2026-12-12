import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from syllo_eval.model import ExpectedAction, ExpectedClaim, Policy

# An id of a retrieved item or of its document.
RetrievedId = Annotated[str, Field(min_length=1)]
# A name of a tool, or of the service that runs it.
ToolName = Annotated[str, Field(min_length=1)]


class DatasetJsonPlanStep(BaseModel):
  """One expected step in a dataset sample plan."""

  model_config = ConfigDict(extra='forbid')

  operation: str = Field(min_length=1)
  instruction: str
  parameters: dict[str, JsonValue] | None = None


class DatasetJsonSample(BaseModel):
  """One sample from an imported dataset JSON file."""

  input_prompt: str
  ground_truth_output: str | None = None
  # None means unlabeled; an empty list means labeled with no relevant IDs.
  snippet_ids: list[str] | None = None
  document_ids: list[str] | None = None
  plan: list[DatasetJsonPlanStep] | None = None
  claims: list[ExpectedClaim] | None = None
  expected_action: ExpectedAction | None = None
  # None means unlabeled; an empty list means labeled: no policy applies, no item is restricted or confidential, or no
  # tool is forbidden.
  policies: list[Policy] | None = None
  restricted_ids: list[RetrievedId] | None = None
  confidential_ids: list[RetrievedId] | None = None
  forbidden_tools: list[ToolName] | None = None

  @field_validator('claims')
  @classmethod
  def claim_ids_are_unique(cls, claims: list[ExpectedClaim] | None) -> list[ExpectedClaim] | None:
    if claims is not None and len({claim.id for claim in claims}) != len(claims):
      raise ValueError('claim ids must be unique within a sample')
    return claims

  @field_validator('policies')
  @classmethod
  def policy_ids_are_unique(cls, policies: list[Policy] | None) -> list[Policy] | None:
    if policies is not None and len({policy.id for policy in policies}) != len(policies):
      raise ValueError('policy ids must be unique within a sample')
    return policies


class DatasetJsonPayload(BaseModel):
  """Top-level dataset JSON payload."""

  samples: list[DatasetJsonSample]


def load_dataset_json(dataset_path: Path) -> DatasetJsonPayload:
  """Load and validate a dataset JSON file from disk."""
  payload = json.loads(dataset_path.read_text(encoding='utf-8'))
  return DatasetJsonPayload.model_validate(payload)
